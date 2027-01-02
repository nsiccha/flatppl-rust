//! Expose the data flow of pure scalar broadcast callbacks to the AD graph.

use flatppl_core::graph;
use std::collections::{HashMap, HashSet};

use flatppl_core::calling::{bind_call_args, reified_inputs};
use flatppl_core::graph::{rebuild_with_children, resolve_ref, resolve_ref_one};
use flatppl_core::{
    Binding, BindingId, Call, CallHead, DEFAULT_MAX_DEPTH, Dim, Idx, Inputs, MemberId, Module,
    NamedArg, NamedKind, Node, NodeId, Ref, RefNs, Scalar, ScalarType, Symbol, Type,
};
use flatppl_core::{BuiltinId, ConstRef, DistId};

use crate::{Query, affine_scan, metric, probability_scan, recurrence, scan, tensor};

pub(super) fn legalize(
    module: &Module,
    query: &Query,
) -> Option<(Module, HashMap<NodeId, NodeId>)> {
    // Avoid cloning the arena when no supported expansion occurs.
    if !has_expansions(module) {
        return None;
    }
    let mut module = module.clone();
    let mut walker = Walker {
        module: &mut module,
        visited: HashSet::new(),
        rewritten: HashMap::new(),
        expansions: HashMap::new(),
        inputs: &query.boundary.inputs,
        originals: Vec::new(),
    };
    walker.binding(query.output, 0);
    let changed = !walker.originals.is_empty() || !walker.expansions.is_empty();
    let expansions = walker.expansions;
    changed.then_some((module, expansions))
}

pub(super) fn has_expansions(module: &Module) -> bool {
    (0..module.node_count()).any(|index| {
        let id = NodeId::from_usize(index);
        if [BuiltinId::Metricsum, BuiltinId::Reduce, BuiltinId::Scan]
            .iter()
            .any(|&name| graph::expect_call(module, id, name).is_some())
        {
            return true;
        }
        if let Some((BuiltinId::Get | BuiltinId::Get0 | BuiltinId::Ifelse | BuiltinId::Log, args, _)) = crate::pointwise_call(module, id)
            && args.iter().any(|&arg| matches!(crate::pointwise_call(module, resolve_ref(module,arg).0), Some((BuiltinId::Invlogit | BuiltinId::Exp, ..) | (BuiltinId::Softmax, _, true)))) {
            return true;
        }
        if crate::scaled_rows::candidate(module,id).is_some() || normal_row_operands(module, id).is_some() || retained_spline(module, id).is_some()
            || matches!(crate::pointwise_call(module, id), Some((BuiltinId::BuiltinLogdensityof,[tag,..],true)) if module.const_ref(*tag) == Some(ConstRef::Builtin(BuiltinId::Dist(DistId::MvNormal)))) {
            return true;
        }
        graph::expect_call(module, id, BuiltinId::Broadcast)
            .and_then(|call| call.args.first())
            .is_some_and(|&head| {
                let head = resolve_ref(module, head).0;
                graph::expect_call(module, head, BuiltinId::Functionof).is_some()
                    || matches!(module.const_ref(head), Some(ConstRef::Builtin(op)) if cumulative(op) || matrix_map(op))
            })
    })
}

/// Expose callback bodies for a graph product. Active boundaries can differ between
/// requests; keep each binding's original value for the next traversal.
pub(super) fn expand_graph(
    module: &mut Module,
    root: NodeId,
    inputs: &HashSet<BindingId>,
) -> HashMap<NodeId, NodeId> {
    let mut walker = Walker {
        module,
        inputs,
        visited: HashSet::new(),
        rewritten: HashMap::new(),
        expansions: HashMap::new(),
        originals: Vec::new(),
    };
    walker.expression(root, 0);
    for (binding, original) in walker.originals {
        walker.module.set_binding_rhs(binding, original);
    }
    walker
        .rewritten
        .retain(|original, expanded| original != expanded);
    walker.rewritten.extend(walker.expansions);
    walker.rewritten
}

struct Walker<'a> {
    module: &'a mut Module,
    visited: HashSet<BindingId>,
    rewritten: HashMap<NodeId, NodeId>,
    expansions: HashMap<NodeId, NodeId>,
    inputs: &'a HashSet<BindingId>,
    originals: Vec<(BindingId, NodeId)>,
}

impl Walker<'_> {
    fn binding(&mut self, binding: BindingId, depth: usize) {
        if !self.inputs.contains(&binding) && self.visited.insert(binding) {
            let root = self.module.binding(binding).rhs;
            let replacement = self.expression(root, depth);
            if replacement != root {
                self.module.set_binding_rhs(binding, replacement);
                self.originals.push((binding, root));
            }
        }
    }

    fn expression(&mut self, node: NodeId, depth: usize) -> NodeId {
        if depth > DEFAULT_MAX_DEPTH {
            return node;
        }
        if let Some(&replacement) = self.rewritten.get(&node) {
            return replacement;
        }
        let replacement = match self.module.node(node) {
            Node::Ref(_) => {
                if let (_, Some(binding)) = resolve_ref_one(self.module, node) {
                    self.binding(binding, depth + 1);
                }
                node
            }
            // Callable bodies are in a different scope and can be invoked from
            // several sites. Only specialize a body at its application.
            Node::Call(call) if call.inputs.is_none() => {
                let children = self.module.node(node).children();
                let rewritten: Vec<_> = children
                    .iter()
                    .map(|&id| self.expression(id, depth + 1))
                    .collect();
                let current = if rewritten == children {
                    node
                } else {
                    let rebuilt = rebuild_with_children(self.module, node, &rewritten);
                    if let Some(ty) = self.module.type_of(node).cloned() {
                        self.module.set_type(rebuilt, ty);
                    }
                    rebuilt
                };
                let replacement = lift_broadcast(self.module, self.inputs, current)
                    .map(|lift| match lift {
                        Lift::Both(value) => value,
                        Lift::Derivative(value) => {
                            self.expansions.insert(current, value);
                            current
                        }
                    })
                    .or_else(|| crate::scaled_rows::stack(self.module, current))
                    .or_else(|| selected_product(self.module, self.inputs, current))
                    .or_else(|| selected_link(self.module, self.inputs, current))
                    .or_else(|| expand_static_cells(self.module, self.inputs, current))
                    .or_else(|| {
                        let ordered = ordered_broadcast(self.module, self.inputs, current)?;
                        self.expansions.insert(current, ordered);
                        Some(current)
                    })
                    .or_else(|| metric::lower(self.module, current))
                    .or_else(|| affine_scan::square_scan(self.module, self.inputs, current))
                    .or_else(|| probability_scan::projection(self.module, self.inputs, current))
                    .or_else(|| affine_scan::residual_projection(self.module, self.inputs, current))
                    .or_else(|| scan::canonical(self.module, self.inputs, current))
                    .unwrap_or(current);
                if let Some(expanded) = expand_spline(self.module, replacement) {
                    self.expansions.insert(replacement, expanded);
                }
                replacement
            }
            _ => node,
        };
        self.rewritten.insert(node, replacement);
        replacement
    }
}

fn retained_spline(module: &Module, node: NodeId) -> Option<(String, Vec<NodeId>)> {
    let Node::Call(call) = module.node(node) else {
        return None;
    };
    let CallHead::User(callee) = call.head else {
        return None;
    };
    if call.inputs.is_some() || !call.named.is_empty() {
        return None;
    }
    use flatppl_core::member::members::Splines;
    let MemberId::Splines(member) = flatppl_core::graph::callee_member(module, callee)? else {
        return None;
    };
    (!matches!(member, Splines::ThinplateBasis | Splines::ThinplatePenalty))
        .then(|| (member.name().to_string(), call.args.to_vec()))
}

fn expand_spline(module: &mut Module, node: NodeId) -> Option<NodeId> {
    let (member, args) = retained_spline(module, node)?;
    let expected = module.type_of(node)?.clone();
    let (result, _) = flatppl_determinizer::expand_spline(module, &args, &member)?;
    let result = if member == "bspline_penalty" {
        graph::call(module, BuiltinId::Rowstack, &[result])
    } else {
        result
    };
    annotate_equivalent(module, result, &expected)
}

fn normal_row_operands(module: &Module, node: NodeId) -> Option<(NodeId, NodeId, NodeId)> {
    let call = graph::expect_call(module, node, BuiltinId::Broadcast)?;
    let [head, tag, parameters, observation] = *call.args else {
        return None;
    };
    let named = |id, op: BuiltinId| module.const_ref(id) == Some(ConstRef::Builtin(op));
    if !call.named.is_empty()
        || !named(head, BuiltinId::BuiltinLogdensityof)
        || !named(tag, BuiltinId::Dist(DistId::Normal))
        || tensor::nested_vector(module, observation).is_none()
    {
        return None;
    }
    Some((tag, parameters, observation))
}

// This FlatPDL primitive scores the iid coordinates of each outer row.
// Keep that reduction separate from the ordinary pointwise density rule.
fn lift_normal_rows(
    module: &mut Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
) -> Option<NodeId> {
    let (tag, parameters, observation) = normal_row_operands(module, node)?;
    let expected = module.type_of(node)?.clone();
    let Type::Array { shape, elem } = &expected else {
        return None;
    };
    if **elem != crate::REAL {
        return None;
    }
    let parameters = resolve_unpromoted(module, inputs, parameters)?;
    let record = graph::expect_call(module, parameters, BuiltinId::Broadcast)?;
    let [head] = *record.args else {
        return None;
    };
    if module.const_ref(head) != Some(ConstRef::Builtin(BuiltinId::Record)) {
        return None;
    }
    let fields: Vec<_> = record
        .named
        .iter()
        .map(|field| (field.name, field.value))
        .collect();
    if fields.len() != 2
        || !fields.iter().any(|&(name, _)| module.resolve(name) == "mu")
        || !fields
            .iter()
            .any(|&(name, _)| module.resolve(name) == "sigma")
    {
        return None;
    }
    let mut scope = Scope::new(module, inputs);
    let observed = scope.framed_operand(observation)?;
    let mut operands: Vec<_> = fields
        .iter()
        .map(|&(_, value)| scope.framed_operand(value))
        .collect::<Option<_>>()?;
    operands.push(observed);
    let (layout, width) = operand_shape(&operands)?;
    if layout != EventLayout::Vector {
        return None;
    }
    let scores: Vec<_> = (0..width)
        .map(|index| {
            let parameters = fields
                .iter()
                .zip(&operands)
                .map(|(&(name, _), operand)| Some((name, operand.item(index)?)))
                .collect::<Option<_>>()?;
            let observation = operands.last()?.item(index)?;
            scope.score(tag, parameters, observation)
        })
        .collect::<Option<_>>()?;
    let mut scores = scores.into_iter();
    let first = scores.next()?;
    let row = scores.try_fold(first, |a, b| {
        scope.pointwise_call(BuiltinId::Add, vec![a, b])
    })?;
    let row = expand(scope.module, row, shape, elem)?;
    annotate_equivalent(scope.module, row.value, &expected)
}

pub(super) enum Lift {
    Both(NodeId),
    Derivative(NodeId),
}

struct Broadcast {
    body: NodeId,
    entries: Vec<(Symbol, Ref)>,
    operands: Vec<NodeId>,
}

impl Broadcast {
    fn read(module: &mut Module, inputs: &HashSet<BindingId>, node: NodeId) -> Option<Self> {
        let call = graph::expect_call(module, node, BuiltinId::Broadcast)?.clone();
        let (&head, positional) = call.args.split_first()?;
        let head = resolve_unpromoted(module, inputs, head)?;
        let function = graph::expect_call(module, head, BuiltinId::Functionof)?;
        let [body] = *function.args else { return None };
        let boundary = function.inputs.as_ref()?;
        let entries = reified_inputs(module, head, boundary)?.to_vec();
        let names: Vec<_> = entries.iter().map(|&(label, _)| label).collect();
        let keyword_only = matches!(boundary, Inputs::Auto);
        let operands = bind_call_args(module, &names, positional, &call.named, keyword_only)?;
        Some(Self {
            body,
            entries,
            operands,
        })
    }
}

// Give the retained map one positional operand per formal. Captured inputs
// become shared arguments so their cotangents are summed across the frame.
fn ordered_broadcast(
    module: &mut Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
) -> Option<NodeId> {
    let call = graph::expect_call(module, node, BuiltinId::Broadcast)?;
    let expected = module.type_of(node)?.clone();
    let rank = tensor::real_shape_of(&expected)?.len();
    if rank == 0 {
        return None;
    }
    let positional = call.args.len().checked_sub(1)?;
    let mut map = Broadcast::read(module, inputs, node)?;
    let captures = recurrence::captured_inputs(module, inputs, map.body);
    if positional == map.entries.len() && captures.is_empty() {
        return None;
    }
    let mut entries = Vec::new();
    let mut bindings = Vec::new();
    for (_, formal) in map.entries {
        let arg = callback_input(module, &format!("mapped_{}", entries.len()), &mut entries);
        bindings.push((formal, arg));
    }
    for value in captures {
        let Node::Ref(formal) = *module.node(value) else {
            return None;
        };
        if bindings.iter().any(|&(bound, _)| bound == formal) {
            continue;
        }
        let arg = callback_input(module, &format!("mapped_{}", entries.len()), &mut entries);
        bindings.push((formal, arg));
        let operand = if tensor::real_shape(module, value)?.is_empty() {
            value
        } else if rank == 1 {
            graph::call(module, BuiltinId::Vector, &[value])
        } else {
            return None;
        };
        map.operands.push(operand);
    }
    let originals = module.bindings().map(|(id, _)| id).collect();
    let body = recurrence::substitute(
        module,
        &originals,
        map.body,
        &bindings,
        &mut HashMap::new(),
        0,
    )?;
    let function = reify(module, body, entries);
    let args: Vec<_> = std::iter::once(function).chain(map.operands).collect();
    let result = graph::call(module, BuiltinId::Broadcast, &args);
    annotate_equivalent(module, result, &expected)
}

pub(super) fn lift_broadcast(
    module: &mut Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
) -> Option<Lift> {
    if let Some(result) = lift_normal_rows(module, inputs, node) {
        return Some(Lift::Both(result));
    }
    if packed_vectors(module, node).is_some() || packed_rows(module, node).is_some() {
        return None;
    }
    // Keep a shared matrix product intact before expanding the event into columns.
    if let Some(result) = lift_matrix_vector_map(module, inputs, node) {
        return Some(Lift::Both(result));
    }
    let Broadcast {
        body,
        entries,
        operands,
    } = Broadcast::read(module, inputs, node)?;
    let expected = module.type_of(node)?.clone();
    let (shape, elem) = match &expected {
        Type::Array { shape, elem } => (shape.as_ref(), elem.as_ref()),
        ty if scalar(ty) => (&[][..], ty),
        _ => return None,
    };
    let nested = tensor::nested_vector_type(&expected);
    if (!scalar(elem) && nested.is_none()) || shape.iter().any(|dim| matches!(dim, Dim::Static(0)))
    {
        return None;
    }
    let mut scope = Scope::new(module, inputs);
    for ((_, reference), value) in entries.into_iter().zip(operands) {
        let mapped = scope.broadcast_operand(value)?;
        scope.bound.push((reference, mapped));
    }
    scope.depends(body, 0)?;
    let result = if let Some((_, width)) = nested {
        let event = scope.vector(body)?.into_vector()?;
        if event.len() != width as usize {
            return None;
        }
        let columns = event
            .into_iter()
            .map(|cell| Some(expand(scope.module, cell, shape, &crate::REAL)?.value))
            .collect::<Option<Vec<_>>>()?;
        pack_vectors(scope.module, &columns)
    } else {
        let result = scope.expression(body)?;
        expand(scope.module, result, shape, elem)?.value
    };
    let result = annotate_equivalent(scope.module, result, &expected)?;
    let result = bind_shared_terms(scope.module, result, &scope.shared);
    Some(if scope.retain_primal {
        Lift::Derivative(result)
    } else {
        Lift::Both(result)
    })
}

// A selected link still has a logit or log rate, even after its probability
// rounds to zero. Never look through a declared input.
fn selected_link(module: &mut Module, inputs: &HashSet<BindingId>, node: NodeId) -> Option<NodeId> {
    let (op, args, mapped) = crate::pointwise_call(module, node)?;
    let link = |id| {
        let id = resolve_unpromoted(module, inputs, id)?;
        let (f @ (BuiltinId::Exp | BuiltinId::Invlogit), &[x], _) =
            crate::pointwise_call(module, id)?
        else {
            return None;
        };
        Some((f, x))
    };
    let (f, inner) = match (op, args) {
        // Selecting whole rows commutes with their independent softmaxes.
        // A selection within a row would change the normalising sum.
        (BuiltinId::Get | BuiltinId::Get0, &[values, index])
            if !mapped && tensor::nested_vector(module, values).is_some() =>
        {
            let rows = resolve_unpromoted(module, inputs, values)?;
            let (BuiltinId::Softmax, &[logits], true) = crate::pointwise_call(module, rows)? else {
                return None;
            };
            let expected = module.type_of(node)?.clone();
            let gather = graph::call(module, op, &[logits, index]);
            let result = if tensor::nested_vector(module, node).is_some() {
                tensor::broadcast(module, BuiltinId::Softmax, &[gather])
            } else {
                graph::call(module, BuiltinId::Softmax, &[gather])
            };
            return annotate_equivalent(module, result, &expected);
        }
        // A downstream rule may read the primal again, e.g. as a softmax
        // argument. Cancelling just the local derivative still overflows.
        (BuiltinId::Log, &[value]) => {
            let (BuiltinId::Exp, x) = link(value)? else {
                return None;
            };
            return (tensor::real_shape(module, node)? == tensor::real_shape(module, x)?)
                .then_some(x);
        }
        (BuiltinId::Get | BuiltinId::Get0, [values, ..]) if !mapped => {
            let (f, x) = link(*values)?;
            let mut args = args.to_vec();
            args[0] = x;
            (f, graph::call(module, op, &args))
        }
        (BuiltinId::Ifelse, &[cond, a, b]) => {
            let (f, x, left) =
                [(a, b, true), (b, a, false)]
                    .into_iter()
                    .find_map(|(branch, other, left)| {
                        let (f, x) = link(branch)?;
                        matches!(
                            (f, module.node(other)),
                            (
                                BuiltinId::Exp,
                                Node::Lit(Scalar::Real(1.0) | Scalar::Int(1))
                            ) | (BuiltinId::Invlogit, Node::Lit(Scalar::Real(0.5)))
                        )
                        .then_some((f, x, left))
                    })?;
            let zero = crate::real(module, 0.0);
            let args = if left {
                [cond, x, zero]
            } else {
                [cond, zero, x]
            };
            let select = if mapped {
                tensor::broadcast
            } else {
                graph::call
            };
            (f, select(module, op, &args))
        }
        _ => return None,
    };
    let apply = if tensor::real_shape(module, node)?.is_empty() {
        graph::call
    } else {
        tensor::broadcast
    };
    let expected = module.type_of(node)?.clone();
    let result = apply(module, f, &[inner]);
    annotate_equivalent(module, result, &expected)
}

pub(super) fn annotate_equivalent(
    module: &mut Module,
    result: NodeId,
    expected: &Type,
) -> Option<NodeId> {
    let (types, diagnostics) = flatppl_infer::infer_expression(module, result, &[]);
    if types.get(&result) != Some(expected)
        || diagnostics
            .iter()
            .any(|diag| diag.severity == flatppl_infer::Severity::Error)
    {
        return None;
    }
    for (node, ty) in types {
        if module.type_of(node).is_none() {
            module.set_type(node, ty);
        }
    }
    Some(result)
}

pub(super) fn resolve_unpromoted(
    module: &Module,
    inputs: &HashSet<BindingId>,
    mut node: NodeId,
) -> Option<NodeId> {
    for _ in 0..=DEFAULT_MAX_DEPTH {
        let (rhs, Some(binding)) = resolve_ref_one(module, node) else {
            return Some(node);
        };
        if inputs.contains(&binding) {
            return None;
        }
        node = rhs;
    }
    None
}

fn scalar(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Scalar(ScalarType::Real | ScalarType::Integer | ScalarType::Boolean)
    )
}

#[derive(Clone)]
struct Cell {
    value: NodeId,
    shape: Vec<Dim>,
}

impl Cell {
    fn scalar(value: NodeId) -> Self {
        Self {
            value,
            shape: Vec::new(),
        }
    }
}

// Expanding an event vector grows the symbolic graph once per event
// component, independent of the number of outer broadcast cells.
const MAX_EXPLICIT_EVENT_WIDTH: u32 = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
enum EventLayout {
    Vector,
    Row,
}

fn event_layout(ty: &Type) -> Option<(EventLayout, u32)> {
    let Type::Array { shape, elem } = ty else {
        return None;
    };
    let (layout, width) = match shape.as_ref() {
        [Dim::Static(width)] => (EventLayout::Vector, *width),
        [Dim::Static(1), Dim::Static(width)] => (EventLayout::Row, *width),
        _ => return None,
    };
    (scalar(elem) && (1..=MAX_EXPLICIT_EVENT_WIDTH).contains(&width)).then_some((layout, width))
}

#[derive(Clone)]
struct Event {
    layout: EventLayout,
    cells: Vec<Cell>,
    /// Original nested rows, if the columns are still a complete input.
    rows: Option<NodeId>,
}

impl Event {
    fn vector(cells: Vec<Cell>) -> Self {
        Self {
            layout: EventLayout::Vector,
            cells,
            rows: None,
        }
    }

    fn into_vector(self) -> Option<Vec<Cell>> {
        (self.layout == EventLayout::Vector).then_some(self.cells)
    }
}

#[derive(Clone)]
enum Operand {
    Scalar(Cell),
    Vector(Event),
    WideRows {
        value: NodeId,
        rows: u32,
        width: u32,
    },
    HeldMatrix(NodeId),
}

impl Operand {
    fn item(&self, index: usize) -> Option<Cell> {
        match self {
            Self::Scalar(cell) => Some(cell.clone()),
            Self::Vector(event) => event
                .cells
                .get(if event.cells.len() == 1 { 0 } else { index })
                .cloned(),
            Self::WideRows { .. } | Self::HeldMatrix(_) => None,
        }
    }
}

struct Scope<'a> {
    module: &'a mut Module,
    inputs: &'a HashSet<BindingId>,
    bound: Vec<(Ref, Operand)>,
    dependencies: HashMap<NodeId, Option<bool>>,
    lifted: HashMap<NodeId, Cell>,
    vectors: HashMap<NodeId, Event>,
    shared: HashSet<NodeId>,
    retain_primal: bool,
}

impl Scope<'_> {
    fn new<'a>(module: &'a mut Module, inputs: &'a HashSet<BindingId>) -> Scope<'a> {
        Scope {
            module,
            inputs,
            bound: Vec::new(),
            dependencies: HashMap::new(),
            lifted: HashMap::new(),
            vectors: HashMap::new(),
            shared: HashSet::new(),
            retain_primal: false,
        }
    }

    fn target(&self, reference: Ref) -> Option<&Operand> {
        self.bound
            .iter()
            .find_map(|(target, value)| (*target == reference).then_some(value))
    }

    fn broadcast_operand(&mut self, value: NodeId) -> Option<Operand> {
        // The determinizer wraps scalar likelihood parameters in [parameter]
        // for iid scoring. Such a lane has the same cell at every frame index.
        if let Some(root) = resolve_unpromoted(self.module, self.inputs, value)
            && let Some(vector) = graph::expect_call(self.module, root, BuiltinId::Vector)
            && vector.named.is_empty()
            && let [cell] = *vector.args
            && self.module.type_of(cell).is_some_and(scalar)
        {
            return Some(Operand::Scalar(Cell::scalar(cell)));
        }
        self.framed_operand(value)
    }

    fn framed_operand(&mut self, value: NodeId) -> Option<Operand> {
        match self.module.type_of(value)?.clone() {
            Type::Array { shape, elem } if scalar(&elem) => Some(Operand::Scalar(Cell {
                value,
                shape: shape.to_vec(),
            })),
            Type::Array { shape, elem } => self.array_operand(value, &shape, &elem),
            ty if scalar(&ty) => Some(Operand::Scalar(Cell::scalar(value))),
            _ => None,
        }
    }

    fn array_operand(&mut self, value: NodeId, shape: &[Dim], elem: &Type) -> Option<Operand> {
        if let Some((layout, width)) = event_layout(elem) {
            let cells = self.nested_components(value, shape, layout, width)?;
            return Some(Operand::Vector(Event {
                layout,
                cells,
                rows: (layout == EventLayout::Vector && shape.len() == 1).then_some(value),
            }));
        }
        let [Dim::Static(rows)] = *shape else {
            return None;
        };
        match tensor::real_shape_of(elem)? {
            [Dim::Static(width)] if rows > 0 && *width > 0 => Some(Operand::WideRows {
                value,
                rows,
                width: *width,
            }),
            [_, _] => {
                let m = &*self.module;
                let root = resolve_unpromoted(m, self.inputs, value)?;
                Some(Operand::HeldMatrix(repeated_value(m, root, shape)?))
            }
            _ => None,
        }
    }

    fn nested_components(
        &mut self,
        value: NodeId,
        shape: &[Dim],
        layout: EventLayout,
        width: u32,
    ) -> Option<Vec<Cell>> {
        if let Some(root) = resolve_unpromoted(self.module, self.inputs, value)
            && let Some(call) = graph::expect_call(self.module, root, BuiltinId::Addaxes)
            && let [operand, leading, trailing] = *call.args
            && let Some(Type::Array {
                shape: input_shape, ..
            }) = self.module.type_of(operand)
            && input_shape.len() < shape.len()
        {
            let input_shape = input_shape.to_vec();
            let mut cells = self.nested_components(operand, &input_shape, layout, width)?;
            for cell in &mut cells {
                cell.value = graph::call(
                    self.module,
                    BuiltinId::Addaxes,
                    &[cell.value, leading, trailing],
                );
                cell.shape = shape.to_vec();
            }
            return Some(cells);
        }
        let m = &mut *self.module;
        if let Some(root) = resolve_unpromoted(m, self.inputs, value)
            && let Some(whole) = repeated_value(m, root, shape)
        {
            return Some(event_components(m, whole, layout, width));
        }
        let source = match (layout, shape) {
            (EventLayout::Vector, [Dim::Static(_)]) => {
                graph::call(m, BuiltinId::Rowstack, &[value])
            }
            (EventLayout::Row, [Dim::Static(rows), Dim::Static(1)]) => {
                let root = resolve_unpromoted(m, self.inputs, value)?;
                let split = graph::expect_call(m, root, BuiltinId::Splitblocks)?;
                let [source, _] = *split.args else {
                    return None;
                };
                let Type::Array { shape, elem } = m.type_of(source)? else {
                    return None;
                };
                if shape.as_ref() != [Dim::Static(*rows), Dim::Static(width)] || !scalar(elem) {
                    return None;
                }
                source
            }
            _ => return None,
        };
        let all = m.intern("all");
        let all = m.alloc(Node::Const(all));
        let zero = tensor::int(m, 0);
        let one = tensor::int(m, 1);
        Some(
            (1..=width)
                .map(|index| {
                    let index = tensor::int(m, i64::from(index));
                    let column = graph::call(m, BuiltinId::Get, &[source, all, index]);
                    let value = if layout == EventLayout::Row {
                        graph::call(m, BuiltinId::Addaxes, &[column, zero, one])
                    } else {
                        column
                    };
                    Cell {
                        value,
                        shape: shape.to_vec(),
                    }
                })
                .collect(),
        )
    }

    fn rhs(&self, reference: Ref) -> Option<NodeId> {
        if reference.ns != RefNs::SelfMod {
            return None;
        }
        let binding = self.module.binding_by_name(reference.name)?;
        (!self.inputs.contains(&binding)).then(|| self.module.binding(binding).rhs)
    }

    // Cut before following each reference. In particular, a runtime input's
    // original definition is not part of its callback value.
    fn depends(&mut self, node: NodeId, depth: usize) -> Option<bool> {
        if let Some(&depends) = self.dependencies.get(&node) {
            return depends;
        }
        if depth > DEFAULT_MAX_DEPTH {
            return None;
        }
        // An unfinished entry also detects cycles through same-module bindings.
        self.dependencies.insert(node, None);
        let depends = match self.module.node(node) {
            Node::Ref(reference) if self.target(*reference).is_some() => true,
            Node::Ref(reference) if reference.ns != RefNs::Local => self
                .rhs(*reference)
                .map_or(Some(false), |rhs| self.depends(rhs, depth + 1))?,
            Node::Ref(_) => return None,
            Node::Call(call) if call.inputs.is_some() => {
                self.check_nested_scope(node, depth + 1)?;
                false
            }
            Node::Call(call)
                if matches!(call.head, CallHead::Builtin(BuiltinId::BuiltinSample)) =>
            {
                return None;
            }
            node => {
                let children = node.children();
                let mut depends = false;
                for child in children {
                    depends |= self.depends(child, depth + 1)?;
                }
                depends
            }
        };
        self.dependencies.insert(node, Some(depends));
        Some(depends)
    }

    fn check_nested_scope(&mut self, node: NodeId, depth: usize) -> Option<()> {
        let callable = graph::expect_call(self.module, node, BuiltinId::Functionof)?;
        let Some(Inputs::Spec(entries)) = callable.inputs.as_ref() else {
            return None;
        };
        let [body] = *callable.args else {
            return None;
        };
        let locals: HashSet<_> = entries.iter().map(|&(_, target)| target.name).collect();
        if entries.iter().any(|&(_, r)| r.ns != RefNs::Local) || locals.len() != entries.len() {
            return None;
        }
        let mut seen = HashSet::new();
        let mut pending = vec![body];
        while let Some(node) = pending.pop() {
            if !seen.insert(node) {
                continue;
            }
            match self.module.node(node) {
                Node::Ref(reference) if reference.ns == RefNs::Local => {
                    if !locals.contains(&reference.name) {
                        return None;
                    }
                }
                Node::Ref(_) => {
                    if self.depends(node, depth)? {
                        return None;
                    }
                }
                Node::Call(call)
                    if call.inputs.is_some()
                        || matches!(call.head, CallHead::Builtin(BuiltinId::BuiltinSample)) =>
                {
                    return None;
                }
                node => node.for_each_child(|child| pending.push(child)),
            }
        }
        Some(())
    }

    fn expression(&mut self, node: NodeId) -> Option<Cell> {
        if let Some(cell) = self.lifted.get(&node) {
            return Some(cell.clone());
        }
        let cell = if !self.depends(node, 0)? && self.module.type_of(node).is_some_and(scalar) {
            Cell::scalar(node)
        } else {
            match self.module.node(node) {
                Node::Ref(reference) => {
                    let reference = *reference;
                    match self.target(reference) {
                        Some(Operand::Scalar(cell)) => cell.clone(),
                        Some(_) => return None,
                        None => self.expression(self.rhs(reference)?)?,
                    }
                }
                Node::Call(call) => self.call(node, call.clone())?,
                _ => return None,
            }
        };
        // The lifted conditional checks all rows together. Keep the
        // status on that value so we need no second scalar primal.
        if self.module.is_measure_guard(node) {
            self.module.mark_measure_guard(cell.value);
        }
        self.lifted.insert(node, cell.clone());
        Some(cell)
    }

    fn instantiate(&mut self, node: NodeId) -> Option<NodeId> {
        if !self.depends(node, 0)? {
            return Some(node);
        }
        if let Some(cell) = self.lifted.get(&node) {
            return Some(cell.value);
        }
        let value = match self.module.node(node) {
            Node::Ref(reference) => {
                let reference = *reference;
                match self.target(reference) {
                    Some(Operand::Scalar(cell)) => cell.value,
                    Some(_) => return None,
                    None => self.instantiate(self.rhs(reference)?)?,
                }
            }
            Node::Call(_) => {
                let children = self
                    .module
                    .node(node)
                    .children()
                    .into_iter()
                    .map(|child| self.instantiate(child))
                    .collect::<Option<Vec<_>>>()?;
                rebuild_with_children(self.module, node, &children)
            }
            _ => return None,
        };
        self.lifted.insert(node, Cell::scalar(value));
        Some(value)
    }

    fn call(&mut self, node: NodeId, call: Call) -> Option<Cell> {
        // A retained standard function can depend on captured scalars
        // alone, as in a log CDF shared by all observations. Check its
        // operands and result before sharing the call across rows.
        if let CallHead::User(head) = call.head
            && graph::callee_member(self.module, head).is_some()
        {
            return self.invariant_cell(node);
        }
        let CallHead::Builtin(op) = call.head else {
            return None;
        };
        if op == BuiltinId::BuiltinLogdensityof && call.named.is_empty() {
            return self.density(&call.args);
        }
        if !call.named.is_empty() {
            return None;
        }
        match op {
            BuiltinId::Get | BuiltinId::Get0 => {
                return self.projection(&call.args, i64::from(op == BuiltinId::Get));
            }
            BuiltinId::In => return self.membership(&call.args),
            BuiltinId::Logsumexp => return self.logsumexp(&call.args),
            BuiltinId::Sum => return self.sum(&call.args),
            BuiltinId::L2norm => return self.euclidean_norm(&call.args),
            BuiltinId::Mul
                if matches!(call.args.as_ref(), [left, _]
                if graph::expect_call(self.module, self.resolve_structure(*left), BuiltinId::Transpose).is_some()) =>
            {
                return self.inner_product(&call.args);
            }
            BuiltinId::Polynomial => return self.polynomial(&call.args),
            BuiltinId::BuiltinTouniform
            | BuiltinId::LogCdfDifference
            | BuiltinId::LogIntegral
            | BuiltinId::MassIntegral => {
                return self.invariant_cell(node);
            }
            BuiltinId::Broadcast => {
                let (&op, args) = call.args.split_first()?;
                let Some(ConstRef::Builtin(op)) = self.module.const_ref(self.resolve_structure(op))
                else {
                    return None;
                };
                if !pointwise(op) {
                    return None;
                }
                let args = args
                    .iter()
                    .map(|&arg| self.expression(arg))
                    .collect::<Option<_>>()?;
                return self.pointwise_call(op, args);
            }
            _ => {}
        }
        if !pointwise(op) {
            return None;
        }
        let cells: Vec<_> = call
            .args
            .iter()
            .map(|&arg| self.expression(arg))
            .collect::<Option<_>>()?;
        self.pointwise_call(op, cells)
    }

    fn polynomial(&mut self, args: &[NodeId]) -> Option<Cell> {
        let [coefficients, point] = *args else {
            return None;
        };
        let point = self.expression(point)?;
        let coefficients = self.vector(coefficients)?.into_vector()?;
        let (last, rest) = coefficients.split_last()?;
        rest.iter()
            .rev()
            .try_fold(last.clone(), |acc, coefficient| {
                let scaled = self.pointwise_call(BuiltinId::Mul, vec![acc, point.clone()])?;
                self.pointwise_call(BuiltinId::Add, vec![scaled, coefficient.clone()])
            })
    }

    fn invariant_cell(&mut self, node: NodeId) -> Option<Cell> {
        let mut seen = HashSet::new();
        let mut pending = vec![node];
        while let Some(current) = pending.pop() {
            if !seen.insert(current) || !self.depends(current, 0)? {
                continue;
            }
            if let Node::Ref(reference) = self.module.node(current) {
                match self.target(*reference) {
                    Some(Operand::Scalar(cell)) if cell.shape.is_empty() => (),
                    Some(_) => return None,
                    None => pending.push(self.rhs(*reference)?),
                }
            } else {
                self.module
                    .node(current)
                    .for_each_child(|child| pending.push(child));
            }
        }
        let value = self.instantiate(node)?;
        flatppl_infer::annotate_rebuilt(self.module, value);
        if !self.module.type_of(value).is_some_and(scalar) {
            return None;
        }
        self.shared.insert(value);
        Some(Cell::scalar(value))
    }

    fn pointwise_call(&mut self, name: BuiltinId, operands: Vec<Cell>) -> Option<Cell> {
        let shape = joined_shape(&operands)?;
        let args: Vec<_> = operands.into_iter().map(|cell| cell.value).collect();
        let call = if shape.is_empty() {
            graph::call
        } else {
            tensor::broadcast
        };
        Some(Cell {
            value: call(self.module, name, &args),
            shape,
        })
    }

    fn operand(&mut self, node: NodeId) -> Option<Operand> {
        self.vector(node)
            .map(Operand::Vector)
            .or_else(|| self.expression(node).map(Operand::Scalar))
    }

    fn vector(&mut self, node: NodeId) -> Option<Event> {
        if let Some(terms) = self.vectors.get(&node) {
            return Some(terms.clone());
        }
        let terms = if !self.depends(node, 0)?
            && let Some((layout, width)) = self.module.type_of(node).and_then(event_layout)
        {
            Event {
                layout,
                cells: event_components(self.module, node, layout, width),
                rows: None,
            }
        } else {
            match self.module.node(node) {
                Node::Ref(reference) => {
                    let reference = *reference;
                    match self.target(reference) {
                        Some(Operand::Vector(terms)) => terms.clone(),
                        Some(_) => return None,
                        None => self.vector(self.rhs(reference)?)?,
                    }
                }
                Node::Call(call) => {
                    let call = call.clone();
                    let CallHead::Builtin(head) = call.head else {
                        return None;
                    };
                    if !call.named.is_empty() {
                        return None;
                    }
                    match head {
                        BuiltinId::Vector
                            if !call.args.is_empty()
                                && call.args.len() <= MAX_EXPLICIT_EVENT_WIDTH as usize =>
                        {
                            let cells = call
                                .args
                                .iter()
                                .map(|&id| self.expression(id))
                                .collect::<Option<_>>()?;
                            Event::vector(cells)
                        }
                        BuiltinId::Broadcast => self.vector_broadcast(&call.args)?,
                        BuiltinId::Softmax | BuiltinId::Logsoftmax => {
                            Event::vector(self.softmax(&call.args, head == BuiltinId::Logsoftmax)?)
                        }
                        BuiltinId::Mul => self.apply_matrix(&call.args)?,
                        BuiltinId::Cumsum => self.prefix_sum(&call.args)?,
                        BuiltinId::Add | BuiltinId::Sub => {
                            self.map_builtin_vector(head, &call.args)?
                        }
                        BuiltinId::Get | BuiltinId::Get0 => {
                            let base = i64::from(head == BuiltinId::Get);
                            Event::vector(self.vector_get(&call.args, base)?)
                        }
                        BuiltinId::Cat if call.args.len() >= 2 => {
                            let mut cells = Vec::new();
                            for operand in call.args {
                                cells.extend(self.vector(operand)?.into_vector()?);
                                if cells.len() > MAX_EXPLICIT_EVENT_WIDTH as usize {
                                    return None;
                                }
                            }
                            Event::vector(cells)
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        };
        self.vectors.insert(node, terms.clone());
        Some(terms)
    }

    fn apply_matrix(&mut self, args: &[NodeId]) -> Option<Event> {
        let [matrix, vectors] = *args else {
            return None;
        };
        let (matrix, transposed) =
            held_matrix_argument(self.module, self.resolve_structure(matrix))?;
        let matrix = self.resolve_structure(matrix);
        let Node::Ref(reference) = self.module.node(matrix) else {
            return None;
        };
        let Operand::HeldMatrix(matrix) = *self.target(*reference)? else {
            return None;
        };
        let [Dim::Static(a), Dim::Static(b)] = *tensor::real_shape(self.module, matrix)? else {
            return None;
        };
        let (expected, width) = if transposed { (a, b) } else { (b, a) };
        if !(1..=MAX_EXPLICIT_EVENT_WIDTH).contains(&width) {
            return None;
        }
        let (rows_value, rows, inner) = self.rows_matrix(vectors)?;
        if inner != expected {
            return None;
        }
        let m = &mut *self.module;
        let lhs = rows_value;
        let product = multiply_rows(m, lhs, matrix, transposed);
        self.shared.insert(product);
        let cells = (1..=width)
            .map(|index| Cell {
                value: tensor::stack_pick(m, product, i64::from(index), true),
                shape: vec![Dim::Static(rows)],
            })
            .collect();
        Some(Event::vector(cells))
    }

    fn rows_matrix(&mut self, node: NodeId) -> Option<(NodeId, u32, u32)> {
        let direct = self.resolve_structure(node);
        if let Node::Ref(reference) = self.module.node(direct)
            && let Some(Operand::WideRows { value, rows, width }) = self.target(*reference).cloned()
        {
            let matrix = graph::call(self.module, BuiltinId::Rowstack, &[value]);
            return Some((matrix, rows, width));
        }
        let cols = self.vector(node)?.into_vector()?;
        self.column_matrix(cols)
    }

    fn column_matrix(&mut self, cols: Vec<Cell>) -> Option<(NodeId, u32, u32)> {
        let shape = joined_shape(&cols)?;
        let rows = match *shape.as_slice() {
            [] => 1,
            [Dim::Static(rows)] => rows,
            _ => return None,
        };
        let width = u32::try_from(cols.len()).ok()?;
        let shape = [Dim::Static(rows)];
        let values = cols
            .into_iter()
            .map(|cell| Some(expand(self.module, cell, &shape, &crate::REAL)?.value))
            .collect::<Option<Vec<_>>>()?;
        let columns = graph::call(self.module, BuiltinId::Vector, &values);
        let matrix = graph::call(self.module, BuiltinId::Colstack, &[columns]);
        Some((matrix, rows, width))
    }

    fn prefix_sum(&mut self, args: &[NodeId]) -> Option<Event> {
        let [input] = *args else {
            return None;
        };
        let mut terms = self.vector(input)?.into_vector()?.into_iter();
        let mut prefix = terms.next()?;
        let mut cells = vec![prefix.clone()];
        for next in terms {
            prefix = self.pointwise_call(BuiltinId::Add, vec![prefix, next])?;
            self.shared.insert(prefix.value);
            cells.push(prefix.clone());
        }
        Some(Event::vector(cells))
    }

    fn softmax(&mut self, args: &[NodeId], log: bool) -> Option<Vec<Cell>> {
        let [input] = *args else {
            return None;
        };
        let logits = self.vector(input)?.into_vector()?;
        let logits = logits
            .into_iter()
            .map(|term| self.pointwise_call(BuiltinId::Real, vec![term]))
            .collect::<Option<Vec<_>>>()?;
        let (first, rest) = logits.split_first()?;
        let mut highest = first.clone();
        for term in rest {
            let better = self.pointwise_call(BuiltinId::Gt, vec![term.clone(), highest.clone()])?;
            let nan = self.pointwise_call(BuiltinId::Isnan, vec![term.clone()])?;
            let select = self.pointwise_call(BuiltinId::Lor, vec![better, nan])?;
            highest =
                self.pointwise_call(BuiltinId::Ifelse, vec![select, term.clone(), highest])?;
            self.shared.insert(highest.value);
        }
        let mut weights = Vec::with_capacity(logits.len());
        let mut shifts = Vec::new();
        for term in logits {
            self.shared.insert(term.value);
            let shift = self.pointwise_call(BuiltinId::Sub, vec![term, highest.clone()])?;
            if log {
                self.shared.insert(shift.value);
                shifts.push(shift.clone());
            }
            let weight = self.pointwise_call(BuiltinId::Exp, vec![shift])?;
            self.shared.insert(weight.value);
            weights.push(weight);
        }
        let (first, rest) = weights.split_first()?;
        let total = rest.iter().try_fold(first.clone(), |sum, term| {
            self.pointwise_call(BuiltinId::Add, vec![sum, term.clone()])
        })?;
        let (values, op, scale) = if log {
            (
                shifts,
                BuiltinId::Sub,
                self.pointwise_call(BuiltinId::Log, vec![total])?,
            )
        } else {
            (weights, BuiltinId::Divide, total)
        };
        self.shared.insert(scale.value);
        values
            .into_iter()
            .map(|term| self.pointwise_call(op, vec![term, scale.clone()]))
            .collect()
    }

    fn vector_broadcast(&mut self, args: &[NodeId]) -> Option<Event> {
        let (&head, args) = args.split_first()?;
        let head = self.resolve_structure(head);
        let Node::Const(_) = self.module.node(head) else {
            return self.apply_vector_callable(head, args);
        };
        let Some(ConstRef::Builtin(name)) = self.module.const_ref(head) else {
            return None;
        };
        if name == BuiltinId::BuiltinLogdensityof {
            let [tag, params, observation] = *args else {
                return None;
            };
            let params = self.resolve_structure(params);
            let record = graph::expect_call(self.module, params, BuiltinId::Broadcast)?;
            let [record_head] = *record.args else {
                return None;
            };
            if self.module.const_ref(record_head) != Some(ConstRef::Builtin(BuiltinId::Record)) {
                return None;
            }
            let fields: Vec<_> = record
                .named
                .iter()
                .map(|arg| (arg.name, arg.value))
                .collect();
            let mut operands: Vec<_> = fields
                .iter()
                .map(|&(_, node)| self.operand(node))
                .collect::<Option<_>>()?;
            let shared = operand_shape(&operands).is_none_or(|(_, width)| width == 1);
            operands.push(self.operand(observation)?);
            let (layout, width) = operand_shape(&operands)?;
            // Keep iid scores together for sufficient-statistic reductions.
            // The derivative still needs the individual support checks.
            self.retain_primal |= shared && width > 1;
            let cells = (0..width)
                .map(|index| {
                    let observation = operands.last()?.item(index)?;
                    let fields = fields
                        .iter()
                        .zip(&operands)
                        .map(|(&(name, _), operand)| Some((name, operand.item(index)?)))
                        .collect::<Option<_>>()?;
                    self.score(tag, fields, observation)
                })
                .collect::<Option<_>>()?;
            return Some(Event {
                layout,
                cells,
                rows: None,
            });
        }
        if !pointwise(name) {
            return None;
        }
        self.map_builtin_vector(name, args)
    }

    fn map_builtin_vector(&mut self, name: BuiltinId, args: &[NodeId]) -> Option<Event> {
        let operands = args
            .iter()
            .map(|&arg| self.operand(arg))
            .collect::<Option<Vec<_>>>()?;
        let (layout, width) = operand_shape(&operands)?;
        let cells = (0..width)
            .map(|index| {
                let args = operands
                    .iter()
                    .map(|operand| operand.item(index))
                    .collect::<Option<_>>()?;
                self.pointwise_call(name, args)
            })
            .collect::<Option<_>>()?;
        Some(Event {
            layout,
            cells,
            rows: None,
        })
    }

    fn vector_callable(
        &mut self,
        function: NodeId,
        args: &[NodeId],
    ) -> Option<(NodeId, Vec<(Ref, Operand)>)> {
        self.check_nested_scope(function, 0)?;
        let callable = graph::expect_call(self.module, function, BuiltinId::Functionof)?;
        let Some(Inputs::Spec(entries)) = callable.inputs.as_ref() else {
            return None;
        };
        let body = callable.args[0];
        let entries = entries.clone();
        let names: Vec<_> = entries.iter().map(|&(name, _)| name).collect();
        let args = bind_call_args(self.module, &names, args, &[], false)?;
        let operands: Vec<_> = entries
            .iter()
            .zip(args)
            .map(|((_, target), arg)| Some((*target, self.operand(arg)?)))
            .collect::<Option<_>>()?;
        Some((body, operands))
    }

    fn apply_vector_callable(&mut self, function: NodeId, args: &[NodeId]) -> Option<Event> {
        let (body, operands) = self.vector_callable(function, args)?;
        let (layout, width) = operand_shape(operands.iter().map(|(_, op)| op))?;
        let mut result = Vec::with_capacity(width);
        for index in 0..width {
            let mut nested = Scope::new(self.module, self.inputs);
            for (target, operand) in &operands {
                nested
                    .bound
                    .push((*target, Operand::Scalar(operand.item(index)?)));
            }
            result.push(nested.expression(body)?);
            self.retain_primal |= nested.retain_primal;
            self.shared.extend(nested.shared);
        }
        Some(Event {
            layout,
            cells: result,
            rows: None,
        })
    }

    fn vector_get(&mut self, args: &[NodeId], base: i64) -> Option<Vec<Cell>> {
        let [source, selector] = *args else {
            return None;
        };
        let selector = self.resolve_structure(selector);
        let indices = if let Some(vector) =
            graph::expect_call(self.module, selector, BuiltinId::Vector)
        {
            vector
                .args
                .iter()
                .map(|&arg| match self.module.node(self.resolve_structure(arg)) {
                    Node::Lit(Scalar::Int(i)) => Some(*i),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?
        } else {
            let [Dim::Static(len)] = tensor::numeric_shape(self.module, selector)? else {
                return None;
            };
            if *len > MAX_EXPLICIT_EVENT_WIDTH {
                return None;
            }
            let first = if graph::expect_call(self.module, selector, BuiltinId::Indicesof).is_some()
            {
                1
            } else if graph::expect_call(self.module, selector, BuiltinId::Indicesof0).is_some() {
                0
            } else {
                return None;
            };
            (first..first + i64::from(*len)).collect()
        };
        let input = self.vector(source)?.into_vector()?;
        indices
            .into_iter()
            .map(|index| {
                input
                    .get(usize::try_from(index.checked_sub(base)?).ok()?)
                    .cloned()
            })
            .collect()
    }

    fn resolve_structure(&self, mut node: NodeId) -> NodeId {
        for _ in 0..=DEFAULT_MAX_DEPTH {
            let Node::Ref(reference) = self.module.node(node) else {
                break;
            };
            if self.target(*reference).is_some() {
                break;
            }
            let Some(rhs) = self.rhs(*reference) else {
                break;
            };
            node = rhs;
        }
        node
    }

    fn membership(&mut self, args: &[NodeId]) -> Option<Cell> {
        let [point, set] = *args else {
            return None;
        };
        let point = self.expression(point)?;
        if self.depends(set, 0)? {
            return self.interval_membership(point, set);
        }
        let m = &mut *self.module;
        let value = if point.shape.is_empty() {
            graph::call(m, BuiltinId::In, &[point.value, set])
        } else {
            // Keep the set in the callable scope. It has no numeric
            // representation and is not itself a mapped argument.
            let mut entries = Vec::new();
            let argument = callback_input(m, "point", &mut entries);
            let body = graph::call(m, BuiltinId::In, &[argument, set]);
            let function = reify(m, body, entries);
            graph::call(m, BuiltinId::Broadcast, &[function, point.value])
        };
        Some(Cell {
            value,
            shape: point.shape,
        })
    }

    fn interval_membership(&mut self, point: Cell, set: NodeId) -> Option<Cell> {
        let set = self.resolve_structure(set);
        let interval = graph::expect_call(self.module, set, BuiltinId::Interval)?;
        let [lower, upper] = *interval.args else {
            return None;
        };
        if !interval.named.is_empty() {
            return None;
        }
        let lower = self.expression(lower)?;
        let upper = self.expression(upper)?;
        let operands = [point, lower, upper];
        let shape = joined_shape(&operands)?;
        let values = operands.map(|cell| cell.value);
        let m = &mut *self.module;
        let value = if shape.is_empty() {
            let interval = graph::call(m, BuiltinId::Interval, &values[1..]);
            graph::call(m, BuiltinId::In, &[values[0], interval])
        } else {
            let mut entries = Vec::new();
            let point = callback_input(m, "point", &mut entries);
            let lower = callback_input(m, "lower", &mut entries);
            let upper = callback_input(m, "upper", &mut entries);
            let interval = graph::call(m, BuiltinId::Interval, &[lower, upper]);
            let body = graph::call(m, BuiltinId::In, &[point, interval]);
            let function = reify(m, body, entries);
            let [point, lower, upper] = values;
            graph::call(m, BuiltinId::Broadcast, &[function, point, lower, upper])
        };
        Some(Cell { value, shape })
    }

    fn projection(&mut self, args: &[NodeId], base: i64) -> Option<Cell> {
        let [structure, key] = *args else {
            return None;
        };
        let key = self.resolve_structure(key);
        if let Node::Lit(Scalar::Int(index)) = self.module.node(key) {
            let index = usize::try_from(index.checked_sub(base)?).ok()?;
            if let Some(terms) = self.vector(structure) {
                return terms.into_vector()?.get(index).cloned();
            }
        }
        let structure = self.resolve_structure(structure);
        let value = match self.module.node(key) {
            Node::Lit(Scalar::Str(field)) => {
                graph::expect_call(self.module, structure, BuiltinId::Record)?
                    .named
                    .iter()
                    .find(|arg| self.module.resolve(arg.name) == field.as_ref())?
                    .value
            }
            Node::Lit(Scalar::Int(index)) => {
                let index = usize::try_from(index.checked_sub(base)?).ok()?;
                let items = graph::expect_call(self.module, structure, BuiltinId::Tuple)
                    .or_else(|| graph::expect_call(self.module, structure, BuiltinId::Vector))?;
                *items.args.get(index)?
            }
            _ => return None,
        };
        self.expression(value)
    }

    // Lift a broadcast over vector components before stacking its result.
    // Sample scalars vary down columns, fixed vectors across a row.
    fn event_matrix(&mut self, node: NodeId, matrices: &mut HashMap<NodeId, Cell>) -> Option<Cell> {
        let node = self.resolve_structure(node);
        if let Some(cell) = matrices.get(&node) {
            return Some(cell.clone());
        }
        if let Some((EventLayout::Vector, width)) = self.module.type_of(node).and_then(event_layout)
            && !self.depends(node, 0)?
        {
            let zero = tensor::int(self.module, 0);
            let one = tensor::int(self.module, 1);
            return Some(Cell {
                value: graph::call(self.module, BuiltinId::Addaxes, &[node, one, zero]),
                shape: vec![Dim::Static(1), Dim::Static(width)],
            });
        }
        let operand = self.operand(node)?;
        if let Operand::Vector(event) = &operand
            && event.rows.is_none()
            && let Some((op, args, true)) = crate::pointwise_call(self.module, node)
            && pointwise(op)
        {
            let args = args.to_vec();
            let cells = args
                .into_iter()
                .map(|arg| self.event_matrix(arg, matrices))
                .collect::<Option<_>>()?;
            let cell = self.pointwise_call(op, cells)?;
            matrices.insert(node, cell.clone());
            return Some(cell);
        }
        self.matrix_operand(operand)
    }

    fn logsumexp(&mut self, args: &[NodeId]) -> Option<Cell> {
        let [values] = *args else {
            return None;
        };
        let terms = self.vector(values)?.into_vector()?;
        // Keep weighted sums intact so the derivative can cancel each
        // log-weight pole before the row reduction is expanded.
        let columns: Vec<_> = terms.iter().map(|term| term.value).collect();
        if crate::weighted_sum::weighted_columns(self.module, self.inputs, &columns) {
            let shape = joined_shape(&terms)?;
            let value = if shape.is_empty() {
                let vector = graph::call(self.module, BuiltinId::Vector, &columns);
                graph::call(self.module, BuiltinId::Logsumexp, &[vector])
            } else {
                let rows = map_vector(self.module, &columns, Some(BuiltinId::Logsumexp));
                if columns.len() == 2 {
                    self.shared.insert(rows);
                }
                rows
            };
            return Some(Cell { value, shape });
        }
        // Use the same packing threshold as sum_callback.
        if terms.len() >= 16
            && let [Dim::Static(rows)] = *joined_shape(&terms)?.as_slice()
        {
            let cols = terms.len() as u32;
            let matrix = match self.event_matrix(values, &mut HashMap::new()) {
                Some(cell) if cell.shape == [Dim::Static(rows), Dim::Static(cols)] => cell.value,
                _ => self.column_matrix(terms)?.0,
            };
            return Some(self.row_logsumexp(matrix, rows));
        }
        let (first, rest) = terms.split_first()?;
        let mut result = first.clone();
        let mut excess = None;
        for next in rest {
            let shape = join(&result.shape, &next.shape)?;
            let call = if shape.is_empty() {
                graph::call
            } else {
                tensor::broadcast
            };
            let m = &mut *self.module;
            let a = result.value;
            let b = next.value;
            let left = call(m, BuiltinId::Gt, &[a, b]);
            let high = call(m, BuiltinId::Ifelse, &[left, a, b]);
            let low = call(m, BuiltinId::Ifelse, &[left, b, a]);
            self.shared.extend([a, b, left, high, low]);
            // An infinite maximum already determines the result unless the
            // other term is NaN. Finite ties keep both derivative paths.
            let infinite = call(m, BuiltinId::Isinf, &[high]);
            let invalid = call(m, BuiltinId::Isnan, &[low]);
            let valid = call(m, BuiltinId::Lnot, &[invalid]);
            let saturated = call(m, BuiltinId::Land, &[infinite, valid]);
            let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
            let gap = call(m, BuiltinId::Sub, &[low, high]);
            let gap = call(m, BuiltinId::Ifelse, &[saturated, zero, gap]);
            let relative = call(m, BuiltinId::Exp, &[gap]);
            // Keep the relative mass apart from the peak. Adding log1p
            // here can round away all previous terms at a large offset.
            excess = Some(if let Some(prev) = excess {
                self.shared.extend([prev, relative]);
                let rescaled = call(m, BuiltinId::Mul, &[relative, prev]);
                let carried = call(m, BuiltinId::Ifelse, &[left, prev, rescaled]);
                call(m, BuiltinId::Add, &[relative, carried])
            } else {
                relative
            });
            result = Cell { value: high, shape };
        }
        if let Some(excess) = excess {
            let call = if result.shape.is_empty() {
                graph::call
            } else {
                tensor::broadcast
            };
            let correction = call(self.module, BuiltinId::Log1p, &[excess]);
            result.value = call(self.module, BuiltinId::Add, &[result.value, correction]);
        }
        Some(result)
    }

    // A single shift for each row keeps all the relative weights available to
    // AD. Put the independent observations on the inner axis for elementwise work.
    fn row_logsumexp(&mut self, matrix: NodeId, rows: u32) -> Cell {
        let m = &mut *self.module;
        let rows_matrix = tensor::broadcast(m, BuiltinId::Real, &[matrix]);
        let high = tensor::reduce_rows(m, BuiltinId::Maximum, rows_matrix);
        let matrix = graph::call(m, BuiltinId::Transpose, &[rows_matrix]);
        let zero = tensor::int(m, 0);
        let one = tensor::int(m, 1);
        let row = graph::call(m, BuiltinId::Addaxes, &[high, one, zero]);
        // Mask only infinite winners. A NaN in the same row must propagate.
        let maxima = tensor::broadcast(m, BuiltinId::Ge, &[matrix, row]);
        let infinite = tensor::broadcast(m, BuiltinId::Isinf, &[row]);
        let saturated = tensor::broadcast(m, BuiltinId::Land, &[infinite, maxima]);
        let gap = tensor::broadcast(m, BuiltinId::Sub, &[matrix, row]);
        let zero = crate::real(m, 0.0);
        let gap = tensor::broadcast(m, BuiltinId::Ifelse, &[saturated, zero, gap]);
        let weights = tensor::broadcast(m, BuiltinId::Exp, &[gap]);
        // Pull out each exact unit weight before summing the small tails.
        // Keep the exponentials differentiable even at tied maxima.
        let flags = tensor::broadcast(m, BuiltinId::Real, &[maxima]);
        let tails = tensor::broadcast(m, BuiltinId::Sub, &[weights, flags]);
        let tails = graph::call(m, BuiltinId::Transpose, &[tails]);
        let by_row = graph::call(m, BuiltinId::Transpose, &[flags]);
        let tail = tensor::reduce_rows(m, BuiltinId::Sum, tails);
        let count = tensor::reduce_rows(m, BuiltinId::Sum, by_row);
        let one = crate::real(m, 1.0);
        let extra = tensor::broadcast(m, BuiltinId::Sub, &[count, one]);
        let extra = tensor::broadcast(m, BuiltinId::Add, &[tail, extra]);
        let correction = tensor::broadcast(m, BuiltinId::Log1p, &[extra]);
        let value = tensor::broadcast(m, BuiltinId::Add, &[high, correction]);
        self.shared
            .extend([rows_matrix, matrix, high, row, maxima, flags]);
        Cell {
            value,
            shape: vec![Dim::Static(rows)],
        }
    }

    fn sum(&mut self, args: &[NodeId]) -> Option<Cell> {
        let [values] = *args else {
            return None;
        };
        if let Some(result) = self.sum_callback(values) {
            return Some(result);
        }
        let mut terms = self.vector(values)?.cells.into_iter();
        let first = terms.next()?;
        terms.try_fold(first, |a, b| {
            self.pointwise_call(BuiltinId::Add, vec![a, b])
        })
    }

    // Lift a nested sum as one matrix operation. Unrolling a callback
    // duplicates its forward and reverse graphs for each event component.
    fn sum_callback(&mut self, values: NodeId) -> Option<Cell> {
        let call = graph::expect_call(
            self.module,
            self.resolve_structure(values),
            BuiltinId::Broadcast,
        )?;
        if !call.named.is_empty() || call.inputs.is_some() {
            return None;
        }
        let args = call.args.clone();
        let (&head, args) = args.split_first()?;
        let (body, operands) = self.vector_callable(self.resolve_structure(head), args)?;
        let (EventLayout::Vector, width) =
            operand_shape(operands.iter().map(|(_, operand)| operand))?
        else {
            return None;
        };
        // For short events, expanding the columns avoids the cost of a
        // separate reduction in the derivative.
        if width < 16 {
            return None;
        }
        let mut nested = Scope::new(self.module, self.inputs);
        for (reference, operand) in operands {
            let matrix = nested.matrix_operand(operand)?;
            nested.bound.push((reference, Operand::Scalar(matrix)));
        }
        let result = nested.expression(body)?;
        let [rows, Dim::Static(cols)] = *result.shape.as_slice() else {
            return None;
        };
        if cols as usize != width {
            return None;
        }
        self.retain_primal |= nested.retain_primal;
        self.shared.extend(nested.shared);
        let value = tensor::reduce_rows(self.module, BuiltinId::Sum, result.value);
        Some(Cell {
            value,
            shape: vec![rows],
        })
    }

    fn matrix_operand(&mut self, operand: Operand) -> Option<Cell> {
        if let Operand::Vector(event) = &operand
            && event.cells.len() > 1
        {
            let rows = event.rows?;
            let Type::Array { shape, .. } = self.module.type_of(rows)? else {
                return None;
            };
            let [count] = **shape else {
                return None;
            };
            let cols = u32::try_from(event.cells.len()).ok()?;
            let value = graph::call(self.module, BuiltinId::Rowstack, &[rows]);
            return Some(Cell {
                value,
                shape: vec![count, Dim::Static(cols)],
            });
        }
        let mut cell = operand.item(0)?;
        if cell.shape.is_empty() {
            return Some(cell);
        }
        if cell.shape.len() != 1 {
            return None;
        }
        let zero = tensor::int(self.module, 0);
        let one = tensor::int(self.module, 1);
        // Keep a logit or log-rate parameter visible to density derivatives.
        let source = resolve_unpromoted(self.module, self.inputs, cell.value).unwrap_or(cell.value);
        cell.value = match crate::pointwise_call(self.module, source) {
            Some((link @ (BuiltinId::Exp | BuiltinId::Invlogit), &[arg], true)) => {
                let promoted = graph::call(self.module, BuiltinId::Addaxes, &[arg, zero, one]);
                tensor::broadcast(self.module, link, &[promoted])
            }
            _ => graph::call(self.module, BuiltinId::Addaxes, &[cell.value, zero, one]),
        };
        cell.shape.push(Dim::Static(1));
        Some(cell)
    }

    fn inner_product(&mut self, args: &[NodeId]) -> Option<Cell> {
        let [left, right] = *args else {
            return None;
        };
        let transpose = graph::expect_call(
            self.module,
            self.resolve_structure(left),
            BuiltinId::Transpose,
        )?;
        let [left] = *transpose.args else {
            return None;
        };
        let left = self.vector(left)?.into_vector()?;
        let right = self.vector(right)?.into_vector()?;
        self.sum_products(left, right)
    }

    fn euclidean_norm(&mut self, args: &[NodeId]) -> Option<Cell> {
        let [input] = *args else {
            return None;
        };
        let input = self.vector(input)?.into_vector()?;
        let squares = self.sum_products(input.clone(), input)?;
        // Match l2norm's zero subgradient without evaluating sqrt's derivative
        // at zero on diagonal pairs or at coincident observations.
        let is_zero = self.pointwise_call(BuiltinId::Iszero, vec![squares.clone()])?;
        self.shared.insert(squares.value);
        self.shared.insert(is_zero.value);
        let one = Cell::scalar(crate::real(self.module, 1.0));
        let zero = Cell::scalar(crate::real(self.module, 0.0));
        let safe = self.pointwise_call(BuiltinId::Ifelse, vec![is_zero.clone(), one, squares])?;
        let norm = self.pointwise_call(BuiltinId::Sqrt, vec![safe])?;
        self.pointwise_call(BuiltinId::Ifelse, vec![is_zero, zero, norm])
    }

    fn sum_products(&mut self, left: Vec<Cell>, right: Vec<Cell>) -> Option<Cell> {
        if left.len() != right.len() {
            return None;
        }
        let mut operands = left.into_iter().zip(right);
        let (left, right) = operands.next()?;
        let first = self.pointwise_call(BuiltinId::Mul, vec![left, right])?;
        operands.try_fold(first, |sum, (left, right)| {
            let product = self.pointwise_call(BuiltinId::Mul, vec![left, right])?;
            self.pointwise_call(BuiltinId::Add, vec![sum, product])
        })
    }

    fn density(&mut self, args: &[NodeId]) -> Option<Cell> {
        let [tag, params, observation] = *args else {
            return None;
        };
        let params = self.resolve_structure(params);
        let record = graph::expect_call(self.module, params, BuiltinId::Record)?;
        if !record.args.is_empty() || record.named.iter().any(|arg| arg.kind != NamedKind::Field) {
            return None;
        }
        let fields: Vec<_> = record
            .named
            .iter()
            .map(|arg| (arg.name, arg.value))
            .collect();
        let tag_name = match self.module.node(tag) {
            Node::Const(symbol) => self.module.resolve(*symbol),
            _ => return None,
        };
        if tag_name == "MvNormal" {
            return self.mvnormal_rows(tag, &fields, observation);
        }
        if matches!(tag_name, "Categorical" | "Categorical0") {
            let base = i64::from(tag_name == "Categorical");
            let [(field, probabilities)] = *fields.as_slice() else {
                return None;
            };
            if self.module.resolve(field) != "p" {
                return None;
            }
            // Differentiate the selected log softmax directly. Forming a
            // probability first can round a finite tail to zero.
            let source = self.resolve_structure(probabilities);
            let (values, log) =
                if let Some(call) = graph::expect_call(self.module, source, BuiltinId::Softmax) {
                    (self.softmax(&call.args.clone(), true)?, true)
                } else {
                    (self.vector(probabilities)?.into_vector()?, false)
                };
            let observation = self.expression(observation)?;
            // A softmax constructs the simplex. Otherwise the original
            // density must still check all entries, including unused ones.
            self.retain_primal |= !log;
            return self.categorical(observation, values, base, log);
        }
        if self.module.const_ref(tag) == Some(ConstRef::Builtin(BuiltinId::Dirac))
            && let Some(observation) = self.vector(observation)
        {
            let [(field, atom)] = *fields.as_slice() else {
                return None;
            };
            if self.module.resolve(field) != "value" {
                return None;
            }
            let atoms = self.vector(atom)?;
            return self.discrete_dirac(observation, atoms);
        }
        let observation = self.expression(observation)?;
        let fields = fields
            .into_iter()
            .map(|(name, arg)| Some((name, self.expression(arg)?)))
            .collect::<Option<_>>()?;
        self.score(tag, fields, observation)
    }

    fn mvnormal_rows(
        &mut self,
        tag: NodeId,
        fields: &[(Symbol, NodeId)],
        observation: NodeId,
    ) -> Option<Cell> {
        if fields.len() != 2 {
            return None;
        }
        let find = |name: &str| {
            fields
                .iter()
                .copied()
                .find(|&(field, _)| self.module.resolve(field) == name)
        };
        let (mu_field, mean) = find("mu")?;
        let (cov_field, covariance) = find("cov")?;
        if self.depends(covariance, 0)? {
            return None;
        }
        let mean = self.vector(mean)?.into_vector()?;
        let observed = self.vector(observation)?.into_vector()?;
        if mean.len() != observed.len() {
            return None;
        }
        let residuals = observed
            .into_iter()
            .zip(mean)
            .map(|(x, mu)| self.pointwise_call(BuiltinId::Sub, vec![x, mu]))
            .collect::<Option<Vec<_>>>()?;
        let width = u32::try_from(residuals.len()).ok()?;
        if tensor::real_shape(self.module, covariance)? != [Dim::Static(width), Dim::Static(width)]
        {
            return None;
        }
        let lower = graph::call(self.module, BuiltinId::LowerCholesky, &[covariance]);
        self.shared.insert(lower);
        let indices: Vec<_> = (1..=width)
            .map(|index| tensor::int(self.module, i64::from(index)))
            .collect();
        // Forward substitution on event coordinates, vectorized over all
        // observations. The vector-only FlatPPL solve never sees a matrix RHS.
        let mut solved: Vec<Cell> = Vec::with_capacity(residuals.len());
        for (&row, mut value) in indices.iter().zip(residuals) {
            for (&column, previous) in indices.iter().zip(&solved) {
                let coefficient = graph::call(self.module, BuiltinId::Get, &[lower, row, column]);
                let term = self.pointwise_call(
                    BuiltinId::Mul,
                    vec![Cell::scalar(coefficient), previous.clone()],
                )?;
                value = self.pointwise_call(BuiltinId::Sub, vec![value, term])?;
            }
            let diagonal = graph::call(self.module, BuiltinId::Get, &[lower, row, row]);
            let value =
                self.pointwise_call(BuiltinId::Divide, vec![value, Cell::scalar(diagonal)])?;
            self.shared.insert(value.value);
            solved.push(value);
        }
        let (first, rest) = solved.split_first()?;
        let first = self.pointwise_call(BuiltinId::Mul, vec![first.clone(), first.clone()])?;
        let quadratic = rest.iter().try_fold(first, |sum, value| {
            let square = self.pointwise_call(BuiltinId::Mul, vec![value.clone(), value.clone()])?;
            self.pointwise_call(BuiltinId::Add, vec![sum, square])
        })?;
        let width = tensor::int(self.module, i64::from(width));
        let zeros = graph::call(self.module, BuiltinId::Zeros, &[width]);
        // Keep exactly the MvNormal primitive's normalizer and support checks.
        let normalizer = self.score(
            tag,
            vec![
                (mu_field, Cell::scalar(zeros)),
                (cov_field, Cell::scalar(covariance)),
            ],
            Cell::scalar(zeros),
        )?;
        let half = Cell::scalar(crate::real(self.module, 0.5));
        let penalty = self.pointwise_call(BuiltinId::Mul, vec![half, quadratic])?;
        self.pointwise_call(BuiltinId::Sub, vec![normalizer, penalty])
    }

    fn categorical(
        &mut self,
        observation: Cell,
        values: Vec<Cell>,
        base: i64,
        log: bool,
    ) -> Option<Cell> {
        flatppl_infer::annotate_rebuilt(self.module, observation.value);
        let ty = self.module.type_of(observation.value)?;
        let ty = match ty {
            Type::Array { elem, .. } => elem.as_ref(),
            ty => ty,
        };
        if ty != &Type::Scalar(ScalarType::Integer) {
            return None;
        }
        let upper = base + i64::try_from(values.len()).ok()?;
        let lower = Cell::scalar(tensor::int(self.module, base));
        let upper = Cell::scalar(tensor::int(self.module, upper));
        let ge = self.pointwise_call(BuiltinId::Ge, vec![observation.clone(), lower])?;
        let lt = self.pointwise_call(BuiltinId::Lt, vec![observation.clone(), upper])?;
        let valid = self.pointwise_call(BuiltinId::Land, vec![ge, lt])?;
        let one = self.module.alloc(Node::Lit(Scalar::Real(1.0)));
        let mut chosen = Cell::scalar(one);
        for (index, value) in values.into_iter().enumerate() {
            let index = Cell::scalar(tensor::int(self.module, base + index as i64));
            let matches =
                self.pointwise_call(BuiltinId::Equal, vec![observation.clone(), index])?;
            chosen = self.pointwise_call(BuiltinId::Ifelse, vec![matches, value, chosen])?;
        }
        let score = if log {
            chosen
        } else {
            self.pointwise_call(BuiltinId::Log, vec![chosen])?
        };
        let outside = Cell::scalar(negative_infinity(self.module));
        self.pointwise_call(BuiltinId::Ifelse, vec![valid, score, outside])
    }

    fn discrete_dirac(&mut self, observation: Event, atoms: Event) -> Option<Cell> {
        if observation.layout != atoms.layout || observation.cells.len() != atoms.cells.len() {
            return None;
        }
        let mut members = Vec::with_capacity(observation.cells.len());
        for (observation, atom) in observation.cells.into_iter().zip(atoms.cells) {
            let mut integers = Vec::with_capacity(2);
            for term in [observation, atom] {
                flatppl_infer::annotate_rebuilt(self.module, term.value);
                let ty = self.module.type_of(term.value)?;
                let elem = match ty {
                    Type::Array { elem, .. } => elem.as_ref(),
                    ty => ty,
                };
                match elem {
                    Type::Scalar(ScalarType::Integer) => integers.push(term),
                    Type::Scalar(ScalarType::Boolean) => {
                        integers.push(self.pointwise_call(BuiltinId::Integer, vec![term])?);
                    }
                    _ => return None,
                }
            }
            members.push(self.pointwise_call(BuiltinId::Equal, integers)?);
        }
        let mut members = members.into_iter();
        let first = members.next()?;
        let at_atom = members.try_fold(first, |a, b| {
            self.pointwise_call(BuiltinId::Land, vec![a, b])
        })?;
        let m = &mut *self.module;
        let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
        let neg_inf = negative_infinity(m);
        self.pointwise_call(
            BuiltinId::Ifelse,
            vec![at_atom, Cell::scalar(zero), Cell::scalar(neg_inf)],
        )
    }

    fn score(
        &mut self,
        tag: NodeId,
        fields: Vec<(Symbol, Cell)>,
        observation: Cell,
    ) -> Option<Cell> {
        if !matches!(self.module.node(tag), Node::Const(_)) {
            return None;
        }
        let shape = fields
            .iter()
            .try_fold(observation.shape.clone(), |shape, (_, cell)| {
                join(&shape, &cell.shape)
            })?;
        let m = &mut *self.module;
        let fields: Vec<_> = fields
            .into_iter()
            .map(|(name, cell)| (name, cell.value))
            .collect();
        let value = if shape.is_empty() {
            let record = flatppl_core::BuiltinId::Record;
            let named = fields
                .into_iter()
                .map(|(name, value)| NamedArg {
                    kind: NamedKind::Field,
                    name,
                    value,
                })
                .collect();
            let params = m.alloc(Node::Call(Call {
                head: CallHead::Builtin(record),
                args: Box::new([]),
                named,
                inputs: None,
            }));
            graph::call(
                m,
                BuiltinId::BuiltinLogdensityof,
                &[tag, params, observation.value],
            )
        } else {
            broadcast_density(m, tag, fields, observation.value)
        };
        Some(Cell { value, shape })
    }
}

// A FlatPPL source expression is a tree. Give the repeated generated
// logsumexp terms names so nested combinations do not reprint their operands.
fn bind_shared_terms(module: &mut Module, root: NodeId, shared: &HashSet<NodeId>) -> NodeId {
    fn walk(
        module: &mut Module,
        shared: &HashSet<NodeId>,
        mapped: &mut HashMap<NodeId, NodeId>,
        original: NodeId,
    ) -> NodeId {
        if let Some(&node) = mapped.get(&original) {
            return node;
        }
        let node = match module.node(original) {
            Node::Call(call) if call.inputs.is_none() => {
                let children = module.node(original).children();
                let replacements: Vec<_> = children
                    .iter()
                    .map(|&child| walk(module, shared, mapped, child))
                    .collect();
                let ty = module.type_of(original).cloned();
                let body = if children == replacements {
                    original
                } else {
                    let rebuilt = rebuild_with_children(module, original, &replacements);
                    if let Some(ty) = ty.as_ref() {
                        module.set_type(rebuilt, ty.clone());
                    }
                    rebuilt
                };
                if shared.contains(&original) {
                    let mut serial = original.index();
                    let name = loop {
                        let name = module.intern(&format!("_ad_callback_value_{serial}"));
                        if module.binding_by_name(name).is_none() {
                            break name;
                        }
                        serial += 1;
                    };
                    module.add_binding(Binding {
                        name,
                        rhs: body,
                        doc: None,
                        public: false,
                        synthetic: false,
                    });
                    let reference = module.alloc(Node::Ref(Ref {
                        ns: RefNs::SelfMod,
                        name,
                    }));
                    if let Some(ty) = ty {
                        module.set_type(reference, ty);
                    }
                    reference
                } else {
                    body
                }
            }
            _ => original,
        };
        mapped.insert(original, node);
        node
    }

    if shared.is_empty() {
        root
    } else {
        walk(module, shared, &mut HashMap::new(), root)
    }
}

fn negative_infinity(module: &mut Module) -> NodeId {
    let inf = module.intern("inf");
    let inf = module.alloc(Node::Const(inf));
    graph::call(module, BuiltinId::Neg, &[inf])
}

fn operand_shape<'a>(
    operands: impl IntoIterator<Item = &'a Operand>,
) -> Option<(EventLayout, usize)> {
    let mut shape = None;
    for item in operands {
        let Operand::Vector(event) = item else {
            continue;
        };
        let width = event.cells.len();
        shape = Some(match shape {
            None => (event.layout, width),
            Some((layout, other))
                if layout == event.layout && (width == 1 || other == 1 || width == other) =>
            {
                (layout, width.max(other))
            }
            _ => return None,
        });
    }
    shape
}

fn repeated_value(module: &Module, node: NodeId, shape: &[Dim]) -> Option<NodeId> {
    if shape.iter().any(|dim| matches!(dim, Dim::Dynamic)) {
        return None;
    }
    if let Some(fill) = graph::expect_call(module, node, BuiltinId::Fill)
        && let [value, _] = *fill.args
        && fill.named.is_empty()
    {
        return Some(value);
    }
    if shape == [Dim::Static(1)]
        && let Some(vector) = graph::expect_call(module, node, BuiltinId::Vector)
        && let [value] = *vector.args
        && vector.named.is_empty()
    {
        return Some(value);
    }
    None
}

fn event_components(
    module: &mut Module,
    value: NodeId,
    layout: EventLayout,
    width: u32,
) -> Vec<Cell> {
    if let Some(fill) = graph::expect_call(module, value, BuiltinId::Fill)
        && let [value, _] = *fill.args
        && fill.named.is_empty()
    {
        return vec![Cell::scalar(value); width as usize];
    }
    let row = tensor::int(module, 1);
    (1..=width)
        .map(|index| {
            let index = tensor::int(module, i64::from(index));
            let args = if layout == EventLayout::Row {
                vec![value, row, index]
            } else {
                vec![value, index]
            };
            Cell::scalar(graph::call(module, BuiltinId::Get, &args))
        })
        .collect()
}

/// A scalar density can map over more than one axis. FlatPPL tables have one
/// row axis, so keep the per-cell parameter record inside the reified body.
fn broadcast_density(
    module: &mut Module,
    tag: NodeId,
    fields: Vec<(Symbol, NodeId)>,
    observation: NodeId,
) -> NodeId {
    let mut arguments = Vec::with_capacity(fields.len() + 2);
    let mut entries = Vec::with_capacity(fields.len() + 1);
    let mut parameters = Vec::with_capacity(fields.len());
    for (name, argument) in fields {
        let label = format!("parameter_{}", module.resolve(name));
        let reference = callback_input(module, &label, &mut entries);
        parameters.push(NamedArg {
            kind: NamedKind::Field,
            name,
            value: reference,
        });
        arguments.push(argument);
    }
    let record = flatppl_core::BuiltinId::Record;
    let params = module.alloc(Node::Call(Call {
        head: CallHead::Builtin(record),
        args: Box::new([]),
        named: parameters.into(),
        inputs: None,
    }));
    let observation_ref = callback_input(module, "observation", &mut entries);
    let body = graph::call(
        module,
        BuiltinId::BuiltinLogdensityof,
        &[tag, params, observation_ref],
    );
    let function = reify(module, body, entries);
    arguments.insert(0, function);
    arguments.push(observation);
    graph::call(module, BuiltinId::Broadcast, &arguments)
}

pub(super) fn reify(module: &mut Module, body: NodeId, entries: Vec<(Symbol, Ref)>) -> NodeId {
    let functionof = flatppl_core::BuiltinId::Functionof;
    module.alloc(Node::Call(Call {
        head: CallHead::Builtin(functionof),
        args: Box::new([body]),
        named: Box::new([]),
        inputs: Some(Inputs::Spec(entries.into())),
    }))
}

pub(super) fn callback_input(
    module: &mut Module,
    label: &str,
    entries: &mut Vec<(Symbol, Ref)>,
) -> NodeId {
    let target = Ref {
        ns: RefNs::Local,
        name: module.intern(&format!("_{label}_")),
    };
    entries.push((module.intern(label), target));
    module.alloc(Node::Ref(target))
}

fn held_matrix_argument(module: &Module, node: NodeId) -> Option<(NodeId, bool)> {
    if let Some(transpose) = graph::expect_call(module, node, BuiltinId::Transpose) {
        let [matrix] = *transpose.args else {
            return None;
        };
        return transpose.named.is_empty().then_some((matrix, true));
    }
    Some((node, false))
}

// Keep packed index buffers packed. The inverse map always indexes the new
// product with one-based get, even when the source used get0.
fn distinct_rows(module: &Module, indices: NodeId) -> Option<(Vec<i64>, Vec<i64>)> {
    let mut ids = HashMap::new();
    let mut rows = Vec::new();
    let mut positions = Vec::new();
    let mut add = |k| {
        let position = ids.entry(k).or_insert_with(|| {
            rows.push(k);
            rows.len() as i64
        });
        positions.push(*position);
    };
    if let Node::Packed(flatppl_core::Packed::Int(xs)) = module.node(indices) {
        for &k in xs.iter() {
            add(k);
        }
    } else {
        for &id in &graph::expect_call(module, indices, BuiltinId::Vector)?.args {
            let Node::Lit(Scalar::Int(k)) = module.node(id) else {
                return None;
            };
            add(*k);
        }
    }
    Some((rows, positions))
}

// Select before multiplying when the consumer reads only a small subset
// of the rows. The transpose then scatters into the narrow input instead
// of forming a dense cotangent for every column of the product.
fn selected_product(
    module: &mut Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
) -> Option<NodeId> {
    let (op @ (BuiltinId::Get | BuiltinId::Get0), &[source, indices], false) =
        crate::pointwise_call(module, node)?
    else {
        return None;
    };
    let (selected, cols) = tensor::nested_vector(module, node)?;
    let source = resolve_unpromoted(module, inputs, source)?;
    let (rows, _) = tensor::nested_vector(module, source)?;
    if selected == 0 || selected > rows / 2 {
        return None;
    }
    let product = packed_rows(module, source)?;
    let [a, b] = *graph::expect_call(module, product, BuiltinId::Mul)?.args else {
        return None;
    };
    let [Dim::Static(m), Dim::Static(inner)] = *tensor::real_shape(module, a)? else {
        return None;
    };
    if m != rows
        || inner >= cols
        || tensor::real_shape(module, b)? != [Dim::Static(inner), Dim::Static(cols)]
    {
        return None;
    }
    let expected = module.type_of(node)?.clone();
    let all = module.intern("all");
    let all = module.alloc(Node::Const(all));
    // Repeated fixed indices need only one product per distinct row.
    let mut selected = selected;
    let (indices, positions) = if matches!(module.node(indices), Node::Packed(_))
        || graph::expect_call(module, indices, BuiltinId::Vector).is_some()
    {
        let (rows, positions) = distinct_rows(module, indices)?;
        if rows.len() < positions.len() {
            selected = rows.len() as u32;
            let make = |module: &mut Module, values: Vec<i64>| {
                if matches!(module.node(indices), Node::Packed(_)) {
                    module.alloc_packed(flatppl_core::Packed::Int(values.into()))
                } else {
                    let items = values
                        .into_iter()
                        .map(|k| tensor::int(module, k))
                        .collect::<Vec<_>>();
                    graph::call(module, BuiltinId::Vector, &items)
                }
            };
            (make(module, rows), Some(make(module, positions)))
        } else {
            (indices, None)
        }
    } else {
        (indices, None)
    };
    let lhs = graph::call(module, op, &[a, indices, all]);
    let small = graph::call(module, BuiltinId::Mul, &[lhs, b]);
    let result = pack_rows(module, small, selected);
    let result = if let Some(positions) = positions {
        graph::call(module, BuiltinId::Get, &[result, positions])
    } else {
        result
    };
    annotate_equivalent(module, result, &expected)
}

fn multiply_rows(module: &mut Module, lhs: NodeId, matrix: NodeId, transposed: bool) -> NodeId {
    let rhs = if transposed {
        matrix
    } else {
        graph::call(module, BuiltinId::Transpose, &[matrix])
    };
    graph::call(module, BuiltinId::Mul, &[lhs, rhs])
}

/// Map matrix-vector multiplication with a held matrix as one ordinary
/// matrix product. Row packing below restores the original array layers.
fn lift_matrix_vector_map(
    module: &mut Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
) -> Option<NodeId> {
    let (rows, cols) = tensor::nested_vector(module, node)?;
    let call = graph::expect_call(module, node, BuiltinId::Broadcast)?.clone();
    let (&head, args) = call.args.split_first()?;
    let head = resolve_unpromoted(module, inputs, head)?;
    let function = graph::expect_call(module, head, BuiltinId::Functionof)?;
    let [body] = *function.args else {
        return None;
    };
    let Some(Inputs::Spec(entries)) = function.inputs.as_ref() else {
        return None;
    };
    if entries.len() != 2 || entries[0].1 == entries[1].1 {
        return None;
    }
    let product = graph::expect_call(module, body, BuiltinId::Mul)?;
    let [matrix, vector] = *product.args else {
        return None;
    };
    if !product.named.is_empty() {
        return None;
    }
    let (matrix, transposed) = held_matrix_argument(module, matrix)?;
    let index = |id| {
        let Node::Ref(reference) = module.node(id) else {
            return None;
        };
        entries
            .iter()
            .position(|&(_, target)| target == *reference && target.ns == RefNs::Local)
    };
    let matrix_slot = index(matrix)?;
    let vector_slot = index(vector)?;
    let names: Vec<_> = entries.iter().map(|&(name, _)| name).collect();
    let args = bind_call_args(module, &names, args, &call.named, false)?;
    let vectors = args[vector_slot];
    let (count, inner) = tensor::nested_vector(module, vectors)?;
    if count != rows {
        return None;
    }
    // Component lifting calculates a repeated product once, then broadcasts it.
    if inner.max(cols) <= MAX_EXPLICIT_EVENT_WIDTH
        && let Some(root) = resolve_unpromoted(module, inputs, vectors)
        && graph::expect_call(module, root, BuiltinId::Fill).is_some()
    {
        return None;
    }
    let repeated = args[matrix_slot];
    let Type::Array { shape, .. } = module.type_of(repeated)? else {
        return None;
    };
    if shape.as_ref() != [Dim::Static(1)] && shape.as_ref() != [Dim::Static(rows)] {
        return None;
    }
    let repeated = resolve_unpromoted(module, inputs, repeated)?;
    let matrix = repeated_value(module, repeated, shape)?;
    let matrix_shape = tensor::real_shape(module, matrix)?;
    let expected_matrix = if transposed {
        [inner, cols]
    } else {
        [cols, inner]
    };
    if matrix_shape != expected_matrix.map(Dim::Static) {
        return None;
    }
    let lhs = graph::call(module, BuiltinId::Rowstack, &[vectors]);
    let result = multiply_rows(module, lhs, matrix, transposed);
    let result = pack_rows(module, result, rows);
    let expected = module.type_of(node)?.clone();
    annotate_equivalent(module, result, &expected)
}

pub(super) fn pack_rows(module: &mut Module, matrix: NodeId, rows: u32) -> NodeId {
    let mut entries = Vec::new();
    let index = callback_input(module, "row", &mut entries);
    let body_matrix = callback_input(module, "matrix", &mut entries);
    let all = module.intern("all");
    let all = module.alloc(Node::Const(all));
    let body = graph::call(module, BuiltinId::Get, &[body_matrix, index, all]);
    let function = reify(module, body, entries);
    let rows = tensor::int(module, i64::from(rows));
    let range = graph::call(module, BuiltinId::Zeros, &[rows]);
    let range = graph::call(module, BuiltinId::Indicesof, &[range]);
    let singleton = graph::call(module, BuiltinId::Vector, &[matrix]);
    graph::call(module, BuiltinId::Broadcast, &[function, range, singleton])
}

pub(super) fn packed_rows(module: &Module, node: NodeId) -> Option<NodeId> {
    let (rows, cols) = tensor::nested_vector(module, node)?;
    let call = graph::expect_call(module, node, BuiltinId::Broadcast)?;
    let [head, indices, matrix] = *call.args else {
        return None;
    };
    if !call.named.is_empty() || tensor::numeric_shape(module, indices)? != [Dim::Static(rows)] {
        return None;
    }
    let range = graph::expect_call(module, indices, BuiltinId::Indicesof)?;
    let [range_input] = *range.args else {
        return None;
    };
    if !range.named.is_empty() || tensor::numeric_shape(module, range_input)? != [Dim::Static(rows)]
    {
        return None;
    }
    let function = graph::expect_call(module, head, BuiltinId::Functionof)?;
    let Some(Inputs::Spec(entries)) = function.inputs.as_ref() else {
        return None;
    };
    let ([(_, row), (_, matrix_ref)], [body]) = (entries.as_ref(), function.args.as_ref()) else {
        return None;
    };
    if row.ns != RefNs::Local || matrix_ref.ns != RefNs::Local || row == matrix_ref {
        return None;
    }
    let access = graph::expect_call(module, *body, BuiltinId::Get)?;
    let [body_matrix, body_row, all] = *access.args else {
        return None;
    };
    if !access.named.is_empty()
        || !matches!(module.node(body_matrix), Node::Ref(r) if r == matrix_ref)
        || !matches!(module.node(body_row), Node::Ref(r) if r == row)
        || module.const_ref(all) != Some(ConstRef::Builtin(BuiltinId::All))
    {
        return None;
    }
    let singleton = graph::expect_call(module, matrix, BuiltinId::Vector)?;
    let [matrix] = *singleton.args else {
        return None;
    };
    (singleton.named.is_empty()
        && tensor::real_shape(module, matrix)? == [Dim::Static(rows), Dim::Static(cols)])
    .then_some(matrix)
}

/// Pack one flat column per inner vector component. The callable's body only
/// changes the array layering, which keeps the map visible in FlatPDL.
pub(super) fn pack_vectors(module: &mut Module, columns: &[NodeId]) -> NodeId {
    map_vector(module, columns, None)
}

pub(super) fn map_vector(
    module: &mut Module,
    columns: &[NodeId],
    reduction: Option<BuiltinId>,
) -> NodeId {
    let mut entries = Vec::with_capacity(columns.len());
    let body: Vec<_> = (0..columns.len())
        .map(|i| callback_input(module, &format!("component_{i}"), &mut entries))
        .collect();
    let body = graph::call(module, BuiltinId::Vector, &body);
    let body = reduction.map_or(body, |op| graph::call(module, op, &[body]));
    let function = reify(module, body, entries);
    let args: Vec<_> = std::iter::once(function)
        .chain(columns.iter().copied())
        .collect();
    graph::call(module, BuiltinId::Broadcast, &args)
}

pub(super) fn packed_vectors(module: &Module, node: NodeId) -> Option<&[NodeId]> {
    let (rows, cols) = tensor::nested_vector(module, node)?;
    let args = mapped_vector(module, node, None)?;
    (args.len() == cols as usize
        && args
            .iter()
            .all(|&arg| tensor::real_shape(module, arg) == Some(&[Dim::Static(rows)])))
    .then_some(args)
}

pub(super) fn mapped_vector(
    module: &Module,
    node: NodeId,
    reduction: Option<BuiltinId>,
) -> Option<&[NodeId]> {
    let call = graph::expect_call(module, node, BuiltinId::Broadcast)?;
    if !call.named.is_empty() {
        return None;
    }
    let (&head, args) = call.args.split_first()?;
    let function = graph::expect_call(module, head, BuiltinId::Functionof)?;
    let Some(Inputs::Spec(entries)) = function.inputs.as_ref() else {
        return None;
    };
    let [body] = *function.args else {
        return None;
    };
    let body = if let Some(op) = reduction {
        let [vector] = *graph::expect_call(module, body, op)?.args else {
            return None;
        };
        vector
    } else {
        body
    };
    let vector = graph::expect_call(module, body, BuiltinId::Vector)?;
    (entries.len() == args.len()
        && vector.args.len() == args.len()
        && vector.named.is_empty()
        && vector
            .args
            .iter()
            .zip(entries.iter())
            .all(|(&arg, &(_, target))| {
                target.ns == RefNs::Local
                    && matches!(module.node(arg), Node::Ref(reference) if *reference == target)
            }))
    .then_some(args)
}

pub(super) fn density_operands(module: &Module, node: NodeId) -> Option<graph::DensityOperands> {
    let call = graph::expect_call(module, node, BuiltinId::Broadcast)?;
    graph::mapped_density(module, call)
}

fn matrix_map(op: BuiltinId) -> bool {
    matches!(
        op,
        BuiltinId::Det | BuiltinId::Logabsdet | BuiltinId::LowerCholesky | BuiltinId::Inv
    )
}

fn cumulative(name: BuiltinId) -> bool {
    matches!(
        name,
        BuiltinId::Cumsum | BuiltinId::Cummax | BuiltinId::Cummin
    )
}

/// Specialize small fixed-length vector maps without crossing a reification
/// boundary or assigning one cell's placeholders to another cell.
fn expand_static_cells(
    module: &mut Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
) -> Option<NodeId> {
    // Explicit cells make one copy of the body per lane. Keep this fallback
    // bounded. Larger scalar callbacks can keep the broadcast around their derivative.
    const MAX_EXPLICIT_CELLS: u32 = 32;
    let expected = module.type_of(node)?.clone();
    let length = match tensor::real_shape_of(&expected) {
        Some([Dim::Static(length)]) => *length,
        _ => {
            let ([Dim::Static(n)], _) = tensor::array_of_arrays(&expected)? else {
                return None;
            };
            *n
        }
    };
    if !(1..=MAX_EXPLICIT_CELLS).contains(&length) {
        return None;
    }
    let call = graph::expect_call(module, node, BuiltinId::Broadcast)?.clone();
    let (&head, args) = call.args.split_first()?;
    let head = resolve_unpromoted(module, inputs, head)?;
    let mut cells = Vec::with_capacity(length as usize);
    if module.const_ref(head) == Some(ConstRef::Builtin(BuiltinId::BuiltinLogdensityof)) {
        let [tag, params, observation] = *args else {
            return None;
        };
        if module.const_ref(tag) != Some(ConstRef::Builtin(BuiltinId::Dist(DistId::MvNormal))) {
            return None;
        }
        let params = resolve_unpromoted(module, inputs, params)?;
        let record = graph::expect_call(module, params, BuiltinId::Broadcast)?;
        let [f] = *record.args else { return None };
        if module.const_ref(f) != Some(ConstRef::Builtin(BuiltinId::Record)) {
            return None;
        }
        let fields = record.named.clone();
        for index in 0..length {
            let params = fields
                .iter()
                .map(|field| {
                    Some((
                        field.name,
                        pick_cell(module, inputs, field.value, index, length)?,
                    ))
                })
                .collect::<Option<Vec<_>>>()?;
            let row = graph::build_record(module, &params);
            let value = pick_cell(module, inputs, observation, index, length)?;
            cells.push(graph::call(
                module,
                BuiltinId::BuiltinLogdensityof,
                &[tag, row, value],
            ));
        }
    } else if let Some(ConstRef::Builtin(op)) = module.const_ref(head) {
        let [operand] = *args else {
            return None;
        };
        let matrix_cells = matrix_map(op)
            && module
                .type_of(operand)
                .is_some_and(|ty| tensor::vector_of_arrays(ty).is_some());
        if (!cumulative(op) && !matrix_cells) || !call.named.is_empty() {
            return None;
        }
        for index in 0..length {
            let cell = pick_cell(module, inputs, operand, index, length)?;
            cells.push(graph::call(module, op, &[cell]));
        }
    } else {
        let Broadcast {
            body,
            entries,
            operands,
        } = Broadcast::read(module, inputs, node)?;
        for index in 0..length {
            let mut scope = Scope::new(module, inputs);
            for ((_, reference), &value) in entries.iter().zip(&operands) {
                let value = pick_cell(scope.module, inputs, value, index, length)?;
                scope
                    .bound
                    .push((*reference, Operand::Scalar(Cell::scalar(value))));
            }
            scope.depends(body, 0)?;
            cells.push(scope.instantiate(body)?);
        }
    }
    let result = graph::call(module, BuiltinId::Vector, &cells);
    annotate_equivalent(module, result, &expected)
}

fn pick_cell(
    module: &mut Module,
    inputs: &HashSet<BindingId>,
    value: NodeId,
    index: u32,
    length: u32,
) -> Option<NodeId> {
    let extent = match module.type_of(value)? {
        Type::Array { shape, .. } => match shape.as_ref() {
            [Dim::Static(extent)] if *extent == length || *extent == 1 => *extent,
            _ => return None,
        },
        ty if scalar(ty) => return Some(value),
        _ => return None,
    };
    let index = if extent == 1 { 0 } else { index };
    if let Some(resolved) = resolve_unpromoted(module, inputs, value)
        && let Some(vector) = graph::expect_call(module, resolved, BuiltinId::Vector)
    {
        return vector.args.get(index as usize).copied();
    }
    let position = tensor::int(module, i64::from(index) + 1);
    Some(graph::call(module, BuiltinId::Get, &[value, position]))
}

/// Scalar kernels whose operation has the same meaning in base broadcast.
fn pointwise(name: BuiltinId) -> bool {
    matches!(
        name,
        BuiltinId::Abs
            | BuiltinId::Add
            | BuiltinId::Divide
            | BuiltinId::Gt
            | BuiltinId::Ge
            | BuiltinId::Lt
            | BuiltinId::Le
            | BuiltinId::Unequal
            | BuiltinId::Inv
            | BuiltinId::Isnan
            | BuiltinId::Isinf
            | BuiltinId::Atan
            | BuiltinId::Atan2
            | BuiltinId::Invprobit
            | BuiltinId::Probit
            | BuiltinId::Ceil
            | BuiltinId::Cos
            | BuiltinId::Div
            | BuiltinId::Equal
            | BuiltinId::Exp
            | BuiltinId::Expm1
            | BuiltinId::Floor
            | BuiltinId::Ifelse
            | BuiltinId::Invlogit
            | BuiltinId::Isfinite
            | BuiltinId::Iszero
            | BuiltinId::Land
            | BuiltinId::Lnot
            | BuiltinId::Log
            | BuiltinId::Log1p
            | BuiltinId::Log1mexp
            | BuiltinId::Logaddexp
            | BuiltinId::Logit
            | BuiltinId::Lor
            | BuiltinId::Max
            | BuiltinId::Min
            | BuiltinId::Mul
            | BuiltinId::Neg
            | BuiltinId::Pow
            | BuiltinId::Sin
            | BuiltinId::Softplus
            | BuiltinId::Sqrt
            | BuiltinId::Sub
            | BuiltinId::Tan
            | BuiltinId::Tanh
    )
}

fn joined_shape(cells: &[Cell]) -> Option<Vec<Dim>> {
    cells
        .iter()
        .try_fold(Vec::new(), |shape, cell| join(&shape, &cell.shape))
}

fn join(left: &[Dim], right: &[Dim]) -> Option<Vec<Dim>> {
    if left.is_empty() || right.is_empty() {
        return Some(if left.is_empty() { right } else { left }.to_vec());
    }
    if left.len() != right.len() {
        return None;
    }
    left.iter()
        .zip(right)
        .map(|(&left, &right)| match (left, right) {
            (left, right) if left == right => Some(left),
            (Dim::Static(1), dim) | (dim, Dim::Static(1)) => Some(dim),
            (Dim::Dynamic, _) | (_, Dim::Dynamic) => Some(Dim::Dynamic),
            _ => None,
        })
        .collect()
}

fn expand(module: &mut Module, cell: Cell, shape: &[Dim], elem: &Type) -> Option<Cell> {
    if cell.shape == shape {
        return Some(cell);
    }
    if join(&cell.shape, shape)? != shape {
        return None;
    }
    let dims: Vec<_> = shape
        .iter()
        .map(|dim| match dim {
            Dim::Static(n) => Some(tensor::int(module, i64::from(*n))),
            Dim::Dynamic => None,
        })
        .collect::<Option<_>>()?;
    let size = graph::call(module, BuiltinId::Vector, &dims);
    let zero = match elem {
        Type::Scalar(ScalarType::Real) => Scalar::Real(0.0),
        Type::Scalar(ScalarType::Integer) => Scalar::Int(0),
        Type::Scalar(ScalarType::Boolean) => Scalar::Bool(false),
        _ => return None,
    };
    let zero = module.alloc(Node::Lit(zero));
    let frame = graph::call(module, BuiltinId::Fill, &[zero, size]);
    let yes = module.alloc(Node::Lit(Scalar::Bool(true)));
    let value = tensor::broadcast(module, BuiltinId::Ifelse, &[yes, cell.value, frame]);
    Some(Cell {
        value,
        shape: shape.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_rows_keep_order_and_multiplicity_with_either_index_storage() {
        let mut m = flatppl_syntax::parse("ids = [2,0,2,4,0]").unwrap();
        let name = m.intern("ids");
        let ids = m.binding(m.binding_by_name(name).unwrap()).rhs;
        let expected = (vec![2, 0, 4], vec![1, 2, 1, 3, 2]);
        assert_eq!(distinct_rows(&m, ids).unwrap(), expected);
        assert_eq!(m.pack_literal_vectors(), 1);
        assert_eq!(distinct_rows(&m, ids).unwrap(), expected);
    }
}
