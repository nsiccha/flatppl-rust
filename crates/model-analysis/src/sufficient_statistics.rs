//! Portable likelihood reductions and an explicit data-preparation boundary.
//!
//! Summary bindings are ordinary FlatPDL expressions. Backends may bake them,
//! place them in a setup block, or compile the two modules returned here.

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
};

use flatppl_core::{
    Binding, Call, CallHead, Dim, Idx, Inputs, Module, Node, NodeId, Packed, Ref, RefNs, Scalar,
    ScalarType, Symbol, Type, ValueSet,
};
use flatppl_core::{BuiltinId, ConstRef};

use flatppl_core::{graph, query};

use crate::RealPrecision;

pub(crate) mod categorical;
pub use categorical::repeated_pairs;
mod circular;
mod common;
mod correlation;
mod events;
mod exponential_family;
mod finite_sums;
mod fixed_qr;
mod grouped;
mod grouped_counts;
mod grouped_moments;
mod grouped_poisson;
mod grouped_positive;
mod grouped_predictors;
mod histogram;
mod logistic;
mod mergeable;
mod metric;
mod multivariate;
mod packing;
mod poisson;
mod regression;
mod repeated;
mod report;
mod runtime_partition;
mod scalar;
mod separable;
mod sorted;
mod structural;
mod vectorize;
use flatppl_core::graph::{build_call, build_record};
pub use mergeable::prepare_mergeable_likelihood;
pub use metric::{
    GaussianProjection, gaussian_blocks, gaussian_projection, geometric_projection,
    likelihood_projection,
};
pub use poisson::browser_poisson_rates;
pub use regression::browser_gaussian_regression;
pub use report::{GroupPartition, ReductionDecision, ReductionOutcome, ReductionReport};
pub use structural::{IidNormalPlan, plan_iid_normal};

const NORMAL_FINITE: &str = "all_finite";
const PREFIX: &str = "__likelihood_summary_";

/// Statistics already bound by earlier reductions in this module.
pub(crate) fn summary_bindings(m: &Module) -> impl Iterator<Item = (Symbol, NodeId)> + '_ {
    m.bindings()
        .filter(|(_, b)| b.synthetic && m.resolve(b.name).starts_with(PREFIX))
        .map(|(_, b)| (b.name, b.rhs))
}

/// Give a portable statistic a collision-free binding for explicit data preparation.
pub(crate) fn bind_summary(m: &mut Module, rhs: NodeId, serial: &mut usize) -> (Symbol, NodeId) {
    let name = loop {
        let name = m.intern(&format!("{PREFIX}{serial}"));
        *serial += 1;
        if m.binding_by_name(name).is_none() {
            break name;
        }
    };
    m.add_binding(Binding {
        name,
        rhs,
        doc: None,
        public: false,
        synthetic: true,
    });
    (name, local_ref(m, name))
}

/// Two ordinary deterministic queries. Run `preparation` once per data binding,
/// then pass its results to the appended `score` inputs in `summaries` order.
/// Raw data used outside reduced factors remains an input of `score`.
#[derive(Debug)]
pub struct PreparedLikelihood {
    pub preparation: Module,
    pub score: Module,
    pub summaries: Vec<String>,
    shared_normal_scale: HashMap<NodeId, NodeId>,
}

impl PreparedLikelihood {
    /// The same explicit score inputs and preparation, using one adjoint for
    /// the two grouped Normal quadratics when the scoring target benefits.
    pub fn shared_normal_scale_score(&self) -> Option<Module> {
        if self.shared_normal_scale.is_empty() {
            return None;
        }
        fn replace(m: &mut Module, id: NodeId, changed: &mut HashMap<NodeId, NodeId>) -> NodeId {
            if let Some(&replacement) = changed.get(&id) {
                return replacement;
            }
            let children = m.node(id).children();
            let rewritten: Vec<_> = children.iter().map(|&n| replace(m, n, changed)).collect();
            let replacement = if children == rewritten {
                id
            } else {
                graph::rebuild_with_children(m, id, &rewritten)
            };
            changed.insert(id, replacement);
            replacement
        }
        let mut score = self.score.clone();
        let mut changed = self.shared_normal_scale.clone();
        let bindings: Vec<_> = score.bindings().map(|(id, b)| (id, b.rhs)).collect();
        for (id, rhs) in bindings {
            let rhs = replace(&mut score, rhs, &mut changed);
            score.set_binding_rhs(id, rhs);
        }
        Some(score)
    }
}

/// A likelihood preparation failure at the output of the supplied query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparationError {
    pub node: NodeId,
    pub reason: String,
}

impl std::fmt::Display for PreparationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for PreparationError {}

/// Portable data-preparation layout controls.
#[derive(Clone, Copy, Debug)]
pub struct PreparationOptions {
    /// Combine same-type scalar summaries into vector inputs. No scalar casts.
    pub pack_summaries: bool,
}

impl Default for PreparationOptions {
    fn default() -> Self {
        Self {
            pack_summaries: true,
        }
    }
}

#[derive(Clone)]
enum Expr {
    Node(NodeId),
    Number(f64),
    Integer(i64),
    Constant(&'static str),
    Call(&'static str, Vec<Expr>),
    Map(&'static str, Vec<Expr>),
    Local,
    Next,
    Held(usize),
    Text(&'static str),
    Cells(Box<Expr>, Box<Expr>, Vec<Expr>),
    Scan(Box<Expr>, Box<Expr>, Box<Expr>),
}

fn op(name: &'static str, args: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::Call(name, args.into_iter().collect())
}

fn map(name: &'static str, args: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::Map(name, args.into_iter().collect())
}

fn num(x: f64) -> Expr {
    Expr::Number(x)
}

fn positive_in_both_precisions(x: f64) -> bool {
    x > 0.0 && x.is_finite() && (x as f32) > 0.0 && (x as f32).is_finite()
}

fn interior_in_both_precisions(x: f64) -> bool {
    positive_in_both_precisions(x) && x < 1.0 && (x as f32) < 1.0
}

fn relative_log(x: Expr, center: Expr) -> Expr {
    let relative = map(
        "divide",
        [map("sub", [x.clone(), center.clone()]), center.clone()],
    );
    let near = map("lt", [map("abs", [relative.clone()]), num(0.5)]);
    let safe = map("ifelse", [near.clone(), relative, num(0.0)]);
    map(
        "ifelse",
        [
            near,
            map("log1p", [safe]),
            map("sub", [map("log", [x]), map("log", [center])]),
        ],
    )
}

fn complement_relative_log(x: Expr, center: Expr) -> Expr {
    let relative = map(
        "divide",
        [
            map("sub", [center.clone(), x.clone()]),
            op("sub", [num(1.0), center.clone()]),
        ],
    );
    let near = map("lt", [map("abs", [relative.clone()]), num(0.5)]);
    let safe = map("ifelse", [near.clone(), relative, num(0.0)]);
    map(
        "ifelse",
        [
            near,
            map("log1p", [safe]),
            map(
                "sub",
                [
                    map("log1p", [map("neg", [x])]),
                    op("log1p", [op("neg", [center])]),
                ],
            ),
        ],
    )
}

fn materialize(m: &mut Module, expr: Expr) -> NodeId {
    match expr {
        Expr::Node(id) => id,
        Expr::Number(x) => m.alloc(Node::Lit(Scalar::Real(x))),
        Expr::Integer(x) => m.alloc(Node::Lit(Scalar::Int(x))),
        Expr::Constant(name) => {
            let name = m.intern(name);
            m.alloc(Node::Const(name))
        }
        Expr::Map(name, args) => {
            let head = m.intern(name);
            let head = m.alloc(Node::Const(head));
            let mut operands = vec![head];
            operands.extend(args.into_iter().map(|x| materialize(m, x)));
            build_call(m, "broadcast", &operands)
        }
        Expr::Call("vector", args) => {
            // Repeated cells in a generated vector can share a literal node.
            let mut integers = HashMap::new();
            let mut reals = HashMap::new();
            let cells = args
                .into_iter()
                .map(|cell| match cell {
                    Expr::Integer(x) => *integers.entry(x).or_insert_with(|| materialize(m, cell)),
                    Expr::Number(x) => *reals
                        .entry(x.to_bits())
                        .or_insert_with(|| materialize(m, cell)),
                    _ => materialize(m, cell),
                })
                .collect::<Vec<_>>();
            build_call(m, "vector", &cells)
        }
        Expr::Call(name, args) => {
            let args: Vec<_> = args.into_iter().map(|x| materialize(m, x)).collect();
            build_call(m, name, &args)
        }
        Expr::Local => {
            let name = m.intern("_likelihood_cell_");
            m.alloc(Node::Ref(Ref {
                ns: RefNs::Local,
                name,
            }))
        }
        Expr::Next => {
            let name = m.intern("_likelihood_next_");
            m.alloc(Node::Ref(Ref {
                ns: RefNs::Local,
                name,
            }))
        }
        Expr::Held(index) => {
            let name = m.intern(&format!("_likelihood_held_{index}_"));
            m.alloc(Node::Ref(Ref {
                ns: RefNs::Local,
                name,
            }))
        }
        Expr::Text(text) => m.alloc(Node::Lit(Scalar::Str(text.into()))),
        Expr::Scan(body, initial, data) => {
            let body = materialize(m, *body);
            let inputs = [
                ("likelihood_cell", "_likelihood_cell_"),
                ("likelihood_next", "_likelihood_next_"),
            ]
            .into_iter()
            .map(|(name, local)| {
                let name = m.intern(name);
                let local = m.intern(local);
                (
                    name,
                    Ref {
                        ns: RefNs::Local,
                        name: local,
                    },
                )
            })
            .collect::<Vec<_>>();
            let head = flatppl_core::BuiltinId::Functionof;
            let function = m.alloc(Node::Call(Call {
                head: CallHead::Builtin(head),
                args: vec![body].into(),
                named: vec![].into(),
                inputs: Some(Inputs::Spec(inputs.into())),
            }));
            let initial = materialize(m, *initial);
            let data = materialize(m, *data);
            build_call(m, "scan", &[function, initial, data])
        }
        Expr::Cells(body, data, held) => {
            let body = materialize(m, *body);
            let name = m.intern("likelihood_cell");
            let local = m.intern("_likelihood_cell_");
            let mut inputs = vec![(
                name,
                Ref {
                    ns: RefNs::Local,
                    name: local,
                },
            )];
            for index in 0..held.len() {
                let name = m.intern(&format!("likelihood_held_{index}"));
                let local = m.intern(&format!("_likelihood_held_{index}_"));
                inputs.push((
                    name,
                    Ref {
                        ns: RefNs::Local,
                        name: local,
                    },
                ));
            }
            let head = flatppl_core::BuiltinId::Functionof;
            let function = m.alloc(Node::Call(Call {
                head: CallHead::Builtin(head),
                args: vec![body].into(),
                named: vec![].into(),
                inputs: Some(Inputs::Spec(inputs.into())),
            }));
            let data = materialize(m, *data);
            let mut operands = vec![function, data];
            operands.extend(held.into_iter().map(|value| materialize(m, value)));
            build_call(m, "broadcast", &operands)
        }
    }
}

pub(crate) fn local_ref(m: &mut Module, name: Symbol) -> NodeId {
    m.alloc(Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }))
}

fn binding(m: &Module, name: &str) -> Option<NodeId> {
    m.bindings()
        .find(|(_, b)| m.resolve(b.name) == name)
        .map(|(_, b)| b.rhs)
}

fn call<'a>(m: &'a Module, id: NodeId, name: &str) -> Option<&'a Call> {
    match m.node(id) {
        Node::Call(c) if matches!(c.head, CallHead::Builtin(h) if m.resolve(h) == name) => Some(c),
        _ => None,
    }
}

/// The cells of a fixed vector in either spelling: the element nodes of a `vector`
/// call, or a packed buffer, whose cells have no nodes.
enum Cells {
    Nodes(Vec<NodeId>),
    Packed(Packed),
}

impl Cells {
    fn of(m: &Module, id: NodeId) -> Option<Self> {
        match m.node(id) {
            Node::Packed(p) => Some(Self::Packed(p.clone())),
            _ => call(m, id, "vector").map(|c| Self::Nodes(c.args.to_vec())),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Nodes(nodes) => nodes.len(),
            Self::Packed(p) => p.len(),
        }
    }
}

/// The packed cells at `rows` as a new literal vector, promoted for a `real` column
/// as `real(cell)` would be.
fn select_packed(m: &mut Module, cells: &Packed, rows: &[usize], real: bool) -> Option<NodeId> {
    let cells = cells.select(rows.iter().copied())?;
    let cells = if real {
        Packed::Real(cells.reals())
    } else {
        cells
    };
    Some(m.alloc_packed(cells))
}

fn resolve(m: &Module, mut id: NodeId, boundary: &HashSet<Symbol>) -> NodeId {
    let mut seen = HashSet::new();
    while let Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }) = m.node(id)
    {
        if boundary.contains(name) || !seen.insert(id) {
            break;
        }
        let Some(bid) = m.binding_by_name(*name) else {
            break;
        };
        id = m.binding(bid).rhs;
    }
    id
}

fn selected_component(m: &Module, id: NodeId, inputs: &HashSet<Symbol>) -> Option<NodeId> {
    let (base, part) = query::component(m, id)?;
    let Node::Call(call) = m.node(resolve(m, base, inputs)) else {
        return None;
    };
    match (call.head, part) {
        (
            CallHead::Builtin(BuiltinId::Record | BuiltinId::Table),
            query::Component::Field(name),
        ) => call
            .named
            .iter()
            .find(|field| m.resolve(field.name) == name)
            .map(|field| field.value),
        (CallHead::Builtin(BuiltinId::Tuple), query::Component::Index(index)) => {
            call.args.get(index).copied()
        }
        _ => None,
    }
}

/// Resolve a field of a constructed record or table, including nested projections.
/// A promoted record or field stays live even when its source RHS is literal.
pub(crate) fn resolve_record_field(m: &Module, id: NodeId, boundary: &HashSet<Symbol>) -> NodeId {
    let root = resolve(m, id, boundary);
    let mut current = root;
    let mut fields = Vec::new();
    let mut seen = HashSet::new();
    loop {
        if let Some(get) = call(m, current, "get")
            && let [record, key] = *get.args
            && let Node::Lit(Scalar::Str(field)) = m.node(key)
        {
            if !seen.insert(current) {
                return root;
            }
            fields.push(field.as_ref());
            current = resolve(m, record, boundary);
            continue;
        }
        let Some(name) = fields.pop() else {
            return current;
        };
        // table(record(...)) exposes the original columns without copying them.
        if let Some(table) = call(m, current, "table")
            && let [record] = *table.args
            && table.named.is_empty()
        {
            fields.push(name);
            if !seen.insert(current) {
                return root;
            }
            current = resolve(m, record, boundary);
            continue;
        }
        let Some(field) = call(m, current, "record")
            .or_else(|| call(m, current, "table"))
            .and_then(|record| record.named.iter().find(|arg| m.resolve(arg.name) == name))
        else {
            return root;
        };
        current = resolve(m, field.value, boundary);
    }
}

fn signature(m: &Module, name: &str) -> Vec<NodeId> {
    binding(m, name)
        .map(|id| call(m, id, "tuple").map_or_else(|| vec![id], |c| c.args.to_vec()))
        .unwrap_or_default()
}

/// The operator and its operands for either a direct call or a broadcast.
fn operation(m: &Module, id: NodeId) -> Option<(&str, &[NodeId])> {
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    let CallHead::Builtin(head) = c.head else {
        return None;
    };
    let name = m.resolve(head);
    if name == "broadcast" {
        let (head, args) = c.args.split_first()?;
        let Node::Const(head) = m.node(*head) else {
            return None;
        };
        Some((m.resolve(*head), args))
    } else {
        Some((name, &c.args))
    }
}

fn set_signature(m: &mut Module, name: &str, values: &[NodeId]) {
    let rhs = match values {
        [only] => *only,
        _ => build_call(m, "tuple", values),
    };
    let symbol = m.intern(name);
    if let Some(bid) = m.binding_by_name(symbol) {
        m.set_binding_rhs(bid, rhs);
    } else {
        m.add_binding(Binding {
            name: symbol,
            rhs,
            doc: None,
            public: true,
            synthetic: false,
        });
    }
}

/// Does this graph depend only on the allowed ABI inputs and fixed values?
/// ABI boundaries override the source RHS, even for promoted fixed bindings.
pub(crate) fn data_only(
    m: &Module,
    root: NodeId,
    allowed: &HashSet<Symbol>,
    boundary: &HashSet<Symbol>,
) -> bool {
    data_only_cached(m, root, allowed, boundary, &mut HashMap::new())
}

// An axis is bound inside its aggregate only. A proof for X[.n, .k]
// in that context cannot establish that the same cell is a fixed scalar.
type ProofKey = (NodeId, Vec<Symbol>, bool);
pub(crate) type ProofCache = HashMap<ProofKey, bool>;

pub(crate) fn data_only_cached(
    m: &Module,
    root: NodeId,
    allowed: &HashSet<Symbol>,
    boundary: &HashSet<Symbol>,
    cache: &mut ProofCache,
) -> bool {
    let root = (root, Vec::<Symbol>::new(), false);
    let mut pending = vec![(root.clone(), None::<Vec<ProofKey>>)];
    let mut visiting = HashSet::new();
    while let Some((key @ (id, _, in_aggregate), children)) = pending.pop() {
        if cache.contains_key(&key) {
            continue;
        }
        if let Some(children) = children {
            cache.insert(
                key.clone(),
                children.iter().all(|child| cache.get(child) == Some(&true)),
            );
            visiting.remove(&key);
            continue;
        }
        if !visiting.insert(key.clone()) {
            cache.insert(key, false);
            continue;
        }
        let locals = &key.1;
        let children = match m.node(id) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => {
                if boundary.contains(name) {
                    if !allowed.contains(name) {
                        cache.insert(key, false);
                        continue;
                    }
                    vec![]
                } else if let Some(bid) = m.binding_by_name(*name) {
                    vec![(m.binding(bid).rhs, locals.clone(), false)]
                } else {
                    cache.insert(key, false);
                    continue;
                }
            }
            Node::Ref(Ref {
                ns: RefNs::Local,
                name,
            }) if locals.contains(name) => vec![],
            Node::Axis(_) if in_aggregate => vec![],
            // A baked data vector needs no per-literal dependency entries.
            Node::Call(c)
                if matches!(c.head,CallHead::Builtin(h) if m.resolve(h)=="vector")
                    && c.named.is_empty()
                    && c.inputs.is_none()
                    && c.args.iter().all(|&x| matches!(m.node(x), Node::Lit(_))) =>
            {
                vec![]
            }
            Node::Call(c) if c.head == CallHead::Builtin(BuiltinId::Aggregate) => c
                .args
                .iter()
                .map(|&child| (child, locals.clone(), true))
                .collect(),
            // A standard linear algebra function has no runtime captures.
            // Its explicit arguments still pass through the dependency check.
            Node::Ref(Ref {
                ns: RefNs::Module(_),
                ..
            }) if matches!(
                graph::callee_member(m, id),
                Some(flatppl_core::MemberId::ExtLinearAlgebra(_))
            ) =>
            {
                vec![]
            }
            Node::Ref(_) | Node::Axis(_) | Node::Hole => {
                cache.insert(key, false);
                continue;
            }
            Node::Call(c) if c.inputs.is_some() => {
                let (CallHead::Builtin(head), Some(Inputs::Spec(inputs))) = (&c.head, &c.inputs)
                else {
                    cache.insert(key, false);
                    continue;
                };
                if m.resolve(*head) != "functionof" {
                    cache.insert(key, false);
                    continue;
                }
                let mut bound = locals.clone();
                bound.extend(inputs.iter().map(|(_, r)| r.name));
                c.args
                    .iter()
                    .map(|&child| (child, bound.clone(), false))
                    .collect()
            }
            Node::Call(c) if matches!(c.head, CallHead::Builtin(h) if matches!(m.resolve(h), "elementof" | "draw" | "builtin_sample")) =>
            {
                cache.insert(key, false);
                continue;
            }
            node => node
                .children()
                .into_iter()
                .map(|child| (child, locals.clone(), in_aggregate))
                .collect(),
        };
        pending.push((key, Some(children.clone())));
        pending.extend(children.into_iter().map(|child| (child, None)));
    }
    cache.get(&root) == Some(&true)
}

struct Factor {
    constructor: Symbol,
    parameters: Vec<(Symbol, NodeId)>,
    observed: NodeId,
}

fn per_cell(m: &Module, id: NodeId, boundary: &HashSet<Symbol>) -> Option<Factor> {
    per_cell_inner(m, id, boundary, false)
}

fn per_cell_with_invariants(m: &Module, id: NodeId, boundary: &HashSet<Symbol>) -> Option<Factor> {
    per_cell_inner(m, id, boundary, true)
}

fn per_cell_inner(
    m: &Module,
    id: NodeId,
    boundary: &HashSet<Symbol>,
    scalar_captures: bool,
) -> Option<Factor> {
    let sum = call(m, id, "sum")?;
    let [arg] = *sum.args else { return None };
    let factor = broadcast_factor(m, arg, boundary, scalar_captures, |_, _| None)?;
    // An additional operand can repeat a singleton observation. Only
    // collapse rows when each observation contributes exactly once.
    if let (
        Some(Type::Array { shape: rows, .. }),
        Some(Type::Array {
            shape: observed, ..
        }),
    ) = (m.type_of(arg), m.type_of(factor.observed))
        && rows != observed
    {
        return None;
    }
    Some(factor)
}

fn broadcast_factor(
    m: &Module,
    arg: NodeId,
    boundary: &HashSet<Symbol>,
    scalar_captures: bool,
    mut lift: impl FnMut(NodeId, &dyn Fn(NodeId) -> Option<NodeId>) -> Option<NodeId>,
) -> Option<Factor> {
    let broadcast = call(m, resolve(m, arg, boundary), "broadcast")?;
    let args = broadcast.args.as_ref();
    if let [head, kernel, input, observed] = args
        && m.const_ref(*head) == Some(ConstRef::Builtin(BuiltinId::BuiltinLogdensityof))
        && let Node::Const(constructor) = m.node(*kernel)
        && let Some(record) = call(m, resolve(m, *input, boundary), "broadcast")
        && matches!(record.args.as_ref(), [head] if m.const_ref(*head) == Some(ConstRef::Builtin(BuiltinId::Record)))
    {
        return Some(Factor {
            constructor: *constructor,
            parameters: record.named.iter().map(|a| (a.name, a.value)).collect(),
            observed: *observed,
        });
    }
    let (head, operands) = args.split_first()?;
    let function = call(m, resolve(m, *head, boundary), "functionof")?;
    let (Some(Inputs::Spec(inputs)), [body]) = (&function.inputs, function.args.as_ref()) else {
        return None;
    };
    if inputs.len() != operands.len() {
        return None;
    }
    let operand = |id| {
        let Node::Ref(r) = m.node(id) else {
            return None;
        };
        inputs
            .iter()
            .position(|(_, input)| input == r)
            .map(|at| operands[at])
    };
    let mut parameter = |id| {
        operand(id)
            .or_else(|| {
                (scalar_captures
                    && matches!(m.type_of(id), Some(Type::Scalar(_)))
                    && data_only(m, id, boundary, boundary))
                .then_some(id)
            })
            .or_else(|| lift(id, &operand))
    };
    // Broadcasting both the constructor and its density can leave a
    // one-cell inner sum. Only scalar outer cells can erase that axis.
    if scalar_captures && let Some(sum) = call(m, *body, "sum") {
        let nested = call(m, resolve(m, *sum.args.first()?, boundary), "broadcast")?;
        // Even an unused argument can supply the iteration axis.
        for &arg in nested.args.get(1..)? {
            match m.type_of(parameter(arg)?)? {
                Type::Scalar(_) => {}
                Type::Array { elem, .. } if matches!(**elem, Type::Scalar(_)) => {}
                _ => return None,
            }
        }
        let inner = per_cell(m, *body, boundary)?;
        let observed = operand(inner.observed)?;
        let parameters = inner
            .parameters
            .into_iter()
            .map(|(name, id)| Some((name, parameter(id)?)))
            .collect::<Option<_>>()?;
        return Some(Factor {
            constructor: inner.constructor,
            parameters,
            observed,
        });
    }
    let body = call(m, *body, "builtin_logdensityof")?;
    let [kernel, record, point] = *body.args else {
        return None;
    };
    let Node::Const(constructor) = m.node(kernel) else {
        return None;
    };
    let record = call(m, record, "record")?;
    let parameters = record
        .named
        .iter()
        .map(|a| Some((a.name, parameter(a.value)?)))
        .collect::<Option<Vec<_>>>()?;
    Some(Factor {
        constructor: *constructor,
        parameters,
        observed: operand(point)?,
    })
}

#[derive(Clone)]
struct Reducer {
    preparing: bool,
    browser_checks: Vec<Expr>,
    precision: RealPrecision,
    boundary: HashSet<Symbol>,
    allowed: HashSet<Symbol>,
    summaries: Vec<Symbol>,
    common: common::CommonInputs,
    cache: HashMap<(Vec<DataKey>, &'static str), NodeId>,
    count: usize,
    next_serial: usize,
    data_proofs: RefCell<ProofCache>,
    fixed_proofs: RefCell<ProofCache>,
    report: Option<ReductionReport>,
    binding: String,
    policy: ReductionPolicy,
    shared_normal_scale: HashMap<NodeId, NodeId>,
    rule: Option<(&'static str, Option<GroupPartition>)>,
    fallback: &'static str,
    /// A parameter has the gather shape, so grouping's reason outranks later families'.
    grouped_claim: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReductionPolicy {
    Disabled,
    Mergeable,
    Portable,
    BrowserRegression,
    BeforeAd,
    DeferNormalScale,
    SharedNormalScale,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum DataKey {
    Input(Symbol),
    Node(NodeId),
    Integer(i64),
}

impl Reducer {
    fn new(
        boundary: HashSet<Symbol>,
        allowed: HashSet<Symbol>,
        precision: Option<RealPrecision>,
    ) -> Self {
        Self {
            preparing: precision.is_some(),
            browser_checks: vec![],
            precision: precision.unwrap_or(RealPrecision::F32),
            boundary,
            allowed,
            summaries: Vec::new(),
            common: common::CommonInputs::default(),
            cache: HashMap::new(),
            count: 0,
            next_serial: 0,
            data_proofs: RefCell::default(),
            fixed_proofs: RefCell::default(),
            report: None,
            binding: String::new(),
            policy: ReductionPolicy::Portable,
            shared_normal_scale: HashMap::new(),
            rule: None,
            fallback: "",
            grouped_claim: false,
        }
    }

    fn data_key(&self, m: &Module, id: NodeId) -> DataKey {
        let id = resolve(m, id, &self.boundary);
        match m.node(id) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) if self.boundary.contains(name) => DataKey::Input(
                m.alias_target(*name)
                    .map_or(*name, |bid| m.binding(bid).name),
            ),
            Node::Lit(Scalar::Int(value)) => DataKey::Integer(*value),
            _ => DataKey::Node(id),
        }
    }

    fn data_only(&self, m: &Module, id: NodeId) -> bool {
        data_only_cached(
            m,
            id,
            &self.allowed,
            &self.boundary,
            &mut self.data_proofs.borrow_mut(),
        )
    }

    fn fixed(&self, m: &Module, id: NodeId) -> bool {
        data_only_cached(
            m,
            id,
            &HashSet::new(),
            &self.boundary,
            &mut self.fixed_proofs.borrow_mut(),
        )
    }
    fn summary(&mut self, m: &mut Module, data: NodeId, kind: &'static str, expr: Expr) -> Expr {
        self.summary_for(m, &[data], kind, expr)
    }

    fn summary_for(
        &mut self,
        m: &mut Module,
        data: &[NodeId],
        kind: &'static str,
        expr: Expr,
    ) -> Expr {
        let key = data
            .iter()
            .map(|&data| match self.data_key(m, data) {
                DataKey::Node(id) if self.preparing => {
                    DataKey::Node(self.common.representative(m, id))
                }
                key => key,
            })
            .collect::<Vec<_>>();
        if let Some(&id) = self.cache.get(&(key.clone(), kind)) {
            return Expr::Node(id);
        }
        let rhs = materialize(m, expr);
        let (name, id) = bind_summary(m, rhs, &mut self.next_serial);
        self.summaries.push(name);
        self.cache.insert((key, kind), id);
        Expr::Node(id)
    }

    fn scalar(&self, m: &Module, id: NodeId) -> Option<NodeId> {
        let resolved = resolve(m, id, &self.boundary);
        if let Some(vector) = call(m, resolved, "vector")
            && let [only] = *vector.args
        {
            return Some(only);
        }
        matches!(
            m.type_of(id).or_else(|| m.type_of(resolved)),
            Some(Type::Scalar(_))
        )
        .then_some(id)
    }

    fn anchor(
        &self,
        m: &mut Module,
        f: &Factor,
        parameters: &[(Symbol, NodeId)],
        point: Expr,
    ) -> Expr {
        let kernel = m.alloc(Node::Const(f.constructor));
        let record = build_record(m, parameters);
        op(
            "builtin_logdensityof",
            [Expr::Node(kernel), Expr::Node(record), point],
        )
    }

    fn browser(&self) -> bool {
        self.policy == ReductionPolicy::BrowserRegression
    }

    fn reduce(&mut self, m: &mut Module, id: NodeId) -> Option<NodeId> {
        if self.policy == ReductionPolicy::Mergeable {
            return mergeable::reduce(self, m, id);
        }
        if self.browser() {
            return self.reduce_regression(m, id);
        }
        if self.policy == ReductionPolicy::BeforeAd {
            let factor = per_cell(m, id, &self.boundary)?;
            let score = match m.resolve(factor.constructor) {
                "Binomial" => repeated::binomial(self, m, id, &factor)?,
                _ => categorical::selected(self, m, id, &factor)?,
            };
            self.count += 1;
            return Some(materialize(m, score));
        }
        if let Some(result) = finite_sums::reduce(self, m, id) {
            self.rule = Some(("finite sum", None));
            self.count += 1;
            return Some(materialize(m, result));
        }
        if let Some(result) = sorted::reduce(self, m, id) {
            self.rule = Some(("sorted Laplace distances", None));
            self.count += 1;
            return Some(materialize(m, result));
        }
        if let Some(result) = grouped::reduce(self, m, id) {
            return Some(result);
        }
        if let Some(result) = grouped_moments::reduce(self, m, id) {
            return Some(result);
        }
        if let Some(result) = grouped_positive::reduce(self, m, id) {
            return Some(result);
        }
        if let Some(result) = grouped_counts::reduce(self, m, id) {
            return Some(result);
        }
        if let Some(result) = grouped_poisson::reduce(self, m, id) {
            return Some(result);
        }
        if let Some(result) = grouped_predictors::reduce(self, m, id) {
            return Some(result);
        }
        if let Some(result) = correlation::reduce(self, m, id) {
            self.rule = Some(("correlation statistics", None));
            self.count += 1;
            return Some(materialize(m, result));
        }
        if let Some(result) = poisson::exposure(self, m, id) {
            self.rule = Some(("Poisson exposure", None));
            self.count += 1;
            return Some(materialize(m, result));
        }
        if let Some(result) = repeated::reduce(self, m, id) {
            return Some(result);
        }
        if self.preparing
            && let Some(score) = logistic::reduce(self, m, id)
        {
            self.rule = Some(("signed logistic design", None));
            self.count += 1;
            return Some(materialize(m, score));
        }
        if let Some(result) = circular::reduce(self, m, id) {
            self.rule = Some(("circular statistics", None));
            self.count += 1;
            return Some(materialize(m, result));
        }
        if let Some(result) = scalar::reduce(self, m, id) {
            self.rule = Some(("scalar sufficient statistics", None));
            self.count += 1;
            return Some(materialize(m, result));
        }
        if let Some(result) = self.reduce_regression(m, id) {
            return Some(result);
        }
        if let Some(result) = multivariate::reduce(self, m, id) {
            self.rule = Some(("multivariate statistics", None));
            self.count += 1;
            return Some(materialize(m, result));
        }
        if let Some(result) = self.reduce_moments(m, id) {
            self.rule = Some(("scalar moments", None));
            return Some(result);
        }
        if self.preparing
            && let Some(result) = exponential_family::reduce(self, m, id)
        {
            self.rule = Some(("exponential family statistics", None));
            self.count += 1;
            return Some(materialize(m, result));
        }
        if self.preparing
            && let Some(result) = separable::reduce(self, m, id)
        {
            self.rule = Some(("separable sum", None));
            self.count += 1;
            return Some(materialize(m, result));
        }
        if let Some(result) = events::reduce(self, m, id) {
            return Some(result);
        }
        let factor = per_cell(m, id, &self.boundary)?;
        if !self.data_only(m, factor.observed) {
            return None;
        }
        if let Some(result) = histogram::reduce(self, m, &factor) {
            self.rule = Some(("fixed histogram", None));
            self.count += 1;
            return Some(materialize(m, result));
        }
        if let Some(result) = categorical::reduce(self, m, &factor) {
            self.rule = Some(("category counts", None));
            self.count += 1;
            return Some(materialize(m, result));
        }
        let result = poisson::reduce(self, m, &factor)?;
        self.rule = Some(("centered Poisson statistics", None));
        Some(result)
    }

    fn reduce_regression(&mut self, m: &mut Module, id: NodeId) -> Option<NodeId> {
        let result = regression::reduce(self, m, id)?;
        self.rule = Some(("regression statistics", None));
        self.count += 1;
        Some(materialize(m, result))
    }

    fn reduce_moments(&mut self, m: &mut Module, id: NodeId) -> Option<NodeId> {
        // A broadcast can bind the varying parameters and capture fixed scalars.
        let f = per_cell_with_invariants(m, id, &self.boundary)?;
        self.reduce_moment_factor(m, &f)
    }

    fn reduce_moment_factor(&mut self, m: &mut Module, f: &Factor) -> Option<NodeId> {
        if !self.data_only(m, f.observed) {
            self.fallback = "observations depend on a scoring input";
            return None;
        }
        let Type::Array { shape, elem } = m.type_of(f.observed)?.clone() else {
            return None;
        };
        let [Dim::Static(size)] = shape.as_ref() else {
            return None;
        };
        if !self.enough_rows(*size) || !matches!(*elem, Type::Scalar(_)) {
            return None;
        }
        let name = m.resolve(f.constructor).to_string();
        let parameters = f
            .parameters
            .iter()
            .map(|&(name, id)| {
                Some((
                    name,
                    if m.resolve(name) == "support" {
                        match call(m, resolve(m, id, &self.boundary), "vector") {
                            Some(c) if c.args.len() == 1 => c.args[0],
                            _ => id,
                        }
                    } else {
                        self.scalar(m, id)?
                    },
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        let param = |key: &str| {
            parameters
                .iter()
                .find(|(s, _)| m.resolve(*s) == key)
                .map(|(_, id)| Expr::Node(*id))
        };
        // Resolve all parameter names before mutating the module.
        let mu = param("mu");
        let sigma = param("sigma");
        let rate = param("rate");
        let alpha = param("alpha");
        let beta = param("beta");
        let shape_parameter = param("shape");
        let p = param("p");
        let trials = param("n");
        let support = parameters
            .iter()
            .find(|(s, _)| m.resolve(*s) == "support")
            .map(|(_, id)| *id);
        let observed = f.observed;
        let x = Expr::Node(observed);
        let n = self.observation_count(m, observed, *size);
        let real = matches!(*elem, Type::Scalar(ScalarType::Real));
        let scalar_support = match m.valueset_of(observed) {
            Some(ValueSet::CartPow(set, _)) => Some(set.as_ref()),
            _ => None,
        };
        let fixed = fixed_values(m, observed, &self.boundary);
        let positive = fixed
            .as_ref()
            .is_some_and(|v| v.iter().all(|x| positive_in_both_precisions(*x)))
            || matches!(scalar_support, Some(ValueSet::Interval(lo, hi)) if positive_in_both_precisions(*lo) && positive_in_both_precisions(*hi));
        let interior = fixed
            .as_ref()
            .is_some_and(|v| v.iter().all(|x| interior_in_both_precisions(*x)))
            || matches!(scalar_support, Some(ValueSet::Interval(lo, hi)) if interior_in_both_precisions(*lo) && interior_in_both_precisions(*hi));
        let nonnegative = fixed
            .as_ref()
            .is_some_and(|v| v.iter().all(|x| x.is_finite() && *x >= 0.0))
            || matches!(
                scalar_support,
                Some(ValueSet::NonNegIntegers | ValueSet::PosIntegers)
            )
            || matches!(scalar_support, Some(ValueSet::Interval(lo, hi)) if *lo >= 0.0 && hi.is_finite());
        let result = match name.as_str() {
            "Normal" | "LogNormal" if real => {
                let mu = mu?;
                let sigma = sigma?;
                // Centering must not hide overflow in x - mu before division.
                let overflow = |x: f64| !(f32::MAX + x.abs() as f32).is_finite();
                if let Some(values) = &fixed {
                    if values
                        .iter()
                        .any(|&x| !x.is_finite() || name == "Normal" && overflow(x))
                    {
                        return None;
                    }
                } else if name == "Normal"
                    // Negative literals can be calls to neg.
                    && let Some(data) = call(
                        m,
                        resolve_record_field(m, observed, &self.boundary),
                        "vector",
                    )
                    && data.args.iter().any(|&id| {
                        matches!(histogram::fixed_scalar(m, id, self), Some(Scalar::Real(x))
                            if overflow(x))
                    })
                {
                    return None;
                }
                let valid = if name == "LogNormal" {
                    map(
                        "land",
                        [
                            map("isfinite", [x.clone()]),
                            map("gt", [x.clone(), num(0.0)]),
                        ],
                    )
                } else {
                    map("isfinite", [x.clone()])
                };
                let all_finite = self.summary(
                    m,
                    observed,
                    if name == "Normal" {
                        NORMAL_FINITE
                    } else {
                        "all_positive_finite"
                    },
                    op("lall", [valid.clone()]),
                );
                let raw_minimum = if name == "Normal" {
                    Some(self.summary(m, observed, "minimum", op("minimum", [x.clone()])))
                } else {
                    None
                };
                let safe = map(
                    "ifelse",
                    [
                        valid,
                        x.clone(),
                        num(if name == "Normal" { 0.0 } else { 1.0 }),
                    ],
                );
                let y = if name == "LogNormal" {
                    map("log", [safe])
                } else {
                    safe
                };
                let y = multivariate::shared(m, y);
                let log_values = y.clone();
                let first = op("get", [y.clone(), Expr::Integer(1)]);
                let mixed_sign = op(
                    "land",
                    [
                        op("lt", [op("minimum", [y.clone()]), num(0.0)]),
                        op("gt", [op("maximum", [y.clone()]), num(0.0)]),
                    ],
                );
                let first = multivariate::shared(m, op("ifelse", [mixed_sign, num(0.0), first]));
                let center_expr = op(
                    "add",
                    [
                        first.clone(),
                        op(
                            "sum",
                            [map("divide", [map("sub", [y.clone(), first]), n.clone()])],
                        ),
                    ],
                );
                let center = self.summary(
                    m,
                    observed,
                    if name == "Normal" {
                        "center"
                    } else {
                        "log_center"
                    },
                    center_expr,
                );
                let residuals = multivariate::shared(m, map("sub", [y, center.clone()]));
                let residual_sum = self.summary(
                    m,
                    observed,
                    if name == "Normal" {
                        "residual_sum"
                    } else {
                        "log_residual_sum"
                    },
                    op("sum", [map("divide", [residuals.clone(), n.clone()])]),
                );
                let scale = self.summary(
                    m,
                    observed,
                    if name == "Normal" {
                        "residual_scale"
                    } else {
                        "log_residual_scale"
                    },
                    op("maximum", [map("abs", [residuals.clone()])]),
                );
                let safe_scale = op(
                    "ifelse",
                    [op("iszero", [scale.clone()]), num(1.0), scale.clone()],
                );
                let scaled = multivariate::shared(m, map("divide", [residuals, safe_scale]));
                let spread = self.summary(
                    m,
                    observed,
                    if name == "Normal" {
                        "spread"
                    } else {
                        "log_spread"
                    },
                    op("sqrt", [op("sum", [map("mul", [scaled.clone(), scaled])])]),
                );
                let z = op("divide", [op("sub", [center.clone(), mu]), sigma.clone()]);
                let cross = op(
                    "mul",
                    [
                        n.clone(),
                        op(
                            "mul",
                            [z, op("divide", [residual_sum.clone(), sigma.clone()])],
                        ),
                    ],
                );
                let cross = op("ifelse", [op("iszero", [residual_sum]), num(0.0), cross]);
                let spread = op("mul", [op("divide", [scale, sigma]), spread]);
                // The half sum can fit even when the sum of squares overflows.
                let half_spread = op("mul", [num(0.5), spread.clone()]);
                let correction = op("add", [cross, op("mul", [half_spread, spread])]);
                let score = if name == "Normal" {
                    op(
                        "sub",
                        [
                            op("mul", [n, self.anchor(m, f, &parameters, center)]),
                            correction,
                        ],
                    )
                } else {
                    // Use Normal in log space and retain the full Jacobian.
                    let normal = m.intern("Normal");
                    let normal = Factor {
                        constructor: normal,
                        parameters: parameters.clone(),
                        observed,
                    };
                    let logs = self.summary(m, observed, "safe_log_sum", op("sum", [log_values]));
                    op(
                        "sub",
                        [
                            op(
                                "sub",
                                [
                                    op("mul", [n, self.anchor(m, &normal, &parameters, center)]),
                                    correction,
                                ],
                            ),
                            logs,
                        ],
                    )
                };
                let score = op(
                    "ifelse",
                    [all_finite, score, op("neg", [Expr::Constant("inf")])],
                );
                if let Some(raw_minimum) = raw_minimum {
                    op(
                        "ifelse",
                        [op("isnan", [raw_minimum.clone()]), raw_minimum, score],
                    )
                } else {
                    // LogNormal's primitive gates on x > 0, including NaN.
                    score
                }
            }
            "Gamma" if real && (positive || (self.preparing && fixed.is_none())) => {
                let shape = shape_parameter?;
                let rate = rate?;
                // Guard before taking logs. The scalar Gamma below still
                // checks both live parameters on unsupported observations.
                let (x, valid) = if positive {
                    (x, None)
                } else {
                    let ok = map(
                        "land",
                        [
                            map("isfinite", [x.clone()]),
                            map("gt", [x.clone(), num(0.)]),
                        ],
                    );
                    let all =
                        self.summary(m, observed, "all_positive_finite", op("lall", [ok.clone()]));
                    let safe = multivariate::shared(m, map("ifelse", [ok, x, num(1.)]));
                    (safe, Some(all))
                };
                // The mean of ratios is at most one. Scaling by the largest
                // observation avoids both overflow and cancellation against
                // a large first observation.
                let scale = multivariate::shared(m, op("maximum", [x.clone()]));
                let ratios = map("divide", [x.clone(), scale.clone()]);
                let fraction = op("divide", [op("sum", [ratios]), n.clone()]);
                let center =
                    self.summary(m, observed, "positive_center", op("mul", [scale, fraction]));
                let residual = self.summary(
                    m,
                    observed,
                    "positive_residual_mean",
                    op(
                        "sum",
                        [map(
                            "divide",
                            [map("sub", [x.clone(), center.clone()]), n.clone()],
                        )],
                    ),
                );
                let logs = self.summary(
                    m,
                    observed,
                    "positive_relative_log_sum",
                    op("sum", [relative_log(x, center.clone())]),
                );
                let anchor = self.anchor(m, f, &parameters, center);
                let linear = op("mul", [op("sub", [shape, num(1.)]), logs]);
                let value = op(
                    "sub",
                    [
                        op("add", [op("mul", [n.clone(), anchor]), linear]),
                        op("mul", [n, op("mul", [rate, residual])]),
                    ],
                );
                match valid {
                    Some(valid) => op("ifelse", [valid, value, op("neg", [Expr::Constant("inf")])]),
                    None => value,
                }
            }
            "Beta" if real && interior => {
                let alpha = alpha?;
                let beta = beta?;
                let center = self.summary(
                    m,
                    observed,
                    "unit_center",
                    op("sum", [map("divide", [x.clone(), n.clone()])]),
                );
                let logs = self.summary(
                    m,
                    observed,
                    "unit_relative_log_sum",
                    op("sum", [relative_log(x.clone(), center.clone())]),
                );
                let complements = self.summary(
                    m,
                    observed,
                    "unit_complement_relative_log_sum",
                    op("sum", [complement_relative_log(x, center.clone())]),
                );
                let normalizer = self.anchor(m, f, &parameters, center);
                op(
                    "add",
                    [
                        op("mul", [n, normalizer]),
                        op(
                            "add",
                            [
                                op("mul", [op("sub", [alpha, num(1.0)]), logs]),
                                op("mul", [op("sub", [beta, num(1.0)]), complements]),
                            ],
                        ),
                    ],
                )
            }
            "Exponential" if real => {
                let minimum = self.summary(m, observed, "minimum", op("minimum", [x.clone()]));
                let valid = op("ge", [minimum.clone(), num(0.0)]);
                // The total may overflow even when the mean and log likelihood fit.
                let mean = self.summary(
                    m,
                    observed,
                    "nonnegative_mean",
                    op(
                        "ifelse",
                        [
                            valid.clone(),
                            op("sum", [map("divide", [x, n.clone()])]),
                            num(0.0),
                        ],
                    ),
                );
                let score = op("mul", [n, self.anchor(m, f, &parameters, mean)]);
                op(
                    "ifelse",
                    [
                        op("isnan", [minimum.clone()]),
                        minimum,
                        op("ifelse", [valid, score, op("neg", [Expr::Constant("inf")])]),
                    ],
                )
            }
            "Poisson" | "ContinuedPoisson"
                if nonnegative
                    && (fixed.as_ref().is_some_and(|v| v.iter().all(|x| *x < 64.0))
                        || matches!(scalar_support, Some(ValueSet::Interval(_, hi)) if *hi < 64.0))
                    && (name != "Poisson"
                        || matches!(*elem, Type::Scalar(ScalarType::Integer))) =>
            {
                let rate = rate?;
                let total = self.summary(m, observed, "sum", op("sum", [x.clone()]));
                let factorials = self.summary(
                    m,
                    observed,
                    "factorials",
                    op("sum", [map("loggamma", [map("add", [x, num(1.0)])])]),
                );
                let safe_rate = op(
                    "ifelse",
                    [
                        op(
                            "lor",
                            [op("iszero", [total.clone()]), op("iszero", [rate.clone()])],
                        ),
                        num(1.0),
                        rate.clone(),
                    ],
                );
                // n * log f(0; rate) = -n * rate. One node serves both lanes below,
                // so its rate keeps a live use wherever it overflows.
                let at_zero = self.anchor(m, f, &parameters, num(0.0));
                let anchor = multivariate::shared(m, op("mul", [n, at_zero]));
                let log_rate = multivariate::shared(m, op("log", [safe_rate]));
                let score = op(
                    "sub",
                    [
                        op(
                            "add",
                            [anchor.clone(), op("mul", [total.clone(), log_rate.clone()])],
                        ),
                        factorials,
                    ],
                );
                // An infinite rate with a positive count total makes the score
                // inf - inf. Its limit is -inf, which -n * rate gives. The test
                // reads the guarded log rate the score already holds: a second
                // use of the rate, or a test of an arithmetic term, would hide
                // the link from the lowered stage's rules.
                let infinite = op(
                    "land",
                    [
                        op("le", [Expr::Constant("inf"), log_rate]),
                        op("gt", [total.clone(), num(0.0)]),
                    ],
                );
                let score = op("ifelse", [infinite, anchor, score]);
                op(
                    "ifelse",
                    [
                        op("land", [op("iszero", [rate]), op("gt", [total, num(0.0)])]),
                        op("neg", [Expr::Constant("inf")]),
                        score,
                    ],
                )
            }
            "Bernoulli"
                if matches!(*elem, Type::Scalar(ScalarType::Boolean))
                    || fixed
                        .as_ref()
                        .is_some_and(|v| v.iter().all(|x| *x == 0.0 || *x == 1.0)) =>
            {
                let successes = self.summary(m, observed, "successes", op("sum", [x]));
                let failures = op("sub", [n, successes.clone()]);
                let p = p?;
                let p_name = parameters[0].0;
                let yes = weighted_bernoulli(m, p_name, p.clone(), successes, true);
                let no = weighted_bernoulli(m, p_name, p, failures, false);
                op("add", [yes, no])
            }
            "Bernoulli"
                if matches!(*elem, Type::Scalar(ScalarType::Integer | ScalarType::Real)) =>
            {
                let mut count = |m: &mut Module, key, value| {
                    self.summary(
                        m,
                        observed,
                        key,
                        op(
                            "sum",
                            [map(
                                "iszero",
                                [map("sub", [x.clone(), Expr::Integer(value)])],
                            )],
                        ),
                    )
                };
                let successes = count(m, "bernoulli_ones", 1);
                let failures = count(m, "bernoulli_zeros", 0);
                let supported = op(
                    "equal",
                    [
                        op("add", [successes.clone(), failures.clone()]),
                        Expr::Integer(i64::from(*size)),
                    ],
                );
                let supported = if self.policy == ReductionPolicy::Mergeable {
                    self.summary(m, observed, "bernoulli_valid", supported)
                } else {
                    supported
                };
                let outside = self.anchor(m, f, &parameters, Expr::Integer(2));
                let p = p?;
                let p_name = parameters[0].0;
                let yes = weighted_bernoulli(m, p_name, p.clone(), successes, true);
                let no = weighted_bernoulli(m, p_name, p, failures, false);
                let support = op("ifelse", [supported, num(0.), outside]);
                op("add", [support, op("add", [yes, no])])
            }
            "Geometric" if nonnegative && matches!(*elem, Type::Scalar(ScalarType::Integer)) => {
                // Widen each count before summing: i32 accumulation can wrap
                // even when each authored count fits the target integer type.
                let total = self.summary(m, observed, "real_sum", op("sum", [map("real", [x])]));
                let p = p?;
                let p_id = materialize(m, p.clone());
                let bernoulli = m.intern("Bernoulli");
                let bernoulli = Factor {
                    constructor: bernoulli,
                    parameters: parameters.clone(),
                    observed,
                };
                let p_name = m.intern("p");
                let success = m.alloc(Node::Lit(Scalar::Bool(true)));
                let anchor = self.anchor(m, &bernoulli, &[(p_name, p_id)], Expr::Node(success));
                let safe_p = op("ifelse", [op("iszero", [total.clone()]), num(0.5), p]);
                op(
                    "add",
                    [
                        op("mul", [n, anchor]),
                        op("mul", [total, op("log1p", [op("neg", [safe_p])])]),
                    ],
                )
            }
            "Binomial" if !matches!(*elem, Type::Scalar(ScalarType::Complex)) => {
                let Expr::Node(trials) = trials? else {
                    return None;
                };
                let trials_id = resolve(m, trials, &self.boundary);
                let trials = match m.node(trials_id) {
                    Node::Lit(Scalar::Int(n)) if *n > 0 && *n < 64 => *n as f64,
                    _ => {
                        self.fallback =
                            "Binomial needs a fixed integer trial count between 1 and 63";
                        return None;
                    }
                };
                let keys = [observed, trials_id];
                let mut valid = map(
                    "land",
                    [
                        map("ge", [x.clone(), Expr::Integer(0)]),
                        map("le", [x.clone(), Expr::Node(trials_id)]),
                    ],
                );
                if real {
                    valid = map(
                        "land",
                        [valid, map("le", [x.clone(), map("floor", [x.clone()])])],
                    );
                }
                let valid = Expr::Node(materialize(m, valid));
                let successes = map("ifelse", [valid.clone(), map("real", [x]), num(0.0)]);
                let successes = Expr::Node(materialize(m, successes));
                let failures = map("sub", [num(trials), successes.clone()]);
                let failures = map("ifelse", [valid.clone(), failures, num(0.0)]);
                let failures = Expr::Node(materialize(m, failures));
                let log_choose = map(
                    "sub",
                    [
                        map(
                            "sub",
                            [
                                op("loggamma", [num(trials + 1.0)]),
                                map("loggamma", [map("add", [successes.clone(), num(1.0)])]),
                            ],
                        ),
                        map("loggamma", [map("add", [failures.clone(), num(1.0)])]),
                    ],
                );
                let total =
                    self.summary_for(m, &keys, "binomial_successes", op("sum", [successes]));
                let failures =
                    self.summary_for(m, &keys, "binomial_failures", op("sum", [failures]));
                let coefficients = self.summary_for(
                    m,
                    &keys,
                    "binomial_coefficients",
                    op(
                        "sum",
                        [map(
                            "ifelse",
                            [valid, log_choose, op("neg", [Expr::Constant("inf")])],
                        )],
                    ),
                );
                // An invalid row contributes a native zero-mass score. This keeps
                // the parameter check even if every row is outside the support.
                let outside = self.anchor(
                    m,
                    f,
                    &parameters,
                    op("add", [Expr::Node(trials_id), Expr::Integer(1)]),
                );
                let coefficients = op(
                    "ifelse",
                    [
                        op("isfinite", [coefficients.clone()]),
                        coefficients,
                        outside,
                    ],
                );
                let bernoulli_p = m.intern("p");
                let p = p?;
                let yes = weighted_bernoulli(m, bernoulli_p, p.clone(), total, true);
                let no = weighted_bernoulli(m, bernoulli_p, p, failures, false);
                op("add", [coefficients, op("add", [yes, no])])
            }
            "Uniform" => {
                let support = resolve(m, support?, &self.boundary);
                call(m, support, "interval")?;
                let min = self.summary(m, observed, "minimum", op("minimum", [x.clone()]));
                let max = self.summary(m, observed, "maximum", op("maximum", [x]));
                op(
                    "mul",
                    [
                        op("divide", [n, num(2.0)]),
                        op(
                            "add",
                            [
                                self.anchor(m, f, &parameters, min),
                                self.anchor(m, f, &parameters, max),
                            ],
                        ),
                    ],
                )
            }
            _ => return None,
        };
        self.count += 1;
        Some(materialize(m, result))
    }

    fn walk(
        &mut self,
        m: &mut Module,
        root: NodeId,
        mapped: &mut HashMap<NodeId, NodeId>,
    ) -> NodeId {
        // Only calls have children or can match a reduction. Keep individual
        // data values out of the memo table and respect input boundaries.
        if !matches!(m.node(root), Node::Call(c) if c.inputs.is_none()) {
            return root;
        }
        if let Some(&id) = mapped.get(&root) {
            return id;
        }
        // A projection may discard a whole factor. Preparing that factor
        // would also evaluate its unused index and parameter checks.
        if self.preparing
            && let Some(part) = selected_component(m, root, &self.boundary)
        {
            // Keep fixed data columns as projections. Their field paths
            // supply the design and range proofs for regression.
            let selected = if self.fixed(m, root) {
                root
            } else {
                self.walk(m, part, mapped)
            };
            mapped.insert(root, selected);
            return selected;
        }
        let children = m.node(root).children();
        let replacements: Vec<_> = children
            .iter()
            .map(|&child| self.walk(m, child, mapped))
            .collect();
        let id = if children == replacements {
            root
        } else {
            graph::rebuild_with_children(m, root, &replacements)
        };
        let family = self
            .report
            .as_ref()
            .and_then(|_| report::family(m, id, &self.boundary));
        self.rule = None;
        self.fallback = "unsupported representation, support proof, or numerical range";
        self.grouped_claim = false;
        let reduced = (self.policy != ReductionPolicy::Disabled)
            .then(|| self.reduce(m, id))
            .flatten();
        if let Some(family) = family {
            let outcome = if self.policy == ReductionPolicy::Disabled {
                ReductionOutcome::Disabled
            } else if reduced.is_some() {
                let (rule, partition) = self.rule.take().expect("a committed reduction has a rule");
                ReductionOutcome::Reduced { rule, partition }
            } else {
                ReductionOutcome::Retained {
                    reason: self.fallback,
                }
            };
            let decision = ReductionDecision {
                binding: self.binding.clone(),
                node: id,
                family,
                outcome,
            };
            self.report.as_mut().unwrap().decisions.push(decision);
        }
        let result = reduced.unwrap_or(id);
        mapped.insert(root, result);
        result
    }
}

fn weighted_bernoulli(m: &mut Module, p_name: Symbol, p: Expr, count: Expr, success: bool) -> Expr {
    let empty = op("iszero", [count.clone()]);
    let safe_p = materialize(m, op("ifelse", [empty.clone(), num(0.5), p]));
    let kernel = m.intern("Bernoulli");
    let kernel = m.alloc(Node::Const(kernel));
    let record = build_record(m, &[(p_name, safe_p)]);
    let point = m.alloc(Node::Lit(Scalar::Bool(success)));
    let density = op(
        "builtin_logdensityof",
        [Expr::Node(kernel), Expr::Node(record), Expr::Node(point)],
    );
    op("ifelse", [empty, num(0.0), op("mul", [count, density])])
}

fn fixed_values(m: &Module, root: NodeId, boundary: &HashSet<Symbol>) -> Option<Vec<f64>> {
    let id = resolve(m, root, boundary);
    if let Node::Packed(p) = m.node(id) {
        return Some(p.reals().to_vec());
    }
    let c = call(m, id, "vector")?;
    c.args
        .iter()
        .map(|&id| match m.node(resolve(m, id, boundary)) {
            Node::Lit(Scalar::Real(x)) => Some(*x),
            Node::Lit(Scalar::Int(x)) => Some(*x as f64),
            Node::Lit(Scalar::Bool(x)) => Some(if *x { 1.0 } else { 0.0 }),
            _ => None,
        })
        .collect()
}

fn reduce(
    m: &mut Module,
    allowed: HashSet<Symbol>,
    precision: Option<RealPrecision>,
    report: Option<&mut ReductionReport>,
    policy: ReductionPolicy,
) -> Reducer {
    let boundary = query::promoted_input_names(m);
    let summaries: Vec<_> = summary_bindings(m)
        .filter(|_| policy != ReductionPolicy::Disabled)
        .collect();
    let mut folded = false;
    for (name, rhs) in summaries {
        if let Some(value) = categorical::fold(m, rhs, &boundary) {
            let binding = m.binding_by_name(name).expect("collected summary");
            m.set_binding_rhs(binding, value);
            folded = true;
        }
    }
    let mut reducer = Reducer::new(boundary, allowed, precision);
    reducer.policy = policy;
    reducer.report = report.as_ref().map(|_| ReductionReport::default());
    let bindings: Vec<_> = m
        .bindings()
        .filter(|(bid, b)| {
            !query::is_inputs_binding(m, *bid) && !m.resolve(b.name).starts_with(PREFIX)
        })
        .map(|(bid, b)| (bid, b.rhs))
        .collect();
    let mut mapped = HashMap::new();
    for (bid, rhs) in bindings {
        reducer.binding = m.resolve(m.binding(bid).name).into();
        // Binding rewrites can change reference targets. Reuse proofs only
        // within this transaction, including all occupied grouped buckets.
        reducer.data_proofs.get_mut().clear();
        reducer.fixed_proofs.get_mut().clear();
        let mut rhs = reducer.walk(m, rhs, &mut mapped);
        if reducer.binding == "outputs"
            && matches!(
                policy,
                ReductionPolicy::Portable | ReductionPolicy::SharedNormalScale
            )
            && let Some(score) = repeated::score(&reducer, m, rhs)
        {
            rhs = score;
            reducer.count += 1;
        }
        m.set_binding_rhs(bid, rhs);
    }
    if reducer.count > 0 || folded {
        let _ = flatppl_infer::infer(m);
    }
    if let Some(report) = report {
        report
            .decisions
            .extend(reducer.report.take().unwrap().decisions);
    }
    reducer
}

/// Combine fixed counts before source AD constructs one adjoint per observation.
pub fn compact_count_scores(m: &mut Module) {
    reduce(m, HashSet::new(), None, None, ReductionPolicy::BeforeAd);
}

/// Reduce shared-parameter independent likelihood factors to portable summary
/// expressions. This does not change the query ABI or cache mutable caller data.
/// Returns the number of reduced factors. Unsupported factors remain unchanged.
pub fn sufficient_statistics(m: &mut Module) -> usize {
    sufficient_statistics_for_target(m, false, None)
}

/// Append decisions from this pass without changing its output or ABI.
pub fn sufficient_statistics_with_report(m: &mut Module, report: &mut ReductionReport) -> usize {
    sufficient_statistics_for_target(m, false, Some(report))
}

/// Add a shared reciprocal for regular grouped Normal scales on targets whose
/// reverse reductions benefit from accumulating the two quadratic terms together.
pub fn sufficient_statistics_for_target(
    m: &mut Module,
    share_normal_scale: bool,
    report: Option<&mut ReductionReport>,
) -> usize {
    let allowed = query::promoted_input_names(m)
        .into_iter()
        .filter(|name| {
            m.binding_by_name(*name)
                .is_some_and(|bid| m.binding_phase(bid) == Some(flatppl_core::Phase::Fixed))
        })
        .collect();
    let policy = if share_normal_scale {
        ReductionPolicy::SharedNormalScale
    } else {
        ReductionPolicy::Portable
    };
    reduce(m, allowed, None, report, policy).count
}

/// Split a FlatPDL query into preparation and scoring without changing ordinary
/// emission. Explicit data inputs may be fixed or parametric in the source.
pub fn prepare_likelihood(
    m: &Module,
    data_inputs: &[String],
) -> Result<PreparedLikelihood, PreparationError> {
    prepare_likelihood_with_options(m, data_inputs, &PreparationOptions::default(), None)
}

/// Append committed decisions, including when preparation finds no reduction.
pub fn prepare_likelihood_with_report(
    m: &Module,
    data_inputs: &[String],
    report: &mut ReductionReport,
) -> Result<PreparedLikelihood, PreparationError> {
    prepare_likelihood_with_options(m, data_inputs, &PreparationOptions::default(), Some(report))
}

/// Prepare with an explicit layout and an optional reduction report.
pub fn prepare_likelihood_with_options(
    m: &Module,
    data_inputs: &[String],
    options: &PreparationOptions,
    report: Option<&mut ReductionReport>,
) -> Result<PreparedLikelihood, PreparationError> {
    let output = binding(m, "outputs").ok_or_else(|| PreparationError {
        node: NodeId::from_usize(0),
        reason: "declare outputs before preparing a likelihood".into(),
    })?;
    try_prepare_likelihood(
        m,
        output,
        data_inputs,
        options,
        RealPrecision::F32,
        ReductionPolicy::DeferNormalScale,
        report,
    )?
    .ok_or_else(|| PreparationError {
        node: output,
        reason: "no supported sufficient-statistic likelihood factor".into(),
    })
}

/// Split summaries independent of every declared input, including promoted
/// fixed bindings. An ineligible query has no preparation program.
pub fn prepare_fixed_likelihood(
    m: &Module,
) -> Result<Option<PreparedLikelihood>, PreparationError> {
    prepare_fixed_likelihood_for_precision(m, RealPrecision::F32)
}

/// Split fixed summaries using a layout suitable for the selected arithmetic.
pub fn prepare_fixed_likelihood_for_precision(
    m: &Module,
    precision: RealPrecision,
) -> Result<Option<PreparedLikelihood>, PreparationError> {
    let Some(output) = binding(m, "outputs") else {
        return Ok(None);
    };
    try_prepare_likelihood(
        m,
        output,
        &[],
        &PreparationOptions::default(),
        precision,
        ReductionPolicy::Portable,
        None,
    )
}

fn try_prepare_likelihood(
    m: &Module,
    output: NodeId,
    data_inputs: &[String],
    options: &PreparationOptions,
    precision: RealPrecision,
    policy: ReductionPolicy,
    report: Option<&mut ReductionReport>,
) -> Result<Option<PreparedLikelihood>, PreparationError> {
    let refuse = |reason: &str| PreparationError {
        node: output,
        reason: reason.into(),
    };
    let (mut score, allowed) = preparation_inputs(m, output, data_inputs)?;
    let Reducer {
        summaries: added,
        shared_normal_scale,
        ..
    } = reduce(&mut score, allowed.clone(), Some(precision), report, policy);
    let boundary = query::promoted_input_names(&score);
    let mut proofs = HashMap::new();
    let fixed = fixed_qr::prepare(&mut score, &boundary, &allowed, &mut proofs);
    // Only a second split can expose design factors. Newly created ones
    // are internal to the current preparation, never extra score arguments.
    let design = score.bindings().filter_map(|(_, b)| {
        (b.synthetic
            && score.resolve(b.name).starts_with(regression::DESIGN)
            && m.binding_by_name(b.name)
                .is_some_and(|id| m.binding(id).synthetic)
            && !boundary.contains(&b.name))
        .then_some((b.name, b.rhs))
    });
    let mut candidates = summary_bindings(&score).chain(design).peekable();
    if candidates.peek().is_none() {
        return Ok(None);
    }
    // The lowered module also contains the default expressions of promoted
    // inputs. Only summaries reached from the score can be prepared.
    let score_output = binding(&score, "outputs").unwrap();
    let reached = score_references(&score, score_output, &boundary);
    let added: HashSet<_> = added.into_iter().collect();
    let mut summaries = Vec::new();
    for (name, rhs) in candidates.filter(|(name, _)| reached.contains(name)) {
        if fixed.contains(&name) || data_only_cached(&score, rhs, &allowed, &boundary, &mut proofs)
        {
            summaries.push(name);
        } else if added.contains(&name) {
            return Err(refuse("a summary depends on a scoring input"));
        }
    }
    if summaries.is_empty() {
        return Ok(None);
    }
    let (summaries, projections) = if options.pack_summaries {
        let packed = packing::pack(&mut score, &summaries)
            .ok_or_else(|| refuse("summary packing exceeds a supported static shape"))?;
        (packed.summaries, packed.projections)
    } else {
        (summaries, Vec::new())
    };
    split_summaries(score, allowed, summaries, projections, shared_normal_scale).map(Some)
}

fn preparation_inputs(
    m: &Module,
    output: NodeId,
    data_inputs: &[String],
) -> Result<(Module, HashSet<Symbol>), PreparationError> {
    let input_nodes = signature(m, "inputs");
    let input_names: HashSet<_> = input_nodes
        .iter()
        .filter_map(|id| match m.node(*id) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => Some(m.resolve(r.name).to_string()),
            _ => None,
        })
        .collect();
    if data_inputs.iter().any(|name| !input_names.contains(name))
        || data_inputs.iter().collect::<HashSet<_>>().len() != data_inputs.len()
    {
        return Err(PreparationError {
            node: output,
            reason: "data inputs must name distinct declared query inputs".into(),
        });
    }
    let mut score = m.clone();
    let roots = [score.intern("inputs"), score.intern("outputs")];
    graph::retain_reachable(&mut score, &roots);
    let declared: Vec<_> = data_inputs.iter().map(|name| score.intern(name)).collect();
    let allowed: HashSet<_> = declared
        .into_iter()
        .flat_map(|name| score.alias_chain(name))
        .collect();
    Ok((score, allowed))
}

fn split_summaries(
    mut score: Module,
    allowed: HashSet<Symbol>,
    summaries: Vec<Symbol>,
    projections: Vec<(Symbol, NodeId)>,
    shared_normal_scale: HashMap<NodeId, NodeId>,
) -> Result<PreparedLikelihood, PreparationError> {
    let input_nodes = signature(&score, "inputs");
    let boundary = query::promoted_input_names(&score);
    let score_output = binding(&score, "outputs").unwrap();
    let refuse = |reason: &str| PreparationError {
        node: score_output,
        reason: reason.into(),
    };
    let mut preparation = score.clone();
    let outputs: Vec<_> = summaries
        .iter()
        .map(|&name| local_ref(&mut preparation, name))
        .collect();
    let inputs: Vec<_> = input_nodes
        .iter()
        .copied()
        .filter(|id| matches!(preparation.node(*id), Node::Ref(r) if allowed.contains(&r.name)))
        .collect();
    if inputs.is_empty() {
        let keep = preparation
            .bindings()
            .filter(|(_, b)| preparation.resolve(b.name) != "inputs")
            .map(|(bid, _)| bid)
            .collect();
        preparation.retain_bindings(&keep);
    } else {
        set_signature(&mut preparation, "inputs", &inputs);
    }
    set_signature(&mut preparation, "outputs", &outputs);
    for (name, rhs) in projections {
        let bid = score.binding_by_name(name).unwrap();
        score.set_binding_rhs(bid, rhs);
    }
    for &name in &summaries {
        let bid = score.binding_by_name(name).unwrap();
        let ty = score
            .type_of(score.binding(bid).rhs)
            .cloned()
            .ok_or_else(|| refuse("a summary has no inferred type"))?;
        let set = summary_set(&mut score, &ty).ok_or_else(|| {
            refuse(&format!(
                "summary {} has unsupported type {ty:?}",
                score.resolve(name)
            ))
        })?;
        let rhs = build_call(&mut score, "external", &[set]);
        score.set_binding_rhs(bid, rhs);
    }
    let mut inputs = input_nodes;
    if !allowed.is_empty() {
        let remaining = score_references(&score, score_output, &boundary);
        inputs.retain(|id| match score.node(*id) {
            Node::Ref(r) if allowed.contains(&r.name) => score
                .alias_chain(r.name)
                .iter()
                .any(|name| remaining.contains(name)),
            _ => true,
        });
    }
    inputs.extend(summaries.iter().map(|&name| local_ref(&mut score, name)));
    set_signature(&mut score, "inputs", &inputs);
    for module in [&mut preparation, &mut score] {
        let roots = [module.intern("inputs"), module.intern("outputs")];
        graph::retain_reachable(module, &roots);
        infer_summary_query(module, score_output)?;
    }
    let summaries = summaries
        .iter()
        .map(|name| score.resolve(*name).to_string())
        .collect();
    Ok(PreparedLikelihood {
        preparation,
        score,
        summaries,
        shared_normal_scale,
    })
}

fn infer_summary_query(module: &mut Module, node: NodeId) -> Result<(), PreparationError> {
    let diagnostics = flatppl_infer::infer(module);
    if diagnostics
        .iter()
        .any(|d| matches!(d.severity, flatppl_infer::Severity::Error))
    {
        return Err(PreparationError {
            node,
            reason: format!("summary inference failed: {diagnostics:?}"),
        });
    }
    Ok(())
}

fn summary_set(m: &mut Module, ty: &Type) -> Option<NodeId> {
    match ty {
        Type::Scalar(kind) => {
            let name = match kind {
                ScalarType::Integer => "integers",
                ScalarType::Boolean => "booleans",
                ScalarType::Real => "reals",
                _ => return None,
            };
            let name = m.intern(name);
            Some(m.alloc(Node::Const(name)))
        }
        Type::Array { shape, elem } => {
            let set = summary_set(m, elem)?;
            let dims = shape
                .iter()
                .map(|dim| match dim {
                    Dim::Static(n) if *n > 0 => {
                        Some(m.alloc(Node::Lit(Scalar::Int(i64::from(*n)))))
                    }
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            let size = if let [only] = dims.as_slice() {
                *only
            } else {
                build_call(m, "vector", &dims)
            };
            Some(build_call(m, "cartpow", &[set, size]))
        }
        _ => None,
    }
}

fn score_references(m: &Module, output: NodeId, boundary: &HashSet<Symbol>) -> HashSet<Symbol> {
    let mut reached = HashSet::new();
    let mut direct = HashSet::new();
    let mut pending = vec![output];
    while let Some(rhs) = pending.pop() {
        m.collect_referenced_names(rhs, &mut direct);
        for name in direct.drain() {
            if reached.insert(name)
                && !boundary.contains(&name)
                && let Some(binding) = m.binding_by_name(name)
            {
                pending.push(m.binding(binding).rhs);
            }
        }
    }
    reached
}

#[cfg(test)]
mod proof_tests {
    use super::*;

    #[test]
    fn local_proofs_do_not_escape_their_reification_scope() {
        let mut m = Module::new();
        let name = m.intern("v");
        let local = m.alloc(Node::Ref(Ref {
            ns: RefNs::Local,
            name,
        }));
        let head = flatppl_core::BuiltinId::Functionof;
        let function = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(head),
            args: vec![local].into(),
            named: vec![].into(),
            inputs: Some(Inputs::Spec(
                vec![(
                    name,
                    Ref {
                        ns: RefNs::Local,
                        name,
                    },
                )]
                .into(),
            )),
        }));
        let mut proofs = HashMap::new();
        assert!(data_only_cached(
            &m,
            function,
            &HashSet::new(),
            &HashSet::new(),
            &mut proofs
        ));
        assert!(!data_only_cached(
            &m,
            local,
            &HashSet::new(),
            &HashSet::new(),
            &mut proofs
        ));
    }
}
