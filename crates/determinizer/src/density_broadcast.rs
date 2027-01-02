//! Independent observations share one density body. External parameters become
//! explicit singleton arguments, so nested reifications do not capture them.

use super::*;
use crate::density::builtin_op;
use flatppl_core::BuiltinId;
use flatppl_core::ConstRef;
use flatppl_core::Idx;
use flatppl_core::graph;

/// Expose the predictors to the log-score and derivative rules. Only the
/// density parameter changes, so other consumers still read the original link.
pub(super) fn vector_link(
    m: &mut Module,
    family: Symbol,
    field: Symbol,
    value: NodeId,
    obs: NodeId,
) -> Option<NodeId> {
    let link = match (m.resolve(family), m.resolve(field)) {
        ("Poisson" | "ContinuedPoisson", "rate") => BuiltinId::Exp,
        ("Bernoulli" | "Binomial", "p") => BuiltinId::Invlogit,
        ("Categorical" | "Categorical0", "p") => BuiltinId::Softmax,
        _ => return None,
    };
    // Avoid collecting input boundaries for ordinary scalar and array parameters.
    let vector = graph::expect_call(m, resolve_ref(m, value).0, BuiltinId::Vector)?;
    graph::expect_call(m, resolve_ref(m, *vector.args.first()?).0, link)?;
    let inputs = crate::query_analysis::input_names(m);
    let resolve = |id| crate::canon::authored_container(m, id, &inputs);
    let vector = graph::expect_call(m, resolve(value), BuiltinId::Vector)?;
    let mut predictors = Vec::with_capacity(vector.args.len());
    for &cell in &vector.args {
        let call = graph::expect_call(m, resolve(cell), link)?;
        let [x] = *call.args else { return None };
        if !call.named.is_empty() || call.inputs.is_some() {
            return None;
        }
        predictors.push(x);
    }
    // Let the observations supply the broadcast axis when a link is shared.
    let first = *predictors.first()?;
    if matches!(m.type_of(obs), Some(Type::Array {shape, ..})
        if matches!(shape.as_ref(), [Dim::Static(n)] if *n as usize == predictors.len()))
        && predictors.iter().all(|&x| x == first)
    {
        if link == BuiltinId::Softmax {
            let p = vector.args[0];
            return Some(graph::call(m, BuiltinId::Vector, &[p]));
        }
        predictors.truncate(1);
    }
    let eta = graph::call(m, BuiltinId::Vector, &predictors);
    let name = m.intern(link.name());
    let op = m.alloc(Node::Const(name));
    Some(graph::call(m, BuiltinId::Broadcast, &[op, eta]))
}

pub(crate) fn query_head(m: &Module, id: NodeId) -> Option<BuiltinId> {
    let call = graph::expect_call(m, id, BuiltinId::Broadcast)?;
    let (head, _) = resolve_ref_chain(m, *call.args.first()?);
    match m.const_ref(head) {
        Some(ConstRef::Builtin(op @ (BuiltinId::Logdensityof | BuiltinId::Densityof))) => Some(op),
        _ => None,
    }
}

/// A measure is held constant, never passed to the numeric broadcast. Reify
/// the scalar query so the ordinary density rules eliminate it before emission.
pub(crate) fn lower_query(m: &mut Module, id: NodeId) -> Option<NodeId> {
    let op = query_head(m, id)?;
    lower_held_measure(m, id, CallHead::Builtin(op))
}

/// `broadcast(op, M, values)` with measure `M` held constant: a per-cell function
/// of `op(M, point)`, mapped over `values`.
pub(crate) fn lower_held_measure(m: &mut Module, id: NodeId, op: CallHead) -> Option<NodeId> {
    let call = graph::expect_call(m, id, BuiltinId::Broadcast)?;
    let [_, measure, values] = *call.args else {
        return None;
    };
    if !call.named.is_empty() {
        return None;
    }
    let (resolved, _) = resolve_ref_chain(m, values);
    let (cell, rank) = match m.type_of(values).or_else(|| m.type_of(resolved)).cloned() {
        Some(Type::Array { elem, shape }) => (*elem, shape.len()),
        Some(Type::Table { columns, .. }) => (Type::Record(columns), 1),
        Some(ty) => (ty, 0),
        None => (Type::Any, 0),
    };
    if rank == 0 {
        return Some(m.alloc(Node::Call(Call {
            head: op,
            args: vec![measure, values].into(),
            named: vec![].into(),
            inputs: None,
        })));
    }
    // A dotted scalar constructor has no axes (§04). Resolve it here,
    // before replacing its parameters with untyped mapping arguments.
    let measure = if let Some(inner) =
        graph::expect_call(m, resolve_ref(m, measure).0, BuiltinId::Broadcast)
        && let Some((&head, args)) = inner.args.split_first()
        && let Node::Const(name) = *m.node(head)
        && m.const_ref(head)
            .and_then(CatalogueId::of_const)
            .and_then(flatppl_infer::constructor_param_names_of)
            .is_some()
        && args
            .iter()
            .copied()
            .chain(inner.named.iter().map(|arg| arg.value))
            .all(|id| matches!(m.type_of(id), Some(Type::Scalar(_))))
    {
        m.alloc(Node::Call(Call {
            head: CallHead::of_symbol(m, name),
            args: args.to_vec().into(),
            named: inner.named.clone(),
            inputs: None,
        }))
    } else {
        measure
    };
    let (label, reference, point) = placeholder(m, cell);
    let query = m.alloc(Node::Call(Call {
        head: op,
        args: vec![measure, point].into(),
        named: vec![].into(),
        inputs: None,
    }));
    let body = expand_objects(m, query, &mut std::collections::HashMap::new());
    Some(map_body(
        m,
        body,
        vec![(label, reference)],
        vec![values],
        rank,
    ))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Capture {
    Reference(Ref),
    Expression(NodeId),
}

/// Find the root reference of a literal record or tuple projection path.
fn capture_projection(m: &Module, id: NodeId) -> Option<Ref> {
    let call = graph::expect_call(m, id, BuiltinId::Get)?;
    let [source, field] = *call.args else {
        return None;
    };
    if !matches!(m.node(field), Node::Lit(Scalar::Str(_) | Scalar::Int(_))) {
        return None;
    }
    match m.node(source) {
        Node::Ref(
            reference @ Ref {
                ns: RefNs::Local | RefNs::SelfMod,
                ..
            },
        ) => Some(*reference),
        _ => capture_projection(m, source),
    }
}

fn captures(
    m: &Module,
    root: NodeId,
    inputs: &[(Symbol, Ref)],
    lift_integrals: bool,
) -> Vec<(Capture, NodeId)> {
    let mut cell_inputs = None;
    let mut result = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        // An invariant rectangle normalizer belongs outside the observation broadcast.
        // Pass its result once, without lifting its parameters into cell scope.
        if lift_integrals
            && matches!(m.node(id), Node::Call(c) if c.args.len() == 7)
            && crate::canon::is_integral(m, id)
            && crate::canon::integral_is_closed(
                m,
                id,
                cell_inputs.get_or_insert_with(|| {
                    inputs
                        .iter()
                        .map(|&(_, reference)| reference)
                        .collect::<Vec<_>>()
                }),
            )
        {
            result.push((Capture::Expression(id), id));
            continue;
        }
        // Capture the used leaf rather than an enclosing record or tuple.
        // Projections of the callback's own inputs must still vary per item.
        if let Some(reference) = capture_projection(m, id)
            && !inputs.iter().any(|(_, r)| *r == reference)
            && !matches!(m.type_of(id), Some(Type::Record(_)))
        {
            result.push((Capture::Expression(id), id));
            continue;
        }
        match m.node(id) {
            Node::Ref(
                reference @ Ref {
                    ns: RefNs::Local | RefNs::SelfMod,
                    ..
                },
            ) => {
                let capture = Capture::Reference(*reference);
                if !inputs.iter().any(|(_, r)| r == reference)
                    && !result.iter().any(|(r, _)| *r == capture)
                {
                    result.push((capture, id));
                }
            }
            Node::Call(c) if c.is_reification() => {}
            node => node.for_each_child(|child| stack.push(child)),
        }
    }
    result
}

pub(crate) fn placeholder(m: &mut Module, cell: Type) -> (Symbol, Ref, NodeId) {
    let used: std::collections::HashSet<_> = (0..m.node_count())
        .filter_map(|i| match m.node(NodeId::from_usize(i)) {
            Node::Ref(Ref {
                ns: RefNs::Local,
                name,
            }) => Some(*name),
            _ => None,
        })
        .collect();
    let mut serial = m.node_count();
    let name = loop {
        let name = m.intern(&format!("_density_point_{serial}_"));
        if !used.contains(&name) {
            break name;
        }
        serial += 1;
    };
    let point_ref = Ref {
        ns: RefNs::Local,
        name,
    };
    let point = m.alloc(Node::Ref(point_ref));
    m.set_type(point, cell);
    // Surface boundaries need an ordinary keyword and a placeholder-shaped
    // local target, so serialized density functions retain their scope.
    let label = m.intern(&format!("density_point_{serial}"));
    (label, point_ref, point)
}

fn has_object(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Measure { .. }
            | Type::Kernel { .. }
            | Type::Function { .. }
            | Type::Likelihood { .. }
            | Type::Module
            | Type::Tuple(_)
    )
}

// The late fixpoint only needs callable-bearing tuples. Value-only tuples may
// already be the packed captures produced by this pass and must not be
// repeatedly re-specialized.
fn has_callable(ty: &Type) -> bool {
    match ty {
        Type::Tuple(items) => items.iter().any(has_callable),
        Type::Function { .. } | Type::Kernel { .. } => true,
        _ => false,
    }
}

/// Sequence callbacks receive objects at compile time. Specialize those objects
/// into the body, then carry only their live value leaves through the loop.
pub(crate) fn specialize_sequence_parameters(m: &mut Module) -> bool {
    specialize_sequences(m, false)
}

pub(crate) fn specialize_callable_sequences(m: &mut Module) -> bool {
    specialize_sequences(m, true)
}

fn specialize_sequences(m: &mut Module, callable_only: bool) -> bool {
    // A later application may replace an entire parameter object, including
    // its callable components. Preserve that cut until boundary substitution
    // has copied the body; expanding it here would bake in the ambient object.
    let mut boundaries = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut pending: Vec<_> = m.bindings().map(|(_, binding)| binding.rhs).collect();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Node::Call(call) = m.node(id)
            && let Some(Inputs::Spec(inputs)) = &call.inputs
        {
            boundaries.extend(inputs.iter().map(|(_, reference)| *reference));
        }
        pending.extend(m.node(id).children());
    }

    fn reaches_object_boundary(m: &Module, root: NodeId, boundaries: &[Ref]) -> bool {
        let mut seen = std::collections::HashSet::new();
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let (resolved, _) = resolve_ref_chain(m, id);
            if let Node::Ref(reference) = m.node(id)
                && m.type_of(id)
                    .or_else(|| m.type_of(resolved))
                    .is_some_and(has_object)
            {
                if boundaries.contains(reference) {
                    return true;
                }
                if reference.ns == RefNs::SelfMod
                    && let Some(binding) = m.binding_by_name(reference.name)
                {
                    // Follow one alias at a time: an intermediate binding may
                    // itself be the boundary even when the final value is not.
                    pending.push(m.binding(binding).rhs);
                }
            }
            if !matches!(m.node(id), Node::Call(call) if call.is_reification()) {
                pending.extend(m.node(id).children());
            }
        }
        false
    }

    fn walk(
        m: &mut Module,
        id: NodeId,
        memo: &mut std::collections::HashMap<NodeId, NodeId>,
        callable_only: bool,
        boundaries: &[Ref],
    ) -> NodeId {
        if let Some(&result) = memo.get(&id) {
            return result;
        }
        let children = m.node(id).children();
        let mapped: Vec<_> = children
            .iter()
            .map(|&child| walk(m, child, memo, callable_only, boundaries))
            .collect();
        let current = if mapped == children {
            id
        } else {
            crate::driver::rebuild_with_children(m, id, &mapped)
        };
        let result = specialize(m, current, callable_only, boundaries).unwrap_or(current);
        memo.insert(id, result);
        result
    }

    fn specialize(
        m: &mut Module,
        id: NodeId,
        callable_only: bool,
        boundaries: &[Ref],
    ) -> Option<NodeId> {
        let Node::Call(call) = m.node(id) else {
            return None;
        };
        let CallHead::Builtin(head) = call.head else {
            return None;
        };
        // Objects are non-collection additional inputs, held constant at every step.
        let base_arity = match m.resolve(head) {
            "scan" => 3,
            "reduce" => 2,
            _ => return None,
        };
        if call.args.len() != base_arity + 1 {
            return None;
        }
        let parameter = call.args[base_arity];
        let (resolved, _) = resolve_ref_chain(m, parameter);
        if !m
            .type_of(parameter)
            .or_else(|| m.type_of(resolved))
            .is_some_and(|ty| {
                if callable_only {
                    has_callable(ty)
                } else {
                    has_object(ty)
                }
            })
        {
            return None;
        }
        if reaches_object_boundary(m, parameter, boundaries) {
            return None;
        }
        let mut function = crate::kernel::resolve_reified(m, call.args[0])?;
        if function.auto || function.inputs.len() != 3 {
            return None;
        }
        let mut args = call.args[..base_arity].to_vec();
        let (_, parameter_ref) = function.inputs.pop()?;
        let body = crate::kernel::substitute_admitted(
            m,
            function.body,
            &[(parameter_ref, parameter)],
            crate::kernel::Substitute::All,
            false,
        );
        let body = expand_objects(m, body, &mut std::collections::HashMap::new());
        let body = crate::canon::inline_expression(m, body);
        // Inlined helpers may expose further object aliases or projections.
        let body = expand_objects(m, body, &mut std::collections::HashMap::new());
        let live: Vec<_> = captures(m, body, &function.inputs, false)
            .into_iter()
            .filter(|(_, value)| {
                let resolved = resolve_ref_chain(m, *value).0;
                m.phase_of(*value).or_else(|| m.phase_of(resolved))
                    != Some(flatppl_core::Phase::Fixed)
            })
            .collect();
        let mut replacements = Vec::new();
        if !live.is_empty() {
            let types: Vec<_> = live
                .iter()
                .map(|(_, value)| {
                    m.type_of(*value)
                        .or_else(|| m.type_of(resolve_ref_chain(m, *value).0))
                        .cloned()
                        .unwrap_or(Type::Any)
                })
                .collect();
            let ty = if types.len() == 1 {
                types[0].clone()
            } else {
                Type::Tuple(types.clone().into())
            };
            let (label, reference, point) = placeholder(m, ty);
            function.inputs.push((label, reference));
            for (i, (capture, _)) in live.iter().enumerate() {
                let value = if live.len() == 1 {
                    point
                } else {
                    let index = m.alloc(Node::Lit(Scalar::Int((i + 1) as i64)));
                    let value = graph::call(m, BuiltinId::Get, &[point, index]);
                    m.set_type(value, types[i].clone());
                    value
                };
                replacements.push((*capture, value));
            }
            let values: Vec<_> = live.iter().map(|(_, value)| *value).collect();
            args.push(if values.len() == 1 {
                values[0]
            } else {
                graph::call(m, BuiltinId::Tuple, &values)
            });
        }
        let body = crate::driver::map_tree(m, body, &mut |m, id| {
            replacements
                .iter()
                .find_map(|(capture, value)| {
                    let matches = match capture {
                        Capture::Reference(reference) => m.node(id) == &Node::Ref(*reference),
                        Capture::Expression(expression) => *expression == id,
                    };
                    matches.then_some(*value)
                })
                .or_else(|| matches!(m.node(id), Node::Call(c) if c.is_reification()).then_some(id))
        });
        let reify = CallHead::Builtin(flatppl_core::BuiltinId::Functionof);
        args[0] = m.alloc(Node::Call(Call {
            head: reify,
            args: vec![body].into(),
            named: Box::new([]),
            inputs: Some(Inputs::Spec(function.inputs.into())),
        }));
        Some(m.alloc(Node::Call(Call {
            head: CallHead::Builtin(head),
            args: args.into(),
            named: Box::new([]),
            inputs: None,
        })))
    }

    let bindings: Vec<_> = m.bindings().map(|(bid, b)| (bid, b.rhs)).collect();
    let mut memo = std::collections::HashMap::new();
    let mut changed = false;
    for (bid, root) in bindings {
        let mapped = walk(m, root, &mut memo, callable_only, &boundaries);
        if mapped != root {
            m.set_binding_rhs(bid, mapped);
            changed = true;
        }
    }
    changed
}

// Resolve static object structure while preserving value references as the
// identity-bearing leaves of the enclosing computation and its derivatives.
fn expand_objects(
    m: &mut Module,
    id: NodeId,
    memo: &mut std::collections::HashMap<NodeId, NodeId>,
) -> NodeId {
    if let Some(&result) = memo.get(&id) {
        return result;
    }
    memo.insert(id, id);
    if matches!(m.node(id), Node::Call(c) if c.is_reification()) {
        return id;
    }
    let resolved = resolve_ref_chain(m, id).0;
    let object_ref = matches!(m.node(id), Node::Ref(_))
        && m.type_of(id)
            .or_else(|| m.type_of(resolved))
            .is_some_and(has_object);
    if resolved != id && object_ref {
        let result = expand_objects(m, resolved, memo);
        memo.insert(id, result);
        return result;
    }
    let children = m.node(id).children();
    let mapped: Vec<_> = children
        .iter()
        .map(|&child| expand_objects(m, child, memo))
        .collect();
    let result = if children == mapped {
        id
    } else {
        crate::driver::rebuild_with_children(m, id, &mapped)
    };
    let projected = if matches!(
        builtin_op(m, result),
        Some(BuiltinId::Get | BuiltinId::Get0)
    ) {
        let promoted = crate::canon::promoted_input_names(m);
        crate::canon::project_tuple(m, result, &promoted)
            .or_else(|| crate::canon::project(m, result, &promoted))
            .map(|value| expand_objects(m, value, memo))
            .unwrap_or(result)
    } else {
        result
    };
    memo.insert(id, projected);
    projected
}

pub(super) fn sum_density(
    m: &mut Module,
    measure: NodeId,
    values: NodeId,
) -> Result<NodeId, RefuseError> {
    sum_density_with(m, measure, values, Vec::new(), Vec::new())
}

/// Composed measures use the same per-cell lowering as reified kernels. Measure
/// operands stay invariant even when their variates are arrays.
pub(super) fn call_density(
    m: &mut Module,
    head: CallHead,
    positional: &[NodeId],
    named: &[(Symbol, NodeId)],
    values: NodeId,
) -> Result<NodeId, RefuseError> {
    let BoundCall {
        measure,
        inputs,
        args,
    } = bind_call(m, head, positional, named)?;
    if inputs.is_empty() {
        return lower_measure_density(m, measure, values);
    }
    sum_density_with(m, measure, values, inputs, args)
}

/// A mixture shares the whole observation across components. Only the family
/// and weight axes vary; independent coordinates inside a component stay inside.
pub(super) fn mixture_density(
    m: &mut Module,
    head: CallHead,
    positional: &[NodeId],
    named: &[(Symbol, NodeId)],
    weights: NodeId,
    value: NodeId,
) -> Result<NodeId, RefuseError> {
    let operands: Vec<_> = std::iter::once(weights)
        .chain(positional.iter().copied())
        .chain(named.iter().map(|(_, v)| *v))
        .collect();
    let frame_shape = broadcast_collection_shape(m, &operands);
    let rank = std::iter::once(&weights)
        .chain(positional.iter())
        .chain(named.iter().map(|(_, v)| v))
        .filter_map(|&v| m.type_of(v))
        .map(outer_rank)
        .max()
        .unwrap_or(0);
    let BoundCall {
        measure,
        mut inputs,
        mut args,
    } = bind_call(m, head, positional, named)?;
    if !matches!(
        superposition_reference(m, measure, &mut Vec::new()),
        Some(SuperpositionReference::Counting | SuperpositionReference::Lebesgue)
    ) {
        return Err(refuse(
            measure,
            m,
            "ksuperpose kernel needs a common counting or Lebesgue reference",
        ));
    }
    let weight = if m.type_of(weights).is_some_and(|t| outer_rank(t) > 0) {
        cell_input(m, weights, &mut inputs, &mut args)?
    } else {
        weights
    };
    let weighted = graph::call(m, BuiltinId::Weighted, &[weight, measure]);
    let body = lower_measure_density(m, weighted, value)?;
    let terms = if inputs.is_empty() {
        body
    } else {
        map_body(m, body, inputs, args, rank)
    };
    if rank == 0 {
        return Ok(terms);
    }
    let terms = if rank > 1 {
        if let Some(shape) = frame_shape {
            m.set_type(
                terms,
                Type::Array {
                    shape: shape.into(),
                    elem: Box::new(Type::Scalar(ScalarType::Real)),
                },
            );
        }
        match flatten_terms(m, terms)? {
            Some(terms) => terms,
            None => return Ok(m.alloc(Node::Lit(Scalar::Real(f64::NEG_INFINITY)))),
        }
    } else {
        terms
    };
    Ok(graph::call(m, BuiltinId::Logsumexp, &[terms]))
}

/// logsumexp's public input is a vector. Enumerate a tensor's coordinates
/// with one shared gather body; the expression size depends on rank, not size.
pub(crate) fn flatten_terms(m: &mut Module, terms: NodeId) -> Result<Option<NodeId>, RefuseError> {
    let ty = m.type_of(terms).cloned().or_else(|| {
        flatppl_infer::infer_expression(m, terms, &[])
            .0
            .remove(&terms)
    });
    let shape = match ty.as_ref() {
        Some(Type::Array { shape, .. }) => shape
            .iter()
            .map(|d| match d {
                Dim::Static(n) => Some(*n),
                _ => None,
            })
            .collect::<Option<Vec<_>>>(),
        _ => None,
    }
    .ok_or_else(|| {
        refuse(
            terms,
            m,
            "multiple-axis ksuperpose needs a statically known broadcast shape",
        )
    })?;
    if shape.contains(&0) {
        return Ok(None);
    }
    let count = shape
        .iter()
        .try_fold(1u64, |n, d| n.checked_mul(u64::from(*d)))
        .and_then(|n| i64::try_from(n).ok())
        .ok_or_else(|| refuse(terms, m, "ksuperpose broadcast shape is too large"))?;
    let count = m.alloc(Node::Lit(Scalar::Int(count)));
    let zeros = graph::call(m, BuiltinId::Zeros, &[count]);
    let indices = graph::call(m, BuiltinId::Indicesof0, &[zeros]);
    let (label, reference, index) = placeholder(m, Type::Scalar(ScalarType::Integer));
    let coordinates = flat_coordinates(m, index, &shape);
    let tensor_type = Type::Array {
        shape: shape.iter().copied().map(Dim::Static).collect(),
        elem: Box::new(Type::Scalar(ScalarType::Real)),
    };
    let (tensor_label, tensor_ref, tensor) = placeholder(m, tensor_type);
    let mut selectors = vec![tensor];
    selectors.extend(coordinates);
    let cell = graph::call(m, BuiltinId::Get, &selectors);
    let singleton = graph::call(m, BuiltinId::Vector, &[terms]);
    Ok(Some(map_body(
        m,
        cell,
        vec![(label, reference), (tensor_label, tensor_ref)],
        vec![indices, singleton],
        1,
    )))
}

/// The one-based coordinates of a zero-based row-major flat `index` in `shape`.
pub(crate) fn flat_coordinates(m: &mut Module, index: NodeId, shape: &[u32]) -> Vec<NodeId> {
    let one = m.alloc(Node::Lit(Scalar::Int(1)));
    let mut stride = 1u64;
    let mut coordinates = Vec::with_capacity(shape.len());
    for &dim in shape.iter().rev() {
        let divisor = m.alloc(Node::Lit(Scalar::Int(stride as i64)));
        let quotient = graph::call(m, BuiltinId::Div, &[index, divisor]);
        let extent = m.alloc(Node::Lit(Scalar::Int(dim as i64)));
        let coordinate = graph::call(m, BuiltinId::Mod, &[quotient, extent]);
        coordinates.push(graph::call(m, BuiltinId::Add, &[coordinate, one]));
        stride *= u64::from(dim);
    }
    coordinates.reverse();
    coordinates
}

/// Specialize a score callback at its cell types before choosing the
/// reduction. Its inputs can be vectors even when each call is scalar.
pub(super) fn apply_cell_score(m: &mut Module, id: NodeId) -> Option<NodeId> {
    let c = graph::expect_call(m, id, BuiltinId::Broadcast)?;
    let (&head, args) = c.args.split_first()?;
    let args = args.to_vec();
    let named: Vec<_> = c.named.iter().map(|n| (n.name, n.value)).collect();
    let bound = bind_call(m, CallHead::User(head), &args, &named).ok()?;
    let query = crate::kernel::reduce_kernel_application(m, bound.measure)?;
    let Node::Call(c) = m.node(query) else {
        return None;
    };
    let [base, point] = *c.args else { return None };
    let op = c.head.builtin()?;
    if !matches!(op, BuiltinId::Logdensityof | BuiltinId::Densityof) {
        return None;
    }
    let mut score = lower_measure_density(m, base, point).ok()?;
    if op == BuiltinId::Densityof {
        score = graph::call(m, BuiltinId::Exp, &[score]);
    }
    if bound.inputs.is_empty() {
        return Some(score);
    }
    let rank = broadcast_collection_shape(m, &bound.args)?.len();
    Some(map_body(m, score, bound.inputs, bound.args, rank))
}

fn product_cell(m: &mut Module, id: NodeId) -> Option<BoundCall> {
    let c = graph::expect_call(m, id, BuiltinId::Broadcast)?;
    let (&head, args) = c.args.split_first()?;
    crate::kernel::resolve_reified(m, head)?;
    let args = args.to_vec();
    let named: Vec<_> = c.named.iter().map(|n| (n.name, n.value)).collect();
    bind_call(m, CallHead::User(head), &args, &named).ok()
}

pub(super) fn cell_measure(m: &mut Module, id: NodeId) -> Option<NodeId> {
    Some(product_cell(m, id)?.measure)
}

/// Broadcasting a measure callable forms the independent product of the
/// cell laws. Its mass is the product over the broadcast axes only.
pub(super) fn product_mass(m: &mut Module, id: NodeId) -> Option<NodeId> {
    let bound = product_cell(m, id)?;
    let mass = closed_form_totalmass(m, bound.measure)?;
    if bound.inputs.is_empty() {
        return Some(mass);
    }
    let rank = broadcast_collection_shape(m, &bound.args)?.len();
    let terms = map_body(m, mass, bound.inputs, bound.args, rank);
    Some(graph::call(m, BuiltinId::Prod, &[terms]))
}

struct BoundCall {
    measure: NodeId,
    inputs: Vec<(Symbol, Ref)>,
    args: Vec<NodeId>,
}

/// The scalar accepted by a distribution parameter, when the catalogue declares
/// one. Aggregate parameters and set-valued supports keep their own semantics.
fn scalar_parameter(ctor: CatalogueId, index: usize) -> Option<Type> {
    use flatppl_infer::ParamSet::*;
    if *flatppl_infer::distribution_param_ranks_of(ctor)?.get(index)? != 0 {
        return None;
    }
    let kind = match flatppl_infer::distribution_param_sets_of(ctor)?.get(index)? {
        Reals | PosReals | NonNegReals | UnitInterval | Interval(..) => ScalarType::Real,
        Integers | PosIntegers | NonNegIntegers => ScalarType::Integer,
        Booleans => ScalarType::Boolean,
        Unconstrained | StdSimplex | PosDefinite => return None,
    };
    Some(Type::Scalar(kind))
}

fn bind_call(
    m: &mut Module,
    head: CallHead,
    positional: &[NodeId],
    named: &[(Symbol, NodeId)],
) -> Result<BoundCall, RefuseError> {
    let ctor = graph::constructor_of_head(m, head);
    let names: Option<Vec<Symbol>> = match (ctor, head) {
        (Some(ctor), _) => flatppl_infer::constructor_param_names_of(ctor)
            .map(|names| names.iter().map(|n| m.intern(n)).collect()),
        (None, CallHead::User(node)) => crate::kernel::resolve_reified(m, node)
            .map(|k| k.inputs.iter().map(|(n, _)| *n).collect()),
        _ => None,
    };
    let mut inputs = Vec::new();
    let mut args = Vec::new();
    // Keep each scalar constructor parameter visible to density rewrites.
    // Broadcast already repeats scalars over the collection's axes.
    let mapped = ctor.is_some()
        && positional
            .iter()
            .copied()
            .chain(named.iter().map(|&(_, v)| v))
            .any(|v| {
                matches!(
                    known_type(m, v),
                    Some(Type::Array { .. } | Type::Table { .. })
                )
            });
    let mut bind = |m: &mut Module, value, index: Option<usize>| {
        let (resolved, _) = resolve_ref_chain(m, value);
        let param = || ctor.zip(index).and_then(|(c, i)| scalar_parameter(c, i));
        let cell = match known_type(m, value).or_else(|| known_type(m, resolved)) {
            Some(Type::Array { .. } | Type::Table { .. }) => {
                return cell_input(m, value, &mut inputs, &mut args);
            }
            Some(cell @ Type::Scalar(_)) if mapped && param().is_some() => cell,
            None | Some(Type::Any | Type::Deferred | Type::Var(_))
                if !matches!(m.node(resolved), Node::Const(_))
                    && !matches!(m.type_of(resolved), Some(Type::Measure { .. })) =>
            {
                // Callable specialization can reveal the operand's frame later.
                // Ordinary broadcast repeats a scalar and zips a collection.
                param().ok_or_else(|| {
                    refuse(
                        value,
                        m,
                        "density broadcast cannot determine whether an operand is a collection",
                    )
                })?
            }
            _ => return Ok(value),
        };
        let (label, reference, point) = placeholder(m, cell);
        inputs.push((label, reference));
        args.push(value);
        Ok(point)
    };
    let mixed: Vec<_> = if !positional.is_empty() && !named.is_empty() {
        names
            .as_ref()
            .filter(|ns| ns.len() >= positional.len())
            .map(|ns| {
                positional
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (ns[i], v))
                    .chain(named.iter().copied())
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let (positional, named) = if mixed.is_empty() {
        (positional, named)
    } else {
        (&[][..], mixed.as_slice())
    };
    let positional = positional
        .iter()
        .enumerate()
        .map(|(i, &value)| bind(m, value, Some(i)))
        .collect::<Result<Vec<_>, RefuseError>>()?;
    let named = named
        .iter()
        .map(|&(name, value)| {
            Ok(NamedArg {
                kind: NamedKind::Kwarg,
                name,
                value: bind(
                    m,
                    value,
                    names
                        .as_ref()
                        .and_then(|ns| ns.iter().position(|n| *n == name)),
                )?,
            })
        })
        .collect::<Result<Vec<_>, RefuseError>>()?;
    let measure = m.alloc(Node::Call(Call {
        head,
        args: positional.into(),
        named: named.into(),
        inputs: None,
    }));
    Ok(BoundCall {
        measure,
        inputs,
        args,
    })
}

pub(crate) fn cell_input(
    m: &mut Module,
    values: NodeId,
    inputs: &mut Vec<(Symbol, Ref)>,
    args: &mut Vec<NodeId>,
) -> Result<NodeId, RefuseError> {
    let (resolved, _) = resolve_ref(m, values);
    let ty = known_type(m, values).or_else(|| known_type(m, resolved));
    let point = match ty {
        Some(Type::Array { elem, .. }) => {
            let (label, reference, value) = placeholder(m, *elem);
            inputs.push((label, reference));
            args.push(values);
            value
        }
        Some(Type::Table { columns, .. }) => {
            // Broadcast the columns, not a table value. The density receives
            // a syntactic record so record-law lowering can resolve fields.
            let visible =
                graph::expect_call(m, resolved, BuiltinId::Table).map(|c| c.named.to_vec());
            let mut fields = Vec::new();
            for (name, ty) in columns.iter() {
                let (label, reference, value) = placeholder(m, ty.clone());
                inputs.push((label, reference));
                let column = match visible
                    .as_ref()
                    .and_then(|xs| xs.iter().find(|x| x.name == *name))
                {
                    Some(field) => field.value,
                    None => {
                        let key = m.alloc(Node::Lit(Scalar::Str(m.resolve(*name).into())));
                        graph::call(m, BuiltinId::Get, &[values, key])
                    }
                };
                args.push(column);
                fields.push(NamedArg {
                    kind: NamedKind::Field,
                    name: *name,
                    value,
                });
            }
            let head = CallHead::Builtin(flatppl_core::BuiltinId::Record);
            m.alloc(Node::Call(Call {
                head,
                args: vec![].into(),
                named: fields.into(),
                inputs: None,
            }))
        }
        _ => {
            return Err(refuse(
                values,
                m,
                "density broadcast needs an array or table",
            ));
        }
    };
    Ok(point)
}

fn sum_density_with(
    m: &mut Module,
    measure: NodeId,
    values: NodeId,
    mut inputs: Vec<(Symbol, Ref)>,
    mut args: Vec<NodeId>,
) -> Result<NodeId, RefuseError> {
    let (resolved, _) = resolve_ref(m, values);
    let rank = match m.type_of(values).or_else(|| m.type_of(resolved)) {
        Some(Type::Array { shape, .. }) => shape.len(),
        _ => 1,
    };
    // §04: "All collection arguments ... must have the same number of axes." A
    // matrix observed for a vector of vector-valued cells breaks it, since the
    // matrix is iterated by element, not by row.
    for &arg in &args {
        let (arg_resolved, _) = resolve_ref(m, arg);
        let axes = match known_type(m, arg).or_else(|| known_type(m, arg_resolved)) {
            Some(Type::Array { shape, .. }) => shape.len(),
            Some(Type::Table { .. }) => 1,
            _ => continue,
        };
        if axes != rank {
            return Err(refuse(
                values,
                m,
                &format!(
                    "density broadcast: the observation has {rank} axes but the broadcast \
                     operands have {axes}, and §04 broadcasting needs the same number of axes. \
                     A matrix is iterated by element, so observe an array of arrays, one per \
                     cell (for example `pair.(u, v)` with `pair(a, b) = [a, b]`), not a matrix"
                ),
            ));
        }
    }
    let point = cell_input(m, values, &mut inputs, &mut args)?;
    let body = lower_measure_density(m, measure, point)?;
    let mapped = map_body(m, body, inputs, args, rank);
    Ok(graph::call(m, BuiltinId::Sum, &[mapped]))
}

/// Map a scalar body, keeping captured arrays outside its cell axes.
pub(crate) fn map_body(
    m: &mut Module,
    body: NodeId,
    inputs: Vec<(Symbol, Ref)>,
    args: Vec<NodeId>,
    rank: usize,
) -> NodeId {
    let (function, mut args) = closed_function(m, body, inputs, args, Lift::Cells(rank));
    args.insert(0, function);
    graph::call(m, BuiltinId::Broadcast, &args)
}

/// How [`closed_function`] passes a captured value into the function.
#[derive(Clone, Copy)]
pub(crate) enum Lift {
    /// One more input per capture, its argument a length-one array of this
    /// rank, which a broadcast repeats at every cell.
    Cells(usize),
    /// One final input, a record of every capture, passed whole: the explicit
    /// callback parameter `p` of `scan(f, init, xs, p)` (spec §04 "Explicit
    /// callback parameters").
    Parameter,
}

/// `functionof(body)` over `inputs`, with every captured non-fixed value lifted
/// to an argument as `lift` says. Returns the function and the arguments.
pub(crate) fn closed_function(
    m: &mut Module,
    body: NodeId,
    mut inputs: Vec<(Symbol, Ref)>,
    mut args: Vec<NodeId>,
    lift: Lift,
) -> (NodeId, Vec<NodeId>) {
    let mut replacements = Vec::new();
    let mut parameters = Vec::new();
    for (capture, value) in captures(m, body, &inputs, matches!(lift, Lift::Cells(_))) {
        let (resolved, _) = resolve_ref_chain(m, value);
        // Closed support sets and other fixed module bindings remain global.
        // In particular, a set must not become a runtime tensor argument.
        if matches!(
            capture,
            Capture::Reference(Ref {
                ns: RefNs::SelfMod,
                ..
            })
        ) && m.phase_of(resolved) == Some(flatppl_core::Phase::Fixed)
        {
            continue;
        }
        // A later posterior substitution can turn module references into
        // outer locals. Keep those references in arguments, outside this
        // boundary, and bind fresh placeholders inside the shared body.
        let ty = m
            .type_of(value)
            .or_else(|| m.type_of(resolved))
            .cloned()
            .unwrap_or(Type::Any);
        let actual = match capture {
            Capture::Reference(reference) => m.alloc(Node::Ref(reference)),
            Capture::Expression(id) => id,
        };
        m.set_type(actual, ty.clone());
        let Lift::Cells(rank) = lift else {
            parameters.push((capture, ty, actual));
            continue;
        };
        let (label, local, replacement) = placeholder(m, ty);
        inputs.push((label, local));
        replacements.push((capture, replacement));
        let mut singleton = graph::call(m, BuiltinId::Vector, &[actual]);
        if rank > 1 {
            let leading = m.alloc(Node::Lit(Scalar::Int((rank - 1) as i64)));
            let trailing = m.alloc(Node::Lit(Scalar::Int(0)));
            singleton = graph::call(m, BuiltinId::Addaxes, &[singleton, leading, trailing]);
        }
        args.push(singleton);
    }
    if !parameters.is_empty() {
        let names: Vec<Symbol> = (0..parameters.len())
            .map(|i| m.intern(&format!("p{i}")))
            .collect();
        let fields: Vec<(Symbol, Type)> = names
            .iter()
            .zip(&parameters)
            .map(|(&name, (_, ty, _))| (name, ty.clone()))
            .collect();
        let (label, local, record) = placeholder(m, Type::Record(fields.into()));
        inputs.push((label, local));
        let mut actuals = Vec::with_capacity(parameters.len());
        for (&name, (capture, ty, actual)) in names.iter().zip(parameters) {
            let key = m.alloc(Node::Lit(Scalar::Str(m.resolve(name).into())));
            let field = graph::call(m, BuiltinId::Get, &[record, key]);
            m.set_type(field, ty);
            replacements.push((capture, field));
            actuals.push((name, actual));
        }
        args.push(build_record(m, &actuals));
    }
    let body = crate::driver::map_tree(m, body, &mut |m, id| {
        replacements
            .iter()
            .find_map(|(capture, value)| {
                let matches = match capture {
                    Capture::Reference(reference) => m.node(id) == &Node::Ref(*reference),
                    Capture::Expression(expression) => *expression == id,
                };
                matches.then_some(*value)
            })
            .or_else(|| matches!(m.node(id), Node::Call(c) if c.is_reification()).then_some(id))
    });
    let head = CallHead::Builtin(flatppl_core::BuiltinId::Functionof);
    let function = m.alloc(Node::Call(Call {
        head,
        args: vec![body].into(),
        named: vec![].into(),
        inputs: Some(Inputs::Spec(inputs.into())),
    }));
    (function, args)
}
