//! Fixed gather partitions reuse scalar-family reductions on occupied groups.

mod common_normal;
mod lines;

use std::collections::HashMap;

use super::{
    Cells, Expr, Factor, Reducer, call, map, materialize, op, per_cell, resolve,
    resolve_record_field, select_packed,
};
use flatppl_core::{BuiltinId, ConstRef};
use flatppl_core::{
    Call, CallHead, Dim, Inputs, Module, Node, NodeId, Ref, ScalarType, Type, ValueSet,
};

// A small selector evaluator. It never follows a promoted query input's RHS.
pub(super) fn fixed_indices(m: &Module, id: NodeId, r: &Reducer) -> Option<Vec<i64>> {
    crate::fixed_values::fixed_indices(m, id, &r.boundary)
}

fn uses(m: &Module, root: NodeId, local: Ref) -> bool {
    let mut pending = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        match m.node(id) {
            Node::Ref(r) if *r == local => return true,
            Node::Call(c) if matches!(&c.inputs, Some(Inputs::Spec(xs)) if xs.iter().any(|(_,r)| *r==local)) =>
                {}
            node => pending.extend(node.children()),
        }
    }
    false
}

/// Lift only known indexing and reify point expressions with their used inputs.
/// Blind vector substitution would change scalar arithmetic inside a lambda.
pub(super) fn factor(m: &mut Module, id: NodeId, r: &Reducer) -> Option<Factor> {
    if let Some(f) = per_cell(m, id, &r.boundary) {
        return Some(f);
    }
    let sum = call(m, id, "sum")?;
    let [arg] = *sum.args else { return None };
    let broadcast = call(m, resolve(m, arg, &r.boundary), "broadcast")?.clone();
    let (head, operands) = broadcast.args.split_first()?;
    let function = call(m, resolve(m, *head, &r.boundary), "functionof")?.clone();
    let (Some(Inputs::Spec(inputs)), [body]) = (&function.inputs, function.args.as_ref()) else {
        return None;
    };
    if inputs.len() != operands.len() {
        return None;
    }
    let body = call(m, *body, "builtin_logdensityof")?;
    let [kernel, record, point] = *body.args else {
        return None;
    };
    let Node::Const(constructor) = *m.node(kernel) else {
        return None;
    };
    let record = call(m, record, "record")?.clone();
    let operand = |m: &Module, id| {
        inputs
            .iter()
            .position(|(_, r)| matches!(m.node(id),Node::Ref(v) if v==r))
            .map(|i| operands[i])
    };
    let held = |m: &Module, id| {
        if let Some(value) = operand(m, id) {
            let c = call(m, resolve(m, value, &r.boundary), "vector")?;
            let [value] = *c.args else { return None };
            Some(value)
        } else {
            super::data_only(m, id, &r.boundary, &r.boundary).then_some(id)
        }
    };
    let mut parameters = Vec::new();
    for a in &record.named {
        let value = if let Some(value) = operand(m, a.value) {
            value
        } else if let Some((c, head)) = call(m, a.value, "get")
            .map(|c| (c, "get"))
            .or_else(|| call(m, a.value, "get0").map(|c| (c, "get0")))
        {
            let [array, selector] = *c.args else {
                return None;
            };
            let array = held(m, array)?;
            // Resolve a local selector, including fixed g[i] composition.
            let selector = if let Some(value) = operand(m, selector) {
                value
            } else if let Some((c, head)) = call(m, selector, "get")
                .map(|c| (c, "get"))
                .or_else(|| call(m, selector, "get0").map(|c| (c, "get0")))
            {
                let [values, indices] = *c.args else {
                    return None;
                };
                let values = held(m, values)?;
                let indices = operand(m, indices)?;
                materialize(m, op(head, [Expr::Node(values), Expr::Node(indices)]))
            } else {
                selector
            };
            let indices = fixed_indices(m, selector, r)?;
            materialize(
                m,
                op(
                    head,
                    [
                        Expr::Node(array),
                        op("vector", indices.into_iter().map(Expr::Integer)),
                    ],
                ),
            )
        } else if matches!(m.type_of(a.value), Some(Type::Scalar(_)))
            && super::data_only(m, a.value, &r.boundary, &r.boundary)
        {
            a.value
        } else {
            return None;
        };
        flatppl_infer::annotate_rebuilt(m, value);
        parameters.push((a.name, value));
    }
    let observed = if let Some(value) = operand(m, point) {
        value
    } else {
        let used = inputs
            .iter()
            .zip(operands)
            .filter(|((_, local), _)| uses(m, point, *local))
            .collect::<Vec<_>>();
        if used.is_empty() {
            return None;
        }
        let inputs = used
            .iter()
            .map(|((name, local), _)| (*name, *local))
            .collect::<Vec<_>>();
        let args = used.iter().map(|(_, value)| **value).collect::<Vec<_>>();
        let head = flatppl_core::BuiltinId::Functionof;
        let function = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(head),
            args: vec![point].into(),
            named: vec![].into(),
            inputs: Some(Inputs::Spec(inputs.into())),
        }));
        flatppl_core::graph::build_call(m, "broadcast", &[vec![function], args].concat())
    };
    flatppl_infer::annotate_rebuilt(m, observed);
    Some(Factor {
        constructor,
        parameters,
        observed,
    })
}

enum Parameter {
    Shared(NodeId),
    Gather {
        array: NodeId,
        indices: Vec<i64>,
        elem: Type,
        set: ValueSet,
    },
}

pub(super) fn gather_parts(
    m: &Module,
    value: NodeId,
    r: &Reducer,
) -> Option<(NodeId, NodeId, i64)> {
    let id = resolve(m, value, &r.boundary);
    if let Some((c, origin)) = call(m, id, "get")
        .map(|c| (c, 1))
        .or_else(|| call(m, id, "get0").map(|c| (c, 0)))
    {
        let [array, indices] = *c.args else {
            return None;
        };
        Some((array, indices, origin))
    } else {
        let c = call(m, id, "broadcast")?;
        let [head, array, indices] = *c.args else {
            return None;
        };
        let origin = match m.const_ref(head) {
            Some(ConstRef::Builtin(BuiltinId::Get)) => 1,
            Some(ConstRef::Builtin(BuiltinId::Get0)) => 0,
            _ => return None,
        };
        let wrapped = call(m, resolve(m, array, &r.boundary), "vector")?;
        let [array] = *wrapped.args else { return None };
        Some((array, indices, origin))
    }
}

fn gather(m: &Module, value: NodeId, r: &Reducer, count: usize) -> Option<Parameter> {
    let (array, indices, origin) = gather_parts(m, value, r)?;
    let Type::Array { shape, elem } = m.type_of(array)? else {
        return None;
    };
    let [Dim::Static(size)] = shape.as_ref() else {
        return None;
    };
    if !matches!(
        elem.as_ref(),
        Type::Scalar(ScalarType::Real | ScalarType::Integer)
    ) {
        return None;
    }
    let indices = fixed_indices(m, indices, r)?
        .into_iter()
        .map(|index| index.checked_add(1 - origin))
        .collect::<Option<Vec<_>>>()?;
    if indices.len() != count || indices.iter().any(|&k| k < 1 || k > i64::from(*size)) {
        return None;
    }
    let set = match m.valueset_of(array) {
        Some(ValueSet::CartPow(set, _)) => set.as_ref().clone(),
        _ => ValueSet::Reals,
    };
    Some(Parameter::Gather {
        array,
        indices,
        elem: elem.as_ref().clone(),
        set,
    })
}

/// Count each (group, outcome) once at the preparation boundary. The score
/// keeps ordered Bernoulli factors, without a binomial coefficient.
fn runtime_bernoulli(r: &mut Reducer, m: &mut Module, f: &Factor) -> Option<NodeId> {
    if !r.preparing || m.resolve(f.constructor) != "Bernoulli" {
        return None;
    }
    let partition = super::runtime_partition::Partition::new(m, f, r, ScalarType::Boolean)?;
    let [(name, array, true)] = *partition.parameters else {
        return None;
    };
    if partition.labels.groups >= partition.count
        || (partition.labels.groups > 64 && 2 * partition.labels.groups >= partition.count)
    {
        return None;
    }
    let counts = runtime_bernoulli_counts(r, m, f.observed, &partition);
    let end = map("mul", [Expr::Integer(2), partition.axes()]);
    let mut weighted = |indices, success| {
        let count = op("get", [counts.clone(), indices]);
        let empty = map("iszero", [count.clone()]);
        let p = map("ifelse", [empty, super::num(0.5), Expr::Node(array)]);
        let point = Expr::Node(m.alloc(Node::Lit(flatppl_core::Scalar::Bool(success))));
        let density = super::runtime_partition::anchors(r, m, f, &[(name, p)], point);
        map("mul", [count, density])
    };
    let no = weighted(map("sub", [end.clone(), Expr::Integer(1)]), false);
    let yes = weighted(end, true);
    let terms = map("add", [no, yes]);
    r.count += 1;
    r.rule = Some(("runtime grouped Bernoulli counts", None));
    Some(materialize(m, op("sum", [terms])))
}

pub(super) fn runtime_bernoulli_counts(
    r: &mut Reducer,
    m: &mut Module,
    observed: NodeId,
    partition: &super::runtime_partition::Partition,
) -> Expr {
    let keys = partition.keys(m, observed);
    r.summary_for(
        m,
        &keys,
        "runtime_bernoulli_counts",
        partition.outcomes(2, map("integer", [Expr::Node(observed)])),
    )
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<NodeId> {
    let Some(f) = factor(m, id, r) else {
        link_law(r, m, id);
        return None;
    };
    lines::reduce(r, m, &f).or_else(|| reduce_factor(r, m, &f))
}

/// A §09 logit or log regression law scores its cells with a probability or
/// rate that varies by design row: neither a shared scalar nor a gather. Its
/// cell form stops here, so the law reports the same reason.
fn link_law(r: &mut Reducer, m: &Module, id: NodeId) {
    let Some(density) = call(m, id, "builtin_logdensityof") else {
        return;
    };
    let [kernel, _, observed] = *density.args else {
        return;
    };
    let link = matches!(m.node(kernel), Node::Const(s)
        if matches!(m.resolve(*s), "BernoulliLogitGLM" | "PoissonLogGLM"));
    let cells = matches!(m.type_of(observed), Some(Type::Array { shape, .. })
        if matches!(shape.as_ref(), [Dim::Static(n)] if *n >= 2));
    if link && cells {
        r.fallback = "parameters need shared scalars or fixed, in-range gather selectors";
    }
}

/// Indices are checked and one-based. Keep the first occurrence order even
/// when a sparse or shuffled subset of labels is occupied.
fn partition(selectors: &[&[i64]], count: usize) -> Vec<(Vec<i64>, Vec<usize>)> {
    let mut groups = Vec::<(Vec<i64>, Vec<usize>)>::new();
    if let &[labels] = selectors
        && let Some(&max) = labels.iter().max()
        && max <= count as i64
    {
        let mut sizes = vec![0; max as usize];
        for &label in labels {
            sizes[label as usize - 1] += 1;
        }
        let mut positions = vec![None; max as usize];
        for (i, &label) in labels.iter().enumerate() {
            let k = label as usize - 1;
            let at = *positions[k].get_or_insert_with(|| {
                groups.push((vec![label], Vec::with_capacity(sizes[k])));
                groups.len() - 1
            });
            groups[at].1.push(i);
        }
    } else {
        let mut lookup = HashMap::new();
        let mut key = Vec::with_capacity(selectors.len());
        for i in 0..count {
            key.clear();
            key.extend(selectors.iter().map(|column| column[i]));
            let at = if let Some(&at) = lookup.get(&key) {
                at
            } else {
                let at = groups.len();
                groups.push((key.clone(), Vec::new()));
                lookup.insert(key.clone(), at);
                at
            };
            groups[at].1.push(i);
        }
    }
    groups
}

pub(super) fn reduce_factor(r: &mut Reducer, m: &mut Module, f: &Factor) -> Option<NodeId> {
    if let Some(value) = runtime_bernoulli(r, m, f) {
        return Some(value);
    }
    let Type::Array { shape, elem } = m.type_of(f.observed)?.clone() else {
        return None;
    };
    let [Dim::Static(count)] = shape.as_ref() else {
        return None;
    };
    let count = *count as usize;
    if count < 2 {
        return None;
    }
    let root = resolve_record_field(m, f.observed, &r.boundary);
    let literal = Cells::of(m, root);
    r.fallback = "parameters need shared scalars or fixed, in-range gather selectors";
    // A gather-shaped parameter makes this grouping's factor, in range or not.
    r.grouped_claim = f
        .parameters
        .iter()
        .any(|&(_, value)| gather_parts(m, value, r).is_some());
    let parameters = f
        .parameters
        .iter()
        .map(|&(name, value)| {
            Some((
                name,
                match r.scalar(m, value) {
                    Some(value) => Parameter::Shared(value),
                    None if m.resolve(name) == "support" => Parameter::Shared(value),
                    None => gather(m, value, r, count)?,
                },
            ))
        })
        .collect::<Option<Vec<_>>>()?;
    if !parameters
        .iter()
        .any(|(_, p)| matches!(p, Parameter::Gather { .. }))
    {
        r.fallback = "unsupported representation, support proof, or numerical range";
        return None;
    }
    if !r.data_only(m, f.observed) {
        r.fallback = "observations depend on a scoring input";
        return None;
    }
    if !r.preparing && !r.fixed(m, f.observed) {
        r.fallback = "runtime observations require explicit preparation for grouping";
        return None;
    }
    let selectors = parameters
        .iter()
        .filter_map(|(_, p)| match p {
            Parameter::Gather { indices, .. } => Some(indices.as_slice()),
            _ => None,
        })
        .collect::<Vec<_>>();
    let groups = partition(&selectors, count);
    if groups.len() == count {
        r.fallback = "every occupied parameter tuple occurs only once";
        return None;
    }
    let partition = super::GroupPartition {
        observations: count,
        groups: groups.len(),
        singletons: groups
            .iter()
            .filter(|(_, positions)| positions.len() == 1)
            .count(),
    };
    if let Some(value) = common_normal::reduce(r, m, f, &parameters, &groups) {
        r.count += groups.len();
        r.rule = Some(("grouped Normal with common scale", Some(partition)));
        return Some(value);
    }
    r.fallback = "an occupied group fails the family support or numerical guard";
    // A later bucket can fail a family-specific numerical guard. Commit the
    // whole partition only after every occupied bucket has a valid reduction.
    let mut candidate = m.clone();
    let mut reducer = r.clone();
    let mut terms = Vec::new();
    for (keys, positions) in groups {
        let mut key = keys.into_iter();
        let values = parameters
            .iter()
            .map(|(name, p)| {
                let value = match p {
                    Parameter::Shared(value) => *value,
                    Parameter::Gather {
                        array, elem, set, ..
                    } => {
                        let index = key.next()?;
                        let resolved = resolve(&candidate, *array, &reducer.boundary);
                        let position = usize::try_from(index - 1).ok()?;
                        if let Some(value) = candidate.vector_element(resolved, position)
                            && candidate.type_of(value) == Some(elem)
                        {
                            return Some((*name, value));
                        }
                        let value = materialize(
                            &mut candidate,
                            op("get", [Expr::Node(*array), Expr::Integer(index)]),
                        );
                        candidate.set_type(value, elem.clone());
                        candidate.set_valueset(value, set.clone());
                        value
                    }
                };
                Some((*name, value))
            })
            .collect::<Option<Vec<_>>>()?;
        let observed = if let Some(Cells::Packed(p)) = &literal {
            let real = matches!(elem.as_ref(), Type::Scalar(ScalarType::Real));
            select_packed(&mut candidate, p, &positions, real)?
        } else if let Some(Cells::Nodes(items)) = &literal {
            let items = positions
                .iter()
                .map(|&i| {
                    let value = items[i];
                    if matches!(elem.as_ref(), Type::Scalar(ScalarType::Real))
                        && !matches!(
                            candidate.type_of(value),
                            Some(Type::Scalar(ScalarType::Real))
                        )
                    {
                        op("real", [Expr::Node(value)])
                    } else {
                        Expr::Node(value)
                    }
                })
                .collect::<Vec<_>>();
            materialize(&mut candidate, op("vector", items))
        } else {
            materialize(
                &mut candidate,
                op(
                    "get",
                    [
                        Expr::Node(f.observed),
                        op(
                            "vector",
                            positions.iter().map(|i| Expr::Integer(*i as i64 + 1)),
                        ),
                    ],
                ),
            )
        };
        let size = Dim::Static(u32::try_from(positions.len()).ok()?);
        candidate.set_type(
            observed,
            Type::Array {
                shape: vec![size].into(),
                elem: elem.clone(),
            },
        );
        if let Some(ValueSet::CartPow(set, _)) = m.valueset_of(f.observed) {
            candidate.set_valueset(observed, ValueSet::CartPow(set.clone(), size));
        }
        let factor = Factor {
            constructor: f.constructor,
            parameters: values,
            observed,
        };
        let value = if positions.len() == 1 {
            let point = reducer.summary(
                &mut candidate,
                observed,
                "grouped_singleton",
                op("get", [Expr::Node(observed), Expr::Integer(1)]),
            );
            let value = reducer.anchor(&mut candidate, &factor, &factor.parameters, point);
            reducer.count += 1;
            materialize(&mut candidate, value)
        } else {
            if let Some(value) = super::scalar::reduce_factor(&mut reducer, &mut candidate, &factor)
            {
                reducer.count += 1;
                materialize(&mut candidate, value)
            } else if let Some(value) = reducer.reduce_moment_factor(&mut candidate, &factor) {
                value
            } else if let Some(value) =
                super::histogram::reduce(&mut reducer, &mut candidate, &factor)
            {
                reducer.count += 1;
                materialize(&mut candidate, value)
            } else {
                let Some(value) = super::poisson::reduce(&mut reducer, &mut candidate, &factor)
                else {
                    // Keep the failed guard, but discard every candidate edit.
                    r.fallback = reducer.fallback;
                    return None;
                };
                value
            }
        };
        terms.push(value);
    }
    let result = super::vectorize::sum_terms(&mut candidate, &terms, m.node_count());
    *m = candidate;
    *r = reducer;
    r.rule = Some(("grouped scalar summaries", Some(partition)));
    Some(result)
}
