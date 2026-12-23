//! Score duplicate fixed events with the existing mapped density and its original captures.

use std::collections::{HashMap, HashSet};

use flatppl_core::{
    BuiltinId, Call, ConstRef, Dim, Inputs, Module, Node, NodeId, ScalarType, Type,
};

use super::repeated::{Atom, atom, literal_atom};
use super::{
    Cells, Expr, GroupPartition, Reducer, call, map, materialize, op, resolve, resolve_record_field,
};

fn extent(m: &Module, id: NodeId) -> Option<usize> {
    let Type::Array { shape, .. } = m.type_of(id)? else {
        return None;
    };
    let [Dim::Static(n)] = **shape else {
        return None;
    };
    Some(n as usize)
}

/// The cells of a literal vector of scalars, written or packed.
fn cell_atoms(m: &Module, r: &Reducer, id: NodeId) -> Option<Vec<Atom>> {
    match Cells::of(m, id)? {
        Cells::Nodes(nodes) => nodes.iter().map(|&v| atom(m, r, v, 0)).collect(),
        Cells::Packed(cells) => cells.iter().map(|v| literal_atom(&v)).collect(),
    }
}

/// The scalar leaves in logical matrix row order, including column-major input data.
fn matrix_rows(m: &Module, r: &Reducer, matrix: NodeId) -> Option<Vec<Vec<Atom>>> {
    let matrix = resolve_record_field(m, matrix, &r.boundary);
    let c = call(m, matrix, "array")?;
    let [flat, size, order] = *c.args else {
        return None;
    };
    let sizes = super::grouped::fixed_indices(m, size, r)?;
    let [rows, cols] = sizes.as_slice() else {
        return None;
    };
    let (rows, cols) = (usize::try_from(*rows).ok()?, usize::try_from(*cols).ok()?);
    let data = cell_atoms(m, r, resolve(m, flat, &r.boundary))?;
    if rows.checked_mul(cols)? != data.len() || cols == 0 {
        return None;
    }
    match super::grouped::fixed_indices(m, order, r)?.as_slice() {
        [1, 2] => Some(data.chunks_exact(cols).map(|row| row.to_vec()).collect()),
        [2, 1] => Some(
            (0..rows)
                .map(|i| (0..cols).map(|j| data[j * rows + i]).collect())
                .collect(),
        ),
        _ => None,
    }
}

fn literal_key(m: &Module, r: &Reducer, id: NodeId) -> Option<Vec<Atom>> {
    let vector = resolve(m, id, &r.boundary);
    if Cells::of(m, vector).is_some() {
        cell_atoms(m, r, vector)
    } else {
        Some(vec![atom(m, r, id, 0)?])
    }
}

fn event_keys(m: &Module, r: &Reducer, id: NodeId, n: usize) -> Option<Vec<Vec<Atom>>> {
    let id = resolve_record_field(m, id, &r.boundary);
    match Cells::of(m, id) {
        Some(Cells::Nodes(rows)) => return rows.iter().map(|&v| literal_key(m, r, v)).collect(),
        Some(Cells::Packed(cells)) => {
            return cells
                .iter()
                .map(|v| literal_atom(&v).map(|v| vec![v]))
                .collect();
        }
        None => {}
    }
    if let Some(map) = call(m, id, "broadcast") {
        // i -> A[i,:], mapped over the complete row indices in their original order.
        let [function, indices] = *map.args else {
            return None;
        };
        let fc = call(m, resolve(m, function, &r.boundary), "functionof")?;
        let (Some(Inputs::Spec(inputs)), [body]) = (&fc.inputs, &*fc.args) else {
            return None;
        };
        let [(_, input)] = **inputs else { return None };
        let [matrix, i, all] = *call(m, *body, "get")?.args else {
            return None;
        };
        if m.node(i) != &Node::Ref(input)
            || m.const_ref(all) != Some(ConstRef::Builtin(BuiltinId::All))
        {
            return None;
        }
        let [array] = *call(m, resolve(m, indices, &r.boundary), "indicesof")?.args else {
            return None;
        };
        if extent(m, array)? != n || !r.fixed(m, array) {
            return None;
        }
        return matrix_rows(m, r, matrix);
    }
    // Integer row totals admit exact grouping even when different histories have the same total.
    let [sum, axes, indexed] = *call(m, id, "aggregate")?.args else {
        return None;
    };
    if m.const_ref(sum) != Some(ConstRef::Builtin(BuiltinId::Sum)) {
        return None;
    }
    let [axis] = *call(m, axes, "vector")?.args else {
        return None;
    };
    let [matrix, row, col] = *call(m, indexed, "get")?.args else {
        return None;
    };
    let (Node::Axis(kept), Node::Axis(i), Node::Axis(j)) = (m.node(axis), m.node(row), m.node(col))
    else {
        return None;
    };
    if kept != i || i == j || i.variance.is_some() || j.variance.is_some() {
        return None;
    }
    matrix_rows(m, r, matrix)?
        .into_iter()
        .map(|row| {
            let total = row.into_iter().try_fold(0i64, |sum, cell| match cell {
                Atom::Integer(x) => sum.checked_add(x),
                _ => None,
            })?;
            Some(vec![Atom::Integer(total)])
        })
        .collect()
}

/// The scalar callback must actually score a density. Ordinary maps and their outputs stay shared.
pub(super) fn scores_density(m: &Module, body: NodeId) -> bool {
    let mut density = false;
    let mut stack = vec![body];
    let mut seen = HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if call(m, id, "builtin_sample").is_some()
            || matches!(
                m.const_ref(id),
                Some(ConstRef::Builtin(BuiltinId::BuiltinSample) | ConstRef::Sample(_))
            )
        {
            return false;
        }
        if call(m, id, "builtin_logdensityof").is_some()
            || m.const_ref(id) == Some(ConstRef::Builtin(BuiltinId::BuiltinLogdensityof))
        {
            density = true;
        }
        m.for_each_child(id, |child| stack.push(child));
    }
    density
}

fn cell_map<'a>(
    m: &'a Module,
    id: NodeId,
    boundary: &HashSet<flatppl_core::Symbol>,
) -> Option<&'a Call> {
    let [arg] = *call(m, id, "sum")?.args else {
        return None;
    };
    let mapped = resolve(m, arg, boundary);
    let Type::Array { shape, elem } = m.type_of(mapped)? else {
        return None;
    };
    if shape.len() != 1 || **elem != Type::Scalar(ScalarType::Real) {
        return None;
    }
    let c = call(m, mapped, "broadcast")?;
    let (head, args) = c.args.split_first()?;
    let function = call(m, resolve(m, *head, boundary), "functionof")?;
    let (Some(Inputs::Spec(inputs)), [body]) = (&function.inputs, &*function.args) else {
        return None;
    };
    (c.named.is_empty()
        && inputs.len() == args.len()
        && call(m, *body, "builtin_logdensityof").is_none()
        && scores_density(m, *body))
    .then_some(c)
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<NodeId> {
    let operands = &cell_map(m, id, &r.boundary)?.args;
    let (&function, args) = operands.split_first()?;
    let (&observed, captures) = args.split_first()?;
    let n = extent(m, observed)?;
    if n < 2 || !captures.iter().all(|&id| extent(m, id) == Some(1)) {
        return None;
    }
    let Type::Array { elem, .. } = m.type_of(observed)? else {
        return None;
    };
    match &**elem {
        Type::Scalar(_) => {}
        Type::Array { shape, elem } if shape.len() == 1 && matches!(&**elem, Type::Scalar(_)) => {}
        _ => return None,
    }
    let keys = event_keys(m, r, observed, n)?;
    if keys.len() != n {
        return None;
    }
    let mut counts = Vec::new();
    let mut reps = Vec::new();
    let mut groups = HashMap::new();
    let mut last_group = 0;
    for (i, key) in keys.into_iter().enumerate() {
        let g = *groups.entry(key).or_insert_with(|| {
            reps.push(i);
            counts.push(0usize);
            counts.len() - 1
        });
        if counts.len() > n / 2 {
            return None;
        }
        counts[g] += 1;
        last_group = g;
    }
    let partition = GroupPartition {
        observations: n,
        groups: counts.len(),
        singletons: counts.iter().filter(|&&c| c == 1).count(),
    };
    // One extra positive-weight lane can complete a 32-lane reduction. Taking
    // the final event preserves row order and never introduces a zero times infinity.
    if counts.len() % 32 == 31 && counts.len() < n / 2 && counts[last_group] > 1 {
        counts[last_group] -= 1;
        counts.push(1);
        reps.push(n - 1);
    }
    let subset = op(
        "get",
        [
            Expr::Node(observed),
            op(
                "vector",
                reps.into_iter().map(|i| Expr::Integer((i + 1) as i64)),
            ),
        ],
    );
    let compact = op(
        "broadcast",
        [Expr::Node(function), subset]
            .into_iter()
            .chain(captures.iter().copied().map(Expr::Node)),
    );
    let weights = op("vector", counts.into_iter().map(|n| Expr::Number(n as f64)));
    let result = materialize(m, op("sum", [map("mul", [weights, compact])]));
    r.count += 1;
    r.rule = Some(("repeated fixed events", Some(partition)));
    Some(result)
}
