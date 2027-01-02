//! Finite index sums and products over independent axes.

use super::histogram::fixed_scalar;
use super::multivariate::{dot, real_shape, vector};
use super::separable::range;
use super::{Expr, Reducer, call, map, num, op, operation, resolve};
use flatppl_core::{
    Axis, BuiltinId, ConstRef, Dim, Inputs, Module, Node, NodeId, Scalar, ScalarType, Type,
};

fn integer(m: &Module, r: &Reducer, id: NodeId) -> Option<i64> {
    match fixed_scalar(m, id, r)? {
        Scalar::Int(i) if i32::try_from(i).is_ok() => Some(i),
        _ => None,
    }
}

// Inclusive endpoints of a contiguous increasing integer vector. Read the
// static shape of indicesof without materialising a potentially large range.
fn run(m: &Module, r: &Reducer, id: NodeId) -> Option<(i64, i64)> {
    let id = resolve(m, id, &r.boundary);
    let (name, args) = operation(m, id)?;
    let (indices, offset) = match (name, args) {
        ("add", &[a, b]) => match integer(m, r, b) {
            Some(n) => (a, n),
            None => (b, integer(m, r, a)?),
        },
        ("sub", &[a, b]) => (a, integer(m, r, b)?.checked_neg()?),
        _ => (id, 0),
    };
    let indices = resolve(m, indices, &r.boundary);
    let Type::Array { shape, .. } = m.type_of(indices)? else {
        return None;
    };
    let [Dim::Static(n)] = **shape else {
        return None;
    };
    if n < 2 || n > i32::MAX as u32 {
        return None;
    }
    let first = match operation(m, indices)? {
        ("indicesof", [_]) => 1,
        ("indicesof0", [_]) => 0,
        ("vector", cells) => {
            let first = integer(m, r, cells[0])?;
            for (i, &cell) in cells.iter().enumerate() {
                if integer(m, r, cell)? != first.checked_add(i as i64)? {
                    return None;
                }
            }
            first
        }
        _ => return None,
    };
    let lo = first.checked_add(offset)?;
    let hi = lo.checked_add(i64::from(n) - 1)?;
    (i32::try_from(lo).is_ok() && i32::try_from(hi).is_ok()).then_some((lo, hi))
}

fn telescope(m: &Module, r: &Reducer, a: NodeId, b: NodeId) -> Option<Expr> {
    let slice = |id| {
        let (get @ ("get" | "get0"), &[x, indices]) = operation(m, resolve(m, id, &r.boundary))?
        else {
            return None;
        };
        let (lo, hi) = run(m, r, indices)?;
        let base = i64::from(get == "get0");
        Some((x, lo + base, hi + base))
    };
    let (x, start, end) = slice(a)?;
    let (y, other_start, other_end) = slice(b)?;
    if r.data_key(m, x) != r.data_key(m, y)
        || end - start != other_end - other_start
        || start.abs_diff(other_start) != 1
    {
        return None;
    }
    let Type::Array { shape, elem } = m.type_of(x)? else {
        return None;
    };
    let [Dim::Static(n)] = **shape else {
        return None;
    };
    if start.min(other_start) < 1 || end.max(other_end) > i64::from(n).min(i64::from(i32::MAX)) {
        return None;
    }
    // Integer differences telescope even in wrapping arithmetic. A real
    // interior infinity or overflowing partial sum cannot be cancelled.
    match **elem {
        Type::Scalar(ScalarType::Integer) => {}
        Type::Scalar(ScalarType::Real) => {
            let (lo, hi) = range(r, m, resolve(m, x, &r.boundary))?;
            if hi.abs().max(lo.abs()) * 2.0 * (end - start + 1) as f64 > f64::from(f32::MAX) / 2.0 {
                return None;
            }
        }
        _ => return None,
    }
    let at = |i| op("get", [Expr::Node(x), Expr::Integer(i)]);
    Some(if start > other_start {
        op("sub", [at(end), at(other_start)])
    } else {
        op("sub", [at(start), at(other_end)])
    })
}

fn indicator_terms(
    m: &Module,
    r: &Reducer,
    id: NodeId,
) -> Option<(NodeId, NodeId, Option<NodeId>, Expr)> {
    let (test, value, zero) = match operation(m, id)? {
        ("ifelse", &[test, value, z])
            if matches!(fixed_scalar(m, z, r)?, Scalar::Int(0) | Scalar::Real(0.0)) =>
        {
            (resolve(m, test, &r.boundary), Some(value), Expr::Node(z))
        }
        ("equal", _) => (id, None, Expr::Integer(0)),
        _ => return None,
    };
    let ("equal", &[a, b]) = operation(m, test)? else {
        return None;
    };
    Some((a, b, value, zero))
}

// Sum over all labels at once. A label outside the output axis matches
// no cell, so scatter a zero at a valid index in its place.
fn grouped_indicator(m: &Module, r: &Reducer, id: NodeId) -> Option<Expr> {
    use super::runtime_partition::size;
    let [f, axis, rest @ ..] = &*call(m, id, "broadcast")?.args else {
        return None;
    };
    let f = call(m, resolve(m, *f, &r.boundary), "functionof")?;
    let (Some(Inputs::Spec(params)), [body]) = (&f.inputs, &*f.args) else {
        return None;
    };
    let (_, j) = *params.first()?;
    let [terms] = *call(m, *body, "sum")?.args else {
        return None;
    };
    let (a, b, update, zero) = indicator_terms(m, r, terms)?;
    let labels = if m.node(a) == &Node::Ref(j) {
        b
    } else if m.node(b) == &Node::Ref(j) {
        a
    } else {
        return None;
    };
    let independent = |x| super::data_only(m, x, &r.boundary, &r.boundary);
    let n = size(m, labels, ScalarType::Integer)?;
    if n < 2 || n > i32::MAX as u32 || !independent(labels) {
        return None;
    }
    let axis = resolve(m, *axis, &r.boundary);
    let ("indicesof" | "indicesof0", &[source]) = operation(m, axis)? else {
        return None;
    };
    if !matches!(m.node(source), Node::Ref(x) if x.ns == flatppl_core::RefNs::SelfMod && r.boundary.contains(&x.name))
    {
        return None;
    }
    let (lo, hi) = run(m, r, axis)?;
    let labels = Expr::Node(labels);
    let valid = map(
        "land",
        [
            map("ge", [labels.clone(), Expr::Integer(lo)]),
            map("le", [labels.clone(), Expr::Integer(hi)]),
        ],
    );
    let update = match (&**params, rest, update) {
        ([_], [], x) => x,
        ([_, (_, v)], [held], Some(x)) if m.node(x) == &Node::Ref(*v) => {
            let [x] = *call(m, resolve(m, *held, &r.boundary), "vector")?.args else {
                return None;
            };
            Some(x)
        }
        _ => return None,
    };
    let values = if let Some(x) = update {
        if !independent(x)
            || ![ScalarType::Integer, ScalarType::Real]
                .iter()
                .any(|&t| size(m, x, t) == Some(n))
        {
            return None;
        }
        map("ifelse", [valid.clone(), Expr::Node(x), zero])
    } else {
        map("integer", [valid.clone()])
    };
    let safe = map("ifelse", [valid, labels, Expr::Integer(lo)]);
    Some(op(
        if lo == 0 { "scatter0" } else { "scatter" },
        [values, Expr::Integer(hi - lo + 1), safe],
    ))
}

fn indicator(m: &Module, r: &Reducer, id: NodeId) -> Option<Expr> {
    let (a, b, value, zero) = indicator_terms(m, r, id)?;
    let (indices, j) = if m.type_of(b) == Some(&Type::Scalar(ScalarType::Integer)) {
        (a, b)
    } else if m.type_of(a) == Some(&Type::Scalar(ScalarType::Integer)) {
        (b, a)
    } else {
        return None;
    };
    let (lo, hi) = run(m, r, indices)?;
    let j = Expr::Node(j);
    let valid = op(
        "land",
        [
            op("ge", [j.clone(), Expr::Integer(lo)]),
            op("le", [j.clone(), Expr::Integer(hi)]),
        ],
    );
    let selected = match value {
        None => Expr::Integer(1),
        Some(x) => match m.type_of(x)? {
            Type::Scalar(ScalarType::Integer | ScalarType::Real) => Expr::Node(x),
            Type::Array { shape, elem }
                if matches!(**elem, Type::Scalar(ScalarType::Integer | ScalarType::Real))
                    && matches!(&**shape, [Dim::Static(n)] if i64::from(*n) == hi - lo + 1) =>
            {
                // Keep the gather in bounds even when ifelse evaluates both arms.
                let safe = op(
                    "min",
                    [op("max", [j, Expr::Integer(lo)]), Expr::Integer(hi)],
                );
                let offset = if lo == 0 {
                    safe
                } else {
                    op("sub", [safe, Expr::Integer(lo)])
                };
                op("get0", [Expr::Node(x), offset])
            }
            _ => return None,
        },
    };
    Some(op("ifelse", [valid, selected, zero]))
}

// A scalar sum over a pair of indexed arrays. The one remaining shared
// axis, if any, pairs a matrix column or row with the matching vector.
enum Product {
    Independent(NodeId, NodeId),
    Weighted(NodeId, NodeId, usize),
}

// sum((v -> sum(v .* y)).(x)), with y captured or passed as [y].
fn nested(m: &Module, r: &Reducer, id: NodeId) -> Option<Product> {
    let [f, x, rest @ ..] = &*call(m, id, "broadcast")?.args else {
        return None;
    };
    let f = call(m, resolve(m, *f, &r.boundary), "functionof")?;
    let (Some(Inputs::Spec(params)), [body]) = (&f.inputs, &*f.args) else {
        return None;
    };
    let [values] = *call(m, *body, "sum")?.args else {
        return None;
    };
    let ("mul", &[a, b]) = operation(m, values)? else {
        return None;
    };
    let (_, v) = params.first()?;
    let y = if m.node(a) == &Node::Ref(*v) {
        b
    } else if m.node(b) == &Node::Ref(*v) {
        a
    } else {
        return None;
    };
    let y = match (&**params, rest) {
        ([_], []) if super::data_only(m, y, &r.boundary, &r.boundary) => y,
        ([_, (_, w)], [held]) if m.node(y) == &Node::Ref(*w) => {
            let [y] = *call(m, resolve(m, *held, &r.boundary), "vector")?.args else {
                return None;
            };
            y
        }
        _ => return None,
    };
    Some(Product::Independent(*x, y))
}

type Indexed = (NodeId, Vec<flatppl_core::Symbol>);

fn indexed_terms(m: &Module, id: NodeId) -> Option<(NodeId, Indexed, Indexed)> {
    let [sum, axes, body] = *call(m, id, "aggregate")?.args else {
        return None;
    };
    if m.const_ref(sum) != Some(ConstRef::Builtin(BuiltinId::Sum)) {
        return None;
    }
    let [a, b] = *call(m, body, "mul")?.args else {
        return None;
    };
    let term = |id| {
        let (&x, indices) = call(m, id, "get")?.args.split_first()?;
        let mut names = Vec::new();
        for &idx in indices {
            let Node::Axis(Axis {
                name,
                variance: None,
            }) = m.node(idx)
            else {
                return None;
            };
            if names.contains(name) {
                return None;
            }
            names.push(*name);
        }
        (names.len() == real_shape(m.type_of(x)?)?.len()).then_some((x, names))
    };
    Some((axes, term(a)?, term(b)?))
}

/// sum over j of X[i,j] * beta[j]. Check the free axis as well as the
/// contracted one. The two dimensions can have the same size.
pub(super) fn matrix_vector(m: &Module, id: NodeId) -> Option<(NodeId, NodeId)> {
    let (axes, a, b) = indexed_terms(m, id)?;
    let [row] = *call(m, axes, "vector")?.args else {
        return None;
    };
    let Node::Axis(Axis {
        name,
        variance: None,
    }) = m.node(row)
    else {
        return None;
    };
    let ((x, rows), (beta, cols)) = if a.1.len() == 2 { (a, b) } else { (b, a) };
    match (rows.as_slice(), cols.as_slice()) {
        ([i, j], [k]) if i == name && j == k => Some((x, beta)),
        _ => None,
    }
}

fn indexed(m: &Module, id: NodeId, full_sum: bool) -> Option<Product> {
    let (axes, (a, i), (b, j)) = indexed_terms(m, id)?;
    if !full_sum && !call(m, axes, "vector")?.args.is_empty() {
        return None;
    }
    if !i.iter().any(|axis| j.contains(axis)) {
        return Some(Product::Independent(a, b));
    }
    match (i.as_slice(), j.as_slice()) {
        ([_, _], [axis]) => Some(Product::Weighted(a, b, i.iter().position(|v| v == axis)?)),
        ([axis], [_, _]) => Some(Product::Weighted(b, a, j.iter().position(|v| v == axis)?)),
        _ => None,
    }
}

fn product(m: &Module, r: &Reducer, id: NodeId) -> Option<Product> {
    let (name, args) = operation(m, id)?;
    match (name, args) {
        ("aggregate", _) => indexed(m, id, true),
        ("self_outer", &[x]) => Some(Product::Independent(x, x)),
        ("mul", &[a, b]) if call(m, id, "mul").is_some() => {
            let ("transpose" | "adjoint", &[y]) = operation(m, resolve(m, b, &r.boundary))? else {
                return None;
            };
            if real_shape(m.type_of(a)?)?.len() != 1 || real_shape(m.type_of(y)?)?.len() != 1 {
                return None;
            }
            Some(Product::Independent(a, y))
        }
        ("mul", &[a, b]) => {
            let vector = |id| {
                let [x, l, t] = *call(m, resolve(m, id, &r.boundary), "addaxes")?.args else {
                    return None;
                };
                if real_shape(m.type_of(x)?)?.len() != 1 {
                    return None;
                }
                match (integer(m, r, l)?, integer(m, r, t)?) {
                    (0, 1) => Some((x, 0)),
                    (1, 0) => Some((x, 1)),
                    _ => None,
                }
            };
            match (vector(a), vector(b)) {
                (Some((x, i)), Some((y, j))) if i != j => Some(Product::Independent(x, y)),
                (None, Some((y, i))) => Some(Product::Weighted(a, y, i)),
                (Some((x, i)), None) => Some(Product::Weighted(b, x, i)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn contract(r: &mut Reducer, m: &mut Module, product: Product) -> Option<Expr> {
    let (x, y) = match product {
        Product::Independent(x, y) | Product::Weighted(x, y, _) => (x, y),
    };
    let sx = real_shape(m.type_of(x)?)?;
    let sy = real_shape(m.type_of(y)?)?;
    let n = sx.iter().map(|&d| d as f64).product::<f64>();
    let k = sy.iter().map(|&d| d as f64).product::<f64>();
    let count = match product {
        Product::Independent(..) if n > 1.0 && k > 1.0 => n * k,
        Product::Weighted(_, _, axis)
            if r.preparing
                && sx.len() == 2
                && sy == [sx[axis]]
                && sx[1 - axis] > 1
                && r.data_only(m, x) =>
        {
            n
        }
        _ => return None,
    };
    // Bound each partial sum as well as the final product. In particular,
    // a sum reordered ahead of a small scale must not overflow.
    let magnitude = |x| {
        let (lo, hi) = range(r, m, resolve(m, x, &r.boundary))?;
        Some((lo.max(-hi).max(0.0), lo.abs().max(hi.abs()).max(1.0)))
    };
    let (lower, upper) = magnitude(x)?;
    let (min, max) = magnitude(y)?;
    if count * upper * max > f64::from(f32::MAX) / 2.0
        || (lower.max(min) < 1.0 && lower * min < f64::from(f32::MIN_POSITIVE))
    {
        return None;
    }
    match product {
        Product::Independent(..) => {
            let mut total = |id| {
                let sum = op("sum", [Expr::Node(id)]);
                if r.preparing && r.data_only(m, id) {
                    r.summary(m, id, "axis_total", sum)
                } else {
                    sum
                }
            };
            Some(op("mul", [total(x), total(y)]))
        }
        Product::Weighted(_, _, axis) => {
            let [i, j] = ["i", "j"].map(|s| {
                let name = m.intern(s);
                Expr::Node(m.alloc(Node::Axis(Axis {
                    name,
                    variance: None,
                })))
            });
            let keep = if axis == 0 { i.clone() } else { j.clone() };
            let totals = op(
                "aggregate",
                [
                    Expr::Constant("sum"),
                    vector([keep]),
                    op("get", [Expr::Node(x), i, j]),
                ],
            );
            let kind = if axis == 0 {
                "row_totals"
            } else {
                "column_totals"
            };
            Some(dot(r.summary(m, x, kind, totals), Expr::Node(y)))
        }
    }
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<Expr> {
    if call(m, id, "broadcast").is_some() {
        return grouped_indicator(m, r, id);
    }
    if call(m, id, "aggregate").is_some() {
        return contract(r, m, indexed(m, id, false)?);
    }
    let [values] = *call(m, id, "sum")?.args else {
        return None;
    };
    let values = resolve(m, values, &r.boundary);
    let Some(operation) = operation(m, values) else {
        return contract(r, m, nested(m, r, values)?);
    };
    match operation {
        ("ifelse" | "equal", _) => indicator(m, r, values),
        ("sub", &[a, b]) => telescope(m, r, a, b),
        ("vector", &[x])
            if matches!(
                m.type_of(x)?,
                Type::Scalar(ScalarType::Integer | ScalarType::Real)
            ) =>
        {
            Some(Expr::Node(x))
        }
        ("fill", &[x, size]) => {
            let n = integer(m, r, size)?;
            if !(1..=1 << 24).contains(&n) {
                return None;
            }
            let count = match m.type_of(x)? {
                Type::Scalar(ScalarType::Integer) => Expr::Integer(n),
                Type::Scalar(ScalarType::Real) => num(n as f64),
                _ => return None,
            };
            Some(op("mul", [count, Expr::Node(x)]))
        }
        _ => contract(r, m, product(m, r, values)?),
    }
}
