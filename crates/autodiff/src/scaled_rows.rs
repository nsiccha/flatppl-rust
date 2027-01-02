//! Stack scales before differentiating a matrix assembled from row products.

use flatppl_core::{BuiltinId, Dim, Module, NodeId, ScalarType, Type, graph};

use crate::{REAL, pointwise_call, real, tensor};

pub(super) fn candidate(m: &Module, id: NodeId) -> Option<NodeId> {
    let (BuiltinId::Rowstack, &[rows], false) = pointwise_call(m, id)? else {
        return None;
    };
    let (BuiltinId::Vector, items, false) = pointwise_call(m, rows)? else {
        return None;
    };
    // For small stacks the added reshapes cost more than the saved reductions.
    (items.len() >= 16 && matches!(pointwise_call(m, items[0]), Some((BuiltinId::Mul, _, true))))
        .then_some(rows)
}

// rowstack([u .* a, v .* b, ...]) = rowstack([u, v, ...]) .* addaxes([a, b, ...], 0, 1).
// One reduction now gives every scale derivative. Keep the product order
// within each row, including a possible final elementwise vector factor.
pub(super) fn stack(m: &mut Module, id: NodeId) -> Option<NodeId> {
    use BuiltinId::{Addaxes, Fill, Mul, Rowstack, Vector};
    let rows = candidate(m, id)?;
    let (n, width) = tensor::nested_vector(m, rows)?;
    let items = &graph::expect_call(m, rows, Vector)?.args;
    let mut bases = Vec::with_capacity(items.len());
    let mut scales = Vec::with_capacity(items.len());
    let mut tails = Vec::with_capacity(items.len());
    for &row in items {
        let mut base = row;
        let mut factors = Vec::new();
        let mut tail = None;
        while let Some((Mul, &[a, b], true)) = pointwise_call(m, base) {
            if tensor::real_shape(m, a)? != [Dim::Static(width)] {
                break;
            }
            match tensor::real_shape(m, b)? {
                [] => factors.push(b),
                [Dim::Static(w)] if *w == width && base == row => tail = Some(b),
                _ => break,
            }
            base = a;
        }
        if factors.is_empty() {
            return None;
        }
        bases.push(base);
        scales.push(factors);
        tails.push(tail);
    }
    let count = scales.iter().map(Vec::len).max()?;
    // Allow one optional scale. Do not pad every row to one long product.
    if scales.iter().any(|f| f.len() + 1 < count) {
        return None;
    }

    // All shapes follow from the stack. Inferring them again would traverse
    // the graph upstream of every row for each matrix.
    let nested = m.type_of(rows)?.clone();
    let matrix = m.type_of(id)?.clone();
    let stack = |m: &mut Module, values: &[NodeId]| {
        let rows = graph::call(m, Vector, values);
        m.set_type(rows, nested.clone());
        let result = graph::call(m, Rowstack, &[rows]);
        m.set_type(result, matrix.clone());
        result
    };
    let array = |shape: &[u32]| Type::Array {
        shape: shape.iter().map(|&x| Dim::Static(x)).collect(),
        elem: Box::new(REAL),
    };
    let unit = real(m, 1.0);
    m.set_type(unit, REAL);
    let integer = |m: &mut Module, value: i64| {
        let id = tensor::int(m, value);
        m.set_type(id, Type::Scalar(ScalarType::Integer));
        id
    };
    let zero = integer(m, 0);
    let one = integer(m, 1);
    let mut result = stack(m, &bases);
    for i in (0..count).rev() {
        let column = scales
            .iter()
            .map(|f| f.get(i).copied().unwrap_or(unit))
            .collect::<Vec<_>>();
        let col = graph::call(m, Vector, &column);
        m.set_type(col, array(&[n]));
        let full = graph::call(m, Addaxes, &[col, zero, one]);
        m.set_type(full, array(&[n, 1]));
        result = tensor::broadcast(m, Mul, &[result, full]);
        m.set_type(result, matrix.clone());
    }
    if tails.iter().any(Option::is_some) {
        let size = integer(m, i64::from(width));
        let ones = graph::call(m, Fill, &[unit, size]);
        m.set_type(ones, array(&[width]));
        let col = tails
            .into_iter()
            .map(|v| v.unwrap_or(ones))
            .collect::<Vec<_>>();
        let full = stack(m, &col);
        result = tensor::broadcast(m, Mul, &[result, full]);
        m.set_type(result, matrix);
    }
    Some(result)
}
