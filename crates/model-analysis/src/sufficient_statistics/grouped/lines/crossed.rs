//! Gaussian sums on a balanced grid of two crossed effects.

use super::{Parameter, column, gather, sum};
use crate::sufficient_statistics::multivariate::{get, shared, vector};
use crate::sufficient_statistics::{Expr, Reducer, map, num, op};
use flatppl_core::{Dim, Module, NodeId, ScalarType, Type};

fn axis(m: &Module, r: &Reducer, id: NodeId, n: usize) -> Option<(NodeId, usize, Vec<i64>)> {
    let Parameter::Gather {
        array,
        indices,
        elem: Type::Scalar(ScalarType::Real),
        ..
    } = gather(m, id, r, n)?
    else {
        return None;
    };
    let Type::Array { shape, .. } = m.type_of(array)? else {
        return None;
    };
    let [Dim::Static(size)] = **shape else {
        return None;
    };
    Some((array, size as usize, indices))
}

// Means relative to the first response preserve variation on a large offset.
fn margins(
    y: &[f64],
    g: &[i64],
    h: &[i64],
    p: usize,
    q: usize,
) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    let n = y.len();
    let cells = p.checked_mul(q)?;
    if p < 2 || q < 2 || cells > n || !n.is_multiple_of(cells) {
        return None;
    }
    let mut counts = vec![0; cells];
    let mut rows = vec![0.; p];
    let mut cols = vec![0.; q];
    for ((&v, &i), &j) in y.iter().zip(g).zip(h) {
        let (i, j) = (i as usize - 1, j as usize - 1);
        counts[i * q + j] += 1;
        rows[i] += v - y[0];
        cols[j] += v - y[0];
    }
    // Uniform margins alone do not imply a balanced design.
    if counts.iter().any(|&count| count != n / cells) {
        return None;
    }
    let center = sum(y.iter().map(|&v| v - y[0])) / n as f64;
    for v in &mut rows {
        *v /= (n / p) as f64;
    }
    for v in &mut cols {
        *v = *v / (n / q) as f64 - center;
    }
    let energy =
        sum(y.iter().zip(g).zip(h).map(|((&v, &i), &j)| {
            (v - y[0] - rows[i as usize - 1] - cols[j as usize - 1]).powi(2)
        }));
    Some((rows, cols, energy))
}

pub(super) fn reduce(
    m: &mut Module,
    r: &Reducer,
    id: [NodeId; 3],
    sigma: NodeId,
    n: usize,
) -> Option<(Expr, f64)> {
    let [a, b, response] = id;
    let (a, p, g) = axis(m, r, a, n)?;
    let (b, q, h) = axis(m, r, b, n)?;
    let y = column(m, r, response)?;
    if y.len() != n {
        return None;
    }
    let (rows, cols, energy) = margins(&y, &g, &h, p, q)?;
    let mut centered = |u, offsets: Vec<f64>| {
        let first = shared(m, get(Expr::Node(u), 0));
        let diffs = map("sub", [Expr::Node(u), first.clone()]);
        (
            first,
            map("sub", [diffs, vector(offsets.into_iter().map(num))]),
        )
    };
    let (a0, u) = centered(a, rows);
    let (b0, v) = centered(b, cols);
    // The centred column errors sum to zero. Their cross term with every
    // row error vanishes, leaving two marginal sums and a fixed residual.
    let v = shared(m, v);
    let t = shared(m, op("mean", [v.clone()]));
    let shift = op("sub", [op("add", [a0, b0]), num(y[0])]);
    let row = map("add", [u, op("add", [shift, t.clone()])]);
    let col = map("sub", [v, t]);
    let mut loss = |z, count: usize| {
        let z = shared(m, map("divide", [z, Expr::Node(sigma)]));
        op(
            "mul",
            [num(count as f64), op("sum", [map("mul", [z.clone(), z])])],
        )
    };
    Some((op("add", [loss(row, n / p), loss(col, n / q)]), energy))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn equal_marginal_counts_do_not_prove_balance() {
        let g = [1, 1, 2, 2, 1, 1, 2, 2];
        let h = [1, 2, 1, 2, 1, 2, 1, 2];
        let y = [0., 2., 3., 5., 0., 2., 3., 5.].map(|v| 1e12 + v);
        let (r, c, e) = margins(&y, &g, &h, 2, 2).unwrap();
        assert_eq!(r, [1., 4.]);
        assert_eq!(c, [-1., 1.]);
        assert_eq!(e, 0.);
        assert!(margins(&y, &g, &g, 2, 2).is_none());
    }
}
