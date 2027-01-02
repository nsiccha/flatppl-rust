//! Arithmetic residuals have neither a density normalizer nor a noise scale.

use super::super::multivariate::shared;
use super::{
    Design, Expr, Module, Node, NodeId, Reducer, Scalar, call, coefficients, collect, compress,
    data_shape, dot, finite_data, get, map, num, op, operation, real_shape, resolve, scalar,
    vector,
};

pub(super) fn reduce(reducer: &mut Reducer, m: &mut Module, id: NodeId) -> Option<Expr> {
    let [values] = *call(m, id, "sum")?.args else {
        return None;
    };
    let resolve = |id| resolve(m, id, &reducer.boundary);
    let square = |id| match operation(m, resolve(id))? {
        ("pow", [x, n])
            if matches!(
                m.node(resolve(*n)),
                Node::Lit(Scalar::Int(2) | Scalar::Real(2.0))
            ) =>
        {
            Some(*x)
        }
        ("abs2", [x]) => Some(*x),
        ("mul", [x, y]) if resolve(*x) == resolve(*y) => Some(*x),
        _ => None,
    };
    let (residual, weights) = if let Some(residual) = square(values) {
        (residual, None)
    } else {
        let ("mul", &[a, b]) = operation(m, resolve(values))? else {
            return None;
        };
        [(a, b), (b, a)]
            .into_iter()
            .find_map(|(x, w)| Some((square(x)?, Some(w))))?
    };
    let residual = resolve(residual);
    let shape = real_shape(m.type_of(residual)?)?;
    let &[count] = shape.as_slice() else {
        return None;
    };
    if !(4..=1 << 24).contains(&count) {
        return None;
    }
    let (name @ ("add" | "sub"), &[a, b]) = operation(m, residual)? else {
        return None;
    };
    for (y, mu) in [(a, b), (b, a)] {
        if weights.is_none()
            && scalar(m, mu)
            && !reducer.data_only(m, mu)
            && reducer.data_only(m, y)
            && finite_data(m, y, reducer)
            && data_shape(m.type_of(y)?)? == [count]
        {
            let location = if name == "add" {
                op("neg", [op("real", [Expr::Node(mu)])])
            } else {
                Expr::Node(mu)
            };
            return Some(centered(reducer, m, y, location, count));
        }
    }

    if weights.is_none() && name == "sub" {
        for (y, mu) in [(a, b), (b, a)] {
            if let Some(score) =
                super::super::grouped_moments::squares(reducer, m, y, mu, count as u32)
            {
                return Some(score);
            }
        }
    }

    // Charge both additive terms and projected matrix columns before expanding them.
    let mut design = Design {
        remaining: Some(64),
        ..Design::default()
    };
    collect(reducer, m, residual, count, -1.0, &mut design)?;
    // The factor, reference and column signs occupy at most 2(p + 1)²
    // entries, versus n(p + 1) in the original rows.
    if design.columns.is_empty() || 2 * (design.columns.len() + 1) >= count {
        return None;
    }
    if let Some(w) = weights
        && (!reducer.data_only(m, w) || data_shape(m.type_of(w)?)? != [count])
    {
        return None;
    }
    // Squaring permits either orientation. Use the fixed term as response.
    // Combining offsets from opposite sides of a live term can lose a
    // small residual before the fitted prediction has been subtracted.
    let [(observed, sign)] = design.offsets.as_slice() else {
        return None;
    };
    let (observed, sign) = (*observed, *sign);
    design.offsets.clear();
    if sign > 0.0 {
        for coefficient in &mut design.coefficients {
            *coefficient = op("neg", [coefficient.clone()]);
        }
    }
    let beta = shared(m, coefficients(std::mem::take(&mut design.coefficients)));
    design.coefficients.push(beta.clone());
    let columns = design.columns.clone();
    let (residual, _, _) = compress(
        reducer,
        m,
        design,
        observed,
        count,
        super::Rows::Squares(weights),
    )?;
    let residual = shared(m, residual);
    let total = op("mul", [num(count as f64), dot(residual.clone(), residual)]);
    Some(at_infinity(reducer, m, &columns, beta, count, total))
}

// QR introduces zeros which would multiply an infinite coefficient. In the
// original rows all infinite products must be nonzero and agree in sign.
// The sign Gram entry is ±n exactly in that case (n <= 2^24, even in f32).
fn at_infinity(
    r: &mut Reducer,
    m: &mut Module,
    columns: &[NodeId],
    beta: Expr,
    count: usize,
    total: Expr,
) -> Expr {
    let signs = |x: Expr| {
        let positive = map("gt", [x.clone(), num(0.)]);
        let negative = map("lt", [x, num(0.)]);
        map(
            "ifelse",
            [
                positive,
                num(1.),
                map("ifelse", [negative, num(-1.), num(0.)]),
            ],
        )
    };
    let matrix = op(
        "colstack",
        [vector(columns.iter().copied().map(Expr::Node))],
    );
    let gram = shared(m, op("col_gram", [signs(matrix)]));
    let agree = map("ge", [map("abs", [gram.clone()]), num(count as f64)]);
    let pairs = map("ifelse", [agree, signs(gram), num(0.)]);
    let pairs = if r.preparing {
        super::named(m, pairs, super::DESIGN)
    } else {
        pairs
    };
    let pairs = r.summary_for(m, columns, "design_signs", pairs);

    // Every ordered pair of unbounded terms must agree, including each
    // term with itself. No dynamically indexed lookup is needed.
    let finite = shared(m, map("isfinite", [beta.clone()]));
    let k = shared(m, op("sum", [map("real", [map("lnot", [finite.clone()])])]));
    let v = map("ifelse", [finite, num(0.), signs(beta)]);
    let matching = op("sum", [map("mul", [pairs, op("self_outer", [v])])]);
    let valid = op("ge", [matching, op("mul", [k.clone(), k.clone()])]);
    let limit = op(
        "ifelse",
        [
            valid,
            Expr::Constant("inf"),
            op("divide", [num(0.), num(0.)]),
        ],
    );
    op("ifelse", [op("iszero", [k]), total, limit])
}

// Keep the mean as a shift from one observation. Rounding the mean back to
// the original offset can lose the entire shift, and with it the derivative.
fn centered(
    reducer: &mut Reducer,
    m: &mut Module,
    y: NodeId,
    location: Expr,
    count: usize,
) -> Expr {
    let n = num(count as f64);
    let data = map("real", [Expr::Node(y)]);
    let first = reducer.summary(m, y, "first_observation", get(data.clone(), 0));
    let shifted = shared(m, map("sub", [data, first.clone()]));
    let mean = reducer.summary(
        m,
        y,
        "shifted_mean",
        op("sum", [map("divide", [shifted.clone(), n.clone()])]),
    );
    let centered = shared(m, map("sub", [shifted, mean.clone()]));
    let spread = reducer.summary(m, y, "centered_squares", dot(centered.clone(), centered));
    let delta = shared(m, op("sub", [op("sub", [location, first]), mean]));
    op(
        "add",
        [spread, op("mul", [n, op("mul", [delta.clone(), delta])])],
    )
}
