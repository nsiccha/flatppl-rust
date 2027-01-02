//! A line needs only centred sums and a scalar projection. Keep both
//! centres split at an observed point for large offsets and small spreads.
use super::super::multivariate::shared;
use super::{
    DESIGN, Design, Expr, Module, Node, NodeId, Reducer, Scalar, call, coefficients, dot, get,
    magnitude, map, named, num, op, setup, vector,
};

fn center(m: &mut Module, id: NodeId, n: f64, stage: &str) -> (Expr, Expr, Expr) {
    let v = map("real", [Expr::Node(id)]);
    let first = named(m, get(v.clone(), 0), stage);
    let shifted = shared(m, map("sub", [v, first.clone()]));
    let mean = named(
        m,
        op("divide", [op("sum", [shifted.clone()]), num(n)]),
        stage,
    );
    let centered = map("sub", [shifted, mean.clone()]);
    (first, mean, centered)
}

fn or_one(x: Expr) -> Expr {
    op("ifelse", [op("iszero", [x.clone()]), num(1.), x])
}

/// Return three orthogonal residuals whose squared norm is the mean
/// squared error. The constant predictor case has no slope component.
pub(super) fn project(
    r: &mut Reducer,
    m: &mut Module,
    design: &Design,
    y: NodeId,
    count: usize,
) -> Option<Expr> {
    if design.columns.len() != 2 || !design.offsets.is_empty() || count < 8 {
        return None;
    }
    let intercept = design.columns.iter().position(|&id| {
        call(m, id, "fill")
            .is_some_and(|c| matches!(m.node(c.args[0]), Node::Lit(Scalar::Real(1.0))))
    })?;
    let x = design.columns[1 - intercept];
    let n = count as f64;
    let bound = magnitude(m, x, r)?.max(magnitude(m, y, r)?);
    if n * bound * bound > f64::from(f32::MAX) / 256. {
        return None;
    }

    let (x0, mx, dx) = center(m, x, n, DESIGN);
    let dx = shared(m, dx);
    let scale = shared(m, op("maximum", [map("abs", [dx.clone()])]));
    let scale = named(m, or_one(scale), DESIGN);
    let u = named(m, map("divide", [dx, scale.clone()]), DESIGN);
    let xx = named(m, dot(u.clone(), u.clone()), DESIGN);
    let (y0, my, dy) = center(m, y, n, super::SHARED);
    let dy = shared(m, dy);
    let slope = setup(
        m,
        op("divide", [dot(u.clone(), dy.clone()), or_one(xx.clone())]),
    );
    // Sum the actual orthogonal residuals. Syy - Sxy²/Sxx would
    // subtract nearly equal terms at a good fit.
    let left = shared(m, map("sub", [dy, map("mul", [u, slope.clone()])]));
    let rms = |v| op("sqrt", [op("divide", [v, num(n)])]);
    let right = rms(dot(left.clone(), left));
    let data = r.summary_for(
        m,
        &[x, y],
        "line_projection",
        vector([x0, mx, y0, my, scale, slope, rms(xx), right]),
    );
    let field = |i| get(data.clone(), i);
    let beta = shared(m, coefficients(design.coefficients.clone()));
    let a = get(beta.clone(), intercept);
    let b = get(beta, 1 - intercept);
    let at = |i| op("mul", [b.clone(), field(i)]);
    let base = op("sub", [op("sub", [field(2), a]), at(0)]);
    let change = op("sub", [field(3), at(1)]);
    let tilt = op("mul", [field(6), op("sub", [at(4), field(5)])]);
    Some(vector([op("add", [base, change]), tilt, field(7)]))
}
