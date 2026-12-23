//! Host-checked Gaussian compression of a browser inference target.

use super::super::multivariate::{dot, entry, real_shape, vector};
use super::super::{
    Expr, Reducer, ReductionPolicy, call, map, materialize, num, op, operation, resolve,
};
use super::{Design, Regression, Term, collect, data_shape, fixed_column, normal_at_zero, setup};
use flatppl_core::{Module, Node, NodeId, Scalar};

pub(super) fn collect_product(
    reducer: &Reducer,
    m: &mut Module,
    operands: [NodeId; 2],
    count: usize,
    sign: f64,
    design: &mut Design,
) -> Option<()> {
    let [a, b] = operands;
    for (predictor, multiplier) in [(a, b), (b, a)] {
        if fixed_column(reducer, m, multiplier) {
            let mut inner = Design::default();
            collect(reducer, m, predictor, count, sign, &mut inner)?;
            let mut scaled = |column| {
                materialize(
                    m,
                    map(
                        "mul",
                        [map("real", [Expr::Node(column)]), Expr::Node(multiplier)],
                    ),
                )
            };
            design
                .terms
                .extend(inner.terms.into_iter().map(|term| Term {
                    column: scaled(term.column),
                    coefficient: term.coefficient,
                }));
            design.offsets.extend(
                inner
                    .offsets
                    .into_iter()
                    .map(|(column, sign)| (scaled(column), sign)),
            );
            design.checks.extend(inner.checks);
            design.zero_terms.extend(inner.zero_terms);
            return Some(());
        }
        if let Some((check, zero)) = unit_multiplier(reducer, m, multiplier, count) {
            collect(reducer, m, predictor, count, sign, design)?;
            design.checks.push(check);
            design.zero_terms.push(zero);
            return Some(());
        }
    }
    None
}

/// 1 + X * (b .* switches) is one on each row when every fixed switch
/// is exactly zero and the fixed matrix is finite.
fn unit_multiplier(
    reducer: &Reducer,
    m: &Module,
    id: NodeId,
    count: usize,
) -> Option<(Expr, Expr)> {
    let ("add", [one, product]) = operation(m, id)? else {
        return None;
    };
    if !matches!(m.node(*one), Node::Lit(Scalar::Int(1) | Scalar::Real(1.0))) {
        return None;
    }
    let product = call(m, resolve(m, *product, &reducer.boundary), "mul")?;
    let [x, scaled] = *product.args else {
        return None;
    };
    let scaled = resolve(m, scaled, &reducer.boundary);
    let ("mul", [beta, switches]) = operation(m, scaled)? else {
        return None;
    };
    let shape = m.type_of(x).and_then(data_shape)?;
    let [rows, cols] = shape.as_slice() else {
        return None;
    };
    if call(m, scaled, "broadcast").is_none()
        || *rows != count
        || m.type_of(*beta).and_then(real_shape).as_deref() != Some(&[*cols])
        || m.type_of(*switches).and_then(data_shape).as_deref() != Some(&[*cols])
        || !fixed_column(reducer, m, x)
        || !fixed_column(reducer, m, *switches)
    {
        return None;
    }
    let valid = op(
        "land",
        [
            op("lall", [map("isfinite", [Expr::Node(x)])]),
            op("lall", [map("iszero", [Expr::Node(*switches)])]),
        ],
    );
    // Retain the live multiplication: an overflowing coefficient times zero is NaN.
    Some((valid, op("sum", [Expr::Node(scaled)])))
}

/// Thin Householder QR of the augmented `[X, y]` preserves `||X b - y||`.
/// The host evaluates the fixed-data checks before choosing this target.
pub(super) fn score(
    reducer: &mut Reducer,
    m: &mut Module,
    design: Design,
    factor: Regression,
    sigma: NodeId,
    count: usize,
) -> Option<Expr> {
    let p = design.terms.len();
    if count <= 2 * (p + 1) {
        return None;
    }
    let y = factor.observed;
    let mut magnitudes = vec![op("maximum", [map("abs", [Expr::Node(y)])])];
    let mut response = map("real", [Expr::Node(y)]);
    for (offset, sign) in design.offsets {
        magnitudes.push(op("maximum", [map("abs", [Expr::Node(offset)])]));
        response = op(
            "sub",
            [response, map("mul", [num(sign), Expr::Node(offset)])],
        );
    }
    let columns = design
        .terms
        .iter()
        .map(|t| Expr::Node(t.column))
        .chain([response]);
    let matrix = setup(m, op("colstack", [vector(columns)]));
    let r = setup(m, op("get", [op("qr", [matrix.clone()]), Expr::Text("R")]));
    magnitudes.push(op("maximum", [map("abs", [matrix])]));
    let scale = op("maximum", [vector(magnitudes)]);
    let small = op(
        "mul",
        [num((count as f64).sqrt() * f64::EPSILON.sqrt()), scale],
    );
    let regular = op(
        "gt",
        [
            op(
                "minimum",
                [vector((0..=p).map(|j| op("abs", [entry(r.clone(), j, j)])))],
            ),
            small,
        ],
    );
    reducer.browser_checks.extend(design.checks);
    reducer.browser_checks.push(regular);
    // Small triangular pivots catch an almost exact fit after large fixed offsets.
    // The full condition bound also catches ill-conditioning from off-diagonals.
    let norm = |x: Expr| op("sqrt", [op("sum", [map("mul", [x.clone(), x])])]);
    let conditioning = op("mul", [norm(r.clone()), norm(op("inv", [r.clone()]))]);
    reducer
        .browser_checks
        .push(op("lt", [conditioning, num(1.0 / f64::EPSILON.sqrt())]));
    let coefficients = vector(
        design
            .terms
            .into_iter()
            .map(|t| t.coefficient)
            .chain([num(-1.0)]),
    );
    // Each compressed coordinate is an orthogonal projection. Work at the
    // per-row RMS scale so the triangular product cannot grow by sqrt(count)
    // before division by a large noise scale.
    let rms = setup(m, map("divide", [r, num((count as f64).sqrt())]));
    let residual = map(
        "divide",
        [op("mul", [rms, coefficients]), Expr::Node(sigma)],
    );
    let normalizer = normal_at_zero(m, sigma, factor.written);
    let score = op(
        "sub",
        [
            op("mul", [num(count as f64), normalizer]),
            op(
                "mul",
                [num(0.5 * count as f64), dot(residual.clone(), residual)],
            ),
        ],
    );
    Some(
        design
            .zero_terms
            .into_iter()
            .fold(score, |s, z| op("add", [s, z])),
    )
}

/// Browser numeric targets have one free-coordinate input. A successful
/// rewrite returns a separate fixed query whose boolean output must be true.
pub fn browser_gaussian_regression(m: &mut Module) -> Option<Module> {
    let boundary = flatppl_core::query::promoted_input_names(m);
    if boundary.is_empty()
        || boundary.iter().any(|name| {
            m.binding_by_name(*name)
                .is_none_or(|b| m.binding_phase(b) == Some(flatppl_core::Phase::Fixed))
        })
    {
        return None;
    }
    let mut reducer = Reducer::new(boundary, Default::default(), None);
    reducer.policy = ReductionPolicy::BrowserRegression;
    let bindings: Vec<_> = m.bindings().map(|(id, b)| (id, b.rhs)).collect();
    let mut seen = Default::default();
    for (id, rhs) in bindings {
        let new = reducer.walk(m, rhs, &mut seen);
        m.set_binding_rhs(id, new);
    }
    let valid = reducer
        .browser_checks
        .into_iter()
        .reduce(|a, b| op("land", [a, b]))?;
    let mut check = m.clone();
    let output = check.symbol("outputs")?;
    let id = check.binding_by_name(output)?;
    let rhs = materialize(&mut check, valid);
    check.set_binding_rhs(id, rhs);
    flatppl_core::graph::retain_reachable(&mut check, &[output]);
    let _ = flatppl_infer::infer(m);
    Some(check)
}
