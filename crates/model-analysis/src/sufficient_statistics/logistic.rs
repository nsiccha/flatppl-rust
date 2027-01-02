//! A Bernoulli logit scores each row as -softplus((1 - 2y) * eta).
//! Signing X in preparation retains small tails for confident predictions.

use std::collections::HashSet;

use super::multivariate::{cells, finite_data, real_shape, vector};
use super::regression::{data_shape, is_zero};
use super::{
    Expr, Reducer, call, fixed_values, map, materialize, num, op, operation, per_cell, resolve,
};
use flatppl_core::{ConstRef, MemberId, graph::build_record, member::members};
use flatppl_core::{Dim, Module, NodeId, ScalarType, Type};

fn written_predictor(
    r: &Reducer,
    m: &Module,
    id: NodeId,
) -> Option<(NodeId, NodeId, Option<NodeId>, NodeId)> {
    let factor = per_cell(m, id, &r.boundary)?;
    let [(_, parameter)] = *factor.parameters else {
        return None;
    };
    let resolve = |node| resolve(m, node, &r.boundary);
    let eta = match m.resolve(factor.constructor) {
        "Bernoulli" => {
            let ("invlogit", [eta]) = operation(m, resolve(parameter))? else {
                return None;
            };
            *eta
        }
        "%density_bernoulli_logit" => parameter,
        _ => return None,
    };
    let (product, intercept) = match operation(m, resolve(eta))? {
        ("add", [a, b]) if matches!(m.type_of(*a), Some(Type::Scalar(_))) => (*b, Some(*a)),
        ("add", [a, b]) if matches!(m.type_of(*b), Some(Type::Scalar(_))) => (*a, Some(*b)),
        _ => (eta, None),
    };
    let [x, beta] = *call(m, resolve(product), "mul")?.args else {
        return None;
    };
    Some((x, beta, intercept, factor.observed))
}

// Append a constant column before signing the whole row. Static blocks avoid
// a dynamic gather and bounds checks during preparation.
fn with_intercept(x: NodeId, width: usize) -> Expr {
    let shape = vector([Expr::Integer(1), Expr::Integer(width as i64)]);
    let blocks = op("splitblocks", [Expr::Node(x), shape]);
    let rows = op("get", [blocks, Expr::Constant("all"), Expr::Integer(1)]);
    let row = op(
        "get",
        [Expr::Local, Expr::Integer(1), Expr::Constant("all")],
    );
    let row = op("cat", [row, vector([num(1.0)])]);
    op("rowstack", [cells(row, rows)])
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<Expr> {
    let (kernel, x, beta, intercept, y) = if let Some(density) = call(m, id, "builtin_logdensityof")
    {
        let [k, params, y] = *density.args else {
            return None;
        };
        if m.const_ref(k)
            != Some(ConstRef::Member(MemberId::Regression(
                members::Regression::BernoulliLogitGLM,
            )))
        {
            return None;
        }
        let fields = call(m, resolve(m, params, &r.boundary), "record")?;
        let get = |name: &str| {
            fields
                .named
                .iter()
                .find(|f| m.resolve(f.name) == name)
                .map(|f| f.value)
        };
        let a = get("alpha")?;
        (
            Some(k),
            get("x")?,
            get("beta")?,
            (!is_zero(m, a, r)).then_some(a),
            y,
        )
    } else {
        let (x, b, a, y) = written_predictor(r, m, id)?;
        (None, x, b, a, y)
    };
    let Type::Array { shape, elem } = m.type_of(y)? else {
        return None;
    };
    let [Dim::Static(n)] = **shape else {
        return None;
    };
    let [p] = *real_shape(m.type_of(beta)?)? else {
        return None;
    };
    if n < 2
        || data_shape(m.type_of(x)?)? != [n as usize, p]
        || !r.data_only(m, x)
        || !r.data_only(m, y)
        || r.data_only(m, beta)
    {
        return None;
    }
    if kernel.is_some() {
        if intercept.is_some_and(|a| r.fixed(m, a) && !finite_data(m, a, r))
            || r.fixed(m, x) && !finite_data(m, x, r)
        {
            return None;
        }
        if r.fixed(m, x) && r.fixed(m, y) {
            // Appending the intercept copies p live coefficients to save
            // n sign choices. Keep the original dot for wide designs.
            if intercept.is_some() && p >= n as usize {
                return None;
            }
            // Leave repeated rows to the GLM counting rule.
            let values = crate::fixed_values::fixed_values(m, x, &r.boundary)?;
            let bits: Vec<_> = values.data.into_iter().map(f64::to_bits).collect();
            let rows: HashSet<_> = bits.chunks_exact(p).collect();
            if rows.len() <= n as usize / 2 {
                return None;
            }
        }
    }
    let binary = **elem == Type::Scalar(ScalarType::Boolean);
    let success = if binary {
        Expr::Node(y)
    } else {
        map("equal", [Expr::Node(y), Expr::Integer(1)])
    };
    let supported = if binary
        || fixed_values(m, y, &r.boundary)
            .is_some_and(|ys| ys.iter().all(|v| matches!(v, 0.0 | 1.0)))
    {
        None
    } else {
        let valid = map("lor", [success.clone(), map("iszero", [Expr::Node(y)])]);
        Some(r.summary(m, y, "logistic_support", valid))
    };
    // Multiplication by ±1 cannot magnify a row or turn infinity into zero.
    let sign = map("ifelse", [success, num(-1.0), num(1.0)]);
    let column = op("colstack", [vector([sign.clone()])]);
    let (matrix, coefficients, kind) = if let (Some(_), Some(alpha)) = (kernel, intercept) {
        (
            with_intercept(x, p),
            op("cat", [Expr::Node(beta), vector([Expr::Node(alpha)])]),
            "signed_affine_design",
        )
    } else {
        (Expr::Node(x), Expr::Node(beta), "signed_design")
    };
    let design = r.summary_for(m, &[x, y], kind, map("mul", [matrix, column]));
    // Keeping the GLM preserves the finite checks on X, alpha and beta.
    if let Some(kernel) = kernel {
        let fields = [("x", design), ("alpha", num(0.0)), ("beta", coefficients)]
            .map(|(name, value)| (m.intern(name), materialize(m, value)));
        let record = build_record(m, &fields);
        // Valid rows now all score the zero outcome. Keep invalid rows
        // outside support for both the score and its source derivative.
        let observed = if let Some(ok) = supported {
            map("ifelse", [ok, Expr::Integer(0), Expr::Integer(2)])
        } else {
            op("fill", [Expr::Integer(0), Expr::Integer(i64::from(n))])
        };
        return Some(op(
            "builtin_logdensityof",
            [Expr::Node(kernel), Expr::Node(record), observed],
        ));
    }
    let mut z = op("mul", [design, Expr::Node(beta)]);
    if let Some(a) = intercept {
        let signs = r.summary(m, y, "logistic_sign", sign);
        z = map("add", [z, map("mul", [signs, Expr::Node(a)])]);
    }
    let losses = if let Some(ok) = supported {
        let safe = map("ifelse", [ok.clone(), z, num(0.0)]);
        map(
            "ifelse",
            [ok, map("softplus", [safe]), Expr::Constant("inf")],
        )
    } else {
        map("softplus", [z])
    };
    Some(op("neg", [op("sum", [losses])]))
}
