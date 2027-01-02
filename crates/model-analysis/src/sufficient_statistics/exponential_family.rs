//! Separate fixed sufficient statistics from shared natural parameters.

use super::multivariate::{real_shape, shared};
use super::separable::range;
use super::{
    Expr, Factor, Reducer, broadcast_factor, call, complement_relative_log, map, materialize, num,
    op, operation, relative_log, resolve,
};
use flatppl_core::{Module, NodeId, ScalarType, Type, ValueSet};

fn observations(r: &Reducer, m: &Module, id: NodeId) -> Option<(f64, f64)> {
    if let Some(bounds) = range(r, m, id) {
        return Some(bounds);
    }
    let ("real", &[x]) = operation(m, resolve(m, id, &r.boundary))? else {
        return None;
    };
    match super::separable::declared_cell(r, m, resolve(m, x, &r.boundary)) {
        Some(ValueSet::NonNegIntegers | ValueSet::PosIntegers) => Some((0.0, i64::MAX as f64)),
        Some(ValueSet::Integers) => Some((i64::MIN as f64, i64::MAX as f64)),
        _ => range(r, m, x),
    }
}

// Handwritten sums use the ordinary separable pass. Bound the complete
// statistic in both precisions, leaving the actual transform in preparation.
pub(super) fn statistic_bound(r: &Reducer, m: &Module, id: NodeId) -> Option<f64> {
    let (name, &[arg]) = operation(m, id)? else {
        return None;
    };
    if name == "real" {
        let (lo, hi) = observations(r, m, id)?;
        return Some(lo.abs().max(hi.abs()));
    }
    let (lo, hi) = if name == "loggamma"
        && let Some(("add", &[a, b])) = operation(m, resolve(m, arg, &r.boundary))
    {
        let (lo, hi) = observations(r, m, a)?;
        if lo < 0.0 || range(r, m, b)? != (1.0, 1.0) {
            return None;
        }
        (lo + 1.0, hi + 1.0)
    } else {
        observations(r, m, arg)?
    };
    // Normal f32 arguments have |log| < 89. For x >= 1, log Gamma(x)
    // lies between -1 and x log(x).
    if !(hi as f32).is_finite() {
        return None;
    }
    match name {
        "log" if (lo as f32) >= f32::MIN_POSITIVE => Some(89.0),
        "log1p" if (lo as f32) > -1.0 => Some(89.0),
        "loggamma" if lo >= 1.0 => Some(1.0 + hi * hi.ln()),
        _ => None,
    }
}

fn parameter_bounds(r: &Reducer, m: &Module, id: NodeId) -> Option<(f64, f64)> {
    if let Some((link @ ("exp" | "softplus" | "invlogit"), &[x])) =
        operation(m, resolve(m, id, &r.boundary))
    {
        let (lo, hi) = range(r, m, x)?;
        let apply = |x: f64| match link {
            "exp" => x.exp(),
            "softplus" => x.max(0.0) + (-x.abs()).exp().ln_1p(),
            _ => (1.0 + (-x).exp()).recip(),
        };
        return Some((apply(lo), apply(hi)));
    }
    range(r, m, id)
}

// Higher-rank broadcasts add singleton axes around a captured scalar.
fn scalar(r: &Reducer, m: &Module, id: NodeId) -> Option<NodeId> {
    let value = match operation(m, resolve(m, id, &r.boundary)) {
        Some(("addaxes", &[value, ..])) if real_shape(m.type_of(id)?)?.iter().all(|&n| n == 1) => {
            value
        }
        _ => id,
    };
    let value = r.scalar(m, value)?;
    matches!(m.type_of(value)?, Type::Scalar(_)).then_some(value)
}

// A dotted density can capture a scalar in a singleton vector and
// apply its link inside the broadcast. Lift only a row-invariant link.
fn factor(r: &Reducer, m: &mut Module, id: NodeId) -> Option<Factor> {
    let mut links = Vec::new();
    let mut f = broadcast_factor(m, id, &r.boundary, true, |id, operand| {
        let (link, &[x]) = operation(m, id)? else {
            return None;
        };
        let name = match link {
            "exp" => "exp",
            "softplus" => "softplus",
            "invlogit" => "invlogit",
            _ => return None,
        };
        let value = scalar(r, m, operand(x)?)?;
        links.push((id, name, value));
        Some(id)
    })?;
    for (_, v) in &mut f.parameters {
        if let Some(&(_, name, value)) = links.iter().find(|(id, _, _)| id == v) {
            *v = materialize(m, op(name, [Expr::Node(value)]));
            flatppl_infer::annotate_rebuilt(m, *v);
        }
    }
    Some(f)
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<Expr> {
    if call(m, id, "builtin_logdensityof").is_some() {
        return poisson_glm(r, m, id);
    }
    let [values] = *call(m, id, "sum")?.args else {
        return None;
    };
    // A plain product can be matrix multiplication, even when both
    // operands and the result have exactly the observation shape.
    let rows = resolve(m, values, &r.boundary);
    call(m, rows, "broadcast")?;
    let (f, weights) = match operation(m, rows) {
        Some(("mul", &[a, b])) => [(a, b), (b, a)]
            .into_iter()
            .find_map(|(x, w)| Some((factor(r, m, x)?, Some(w))))?,
        _ => (factor(r, m, values)?, None),
    };
    let family = m.resolve(f.constructor).to_owned();
    if !matches!(
        family.as_str(),
        "Gamma" | "Beta" | "Exponential" | "Rayleigh"
    ) {
        return None;
    }
    let y = f.observed;
    let dims = real_shape(m.type_of(y)?)?;
    let n = dims.iter().try_fold(1usize, |n, d| n.checked_mul(*d))?;
    // A nested density broadcast can defer the element type. Its
    // iteration axes must still agree with the observations exactly.
    let Type::Array { shape, .. } = m.type_of(values)? else {
        return None;
    };
    if !(2..=1 << 24).contains(&n)
        || !r.data_only(m, y)
        || !matches!(m.type_of(y)?,Type::Array{shape:s,..} if s == shape)
    {
        return None;
    }
    let (lo, hi) = range(r, m, y)?;
    if lo < 0.0
        || (family != "Exponential" && (lo as f32) < f32::MIN_POSITIVE)
        || (family == "Beta" && (hi as f32) >= 1.0)
    {
        return None;
    }
    let mut keys = vec![y];
    let mut work = n as f64;
    if let Some(w) = weights {
        if m.type_of(w) != m.type_of(y) || !r.data_only(m, w) {
            return None;
        }
        let (a, b) = range(r, m, w)?;
        if a < 0.0 {
            return None;
        }
        work *= b.max(1.0);
        keys.push(w);
    }
    let mut parameters = Vec::new();
    for &(key, x) in &f.parameters {
        let x = scalar(r, m, x)?;
        let (a, b) = parameter_bounds(r, m, x)?;
        if (a as f32) < f32::MIN_POSITIVE
            || (matches!(m.resolve(key), "shape" | "alpha" | "beta") && b > 64.0)
        {
            return None;
        }
        // Keep the anchor, residuals and first derivatives finite in f32.
        let bound = if family == "Rayleigh" {
            if lo * lo < f64::from(f32::MIN_POSITIVE) || (lo / b) < f64::from(f32::MIN_POSITIVE) {
                return None;
            }
            hi.max(1.0).powi(2) * a.recip().max(1.0).powi(3)
        } else {
            (b.max(1.0) * hi.max(1.0)).max(a.recip())
        };
        if work * bound > f64::from(f32::MAX) / 256.0 {
            return None;
        }
        parameters.push((key, x));
    }
    let coefficient = |name: &str| {
        parameters
            .iter()
            .find(|(k, _)| m.resolve(*k) == name)
            .map(|(_, x)| Expr::Node(*x))
    };
    let rate = coefficient("rate");
    let scale = coefficient("scale");
    let shape = coefficient("shape");
    let alpha = coefficient("alpha");
    let beta = coefficient("beta");
    // sum w log f(y) = W log f(c) + eta . sum w (T(y)-T(c))
    //                  + sum w (h(y)-h(c)). The native anchor retains
    // normalization and all parameter checks even when W is zero.
    let mass = match weights {
        Some(w) => r.summary(m, w, "product_sum", op("sum", [Expr::Node(w)])),
        None => num(n as f64),
    };
    let x = Expr::Node(y);
    let center = {
        // The centre must follow the mass. Zero-weight outliers would
        // otherwise force cancellation against a distant anchor.
        let mean = if let Some(w) = weights {
            let denominator = op(
                "ifelse",
                [op("iszero", [mass.clone()]), num(1.0), mass.clone()],
            );
            let fractions = map("divide", [Expr::Node(w), denominator]);
            op("sum", [map("mul", [fractions, x.clone()])])
        } else {
            op("mean", [x.clone()])
        };
        r.summary_for(
            m,
            &keys,
            "family_center",
            op("max", [num(lo), op("min", [num(hi), mean])]),
        )
    };
    let anchor = r.anchor(m, &f, &parameters, center.clone());
    let base = op("mul", [mass, anchor]);
    let mut sum = |kind, values: Expr| {
        let weighted = match weights {
            Some(w) => map("mul", [Expr::Node(w), values]),
            None => values,
        };
        r.summary_for(m, &keys, kind, op("sum", [weighted]))
    };
    let delta = map("sub", [x.clone(), center.clone()]);
    if family == "Exponential" {
        return Some(op(
            "sub",
            [base, op("mul", [rate?, sum("family_delta", delta)])],
        ));
    }
    let logs = sum("family_logs", relative_log(x.clone(), center.clone()));
    let linear = |a, stat| op("mul", [op("sub", [a, num(1.0)]), stat]);
    Some(match family.as_str() {
        "Gamma" => op(
            "sub",
            [
                op("add", [base, linear(shape?, logs)]),
                op("mul", [rate?, sum("family_delta", delta)]),
            ],
        ),
        "Beta" => {
            let complements = sum("family_complements", complement_relative_log(x, center));
            op(
                "add",
                [
                    base,
                    op("add", [linear(alpha?, logs), linear(beta?, complements)]),
                ],
            )
        }
        "Rayleigh" => {
            let squares = sum(
                "family_squares",
                map("mul", [delta, map("add", [x, center])]),
            );
            let scale = scale?;
            let standardized = op("divide", [op("divide", [squares, scale.clone()]), scale]);
            op(
                "sub",
                [op("add", [base, logs]), op("mul", [num(0.5), standardized])],
            )
        }
        _ => unreachable!(),
    })
}

// With a fixed offset z = X beta, the only live law is a Poisson on
// sum(y) with log rate alpha + logsumexp(z). Evaluate the allocation
// constant near the joint mode, retaining the native large-count score.
fn poisson_glm(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<Expr> {
    use super::multivariate::vector;
    use flatppl_core::{ConstRef, Dim, MemberId, graph, member::members};
    let [kernel, params, y] = *call(m, id, "builtin_logdensityof")?.args else {
        return None;
    };
    if m.const_ref(kernel)
        != Some(ConstRef::Member(MemberId::Regression(
            members::Regression::PoissonLogGLM,
        )))
    {
        return None;
    }
    let params = call(m, resolve(m, params, &r.boundary), "record")?;
    let field = |name: &str| {
        params
            .named
            .iter()
            .find(|f| m.resolve(f.name) == name)
            .map(|f| f.value)
    };
    let (x, b, a) = (field("x")?, field("beta")?, field("alpha")?);
    let [n, p] = *real_shape(m.type_of(x)?)? else {
        return None;
    };
    let keys = [x, b, y];
    if n < 4
        || !keys.iter().all(|&id| r.data_only(m, id))
        || r.data_only(m, a)
        || real_shape(m.type_of(b)?)? != [p]
        || !matches!(m.type_of(y)?, Type::Array{shape,elem} if **shape==[Dim::Static(n as u32)] && **elem==Type::Scalar(ScalarType::Integer))
    {
        return None;
    }
    let magnitude = |x| range(r, m, x).map(|(lo, hi)| lo.abs().max(hi.abs()));
    if magnitude(x)? * magnitude(b)? * p as f64 > f64::from(f32::MAX.ln()) / 2.0 {
        return None;
    }
    // Unsupported rows contribute -inf but no derivative. Exclude them
    // from both the total and its exposure, including the empty case.
    let supported = shared(m, map("ge", [Expr::Node(y), Expr::Integer(0)]));
    let any = op("lany", [supported.clone()]);
    let counts = map(
        "ifelse",
        [supported.clone(), map("real", [Expr::Node(y)]), num(0.0)],
    );
    let total = shared(m, op("sum", [counts]));
    let z = op("mul", [Expr::Node(x), Expr::Node(b)]);
    let offsets = map("ifelse", [supported, z, op("neg", [Expr::Constant("inf")])]);
    let exposure = r.summary_for(
        m,
        &keys,
        "poisson_log_exposure",
        op(
            "ifelse",
            [any.clone(), op("logsumexp", [offsets]), num(0.0)],
        ),
    );
    let point = r.summary(
        m,
        y,
        "poisson_glm_point",
        op("ifelse", [any, total.clone(), num(-1.0)]),
    );
    let mode = op(
        "sub",
        [
            op("log", [op("max", [total.clone(), num(1.0)])]),
            exposure.clone(),
        ],
    );
    let mode = materialize(m, mode);
    let pooled = materialize(m, op("rowstack", [vector([vector([exposure])])]));
    let one = materialize(m, vector([num(1.0)]));
    let mut density = |design, beta, alpha, response| {
        let fields =
            [("x", design), ("alpha", alpha), ("beta", beta)].map(|(name, v)| (m.intern(name), v));
        let p = graph::build_record(m, &fields);
        op(
            "builtin_logdensityof",
            [Expr::Node(kernel), Expr::Node(p), response],
        )
    };
    let reference = density(x, b, mode, Expr::Node(y));
    let baseline = density(pooled, one, mode, vector([total]));
    let score = density(pooled, one, a, vector([point]));
    let allocation = r.summary_for(
        m,
        &keys,
        "poisson_glm_allocation",
        op("sub", [reference, baseline]),
    );
    Some(op("add", [score, allocation]))
}
