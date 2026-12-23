//! Fundamental distributions and scalar functions in HS³ 0.3.
use crate::distribution::{bounded_exponential, emit_distribution, field_node};
use crate::expr::{parse_v03, v03_identifiers, wrap_callback};
use crate::model::Distribution;
use crate::{Error, Result};
use flatppl_convert::Builder;
use flatppl_core::id::NodeId;
use flatppl_core::node::Node;
use serde_json::Value;

#[path = "calculus.rs"]
mod calculus;
pub(crate) use calculus::{derivative, integral};

#[path = "resonance.rs"]
mod resonance;

#[path = "variate_parameters.rs"]
mod variate_parameters;
pub(super) use variate_parameters::log_kernel;

pub(super) type Axis<'a> = (&'a str, Option<(f64, f64)>);

fn invalid(obj: &Value, message: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!(
        "{} `{}`: {message}",
        obj["type"].as_str().unwrap_or("object"),
        obj["name"].as_str().unwrap_or("?")
    ))
}

fn name<'a>(obj: &'a Value, key: &str) -> Result<&'a str> {
    obj[key]
        .as_str()
        .ok_or_else(|| invalid(obj, format_args!("expected a name in `{key}`")))
}

fn array<'a>(obj: &'a Value, key: &str) -> Result<&'a [Value]> {
    obj[key]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| invalid(obj, format_args!("expected an array in `{key}`")))
}

fn operand(b: &mut Builder, obj: &Value, key: &str) -> Result<NodeId> {
    field_node(
        b,
        obj.get(key)
            .ok_or_else(|| invalid(obj, format_args!("missing `{key}`")))?,
    )
}

/// A generic PDF's variates require the data/analysis context. Numeric slots
/// of the multivariate normal's x array are observed coordinates, not names.
pub(super) fn variates(obj: &Value) -> Result<Vec<String>> {
    let field = match name(obj, "type")? {
        "generic_dist" => return Ok(Vec::new()),
        "multivariate_normal_dist" => {
            let mut vars = Vec::new();
            for x in array(obj, "x")? {
                if let Some(s) = x.as_str() {
                    vars.push(s.to_owned());
                } else if !x.is_number() {
                    return Err(invalid(obj, "expected names or numbers in `x`"));
                }
            }
            return Ok(vars);
        }
        "crystalball_dist" | "crystalball_doublesided_dist" => "m",
        "argus_dist" | "relativistic_breit_wigner_dist" => "mass",
        "decay_dist" => "t",
        _ => "x",
    };
    Ok(vec![name(obj, field)?.to_owned()])
}

/// Names referenced by scalar operands, excluding a distribution's variates
/// and domain names. Function variable operands are included.
pub(super) fn references(obj: &Value) -> Result<Vec<String>> {
    fn collect(obj: &Value, val: &Value, refs: &mut Vec<String>) -> Result<()> {
        match val {
            Value::String(s) => refs.push(s.clone()),
            Value::Number(_) => {}
            Value::Array(values) => {
                for v in values {
                    collect(obj, v, refs)?;
                }
            }
            _ => {
                return Err(invalid(
                    obj,
                    format_args!("expected numeric operands or names, got {val}"),
                ));
            }
        }
        Ok(())
    }
    let kind = name(obj, "type")?;
    let fields: &[&str] = match kind {
        "generic" | "generic_dist" => return v03_identifiers(name(obj, "expression")?),
        "gaussian_dist" | "normal_dist" => &["mean", "sigma"],
        "lognormal_dist" | "landau_dist" => &["mu", "sigma"],
        "generalized_normal_dist" => &["mean", "alpha", "beta"],
        "exponential_dist" => &["c"],
        "poisson_dist" | "poisson_continuous_dist" => &["mean"],
        "uniform_dist" => &[],
        "argus_dist" => &["resonance", "slope", "power"],
        "chebychev_dist" | "polynomial_dist" => &["coefficients"],
        "multivariate_normal_dist" => &["mean", "covariances"],
        "crystalball_dist" => &["m0", "sigma", "alpha", "n"],
        "crystalball_doublesided_dist" if obj.get("sigma").is_some() => {
            &["m0", "sigma", "alpha_L", "alpha_R", "n_L", "n_R"]
        }
        "crystalball_doublesided_dist" => &[
            "m0", "sigma_L", "sigma_R", "alpha_L", "alpha_R", "n_L", "n_R",
        ],
        "decay_dist" => &["tau", "resolutionModel"],
        "relativistic_breit_wigner_dist" => &["resonance"],
        "sum" => &["summands"],
        "product" => &["factors"],
        "polynomial" => &["x", "coefficients"],
        "gauss_model_function" => &["x", "mean", "sigma"],
        "truth_model_function" => &["x"],
        "derivative" => &["function", "x"],
        "integral" => &["integrand", "variables"],
        _ => return Err(invalid(obj, "unknown HS3 0.3 type")),
    };
    let mut refs = Vec::new();
    for field in fields {
        collect(obj, &obj[field], &mut refs)?;
    }
    if kind == "relativistic_breit_wigner_dist" {
        for channel in array(obj, "channels")? {
            collect(obj, &channel["Gamma"], &mut refs)?;
            for field in ["m1", "m2", "R"] {
                if let Some(v) = channel.get(field) {
                    collect(obj, v, &mut refs)?;
                }
            }
        }
    }
    Ok(refs)
}

pub(super) fn normalized_on_bounds(kind: &str) -> bool {
    matches!(
        kind,
        "uniform_dist"
            | "chebychev_dist"
            | "polynomial_dist"
            | "generic_dist"
            | "exponential_dist"
            | "poisson_continuous_dist"
            | "crystalball_dist"
            | "crystalball_doublesided_dist"
            | "decay_dist"
            | "relativistic_breit_wigner_dist"
    )
}

pub(super) fn support(b: &mut Builder, bounds: Option<(f64, f64)>) -> NodeId {
    if let Some((lo, hi)) = bounds {
        let lo = b.lit_real(lo);
        let hi = b.lit_real(hi);
        b.call("interval", &[lo, hi])
    } else {
        let reals = b.sym("reals");
        b.m.alloc(Node::Const(reals))
    }
}

pub(super) fn weighted(
    b: &mut Builder,
    body: NodeId,
    axes: &[Axis],
    operator: &str,
) -> Result<NodeId> {
    if axes.is_empty() {
        return Err(Error::Unsupported(
            "no variates for an HS3 density or integral".into(),
        ));
    }
    let sets: Vec<_> = axes
        .iter()
        .map(|(name, bounds)| (*name, support(b, *bounds)))
        .collect();
    let set = if sets.len() == 1 {
        sets[0].1
    } else {
        b.call_fields("cartprod", &sets)
    };
    let base = b.call("Lebesgue", &[set]);
    let names: Vec<_> = axes.iter().map(|(name, _)| *name).collect();
    Ok(wrap_callback(b, body, &names, axes.len() > 1).apply_weight(b, operator, base))
}

pub(super) fn generic_distribution(b: &mut Builder, body: NodeId, axes: &[Axis]) -> Result<NodeId> {
    let measure = weighted(b, body, axes, "weighted")?;
    Ok(b.call("normalize", &[measure]))
}

pub(super) fn log_shape(b: &mut Builder, body: NodeId, axis: Axis) -> Result<NodeId> {
    let measure = weighted(b, body, &[axis], "logweighted")?;
    Ok(b.call("normalize", &[measure]))
}

fn continued_poisson(b: &mut Builder, rate: NodeId, bounds: Option<(f64, f64)>) -> Result<NodeId> {
    let measure = b.module_user_call("hepphys", "ContinuedPoisson", &[rate]);
    let Some((lo, hi)) = bounds else {
        return Ok(measure);
    };
    if lo <= 0.0 && hi == f64::INFINITY {
        return Ok(measure);
    }
    if lo.max(0.0).ceil() > hi.floor() {
        return Err(Error::Unsupported(
            "continued Poisson normalization domain contains no nonnegative integers".into(),
        ));
    }
    let set = support(b, bounds);
    // HS³ §2.1.1 uses the discrete Poisson mass even for fractional observations.
    // For [0, k] the mass is Q(k+1, rate), including very wide ROOT ranges.
    let mass = if lo <= 0.0 {
        let shape = b.lit_real(hi.floor() + 1.0);
        b.module_user_call("specfun", "gammaincc", &[shape, rate])
    } else {
        let lower = b.lit_real(lo.ceil());
        let above = b.module_user_call("specfun", "gammainc", &[lower, rate]);
        if hi.is_infinite() {
            above
        } else {
            // Subtract in the smaller tail to avoid cancellation near one.
            let upper = b.lit_real(hi.floor() + 1.0);
            let beyond = b.module_user_call("specfun", "gammainc", &[upper, rate]);
            let right = b.call("sub", &[above, beyond]);
            let through = b.module_user_call("specfun", "gammaincc", &[upper, rate]);
            let below = b.module_user_call("specfun", "gammaincc", &[lower, rate]);
            let left = b.call("sub", &[through, below]);
            let use_left = b.call("lt", &[through, above]);
            b.call("ifelse", &[use_left, left, right])
        }
    };
    let one = b.lit_real(1.0);
    let scale = b.call("divide", &[one, mass]);
    let continuous = b.call("truncate", &[measure, set]);
    Ok(b.call("weighted", &[scale, continuous]))
}

pub(super) fn distribution(
    b: &mut Builder,
    obj: &Value,
    bounds: Option<(f64, f64)>,
) -> Result<NodeId> {
    let kind = name(obj, "type")?;
    let _ = variates(obj)?;
    references(obj)?;
    match kind {
        "generic_dist" | "decay_dist" => {
            return Err(invalid(obj, "requires resolved functions and variates"));
        }
        "poisson_dist" | "poisson_continuous_dist" if obj.get("integer").is_some() => {
            return Err(invalid(obj, "the integer key is forbidden in HS3 0.3"));
        }
        "poisson_continuous_dist" => {
            let rate = operand(b, obj, "mean")?;
            return continued_poisson(b, rate, bounds);
        }
        "relativistic_breit_wigner_dist" => return resonance::distribution(b, obj, bounds),
        "crystalball_dist" | "crystalball_doublesided_dist" => {
            return crystal_ball(b, obj, bounds, false);
        }
        "landau_dist" => {
            if obj.get("mean").is_some() {
                return Err(invalid(obj, "use mu for the Landau location"));
            }
            let mu = operand(b, obj, "mu")?;
            let sigma = operand(b, obj, "sigma")?;
            return Ok(b.module_user_call("hepphys", "Landau", &[mu, sigma]));
        }
        "exponential_dist" if let Some(bounds) = bounds => {
            let x = name(obj, "x")?;
            let c = operand(b, obj, "c")?;
            return Ok(bounded_exponential(b, x, c, bounds));
        }
        "uniform_dist" | "polynomial_dist" | "chebychev_dist"
            if !bounds.is_some_and(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo < hi) =>
        {
            return Err(invalid(
                obj,
                "requires a finite, nonempty normalization interval",
            ));
        }
        "polynomial_dist" if array(obj, "coefficients")?.is_empty() => {
            return Err(invalid(obj, "zero polynomial has zero total mass"));
        }
        "multivariate_normal_dist"
        | "gaussian_dist"
        | "normal_dist"
        | "generalized_normal_dist"
        | "lognormal_dist"
        | "exponential_dist"
        | "uniform_dist"
        | "poisson_dist"
        | "argus_dist"
        | "polynomial_dist"
        | "chebychev_dist" => {}
        _ => return Err(Error::UnknownDistType(kind.to_owned())),
    }
    // Components synthesized from an array_dist have a variate in place of
    // a top-level object name.
    let mut legacy = obj.clone();
    if legacy.get("name").is_none() {
        legacy["name"] = Value::from(name(obj, "x")?);
    }
    let legacy: Distribution = serde_json::from_value(legacy)?;
    emit_distribution(b, &legacy, bounds, None, None)
}

/// In a finite range, a Crystal Ball tail with n <= 1 can be normalized,
/// although the full-line probability law in the hep-physics module cannot.
fn crystal_ball(
    b: &mut Builder,
    obj: &Value,
    bounds: Option<(f64, f64)>,
    raw: bool,
) -> Result<NodeId> {
    let double = name(obj, "type")? == "crystalball_doublesided_dist";
    let x = name(obj, "m")?;
    let m0 = operand(b, obj, "m0")?;
    let point = b.self_ref(x);
    let dev = b.call("sub", &[point, m0]);
    let zero = b.lit_real(0.0);
    let left = b.call("lt", &[dev, zero]);
    let unrestricted = bounds.is_none_or(|(lo, hi)| lo == f64::NEG_INFINITY && hi == f64::INFINITY);
    let normalized = |b: &mut Builder, measure| {
        if unrestricted {
            return measure;
        }
        let set = support(b, bounds);
        let truncated = b.call("truncate", &[measure, set]);
        b.call("normalize", &[truncated])
    };
    let (t, alpha, n, tail) = if double {
        if obj.get("alpha").is_some()
            || obj.get("n").is_some()
            || (obj.get("sigma").is_some()
                && (obj.get("sigma_L").is_some() || obj.get("sigma_R").is_some()))
        {
            return Err(invalid(
                obj,
                "incompatible single- and double-sided Crystal Ball parameters",
            ));
        }
        let (sl, sr) = if obj.get("sigma").is_some() {
            let sigma = operand(b, obj, "sigma")?;
            (sigma, sigma)
        } else {
            (operand(b, obj, "sigma_L")?, operand(b, obj, "sigma_R")?)
        };
        let al = operand(b, obj, "alpha_L")?;
        let ar = operand(b, obj, "alpha_R")?;
        let nl = operand(b, obj, "n_L")?;
        let nr = operand(b, obj, "n_R")?;
        if !raw
            && unrestricted
            && ["n_L", "n_R"]
                .iter()
                .any(|k| obj[k].as_f64().is_some_and(|n| n <= 1.0))
        {
            return Err(invalid(
                obj,
                "Crystal Ball tails over the full line require n > 1",
            ));
        }
        if !raw
            && (unrestricted
                || ["n_L", "n_R"]
                    .iter()
                    .all(|k| obj[k].as_f64().is_some_and(|n| n > 1.0)))
        {
            let d = b.module_user_call(
                "hepphys",
                "DoubleSidedCrystalBall",
                &[m0, sl, sr, al, ar, nl, nr],
            );
            return Ok(normalized(b, d));
        }
        let sigma = b.call("ifelse", &[left, sl, sr]);
        let alpha = b.call("ifelse", &[left, al, ar]);
        let n = b.call("ifelse", &[left, nl, nr]);
        let tsigned = b.call("divide", &[dev, sigma]);
        let t = b.call("abs", &[tsigned]);
        let tail = b.call("gt", &[t, alpha]);
        (t, alpha, n, tail)
    } else {
        if ["alpha_L", "alpha_R", "n_L", "n_R", "sigma_L", "sigma_R"]
            .iter()
            .any(|k| obj.get(k).is_some())
        {
            return Err(invalid(
                obj,
                "double-sided fields require crystalball_doublesided_dist",
            ));
        }
        let sigma = operand(b, obj, "sigma")?;
        let alpha_signed = operand(b, obj, "alpha")?;
        let alpha = b.call("abs", &[alpha_signed]);
        let n = operand(b, obj, "n")?;
        if !raw && unrestricted && obj["n"].as_f64().is_some_and(|n| n <= 1.0) {
            return Err(invalid(
                obj,
                "Crystal Ball tail over the full line requires n > 1",
            ));
        }
        if !raw
            && (unrestricted
                || (obj["alpha"].as_f64().is_some_and(|alpha| alpha > 0.0)
                    && obj["n"].as_f64().is_some_and(|n| n > 1.0)))
        {
            let d = if obj["alpha"].as_f64().is_some_and(|a| a > 0.0) {
                b.module_user_call("hepphys", "CrystalBall", &[m0, sigma, alpha_signed, n])
            } else {
                let one = b.lit_real(1.0);
                let standard = b.module_user_call("hepphys", "CrystalBall", &[zero, one, alpha, n]);
                let neg_sigma = b.call("neg", &[sigma]);
                let low_tail = b.call("gt", &[alpha_signed, zero]);
                let scale = b.call("ifelse", &[low_tail, sigma, neg_sigma]);
                b.call("locscale", &[standard, m0, scale])
            };
            return Ok(normalized(b, d));
        }
        let z = b.call("divide", &[dev, sigma]);
        let zneg = b.call("neg", &[z]);
        let low_tail = b.call("gt", &[alpha_signed, zero]);
        let t = b.call("ifelse", &[low_tail, zneg, z]);
        let tail = b.call("gt", &[t, alpha]);
        (t, alpha, n, tail)
    };
    let minus_half = b.lit_real(-0.5);
    let t2 = b.call("mul", &[t, t]);
    let core = b.call("mul", &[minus_half, t2]);
    let a2 = b.call("mul", &[alpha, alpha]);
    let boundary = b.call("mul", &[minus_half, a2]);
    let excess = b.call("sub", &[t, alpha]);
    let excess = b.call("max", &[zero, excess]);
    let scaled = b.call("mul", &[alpha, excess]);
    let scaled = b.call("divide", &[scaled, n]);
    let log = b.call("log1p", &[scaled]);
    let correction = b.call("mul", &[n, log]);
    let log_tail = b.call("sub", &[boundary, correction]);
    let body = b.call("ifelse", &[tail, log_tail, core]);
    if raw {
        Ok(body)
    } else {
        log_shape(b, body, (x, bounds))
    }
}

pub(super) fn function(b: &mut Builder, obj: &Value) -> Result<NodeId> {
    match name(obj, "type")? {
        "generic" => parse_v03(b, name(obj, "expression")?),
        "sum" | "product" => {
            let (field, op, unit) = if obj["type"] == "sum" {
                ("summands", "add", 0.0)
            } else {
                ("factors", "mul", 1.0)
            };
            let mut values = array(obj, field)?.iter();
            let Some(first) = values.next() else {
                return Ok(b.lit_real(unit));
            };
            let first = field_node(b, first)?;
            values.try_fold(first, |acc, v| {
                let next = field_node(b, v)?;
                Ok(b.call(op, &[acc, next]))
            })
        }
        "polynomial" => {
            let x = b.self_ref(name(obj, "x")?);
            let coefficients = array(obj, "coefficients")?
                .iter()
                .map(|v| field_node(b, v))
                .collect::<Result<Vec<_>>>()?;
            if coefficients.is_empty() {
                return Ok(b.lit_real(0.0));
            }
            let coefficients = b.array(&coefficients);
            Ok(b.call("polynomial", &[coefficients, x]))
        }
        "gauss_model_function" => {
            let x = b.self_ref(name(obj, "x")?);
            let mu = operand(b, obj, "mean")?;
            let sigma = operand(b, obj, "sigma")?;
            let normal = b.call_kw("Normal", &[("mu", mu), ("sigma", sigma)]);
            Ok(b.call("densityof", &[normal, x]))
        }
        "truth_model_function" => {
            let reason = "a Dirac delta has no ordinary scalar value outside a convolution";
            Err(invalid(obj, reason))
        }
        "integral" | "derivative" => Err(invalid(obj, "requires the resolved function body")),
        _ => Err(invalid(obj, "unknown HS3 0.3 function type")),
    }
}

pub(super) fn decay_log_density(
    b: &mut Builder,
    obj: &Value,
    resolution: &Value,
) -> Result<NodeId> {
    let axis = name(obj, "t")?;
    if name(resolution, "x")? != axis {
        return Err(invalid(
            obj,
            "resolution model must use the decay-time variate",
        ));
    }
    let kind = obj["decayType"]
        .as_u64()
        .filter(|v| *v <= 2)
        .ok_or_else(|| invalid(obj, "decayType must be 0, 1 or 2"))?;
    let tau = operand(b, obj, "tau")?;
    let one = b.lit_real(1.0);
    let rate = b.call("divide", &[one, tau]);
    let t = b.self_ref(axis);
    let log_shape_value = match name(resolution, "type")? {
        "truth_model_function" => {
            let zero = b.lit_real(0.0);
            let y = if kind == 2 { b.call("neg", &[t]) } else { t };
            let mag = b.call("abs", &[y]);
            let scaled = b.call("divide", &[mag, tau]);
            let decay = b.call("neg", &[scaled]);
            let log_rate = b.call("log", &[rate]);
            let log = b.call("add", &[log_rate, decay]);
            if kind == 1 {
                log
            } else {
                let allowed = b.call("ge", &[y, zero]);
                let minus_inf = b.lit_real(f64::NEG_INFINITY);
                b.call("ifelse", &[allowed, log, minus_inf])
            }
        }
        "gauss_model_function" => {
            let mu = operand(b, resolution, "mean")?;
            let sigma = operand(b, resolution, "sigma")?;
            let y = b.call("sub", &[t, mu]);
            let flipped = b.call("neg", &[y]);
            let emg = flatppl_convert::exponentially_modified_normal_logpdf;
            match kind {
                0 => emg(b.m, rate, sigma, y),
                2 => emg(b.m, rate, sigma, flipped),
                _ => {
                    let right = emg(b.m, rate, sigma, y);
                    let left = emg(b.m, rate, sigma, flipped);
                    b.call("logaddexp", &[left, right])
                }
            }
        }
        _ => {
            return Err(invalid(
                obj,
                "expected a Gaussian or truth resolution model",
            ));
        }
    };
    if kind == 1 {
        let ln2 = b.lit_real(std::f64::consts::LN_2);
        Ok(b.call("sub", &[log_shape_value, ln2]))
    } else {
        Ok(log_shape_value)
    }
}
