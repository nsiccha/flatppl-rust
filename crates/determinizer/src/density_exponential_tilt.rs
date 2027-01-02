//! Exponential tilts that stay in an existing distribution family.
//! Recognition precedes measure elimination, so scoring and sampling agree.

use super::*;
use crate::density::builtin_op;
use flatppl_core::BuiltinId;
use flatppl_core::CatalogueId;
use flatppl_core::ConstRef;
use flatppl_core::DistId;
use flatppl_core::graph;

pub(crate) struct Law {
    pub measure: NodeId,
    pub valid: NodeId,
    pub integer: bool,
    pub log_beta: Option<NodeId>,
    score: Score,
}

#[derive(Clone, Copy)]
enum Score {
    Primitive,
    Binomial {
        n: NodeId,
        p: NodeId,
        theta: NodeId,
    },
    Poisson {
        rate: NodeId,
        theta: NodeId,
        log_rate: NodeId,
    },
    Geometric {
        p: NodeId,
        theta: NodeId,
        log_failure: NodeId,
    },
    NegativeBinomial {
        source: NodeId,
        theta: NodeId,
        shape: NodeId,
        log_ratio: NodeId,
        log_beta: NodeId,
    },
}

/// Match either normalized log weighting or its equivalent `tilt` spelling.
pub(crate) fn recognize(m: &mut Module, node: NodeId) -> Option<Law> {
    let node = resolve_ref_chain(m, node).0;
    let (weight, base, reference, logweighted) = match builtin_op(m, node)? {
        BuiltinId::Normalize => {
            let normalized = graph::expect_call(m, node, BuiltinId::Normalize)?;
            let [weighted] = *normalized.args else {
                return None;
            };
            let weighted = resolve_ref_chain(m, weighted).0;
            let call = graph::expect_call(m, weighted, BuiltinId::Logweighted)?;
            if call.args.len() < 2 {
                return None;
            }
            (call.args[0], call.args[1], None, weighted)
        }
        BuiltinId::Tilt => {
            let call = graph::expect_call(m, node, BuiltinId::Tilt)?;
            let [source, base] = *call.args else {
                return None;
            };
            let source = resolve_ref_chain(m, source).0;
            let call = graph::expect_call(m, source, BuiltinId::Logweighted)?;
            if call.args.len() < 2 {
                return None;
            }
            (call.args[0], base, Some(call.args[1]), source)
        }
        _ => return None,
    };
    let parameter = crate::extras::bind_extras(m, logweighted, weight, 2, 1).ok()?;
    let base = resolve_ref_chain(m, base).0;
    let measure_type = m.type_of(base).cloned();
    let inherited = recognize(m, base);
    let base = inherited.as_ref().map_or(base, |law| law.measure);
    let (ctor, parameters) = split_kernel_constructor(m, base)?;
    let CatalogueId::Base(kind) = ctor else {
        return None;
    };
    if !matches!(
        kind,
        BuiltinId::Dist(DistId::Normal)
            | BuiltinId::Dist(DistId::Gamma)
            | BuiltinId::Dist(DistId::Exponential)
            | BuiltinId::Dist(DistId::ChiSquared)
            | BuiltinId::Dist(DistId::Bernoulli)
            | BuiltinId::Dist(DistId::Binomial)
            | BuiltinId::Dist(DistId::Poisson)
            | BuiltinId::Dist(DistId::Geometric)
            | BuiltinId::Dist(DistId::NegativeBinomial)
            | BuiltinId::Dist(DistId::NegativeBinomial2)
            | BuiltinId::Dist(DistId::MvNormal)
    ) {
        return None;
    }
    let vector = kind == BuiltinId::Dist(DistId::MvNormal);
    let integer = is_integer_family(kind);
    if let Some(reference) = reference
        && !unit_reference(m, reference, base, kind, vector)
    {
        return None;
    }
    let (body, input) = weight_function_body(m, weight, &parameter)?;
    let affine = affine(m, body, input, vector)?;
    let mut valid = graph::call(m, BuiltinId::Isfinite, &[affine.offset]);
    if let Some(law) = &inherited {
        valid = graph::call(m, BuiltinId::Land, &[valid, law.valid]);
    }
    let Some(theta) = affine.slope else {
        return Some(Law {
            measure: base,
            valid,
            integer,
            log_beta: inherited.as_ref().and_then(|law| law.log_beta),
            score: inherited.map_or(Score::Primitive, |law| law.score),
        });
    };
    let theta = if vector {
        let n = m.alloc(Node::Lit(Scalar::Int(iid_static_size(m, base)? as i64)));
        let zero = real(m, 0.0);
        let zeros = graph::call(m, BuiltinId::Fill, &[zero, n]);
        tilt::elementwise(m, BuiltinId::Add, &[theta, zeros])
    } else {
        theta
    };
    let finite = if vector {
        let entries = tilt::elementwise(m, BuiltinId::Isfinite, &[theta]);
        graph::call(m, BuiltinId::Lall, &[entries])
    } else {
        graph::call(m, BuiltinId::Isfinite, &[theta])
    };
    valid = graph::call(m, BuiltinId::Land, &[valid, finite]);
    let param = |m: &Module, name| find_kwarg(m, &parameters, name);
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let mut score = Score::Primitive;
    let mut log_beta = None;
    let (family, args) = match kind {
        BuiltinId::Dist(DistId::Normal) => {
            let mu = param(m, "mu")?;
            let sigma = param(m, "sigma")?;
            require_finite(m, &mut valid, mu);
            require_positive(m, &mut valid, sigma);
            let shift = graph::call(m, BuiltinId::Mul, &[theta, sigma]);
            let shift = graph::call(m, BuiltinId::Mul, &[shift, sigma]);
            let mean = graph::call(m, BuiltinId::Add, &[mu, shift]);
            require_finite(m, &mut valid, mean);
            (BuiltinId::Dist(DistId::Normal), vec![mean, sigma])
        }
        BuiltinId::Dist(DistId::Gamma)
        | BuiltinId::Dist(DistId::Exponential)
        | BuiltinId::Dist(DistId::ChiSquared) => {
            let rate = if kind == BuiltinId::Dist(DistId::ChiSquared) {
                real(m, 0.5)
            } else {
                param(m, "rate")?
            };
            require_positive(m, &mut valid, rate);
            let tilted_rate = graph::call(m, BuiltinId::Sub, &[rate, theta]);
            require_positive(m, &mut valid, tilted_rate);
            let safe_rate = graph::call(m, BuiltinId::Ifelse, &[valid, tilted_rate, one]);
            if kind == BuiltinId::Dist(DistId::Exponential) {
                (BuiltinId::Dist(DistId::Exponential), vec![safe_rate])
            } else {
                let shape = if kind == BuiltinId::Dist(DistId::ChiSquared) {
                    let k = param(m, "k")?;
                    let half = real(m, 0.5);
                    graph::call(m, BuiltinId::Mul, &[k, half])
                } else {
                    param(m, "shape")?
                };
                require_positive(m, &mut valid, shape);
                let safe_shape = graph::call(m, BuiltinId::Ifelse, &[valid, shape, one]);
                (BuiltinId::Dist(DistId::Gamma), vec![safe_shape, safe_rate])
            }
        }
        BuiltinId::Dist(DistId::Bernoulli) | BuiltinId::Dist(DistId::Binomial) => {
            let (p, theta) = match inherited.as_ref().map(|law| law.score) {
                Some(Score::Binomial {
                    p, theta: previous, ..
                }) => (p, graph::call(m, BuiltinId::Add, &[previous, theta])),
                _ => (param(m, "p")?, theta),
            };
            require_probability(m, &mut valid, p);
            // Never differentiate log(0) in an inactive endpoint branch.
            let at_zero = graph::call(m, BuiltinId::Iszero, &[p]);
            let at_one = equal(m, p, one);
            let endpoint = graph::call(m, BuiltinId::Lor, &[at_zero, at_one]);
            let half = real(m, 0.5);
            let interior = graph::call(m, BuiltinId::Ifelse, &[endpoint, half, p]);
            let odds = graph::call(m, BuiltinId::Logit, &[interior]);
            let odds = graph::call(m, BuiltinId::Add, &[odds, theta]);
            let probability = graph::call(m, BuiltinId::Invlogit, &[odds]);
            let probability = graph::call(m, BuiltinId::Ifelse, &[endpoint, p, probability]);
            let probability = graph::call(m, BuiltinId::Ifelse, &[valid, probability, zero]);
            if kind == BuiltinId::Dist(DistId::Bernoulli) {
                score = Score::Binomial { n: one, p, theta };
                (BuiltinId::Dist(DistId::Bernoulli), vec![probability])
            } else {
                let n = param(m, "n")?;
                let nonnegative = graph::call(m, BuiltinId::Ge, &[n, zero]);
                valid = graph::call(m, BuiltinId::Land, &[valid, nonnegative]);
                score = Score::Binomial { n, p, theta };
                (BuiltinId::Dist(DistId::Binomial), vec![n, probability])
            }
        }
        BuiltinId::Dist(DistId::Poisson) => {
            let (rate, theta) = match inherited.as_ref().map(|law| law.score) {
                Some(Score::Poisson {
                    rate,
                    theta: previous,
                    ..
                }) => (rate, graph::call(m, BuiltinId::Add, &[previous, theta])),
                _ => (param(m, "rate")?, theta),
            };
            require_finite(m, &mut valid, rate);
            let nonnegative = graph::call(m, BuiltinId::Ge, &[rate, zero]);
            valid = graph::call(m, BuiltinId::Land, &[valid, nonnegative]);
            let at_zero = graph::call(m, BuiltinId::Iszero, &[rate]);
            let safe = graph::call(m, BuiltinId::Ifelse, &[at_zero, one, rate]);
            let log_rate = graph::call(m, BuiltinId::Log, &[safe]);
            let log_rate = graph::call(m, BuiltinId::Add, &[log_rate, theta]);
            score = Score::Poisson {
                rate,
                theta,
                log_rate,
            };
            let rate = graph::call(m, BuiltinId::Exp, &[log_rate]);
            let rate = graph::call(m, BuiltinId::Ifelse, &[at_zero, zero, rate]);
            require_finite(m, &mut valid, rate);
            let rate = graph::call(m, BuiltinId::Ifelse, &[valid, rate, zero]);
            (BuiltinId::Dist(DistId::Poisson), vec![rate])
        }
        BuiltinId::Dist(DistId::Geometric) => {
            let (p, theta) = match inherited.as_ref().map(|law| law.score) {
                Some(Score::Geometric {
                    p, theta: previous, ..
                }) => (p, graph::call(m, BuiltinId::Add, &[previous, theta])),
                _ => (param(m, "p")?, theta),
            };
            require_probability(m, &mut valid, p);
            require_positive(m, &mut valid, p);
            let at_one = equal(m, p, one);
            let half = real(m, 0.5);
            let interior = graph::call(m, BuiltinId::Ifelse, &[at_one, half, p]);
            let negative = graph::call(m, BuiltinId::Neg, &[interior]);
            let log_failure = graph::call(m, BuiltinId::Log1p, &[negative]);
            let log_failure = graph::call(m, BuiltinId::Add, &[log_failure, theta]);
            score = Score::Geometric {
                p,
                theta,
                log_failure,
            };
            let mass_finite = graph::call(m, BuiltinId::Lt, &[log_failure, zero]);
            let mass_finite = graph::call(m, BuiltinId::Lor, &[at_one, mass_finite]);
            valid = graph::call(m, BuiltinId::Land, &[valid, mass_finite]);
            let failure_minus_one = graph::call(m, BuiltinId::Expm1, &[log_failure]);
            let p = graph::call(m, BuiltinId::Neg, &[failure_minus_one]);
            let p = graph::call(m, BuiltinId::Ifelse, &[at_one, one, p]);
            let p = graph::call(m, BuiltinId::Ifelse, &[valid, p, one]);
            (BuiltinId::Dist(DistId::Geometric), vec![p])
        }
        BuiltinId::Dist(DistId::NegativeBinomial) | BuiltinId::Dist(DistId::NegativeBinomial2) => {
            let (source, theta) = match inherited.as_ref().map(|law| law.score) {
                Some(Score::NegativeBinomial {
                    source,
                    theta: previous,
                    ..
                }) => (source, graph::call(m, BuiltinId::Add, &[previous, theta])),
                _ => (base, theta),
            };
            let (ctor, parameters) = split_kernel_constructor(m, source)?;
            let (shape, original_ratio, mean) =
                if ctor == CatalogueId::Base(BuiltinId::Dist(DistId::NegativeBinomial)) {
                    let beta = find_kwarg(m, &parameters, "beta")?;
                    require_positive(m, &mut valid, beta);
                    (
                        find_kwarg(m, &parameters, "alpha")?,
                        graph::call(m, BuiltinId::Log1p, &[beta]),
                        None,
                    )
                } else {
                    let mu = find_kwarg(m, &parameters, "mu")?;
                    let psi = find_kwarg(m, &parameters, "psi")?;
                    require_positive(m, &mut valid, mu);
                    let log_mu = graph::call(m, BuiltinId::Log, &[mu]);
                    let log_psi = graph::call(m, BuiltinId::Log, &[psi]);
                    let ratio = graph::call(m, BuiltinId::Sub, &[log_psi, log_mu]);
                    (psi, softplus(m, ratio), Some((mu, log_mu)))
                };
            require_positive(m, &mut valid, shape);
            let log_ratio = graph::call(m, BuiltinId::Sub, &[original_ratio, theta]);
            let positive_ratio = graph::call(m, BuiltinId::Gt, &[log_ratio, zero]);
            let safe_ratio = graph::call(m, BuiltinId::Ifelse, &[positive_ratio, log_ratio, one]);
            let negative = graph::call(m, BuiltinId::Neg, &[safe_ratio]);
            let log_success = log1mexp(m, negative);
            let mut tilted_log_beta = graph::call(m, BuiltinId::Add, &[safe_ratio, log_success]);
            let mass_finite = if let Some((mu, log_mu)) = mean {
                // psi/mu may underflow even at the identity. The numerator
                // retains the law and its live derivative without that ratio.
                let tiny = graph::call(m, BuiltinId::Iszero, &[original_ratio]);
                let safe_theta = graph::call(m, BuiltinId::Ifelse, &[tiny, theta, zero]);
                let shifted = graph::call(m, BuiltinId::Expm1, &[safe_theta]);
                let delta = graph::call(m, BuiltinId::Neg, &[shifted]);
                let negative = graph::call(m, BuiltinId::Gt, &[delta, zero]);
                let numerator_theta =
                    graph::call(m, BuiltinId::Ifelse, &[negative, zero, safe_theta]);
                let shifted = graph::call(m, BuiltinId::Expm1, &[numerator_theta]);
                let shifted = graph::call(m, BuiltinId::Mul, &[mu, shifted]);
                let numerator = graph::call(m, BuiltinId::Sub, &[shape, shifted]);
                let positive = graph::call(m, BuiltinId::Gt, &[numerator, zero]);
                let finite = graph::call(m, BuiltinId::Isfinite, &[numerator]);
                let proper = graph::call(m, BuiltinId::Land, &[positive, finite]);
                let safe = graph::call(m, BuiltinId::Ifelse, &[proper, numerator, one]);
                let log = graph::call(m, BuiltinId::Log, &[safe]);
                let log = graph::call(m, BuiltinId::Sub, &[log, log_mu]);
                let log = graph::call(m, BuiltinId::Sub, &[log, numerator_theta]);
                // Away from zero, scaling the reverse seed by the large
                // numerator first can underflow. Add the positive terms in
                // log space, retaining beta even when its ratio flushes.
                let safe_delta = graph::call(m, BuiltinId::Ifelse, &[negative, delta, one]);
                let log_delta = graph::call(m, BuiltinId::Log, &[safe_delta]);
                let log_shape = graph::call(m, BuiltinId::Log, &[shape]);
                let log_beta = graph::call(m, BuiltinId::Sub, &[log_shape, log_mu]);
                let difference = graph::call(m, BuiltinId::Sub, &[log_beta, log_delta]);
                let correction = softplus(m, difference);
                let negative_log = graph::call(m, BuiltinId::Add, &[log_delta, correction]);
                let negative_log = graph::call(m, BuiltinId::Sub, &[negative_log, safe_theta]);
                let log = graph::call(m, BuiltinId::Ifelse, &[negative, negative_log, log]);
                tilted_log_beta = graph::call(m, BuiltinId::Ifelse, &[tiny, log, tilted_log_beta]);
                graph::call(m, BuiltinId::Ifelse, &[tiny, proper, positive_ratio])
            } else {
                positive_ratio
            };
            valid = graph::call(m, BuiltinId::Land, &[valid, mass_finite]);
            score = Score::NegativeBinomial {
                source,
                theta,
                shape,
                log_ratio,
                log_beta: tilted_log_beta,
            };
            log_beta = Some(tilted_log_beta);
            let beta = graph::call(m, BuiltinId::Expm1, &[log_ratio]);
            let shape = graph::call(m, BuiltinId::Ifelse, &[valid, shape, one]);
            let beta = graph::call(m, BuiltinId::Ifelse, &[valid, beta, one]);
            (BuiltinId::Dist(DistId::NegativeBinomial), vec![shape, beta])
        }
        BuiltinId::Dist(DistId::MvNormal) => {
            let mu = param(m, "mu")?;
            let cov = param(m, "cov")?;
            let shift = graph::call(m, BuiltinId::Mul, &[cov, theta]);
            let mu = graph::call(m, BuiltinId::Add, &[mu, shift]);
            (BuiltinId::Dist(DistId::MvNormal), vec![mu, cov])
        }
        _ => return None,
    };
    let measure = graph::call(m, family, &args);
    if let Some(ty) = measure_type {
        m.set_type(measure, ty);
    }
    Some(Law {
        measure,
        valid,
        integer,
        log_beta,
        score,
    })
}

pub(crate) fn density(m: &mut Module, law: Law, point: NodeId) -> Result<NodeId, RefuseError> {
    let score = match law.score {
        Score::Primitive => lower_measure_density(m, law.measure, point)?,
        Score::Binomial { n, p, theta } => binomial_density(m, n, p, theta, point),
        Score::Poisson {
            rate,
            theta,
            log_rate,
        } => {
            let at_zero = graph::call(m, BuiltinId::Iszero, &[rate]);
            let zero = real(m, 0.0);
            let log_rate = graph::call(m, BuiltinId::Ifelse, &[at_zero, zero, log_rate]);
            let weighted = count_log(m, point, log_rate);
            let tilted_rate = graph::call(m, BuiltinId::Exp, &[log_rate]);
            let factorial = log_factorial(m, point);
            let score = graph::call(m, BuiltinId::Sub, &[weighted, tilted_rate]);
            let score = graph::call(m, BuiltinId::Sub, &[score, factorial]);
            let weight = endpoint_weight(m, theta, at_zero);
            let limit = graph::call(m, BuiltinId::Mul, &[rate, weight]);
            let limit = graph::call(m, BuiltinId::Neg, &[limit]);
            let supported = graph::call(m, BuiltinId::Iszero, &[point]);
            let limit = gate_density(m, supported, limit);
            graph::call(m, BuiltinId::Ifelse, &[at_zero, limit, score])
        }
        Score::Geometric {
            p,
            theta,
            log_failure,
        } => {
            let one = real(m, 1.0);
            let at_one = equal(m, p, one);
            let safe = real(m, -std::f64::consts::LN_2);
            let log_failure = graph::call(m, BuiltinId::Ifelse, &[at_one, safe, log_failure]);
            let success = log1mexp(m, log_failure);
            let failures = count_log(m, point, log_failure);
            let score = graph::call(m, BuiltinId::Add, &[success, failures]);
            let weight = endpoint_weight(m, theta, at_one);
            let delta = graph::call(m, BuiltinId::Sub, &[p, one]);
            let limit = graph::call(m, BuiltinId::Mul, &[delta, weight]);
            let supported = graph::call(m, BuiltinId::Iszero, &[point]);
            let limit = gate_density(m, supported, limit);
            graph::call(m, BuiltinId::Ifelse, &[at_one, limit, score])
        }
        Score::NegativeBinomial {
            shape,
            log_ratio,
            log_beta,
            ..
        } => {
            let log_failure = graph::call(m, BuiltinId::Neg, &[log_ratio]);
            let success = negative_binomial_success(m, shape, log_ratio, log_beta);
            let failures = count_log(m, point, log_failure);
            let choose = negative_binomial_choose(m, shape, point);
            let score = graph::call(m, BuiltinId::Add, &[choose, success]);
            graph::call(m, BuiltinId::Add, &[score, failures])
        }
    };
    let score = if law.integer {
        let zero = real(m, 0.0);
        let supported = graph::call(m, BuiltinId::Ge, &[point, zero]);
        gate_density(m, supported, score)
    } else {
        score
    };
    Ok(guard(m, score, law.valid))
}

fn binomial_density(m: &mut Module, n: NodeId, p: NodeId, theta: NodeId, point: NodeId) -> NodeId {
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let half = real(m, 0.5);
    let at_zero = graph::call(m, BuiltinId::Iszero, &[p]);
    let at_one = equal(m, p, one);
    let endpoint = graph::call(m, BuiltinId::Lor, &[at_zero, at_one]);
    let interior = graph::call(m, BuiltinId::Ifelse, &[endpoint, half, p]);
    let odds = graph::call(m, BuiltinId::Logit, &[interior]);
    let odds = graph::call(m, BuiltinId::Add, &[odds, theta]);
    let negative = graph::call(m, BuiltinId::Neg, &[odds]);
    let success = softplus(m, negative);
    let failure = softplus(m, odds);
    let failures = graph::call(m, BuiltinId::Sub, &[n, point]);
    let successes = count_log(m, point, success);
    let failures_term = count_log(m, failures, failure);
    let penalty = graph::call(m, BuiltinId::Add, &[successes, failures_term]);
    let nf = log_factorial(m, n);
    let xf = log_factorial(m, point);
    let ff = log_factorial(m, failures);
    let choose = graph::call(m, BuiltinId::Sub, &[nf, xf]);
    let choose = graph::call(m, BuiltinId::Sub, &[choose, ff]);
    let score = graph::call(m, BuiltinId::Sub, &[choose, penalty]);

    // The supported point mass has score zero, but its one-sided derivative
    // with respect to the original p is -n exp(theta) or n exp(-theta).
    let weight_zero = endpoint_weight(m, theta, at_zero);
    let p_zero = graph::call(m, BuiltinId::Ifelse, &[at_zero, p, zero]);
    let p_zero = graph::call(m, BuiltinId::Mul, &[p_zero, weight_zero]);
    let p_zero = graph::call(m, BuiltinId::Mul, &[n, p_zero]);
    let score_zero = graph::call(m, BuiltinId::Neg, &[p_zero]);
    let no_success = graph::call(m, BuiltinId::Iszero, &[point]);
    let score_zero = gate_density(m, no_success, score_zero);
    let negative = graph::call(m, BuiltinId::Neg, &[theta]);
    let weight_one = endpoint_weight(m, negative, at_one);
    let p_one = graph::call(m, BuiltinId::Sub, &[p, one]);
    let p_one = graph::call(m, BuiltinId::Ifelse, &[at_one, p_one, zero]);
    let p_one = graph::call(m, BuiltinId::Mul, &[p_one, weight_one]);
    let score_one = graph::call(m, BuiltinId::Mul, &[n, p_one]);
    let no_failure = equal(m, point, n);
    let score_one = gate_density(m, no_failure, score_one);
    let score = graph::call(m, BuiltinId::Ifelse, &[at_zero, score_zero, score]);
    let score = graph::call(m, BuiltinId::Ifelse, &[at_one, score_one, score]);
    let upper = graph::call(m, BuiltinId::Le, &[point, n]);
    gate_density(m, upper, score)
}

// Preserve finite one-sided derivatives while keeping the point-mass value
// defined when that derivative overflows. Mask before exp for inactive AD.
fn endpoint_weight(m: &mut Module, theta: NodeId, active: NodeId) -> NodeId {
    let zero = real(m, 0.0);
    let theta = graph::call(m, BuiltinId::Ifelse, &[active, theta, zero]);
    let weight = graph::call(m, BuiltinId::Exp, &[theta]);
    let finite = graph::call(m, BuiltinId::Isfinite, &[weight]);
    let safe = graph::call(m, BuiltinId::Ifelse, &[finite, theta, zero]);
    let weight = graph::call(m, BuiltinId::Exp, &[safe]);
    graph::call(m, BuiltinId::Ifelse, &[finite, weight, zero])
}

fn log_factorial(m: &mut Module, n: NodeId) -> NodeId {
    let one = real(m, 1.0);
    let next = graph::call(m, BuiltinId::Add, &[n, one]);
    graph::call(m, BuiltinId::Loggamma, &[next])
}

fn negative_binomial_choose(m: &mut Module, shape: NodeId, point: NodeId) -> NodeId {
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let empty = graph::call(m, BuiltinId::Iszero, &[point]);
    let single = equal(m, point, one);
    let small = graph::call(m, BuiltinId::Lor, &[empty, single]);
    let b = graph::call(m, BuiltinId::Max, &[shape, point]);
    let s = graph::call(m, BuiltinId::Min, &[shape, point]);
    let cutoff = real(m, 16.0);
    let large = graph::call(m, BuiltinId::Ge, &[b, cutoff]);
    let special = graph::call(m, BuiltinId::Lor, &[small, large]);
    let safe_shape = graph::call(m, BuiltinId::Ifelse, &[special, one, shape]);
    let safe_point = graph::call(m, BuiltinId::Ifelse, &[special, one, point]);
    let total = graph::call(m, BuiltinId::Add, &[safe_shape, safe_point]);
    let total = graph::call(m, BuiltinId::Loggamma, &[total]);
    let gamma = graph::call(m, BuiltinId::Loggamma, &[safe_shape]);
    let factorial = log_factorial(m, safe_point);
    let choose = graph::call(m, BuiltinId::Sub, &[total, gamma]);
    let choose = graph::call(m, BuiltinId::Sub, &[choose, factorial]);
    // logΓ(b+s)-logΓ(b)-logΓ(s)-log(k), with b>=s. This
    // avoids cancellation against either the shape or the count factorial.
    let safe_b = graph::call(m, BuiltinId::Max, &[b, cutoff]);
    let safe_s = graph::call(m, BuiltinId::Ifelse, &[small, one, s]);
    let increment = log_gamma_increment(m, safe_b, safe_s);
    let gamma_s = graph::call(m, BuiltinId::Loggamma, &[safe_s]);
    let large_choose = graph::call(m, BuiltinId::Sub, &[increment, gamma_s]);
    let safe_k = graph::call(m, BuiltinId::Ifelse, &[small, one, point]);
    let log_k = graph::call(m, BuiltinId::Log, &[safe_k]);
    let large_choose = graph::call(m, BuiltinId::Sub, &[large_choose, log_k]);
    let choose = graph::call(m, BuiltinId::Ifelse, &[large, large_choose, choose]);
    let log_shape = graph::call(m, BuiltinId::Log, &[shape]);
    let choose = graph::call(m, BuiltinId::Ifelse, &[single, log_shape, choose]);
    graph::call(m, BuiltinId::Ifelse, &[empty, zero, choose])
}

// DLMF5.11.1, differenced before evaluation. Five correction terms leave
// an absolute remainder below1.1e-16 per logΓ for a>=16.
fn log_gamma_increment(m: &mut Module, a: NodeId, k: NodeId) -> NodeId {
    let log_a = graph::call(m, BuiltinId::Log, &[a]);
    let leading = graph::call(m, BuiltinId::Mul, &[k, log_a]);
    let ratio = graph::call(m, BuiltinId::Divide, &[k, a]);
    let log_ratio = graph::call(m, BuiltinId::Log1p, &[ratio]);
    let total = graph::call(m, BuiltinId::Add, &[a, k]);
    let half = real(m, 0.5);
    let factor = graph::call(m, BuiltinId::Sub, &[total, half]);
    let term = graph::call(m, BuiltinId::Mul, &[factor, log_ratio]);
    let term = graph::call(m, BuiltinId::Sub, &[term, k]);
    // XLA may flush k/a to zero. Its correction tends to zero, not -k.
    let vanished = graph::call(m, BuiltinId::Iszero, &[ratio]);
    let zero = real(m, 0.0);
    let term = graph::call(m, BuiltinId::Ifelse, &[vanished, zero, term]);
    let result = graph::call(m, BuiltinId::Add, &[leading, term]);
    let before = stirling_correction(m, a);
    let after = stirling_correction(m, total);
    let correction = graph::call(m, BuiltinId::Sub, &[after, before]);
    graph::call(m, BuiltinId::Add, &[result, correction])
}

fn stirling_correction(m: &mut Module, x: NodeId) -> NodeId {
    let one = real(m, 1.0);
    let inverse = graph::call(m, BuiltinId::Divide, &[one, x]);
    let square = graph::call(m, BuiltinId::Mul, &[inverse, inverse]);
    let mut polynomial = real(m, 1.0 / 1188.0);
    for coefficient in [-1.0 / 1680.0, 1.0 / 1260.0, -1.0 / 360.0, 1.0 / 12.0] {
        polynomial = graph::call(m, BuiltinId::Mul, &[polynomial, square]);
        let coefficient = real(m, coefficient);
        polynomial = graph::call(m, BuiltinId::Add, &[polynomial, coefficient]);
    }
    graph::call(m, BuiltinId::Mul, &[inverse, polynomial])
}

fn negative_binomial_success(
    m: &mut Module,
    shape: NodeId,
    ratio: NodeId,
    log_beta: NodeId,
) -> NodeId {
    let cutoff = real(m, std::f64::consts::LN_2);
    let small = graph::call(m, BuiltinId::Lt, &[ratio, cutoff]);
    let safe_ratio = graph::call(m, BuiltinId::Ifelse, &[small, cutoff, ratio]);
    let negative = graph::call(m, BuiltinId::Neg, &[safe_ratio]);
    let log_success = log1mexp(m, negative);
    let difference = graph::call(m, BuiltinId::Sub, &[log_beta, ratio]);
    let log_success = graph::call(m, BuiltinId::Ifelse, &[small, difference, log_success]);
    let ordinary = graph::call(m, BuiltinId::Mul, &[shape, log_success]);
    // At R>40, -log(1-exp(-R))/exp(-R) differs from1 by <3e-18.
    // Scale in log space before exp so a representable aggregate survives.
    let limit = real(m, 40.0);
    let large = graph::call(m, BuiltinId::Gt, &[ratio, limit]);
    let log_shape = graph::call(m, BuiltinId::Log, &[shape]);
    let exponent = graph::call(m, BuiltinId::Sub, &[log_shape, ratio]);
    let scaled = graph::call(m, BuiltinId::Exp, &[exponent]);
    let scaled = graph::call(m, BuiltinId::Neg, &[scaled]);
    graph::call(m, BuiltinId::Ifelse, &[large, scaled, ordinary])
}

pub(super) fn log1mexp(m: &mut Module, x: NodeId) -> NodeId {
    let cutoff = real(m, -std::f64::consts::LN_2);
    let near_zero = graph::call(m, BuiltinId::Gt, &[x, cutoff]);
    // Using the cutoff as the inactive input turns the select into min or
    // max, which can drop the chosen input's derivative at the exact tie.
    let inactive = real(m, -1.0);
    let near_x = graph::call(m, BuiltinId::Ifelse, &[near_zero, x, inactive]);
    let expm1 = graph::call(m, BuiltinId::Expm1, &[near_x]);
    let negative = graph::call(m, BuiltinId::Neg, &[expm1]);
    let near = graph::call(m, BuiltinId::Log, &[negative]);
    let far_x = graph::call(m, BuiltinId::Ifelse, &[near_zero, inactive, x]);
    let exp = graph::call(m, BuiltinId::Exp, &[far_x]);
    let negative = graph::call(m, BuiltinId::Neg, &[exp]);
    let far = graph::call(m, BuiltinId::Log1p, &[negative]);
    graph::call(m, BuiltinId::Ifelse, &[near_zero, near, far])
}

fn equal(m: &mut Module, left: NodeId, right: NodeId) -> NodeId {
    let difference = graph::call(m, BuiltinId::Sub, &[left, right]);
    graph::call(m, BuiltinId::Iszero, &[difference])
}

fn softplus(m: &mut Module, x: NodeId) -> NodeId {
    let zero = real(m, 0.0);
    let positive = graph::call(m, BuiltinId::Max, &[x, zero]);
    let abs = graph::call(m, BuiltinId::Abs, &[x]);
    let negative = graph::call(m, BuiltinId::Neg, &[abs]);
    let exp = graph::call(m, BuiltinId::Exp, &[negative]);
    let log = graph::call(m, BuiltinId::Log1p, &[exp]);
    graph::call(m, BuiltinId::Add, &[positive, log])
}

fn count_log(m: &mut Module, count: NodeId, log: NodeId) -> NodeId {
    let zero = real(m, 0.0);
    let empty = graph::call(m, BuiltinId::Iszero, &[count]);
    let log = graph::call(m, BuiltinId::Ifelse, &[empty, zero, log]);
    graph::call(m, BuiltinId::Mul, &[count, log])
}

/// An undefined normalizer gives an undefined score/value, not a different law.
pub(crate) fn guard(m: &mut Module, value: NodeId, valid: NodeId) -> NodeId {
    let nan = real(m, f64::NAN);
    graph::call(m, BuiltinId::Ifelse, &[valid, value, nan])
}

/// An exact mass reduction can remove the operation that checked the
/// parameters. Keep its domain check visible at the query boundary.
pub(crate) fn checked_mass(m: &mut Module, value: NodeId, valid: NodeId) -> NodeId {
    let guarded = guard(m, value, valid);
    m.mark_measure_guard(guarded);
    guarded
}

pub(crate) fn guard_sample(m: &mut Module, value: NodeId, valid: NodeId, integer: bool) -> NodeId {
    if integer {
        // These count laws have nonnegative support. Return an out-of-support
        // sentinel for an undefined law, regardless of the target real dtype.
        let invalid = m.alloc(Node::Lit(Scalar::Int(-1)));
        graph::call(m, BuiltinId::Ifelse, &[valid, value, invalid])
    } else {
        guard(m, value, valid)
    }
}

fn real(m: &mut Module, value: f64) -> NodeId {
    m.alloc(Node::Lit(Scalar::Real(value)))
}

fn require_finite(m: &mut Module, valid: &mut NodeId, value: NodeId) {
    let finite = graph::call(m, BuiltinId::Isfinite, &[value]);
    *valid = graph::call(m, BuiltinId::Land, &[*valid, finite]);
}

fn require_positive(m: &mut Module, valid: &mut NodeId, value: NodeId) {
    require_finite(m, valid, value);
    let zero = real(m, 0.0);
    let positive = graph::call(m, BuiltinId::Gt, &[value, zero]);
    *valid = graph::call(m, BuiltinId::Land, &[*valid, positive]);
}

fn require_probability(m: &mut Module, valid: &mut NodeId, value: NodeId) {
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let lower = graph::call(m, BuiltinId::Ge, &[value, zero]);
    let upper = graph::call(m, BuiltinId::Le, &[value, one]);
    let inside = graph::call(m, BuiltinId::Land, &[lower, upper]);
    *valid = graph::call(m, BuiltinId::Land, &[*valid, inside]);
}

/// Only discard a reference whose density is one on the whole base support.
/// The exponential-tilt families on the integers.
fn is_integer_family(family: BuiltinId) -> bool {
    matches!(
        family,
        BuiltinId::Dist(DistId::Bernoulli)
            | BuiltinId::Dist(DistId::Binomial)
            | BuiltinId::Dist(DistId::Poisson)
            | BuiltinId::Dist(DistId::Geometric)
            | BuiltinId::Dist(DistId::NegativeBinomial)
            | BuiltinId::Dist(DistId::NegativeBinomial2)
    )
}

fn unit_reference(
    m: &Module,
    reference: NodeId,
    base: NodeId,
    family: BuiltinId,
    vector: bool,
) -> bool {
    let reference = resolve_ref_chain(m, reference).0;
    let discrete = is_integer_family(family);
    let reference_measure = if discrete {
        BuiltinId::Counting
    } else {
        BuiltinId::Lebesgue
    };
    let Some(call) = graph::expect_call(m, reference, reference_measure) else {
        return false;
    };
    let Some(support) = named_or_positional(m, call, "support") else {
        return false;
    };
    let support = resolve_ref_chain(m, support).0;
    if vector {
        let Some(power) = graph::expect_call(m, support, BuiltinId::Cartpow) else {
            return false;
        };
        let [set, n] = *power.args else { return false };
        let set = resolve_ref_chain(m, set).0;
        let expected = if discrete {
            BuiltinId::Nonnegintegers
        } else {
            BuiltinId::Reals
        };
        return m.const_ref(set) == Some(ConstRef::Builtin(expected))
            && static_real(m, n).map(|n| n as usize) == iid_static_size(m, base);
    }
    let Some(ConstRef::Builtin(set)) = m.const_ref(support) else {
        return false;
    };
    match set {
        BuiltinId::Reals => !discrete,
        BuiltinId::Nonnegreals => matches!(
            family,
            BuiltinId::Dist(DistId::Gamma)
                | BuiltinId::Dist(DistId::Exponential)
                | BuiltinId::Dist(DistId::ChiSquared)
        ),
        BuiltinId::Integers | BuiltinId::Nonnegintegers => discrete,
        BuiltinId::Booleans => family == BuiltinId::Dist(DistId::Bernoulli),
        _ => false,
    }
}

struct Affine {
    slope: Option<NodeId>,
    offset: NodeId,
}

/// Follow aliases but stop at the reification boundary. A nonlinear or opaque
/// dependency declines the rewrite rather than freezing it as a coefficient.
fn depends(m: &Module, node: NodeId, input: Ref, path: &mut Vec<NodeId>) -> bool {
    if matches!(m.node(node), Node::Ref(r) if *r == input) {
        return true;
    }
    if path.contains(&node) {
        return true;
    }
    path.push(node);
    let resolved = resolve_ref(m, node).0;
    let found = if resolved != node {
        depends(m, resolved, input, path)
    } else {
        m.node(node)
            .children()
            .into_iter()
            .any(|child| depends(m, child, input, path))
    };
    path.pop();
    found
}

fn affine(m: &mut Module, node: NodeId, input: Ref, vector: bool) -> Option<Affine> {
    if !depends(m, node, input, &mut Vec::new()) {
        return Some(Affine {
            slope: None,
            offset: node,
        });
    }
    if matches!(m.node(node), Node::Ref(r) if *r == input) {
        return (!vector).then(|| Affine {
            slope: Some(real(m, 1.0)),
            offset: real(m, 0.0),
        });
    }
    let resolved = resolve_ref(m, node).0;
    if resolved != node {
        return affine(m, resolved, input, vector);
    }
    let Node::Call(call) = m.node(node) else {
        return None;
    };
    let CallHead::Builtin(head) = call.head else {
        return None;
    };
    let args = call.args.to_vec();
    if vector && let Some(slope) = vector_coefficient(m, node, input) {
        return Some(Affine {
            slope: Some(slope),
            offset: real(m, 0.0),
        });
    }
    match (head, args.as_slice()) {
        (BuiltinId::Neg, [x]) => {
            let a = affine(m, *x, input, vector)?;
            Some(Affine {
                slope: a
                    .slope
                    .map(|s| coefficient_op(m, BuiltinId::Neg, &[s], vector)),
                offset: graph::call(m, BuiltinId::Neg, &[a.offset]),
            })
        }
        (op @ (BuiltinId::Add | BuiltinId::Sub), [x, y]) => {
            let a = affine(m, *x, input, vector)?;
            let b = affine(m, *y, input, vector)?;
            let slope = match (a.slope, b.slope) {
                (Some(a), Some(b)) => Some(coefficient_op(m, op, &[a, b], vector)),
                (Some(a), None) => Some(a),
                (None, Some(b)) if op == BuiltinId::Sub => {
                    Some(coefficient_op(m, BuiltinId::Neg, &[b], vector))
                }
                (None, b) => b,
            };
            Some(Affine {
                slope,
                offset: graph::call(m, op, &[a.offset, b.offset]),
            })
        }
        (op @ (BuiltinId::Mul | BuiltinId::Divide), [x, y]) => {
            let a = affine(m, *x, input, vector)?;
            let b = affine(m, *y, input, vector)?;
            let slope = match (a.slope, b.slope) {
                (Some(a), None) => Some(coefficient_op(m, op, &[a, b.offset], vector)),
                (None, Some(b)) if op == BuiltinId::Mul => {
                    Some(coefficient_op(m, op, &[b, a.offset], vector))
                }
                _ => return None,
            };
            Some(Affine {
                slope,
                offset: graph::call(m, op, &[a.offset, b.offset]),
            })
        }
        _ => None,
    }
}

fn coefficient_op(m: &mut Module, op: BuiltinId, args: &[NodeId], vector: bool) -> NodeId {
    if vector {
        tilt::elementwise(m, op, args)
    } else {
        graph::call(m, op, args)
    }
}

fn vector_coefficient(m: &Module, node: NodeId, input: Ref) -> Option<NodeId> {
    let is_input = |mut node| {
        for _ in 0..=m.binding_count() {
            if matches!(m.node(node), Node::Ref(r) if *r == input) {
                return true;
            }
            let (next, binding) = resolve_ref_one(m, node);
            if binding.is_none() {
                return false;
            }
            node = next;
        }
        false
    };
    if let Some(product) = graph::expect_call(m, node, BuiltinId::Mul)
        && let [left, right] = *product.args
        && let Some(transpose) =
            graph::expect_call(m, resolve_ref_chain(m, left).0, BuiltinId::Transpose)
        && let [value] = *transpose.args
    {
        if is_input(right) && !depends(m, value, input, &mut Vec::new()) {
            return Some(value);
        }
        if is_input(value) && !depends(m, right, input, &mut Vec::new()) {
            return Some(right);
        }
    }
    let sum = graph::expect_call(m, node, BuiltinId::Sum)?;
    let [product] = *sum.args else { return None };
    let product = graph::expect_call(m, resolve_ref_chain(m, product).0, BuiltinId::Broadcast)?;
    let [op, left, right] = *product.args else {
        return None;
    };
    if m.const_ref(op) != Some(ConstRef::Builtin(BuiltinId::Mul)) {
        return None;
    }
    if is_input(left) && !depends(m, right, input, &mut Vec::new()) {
        return Some(right);
    }
    if is_input(right) && !depends(m, left, input, &mut Vec::new()) {
        return Some(left);
    }
    None
}
