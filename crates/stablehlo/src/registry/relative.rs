//! Explicit differences of log densities. Absolute uses of either operand
//! continue to lower through the ordinary distribution registry.

use super::*;

struct Site {
    ctor: String,
    params: Params,
    sum: bool,
}

fn site(e: &Emitter, id: NodeId) -> Option<Site> {
    let Node::Call(call) = e.unbound_node(id)? else {
        return None;
    };
    let (ctor, kernel_input, fields, v) = match (call.head, &*call.args) {
        (CallHead::Builtin(BuiltinId::BuiltinLogdensityof), &[kernel, input, v]) => {
            let Node::Const(name) = e.node(kernel) else {
                return None;
            };
            (e.resolve(*name).to_string(), input, None, v)
        }
        (CallHead::Builtin(BuiltinId::Sum), &[cells]) => {
            let Node::Call(map) = e.unbound_node(cells)? else {
                return None;
            };
            if map.head != CallHead::Builtin(BuiltinId::Broadcast) {
                return None;
            }
            let (ctor, fields, v) = e.per_cell_density(&map.args)?;
            (ctor, cells, Some(fields), v)
        }
        _ => return None,
    };
    Some(Site {
        ctor,
        sum: fields.is_some(),
        params: Params {
            kernel_input,
            variate: Some(v),
            sample_shape: None,
            fields,
        },
    })
}

pub(crate) fn relative_score(
    e: &mut Emitter,
    a: NodeId,
    b: NodeId,
) -> Result<Option<Value>, EmitError> {
    let (Some(left), Some(right)) = (site(e, a), site(e, b)) else {
        return common_factors(e, a, b);
    };
    if left.sum != right.sum {
        return Ok(None);
    }
    let binomial = |s: &str| match s {
        "Binomial" => Some("p"),
        "%density_binomial_logit" => Some("eta"),
        _ => None,
    };
    let x = left.ctor.as_str();
    let y = right.ctor.as_str();
    let difference = if let (Some(p), Some(q)) = (binomial(x), binomial(y)) {
        relative_binomial(e, (&left.params, p), (&right.params, q))?
    } else {
        let discrete = |s: &str| matches!(s, "Poisson" | "%density_poisson_log");
        let continued =
            |s: &str| matches!(s, "ContinuedPoisson" | "%density_continued_poisson_log");
        let is_poisson = (discrete(x) && discrete(y)) || (continued(x) && continued(y));
        if !(is_poisson || (x == y && matches!(x, "Normal" | "LogNormal"))) {
            return Ok(None);
        }
        let v = e.lower_node(left.params.variate_id()?)?;
        if v != e.lower_node(right.params.variate_id()?)?
            || (left.sum && e.fixed_scalar_at(&v, 0).is_some())
        {
            return Ok(None);
        }
        check_parameters(e, x, &left.params)?;
        check_parameters(e, y, &right.params)?;
        if is_poisson {
            let lhs = poisson(e, &left, &v, discrete(x))?;
            let rhs = poisson(e, &right, &v, discrete(y))?;
            if !matching(e, &lhs, &rhs) {
                return Ok(None);
            }
            let direct = e.sub(&lhs, &rhs);
            Some(close_poisson(e, &left, &right, &v, &direct)?)
        } else {
            normal(e, &left, &right, &v)?
        }
    };
    // A common term must occur equally often on both sides. Subtract
    // before reduction so a small difference survives two large totals.
    Ok(difference.map(|d| if left.sum { e.reduce_sum(&d) } else { d }))
}

fn matching(e: &Emitter, a: &Value, b: &Value) -> bool {
    a.ty == b.ty && e.axes_of(a) == e.axes_of(b)
}

fn poisson(e: &mut Emitter, site: &Site, v: &Value, discrete: bool) -> Result<Value, EmitError> {
    let point = if discrete && let Some(whole) = whole_count(e, v) {
        let outside = e.scalar(-1.0);
        e.select(&whole, v, &outside)
    } else {
        v.clone()
    };
    let score = if site.ctor.starts_with("%density_") {
        let eta = site.params.get(e, "eta")?;
        let zero = e.scalar(0.0);
        let supported = e.compare("GE", &point, &zero);
        poisson_log_score(e, &eta, &point, &supported, true)?
    } else {
        poisson_score(e, &site.params, &point, true)?
    };
    Ok(infinite_variate_scores_zero(
        e,
        lookup(&site.ctor).unwrap(),
        v,
        score,
    ))
}

// For nearby rates, compute k log(a/b) - (a-b) as
// (k-b) log(a/b) + b [log(a/b) - (a-b)/b]. Retain the quadratic
// term at the mode. Use the existing scores on either boundary.
fn close_poisson(
    e: &mut Emitter,
    left: &Site,
    right: &Site,
    k: &Value,
    direct: &Value,
) -> Result<Value, EmitError> {
    if left.ctor != right.ctor {
        return Ok(direct.clone());
    }
    let zero = e.scalar(0.0);
    let half = e.scalar(0.5);
    let (near, b, ratio, correction) = if left.ctor.starts_with("%density_") {
        let x = left.params.get(e, "eta")?;
        let y = right.params.get(e, "eta")?;
        let x = e.convert(&x, ElemKind::Real);
        let y = e.convert(&y, ElemKind::Real);
        let delta = e.sub(&x, &y);
        let gap = e.abs(&delta);
        let near = e.compare("LT", &gap, &half);
        // Keep even the inactive branch's exponential finite in reverse mode.
        let limit = e.scalar(match e.dtype() {
            Dtype::F32 => f64::from(f32::MAX).ln() - 1.0,
            Dtype::F64 => f64::MAX.ln() - 1.0,
        });
        let safe = e.compare("LT", &y, &limit);
        let near = e.and(&near, &safe);
        let delta = e.select(&near, &delta, &zero);
        let y = e.select(&near, &y, &zero);
        let b = e.exp(&y);
        let remainder = hep::expm1_minus_x(e, &delta);
        (near, b, delta, e.neg(&remainder))
    } else {
        for p in [&left.params, &right.params] {
            if link_argument(e, p.field_id(e, "rate")?, BuiltinId::Exp).is_some() {
                return Ok(direct.clone());
            }
        }
        let a = left.params.get(e, "rate")?;
        let b = right.params.get(e, "rate")?;
        let delta = e.sub(&a, &b);
        let gap = e.abs(&delta);
        let limit = e.mul(&half, &b);
        let near = e.compare("LT", &gap, &limit);
        let delta = e.select(&near, &delta, &zero);
        let one = e.scalar(1.0);
        let b = e.select(&near, &b, &one);
        let delta = e.div(&delta, &b);
        (near, b, e.log1p(&delta), e.special_log1pmx(&delta))
    };
    let abs = e.abs(direct);
    let inf = e.scalar(f64::INFINITY);
    let finite = e.compare("LT", &abs, &inf);
    let near = e.and(&near, &finite);
    let k = e.select(&near, k, &zero);
    let extra = e.sub(&k, &b);
    let linear = e.mul(&extra, &ratio);
    let quadratic = e.mul(&b, &correction);
    let stable = e.add(&linear, &quadratic);
    Ok(e.select(&near, &stable, direct))
}

// The common Jacobian and scale term are finite only on the support
// and at finite positive scale. Outside it both log scores are -inf.
fn normal(e: &mut Emitter, a: &Site, b: &Site, v: &Value) -> Result<Option<Value>, EmitError> {
    let sigma = a.params.get(e, "sigma")?;
    if sigma != b.params.get(e, "sigma")? {
        return Ok(None);
    }
    let zero = e.scalar(0.0);
    let inf = e.scalar(f64::INFINITY);
    let finite = e.compare("LT", &sigma, &inf);
    let positive = e.compare("GT", &sigma, &zero);
    let mut valid = e.and(&finite, &positive);
    if v.elem == ElemKind::Real {
        let magnitude = e.abs(v);
        let finite = e.compare("LT", &magnitude, &inf);
        valid = e.and(&valid, &finite);
    }
    let point = if a.ctor == "LogNormal" {
        let support = e.compare("GT", v, &zero);
        valid = e.and(&valid, &support);
        let one = e.scalar(1.0);
        let safe = e.select(&support, v, &one);
        e.log(&safe)
    } else {
        v.clone()
    };
    let mut square = |site: &Site| -> Result<_, EmitError> {
        let mu = site.params.get(e, "mu")?;
        let d = e.sub(&point, &mu);
        let z = e.div(&d, &sigma);
        Ok(e.mul(&z, &z))
    };
    let lhs = square(a)?;
    let rhs = square(b)?;
    if !matching(e, &lhs, &rhs) {
        return Ok(None);
    }
    let d = e.sub(&lhs, &rhs);
    let half = e.scalar(-0.5);
    let score = e.mul(&d, &half);
    let nan = e.scalar(f64::NAN);
    Ok(Some(e.select(&valid, &score, &nan)))
}

// §06 lowers joint densities, log weights and Bayes updates to sums.
// Stop at a shared sum instead of expanding a DAG into a tree.
fn terms(e: &Emitter, root: NodeId) -> Vec<NodeId> {
    let mut pending = vec![root];
    let mut seen = std::collections::HashSet::new();
    let mut terms = Vec::new();
    while let Some(id) = pending.pop() {
        if let Some(Node::Call(call)) = e.unbound_node(id)
            && call.head == CallHead::Builtin(BuiltinId::Add)
            && let [a, b] = *call.args
            && seen.insert(e.resolve_ref_one(id))
        {
            pending.extend([b, a]);
        } else {
            terms.push(id);
        }
    }
    terms
}

fn common_factors(e: &mut Emitter, a: NodeId, b: NodeId) -> Result<Option<Value>, EmitError> {
    let sum = |id| matches!(e.unbound_node(id), Some(Node::Call(c)) if c.head == CallHead::Builtin(BuiltinId::Add));
    if !sum(a) && !sum(b) {
        return Ok(None);
    }
    let left = terms(e, a);
    let right = terms(e, b);
    // A fixed density may already have folded to a shared scalar literal.
    if !(left.iter().chain(&right).any(|&id| site(e, id).is_some())
        || left
            .iter()
            .any(|id| matches!(e.node(*id), Node::Lit(Scalar::Real(_))) && right.contains(id)))
    {
        return Ok(None);
    }
    // Compare actual operands after binding inputs and lowering parameter
    // checks. Equal source expressions can denote distinct caller inputs.
    let mut lower = |terms: Vec<NodeId>| {
        terms
            .into_iter()
            .map(|id| e.lower_node(id))
            .collect::<Result<Vec<_>, _>>()
    };
    let mut left = lower(left)?;
    let mut right = lower(right)?;
    if left
        .iter()
        .chain(&right)
        .any(|v| v.elem != ElemKind::Real || e.cell_ty(v) != MlirTy::Scalar)
    {
        return Ok(None);
    }
    let mut shared = Vec::new();
    left.retain(|v| {
        if let Some(i) = right.iter().position(|w| v == w) {
            shared.push(right.remove(i));
            false
        } else {
            true
        }
    });
    if shared.is_empty() {
        return Ok(None);
    }
    let mut sum = |terms: Vec<Value>| terms.into_iter().reduce(|x, y| e.add(&x, &y));
    let mut difference = match (sum(left), sum(right)) {
        (Some(x), Some(y)) => e.sub(&x, &y),
        (Some(x), None) => x,
        (None, Some(y)) => e.neg(&y),
        (None, None) => e.scalar(0.0),
    };
    // A shared nonfinite log density makes the original difference NaN,
    // including two scores outside support. Preserve the residual's adjoint.
    for term in shared {
        if e.stored_constant_finite(&term) != Some(true) {
            let abs = e.abs(&term);
            let inf = e.scalar(f64::INFINITY);
            let finite = e.compare("LT", &abs, &inf);
            let zero = e.scalar(0.0);
            let nan = e.scalar(f64::NAN);
            let guard = e.select(&finite, &zero, &nan);
            difference = e.add(&difference, &guard);
        }
    }
    Ok(Some(difference))
}
