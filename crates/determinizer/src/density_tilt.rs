//! Closed normalizers on ordered and zero-sum sets. Other bases retain the
//! ordinary normalize/logweighted path.

use super::*;
use crate::density::builtin_op;
use flatppl_core::BuiltinId;
use flatppl_core::graph;

#[derive(Clone, Copy)]
pub(crate) enum NormalSet {
    Ordered,
    ZeroSum,
}

#[derive(Clone, Copy)]
enum Check {
    Finite(NodeId),
    Positive(NodeId),
    Increasing(NodeId, NodeId),
    Scale(NodeId),
}

pub(crate) struct NormalOnSet {
    pub kind: NormalSet,
    pub n: usize,
    pub mu: NodeId,
    pub sigma: NodeId,
    support: NodeId,
}

pub(crate) enum SetLaw {
    IidNormal(NormalOnSet),
    OrderedIid {
        source: NodeId,
        kernel: NodeId,
        tie_scales: Vec<NodeId>,
        valid: Option<NodeId>,
        n: usize,
        support: NodeId,
    },
    ZeroSumNormals(NormalOnSet),
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Use {
    Tilt,
    Sample,
    Restriction,
    Mass,
}

/// Unit mass is required of the whole law. A mixture's summands and a
/// restriction before normalization need only be absolutely continuous.
fn atomless(
    m: &mut Module,
    node: NodeId,
    purpose: Use,
    guards: &mut Vec<Check>,
    tie_scales: Option<&mut Vec<NodeId>>,
) -> bool {
    let node = resolve_ref_chain(m, node).0;
    matches!(known_type(m, node), Some(Type::Measure { domain, mass: Mass::Normalized })
        if matches!(*domain, Type::Scalar(ScalarType::Real)))
        && continuous(m, node, purpose, guards, tie_scales)
}

// A parameter check may use a numerical bound without substituting a rounded
// transcendental value in the score or in an equality proof.
fn parameter(m: &mut Module, id: NodeId) -> Option<f64> {
    use BuiltinId as B;
    if let Some(x) = folded_real(m, id) {
        return Some(x);
    }
    if promoted_input(m, id) {
        return None;
    }
    if let Some(Scalar::Bool(value)) = crate::canon::folded_scalar(m, id) {
        return Some(u8::from(value) as f64);
    }
    let id = crate::canon::inline_expression(m, id);
    let id = resolve_ref_chain(m, id).0;
    if let Some(x) = folded_real(m, id) {
        return Some(x);
    }
    let Node::Call(call) = m.node(id) else {
        return None;
    };
    let [x] = *call.args else { return None };
    let op = call.head.builtin()?;
    if matches!(op, B::Sum | B::Mean) {
        let v = graph::expect_call(m, resolve_ref_chain(m, x).0, B::Vector)?
            .args
            .clone();
        // A non-finite entry invalidates either reduction. Finite reductions
        // are checked by the exact folder or at the point of use.
        return v
            .iter()
            .filter_map(|&n| folded_real(m, n))
            .find(|x| !x.is_finite());
    }
    let apply: fn(f64) -> f64 = match op {
        B::Neg => |v| -v,
        B::Abs => f64::abs,
        B::Exp => f64::exp,
        B::Log => f64::ln,
        B::Cos => f64::cos,
        B::Sin => f64::sin,
        B::Tan => f64::tan,
        B::Sqrt => f64::sqrt,
        _ => return None,
    };
    Some(apply(parameter(m, x)?))
}

fn valid_parameters(m: &mut Module, checks: Vec<Check>) -> Option<NodeId> {
    use BuiltinId as B;
    let mut valid = None;
    for check in checks {
        let term = match check {
            Check::Finite(x) if matches!(m.type_of(x), Some(Type::Scalar(ScalarType::Boolean))) => {
                continue;
            }
            Check::Positive(x) | Check::Scale(x)
                if matches!(m.type_of(x), Some(Type::Scalar(ScalarType::Boolean))) =>
            {
                x
            }
            Check::Finite(x) => graph::call(m, B::Isfinite, &[x]),
            Check::Increasing(lo, hi) => graph::call(m, B::Gt, &[hi, lo]),
            Check::Scale(x) | Check::Positive(x) => {
                let finite = graph::call(m, B::Isfinite, &[x]);
                let domain = if matches!(check, Check::Scale(_)) {
                    let zero = graph::call(m, B::Iszero, &[x]);
                    graph::call(m, B::Lnot, &[zero])
                } else {
                    let zero = m.alloc(Node::Lit(Scalar::Real(0.)));
                    graph::call(m, B::Gt, &[x, zero])
                };
                graph::call(m, B::Land, &[finite, domain])
            }
        };
        valid = Some(match valid {
            None => term,
            Some(previous) => graph::call(m, B::Land, &[previous, term]),
        });
    }
    valid
}

/// A normalized type alone does not establish that its divisor exists.
/// Some(false) is a zero mass, admissible as a summand. None leaves the
/// normalization unproved, so a mass query must not erase the constructor.
pub(super) fn finite_mass_positive(m: &mut Module, node: NodeId) -> Option<bool> {
    let node = resolve_ref_chain(m, node).0;
    if matches!(
        known_type(m, node),
        Some(Type::Measure {
            mass: Mass::Normalized,
            ..
        })
    ) {
        return Some(true);
    }
    let Node::Call(call) = m.node(node) else {
        return None;
    };
    match (call.head.builtin()?, call.args.as_ref()) {
        (BuiltinId::Superpose, parts) => {
            let parts = parts.to_vec();
            let mut positive = false;
            for part in parts {
                positive |= finite_mass_positive(m, part)?;
            }
            Some(positive)
        }
        (op @ (BuiltinId::Weighted | BuiltinId::Logweighted), &[weight, base]) => {
            if op == BuiltinId::Weighted
                && let Some(sign) = crate::canon::fixed_sign(m, weight)
            {
                if sign.is_lt() {
                    return None;
                }
                return Some(finite_mass_positive(m, base)? && sign.is_gt());
            }
            let w = static_real(m, weight)?;
            let positive = if op == BuiltinId::Logweighted {
                if w == f64::INFINITY {
                    return None;
                }
                w.is_finite()
            } else {
                if w < 0.0 || !w.is_finite() {
                    return None;
                }
                w > 0.0
            };
            Some(finite_mass_positive(m, base)? && positive)
        }
        (BuiltinId::Truncate, &[base, cut]) => {
            let base = resolve_ref_chain(m, base).0;
            // Use the support of the interval integral. An arbitrary inferred
            // value set can be wider than the region of positive density.
            let bounds = if let Some([_, lo, hi]) = integral::stable_interval(m, node) {
                let lo = parameter(m, lo)?;
                let hi = parameter(m, hi)?;
                match measure_domain_and_support(m, base).1 {
                    ValueSet::Reals => (lo, hi),
                    ValueSet::NonNegReals | ValueSet::PosReals => (lo.max(0.0), hi),
                    _ => return None,
                }
            } else {
                let uniform = graph::expect_call(m, base, BuiltinId::Dist(DistId::Uniform))?;
                let set = named_or_positional(m, uniform, "support")?;
                let support = Region::written_box(m, set)?;
                let cut = Region::written_box(m, cut)?;
                let ([(a, b)], [(lo, hi)]) = (support.as_slice(), cut.as_slice()) else {
                    return None;
                };
                (lo.max(*a), hi.min(*b))
            };
            Some(bounds.0 < bounds.1)
        }
        _ => None,
    }
}

fn continuous(
    m: &mut Module,
    node: NodeId,
    purpose: Use,
    guards: &mut Vec<Check>,
    tie_scales: Option<&mut Vec<NodeId>>,
) -> bool {
    let node = resolve_ref_chain(m, node).0;
    if let Some(body) = crate::kernel::reduce_kernel_application(m, node) {
        return continuous(m, body, purpose, guards, tie_scales);
    }
    let Node::Call(call) = m.node(node) else {
        return false;
    };
    match (call.head.builtin(), call.args.as_ref()) {
        (Some(BuiltinId::Superpose), parts) => {
            let parts = parts.to_vec();
            return !parts.is_empty()
                && parts
                    .into_iter()
                    .all(|part| continuous(m, part, purpose, guards, None));
        }
        (Some(BuiltinId::Pushfwd), &[map, base]) => {
            if !continuous(m, base, purpose, guards, tie_scales) {
                return false;
            }
            let map = resolve_ref_chain(m, map).0;
            if let Some(bij) = graph::expect_call(m, map, BuiltinId::Bijection) {
                return bij.args.len() == 3;
            }
            let (domain, support) = measure_domain_and_support(m, resolve_ref_chain(m, base).0);
            return matches!(
                crate::invert::derive_bijection(
                    m,
                    map,
                    &domain,
                    &support,
                    crate::invert::Carrier::Full
                ),
                Ok(Some(_))
            );
        }
        (Some(BuiltinId::Locscale), &[base, shift, scale]) => {
            // Translation preserves atomlessness. An untyped shift in a
            // function gets its type at application, like a constructor mean.
            if !matches!(
                known_type(m, shift),
                None | Some(
                    Type::Any
                        | Type::Var(_)
                        | Type::Scalar(
                            ScalarType::Boolean | ScalarType::Integer | ScalarType::Real
                        )
                )
            ) {
                return false;
            }
            if let Some(x) = parameter(m, shift) {
                if !x.is_finite() {
                    return false;
                }
            } else {
                guards.push(Check::Finite(shift));
            }
            // The scale can depend on a caller or an earlier draw. Check its
            // actual value at use, including the result of a composed map.
            let mut tie_scales = tie_scales;
            if purpose != Use::Mass || !crate::canon::nonzero_tiny(m, scale) {
                match (parameter(m, scale), tie_scales.as_mut()) {
                    (Some(x), _) if !x.is_finite() => return false,
                    (Some(0.) | None, Some(scales)) => {
                        // Only a collapse of the whole law forces ties. Record
                        // the substituted scale while traversing the kernel.
                        scales.push(scale);
                        guards.push(Check::Finite(scale));
                    }
                    (Some(0.), _) => return false,
                    (None, _) => guards.push(Check::Scale(scale)),
                    _ => {}
                }
            }
            return continuous(m, base, purpose, guards, tie_scales);
        }
        (Some(BuiltinId::Normalize), [inner]) => {
            let inner = resolve_ref_chain(m, *inner).0;
            match finite_mass_positive(m, inner) {
                Some(false) => return false,
                None if matches!(purpose, Use::Restriction | Use::Mass) => {
                    // The ordered law has mass 1/n! only where its element
                    // normalizer is finite and positive. Check that at use
                    // when it depends on an input, keeping it in log space.
                    let Ok(Some((log_mass, _))) = composite_log_mass(m, inner) else {
                        return false;
                    };
                    if measure_reaches_draw(m, log_mass, &[]) {
                        return false;
                    }
                    guards.push(Check::Finite(log_mass));
                }
                _ => {}
            }
            return continuous(m, inner, purpose, guards, None);
        }
        (Some(BuiltinId::Weighted), [weight, ..])
            if static_real(m, *weight).is_some_and(|w| w < 0.0 || !w.is_finite()) =>
        {
            return false;
        }
        _ => {}
    }
    if let Some(base) = reference_base(call) {
        return continuous(m, base, purpose, guards, None);
    }
    // Substituting a kernel argument may have rebuilt the constructor.
    if m.type_of(node).is_none()
        && let Some(ty) = known_type(m, node)
    {
        m.set_type(node, ty);
    }
    if !is_atomless_scalar_leaf(m, node) {
        return false;
    }
    // A mass query can remove the constructor entirely. Do not silently
    // discard a known parameter-domain error along with it.
    let Some((id, args)) = split_kernel_constructor(m, node) else {
        return false;
    };
    if id == CatalogueId::Base(BuiltinId::Dist(DistId::Uniform)) {
        let Some(support) = find_kwarg(m, &args, "support") else {
            return false;
        };
        let support = resolve_ref_chain(m, support).0;
        if m.const_ref(support) == Some(ConstRef::Builtin(BuiltinId::Unitinterval)) {
            return true;
        }
        let Some(interval) = graph::expect_call(m, support, BuiltinId::Interval) else {
            return false;
        };
        let [lo, hi] = *interval.args else {
            return false;
        };
        if m.structural_eq(lo, hi) {
            return false;
        }
        // For mass alone a positive width need not fit in a machine scalar.
        if purpose == Use::Mass
            && let Some(order) = crate::canon::fixed_cmp(m, lo, hi)
        {
            return order.is_lt();
        }
        // Computed bounds are subject to Uniform's ordinary domain contract.
        return match (parameter(m, lo), parameter(m, hi)) {
            (Some(lo), Some(hi)) => lo.is_finite() && hi.is_finite() && lo < hi,
            (lower, upper) => {
                let bounds = |arg, value: Option<f64>| match value {
                    Some(x) => Some((x, x)),
                    None => match m
                        .valueset_of(resolve_ref_chain(m, arg).0)
                        .or_else(|| m.valueset_of(arg))
                    {
                        Some(ValueSet::Interval(a, b)) => Some((*a, *b)),
                        _ => None,
                    },
                };
                if let (Some((a, b)), Some((c, d))) = (bounds(lo, lower), bounds(hi, upper)) {
                    if a >= d {
                        return false;
                    }
                    if a.is_finite() && d.is_finite() && b < c {
                        return true;
                    }
                }
                if purpose != Use::Tilt {
                    guards.extend([
                        Check::Finite(lo),
                        Check::Finite(hi),
                        Check::Increasing(lo, hi),
                    ]);
                }
                lower.or(upper).is_none_or(f64::is_finite)
            }
        };
    }
    let Some(names) = flatppl_infer::distribution_param_names_of(id) else {
        return false;
    };
    let sets = flatppl_infer::distribution_param_sets_of(id).unwrap_or_default();
    names.len() == args.len()
        && names.iter().enumerate().all(|(i, name)| {
            find_kwarg(m, &args, name).is_some_and(|arg| {
                if purpose == Use::Mass
                    && matches!(sets.get(i), Some(flatppl_infer::ParamSet::PosReals))
                    && crate::canon::positive_tiny(m, arg)
                {
                    return true;
                }
                if let Some(x) = parameter(m, arg) {
                    return x.is_finite()
                        && sets.get(i).and_then(|set| set.contains(x)) != Some(false);
                }
                // A sampler binds earlier draws before it uses them. A mass
                // query must not reintroduce a draw integrated out by lawof.
                if purpose == Use::Sample
                    || (purpose != Use::Tilt && !measure_reaches_draw(m, arg, &[]))
                {
                    // A closed form for the mass erases the density evaluation
                    // that would otherwise check these scalar parameters.
                    guards.push(match sets.get(i) {
                        Some(flatppl_infer::ParamSet::PosReals) => Check::Positive(arg),
                        _ => Check::Finite(arg),
                    });
                }
                true
            })
        })
}

fn log_factorial(m: &mut Module, n: usize) -> NodeId {
    let arg = m.alloc(Node::Lit(Scalar::Real(n as f64 + 1.0)));
    graph::call(m, BuiltinId::Loggamma, &[arg])
}

/// The n! permutations partition the iid law up to its null tie set.
pub(crate) fn ordered_restriction(m: &mut Module, node: NodeId, purpose: Use) -> Option<SetLaw> {
    let node = resolve_ref_chain(m, node).0;
    let [base, set] = *graph::expect_call(m, node, BuiltinId::Truncate)?.args else {
        return None;
    };
    let set = resolve_ref_chain(m, set).0;
    let size = named_or_positional(m, graph::expect_call(m, set, BuiltinId::Ordered)?, "n")?;
    let base = resolve_ref_chain(m, base).0;
    let kernel = *graph::expect_call(m, base, BuiltinId::Iid)?.args.first()?;
    let n = iid_static_size(m, base)?;
    let mut checks = Vec::new();
    let mut tie_scales = Vec::new();
    if n == 0
        || flatppl_infer::fixed_int_value(m, size) != Some(n as i64)
        || !atomless(
            m,
            kernel,
            purpose,
            &mut checks,
            (purpose == Use::Mass).then_some(&mut tie_scales),
        )
    {
        return None;
    }
    Some(SetLaw::OrderedIid {
        source: base,
        kernel: resolve_ref_chain(m, kernel).0,
        tie_scales,
        n,
        support: set,
        valid: valid_parameters(m, checks),
    })
}

pub(super) fn ordered_log_factorial(m: &mut Module, node: NodeId, purpose: Use) -> Option<NodeId> {
    let SetLaw::OrderedIid {
        tie_scales,
        n,
        valid,
        ..
    } = ordered_restriction(m, node, purpose)?
    else {
        return None;
    };
    let mut correction = log_factorial(m, n);
    // A collapsed affine law is still a probability law. Two or more
    // independent copies coincide and have no mass in the strict order.
    for scale in tie_scales {
        if n <= 1 {
            break;
        }
        let collapsed = graph::call(m, BuiltinId::Iszero, &[scale]);
        let inf = m.intern("inf");
        let zero_mass = m.alloc(Node::Const(inf));
        correction = if parameter(m, scale) == Some(0.0) {
            zero_mass
        } else {
            graph::call(m, BuiltinId::Ifelse, &[collapsed, zero_mass, correction])
        };
    }
    Some(match valid {
        Some(valid) => exponential_tilt::checked_mass(m, correction, valid),
        None => correction,
    })
}

pub(crate) fn on_set(
    m: &mut Module,
    node: NodeId,
    purpose: Use,
) -> Result<Option<SetLaw>, RefuseError> {
    let mut guards = Vec::new();
    let Some(call) = graph::expect_call(m, node, BuiltinId::Tilt) else {
        return Ok(None);
    };
    let [source, base] = *call.args else {
        return Ok(None);
    };
    let (base, _) = resolve_ref_chain(m, base);
    let Some(lebesgue) = graph::expect_call(m, base, BuiltinId::Lebesgue) else {
        return Ok(None);
    };
    let Some(support) = named_or_positional(m, lebesgue, "support") else {
        return Ok(None);
    };
    let (set, _) = resolve_ref_chain(m, support);
    let kind = match builtin_op(m, set) {
        Some(BuiltinId::Ordered) => NormalSet::Ordered,
        Some(BuiltinId::Zerosum) => NormalSet::ZeroSum,
        _ => return Ok(None),
    };
    let n = iid_static_size(m, base).filter(|&n| n > 0).ok_or_else(|| {
        refuse(
            node,
            m,
            "tilt on ordered/zerosum requires a positive static size",
        )
    })?;
    let (mut source, _) = resolve_ref_chain(m, source);
    if let Some(law) = graph::expect_call(m, source, BuiltinId::Lawof) {
        let Some(&value) = law.args.first() else {
            return Ok(None);
        };
        source = resolve_ref_chain(m, value).0;
        if let Some(measure) = draw_argument(m, source) {
            source = resolve_ref_chain(m, measure).0;
        }
        if measure_reaches_draw(m, source, &[]) {
            return Ok(None);
        }
    }
    if iid_static_size(m, source) != Some(n) {
        return Err(refuse(
            node,
            m,
            "tilt source must have the same static vector size as its base",
        ));
    }
    let inner = graph::expect_call(m, source, BuiltinId::Iid)
        .and_then(|c| c.args.first())
        .copied();
    if let Some(inner) = inner
        && (matches!(kind, NormalSet::ZeroSum) || atomless(m, inner, purpose, &mut guards, None))
    {
        if guards.is_empty()
            && let Some((_, parameters)) = normal_ctor(m, inner)
            && let (Some(mu), Some(sigma)) = (
                find_kwarg(m, &parameters, "mu"),
                find_kwarg(m, &parameters, "sigma"),
            )
        {
            return Ok(Some(SetLaw::IidNormal(NormalOnSet {
                kind,
                n,
                mu,
                sigma,
                support,
            })));
        }
        let (inner, _) = resolve_ref_chain(m, inner);
        if matches!(kind, NormalSet::Ordered) {
            return Ok(Some(SetLaw::OrderedIid {
                source,
                kernel: inner,
                tie_scales: Vec::new(),
                valid: valid_parameters(m, guards),
                n,
                support,
            }));
        }
    }
    if matches!(kind, NormalSet::ZeroSum)
        && let Some((mu, sigma)) = broadcast_normal(m, source)
    {
        return Ok(Some(SetLaw::ZeroSumNormals(NormalOnSet {
            kind,
            n,
            mu,
            sigma,
            support,
        })));
    }
    let law = inner
        .map(|inner| resolve_ref_chain(m, inner).0)
        .unwrap_or(source);
    let op = builtin_op(m, law);
    let law = op.map_or("source measure", BuiltinId::name);
    let reason = match kind {
        NormalSet::Ordered if op == Some(BuiltinId::Locscale) => {
            "tilt on ordered requires iid of a continuous scalar law; locscale needs a finite shift and a finite nonzero scale on an atomless base".into()
        }
        NormalSet::Ordered => {
            format!(
                "tilt on ordered requires iid of a continuous scalar law; cannot prove this for {law}"
            )
        }
        NormalSet::ZeroSum => format!(
            "tilt on zerosum has no implemented closed-form sum law for {law}; independent Normals are supported"
        ),
    };
    Err(refuse(node, m, &reason))
}

fn broadcast_normal(m: &mut Module, source: NodeId) -> Option<(NodeId, NodeId)> {
    let call = graph::expect_call(m, source, BuiltinId::Broadcast)?.clone();
    let (&head, parameters) = call.args.split_first()?;
    let head = resolve_ref_chain(m, head).0;
    if !is_normal_const(m, head) {
        return None;
    }
    let names = [m.intern("mu"), m.intern("sigma")];
    let parameters = crate::kernel::bind_call_args(m, &names, parameters, &call.named, false)?;
    Some((parameters[0], parameters[1]))
}

pub(super) fn lower_density(
    m: &mut Module,
    node: NodeId,
    point: NodeId,
) -> Result<NodeId, RefuseError> {
    if let Some(law) = exponential_tilt::recognize(m, node) {
        return exponential_tilt::density(m, law, point);
    }
    if let Some(law) = on_set(m, node, Use::Tilt)? {
        return match law {
            SetLaw::IidNormal(normal) => Ok(normal_density(m, normal, point)),
            SetLaw::ZeroSumNormals(normal) => Ok(zerosum_density(m, normal, point)),
            SetLaw::OrderedIid {
                source,
                n,
                support,
                valid,
                ..
            } => {
                let density = lower_measure_density(m, source, point)?;
                let constant = log_factorial(m, n);
                let density = graph::call(m, BuiltinId::Add, &[density, constant]);
                let support = graph::call(m, BuiltinId::In, &[point, support]);
                let score = gate_density(m, support, density);
                Ok(match valid {
                    Some(valid) => exponential_tilt::guard(m, score, valid),
                    None => score,
                })
            }
        };
    }
    let call = graph::expect_call(m, node, BuiltinId::Tilt)
        .ok_or_else(|| refuse(node, m, "expected tilt"))?;
    let [source, base] = *call.args else {
        return Err(refuse(node, m, "tilt expects two positional measures"));
    };
    let (base_node, _) = resolve_ref_chain(m, base);
    let Some(Type::Measure { domain, .. }) = m.type_of(base_node).cloned() else {
        return Err(refuse(
            node,
            m,
            "tilt requires closed measures at the query point",
        ));
    };
    let (label, reference, value) = broadcast::placeholder(m, *domain.clone());
    let density = graph::call(m, BuiltinId::Logdensityof, &[source, value]);
    let head = CallHead::Builtin(flatppl_core::BuiltinId::Functionof);
    let weight = m.alloc(Node::Call(Call {
        head,
        args: vec![density].into(),
        named: vec![].into(),
        inputs: Some(Inputs::Spec(vec![(label, reference)].into())),
    }));
    let weighted = graph::call(m, BuiltinId::Logweighted, &[weight, base]);
    m.set_type(
        weighted,
        Type::Measure {
            domain,
            mass: Mass::Unknown,
        },
    );
    let normalized = graph::call(m, BuiltinId::Normalize, &[weighted]);
    lower_normalize(m, normalized, point, &[])
}

fn normal_density(m: &mut Module, normal: NormalOnSet, point: NodeId) -> NodeId {
    let half = m.alloc(Node::Lit(Scalar::Real(0.5)));
    let log_tau = m.alloc(Node::Lit(Scalar::Real(std::f64::consts::TAU.ln() / 2.0)));
    let log_sigma = graph::call(m, BuiltinId::Log, &[normal.sigma]);
    let scale_constant = graph::call(m, BuiltinId::Add, &[log_sigma, log_tau]);
    let centered = match normal.kind {
        NormalSet::Ordered => elementwise(m, BuiltinId::Sub, &[point, normal.mu]),
        NormalSet::ZeroSum => point,
    };
    let standard = elementwise(m, BuiltinId::Divide, &[centered, normal.sigma]);
    let square = elementwise(m, BuiltinId::Mul, &[standard, standard]);
    let sum = graph::call(m, BuiltinId::Sum, &[square]);
    let penalty = graph::call(m, BuiltinId::Mul, &[half, sum]);
    let (dimension, constant) = match normal.kind {
        NormalSet::Ordered => (normal.n, log_factorial(m, normal.n)),
        NormalSet::ZeroSum => {
            let constant = m.alloc(Node::Lit(Scalar::Real((normal.n as f64).ln() / 2.0)));
            (normal.n - 1, constant)
        }
    };
    let dimension = m.alloc(Node::Lit(Scalar::Real(dimension as f64)));
    let scaled = graph::call(m, BuiltinId::Mul, &[dimension, scale_constant]);
    let density = graph::call(m, BuiltinId::Sub, &[constant, scaled]);
    let density = graph::call(m, BuiltinId::Sub, &[density, penalty]);
    let support = graph::call(m, BuiltinId::In, &[point, normal.support]);
    gate_density(m, support, density)
}

/// Complete the square about the conditional mean. This avoids cancellation
/// between the source log density and the log density of its sum at zero.
fn zerosum_density(m: &mut Module, normal: NormalOnSet, point: NodeId) -> NodeId {
    if normal.n == 1 {
        let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
        let support = graph::call(m, BuiltinId::In, &[point, normal.support]);
        return gate_density(m, support, zero);
    }
    let (mu, sigma, variance, total) = normal_parameters(m, &normal);
    let center = project_sum(m, mu, variance, total);
    let delta = elementwise(m, BuiltinId::Sub, &[point, center]);
    let standard = elementwise(m, BuiltinId::Divide, &[delta, sigma]);
    let square = elementwise(m, BuiltinId::Mul, &[standard, standard]);
    let sum = graph::call(m, BuiltinId::Sum, &[square]);
    let log_sigma = elementwise(m, BuiltinId::Log, &[sigma]);
    let log_sigma = graph::call(m, BuiltinId::Sum, &[log_sigma]);
    let log_total = graph::call(m, BuiltinId::Log, &[total]);
    let half = m.alloc(Node::Lit(Scalar::Real(0.5)));
    let half_log_total = graph::call(m, BuiltinId::Mul, &[half, log_total]);
    let scale = graph::call(m, BuiltinId::Maximum, &[sigma]);
    let log_scale = graph::call(m, BuiltinId::Log, &[scale]);
    let normalizer = graph::call(m, BuiltinId::Add, &[log_scale, half_log_total]);
    let constant = m.alloc(Node::Lit(Scalar::Real(
        (normal.n as f64 - 1.0) * std::f64::consts::TAU.ln() / 2.0,
    )));
    let density = graph::call(m, BuiltinId::Sub, &[normalizer, log_sigma]);
    let density = graph::call(m, BuiltinId::Sub, &[density, constant]);
    let penalty = graph::call(m, BuiltinId::Mul, &[half, sum]);
    let density = graph::call(m, BuiltinId::Sub, &[density, penalty]);
    let support = graph::call(m, BuiltinId::In, &[point, normal.support]);
    gate_density(m, support, density)
}

pub(crate) fn normal_parameters(
    m: &mut Module,
    normal: &NormalOnSet,
) -> (NodeId, NodeId, NodeId, NodeId) {
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let n = m.alloc(Node::Lit(Scalar::Int(normal.n as i64)));
    let zeros = graph::call(m, BuiltinId::Fill, &[zero, n]);
    let mu = elementwise(m, BuiltinId::Add, &[normal.mu, zeros]);
    let sigma = elementwise(m, BuiltinId::Add, &[normal.sigma, zeros]);
    // Only variance ratios enter the projection. Scale before squaring so
    // finite standard deviations need not have representable variances.
    let scale = graph::call(m, BuiltinId::Maximum, &[sigma]);
    let relative = elementwise(m, BuiltinId::Divide, &[sigma, scale]);
    let variance = elementwise(m, BuiltinId::Mul, &[relative, relative]);
    let total = graph::call(m, BuiltinId::Sum, &[variance]);
    (mu, sigma, variance, total)
}

pub(crate) fn project_sum(
    m: &mut Module,
    value: NodeId,
    variance: NodeId,
    total: NodeId,
) -> NodeId {
    let sum = graph::call(m, BuiltinId::Sum, &[value]);
    let ratio = graph::call(m, BuiltinId::Divide, &[sum, total]);
    let correction = elementwise(m, BuiltinId::Mul, &[variance, ratio]);
    elementwise(m, BuiltinId::Sub, &[value, correction])
}

pub(crate) fn elementwise(m: &mut Module, op: BuiltinId, args: &[NodeId]) -> NodeId {
    let head = m.intern(op.name());
    let head = m.alloc(Node::Const(head));
    let args: Vec<_> = std::iter::once(head).chain(args.iter().copied()).collect();
    graph::call(m, BuiltinId::Broadcast, &args)
}

/// Apply both kernels by name before normalizing. A closed operand ignores the
/// input; each reification retains its own boundary and captured ancestry.
pub(super) fn lower_application(
    m: &mut Module,
    node: NodeId,
    point: NodeId,
) -> Option<Result<NodeId, RefuseError>> {
    let Node::Call(application) = m.node(node).clone() else {
        return None;
    };
    let CallHead::User(callee) = application.head else {
        return None;
    };
    let (callee, _) = resolve_ref_chain(m, callee);
    let tilt = graph::expect_call(m, callee, BuiltinId::Tilt)?.clone();
    Some((|| {
        let [source, base] = *tilt.args else {
            return Err(refuse(callee, m, "tilt expects two operands"));
        };
        let Some(Type::Kernel { inputs, .. }) = m.type_of(callee).cloned() else {
            return Err(refuse(callee, m, "tilt has no resolved kernel interface"));
        };
        let keyword_only = [source, base]
            .into_iter()
            .find_map(|operand| {
                crate::kernel::resolve_reified(m, operand).map(|kernel| kernel.auto)
            })
            .unwrap_or(false);
        let values = crate::kernel::bind_call_args(
            m,
            &inputs,
            &application.args,
            &application.named,
            keyword_only,
        )
        .ok_or_else(|| refuse(node, m, if keyword_only {
            "tilt application must bind each input once by name; its automatic interface is keyword-only"
        } else {
            "tilt application must bind each input once"
        }))?;
        let supplied: Vec<_> = inputs.iter().copied().zip(values).collect();
        let source = apply_operand(m, source, &supplied, point)?;
        let base = apply_operand(m, base, &supplied, point)?;
        let closed = graph::call(m, BuiltinId::Tilt, &[source, base]);
        lower_density(m, closed, point)
    })())
}

fn apply_operand(
    m: &mut Module,
    operand: NodeId,
    supplied: &[(Symbol, NodeId)],
    point: NodeId,
) -> Result<NodeId, RefuseError> {
    let (resolved, _) = resolve_ref_chain(m, operand);
    if matches!(m.type_of(resolved), Some(Type::Measure { .. })) {
        return Ok(operand);
    }
    let kernel = crate::kernel::resolve_reified(m, operand).ok_or_else(|| {
        refuse(
            operand,
            m,
            "tilt kernel operand is not a supported reification",
        )
    })?;
    let bound = kernel
        .inputs
        .iter()
        .map(|(name, target)| {
            supplied
                .iter()
                .find(|(input, _)| input == name)
                .map(|(_, value)| (*target, *value))
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            refuse(
                operand,
                m,
                "tilt kernels must share their named input interface",
            )
        })?;
    refuse_boundary_named_query_point(m, point, &bound)?;
    let absorbed = crate::kernel::resolve_kernel(m, operand).is_some();
    let body = if absorbed {
        let body = crate::kernel::declared_body(m, kernel.body);
        draw_argument(m, body).unwrap_or(body)
    } else {
        kernel.body
    };
    let result = crate::kernel::substitute_admitted(
        m,
        body,
        &bound,
        crate::kernel::Substitute::All,
        absorbed,
    );
    let names: Vec<_> = bound
        .iter()
        .map(|(reference, value)| (reference.name, *value))
        .collect();
    carry_types(m, body, result, &names);
    if absorbed
        && (!matches!(m.type_of(result), Some(Type::Measure { .. }))
            || measure_reaches_draw(m, result, &[]))
    {
        let law = graph::call(m, BuiltinId::Lawof, &[result]);
        if let Some(ty) = m.type_of(result).cloned() {
            m.set_type(law, ty);
        }
        Ok(law)
    } else {
        Ok(result)
    }
}
