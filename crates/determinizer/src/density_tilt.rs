//! Closed normalizers on ordered and zero-sum sets, for `tilt` and for an iid
//! law restricted to `ordered(n)` and normalized. Other bases retain the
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
        n: usize,
        support: NodeId,
    },
    ZeroSumNormals(NormalOnSet),
}

pub(crate) fn on_set(m: &mut Module, node: NodeId) -> Result<Option<SetLaw>, RefuseError> {
    if let Some(law) = ordered_restriction(m, node) {
        return Ok(Some(law));
    }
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
    let Some(source) = drawn_source(m, source) else {
        return Ok(None);
    };
    if iid_static_size(m, source) != Some(n) {
        return Err(refuse(
            node,
            m,
            "tilt source must have the same static vector size as its base",
        ));
    }
    if let Some(law) = iid_law(m, kind, source, n, support) {
        return Ok(Some(law));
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
    let law = graph::expect_call(m, source, BuiltinId::Iid)
        .and_then(|c| c.args.first())
        .map_or(source, |&inner| resolve_ref_chain(m, inner).0);
    let law = builtin_op(m, law).map_or("source measure", BuiltinId::name);
    let reason = match kind {
        NormalSet::Ordered => {
            format!("tilt on ordered requires iid of a continuous scalar law; {law} is unsupported")
        }
        NormalSet::ZeroSum => format!(
            "tilt on zerosum has no implemented closed-form sum law for {law}; independent Normals are supported"
        ),
    };
    Err(refuse(node, m, &reason))
}

/// `normalize(truncate(iid(D, n), ordered(n)))` for a continuous scalar `D`.
/// The draws are exchangeable and tie with probability 0, so every strict
/// ordering has mass `1/n!`. `None` without that proof.
fn ordered_restriction(m: &mut Module, node: NodeId) -> Option<SetLaw> {
    let [inner] = *graph::expect_call(m, node, BuiltinId::Normalize)?.args else {
        return None;
    };
    let (inner, _) = resolve_ref_chain(m, inner);
    let [source, support] = *graph::expect_call(m, inner, BuiltinId::Truncate)?.args else {
        return None;
    };
    let (set, _) = resolve_ref_chain(m, support);
    let [size] = *graph::expect_call(m, set, BuiltinId::Ordered)?.args else {
        return None;
    };
    let source = drawn_source(m, source)?;
    let n = iid_static_size(m, source).filter(|&n| n > 0)?;
    if flatppl_infer::fixed_int_value(m, size) != i64::try_from(n).ok() {
        return None;
    }
    iid_law(m, NormalSet::Ordered, source, n, support)
}

/// The measure that `source` names. A `lawof` is read through to the measure of
/// its draw, unless that measure depends on another draw.
fn drawn_source(m: &mut Module, source: NodeId) -> Option<NodeId> {
    let (source, _) = resolve_ref_chain(m, source);
    let Some(law) = graph::expect_call(m, source, BuiltinId::Lawof) else {
        return Some(source);
    };
    let (mut source, _) = resolve_ref_chain(m, *law.args.first()?);
    if let Some(measure) = draw_argument(m, source) {
        source = resolve_ref_chain(m, measure).0;
    }
    (!measure_reaches_draw(m, source, &[])).then_some(source)
}

fn iid_law(
    m: &mut Module,
    kind: NormalSet,
    source: NodeId,
    n: usize,
    support: NodeId,
) -> Option<SetLaw> {
    let &inner = graph::expect_call(m, source, BuiltinId::Iid)?
        .args
        .first()?;
    if let Some((_, parameters)) = normal_ctor(m, inner)
        && let (Some(mu), Some(sigma)) = (
            find_kwarg(m, &parameters, "mu"),
            find_kwarg(m, &parameters, "sigma"),
        )
    {
        return Some(SetLaw::IidNormal(NormalOnSet {
            kind,
            n,
            mu,
            sigma,
            support,
        }));
    }
    let (inner, _) = resolve_ref_chain(m, inner);
    (matches!(kind, NormalSet::Ordered)
        && matches!(m.type_of(inner), Some(Type::Measure { domain, mass: Mass::Normalized })
            if matches!(domain.as_ref(), Type::Scalar(ScalarType::Real)))
        && superposition_reference(m, inner, &mut Vec::new())
            == Some(SuperpositionReference::Lebesgue))
    .then_some(SetLaw::OrderedIid {
        source,
        kernel: inner,
        n,
        support,
    })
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
    if let Some(law) = on_set(m, node)? {
        return set_law_density(m, law, point);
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

pub(super) fn set_law_density(
    m: &mut Module,
    law: SetLaw,
    point: NodeId,
) -> Result<NodeId, RefuseError> {
    match law {
        SetLaw::IidNormal(normal) => Ok(normal_density(m, normal, point)),
        SetLaw::ZeroSumNormals(normal) => Ok(zerosum_density(m, normal, point)),
        SetLaw::OrderedIid {
            source, n, support, ..
        } => {
            let density = lower_measure_density(m, source, point)?;
            let n = m.alloc(Node::Lit(Scalar::Real(n as f64 + 1.0)));
            let constant = graph::call(m, BuiltinId::Loggamma, &[n]);
            let density = graph::call(m, BuiltinId::Add, &[density, constant]);
            let support = graph::call(m, BuiltinId::In, &[point, support]);
            Ok(gate_density(m, support, density))
        }
    }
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
        NormalSet::Ordered => {
            let arg = m.alloc(Node::Lit(Scalar::Real(normal.n as f64 + 1.0)));
            (normal.n, graph::call(m, BuiltinId::Loggamma, &[arg]))
        }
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
