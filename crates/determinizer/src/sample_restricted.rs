//! Recognize normalized restrictions and hurdle laws for native sampling.

use super::*;
use crate::density::builtin_op;
use flatppl_core::BuiltinId;
use flatppl_core::DistId;
use flatppl_core::RestrictedSample;
use flatppl_core::graph;

pub(super) fn parameters(
    m: &mut Module,
    measure: NodeId,
) -> Option<(Symbol, Vec<(Symbol, NodeId)>)> {
    let inner = normalized_inner(m, measure)?;
    let (sampler, base, extra) = if let Some((sampler, base, lo, hi)) = restriction(m, inner) {
        let extra = match sampler {
            RestrictedSample::PositivePoisson | RestrictedSample::PositiveNegativeBinomial => {
                Vec::new()
            }
            _ => vec![("lower", lo), ("upper", hi)],
        };
        (sampler, base, extra)
    } else {
        let (sampler, base, zero, positive) = hurdle(m, inner)?;
        (
            sampler,
            base,
            vec![("zero_weight", zero), ("positive_weight", positive)],
        )
    };
    let (_, mut params) = split_kernel_constructor(m, base)?;
    params.extend(
        extra
            .into_iter()
            .map(|(name, value)| (m.intern(name), value)),
    );
    Some((m.intern(sampler.tag()), params))
}

fn normalized_inner(m: &Module, measure: NodeId) -> Option<NodeId> {
    let [inner] = *graph::expect_call(m, resolve_ref(m, measure).0, BuiltinId::Normalize)?.args
    else {
        return None;
    };
    let mut inner = crate::density::resolve_ref_chain(m, inner).0;
    for _ in 0..=m.node_count() {
        let Node::Call(call) = m.node(inner) else {
            break;
        };
        let [weight, base] = *call.args else {
            break;
        };
        let op = call.head.builtin();
        if !matches!(op, Some(BuiltinId::Weighted | BuiltinId::Logweighted)) {
            break;
        }
        let w = crate::density::static_real(m, weight)?;
        if !w.is_finite() || (op == Some(BuiltinId::Weighted) && w <= 0.) {
            return None;
        }
        inner = crate::density::resolve_ref_chain(m, base).0;
    }
    Some(inner)
}

pub(super) struct HalfLine {
    pub base: NodeId,
    center: NodeId,
    negative: bool,
}

impl HalfLine {
    pub fn fold(&self, m: &mut Module, point: NodeId, batch: bool) -> NodeId {
        let apply = if batch {
            crate::density::tilt::elementwise
        } else {
            graph::call
        };
        let shifted = crate::density::static_real(m, self.center) != Some(0.);
        let delta = if shifted {
            apply(m, BuiltinId::Sub, &[point, self.center])
        } else {
            point
        };
        let distance = apply(m, BuiltinId::Abs, &[delta]);
        if shifted {
            let op = if self.negative {
                BuiltinId::Sub
            } else {
                BuiltinId::Add
            };
            apply(m, op, &[self.center, distance])
        } else if self.negative {
            apply(m, BuiltinId::Neg, &[distance])
        } else {
            distance
        }
    }
}

fn symmetry_center(m: &mut Module, base: NodeId) -> Option<NodeId> {
    let base = resolve_ref(m, base).0;
    let location = match builtin_op(m, base)? {
        BuiltinId::Dist(DistId::Cauchy | DistId::Laplace) => "location",
        BuiltinId::Dist(DistId::Logistic | DistId::Normal) => "mu",
        BuiltinId::Dist(DistId::StudentT) => return Some(m.alloc(Node::Lit(Scalar::Real(0.)))),
        BuiltinId::Locscale => {
            let (law, shift, scale) = scalar_locscale(m, base).ok()?;
            let k = crate::density::static_real(m, scale)?;
            if k == 0. || !k.is_finite() {
                return None;
            }
            let center = symmetry_center(m, law)?;
            let c = crate::density::static_real(m, center)?;
            if c == 0. {
                return Some(shift);
            }
            let x = crate::density::static_real(m, shift)? + k * c;
            return Some(m.alloc(Node::Lit(Scalar::Real(x))));
        }
        _ => return None,
    };
    let (_, args) = split_kernel_constructor(m, base)?;
    flatppl_infer::constructors::find_parameter(m, &args, location)
}

/// A continuous law symmetric about the cut has mass 1/2 on either side.
/// Folding one draw onto that side gives the normalized restriction.
pub(super) fn symmetric_half(m: &mut Module, measure: NodeId) -> Option<HalfLine> {
    use crate::density::static_real;
    let inner = normalized_inner(m, measure)?;
    let [base, support] = *graph::expect_call(m, inner, BuiltinId::Truncate)?.args else {
        return None;
    };
    let base = resolve_ref(m, base).0;
    let support = resolve_ref(m, support).0;
    // Keep the native Normal interval draw and its established key stream.
    if builtin_op(m, base) == Some(BuiltinId::Dist(DistId::Normal))
        && builtin_op(m, support) == Some(BuiltinId::Interval)
    {
        return None;
    }
    let center = symmetry_center(m, base)?;
    let at_center = |x| {
        m.structural_eq(center, x)
            || static_real(m, x).is_some_and(|v| Some(v) == static_real(m, center))
    };
    let negative = if matches!(
        m.const_ref(support),
        Some(flatppl_core::ConstRef::Builtin(
            BuiltinId::Posreals | BuiltinId::Nonnegreals
        ))
    ) && static_real(m, center) == Some(0.)
    {
        false
    } else {
        let [lo, hi] = *graph::expect_call(m, support, BuiltinId::Interval)?.args else {
            return None;
        };
        if at_center(lo) && static_real(m, hi) == Some(f64::INFINITY) {
            false
        } else if static_real(m, lo) == Some(f64::NEG_INFINITY) && at_center(hi) {
            true
        } else {
            return None;
        }
    };
    Some(HalfLine {
        base,
        center,
        negative,
    })
}

fn interval_restriction(m: &mut Module, measure: NodeId) -> Option<(NodeId, NodeId, NodeId)> {
    let [base, support] = *graph::expect_call(m, measure, BuiltinId::Truncate)?.args else {
        return None;
    };
    let support = resolve_ref(m, support).0;
    if matches!(
        m.const_ref(support),
        Some(flatppl_core::ConstRef::Builtin(
            BuiltinId::Posreals | BuiltinId::Nonnegreals
        ))
    ) {
        let lo = m.alloc(Node::Lit(Scalar::Real(0.)));
        let hi = m.alloc(Node::Lit(Scalar::Real(f64::INFINITY)));
        return Some((resolve_ref(m, base).0, lo, hi));
    }
    let [lo, hi] = *graph::expect_call(m, support, BuiltinId::Interval)?.args else {
        return None;
    };
    Some((resolve_ref(m, base).0, lo, hi))
}

fn restriction(
    m: &mut Module,
    measure: NodeId,
) -> Option<(RestrictedSample, NodeId, NodeId, NodeId)> {
    let (base, lo, hi) = interval_restriction(m, measure)?;
    let positive = || {
        crate::density::static_real(m, lo) == Some(1.0)
            && crate::density::static_real(m, hi) == Some(f64::INFINITY)
    };
    let half_line = || {
        crate::density::static_real(m, lo) == Some(f64::NEG_INFINITY)
            || crate::density::static_real(m, hi) == Some(f64::INFINITY)
    };
    let sampler = match builtin_op(m, base)? {
        BuiltinId::Dist(DistId::Normal) => RestrictedSample::NormalInterval,
        BuiltinId::Dist(DistId::Cauchy) if half_line() => RestrictedSample::CauchyHalfLine,
        BuiltinId::Dist(DistId::Laplace) if half_line() => RestrictedSample::LaplaceHalfLine,
        BuiltinId::Dist(DistId::Logistic) if half_line() => RestrictedSample::LogisticHalfLine,
        BuiltinId::Dist(DistId::StudentT) if half_line() => RestrictedSample::StudentTHalfLine,
        BuiltinId::Dist(DistId::Poisson) if positive() => RestrictedSample::PositivePoisson,
        BuiltinId::Dist(DistId::NegativeBinomial) if positive() => {
            RestrictedSample::PositiveNegativeBinomial
        }
        _ => return None,
    };
    Some((sampler, base, lo, hi))
}

fn hurdle(m: &mut Module, measure: NodeId) -> Option<(RestrictedSample, NodeId, NodeId, NodeId)> {
    let [first, second] = *graph::expect_call(m, measure, BuiltinId::Superpose)?.args else {
        return None;
    };
    let weighted = |node| {
        let [weight, base] =
            *graph::expect_call(m, resolve_ref(m, node).0, BuiltinId::Weighted)?.args
        else {
            return None;
        };
        if crate::density::weight_is_variate_dependent(m, weight) {
            return None;
        }
        Some((weight, resolve_ref(m, base).0))
    };
    let is_zero = |node| {
        let Some(call) = graph::expect_call(m, node, BuiltinId::Dirac) else {
            return false;
        };
        let [atom] = *call.args else {
            return false;
        };
        matches!(m.node(resolve_ref(m, atom).0), Node::Lit(Scalar::Int(0)))
    };
    let (first_weight, first_base) = weighted(first)?;
    let (second_weight, second_base) = weighted(second)?;
    let (zero_weight, positive_weight, positive_base) = if is_zero(first_base) {
        (first_weight, second_weight, second_base)
    } else if is_zero(second_base) {
        (second_weight, first_weight, first_base)
    } else {
        return None;
    };
    let (sampler, base, ..) = restriction(m, normalized_inner(m, positive_base)?)?;
    let hurdle = match sampler {
        RestrictedSample::PositivePoisson => RestrictedSample::HurdlePoisson,
        RestrictedSample::PositiveNegativeBinomial => RestrictedSample::HurdleNegativeBinomial,
        _ => return None,
    };
    Some((hurdle, base, zero_weight, positive_weight))
}
