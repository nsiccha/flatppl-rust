//! Shared Beta probability integrals, retaining ordered observation coefficients.

use super::{MarginalForm, build_constructor, find_kwarg, real};
use crate::density::build_record;
use flatppl_core::graph;
use flatppl_core::{BuiltinId, ConstRef, DistId};
use flatppl_core::{Module, Node, NodeId, Symbol};

fn positive_finite(m: &mut Module, x: NodeId) -> NodeId {
    let zero = real(m, 0.0);
    let positive = graph::call(m, BuiltinId::Gt, &[x, zero]);
    let finite = graph::call(m, BuiltinId::Isfinite, &[x]);
    graph::call(m, BuiltinId::Land, &[positive, finite])
}

fn valid_shapes(m: &mut Module, alpha: NodeId, beta: NodeId) -> NodeId {
    let a = positive_finite(m, alpha);
    let b = positive_finite(m, beta);
    graph::call(m, BuiltinId::Land, &[a, b])
}

fn safe_shape(m: &mut Module, valid: NodeId, shape: NodeId) -> NodeId {
    let one = real(m, 1.0);
    graph::call(m, BuiltinId::Ifelse, &[valid, shape, one])
}

pub(super) fn bernoulli_marginal(
    m: &mut Module,
    prior: &[(Symbol, NodeId)],
    _: &[(Symbol, NodeId)],
) -> Option<MarginalForm> {
    let alpha = find_kwarg(m, prior, "alpha")?;
    let beta = find_kwarg(m, prior, "beta")?;
    let valid = valid_shapes(m, alpha, beta);
    let alpha = safe_shape(m, valid, alpha);
    let beta = safe_shape(m, valid, beta);
    // Scaling preserves the mean when alpha + beta would overflow.
    let scale = graph::call(m, BuiltinId::Max, &[alpha, beta]);
    let a = graph::call(m, BuiltinId::Divide, &[alpha, scale]);
    let b = graph::call(m, BuiltinId::Divide, &[beta, scale]);
    let sum = graph::call(m, BuiltinId::Add, &[a, b]);
    let mean = graph::call(m, BuiltinId::Divide, &[a, sum]);
    // Invalid prior shapes must remain a native parameter-domain failure.
    let invalid = real(m, -1.0);
    let p = graph::call(m, BuiltinId::Ifelse, &[valid, mean, invalid]);
    Some(MarginalForm::Measure(build_constructor(
        m,
        "Bernoulli",
        &[("p", p)],
    )))
}

/// Each native half-probability anchor retains its own support and coefficient.
/// The one beta ratio integrates the shared probability jointly, not per field.
pub(super) fn shared_logpmf(m: &mut Module, params: &[NodeId], variates: &[NodeId]) -> NodeId {
    debug_assert_eq!(params.len(), 2 + 2 * variates.len());
    let [alpha, beta] = [params[0], params[1]];
    let valid = valid_shapes(m, alpha, beta);
    let half = real(m, 0.5);
    let invalid = real(m, -1.0);
    let p = graph::call(m, BuiltinId::Ifelse, &[valid, half, invalid]);
    let alpha = safe_shape(m, valid, alpha);
    let beta = safe_shape(m, valid, beta);
    let zero = real(m, 0.0);
    let mut anchors = Vec::new();
    let mut successes = Vec::new();
    let mut trials = Vec::new();
    let p_name = m.intern("p");
    let n_name = m.intern("n");
    for (&[kernel, n], &value) in params[2..].as_chunks::<2>().0.iter().zip(variates) {
        let bernoulli =
            m.const_ref(kernel) == Some(ConstRef::Builtin(BuiltinId::Dist(DistId::Bernoulli)));
        let record = if bernoulli {
            build_record(m, &[(p_name, p)])
        } else {
            build_record(m, &[(n_name, n), (p_name, p)])
        };
        anchors.push(graph::call(
            m,
            BuiltinId::BuiltinLogdensityof,
            &[kernel, record, value],
        ));
        let k = graph::call(m, BuiltinId::Real, &[value]);
        let n = graph::call(m, BuiltinId::Real, &[n]);
        let finite_k = graph::call(m, BuiltinId::Isfinite, &[k]);
        let finite_n = graph::call(m, BuiltinId::Isfinite, &[n]);
        let k = graph::call(m, BuiltinId::Ifelse, &[finite_k, k, zero]);
        let n = graph::call(m, BuiltinId::Ifelse, &[finite_n, n, zero]);
        let nonnegative = graph::call(m, BuiltinId::Ge, &[k, zero]);
        let within = graph::call(m, BuiltinId::Le, &[k, n]);
        let mut count_valid = graph::call(m, BuiltinId::Land, &[finite_k, finite_n]);
        for condition in [nonnegative, within] {
            count_valid = graph::call(m, BuiltinId::Land, &[count_valid, condition]);
        }
        successes.push(graph::call(m, BuiltinId::Ifelse, &[count_valid, k, zero]));
        trials.push(graph::call(m, BuiltinId::Ifelse, &[count_valid, n, zero]));
    }
    let k = crate::density::fold_add(m, &successes);
    let n = crate::density::fold_add(m, &trials);
    let failures = graph::call(m, BuiltinId::Sub, &[n, k]);
    let post_a = graph::call(m, BuiltinId::Add, &[alpha, k]);
    let post_b = graph::call(m, BuiltinId::Add, &[beta, failures]);
    // At one half, log f_prior - log f_posterior is the beta ratio
    // plus N*log(2). Native Beta evaluation reuses stable log-beta and
    // retains the original prior's parameter checks.
    let alpha_name = m.intern("alpha");
    let beta_name = m.intern("beta");
    let prior = build_record(m, &[(alpha_name, params[0]), (beta_name, params[1])]);
    let posterior = build_record(m, &[(alpha_name, post_a), (beta_name, post_b)]);
    let beta_name = m.intern("Beta");
    let kernel = m.alloc(Node::Const(beta_name));
    let prior = graph::call(m, BuiltinId::BuiltinLogdensityof, &[kernel, prior, half]);
    let posterior = graph::call(
        m,
        BuiltinId::BuiltinLogdensityof,
        &[kernel, posterior, half],
    );
    let ratio = graph::call(m, BuiltinId::Sub, &[prior, posterior]);
    let anchors = crate::density::fold_add(m, &anchors);
    graph::call(m, BuiltinId::Add, &[anchors, ratio])
}
