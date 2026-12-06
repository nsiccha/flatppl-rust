//! Exact shared simplex-probability integrals with native support checks.

use super::{LogDensity, MarginalForm, RefuseError, build_constructor, real};
use crate::density::build_record;
use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::{Module, Node, NodeId, Scalar, Symbol};
use flatppl_model_analysis::record_marginals::match_dirichlet_observation;

fn map(m: &mut Module, name: &str, args: &[NodeId]) -> NodeId {
    let head = m.intern(name);
    let head = m.alloc(Node::Const(head));
    let mut all = vec![head];
    all.extend_from_slice(args);
    graph::call(m, BuiltinId::Broadcast, &all)
}

fn filled(m: &mut Module, value: f64, size: NodeId) -> NodeId {
    let value = real(m, value);
    graph::call(m, BuiltinId::Fill, &[value, size])
}

fn valid_shapes(m: &mut Module, alpha: NodeId) -> NodeId {
    let zero = real(m, 0.0);
    let positive = map(m, "gt", &[alpha, zero]);
    let finite = map(m, "isfinite", &[alpha]);
    let valid = map(m, "land", &[positive, finite]);
    graph::call(m, BuiltinId::Lall, &[valid])
}

pub(super) fn marginal(
    m: &mut Module,
    latent: Symbol,
    prior: &[(Symbol, NodeId)],
    likelihood: &[(Symbol, NodeId)],
    family: Symbol,
    exempt: &[NodeId],
) -> Option<Result<MarginalForm, RefuseError>> {
    let (alpha, categories, count) =
        match_dirichlet_observation(m, latent, prior, (family, likelihood), exempt)?;
    let size = m.alloc(Node::Lit(Scalar::Int(i64::from(categories))));
    if let Some(n) = count.trials {
        let head = m.alloc(Node::Const(family));
        return Some(Ok(MarginalForm::LogDensity(LogDensity {
            build: shared_logpmf,
            params: vec![alpha, size, head, n],
        })));
    }
    let valid = valid_shapes(m, alpha);
    let ones = filled(m, 1.0, size);
    let safe = graph::call(m, BuiltinId::Ifelse, &[valid, alpha, ones]);
    let scale = graph::call(m, BuiltinId::Maximum, &[safe]);
    let scaled = map(m, "divide", &[safe, scale]);
    let total = graph::call(m, BuiltinId::Sum, &[scaled]);
    let probability = map(m, "divide", &[scaled, total]);
    let invalid = filled(m, -1.0, size);
    let probability = graph::call(m, BuiltinId::Ifelse, &[valid, probability, invalid]);
    let name = m.resolve(family).to_owned();
    Some(Ok(MarginalForm::Measure(build_constructor(
        m,
        &name,
        &[("p", probability)],
    ))))
}

pub(super) fn shared_logpmf(m: &mut Module, params: &[NodeId], variates: &[NodeId]) -> NodeId {
    debug_assert_eq!(params.len(), 2 + 2 * variates.len());
    let [alpha, size] = [params[0], params[1]];
    let Node::Lit(Scalar::Int(d)) = m.node(size) else {
        unreachable!()
    };
    let d = *d;
    let uniform = filled(m, 1.0 / d as f64, size);
    let zero = real(m, 0.0);
    let zeros = filled(m, 0.0, size);
    let ones = filled(m, 1.0, size);
    let valid = valid_shapes(m, alpha);
    let safe_alpha = graph::call(m, BuiltinId::Ifelse, &[valid, alpha, ones]);
    let invalid = filled(m, -1.0, size);
    let probability = graph::call(m, BuiltinId::Ifelse, &[valid, uniform, invalid]);
    let p_name = m.intern("p");
    let n_name = m.intern("n");
    let mut anchors = Vec::new();
    let mut counts = Vec::new();
    for (&[kernel, n], &value) in params[2..].as_chunks::<2>().0.iter().zip(variates) {
        let Node::Const(name) = m.node(kernel) else {
            unreachable!()
        };
        let family = m.resolve(*name).to_owned();
        let record = if family == "Multinomial" {
            build_record(m, &[(n_name, n), (p_name, probability)])
        } else {
            build_record(m, &[(p_name, probability)])
        };
        anchors.push(graph::call(
            m,
            BuiltinId::BuiltinLogdensityof,
            &[kernel, record, value],
        ));
        let count = if family == "Multinomial" {
            let raw = map(m, "real", &[value]);
            let finite = map(m, "isfinite", &[raw]);
            let finite = graph::call(m, BuiltinId::Lall, &[finite]);
            let positive = map(m, "ge", &[raw, zero]);
            let positive = graph::call(m, BuiltinId::Lall, &[positive]);
            // The native anchor owns exact integer totals. A real sum can
            // round differently from real(n), even for supported counts.
            let supported = graph::call(m, BuiltinId::Land, &[finite, positive]);
            graph::call(m, BuiltinId::Ifelse, &[supported, raw, zeros])
        } else {
            let offset = i64::from(family == "Categorical");
            let first = real(m, offset as f64);
            let last = real(m, (d - 1 + offset) as f64);
            let labels = graph::call(m, BuiltinId::Linspace, &[first, last, size]);
            let point = graph::call(m, BuiltinId::Real, &[value]);
            let difference = map(m, "sub", &[labels, point]);
            let same = map(m, "iszero", &[difference]);
            map(m, "real", &[same])
        };
        counts.push(count);
    }
    let count = crate::density::fold_add(m, &counts);
    let post = graph::call(m, BuiltinId::Add, &[safe_alpha, count]);
    let alpha_name = m.intern("alpha");
    let prior = build_record(m, &[(alpha_name, alpha)]);
    let posterior = build_record(m, &[(alpha_name, post)]);
    let head = m.intern("Dirichlet");
    let kernel = m.alloc(Node::Const(head));
    let prior = graph::call(m, BuiltinId::BuiltinLogdensityof, &[kernel, prior, uniform]);
    let posterior = graph::call(
        m,
        BuiltinId::BuiltinLogdensityof,
        &[kernel, posterior, uniform],
    );
    let ratio = graph::call(m, BuiltinId::Sub, &[prior, posterior]);
    let anchors = crate::density::fold_add(m, &anchors);
    graph::call(m, BuiltinId::Add, &[anchors, ratio])
}
