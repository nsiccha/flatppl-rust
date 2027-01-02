//! Exact affine Gaussian integration with the original covariance checks.

use super::{MarginalForm, RefuseError, build_constructor, find_kwarg, is_input_ref, real};
use crate::density::{build_record, draw_argument, split_kernel_constructor};
use flatppl_core::CatalogueId;
use flatppl_core::DistId;
use flatppl_core::graph;
use flatppl_core::member::members::ExtLinearAlgebra;
use flatppl_core::{BuiltinId, Call, ConstRef, MemberId, StdModule};
use flatppl_core::{
    CallHead, Dim, Module, Node, NodeId, Ref, RefNs, Scalar, ScalarType, Symbol, Type,
};
use flatppl_model_analysis::{measure_stochastic_ancestors, sole_named_ancestor};
use std::collections::HashSet;

fn shape(m: &Module, node: NodeId) -> Option<Vec<u32>> {
    let Type::Array { shape, elem } = m.type_of(node)? else {
        return None;
    };
    if !matches!(
        elem.as_ref(),
        Type::Scalar(ScalarType::Real | ScalarType::Integer)
    ) {
        return None;
    }
    shape
        .iter()
        .map(|dim| match dim {
            Dim::Static(n) if *n > 0 => Some(*n),
            _ => None,
        })
        .collect()
}

/// Resolve aliases without crossing the current query's given inputs.
fn expression(m: &Module, mut node: NodeId, latent: Symbol) -> Option<NodeId> {
    let mut seen = HashSet::new();
    while let Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }) = m.node(node)
    {
        if *name == latent || m.is_conditioned_input(*name) {
            break;
        }
        if !seen.insert(node) {
            return None;
        }
        let Some(binding) = m.binding_by_name(*name) else {
            break;
        };
        node = m.declared_binding_rhs(binding);
    }
    Some(node)
}

/// Follow binding aliases too. Unknown callable scope cannot prove independence.
fn independent(m: &Module, node: NodeId, latent: Symbol) -> bool {
    let mut stack = vec![node];
    let mut seen = HashSet::new();
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        match m.node(node) {
            Node::Ref(Ref { name, .. }) if *name == latent => return false,
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => {
                if !m.is_conditioned_input(*name) {
                    let Some(binding) = m.binding_by_name(*name) else {
                        return false;
                    };
                    stack.push(m.declared_binding_rhs(binding));
                }
            }
            Node::Ref(_) | Node::Hole => return false,
            Node::Call(call) if call.inputs.is_some() || matches!(call.head, CallHead::User(_)) => {
                return false;
            }
            _ => stack.extend(m.node(node).children()),
        }
    }
    true
}

fn product(m: &Module, node: NodeId, latent: Symbol) -> Option<NodeId> {
    let node = expression(m, node, latent)?;
    let Node::Call(call) = m.node(node) else {
        return None;
    };
    let CallHead::Builtin(head) = call.head else {
        return None;
    };
    if head != BuiltinId::Mul
        || call.args.len() != 2
        || !call.named.is_empty()
        || call.inputs.is_some()
    {
        return None;
    }
    let rhs = expression(m, call.args[1], latent)?;
    is_input_ref(m, rhs, latent).then_some(call.args[0])
}

fn affine(m: &Module, node: NodeId, latent: Symbol) -> Option<(NodeId, Option<NodeId>)> {
    if let Some(matrix) = product(m, node, latent) {
        return Some((matrix, None));
    }
    let node = expression(m, node, latent)?;
    let Node::Call(call) = m.node(node) else {
        return None;
    };
    let CallHead::Builtin(head) = call.head else {
        return None;
    };
    if !call.named.is_empty() || call.inputs.is_some() {
        return None;
    }
    let args = match m.resolve(head) {
        "add" if call.args.len() == 2 => &call.args[..],
        "broadcast"
            if call.args.len() == 3
                && m.const_ref(call.args[0]) == Some(ConstRef::Builtin(BuiltinId::Add)) =>
        {
            &call.args[1..]
        }
        _ => return None,
    };
    for (linear, offset) in [(args[0], args[1]), (args[1], args[0])] {
        if let Some(matrix) = product(m, linear, latent) {
            return Some((matrix, Some(offset)));
        }
    }
    None
}

pub(super) fn marginal(
    m: &mut Module,
    latent: Symbol,
    prior: &[(Symbol, NodeId)],
    likelihood: &[(Symbol, NodeId)],
) -> Option<Result<MarginalForm, RefuseError>> {
    let params = parameters(m, latent, prior, likelihood)?;
    let rows = shape(m, params[4])?[0];
    // The original A*z is real even when the authored arrays are integers.
    let [mu, covariance, matrix, offset, noise] = params.map(|value| real_array(m, value));
    let mean = graph::call(m, BuiltinId::Mul, &[matrix, mu]);
    let mean = graph::call(m, BuiltinId::Add, &[mean, offset]);
    let ac = graph::call(m, BuiltinId::Mul, &[matrix, covariance]);
    let transpose = graph::call(m, BuiltinId::Transpose, &[matrix]);
    let propagated = graph::call(m, BuiltinId::Mul, &[ac, transpose]);
    let marginal_cov = graph::call(m, BuiltinId::Add, &[propagated, noise]);
    // A valid propagated covariance must not hide invalid source covariances,
    // including when another edge composes this measure through a zero map.
    let valid = component_valid(m, mu, covariance, offset, noise);
    let size = m.alloc(Node::Lit(Scalar::Int(i64::from(rows))));
    let identity = graph::call(m, BuiltinId::Eye, &[size]);
    let invalid = graph::call(m, BuiltinId::Neg, &[identity]);
    let marginal_cov = graph::call(m, BuiltinId::Ifelse, &[valid, marginal_cov, invalid]);
    // Recursive marginal recognition runs before the next inference pass.
    for (node, shape) in [(mean, vec![rows]), (marginal_cov, vec![rows, rows])] {
        m.set_type(
            node,
            Type::Array {
                shape: shape.into_iter().map(Dim::Static).collect(),
                elem: Box::new(Type::Scalar(ScalarType::Real)),
            },
        );
    }
    Some(Ok(MarginalForm::Measure(build_constructor(
        m,
        "MvNormal",
        &[("mu", mean), ("cov", marginal_cov)],
    ))))
}

fn parameters(
    m: &mut Module,
    latent: Symbol,
    prior: &[(Symbol, NodeId)],
    likelihood: &[(Symbol, NodeId)],
) -> Option<[NodeId; 5]> {
    let mu = find_kwarg(m, prior, "mu")?;
    let covariance = find_kwarg(m, prior, "cov")?;
    let noise = find_kwarg(m, likelihood, "cov")?;
    let likelihood_mean = find_kwarg(m, likelihood, "mu")?;
    let (matrix, offset) = affine(m, likelihood_mean, latent)?;
    let [n]: [u32; 1] = shape(m, mu)?.try_into().ok()?;
    let [rows, cols]: [u32; 2] = shape(m, matrix)?.try_into().ok()?;
    if cols != n
        || shape(m, likelihood_mean)? != [rows]
        || shape(m, covariance)? != [n, n]
        || shape(m, noise)? != [rows, rows]
        || offset.is_some_and(|offset| shape(m, offset) != Some(vec![rows]))
        || [mu, covariance, matrix, noise]
            .into_iter()
            .chain(offset)
            .any(|node| !independent(m, node, latent))
    {
        return None;
    }
    let offset = offset.unwrap_or_else(|| {
        let zero = real(m, 0.0);
        let size = m.alloc(Node::Lit(Scalar::Int(i64::from(rows))));
        graph::call(m, BuiltinId::Fill, &[zero, size])
    });
    Some([mu, covariance, matrix, offset, noise])
}

fn native_score(m: &mut Module, mean: NodeId, cov: NodeId, value: NodeId) -> NodeId {
    let mu = m.intern("mu");
    let covariance = m.intern("cov");
    let params = build_record(m, &[(mu, mean), (covariance, cov)]);
    let kernel = m.intern("MvNormal");
    let kernel = m.alloc(Node::Const(kernel));
    graph::call(m, BuiltinId::BuiltinLogdensityof, &[kernel, params, value])
}

fn real_array(m: &mut Module, value: NodeId) -> NodeId {
    let head = m.intern("real");
    let head = m.alloc(Node::Const(head));
    graph::call(m, BuiltinId::Broadcast, &[head, value])
}

fn component_valid(
    m: &mut Module,
    mu: NodeId,
    covariance: NodeId,
    offset: NodeId,
    noise: NodeId,
) -> NodeId {
    let prior_check = native_score(m, mu, covariance, mu);
    let noise_check = native_score(m, offset, noise, offset);
    let valid_prior = graph::call(m, BuiltinId::Isfinite, &[prior_check]);
    let valid_noise = graph::call(m, BuiltinId::Isfinite, &[noise_check]);
    graph::call(m, BuiltinId::Land, &[valid_prior, valid_noise])
}

fn declared_draw(m: &Module, mut value: NodeId) -> Option<(Symbol, NodeId)> {
    let mut seen = HashSet::new();
    loop {
        let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(value)
        else {
            return None;
        };
        if m.is_conditioned_input(*name) || !seen.insert(value) {
            return None;
        }
        let binding = m.binding_by_name(*name)?;
        value = m.declared_binding_rhs(binding);
        if let Some(prior) = draw_argument(m, value) {
            return Some((*name, prior));
        }
    }
}

/// Exact reverse disintegration of one affine Gaussian edge. The caller keeps
/// the selected record label and exposes the observed field as a kernel input.
pub(crate) fn conditional_draw(
    m: &mut Module,
    selected: &[(Symbol, NodeId)],
    complement: &[(Symbol, NodeId)],
) -> Option<NodeId> {
    let [(_, latent_value)] = selected else {
        return None;
    };
    let [(_, observation)] = complement else {
        return None;
    };
    let (latent, prior) = declared_draw(m, *latent_value)?;
    let (_, likelihood) = declared_draw(m, *observation)?;
    let (ancestor, ancestor_prior) =
        sole_named_ancestor(&measure_stochastic_ancestors(m, likelihood, &[]))?;
    if ancestor != latent
        || ancestor_prior != prior
        || !measure_stochastic_ancestors(m, prior, &[]).is_empty()
    {
        return None;
    }
    let (prior_family, prior_kwargs) = split_kernel_constructor(m, prior)?;
    let (lik_family, lik_kwargs) = split_kernel_constructor(m, likelihood)?;
    if prior_family != CatalogueId::Base(BuiltinId::Dist(DistId::MvNormal))
        || lik_family != CatalogueId::Base(BuiltinId::Dist(DistId::MvNormal))
    {
        return None;
    }
    let params = parameters(m, latent, &prior_kwargs, &lik_kwargs)?;
    let [n]: [u32; 1] = shape(m, params[0])?.try_into().ok()?;
    let rows = shape(m, params[4])?[0];
    let [mu, covariance, matrix, offset, noise] = params.map(|value| real_array(m, value));
    let observed = real_array(m, *observation);
    let mean = graph::call(m, BuiltinId::Mul, &[matrix, mu]);
    let mean = graph::call(m, BuiltinId::Add, &[mean, offset]);
    let ac = graph::call(m, BuiltinId::Mul, &[matrix, covariance]);
    let at = graph::call(m, BuiltinId::Transpose, &[matrix]);
    let propagated = graph::call(m, BuiltinId::Mul, &[ac, at]);
    let marginal_cov = graph::call(m, BuiltinId::Add, &[propagated, noise]);
    // Keep an invalid C or R a distribution parameter error, even if S is indefinite.
    let valid = component_valid(m, mu, covariance, offset, noise);
    let size = m.alloc(Node::Lit(Scalar::Int(i64::from(rows))));
    let identity = graph::call(m, BuiltinId::Eye, &[size]);
    let marginal_cov = graph::call(m, BuiltinId::Ifelse, &[valid, marginal_cov, identity]);
    // Solve S K' = A C for all columns using one factor of S = A C A' + R.
    let factor = graph::call(m, BuiltinId::LowerCholesky, &[marginal_cov]);
    let alias = graph::standard_module_alias(m, StdModule::ExtLinearAlgebra, "__linalg");
    let solve = graph::member_ref(
        m,
        alias,
        MemberId::ExtLinearAlgebra(ExtLinearAlgebra::CholeskySolve),
    );
    let solution = m.alloc(Node::Call(Call {
        head: CallHead::User(solve),
        args: Box::new([factor, ac]),
        named: Box::default(),
        inputs: None,
    }));
    let gain = graph::call(m, BuiltinId::Transpose, &[solution]);
    let residual = graph::call(m, BuiltinId::Sub, &[observed, mean]);
    let adjustment = graph::call(m, BuiltinId::Mul, &[gain, residual]);
    let posterior_mu = graph::call(m, BuiltinId::Add, &[mu, adjustment]);
    let size = m.alloc(Node::Lit(Scalar::Int(i64::from(n))));
    let identity = graph::call(m, BuiltinId::Eye, &[size]);
    let ka = graph::call(m, BuiltinId::Mul, &[gain, matrix]);
    let b = graph::call(m, BuiltinId::Sub, &[identity, ka]);
    let bc = graph::call(m, BuiltinId::Mul, &[b, covariance]);
    let bt = graph::call(m, BuiltinId::Transpose, &[b]);
    let propagated = graph::call(m, BuiltinId::Mul, &[bc, bt]);
    let kr = graph::call(m, BuiltinId::Mul, &[gain, noise]);
    let kt = graph::call(m, BuiltinId::Transpose, &[gain]);
    let measurement = graph::call(m, BuiltinId::Mul, &[kr, kt]);
    let posterior_cov = graph::call(m, BuiltinId::Add, &[propagated, measurement]);
    let invalid = graph::call(m, BuiltinId::Neg, &[identity]);
    let posterior_cov = graph::call(m, BuiltinId::Ifelse, &[valid, posterior_cov, invalid]);
    let measure = build_constructor(
        m,
        "MvNormal",
        &[("mu", posterior_mu), ("cov", posterior_cov)],
    );
    Some(graph::call(m, BuiltinId::Draw, &[measure]))
}
