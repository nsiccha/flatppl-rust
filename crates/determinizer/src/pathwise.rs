use flatppl_core::graph;
use flatppl_core::{BuiltinId, ConstRef, DistId, Module, Node, NodeId, Scalar};

use crate::RefuseError;
use crate::density::{
    build_record, constructor_tag, refuse, resolve_ref, split_kernel_constructor,
};

/// Express one draw or primitive sample through its canonical transport.
///
/// The second result is the reference variate, held fixed during a derivative
/// product. Cache this result by the original node: all uses of a draw must
/// share its reference. A primitive sample retains its `(value, state)` shape.
pub fn pathwise_transport(
    module: &mut Module,
    node: NodeId,
) -> Result<(NodeId, NodeId), RefuseError> {
    let mut iid = Vec::new();
    let (kernel, parameters, sampling) = match module.node(node).clone() {
        Node::Call(call) if call.head.builtin() == Some(BuiltinId::Draw) => {
            let Some(&measure) = call.args.first() else {
                return Err(refuse(node, module, "draw requires a measure"));
            };
            let mut measure = resolve_ref(module, measure).0;
            while let Some(call) = graph::expect_call(module, measure, BuiltinId::Iid) {
                let Some(&base) = call.args.first() else {
                    return Err(refuse(node, module, "iid requires a base measure"));
                };
                iid.push(call.clone());
                measure = resolve_ref(module, base).0;
            }
            let Some((constructor, fields)) = split_kernel_constructor(module, measure) else {
                return Err(refuse(
                    node,
                    module,
                    "canonical draw transport is not implemented for this measure",
                ));
            };
            let kernel = constructor_tag(module, constructor);
            (kernel, build_record(module, &fields), None)
        }
        Node::Call(call)
            if call.head.builtin() == Some(BuiltinId::BuiltinSample) && call.args.len() >= 3 =>
        {
            (call.args[1], call.args[2], Some(call))
        }
        _ => return Err(refuse(node, module, "expected a draw or builtin_sample")),
    };
    let Some(ConstRef::Builtin(BuiltinId::Dist(distribution))) = module.const_ref(kernel) else {
        return Err(refuse(
            node,
            module,
            "canonical transport requires a built-in measure kernel",
        ));
    };
    let normal = match distribution {
        DistId::Normal | DistId::LogNormal => true,
        // Univariate continuous laws transport through their quantile.
        DistId::Cauchy
        | DistId::Logistic
        | DistId::Exponential
        | DistId::Uniform
        | DistId::Laplace
        | DistId::Weibull
        | DistId::Rayleigh
        | DistId::Pareto
        | DistId::Gamma
        | DistId::ChiSquared
        | DistId::InverseGamma
        | DistId::Beta
        | DistId::StudentT
        | DistId::GeneralizedNormal => false,
        _ => {
            return Err(refuse(
                node,
                module,
                &format!(
                    "canonical transport differentiation is not implemented for {}",
                    distribution.name()
                ),
            ));
        }
    };
    let (reference_distribution, transport) = if normal {
        (DistId::Normal, BuiltinId::BuiltinFromnormal)
    } else {
        (DistId::Uniform, BuiltinId::BuiltinFromuniform)
    };
    let zero = module.alloc(Node::Lit(Scalar::Real(0.0)));
    let one = module.alloc(Node::Lit(Scalar::Real(1.0)));
    let reference_arguments = if normal {
        vec![zero, one]
    } else {
        vec![graph::call(module, BuiltinId::Interval, &[zero, one])]
    };
    let mut reference_measure = graph::call(
        module,
        BuiltinId::Dist(reference_distribution),
        &reference_arguments,
    );
    let (_, fields) = split_kernel_constructor(module, reference_measure)
        .expect("standard reference constructor");
    let reference_parameters = build_record(module, &fields);
    let reference_tag = module.intern(reference_distribution.name());
    let reference_tag = module.alloc(Node::Const(reference_tag));
    for mut call in iid.into_iter().rev() {
        call.args[0] = reference_measure;
        reference_measure = module.alloc(Node::Call(call));
    }
    let (reference, state) = if let Some(call) = sampling {
        let mut args = vec![call.args[0], reference_tag, reference_parameters];
        args.extend_from_slice(&call.args[3..]);
        let sample = graph::call(module, BuiltinId::BuiltinSample, &args);
        let index = module.alloc(Node::Lit(Scalar::Int(0)));
        let value = graph::call(module, BuiltinId::Get0, &[sample, index]);
        let index = module.alloc(Node::Lit(Scalar::Int(1)));
        let state = graph::call(module, BuiltinId::Get0, &[sample, index]);
        (value, Some(state))
    } else {
        (
            graph::call(module, BuiltinId::Draw, &[reference_measure]),
            None,
        )
    };
    let value = graph::call(module, transport, &[kernel, parameters, reference]);
    let value = match state {
        Some(state) => graph::call(module, BuiltinId::Tuple, &[value, state]),
        None => value,
    };
    Ok((value, reference))
}
