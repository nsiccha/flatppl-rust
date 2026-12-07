use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::{Dim, Module, NodeId};

use crate::{Emitter, real, tensor};

pub(super) fn product(
    emitter: &mut Emitter,
    input: NodeId,
    seed: NodeId,
    forward: bool,
) -> Option<NodeId> {
    let &[Dim::Static(length)] = tensor::real_shape(&emitter.module, input)? else {
        return None;
    };
    let mut primal = emitter.primal(input);
    let mut derivative = seed;
    let mut levels = Vec::new();
    let mut stride = 1;
    while stride < length {
        let shifted = shift(&mut emitter.module, primal, length, stride, 1.0, false);
        let shifted = bind(emitter, "_ad_cumprod_shift", shifted);
        if forward {
            let displaced = shift(&mut emitter.module, derivative, length, stride, 0.0, false);
            let m = &mut emitter.module;
            let direct = tensor::broadcast(m, BuiltinId::Mul, &[derivative, shifted]);
            let indirect = tensor::broadcast(m, BuiltinId::Mul, &[primal, displaced]);
            let tangent = tensor::broadcast(m, BuiltinId::Add, &[direct, indirect]);
            derivative = bind(emitter, "_ad_cumprod_tangent", tangent);
        } else {
            levels.push((primal, shifted, stride));
        }
        if stride < length - stride {
            let next = tensor::broadcast(&mut emitter.module, BuiltinId::Mul, &[primal, shifted]);
            primal = bind(emitter, "_ad_cumprod_partial", next);
        }
        stride = stride.saturating_mul(2);
    }

    for (primal, shifted, stride) in levels.into_iter().rev() {
        let m = &mut emitter.module;
        let direct = tensor::broadcast(m, BuiltinId::Mul, &[derivative, shifted]);
        let indirect = tensor::broadcast(m, BuiltinId::Mul, &[derivative, primal]);
        // Transpose the left-padding shift by discarding the leading seed
        // cells and appending zeros at the high end.
        let indirect = shift(m, indirect, length, stride, 0.0, true);
        let cotangent = tensor::broadcast(m, BuiltinId::Add, &[direct, indirect]);
        derivative = bind(emitter, "_ad_cumprod_cotangent", cotangent);
    }
    Some(derivative)
}

fn bind(emitter: &mut Emitter, name: &str, node: NodeId) -> NodeId {
    if emitter.inline {
        node
    } else {
        emitter.define(name, node)
    }
}

fn shift(
    module: &mut Module,
    input: NodeId,
    length: u32,
    stride: u32,
    pad: f64,
    transpose: bool,
) -> NodeId {
    let kept = tensor::int(module, i64::from(length - stride));
    let stride = tensor::int(module, i64::from(stride));
    let shape = graph::call(module, BuiltinId::Zeros, &[kept]);
    let indices = graph::call(module, BuiltinId::Indicesof, &[shape]);
    let indices = if transpose {
        tensor::broadcast(module, BuiltinId::Add, &[indices, stride])
    } else {
        indices
    };
    let cells = graph::call(module, BuiltinId::Get, &[input, indices]);
    let fill = real(module, pad);
    let fill = graph::call(module, BuiltinId::Fill, &[fill, stride]);
    if transpose {
        graph::call(module, BuiltinId::Cat, &[cells, fill])
    } else {
        graph::call(module, BuiltinId::Cat, &[fill, cells])
    }
}
