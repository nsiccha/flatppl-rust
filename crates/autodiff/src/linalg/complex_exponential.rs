//! Real-coordinate derivatives for projected complex matrix exponentials.

use flatppl_core::BuiltinId;
use flatppl_core::ConstRef;
use flatppl_core::graph;

use super::*;
use crate::{Boundary, Key};

pub(crate) fn is_matexp_projection(op: &str) -> bool {
    matches!(op, "matexp real projection" | "matexp imag projection")
}

pub(crate) fn matexp_projection(
    m: &Module,
    query: &Boundary,
    broadcast: Option<(Option<BuiltinId>, &[NodeId])>,
) -> Option<(&'static str, Vec<NodeId>)> {
    let (part, [projected]) = broadcast? else {
        return None;
    };
    let op = match part {
        Some(BuiltinId::Real) => "matexp real projection",
        Some(BuiltinId::Imag) => "matexp imag projection",
        _ => return None,
    };
    let Key::Node(projection) = query.key(m, *projected).ok()? else {
        return None;
    };
    let Node::Call(call) = m.node(projection) else {
        return None;
    };
    let CallHead::User(callee) = call.head else {
        return None;
    };
    if flatppl_core::graph::callee_member(m, callee) != Some(MATEXP) {
        return None;
    }
    let [complex] = *call.args.as_ref() else {
        return None;
    };
    let Key::Node(complex) = query.key(m, complex).ok()? else {
        return None;
    };
    let [re, im] = if let Some(call) = graph::expect_call(m, complex, BuiltinId::Complex) {
        let [re, im] = *call.args.as_ref() else {
            return None;
        };
        [re, im]
    } else {
        let call = graph::expect_call(m, complex, BuiltinId::Broadcast)?;
        let [head, re, im] = *call.args.as_ref() else {
            return None;
        };
        if m.const_ref(head) != Some(ConstRef::Builtin(BuiltinId::Complex)) {
            return None;
        }
        [re, im]
    };
    let n = math::square_size(m, re)?;
    if math::square_size(m, im)? != n || n > i64::from(i32::MAX) / 4 {
        return None;
    }
    Some((op, vec![re, im, projection]))
}

pub(super) fn check_types(module: &Module, step: &Step<'_>) -> Result<(), Error> {
    if math::square_size(module, step.node).is_some() {
        Ok(())
    } else {
        Err(Error::new(
            Some(step.node),
            "complex matexp projection AD needs fixed real square coordinates",
        ))
    }
}

fn block(m: &mut Module, parts: [NodeId; 4], n: i64) -> NodeId {
    let all = m.intern("all");
    let all = m.alloc(Node::Const(all));
    let mut rows = Vec::new();
    for [left, right] in [[parts[0], parts[1]], [parts[2], parts[3]]] {
        for i in 1..=n {
            let i = tensor::int(m, i);
            let left = graph::call(m, BuiltinId::Get, &[left, i, all]);
            let right = graph::call(m, BuiltinId::Get, &[right, i, all]);
            rows.push(graph::call(m, BuiltinId::Cat, &[left, right]));
        }
    }
    let rows = graph::call(m, BuiltinId::Vector, &rows);
    graph::call(m, BuiltinId::Rowstack, &[rows])
}

fn select(m: &mut Module, value: NodeId, n: i64, bottom: bool, right: bool) -> NodeId {
    let all = m.intern("all");
    let all = m.alloc(Node::Const(all));
    let rows = indices(m, 1 + i64::from(bottom) * n, n);
    let cols = indices(m, 1 + i64::from(right) * n, n);
    let rows = graph::call(m, BuiltinId::Get, &[value, rows, all]);
    graph::call(m, BuiltinId::Get, &[rows, all, cols])
}

pub(crate) fn complex_exponential_part(
    emitter: &mut Emitter,
    step: &Step<'_>,
    bar: NodeId,
    slot: usize,
    forward: bool,
) -> Option<NodeId> {
    let [re, im, primal] = *step.args.as_slice() else {
        return None;
    };
    let n = math::square_size(&emitter.module, re)?;
    let callee = callee(&emitter.module, primal)?;
    let re = emitter.primal(re);
    let im = emitter.primal(im);
    let m = &mut emitter.module;
    // Real block embedding preserves matrix multiplication and exp.
    let negative = graph::call(m, BuiltinId::Neg, &[im]);
    let primal = block(m, [re, negative, im, re], n);
    let zero = real(m, 0.0);
    let size = tensor::int(m, n);
    let dims = graph::call(m, BuiltinId::Vector, &[size, size]);
    let zero = graph::call(m, BuiltinId::Fill, &[zero, dims]);
    let imaginary = step.op == "matexp imag projection";
    if forward {
        let direction = if slot == 0 {
            block(m, [bar, zero, zero, bar], n)
        } else {
            let negative = graph::call(m, BuiltinId::Neg, &[bar]);
            block(m, [zero, negative, bar, zero], n)
        };
        let dx = math::matrix_exp_frechet_block(emitter, callee, 2 * n, primal, direction);
        return Some(select(&mut emitter.module, dx, n, imaginary, false));
    }
    // Lift the real output cotangent into its selected block, and apply the
    // transpose linear map of the input embedding after the real Fréchet VJP.
    let direction = if imaginary {
        block(m, [zero, zero, bar, zero], n)
    } else {
        block(m, [bar, zero, zero, zero], n)
    };
    let primal = transpose(m, primal);
    let dx = math::matrix_exp_frechet_block(emitter, callee, 2 * n, primal, direction);
    let m = &mut emitter.module;
    if slot == 0 {
        let a = select(m, dx, n, false, false);
        let b = select(m, dx, n, true, true);
        Some(graph::call(m, BuiltinId::Add, &[a, b]))
    } else {
        let a = select(m, dx, n, true, false);
        let b = select(m, dx, n, false, true);
        Some(graph::call(m, BuiltinId::Sub, &[a, b]))
    }
}
