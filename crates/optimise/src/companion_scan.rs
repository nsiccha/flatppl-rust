//! Recognize a fixed-width state shift followed by an input-scaled linear readout.

use std::collections::HashSet;

use flatppl_core::calling::reified_inputs;
use flatppl_core::graph::{expect_call, resolve_ref_one};
use flatppl_core::{
    BindingId, BuiltinId, ConstRef, DEFAULT_MAX_DEPTH, Dim, Module, Node, NodeId, Ref, Scalar,
    ScalarType, Type,
};

/// The initial register, scalar input sequence, and coefficients in register order.
pub fn companion_scan_operands(
    m: &Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
) -> Option<[NodeId; 3]> {
    let &[function, initial, items, weights] = positional(m, node, BuiltinId::Scan)? else {
        return None;
    };
    let (steps, width) = nested_vector(m, node)?;
    if real_shape(m, items)? != [Dim::Static(steps)]
        || real_shape(m, initial)? != [Dim::Static(width)]
        || real_shape(m, weights)? != [Dim::Static(width)]
    {
        return None;
    }
    companion_scan_step(m, inputs, function, width)?;
    Some([initial, items, weights])
}

/// The appended scalar of a companion step at a proven register width.
/// Emitters can supply a width established by their concrete operand shapes.
pub fn companion_scan_step(
    m: &Module,
    inputs: &HashSet<BindingId>,
    function: NodeId,
    width: u32,
) -> Option<NodeId> {
    if width == 0 {
        return None;
    }
    let (body, formals) = callback(m, inputs, function)?;
    let &[state, item, parameter] = formals.as_slice() else {
        return None;
    };
    let last = match positional(m, body, BuiltinId::Cat) {
        Some(&[shift, last]) => {
            let &[old, indices] = positional(m, shift, BuiltinId::Get)? else {
                return None;
            };
            let indices = resolve_unpromoted(m, inputs, indices)?;
            if !reference(m, old, state) || !contiguous_rows(m, inputs, indices, width - 1, state) {
                return None;
            }
            last
        }
        None if width == 1 => body,
        _ => return None,
    };
    let &[tail] = positional(m, last, BuiltinId::Vector)? else {
        return None;
    };
    let &[left, right] = positional(m, tail, BuiltinId::Mul)? else {
        return None;
    };
    let weighted = if reference(m, left, item) {
        right
    } else if reference(m, right, item) {
        left
    } else {
        return None;
    };
    let &[inner] = positional(m, weighted, BuiltinId::Sum)? else {
        return None;
    };
    let &[a, b] = pointwise(m, inner, BuiltinId::Mul)? else {
        return None;
    };
    let matches = |a, b| reference(m, a, state) && reference(m, b, parameter);
    (matches(a, b) || matches(b, a)).then_some(tail)
}

fn real_shape(m: &Module, node: NodeId) -> Option<&[Dim]> {
    match m.type_of(node)? {
        Type::Array { shape, elem } if **elem == Type::Scalar(ScalarType::Real) => Some(shape),
        _ => None,
    }
}

fn nested_vector(m: &Module, node: NodeId) -> Option<(u32, u32)> {
    let Type::Array { shape, elem } = m.type_of(node)? else {
        return None;
    };
    let Type::Array { shape: inner, elem } = elem.as_ref() else {
        return None;
    };
    match (shape.as_ref(), inner.as_ref()) {
        ([Dim::Static(n)], [Dim::Static(k)])
            if *n > 0 && *k > 0 && **elem == Type::Scalar(ScalarType::Real) =>
        {
            Some((*n, *k))
        }
        _ => None,
    }
}

fn positional(m: &Module, node: NodeId, op: BuiltinId) -> Option<&[NodeId]> {
    let c = expect_call(m, node, op)?;
    c.named.is_empty().then_some(&c.args)
}

fn pointwise(m: &Module, node: NodeId, op: BuiltinId) -> Option<&[NodeId]> {
    positional(m, node, op).or_else(|| {
        let (&head, args) = positional(m, node, BuiltinId::Broadcast)?.split_first()?;
        (m.const_ref(head) == Some(ConstRef::Builtin(op))).then_some(args)
    })
}

fn reference(m: &Module, node: NodeId, formal: Ref) -> bool {
    matches!(m.node(node), Node::Ref(r) if *r == formal)
}

fn resolve_unpromoted(m: &Module, inputs: &HashSet<BindingId>, mut node: NodeId) -> Option<NodeId> {
    for _ in 0..=DEFAULT_MAX_DEPTH {
        let (rhs, Some(binding)) = resolve_ref_one(m, node) else {
            return Some(node);
        };
        if inputs.contains(&binding) {
            return None;
        }
        node = rhs;
    }
    None
}

fn callback(
    m: &Module,
    inputs: &HashSet<BindingId>,
    function: NodeId,
) -> Option<(NodeId, Vec<Ref>)> {
    let function = resolve_unpromoted(m, inputs, function)?;
    let c = expect_call(m, function, BuiltinId::Functionof)?;
    let [body] = *c.args.as_ref() else {
        return None;
    };
    let entries = reified_inputs(m, function, c.inputs.as_ref()?)?;
    Some((body, entries.iter().map(|&(_, r)| r).collect()))
}

fn contiguous_rows(
    m: &Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
    n: u32,
    state: Ref,
) -> bool {
    let integer = |node, value| matches!(m.node(node), Node::Lit(Scalar::Int(x)) if *x == value);
    if let Some(cells) = positional(m, node, BuiltinId::Vector) {
        return cells.len() == n as usize
            && cells.iter().zip(2..).all(|(&cell, row)| integer(cell, row));
    }
    let Some(&[a, b]) = pointwise(m, node, BuiltinId::Add) else {
        return false;
    };
    let indices = if integer(a, 1) {
        b
    } else if integer(b, 1) {
        a
    } else {
        return false;
    };
    let Some(indices) = resolve_unpromoted(m, inputs, indices) else {
        return false;
    };
    let Some(&[source]) = positional(m, indices, BuiltinId::Indicesof) else {
        return false;
    };
    if matches!(m.type_of(source), Some(Type::Array { shape, elem }) if shape.as_ref() == [Dim::Static(n)] && matches!(elem.as_ref(), Type::Scalar(ScalarType::Real | ScalarType::Integer)))
    {
        return true;
    }
    // Generic callback annotations may not retain the concrete register size.
    // Its identity still proves this exact 2..width shift at the scan call.
    let Some(&[size]) = positional(m, source, BuiltinId::Zeros) else {
        return false;
    };
    let Some(size) = resolve_unpromoted(m, inputs, size) else {
        return false;
    };
    let Some(&[length, one]) = positional(m, size, BuiltinId::Sub) else {
        return false;
    };
    integer(one, 1)
        && matches!(positional(m, length, BuiltinId::Lengthof), Some([node]) if reference(m, *node, state))
}
