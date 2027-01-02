//! Type-specialize AD-bearing callable bodies before substituting their values.

use std::collections::{HashMap, HashSet};

use flatppl_core::graph;
use flatppl_core::{BuiltinId, CallHead, Idx, Inputs, Module, Node, NodeId, RefNs, Type};

use crate::kernel::{any_graph_request, bind_call_args, resolve_reified};

/// Specialize generic derivative-bearing calls at their concrete input types.
pub fn specialize(module: &mut Module) {
    let bindings: Vec<_> = module.bindings().map(|(id, b)| (id, b.rhs)).collect();
    let mut memo = HashMap::new();
    for (binding, root) in bindings {
        let value = walk(module, root, &mut memo);
        module.set_binding_rhs(binding, value);
    }
}

fn walk(module: &mut Module, node: NodeId, memo: &mut HashMap<NodeId, NodeId>) -> NodeId {
    if let Some(&value) = memo.get(&node) {
        return value;
    }
    let children = module.node(node).children();
    let values: Vec<_> = children.iter().map(|&id| walk(module, id, memo)).collect();
    let value = if values == children {
        node
    } else {
        let value = graph::rebuild_with_children(module, node, &values);
        copy_annotations(module, node, value);
        value
    };
    let value = application(module, value, memo).unwrap_or(value);
    memo.insert(node, value);
    value
}

fn application(
    module: &mut Module,
    node: NodeId,
    memo: &mut HashMap<NodeId, NodeId>,
) -> Option<NodeId> {
    let Node::Call(call) = module.node(node).clone() else {
        return None;
    };
    let CallHead::User(callee) = call.head else {
        return None;
    };
    let kernel = resolve_reified(module, callee)?;
    if !any_graph_request(module, kernel.body, |id| {
        matches!(module.node(id), Node::Call(call) if matches!(call.head.builtin(),Some(BuiltinId::Jvp | BuiltinId::Vjp)))
            && module.type_of(id).is_none_or(|ty| !ty.is_concrete_value())
    }) {
        return None;
    }
    let names: Vec<_> = kernel.inputs.iter().map(|(label, _)| *label).collect();
    let arguments = bind_call_args(module, &names, &call.args, &call.named, kernel.auto)?;
    let types = arguments
        .iter()
        .map(|&arg| module.type_of(arg).cloned())
        .collect::<Option<Vec<_>>>()?;
    if types
        .iter()
        .any(|ty| !ty.is_concrete_value() && !matches!(ty, Type::RngState))
    {
        return None;
    }
    let first = module.node_count();
    let body = clone_body(module, kernel.body, &mut HashMap::new());
    let mut seeds = Vec::new();
    let mut pending = vec![(
        body,
        kernel
            .inputs
            .iter()
            .zip(&types)
            .map(|((_, r), ty)| (*r, ty.clone()))
            .collect::<Vec<_>>(),
    )];
    let mut seen = HashSet::new();
    while let Some((id, inputs)) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        match module.node(id) {
            Node::Ref(reference) => {
                if let Some((_, ty)) = inputs.iter().find(|(target, _)| target == reference) {
                    seeds.push((id, ty.clone()));
                    if reference.ns == RefNs::SelfMod
                        && let Some(binding) = module.binding_by_name(reference.name)
                    {
                        seeds.push((module.binding(binding).rhs, ty.clone()));
                    }
                }
            }
            Node::Call(call) if call.is_reification() => {
                let inner = match &call.inputs {
                    Some(Inputs::Spec(entries)) => entries.as_ref(),
                    _ => module.auto_inputs_of(id).unwrap_or_default(),
                };
                let inputs: Vec<_> = inputs
                    .into_iter()
                    .filter(|(r, _)| !inner.iter().any(|(_, target)| r == target))
                    .collect();
                module.for_each_child(id, |child| pending.push((child, inputs.clone())));
            }
            _ => module.for_each_child(id, |child| pending.push((child, inputs.clone()))),
        }
    }
    let (inferred, _) = flatppl_infer::infer_expression(module, body, &seeds);
    for (id, ty) in inferred {
        if id.index() >= first {
            module.set_type(id, ty);
        }
    }
    let body = walk(module, body, memo);
    let callee = graph::resolve_ref(module, callee).0;
    let Node::Call(mut function) = module.node(callee).clone() else {
        return None;
    };
    function.args[0] = body;
    let function = module.alloc(Node::Call(function));
    if let Some(inputs) = module.auto_inputs_of(callee).map(<[_]>::to_vec) {
        module.set_auto_inputs(function, inputs.into());
    }
    copy_annotations(module, callee, function);
    let value = module.alloc(Node::Call(flatppl_core::Call {
        head: CallHead::User(function),
        ..call
    }));
    copy_annotations(module, node, value);
    Some(value)
}

pub(crate) fn clone_body(
    module: &mut Module,
    node: NodeId,
    memo: &mut HashMap<NodeId, NodeId>,
) -> NodeId {
    if let Some(&value) = memo.get(&node) {
        return value;
    }
    let value = match module.node(node) {
        Node::Call(_) => {
            let children = module.node(node).children();
            let children: Vec<_> = children
                .iter()
                .map(|&id| clone_body(module, id, memo))
                .collect();
            graph::rebuild_with_children(module, node, &children)
        }
        Node::Ref(_) => module.alloc(module.node(node).clone()),
        _ => node,
    };
    copy_annotations(module, node, value);
    memo.insert(node, value);
    value
}

fn copy_annotations(module: &mut Module, source: NodeId, target: NodeId) {
    if let Some(ty) = module.type_of(source).cloned() {
        module.set_type(target, ty);
    }
    if let Some(phase) = module.phase_of(source) {
        module.set_phase(target, phase);
    }
    if let Some(member) = module.member_ref_of(source) {
        module.set_member(target, member);
    }
}
