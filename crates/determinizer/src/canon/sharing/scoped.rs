//! Distribute a map over shared cell computations without cloning its body.
//!
//! For `f.(xs)`, a repeated array `g(x)` becomes a named `g.(xs)` argument
//! of the final map. Each argument retains the original batch shape, including
//! empty axes. This handles one collection input. General multi-input maps
//! need a shape join before a computation can move outside their cell scope.

use flatppl_core::BuiltinId;
use std::collections::{HashMap, HashSet};

use flatppl_core::{Call, CallHead, Inputs, Module, Node, NodeId, Ref, RefNs, Symbol, Type};

use crate::{density::resolve_ref, driver::rebuild_with_children, kernel};

struct Input {
    label: Symbol,
    reference: Ref,
    values: NodeId,
}

/// Preserve sharing inside a callback without introducing a top-level
/// binding for a free local. An ordinary call binds a shared value once.
/// Its other live arguments cross the new lexical boundary explicitly.
pub(super) fn share_locals(m: &mut Module, broadcast: NodeId) -> Option<NodeId> {
    // Only factor the element function of this map. Other consumers of a
    // callback (e.g. a scan carrying a joint state) can project its fields
    // separately, re-evaluating the whole call for each field.
    let map = flatppl_core::graph::expect_call(m, broadcast, BuiltinId::Broadcast)?;
    let id = *map.args.first()?;
    let call = flatppl_core::graph::expect_call(m, id, BuiltinId::Functionof)?;
    let Some(Inputs::Spec(params)) = &call.inputs else {
        return None;
    };
    if !params.iter().all(|(_, r)| r.ns == RefNs::Local) {
        return None;
    }
    let root = *call.args.first()?;
    let (order, uses) = cell_graph(m, root);
    // Keep nested arrays visible to lift_broadcast. Small cells already
    // print cheaply, while introducing calls there can multiply the work
    // of later inlining and differentiation passes. Use the same expansion
    // budget as the source derivative writer. Count paths, not unique nodes.
    const EXPANDED_BODY_LIMIT: usize = 4096;
    let mut expanded = HashMap::new();
    for &node in &order {
        if super::is_numeric_broadcast(m, node) {
            return None;
        }
        let cost = cell_children(m, node)
            .iter()
            .fold(1usize, |n, c| n.saturating_add(expanded[c]));
        expanded.insert(node, cost);
    }
    if expanded[&root] <= EXPANDED_BODY_LIMIT {
        return None;
    }
    let locals: HashMap<_, _> = order
        .iter()
        .filter_map(|&node| match m.node(node) {
            Node::Ref(r) if r.ns == RefNs::Local => Some((r.name, node)),
            _ => None,
        })
        .collect();
    let mut scope: Vec<_> = params
        .iter()
        .filter_map(|&(label, reference)| {
            let values = *locals.get(&reference.name)?;
            Some(Input {
                label,
                reference,
                values,
            })
        })
        .collect();
    let outer = scope.len();
    let mut serial = outer;
    let mut mapped = HashMap::new();
    let mut sizes = HashMap::new();
    let mut calls = HashSet::new();
    let mut defs: Vec<Vec<(usize, NodeId)>> = Vec::new();
    let mut levels = HashMap::new();
    for node in order {
        let children = cell_children(m, node);
        let level = children.iter().map(|c| levels[c]).max().unwrap_or(0);
        let size = children
            .iter()
            .fold(1usize, |n, c| n.saturating_add(sizes[c]));
        let args: Vec<_> = children.iter().map(|c| mapped[c]).collect();
        let rhs = if children == args {
            node
        } else {
            rebuild_with_children(m, node, &args)
        };
        // Compare duplicated nodes with the price of passing the inputs
        // through a call. Never move a reduction out of its axis scope.
        let saved = (uses[&node] - 1).saturating_mul(size - 1);
        // A qualified or user call anywhere in the duplicated subtree
        // can expand into a large computation even with one argument.
        let has_call = matches!(m.node(node), Node::Call(c) if matches!(c.head, CallHead::User(_)))
            || children.iter().any(|c| calls.contains(c));
        if uses[&node] > 1
            && matches!(m.node(node), Node::Call(_))
            && (has_call || saved > 2 * (outer + 1))
            && !super::has_free_axis(m, rhs)
        {
            let (label, reference) = loop {
                let i = serial;
                serial += 1;
                let label = m.intern(&format!("v{i}"));
                let name = m.intern(&format!("_v{i}_"));
                if !locals.contains_key(&name)
                    && m.binding_by_name(label).is_none()
                    && scope.iter().all(|i| i.label != label)
                {
                    break (
                        label,
                        Ref {
                            ns: RefNs::Local,
                            name,
                        },
                    );
                }
            };
            let values = m.alloc(Node::Ref(reference));
            scope.push(Input {
                label,
                reference,
                values,
            });
            if level == defs.len() {
                defs.push(Vec::new());
            }
            defs[level].push((scope.len() - 1, rhs));
            levels.insert(node, level + 1);
            mapped.insert(node, values);
            sizes.insert(node, 1);
        } else {
            if has_call {
                calls.insert(node);
            }
            levels.insert(node, level);
            mapped.insert(node, rhs);
            sizes.insert(node, size);
        }
    }
    if defs.is_empty() {
        return None;
    }
    let mut body = mapped[&root];
    // Independent terms belong in the same call. Nest only dependencies,
    // since each nested call requires another contextual inference pass.
    for group in defs.into_iter().rev() {
        for (index, rhs) in group {
            scope[index].values = rhs;
        }
        body = apply_cell(m, body, &scope, false)?;
    }
    let mut args = m.node(broadcast).children();
    args[0] = rebuild_with_children(m, id, &[body]);
    Some(rebuild_with_children(m, broadcast, &args))
}

pub(super) fn lift_broadcast(m: &mut Module, id: NodeId) -> Option<NodeId> {
    let Node::Call(call) = m.node(id) else {
        return None;
    };
    if !matches!(call.head, CallHead::Builtin(BuiltinId::Broadcast))
        || call.args.len() != 2
        || !call.named.is_empty()
    {
        return None;
    }
    let function = kernel::resolve_reified(m, call.args[0])?;
    if function.auto || function.inputs.len() != 1 {
        return None;
    }
    let values = call.args[1];
    let (resolved, _) = resolve_ref(m, values);
    if !matches!(
        m.type_of(values).or_else(|| m.type_of(resolved)),
        Some(Type::Array { .. })
    ) || kernel::has_free_local(m, values)
        || super::has_free_axis(m, values)
    {
        return None;
    }
    let (label, reference) = function.inputs[0];
    let mut inputs = vec![Input {
        label,
        reference,
        values,
    }];
    let (order, uses) = cell_graph(m, function.body);
    let mut mapped = HashMap::new();
    let mut changed = false;
    for id in order {
        // A nested reification owns its scope. Its actual arguments remain
        // visible in this cell, but its body must not acquire outer locals.
        let children = cell_children(m, id);
        let replacements: Vec<_> = children.iter().map(|c| mapped[c]).collect();
        let rhs = if children == replacements {
            id
        } else {
            rebuild_with_children(m, id, &replacements)
        };
        let replacement =
            if uses[&id] > 1 && super::is_numeric_broadcast(m, id) && !super::has_free_axis(m, rhs)
            {
                if let Some(batch) = apply_cell(m, rhs, &inputs, true) {
                    let values = super::bind(m, batch, "__broadcast");
                    let (label, reference, local) = placeholder(m, m.type_of(id)?.clone(), &inputs);
                    inputs.push(Input {
                        label,
                        reference,
                        values,
                    });
                    changed = true;
                    local
                } else {
                    rhs
                }
            } else {
                rhs
            };
        mapped.insert(id, replacement);
    }
    changed
        .then(|| apply_cell(m, mapped[&function.body], &inputs, true))
        .flatten()
}

fn cell_children(m: &Module, id: NodeId) -> Vec<NodeId> {
    match m.node(id) {
        Node::Call(c) if c.is_reification() => Vec::new(),
        node => node.children(),
    }
}

fn cell_graph(m: &Module, root: NodeId) -> (Vec<NodeId>, HashMap<NodeId, usize>) {
    let mut order = Vec::new();
    let mut uses = HashMap::from([(root, 1)]);
    let mut seen = HashSet::new();
    let mut stack = vec![(root, false)];
    while let Some((id, finish)) = stack.pop() {
        if finish {
            order.push(id);
        } else if seen.insert(id) {
            stack.push((id, true));
            for child in cell_children(m, id) {
                *uses.entry(child).or_default() += 1;
                stack.push((child, false));
            }
        }
    }
    (order, uses)
}

/// For a broadcast all selected arguments are arrays with the same outer shape as `xs`.
/// Omitting an unused input therefore cannot change the broadcast domain.
fn apply_cell(m: &mut Module, body: NodeId, inputs: &[Input], broadcast: bool) -> Option<NodeId> {
    let (order, _) = cell_graph(m, body);
    let refs: Vec<_> = order
        .iter()
        .filter_map(|id| match m.node(*id) {
            Node::Ref(r) => Some(*r),
            _ => None,
        })
        .collect();
    let used: Vec<_> = inputs
        .iter()
        .filter(|input| refs.contains(&input.reference))
        .collect();
    if used.is_empty() {
        return None;
    }
    let head = CallHead::Builtin(flatppl_core::BuiltinId::Functionof);
    let function = m.alloc(Node::Call(Call {
        head,
        args: vec![body].into(),
        named: vec![].into(),
        inputs: Some(Inputs::Spec(
            used.iter().map(|i| (i.label, i.reference)).collect(),
        )),
    }));
    if kernel::has_free_local(m, function) {
        return None;
    }
    let head = if broadcast {
        CallHead::Builtin(BuiltinId::Broadcast)
    } else {
        CallHead::User(function)
    };
    let args = broadcast
        .then_some(function)
        .into_iter()
        .chain(used.iter().map(|i| i.values))
        .collect();
    Some(m.alloc(Node::Call(Call {
        head,
        args,
        named: vec![].into(),
        inputs: None,
    })))
}

fn placeholder(m: &mut Module, ty: Type, inputs: &[Input]) -> (Symbol, Ref, NodeId) {
    use flatppl_core::Idx;
    let used: HashSet<_> = (0..m.node_count())
        .filter_map(|i| match m.node(NodeId::from_usize(i)) {
            Node::Ref(Ref {
                ns: RefNs::Local,
                name,
            }) => Some(*name),
            _ => None,
        })
        .collect();
    let mut serial = m.node_count();
    let (label, name) = loop {
        let name = m.intern(&format!("_shared_broadcast_{serial}_"));
        let label = m.intern(&format!("shared_broadcast_{serial}"));
        if !used.contains(&name) && inputs.iter().all(|i| i.label != label) {
            break (label, name);
        }
        serial += 1;
    };
    let reference = Ref {
        ns: RefNs::Local,
        name,
    };
    let local = m.alloc(Node::Ref(reference));
    m.set_type(local, ty);
    (label, reference, local)
}
