//! Pass 3: resolve statically-known structural projections — `get(record/table, k)`
//! and `get0(vector, i)` over literal constructors.
//!
//! Density lowering routinely builds a `get`/`get0` accessor onto a container
//! it cannot read field-wise from the node at build time (§04 auto-splat onto
//! an opaque multi-output call; `joint`'s positional `get0(v, i)` onto the
//! score variate). Once Pass 2 (`inline_user_calls`) beta-reduces the opaque
//! call away, or when the container was always a literal `vector`/`record`
//! constructor (a literal-variate score), the accessor's container becomes
//! statically known — the projection can be resolved to the element directly
//! rather than left for a consuming engine to evaluate. Dynamic containers
//! (a promoted input, a still-opaque call, a computed index) are left untouched:
//! refuse-free, matching every other canon pass.

use flatppl_core::BuiltinId;
use std::collections::HashSet;

use flatppl_core::{CallHead, Idx, Module, NamedKind, Node, NodeId, Ref, RefNs, Scalar, Symbol};

use crate::driver::rebuild_with_children;

pub(crate) fn flatten_structural(m: &mut Module) -> bool {
    let promoted = super::promoted_input_names(m);
    let mut changed = false;
    let pairs: Vec<(flatppl_core::BindingId, NodeId)> =
        m.bindings().map(|(bid, b)| (bid, b.rhs)).collect();
    // Projection preserves constructor children and their identity. Reuse mapped
    // results across roots, but keep whole-node replacements as
    // leaves: their children belong to the next canonicalization sweep.
    let mut mapped = vec![None; m.node_count()];
    let mut pending = Vec::new();
    for (bid, root) in pairs {
        pending.push((root, false));
        while let Some((id, ready)) = pending.pop() {
            if mapped[id.index()].is_some() {
                continue;
            }
            if ready {
                let children = m.node(id).children();
                let replacements: Vec<_> = children
                    .iter()
                    .map(|child| mapped[child.index()].expect("children precede parents"))
                    .collect();
                mapped[id.index()] = Some(if replacements == children {
                    id
                } else {
                    rebuild_with_children(m, id, &replacements)
                });
            } else if let Some(replacement) = project(m, id, &promoted)
                .or_else(|| project_packed(m, id, &promoted))
                .or_else(|| project_slice_element(m, id, &promoted))
            {
                mapped[id.index()] = Some(replacement);
            } else {
                pending.push((id, true));
                pending.extend(
                    m.node(id)
                        .children()
                        .into_iter()
                        .rev()
                        .map(|id| (id, false)),
                );
            }
        }
        let new = mapped[root.index()].expect("binding root visited");
        if new != root {
            m.set_binding_rhs(bid, new);
            changed = true;
        }
    }
    changed
}

/// `get(record/table(%field k v ...), "k") -> v`; `get0(vector(e0, e1, ...), i) -> ei`
/// for a literal `i`. Returns an EXISTING child NodeId (no alloc needed), so the
/// `&Module` signature suffices. Dynamic index/field → None.
pub(crate) fn project(m: &Module, id: NodeId, promoted: &HashSet<Symbol>) -> Option<NodeId> {
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    match m.resolve(sym) {
        "get" if c.args.len() == 2 => {
            let (container, key) = (c.args[0], c.args[1]);
            if let Node::Lit(Scalar::Int(index)) = m.node(key) {
                let container = authored_container(m, container, promoted);
                let vector = expect_builtin(m, container, "vector")?;
                return usize::try_from(index.checked_sub(1)?)
                    .ok()
                    .and_then(|index| vector.args.get(index))
                    .copied();
            }
            let Node::Lit(Scalar::Str(field)) = m.node(key) else {
                return None;
            };
            let container = authored_container(m, container, promoted);
            let rec = expect_builtin(m, container, "record")
                .or_else(|| expect_builtin(m, container, "table"))?;
            rec.named
                .iter()
                .find(|na| na.kind == NamedKind::Field && m.resolve(na.name) == &**field)
                .map(|na| na.value)
        }
        "get0" if c.args.len() == 2 => {
            let (container, idx) = (c.args[0], c.args[1]);
            let Node::Lit(Scalar::Int(i)) = m.node(idx) else {
                return None;
            };
            let container = authored_container(m, container, promoted);
            let vec = expect_builtin(m, container, "vector")?;
            usize::try_from(*i)
                .ok()
                .and_then(|i| vec.args.get(i))
                .copied()
        }
        _ => None,
    }
}

/// `get` (1-based) or `get0` of a packed vector at a literal index: the element
/// as a new literal, as [`project`] gives the element of the `vector` call,
/// through the same alias chain.
fn project_packed(m: &mut Module, id: NodeId, promoted: &HashSet<Symbol>) -> Option<NodeId> {
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    if !matches!(sym, BuiltinId::Get | BuiltinId::Get0) || c.args.len() != 2 {
        return None;
    }
    let (container, idx) = (c.args[0], c.args[1]);
    let Node::Lit(Scalar::Int(index)) = m.node(idx) else {
        return None;
    };
    let index = index.checked_sub(i64::from(sym == BuiltinId::Get))?;
    let container = authored_container(m, container, promoted);
    if !matches!(m.node(container), Node::Packed(_)) {
        return None;
    }
    m.vector_element(container, usize::try_from(index).ok()?)
}

/// An element read of a slice composes the indices: `get0(get0(x, I), j) -> get0(x, I[j])`,
/// with either base on either read, for a statically known index vector `I` (a literal
/// vector, or `indicesof`/`indicesof0` of a fixed-length vector) and a literal in-bounds
/// `j`. Allocates the direct read, so it is a leaf for this sweep.
fn project_slice_element(m: &mut Module, id: NodeId, promoted: &HashSet<Symbol>) -> Option<NodeId> {
    let (outer, [slice, position]) = index_read(m, id)?;
    let Node::Lit(Scalar::Int(position)) = m.node(position) else {
        return None;
    };
    let position = usize::try_from(position - outer).ok()?;
    let slice = authored_container(m, slice, promoted);
    let (inner, [vector, indices]) = index_read(m, slice)?;
    let index = index_vector_cell(m, authored_container(m, indices, promoted), position)?;
    let op = if inner == 0 {
        BuiltinId::Get0
    } else {
        BuiltinId::Get
    };
    let index = m.alloc(Node::Lit(Scalar::Int(index)));
    Some(flatppl_core::graph::call(m, op, &[vector, index]))
}

/// The base and the two arguments of a one-selector `get` (1) or `get0` (0).
fn index_read(m: &Module, id: NodeId) -> Option<(i64, [NodeId; 2])> {
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    let base = match c.head {
        CallHead::Builtin(BuiltinId::Get) => 1,
        CallHead::Builtin(BuiltinId::Get0) => 0,
        _ => return None,
    };
    let [container, selector] = *c.args else {
        return None;
    };
    c.named.is_empty().then_some((base, [container, selector]))
}

/// Cell `position` (from 0) of a statically known integer index vector.
fn index_vector_cell(m: &Module, indices: NodeId, position: usize) -> Option<i64> {
    if let Node::Packed(flatppl_core::Packed::Int(cells)) = m.node(indices) {
        return cells.get(position).copied();
    }
    let Node::Call(c) = m.node(indices) else {
        return None;
    };
    match c.head {
        CallHead::Builtin(BuiltinId::Vector) => match m.node(*c.args.get(position)?) {
            Node::Lit(Scalar::Int(index)) => Some(*index),
            _ => None,
        },
        CallHead::Builtin(op @ (BuiltinId::Indicesof | BuiltinId::Indicesof0)) => {
            let [value] = *c.args else {
                return None;
            };
            (position < static_length(m, value)?)
                .then(|| position as i64 + i64::from(op == BuiltinId::Indicesof))
        }
        _ => None,
    }
}

/// The length of a vector with one static axis.
fn static_length(m: &Module, value: NodeId) -> Option<usize> {
    if let Some(flatppl_core::Type::Array { shape, .. }) = m.type_of(value)
        && let [flatppl_core::Dim::Static(len)] = **shape
    {
        return usize::try_from(len).ok();
    }
    let zeros = expect_builtin(m, value, "zeros")?;
    let [count] = *zeros.args else {
        return None;
    };
    match m.node(count) {
        Node::Lit(Scalar::Int(count)) => usize::try_from(*count).ok(),
        _ => None,
    }
}

/// Resolve a compile-time object tuple without changing canonical RNG tuple
/// projections, whose shared constructor carries sampling provenance.
pub(crate) fn project_tuple(m: &Module, id: NodeId, promoted: &HashSet<Symbol>) -> Option<NodeId> {
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    if !matches!(sym, BuiltinId::Get | BuiltinId::Get0) || c.args.len() != 2 {
        return None;
    }
    let Node::Lit(Scalar::Int(index)) = m.node(c.args[1]) else {
        return None;
    };
    let container = authored_container(m, c.args[0], promoted);
    let tuple = expect_builtin(m, container, "tuple")?;
    let base = i64::from(sym == BuiltinId::Get);
    usize::try_from(index - base)
        .ok()
        .and_then(|i| tuple.args.get(i))
        .copied()
}

/// Follow a bare-name alias chain to the authored container. A declared input
/// overrides its authored constructor at runtime, so the chain stops there.
pub(crate) fn authored_container(
    m: &Module,
    mut container: NodeId,
    promoted: &HashSet<Symbol>,
) -> NodeId {
    for _ in 0..m.binding_count() {
        let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(container)
        else {
            break;
        };
        if promoted.contains(name) {
            break;
        }
        let Some(binding) = m.binding_by_name(*name) else {
            break;
        };
        container = m.binding(binding).rhs;
    }
    container
}

fn expect_builtin<'a>(m: &'a Module, id: NodeId, name: &str) -> Option<&'a flatppl_core::Call> {
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    let CallHead::Builtin(s) = c.head else {
        return None;
    };
    (m.resolve(s) == name).then_some(c)
}
