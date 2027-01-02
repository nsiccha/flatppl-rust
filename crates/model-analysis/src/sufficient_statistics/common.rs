//! Equality keys for fixed operands of independently written likelihood terms.

use flatppl_core::{BuiltinId, CallHead, Module, Node, NodeId, RefNs, Scalar, Symbol};
use std::collections::HashMap;

#[derive(Clone, Hash, PartialEq, Eq)]
enum Key {
    Name(Symbol),
    Constant(Symbol),
    Integer(i64),
    Real(u64),
    Boolean(bool),
    Call(BuiltinId, Vec<NodeId>),
}

/// Intern the children first. Matching is exact, including the sign of zero.
/// Keep input names distinct even when their default values agree. Scope,
/// field and draw identities stay opaque. No live expression is rewritten.
#[derive(Clone, Default)]
pub(super) struct CommonInputs {
    visited: HashMap<NodeId, NodeId>,
    first: HashMap<Key, NodeId>,
}

impl CommonInputs {
    pub fn representative(&mut self, m: &Module, id: NodeId) -> NodeId {
        if let Some(&known) = self.visited.get(&id) {
            return known;
        }
        let key = match m.node(id) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => Key::Name(r.name),
            Node::Const(sym) => Key::Constant(*sym),
            Node::Lit(Scalar::Int(i)) => Key::Integer(*i),
            Node::Lit(Scalar::Real(x)) => Key::Real(x.to_bits()),
            Node::Lit(Scalar::Bool(b)) => Key::Boolean(*b),
            Node::Call(call)
                if let CallHead::Builtin(head) = call.head
                    && call.inputs.is_none()
                    && call.named.is_empty()
                    && !matches!(
                        head,
                        BuiltinId::Draw
                            | BuiltinId::Elementof
                            | BuiltinId::BuiltinSample
                            | BuiltinId::External
                    )
                    && !m.is_guarded_likelihood(id)
                    && !m.is_sample_result(id) =>
            {
                // A fixed literal column can contain millions of cells. Its
                // binding already provides a key without copying that data.
                if head == BuiltinId::Vector
                    && call.args.iter().all(|&a| matches!(m.node(a), Node::Lit(_)))
                {
                    return id;
                }
                Key::Call(
                    head,
                    call.args
                        .iter()
                        .map(|&x| self.representative(m, x))
                        .collect(),
                )
            }
            _ => return id,
        };
        let first = *self.first.entry(key).or_insert(id);
        self.visited.insert(id, first);
        first
    }
}
