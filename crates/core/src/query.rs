//! The declared input boundary of a FlatPPL query.

use crate::{
    BindingId, CallHead, Idx, Inputs, Module, Node, NodeId, Ref, RefNs, Scalar, Symbol, Type,
};
use std::collections::HashSet;

/// A component that the query ABI binds to its own value.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub enum Component {
    Field(String),
    Index(usize),
}

/// Read a statically named record/table field or a fixed tuple index. Tensor
/// indexing is an operation on a value, not a path to an ABI component.
pub fn component(m: &Module, id: NodeId) -> Option<(NodeId, Component)> {
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    let head = c.head.bare_name(m)?;
    let [base, key] = *c.args else {
        return None;
    };
    if !c.named.is_empty() || c.inputs.is_some() {
        return None;
    }
    let part = match (m.type_of(base)?, m.node(key), head) {
        (
            Type::Record(_) | Type::Table { .. },
            Node::Lit(Scalar::Str(s)),
            "get" | "get0" | "get_field",
        ) => Component::Field(s.to_string()),
        (Type::Tuple(_), Node::Lit(Scalar::Int(i)), "get" | "get0" | "tuple_get") => {
            Component::Index(usize::try_from(i.checked_sub(i64::from(head == "get"))?).ok()?)
        }
        _ => return None,
    };
    Some((base, part))
}

/// Return whether this binding declares which values the caller supplies.
pub fn is_inputs_binding(m: &Module, bid: BindingId) -> bool {
    m.resolve(m.binding(bid).name) == "inputs"
}

/// Return every declared query input and every name on its alias chain. A promoted
/// input replaces the original value, including a fixed or derived right-hand side.
pub fn promoted_input_names(m: &Module) -> HashSet<Symbol> {
    let Some(inputs) = m.symbol("inputs").and_then(|name| m.binding_by_name(name)) else {
        return HashSet::new();
    };
    abi_tuple_elems(m, m.binding(inputs).rhs)
        .into_iter()
        .filter_map(|elem| match m.node(elem) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => Some(*name),
            _ => None,
        })
        .flat_map(|name| m.alias_chain(name))
        .collect()
}

/// Return every binding that a function or kernel lists as an input. A call
/// replaces its value inside that callable's body (spec §04 "Specifying
/// reification boundaries").
pub fn callable_input_names(m: &Module) -> HashSet<Symbol> {
    (0..m.node_count())
        .filter_map(|index| match m.node(Idx::from_usize(index)) {
            Node::Call(call) if call.is_reification() => match &call.inputs {
                Some(Inputs::Spec(entries)) => Some(entries),
                _ => None,
            },
            _ => None,
        })
        .flatten()
        .filter(|(_, target)| target.ns == RefNs::SelfMod)
        .map(|(_, target)| target.name)
        .collect()
}

fn abi_tuple_elems(m: &Module, rhs: NodeId) -> Vec<NodeId> {
    if let Node::Call(c) = m.node(rhs)
        && matches!(c.head, CallHead::Builtin(sym) if m.resolve(sym) == "tuple")
    {
        return c.args.to_vec();
    }
    vec![rhs]
}
