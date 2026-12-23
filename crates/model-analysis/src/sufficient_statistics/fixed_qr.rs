//! Move fixed QR results across the existing preparation boundary.

use super::{PREFIX, bind_summary, binding, operation, resolve, summary_set};
use flatppl_core::{
    BuiltinId, CallHead, Dim, Idx, Module, Node, NodeId, Phase, RefNs, Symbol, Type, graph, query,
};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Default)]
struct Dependencies {
    qr: bool,
    input: bool,
}

struct Cut<'a> {
    inputs: &'a HashSet<Symbol>,
    dependencies: Vec<Option<Dependencies>>,
    rewritten: HashMap<NodeId, NodeId>,
    summaries: HashSet<Symbol>,
    serial: usize,
}

// A callable, conditional, empty broadcast or projection can leave a producer unused.
fn evaluates_operands(m: &Module, id: NodeId) -> bool {
    let Some((op, _)) = operation(m, id) else {
        return false;
    };
    if graph::expect_call(m, id, BuiltinId::Broadcast).is_some()
        && !matches!(m.type_of(id), Some(Type::Array { shape, .. })
            if shape.iter().all(|d| matches!(d, Dim::Static(n) if *n > 0)))
    {
        return false;
    }
    matches!(
        op,
        "add"
            | "sub"
            | "mul"
            | "divide"
            | "pow"
            | "neg"
            | "sum"
            | "exp"
            | "log"
            | "abs"
            | "sqrt"
            | "transpose"
            | "record"
            | "tuple"
            | "table"
            | "vector"
    )
}

impl Cut<'_> {
    fn selected_component(&self, m: &Module, id: NodeId) -> Option<NodeId> {
        let (base, part) = query::component(m, id)?;
        let Node::Call(call) = m.node(resolve(m, base, self.inputs)) else {
            return None;
        };
        match (call.head, part) {
            (
                CallHead::Builtin(BuiltinId::Record | BuiltinId::Table),
                query::Component::Field(name),
            ) => call
                .named
                .iter()
                .find(|field| m.resolve(field.name) == name)
                .map(|field| field.value),
            (CallHead::Builtin(BuiltinId::Tuple), query::Component::Index(index)) => {
                call.args.get(index).copied()
            }
            _ => None,
        }
    }

    fn dependencies(&mut self, m: &Module, id: NodeId) -> Dependencies {
        if let Some(result) = self.dependencies[id.index()] {
            return result;
        }
        let mut result = Dependencies::default();
        match m.node(id) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => {
                if self.inputs.contains(&r.name) {
                    result.input = true;
                } else if let Some(bid) = m.binding_by_name(r.name) {
                    let b = m.binding(bid);
                    if b.synthetic && m.resolve(b.name).starts_with(PREFIX) {
                        result.input = true;
                    } else {
                        result = self.dependencies(m, b.rhs);
                    }
                }
            }
            Node::Call(_) if let Some(selected) = self.selected_component(m, id) => {
                result = self.dependencies(m, selected);
            }
            Node::Call(call) => {
                result.qr = call.head == CallHead::Builtin(BuiltinId::Qr);
                m.for_each_child(id, |child| {
                    let child = self.dependencies(m, child);
                    result.qr |= child.qr;
                    result.input |= child.input;
                });
                if matches!(
                    call.head,
                    CallHead::Builtin(
                        BuiltinId::Lengthof
                            | BuiltinId::Sizeof
                            | BuiltinId::Indicesof
                            | BuiltinId::Indicesof0
                    )
                ) {
                    result.qr = false;
                }
            }
            _ => {}
        }
        self.dependencies[id.index()] = Some(result);
        result
    }

    fn rewrite(&mut self, m: &mut Module, id: NodeId) -> NodeId {
        if let Some(&result) = self.rewritten.get(&id) {
            return result;
        }
        let deps = self.dependencies(m, id);
        if !deps.qr {
            return id;
        }
        let exportable = !deps.input
            && matches!(m.node(id), Node::Call(_))
            && m.phase_of(id) == Some(Phase::Fixed)
            && m.type_of(id)
                .cloned()
                .is_some_and(|ty| summary_set(m, &ty).is_some());
        let result = match m.node(id) {
            // Rewrite this use. Another use of the same binding can belong to
            // a callable with its own inputs or to an untaken branch.
            Node::Ref(r) if r.ns == RefNs::SelfMod => {
                let rhs = m.binding(m.binding_by_name(r.name).unwrap()).rhs;
                let result = self.rewrite(m, rhs);
                if result == rhs { id } else { result }
            }
            Node::Call(_) if exportable => {
                let (name, reference) = bind_summary(m, id, &mut self.serial);
                self.summaries.insert(name);
                reference
            }
            Node::Call(_) if let Some(selected) = self.selected_component(m, id) => {
                let result = self.rewrite(m, selected);
                if result == selected { id } else { result }
            }
            Node::Call(call)
                if call.inputs.is_none()
                    && !m.is_guarded_likelihood(id)
                    && !m.is_sample_result(id)
                    && evaluates_operands(m, id) =>
            {
                let children = m.node(id).children();
                let updated: Vec<_> = children.iter().map(|&n| self.rewrite(m, n)).collect();
                if updated == children {
                    id
                } else {
                    graph::rebuild_with_children(m, id, &updated)
                }
            }
            _ => id,
        };
        self.rewritten.insert(id, result);
        result
    }
}

pub(super) fn prepare(m: &mut Module, inputs: &HashSet<Symbol>) -> HashSet<Symbol> {
    if !(0..m.node_count())
        .any(|i| graph::expect_call(m, NodeId::from_usize(i), BuiltinId::Qr).is_some())
    {
        return HashSet::new();
    }
    let output = binding(m, "outputs").expect("preparation requires an output");
    let mut cut = Cut {
        inputs,
        dependencies: vec![None; m.node_count()],
        rewritten: HashMap::new(),
        summaries: HashSet::new(),
        serial: 0,
    };
    let rewritten = cut.rewrite(m, output);
    if rewritten != output {
        let name = m.intern("outputs");
        m.set_binding_rhs(m.binding_by_name(name).unwrap(), rewritten);
    }
    cut.summaries
}
