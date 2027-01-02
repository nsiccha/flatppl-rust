//! Preserve shared tensor broadcasts when serializing the lowered DAG as a tree.
//! Run after function reduction: naming intermediates earlier can hide parameter
//! occurrences from the syntactic beta reducer.

use std::collections::{HashMap, HashSet};

use flatppl_core::{
    Binding, BuiltinId, CallHead, Idx, Module, Node, NodeId, Ref, RefNs, Symbol, Type, graph,
};

mod scoped;

/// Materialize each repeated numeric broadcast once. This deliberately leaves
/// ABI declarations and structural records alone. Cell-local work moves only
/// through a scope-preserving broadcast over the original collection.
pub(super) fn share_broadcasts(m: &mut Module, lift_scopes: bool) -> bool {
    let bindings: Vec<_> = m
        .bindings()
        .filter(|(bid, _)| !super::is_reserved_abi_binding(m, *bid))
        .map(|(bid, b)| (bid, b.rhs))
        .collect();
    let mut uses = vec![0usize; m.node_count()];
    let mut seen = vec![false; m.node_count()];
    let mut order = Vec::new();
    let mut stack = Vec::new();
    for &(_, root) in &bindings {
        uses[root.index()] += 1;
        stack.push((root, false));
    }
    while let Some((id, finish)) = stack.pop() {
        if finish {
            order.push(id);
        } else if !seen[id.index()] {
            seen[id.index()] = true;
            stack.push((id, true));
            m.for_each_child(id, |child| {
                uses[child.index()] += 1;
                stack.push((child, false));
            });
        }
    }

    let closed = lift_scopes.then(|| closed_numeric_candidates(m, &order));
    let mut integral_free = HashSet::new();
    let mut mapped: Vec<Option<NodeId>> = vec![None; m.node_count()];
    let mut changed = false;
    for id in order {
        let children = m.node(id).children();
        let replacements: Vec<_> = children
            .iter()
            .map(|child| mapped[child.index()].expect("children precede parents"))
            .collect();
        let mut rhs = if children == replacements {
            id
        } else {
            crate::driver::rebuild_with_children(m, id, &replacements)
        };
        if lift_scopes
            && is_numeric_broadcast(m, id)
            && !contains_integral(m, rhs, &mut integral_free)
            && let Some(lifted) =
                scoped::lift_broadcast(m, rhs).or_else(|| scoped::share_locals(m, rhs))
        {
            changed = true;
            rhs = lifted;
        }
        let replacement =
            if uses[id.index()] > 1 && closed.as_ref().is_some_and(|nodes| nodes[id.index()]) {
                changed = true;
                bind(m, rhs, "__shared")
            } else if uses[id.index()] > 1
                && is_numeric_broadcast(m, id)
                && !crate::kernel::has_free_local(m, rhs)
                && !has_free_axis(m, rhs)
                && !contains_integral(m, rhs, &mut integral_free)
            {
                changed = true;
                bind(m, rhs, "__broadcast")
            } else {
                rhs
            };
        mapped[id.index()] = Some(replacement);
    }
    if changed {
        for (bid, rhs) in bindings {
            m.set_binding_rhs(bid, mapped[rhs.index()].expect("binding root visited"));
        }
    }
    changed
}

/// Name closed numeric expressions and shared scan histories at the serialization
/// boundary. Descendants of a callable or quadrature binder stay in place.
fn closed_numeric_candidates(m: &Module, order: &[NodeId]) -> Vec<bool> {
    let is_binder = |id| match m.node(id) {
        Node::Call(call) => {
            call.is_reification()
                || matches!(call.head, CallHead::Builtin(h)
                    if matches!(h, BuiltinId::LogIntegral | BuiltinId::MassIntegral))
        }
        _ => false,
    };
    let mut fenced = vec![false; m.node_count()];
    for &id in order.iter().rev() {
        if fenced[id.index()] || is_binder(id) {
            m.for_each_child(id, |child| fenced[child.index()] = true);
        }
    }
    let mut open = vec![false; m.node_count()];
    let mut free_axis = vec![false; m.node_count()];
    let mut free_locals: Vec<Vec<Symbol>> = vec![Vec::new(); m.node_count()];
    let mut candidates = vec![false; m.node_count()];
    for &id in order {
        let integral = matches!(m.node(id), Node::Call(call)
            if matches!(call.head, CallHead::Builtin(h)
                if matches!(h, BuiltinId::LogIntegral | BuiltinId::MassIntegral)));
        let mut lexical = integral
            || matches!(m.node(id), Node::Call(call)
                if matches!(call.head, CallHead::Builtin(h)
                    if matches!(h, BuiltinId::Elementof | BuiltinId::External | BuiltinId::LoadData | BuiltinId::IntegrationPoint)));
        let mut axis = matches!(m.node(id), Node::Axis(_));
        let mut locals = match m.node(id) {
            Node::Ref(Ref {
                ns: RefNs::Local,
                name,
            }) => vec![*name],
            _ => Vec::new(),
        };
        m.for_each_child(id, |child| {
            lexical |= open[child.index()];
            axis |= free_axis[child.index()];
            for name in &free_locals[child.index()] {
                if !locals.contains(name) {
                    locals.push(*name);
                }
            }
        });
        // A reification binds its declared placeholders, so a closed callable
        // means the same value wherever it occurs.
        let declared = crate::kernel::declared_locals(m, id);
        locals.retain(|name| !declared.contains(name));
        open[id.index()] = lexical;
        let lexical = lexical || !locals.is_empty();
        free_locals[id.index()] = locals;
        free_axis[id.index()] = axis && !binds_axes(m, id);
        candidates[id.index()] = !lexical
            && !free_axis[id.index()]
            && !fenced[id.index()]
            && matches!(m.node(id), Node::Call(_))
            && match m.type_of(id) {
                Some(Type::Scalar(_)) => true,
                Some(Type::Array { elem, .. }) => matches!(elem.as_ref(), Type::Scalar(_)),
                Some(Type::Table { .. } | Type::Tuple(_)) => {
                    graph::expect_call(m, id, BuiltinId::Scan).is_some()
                }
                _ => false,
            };
    }
    candidates
}

fn is_numeric_broadcast(m: &Module, id: NodeId) -> bool {
    matches!(m.node(id), Node::Call(c)
        if matches!(c.head, CallHead::Builtin(BuiltinId::Broadcast)))
        && matches!(m.type_of(id), Some(Type::Array { elem, .. })
            if matches!(elem.as_ref(), Type::Scalar(_)))
}

fn bind(m: &mut Module, rhs: NodeId, prefix: &str) -> NodeId {
    let mut suffix = m.binding_count();
    let name = loop {
        let name = m.intern(&format!("{prefix}_{suffix}"));
        if m.binding_by_name(name).is_none() {
            break name;
        }
        suffix += 1;
    };
    m.add_binding(Binding {
        name,
        rhs,
        doc: None,
        public: false,
        synthetic: true,
    });
    m.alloc(Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }))
}

/// An aggregation binds every axis in its subtree: its output axes, and the
/// body axes it reduces over. A nested aggregation owns the axes of its own body.
fn binds_axes(m: &Module, id: NodeId) -> bool {
    matches!(m.node(id), Node::Call(c)
        if matches!(c.head, CallHead::Builtin(BuiltinId::Aggregate | BuiltinId::Metricsum)))
}

/// Whether `root` reads an axis that no aggregation inside `root` binds. Such a
/// node means a different value in each cell of the enclosing aggregation, so it
/// must stay in that aggregation's body.
fn has_free_axis(m: &Module, root: NodeId) -> bool {
    let mut free: HashMap<NodeId, bool> = HashMap::new();
    let mut seen = HashSet::new();
    let mut stack = vec![(root, false)];
    while let Some((id, finish)) = stack.pop() {
        if finish {
            let value = matches!(m.node(id), Node::Axis(_))
                || m.node(id).children().iter().any(|child| free[child]);
            free.insert(id, value);
        } else if seen.insert(id) {
            if binds_axes(m, id) {
                free.insert(id, false);
                continue;
            }
            stack.push((id, true));
            m.for_each_child(id, |child| stack.push((child, false)));
        }
    }
    free[&root]
}

fn contains_integral(m: &Module, root: NodeId, integral_free: &mut HashSet<NodeId>) -> bool {
    let mut pending = vec![root];
    while let Some(id) = pending.pop() {
        if !integral_free.insert(id) {
            continue;
        }
        if let Node::Call(c) = m.node(id)
            && matches!(c.head, CallHead::Builtin(h)
                if matches!(h, BuiltinId::LogIntegral | BuiltinId::MassIntegral | BuiltinId::IntegrationPoint))
        {
            // Only a completed search proves every visited node integral-free.
            // Discard the partial walk before testing the next broadcast.
            integral_free.clear();
            return true;
        }
        if let Node::Ref(r) = m.node(id)
            && r.ns == RefNs::SelfMod
            && let Some(binding) = m.binding_by_name(r.name)
        {
            pending.push(m.binding(binding).rhs);
        }
        m.for_each_child(id, |child| pending.push(child));
    }
    false
}

#[cfg(test)]
mod tests {
    use super::super::prepare_serialization;
    use flatppl_core::{Axis, BuiltinId, Node, graph};

    #[test]
    fn a_scan_history_is_computed_once_for_its_readers() {
        let mut m = flatppl_syntax::parse(
            "x = elementof(reals)\nstep(s, t) = (value = s.value + t,)\n\
             history = scan(step, (value = x,), [1.0, 2.0])\n\
             values = history.value\ninputs = x\noutputs = values",
        )
        .unwrap();
        let history = m
            .binding(m.binding_by_name(m.symbol("history").unwrap()).unwrap())
            .rhs;
        let values = m.binding_by_name(m.symbol("values").unwrap()).unwrap();
        let field = m.binding(values).rhs;
        let mut children = m.node(field).children();
        children[0] = history;
        let field = graph::rebuild_with_children(&mut m, field, &children);
        m.set_binding_rhs(values, field);
        assert!(flatppl_infer::infer(&mut m).is_empty());

        prepare_serialization(&mut m, None);

        let text = flatppl_syntax::print(&m);
        assert_eq!(text.matches("scan(").count(), 1, "{text}");
    }

    /// The aggregation binds `.i`, so the whole sum is closed and prints once.
    /// The shared cell `exp(a[.i])` reads `.i` free: a module-level name would
    /// take the axis out of its aggregation, so it stays in the body.
    #[test]
    fn a_shared_aggregation_is_named_but_its_free_axis_cell_stays_in_the_body() {
        let mut m =
            flatppl_syntax::parse("a = elementof(cartpow(reals, 3))\ninputs = a\noutputs = a")
                .unwrap();
        let outputs = m.intern("outputs");
        let outputs = m.binding_by_name(outputs).unwrap();
        let a = m.binding(outputs).rhs;
        let i = m.intern("i");
        let axis = m.alloc(Node::Axis(Axis {
            name: i,
            variance: None,
        }));
        let cell = graph::call(&mut m, BuiltinId::Get, &[a, axis]);
        let cell = graph::call(&mut m, BuiltinId::Exp, &[cell]);
        let body = graph::call(&mut m, BuiltinId::Mul, &[cell, cell]);
        let sum = m.intern("sum");
        let sum = m.alloc(Node::Const(sum));
        let output_axes = graph::call(&mut m, BuiltinId::Vector, &[]);
        let total = graph::call(&mut m, BuiltinId::Aggregate, &[sum, output_axes, body]);
        let value = graph::call(&mut m, BuiltinId::Add, &[total, total]);
        m.set_binding_rhs(outputs, value);
        assert!(flatppl_infer::infer(&mut m).is_empty());

        prepare_serialization(&mut m, None);

        let text = flatppl_syntax::print(&m);
        let named: Vec<_> = text
            .lines()
            .filter(|line| line.starts_with("__shared_"))
            .collect();
        assert_eq!(named.len(), 1, "{text}");
        assert!(
            named[0].ends_with("[] := exp(a[.i]) * exp(a[.i])"),
            "{text}"
        );
        assert_eq!(text.matches("exp(a[.i])").count(), 2, "{text}");
        let mut reparsed = flatppl_syntax::parse(&text).unwrap();
        let diagnostics = flatppl_infer::infer(&mut reparsed);
        assert!(diagnostics.is_empty(), "{diagnostics:?}\n{text}");
    }

    /// The spec does not say whether an inner aggregation can read an outer
    /// axis. This pins the reading every consumer uses: the inner aggregation
    /// binds every axis in its body, so `aggregate(sum, [], a[.i])` is closed
    /// even inside an outer aggregation over `.i`, and its shared copy is named.
    #[test]
    fn an_inner_aggregation_binds_an_axis_that_an_outer_one_also_names() {
        let mut m =
            flatppl_syntax::parse("a = elementof(cartpow(reals, 3))\ninputs = a\noutputs = a")
                .unwrap();
        let outputs = m.intern("outputs");
        let outputs = m.binding_by_name(outputs).unwrap();
        let a = m.binding(outputs).rhs;
        let i = m.intern("i");
        let axis = m.alloc(Node::Axis(Axis {
            name: i,
            variance: None,
        }));
        let cell = graph::call(&mut m, BuiltinId::Get, &[a, axis]);
        let sum = m.intern("sum");
        let sum = m.alloc(Node::Const(sum));
        let scalar = graph::call(&mut m, BuiltinId::Vector, &[]);
        let inner = graph::call(&mut m, BuiltinId::Aggregate, &[sum, scalar, cell]);
        let body = graph::call(&mut m, BuiltinId::Mul, &[cell, inner]);
        let vector = graph::call(&mut m, BuiltinId::Vector, &[axis]);
        let outer = graph::call(&mut m, BuiltinId::Aggregate, &[sum, vector, body]);
        let total = graph::call(&mut m, BuiltinId::Sum, &[outer]);
        let value = graph::call(&mut m, BuiltinId::Add, &[total, inner]);
        m.set_binding_rhs(outputs, value);
        assert!(flatppl_infer::infer(&mut m).is_empty());

        prepare_serialization(&mut m, None);

        let text = flatppl_syntax::print(&m);
        let named: Vec<_> = text
            .lines()
            .filter(|line| line.starts_with("__shared_"))
            .collect();
        assert_eq!(named.len(), 1, "{text}");
        assert!(named[0].ends_with("[] := a[.i]"), "{text}");
        let name = named[0].split('[').next().unwrap();
        assert_eq!(text.matches(name).count(), 3, "{text}");
        let mut reparsed = flatppl_syntax::parse(&text).unwrap();
        let diagnostics = flatppl_infer::infer(&mut reparsed);
        assert!(diagnostics.is_empty(), "{diagnostics:?}\n{text}");
    }

    /// A closed callable binds its own placeholder, so a shared expression that
    /// contains it is closed. Each read of `lanes` reaches the density as one
    /// node, and the printed text holds the callable body once.
    #[test]
    fn a_shared_expression_holding_a_closed_callable_is_named() {
        let source = "a = elementof(reals)\nb = elementof(reals)\n\
             lanes = (x -> exp(x) * 2.0).([a, b])\nsingles = lanes[[1, 2]]\n\
             m1 = fill(singles[1], 2)\nm2 = fill(singles[2], 2)\n\
             model = functionof(Normal.(cat(m1, m2), 1.0))\n\
             L = likelihoodof(model, [0.1, 0.2, 0.3, 0.4])\n\
             inputs = (a, b)\noutputs = logdensityof(L, record(a = a, b = b))";
        let mut m = flatppl_syntax::parse(source).unwrap();
        assert!(flatppl_infer::infer(&mut m).is_empty());
        let roots = [m.intern("inputs"), m.intern("outputs")];
        let mut m =
            crate::determinize_with_roots(&m, &flatppl_infer::ModuleBundle::new(), Some(&roots))
                .unwrap();

        prepare_serialization(&mut m, Some(&roots));

        let text = flatppl_syntax::print(&m);
        assert_eq!(text.matches("exp(x)").count(), 1, "{text}");
        let mut reparsed = flatppl_syntax::parse(&text).unwrap();
        let diagnostics = flatppl_infer::infer(&mut reparsed);
        assert!(diagnostics.is_empty(), "{diagnostics:?}\n{text}");
    }

    #[test]
    fn source_serialization_preserves_sharing_in_a_numeric_dag() {
        let mut module =
            flatppl_syntax::parse("x = elementof(reals)\ninputs = x\noutputs = x").unwrap();
        let name = module.intern("outputs");
        let output = module.binding_by_name(name).unwrap();
        let mut value = module.binding(output).rhs;
        for _ in 0..16 {
            value = graph::call(&mut module, BuiltinId::Add, &[value, value]);
        }
        module.set_binding_rhs(output, value);
        assert!(flatppl_infer::infer(&mut module).is_empty());

        prepare_serialization(&mut module, None);

        let text = flatppl_syntax::print(&module);
        assert!(text.len() < 2_048, "serialized size {}", text.len());
        let mut reparsed = flatppl_syntax::parse(&text).unwrap();
        assert!(flatppl_infer::infer(&mut reparsed).is_empty());
    }
}
