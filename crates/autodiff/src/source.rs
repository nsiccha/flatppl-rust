//! Compact shared callable dataflow for source output.

use flatppl_core::BuiltinId;
use std::collections::{BTreeSet, HashMap, HashSet};

use flatppl_core::graph::{expect_call, rebuild_with_children};
use flatppl_core::{Binding, Call, CallHead, Inputs, Module, Node, NodeId, Ref, RefNs};

/// Small callbacks are easier to read directly. Above this expanded node
/// count, preserve their DAG through ordinary, explicitly bound FlatPPL calls.
const EXPANDED_BODY_LIMIT: usize = 4096;
// Large numerical callbacks reuse small arithmetic terms at every iteration.
const MIN_SHARED_EXPRESSION_SIZE: usize = 16;

pub(super) fn factor_callables(module: &mut Module) {
    let original: Vec<_> = module
        .bindings()
        .map(|(id, binding)| (id, binding.clone()))
        .collect();
    let existing: HashSet<_> = original.iter().map(|(id, _)| *id).collect();
    let mut rewritten = HashMap::new();
    for (id, binding) in &original {
        let root = rewrite(module, binding.rhs, &mut rewritten);
        module.set_binding_rhs(*id, root);
    }
    let helpers: HashSet<_> = module
        .bindings()
        .filter_map(|(id, _)| (!existing.contains(&id)).then_some(id))
        .collect();
    if helpers.is_empty() {
        return;
    }
    // The inliner reads bindings in source order. Definitions are built
    // tail-first, so every helper must precede the original call site.
    let originals: Vec<_> = original
        .into_iter()
        .map(|(id, _)| module.binding(id).clone())
        .collect();
    module.retain_bindings(&helpers);
    for binding in originals {
        module.add_binding(binding);
    }
}

fn rewrite(module: &mut Module, node: NodeId, memo: &mut HashMap<NodeId, NodeId>) -> NodeId {
    if let Some(&result) = memo.get(&node) {
        return result;
    }
    // Factor the enclosing scope first so its branches see the same shared
    // values. A branch helper built first can capture a copy of their producers.
    let children = module.node(node).children();
    let mut values = children.clone();
    if matches!(module.node(node), Node::Call(call)
        if call.head == CallHead::Builtin(BuiltinId::Ifelse) && values.len() == 3)
        && !contains_draw(module, node)
    {
        for branch in &mut values[1..] {
            if let Some(body) = factor_body(module, *branch, memo) {
                *branch = body;
            }
        }
    }
    if let Node::Call(call) = module.node(node)
        && matches!(call.head, CallHead::Builtin(BuiltinId::Functionof))
        && let Some(Inputs::Spec(formals)) = &call.inputs
        && formals.iter().all(|(_, formal)| formal.ns == RefNs::Local)
        && let [body] = *values.as_slice()
        && let Some(body) = factor_body(module, body, memo)
    {
        values[0] = body;
    }
    for child in &mut values {
        *child = rewrite(module, *child, memo);
    }
    let result = if children == values {
        node
    } else {
        rebuild_with_children(module, node, &values)
    };
    memo.insert(node, result);
    result
}

/// Preserve sharing in a generated numerical update before contextual inference.
/// The body is a single callback scope: its variable arguments are placeholders,
/// and nested reifications are left to ordinary final source factoring.
pub(super) fn numeric_body(module: &mut Module, body: NodeId) -> NodeId {
    factor_body_with_limit(module, body, &mut HashMap::new(), 0, true).unwrap_or(body)
}

fn factor_body(
    module: &mut Module,
    body: NodeId,
    memo: &mut HashMap<NodeId, NodeId>,
) -> Option<NodeId> {
    factor_body_with_limit(module, body, memo, EXPANDED_BODY_LIMIT, false)
}

fn factor_body_with_limit(
    module: &mut Module,
    body: NodeId,
    memo: &mut HashMap<NodeId, NodeId>,
    expanded_limit: usize,
    numeric: bool,
) -> Option<NodeId> {
    // Stochastic nodes shared across scopes must still be named in their common
    // outer scope. Their identity takes precedence over branch-local evaluation.
    let guard_branches = !contains_draw(module, body);
    let mut uses = HashMap::from([(body, 1usize)]);
    let mut costs = HashMap::new();
    let mut order = Vec::new();
    let (size, _) = visit(module, body, &mut uses, &mut costs, &mut order)?;
    let shared_draw = uses
        .iter()
        .any(|(&node, &count)| count > 1 && crate::graph::draw_argument(module, node).is_some());
    if size <= expanded_limit && !shared_draw {
        return None;
    }
    // A strict use in this scope makes an expression available to its branches
    // too. Work used only in an arm is bound inside that arm by rewrite.
    let mut required = HashSet::from([body]);
    if guard_branches {
        for &node in order.iter().rev() {
            if required.contains(&node) {
                if let Some(&[condition, _, _]) =
                    expect_call(module, node, BuiltinId::Ifelse).map(|call| call.args.as_ref())
                {
                    required.insert(condition);
                } else {
                    module.for_each_child(node, |child| {
                        required.insert(child);
                    });
                }
            }
        }
    }
    let mut terms = HashMap::new();
    let mut definitions: Vec<HashMap<flatppl_core::Symbol, NodeId>> = Vec::new();
    let mut depths = HashMap::<NodeId, usize>::new();
    let mut printed: HashMap<NodeId, usize> = HashMap::new();
    for node in order {
        let children = module.node(node).children();
        let values: Vec<_> = children.iter().map(|child| terms[child]).collect();
        let expression = if children == values {
            node
        } else {
            rebuild_with_children(module, node, &values)
        };
        let (_, free_axis) = costs[&node];
        let size = children
            .iter()
            .fold(1usize, |size, child| size.saturating_add(printed[child]));
        let depth = children
            .iter()
            .map(|child| depths[child])
            .max()
            .unwrap_or(0);
        if uses[&node] > 1
            && (!guard_branches || required.contains(&node))
            && (size >= MIN_SHARED_EXPRESSION_SIZE
                || crate::graph::draw_argument(module, node).is_some())
            && !free_axis
        {
            let name = module.intern(&format!("_ad_shared_value_{}_", module.node_count()));
            let reference = Ref {
                ns: RefNs::Local,
                name,
            };
            let variable = module.alloc(Node::Ref(reference));
            terms.insert(node, variable);
            printed.insert(node, 1);
            if depth >= definitions.len() {
                definitions.resize_with(depth + 1, HashMap::new);
            }
            definitions[depth].insert(reference.name, expression);
            depths.insert(node, depth + 1);
        } else {
            terms.insert(node, expression);
            printed.insert(node, size);
            depths.insert(node, depth);
        }
    }
    if definitions.is_empty() {
        return None;
    }
    let mut result = terms[&body];
    for values in definitions.into_iter().rev() {
        let mut captures = BTreeSet::new();
        free_locals(module, result, &mut captures, &mut HashSet::new());
        if captures.iter().any(|name| values.contains_key(name)) {
            // This body moves into a new definition, outside the caller's walk.
            let body = if numeric {
                result
            } else {
                rewrite(module, result, memo)
            };
            result = bind(module, body, &values, captures, numeric);
        }
    }
    Some(result)
}

fn visit(
    module: &Module,
    node: NodeId,
    uses: &mut HashMap<NodeId, usize>,
    costs: &mut HashMap<NodeId, (usize, bool)>,
    order: &mut Vec<NodeId>,
) -> Option<(usize, bool)> {
    if let Some(&info) = costs.get(&node) {
        return Some(info);
    }
    let mut free_axis = matches!(module.node(node), Node::Axis(_));
    let mut size = 1usize;
    if let Node::Call(call) = module.node(node) {
        if call.inputs.is_some() {
            return None;
        }
        for child in module.node(node).children() {
            *uses.entry(child).or_default() += 1;
            let (child_size, child_axis) = visit(module, child, uses, costs, order)?;
            size = size.saturating_add(child_size);
            free_axis |= child_axis;
        }
        // The aggregate owns the frame of every axis mentioned in its body.
        if matches!(
            call.head,
            CallHead::Builtin(BuiltinId::Aggregate | BuiltinId::Metricsum)
        ) {
            free_axis = false;
        }
    }
    costs.insert(node, (size, free_axis));
    order.push(node);
    Some((size, free_axis))
}

fn contains_draw(module: &Module, root: NodeId) -> bool {
    let mut pending = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        if crate::graph::draw_argument(module, node).is_some() {
            return true;
        }
        pending.extend(module.node(node).children());
    }
    false
}

fn free_locals(
    module: &Module,
    node: NodeId,
    locals: &mut BTreeSet<flatppl_core::Symbol>,
    seen: &mut HashSet<NodeId>,
) {
    if !seen.insert(node) {
        return;
    }
    if let Node::Ref(Ref {
        ns: RefNs::Local,
        name,
    }) = module.node(node)
    {
        locals.insert(*name);
    }
    for child in module.node(node).children() {
        free_locals(module, child, locals, seen);
    }
}

fn bind(
    module: &mut Module,
    body: NodeId,
    values: &HashMap<flatppl_core::Symbol, NodeId>,
    captures: BTreeSet<flatppl_core::Symbol>,
    numeric: bool,
) -> NodeId {
    let formals: Vec<_> = captures
        .iter()
        .enumerate()
        .map(|(index, &name)| {
            (
                module.intern(&format!("arg{index}")),
                Ref {
                    ns: RefNs::Local,
                    name,
                },
            )
        })
        .collect();
    let function = flatppl_core::BuiltinId::Functionof;
    let body = module.alloc(Node::Call(Call {
        head: CallHead::Builtin(function),
        args: Box::new([body]),
        named: Box::new([]),
        inputs: Some(Inputs::Spec(formals.into())),
    }));
    let function = named_callback(module, body);
    let actuals: Vec<_> = captures
        .into_iter()
        .map(|name| {
            if let Some(&expression) = values.get(&name) {
                expression
            } else {
                module.alloc(Node::Ref(Ref {
                    ns: RefNs::Local,
                    name,
                }))
            }
        })
        .collect();
    if numeric {
        // A singleton broadcast applies the helper using only FlatPDL ops.
        // Its arguments/results are numeric scalars or fixed numeric arrays.
        let mut arguments = vec![function];
        arguments.extend(
            actuals
                .into_iter()
                .map(|value| flatppl_core::graph::call(module, BuiltinId::Vector, &[value])),
        );
        let application = flatppl_core::graph::call(module, BuiltinId::Broadcast, &arguments);
        let first = module.alloc(Node::Lit(flatppl_core::Scalar::Int(1)));
        return flatppl_core::graph::call(module, BuiltinId::Get, &[application, first]);
    }
    module.alloc(Node::Call(Call {
        head: CallHead::User(function),
        args: actuals.into(),
        named: Box::new([]),
        inputs: None,
    }))
}

/// Name a completed callback whose only variable dependencies are its formals.
/// Keeping nested callbacks out of the parent DAG lets its own sharing pass run.
pub(super) fn named_callback(module: &mut Module, function: NodeId) -> NodeId {
    let mut suffix = module.node_count();
    let name = loop {
        let name = module.intern(&format!("_ad_callback_{suffix}"));
        if module.binding_by_name(name).is_none() {
            break name;
        }
        suffix += 1;
    };
    module.add_binding(Binding {
        name,
        rhs: function,
        doc: None,
        public: false,
        synthetic: false,
    });
    module.alloc(Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flatppl_core::{BuiltinId, graph};
    use flatppl_infer::Severity;

    #[test]
    fn shared_callback_expressions_remain_compact_and_reparse() {
        let mut module = flatppl_syntax::parse(
            "f(x, y) = x + y\na = elementof(reals)\nb = elementof(reals)\ninputs = (a, b)\noutputs = f(a, b)",
        )
        .unwrap();
        let name = module.intern("f");
        let binding = module.binding_by_name(name).unwrap();
        let function = module.binding(binding).rhs;
        let body = graph::expect_call(&module, function, BuiltinId::Functionof)
            .unwrap()
            .args[0];
        let [mut left, mut right] = *graph::expect_call(&module, body, BuiltinId::Add)
            .unwrap()
            .args
        else {
            unreachable!()
        };
        for _ in 0..16 {
            left = graph::call(&mut module, BuiltinId::Add, &[left, left]);
            right = graph::call(&mut module, BuiltinId::Add, &[right, right]);
        }
        let body = graph::call(&mut module, BuiltinId::Add, &[left, right]);
        let function = rebuild_with_children(&mut module, function, &[body]);
        module.set_binding_rhs(binding, function);

        factor_callables(&mut module);
        let source = flatppl_syntax::print(&module);
        assert!(source.len() < 4096);
        let mut parsed = flatppl_syntax::parse(&source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut parsed);
        assert!(
            diagnostics
                .iter()
                .all(|diag| diag.severity != Severity::Error),
            "{diagnostics:?}"
        );
    }

    #[test]
    fn numeric_sharing_preserves_callback_parameters_in_flatpdl() {
        let mut module =
            flatppl_syntax::parse("f(p) = p\na = elementof(reals)\ninputs = a\noutputs = f(a)")
                .unwrap();
        let name = module.intern("f");
        let binding = module.binding_by_name(name).unwrap();
        let mut inputs = Vec::new();
        let mut value = crate::callbacks::callback_input(&mut module, "parameter", &mut inputs);
        for _ in 0..16 {
            value = graph::call(&mut module, BuiltinId::Add, &[value, value]);
        }
        let value = numeric_body(&mut module, value);
        let function = crate::callbacks::reify(&mut module, value, inputs);
        module.set_binding_rhs(binding, function);
        let diagnostics = flatppl_infer::infer(&mut module);
        assert!(
            diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{diagnostics:?}"
        );
        let mut deterministic =
            crate::determinize_query(&module, &flatppl_infer::ModuleBundle::new()).unwrap();
        crate::prepare_source(&mut deterministic);
        let source = flatppl_syntax::print(&deterministic);
        assert!(source.len() < 16_384);
        let mut reparsed = flatppl_syntax::parse(&source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut reparsed);
        assert!(
            diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{diagnostics:?}"
        );
        crate::determinize_query(&reparsed, &flatppl_infer::ModuleBundle::new()).unwrap();
    }

    #[test]
    fn shared_branch_work_stays_inside_its_condition() {
        let mut module = flatppl_syntax::parse(
            "f(x, y) = ifelse(y > 0.0, log(x), 0.0)\nx = elementof(reals)\ny = elementof(reals)\ninputs = (x, y)\noutputs = f(x, y)",
        )
        .unwrap();
        let name = module.intern("f");
        let binding = module.binding_by_name(name).unwrap();
        let function = module.binding(binding).rhs;
        let body = graph::expect_call(&module, function, BuiltinId::Functionof)
            .unwrap()
            .args[0];
        let mut branches = graph::expect_call(&module, body, BuiltinId::Ifelse)
            .unwrap()
            .args
            .to_vec();
        for _ in 0..16 {
            branches[1] = graph::call(&mut module, BuiltinId::Add, &[branches[1], branches[1]]);
        }
        let body = rebuild_with_children(&mut module, body, &branches);
        let function = rebuild_with_children(&mut module, function, &[body]);
        module.set_binding_rhs(binding, function);

        factor_callables(&mut module);
        let body = graph::expect_call(&module, module.binding(binding).rhs, BuiltinId::Functionof)
            .unwrap()
            .args[0];
        assert!(graph::expect_call(&module, body, BuiltinId::Ifelse).is_some());
        let source = flatppl_syntax::print(&module);
        assert!(source.len() < 16_384);
        let mut parsed = flatppl_syntax::parse(&source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut parsed);
        assert!(
            diagnostics
                .iter()
                .all(|diag| diag.severity != Severity::Error),
            "{diagnostics:?}"
        );
    }

    #[test]
    fn shared_values_may_depend_on_a_conditional() {
        let mut module = flatppl_syntax::parse("f(x) = ifelse(x > 0.0, log(x), 0.0)").unwrap();
        let name = module.intern("f");
        let binding = module.binding_by_name(name).unwrap();
        let function = module.binding(binding).rhs;
        let mut body = graph::expect_call(&module, function, BuiltinId::Functionof)
            .unwrap()
            .args[0];
        let [condition, _, zero] = *graph::expect_call(&module, body, BuiltinId::Ifelse)
            .unwrap()
            .args
        else {
            unreachable!()
        };
        for _ in 0..8 {
            let stage = graph::call(&mut module, BuiltinId::Add, &[body, body]);
            let update = graph::call(&mut module, BuiltinId::Mul, &[stage, stage]);
            let gated = graph::call(&mut module, BuiltinId::Ifelse, &[condition, update, zero]);
            body = graph::call(&mut module, BuiltinId::Add, &[stage, gated]);
        }
        let function = rebuild_with_children(&mut module, function, &[body]);
        module.set_binding_rhs(binding, function);
        factor_callables(&mut module);
        let source = flatppl_syntax::print(&module);
        let conditionals = source.matches("ifelse(").count();
        assert!(conditionals < 512, "{conditionals} conditional expressions");
    }

    #[test]
    fn a_conditional_cannot_escape_its_aggregate_axis() {
        let mut module =
            flatppl_syntax::parse("f(x) = aggregate(sum, [], ifelse(x[.i] > 0.0, x[.i], 0.0))")
                .unwrap();
        let name = module.intern("f");
        let binding = module.binding_by_name(name).unwrap();
        let function = module.binding(binding).rhs;
        let aggregate = graph::expect_call(&module, function, BuiltinId::Functionof)
            .unwrap()
            .args[0];
        let mut body = graph::expect_call(&module, aggregate, BuiltinId::Aggregate)
            .unwrap()
            .args[2];
        for _ in 0..16 {
            body = graph::call(&mut module, BuiltinId::Add, &[body, body]);
        }
        assert!(factor_body(&mut module, body, &mut HashMap::new()).is_none());
    }

    #[test]
    fn a_draw_shared_across_a_branch_keeps_one_identity() {
        let mut module = flatppl_syntax::parse(
            "f(x, y) = draw(Normal(x, 1.0))\nx = elementof(reals)\ny = elementof(reals)\ninputs = (x, y)\noutputs = f(x, y)",
        )
        .unwrap();
        let name = module.intern("f");
        let binding = module.binding_by_name(name).unwrap();
        let function = module.binding(binding).rhs;
        let call = graph::expect_call(&module, function, BuiltinId::Functionof).unwrap();
        let draw = call.args[0];
        let Some(Inputs::Spec(formals)) = &call.inputs else {
            unreachable!()
        };
        let formal = formals[1].1;
        let y = module.alloc(Node::Ref(formal));
        let zero = crate::real(&mut module, 0.0);
        let condition = graph::call(&mut module, BuiltinId::Gt, &[y, zero]);
        let branch = graph::call(&mut module, BuiltinId::Ifelse, &[condition, draw, zero]);
        let body = graph::call(&mut module, BuiltinId::Add, &[branch, draw]);
        let function = rebuild_with_children(&mut module, function, &[body]);
        module.set_binding_rhs(binding, function);

        factor_callables(&mut module);
        let source = flatppl_syntax::print(&module);
        assert_eq!(source.matches("draw(").count(), 1, "{source}");
    }
}
