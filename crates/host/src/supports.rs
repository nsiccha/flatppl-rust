//! Supports whose interval endpoints are computed from fixed data.

use std::collections::{HashMap, HashSet};

use flatppl_core::query::promoted_input_names;
use flatppl_core::{
    Binding, BuiltinId, Idx, Module, Node, NodeId, Phase, Scalar, Symbol, ValueSet, graph,
};
use flatppl_infer::ModuleBundle;

/// A copy of `typed`, for reading value sets only, in which fixed interval
/// endpoints are resolved. `None` when no interval needs it. Bindings keep
/// their ids.
///
/// Inference reads no files and folds no real arithmetic, so the support of a
/// law truncated to `interval(data.lo, 2.0 * data.hi)` stays a superset (§03).
/// Coordinates need the endpoints themselves. An endpoint that depends on a
/// parameter, or on a value that the query supplies, keeps the inferred set.
/// So does a source that cannot be read, which compiling a query over it reports.
pub(crate) fn resolve(
    typed: &Module,
    bundle: &ModuleBundle,
    mut read: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Option<Module> {
    if !has_open_interval(typed) && !bundle.modules().any(has_open_interval) {
        return None;
    }
    let mut module = flatppl_determinizer::graft_imports(typed, bundle)
        .ok()?
        .module;
    let _ = flatppl_infer::infer(&mut module);
    let open = open_fixed_intervals(&module);
    if open.is_empty() {
        return Some(module);
    }

    let mut resolved = HashMap::new();
    for node in open {
        if let Some(bounds) = endpoints(&module, node, &mut read) {
            let bounds = bounds.map(|bound| module.alloc(Node::Lit(Scalar::Real(bound))));
            resolved.insert(node, graph::call(&mut module, BuiltinId::Interval, &bounds));
        }
    }
    crate::data::rewrite(&mut module, &mut |_, node| Ok(resolved.get(&node).copied())).ok()?;
    let _ = flatppl_infer::infer(&mut module);
    Some(module)
}

/// The endpoints of one fixed interval. This loads and folds only the values
/// that they reach, not the model's other data.
fn endpoints(
    module: &Module,
    interval: NodeId,
    read: &mut impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Option<[f64; 2]> {
    let mut slice = module.clone();
    let name = slice.intern("<interval>");
    slice.add_binding(Binding {
        name,
        rhs: interval,
        synthetic: true,
        public: false,
        doc: None,
    });
    graph::retain_reachable(&mut slice, &[name]);
    crate::load_fixed_data(&mut slice, read).ok()?;
    if slice.has_graph_ad() {
        slice = flatppl_autodiff::expand_graph_requests(&slice, &ModuleBundle::new()).ok()?;
    }
    flatppl_determinizer::resolve_fixed_values(&mut slice);
    let binding = slice.binding(slice.binding_by_name(name)?);
    match slice.valueset_of(binding.rhs)? {
        &ValueSet::Interval(lo, hi) => Some([lo, hi]),
        _ => None,
    }
}

/// Whether `module` has an interval that names a value and whose endpoints
/// inference did not resolve. An import carries no inferred sets, so each of
/// its intervals over a name counts.
fn has_open_interval(module: &Module) -> bool {
    (0..module.node_count())
        .map(NodeId::from_usize)
        .any(|node| is_open_interval(module, node) && names_a_value(module, node))
}

fn is_open_interval(module: &Module, node: NodeId) -> bool {
    graph::expect_call(module, node, BuiltinId::Interval).is_some()
        && !matches!(module.valueset_of(node), Some(ValueSet::Interval(..)))
}

fn names_a_value(module: &Module, node: NodeId) -> bool {
    let mut names = HashSet::new();
    module.collect_referenced_names(node, &mut names);
    !names.is_empty()
}

/// The unresolved intervals that the bindings reach and whose endpoints are
/// both fixed. A query input replaces its authored value, so an endpoint that
/// depends on one is not fixed.
fn open_fixed_intervals(module: &Module) -> Vec<NodeId> {
    let inputs = promoted_input_names(module);
    let mut pending: Vec<_> = module.bindings().map(|(_, binding)| binding.rhs).collect();
    let mut seen = HashSet::new();
    let mut open = Vec::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        if is_open_interval(module, node)
            && let Node::Call(call) = module.node(node)
            && call
                .args
                .iter()
                .all(|&bound| module.phase_of(bound) == Some(Phase::Fixed))
            && !depends_on(module, node, &inputs)
        {
            open.push(node);
        }
        module.for_each_child(node, |child| pending.push(child));
    }
    open
}

fn depends_on(module: &Module, node: NodeId, names: &HashSet<Symbol>) -> bool {
    let mut reached = HashSet::new();
    module.collect_referenced_names(node, &mut reached);
    let mut pending: Vec<_> = reached.iter().copied().collect();
    while let Some(name) = pending.pop() {
        if names.contains(&name) {
            return true;
        }
        if let Some(binding) = module.binding_by_name(name) {
            let mut next = HashSet::new();
            module.collect_referenced_names(module.binding(binding).rhs, &mut next);
            pending.extend(next.into_iter().filter(|&name| reached.insert(name)));
        }
    }
    false
}
