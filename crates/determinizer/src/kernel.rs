//! Kernel resolution + application shared by the `kchain` marginal
//! (`marginal.rs`), the `jointchain` product (`jointchain.rs`), and
//! `density.rs`'s `lower_measure_density` reified-application dispatch.
//!
//! Boundary entries pair public input names with references inside the body.
//! Explicit boundaries are ordered; inferred boundaries are keyword-only. Call
//! binding selects the argument shape before simultaneous, scoped substitution.

use flatppl_core::{BuiltinId, graph};
use std::collections::HashMap;

use crate::density::{draw_argument, resolve_ref, resolve_ref_chain};
pub(crate) use flatppl_core::calling::{bind_call_args, is_splattable, record_field, splat_fields};
pub(crate) use flatppl_core::graph::declared_binding;
use flatppl_core::{Binding, CallHead, Inputs, Module, Node, NodeId, Ref, RefNs, Symbol};
pub(crate) use flatppl_infer::annotate_rebuilt;

/// A resolved kernel: its reified body and its boundary inputs as
/// `(name, body-target-ref)` pairs. For a `%specinputs` boundary the pairs are
/// in the authored (positional) order; for an `%autoinputs` boundary they are
/// the auto-traced `elementof` leaves in canonical (name-sorted) order.
/// `auto` distinguishes the two: an `%autoinputs` boundary is keyword-only
/// (spec §04 "no argument order can be inferred"), so a positional application
/// of it refuses.
pub(crate) struct Kernel {
    pub body: NodeId,
    pub inputs: Vec<(Symbol, Ref)>,
    pub auto: bool,
}

/// Read a reification's boundary inputs as `(name, body-target-ref)` pairs,
/// mirroring `infer`'s `input_entries` dual dispatch (`infer/src/ops.rs`): a
/// `%specinputs` boundary carries them inline; an `%autoinputs` (keyword-only)
/// boundary reads them from the module's auto-inputs side-table
/// ([`Module::auto_inputs_of`], filled by phase inference). Returns the inputs
/// and whether the boundary is `%autoinputs`. `None` for a reification with no
/// boundary, an empty boundary, or an `%autoinputs` boundary whose side-table
/// entry has not been filled (callers requiring exactly one input check the
/// length themselves).
fn boundary_inputs(
    m: &Module,
    reif_id: NodeId,
    inputs: &Option<Inputs>,
) -> Option<(Vec<(Symbol, Ref)>, bool)> {
    let inputs = inputs.as_ref()?;
    let entries = flatppl_core::calling::reified_inputs(m, reif_id, inputs)?;
    (!entries.is_empty()).then(|| (entries.to_vec(), matches!(inputs, Inputs::Auto)))
}

/// Resolve `k_arg` to a `kernelof(body, <boundary>)`. `None` for any
/// non-`kernelof` shape or a `kernelof` with no boundary inputs. The boundary
/// may be `%specinputs` (inline) OR `%autoinputs` (auto-traced, keyword-only) —
/// both are read via [`boundary_inputs`]. Returns ALL inputs; callers that
/// require exactly one check the length themselves.
pub(crate) fn resolve_kernel(m: &Module, k_arg: NodeId) -> Option<Kernel> {
    let (resolved, _) = resolve_ref_chain(m, k_arg);
    let Node::Call(c) = m.node(resolved) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    if sym != BuiltinId::Kernelof || c.args.len() != 1 {
        return None;
    }
    let body = c.args[0];
    let (inputs, auto) = boundary_inputs(m, resolved, &c.inputs)?;
    Some(Kernel { body, inputs, auto })
}

/// Resolve `k_arg` to a reified callable — `kernelof` OR `functionof` — as a
/// `(body, boundary-inputs)` pair. `None` for any other shape, a call with
/// more than one positional argument, or a reification with no boundary inputs.
/// The boundary may be `%specinputs` (inline) OR `%autoinputs` (auto-traced,
/// keyword-only) — both are read via [`boundary_inputs`], and the resolved
/// `Kernel::auto` flag records which, so [`reduce_kernel_application`] can hold
/// an `%autoinputs` callable to keyword-only application. Returns ALL inputs;
/// callers that require exactly one check the length themselves.
pub(crate) fn resolve_reified(m: &Module, k_arg: NodeId) -> Option<Kernel> {
    let (resolved, _) = resolve_ref_chain(m, k_arg);
    let Node::Call(c) = m.node(resolved) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    let head = m.resolve(sym);
    if (head != "kernelof" && head != "functionof") || c.args.len() != 1 {
        return None;
    }
    let body = c.args[0];
    let (inputs, auto) = boundary_inputs(m, resolved, &c.inputs)?;
    Some(Kernel { body, inputs, auto })
}

/// Does the subtree contain a local placeholder with no enclosing declaration?
pub(crate) fn has_free_local(m: &Module, root: NodeId) -> bool {
    // Collect each node's free names before any enclosing bindings apply.
    // The same node can be closed in one parent and free in another.
    fn collect(m: &Module, id: NodeId, free: &mut HashMap<NodeId, Vec<Symbol>>) {
        if free.contains_key(&id) {
            return;
        }
        let mut names = match m.node(id) {
            Node::Ref(Ref {
                ns: RefNs::Local,
                name,
            }) => vec![*name],
            _ => Vec::new(),
        };
        m.node(id).for_each_child(|child| {
            collect(m, child, free);
            for name in &free[&child] {
                if !names.contains(name) {
                    names.push(*name);
                }
            }
        });
        if !names.is_empty() {
            let declared = declared_locals(m, id);
            names.retain(|name| !declared.contains(name));
        }
        free.insert(id, names);
    }
    let mut free = HashMap::new();
    collect(m, root, &mut free);
    !free[&root].is_empty()
}

/// The placeholders a reification declares for its own scope. Empty for any
/// other node.
pub(crate) fn declared_locals(m: &Module, id: NodeId) -> Vec<Symbol> {
    match m.node(id) {
        Node::Call(c) if c.is_reification() => match c.inputs.as_ref() {
            Some(Inputs::Spec(entries)) => entries
                .iter()
                .filter(|(_, r)| r.ns == RefNs::Local)
                .map(|(_, r)| r.name)
                .collect(),
            Some(Inputs::Auto) => m
                .auto_inputs_of(id)
                .unwrap_or_default()
                .iter()
                .filter(|(_, r)| r.ns == RefNs::Local)
                .map(|(_, r)| r.name)
                .collect(),
            None => Vec::new(),
        },
        _ => Vec::new(),
    }
}

/// Replace every `(%ref self n)` / `(%ref %local n)` in the subtree at `root` with
/// `map`'s value for `n`, for every entry of `map` SIMULTANEOUSLY. Append-only.
///
/// **Simultaneous, not one name after another, and that is the whole point of taking
/// a map.** Applying the entries in sequence captures a value the previous entry
/// inserted: for `k(z = w, w = 0.5)` over a body reading both, `z := w` writes `w`
/// into the body and the `w := 0.5` pass then rewrites the `w` it just inserted,
/// yielding `0.5` where §04 *Specifying reification boundaries* gives the ambient
/// `w` — the applied value is evaluated in the AMBIENT scope and is not itself part
/// of the reified graph, so nothing in it is a substitution target. One pass over
/// the ORIGINAL tree cannot capture, because a replaced node stands in wholesale and
/// is never descended into (the same property [`crate::driver::map_tree`] relies on).
///
/// Shadow-aware over ONE hazard, PER NAME: a nested `functionof`/`kernelof`
/// reification whose OWN boundary re-declares some of `map`'s names (see
/// [`shadows_name`]) is descended into with exactly those names dropped —
/// substituting them would rewrite references belonging to that reification's own
/// scope (variable capture). Beyond that one hazard this is still scope-UNAWARE:
/// sound under the workspace no-shadowing assumption for every other binding form (a
/// substituted symbol is never rebound by anything besides a reification boundary
/// inside the subtree).
pub(crate) fn substitute_refs(m: &mut Module, root: NodeId, map: &[(Symbol, NodeId)]) -> NodeId {
    if map.is_empty() {
        return root;
    }
    if let Node::Ref(Ref { ns, name }) = m.node(root) {
        if matches!(ns, RefNs::SelfMod | RefNs::Local)
            && let Some((_, new_id)) = map.iter().find(|(n, _)| n == name)
        {
            return *new_id;
        }
        return root;
    }
    // Per-name shadowing: a nested reification re-declaring SOME of the names blocks
    // those and no others.
    let active: Vec<(Symbol, NodeId)> = map
        .iter()
        .copied()
        .filter(|(name, _)| !shadows_name(m, root, *name))
        .collect();
    if active.is_empty() {
        return root;
    }
    let children: Vec<NodeId> = m.node(root).children();
    if children.is_empty() {
        return root;
    }
    let new_children: Vec<NodeId> = children
        .iter()
        .map(|&c| substitute_refs(m, c, &active))
        .collect();
    if new_children == children {
        return root;
    }
    crate::driver::rebuild_with_children(m, root, &new_children)
}

/// Substitute every admitted boundary entry simultaneously. `All` follows the
/// ancestor DAG; density callers finish same-module substitution after lowering.
pub(crate) fn substitute_admitted(
    m: &mut Module,
    body: NodeId,
    bound: &[(Ref, NodeId)],
    mode: Substitute,
    absorbed: bool,
) -> NodeId {
    let map: Vec<(Symbol, NodeId)> = bound
        .iter()
        .filter(|(target, _)| mode != Substitute::LocalOnly || target.ns == RefNs::Local)
        .map(|(target, value)| (target.name, *value))
        .collect();
    match mode {
        Substitute::LocalOnly => substitute_refs(m, body, &map),
        _ => substitute_dependencies(
            m,
            body,
            0,
            absorbed,
            mode,
            &mut vec![map],
            &mut HashMap::new(),
        ),
    }
}

/// Instantiate only ancestors changed by this application. Memoization preserves
/// sharing within each active boundary scope, including sibling reifications.
fn substitute_dependencies(
    m: &mut Module,
    root: NodeId,
    scope: usize,
    absorbed: bool,
    mode: Substitute,
    scopes: &mut Vec<Vec<(Symbol, NodeId)>>,
    memo: &mut HashMap<(NodeId, usize, bool), NodeId>,
) -> NodeId {
    if !matches!(m.node(root), Node::Call(_) | Node::Ref(_))
        || scopes[scope].is_empty()
        || (mode == Substitute::DeclaredDraws && crate::sample::is_rand_boundary(m, root))
    {
        return root;
    }
    let key = (root, scope, absorbed);
    if let Some(&result) = memo.get(&key) {
        return result;
    }
    // Cycles retain their original reference. Applied arguments are returned
    // untouched so one boundary cannot capture another boundary's argument.
    memo.insert(key, root);
    let result = if let Node::Ref(Ref { ns, name }) = *m.node(root) {
        if matches!(ns, RefNs::SelfMod | RefNs::Local)
            && let Some((_, value)) = scopes[scope].iter().find(|(target, _)| *target == name)
        {
            if mode == Substitute::Condition {
                root
            } else {
                *value
            }
        } else if ns == RefNs::SelfMod
            && let Some(binding) = m.binding_by_name(name)
        {
            // Trace the model rather than another query's point. An unchanged
            // captured draw keeps its reference and reads the ambient realization.
            let rhs = m.declared_binding_rhs(binding);
            let changed = substitute_dependencies(m, rhs, scope, absorbed, mode, scopes, memo);
            if changed == rhs { root } else { changed }
        } else {
            root
        }
    } else if !absorbed
        && (draw_argument(m, root).is_some()
            || matches!(m.node(root), Node::Call(c) if matches!(c.head, CallHead::Builtin(BuiltinId::BuiltinSample))))
    {
        // A captured draw denotes the enclosing graph's one realization,
        // even when an input occurs in its law (§04 Captured draws).
        root
    } else {
        let absorbed = absorbed
            || matches!(m.node(root), Node::Call(c)
            if matches!(c.head, CallHead::Builtin(BuiltinId::Lawof | BuiltinId::Kernelof)));
        if absorbed && mode == Substitute::Siblings {
            return root;
        }
        let children = m.node(root).children();
        // Only a nested reification can shadow the boundary. Ordinary calls
        // keep the same scope even when it contains hundreds of parameters.
        let child_scope = if matches!(m.node(root), Node::Call(c) if c.is_reification()) {
            let active: Vec<_> = scopes[scope]
                .iter()
                .copied()
                .filter(|(name, _)| !shadows_name(m, root, *name))
                .collect();
            if let Some(existing) = scopes.iter().position(|s| *s == active) {
                existing
            } else {
                scopes.push(active);
                scopes.len() - 1
            }
        } else {
            scope
        };
        let changed: Vec<_> = children
            .iter()
            .map(|&child| {
                substitute_dependencies(m, child, child_scope, absorbed, mode, scopes, memo)
            })
            .collect();
        if mode == Substitute::Condition
            && draw_argument(m, root).is_some()
            && let Some(value) = law_value(m, changed[0])
            && fixed_value(m, value)
        {
            // The input has cut every draw feeding this inner law. Drawing
            // from it returns the value itself, including in a parameter.
            value
        } else if mode == Substitute::Condition
            && graph::expect_call(m, root, BuiltinId::Lawof).is_some()
            && let [value] = changed.as_slice()
            && !fixed_value(m, *value)
            && let Some(law) = draw_argument(m, declared_body(m, *value))
            && !crate::density::measure_reaches_draw(m, law, &[])
        {
            // With its parameters given, the law of this draw is its own
            // constructor. The enclosing draw still has a fresh identity.
            law
        } else if changed == children {
            root
        } else {
            let changed = crate::driver::rebuild_with_children(m, root, &changed);
            if matches!(mode, Substitute::All | Substitute::Condition)
                && absorbed
                && draw_argument(m, root).is_some()
                && !has_free_local(m, changed)
            {
                // A shared ancestor must remain a named draw after application.
                // Memoization then gives every consumer this same binding, while
                // separate applications instantiate distinct draw identities.
                named_draw(m, changed)
            } else {
                changed
            }
        }
    };
    memo.insert(key, result);
    result
}

pub(crate) fn named_draw(m: &mut Module, draw: NodeId) -> NodeId {
    let mut index = m.binding_count();
    let name = loop {
        let name = m.intern(&format!("__kernel_draw_{index}"));
        if m.binding_by_name(name).is_none() {
            break name;
        }
        index += 1;
    };
    m.add_binding(Binding {
        name,
        rhs: draw,
        doc: None,
        public: false,
        synthetic: true,
    });
    m.alloc(Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }))
}

/// True iff `id` is a reification (`functionof`/`kernelof`) whose OWN
/// boundary declares `name` as one of its inputs' body-target refs — i.e.
/// `id`'s body re-binds `name` for itself. Checked via the node's `Inputs`:
/// an explicit `%specinputs` list inline, or an `%autoinputs` boundary via the
/// module's auto-inputs side-table ([`Module::auto_inputs_of`], filled by
/// phase inference). Exists because the same synthesized placeholder name
/// (commonly `_x_`, minted uniformly by `flatppl-syntax`'s single-arg lambda
/// lowering, `lower_lambda`) is reused across UNRELATED reifications rather
/// than gensym'd fresh per occurrence; two of them can end up nested (an
/// outer reification's body containing an inert, uninvoked inner one) with
/// the SAME boundary name, and [`substitute_ref`] must stop at the inner
/// one's edge rather than rewrite a reference that belongs to its own scope.
fn shadows_name(m: &Module, id: NodeId, name: Symbol) -> bool {
    let Node::Call(c) = m.node(id) else {
        return false;
    };
    if !c.is_reification() {
        return false;
    }
    match &c.inputs {
        Some(Inputs::Spec(entries)) => entries.iter().any(|(_, r)| r.name == name),
        Some(Inputs::Auto) => m
            .auto_inputs_of(id)
            .is_some_and(|entries| entries.iter().any(|(_, r)| r.name == name)),
        None => false,
    }
}

/// Apply a reified callable using its ordered or keyword-only boundary.
/// A sole record/table is whole for an ordered unary callable, and supplies
/// named fields otherwise. Bind the complete interface before substitution.
pub(crate) fn reduce_kernel_application(m: &mut Module, node: NodeId) -> Option<NodeId> {
    reduce_kernel_application_bound(m, node, Substitute::All).map(|app| app.body)
}

/// A β-reduced reified-callable application: the reduced body plus the boundary
/// binding that produced it, as `(body-target-ref, applied value)` pairs in
/// boundary order.
///
/// The pairs matter because [`substitute_ref`] is SYNTACTIC: it rewrites only
/// literal descendants of `body`, so a boundary reference reached through a
/// module binding (`mu2 = 2.0 * z` with `z` the boundary, or a `record` field
/// that is a `(%ref self b1)`) survives the reduction. A caller that goes on to
/// LOWER the reduced body must finish the substitution over what it emits —
/// `density::substitute_applied_boundary` does — or it scores a function of the
/// very parameter the application pinned.
pub(crate) struct AppliedReification {
    pub body: NodeId,
    pub bound: Vec<(Ref, NodeId)>,
}

/// Which boundary entries [`reduce_kernel_application_bound`] substitutes into the
/// body itself.
///
/// The distinction exists because substituting the SAME entry twice is a wrong
/// number, not a no-op: for `K(z = z + 1.0)` the syntactic pass writes `z + 1.0`
/// into the body, and a second pass over the result cannot tell its own output from
/// source, so it produces `z + 1.0 + 1.0`. A caller that finishes the substitution
/// over the emitted density must therefore NOT have it done here as well.
///
/// Whichever entries a mode admits are substituted in ONE simultaneous pass
/// ([`substitute_refs`]), so a cross-named applied value (`k(z = w, w = 0.5)`) is
/// never captured by the sibling entry that named it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Substitute {
    /// Every entry. For a caller that performs no further substitution of its own —
    /// `canon::inline`, the sampler, and the change-of-variables sites, none of which
    /// emit a density to finish over.
    All,
    /// Substitute the realized values of sibling draws only up to the law that
    /// absorbs them. Explicit kernel application arguments remain in scope.
    Siblings,
    /// Restore a sample's declared draws, preserving values from explicit `rand`
    /// queries. Those values belong to their own state, not the law being restored.
    DeclaredDraws,
    /// Trace up to each boundary, keeping its symbolic reference intact while
    /// reducing inner draws whose laws the boundary has made deterministic.
    Condition,
    /// `%local` placeholder targets ONLY, leaving every same-module target to the
    /// caller's own finish.
    ///
    /// The split is exactly the split of what a later pass CAN reach. A same-module
    /// target is a module binding, so `density::substitute_applied_boundary` reaches
    /// every occurrence of it — the literal ones in the body included — and reaches
    /// them through bindings the syntactic walk stops at. A `%local` placeholder has
    /// no module binding to reach it through, and §04 *Placeholders and holes*
    /// requires it to appear inside the reified expression, so it must be bound here
    /// or not at all.
    ///
    /// The two sets are disjoint, so nothing is substituted twice. They also exhaust
    /// what [`substitute_ref`] can rewrite — it matches `RefNs::SelfMod | RefNs::Local`
    /// and nothing else — so nothing this mode declines is left unbound. That is a
    /// statement about those two namespaces only: a `RefNs::Module(alias)` boundary
    /// target would be substituted by NEITHER pass, and it is unreachable here for a
    /// different reason, namely that [`resolve_reified`] admits only a local
    /// `kernelof`/`functionof` node, whose boundary entries name nodes in its own
    /// module. A future cross-module boundary would need its own handling, not this
    /// split widened.
    LocalOnly,
}

/// [`reduce_kernel_application`] keeping the boundary binding it applied, and
/// substituting only what `mode` admits. See [`AppliedReification`] for why a
/// lowering caller needs the binding, and [`Substitute`] for why it must not also
/// have the substitution done here.
pub(crate) fn reduce_kernel_application_bound(
    m: &mut Module,
    node: NodeId,
    mode: Substitute,
) -> Option<AppliedReification> {
    let Node::Call(c) = m.node(node) else {
        return None;
    };
    let CallHead::User(callee) = c.head else {
        return None;
    };
    let args: Vec<NodeId> = c.args.to_vec();
    let named = c.named.to_vec();
    if args.is_empty() && named.is_empty() {
        return None;
    }
    let kernel = resolve_reified(m, callee)?;
    // Differentiate in the callable's own independent inputs before its actual
    // arguments can identify those inputs or introduce ancestor dependencies.
    if contains_graph_request(m, kernel.body) {
        return None;
    }
    let absorbed = resolve_kernel(m, callee).is_some();

    // Bind the complete boundary before substitution to avoid capturing a
    // sibling's applied value. Auto-traced inputs remain keyword-only.
    let names: Vec<_> = kernel.inputs.iter().map(|(name, _)| *name).collect();
    let values = bind_call_args(m, &names, &args, &named, kernel.auto)?;
    let bound: Vec<_> = kernel
        .inputs
        .iter()
        .zip(values)
        .map(|((_, target), value)| (*target, value))
        .collect();
    let value = if absorbed {
        Some(kernel.body)
    } else {
        law_value(m, kernel.body)
    };
    let body = if let Some(value) = value {
        let body = conditioned_law(m, value, &bound);
        draw_argument(m, body).map_or(body, |law| resolve_ref(m, law).0)
    } else if mode == Substitute::All {
        kernel.body
    } else {
        declared_body(m, kernel.body)
    };
    let body = substitute_admitted(m, body, &bound, mode, value.is_some());
    Some(AppliedReification { body, bound })
}

fn law_value(m: &Module, node: NodeId) -> Option<NodeId> {
    let call = graph::expect_call(m, declared_body(m, node), BuiltinId::Lawof)?;
    let [value] = *call.args else { return None };
    Some(value)
}

fn fixed_value(m: &Module, value: NodeId) -> bool {
    crate::density::validate_law_argument(m, value).is_ok()
        && !crate::density::measure_reaches_draw(m, value, &[])
}

/// Apply the boundary before forming the law (§04). Keep the input references
/// symbolic so density lowering can check the range over the whole domain,
/// even if this particular application supplies literals.
pub(crate) fn conditioned_law(m: &mut Module, value: NodeId, bound: &[(Ref, NodeId)]) -> NodeId {
    let names: Vec<_> = bound
        .iter()
        .filter(|(r, _)| r.ns == RefNs::SelfMod)
        .map(|(r, _)| r.name)
        .collect();
    m.push_conditioned_inputs(&names);
    let value = substitute_admitted(m, value, bound, Substitute::Condition, true);
    let resolved = declared_body(m, value);
    let body = if fixed_value(m, value) {
        graph::call(m, BuiltinId::Dirac, &[value])
    } else if let Node::Call(mut record) = m.node(resolved).clone()
        && matches!(
            record.head.builtin(),
            Some(BuiltinId::Record | BuiltinId::Vector)
        )
    {
        // Product lowering scores each field's draw. A fixed field contributes
        // equality at its conditional value, never its original marginal.
        for field in record
            .args
            .iter_mut()
            .chain(record.named.iter_mut().map(|f| &mut f.value))
        {
            if fixed_value(m, *field) {
                let point = graph::call(m, BuiltinId::Dirac, &[*field]);
                *field = graph::call(m, BuiltinId::Draw, &[point]);
            }
        }
        m.alloc(Node::Call(record))
    } else {
        resolved
    };
    m.pop_conditioned_inputs(names.len());
    body
}

pub(crate) fn contains_graph_request(m: &Module, root: NodeId) -> bool {
    any_graph_request(m, root, |_| true)
}

pub(crate) fn any_graph_request(
    m: &Module,
    root: NodeId,
    matches: impl Fn(NodeId) -> bool,
) -> bool {
    if !m.has_graph_ad() {
        return false;
    }
    let mut pending = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        match m.node(node) {
            Node::Call(call)
                if matches!(
                    call.head.builtin(),
                    Some(
                        BuiltinId::Jvp
                            | BuiltinId::Vjp
                            | BuiltinId::Tangent
                            | BuiltinId::Cotangent
                            | BuiltinId::Untangent
                            | BuiltinId::TangentSet
                            | BuiltinId::CotangentSet
                    )
                ) && matches(node) =>
            {
                return true;
            }
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => {
                if let Some(binding) = m.binding_by_name(*name) {
                    pending.push(m.binding(binding).rhs);
                }
            }
            _ => m.for_each_child(node, |child| pending.push(child)),
        }
    }
    false
}

/// A query may have pinned this draw already. Reification still denotes its
/// declared law, not the value supplied to that earlier query.
pub(crate) fn declared_body(m: &Module, node: NodeId) -> NodeId {
    declared_binding(m, node).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use flatppl_core::{Call, Scalar};

    #[test]
    fn shared_local_is_bound_only_under_its_own_reification() {
        let mut m = Module::new();
        let local = Ref {
            ns: RefNs::Local,
            name: m.intern("x"),
        };
        let mut shared = m.alloc(Node::Ref(local));
        for _ in 0..40 {
            shared = graph::call(&mut m, BuiltinId::Add, &[shared, shared]);
        }
        let closed = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(BuiltinId::Functionof),
            args: Box::new([shared]),
            named: Box::new([]),
            inputs: Some(Inputs::Spec(Box::new([(local.name, local)]))),
        }));
        assert!(!has_free_local(&m, closed));
        let mixed = graph::call(&mut m, BuiltinId::Tuple, &[closed, shared]);
        assert!(has_free_local(&m, mixed));
    }

    #[test]
    fn sibling_reifications_preserve_one_captured_draw() {
        let mut m = flatppl_syntax::parse(
            "\
            z = elementof(reals)\n\
            w = elementof(reals)\n\
            a ~ Normal(z, 1.0)\n\
            pair = record(left = functionof(a, w = w), right = functionof(a, w = w))",
        )
        .unwrap();
        let _ = flatppl_infer::infer(&mut m);
        let pair = m.intern("pair");
        let root = m.binding(m.binding_by_name(pair).unwrap()).rhs;
        let z = Ref {
            ns: RefNs::SelfMod,
            name: m.intern("z"),
        };
        let w = Ref {
            ns: RefNs::SelfMod,
            name: m.intern("w"),
        };
        let three = m.alloc(Node::Lit(Scalar::Real(3.0)));
        let five = m.alloc(Node::Lit(Scalar::Real(5.0)));
        let bound = [(z, three), (w, five)];
        let result = substitute_admitted(&mut m, root, &bound, Substitute::All, false);
        let Node::Call(pair) = m.node(result) else {
            panic!("record expected")
        };
        let bodies: Vec<_> = pair
            .named
            .iter()
            .map(|field| match m.node(field.value) {
                Node::Call(function) => function.args[0],
                _ => panic!("function expected"),
            })
            .collect();
        let a = m.intern("a");
        let original = m.binding(m.binding_by_name(a).unwrap()).rhs;
        assert_eq!(resolve_ref_chain(&m, bodies[0]).0, original);
        assert_eq!(resolve_ref_chain(&m, bodies[1]).0, original);
    }

    #[test]
    fn inferred_kernel_needs_a_resolved_nonempty_boundary() {
        let mut m =
            flatppl_syntax::parse("a = elementof(reals)\nF = functionof(Normal(a, 1.0))").unwrap();
        let f = m.bindings().last().unwrap().1.rhs;
        assert!(resolve_reified(&m, f).is_none());
        assert!(flatppl_infer::infer(&mut m).is_empty());
        let kernel = resolve_reified(&m, f).unwrap();
        assert_eq!(kernel.inputs.len(), 1);
        assert_eq!(m.resolve(kernel.inputs[0].0), "a");
    }
}
