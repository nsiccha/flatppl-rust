//! Kernel resolution + application shared by the `kchain` marginal
//! (`marginal.rs`), the `jointchain` product (`jointchain.rs`), and
//! `density.rs`'s `lower_measure_density` reified-application dispatch.
//!
//! Boundary entries pair public input names with references inside the body.
//! Explicit boundaries are ordered; inferred boundaries are keyword-only. Call
//! binding selects the argument shape before simultaneous, scoped substitution.

use flatppl_core::BuiltinId;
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

/// How a node stands with respect to unwrapping a reification wrapper.
/// [`classify_reification`] computes it; a caller that only wants the body uses
/// [`resolve_closed_reification`], and a caller that must explain a refusal reads
/// the other variants so it names the actual obstacle.
pub(crate) enum Reification {
    /// A CLOSED reification, unwrapped to a fixpoint: the innermost body, which
    /// IS the reification's value. See [`classify_reification`] for the spec basis.
    Closed(NodeId),
    /// A NON-EMPTY boundary. Reaching the body needs a value bound to each input,
    /// which is §04 kernel-boundary semantics rather than an unwrapping.
    Parameterised,
    /// An empty boundary, but the body holds a free `%local` placeholder that no
    /// boundary declares. §04 *Placeholders and holes* forbids the module — "All
    /// placeholders must appear both in the expression to be reified and the
    /// boundary input keyword arguments" — so unwrapping here would emit a
    /// dangling `(%ref %local …)`. The front door for the shape is `infer`'s
    /// undeclared-placeholder error (`infer/src/ops.rs`, `reification_type`);
    /// this stays the conservative default for a pre-inference caller.
    FreePlaceholder,
    /// An `%autoinputs` boundary whose side-table entry phase inference has not
    /// filled ([`Module::auto_inputs_of`] `None`): UNKNOWN inputs, not zero.
    ///
    /// Not reachable through [`crate::determinize`] as things stand: the driver
    /// re-runs inference at the top of every reduction pass, which fills the
    /// side-table for every `%autoinputs` node — including one grafted in after the
    /// host's own inference. Kept as the conservative default for any caller that
    /// classifies before inference, since the alternative is to read an unfilled
    /// table as "no inputs" and unwrap a parameterised reification. Pinned by
    /// `classify_reification_reports_an_unfilled_boundary_rather_than_closed`, which
    /// tests the classification directly for that reason.
    Unfilled,
    /// Not a one-argument `functionof` / `kernelof` at all.
    Plain,
}

/// Classify `id` as a reification wrapper, unwrapping CLOSED layers to a fixpoint.
///
/// A closed reification — boundary declared and EMPTY — takes no inputs, so every
/// ancestor is closed over (§04 *Reification to functions and kernels*: the traced
/// `elementof` leaves "become the inputs of the reified callable", and there are
/// none). Two spec anchors say such a wrapper means its body, one per case:
///
/// - A closed reification of a MEASURE is a measure, by §06 *Uniform kernel
///   extension*: "Mathematically, a measure is equivalent to a transition kernel
///   with an empty first argument. So in FlatPPL, we unify measures and kernels and
///   identify measures with nullary kernels." The same section blesses scoring it —
///   `logdensityof` and friends "require closed measures (i.e. nullary kernels) as
///   inputs". That identity is what lets a caller route the wrapper as its body. It
///   says nothing about `lawof`'s own argument class, which §04 states separately
///   ("`lawof` reifies a value node"), so no caller may read it as licensing a
///   `lawof` over a measure.
/// - A closed reification of a FUNCTION has no such identity. There §04's
///   prohibition carries it, by its rationale clause: "No callables may have
///   nullary inputs, as this would make them equivalent to known values." Read
///   strictly that makes the wrapper ill-formed rather than defining it, but the
///   clause is the spec's own reading of what a nullary callable would be, and no
///   spec text contradicts it. The `pushfwd` forward-map sites rest on this.
///
/// Unwrapping is therefore a spelling change, not a semantic one, and it repeats:
/// §04's rationale applies at every level, so `functionof(functionof(f))` unwraps
/// twice. The loop stops at the first layer that is not closed and returns the body
/// reached — a parameterised lambda is a legitimate stopping point, and the value
/// the caller should then recognise.
pub(crate) fn classify_reification(m: &Module, id: NodeId) -> Reification {
    let mut cur = id;
    let mut body_reached: Option<NodeId> = None;
    // The IR is a DAG (§04), but a malformed FlatPIR could cycle; a hang is worse
    // than a refusal, so stop on a repeat rather than trust the input.
    let mut seen: Vec<NodeId> = Vec::new();
    loop {
        if seen.contains(&cur) {
            return Reification::Plain;
        }
        seen.push(cur);
        match classify_one(m, cur) {
            Reification::Closed(body) => {
                let (next, _) = resolve_ref(m, body);
                body_reached = Some(next);
                cur = next;
            }
            // Below at least one closed layer, the body we reached IS the value,
            // whatever this layer turned out to be.
            stopped => {
                return match body_reached {
                    Some(body) => Reification::Closed(body),
                    None => stopped,
                };
            }
        }
    }
}

/// One layer of [`classify_reification`], no unwrapping of the body.
fn classify_one(m: &Module, id: NodeId) -> Reification {
    let Node::Call(c) = m.node(id) else {
        return Reification::Plain;
    };
    let CallHead::Builtin(sym) = c.head else {
        return Reification::Plain;
    };
    let head = m.resolve(sym);
    if (head != "functionof" && head != "kernelof") || c.args.len() != 1 {
        return Reification::Plain;
    }
    let Some(inputs) = c.inputs.as_ref() else {
        return Reification::Plain;
    };
    let empty_boundary = match inputs {
        // An empty `Spec` boundary is unreachable by construction: both FlatPIR front
        // ends reject an empty input list ("a reification input list cannot be empty
        // (callables cannot be nullary)" — `flatpir::reader::parse_input_entries`, and
        // the same check in `flatpir::json`), and inference never emits `Spec` at all.
        // Handled anyway so an authored boundary and a traced one agree here.
        Inputs::Spec(entries) => entries.is_empty(),
        Inputs::Auto => match m.auto_inputs_of(id) {
            Some(entries) => entries.is_empty(),
            None => return Reification::Unfilled,
        },
    };
    if !empty_boundary {
        return Reification::Parameterised;
    }
    if has_free_local(m, c.args[0]) {
        return Reification::FreePlaceholder;
    }
    Reification::Closed(c.args[0])
}

/// The body of a CLOSED reification at `id`, unwrapped to a fixpoint; `None` for
/// every other shape. Thin wrapper over [`classify_reification`] for the sites that
/// only route and never explain.
pub(crate) fn resolve_closed_reification(m: &Module, id: NodeId) -> Option<NodeId> {
    match classify_reification(m, id) {
        Reification::Closed(body) => Some(body),
        _ => None,
    }
}

/// True iff the subtree at `root` refers to a `%local` placeholder that no
/// reification boundary WITHIN the subtree declares. Such a ref is bound by an
/// enclosing boundary, so unwrapping that boundary would leave it dangling.
///
/// This keeps the unwrap in [`classify_reification`] from emitting a dangling
/// `(%ref %local …)`, and `density::lower_reified_measure` screens its own
/// `%autoinputs` boundary with it (that path's `%specinputs` screen covers only
/// placeholder ENTRIES). The front door for the shape is now `infer`'s
/// undeclared-placeholder error (`infer/src/ops.rs`, `reification_type`), which
/// rejects `functionof(Normal(mu = _v_, sigma = 1.0))` before the determiniser
/// runs; these two screens stay as the backstop for a caller that ignores
/// inference's diagnostics.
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
        .filter(|(target, _)| match mode {
            Substitute::All | Substitute::Siblings | Substitute::DeclaredDraws => true,
            Substitute::LocalOnly => target.ns == RefNs::Local,
        })
        .map(|(target, value)| (target.name, *value))
        .collect();
    match mode {
        Substitute::All | Substitute::Siblings | Substitute::DeclaredDraws => {
            substitute_dependencies(
                m,
                body,
                0,
                absorbed,
                mode,
                &mut vec![map],
                &mut HashMap::new(),
            )
        }
        Substitute::LocalOnly => substitute_refs(m, body, &map),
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
            *value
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
        if changed == children {
            root
        } else {
            let changed = crate::driver::rebuild_with_children(m, root, &changed);
            if mode == Substitute::All
                && absorbed
                && draw_argument(m, root).is_some()
                && !has_free_local(m, changed)
            {
                // A shared ancestor must remain a named draw after application.
                // Memoization then gives every consumer this same binding, while
                // separate applications instantiate distinct draw identities.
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
                    rhs: changed,
                    doc: None,
                    public: false,
                    synthetic: true,
                });
                m.alloc(Node::Ref(Ref {
                    ns: RefNs::SelfMod,
                    name,
                }))
            } else {
                changed
            }
        }
    };
    memo.insert(key, result);
    result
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

    let resolved = declared_body(m, kernel.body);
    let mut body = match draw_argument(m, resolved) {
        _ if mode == Substitute::All && !absorbed => kernel.body,
        Some(law) => resolve_ref(m, law).0,
        None => resolved,
    };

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
    body = substitute_admitted(m, body, &bound, mode, absorbed);
    Some(AppliedReification { body, bound })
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
    use flatppl_core::{Call, Scalar, graph};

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

    /// An `%autoinputs` boundary whose side-table entry is absent means the inputs are
    /// UNKNOWN, not none. Reading it as none would unwrap a reification that may well
    /// have boundary inputs, dropping them silently. Tested at the classification level
    /// because `determinize` re-infers before lowering, so no module reaches the
    /// corresponding refusal — see [`Reification::Unfilled`].
    #[test]
    fn classify_reification_reports_an_unfilled_boundary_rather_than_closed() {
        let src = "a = draw(Normal(mu = 0.0, sigma = 1.0))\n\
                   F = functionof(Normal(mu = a, sigma = 1.0))\n\
                   lp = logdensityof(lawof(F), 0.5)";
        let mut m = flatppl_syntax::parse(src).unwrap();
        let _ = flatppl_infer::infer(&mut m);

        let f_sym = m.intern("F");
        let f_bid = m.binding_by_name(f_sym).expect("F is bound");
        let filled = m.binding(f_bid).rhs;
        // Inference filled this one, and it is genuinely closed.
        assert!(
            matches!(classify_reification(&m, filled), Reification::Closed(_)),
            "a traced boundary with no `elementof` leaves is closed"
        );

        // The same reification as a FRESH node: identical shape, no side-table entry.
        let (head, args) = match m.node(filled) {
            Node::Call(c) => (c.head, c.args.clone()),
            _ => unreachable!("F's RHS is a call"),
        };
        let unfilled = m.alloc(Node::Call(Call {
            head,
            args,
            named: Box::new([]),
            inputs: Some(Inputs::Auto),
        }));
        assert!(
            m.auto_inputs_of(unfilled).is_none(),
            "a fresh node has no side-table entry"
        );
        assert!(
            matches!(classify_reification(&m, unfilled), Reification::Unfilled),
            "an unfilled boundary is UNKNOWN, never closed"
        );
        assert!(
            resolve_closed_reification(&m, unfilled).is_none(),
            "and it must not be unwrapped"
        );
    }
}
