//! The memoised type/phase trace over a module's binding DAG.
//!
//! Bindings are visited in source order; an explicit work stack resolves
//! dependencies with the side-tables doubling as the memo. A reference
//! cycle is an error (the module is not a DAG); the offending binding gets a
//! `(%failed …)` type so the gap is visible in annotated output.

use std::cell::OnceCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use flatppl_core::graph::standard_member_of_ref;
use flatppl_core::{
    BindingId, Call, CallHead, Inputs, Module, NamedKind, Node, NodeId, Phase, Ref, RefNs, Scalar,
    Symbol, Type, ValueSet,
};
use flatppl_core::{BuiltinId, ConstRef, Idx};

use crate::modules::{CallableWorkspace, Dependency, InferSession, Resolution, Resolved};
use crate::ops;
use crate::rule::{LocalTargets, Resume, RuleStep};
use crate::{Diagnostic, Level};

type AutoInputs = Box<[(Symbol, Ref)]>;
type AutoInputScope = HashMap<NodeId, AutoInputs>;

/// Whole-module traces usually reach most of the arena. Body substitutions
/// and modules with many detached nodes keep storage proportional to visits.
enum Annotations<T> {
    Indexed(Vec<Option<T>>),
    Sparse(HashMap<NodeId, T>),
}

impl<T> Default for Annotations<T> {
    fn default() -> Self {
        Self::Sparse(HashMap::new())
    }
}

impl<T> Annotations<T> {
    fn for_module(nodes: usize, reachable: usize) -> Self {
        // Bound the dense table to at most twice the reachable node count.
        if reachable < nodes.div_ceil(2) {
            return Self::Sparse(HashMap::with_capacity(reachable));
        }
        Self::Indexed((0..nodes).map(|_| None).collect())
    }

    fn get(&self, id: &NodeId) -> Option<&T> {
        match self {
            Self::Indexed(slots) => slots.get(id.index())?.as_ref(),
            Self::Sparse(map) => map.get(id),
        }
    }

    fn contains_key(&self, id: &NodeId) -> bool {
        self.get(id).is_some()
    }

    fn insert(&mut self, id: NodeId, value: T) {
        match self {
            Self::Indexed(slots) => slots[id.index()] = Some(value),
            Self::Sparse(map) => {
                map.insert(id, value);
            }
        }
    }

    // A reference cycle can mark a node as failed during its own trace.
    fn insert_if_absent(&mut self, id: NodeId, value: T) {
        match self {
            Self::Indexed(slots) => slots[id.index()].get_or_insert(value),
            Self::Sparse(map) => map.entry(id).or_insert(value),
        };
    }

    fn into_entries(self) -> impl Iterator<Item = (NodeId, T)> {
        let (slots, map) = match self {
            Self::Indexed(slots) => (slots, HashMap::new()),
            Self::Sparse(map) => (Vec::new(), map),
        };
        // Highest occupied id first lets the destination side table grow once.
        slots
            .into_iter()
            .enumerate()
            .rev()
            .filter_map(|(i, value)| Some((NodeId::from_usize(i), value?)))
            .chain(map)
    }
}

enum Work {
    Binding(BindingId),
    Enter(NodeId),
    Finish(NodeId),
    LeaveBinding(BindingId),
    ResumeBody(Box<BodyFrame>),
    ResumeModule(Box<ModuleFrame>),
    ResumeImportedCall(Box<ImportedCallFrame>),
}

/// Mutable annotations belong to one substitution context, not to the graph.
struct Scope {
    promoted_inputs: OnceCell<HashSet<Symbol>>,
    callable_inputs: Rc<OnceCell<HashSet<Symbol>>>,
    diags: Vec<Diagnostic>,
    inferred: Annotations<(Type, Phase)>,
    vsets: Annotations<ValueSet>,
    seeds: HashMap<NodeId, (Type, Phase, ValueSet)>,
    in_progress: Vec<BindingId>,
    active_bindings: HashSet<BindingId>,
    noted_gaps: HashSet<String>,
    module_callable_results: HashMap<NodeId, Type>,
    module_callable_interfaces: HashMap<NodeId, crate::callable::Interface>,
    module_set_elements: HashMap<NodeId, Type>,
    module_catalogue_refs: HashMap<NodeId, crate::modules::CatalogueRef>,
}

struct CallFrame {
    id: NodeId,
    call: Call,
    callee: Option<(NodeId, Type)>,
    args: Vec<(NodeId, Type, Phase)>,
    named: Vec<(Symbol, NodeId, Type, Phase)>,
    body_result: Option<Box<InferredBody>>,
}

/// One completed type-stage request, consumed by the same call's value-set rule.
/// Child annotations and auto-input discoveries never leave their original scope.
struct InferredBody {
    body: NodeId,
    seeds: Vec<(NodeId, Resolved)>,
    targets: Option<Box<LocalTargets>>,
    result: (Type, ValueSet),
}

impl InferredBody {
    fn matches(&self, body: NodeId, seeds: &[(NodeId, Resolved)]) -> bool {
        self.body == body
            && self.seeds.len() == seeds.len()
            && self.seeds.iter().zip(seeds).all(|((a, x), (b, y))| {
                a == b
                    && x.ty == y.ty
                    && x.phase == y.phase
                    && x.vset == y.vset
                    && x.result.is_none()
                    && y.result.is_none()
                    && x.interface == y.interface
                    && x.catalogue.is_none()
                    && y.catalogue.is_none()
            })
    }
}

enum CallResume {
    Type(CallFrame, Resume<(Type, Phase)>),
    Valueset(CallFrame, Type, Phase, Resume<ValueSet>),
}

#[derive(PartialEq)]
struct BodySeed {
    node: NodeId,
    annotation: (Type, Phase, ValueSet),
    interface: Option<crate::callable::Interface>,
}

/// Everything a body scope reads from outside its own graph.
#[derive(PartialEq)]
struct BodyKey {
    seeds: Vec<BodySeed>,
    /// Inputs already known for each of [`BodyMemo::auto_nodes`].
    auto_inputs: Vec<Option<AutoInputs>>,
}

struct BodySpecialization {
    key: BodyKey,
    annotation: (Type, Phase),
    valueset: ValueSet,
}

struct BodyMemo {
    reachable: Box<[NodeId]>,
    /// Reachable reifications without declared inputs. A nested scope inherits the
    /// inputs an enclosing scope found for them instead of tracing its own.
    auto_nodes: Box<[NodeId]>,
    results: Vec<BodySpecialization>,
}

impl BodyMemo {
    fn new(module: &Module, session: &InferSession<'_>, body: NodeId) -> Self {
        let mut reachable = HashSet::new();
        let mut auto_nodes = Vec::new();
        let mut pending = vec![body];
        while let Some(node) = pending.pop() {
            if !reachable.insert(node) {
                continue;
            }
            match module.node(node) {
                Node::Ref(Ref {
                    ns: RefNs::SelfMod,
                    name,
                }) => {
                    if let Some(binding) = module.binding_by_name(*name) {
                        pending.push(module.binding(binding).rhs);
                    }
                }
                // A standard member has a fixed signature for this session.
                // Its call arguments still contribute to the substitution key.
                Node::Ref(_) if standard_member_of_ref(module, node).is_some() => continue,
                // The session keeps one result of a file import per substitution.
                // Only the substituted values belong to this module's graph.
                Node::Ref(Ref {
                    ns: RefNs::Module(alias),
                    ..
                }) => pending.extend(
                    session
                        .substitutions_of(module, *alias)
                        .into_iter()
                        .map(|(_, value)| value),
                ),
                Node::Call(Call {
                    inputs: Some(Inputs::Auto),
                    ..
                }) => auto_nodes.push(node),
                Node::Call(Call {
                    inputs: Some(Inputs::Spec(entries)),
                    ..
                }) => {
                    for (_, reference) in entries {
                        if reference.ns == RefNs::SelfMod
                            && let Some(binding) = module.binding_by_name(reference.name)
                        {
                            pending.push(module.binding(binding).rhs);
                        }
                    }
                }
                _ => {}
            }
            module.for_each_child(node, |child| pending.push(child));
        }
        let mut reachable: Vec<_> = reachable.into_iter().collect();
        reachable.sort_unstable();
        auto_nodes.sort_unstable();
        Self {
            reachable: reachable.into_boxed_slice(),
            auto_nodes: auto_nodes.into_boxed_slice(),
            results: Vec::new(),
        }
    }
}

type BodyMemos = HashMap<NodeId, BodyMemo>;

struct BodyFrame {
    body: NodeId,
    memo_key: Option<BodyKey>,
    seeds: Vec<(NodeId, Resolved)>,
    targets: Option<Box<LocalTargets>>,
    scope: Scope,
    resume: CallResume,
}

struct ModuleFrame {
    node: NodeId,
    module: Module,
    scope: Scope,
    kernel_tag_nodes: Rc<HashSet<NodeId>>,
    auto_inputs: Vec<AutoInputScope>,
    key: (String, String),
    path: String,
    binding: String,
    body_memos: BodyMemos,
}

struct ImportedCallFrame {
    id: NodeId,
    root: NodeId,
    module: Module,
    scope: Scope,
    kernel_tag_nodes: Rc<HashSet<NodeId>>,
    auto_inputs: Vec<AutoInputScope>,
    workspace_tags: Rc<HashSet<NodeId>>,
    workspace_axis_errors: Rc<Vec<(NodeId, Diagnostic)>>,
    workspace_bindings: Rc<HashMap<Symbol, BindingId>>,
    body_memos: BodyMemos,
}

pub(crate) struct Inferencer<'m, 's> {
    pub(crate) module: &'m mut Module,
    // Collect the query boundary only when a fixed-value read follows a name.
    promoted_inputs: OnceCell<HashSet<Symbol>>,
    // One module's bodies share the scan for the names its callables replace.
    callable_inputs: Rc<OnceCell<HashSet<Symbol>>>,
    pub(crate) level: Level,
    pub(crate) concrete_empty_axes: bool,
    body_memos: BodyMemos,
    /// Spans the dependency bundle; read by the `RefNs::Module` arm to resolve
    /// cross-module references.
    pub(crate) session: &'s InferSession<'s>,
    pub(crate) diags: Vec<Diagnostic>,
    /// Inferred types/phases/value-sets, local until the final level-aware
    /// flush (a `Level::Phase` run computes types internally but never
    /// annotates them).
    inferred: Annotations<(Type, Phase)>,
    vsets: Annotations<ValueSet>,
    /// Pre-seeded annotations for substituted input nodes: (type, phase,
    /// valueset). Applied when entering a node before any other logic,
    /// making the substituted input authoritative for everything downstream.
    seeds: HashMap<NodeId, (Type, Phase, ValueSet)>,
    /// Bindings on the active resolution path (cycle detection).
    in_progress: Vec<BindingId>,
    active_bindings: HashSet<BindingId>,
    /// Bodies of recursive callables, which a call must not substitute.
    recursive_bodies: HashSet<NodeId>,
    /// Ops already reported as catalogue gaps (one note per op).
    noted_gaps: HashSet<String>,
    /// For a cross-module callable reference (`helpers.obs_kernel`), the
    /// dependency's inferred body-result type, keyed by the importer ref node.
    /// `reified_result_type` consults this so applying a cross-module callable
    /// reaches its body type — the body lives in the dependency's interner and
    /// cannot be looked up by node here. Populated in the `RefNs::Module` arm.
    module_callable_results: HashMap<NodeId, Type>,
    module_callable_interfaces: HashMap<NodeId, crate::callable::Interface>,
    /// Original element types for imported set objects, distinct from supports.
    module_set_elements: HashMap<NodeId, Type>,
    /// For a §09 standard-module reference (`hepphys.CrystalBall`), the
    /// catalogue signature of the referenced binding, keyed by the importer ref
    /// node. The user-call path consults this so that applying the reference
    /// (`hepphys.CrystalBall(args)`) lowers the catalogue sig with the concrete
    /// call args — the bare ref node itself types as `Type::Any` (matching a
    /// bare base name). Populated in the `RefNs::Module` arm.
    module_catalogue_refs: HashMap<NodeId, crate::modules::CatalogueRef>,
    /// Argument positions of a `builtin_*` primitive or a `broadcast`, where a
    /// bare distribution-constructor atom is a kernel TAG rather than a value
    /// reference. See [`collect_kernel_tag_nodes`].
    kernel_tag_nodes: Rc<HashSet<NodeId>>,
    /// Nested substitutions inherit known boundaries but discard discoveries
    /// made under their argument phases. Only the root scope is flushed.
    auto_inputs: Vec<AutoInputScope>,
}

/// The exact node ids sitting in a kernel-TAG SLOT, where a bare
/// distribution-constructor atom is a tag rather than a variable reference.
///
/// One node per tag-bearing call, decided by
/// [`crate::builtins::kernel_tag_node`] — the single table of which argument of
/// which call is the tag, shared with the determiniser's conformance scan so the
/// two cannot disagree.
///
/// This exists because inference runs over determiniser OUTPUT as well as user
/// source: the determiniser resolves `broadcast(hepphys.ContinuedPoisson, rates)`
/// to a BARE `Const(ContinuedPoisson)` tag — both engines key the registry bare —
/// and the driver re-runs `infer` on its own output each iteration. Without the
/// slot, the §04 bare-name gate could not tell that tag from a user writing
/// `add(CrystalBall, 1.0)`, which must still be rejected because §09 gives a
/// member no unqualified spelling.
///
/// The slot is exact, not per-call: an earlier cut exempted every argument of any
/// `builtin_*` / `broadcast` call and narrowed only by name, which let a §09
/// constructor pass in the observed-value, params and rngstate slots
/// (`builtin_logdensityof(Normal, record(…), CrystalBall)` and friends lowered at
/// exit 0). Only the tag slot is a tag.
pub(crate) fn collect_kernel_tag_nodes(m: &Module) -> (HashSet<NodeId>, usize) {
    let mut out = HashSet::new();
    let mut visited = vec![false; m.node_count()];
    let mut reachable = 0;
    let mut pending: Vec<NodeId> = m.bindings().map(|(_, binding)| binding.rhs).collect();
    while let Some(id) = pending.pop() {
        if std::mem::replace(&mut visited[id.index()], true) {
            continue;
        }
        reachable += 1;
        let node = m.node(id);
        if let Node::Call(c) = node {
            out.extend(crate::builtins::kernel_tag_node(m, c));
        }
        node.for_each_child(|child| pending.push(child));
    }
    (out, reachable)
}

impl<'m, 's> Inferencer<'m, 's> {
    pub(crate) fn new(module: &'m mut Module, level: Level, session: &'s InferSession<'s>) -> Self {
        let (kernel_tag_nodes, reachable) = collect_kernel_tag_nodes(module);
        let mut inf = Self::with_kernel_tags(module, level, session, Rc::new(kernel_tag_nodes));
        inf.reserve_annotations(reachable);
        inf
    }

    /// Expression traces may visit only a small fraction of a module.
    pub(crate) fn for_expression(module: &'m mut Module, session: &'s InferSession<'s>) -> Self {
        let (tags, _) = collect_kernel_tag_nodes(module);
        Self::with_kernel_tags(module, Level::Shape, session, Rc::new(tags))
    }

    fn reserve_annotations(&mut self, reachable: usize) {
        let nodes = self.module.node_count();
        self.inferred = Annotations::for_module(nodes, reachable);
        if self.level >= Level::Valueset {
            self.vsets = Annotations::for_module(nodes, reachable);
        }
    }

    fn with_kernel_tags(
        module: &'m mut Module,
        level: Level,
        session: &'s InferSession<'s>,
        kernel_tag_nodes: Rc<HashSet<NodeId>>,
    ) -> Self {
        Inferencer {
            module,
            promoted_inputs: OnceCell::new(),
            callable_inputs: Rc::default(),
            level,
            concrete_empty_axes: false,
            session,
            body_memos: HashMap::new(),
            diags: Vec::new(),
            inferred: Annotations::default(),
            vsets: Annotations::default(),
            seeds: HashMap::new(),
            in_progress: Vec::new(),
            active_bindings: HashSet::new(),
            recursive_bodies: HashSet::new(),
            noted_gaps: HashSet::new(),
            module_callable_results: HashMap::new(),
            module_callable_interfaces: HashMap::new(),
            module_set_elements: HashMap::new(),
            module_catalogue_refs: HashMap::new(),
            kernel_tag_nodes,
            auto_inputs: vec![HashMap::new()],
        }
    }

    fn seed_inputs(&mut self, seeds: &[(NodeId, crate::modules::Resolved)]) {
        self.module_callable_interfaces.extend(
            seeds
                .iter()
                .filter_map(|(id, r)| r.interface.clone().map(|interface| (*id, interface))),
        );
        self.seeds = seeds
            .iter()
            .map(|(id, r)| (*id, (r.ty.clone(), r.phase, r.vset.clone())))
            .collect();
    }

    fn suspend_scope(&mut self) -> Scope {
        Scope {
            promoted_inputs: std::mem::take(&mut self.promoted_inputs),
            callable_inputs: std::mem::take(&mut self.callable_inputs),
            diags: std::mem::take(&mut self.diags),
            inferred: std::mem::take(&mut self.inferred),
            vsets: std::mem::take(&mut self.vsets),
            seeds: std::mem::take(&mut self.seeds),
            in_progress: std::mem::take(&mut self.in_progress),
            active_bindings: std::mem::take(&mut self.active_bindings),
            noted_gaps: std::mem::take(&mut self.noted_gaps),
            module_callable_results: std::mem::take(&mut self.module_callable_results),
            module_callable_interfaces: std::mem::take(&mut self.module_callable_interfaces),
            module_set_elements: std::mem::take(&mut self.module_set_elements),
            module_catalogue_refs: std::mem::take(&mut self.module_catalogue_refs),
        }
    }

    fn restore_scope(&mut self, scope: Scope) {
        self.promoted_inputs = scope.promoted_inputs;
        self.callable_inputs = scope.callable_inputs;
        self.diags = scope.diags;
        self.inferred = scope.inferred;
        self.vsets = scope.vsets;
        self.seeds = scope.seeds;
        self.in_progress = scope.in_progress;
        self.active_bindings = scope.active_bindings;
        self.noted_gaps = scope.noted_gaps;
        self.module_callable_results = scope.module_callable_results;
        self.module_callable_interfaces = scope.module_callable_interfaces;
        self.module_set_elements = scope.module_set_elements;
        self.module_catalogue_refs = scope.module_catalogue_refs;
    }

    pub(crate) fn auto_inputs_of(&self, id: NodeId) -> Option<&[(Symbol, Ref)]> {
        self.auto_inputs
            .iter()
            .rev()
            .find_map(|scope| scope.get(&id).map(AsRef::as_ref))
            .or_else(|| self.module.auto_inputs_of(id))
    }

    pub(crate) fn set_auto_inputs(&mut self, id: NodeId, entries: Box<[(Symbol, Ref)]>) {
        self.auto_inputs.last_mut().unwrap().insert(id, entries);
    }

    pub(crate) fn run(mut self) -> Vec<Diagnostic> {
        self.initialize_module();
        let mut work = Vec::new();
        self.schedule_bindings(&mut work);
        self.drain_work(&mut work);
        self.finish_module()
    }

    /// The fixed integer value of `root` (shape const-eval, §17.1), inferring
    /// only what `root` depends on. Leaves the module's annotations alone.
    pub(crate) fn run_fixed_int(mut self, root: NodeId) -> Option<i64> {
        self.drain_work(&mut vec![Work::Enter(root)]);
        crate::consteval::fixed_int(&mut self, root)
    }

    /// Validate every distinct condition in a shared trace, without inferring
    /// the (possibly parametric) values that the assertions guard.
    pub(crate) fn check_conditions(mut self, conditions: &[NodeId]) -> Result<(), Diagnostic> {
        let mut seen = HashSet::new();
        for &condition in conditions {
            if !seen.insert(condition) {
                continue;
            }
            self.drain_work(&mut vec![Work::Enter(condition)]);
            if let Some(error) = self
                .diags
                .drain(..)
                .find(|e| e.severity == crate::Severity::Error)
            {
                return Err(error);
            }
            match crate::consteval::fixed_bool(&mut self, condition, 0) {
                Some(true) => continue,
                Some(false) => {
                    return Err(Diagnostic::error_at(
                        condition,
                        crate::consteval::FAILED_CHECK,
                    ));
                }
                _ => {
                    return Err(Diagnostic::error_at(
                        condition,
                        "`checked` requires a fixed Boolean condition evaluable before compilation (spec §07)",
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn run_expression(
        mut self,
        root: NodeId,
        inputs: &[(NodeId, Type)],
    ) -> (HashMap<NodeId, Type>, ValueSet, Vec<Diagnostic>) {
        self.seeds = inputs
            .iter()
            .map(|(id, ty)| {
                (
                    *id,
                    (ty.clone(), Phase::Parametric, ValueSet::natural_of(ty)),
                )
            })
            .collect();
        self.drain_work(&mut vec![Work::Enter(root)]);
        let support = self.lookup_valueset(root);
        let types = self
            .inferred
            .into_entries()
            .map(|(id, (ty, _))| (id, ty))
            .collect();
        (types, support, self.diags)
    }

    fn schedule_bindings(&self, work: &mut Vec<Work>) {
        let ids: Vec<_> = self.module.bindings().map(|(id, _)| id).collect();
        work.extend(ids.into_iter().rev().map(Work::Binding));
    }

    fn initialize_module(&mut self) {
        // Spec §05 axis positions, before the trace: the rules are positional,
        // and seeding the offending node `Failed` keeps a refused bracket to one
        // error instead of a cascade of type complaints about it.
        for (node, diag) in crate::axes::position_errors(self.module) {
            self.inferred.insert(
                node,
                (Type::Failed("axis out of position".into()), Phase::Fixed),
            );
            self.diags.push(diag);
        }
        self.refuse_recursive_callables();
    }

    /// Spec §04: a module is a directed acyclic graph. A function or kernel whose
    /// body reaches its own binding, directly or through other bindings, recurses.
    /// Its body is only traced when it is called, so the binding cycle check never
    /// sees it, and each call would substitute the body again. Fail the binding
    /// before the trace starts.
    fn refuse_recursive_callables(&mut self) {
        // A lowered gradient can have many bindings sharing the same large
        // expression. Only build the reference graph if there is a callable
        // binding to check.
        let callable = |rhs| matches!(self.module.node(rhs), Node::Call(c) if c.is_reification());
        if !self.module.bindings().any(|(_, b)| callable(b.rhs)) {
            return;
        }
        let bindings: Vec<(BindingId, NodeId)> =
            self.module.bindings().map(|(id, b)| (id, b.rhs)).collect();
        let index: HashMap<BindingId, usize> = bindings
            .iter()
            .enumerate()
            .map(|(i, (id, _))| (*id, i))
            .collect();
        let mut edges = vec![Vec::new(); bindings.len()];
        for (i, &(_, rhs)) in bindings.iter().enumerate() {
            let mut stack = vec![rhs];
            let mut seen = HashSet::new();
            while let Some(id) = stack.pop() {
                if !seen.insert(id) {
                    continue;
                }
                if let Node::Ref(Ref {
                    ns: RefNs::SelfMod,
                    name,
                }) = self.module.node(id)
                    && let Some(b) = self.module.binding_by_name(*name)
                {
                    edges[i].push(index[&b]);
                }
                self.module.for_each_child(id, |child| stack.push(child));
            }
        }
        let mut reported = HashSet::new();
        for start in (0..bindings.len()).filter(|&i| callable(bindings[i].1)) {
            // A path back to `start` through the reference graph.
            let mut parent = vec![usize::MAX; bindings.len()];
            let mut stack = edges[start].clone();
            for &next in &edges[start] {
                parent[next] = start;
            }
            let mut cycle = None;
            while let Some(i) = stack.pop() {
                if i == start {
                    cycle = Some(i);
                    break;
                }
                for &next in &edges[i] {
                    if parent[next] == usize::MAX {
                        parent[next] = i;
                        stack.push(next);
                    }
                }
            }
            if cycle.is_none() {
                continue;
            }
            // Walk the parents back from `start`, then read the cycle forwards.
            let mut cycle = vec![start];
            let mut at = parent[start];
            while at != start && cycle.len() <= bindings.len() {
                cycle.push(at);
                at = parent[at];
            }
            cycle.push(start);
            cycle.reverse();
            if !cycle.iter().any(|i| reported.contains(i)) {
                let name = |i: &usize| {
                    self.module
                        .resolve(self.module.binding(bindings[*i].0).name)
                };
                let message = format!(
                    "`{}` calls itself ({}); a FlatPPL module is an acyclic graph, so functions \
                     and kernels cannot recurse (spec §04)",
                    name(&start),
                    cycle.iter().map(name).collect::<Vec<_>>().join(" → ")
                );
                self.diags.push(Diagnostic::error(message));
            }
            reported.extend(cycle);
            let rhs = bindings[start].1;
            if let Node::Call(c) = self.module.node(rhs)
                && let Some(&body) = c.args.first()
            {
                self.recursive_bodies.insert(body);
            }
            self.inferred.insert(
                rhs,
                (Type::Failed("recursive definition".into()), Phase::Fixed),
            );
        }
    }

    fn finish_module(&mut self) -> Vec<Diagnostic> {
        // Check the declared boundary after tracing the whole module. A
        // substitution at a call site can temporarily make a valid input fixed.
        for index in 0..self.module.node_count() {
            let id = flatppl_core::Idx::from_usize(index);
            if let Node::Call(call) = self.module.node(id)
                && call.is_reification()
                && let Some((ty, _)) = self.inferred.get(&id)
                && !matches!(ty, Type::Failed(_))
                && let Some(Inputs::Spec(entries)) = &call.inputs
            {
                for (_, target) in entries.iter() {
                    if target.ns == RefNs::SelfMod
                        && let Some(binding) = self.module.binding_by_name(target.name)
                        && self.lookup_phase(self.module.binding(binding).rhs) == Some(Phase::Fixed)
                    {
                        self.diags.push(Diagnostic::error_at(
                            id,
                            format!(
                                "boundary input `{}` has fixed phase; use a parametric or stochastic node (spec §04)",
                                self.module.resolve(target.name)
                            ),
                        ));
                    }
                }
            }
        }
        // Level-aware flush into the module's annotation side-tables.
        for (&node, catalogue) in &self.module_catalogue_refs {
            let member = match catalogue.id {
                Some(member) => flatppl_core::MemberRef::Catalogue(member),
                None => flatppl_core::MemberRef::External,
            };
            self.module.set_member(node, member);
        }
        for (id, entries) in self.auto_inputs.pop().unwrap() {
            self.module.set_auto_inputs(id, entries);
        }
        // Move completed annotations into the module as natural value sets
        // are derived, without cloning either table.
        for (id, (ty, phase)) in std::mem::take(&mut self.inferred).into_entries() {
            if self.level >= Level::Valueset {
                // Total discipline (spec §11): a value-typed node's set is at
                // least the type's natural extent — fall back where no producer
                // established anything finer. One chokepoint; producers stay
                // refinement-only.
                let stored = self.vsets.get(&id);
                if stored.is_none() || stored == Some(&ValueSet::Unknown) {
                    let natural = ValueSet::natural_of(&ty);
                    if natural != ValueSet::Unknown {
                        self.vsets.insert(id, natural);
                    }
                }
            }
            self.module.set_phase(id, phase);
            if self.level >= Level::Type {
                self.module.set_type(id, ty);
            }
        }
        if self.level >= Level::Valueset {
            for (id, set) in std::mem::take(&mut self.vsets).into_entries() {
                self.module.set_valueset(id, set);
            }
        }
        // Drain dependency diagnostics accumulated during this run (cross-module
        // cycle errors and other dep-level errors). Module frames store child
        // diagnostics here after each dependency walk; draining ensures they
        // propagate up through every level of the import chain.
        self.diags.extend(
            self.session
                .drain_dep_diags()
                .into_iter()
                .map(|mut diagnostic| {
                    // A dependency's arena handles cannot identify nodes in this module.
                    diagnostic.node = None;
                    diagnostic
                }),
        );
        std::mem::take(&mut self.diags)
    }

    /// The inferred type of an already-visited node (ops rules use this to
    /// look through reified bodies).
    pub(crate) fn lookup_type(&self, id: NodeId) -> Option<&Type> {
        self.inferred.get(&id).map(|(ty, _)| ty)
    }

    /// The inferred phase of an already-visited node. `None` while the walk has
    /// not reached it — the module's own annotations are not written until the
    /// final flush, so an ops rule must read the live table, not `Module`.
    /// A caller pruning on this must treat `None` as "do not prune".
    pub(crate) fn lookup_phase(&self, id: NodeId) -> Option<Phase> {
        self.inferred.get(&id).map(|(_, phase)| *phase)
    }

    /// The cross-module callable body-result type recorded for `id`, if `id`
    /// is a `RefNs::Module` reference to a reified-callable binding. `None`
    /// for local callables (their body is looked up by node instead).
    pub(crate) fn module_callable_result(&self, id: NodeId) -> Option<&Type> {
        self.module_callable_results.get(&id)
    }

    pub(crate) fn module_callable_interface(
        &self,
        id: NodeId,
    ) -> Option<&crate::callable::Interface> {
        self.module_callable_interfaces.get(&id)
    }

    pub(crate) fn module_set_element(&self, id: NodeId) -> Option<&Type> {
        self.module_set_elements.get(&id)
    }

    /// The catalogue signature recorded for `id`, if `id` is a `RefNs::Module`
    /// reference resolved to a §09 standard-module binding. `None` otherwise.
    /// The user-call path reads this to lower the sig with concrete call args.
    pub(crate) fn module_catalogue_ref(&self, id: NodeId) -> Option<&crate::modules::CatalogueRef> {
        self.module_catalogue_refs.get(&id)
    }

    /// The inferred value set of an already-visited node (`Unknown` when the
    /// walk has not established one).
    pub(crate) fn lookup_valueset(&self, id: NodeId) -> ValueSet {
        self.vsets.get(&id).cloned().unwrap_or(ValueSet::Unknown)
    }

    /// Record a node's value set (no-op below `Level::Valueset`).
    pub(crate) fn set_vset(&mut self, id: NodeId, set: ValueSet) {
        if self.level >= Level::Valueset {
            self.vsets.insert(id, set);
        }
    }

    /// §04 auto-trace for a boundary-less `functionof` / `kernelof`: its inputs
    /// are the `elementof` parametric-phase leaves of the body's ancestor
    /// subgraph, in **canonical order (sorted by name)** so a converter's
    /// incidental build order (e.g. pyhf JSON sample/modifier order) never leaks
    /// into the input list. Fixed-phase ancestors (`external` / `load_data` /
    /// literals) are closed over — pruned via the phase table. Every ancestor's
    /// phase is already memoised when this runs (the reification's children are
    /// traced before its op rule), so the walk reads, never recurses, inference.
    /// Returns the local `elementof` leaf inputs and a flag set if the trace
    /// reached a parametric **cross-module** dependency. Reification is
    /// module-local (spec §04): a parametric value reached through a
    /// loaded-module reference cannot become an input, so the caller turns the
    /// flag into a static error.
    pub(crate) fn collect_auto_inputs(&self, body: NodeId) -> (Vec<(Symbol, Ref)>, bool) {
        // Keyed by leaf name (dedup + canonical sort).
        let mut leaves: BTreeMap<String, Ref> = BTreeMap::new();
        let mut cross_module = false;
        let mut visited: HashSet<NodeId> = HashSet::new();
        self.walk_auto(body, &mut leaves, &mut cross_module, &mut visited);
        (
            leaves.into_values().map(|r| (r.name, r)).collect(),
            cross_module,
        )
    }

    /// Iterative ancestor walk for [`collect_auto_inputs`], following `self`
    /// references across binding boundaries and recording each `elementof`
    /// leaf binding's name once (`leaves`, keyed by name → sorted + deduped);
    /// sets `cross_module` if it reaches a parametric loaded-module reference.
    fn walk_auto(
        &self,
        id: NodeId,
        leaves: &mut BTreeMap<String, Ref>,
        cross_module: &mut bool,
        visited: &mut HashSet<NodeId>,
    ) {
        let mut pending = vec![id];
        while let Some(id) = pending.pop() {
            if !visited.insert(id) {
                continue;
            }
            // A fixed-phase subgraph has no `elementof` ancestor (spec §04) — prune.
            // (Absent phase ⇒ don't prune: soundly does extra work, never skips.)
            if self.lookup_phase(id) == Some(Phase::Fixed) {
                continue;
            }
            // Cached reference chains can be arbitrarily deep even when inference
            // itself never recurses. Keep their traversal on the heap.
            let children: Vec<NodeId> = match self.module.node(id) {
                Node::Ref(r) if r.ns == RefNs::SelfMod => match self.module.binding_by_name(r.name)
                {
                    Some(b) => {
                        let rhs = self.module.binding(b).rhs;
                        if is_elementof(self.module, rhs) {
                            // A parametric leaf: record the binding (by name); do not
                            // descend into the `elementof` set argument.
                            leaves.insert(
                                self.module.resolve(r.name).to_string(),
                                Ref {
                                    ns: RefNs::SelfMod,
                                    name: r.name,
                                },
                            );
                            Vec::new()
                        } else {
                            vec![rhs]
                        }
                    }
                    None => Vec::new(),
                },
                // A parametric cross-module dependency. Reification is module-local
                // (spec §04): such a value cannot become a reified input — flag it so
                // the caller errors. (A FIXED cross-module ref was pruned above, so
                // reaching here means the referenced binding is parametric.)
                Node::Ref(r) if matches!(r.ns, RefNs::Module(_)) => {
                    *cross_module = true;
                    Vec::new()
                }
                Node::Call(call) => {
                    let mut c = Vec::new();
                    if let CallHead::User(callee) = call.head {
                        c.push(callee);
                    }
                    c.extend(call.args.iter().copied());
                    c.extend(call.named.iter().map(|n| n.value));
                    c.extend(self.module.derivative_boundary_nodes(id));
                    c
                }
                // Lit / Const / Hole / Axis / Ref(%local) carry no parametric leaves
                // (a `%local` placeholder is a Spec-boundary input, never auto).
                _ => Vec::new(),
            };
            pending.extend(children.into_iter().rev());
        }
    }

    fn enter_binding(&mut self, id: BindingId) -> bool {
        if !self.active_bindings.insert(id) {
            let path: Vec<&str> = self
                .in_progress
                .iter()
                .map(|&b| self.module.resolve(self.module.binding(b).name))
                .collect();
            let name = self
                .module
                .resolve(self.module.binding(id).name)
                .to_string();
            self.diags.push(Diagnostic::error(format!(
                "binding `{name}` is part of a reference cycle ({})",
                path.join(" → ")
            )));
            let ty = Type::Failed("reference cycle".into());
            let rhs = self.module.binding(id).rhs;
            self.inferred.insert(rhs, (ty.clone(), Phase::Fixed));
            return false;
        }
        self.in_progress.push(id);
        true
    }

    /// Rules run after their dependencies finish. Reading an annotation must
    /// never launch another trace or cross a substituted boundary.
    pub(crate) fn node_annotation(&self, id: NodeId) -> (Type, Phase) {
        self.inferred
            .get(&id)
            .expect("inference dependency must be complete")
            .clone()
    }

    pub(crate) fn is_substituted(&self, id: NodeId) -> bool {
        self.seeds.contains_key(&id)
    }

    pub(crate) fn is_promoted_input(&self, name: Symbol) -> bool {
        self.promoted_inputs
            .get_or_init(|| flatppl_core::query::promoted_input_names(self.module))
            .contains(&name)
    }

    /// Whether some function or kernel of this module lists the binding as an input.
    pub(crate) fn is_callable_input(&self, name: Symbol) -> bool {
        self.callable_inputs
            .get_or_init(|| flatppl_core::query::callable_input_names(self.module))
            .contains(&name)
    }

    fn drain_work(&mut self, work: &mut Vec<Work>) {
        while let Some(step) = work.pop() {
            match step {
                Work::Binding(binding) => {
                    let rhs = self.module.binding(binding).rhs;
                    if !self.inferred.contains_key(&rhs) && self.enter_binding(binding) {
                        work.push(Work::LeaveBinding(binding));
                        work.push(Work::Enter(rhs));
                    }
                }
                Work::LeaveBinding(binding) => {
                    self.in_progress.pop();
                    self.active_bindings.remove(&binding);
                }
                Work::Finish(node) => {
                    // A cycle marker keeps its failed type, but the operation
                    // still runs its independent checks (e.g. arity).
                    self.finish_node(node, work);
                }
                Work::ResumeBody(frame) => {
                    let (ty, phase) = self.node_annotation(frame.body);
                    let vset = self.lookup_valueset(frame.body);
                    self.auto_inputs.pop();
                    if let Some(key) = frame.memo_key
                        && ops::first_failed(&ty).is_none()
                    {
                        let memo = self.body_memos.get_mut(&frame.body).unwrap();
                        // A polymorphic body can see arbitrarily many signatures.
                        if memo.results.len() < 8 {
                            memo.results.push(BodySpecialization {
                                key,
                                annotation: (ty.clone(), phase),
                                valueset: vset.clone(),
                            });
                        }
                    }
                    // A substituted body whose type FAILED reports its errors for the
                    // call: without them the refusal leaves a `%failed` at exit 0. A body
                    // that still types keeps them local, since a speculative substitution
                    // can fail a subterm the call's type does not use. The value-set pass
                    // re-runs bodies it already typed, so only the type pass reports.
                    let failed = matches!(frame.resume, CallResume::Type(..))
                        && ops::first_failed(&ty).is_some();
                    let body_errors: Vec<Diagnostic> = std::mem::take(&mut self.diags)
                        .into_iter()
                        .filter(|d| failed && d.severity == crate::Severity::Error)
                        .collect();
                    self.restore_scope(frame.scope);
                    for diag in body_errors {
                        if !self.diags.contains(&diag) {
                            self.diags.push(diag);
                        }
                    }
                    match frame.resume {
                        CallResume::Type(mut call, resume) => {
                            if self.level >= Level::Valueset {
                                call.body_result = Some(Box::new(InferredBody {
                                    body: frame.body,
                                    seeds: frame.seeds,
                                    targets: frame.targets,
                                    result: (ty.clone(), vset.clone()),
                                }));
                            }
                            let step = resume(self, (ty, vset));
                            self.finish_call_type(call, step, work);
                        }
                        CallResume::Valueset(call, result, phase, resume) => {
                            let step = resume(self, (ty, vset));
                            self.finish_call_valueset(call, result, phase, step, work);
                        }
                    }
                }
                Work::ResumeModule(frame) => {
                    // Read set ASTs while the dependency's substitutions and
                    // imported metadata still belong to this inference scope.
                    let exported: Vec<_> =
                        self.module.public_bindings().map(|(_, b)| b.rhs).collect();
                    let interfaces = exported
                        .iter()
                        .filter_map(|&node| {
                            crate::callable::interface(self, node)
                                .map(|interface| (node, interface))
                        })
                        .collect();
                    let sets = exported
                        .into_iter()
                        .filter_map(|node| {
                            if self.lookup_type(node) != Some(&Type::Any) {
                                return None;
                            }
                            let element = ops::set_element_type(self, Some(node));
                            (!matches!(element, Type::Deferred | Type::Failed(_))).then(|| {
                                (node, (element, ops::set_expr_valueset(self, Some(node))))
                            })
                        })
                        .collect();
                    let diags = self.finish_module();
                    self.session.push_dep_diags(diags);
                    let dependency = std::mem::replace(self.module, frame.module);
                    self.kernel_tag_nodes = frame.kernel_tag_nodes;
                    self.auto_inputs = frame.auto_inputs;
                    self.body_memos = frame.body_memos;
                    self.restore_scope(frame.scope);
                    self.session
                        .finish_dependency(frame.key.clone(), dependency, sets, interfaces);
                    let result = self.session.resolved_binding(
                        self.module,
                        &frame.key,
                        &frame.path,
                        &frame.binding,
                    );
                    self.record_resolution(frame.node, result);
                }
                Work::ResumeImportedCall(frame) => {
                    let (ty, phase) = self.node_annotation(frame.root);
                    let set = self.lookup_valueset(frame.root);
                    let failed = ops::first_failed(&ty).is_some();
                    let errors = std::mem::take(&mut self.diags);
                    let dependency = std::mem::replace(self.module, frame.module);
                    self.kernel_tag_nodes = frame.kernel_tag_nodes;
                    self.auto_inputs = frame.auto_inputs;
                    self.body_memos = frame.body_memos;
                    self.restore_scope(frame.scope);
                    let result = crate::modules::reintern_resolved(
                        self.module,
                        &dependency,
                        Resolved {
                            ty,
                            phase,
                            vset: set,
                            result: None,
                            set_element: None,
                            catalogue: None,
                            interface: None,
                        },
                    );
                    self.session.finish_callable_scope(CallableWorkspace {
                        module: dependency,
                        kernel_tags: frame.workspace_tags,
                        axis_errors: frame.workspace_axis_errors,
                        bindings: frame.workspace_bindings,
                    });
                    if failed {
                        for diag in errors
                            .into_iter()
                            .filter(|d| d.severity == crate::Severity::Error)
                        {
                            self.diags
                                .push(Diagnostic::error_at(frame.id, diag.message));
                        }
                    }
                    self.set_vset(frame.id, result.vset);
                    self.inferred.insert(frame.id, (result.ty, result.phase));
                }
                Work::Enter(node) => {
                    if let Some((ty, phase, vset)) = self.seeds.get(&node).cloned() {
                        self.inferred.insert(node, (ty, phase));
                        self.set_vset(node, vset);
                        continue;
                    }
                    if self.inferred.contains_key(&node) {
                        continue;
                    }
                    work.push(Work::Finish(node));
                    match self.module.node(node) {
                        Node::Ref(r) if r.ns == RefNs::SelfMod => {
                            if let Some(binding) = self.module.binding_by_name(r.name) {
                                let rhs = self.module.binding(binding).rhs;
                                if !self.inferred.contains_key(&rhs) && self.enter_binding(binding)
                                {
                                    work.push(Work::LeaveBinding(binding));
                                    work.push(Work::Enter(rhs));
                                }
                            }
                        }
                        Node::Ref(r) if matches!(r.ns, RefNs::Module(_)) => {
                            let RefNs::Module(alias) = r.ns else {
                                unreachable!()
                            };
                            for (_, value) in self
                                .session
                                .substitutions_of(self.module, alias)
                                .into_iter()
                                .rev()
                            {
                                work.push(Work::Enter(value));
                            }
                        }
                        expression => {
                            let start = work.len();
                            work.extend(
                                self.module
                                    .derivative_boundary_nodes(node)
                                    .iter()
                                    .copied()
                                    .map(Work::Enter),
                            );
                            expression.for_each_child(|child| work.push(Work::Enter(child)));
                            work[start..].reverse();
                        }
                    }
                }
            }
        }
    }

    fn finish_node(&mut self, id: NodeId, work: &mut Vec<Work>) {
        match self.module.node(id).clone() {
            Node::Call(call) => self.start_call(id, call, work),
            Node::Ref(Ref {
                ns: RefNs::Module(alias),
                name,
            }) => {
                let binding = self.module.resolve(name).to_string();
                let seeds = self.subst_annos_for(alias);
                match self.session.resolve(self.module, alias, &binding, &seeds) {
                    Ok(Resolution::Ready(result)) => self.record_resolution(id, Ok(result)),
                    Err(error) => self.record_resolution(id, Err(error)),
                    Ok(Resolution::Infer(dependency)) => self.start_module(id, *dependency, work),
                }
            }
            node => self.infer_node_inner(id, node),
        }
    }

    fn start_module(&mut self, node: NodeId, dependency: Dependency, work: &mut Vec<Work>) {
        let Dependency {
            module,
            seeds,
            key,
            path,
            binding,
        } = dependency;
        let scope = self.suspend_scope();
        let module = std::mem::replace(self.module, module);
        let (tags, reachable) = collect_kernel_tag_nodes(self.module);
        let kernel_tag_nodes = std::mem::replace(&mut self.kernel_tag_nodes, Rc::new(tags));
        let auto_inputs = std::mem::replace(&mut self.auto_inputs, vec![HashMap::new()]);
        self.reserve_annotations(reachable);
        self.seed_inputs(&seeds);
        self.initialize_module();
        work.push(Work::ResumeModule(Box::new(ModuleFrame {
            node,
            module,
            scope,
            kernel_tag_nodes,
            auto_inputs,
            key,
            path,
            binding,
            body_memos: std::mem::take(&mut self.body_memos),
        })));
        self.schedule_bindings(work);
    }

    fn record_resolution(&mut self, node: NodeId, result: Result<Resolved, String>) {
        let result = match result {
            Ok(res) => {
                if let Some(result) = res.result {
                    self.module_callable_results.insert(node, result);
                }
                if let Some(interface) = res.interface {
                    self.module_callable_interfaces.insert(node, interface);
                }
                if let Some(element) = res.set_element {
                    self.module_set_elements.insert(node, element);
                }
                if let Some(catalogue) = res.catalogue {
                    self.module_catalogue_refs.insert(node, catalogue);
                }
                self.set_vset(node, res.vset);
                (res.ty, res.phase)
            }
            Err(message) => {
                self.diags.push(Diagnostic::error_at(node, message));
                (Type::Failed("cross-module resolution".into()), Phase::Fixed)
            }
        };
        self.inferred.insert(node, result);
    }

    fn infer_node_inner(&mut self, id: NodeId, node: Node) {
        let (ty, phase) = match &node {
            Node::Lit(s) => {
                self.set_vset(id, ops::literal_valueset(s));
                (ops::literal_type(s), Phase::Fixed)
            }
            Node::Const(sym) => {
                let name = self.module.resolve(*sym);
                // A bare atom is the `base` namespace: the parser emits one for
                // every unqualified name it did not find among the module's
                // bindings (`syntax::parser::resolve_bare_name`). If it is not a
                // built-in either, the name resolves nowhere and §04 "Name
                // resolution" makes that a static error — without this arm
                // `const_type` hands the unknown name `Type::Any`, inference
                // absorbs it as a `%fixed` scalar, and the determiniser lowers a
                // FREE VARIABLE into FlatPDL. The `self.`-qualified spelling of
                // the same mistake has always errored ("unresolved reference").
                // One exemption: a distribution constructor in kernel-TAG
                // position. §09 members are not in the `base` namespace, but the
                // determiniser emits one BARE as a tag and re-runs inference over
                // its own output — see `collect_kernel_tag_nodes`.
                let is_tag = self.kernel_tag_nodes.contains(&id)
                    && crate::builtins::is_kernel_tag_name(name);
                if !is_tag && !crate::builtins::is_base_name(name) {
                    self.diags.push(Diagnostic::error_at(
                        id,
                        format!(
                            "unresolvable name `{name}`: not a binding in this module and not a \
                             FlatPPL built-in (spec §04 \"Name resolution\")"
                        ),
                    ));
                    (Type::Failed("unresolvable name".into()), Phase::Fixed)
                } else {
                    let value = self.module.const_ref(id);
                    self.set_vset(id, ops::const_valueset(value));
                    (ops::const_type(value), Phase::Fixed)
                }
            }
            Node::Ref(r) => match r.ns {
                RefNs::SelfMod => match self.module.binding_by_name(r.name) {
                    Some(b) => {
                        let rhs = self.module.binding(b).rhs;
                        let result = self.node_annotation(rhs);
                        let set = self.lookup_valueset(rhs);
                        self.set_vset(id, set);
                        result
                    }
                    None => {
                        let name = self.module.resolve(r.name).to_string();
                        self.diags.push(Diagnostic::error_at(
                            id,
                            format!("unresolved reference `{name}`"),
                        ));
                        (Type::Failed("unresolved reference".into()), Phase::Fixed)
                    }
                },
                // A placeholder is implicitly `elementof(anything)` (spec §04
                // "Placeholder variables") — unconstrained, parametric.
                RefNs::Local => {
                    self.set_vset(id, ValueSet::Anything);
                    (Type::Any, Phase::Parametric)
                }
                RefNs::Module(_) => unreachable!("module references use scheduler frames"),
            },
            Node::Hole | Node::Axis(_) => {
                self.set_vset(id, ValueSet::Unknown);
                (Type::Any, Phase::Fixed)
            }
            Node::Call(_) => unreachable!("calls use scheduler frames"),
            Node::Packed(p) => {
                self.set_vset(id, ops::packed_valueset(p));
                (ops::packed_type(p), Phase::Fixed)
            }
        };
        self.inferred.insert_if_absent(id, (ty, phase));
    }

    fn start_call(&mut self, id: NodeId, call: Call, work: &mut Vec<Work>) {
        // Children first: callee (user calls), positional, named.
        let callee = match call.head {
            CallHead::User(callee) => Some((callee, self.node_annotation(callee))),
            CallHead::Builtin(_) | CallHead::Member(_) | CallHead::Unresolved(_) => None,
        };
        let args: Vec<(NodeId, Type, Phase)> = call
            .args
            .iter()
            .map(|&a| {
                let (t, p) = self.node_annotation(a);
                (a, t, p)
            })
            .collect();
        let named: Vec<(Symbol, NodeId, Type, Phase)> = call
            .named
            .iter()
            .map(|n| {
                let (t, p) = self.node_annotation(n.value);
                (n.name, n.value, t, p)
            })
            .collect();

        self.validate_load_assigns(&call);

        // The §04 ancestor rule: a call's phase is the join of its inputs'
        // phases, except where the op itself introduces a phase.
        let joined = callee
            .iter()
            .map(|(_, (_, p))| *p)
            .chain(args.iter().map(|(_, _, p)| *p))
            .chain(named.iter().map(|(_, _, _, p)| *p))
            .chain(
                self.module
                    .derivative_boundary_nodes(id)
                    .iter()
                    .map(|&node| self.node_annotation(node).1),
            )
            .fold(Phase::Fixed, join_phase);

        let callee = callee.map(|(n, tp)| (n, tp.0));
        let step = ops::call_rule(self, id, &call, callee.clone(), &args, &named, joined);
        let refused = matches!(&step, RuleStep::Ready((ty, _)) if ops::first_failed(ty).is_some());
        if !refused {
            if let Some((callee_node, Type::Function { .. } | Type::Kernel { .. })) = &callee
                && self.start_imported_call(id, &call, *callee_node, &args, &named, work)
            {
                return;
            }
            if matches!(call.head, CallHead::Builtin(BuiltinId::Broadcast))
                && let Some((callback, Type::Function { .. }, _)) = args.first()
                && self.start_imported_call(id, &call, *callback, &args[1..], &named, work)
            {
                return;
            }
        }
        let frame = CallFrame {
            id,
            call,
            callee,
            args,
            named,
            body_result: None,
        };
        self.finish_call_type(frame, step, work);
    }

    fn start_imported_call(
        &mut self,
        id: NodeId,
        call: &Call,
        callee: NodeId,
        args: &[ops::ArgInfo],
        named: &[ops::NamedInfo],
        work: &mut Vec<Work>,
    ) -> bool {
        let resolved = ops::resolve_binding_refs(self, callee);
        let Node::Ref(Ref {
            ns: RefNs::Module(alias),
            name,
        }) = *self.module.node(resolved)
        else {
            return false;
        };
        let substitutions = self.subst_annos_for(alias);
        let Some((workspace, mut seeds)) =
            self.session
                .callable_scope(self.module, alias, name, &substitutions)
        else {
            return false;
        };
        let CallableWorkspace {
            module: mut dependency,
            kernel_tags,
            axis_errors,
            bindings,
        } = workspace;
        let callee_name = dependency.intern(self.module.resolve(name));
        let local = dependency.alloc(Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name: callee_name,
        }));
        let mut positional: Vec<_> = args
            .iter()
            .map(|(n, t, p)| self.imported_argument(&mut dependency, &mut seeds, *n, t, *p))
            .collect();
        let named_nodes: Vec<_> = named
            .iter()
            .map(|(_, n, t, p)| self.imported_argument(&mut dependency, &mut seeds, *n, t, *p))
            .collect();
        let keywords = call
            .named
            .iter()
            .zip(named_nodes)
            .map(|(n, value)| flatppl_core::NamedArg {
                kind: n.kind,
                name: dependency.intern(self.module.resolve(n.name)),
                value,
            })
            .collect();
        let head = if matches!(
            call.head,
            CallHead::Builtin(_) | CallHead::Member(_) | CallHead::Unresolved(_)
        ) {
            positional.insert(0, local);
            CallHead::Builtin(flatppl_core::BuiltinId::Broadcast)
        } else {
            CallHead::User(local)
        };
        let root = dependency.alloc(Node::Call(Call {
            head,
            args: positional.into_boxed_slice(),
            named: keywords,
            inputs: None,
        }));
        let scope = self.suspend_scope();
        let module = std::mem::replace(self.module, dependency);
        let kernel_tag_nodes =
            std::mem::replace(&mut self.kernel_tag_nodes, Rc::clone(&kernel_tags));
        let auto_inputs = std::mem::replace(&mut self.auto_inputs, vec![HashMap::new()]);
        self.seed_inputs(&seeds);
        for (node, diag) in axis_errors.iter() {
            self.inferred.insert(
                *node,
                (Type::Failed("axis out of position".into()), Phase::Fixed),
            );
            self.diags.push(diag.clone());
        }
        work.push(Work::ResumeImportedCall(Box::new(ImportedCallFrame {
            id,
            root,
            module,
            scope,
            kernel_tag_nodes,
            auto_inputs,
            workspace_tags: kernel_tags,
            workspace_axis_errors: axis_errors,
            workspace_bindings: bindings,
            body_memos: std::mem::take(&mut self.body_memos),
        })));
        work.push(Work::Enter(root));
        true
    }

    fn imported_argument(
        &self,
        dependency: &mut Module,
        seeds: &mut Vec<(NodeId, Resolved)>,
        node: NodeId,
        ty: &Type,
        phase: Phase,
    ) -> NodeId {
        let source = ops::resolve_binding_refs(self, node);
        if let Node::Call(call) = self.module.node(source)
            && let CallHead::Builtin(head) = call.head
            && matches!(head, BuiltinId::Record | BuiltinId::Tuple)
            && call.inputs.is_none()
            && call
                .args
                .iter()
                .chain(call.named.iter().map(|n| &n.value))
                .all(|child| self.inferred.contains_key(child))
        {
            let call = call.clone();
            let args = call
                .args
                .iter()
                .map(|&child| {
                    let (ty, phase) = self.node_annotation(child);
                    self.seed_imported_argument(dependency, seeds, child, &ty, phase)
                })
                .collect();
            let named = call
                .named
                .iter()
                .map(|field| {
                    let (ty, phase) = self.node_annotation(field.value);
                    let value =
                        self.seed_imported_argument(dependency, seeds, field.value, &ty, phase);
                    flatppl_core::NamedArg {
                        kind: field.kind,
                        name: dependency.intern(self.module.resolve(field.name)),
                        value,
                    }
                })
                .collect();
            return dependency.alloc(Node::Call(Call {
                head: CallHead::Builtin(head),
                args,
                named,
                inputs: None,
            }));
        }
        self.seed_imported_argument(dependency, seeds, node, ty, phase)
    }

    fn seed_imported_argument(
        &self,
        dependency: &mut Module,
        seeds: &mut Vec<(NodeId, Resolved)>,
        node: NodeId,
        ty: &Type,
        phase: Phase,
    ) -> NodeId {
        let res = Resolved {
            ty: ty.clone(),
            phase,
            vset: self.lookup_valueset(node),
            result: None,
            set_element: None,
            catalogue: None,
            interface: crate::callable::interface(self, node),
        };
        let res = crate::modules::reintern_resolved(dependency, self.module, res);
        let target = dependency.alloc(Node::Hole);
        seeds.push((target, res));
        target
    }

    fn start_body(
        &mut self,
        body: NodeId,
        seeds: Vec<(NodeId, Resolved)>,
        targets: Option<Box<LocalTargets>>,
        resume: CallResume,
        work: &mut Vec<Work>,
    ) {
        let scope = self.suspend_scope();
        self.seed_inputs(&seeds);
        self.callable_inputs = Rc::clone(&scope.callable_inputs);
        // A same-module body remains inside the enclosing reification boundary.
        // New arguments override inherited substitutions at the same node.
        for (&node, annotation) in &scope.seeds {
            self.seeds.entry(node).or_insert_with(|| annotation.clone());
        }
        self.auto_inputs.push(HashMap::new());
        let seeds = if self.level >= Level::Valueset && matches!(&resume, CallResume::Type(..)) {
            seeds
        } else {
            Vec::new()
        };
        let recursive = self.recursive_bodies.contains(&body);
        if recursive {
            // Already reported once for the definition; every call fails with it.
            self.inferred.insert(
                body,
                (Type::Failed("recursive definition".into()), Phase::Fixed),
            );
        }
        let mut memo_key = None;
        if !recursive {
            self.body_memos
                .entry(body)
                .or_insert_with(|| BodyMemo::new(self.module, self.session, body));
            let memo = &self.body_memos[&body];
            // A new body scope reads only effective substitutions on its ancestor graph.
            let mut seeds: Vec<_> = self
                .seeds
                .iter()
                .filter(|(node, _)| memo.reachable.binary_search(node).is_ok())
                .map(|(&node, annotation)| BodySeed {
                    node,
                    annotation: annotation.clone(),
                    interface: self.module_callable_interfaces.get(&node).cloned(),
                })
                .collect();
            seeds.sort_unstable_by_key(|seed| seed.node);
            let key = BodyKey {
                seeds,
                auto_inputs: memo
                    .auto_nodes
                    .iter()
                    .map(|&node| self.auto_inputs_of(node).map(Box::from))
                    .collect(),
            };
            if let Some(result) = memo.results.iter().find(|result| result.key == key) {
                let set = result.valueset.clone();
                self.inferred.insert(body, result.annotation.clone());
                self.set_vset(body, set);
            } else {
                memo_key = Some(key);
            }
        }
        work.push(Work::ResumeBody(Box::new(BodyFrame {
            body,
            memo_key,
            seeds,
            targets,
            scope,
            resume,
        })));
        if !self.inferred.contains_key(&body) {
            work.push(Work::Enter(body));
        }
    }

    fn finish_call_type(
        &mut self,
        mut call: CallFrame,
        step: RuleStep<(Type, Phase)>,
        work: &mut Vec<Work>,
    ) {
        match step {
            RuleStep::Ready((ty, phase)) => {
                let valueset = if self.level >= Level::Valueset {
                    ops::call_valueset(
                        self,
                        &call.call,
                        call.callee.as_ref(),
                        &call.args,
                        &call.named,
                        &ty,
                        call.body_result
                            .as_ref()
                            .and_then(|result| result.targets.as_deref()),
                    )
                } else {
                    RuleStep::Ready(ValueSet::Unknown)
                };
                if let Some(result) = &mut call.body_result {
                    result.targets = None;
                }
                self.finish_call_valueset(call, ty, phase, valueset, work);
            }
            RuleStep::InferBody {
                body,
                seeds,
                targets,
                resume,
            } => {
                call.body_result = None;
                self.start_body(body, seeds, targets, CallResume::Type(call, resume), work);
            }
        }
    }

    fn finish_call_valueset(
        &mut self,
        mut call: CallFrame,
        ty: Type,
        phase: Phase,
        step: RuleStep<ValueSet>,
        work: &mut Vec<Work>,
    ) {
        match step {
            RuleStep::Ready(set) => {
                self.set_vset(call.id, set);
                let ty = if self.level >= Level::Normalization {
                    ops::fill_mass(
                        self,
                        call.id,
                        &call.call,
                        call.callee.as_ref(),
                        ty,
                        &call.args,
                        &call.named,
                    )
                } else {
                    ty
                };
                self.inferred.insert_if_absent(call.id, (ty, phase));
            }
            RuleStep::InferBody {
                body,
                seeds,
                targets: _,
                resume,
            } => {
                // Type and value-set rules can request the same substituted body.
                // Retain their separate continuations, including broadcast lifting.
                if let Some(previous) = call.body_result.take()
                    && previous.matches(body, &seeds)
                {
                    let step = resume(self, previous.result);
                    self.finish_call_valueset(call, ty, phase, step, work);
                    return;
                }
                self.start_body(
                    body,
                    seeds,
                    None,
                    CallResume::Valueset(call, ty, phase, resume),
                    work,
                );
            }
        }
    }

    /// Validate `%assign` substitutions on a `load_module` call against spec §04
    /// (Module composition → Load-time substitution): each `%assign` name must
    /// designate an `external`/`elementof` **input** of the dependency, and the
    /// substitution value's phase must match the input's kind — `external` ←
    /// fixed, `elementof` ← parametric. Emits anchored errors on the offending
    /// value node. No-op for non-load calls and for `standard_module` (its
    /// dependency never enters the bundle, so the inner block is skipped).
    ///
    /// The data needed from `call` is cloned out first so the borrow is
    /// released before `self.diags.push` or `self.module.resolve` are called.
    fn validate_load_assigns(&mut self, call: &Call) {
        let load_check: Option<(String, Vec<(Symbol, NodeId)>)> =
            if let CallHead::Builtin(head) = call.head {
                if matches!(head, BuiltinId::LoadModule | BuiltinId::StandardModule) {
                    let path = crate::module_source(self.module, call).map(str::to_owned);
                    let assigns: Vec<(Symbol, NodeId)> = call
                        .named
                        .iter()
                        .filter(|n| n.kind == NamedKind::Assign)
                        .map(|n| (n.name, n.value))
                        .collect();
                    path.map(|p| (p, assigns))
                } else {
                    None
                }
            } else {
                None
            };
        // `call` borrow is fully released — safe to push diagnostics.
        if let Some((path, assigns)) = load_check
            && let Some(dep) = self.session.dep_for_literal(&path)
        {
            for (name_sym, value_node) in assigns {
                let input = self.module.resolve(name_sym).to_string();
                match dep_input_kind(dep, &input) {
                    // Spec §04: the LHS must name an *input* of the loaded
                    // module. No binding by that name → "has no input".
                    None => self.diags.push(Diagnostic::error_at(
                        value_node,
                        format!("module `{path}` has no input `{input}`"),
                    )),
                    // A binding exists but is an ordinary computed value, not
                    // an `external`/`elementof` input ("No other kinds of
                    // nodes … may be bound").
                    Some(InputKind::Other) => self.diags.push(Diagnostic::error_at(
                        value_node,
                        format!(
                            "`{input}` is not an input (`external`/`elementof`) of module `{path}`"
                        ),
                    )),
                    // An input: its phase governs what may bind to it —
                    // `external` ← fixed, `elementof` ← parametric — and
                    // (spec §04) the value's set must lie within the input's
                    // declared set.
                    Some(kind) => {
                        // Phase. The substitution value was inferred just
                        // above, so its phase is recorded; skip if not (never
                        // false-positive on a missing phase).
                        if let Some(value_phase) = self.lookup_phase(value_node) {
                            let required = kind.required_phase();
                            if value_phase != required {
                                self.diags.push(Diagnostic::error_at(
                                    value_node,
                                    format!(
                                        "{} `{input}` of module `{path}` may only be bound to \
                                             a {required} value (got {value_phase})",
                                        kind.describe()
                                    ),
                                ));
                            }
                        }
                        // Value set (only at `Level::Valueset`+). Conservative:
                        // flag only a *proven strict superset* — the value
                        // admits points outside the declared domain. Pairs the
                        // checker can't prove (incomparable / `Unknown` sets)
                        // are left alone, so no valid model is rejected.
                        if self.level >= Level::Valueset {
                            let declared = declared_input_set(dep, &input);
                            let value_set = self.lookup_valueset(value_node);
                            if is_concrete_set(&value_set)
                                && declared.subset_of(&value_set)
                                && !value_set.subset_of(&declared)
                            {
                                self.diags.push(Diagnostic::error_at(
                                    value_node,
                                    format!(
                                        "the substitution value set `{}` is wider than input \
                                             `{input}`'s declared set `{declared}` in module \
                                             `{path}` (spec §04: value sets must be compatible)",
                                        self.module.display_valueset(&value_set)
                                    ),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // (free helpers `InputKind` / `dep_input_kind` live at module scope below)

    /// Record a catalogue gap for `op`, once. Phase-only runs skip these —
    /// type gaps are irrelevant when types are not requested.
    pub(crate) fn note_gap(&mut self, name: &str) {
        if self.level == Level::Phase {
            return;
        }
        if self.noted_gaps.insert(name.to_string()) {
            self.diags.push(Diagnostic::note(format!(
                "no type rule for `{name}` yet — its calls are left %deferred"
            )));
        }
    }

    /// Record a note, once per distinct message.
    pub(crate) fn note_once_str(&mut self, message: &str) {
        if !self.diags.iter().any(|d| d.message == message) {
            self.diags.push(Diagnostic::note(message));
        }
    }

    /// Infer the substitution value nodes of `alias`'s load directive in this
    /// (importer) module's context, returning `(input-name, Resolved)` pairs.
    fn subst_annos_for(&mut self, alias: Symbol) -> Vec<(String, crate::modules::Resolved)> {
        let subs = self.session.substitutions_of(self.module, alias);
        subs.into_iter()
            .map(|(name, value)| {
                let (ty, phase) = self.node_annotation(value);
                let vset = self.lookup_valueset(value);
                (
                    name,
                    crate::modules::Resolved {
                        ty,
                        phase,
                        vset,
                        result: None,
                        set_element: None,
                        catalogue: None,
                        interface: crate::callable::interface(self, value),
                    },
                )
            })
            .collect()
    }
}

/// Is the node at `id` a bare `elementof(...)` call — a module parameter, the
/// parametric leaf of [`Inferencer::collect_auto_inputs`]?
fn is_elementof(module: &Module, id: NodeId) -> bool {
    match module.node(id) {
        Node::Call(c) => match c.head {
            CallHead::Builtin(h) => h == BuiltinId::Elementof,
            CallHead::Member(_) | CallHead::Unresolved(_) | CallHead::User(_) => false,
        },
        _ => false,
    }
}

/// How a loaded-module binding may be used as a substitution target (spec §04).
enum InputKind {
    /// `external(...)` — a load-time hyperparameter; bind a **fixed** value.
    External,
    /// `elementof(...)` — a model parameter; bind a **parametric** value.
    Elementof,
    /// An ordinary computed binding, not an input — may not be substituted.
    Other,
}

impl InputKind {
    /// The phase a substitution value must have to bind to this input.
    fn required_phase(&self) -> Phase {
        match self {
            InputKind::External => Phase::Fixed,
            InputKind::Elementof => Phase::Parametric,
            InputKind::Other => Phase::Fixed, // unreachable: Other is rejected earlier
        }
    }

    /// Human-readable label for the diagnostic ("external input" / "parameter …").
    fn describe(&self) -> &'static str {
        match self {
            InputKind::External => "external input",
            InputKind::Elementof => "parameter (`elementof`) input",
            InputKind::Other => "binding",
        }
    }
}

/// Classify the binding named `name` in dependency module `dep` for §04
/// substitution rules. `None` when no such binding exists ("has no input");
/// `Some(External|Elementof)` for a bare `external(...)`/`elementof(...)` input;
/// `Some(Other)` for any other binding (a non-input that may not be substituted).
fn dep_input_kind(dep: &Module, name: &str) -> Option<InputKind> {
    let (_, b) = dep.bindings().find(|(_, b)| dep.resolve(b.name) == name)?;
    let Node::Call(c) = dep.node(b.rhs) else {
        return Some(InputKind::Other);
    };
    let CallHead::Builtin(h) = c.head else {
        return Some(InputKind::Other);
    };
    Some(match dep.resolve(h) {
        "external" => InputKind::External,
        "elementof" => InputKind::Elementof,
        _ => InputKind::Other,
    })
}

/// The declared value-set of dependency input `name` — the set argument of its
/// `elementof(S)` / `external(S)` binding, read structurally (no inference, the
/// dep may be uninferred here). Covers the set-constant vocabulary and
/// literal-bound `interval`; anything else → `Unknown` (so the §04 value-set
/// check simply does not fire — conservative).
fn declared_input_set(dep: &Module, name: &str) -> ValueSet {
    let Some((_, b)) = dep.bindings().find(|(_, b)| dep.resolve(b.name) == name) else {
        return ValueSet::Unknown;
    };
    let Node::Call(c) = dep.node(b.rhs) else {
        return ValueSet::Unknown;
    };
    let CallHead::Builtin(h) = c.head else {
        return ValueSet::Unknown;
    };
    match dep.resolve(h) {
        "elementof" | "external" => set_const_node(dep, c.args.first().copied()),
        _ => ValueSet::Unknown,
    }
}

/// Read a constant set expression node (`reals`, `posreals`, …, or
/// `interval(lo, hi)` with literal bounds) into a [`ValueSet`]. `Unknown` for
/// anything non-constant — the foreign dep is not inferred here, so only the
/// statically-evident set vocabulary is recognised.
fn set_const_node(dep: &Module, node: Option<NodeId>) -> ValueSet {
    let Some(node) = node else {
        return ValueSet::Unknown;
    };
    match dep.node(node) {
        Node::Const(sym) => match dep.const_of(*sym) {
            Some(ConstRef::Builtin(BuiltinId::Reals)) => ValueSet::Reals,
            Some(ConstRef::Builtin(BuiltinId::Posreals)) => ValueSet::PosReals,
            Some(ConstRef::Builtin(BuiltinId::Nonnegreals)) => ValueSet::NonNegReals,
            Some(ConstRef::Builtin(BuiltinId::Unitinterval)) => ValueSet::UnitInterval,
            Some(ConstRef::Builtin(BuiltinId::Integers)) => ValueSet::Integers,
            Some(ConstRef::Builtin(BuiltinId::Posintegers)) => ValueSet::PosIntegers,
            Some(ConstRef::Builtin(BuiltinId::Nonnegintegers)) => ValueSet::NonNegIntegers,
            Some(ConstRef::Builtin(BuiltinId::Booleans)) => ValueSet::Booleans,
            Some(ConstRef::Builtin(BuiltinId::Complexes)) => ValueSet::Complexes,
            Some(ConstRef::Builtin(BuiltinId::Rngstates)) => ValueSet::RngStates,
            Some(ConstRef::Builtin(BuiltinId::Anything)) => ValueSet::Anything,
            _ => ValueSet::Unknown,
        },
        Node::Call(c) if matches!(c.head, CallHead::Builtin(BuiltinId::Interval)) => {
            let bound = |n: Option<NodeId>| match n.map(|n| dep.node(n)) {
                Some(Node::Lit(Scalar::Real(r))) => Some(*r),
                Some(Node::Lit(Scalar::Int(i))) => Some(*i as f64),
                Some(Node::Const(s))
                    if dep.const_of(*s) == Some(ConstRef::Builtin(BuiltinId::Inf)) =>
                {
                    Some(f64::INFINITY)
                }
                _ => None,
            };
            match (
                bound(c.args.first().copied()),
                bound(c.args.get(1).copied()),
            ) {
                (Some(lo), Some(hi)) => ValueSet::Interval(lo, hi),
                _ => ValueSet::Unknown,
            }
        }
        _ => ValueSet::Unknown,
    }
}

/// A set concrete enough to ground a §04 value-set comparison (not a
/// "don't-know" marker). `Anything` is excluded so an unconstrained value is
/// never flagged as a violation on its own.
fn is_concrete_set(vs: &ValueSet) -> bool {
    !matches!(
        vs,
        ValueSet::Deferred | ValueSet::Unknown | ValueSet::Anything
    )
}

/// `stochastic > parametric > fixed` (spec §04 phases).
pub(crate) fn join_phase(a: Phase, b: Phase) -> Phase {
    use Phase::*;
    match (a, b) {
        (Stochastic, _) | (_, Stochastic) => Stochastic,
        (Parametric, _) | (_, Parametric) => Parametric,
        (Fixed, Fixed) => Fixed,
    }
}

#[test]
fn chained_calls_reuse_every_body() {
    // Without reuse each level infers the next one twice, so the work doubles per function.
    let lib = flatppl_syntax::parse("g(x) = exp(x)").unwrap();
    let mut bundle = crate::ModuleBundle::new();
    bundle.insert("lib.flatppl", std::sync::Arc::new(lib));
    for last in ["sf.erfc(x)", "lib.g(x)", "undeclared(a = x)"] {
        let mut module = flatppl_syntax::parse(&format!(
            r#"sf = standard_module("special-functions", "0.1")
lib = load_module("lib.flatppl")
a = elementof(reals)
undeclared = functionof(exp(a))
f3(x) = {last}
f2(x) = f3(x + 1.0)
f1(x) = f2(x + 1.0)
y = f1(a)
"#
        ))
        .unwrap();
        let session = InferSession::new(&bundle);
        let mut inf = Inferencer::new(&mut module, Level::Shape, &session);
        inf.initialize_module();
        let mut work = Vec::new();
        inf.schedule_bindings(&mut work);
        inf.drain_work(&mut work);
        assert!(inf.diags.is_empty(), "{last}: {:?}", inf.diags);
        for name in ["f1", "f2", "f3"] {
            let (_, binding) = inf
                .module
                .bindings()
                .find(|(_, b)| inf.module.resolve(b.name) == name)
                .unwrap();
            let Node::Call(call) = inf.module.node(binding.rhs) else {
                unreachable!()
            };
            assert!(
                !inf.body_memos[&call.args[0]].results.is_empty(),
                "{name} is inferred again at every call when f3 calls {last}"
            );
        }
    }
}

#[test]
fn standard_member_reuse_distinguishes_ordered_and_named_callbacks() {
    // Both callbacks have type function(u, v). Only the first admits
    // positional arguments. The matrix shape alone cannot tell them apart.
    let mut module = flatppl_syntax::parse(
        r#"d = standard_module("distances", "0.1")
u = elementof(cartpow(reals, 2))
v = elementof(cartpow(reals, 2))
ordered_distance(u, v) = d.euclidean(u, v)
named_distance = functionof(d.euclidean(u, v))
pd(f, x) = d.pairwise_distance(f, x)
x = [[1.0,2.0], [3.0,4.0]]
a = pd(ordered_distance, x)
b = pd(named_distance, x)
c = pd(ordered_distance, x)
"#,
    )
    .unwrap();
    let bundle = crate::ModuleBundle::new();
    let session = InferSession::new(&bundle);
    let mut inf = Inferencer::new(&mut module, Level::Shape, &session);
    inf.initialize_module();
    let mut work = Vec::new();
    inf.schedule_bindings(&mut work);
    inf.drain_work(&mut work);

    let (_, binding) = inf
        .module
        .bindings()
        .find(|(_, b)| inf.module.resolve(b.name) == "pd")
        .unwrap();
    let Node::Call(call) = inf.module.node(binding.rhs) else {
        unreachable!()
    };
    let memo = &inf.body_memos[&call.args[0]];
    let interfaces: Vec<_> = memo
        .results
        .iter()
        .flat_map(|result| &result.key.seeds)
        .filter_map(|seed| seed.interface.as_ref())
        .collect();
    assert_eq!(interfaces.len(), 2, "{interfaces:?}");
    for interface in &interfaces {
        assert_eq!(interface.names, ["u", "v"]);
    }
    assert_ne!(interfaces[0].ordered, interfaces[1].ordered);
}
