//! The [`Module`] — owns the IR arena, the bindings, the interner, and the
//! (optional) annotation side-tables; exposes the read / build / annotate API.

use crate::id::{Arena, BindingId, Idx, Interner, NodeId, SecondaryMap, Symbol};
use crate::node::{CallHead, Node, Ref, RefNs};
use crate::ty::{Mass, Phase, Type, ValueSet};
use std::collections::{HashMap, HashSet};

mod serialization;

/// The trailing ` · <mass>` annotation for a measure/kernel type in
/// [`Module::display_type`]. An unknown or not-yet-inferred mass adds no
/// annotation (it would only be noise).
fn mass_suffix(mass: Mass) -> &'static str {
    match mass {
        Mass::Normalized => " · normalized",
        Mass::Finite => " · finite",
        Mass::LocallyFinite => " · locally-finite",
        Mass::Null => " · null",
        Mass::Unknown | Mass::Deferred => "",
    }
}

/// A single FlatPPL module: a flat, order-irrelevant set of named bindings over a
/// shared node arena, plus the interner and analysis side-tables.
///
/// **v1 stage model** (see `ARCHITECTURE.md` "Open"): a single `Module` with
/// *optional* annotation tables (filled by passes) + debug asserts, rather than a
/// type-state `Module<Stage>`. Promote to type-state only if drift forces it.
#[derive(Clone, Debug, Default)]
pub struct Module {
    interner: Interner,
    nodes: Arena<NodeId, Node>,
    /// Retain the decimal when printing the numeric value would change its digits.
    authored_literals: HashMap<NodeId, Node>,
    has_graph_ad: bool,
    has_checks: bool,
    /// Reference handles for derivative boundaries, used when specializing local parameters.
    derivative_boundaries: SecondaryMap<NodeId, Box<[NodeId]>>,
    bindings: Arena<BindingId, Binding>,
    /// Source / insertion order of bindings. FlatPPL is order-irrelevant; this is
    /// kept only for faithful round-tripping.
    order: Vec<BindingId>,
    by_name: HashMap<Symbol, BindingId>,

    // ---- annotation side-tables (empty until the producing pass fills them) ----
    /// Inferred type per node (`flatppl-infer`) — the FlatPIR `%meta` type slot.
    /// `%meta` is a transparent wrapper around any expression (spec §11), so
    /// annotations are keyed per node, not per call.
    types: SecondaryMap<NodeId, Type>,
    /// Inferred phase per node (`flatppl-infer`). Per-node, not per-binding: a
    /// binding's phase is just its RHS node's phase (see [`Module::binding_phase`]).
    phases: SecondaryMap<NodeId, Phase>,
    /// Inferred value set per node (`flatppl-infer`): a sound set containing the
    /// node's value (a measure node's support). The third `%meta` slot.
    valuesets: SecondaryMap<NodeId, ValueSet>,
    /// Source span per node (`flatppl-syntax`), for diagnostics / DAG back-refs.
    spans: SecondaryMap<NodeId, Span>,
    /// Filled `%autoinputs` lists per boundary-less reification node
    /// (`flatppl-infer`, phase inference). Inference metadata: projected into
    /// the `%autoinputs` slot on FlatPIR write, dropped on FlatPPL write.
    auto_inputs: SecondaryMap<NodeId, Box<[(Symbol, Ref)]>>,
    /// Source spans of a keyword-form `%specinputs` boundary (`flatppl-syntax`),
    /// one `(keyword, value)` pair per entry, in entry order. An entry is plain
    /// data, not a node, so it has no span of its own. Editor metadata: not
    /// projected into any output format.
    boundary_spans: SecondaryMap<NodeId, Box<[(Span, Span)]>>,
    /// The §09 standard-module member each `(%ref <alias> <member>)` node
    /// resolves to (`flatppl-infer`, or the builder that allocated the ref).
    /// Inference metadata: FlatPIR re-derives it from the `standard_module`
    /// binding, so no output format carries it. [`crate::graph::verify_members`]
    /// checks that no reachable reference lacks its entry.
    members: SecondaryMap<NodeId, crate::MemberRef>,
    /// Bindings a determinization query replaced with the point it was scored at
    /// (`flatppl-determinizer`), each mapped to the RHS the pin replaced. The RHS is
    /// then a literal indistinguishable from a model constant, and a later query
    /// reading it as fixed would emit a CONDITIONAL density where §04 asks for the
    /// total law — so the pin records that it was a latent. The replaced RHS is kept
    /// because refusing is not the only answer: a later query that marginalizes this
    /// latent out needs its `draw(prior)`, which the pin overwrote. Not projected
    /// into any output format.
    query_pinned: HashMap<BindingId, NodeId>,
    /// Concrete results of lowered `rand` queries. A later sample can reuse this
    /// value, but must not reopen its draw provenance when restoring its own law.
    /// Per expression: one binding may contain several queries. Not serialized.
    sample_results: HashSet<NodeId>,
    /// Optimizer-generated likelihood choices whose compact arms rely on
    /// their runtime predicates. Kept out of serialized IR.
    guarded_likelihoods: HashSet<NodeId>,
    /// Generated ifelse nodes whose predicate checks that a measure is defined.
    /// The portable expression retains its NaN branch without this annotation.
    measure_guards: HashSet<NodeId>,
    /// Continuous changes of variables. The right operand of each marked
    /// subtraction is a forward log-volume. Never serialized.
    volume_subtractions: HashSet<NodeId>,
    /// Optional analysis provenance from a lowered sampling expression to its source measure.
    /// Kept out of serialized IR and ordinary compilation.
    sample_origins: Option<Box<SampleOrigins>>,
    /// Binding names the reification currently being scored declares as its
    /// INPUTS (`flatppl-determinizer`). A measure parameterized by one of these
    /// is CONDITIONED on it, so a density lowering must not marginalize it out:
    /// §04 "Reification to measures" makes a declared input the callable's
    /// argument, and §06 `likelihoodof` fixes
    /// `densityof(likelihoodof(K, obs), theta)` as `pdf(K(theta), obs)`. A stack,
    /// because reifications nest. Not projected into any output format.
    conditioned_inputs: Vec<Symbol>,
    /// Node count when a reader finished the module; `None` for a module built
    /// in code. Nodes are immutable, so a node below this count still holds the
    /// arguments the user wrote. A pass that folds an argument builds a new node.
    /// Not projected into any output format.
    source_nodes: Option<usize>,
}

/// Source measures, concrete instantiations and the primitives that sample them.
#[derive(Clone, Debug, Default)]
struct SampleOrigins {
    sources: HashMap<NodeId, NodeId>,
    draws: HashMap<NodeId, NodeId>,
    pending: Vec<NodeId>,
}

/// A top-level binding `name = rhs`.
#[derive(Clone, Debug, PartialEq)]
pub struct Binding {
    pub name: Symbol,
    pub rhs: NodeId,
    pub doc: Option<Doc>,
    /// Public interface (the name does not start with `_`).
    pub public: bool,
    /// Engine-generated (a lifted anon, a `%mlhs` multi-LHS intermediate, …).
    pub synthetic: bool,
}

/// A doc-comment attached to a binding (spec §11 `(%doc <markup> <line>…)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Doc {
    pub markup: Markup,
    pub lines: Box<[Box<str>]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Markup {
    Md,
    Typ,
}

/// A half-open source byte range (0-based), for diagnostics and DAG back-refs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

impl Module {
    pub fn new() -> Self {
        Self::default()
    }

    // ---- build ----

    /// Intern a name into a [`Symbol`].
    pub fn intern(&mut self, name: &str) -> Symbol {
        self.interner.intern(name)
    }

    /// Allocate an expression node, returning its handle.
    pub fn alloc(&mut self, node: Node) -> NodeId {
        // Keep the spelling for exchange and exact proofs. Only project a
        // decimal when folding it cannot mistake overflow for explicit infinity.
        if let Node::Lit(crate::Scalar::Decimal(text)) = &node
            && let Ok(value) = text.parse::<f64>()
            && value.is_finite()
        {
            let id = self.nodes.alloc(Node::Lit(crate::Scalar::Real(value)));
            self.authored_literals.insert(id, node);
            return id;
        }
        let boundary = match &node {
            Node::Call(call)
                if matches!(
                    call.head,
                    CallHead::Builtin(crate::BuiltinId::Jvp | crate::BuiltinId::Vjp)
                ) =>
            {
                match &call.inputs {
                    Some(crate::Inputs::Spec(entries)) => Some(
                        entries
                            .iter()
                            .map(|(_, r)| self.nodes.alloc(Node::Ref(*r)))
                            .collect::<Box<[_]>>(),
                    ),
                    _ => None,
                }
            }
            _ => None,
        };
        if matches!(&node, Node::Call(call) if matches!(call.head, CallHead::Builtin(
            crate::BuiltinId::Jvp | crate::BuiltinId::Vjp | crate::BuiltinId::Tangent
            | crate::BuiltinId::Cotangent | crate::BuiltinId::Untangent
            | crate::BuiltinId::TangentSet | crate::BuiltinId::CotangentSet)))
        {
            self.has_graph_ad = true;
        }
        if matches!(&node, Node::Call(call) if call.head.builtin() == Some(crate::BuiltinId::Checked))
            || matches!(&node, Node::Const(name) if self.resolve(*name) == "checked")
        {
            self.has_checks = true;
        }
        let id = self.nodes.alloc(node);
        if let Some(boundary) = boundary {
            self.derivative_boundaries.insert(id, boundary);
        }
        id
    }

    /// Conservative constant-time gate for graph differentiation passes.
    pub fn has_graph_ad(&self) -> bool {
        self.has_graph_ad
    }

    /// Conservative gate for the host's fixed assertion pass.
    #[doc(hidden)]
    pub fn has_checks(&self) -> bool {
        self.has_checks
    }

    /// Reference nodes corresponding to the ordered `Call.inputs` derivative boundary.
    pub fn derivative_boundary_nodes(&self, id: NodeId) -> &[NodeId] {
        self.derivative_boundaries
            .get(id)
            .map(|nodes| nodes.as_ref())
            .unwrap_or_default()
    }

    /// Add a top-level binding (appends to source order; indexes it by name).
    pub fn add_binding(&mut self, binding: Binding) -> BindingId {
        let name = binding.name;
        let id = self.bindings.alloc(binding);
        self.order.push(id);
        self.by_name.insert(name, id);
        id
    }

    /// Redirect a binding's right-hand side to a freshly-`alloc`'d node.
    /// Used by rewriting passes (e.g. the determiniser) that replace one expression
    /// with another inside an already-built module.
    pub fn set_binding_rhs(&mut self, id: BindingId, rhs: NodeId) {
        self.bindings.get_mut(id).rhs = rhs;
    }

    /// [`Module::set_binding_rhs`] for a determinization query pinning a latent to
    /// the point it scored (§13: "`draw` nodes take their values from the explicit
    /// `point`"), recording that provenance. One call rather than a set-then-mark
    /// pair so a pin cannot be made without it: after the rewrite nothing in the
    /// binding distinguishes the literal from a model constant, and that is exactly
    /// what a later query must not read as fixed.
    pub fn pin_binding_to_query_point(&mut self, id: BindingId, point: NodeId) {
        let replaced = self.binding(id).rhs;
        self.set_binding_rhs(id, point);
        // First pin wins: a second query over the same latent would otherwise record
        // the first query's point as the replaced RHS, losing the `draw(prior)`.
        self.query_pinned.entry(id).or_insert(replaced);
    }

    /// The right-hand side the query pin replaced — the latent's own `draw(prior)`,
    /// for a binding [`Module::pin_binding_to_query_point`] pinned. `None` for an
    /// unpinned binding. A query that marginalizes this latent out needs the prior,
    /// which is unreachable from the binding once the pin overwrote it.
    pub fn query_pinned_rhs(&self, id: BindingId) -> Option<NodeId> {
        self.query_pinned.get(&id).copied()
    }

    /// The right-hand side the MODEL declared for `id` — the pre-pin `draw(prior)` for
    /// a binding an earlier query pinned, else the current right-hand side.
    ///
    /// §13 "Output reduction" reduces PER OUTPUT: "a `draw` reached by both kinds of
    /// output is resolved through `rand` in the sampled output's slice and read from
    /// `point` in the density output's." So a draw one query already scored must still
    /// read as a draw for the next query, at that query's own point. Any pass that
    /// classifies a binding as a draw must read through this, not `binding(id).rhs`,
    /// which the pin overwrote with the first query's literal.
    pub fn declared_binding_rhs(&self, id: BindingId) -> NodeId {
        self.query_pinned_rhs(id)
            .unwrap_or_else(|| self.binding(id).rhs)
    }

    /// Record the concrete result of one lowered `rand` call.
    pub fn mark_sample_result(&mut self, id: NodeId) {
        self.sample_results.insert(id);
    }

    /// Whether `id` is a concrete `rand` result rather than a generative trace.
    pub fn is_sample_result(&self, id: NodeId) -> bool {
        self.sample_results.contains(&id)
    }

    /// Mark a generated likelihood branch for lazy evaluation by the emitter.
    pub fn mark_guarded_likelihood(&mut self, id: NodeId) {
        self.guarded_likelihoods.insert(id);
    }

    /// Whether a generated likelihood branch requires lazy evaluation.
    pub fn is_guarded_likelihood(&self, id: NodeId) -> bool {
        self.guarded_likelihoods.contains(&id)
    }

    pub fn mark_measure_guard(&mut self, id: NodeId) {
        self.measure_guards.insert(id);
    }

    pub fn is_measure_guard(&self, id: NodeId) -> bool {
        self.measure_guards.contains(&id)
    }

    pub fn mark_volume_subtraction(&mut self, id: NodeId) {
        self.volume_subtractions.insert(id);
    }

    pub fn is_volume_subtraction(&self, id: NodeId) -> bool {
        self.volume_subtractions.contains(&id)
    }

    pub fn has_volume_subtractions(&self) -> bool {
        !self.volume_subtractions.is_empty()
    }

    /// Seed source identities so a rewritten copy of a measure retains its origin.
    pub fn trace_sample_origins(&mut self, sources: impl Iterator<Item = NodeId>) {
        self.sample_origins
            .get_or_insert_with(Box::default)
            .sources
            .extend(sources.map(|node| (node, node)));
    }

    pub fn record_sample_origin(&mut self, sample: NodeId, measure: NodeId) {
        if let Some(origins) = &mut self.sample_origins {
            origins.draws.insert(sample, measure);
            origins.pending.push(measure);
        }
    }

    pub fn sample_origin(&self, sample: NodeId) -> Option<NodeId> {
        self.sample_origins.as_ref()?.sources.get(&sample).copied()
    }

    pub fn sampled_measure(&self, sample: NodeId) -> Option<NodeId> {
        self.sample_origins.as_ref()?.draws.get(&sample).copied()
    }

    pub fn take_sampled_measures(&mut self) -> Vec<NodeId> {
        self.sample_origins
            .as_mut()
            .map(|trace| std::mem::take(&mut trace.pending))
            .unwrap_or_default()
    }

    pub(crate) fn inherit_sample_origin(&mut self, old: NodeId, new: NodeId) {
        if let Some(trace) = &mut self.sample_origins {
            if let Some(&source) = trace.sources.get(&old) {
                trace.sources.insert(new, source);
            }
            if let Some(&measure) = trace.draws.get(&old) {
                trace.draws.insert(new, measure);
            }
        }
    }

    /// Declare `names` as the inputs of the reification whose body is about to be
    /// scored, so a density lowering conditions on them instead of marginalizing
    /// them out (see [`Module::conditioned_inputs`]). Pair every call with
    /// [`Module::pop_conditioned_inputs`].
    pub fn push_conditioned_inputs(&mut self, names: &[Symbol]) {
        self.conditioned_inputs.extend_from_slice(names);
    }

    /// Undo one [`Module::push_conditioned_inputs`]: drop its `count` names off
    /// the stack, so a sibling measure outside that reification is unaffected.
    pub fn pop_conditioned_inputs(&mut self, count: usize) {
        let keep = self.conditioned_inputs.len().saturating_sub(count);
        self.conditioned_inputs.truncate(keep);
    }

    /// Is `name` an input of a reification currently being scored — a value the
    /// density conditions on rather than marginalizes over?
    pub fn is_conditioned_input(&self, name: Symbol) -> bool {
        self.conditioned_inputs.contains(&name)
    }

    /// Keep only the bindings in `keep`, in their existing source order; drop the
    /// rest from iteration (`order`) and name lookup (`by_name`). The dropped
    /// bindings' arena slots are not reclaimed (the arena has no removal), but they
    /// become unreachable: `bindings()`, the writer, and `binding_by_name` no
    /// longer see them. Used by the determiniser's root-based dead-code
    /// elimination, which keeps only the bindings a requested output reaches.
    pub fn retain_bindings(&mut self, keep: &std::collections::HashSet<BindingId>) {
        self.order.retain(|id| keep.contains(id));
        self.by_name.retain(|_name, id| keep.contains(id));
    }

    // ---- read ----

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id]
    }

    /// Replace a node in place with an equal-valued spelling: references,
    /// spans and annotations keep pointing at it.
    pub(crate) fn respell_node(&mut self, id: NodeId, node: Node) {
        *self.nodes.get_mut(id) = node;
    }
    /// Like [`Self::node`], but with the literal as written for exact decimal
    /// comparisons and serialization.
    pub fn authored_node(&self, id: NodeId) -> &Node {
        self.authored_literals.get(&id).unwrap_or(&self.nodes[id])
    }

    /// The authored literal and its sign. Do not follow references since a
    /// caller may supply a binding as a run-time input.
    pub fn written_literal(&self, mut id: NodeId) -> Option<(&crate::Scalar, bool)> {
        let mut negated = false;
        loop {
            match self.authored_node(id) {
                Node::Lit(value) => return Some((value, negated)),
                Node::Call(call)
                    if call.head == CallHead::Builtin(crate::BuiltinId::Neg)
                        && call.args.len() == 1 =>
                {
                    negated = !negated;
                    id = call.args[0];
                }
                _ => return None,
            }
        }
    }

    pub fn binding(&self, id: BindingId) -> &Binding {
        &self.bindings[id]
    }

    /// Number of allocated nodes — an upper bound on `NodeId` indices, for
    /// sizing dense per-node side structures (e.g. a visited bitmap).
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Mark every node allocated so far as read from source. Readers call this
    /// once, after the last node of the source is allocated.
    pub fn seal_source(&mut self) {
        self.source_nodes = Some(self.nodes.len());
    }

    /// Whether `id` holds its arguments as the user wrote them: a reader
    /// allocated it, or the module was built in code. A rule on written source,
    /// such as a non-positive written size, reads only such a node.
    pub fn is_source_node(&self, id: NodeId) -> bool {
        self.source_nodes.is_none_or(|n| id.index() < n)
    }

    /// Number of top-level bindings.
    pub fn binding_count(&self) -> usize {
        self.bindings.len()
    }

    /// The symbol of `name` if this module interned it. Never interns.
    pub fn symbol(&self, name: &str) -> Option<Symbol> {
        self.interner.lookup(name)
    }

    /// Resolve a symbol to its name.
    pub fn resolve(&self, name: impl crate::Spelled) -> &str {
        name.spelling(&self.interner)
    }

    /// Render a [`Type`] in a concise, code-like notation, resolving interned
    /// field/input names to their source text.
    ///
    /// Unlike the derived `Debug` — which prints Rust struct syntax and shows
    /// interned names as opaque `Symbol(n)` integers — this produces the
    /// readable form used for human-facing surfaces (e.g. LSP hover):
    /// `{mu: real, n: integer}`, `kernel(theta) → measure · normalized`,
    /// `measure<real> · normalized`, `real[3]`, `likelihood(theta) over real`.
    pub fn display_type(&self, ty: &Type) -> String {
        let mut s = String::new();
        self.write_type(&mut s, ty);
        s
    }

    /// Render a [`ValueSet`] in the value-set surface vocabulary, resolving
    /// interned `RecordSet` field names to their source text. For the
    /// symbol-free variants this matches the plain `Display` impl; only
    /// `RecordSet` (and nestings containing it) need the interner.
    pub fn display_valueset(&self, vs: &ValueSet) -> String {
        match vs {
            ValueSet::CartPow(elem, d) => {
                format!("cartpow({}, {d})", self.display_valueset(elem))
            }
            ValueSet::CartProd(parts) => {
                let inner: Vec<String> = parts.iter().map(|s| self.display_valueset(s)).collect();
                format!("cartprod({})", inner.join(", "))
            }
            ValueSet::RecordSet(fields) => {
                let inner: Vec<String> = fields
                    .iter()
                    .map(|(n, s)| format!("{} = {}", self.resolve(*n), self.display_valueset(s)))
                    .collect();
                format!("cartprod({})", inner.join(", "))
            }
            // Symbol-free atoms: defer to the plain Display impl.
            other => other.to_string(),
        }
    }

    /// Render the full inferred *specification* of a node — its type plus the
    /// value-set and phase — as one compact line for an inline surface (LSP
    /// inlay hint), e.g. `real {nonnegreals, stochastic}`.
    ///
    /// The brace group carries the facts the bare type omits: the value-set
    /// when it is tighter than the type's natural extent (a plain `reals` over
    /// a `real` adds nothing and is dropped), and the phase. Returns `None`
    /// when the node has no inferred type.
    pub fn display_meta(&self, id: NodeId) -> Option<String> {
        let ty = self.type_of(id)?;
        let mut facts: Vec<String> = Vec::new();
        if let Some(vs) = self.valueset_of(id)
            && !matches!(vs, ValueSet::Unknown | ValueSet::Deferred)
            && *vs != ValueSet::natural_of(ty)
        {
            facts.push(self.display_valueset(vs));
        }
        if let Some(phase) = self.phase_of(id) {
            facts.push(phase.to_string());
        }
        let base = self.display_type(ty);
        Some(if facts.is_empty() {
            base
        } else {
            format!("{base} {{{}}}", facts.join(", "))
        })
    }

    fn write_type(&self, out: &mut String, ty: &Type) {
        use std::fmt::Write as _;
        match ty {
            Type::Deferred => out.push_str("deferred"),
            Type::Failed(reason) => {
                let _ = write!(out, "failed(\"{reason}\")");
            }
            Type::Any => out.push_str("any"),
            Type::Scalar(st) => {
                let _ = write!(out, "{st}");
            }
            Type::Tangent(inner) | Type::Cotangent(inner) => {
                out.push_str(if matches!(ty, Type::Tangent(_)) {
                    "tangent<"
                } else {
                    "cotangent<"
                });
                self.write_type(out, inner);
                out.push('>');
            }
            Type::Array { shape, elem } => {
                self.write_type(out, elem);
                out.push('[');
                for (i, d) in shape.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let _ = write!(out, "{d}");
                }
                out.push(']');
            }
            Type::TVector { len, elem } => {
                self.write_type(out, elem);
                let _ = write!(out, "[{len}]ᵀ");
            }
            Type::Record(fields) => {
                out.push('{');
                for (i, (name, fty)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let _ = write!(out, "{}: ", self.resolve(*name));
                    self.write_type(out, fty);
                }
                out.push('}');
            }
            Type::Tuple(parts) => {
                out.push('(');
                for (i, p) in parts.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.write_type(out, p);
                }
                out.push(')');
            }
            Type::Table { columns, nrows } => {
                out.push_str("table {");
                for (i, (name, cty)) in columns.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let _ = write!(out, "{}: ", self.resolve(*name));
                    self.write_type(out, cty);
                }
                let _ = write!(out, "}}[{nrows}]");
            }
            Type::Measure { domain, mass } => {
                out.push_str("measure<");
                self.write_type(out, domain);
                out.push('>');
                out.push_str(mass_suffix(*mass));
            }
            Type::Kernel { inputs, mass } => {
                out.push_str("kernel(");
                for (i, inp) in inputs.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(self.resolve(*inp));
                }
                out.push_str(") → measure");
                out.push_str(mass_suffix(*mass));
            }
            Type::Function { inputs } => {
                out.push_str("fn(");
                for (i, inp) in inputs.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(self.resolve(*inp));
                }
                out.push(')');
            }
            Type::Likelihood { inputs, obstype } => {
                out.push_str("likelihood(");
                for (i, inp) in inputs.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(self.resolve(*inp));
                }
                out.push_str(") over ");
                self.write_type(out, obstype);
            }
            Type::RngState => out.push_str("rngstate"),
            Type::Module => out.push_str("module"),
            Type::Var(n) => {
                let _ = write!(out, "?{n}");
            }
        }
    }

    /// Look up a top-level binding by name.
    pub fn binding_by_name(&self, name: Symbol) -> Option<BindingId> {
        self.by_name.get(&name).copied()
    }

    /// `name` and every name its bare-name alias chain (`H = h`, §04
    /// *Aliasing*) passes through, `name` first. The chain ends at a name whose
    /// binding's right-hand side is not a self-ref, or at an unbound name.
    ///
    /// A cyclic chain (`a = b; b = a`) is a static error. Its walk stops before
    /// the first repeated name, so `alias_chain(a)` is `[a, b]`.
    pub fn alias_chain(&self, name: Symbol) -> Vec<Symbol> {
        self.alias_chain_with(name, |id| self.binding(id).rhs)
    }

    /// Follow the model's aliases through the declarations saved by query pins.
    pub fn declared_alias_chain(&self, name: Symbol) -> Vec<Symbol> {
        self.alias_chain_with(name, |id| self.declared_binding_rhs(id))
    }

    fn alias_chain_with(&self, name: Symbol, rhs: impl Fn(BindingId) -> NodeId) -> Vec<Symbol> {
        let mut chain = vec![name];
        for _ in 0..self.binding_count() {
            let Some(bid) = self.binding_by_name(chain[chain.len() - 1]) else {
                break;
            };
            let Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name: next,
            }) = self.node(rhs(bid))
            else {
                break;
            };
            if chain.contains(next) {
                break;
            }
            chain.push(*next);
        }
        chain
    }

    /// The binding `name` denotes: the binding of the last name in its
    /// [`Module::alias_chain`], or `None` when that name is unbound.
    pub fn alias_target(&self, name: Symbol) -> Option<BindingId> {
        self.binding_by_name(*self.alias_chain(name).last()?)
    }

    /// Bindings in source order.
    pub fn bindings(&self) -> impl Iterator<Item = (BindingId, &Binding)> {
        self.order.iter().map(move |&id| (id, &self.bindings[id]))
    }

    /// Public bindings (the module interface), in source order.
    pub fn public_bindings(&self) -> impl Iterator<Item = (BindingId, &Binding)> {
        self.bindings().filter(|(_, b)| b.public)
    }

    /// Visit expression children and the reference handles of a derivative boundary.
    pub fn for_each_child(&self, id: NodeId, mut f: impl FnMut(NodeId)) {
        self.node(id).for_each_child(&mut f);
        for &reference in self.derivative_boundary_nodes(id) {
            f(reference);
        }
    }

    /// Structural equality of two expression trees: same shape, same literals,
    /// same references, same call heads. Node ids are NOT canonical — the parser
    /// shares a chain middle while a FlatPIR round-trip duplicates it — so any
    /// analysis that asks "is this the same expression twice" needs this rather
    /// than `a == b`.
    ///
    /// Equal REFERENCES, not equal values: `(%ref self psi)` twice is the same
    /// expression, but two distinct bindings with equal right-hand sides are not.
    /// Shared child pairs are compared once, without recursive stack growth.
    pub fn structural_eq(&self, a: NodeId, b: NodeId) -> bool {
        if a == b {
            return true;
        }
        if !matches!(self.node(a), Node::Call(_)) {
            return self.authored_node(a) == self.authored_node(b);
        }
        let mut pending = vec![(a, b)];
        let mut seen = HashSet::new();
        while let Some((a, b)) = pending.pop() {
            if a == b {
                continue;
            }
            match (self.authored_node(a), self.authored_node(b)) {
                (Node::Call(x), Node::Call(y)) => {
                    if !seen.insert((a, b)) {
                        continue;
                    }
                    if x.inputs != y.inputs
                        || x.args.len() != y.args.len()
                        || x.named.len() != y.named.len()
                    {
                        return false;
                    }
                    match (x.head, y.head) {
                        (CallHead::Builtin(p), CallHead::Builtin(q)) if p == q => {}
                        (CallHead::Member(p), CallHead::Member(q)) if p == q => {}
                        (CallHead::Unresolved(p), CallHead::Unresolved(q)) if p == q => {}
                        (CallHead::User(p), CallHead::User(q)) => pending.push((p, q)),
                        _ => return false,
                    }
                    pending.extend(x.args.iter().copied().zip(y.args.iter().copied()));
                    for (p, q) in x.named.iter().zip(y.named.iter()) {
                        if p.kind != q.kind || p.name != q.name {
                            return false;
                        }
                        pending.push((p.value, q.value));
                    }
                }
                (x, y) if x == y => {}
                _ => return false,
            }
        }
        true
    }

    // ---- annotate (side-tables) ----

    pub fn type_of(&self, id: NodeId) -> Option<&Type> {
        self.types.get(id)
    }
    pub fn set_type(&mut self, id: NodeId, ty: Type) {
        self.types.insert(id, ty);
    }

    pub fn phase_of(&self, id: NodeId) -> Option<Phase> {
        self.phases.get(id).copied()
    }
    pub fn set_phase(&mut self, id: NodeId, phase: Phase) {
        self.phases.insert(id, phase);
    }

    pub fn valueset_of(&self, id: NodeId) -> Option<&ValueSet> {
        self.valuesets.get(id)
    }
    pub fn set_valueset(&mut self, id: NodeId, set: ValueSet) {
        self.valuesets.insert(id, set);
    }

    /// The phase of a binding — i.e. the phase of its right-hand-side node.
    pub fn binding_phase(&self, id: BindingId) -> Option<Phase> {
        self.phase_of(self.binding(id).rhs)
    }

    pub fn span_of(&self, id: NodeId) -> Option<Span> {
        self.spans.get(id).copied()
    }
    pub fn set_span(&mut self, id: NodeId, span: Span) {
        self.spans.insert(id, span);
    }

    /// The innermost node whose span contains the byte `offset` — the node a
    /// cursor at `offset` is "on". Returns the span with the smallest width
    /// among all containing spans (so an argument wins over its enclosing
    /// call). `None` if no node's span contains `offset`.
    pub fn node_at_offset(&self, offset: u32) -> Option<NodeId> {
        let mut best: Option<(NodeId, u32)> = None; // (node, width)
        for i in 0..self.node_count() {
            let id = NodeId::from_usize(i);
            let Some(span) = self.span_of(id) else {
                continue;
            };
            if offset >= span.start && offset < span.end {
                let width = span.end - span.start;
                if best.is_none_or(|(_, w)| width < w) {
                    best = Some((id, width));
                }
            }
        }
        best.map(|(id, _)| id)
    }

    /// The inferred input list of a boundary-less reification
    /// ([`Inputs::Auto`](crate::Inputs::Auto)), if phase inference has filled it.
    pub fn auto_inputs_of(&self, id: NodeId) -> Option<&[(Symbol, Ref)]> {
        self.auto_inputs.get(id).map(|entries| entries.as_ref())
    }
    pub fn set_auto_inputs(&mut self, id: NodeId, entries: Box<[(Symbol, Ref)]>) {
        self.auto_inputs.insert(id, entries);
    }

    /// What the bare value name `name` of a `Node::Const` denotes.
    pub fn const_of(&self, name: Symbol) -> Option<crate::ConstRef> {
        crate::ConstRef::from_name(self.resolve(name))
    }

    /// What the bare value name at `id` denotes. `None` for a node that is not a
    /// `Node::Const`, or for a name that resolves to nothing (inference reports it).
    pub fn const_ref(&self, id: NodeId) -> Option<crate::ConstRef> {
        match self.node(id) {
            Node::Const(name) => crate::ConstRef::from_name(self.resolve(*name)),
            _ => None,
        }
    }

    /// The compiled-in standard-module member the reference `id` resolves to.
    pub fn member_of(&self, id: NodeId) -> Option<crate::MemberId> {
        match self.members.get(id) {
            Some(crate::MemberRef::Catalogue(member)) => Some(*member),
            _ => None,
        }
    }
    /// The recorded resolution of the standard-module reference `id`, if any.
    pub fn member_ref_of(&self, id: NodeId) -> Option<crate::MemberRef> {
        self.members.get(id).copied()
    }
    pub fn set_member(&mut self, id: NodeId, member: crate::MemberRef) {
        self.members.insert(id, member);
    }

    /// The `(keyword, value)` spans of a reification's keyword boundary
    /// `functionof(…, a = _a_)`, aligned with its `%specinputs` entries.
    pub fn boundary_spans_of(&self, id: NodeId) -> Option<&[(Span, Span)]> {
        self.boundary_spans.get(id).map(|spans| spans.as_ref())
    }
    pub fn set_boundary_spans(&mut self, id: NodeId, spans: Box<[(Span, Span)]>) {
        self.boundary_spans.insert(id, spans);
    }

    /// Collect the local bindings and module aliases that `root`'s subtree
    /// references, including `functionof` / `kernelof` reification inputs.
    ///
    /// Reification boundaries can hold references outside the expression children.
    /// Include these sources and imported module aliases when pruning bindings.
    pub fn collect_referenced_names(&self, root: NodeId, out: &mut HashSet<Symbol>) {
        self.collect_unvisited_names(root, out, &mut HashSet::new());
    }

    pub(crate) fn collect_unvisited_names(
        &self,
        root: NodeId,
        out: &mut HashSet<Symbol>,
        visited: &mut HashSet<NodeId>,
    ) {
        use crate::node::Inputs;
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            match self.node(id) {
                Node::Ref(Ref {
                    ns: RefNs::SelfMod,
                    name,
                }) => {
                    out.insert(*name);
                }
                Node::Ref(Ref {
                    ns: RefNs::Module(alias),
                    ..
                }) => {
                    out.insert(*alias);
                }
                // Only calls have children. The output set already deduplicates references.
                Node::Call(c) if visited.insert(id) => {
                    let entries = match &c.inputs {
                        Some(Inputs::Spec(entries)) => Some(entries.as_ref()),
                        Some(Inputs::Auto) => self.auto_inputs_of(id),
                        None => None,
                    };
                    for (_, r) in entries.into_iter().flatten() {
                        match r.ns {
                            RefNs::SelfMod => {
                                out.insert(r.name);
                            }
                            RefNs::Module(alias) => {
                                out.insert(alias);
                            }
                            RefNs::Local => {}
                        }
                    }
                    self.for_each_child(id, |c| pending.push(c));
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::{Call, CallHead, Node, Scalar};
    use crate::ty::{ScalarType, Type};

    #[test]
    fn alias_chain_ends_at_a_value_an_unbound_name_or_a_repeat() {
        let mut m = Module::new();
        let bind = |m: &mut Module, name: &str, rhs: Node| {
            let name = m.intern(name);
            let rhs = m.alloc(rhs);
            m.add_binding(Binding {
                name,
                rhs,
                doc: None,
                public: true,
                synthetic: false,
            })
        };
        let alias = |m: &mut Module, to: &str| {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name: m.intern(to),
            })
        };
        let x = bind(&mut m, "x", Node::Lit(Scalar::Real(1.0)));
        let to_x = alias(&mut m, "x");
        bind(&mut m, "X", to_x);
        let to_big_x = alias(&mut m, "X");
        bind(&mut m, "X2", to_big_x);
        let to_free = alias(&mut m, "free");
        bind(&mut m, "d", to_free);
        let to_b = alias(&mut m, "b");
        bind(&mut m, "a", to_b);
        let to_a = alias(&mut m, "a");
        let b = bind(&mut m, "b", to_a);
        let (x2, d, a) = (m.intern("X2"), m.intern("d"), m.intern("a"));
        let names = |start| -> Vec<&str> {
            m.alias_chain(start)
                .into_iter()
                .map(|s| m.resolve(s))
                .collect()
        };
        assert_eq!(names(x2), ["X2", "X", "x"]);
        assert_eq!(names(d), ["d", "free"]);
        assert_eq!(names(a), ["a", "b"]);
        assert_eq!(m.alias_target(x2), Some(x));
        assert_eq!(m.alias_target(d), None);
        assert_eq!(m.alias_target(a), Some(b));
    }

    #[test]
    fn retain_bindings_drops_unlisted_from_order_and_by_name() {
        let mut m = Module::new();
        let a_name = m.intern("a");
        let b_name = m.intern("b");
        let n0 = m.alloc(Node::Lit(Scalar::Real(1.0)));
        let a = m.add_binding(Binding {
            name: a_name,
            rhs: n0,
            doc: None,
            public: true,
            synthetic: false,
        });
        let n1 = m.alloc(Node::Lit(Scalar::Real(2.0)));
        let _b = m.add_binding(Binding {
            name: b_name,
            rhs: n1,
            doc: None,
            public: false,
            synthetic: false,
        });
        let keep: std::collections::HashSet<BindingId> = [a].into_iter().collect();
        m.retain_bindings(&keep);
        assert_eq!(
            m.bindings().count(),
            1,
            "only `a` remains in iteration order"
        );
        assert!(m.binding_by_name(a_name).is_some());
        assert!(
            m.binding_by_name(b_name).is_none(),
            "b dropped from by_name"
        );
    }

    #[test]
    fn node_at_offset_returns_innermost() {
        use crate::node::{Call, CallHead, Node, Scalar};
        let mut m = Module::new();
        // Build `add(7, 9)` with spans: call [0,9), `7` [4,5), `9` [7,8).
        let seven = m.alloc(Node::Lit(Scalar::Int(7)));
        m.set_span(seven, Span { start: 4, end: 5 });
        let nine = m.alloc(Node::Lit(Scalar::Int(9)));
        m.set_span(nine, Span { start: 7, end: 8 });
        let add = crate::BuiltinId::Add;
        let call = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(add),
            args: vec![seven, nine].into(),
            named: Vec::new().into(),
            inputs: None,
        }));
        m.set_span(call, Span { start: 0, end: 9 });

        assert_eq!(m.node_at_offset(4), Some(seven)); // inside `7` -> the literal
        assert_eq!(m.node_at_offset(1), Some(call)); // on `add` text -> the call
        assert_eq!(m.node_at_offset(99), None); // past end -> nothing
    }

    #[test]
    fn display_type_resolves_names_and_uses_code_notation() {
        use crate::ty::{Dim, Mass, ScalarType, Type};
        let mut m = Module::new();
        let mu = m.intern("mu");
        let n = m.intern("n");
        let theta = m.intern("theta");
        let a = m.intern("a");
        let b = m.intern("b");
        let real = || Type::Scalar(ScalarType::Real);
        let int = || Type::Scalar(ScalarType::Integer);

        // Record field names are resolved (not `Symbol(n)`); scalars are bare.
        let rec = Type::Record(vec![(mu, real()), (n, int())].into());
        assert_eq!(m.display_type(&rec), "{mu: real, n: integer}");

        // Kernel / likelihood / measure — the constructs whose Debug was worst.
        assert_eq!(
            m.display_type(&Type::Kernel {
                inputs: vec![theta].into(),
                mass: Mass::Normalized
            }),
            "kernel(theta) → measure · normalized"
        );
        assert_eq!(
            m.display_type(&Type::Likelihood {
                inputs: vec![theta].into(),
                obstype: Box::new(real())
            }),
            "likelihood(theta) over real"
        );
        assert_eq!(
            m.display_type(&Type::Measure {
                domain: Box::new(real()),
                mass: Mass::Finite
            }),
            "measure<real> · finite"
        );
        // Unknown / deferred mass adds no annotation (avoids noise).
        assert_eq!(
            m.display_type(&Type::Measure {
                domain: Box::new(real()),
                mass: Mass::Unknown
            }),
            "measure<real>"
        );

        // Arrays: static, multi-dim, and dynamic (`?`); transposed vector.
        assert_eq!(
            m.display_type(&Type::Array {
                shape: vec![Dim::Static(3)].into(),
                elem: Box::new(real())
            }),
            "real[3]"
        );
        assert_eq!(
            m.display_type(&Type::Array {
                shape: vec![Dim::Static(2), Dim::Dynamic].into(),
                elem: Box::new(int())
            }),
            "integer[2, ?]"
        );
        assert_eq!(
            m.display_type(&Type::TVector {
                len: Dim::Static(3),
                elem: Box::new(real())
            }),
            "real[3]ᵀ"
        );

        // Function / tuple / table / type-var / bare keywords.
        assert_eq!(
            m.display_type(&Type::Function {
                inputs: vec![a, b].into()
            }),
            "fn(a, b)"
        );
        assert_eq!(
            m.display_type(&Type::Tuple(vec![real(), int()].into())),
            "(real, integer)"
        );
        assert_eq!(
            m.display_type(&Type::Table {
                columns: vec![(a, real())].into(),
                nrows: Dim::Static(100)
            }),
            "table {a: real}[100]"
        );
        assert_eq!(m.display_type(&Type::Var(0)), "?0");
        assert_eq!(m.display_type(&Type::Any), "any");
        assert_eq!(m.display_type(&Type::Deferred), "deferred");
        assert_eq!(m.display_type(&Type::RngState), "rngstate");
        assert_eq!(m.display_type(&Type::Module), "module");
    }

    #[test]
    fn display_valueset_shows_record_field_names() {
        use crate::ty::Dim;
        use crate::ty::ValueSet::*;
        let mut m = Module::new();
        let a = m.intern("alpha");
        let b = m.intern("beta");
        let rs = RecordSet(Box::new([(a, Reals), (b, UnitInterval)]));
        assert_eq!(
            m.display_valueset(&rs),
            "cartprod(alpha = reals, beta = unitinterval)"
        );
        // positional + nested power render too
        let cp = CartProd(Box::new([Reals, PosReals]));
        assert_eq!(m.display_valueset(&cp), "cartprod(reals, posreals)");
        let pow = CartPow(
            Box::new(CartPow(Box::new(Reals), Dim::Static(3))),
            Dim::Static(2),
        );
        assert_eq!(m.display_valueset(&pow), "cartpow(cartpow(reals, 3), 2)");
    }

    #[test]
    fn display_valueset_recurses_record_inside_cartprod() {
        use crate::ty::Dim;
        use crate::ty::ValueSet::*;
        let mut m = Module::new();
        let a = m.intern("a");
        let b = m.intern("b");
        // RecordSet nested as the first element of a CartProd — the interner
        // must be threaded into the recursive call so field names resolve.
        let rs = RecordSet(Box::new([(a, Reals), (b, UnitInterval)]));
        let cp = CartProd(Box::new([rs, PosReals]));
        assert_eq!(
            m.display_valueset(&cp),
            "cartprod(cartprod(a = reals, b = unitinterval), posreals)"
        );
        // RecordSet nested inside CartPow — same recursion path, different arm.
        let a2 = m.intern("a");
        let b2 = m.intern("b");
        let rs2 = RecordSet(Box::new([(a2, Reals), (b2, UnitInterval)]));
        let cpow = CartPow(Box::new(rs2), Dim::Static(3));
        assert_eq!(
            m.display_valueset(&cpow),
            "cartpow(cartprod(a = reals, b = unitinterval), 3)"
        );
    }

    #[test]
    fn structural_equality_preserves_sharing_and_distinct_child_pairs() {
        let mut m = Module::new();
        let add = crate::BuiltinId::Add;
        let one = m.alloc(Node::Lit(Scalar::Int(1)));
        let same_one = m.alloc(Node::Lit(Scalar::Int(1)));
        let two = m.alloc(Node::Lit(Scalar::Int(2)));
        let call = |args: Vec<NodeId>| {
            Node::Call(Call {
                head: CallHead::Builtin(add),
                args: args.into(),
                named: Box::new([]),
                inputs: None,
            })
        };
        let mut roots = [one, same_one, two];
        for _ in 0..12 {
            for root in &mut roots {
                *root = m.alloc(call(vec![*root, *root]));
            }
        }
        assert!(m.structural_eq(roots[0], roots[1]));
        assert!(!m.structural_eq(roots[0], roots[2]));
        let shared = m.alloc(call(vec![one, one]));
        for args in [vec![same_one, two], vec![two, same_one]] {
            let different = m.alloc(call(args));
            assert!(!m.structural_eq(shared, different));
            assert!(!m.structural_eq(different, shared));
        }
    }

    #[test]
    fn structural_equality_compares_callees_named_values_and_boundaries() {
        use crate::node::{Inputs, NamedArg, NamedKind};
        let mut m = Module::new();
        let name = m.intern("argument");
        let one = m.alloc(Node::Lit(Scalar::Int(1)));
        let same_one = m.alloc(Node::Lit(Scalar::Int(1)));
        let two = m.alloc(Node::Lit(Scalar::Int(2)));
        let base = Call {
            head: CallHead::User(one),
            args: Box::new([]),
            named: Box::new([NamedArg {
                kind: NamedKind::Kwarg,
                name,
                value: one,
            }]),
            inputs: None,
        };
        let left = m.alloc(Node::Call(base.clone()));
        let mut equal = base.clone();
        equal.head = CallHead::User(same_one);
        equal.named[0].value = same_one;
        let right = m.alloc(Node::Call(equal));
        assert!(m.structural_eq(left, right));
        let mut different_callee = base.clone();
        different_callee.head = CallHead::User(two);
        let mut different_value = base.clone();
        different_value.named[0].value = two;
        let mut different_kind = base.clone();
        different_kind.named[0].kind = NamedKind::Field;
        let mut different_boundary = base;
        different_boundary.inputs = Some(Inputs::Auto);
        for call in [
            different_callee,
            different_value,
            different_kind,
            different_boundary,
        ] {
            let right = m.alloc(Node::Call(call));
            assert!(!m.structural_eq(left, right));
        }
    }

    #[test]
    fn build_access_traverse_annotate() {
        let mut m = Module::new();

        // Build `x = add(1, 2)`.
        let one = m.alloc(Node::Lit(Scalar::Int(1)));
        let two = m.alloc(Node::Lit(Scalar::Int(2)));
        let add = crate::BuiltinId::Add;
        let call = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(add),
            args: vec![one, two].into(),
            named: Vec::new().into(),
            inputs: None,
        }));
        let xname = m.intern("x");
        let x = m.add_binding(Binding {
            name: xname,
            rhs: call,
            doc: None,
            public: true,
            synthetic: false,
        });

        // Access.
        assert_eq!(m.binding_by_name(xname), Some(x));
        assert_eq!(m.resolve(xname), "x");
        let rhs = m.binding(x).rhs;

        // Traverse the call's children.
        let mut kids = Vec::new();
        m.for_each_child(rhs, |c| kids.push(c));
        assert_eq!(kids, vec![one, two]);

        // Annotate (side-table).
        m.set_type(rhs, Type::Scalar(ScalarType::Integer));
        assert_eq!(m.type_of(rhs), Some(&Type::Scalar(ScalarType::Integer)));
        assert_eq!(m.type_of(one), None); // unannotated
    }
}
