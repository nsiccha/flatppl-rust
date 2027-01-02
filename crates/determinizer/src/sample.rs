//! Sample-side determinisation (spec §07 measure-eval-prims). `rand(lawof(x), rng)`
//! re-runs `x`'s generative subgraph with each `draw(mᵢ)` replaced by
//! `builtin_sample(rngᵢ, mᵢ, inputᵢ)`,
//! threading one RNG state sequentially in dependency order.
//!
//! Independent draws (a `record` of leaf draws each referenced once) are built
//! as fresh inline sample nodes and the orphaned `draw` bindings are swept. A
//! **shared latent** — a `draw`-binding referenced by more than one consumer
//! (two record fields, or another draw's kernel input, i.e. a hierarchical
//! model like `y = draw(Normal(mu = mu, …))`) — must be sampled ONCE and shared
//! by name: [`lower_shared_record_sample`] rewrites each such latent's
//! `draw`-BINDING in place to a single `builtin_sample` (via
//! [`Module::set_binding_rhs`], mirroring `density::lower_record_of_draws`) and
//! lets consumers reference it as `(%ref self mu)`. Inlining a shared latent
//! per consumer would re-draw it and break shared-ancestor identity
//! (measure-algebra audit, 2026-06, findings H7/M4). A `record` field's `draw` (inline or reached
//! via a `(%ref self x)` binding reference) is resolved uniformly by
//! [`lower_measure_sample`]'s single `resolve_ref` call, mirroring
//! `density::lower_measure_density`'s dispatch.
//!
//! **Two dispatchers, two admissible sets.** [`lower_closed_measure_sample`]
//! handles MEASURE position — `rand`'s first argument, which §07 types as "a
//! closed measure `m`", so a bare `Normal(…)` or a `pushfwd(f, M)` is admissible
//! there, not just a `lawof`. [`lower_measure_sample`] handles FIELD position,
//! where §04 says a record field is a declared variate or a deterministic
//! expression — so an un-drawn measure in a field keeps refusing rather than
//! fabricating a draw. A derived field (`d = y1 - y2`) passes through unchanged
//! (§13 "Output reduction") with the latents it reads sampled once each and
//! referenced by name.
use crate::density::builtin_op;
use crate::density::{
    build_callback_call, build_record, draw_argument, iid_static_shape, refuse, resolve_ref,
    split_kernel_constructor,
};
use crate::refuse::RefuseError;
use flatppl_core::graph;
use flatppl_core::{
    Binding, BindingId, CallHead, Module, NamedKind, Node, NodeId, Phase, Ref, RefNs, Scalar,
    ScalarType, Symbol, Type,
};
use flatppl_core::{BuiltinId, DistId};

#[path = "sample_broadcast.rs"]
mod broadcast;
pub(crate) use broadcast::Lanes;
#[path = "sample_ksuperpose.rs"]
mod mixture;
#[path = "sample_restricted.rs"]
mod restricted;

/// `rand(m, rng)` → a deterministic sample of the closed measure `m`.
///
/// The measure is handed straight to [`lower_closed_measure_sample`], which
/// dispatches on its head — `lawof(x)` (re-run `x`'s generative subgraph),
/// `pushfwd(f, M)`, a `record`/`draw`, or a bare primitive constructor. §07 types
/// this argument as "a closed measure `m`", so `lawof` is one admissible spelling
/// among several rather than a requirement; gating on a literal `lawof` head
/// before dispatching is what used to make every other closed measure
/// unreachable.
///
/// `bid` is the binding whose subtree contains `rand_node` (the driver's
/// `apply_rule` already has it) — i.e. the name a `v, s2 = rand(...)`
/// decomposition or a bare `draws = rand(...)` assignment binds the `rand`
/// call to. It names a restored law and selects the result shape through
/// [`rand_result_is_destructured`] (tuple vs bare value).
pub(crate) fn lower_rand(
    m: &mut Module,
    bid: BindingId,
    rand_node: NodeId,
    preserve_tuple: bool,
) -> Result<NodeId, RefuseError> {
    let (measure, rng) = {
        let c = graph::expect_call(m, rand_node, BuiltinId::Rand)
            .ok_or_else(|| refuse(rand_node, m, "expected rand"))?
            .clone();
        let names = [m.intern("m"), m.intern("rstate")];
        let args = crate::kernel::bind_call_args(m, &names, &c.args, &c.named, false)
            .ok_or_else(|| refuse(rand_node, m, "rand expects 2 args (measure, rng)"))?;
        (args[0], args[1])
    };
    let measure = instantiate_declared_draws(m, measure, bid, None);
    let (value, rng_out) = lower_closed_measure_sample(m, measure, rng)?;
    let result = if preserve_tuple || rand_result_is_destructured(m, bid, rand_node) {
        // Full spec §07 (value, new_rstate) contract: retain both slots for
        // host outputs or the parser's get(_,1)/get(_,2) projections.
        graph::call(m, BuiltinId::Tuple, &[value, rng_out])
    } else {
        // Value-terminal shortcut: `draws = rand(...)` used as a bare value /
        // read by string selector — return the bare value (unchanged).
        value
    };
    m.mark_sample_result(result);
    Ok(result)
}

/// A previous query's pins are realizations, not this sample's generative law.
/// Copy an affected draw cone under private names so lowering this query cannot
/// replace the values read by an earlier sampled output. Unpinned graphs keep
/// their existing bindings and lowering path.
fn instantiate_declared_draws(
    m: &mut Module,
    measure: NodeId,
    query: BindingId,
    protected: Option<&std::collections::HashSet<NodeId>>,
) -> NodeId {
    let mut pending = vec![measure];
    let mut seen = std::collections::HashSet::new();
    let mut seen_bindings = std::collections::HashSet::new();
    let mut draws = Vec::new();
    let mut pinned = false;
    while let Some(node) = pending.pop() {
        if !seen.insert(node) || is_rand_boundary(m, node) {
            continue;
        }
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(node)
            && let Some(binding) = m.binding_by_name(*name)
            && seen_bindings.insert(binding)
        {
            pinned |= m.query_pinned_rhs(binding).is_some();
            let rhs = m.declared_binding_rhs(binding);
            if draw_argument(m, rhs).is_some() {
                draws.push((binding, rhs));
            }
            pending.push(rhs);
        }
        m.for_each_child(node, |child| pending.push(child));
    }
    let shared =
        protected.is_some_and(|protected| draws.iter().any(|(_, rhs)| protected.contains(rhs)));
    if (!shared && !pinned) || draws.is_empty() {
        return measure;
    }

    let mut replacements = Vec::with_capacity(draws.len());
    let mut copies = Vec::with_capacity(draws.len());
    for (binding, rhs) in draws {
        let original = Ref {
            ns: RefNs::SelfMod,
            name: m.binding(binding).name,
        };
        let name = fresh_latent_name(m, binding, "draw");
        copies.push(m.add_binding(Binding {
            name,
            rhs,
            doc: None,
            public: false,
            synthetic: true,
        }));
        let value = m.alloc(Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }));
        replacements.push((original, value));
    }
    for binding in copies {
        let rhs = crate::kernel::substitute_admitted(
            m,
            m.binding(binding).rhs,
            &replacements,
            crate::kernel::Substitute::DeclaredDraws,
            true,
        );
        m.set_binding_rhs(binding, rhs);
    }
    let measure = crate::kernel::substitute_admitted(
        m,
        measure,
        &replacements,
        crate::kernel::Substitute::DeclaredDraws,
        true,
    );
    let name = fresh_latent_name(m, query, "law");
    m.add_binding(Binding {
        name,
        rhs: measure,
        doc: None,
        public: false,
        synthetic: true,
    });
    // Recompute phase and static iid shapes on the restored graph. The temporary
    // law binding makes its copied expression reachable to inference and is swept
    // once this query lowers.
    let _ = flatppl_infer::infer(m);
    measure
}

/// Each density or sampling query consumes its own declared law. Its explicit
/// point must not replace a realization read by a different source product.
pub fn isolate_query_draws(m: &mut Module, roots: &[Symbol]) {
    crate::canon::normalize_call_wrappers(m);
    let mut pending: Vec<_> = roots
        .iter()
        .filter_map(|&name| m.binding_by_name(name).map(|id| m.binding(id).rhs))
        .collect();
    let mut seen = std::collections::HashSet::new();
    let mut protected = std::collections::HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) || is_query(m, node) {
            continue;
        }
        if draw_argument(m, node).is_some() {
            protected.insert(node);
        }
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(node)
            && let Some(binding) = m.binding_by_name(*name)
        {
            pending.push(m.binding(binding).rhs);
        }
        m.for_each_child(node, |child| pending.push(child));
    }
    if protected.is_empty() {
        return;
    }
    let mut seen = std::collections::HashSet::new();
    let mut queries = Vec::new();
    for (binding, value) in m.bindings() {
        let mut pending = vec![value.rhs];
        while let Some(node) = pending.pop() {
            if !seen.insert(node) {
                continue;
            }
            if is_query(m, node) {
                queries.push((binding, node));
            }
            m.for_each_child(node, |child| pending.push(child));
        }
    }
    let mut replacements = std::collections::HashMap::new();
    for (binding, node) in queries {
        let Node::Call(mut call) = m.node(node).clone() else {
            unreachable!()
        };
        let Some(&measure) = call.args.first() else {
            continue;
        };
        let isolated = instantiate_declared_draws(m, measure, binding, Some(&protected));
        if measure != isolated {
            call.args[0] = isolated;
            replacements.insert(node, m.alloc(Node::Call(call)));
        }
    }
    if replacements.is_empty() {
        return;
    }
    let bindings: Vec<_> = m.bindings().map(|(id, b)| (id, b.rhs)).collect();
    for (binding, root) in bindings {
        let value = crate::driver::map_tree(m, root, &mut |_, id| replacements.get(&id).copied());
        m.set_binding_rhs(binding, value);
    }
}

fn is_query(m: &Module, node: NodeId) -> bool {
    matches!(m.node(node),Node::Call(call) if matches!(call.head.builtin(),Some(BuiltinId::Logdensityof | BuiltinId::Densityof | BuiltinId::Rand)))
}

/// An explicit query is a concrete value, before or after its own lowering.
pub(crate) fn is_rand_boundary(m: &Module, node: NodeId) -> bool {
    m.is_sample_result(node) || graph::expect_call(m, node, BuiltinId::Rand).is_some()
}

/// Is `rand_bid`'s value DESTRUCTURED — read via an INTEGER-literal tuple
/// projection (`get(_, k)` / `get0(_, k)`) rather than used as a bare value?
///
/// `rand(lawof(x), rng)` infers to `Tuple([domain(x), RngState])` (spec §07;
/// `crates/infer/src/ops.rs`'s `"rand"` phase arm). [`lower_rand`] uses this
/// predicate to DISPATCH the result shape: true builds the full 2-tuple
/// `tuple(value, advanced_rng)`; false returns the bare sampled value, dropping
/// the advanced rng. The parser's `v, s2 = rand(...)` decomposition sugar
/// (`lower_decomposition`, `crates/syntax/src/parser.rs`) lowers to exactly
/// `__0x1 = rand(...); v = get(__0x1, 1); s2 = get(__0x1, 2)` — a synthetic
/// tmp binding (name pattern `__0x<hex>`) plus 1-based integer-literal `get`
/// projections off it. A user can write the same shape directly with the
/// 0-based `get0(draws, 0)` / `get0(draws, 1)`. Getting this dispatch wrong in
/// the value-terminal direction would erase the tuple and substitute the bare
/// value in `rand_bid`'s place, leaving a surviving `get(<rand-value>, 1)` (or
/// `get0(<rand-value>, 0)`, etc.) indexing a NON-tuple — wrong/out-of-range
/// FlatPDL emitted SILENTLY, since the determiniser does not re-infer after the
/// rewrite and `is_flatpdl` is structural (whole-branch review finding:
/// "silent mislowering"). This predicate is what keeps the two paths sound.
///
/// A STRING-literal selector (`get(draws, "mu")` / `draws.mu`, record-field
/// access) is a DIFFERENT selector shape — `get_type`'s `Type::Record` arm
/// keys on `Node::Lit(Scalar::Str(_))`, never `Scalar::Int` — so it is not a
/// tuple projection and must NOT trip this predicate: the value-terminal
/// convention (`draws` standing in for the record `lower_rand` returns) still
/// needs its fields readable by name.
///
/// A `rand` nested inside a larger expression (`get0(rand(M, c.r), 1)` in a
/// lambda body) has no binding name of its own: it is destructured when an
/// integer projection reads the call directly.
fn rand_result_is_destructured(m: &Module, rand_bid: BindingId, rand_node: NodeId) -> bool {
    let binding = m.binding(rand_bid);
    if binding.rhs != rand_node {
        return subtree_has(m, binding.rhs, |id| {
            is_int_projection(m, id, |subject| subject == rand_node)
        });
    }
    let name = binding.name;
    m.bindings()
        .any(|(_, binding)| subtree_has_int_projection_of(m, binding.rhs, name))
}

/// BFS the subtree at `root` for a `get`/`get0` call whose first argument is
/// `(%ref self name)` and whose selector argument is an integer literal — see
/// [`rand_result_is_destructured`]. Mirrors the worklist-over-`for_each_child`
/// idiom used throughout this crate (e.g. this file's own
/// [`transitive_draw_bindings`], `Module::collect_referenced_names`).
fn subtree_has_int_projection_of(m: &Module, root: NodeId, name: Symbol) -> bool {
    subtree_has(m, root, |id| is_int_projection_of(m, id, name))
}

fn subtree_has(m: &Module, root: NodeId, pred: impl Fn(NodeId) -> bool) -> bool {
    let mut queue = vec![root];
    let mut qi = 0;
    while qi < queue.len() {
        let id = queue[qi];
        qi += 1;
        if pred(id) {
            return true;
        }
        m.for_each_child(id, |c| queue.push(c));
    }
    false
}

/// True iff `id` is `get(subject, k)` or `get0(subject, k)` where `subject` is
/// `(%ref self name)` and `k` is an integer literal — a tuple-slot projection
/// of the binding named `name`, as opposed to a string-selector field access.
fn is_int_projection_of(m: &Module, id: NodeId, name: Symbol) -> bool {
    is_int_projection(m, id, |subject| {
        matches!(
            m.node(subject),
            Node::Ref(Ref { ns: RefNs::SelfMod, name: n }) if *n == name
        )
    })
}

/// True iff `id` is `get(subject, k)` or `get0(subject, k)` with an integer
/// literal `k` and a subject that `is_subject` accepts.
fn is_int_projection(m: &Module, id: NodeId, is_subject: impl Fn(NodeId) -> bool) -> bool {
    let Some(c) = graph::expect_call(m, id, BuiltinId::Get)
        .or_else(|| graph::expect_call(m, id, BuiltinId::Get0))
    else {
        return false;
    };
    c.args.len() >= 2
        && is_subject(c.args[0])
        && matches!(m.node(c.args[1]), Node::Lit(Scalar::Int(_)))
}

/// `lawof(?m)` → `?m`, resolving `(%ref self x)` alias chains first.
fn strip_lawof(m: &Module, node: NodeId) -> Option<NodeId> {
    let (resolved, _) = resolve_ref(m, node);
    let c = graph::expect_call(m, resolved, BuiltinId::Lawof)?;
    (c.args.len() == 1).then(|| c.args[0])
}

/// Sample a MEASURE-POSITION measure — `rand`'s first argument, or the base of
/// a `pushfwd` — threading `rng`; returns `(value_node, advanced_rng_node)`.
///
/// §07 `rand(m, rstate)` types this argument as "a closed measure `m`", and §06
/// ("Fundamental measures and measure algebra") makes a primitive constructor
/// call a nullary kernel, i.e. closed; measure-to-measure operations preserve
/// arity, so `pushfwd(f, <closed>)` is closed too. §07's only stated exclusions
/// are "measures involving non-constant weighting … or multivariate truncation",
/// both still refused via [`classify_intractable_or_deferred`].
///
/// Separate from [`lower_measure_sample`], which doubles as the per-FIELD dispatcher
/// for a record law, because the two positions admit different sets (§04's variate /
/// measure distinction). Putting the primitive-constructor leaf in the shared
/// dispatcher would make `lawof(record(a = Normal(…)))` sample a field the model never
/// declared as a variate
/// (`tests/refuse.rs::undrawn_measure_in_a_record_field_still_refuses`).
pub(crate) fn lower_closed_measure_sample(
    m: &mut Module,
    measure: NodeId,
    rng: NodeId,
) -> Result<(NodeId, NodeId), RefuseError> {
    let (resolved, _) = resolve_ref(m, measure);
    if let Some(body) = crate::kernel::reduce_kernel_application(m, resolved) {
        return sample_applied_body(m, body, rng, None);
    }
    if let Some(law) = crate::density::exponential_tilt::recognize(m, resolved) {
        return sample_exponential_tilt(m, law, rng, None);
    }
    if let Some((mix, normalized)) = mixture::recognize(m, resolved) {
        return mixture::lower(m, mix, normalized, None, rng, None);
    }
    match builtin_op(m, resolved) {
        Some(BuiltinId::Lawof) => {
            let inner = strip_lawof(m, resolved)
                .ok_or_else(|| refuse(resolved, m, "lawof expects 1 arg"))?;
            // A boundary can fix the entire variate. Its law then returns the
            // supplied point without consuming any random bits.
            if !matches!(m.phase_of(inner), Some(Phase::Stochastic))
                && graph::draw_argument(m, resolve_ref(m, inner).0).is_none()
            {
                if is_derived_value_field(m, inner) && transitive_draw_bindings(m, inner).is_empty()
                {
                    return Ok((inner, rng));
                }
                return Err(refuse(
                    inner,
                    m,
                    "rand requires a law of a value with a known type",
                ));
            }
            // A deterministic expression of draws (`z = x * 2 + 1`) samples its latents
            // once each and passes through, as a derived record field does (§13
            // "Output reduction").
            // So does a draw whose kernel reads another latent: sampled alone, its
            // parent would stay an unlowered draw. The record path samples the cone once.
            let hierarchical = requires_shared_binding_rewrite(m, &[field_draw_binding(m, inner)]);
            if hierarchical || is_derived_value_field(m, inner) {
                let name = m.intern("value");
                let record = build_record(m, &[(name, inner)]);
                let (value, next) = lower_record_of_draws_sample(m, record, rng)?;
                let key = m.alloc(Node::Lit(Scalar::Str("value".into())));
                return Ok((graph::call(m, BuiltinId::Get, &[value, key]), next));
            }
            lower_closed_measure_sample(m, inner, rng)
        }
        Some(BuiltinId::Pushfwd) => lower_pushfwd_sample(m, resolved, rng, None),
        Some(BuiltinId::Joint) => lower_joint_sample(m, resolved, rng),
        Some(BuiltinId::Jointchain) => crate::jointchain::lower_jointchain_sample(m, resolved, rng),
        Some(BuiltinId::Locscale) => {
            let (base, shift, scale) = scalar_locscale(m, resolved)?;
            let (value, next) = lower_closed_measure_sample(m, base, rng)?;
            let scaled = graph::call(m, BuiltinId::Mul, &[scale, value]);
            Ok((graph::call(m, BuiltinId::Add, &[scaled, shift]), next))
        }
        Some(BuiltinId::Normalize) => lower_normalized_weight_sample(m, resolved, rng, None),
        Some(BuiltinId::Broadcast) => broadcast::lower(m, resolved, rng, None),
        Some(BuiltinId::Tilt) => lower_tilt_sample(m, resolved, rng, None),
        // §07's own worked `rand` example is `rand(iid(Normal(0, 1), 10), rstate)`:
        // a fixed-kernel `iid` is a nullary kernel, hence closed. Routes to the
        // SAME [`lower_iid_sample`] as the `draw(iid(K, n))` spelling, so both emit
        // the identical batched term.
        Some(BuiltinId::Iid) => {
            let (kernel, iid_node) = split_iid(m, resolved)
                .ok_or_else(|| refuse(resolved, m, "iid expects 2 args (kernel, count)"))?;
            lower_iid_sample(m, kernel, iid_node, rng, None)
        }
        Some(BuiltinId::Record) => lower_record_of_draws_sample(m, resolved, rng),
        Some(BuiltinId::Draw) => lower_draw(m, resolved, rng, None),
        Some(op @ (BuiltinId::Markovchain | BuiltinId::Kscan)) => {
            crate::chain::lower_chain_sample(m, resolved, rng, op)
        }
        _ => {
            // The intractable/deferred set first — `weighted(w, M)` and friends
            // carry positional args, so `split_constructor` would reject them
            // anyway, but with the generic "not a constructor" message instead of
            // the actionable §07 one.
            if let Some(err) = classify_intractable_or_deferred(m, resolved) {
                return Err(err);
            }
            // The leaf: a primitive constructor call IS a closed measure (§06), so
            // `rand(Normal(mu = 0.0, sigma = 1.0), s)` samples it directly with no
            // `lawof` wrapper. This is also what terminates [`lower_pushfwd_sample`]'s
            // recursion on its base.
            if let Some((ctor, kernel_input)) = split_constructor(m, resolved) {
                return Ok(build_sample_term(m, ctor, kernel_input, rng, None));
            }
            Err(refuse(
                resolved,
                m,
                "sample lowering: unsupported measure construct",
            ))
        }
    }
}

/// Sampling uses the affine map, not its inverse: signed scales keep their sign
/// and the base sample supplies the successor RNG without another draw.
fn scalar_locscale(m: &mut Module, node: NodeId) -> Result<(NodeId, NodeId, NodeId), RefuseError> {
    let call = graph::expect_call(m, node, BuiltinId::Locscale).unwrap();
    let [base, shift, scale] = &*call.args else {
        return Err(refuse(node, m, "locscale expects 3 args (m, shift, scale)"));
    };
    let (base, shift, scale) = (*base, *shift, *scale);
    let base_type = m.type_of(base).cloned().or_else(|| {
        flatppl_infer::infer_expression(m, base, &[])
            .0
            .remove(&base)
    });
    if !matches!(base_type, Some(Type::Measure { domain, .. }) if matches!(*domain, Type::Scalar(_)))
    {
        return Err(refuse(node, m, "locscale sampling requires a scalar base"));
    }
    for arg in [shift, scale] {
        if crate::density::confirmed_non_scalar(m, arg).is_some() {
            return Err(refuse(
                node,
                m,
                "scalar locscale sampling requires scalar shift and scale",
            ));
        }
    }
    Ok((base, shift, scale))
}

/// Constant weighting does not change a normalized law's samples or RNG use.
/// Dynamic invalid mass must still produce an undefined value, never a base draw.
fn lower_normalized_weight_sample(
    m: &mut Module,
    measure: NodeId,
    rng: NodeId,
    sample_name: Option<Symbol>,
) -> Result<(NodeId, NodeId), RefuseError> {
    if let Some(half) = restricted::symmetric_half(m, measure) {
        let draw = graph::call(m, BuiltinId::Draw, &[half.base]);
        let (point, next) = lower_draw(m, draw, rng, sample_name)?;
        return Ok((half.fold(m, point, false), next));
    }
    if let Some((tag, params)) = restricted::parameters(m, measure) {
        let ctor = m.alloc(Node::Const(tag));
        let input = build_record(m, &params);
        return Ok(build_sample_term(m, ctor, input, rng, sample_name));
    }
    if let Some(posterior) =
        flatppl_model_analysis::posterior::normalized_conjugate_product(m, measure)
    {
        return sample_conjugate_posterior(m, posterior, rng, None);
    }
    if let Some(block) = flatppl_model_analysis::posterior::gaussian_block::normalized(m, measure) {
        return sample_gaussian_block(m, block, rng);
    }
    if let Some(sample) = lower_normalized_superpose_sample(m, measure, rng, None) {
        return sample;
    }
    if let Some(normalized) = graph::expect_call(m, measure, BuiltinId::Normalize)
        && let [inner] = *normalized.args
        && let Some(law) = crate::density::tilt::ordered_restriction(
            m,
            inner,
            crate::density::tilt::Use::Restriction,
        )
    {
        return lower_set_sample(m, law, rng, sample_name);
    }
    let (base, valid) = normalized_sample_base(m, measure)?;
    let (value, next) = if sample_name.is_some() {
        let draw = graph::call(m, BuiltinId::Draw, &[base]);
        lower_draw(m, draw, rng, sample_name)?
    } else {
        lower_closed_measure_sample(m, base, rng)?
    };
    let value = if matches!(m.node(valid), Node::Lit(Scalar::Bool(true))) {
        value
    } else {
        crate::density::exponential_tilt::guard(m, value, valid)
    };
    Ok((value, next))
}

fn sample_gaussian_block(
    m: &mut Module,
    block: flatppl_model_analysis::posterior::gaussian_block::GaussianBlock,
    rng: NodeId,
) -> Result<(NodeId, NodeId), RefuseError> {
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    let invalid = m.alloc(Node::Lit(Scalar::Real(-1.0)));
    let scale = graph::call(m, BuiltinId::Ifelse, &[block.model_valid(), one, invalid]);
    let standard = graph::call(m, BuiltinId::Dist(DistId::Normal), &[zero, scale]);
    let size = m.alloc(Node::Lit(Scalar::Int(block.fields.len() as i64)));
    let iid = graph::call(m, BuiltinId::Iid, &[standard, size]);
    let (value, next) = lower_closed_measure_sample(m, iid, rng)?;
    if let Some(projection) = graph::expect_call(m, next, BuiltinId::Get0) {
        m.record_sample_origin(projection.args[0], block.update);
    }
    let value = block.draw_from_standard(m, value);
    let valid = block.valid(m);
    let fields: Vec<_> = block
        .fields
        .iter()
        .enumerate()
        .map(|(i, &field)| {
            let index = m.alloc(Node::Lit(Scalar::Int(i as i64)));
            let coordinate = graph::call(m, BuiltinId::Get0, &[value, index]);
            (
                field,
                crate::density::exponential_tilt::guard(m, coordinate, valid),
            )
        })
        .collect();
    Ok((build_record(m, &fields), next))
}

fn sample_conjugate_posterior(
    m: &mut Module,
    posterior: flatppl_model_analysis::posterior::ConjugateProduct,
    mut rng: NodeId,
    size: Option<NodeId>,
) -> Result<(NodeId, NodeId), RefuseError> {
    let mut values = Vec::with_capacity(posterior.fields.len());
    for field in posterior.fields {
        let law = field.distribution;
        let measure = match size {
            Some(size) => graph::call(m, BuiltinId::Iid, &[law, size]),
            None => law,
        };
        let (value, next) = lower_closed_measure_sample(m, measure, rng)?;
        // Either projection of a native draw can witness this rewrite.
        if let Some(projection) = graph::expect_call(m, next, BuiltinId::Get0) {
            m.record_sample_origin(projection.args[0], posterior.update);
        }
        let mut missing = m.alloc(Node::Lit(Scalar::Real(f64::NAN)));
        if let Some(dirichlet) = graph::expect_call(m, law, BuiltinId::Dist(DistId::Dirichlet)) {
            let alpha = dirichlet.args[0];
            let width = graph::call(m, BuiltinId::Lengthof, &[alpha]);
            missing = graph::call(m, BuiltinId::Fill, &[missing, width]);
        }
        if let Some(size) = size {
            missing = graph::call(m, BuiltinId::Fill, &[missing, size]);
        }
        let value = graph::call(m, BuiltinId::Ifelse, &[posterior.valid, value, missing]);
        values.push((field.field, value));
        rng = next;
    }
    let record = build_record(m, &values);
    let result = if size.is_some() {
        graph::call(m, BuiltinId::Table, &[record])
    } else {
        record
    };
    Ok((result, rng))
}

/// Distribute each scalar factor to all the leaves below it. A leaf
/// contributes its log mass to the categorical draw and its normalized
/// law to the value draw. Preserve source order for the RNG stream.
fn mixture_components(
    m: &mut Module,
    law: NodeId,
    log_mass: Option<NodeId>,
    batch: bool,
    logs: &mut Vec<NodeId>,
    bases: &mut Vec<NodeId>,
) -> Result<(), RefuseError> {
    let law = crate::density::resolve_ref_chain(m, law).0;
    match builtin_op(m, law) {
        Some(BuiltinId::Superpose) => {
            let parts = graph::expect_call(m, law, BuiltinId::Superpose)
                .unwrap()
                .args
                .clone();
            if parts.len() < 2 {
                return Err(refuse(law, m, "superpose requires at least two measures"));
            }
            for &part in &parts {
                mixture_components(m, part, log_mass, batch, logs, bases)?;
            }
        }
        Some(BuiltinId::Weighted | BuiltinId::Logweighted) => {
            let Node::Call(call) = m.node(law) else {
                unreachable!()
            };
            let [_, base] = *call.args else {
                return Err(refuse(law, m, "mixture sampling requires scalar weights"));
            };
            let factor = crate::density::component_logmass(m, law)?;
            let factor = if matches!(m.type_of(factor), Some(Type::Scalar(ScalarType::Integer))) {
                graph::call(m, BuiltinId::Real, &[factor])
            } else {
                factor
            };
            let sum = log_mass.map_or(factor, |log| graph::call(m, BuiltinId::Add, &[log, factor]));
            mixture_components(m, base, Some(sum), batch, logs, bases)?;
        }
        _ => {
            let Some(Type::Measure {
                domain,
                mass: flatppl_core::Mass::Normalized,
            }) = crate::density::known_type(m, law)
            else {
                return Err(refuse(
                    law,
                    m,
                    "superpose sampling requires probability components with constant weights",
                ));
            };
            if batch && !matches!(*domain, Type::Scalar(_)) {
                return Err(refuse(
                    law,
                    m,
                    "iid mixture sampling requires scalar components",
                ));
            }
            logs.push(log_mass.unwrap_or_else(|| m.alloc(Node::Lit(Scalar::Real(0.)))));
            bases.push(law);
        }
    }
    Ok(())
}

fn lower_normalized_superpose_sample(
    m: &mut Module,
    measure: NodeId,
    rng: NodeId,
    batch: Option<(NodeId, &[usize])>,
) -> Option<Result<(NodeId, NodeId), RefuseError>> {
    let [inner] = *graph::expect_call(m, measure, BuiltinId::Normalize)?.args else {
        return None;
    };
    let mut sum = crate::density::resolve_ref_chain(m, inner).0;
    for _ in 0..=m.node_count() {
        if !matches!(
            builtin_op(m, sum),
            Some(BuiltinId::Weighted | BuiltinId::Logweighted)
        ) {
            break;
        }
        let Node::Call(call) = m.node(sum) else {
            return None;
        };
        sum = crate::density::resolve_ref_chain(m, *call.args.get(1)?).0;
    }
    graph::expect_call(m, sum, BuiltinId::Superpose)?;
    let mut logs = Vec::new();
    let mut bases = Vec::new();
    if let Err(err) = crate::density::check_normalization(m, measure, inner)
        .and_then(|_| mixture_components(m, inner, None, batch.is_some(), &mut logs, &mut bases))
    {
        return Some(Err(err));
    }
    let logs = graph::call(m, BuiltinId::Vector, &logs);
    let probabilities = graph::call(m, BuiltinId::Softmax, &[logs]);
    let (index, mut cur) =
        mixture::sample_index(m, probabilities, batch.map(|(_, dims)| dims), rng);
    let mut values = Vec::with_capacity(bases.len());
    for base in bases {
        let sample = match batch {
            None => lower_closed_measure_sample(m, base, cur),
            Some((iid, _)) => lower_iid_sample(m, base, iid, cur, None),
        };
        let (value, next) = match sample {
            Ok(sample) => sample,
            Err(err) => return Some(Err(err)),
        };
        values.push(value);
        cur = next;
    }
    let mut selected = values.pop().expect("a superpose has components");
    for (i, value) in values.into_iter().enumerate().rev() {
        let i = m.alloc(Node::Lit(Scalar::Int(i as i64)));
        let apply = if batch.is_some() {
            crate::density::tilt::elementwise
        } else {
            graph::call
        };
        let chosen = apply(m, BuiltinId::Equal, &[index, i]);
        selected = apply(m, BuiltinId::Ifelse, &[chosen, value, selected]);
    }
    Some(Ok((selected, cur)))
}

fn normalized_sample_base(
    m: &mut Module,
    measure: NodeId,
) -> Result<(NodeId, NodeId), RefuseError> {
    let (base, valid) = crate::density::normalized_scalar_weight(m, measure).ok_or_else(|| {
        refuse(
            measure,
            m,
            "normalized sampling requires a scalar constant weight and a probability base",
        )
    })?;
    match m.node(valid) {
        Node::Lit(Scalar::Bool(true)) => {}
        Node::Lit(Scalar::Bool(false)) => {
            return Err(refuse(
                measure,
                m,
                "normalization requires finite positive mass",
            ));
        }
        _ => {
            let base = crate::density::resolve_ref_chain(m, base).0;
            if !matches!(m.type_of(base), Some(Type::Measure { domain, .. })
                if matches!(domain.as_ref(), Type::Scalar(ScalarType::Real)))
            {
                return Err(refuse(
                    measure,
                    m,
                    "dynamic normalized weights currently require a real scalar variate",
                ));
            }
        }
    }
    Ok((base, valid))
}

/// `pushfwd(f, M)` in measure position → sample `M`, then apply `f` FORWARD to the
/// sampled value; the rng is the one `M`'s sample advanced.
///
/// $X \sim M \Rightarrow f(X) \sim f_* M$ by the definition of the pushforward (§06
/// `pushfwd`: $(f_* M)(Y) = M(f^{-1}(Y))$), so sampling needs **no inverse and no
/// Jacobian** — this path must never touch `crate::invert` or the bijection registry
/// the density side uses, and `f` need not be injective. Nested `pushfwd`s recurse to
/// [`lower_closed_measure_sample`]'s primitive-constructor leaf.
///
/// The forward application is `(%call f <sampled value>)`, and only two forms resolve
/// to FlatPDL:
///
/// * a **bare builtin** callee (`pushfwd(exp, …)`) — `canon::inline`'s
///   `builtin_callee_head` rewrites the head to a direct builtin call;
/// * a **reified** `functionof`/lambda that beta-reduces under
///   [`crate::kernel::reduce_kernel_application`], applied here rather than left to the
///   driver's fixpoint so a map that does NOT reduce refuses HERE, naming the map.
///
/// A surviving `CallHead::User` refuses at exit anyway
/// (`NonConformKind::ResidualUserCall`); refusing here gives the specific reason.
fn lower_pushfwd_sample(
    m: &mut Module,
    pushfwd_node: NodeId,
    rng: NodeId,
    batch: Option<(NodeId, usize)>,
) -> Result<(NodeId, NodeId), RefuseError> {
    let (map, base) = {
        let c = graph::expect_call(m, pushfwd_node, BuiltinId::Pushfwd)
            .ok_or_else(|| refuse(pushfwd_node, m, "expected pushfwd"))?;
        if c.args.len() < 2 {
            return Err(refuse(
                pushfwd_node,
                m,
                "pushfwd expects a map and a measure",
            ));
        }
        (c.args[0], c.args[1])
    };
    let resolved = crate::density::resolve_ref_chain(m, map).0;
    let map = graph::expect_call(m, resolved, BuiltinId::Bijection)
        .and_then(|c| c.args.first().copied())
        .unwrap_or(map);
    let parameter = crate::extras::bind_extras(m, pushfwd_node, map, 2, 1)?;
    if let Some((iid, rank)) = batch {
        let base = crate::density::resolve_ref_chain(m, base).0;
        let Some(Type::Measure { domain, .. }) = crate::density::known_type(m, base) else {
            return Err(refuse(base, m, "iid pushfwd needs a known base domain"));
        };
        if !matches!(domain.as_ref(), Type::Scalar(_)) {
            return Err(refuse(base, m, "iid pushfwd needs a scalar base"));
        }
        let (values, next) = lower_iid_sample(m, base, iid, rng, None)?;
        let (name, reference, point) = crate::density::broadcast::placeholder(m, *domain);
        let body = sample_map_body(m, pushfwd_node, map, point, &parameter)?;
        let mapped = crate::density::broadcast::map_body(
            m,
            body,
            vec![(name, reference)],
            vec![values],
            rank,
        );
        return Ok((mapped, next));
    }
    let (value, rng_out) = lower_closed_measure_sample(m, base, rng)?;
    Ok((
        sample_map_body(m, pushfwd_node, map, value, &parameter)?,
        rng_out,
    ))
}

fn sample_map_body(
    m: &mut Module,
    pushfwd_node: NodeId,
    map: NodeId,
    value: NodeId,
    parameter: &[NodeId],
) -> Result<NodeId, RefuseError> {
    let applied = build_callback_call(m, map, value, parameter)?;
    if matches!(
        m.node(crate::density::resolve_ref_chain(m, map).0),
        Node::Const(_)
    ) {
        if graph::expect_call(m, value, BuiltinId::Record).is_some() {
            return Err(refuse(
                pushfwd_node,
                m,
                "pushfwd's bare built-in map cannot consume a whole record variate",
            ));
        }
        return Ok(applied);
    }
    let reduced = crate::kernel::reduce_kernel_application(m, applied).ok_or_else(|| {
        refuse(
            pushfwd_node,
            m,
            "pushfwd's map does not reduce at the sampled variate and its additional arguments",
        )
    })?;
    Ok(reduced)
}

/// Sample `measure`, threading `rng`; returns `(value_node, advanced_rng_node)`.
///
/// This is the per-FIELD dispatcher for a record law — see
/// [`lower_closed_measure_sample`] for why measure position has its own entry
/// point and why the primitive-constructor leaf must not be added here.
fn lower_measure_sample(
    m: &mut Module,
    measure: NodeId,
    rng: NodeId,
) -> Result<(NodeId, NodeId), RefuseError> {
    // Resolve a single level of `(%ref self x)` indirection on the measure side,
    // mirroring `density::lower_measure_density`'s dispatch.
    let (resolved, _) = resolve_ref(m, measure);
    match builtin_op(m, resolved) {
        Some(BuiltinId::Record) => lower_record_of_draws_sample(m, resolved, rng),
        Some(BuiltinId::Draw) => lower_draw(m, resolved, rng, None),
        // Intractable (§07's `rand` exclusion clause + §13 "Refused constructs") /
        // deferred (simply not built in this vertical) — see
        // `classify_intractable_or_deferred`.
        // This dispatch arm is reached when one of these ops is `lawof`'s direct
        // argument, or a NOT-yet-drawn measure sitting in a record field (the
        // uniform per-field fold in `lower_record_of_draws_sample`/
        // `lower_shared_record_sample` calls back into this function for every
        // field, regardless of what op the field's value resolves to). The far
        // more common surface shape — `draw(weighted(...))`,
        // `draw(truncate(...))`, etc. — is classified the SAME way from inside
        // `lower_draw`, since that path never reaches this `match` at all (see
        // that function's doc comment).
        _ => Err(
            classify_intractable_or_deferred(m, resolved).unwrap_or_else(|| {
                refuse(
                    resolved,
                    m,
                    "sample lowering: unsupported measure construct",
                )
            }),
        ),
    }
}

/// Classify a RESOLVED measure node as one of the ops this sample vertical
/// intentionally does not lower, or `None` if `resolved`'s builtin head is not
/// one of them (the caller then falls back to its own generic refuse).
///
/// Two buckets. There is no enumerated "tractable set" in the spec to check
/// against — §07 "rand" states a CRITERION: "`rand` does not support measures
/// for which [efficient IID generation] is an intractable problem, especially
/// measures involving non-constant weighting (via `weighted(f, base)`,
/// `logweighted(g, base)`, or `bayesupdate(L, prior)`) or multivariate
/// truncation" — "especially" introduces examples, not a whitelist. §13
/// "Refused constructs" separately and explicitly names the same two shapes as
/// refused for a sampled output. Only those two are classified **intractable**
/// here; everything else this function refuses is **deferred** (not
/// spec-excluded, simply unbuilt):
/// * **Intractable** (§07 "rand"'s exclusion clause; §13 "Refused
///   constructs") — `weighted`/`logweighted`/`bayesupdate` (a reweighted
///   measure has no direct sampling recipe; realizing its law needs a
///   change-of-measure algorithm — rejection/importance sampling, MCMC — which
///   is out of scope for this MVP's exact, deterministic lowering), and a
///   `truncate` whose base is CONFIRMED multivariate (no general sampling
///   recipe for an arbitrary multivariate truncated region either).
/// * **Deferred** — `kchain`/`superpose`, and a univariate `truncate`: none of
///   these are spec-excluded (a later vertical could add inverse-CDF/rejection
///   truncated sampling, or thread the rng through a Kleisli chain), they are
///   simply not built in this one (direct draws + record-of-draws + shared
///   ancestors + pushforwards + `joint`/`jointchain`).
///
/// `pushfwd` is deliberately NOT in either bucket: in measure position it is
/// sampled ([`lower_pushfwd_sample`]), and in `draw` position it is refused for a
/// different, semantic reason ([`refuse_draw_of_pushfwd`]).
///
/// Shared by [`lower_measure_sample`]'s dispatcher,
/// [`lower_closed_measure_sample`]'s fallback, and (via
/// [`classify_drawn_measure`]) the two places a `draw`'s inner measure is read.
fn classify_intractable_or_deferred(m: &Module, resolved: NodeId) -> Option<RefuseError> {
    match builtin_op(m, resolved) {
        Some(BuiltinId::Weighted | BuiltinId::Logweighted | BuiltinId::Bayesupdate) => {
            Some(refuse_weighted_family(m, resolved))
        }
        Some(BuiltinId::Truncate) => Some(refuse_truncate(m, resolved)),
        Some(BuiltinId::Kchain | BuiltinId::Superpose) => {
            Some(refuse_deferred_combinator(m, resolved))
        }
        _ => None,
    }
}

/// Classify the inner measure of a `draw` — [`classify_intractable_or_deferred`]
/// plus the `pushfwd` case, which is refused in DRAW position (a fresh draw whose
/// base law shares latents with the surrounding model) even though it is sampled
/// in MEASURE position. Shared by [`lower_draw`] and [`lower_shared_record_sample`]'s
/// latent loop — the two places a `draw`'s measure is read.
fn classify_drawn_measure(m: &Module, resolved: NodeId) -> Option<RefuseError> {
    if matches!(builtin_op(m, resolved), Some(BuiltinId::Pushfwd)) {
        return Some(refuse_draw_of_pushfwd(m, resolved));
    }
    classify_intractable_or_deferred(m, resolved)
}

/// `draw(pushfwd(f, M))`: refused — and NOT because a pushforward is hard to
/// sample (in measure position it is the easy case; see
/// [`lower_pushfwd_sample`]).
///
/// Per §04 a `draw` introduces a **fresh** stochastic node, so
/// `d = draw(pushfwd(f, lawof(record(y1 = y1, y2 = y2))))` is independent of the
/// existing `y1`/`y2`, not a spelling of `d = f(record(y1 = y1, y2 = y2))`. Reusing
/// those samples would emit a perfectly dependent joint where the model asked for
/// independence. Drawing it needs the base law sampled a SECOND time, independently of
/// the surrounding model's copies of the same latents, which this vertical does not
/// build.
fn refuse_draw_of_pushfwd(m: &Module, id: NodeId) -> RefuseError {
    refuse(
        id,
        m,
        "draw(pushfwd(f, M)) is a fresh, independent draw from the pushforward law, not a function \
         of the draws inside M; resampling M independently is not implemented",
    )
}

/// `weighted`/`logweighted`/`bayesupdate`: refused per §07 "rand"'s exclusion
/// clause and §13 "Refused constructs" — see [`classify_intractable_or_deferred`].
fn refuse_weighted_family(m: &Module, id: NodeId) -> RefuseError {
    refuse(
        id,
        m,
        "sampling a weighted/logweighted/bayesupdate measure is intractable (§07 \"rand\" names \
         non-constant weighting; §13 \"Refused constructs\" names it explicitly)",
    )
}

/// `truncate(base, S)`: dispatch on whether `base`'s domain is CONFIRMED
/// multivariate (intractable) or not (deferred — see
/// [`classify_intractable_or_deferred`]).
fn refuse_truncate(m: &Module, id: NodeId) -> RefuseError {
    if truncate_is_confirmed_multivariate(m, id) {
        refuse(
            id,
            m,
            "sampling a multivariate truncated measure is intractable (§07 \"rand\" names \
             multivariate truncation; §13 \"Refused constructs\" names it explicitly)",
        )
    } else {
        refuse_deferred_combinator(m, id)
    }
}

/// Is `truncate_node`'s inferred domain CONFIRMED multivariate (`Array`/
/// `TVector`, e.g. a truncated `MvNormal`)? `truncate(base, S)` infers to
/// `fresh_measure(arg_ty(base))` (`crates/infer/src/ops.rs`), so the truncate
/// node's OWN domain already reflects `base`'s — no need to resolve `base`
/// separately. `false` for a confirmed-scalar OR an unresolved/deferred domain:
/// unlike the density-side cat-slice hazard this deliberately does NOT mirror
/// (`lower_joint`'s fail-closed "unconfirmed ⇒ refuse too"), there is no silent
/// mislowering risk here in either direction — an unresolved-domain `truncate`
/// simply falls through to the (still-a-refusal) deferred-combinator message
/// instead of the intractable one.
fn truncate_is_confirmed_multivariate(m: &Module, truncate_node: NodeId) -> bool {
    matches!(
        m.type_of(truncate_node),
        Some(Type::Measure { domain, .. })
            if matches!(domain.as_ref(), Type::Array { .. } | Type::TVector { .. })
    )
}

/// `kchain`/`superpose`, and a univariate `truncate` (via
/// [`refuse_truncate`]): sample lowering for these is simply not built in this
/// vertical — see [`classify_intractable_or_deferred`].
fn refuse_deferred_combinator(m: &Module, id: NodeId) -> RefuseError {
    refuse(
        id,
        m,
        "sample lowering for this combinator is deferred to the full sample path (this \
         vertical covers direct draws + record-of-draws + shared ancestors)",
    )
}

/// Sample retained parents before the conditional leaf, including when
/// the application is itself a field of an enclosing joint law.
fn sample_applied_body(
    m: &mut Module,
    body: NodeId,
    rng: NodeId,
    sample_name: Option<Symbol>,
) -> Result<(NodeId, NodeId), RefuseError> {
    if split_kernel_constructor(m, body).is_some() && !transitive_draw_bindings(m, body).is_empty()
    {
        let draw = graph::call(m, BuiltinId::Draw, &[body]);
        let value = crate::kernel::named_draw(m, draw);
        let law = graph::call(m, BuiltinId::Lawof, &[value]);
        return lower_closed_measure_sample(m, law, rng);
    }
    if sample_name.is_some() {
        let draw = graph::call(m, BuiltinId::Draw, &[body]);
        lower_draw(m, draw, rng, sample_name)
    } else {
        lower_closed_measure_sample(m, body, rng)
    }
}

/// `draw(kernel(kwargs))` → `builtin_sample` leaf.
///
/// **`draw(<op>(...))` is the common surface shape for an intractable/deferred
/// measure** — `draw(weighted(w, M))`, `draw(truncate(M, S))`,
/// `draw(superpose(...))`, etc. — far more common than one of these ops
/// appearing un-drawn (`lower_measure_sample`'s own dispatch arm, reached only
/// when the op is `lawof`'s direct argument or an un-drawn record field). This
/// function's inner measure is read straight off `draw`'s argument, never
/// routed back through [`lower_measure_sample`]'s dispatcher, so WITHOUT the
/// classification below, `draw(weighted(...))` would instead fall through to
/// [`split_constructor`]'s generic "expected a built-in kernel constructor"
/// message: true (a `weighted(...)` call is not a leaf constructor), but not
/// the ACTIONABLE reason. Classify the resolved inner measure the same way
/// [`lower_measure_sample`] does first, so this shape gets the same message.
/// A shared record supplies `sample_name` to bind the primitive tuple before
/// either slot is projected or the sampled value is transformed.
fn lower_draw(
    m: &mut Module,
    draw_node: NodeId,
    rng: NodeId,
    sample_name: Option<Symbol>,
) -> Result<(NodeId, NodeId), RefuseError> {
    let inner_measure = {
        let c = graph::expect_call(m, draw_node, BuiltinId::Draw)
            .ok_or_else(|| refuse(draw_node, m, "expected draw"))?;
        if c.args.len() != 1 {
            return Err(refuse(draw_node, m, "draw expects 1 arg"));
        }
        c.args[0]
    };
    let (inner_resolved, _) = resolve_ref(m, inner_measure);
    if let Some(body) = crate::kernel::reduce_kernel_application(m, inner_resolved) {
        return sample_applied_body(m, body, rng, sample_name);
    }
    if let Some(law) = crate::density::exponential_tilt::recognize(m, inner_resolved) {
        return sample_exponential_tilt(m, law, rng, sample_name);
    }
    if let Some((mix, normalized)) = mixture::recognize(m, inner_resolved) {
        return mixture::lower(m, mix, normalized, None, rng, sample_name);
    }
    if let Some(err) = classify_drawn_measure(m, inner_resolved) {
        return Err(err);
    }
    if builtin_op(m, inner_resolved) == Some(BuiltinId::Locscale) {
        let (base, shift, scale) = scalar_locscale(m, inner_resolved)?;
        let draw = graph::call(m, BuiltinId::Draw, &[base]);
        let (value, next) = lower_draw(m, draw, rng, sample_name)?;
        let scaled = graph::call(m, BuiltinId::Mul, &[scale, value]);
        return Ok((graph::call(m, BuiltinId::Add, &[scaled, shift]), next));
    }
    // Fan-out: `draw(iid(K, n))` → ONE batched `builtin_sample`, via the same
    // [`lower_iid_sample`] the measure-position `rand(iid(K, n), s)` spelling uses.
    if let Some((kernel, iid_node)) = split_iid(m, inner_measure) {
        return lower_iid_sample(m, kernel, iid_node, rng, sample_name);
    }
    if builtin_op(m, inner_resolved) == Some(BuiltinId::Tilt) {
        return lower_tilt_sample(m, inner_resolved, rng, sample_name);
    }
    // A joint has no single primitive tuple to name: its components are drawn by the
    // record-of-draws fold, and a shared latent's binding is rewritten to the result.
    if builtin_op(m, inner_resolved) == Some(BuiltinId::Joint) {
        return lower_joint_sample(m, inner_resolved, rng);
    }
    if builtin_op(m, inner_resolved) == Some(BuiltinId::Jointchain) {
        return crate::jointchain::lower_jointchain_sample(m, inner_resolved, rng);
    }
    if builtin_op(m, inner_resolved) == Some(BuiltinId::Normalize) {
        return lower_normalized_weight_sample(m, inner_resolved, rng, sample_name);
    }
    if builtin_op(m, inner_resolved) == Some(BuiltinId::Broadcast) {
        return broadcast::lower(m, inner_resolved, rng, sample_name);
    }
    if let Some(op @ (BuiltinId::Markovchain | BuiltinId::Kscan)) = builtin_op(m, inner_resolved) {
        return crate::chain::lower_chain_sample(m, inner_resolved, rng, op);
    }
    let (ctor, kernel_input) = split_constructor(m, inner_measure).ok_or_else(|| {
        refuse(
            inner_measure,
            m,
            "sample leaf: expected a built-in kernel constructor",
        )
    })?;
    Ok(build_sample_term(m, ctor, kernel_input, rng, sample_name))
}

/// Sort iid samples for an ordered law, or project independent Normals onto
/// zero sum. Each rule retains the primitive sample's successor state.
fn lower_tilt_sample(
    m: &mut Module,
    measure: NodeId,
    rng: NodeId,
    sample_name: Option<Symbol>,
) -> Result<(NodeId, NodeId), RefuseError> {
    if let Some(law) = crate::density::exponential_tilt::recognize(m, measure) {
        return sample_exponential_tilt(m, law, rng, sample_name);
    }
    let law = crate::density::tilt::on_set(m, measure,crate::density::tilt::Use::Sample)?.ok_or_else(|| {
        refuse(
            measure,
            m,
            "tilt sampling requires a supported closed law on Lebesgue(ordered(n)) or Lebesgue(zerosum(n))",
        )
    })?;
    lower_set_sample(m, law, rng, sample_name)
}

fn lower_set_sample(
    m: &mut Module,
    law: crate::density::tilt::SetLaw,
    rng: NodeId,
    sample_name: Option<Symbol>,
) -> Result<(NodeId, NodeId), RefuseError> {
    use crate::density::tilt::{SetLaw, elementwise, normal_parameters, project_sum};
    match law {
        SetLaw::IidNormal(normal) => Ok(lower_iid_normal_on_set(m, normal, rng, sample_name)),
        SetLaw::OrderedIid {
            source,
            kernel,
            n,
            valid,
            ..
        } => {
            let (value, rng_out) = lower_iid_sample(m, kernel, source, rng, sample_name)?;
            let sorted = graph::call(m, BuiltinId::SortVector, &[value]);
            let sample = if let Some(valid) = valid {
                let nan = m.alloc(Node::Lit(Scalar::Real(f64::NAN)));
                let size = m.alloc(Node::Lit(Scalar::Int(n as i64)));
                let invalid = graph::call(m, BuiltinId::Fill, &[nan, size]);
                graph::call(m, BuiltinId::Ifelse, &[valid, sorted, invalid])
            } else {
                sorted
            };
            Ok((sample, rng_out))
        }
        SetLaw::ZeroSumNormals(normal) => {
            let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
            let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
            let parameters = [(m.intern("mu"), zero), (m.intern("sigma"), one)];
            let input = build_record(m, &parameters);
            let ctor = m.intern("Normal");
            let ctor = m.alloc(Node::Const(ctor));
            let (z, rng_out) = build_iid_sample_term(m, ctor, input, &[normal.n], rng, sample_name);
            if normal.n == 1 {
                return Ok((graph::call(m, BuiltinId::Vector, &[zero]), rng_out));
            }
            let (mu, sigma, variance, total) = normal_parameters(m, &normal);
            let center = project_sum(m, mu, variance, total);
            let noise = elementwise(m, BuiltinId::Mul, &[z, sigma]);
            let noise = project_sum(m, noise, variance, total);
            Ok((elementwise(m, BuiltinId::Add, &[center, noise]), rng_out))
        }
    }
}

fn sample_exponential_tilt(
    m: &mut Module,
    law: crate::density::exponential_tilt::Law,
    rng: NodeId,
    sample_name: Option<Symbol>,
) -> Result<(NodeId, NodeId), RefuseError> {
    let (ctor, parameters) = exponential_tilt_constructor(m, &law)
        .ok_or_else(|| refuse(law.measure, m, "exponential tilt needs a primitive law"))?;
    let (value, next) = build_sample_term(m, ctor, parameters, rng, sample_name);
    Ok((
        crate::density::exponential_tilt::guard_sample(m, value, law.valid, law.integer),
        next,
    ))
}

fn exponential_tilt_constructor(
    m: &mut Module,
    law: &crate::density::exponential_tilt::Law,
) -> Option<(NodeId, NodeId)> {
    let (ctor, mut parameters) = split_kernel_constructor(m, law.measure)?;
    if let Some(log_beta) = law.log_beta {
        // Sampling-only metadata retains a Gamma mixing rate that need not
        // be representable. This is not a public constructor parameter.
        let name = m.intern("log_beta");
        let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
        let safe = graph::call(m, BuiltinId::Ifelse, &[law.valid, log_beta, zero]);
        parameters.push((name, safe));
    }
    let ctor = crate::density::constructor_tag(m, ctor);
    Some((ctor, build_record(m, &parameters)))
}

/// Keep the iid Normal arithmetic and RNG consumption unchanged.
fn lower_iid_normal_on_set(
    m: &mut Module,
    normal: crate::density::tilt::NormalOnSet,
    rng: NodeId,
    sample_name: Option<Symbol>,
) -> (NodeId, NodeId) {
    use crate::density::tilt::{NormalSet, elementwise};

    let mu = match normal.kind {
        NormalSet::Ordered => normal.mu,
        NormalSet::ZeroSum => m.alloc(Node::Lit(Scalar::Real(0.0))),
    };
    let sigma = match normal.kind {
        NormalSet::Ordered => normal.sigma,
        NormalSet::ZeroSum => m.alloc(Node::Lit(Scalar::Real(1.0))),
    };
    let parameters = [(m.intern("mu"), mu), (m.intern("sigma"), sigma)];
    let input = build_record(m, &parameters);
    let ctor = m.intern("Normal");
    let ctor = m.alloc(Node::Const(ctor));
    let (value, rng_out) = build_iid_sample_term(m, ctor, input, &[normal.n], rng, sample_name);
    let value = match normal.kind {
        NormalSet::Ordered => graph::call(m, BuiltinId::SortVector, &[value]),
        NormalSet::ZeroSum => {
            let sum = graph::call(m, BuiltinId::Sum, &[value]);
            let n = m.alloc(Node::Lit(Scalar::Real(normal.n as f64)));
            let mean = graph::call(m, BuiltinId::Divide, &[sum, n]);
            let centered = elementwise(m, BuiltinId::Sub, &[value, mean]);
            elementwise(m, BuiltinId::Mul, &[centered, normal.sigma])
        }
    };
    (value, rng_out)
}

/// `iid(K, size)` with a fixed kernel and static product axes → one batched
/// `builtin_sample(rng, ctor, input, n, m, ...)` (spec §07 measure-eval-prims:
/// `builtin_sample`'s size-dims form returns an IID array with a
/// SINGLE advanced `new_rngstate`, not one per element).
///
/// Shared by BOTH spellings of the same measure, so they emit the identical term:
/// [`lower_draw`]'s `draw(iid(K, n))` and [`lower_closed_measure_sample`]'s
/// measure-position `rand(iid(K, n), s)` — §07's own worked `rand` example
/// (`random_data, rstate2 = rand(iid(Normal(0, 1), 10), rstate)`), admissible
/// because a fixed-kernel `iid` is itself a nullary kernel, i.e. a closed measure.
///
/// Scalar affine maps and normalized weights are lifted over that one batch.
/// [`split_constructor`] rejects unsupported leaves, in particular a
/// `broadcast(K, arr0, arr1, …)` kernel (an
/// array-of-kernels measure with DIFFERING per-element params, §04 broadcasting)
/// has positional args, so it is refused rather than mislowered as a fixed-kernel
/// fan-out.
fn lower_iid_sample(
    m: &mut Module,
    kernel: NodeId,
    iid_node: NodeId,
    rng: NodeId,
    sample_name: Option<Symbol>,
) -> Result<(NodeId, NodeId), RefuseError> {
    let (kernel, _) = resolve_ref(m, kernel);
    if let Some(body) = crate::kernel::reduce_kernel_application(m, kernel) {
        // A retained parent is private to each application. If a
        // conjugate row supplies its marginal, draw the product of those
        // marginals rather than sharing a single parent across lanes.
        if !transitive_draw_bindings(m, body).is_empty()
            && let Some(marginal) = crate::marginal::conjugate_marginal_measure(m, body, &[])
            && let crate::marginal::MarginalForm::Measure(law) = marginal?
        {
            return lower_iid_sample(m, law, iid_node, rng, sample_name);
        }
        return lower_iid_sample(m, body, iid_node, rng, sample_name);
    }
    if matches!(
        builtin_op(m, kernel),
        Some(BuiltinId::Iid | BuiltinId::Broadcast)
    ) && let Some(point) = repeated_point(m, iid_node)
    {
        return sample_point(m, point, rng, sample_name);
    }
    if builtin_op(m, kernel) == Some(BuiltinId::Jointchain) {
        let size =
            graph::expect_call(m, iid_node, BuiltinId::Iid).and_then(|c| c.args.get(1).copied());
        let n = size
            .and_then(|size| flatppl_infer::fixed_int_value(m, size))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| refuse(iid_node, m, "iid of a jointchain needs a fixed scalar size"))?;
        return crate::jointchain::lower_iid_jointchain_sample(m, kernel, n, rng);
    }
    if let Some(posterior) =
        flatppl_model_analysis::posterior::normalized_conjugate_product(m, kernel)
    {
        let [_, size] = *graph::expect_call(m, iid_node, BuiltinId::Iid)
            .expect("iid sample")
            .args
        else {
            return Err(refuse(
                iid_node,
                m,
                "iid of a posterior record requires a scalar size",
            ));
        };
        if flatppl_infer::fixed_int_value(m, size).is_none() {
            return Err(refuse(
                iid_node,
                m,
                "iid of a posterior record requires a fixed scalar size",
            ));
        }
        return sample_conjugate_posterior(m, posterior, rng, Some(size));
    }
    if m.type_of(iid_node).is_none()
        && let Some(ty) = flatppl_infer::infer_expression(m, iid_node, &[])
            .0
            .remove(&iid_node)
    {
        m.set_type(iid_node, ty);
    }
    let shape = iid_static_shape(m, iid_node).ok_or_else(|| {
        refuse(
            iid_node,
            m,
            "iid sample size is not a statically-resolved shape (dynamic or unresolved domain)",
        )
    })?;
    if builtin_op(m, kernel) == Some(BuiltinId::Pushfwd) {
        return lower_pushfwd_sample(m, kernel, rng, Some((iid_node, shape.len())));
    }
    if let Some((base, inner)) = split_iid(m, kernel) {
        // Draw one contiguous batch. Partition only the draw axis so each
        // vector or matrix event stays intact at every nested iid level.
        let dims = iid_static_shape(m, inner)
            .ok_or_else(|| refuse(inner, m, "nested iid requires fixed sizes"))?;
        let size = |axes: &[usize]| {
            axes.iter()
                .try_fold(1u32, |n, &axis| n.checked_mul(u32::try_from(axis).ok()?))
        };
        let (width, count) = size(&dims)
            .and_then(|w| Some((w, w.checked_mul(size(&shape)?)?)))
            .filter(|&(_, count)| count > 0)
            .ok_or_else(|| {
                refuse(
                    inner,
                    m,
                    "nested iid needs a representable positive sample count",
                )
            })?;
        let length = m.alloc(Node::Lit(Scalar::Int(i64::from(count))));
        let flat = graph::call(m, BuiltinId::Iid, &[base, length]);
        let (draws, next) = lower_iid_sample(m, base, flat, rng, sample_name)?;
        let width = m.alloc(Node::Lit(Scalar::Int(i64::from(width))));
        let mut blocks = graph::call(m, BuiltinId::Partition, &[draws, width]);
        if dims.len() > 1 {
            let (name, reference, block) = crate::density::broadcast::placeholder(m, Type::Any);
            let body = reshape_events(m, block, &dims);
            let map = m.alloc(Node::Call(flatppl_core::Call {
                head: CallHead::Builtin(BuiltinId::Functionof),
                args: Box::new([body]),
                named: Box::default(),
                inputs: Some(flatppl_core::Inputs::Spec(Box::new([(name, reference)]))),
            }));
            blocks = graph::call(m, BuiltinId::Broadcast, &[map, blocks]);
        }
        return Ok((reshape_events(m, blocks, &shape), next));
    }
    if let Some((mix, normalized)) = mixture::recognize(m, kernel) {
        return mixture::lower(m, mix, normalized, Some(&shape), rng, sample_name);
    }
    if let Some(law) = crate::density::exponential_tilt::recognize(m, kernel) {
        let (ctor, parameters) = exponential_tilt_constructor(m, &law)
            .ok_or_else(|| refuse(law.measure, m, "exponential tilt needs a primitive law"))?;
        let (value, next) = build_iid_sample_term(m, ctor, parameters, &shape, rng, sample_name);
        return Ok((
            crate::density::exponential_tilt::guard_sample(m, value, law.valid, law.integer),
            next,
        ));
    }
    if builtin_op(m, kernel) == Some(BuiltinId::Locscale) {
        let (base, shift, scale) = scalar_locscale(m, kernel)?;
        let (value, next) = lower_iid_sample(m, base, iid_node, rng, sample_name)?;
        let scaled = crate::density::tilt::elementwise(m, BuiltinId::Mul, &[scale, value]);
        return Ok((
            crate::density::tilt::elementwise(m, BuiltinId::Add, &[scaled, shift]),
            next,
        ));
    }
    if builtin_op(m, kernel) == Some(BuiltinId::Normalize) {
        if let Some(half) = restricted::symmetric_half(m, kernel) {
            let (point, next) = lower_iid_sample(m, half.base, iid_node, rng, sample_name)?;
            return Ok((half.fold(m, point, true), next));
        }
        if let Some((tag, params)) = restricted::parameters(m, kernel) {
            let ctor = m.alloc(Node::Const(tag));
            let input = build_record(m, &params);
            return Ok(build_iid_sample_term(
                m,
                ctor,
                input,
                &shape,
                rng,
                sample_name,
            ));
        }
        if let Some(sample) =
            lower_normalized_superpose_sample(m, kernel, rng, Some((iid_node, &shape)))
        {
            return sample;
        }
        let (base, valid) = normalized_sample_base(m, kernel)?;
        let (value, next) = lower_iid_sample(m, base, iid_node, rng, sample_name)?;
        let value = if matches!(m.node(valid), Node::Lit(Scalar::Bool(true))) {
            value
        } else {
            crate::density::exponential_tilt::guard(m, value, valid)
        };
        return Ok((value, next));
    }
    let (ctor, kernel_input) = split_constructor(m, kernel).ok_or_else(|| {
        refuse(
            kernel,
            m,
            "iid sample: inner kernel must be a built-in constructor; a broadcast/array-of-kernels \
             form is not lowered here",
        )
    })?;
    Ok(build_iid_sample_term(
        m,
        ctor,
        kernel_input,
        &shape,
        rng,
        sample_name,
    ))
}

// Each iid axis repeats the entire point, preserving nested event shapes.
// Keep one Dirac primitive so the sample ABI threads the original RNG key.
fn repeated_point(m: &mut Module, law: NodeId) -> Option<NodeId> {
    let law = resolve_ref(m, law).0;
    let law = crate::kernel::reduce_kernel_application(m, law).unwrap_or(law);
    if let Some(iid) = graph::expect_call(m, law, BuiltinId::Iid) {
        let [base, size] = *iid.args else { return None };
        let point = repeated_point(m, base)?;
        return Some(graph::call(m, BuiltinId::Fill, &[point, size]));
    }
    if builtin_op(m, law) == Some(BuiltinId::Broadcast) {
        return broadcast::point(m, law);
    }
    crate::density::point_mass_atom(m, law)
}

fn sample_point(
    m: &mut Module,
    point: NodeId,
    rng: NodeId,
    sample_name: Option<Symbol>,
) -> Result<(NodeId, NodeId), RefuseError> {
    let law = graph::call(m, BuiltinId::Dirac, &[point]);
    let draw = graph::call(m, BuiltinId::Draw, &[law]);
    lower_draw(m, draw, rng, sample_name)
}

fn reshape_events(m: &mut Module, values: NodeId, dims: &[usize]) -> NodeId {
    if dims.len() == 1 {
        return values;
    }
    let mut vector = |values: &[usize]| {
        let items: Vec<_> = values
            .iter()
            .map(|&n| m.alloc(Node::Lit(Scalar::Int(n as i64))))
            .collect();
        graph::call(m, BuiltinId::Vector, &items)
    };
    let shape = vector(dims);
    let order = vector(&(1..=dims.len()).collect::<Vec<_>>());
    graph::call(m, BuiltinId::Array, &[values, shape, order])
}

/// `iid(K, size)` → `(K, iid_node)`, resolving alias chains first
/// (mirroring `split_constructor`'s convention). The product axes are read from
/// `iid_node`'s inferred domain by `density::iid_static_shape`, since a
/// shape-dependent size (`lengthof(obs)`,
/// arithmetic, …) is already const-folded onto the type (see that function's
/// doc); callers pass `iid_node` straight to it.
fn split_iid(m: &Module, measure: NodeId) -> Option<(NodeId, NodeId)> {
    let (resolved, _) = resolve_ref(m, measure);
    let c = graph::expect_call(m, resolved, BuiltinId::Iid)?;
    (c.args.len() == 2).then_some((c.args[0], resolved))
}

/// A primitive constructor call `Normal(mu=…, sigma=…)` → (ctor Const node,
/// record of kwargs). Resolves alias chains, then delegates
/// the constructor-symbol/kwargs read to `density::split_kernel_constructor`
/// (shared with `build_density_term`'s identical need on the density side).
fn split_constructor(m: &mut Module, measure: NodeId) -> Option<(NodeId, NodeId)> {
    let (resolved, _) = resolve_ref(m, measure);
    let (ctor_sym, kwargs) = split_kernel_constructor(m, resolved)?;
    let ctor = crate::density::constructor_tag(m, ctor_sym);
    let input = build_record(m, &kwargs);
    Some((ctor, input))
}

/// Emit `builtin_sample(rng, ctor, kernel_input)` → `(get0(sample, 0)` =
/// variate, `get0(sample, 1)` = new rng`)`. `builtin_sample` returns a
/// `(variate, new_rngstate)` tuple (spec §07 measure-eval-prims); `get0` is the
/// zero-based container accessor used to project each slot (spec §07
/// "functions": `get0(container, selectors...)`) — there is no separate `get1`
/// primitive in this codebase, so the second slot is `get0(sample, 1)` too,
/// exactly like `density::lower_iid`/`lower_joint` project a positional `cat`
/// slot via `get0(v, i)`.
fn build_sample_term(
    m: &mut Module,
    ctor: NodeId,
    kernel_input: NodeId,
    rng: NodeId,
    sample_name: Option<Symbol>,
) -> (NodeId, NodeId) {
    let sample = graph::call(m, BuiltinId::BuiltinSample, &[rng, ctor, kernel_input]);
    sample_slots(m, sample, sample_name)
}

/// Emit `builtin_sample(rng, ctor, kernel_input, n, m, ...)` → `(get0(sample, 0)`
/// = the IID array, `get0(sample, 1)` = new rng`)` — the spec §07
/// size-dims form of `builtin_sample`: one call over the fixed kernel
/// `ctor(kernel_input)` produces the IID array and one advanced rngstate.
fn build_iid_sample_term(
    m: &mut Module,
    ctor: NodeId,
    kernel_input: NodeId,
    shape: &[usize],
    rng: NodeId,
    sample_name: Option<Symbol>,
) -> (NodeId, NodeId) {
    let mut args = vec![rng, ctor, kernel_input];
    args.extend(
        shape
            .iter()
            .map(|&n| m.alloc(Node::Lit(Scalar::Int(n as i64)))),
    );
    let sample = graph::call(m, BuiltinId::BuiltinSample, &args);
    sample_slots(m, sample, sample_name)
}

/// Bind a shared latent's primitive tuple before projecting either slot or
/// transforming its value, so every consumer reads the same draw by name.
fn sample_slots(m: &mut Module, sample: NodeId, name: Option<Symbol>) -> (NodeId, NodeId) {
    let sample = if let Some(name) = name {
        m.add_binding(Binding {
            name,
            rhs: sample,
            doc: None,
            public: false,
            synthetic: true,
        });
        m.alloc(Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }))
    } else {
        sample
    };
    let zero = m.alloc(Node::Lit(Scalar::Int(0)));
    let one = m.alloc(Node::Lit(Scalar::Int(1)));
    let value = graph::call(m, BuiltinId::Get0, &[sample, zero]);
    let new_rng = graph::call(m, BuiltinId::Get0, &[sample, one]);
    (value, new_rng)
}

/// `record(f = <draw-ref>, …)`: sample the record's draws, threading the rng, and
/// reassemble the record of sampled values. If any latent is shared (a
/// `draw`-binding used by two fields or by another draw's kernel input — see
/// [`requires_shared_binding_rewrite`]) this delegates to
/// [`lower_shared_record_sample`], which samples each latent ONCE. Otherwise the
/// independent-draws fold suffices: each field's sample consumes the *previous*
/// field's advanced rng (`cur = next`), not the original `rng` re-read from
/// scratch (verified for >=2 independent draws — Task 2's golden).
///
/// Guards mirror `density::match_independent_record`'s defensive checks
/// (refuse-don't-mislower discipline): a field-keyed measure record has no
/// positional args and only `%field` named entries. The positional-args guard
/// IS reachable via valid surface syntax (`record(a)` inside a `rand`/`lawof`,
/// same as on the density side — see
/// `tests/sample_golden.rs::positional_measure_record_sample_refuses`); the
/// non-`%field` named-arg guard is not (the parser hardcodes `NamedKind::Field`
/// for every named arg inside a `record(...)` call), but is kept so the
/// function stays defensive as later tasks extend it.
fn lower_record_of_draws_sample(
    m: &mut Module,
    record_node: NodeId,
    rng: NodeId,
) -> Result<(NodeId, NodeId), RefuseError> {
    let fields: Vec<(Symbol, NodeId)> = {
        let c = graph::expect_call(m, record_node, BuiltinId::Record)
            .ok_or_else(|| refuse(record_node, m, "expected record"))?;
        if !c.args.is_empty() {
            return Err(refuse(
                record_node,
                m,
                "record with positional args is not a field-keyed product",
            ));
        }
        let mut fields = Vec::with_capacity(c.named.len());
        for n in c.named.iter() {
            if n.kind != NamedKind::Field {
                return Err(refuse(
                    record_node,
                    m,
                    "non-field named arg in measure record",
                ));
            }
            fields.push((n.name, n.value));
        }
        fields
    };
    // A `draw`-binding referenced by more than one consumer (two fields here, or
    // another draw's kernel input) is a SHARED latent: the per-field inline fold
    // below would sample it once per consumer, re-drawing it and breaking
    // shared-ancestor identity (measure-algebra audit, 2026-06, H7/M4). Detect that and route
    // to the binding-rewrite path, which samples each latent once.
    let field_bids: Vec<Option<BindingId>> = fields
        .iter()
        .map(|&(_, v)| field_draw_binding(m, v))
        .collect();
    // A DERIVED field (`d = y1 - y2`) is not a variate at all — §13 "Output
    // reduction": "Other deterministic expressions pass through unchanged". It
    // still forces the binding-rewrite path whenever it reads latents, even if no
    // field is itself shared: the inline fold below would leave those latents as
    // un-lowered `draw` bindings for the derived expression to reference.
    let derived_latents = derived_field_latents(m, &fields, &field_bids);
    if requires_shared_binding_rewrite(m, &field_bids) || !derived_latents.is_empty() {
        return lower_shared_record_sample(m, &fields, &field_bids, &derived_latents, rng);
    }

    // Independent-draws fold (verified for >=2 independent draws): each field's
    // sample consumes the *previous* field's advanced rng (`cur = next`), not the
    // original `rng` re-read from scratch.
    let mut cur = rng;
    let mut out_fields = Vec::with_capacity(fields.len());
    for (name, val) in fields {
        // A derived field that reads NO latent (a constant, or an expression over
        // deterministic bindings only) needs nothing sampled — pass it through.
        // One that does read latents took the shared path above.
        if is_derived_value_field(m, val) {
            out_fields.push((name, val));
            continue;
        }
        // `val` is a `(%ref self <draw-binding>)` or an inline draw;
        // `lower_measure_sample` resolves either uniformly.
        let (v, next) = lower_measure_sample(m, val, cur)?;
        out_fields.push((name, v));
        cur = next;
    }
    Ok((build_record(m, &out_fields), cur))
}

/// §06 `joint(M1, M2, ...)`, an independent product: draw each component in turn,
/// threading the rng, through the record-of-draws fold. The keyword form's variate is
/// that record. The positional form's variate is the `cat` of the component variates
/// (a vector of scalars, a concatenated vector, or a merged record).
fn lower_joint_sample(
    m: &mut Module,
    joint_node: NodeId,
    rng: NodeId,
) -> Result<(NodeId, NodeId), RefuseError> {
    let call = graph::expect_call(m, joint_node, BuiltinId::Joint)
        .ok_or_else(|| refuse(joint_node, m, "expected joint"))?
        .clone();
    if !call.args.is_empty() && !call.named.is_empty() {
        return Err(refuse(
            joint_node,
            m,
            "joint takes either positional or keyword components, not both",
        ));
    }
    if call.args.is_empty() && call.named.is_empty() {
        return Err(refuse(joint_node, m, "joint needs at least one component"));
    }
    let positional = !call.args.is_empty();
    let components: Vec<(Symbol, NodeId)> = if positional {
        call.args
            .iter()
            .enumerate()
            .map(|(i, &measure)| (m.intern(&format!("__joint_{i}")), measure))
            .collect()
    } else {
        call.named.iter().map(|arg| (arg.name, arg.value)).collect()
    };
    let draws: Vec<(Symbol, NodeId)> = components
        .iter()
        .map(|&(name, measure)| (name, graph::call(m, BuiltinId::Draw, &[measure])))
        .collect();
    let record = build_record(m, &draws);
    let (value, next) = lower_record_of_draws_sample(m, record, rng)?;
    if !positional {
        return Ok((value, next));
    }
    let values: Vec<NodeId> = graph::expect_call(m, value, BuiltinId::Record)
        .ok_or_else(|| refuse(joint_node, m, "joint components did not sample to a record"))?
        .named
        .iter()
        .map(|arg| arg.value)
        .collect();
    Ok((graph::call(m, BuiltinId::Cat, &values), next))
}

/// Is this record field a DETERMINISTIC value expression — §13 "Output reduction":
/// "Other deterministic expressions pass through unchanged" — rather than a
/// variate or a measure?
///
/// §04's variate/measure distinction is what separates the three field kinds: a
/// `draw` (inline or via a binding) declares a variate and a `record` is a nested
/// measure product — both are [`lower_measure_sample`]'s business — while anything
/// whose inferred type is a confirmed VALUE type is an ordinary expression that
/// passes through, reading its sampled latents by name.
///
/// Fail-closed on the type: an unresolved/`%deferred` type is NOT confirmed, so a
/// field inference cannot type keeps its current refusal instead of being passed
/// through as if deterministic. In particular an un-drawn measure in a field
/// (`record(a = Normal(…))`) is `Type::Measure` and so still refuses — admitting
/// the constructor leaf in measure position must not fabricate a draw here.
fn is_derived_value_field(m: &mut Module, value: NodeId) -> bool {
    let (resolved, _) = resolve_ref(m, value);
    if matches!(
        builtin_op(m, resolved),
        Some(BuiltinId::Draw | BuiltinId::Record)
    ) {
        return false;
    }
    if m.type_of(resolved).is_none() {
        // Boundary substitution can rebuild a value without its annotations.
        let (mut types, diagnostics) = flatppl_infer::infer_expression(m, resolved, &[]);
        if !diagnostics
            .iter()
            .any(|d| d.severity == flatppl_infer::Severity::Error)
            && let Some(ty) = types.remove(&resolved)
        {
            m.set_type(resolved, ty);
        }
    }
    m.type_of(resolved).is_some_and(is_confirmed_value_type)
}

/// Is `ty` a confirmed VALUE type (§03 "Value types")? Excludes the measure-layer
/// types (`Measure`/`Kernel`/`Likelihood`), functions and modules, and every
/// unresolved form (`%deferred`/`%failed`/`%any`/type variable) — see
/// [`is_derived_value_field`] for why the unresolved cases must fail closed.
fn is_confirmed_value_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Scalar(_)
            | Type::Array { .. }
            | Type::TVector { .. }
            | Type::Record(_)
            | Type::Tuple(_)
            | Type::Table { .. }
    )
}

/// The draw-bindings read by the record's DERIVED value fields, in
/// first-encounter order.
///
/// These are latents the record's own field list may never name (`record(d = d)`
/// with `d = y1 - y2` names neither `y1` nor `y2`), but which must still be
/// sampled — once each, in dependency order — for the derived expression to read
/// them by name. They join the field seeds in [`lower_shared_record_sample`];
/// [`topo_draw_cone`]'s visited set dedupes the overlap.
fn derived_field_latents(
    m: &mut Module,
    fields: &[(Symbol, NodeId)],
    field_bids: &[Option<BindingId>],
) -> Vec<BindingId> {
    let mut found: Vec<BindingId> = Vec::new();
    for (&(_, val), &bid) in fields.iter().zip(field_bids) {
        if bid.is_some() || !is_derived_value_field(m, val) {
            continue;
        }
        let (resolved, _) = resolve_ref(m, val);
        for latent in transitive_draw_bindings(m, resolved) {
            if !found.contains(&latent) {
                found.push(latent);
            }
        }
    }
    found
}

/// The draw-bindings reachable from `root` THROUGH deterministic bindings, in
/// first-encounter order.
///
/// A derived field sits one indirection away from its latents (the field value is
/// `(%ref self d)`, and `d`'s RHS is what names `y1`/`y2`) and may chain
/// (`e = d * 2.0`). A draw's kernel input can read latents the same way
/// (`v = [a, b]; y ~ Normal(0.0, sqrt(v[1]))`), so this walk follows a non-draw
/// binding's RHS for both. A draw binding terminates the walk: its own kernel-input
/// latents are pulled in by [`topo_draw_cone`].
fn transitive_draw_bindings(m: &Module, root: NodeId) -> Vec<BindingId> {
    let mut found: Vec<BindingId> = Vec::new();
    let mut seen: Vec<BindingId> = Vec::new();
    let mut queue = vec![root];
    let mut qi = 0;
    while qi < queue.len() {
        let id = queue[qi];
        qi += 1;
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(id)
            && let Some(bid) = m.binding_by_name(*name)
            && !seen.contains(&bid)
        {
            seen.push(bid);
            if draw_argument(m, m.binding(bid).rhs).is_some() {
                found.push(bid);
            } else {
                queue.push(m.binding(bid).rhs);
            }
        }
        // A reification's internal draws belong to its own law. Follow
        // the application arguments, leaving the callable body closed.
        if matches!(
            builtin_op(m, id),
            Some(BuiltinId::Kernelof | BuiltinId::Lawof)
        ) {
            continue;
        }
        m.for_each_child(id, |c| queue.push(c));
    }
    found
}

/// If `value` is `(%ref self name)` reaching, through any alias chain, a binding
/// whose RHS is `draw(…)`, return that binding — the latent this field consumes.
/// Inline-draw and non-draw-ref fields return `None` (they cannot be a *shared*
/// ancestor: an inline draw has a single syntactic site).
fn field_draw_binding(m: &Module, value: NodeId) -> Option<BindingId> {
    let (rhs, bid) = resolve_ref(m, value);
    bid.filter(|_| draw_argument(m, rhs).is_some())
}

/// Does this record need the shared-latent binding-rewrite path (rather than the
/// independent-draws inline fold)? Yes iff either:
///
/// * a `draw`-binding is referenced by two or more fields (`record(a = mu, b =
///   mu)`), or
/// * a field's draw is *hierarchical* — its kernel input references another
///   `draw`-binding (`y1 = draw(Normal(mu = mu, …))`), which then MUST stay a
///   named binding rather than be inlined.
///
/// Either way the naive fold would re-draw the shared latent (or leave the
/// referenced latent an un-lowered `draw`). Independent leaf draws hit neither.
fn requires_shared_binding_rewrite(m: &Module, field_bids: &[Option<BindingId>]) -> bool {
    let seeds: Vec<BindingId> = field_bids.iter().flatten().copied().collect();
    // A latent referenced by two or more fields.
    for (i, &a) in seeds.iter().enumerate() {
        if seeds[i + 1..].contains(&a) {
            return true;
        }
    }
    // A hierarchical draw whose kernel input references another draw-binding.
    seeds.iter().any(|&bid| {
        draw_argument(m, m.binding(bid).rhs)
            .map(|measure| !transitive_draw_bindings(m, measure).is_empty())
            .unwrap_or(false)
    })
}

/// Sample a record whose fields reference (possibly shared) `draw`-bindings,
/// preserving shared-ancestor identity. Each latent in the generative cone is
/// rewritten to a SINGLE `builtin_sample` bound to a fresh synthetic name; its
/// value (including any tilt transformation) replaces the latent's
/// `draw`-binding RHS and its advanced rng threads to the next latent. Consumers keep
/// referencing the latent as `(%ref self mu)`, so the shared latent is sampled
/// once and read by name everywhere.
///
/// Binding the full `(value, rng)` sample TUPLE to a name (and projecting both
/// slots by-name-ref) is essential: the FlatPIR writer has no common-subexpression
/// sharing, so an inline sample node shared by NodeId would be textually
/// re-expanded at each `get0` site (re-drawing the latent, and inflating the
/// `builtin_sample` count). This mirrors the parser's `lower_decomposition`, which
/// binds a stochastic source to a shared synthetic name so its slot projections
/// read the *same* draw.
fn lower_shared_record_sample(
    m: &mut Module,
    fields: &[(Symbol, NodeId)],
    field_bids: &[Option<BindingId>],
    derived_latents: &[BindingId],
    rng: NodeId,
) -> Result<(NodeId, NodeId), RefuseError> {
    // Latents in dependency (topological) order: a latent is sampled after every
    // draw-binding its kernel input references (spec §07: thread one RNG state
    // sequentially in dependency order). The seeds are the fields' own latents plus
    // those only a DERIVED field reads (`derived_field_latents`), which the field
    // list may never name; `topo_draw_cone` dedupes the overlap.
    let mut seeds: Vec<BindingId> = field_bids.iter().flatten().copied().collect();
    seeds.extend(derived_latents.iter().copied());
    let cone = topo_draw_cone(m, &seeds);

    let mut cur = rng;
    for &bid in &cone {
        // Use the ordinary draw dispatcher, naming its primitive tuple before
        // any value transformation. Later latents resolve their parent's binding
        // to this sampled value; tilt and iid keep their usual batched draw.
        let sample_name = fresh_latent_name(m, bid, "sample");
        let (value, next) = lower_draw(m, m.binding(bid).rhs, cur, Some(sample_name))?;

        // Rewrite the latent's draw-BINDING to the sampled value; consumers keep
        // their `(%ref self <latent>)` and resolve to it by name. Recorded as
        // query-pinned for the same reason a density query's pin is
        // (`density::measure_reaches_draw`): the binding is no longer a `draw` and a
        // LATER density query must not read the realization as a model constant and
        // score the conditional at it.
        m.pin_binding_to_query_point(bid, value);

        // Thread the advanced rng from the SAME sample binding into the next latent.
        cur = next;
    }

    // Assemble the record. A field that references a (now-rewritten) latent keeps
    // its `(%ref self <latent>)` — the shared sample, read by name. So does a
    // DERIVED field: §13 "Other deterministic expressions pass through unchanged",
    // and its expression now reads the sampled latents by name, which is exactly
    // what makes it a deterministic function of the SAME draws rather than a
    // re-draw. Any other field (an inline draw, or a ref to a non-draw binding) is
    // sampled inline, threading the rng after the cone.
    let mut out_fields = Vec::with_capacity(fields.len());
    for (&(name, val), &bid_opt) in fields.iter().zip(field_bids) {
        if bid_opt.is_some() || is_derived_value_field(m, val) {
            out_fields.push((name, val));
        } else {
            let (v, next) = lower_measure_sample(m, val, cur)?;
            out_fields.push((name, v));
            cur = next;
        }
    }
    Ok((build_record(m, &out_fields), cur))
}

/// A fresh private name for a copied draw, its sample tuple, or a query's law,
/// following the parser's `__`-prefixed convention and deduped against bindings.
fn fresh_latent_name(m: &mut Module, latent: BindingId, kind: &str) -> Symbol {
    let latent_name = m.binding(latent).name;
    let base = m.resolve(latent_name).to_string();
    let mut candidate = format!("__{kind}_{base}");
    let mut n = 1;
    loop {
        let sym = m.intern(&candidate);
        if m.binding_by_name(sym).is_none() {
            return sym;
        }
        candidate = format!("__{kind}_{base}_{n}");
        n += 1;
    }
}

/// The generative cone of draw-bindings reachable from `seeds` (the fields'
/// latents), in dependency (topological) order — each latent appears AFTER every
/// draw-binding its kernel input references, so RNG threading and the
/// sample-once rewrite proceed dependencies-first. Bindings form a DAG (FlatPPL
/// is single-assignment and control-flow-free); a repeated node is emitted once.
fn topo_draw_cone(m: &Module, seeds: &[BindingId]) -> Vec<BindingId> {
    let mut order: Vec<BindingId> = Vec::new();
    let mut visited: Vec<BindingId> = Vec::new();
    for &s in seeds {
        visit_draw_cone(m, s, &mut order, &mut visited);
    }
    order
}

/// Post-order DFS helper for [`topo_draw_cone`]: mark `bid` visited on entry
/// (so a shared latent reached by several dependents is emitted once), recurse
/// into its kernel-input draw dependencies, then push `bid`.
fn visit_draw_cone(
    m: &Module,
    bid: BindingId,
    order: &mut Vec<BindingId>,
    visited: &mut Vec<BindingId>,
) {
    if visited.contains(&bid) {
        return;
    }
    visited.push(bid);
    if let Some(measure) = draw_argument(m, m.binding(bid).rhs) {
        for dep in transitive_draw_bindings(m, measure) {
            visit_draw_cone(m, dep, order, visited);
        }
        order.push(bid);
    }
}
