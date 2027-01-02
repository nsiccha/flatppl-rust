//! Density disintegration — the independent-record, combinator, and primitive cases
//! (spec §06, "Density of composed measures").
//!
//! Entry points: [`lower_logdensityof`], which lowers a `logdensityof(lawof(M), v)`
//! node to a deterministic expression, and [`lower_densityof`], which lowers the
//! plain-density form `densityof(lawof(M), v)` to `exp(<the same log-density
//! node>)` — FlatPPL has no separate `builtin_densityof` primitive (§07 lists six
//! `builtin_*` primitives, only one of them a density: `builtin_logdensityof`), so
//! `densityof` is defined as `exp(logdensityof(...))` (§06) and reuses the shared
//! [`lower_density_core`] dispatch rather than reimplementing it.
//!
//! ## Supported measure shapes
//!
//! **Independent record of draws** (Task 3):
//! ```text
//! logdensityof(lawof(record(a = draw(Mₐ), b = draw(M_b))), record(a = vₐ, b = v_b))
//!   ⤳  add(builtin_logdensityof(kₐ, inputₐ, vₐ), builtin_logdensityof(k_b, input_b, v_b))
//! ```
//!
//! **Measure combinators** (Task 4) — each wraps an inner measure; recursion bottoms out at a
//! primitive constructor:
//! - `weighted(w, M)` → `add(log(w(v)), density(M, v))` — the weight `w` may be a
//!   constant/scalar (used as-is) OR a **function of the variate**
//!   (§06 "Density of composed measures"), in
//!   which case it is **applied at the variate**: `log w(v)`. When `w`'s body
//!   contains measure ops (e.g. an inner `logdensityof`), the driver's subtree
//!   scan finds and lowers them on a later iteration and the plain-function call
//!   is beta-reduced by the backend.
//! - `logweighted(ℓ, M)` → `add(ℓ(v), density(M, v))` — likewise, `ℓ` may be a
//!   constant/scalar or a function of the variate, applied as `ℓ(v)` (already in
//!   log space, so no outer `log`).
//! - `superpose(M₁, …, Mₖ)` → `logsumexp([density(M₁, v), …, density(Mₖ, v)])`
//!   (§07 `logsumexp` takes a single real vector, not variadic scalars)
//! - `normalize(M)` → `density(M, v)` when `M` is already a probability measure
//!   (closed-form `logZ = 0`); when `M = truncate(base, interval(lo, hi))` with
//!   `base` a **normalized univariate continuous** constructor, → `sub(density(M, v),
//!   log(sub(touniform(base, hi), touniform(base, lo))))` — the closed-form
//!   `Z = CDF(hi) - CDF(lo)` via the `builtin_touniform` CDF transport
//!   (`builtin_touniform` is the CDF `F` only for univariate continuous kernels,
//!   §07 "Measure kernel evaluation primitives"; valid only for a univariate-continuous-normalized
//!   base — the transport is defined only for continuous built-in kernels and use
//!   of an undefined transport is a static error, §07 "Measure kernel evaluation primitives");
//!   when `M = logweighted(x → logdensityof(g2, x), g1)` is a pointwise product of
//!   two Gaussians (`g1`, `g2` both `Normal`), → `sub(add(density(g1, v),
//!   density(g2, v)), logZ)` with the Gaussian-overlap `logZ = density(Normal(mu =
//!   μ2, sigma = sqrt(σ1² + σ2²)), μ1)` (§08 Normal);
//!   when `M = superpose(weighted(w₁, A₁), …, weighted(wₖ, Aₖ))` is a convex
//!   superposition of normalized mixands (each `Aᵢ` a probability measure, each
//!   `wᵢ` a variate-independent scalar), → `sub(density(M, v), log(Σ wᵢ))` with
//!   the additive-mass normalizer `Z = Σ wᵢ · totalmass(Aᵢ) = Σ wᵢ` (§06
//!   "Additive superposition", "Density reweighting"); the weights-sum-to-one
//!   mixture idiom the spec names as canonical is the `Z = 1` (`log Σ wᵢ = 0`)
//!   special case;
//!   **refuses** for any other `M` — a `truncate` whose `base` is unnormalized
//!   (e.g. `Lebesgue`, where the CDF-Z identity does not hold), or normalized but
//!   discrete (`Binomial`/`Poisson`/`Categorical`) or multivariate (`MvNormal`),
//!   for which `touniform` is undefined, and any `logweighted` that is not a
//!   Gaussian product (no closed-form mass rule; `totalmass` is OUT of FlatPDL).
//! - `truncate(M, S)` → `ifelse(in(v, S), density(M, v), neg(inf))` (the `_ in R`
//!   membership builtin, which infers to a boolean — `elementof` is a set-valued
//!   parameter declaration, not a membership predicate).
//! - `pushfwd(bijection(f, f_inv, logvol), M)` → `sub(density(M, f_inv(v)),
//!   logvol(f_inv(v)))` over a CONTINUOUS base — a SYNTHESISED change of variables
//!   spells its volume in the query point instead, `logvol(v)`
//!   ([`crate::invert::Bijection`]); over a discrete base the volume
//!   term is dropped (`density(M, f_inv(v))` alone) — a counting-measure density
//!   has no volume element, §06 "Density convention". Same split for `locscale`.
//!   A base whose variate proves neither reference measure is **refused**
//!   ([`reference_measure`]). Where `f`'s IMAGE is known, the whole change of
//!   variables is wrapped in the same `ifelse` gate `truncate` emits — outside the
//!   image the preimage is empty and the density −∞ ([`gate_density`]) — and reads a
//!   point sanitised against that gate ([`gate_point`]).
//! - `iid(M, size)` sums the density of each whole `M`-variate across the
//!   product axes. [`iid_static_shape`] reads const-evaluated dimensions from
//!   the inferred domain, so computed sizes work too. A shared density body
//!   broadcasts over all product cells; dynamic or unresolved sizes refuse.
//! - `joint(M₁,…,Mₖ)` (**positional**) → `Σᵢ density(Mᵢ, get0(v, i))` —
//!   **scalar-variate components only**; a component is accepted ONLY when its
//!   measure-domain kind is CONFIRMED `Scalar` — a component whose domain is
//!   confirmed non-scalar (e.g. `iid(Normal, 2)`) OR whose domain kind is
//!   unknown/`%deferred` (inference did not resolve it) is **refused up
//!   front**, fail-closed, by inspecting each component's measure-domain kind,
//!   NOT via the downstream recursive call (whose `get0(v, i)` value is
//!   `%deferred`/`%unknown`, so its domain guard is skipped).
//! - `joint(name₁ = M₁, …, nameₖ = Mₖ)` (**keyword/record**) → `Σᵢ
//!   density(Mᵢ, v.nameᵢ)` — the variate is a RECORD keyed by the SAME field
//!   names as the joint's components (§04 example, §06 "Density of composed
//!   measures"); the value must have a known record shape,
//!   and every field the joint names must be present in it (refuses
//!   otherwise — refuse-don't-mislower). Unlike positional `joint`, there is
//!   **no scalar-component restriction**: a record field may itself be any
//!   shape (vector, nested record, …) — the recursive
//!   `lower_measure_density`/`build_density_term` call already domain-checks
//!   each component against its own pinned field value, so no upfront kind
//!   guard is needed here the way it is for the flat `cat` slicing of the
//!   positional form. A `joint` call mixing BOTH positional and keyword
//!   components is neither form — **refused** rather than guessing which one
//!   was meant.
//!
//! **Likelihood query** (measure-algebra audit, 2026-06, finding H2): `logdensityof(likelihoodof(K, obs), θ)` is
//! handled at the `logdensityof` *entry* (not via `lower_measure_density`). Its
//! arg2 is the parameter point θ (a record), NOT the variate; the variate is the
//! `obs` baked into the likelihood. `K` is scored at `obs`, then each θ field is
//! inlined into THIS query's density subtree only — a per-query substitution of
//! `(%ref self <name>)` for the θ value, reaching THROUGH θ-dependent derived
//! bindings (a kernel param `a = f_a(theta2)` is inlined as `f_a(<θ.theta2>)`, so
//! a `builtin_logdensityof` term never dangles on an unbound `elementof` param) —
//! never a mutation of the shared module binding, so two likelihood queries over
//! the same params keep distinct θ points — §06 "Likelihood construction":
//! `densityof(likelihoodof(K, obs), θ) = pdf(κ(θ), obs)`.
//!
//! **Joint likelihood** (§06 "Combining likelihoods"):
//! `logdensityof(joint_likelihood(L1, …, Lk), θ)` = `Σᵢ logdensityof(Lᵢ, θ)` —
//! likelihoods combine by multiplying densities (summing log-densities), every
//! component scored at the SAME θ. Each `Lᵢ` is itself a likelihood, lowered by
//! recursing through the per-likelihood dispatch at the shared θ. Positional
//! components only (§06 form); a keyword `joint_likelihood` refuses.
//!
//! **Refused:** `kchain` marginals, keyword `joint_likelihood`,
//! `disintegrate`,
//! `pushfwd` with a non-bijection argument, `iid` with a genuinely
//! dynamic size (not statically resolvable from its const-evaluated domain
//! shape) or a multi-axis / vector size, positional `joint` with a component whose measure-domain kind
//! is not CONFIRMED scalar (refused up front — a confirmed-non-scalar OR an
//! unknown/`%deferred` domain both refuse, fail-closed), a keyword `joint` whose
//! value is not a record or is missing a named component's field, and any
//! `joint` mixing positional and keyword components,
//! `normalize(truncate(base, …))`
//! whose `base` is not a univariate-continuous-normalized measure (an unnormalized
//! base, or a normalized-but-discrete/multivariate base — each with its own refuse
//! message), and any unrecognised shape.
//! (`likelihoodof` and `bayesupdate` reaching `lower_measure_density` still
//! refuse there as a safety net — both are normally intercepted and lowered at
//! the `logdensityof` entry above: `bayesupdate(L, prior)` to
//! `logdensityof(L, θ) + logdensityof(prior, θ)`, §06 "Likelihoods and posteriors".
//! `restrict` likewise still refuses as a safety net here — it is normally
//! intercepted BEFORE the density query, at the driver's `restrict` scan, and
//! desugared into `bayesupdate(likelihoodof(kernel, x), marginal)` over the
//! disintegration on `x`'s field names, §06 "Measure restriction".)

use flatppl_core::CatalogueId;
use flatppl_core::graph;
pub(crate) use flatppl_core::graph::{
    build_record, confirmed_non_scalar, draw_argument, fold_add, resolve_ref, resolve_ref_one,
};
use flatppl_core::member::members;
use flatppl_core::ty::{VariateKind, variate_kind};
use flatppl_core::{BuiltinId, ConstRef, DistId, MemberId};
pub(crate) use flatppl_infer::constructors::split_kernel_constructor;

use crate::crossmodule::GraftState;
use crate::refuse::RefuseError;
use flatppl_core::{
    BindingId, Call, CallHead, Dim, Inputs, Mass, Module, NamedArg, NamedKind, Node, NodeId, Ref,
    RefNs, Scalar, ScalarType, Symbol, Type, ValueSet,
};
use flatppl_infer::ModuleBundle;
use flatppl_model_analysis::record_marginals::{RecordField, plan_record_marginals};
use flatppl_model_analysis::{
    StochasticAncestor, measure_stochastic_ancestors, sole_named_ancestor,
};
use std::ops::ControlFlow;

#[path = "density_broadcast.rs"]
pub(crate) mod broadcast;
pub(crate) use broadcast::{
    lower_query as lower_broadcast_query, query_head as broadcast_query_head,
};

#[path = "density_integral.rs"]
pub(crate) mod integral;

#[path = "density_tilt.rs"]
pub(crate) mod tilt;

#[path = "density_exponential_tilt.rs"]
pub(crate) mod exponential_tilt;

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Lower `logdensityof(lawof(M), v)` at `query` into a deterministic expression,
/// returning the new root node id. Refuses anything that cannot be structurally matched.
///
/// Side effect: each `draw` binding consumed by the density query is pinned to its
/// scored value (its binding's RHS is redirected to the pinned variate), so no
/// stochastic `draw` survives.
pub(crate) fn lower_logdensityof(
    m: &mut Module,
    query: NodeId,
    bundle: &ModuleBundle,
    imports: &mut GraftState,
) -> Result<NodeId, RefuseError> {
    let (arg1, arg2) = parse_density_query_args(m, query, BuiltinId::Logdensityof)?;
    lower_density_core(m, arg1, arg2, bundle, imports)
}

/// Lower `densityof(M, x)` at `query` into a deterministic expression: the
/// PLAIN density, `exp(logdensityof(M, x))` (spec §06: `densityof` is the
/// density, `logdensityof` its log — FlatPPL has no separate `builtin_densityof`
/// primitive, §07's six `builtin_*` primitives include only the log form). Reuses
/// [`lower_density_core`] — the same dispatch [`lower_logdensityof`] uses — so
/// `densityof` refuses in EXACTLY the cases `logdensityof` would (the core's
/// `Err` propagates unchanged), and shares the same `draw`-pinning side effect.
pub(crate) fn lower_densityof(
    m: &mut Module,
    query: NodeId,
    bundle: &ModuleBundle,
    imports: &mut GraftState,
) -> Result<NodeId, RefuseError> {
    let (arg1, arg2) = parse_density_query_args(m, query, BuiltinId::Densityof)?;
    let log_density = lower_density_core(m, arg1, arg2, bundle, imports)?;
    Ok(graph::call(m, BuiltinId::Exp, &[log_density]))
}

/// Parse `op(arg1, arg2)`'s two positional args at `query` (`op` is
/// `"logdensityof"` or `"densityof"`), refusing when `query` is not a
/// well-formed 2-arg call to `op`.
fn parse_density_query_args(
    m: &Module,
    query: NodeId,
    op: BuiltinId,
) -> Result<(NodeId, NodeId), RefuseError> {
    let q = graph::expect_call(m, query, op)
        .ok_or_else(|| refuse(query, m, &format!("expected {op}")))?;
    if q.args.len() != 2 {
        return Err(refuse(query, m, &format!("{op} expects 2 args")));
    }
    Ok((q.args[0], q.args[1]))
}

/// Shared core behind [`lower_logdensityof`] / [`lower_densityof`]: dispatches
/// on the measure/likelihood-layer shape of `arg1` and returns the LOG-density
/// node scored at `arg2`. [`lower_logdensityof`] returns this unchanged;
/// [`lower_densityof`] wraps it in `exp` (§06:
/// `densityof(M,x) = exp(logdensityof(M,x))`).
fn lower_density_core(
    m: &mut Module,
    arg1: NodeId,
    arg2: NodeId,
    bundle: &ModuleBundle,
    imports: &mut GraftState,
) -> Result<NodeId, RefuseError> {
    // A cross-module *direct query target* (a submodule likelihood handle
    // `m.L` or a bare measure handle `m.d`) is already grafted to a local host
    // node by the time this runs: the driver's `apply_rule` calls
    // [`graft_query_target`] on the SAME target first and only reaches this
    // function once that returned `Ok(None)` (same-module target — nothing to
    // graft), so `arg1` here is always already local. No graft happens in
    // this function.
    // Likelihood query: arg2 is the PARAMETER point θ; the variate is the
    // observed data baked into the likelihood (§06 "densityof(likelihoodof(K,obs),θ)").
    // Both `likelihoodof` and `joint_likelihood` are likelihood-layer ops (each
    // typing to `Type::Likelihood`); dispatch on the op name too, since a
    // `(%ref self L)` to a likelihood binding may not carry the `Likelihood` type
    // on the ref node itself.
    // A CHAIN of hops, not one: `likelihood = c_likelihood` is a legal alias
    // (§04 — a module is an unordered set of bindings, and a bare-name binding
    // names the very expression that name names), and the converter emits it for
    // any workspace whose likelihood has a single term. One hop lands on the ref
    // node `c_likelihood`, which is not a likelihood op, so the dispatch below
    // fell through to `lower_likelihood_query` and refused a legal model.
    let (resolved, _) = resolve_ref_chain(m, arg1);
    if is_likelihood(m, arg1)
        || matches!(
            builtin_op(m, resolved),
            Some(BuiltinId::Likelihoodof | BuiltinId::JointLikelihood)
        )
    {
        return lower_likelihood_density(m, resolved, arg2, bundle, imports);
    }
    // Unnormalized-posterior query: `bayesupdate(L, prior)` scores its
    // log-likelihood term via [`lower_likelihood_density`], which needs the
    // `bundle` (a cross-module L in a posterior). Intercept it HERE, where the
    // bundle is in scope, rather than in the bundle-less [`lower_measure_density`]
    // dispatcher (which keeps a refuse arm for it as a safety net). arg2 is the
    // parameter point θ, shared by both the likelihood and the prior (§06
    // "Likelihoods and posteriors").
    if matches!(builtin_op(m, resolved), Some(BuiltinId::Bayesupdate)) {
        return lower_bayesupdate(m, resolved, arg2, bundle, imports);
    }
    // Measure query: arg2 is the variate. Strip a `lawof` wrapper on the
    // (possibly grafted) measure node and hand it to the recursive dispatcher.
    // This is the one call in the crate at [`VariateOrigin::Point`] — arg2 is the
    // queried value's OWN variate here, which is what licenses `lower_value_law`
    // to pin it back onto the binding.
    let (measure_expr, stripped_lawof) = measure_of_arg(m, arg1)?;
    if stripped_lawof
        && let Some(marginal) = marginalize_or_refuse_stochastic_law(m, measure_expr, arg2)?
    {
        return Ok(marginal);
    }
    lower_measure_density_at_point(m, measure_expr, arg2)
}

/// True iff `id` infers to a `Likelihood` type.
fn is_likelihood(m: &Module, id: NodeId) -> bool {
    matches!(m.type_of(id), Some(Type::Likelihood { .. }))
}

/// Lower `logdensityof(L, θ)` for a likelihood-layer `L`, dispatching on its op:
/// * `likelihoodof(K, obs)` → density of `K` at `obs`, θ inlined
///   ([`lower_likelihood_query`]);
/// * `joint_likelihood(L1, …, Lk)` → `Σᵢ logdensityof(Lᵢ, θ)`
///   ([`lower_joint_likelihood`]).
///
/// `resolved` is the likelihood node after following the `(%ref self …)` CHAIN,
/// so an aliased likelihood (`top = lik`) dispatches like the name it aliases. A
/// likelihood-typed node that is neither op (e.g. reached only via its type)
/// falls through to [`lower_likelihood_query`], which refuses unless it is a
/// well-formed `likelihoodof` (refuse-don't-mislower).
fn lower_likelihood_density(
    m: &mut Module,
    resolved: NodeId,
    theta: NodeId,
    bundle: &ModuleBundle,
    imports: &mut GraftState,
) -> Result<NodeId, RefuseError> {
    match builtin_op(m, resolved) {
        Some(BuiltinId::JointLikelihood) => {
            lower_joint_likelihood(m, resolved, theta, bundle, imports)
        }
        _ => lower_likelihood_query(m, resolved, theta, bundle, imports),
    }
}

/// `logdensityof(joint_likelihood(L1, …, Lk), θ)` = `Σᵢ logdensityof(Lᵢ, θ)`
/// (§06 "Combining likelihoods": likelihoods combine by multiplying densities,
/// i.e. **summing log-densities** — `log L(θ) = Σᵢ log Lᵢ(θ)`), every component
/// scored at the SAME parameter point θ. Each component `Lᵢ` is itself a
/// likelihood — typically `likelihoodof(Kᵢ, obsᵢ)`, possibly bound by name, or a
/// nested `joint_likelihood` — so we recurse through [`lower_likelihood_density`]
/// at the shared θ (reusing the per-likelihood lowering, which inlines θ into
/// each component's own density subtree). A component that cannot be lowered
/// refuses (don't mislower).
///
/// **Positional only.** §06 spells `joint_likelihood(L1, L2, …)` as a positional
/// list; a keyword form has no §06 meaning, so a `joint_likelihood` carrying
/// named args is refused (consistent with how [`lower_joint`] treats a keyword
/// `joint`), rather than silently dropped.
fn lower_joint_likelihood(
    m: &mut Module,
    node: NodeId,
    theta: NodeId,
    bundle: &ModuleBundle,
    imports: &mut GraftState,
) -> Result<NodeId, RefuseError> {
    let components: Vec<NodeId> = {
        let c = graph::expect_call(m, node, BuiltinId::JointLikelihood)
            .ok_or_else(|| refuse(node, m, "expected joint_likelihood"))?;
        if !c.named.is_empty() {
            return Err(refuse(
                node,
                m,
                "keyword joint_likelihood (named components) is not a §06 form",
            ));
        }
        if c.args.is_empty() {
            return Err(refuse(
                node,
                m,
                "joint_likelihood needs at least one component",
            ));
        }
        c.args.to_vec()
    };
    let mut terms = Vec::with_capacity(components.len());
    for comp in components {
        // Each component is a likelihood scored at the SHARED θ. Follow the ref
        // CHAIN and reuse the per-likelihood dispatch (also handles a nested
        // joint_likelihood). A component may itself be an alias.
        let (comp_resolved, _) = resolve_ref_chain(m, comp);
        terms.push(lower_likelihood_density(
            m,
            comp_resolved,
            theta,
            bundle,
            imports,
        )?);
    }
    Ok(fold_add(m, &terms))
}

/// `logdensityof(bayesupdate(L, prior), θ)` = `logdensityof(L, θ) +
/// logdensityof(prior, θ)` — the UNNORMALIZED posterior `dν(θ) = L(θ)·dπ(θ)`
/// (§06 "Likelihoods and posteriors": `bayesupdate(L, prior)` lowers to
/// `logweighted(fn(logdensityof(L, _)), prior)` — the prior reweighted by the
/// log-likelihood). This is the HMC inference target: the log-posterior up to the
/// (constant, dropped) evidence.
///
/// arg0 `L` is a likelihood-typed handle (`likelihoodof(K, obs)` /
/// `joint_likelihood`); arg1 `prior` is a measure (typically a keyword `joint`
/// over the same θ fields). Both are scored at the SAME parameter point θ (= `v`,
/// a record over the parameter fields):
/// * the **prior** via [`lower_measure_density`] — θ is its variate; and
/// * the **log-likelihood** via [`lower_likelihood_density`] — θ is its parameter
///   point, and each θ field is inlined into the likelihood's own density subtree.
///
/// The two log-densities are summed, mirroring [`lower_logweighted`]
/// (`add(weight_scored, inner_density)`) whose "weight" here is the log-likelihood
/// term. The emitted density is therefore two `builtin_logdensityof` terms (one
/// from L's kernel scored at `obs`, one from the prior scored at θ) under an
/// `add`.
///
/// **Refuse-don't-mislower:** a non-lowerable `prior` (e.g. one marginalizing an
/// internal continuous latent — a non-enumerable `kchain`) or a non-lowerable `L`
/// (an intractable kernel) propagates its `Err`, so the whole posterior refuses
/// rather than emit a partial density.
fn lower_bayesupdate(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    bundle: &ModuleBundle,
    imports: &mut GraftState,
) -> Result<NodeId, RefuseError> {
    let (l_arg, prior_arg) = {
        let c = graph::expect_call(m, node, BuiltinId::Bayesupdate)
            .ok_or_else(|| refuse(node, m, "expected bayesupdate"))?;
        if c.args.len() != 2 {
            return Err(refuse(
                node,
                m,
                "bayesupdate expects 2 args (likelihood, prior)",
            ));
        }
        (c.args[0], c.args[1])
    };
    // Prior density: θ (= v) is the prior's variate. A non-lowerable prior
    // propagates its Err (refuse-don't-mislower).
    let prior_d = lower_measure_density(m, prior_arg, v)?;
    // Log-likelihood: θ (= v) is the likelihood's parameter point. Resolve one
    // `(%ref self L)` hop to the likelihood op (likelihoodof / joint_likelihood)
    // and reuse the shared per-likelihood lowering (which threads the bundle so a
    // cross-module kernel in the posterior also lowers).
    let l_d = lower_likelihood_density(m, resolve_ref_chain(m, l_arg).0, v, bundle, imports)?;
    // Unnormalized log-posterior = log-likelihood + log-prior.
    Ok(graph::call(m, BuiltinId::Add, &[l_d, prior_d]))
}

/// `logdensityof(likelihoodof(K, obs), θ)` = density of `K` at the observed `obs`,
/// with `K`'s free parameters bound from the θ record (§06 "Likelihood
/// construction"; measure-algebra audit, 2026-06, finding H2).
///
/// Each θ field value is inlined into THIS query's emitted density subtree only
/// (a self-contained per-query substitution keyed on `(%ref self <name>)` — see
/// [`substitute_refs_by_name`]). We deliberately do NOT mutate the shared module
/// bindings for `<name>`: a second likelihood query over the same parameters must
/// score at ITS OWN θ point, not the last θ written globally. Leaving the
/// `mu = elementof(...)` param decls in place is valid FlatPDL (`is_flatpdl`
/// allows `elementof` parameter declarations); they become unused free params.
/// If `k` (a likelihood kernel argument) is a cross-module ref
/// `(%ref <alias> member)` — directly, or via a `(%ref self …)` alias chain — resolve
/// it against `bundle` and graft the referenced submodule kernel subtree into the
/// host, returning the grafted host node. A same-module `k` is returned
/// unchanged. The graft honors the `load_module` `%assign` load-time
/// substitutions (a substituted submodule parameter is replaced by the host
/// expression it was bound to).
///
/// Refuses unresolved or cyclic imports. Fresh names keep each imported
/// dependency distinct from unrelated host bindings.
///
/// The graft (see [`crate::crossmodule`]) also pulls the kernel's own parameter
/// bindings into the host, so the caller's `theta_field_map` and the density
/// lowering both run on a self-contained node with no further bundle access.
fn resolve_cross_module_kernel(
    m: &mut Module,
    bundle: &ModuleBundle,
    k: NodeId,
    imports: &mut GraftState,
) -> Result<NodeId, RefuseError> {
    // Same graft path as the direct-query-target case; a same-module `k`
    // (`Ok(None)`) is returned unchanged.
    if let Some(grafted) = graft_cross_module_target(m, k, bundle, imports)? {
        // This path grafts within a likelihood query, without the driver's
        // defer-and-reinfer cycle. Type its imported kernel before lowering
        // reads shapes and the dead-measure sweep classifies its owned slot.
        let _ = flatppl_infer::infer(m);
        Ok(grafted)
    } else {
        Ok(k)
    }
}

/// If `target` is — or resolves via a `(%ref self …)` alias chain to — a cross-module
/// `(%ref <alias> member)` into a loaded submodule, resolve it against `bundle`
/// and GRAFT the referenced submodule subtree into the host, returning
/// `Some(grafted_host_node)`. Returns `Ok(None)` when `target` is a same-module
/// (local) reference — the caller keeps its original node and dispatches
/// unchanged.
///
/// Refuses unresolved or cyclic imports through
/// [`crate::crossmodule::graft_subtree`].
///
/// This is the ONE graft entry point shared by both cross-module cases:
/// * a likelihood KERNEL argument (`likelihoodof(m.kernel, obs)`) via
///   [`resolve_cross_module_kernel`], and
/// * a direct `logdensityof` query TARGET (`logdensityof(m.L, θ)` /
///   `logdensityof(m.d, v)`) via [`graft_query_target`], called by the driver
///   BEFORE [`lower_logdensityof`] ever runs on that query — so by the time
///   `lower_logdensityof` sees a query, its target is already local and does
///   no grafting of its own.
///
/// It does NOT reimplement grafting — it calls `crossmodule::resolve_module_ref`
/// then `graft_subtree` — so the `load_module` `%assign` load-time substitution
/// and the namespace-collision safety (§04 "Multi-file models") are preserved
/// unchanged.
fn graft_cross_module_target(
    m: &mut Module,
    target: NodeId,
    bundle: &ModuleBundle,
    imports: &mut GraftState,
) -> Result<Option<NodeId>, RefuseError> {
    let module_ref = if is_module_ref(m, target) {
        target
    } else {
        let (candidate, _) = resolve_ref(m, target);
        if is_module_ref(m, candidate) {
            candidate
        } else {
            return Ok(None); // same-module target — no graft
        }
    };
    match crate::crossmodule::resolve_module_ref(bundle, m, module_ref) {
        Some(resolved) => crate::crossmodule::graft_subtree(m, &resolved, bundle, imports)
            .map(Some)
            .map_err(|reason| refuse(module_ref, m, &reason)),
        None => Err(refuse(
            module_ref,
            m,
            "cross-module ref could not be resolved against the module bundle \
             (missing dependency or member); refuse rather than mislower",
        )),
    }
}

/// Defer-and-reloop support for a cross-module `logdensityof` query TARGET
/// (GAP D). If `query`'s measure target (arg 0) is — or resolves via one `(%ref
/// self …)` hop to — a cross-module `(%ref <alias> member)` into a loaded
/// submodule, graft the referenced subtree into the host and return
/// `Some(new_query)`: a freshly-built `logdensityof` whose target arg is the
/// LOCAL grafted node. A direct cross-module variate is grafted on a subsequent
/// scan, before lowering needs its type or destructures its observation cells.
///
/// The driver rewrites the binding to `new_query` and RETURNS WITHOUT lowering.
/// It then reloops, re-runs inference (typing the grafted subtree — crucially an
/// `iid`'s const-evaluated domain shape, which [`iid_static_size`] reads), and
/// re-scans: it finds this SAME query, now with a local, typed target, for which
/// this function returns `Ok(None)` (nothing to graft) so the driver lowers it
/// fully. Deferring the lowering to after a re-infer is what makes the grafted
/// `iid` size statically resolvable and the grafted (now-typed) dead kernel
/// binding sweepable — both were untyped when the old inline graft-then-lower
/// ran within a single call, before the next re-infer.
///
/// `Ok(None)`: same-module target — nothing grafted; the driver lowers normally.
/// `Err`: the cross-module ref is unresolvable, or the import graph is cyclic.
///
/// Termination: a graft here fires at most once per argument. It rewrites the
/// argument from a `(%ref <alias> …)` (or a self-ref reaching one) to a local
/// grafted node, so on the next scan `graft_cross_module_target` sees a local
/// node and returns `Ok(None)` — the query then lowers (strictly reducing the
/// measure-node count) rather than grafting again.
pub(crate) fn graft_query_target(
    m: &mut Module,
    query: NodeId,
    bundle: &ModuleBundle,
    imports: &mut GraftState,
) -> Result<Option<NodeId>, RefuseError> {
    // `query` may be either a `logdensityof(...)` or a `densityof(...)` — both
    // share this grafting logic; rebuild with the SAME op name the query
    // actually used (not a hard-coded `"logdensityof"`), so a grafted
    // `densityof` query stays a `densityof` for the driver's next scan.
    let op = density_query_op_name(m, query)?;
    let (arg1, arg2) = {
        let q = graph::expect_call(m, query, op)
            .ok_or_else(|| refuse(query, m, &format!("expected {op}")))?;
        if q.args.len() != 2 {
            return Err(refuse(query, m, &format!("{op} expects 2 args")));
        }
        (q.args[0], q.args[1])
    };
    // Case 1: the target IS (or resolves via a `(%ref self …)` alias chain to) a
    // cross-module measure / likelihood HANDLE — graft it directly.
    if let Some(grafted) = graft_cross_module_target(m, arg1, bundle, imports)? {
        return Ok(Some(graph::call(m, op, &[grafted, arg2])));
    }
    // Case 2 (#194): the target is a cross-module kernel APPLICATION — a
    // `%call { head: User(callee), args: [input] }` whose CALLEE is a cross-module
    // ref (`logdensityof(m.k(input), pt)`). Graft the callee into the host and
    // rebuild the call with the grafted LOCAL callee, so the driver's re-infer
    // types the grafted kernel and `reduce_kernel_application` β-reduces the
    // now-local application next iteration.
    if let Some(new_call) = graft_kernel_application_callee(m, arg1, bundle, imports)? {
        return Ok(Some(graph::call(m, op, &[new_call, arg2])));
    }
    // Density destructuring also needs imported observations to be local and
    // inferred. Use the same graft path and defer lowering until the next scan.
    if let Some(grafted) = graft_cross_module_target(m, arg2, bundle, imports)? {
        return Ok(Some(graph::call(m, op, &[arg1, grafted])));
    }
    // Record observations can contain imported arrays below their fields.
    // Graft those values before density broadcasting reads their cell types.
    let (observation, binding) = resolve_ref_chain(m, arg2);
    let grafted = crate::crossmodule::graft_host_value(m, observation, bundle, imports)
        .map_err(|reason| refuse(observation, m, &reason))?;
    if grafted != observation {
        if let Some(binding) = binding {
            // Importing an input's domain must not replace its named runtime
            // leaf with an anonymous elementof expression in the query.
            m.set_binding_rhs(binding, grafted);
            return Ok(Some(graph::call(m, op, &[arg1, arg2])));
        }
        return Ok(Some(graph::call(m, op, &[arg1, grafted])));
    }
    Ok(None) // same-module target — driver lowers normally
}

/// The density-query op at `query`, `logdensityof` or `densityof`, or a refusal
/// when `query` is neither.
fn density_query_op_name(m: &Module, query: NodeId) -> Result<BuiltinId, RefuseError> {
    match builtin_op(m, query) {
        Some(op @ (BuiltinId::Logdensityof | BuiltinId::Densityof)) => Ok(op),
        _ => Err(refuse(query, m, "expected logdensityof or densityof")),
    }
}

/// Graft a cross-module callee of a direct or broadcast application into the
/// host. Follow one self-ref hop on the application and callee. Preserve the
/// original call head, replacing only its callee slot with the local graft.
/// [`graft_cross_module_target`] retains load-time assignments, collision
/// checks and nested-ref handling.
///
/// Direct imported arguments, including self-ref aliases, are grafted with the
/// same import state before rebuilding the call. This keeps their load-time
/// substitutions and instance identity intact during subsequent beta-reduction.
///
/// The rebuilt call is returned to [`graft_query_target`], which wraps it in a
/// fresh `logdensityof` for the driver to substitute for this query's target.
/// The driver then defers (re-infers) and, on the next scan, sees a now-LOCAL
/// application whose callee is no longer a module ref — so this returns `Ok(None)`
/// and `reduce_kernel_application` β-reduces it (the GAP-D defer-and-reloop). The
/// callee going from a module-ref to a local grafted node bounds the graft to AT
/// MOST ONCE per query (termination).
///
/// `Ok(None)`: `arg1` is not a direct/broadcast application, or its callee is a LOCAL
/// (same-module) ref — the existing same-module `reduce_kernel_application`
/// handles that untouched (no regression).
///
/// `Err`: a callee or imported argument cannot be grafted. Unresolved references
/// must not be spliced into the rebuilt call.
pub(crate) fn graft_kernel_application_callee(
    m: &mut Module,
    arg1: NodeId,
    bundle: &ModuleBundle,
    imports: &mut GraftState,
) -> Result<Option<NodeId>, RefuseError> {
    // The target may be inline (`logdensityof(m.k(input), pt)`) or bound by name
    // (`ka = m.k(input); logdensityof(ka, pt)`); resolve the alias chain to the call.
    let (call_node, _) = resolve_ref(m, arg1);
    let (head, callee, mut args, mut named, inputs, arg_start) = {
        let Node::Call(c) = m.node(call_node) else {
            return Ok(None);
        };
        let (callee, arg_start) = match c.head {
            CallHead::User(callee) => (callee, 0),
            CallHead::Builtin(s) if s == BuiltinId::Broadcast && !c.args.is_empty() => {
                (c.args[0], 1)
            }
            _ => return Ok(None),
        };
        (
            c.head,
            callee,
            c.args.clone(),
            c.named.clone(),
            c.inputs.clone(),
            arg_start,
        )
    };
    // Only a CROSS-MODULE callee triggers the graft. A local callee (directly, or
    // via a `(%ref self …)` alias chain) is left for `reduce_kernel_application`.
    let (callee_resolved, _) = resolve_ref(m, callee);
    if !is_module_ref(m, callee) && !is_module_ref(m, callee_resolved) {
        return Ok(None);
    }
    // A §09 STANDARD-module member application (`hep.CrystalBall(m0 = …, …)`) has
    // no submodule subtree in the bundle to graft: the member is a catalogue
    // entry. Decline, so the call reaches `split_kernel_constructor` as a
    // primitive constructor whose tag is the bare member name.
    if flatppl_core::graph::callee_member_ref(m, callee).is_some() {
        return Ok(None);
    }
    // Import argument graphs before beta-reduction can substitute them into the
    // callee's body. The shared graft state preserves separate load instances.
    for arg in args[arg_start..]
        .iter_mut()
        .chain(named.iter_mut().map(|arg| &mut arg.value))
    {
        if is_module_ref(m, *arg) || is_module_ref(m, resolve_ref(m, *arg).0) {
            *arg = graft_cross_module_target(m, *arg, bundle, imports)?
                .ok_or_else(|| refuse(*arg, m, "cross-module argument could not be grafted"))?;
        }
    }
    // Graft the cross-module callee into the host. `graft_cross_module_target`
    // returns `None` only for a same-module ref (excluded by the guard above), so
    // treat that defensively as "nothing to graft".
    let Some(grafted_callee) = graft_cross_module_target(m, callee, bundle, imports)? else {
        return Ok(None);
    };
    // A broadcast stores its callee in the first argument, not in its head.
    // Keep the collection operands and their scopes unchanged.
    let head = match head {
        CallHead::User(_) => CallHead::User(grafted_callee),
        head => {
            args[0] = grafted_callee;
            head
        }
    };
    Ok(Some(m.alloc(Node::Call(Call {
        head,
        args,
        named,
        inputs,
    }))))
}

/// True iff `id` is a `(%ref <alias> …)` cross-module reference.
fn is_module_ref(m: &Module, id: NodeId) -> bool {
    matches!(
        m.node(id),
        Node::Ref(Ref {
            ns: RefNs::Module(_),
            ..
        })
    )
}

fn lower_likelihood_query(
    m: &mut Module,
    likelihoodof_node: NodeId,
    theta: NodeId,
    bundle: &ModuleBundle,
    imports: &mut GraftState,
) -> Result<NodeId, RefuseError> {
    let (k, obs) = {
        let c = graph::expect_call(m, likelihoodof_node, BuiltinId::Likelihoodof)
            .ok_or_else(|| refuse(likelihoodof_node, m, "expected likelihoodof"))?;
        if c.args.len() != 2 {
            return Err(refuse(
                likelihoodof_node,
                m,
                "likelihoodof expects 2 args (kernel, obs)",
            ));
        }
        (c.args[0], c.args[1])
    };
    // Cross-module kernel ref (`(%ref <alias> member)` into a loaded submodule):
    // graft the referenced kernel subtree into the host so the density lowering
    // below runs on a self-contained node (spec §04 — a measure/kernel crosses
    // module boundaries freely). Grafting brings the kernel's own parameter
    // bindings into the host too. A same-module `k` is returned unchanged.
    let k = resolve_cross_module_kernel(m, bundle, k, imports)?;
    if crate::kernel::resolve_reified(m, k).is_some()
        || matches!(m.type_of(k), Some(Type::Kernel { inputs, .. }) if !inputs.is_empty())
    {
        // Spec §06 `likelihoodof`: the parameter point is a record with one field per
        // input of the kernel, bound to the inputs by name for any number of inputs, so a
        // likelihood factor projects the shared point onto its own inputs by name.
        let inputs: Vec<Symbol> = match crate::kernel::resolve_reified(m, k) {
            Some(kernel) => kernel.inputs.iter().map(|(name, _)| *name).collect(),
            None => match m.type_of(k) {
                Some(Type::Kernel { inputs, .. }) => inputs.to_vec(),
                _ => Vec::new(),
            },
        };
        let named = inputs
            .iter()
            .map(|name| {
                crate::kernel::record_field(m, theta, *name).map(|value| NamedArg {
                    kind: NamedKind::Kwarg,
                    name: *name,
                    value,
                })
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| refuse(theta, m, "likelihood point is missing a kernel input"))?;
        let applied = m.alloc(Node::Call(Call {
            head: CallHead::User(k),
            args: Box::new([]),
            named: named.into(),
            inputs: None,
        }));
        return lower_measure_density_at_point(m, applied, obs);
    }
    let theta_map = theta_field_map(m, k, theta)?;
    let density = lower_measure_density_at_point(m, k, obs)?;
    // Refuse-don't-mislower: a θ param captured as a `functionof` / `kernelof`
    // reification *input* (a `(name, %ref self <name>)` boundary entry) is a name that
    // reification RE-DECLARES for itself, and `substitute_refs_by_name` below cannot see
    // the boundary — `map_tree` walks `children()`, which excludes a `Call`'s `Inputs`
    // bucket (core `node.rs`, `for_each_child`). Either way the emitted density is
    // wrong: the θ param stays a dangling `(%ref self <name>)` inside the reification
    // and the density scores at the FREE param, or the inliner reaches the nested
    // body and overwrites the reification's own input. Both pass `is_flatpdl`. This must
    // hold in EVERY build profile (a `debug_assert` is stripped in release), so we HARD
    // REFUSE here rather than assert. See [`subtree_capturing_reification_input`].
    let theta_names: Vec<Symbol> = theta_map.iter().map(|(n, _)| *n).collect();
    if subtree_capturing_reification_input(m, density, &theta_names).is_some() {
        return Err(refuse(
            likelihoodof_node,
            m,
            "θ parameter captured inside a functionof/kernelof reification input cannot be \
             inlined per query; this density is not yet lowerable — refuse rather than mislower",
        ));
    }
    // Inline this query's θ values into ITS OWN density subtree: substitute each
    // `(%ref self <name>)` matching a θ field with that field's value node, and
    // reach THROUGH θ-dependent derived bindings (`a = f_a(theta2)`) by inlining a
    // θ-substituted copy of their RHS. No shared binding is mutated, so sibling
    // queries over the same params keep their own θ points (fixes the cross-query
    // parameter leak: two likelihood queries over shared params would otherwise
    // clobber each other's θ), and the density becomes self-contained w.r.t. θ —
    // no `builtin_logdensityof` term is left reading an unbound `elementof` param.
    Ok(substitute_refs_by_name(m, density, &theta_map))
}

/// Map public θ labels to their actual boundary bindings before validating
/// them. An imported callable's labels survive renaming and alias adoption.
fn theta_field_map(
    m: &mut Module,
    kernel: NodeId,
    theta: NodeId,
) -> Result<Vec<(Symbol, NodeId)>, RefuseError> {
    let resolved = materialize_record_value(m, theta);
    let mut fields: Vec<(Symbol, NodeId)> = {
        let rec = graph::expect_call(m, resolved, BuiltinId::Record)
            .ok_or_else(|| refuse(theta, m, "logdensityof(L, θ): θ must be a record"))?;
        rec.named
            .iter()
            .filter(|n| n.kind == NamedKind::Field)
            .map(|n| (n.name, n.value))
            .collect()
    };
    let kernel = crate::kernel::resolve_reified(m, resolve_ref_chain(m, kernel).0);
    for (name, value) in &mut fields {
        if let Some(kernel) = &kernel
            && let Some((_, target)) = kernel.inputs.iter().find(|(label, _)| label == name)
            && target.ns == RefNs::SelfMod
        {
            *name = target.name;
        }
        if m.binding_by_name(*name).is_none() {
            return Err(refuse(
                *value,
                m,
                "θ names a parameter with no module binding",
            ));
        }
    }
    Ok(fields)
}

/// Inline this query's θ into the density subtree at `root`, reaching THROUGH
/// θ-dependent derived bindings, and return the (possibly new) root node id.
///
/// Two leaf cases are inlined (everything else is left as a shared `(%ref self
/// …)`, so no non-θ binding is duplicated):
/// * a `(%ref self <name>)` where `<name>` is a θ FIELD → replaced by that field's
///   value node (the original per-query substitution); and
/// * a `(%ref self <x>)` where binding `x`'s RHS TRANSITIVELY depends on a θ param
///   (a realistic forward model's kernel params are DERIVED — `a = f_a(theta2)`,
///   `b = f_b(theta1, theta2)`) → replaced by a θ-inlined COPY of `x`'s RHS
///   ([`theta_inlined_binding`]), so e.g. `a` becomes `f_a(<θ.theta2>)`. Without
///   this, the density's `builtin_logdensityof(Normal, record(mu = a, sigma = b),
///   …)` would read `a`/`b`, whose definitions dangle on the unbound
///   `elementof(reals)` param bindings — an unevaluable ("no derivation for lp")
///   density, a silent failure.
///
/// A binding that is NOT θ-dependent (`f_a`, `c`, `observed_data`) stays a shared
/// `(%ref self …)` ref — those bindings survive in the FlatPDL and evaluate on
/// their own, so the density becomes self-contained w.r.t. θ WITHOUT mutating any
/// shared binding (leak-free: two `logdensityof` queries over the same params keep
/// distinct θ points — a global pin on `a`/`b` would clobber one with the other).
///
/// **Scope limit (θ-capturing reification inputs).** [`crate::driver::map_tree`]
/// walks `children()`, which does NOT include a `Call`'s [`flatppl_core::Inputs`] —
/// the `(Symbol, Ref)` boundary entries of a `functionof` / `kernelof`
/// reification. A θ param captured there would NOT be inlined by this walk (and an
/// `Inputs` slot cannot hold a value node anyway). The caller
/// [`lower_likelihood_query`] therefore HARD REFUSES (in every build profile,
/// BEFORE this runs) when [`subtree_has_theta_capturing_input`] reports such a
/// capture — that guard follows `(%ref self …)` edges into bindings, so a θ param
/// captured through a derived binding is caught too. The through-binding inline
/// here does not bypass it: it runs only on a density subtree already cleared of
/// θ-capturing reification inputs.
// NOTE: a θ-dependent derived binding both inlined here and captured as a
// `%specinputs` boundary entry leaves a vestigial specinput on the dangling
// binding (density value still correct, `is_flatpdl` passes, but an eager
// evaluator could choke; no fixture triggers this). `infer` rejects reference
// cycles among θ-dependent bindings upstream, so `building` below is defensive.
fn substitute_refs_by_name(m: &mut Module, root: NodeId, map: &[(Symbol, NodeId)]) -> NodeId {
    // Pre-build the θ-inlined copy of every θ-dependent binding referenced as a
    // `(%ref self …)` leaf anywhere in `root`'s syntactic (children) tree — the
    // exact set of self-refs the `map_tree` pass below will meet. Each build
    // recurses into its own θ-dependent dependencies first, so `memo` is fully
    // populated (deps before dependents) by the time the top-level pass reads it.
    // `memo[name] = Some(sub)` marks a θ-dependent binding (inline `sub`);
    // `None` marks a binding that does not depend on θ (leave the ref).
    let mut memo: std::collections::HashMap<Symbol, Option<NodeId>> =
        std::collections::HashMap::new();
    let mut building: std::collections::HashSet<Symbol> = std::collections::HashSet::new();
    for name in syntactic_self_ref_names(m, root) {
        if !map.iter().any(|(n, _)| *n == name) {
            theta_inlined_binding(m, name, map, &mut memo, &mut building);
        }
    }
    crate::driver::map_tree(m, root, &mut |m, id| {
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(id)
        {
            // A θ field → its value node (the original per-query substitution).
            if let Some((_, value)) = map.iter().find(|(n, _)| n == name) {
                return Some(*value);
            }
            // A θ-dependent derived binding → its θ-inlined RHS copy.
            if let Some(Some(sub)) = memo.get(name) {
                return Some(*sub);
            }
        }
        None
    })
}

/// The distinct `(%ref self <name>)` names appearing in `root`'s SYNTACTIC subtree
/// — the `children()` walk only, NOT descending into referenced bindings nor into
/// reification `Inputs` — i.e. exactly the self-ref leaves
/// [`crate::driver::map_tree`] will encounter when rewriting `root`. `seen` guards
/// shared DAG nodes.
fn syntactic_self_ref_names(m: &Module, root: NodeId) -> Vec<Symbol> {
    let mut out: Vec<Symbol> = Vec::new();
    let mut seen: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(id)
        {
            if !out.contains(name) {
                out.push(*name);
            }
            continue; // a ref is a leaf — it has no children
        }
        for c in m.node(id).children() {
            stack.push(c);
        }
    }
    out
}

/// Build (memoized) the θ-inlined copy of binding `name`'s RHS, returning
/// `Some(sub)` when `name` is θ-DEPENDENT (its RHS transitively references a θ
/// param, so `sub != rhs`) and `None` when it is not (leave the shared ref).
///
/// θ-dependence is detected structurally: after θ-inlining `name`'s RHS (θ fields
/// → θ values, and nested θ-dependent binding refs → their memoized copies), the
/// node is UNCHANGED iff no θ influence was reachable. So a plain `c = 5` / `f_a =
/// par -> c * par` maps to `None` (untouched), while `a = f_a(theta2)` maps to
/// `Some(f_a(<θ.theta2>))`.
///
/// Only `children()`-reachable self-refs are followed (matching
/// [`crate::driver::map_tree`]); a self-ref sitting solely in a reification
/// `Inputs` boundary is left to the [`subtree_has_theta_capturing_input`] refuse
/// (a θ-capturing boundary already refused upstream). `building` bounds the
/// recursion against reference cycles: a binding met while it is still being built
/// (a malformed non-DAG cycle) yields `None` (left as a ref) rather than looping.
fn theta_inlined_binding(
    m: &mut Module,
    name: Symbol,
    map: &[(Symbol, NodeId)],
    memo: &mut std::collections::HashMap<Symbol, Option<NodeId>>,
    building: &mut std::collections::HashSet<Symbol>,
) -> Option<NodeId> {
    if let Some(done) = memo.get(&name) {
        return *done;
    }
    let Some(bid) = m.binding_by_name(name) else {
        return None; // unbound self-ref: nothing to inline
    };
    let rhs = m.binding(bid).rhs;
    if !building.insert(name) {
        // Reference cycle — terminate rather than recurse. A well-formed FlatPPL
        // module's bindings are a DAG, so this only guards a malformed input.
        return None;
    }
    // Populate `memo` for every θ-dependent binding referenced (as a child leaf)
    // by this RHS, so the `map_tree` pass below can inline them wholesale.
    for r in syntactic_self_ref_names(m, rhs) {
        if !map.iter().any(|(n, _)| *n == r) {
            theta_inlined_binding(m, r, map, memo, building);
        }
    }
    let sub = crate::driver::map_tree(m, rhs, &mut |m, id| {
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name: n,
        }) = m.node(id)
        {
            if let Some((_, value)) = map.iter().find(|(nm, _)| nm == n) {
                return Some(*value);
            }
            if let Some(Some(inner)) = memo.get(n) {
                return Some(*inner);
            }
        }
        None
    });
    building.remove(&name);
    // `map_tree` returns the ORIGINAL node id when nothing changed → not
    // θ-dependent; a fresh id → θ-dependent (some θ value / dependent binding was
    // inlined).
    let result = (sub != rhs).then_some(sub);
    memo.insert(name, result);
    result
}

/// The first `names` entry that some `functionof` / `kernelof` reification reachable
/// from `root` declares as one of its OWN boundary inputs' body-target refs — i.e. a
/// name the reification RE-DECLARES for itself, so that [`substitute_refs_by_name`]
/// must not write an outer value into it. `None` when there is no such name.
///
/// **This is a capture hazard, and the two callers both refuse on it rather than
/// substitute.** [`substitute_refs_by_name`] runs on [`crate::driver::map_tree`], which
/// has no shadow guard (unlike [`crate::kernel::substitute_refs`], whose per-name
/// `shadows_name` filter stops at exactly this edge). So the finish descends into the
/// nested reification and rewrites ITS input reference to the outer value, whereupon the
/// nested body becomes a constant and its own applied argument is discarded. §04
/// *Specifying reification boundaries* forbids that outright: "The resulting function
/// `h` now has arguments named `a` and `d`, but these are local to the function and
/// decoupled from the original nodes `a` and `d`." The error is unbounded and it passes
/// `is_flatpdl`, so this must hold in EVERY build profile — a hard refuse, never a
/// `debug_assert`.
///
/// **`Inputs::Auto` counts, not only `Inputs::Spec`.** An `%autoinputs` boundary keeps
/// its entries in the module's side-table ([`Module::auto_inputs_of`]) rather than
/// inline, and the clobbering is identical — reading `Spec` alone let
/// `functionof(w * 10.0)` applied as `g(w = 2.0)` through, where the finish overwrote
/// the auto-input and the reduction then failed to bind it, refusing at a later site
/// with a false internal message ("user call declares 0 parameters, got 1").
///
/// The scan is `%ref self`-aware: an emitted density subtree references its
/// weight/kernel reification by NAME (`(%call (%ref self w) v)`), not inline, so
/// the `functionof` carrying the capturing input lives in `w`'s binding RHS,
/// one indirection away. `children()` alone (which stops at the `(%ref self w)`
/// leaf) would miss it, so whenever we meet a `Ref(SelfMod, name)` whose binding
/// RHS we have not yet visited, we descend into that RHS too. `visited_bindings`
/// bounds the walk against reference cycles.
fn subtree_capturing_reification_input(
    m: &Module,
    root: NodeId,
    names: &[Symbol],
) -> Option<Symbol> {
    let mut stack = vec![root];
    let mut visited_bindings = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        match m.node(id) {
            Node::Call(c) => {
                let entries: Vec<Ref> = match c.inputs.as_ref().filter(|_| c.is_reification()) {
                    Some(Inputs::Spec(es)) => es.iter().map(|(_, r)| *r).collect(),
                    Some(Inputs::Auto) => m
                        .auto_inputs_of(id)
                        .unwrap_or_default()
                        .iter()
                        .map(|(_, r)| *r)
                        .collect(),
                    None => Vec::new(),
                };
                for r in entries {
                    if r.ns == RefNs::SelfMod
                        && let Some(hit) = names.iter().find(|n| **n == r.name)
                    {
                        return Some(*hit);
                    }
                }
                m.for_each_child(id, |c| stack.push(c));
            }
            // Follow a self-ref into its binding RHS: the reification a density
            // subtree captures is bound by name, so it is not among `root`'s
            // `children()`. Guard against cycles via `visited_bindings`.
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => {
                if let Some(bid) = m.binding_by_name(*name)
                    && visited_bindings.insert(bid)
                {
                    stack.push(m.binding(bid).rhs);
                }
            }
            _ => {}
        }
    }
    None
}

/// Finish an applied reification's boundary substitution over the density its body
/// lowered to, and refuse if any boundary reference survives.
///
/// §04 *Specifying reification boundaries* makes the applied value the ONLY content a
/// boundary node has inside the reified graph: "A specified boundary node `a` can be
/// thought of as being substituted with a new node, generated via
/// `elementof(valueset(a))`, in the reified graph." [`crate::kernel::substitute_ref`]
/// delivers that only where the reference is a literal descendant of the reified body.
/// It is not, in two shapes that both LOWERED to a function of the pinned parameter
/// rather than refusing:
///
/// - the boundary is reached through a derived binding (`mu2 = 2.0 * z` with
///   `b1 ~ Normal(mu = mu2, …)`), which the syntactic walk stops at as `(%ref self mu2)`;
/// - the body is a `record` whose fields are `(%ref self b1)` refs, so the walk never
///   reaches the draws' own constructors.
///
/// Finishing AFTER the lowering rather than deepening the substitution before it is
/// what keeps §06 RETAIN intact. A deep pre-substitution has to rewrite the `draw`
/// bindings a shared latent is reached through, and rewriting them per reference clones
/// the latent once per record field — silently turning the correlated record law into
/// the `iid`-style product (`-3.0310242469693` where the joint is `-3.3871832107434`).
/// The emitted density has no `draw` left to clone: the shared latent is already
/// integrated out into one term, and only deterministic parameter positions remain. The
/// through-binding inline is [`substitute_refs_by_name`]'s, which memoizes per binding
/// NAME, so a binding several positions reach is inlined once.
///
/// The residual check is the fail-closed half, and it is not decoration: the inline
/// walks `children()`, which excludes a reification's own [`flatppl_core::Inputs`]
/// boundary entries, and it leaves a reference cycle's binding alone. Either way the
/// emitted density would read the unpinned parameter, so refuse rather than emit it.
///
/// **A target that ANY applied value reads is excluded from the residual check**,
/// because the ambient node is then legitimately part of the emitted density and a
/// residual occurrence cannot be told from the substituted one. That covers two
/// shapes, and reachability from any value rather than from the target's OWN value is
/// what covers the second:
///
/// - self-reference, `K(z = z + 1.0)` — the ambient `z` is the applied value's own
///   content;
/// - CROSS-naming, `K(z = w, w = 0.5)` — the ambient `w` is in the output as input
///   `z`'s value, while `w`'s own value (`0.5`) does not read it. The emitted density
///   is `record(mu = w, …)` with the ambient `w` surviving as a determinized input,
///   which §04 requires: an applied value is evaluated in the AMBIENT scope and is not
///   part of the reified graph. Both substitution passes are simultaneous — one
///   `map_tree` here, one [`crate::kernel::substitute_refs`] pass in the reduction —
///   so no entry can capture a sibling's value and the density is right to emit.
///
/// The exclusion is per-TARGET, so it does not disarm the residual check: a target no
/// applied value reads is still checked, and still refuses, even alongside a cross-named
/// sibling.
///
/// **It does mean the residual check can no longer be the backstop for a nested
/// reification that re-declares a pinned name**, since a cross-read target is excluded
/// from it by design. That hazard is therefore caught FIRST and on its own terms, by
/// [`subtree_capturing_reification_input`], which refuses before the finish runs. Order
/// matters: excluding a cross-read target from the residual check while leaving the
/// nested-boundary hazard to it turned a fail-closed refusal into a silent unbounded
/// wrong number (`h = functionof(w * 10.0, w = w)` inside the body of a `K(z = w,
/// w = 0.5)` application scored at `mu = w + 5.0` where the truth is `mu = w + 20.0`).
///
/// Refusing the hazard is CONTAINMENT, not the end state. Giving the finish the per-name
/// shadow filter [`crate::kernel::substitute_refs`] already has would lower those shapes
/// correctly instead — but it also makes every `Inputs`-route residual occurrence a
/// legitimate non-target, since an `Inputs` entry naming a pinned node IS a
/// re-declaration of it, so the residual check would lose its only reachable trigger and
/// several further shapes would flip refuse → lower. That is a wave with its own oracles
/// and its own repin, not a fix round.
fn substitute_applied_boundary(
    m: &mut Module,
    node: NodeId,
    density: NodeId,
    bound: &[(Ref, NodeId)],
) -> Result<NodeId, RefuseError> {
    // Only a SelfMod target can be reached through a module binding, so only those
    // need the through-binding inline. A `%local` placeholder target lives inside the
    // reified body alone (§04 *Placeholders and holes* requires it to appear there),
    // which the syntactic pre-substitution already covers.
    let map: Vec<(Symbol, NodeId)> = bound
        .iter()
        .filter(|(r, _)| r.ns == RefNs::SelfMod)
        .map(|(r, v)| (r.name, *v))
        .collect();
    // Refuse-don't-mislower, BEFORE the finish runs: a nested reification inside the
    // density that re-declares one of these names as its OWN boundary input would have
    // that input overwritten with the outer value, because `substitute_refs_by_name`
    // has no shadow guard. §04 makes such an input local to its reification and
    // decoupled from the outer node, so the finish must not reach it — see
    // [`subtree_capturing_reification_input`] for the mechanism and the unbounded error
    // it produces. The residual check below cannot substitute for this: its whole job is
    // to spot a target still READABLE in the output, and a cross-read target is excluded
    // from it by design.
    let names: Vec<Symbol> = map.iter().map(|(n, _)| *n).collect();
    if let Some(shadowed) = subtree_capturing_reification_input(m, density, &names) {
        let name = m.resolve(shadowed).to_string();
        return Err(refuse(
            node,
            m,
            &format!(
                "applying this reification pins its boundary input `{name}`, and the scored \
                 density contains a nested functionof/kernelof that declares `{name}` as one of \
                 its OWN boundary inputs. §04 makes that input local to the nested reification \
                 and decoupled from the outer node, but the substitution that finishes this \
                 application cannot see a nested boundary, so it would overwrite the nested \
                 input with `{name}`'s applied value and discard the nested application's own \
                 argument. Rename the nested reification's input, or spell it as a lambda \
                 (whose placeholder cannot collide)"
            ),
        ));
    }
    let out = if map.is_empty() {
        density
    } else {
        substitute_refs_by_name(m, density, &map)
    };
    // A target ANY applied value reads is legitimately in the output, so it is not
    // evidence of a missed occurrence. Reachability from any value, not just from that
    // target's own value: `k(z = w, w = 0.5)` puts the ambient `w` in the output as
    // input `z`'s value, and `w`'s own value (`0.5`) does not read it.
    let checked = unread_boundary_refs(m, bound);
    if let Some(leaked) = subtree_reaches_boundary_ref(m, out, &checked) {
        let name = m.resolve(leaked.name).to_string();
        return Err(refuse(
            node,
            m,
            &format!(
                "applying this reification pins its boundary input `{name}`, and the emitted \
                 density still reads `{name}` through an occurrence the substitution could not \
                 reach — a reification's own boundary entry, or a binding reference cycle. No \
                 applied value of this application reads `{name}`, so the occurrence is not the \
                 ambient node legitimately standing in for a sibling input; it would score at \
                 the unpinned parameter, so refuse"
            ),
        ));
    }
    Ok(out)
}

/// `joint(K1, K2, …)(a)` — the APPLIED fan-out kernel. `None` when `node` is not an
/// application of a `joint`.
///
/// Apply each kernel in its own scope, then form the independent product.
fn lower_applied_kernel_joint(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    origin: VariateOrigin,
) -> Option<Result<NodeId, RefuseError>> {
    let Node::Call(c) = m.node(node) else {
        return None;
    };
    let CallHead::User(callee) = c.head else {
        return None;
    };
    let supplied_args: Vec<NodeId> = c.args.to_vec();
    let supplied_kwargs: Vec<(Symbol, NodeId)> = c
        .named
        .iter()
        .filter(|na| na.kind == NamedKind::Kwarg)
        .map(|na| (na.name, na.value))
        .collect();
    let (joint_node, _) = resolve_ref(m, callee);
    let joint = graph::expect_call(m, joint_node, BuiltinId::Joint)?;
    let positional: Vec<NodeId> = joint.args.to_vec();
    let named: Vec<NamedArg> = joint.named.to_vec();
    Some(lower_applied_kernel_joint_inner(
        m,
        node,
        joint_node,
        &positional,
        &named,
        &supplied_args,
        &supplied_kwargs,
        v,
        origin,
    ))
}

/// Weighted addition contracts the ordinary broadcast axes with logsumexp.
/// Scalar constructor families retain the axis-native batched density path;
/// nested cells and multiple axes use the shared mapped density body.
fn lower_ksuperpose(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
) -> Option<Result<NodeId, RefuseError>> {
    let call = graph::expect_call(m, node, BuiltinId::Ksuperpose)?.clone();
    let (&component, tail) = call.args.split_first()?;
    let (&weights, positional) = tail.split_first()?;
    let named: Vec<_> = call
        .named
        .iter()
        .filter(|a| a.kind == NamedKind::Kwarg)
        .map(|a| (a.name, a.value))
        .collect();
    Some(lower_ksuperpose_inner(
        m, node, component, weights, positional, &named, v,
    ))
}

#[allow(clippy::too_many_arguments)]
fn lower_ksuperpose_inner(
    m: &mut Module,
    node: NodeId,
    component: NodeId,
    weights: NodeId,
    positional: &[NodeId],
    named: &[(Symbol, NodeId)],
    value: NodeId,
) -> Result<NodeId, RefuseError> {
    if crate::kernel::resolve_reified(m, component).is_some() {
        return broadcast::mixture_density(
            m,
            CallHead::User(component),
            positional,
            named,
            weights,
            value,
        );
    }
    let (resolved, _) = resolve_ref(m, component);
    let ctor = match *m.node(resolved) {
        Node::Const(sym)
        | Node::Ref(Ref {
            ns: RefNs::Module(_),
            name: sym,
        }) => sym,
        _ => {
            return Err(refuse(
                node,
                m,
                "ksuperpose component is not a known measure constructor or reified kernel",
            ));
        }
    };
    let params = flatppl_infer::constructor_param_names(m.resolve(ctor)).ok_or_else(|| {
        refuse(
            node,
            m,
            "ksuperpose component is not a known measure constructor",
        )
    })?;
    let simple = std::iter::once(&weights)
        .chain(positional.iter())
        .chain(named.iter().map(|(_, v)| v))
        .all(|&arg| match m.type_of(arg) {
            Some(Type::Array { shape, elem }) => {
                shape.len() == 1
                    && !matches!(elem.as_ref(), Type::Array { .. } | Type::Table { .. })
            }
            Some(Type::Table { .. }) => false,
            _ => true,
        })
        // The dotted form passes the point as a broadcast operand, so it holds a
        // scalar point fixed but would iterate over a vector or matrix one (§04).
        && !matches!(
            m.type_of(value),
            Some(Type::Array { .. } | Type::TVector { .. } | Type::Table { .. })
        );
    if !simple {
        return broadcast::mixture_density(
            m,
            CallHead::of_symbol(m, ctor),
            positional,
            named,
            weights,
            value,
        );
    }
    if positional.len() > params.len() {
        return Err(refuse(
            node,
            m,
            "ksuperpose has more positional inputs than the component constructor",
        ));
    }
    let mut fields: Vec<_> = positional
        .iter()
        .enumerate()
        .map(|(i, &arg)| (m.intern(&params[i]), arg))
        .collect();
    fields.extend_from_slice(named);
    let per_cell = family_per_cell(m, ctor, &fields, value);
    let log = m.intern("log");
    let log_head = m.alloc(Node::Const(log));
    let log_weights = graph::call(m, BuiltinId::Broadcast, &[log_head, weights]);
    let add = m.intern("add");
    let add_head = m.alloc(Node::Const(add));
    let terms = graph::call(m, BuiltinId::Broadcast, &[add_head, log_weights, per_cell]);
    if std::iter::once(&weights)
        .chain(positional.iter())
        .chain(named.iter().map(|(_, v)| v))
        .filter_map(|&v| m.type_of(v))
        .all(|t| outer_rank(t) == 0)
    {
        Ok(terms)
    } else {
        Ok(graph::call(m, BuiltinId::Logsumexp, &[terms]))
    }
}

/// The number of axes belonging to a collection, excluding its element's axes.
pub(crate) fn outer_rank(t: &Type) -> usize {
    match t {
        Type::Array { shape, .. } => shape.len(),
        Type::TVector { .. } | Type::Table { .. } => 1,
        _ => 0,
    }
}

/// The fallible body of [`lower_applied_kernel_joint`], split out so the caller's
/// `Option` and this function's `Result` do not have to nest inside one expression.
#[allow(clippy::too_many_arguments)]
fn lower_applied_kernel_joint_inner(
    m: &mut Module,
    node: NodeId,
    joint_node: NodeId,
    positional: &[NodeId],
    named: &[NamedArg],
    supplied_args: &[NodeId],
    supplied_kwargs: &[(Symbol, NodeId)],
    v: NodeId,
    origin: VariateOrigin,
) -> Result<NodeId, RefuseError> {
    if !positional.is_empty() && !named.is_empty() {
        return Err(refuse(
            joint_node,
            m,
            "joint mixes positional and keyword components; a joint is either the \
             positional cat-variate form or the keyword record-variate form, not both",
        ));
    }
    let components: Vec<NodeId> = if named.is_empty() {
        positional.to_vec()
    } else {
        named.iter().map(|na| na.value).collect()
    };
    if components.is_empty() {
        return Err(refuse(joint_node, m, "joint has no components"));
    }

    // The union signature, first-occurrence ordered over the components, matching
    // `infer`'s `kernel_joint_type`. A positional application binds against this order;
    // §06's own union-by-name sentence is what makes the order the components' rather
    // than any one component's.
    let mut union: Vec<Symbol> = Vec::new();
    let mut resolved: Vec<Option<crate::kernel::Kernel>> = Vec::with_capacity(components.len());
    for &component in &components {
        let k = crate::kernel::resolve_reified(m, component);
        if let Some(k) = &k {
            for (name, _) in &k.inputs {
                if !union.contains(name) {
                    union.push(*name);
                }
            }
        }
        resolved.push(k);
    }
    let supplied = bind_fan_out_inputs(m, node, &union, supplied_args, supplied_kwargs)?;
    let mut rewritten = Vec::with_capacity(components.len());
    for (&component, kernel) in components.iter().zip(&resolved) {
        let Some(kernel) = kernel else {
            rewritten.push(component);
            continue;
        };
        if kernel.inputs.is_empty() {
            rewritten.push(component);
            continue;
        }
        let named = kernel
            .inputs
            .iter()
            .map(|(name, _)| NamedArg {
                kind: NamedKind::Kwarg,
                name: *name,
                value: supplied
                    .iter()
                    .find(|(n, _)| n == name)
                    .expect("union input")
                    .1,
            })
            .collect::<Vec<_>>();
        let applied = m.alloc(Node::Call(Call {
            head: CallHead::User(component),
            args: Box::new([]),
            named: named.into(),
            inputs: None,
        }));
        // Preserve the variate type until inference sees the new call. The
        // product lowering needs it to split a positional point correctly.
        let (body, _) = resolve_ref(m, kernel.body);
        if let Some(ty) = m.type_of(kernel.body).or_else(|| m.type_of(body)).cloned() {
            let domain = match ty {
                Type::Measure { domain, .. } => domain,
                other => Box::new(other),
            };
            let mass = match m.type_of(component) {
                Some(Type::Kernel { mass, .. }) => *mass,
                _ => Mass::Unknown,
            };
            m.set_type(applied, Type::Measure { domain, mass });
        }
        rewritten.push(applied);
    }
    let rebuilt = rebuild_joint(m, joint_node, named, &rewritten);
    lower_measure_density_at(m, rebuilt, v, origin)
}

/// Joint kernels expose the union of input names as a keyword-only interface.
fn bind_fan_out_inputs(
    m: &mut Module,
    node: NodeId,
    union: &[Symbol],
    args: &[NodeId],
    kwargs: &[(Symbol, NodeId)],
) -> Result<Vec<(Symbol, NodeId)>, RefuseError> {
    let named: Vec<_> = kwargs
        .iter()
        .map(|(name, value)| NamedArg {
            kind: NamedKind::Kwarg,
            name: *name,
            value: *value,
        })
        .collect();
    let values = crate::kernel::bind_call_args(m, union, args, &named, true)
        .ok_or_else(|| refuse(node, m, "joint kernel inputs must be supplied once by name"))?;
    Ok(union.iter().copied().zip(values).collect())
}

/// Re-spell a `joint` with `replacements` in place of its components, keeping the
/// original's form: keyword field names for the record-variate spelling, argument order
/// for the positional `cat` one.
fn rebuild_joint(
    m: &mut Module,
    joint_node: NodeId,
    named: &[NamedArg],
    replacements: &[NodeId],
) -> NodeId {
    let head = match m.node(joint_node) {
        Node::Call(c) => c.head,
        _ => CallHead::Builtin(flatppl_core::BuiltinId::Joint),
    };
    if named.is_empty() {
        return m.alloc(Node::Call(Call {
            head,
            args: replacements.to_vec().into(),
            named: Vec::<NamedArg>::new().into(),
            inputs: None,
        }));
    }
    let new_named: Vec<NamedArg> = named
        .iter()
        .zip(replacements.iter())
        .map(|(na, &value)| NamedArg {
            kind: na.kind,
            name: na.name,
            value,
        })
        .collect();
    m.alloc(Node::Call(Call {
        head,
        args: Vec::<NodeId>::new().into(),
        named: new_named.into(),
        inputs: None,
    }))
}

/// Refuse a query point that names one of the reification's boundary nodes.
///
/// [`substitute_applied_boundary`] rewrites the whole emitted density, and the query
/// point sits inside it. §04's substitution is scoped to the REIFIED graph, so a point
/// written as the ambient `z` must keep reading the ambient `z` — substituting the
/// applied value there scores at the wrong point. Refuse instead of scoping the rewrite
/// per node: the shape is expressible and pathological, and no fixture holds one.
fn refuse_boundary_named_query_point(
    m: &Module,
    v: NodeId,
    bound: &[(Ref, NodeId)],
) -> Result<(), RefuseError> {
    let targets: Vec<Ref> = bound.iter().map(|(r, _)| *r).collect();
    match subtree_reaches_boundary_ref(m, v, &targets) {
        Some(hit) => {
            let name = m.resolve(hit.name).to_string();
            Err(refuse(
                v,
                m,
                &format!(
                    "the query point reads `{name}`, which is also a boundary input of the \
                     reification being applied: §04 substitutes the applied value inside the \
                     REIFIED graph only, so the point and the boundary cannot share a name here"
                ),
            ))
        }
        None => Ok(()),
    }
}

/// The first `targets` entry the subtree at `root` still reaches, or `None`.
///
/// Reaches, not merely contains: a `(%ref self x)` is followed into binding `x`'s RHS,
/// because an emitted density references its parameters by name rather than inline. A
/// reification's [`flatppl_core::Inputs`] boundary entries are inspected too — they are
/// not `children()`, which is exactly why [`substitute_refs_by_name`] cannot rewrite
/// them and why this check must see them. Local entries instead declare a nested
/// callable's own placeholders: those shadow matching local targets, just as in
/// [`crate::kernel::substitute_refs`]. Visiting by node and active scope preserves
/// that distinction when the same helper is reached in several contexts.
fn subtree_reaches_boundary_ref(m: &Module, root: NodeId, targets: &[Ref]) -> Option<Ref> {
    visit_boundary_refs(m, [root], targets, ControlFlow::Break).break_value()
}

fn unread_boundary_refs(m: &Module, bound: &[(Ref, NodeId)]) -> Vec<Ref> {
    let values = || bound.iter().map(|(_, v)| *v);
    let mut unread: Vec<_> = bound.iter().map(|(r, _)| *r).collect();
    // A nested callable can shadow local placeholders independently. Search each
    // local on its own to avoid recording every combination of active locals.
    let nonlocal: Vec<_> = unread
        .iter()
        .copied()
        .filter(|r| r.ns != RefNs::Local)
        .collect();
    let _ = visit_boundary_refs(m, values(), &nonlocal, |r| {
        unread.retain(|candidate| *candidate != r);
        if unread.is_empty() {
            ControlFlow::Break(r)
        } else {
            ControlFlow::Continue(())
        }
    });
    unread.retain(|r| {
        r.ns != RefNs::Local
            || visit_boundary_refs(m, values(), std::slice::from_ref(r), ControlFlow::Break)
                .is_continue()
    });
    unread
}

fn visit_boundary_refs(
    m: &Module,
    roots: impl IntoIterator<Item = NodeId>,
    targets: &[Ref],
    mut visit: impl FnMut(Ref) -> ControlFlow<Ref>,
) -> ControlFlow<Ref> {
    if targets.is_empty() {
        return ControlFlow::Continue(());
    }
    let mut scopes = vec![targets.to_vec()];
    let mut stack: Vec<_> = roots.into_iter().map(|root| (root, 0)).collect();
    let mut visited = std::collections::HashSet::new();
    let promoted = crate::canon::promoted_input_names(m);
    while let Some((id, scope)) = stack.pop() {
        if !visited.insert((id, scope)) {
            continue;
        }
        // Only the selected object component contributes to the query point.
        // For (kernel, observation)[2], the kernel's boundary is not a dependency.
        if let Some(value) = crate::canon::project_tuple(m, id, &promoted)
            .or_else(|| crate::canon::project(m, id, &promoted))
        {
            stack.push((value, scope));
            continue;
        }
        match m.node(id) {
            Node::Ref(r) => {
                if scopes[scope].contains(r) {
                    visit(*r)?;
                }
                if r.ns == RefNs::SelfMod
                    && let Some(bid) = m.binding_by_name(r.name)
                {
                    // A prior query pin must not hide a boundary dependency
                    // that reified-law substitution will recover.
                    stack.push((m.declared_binding_rhs(bid), scope));
                }
            }
            Node::Call(
                call @ Call {
                    inputs: Some(inputs),
                    ..
                },
            ) if call.is_reification() => {
                let entries: Vec<Ref> = match inputs {
                    Inputs::Spec(es) => es.iter().map(|(_, r)| *r).collect(),
                    Inputs::Auto => m
                        .auto_inputs_of(id)
                        .unwrap_or_default()
                        .iter()
                        .map(|(_, r)| *r)
                        .collect(),
                };
                for e in &entries {
                    if e.ns != RefNs::Local && scopes[scope].contains(e) {
                        visit(*e)?;
                    }
                }
                let active: Vec<_> = scopes[scope]
                    .iter()
                    .copied()
                    .filter(|target| target.ns != RefNs::Local || !entries.contains(target))
                    .collect();
                if active.is_empty() {
                    continue;
                }
                let child_scope = if let Some(existing) = scopes.iter().position(|s| *s == active) {
                    existing
                } else {
                    scopes.push(active);
                    scopes.len() - 1
                };
                m.for_each_child(id, |c| stack.push((c, child_scope)));
            }
            _ => m.for_each_child(id, |c| stack.push((c, scope))),
        }
    }
    ControlFlow::Continue(())
}

// ---------------------------------------------------------------------------
// Core recursive dispatcher
// ---------------------------------------------------------------------------

/// Does the query's explicit point determine the variate `v` of the measure being
/// lowered?
///
/// §13 "Determinization" fixes the convention this encodes: "`draw` nodes take
/// their values from the explicit `point`, unless marginalized out." So when the
/// point determines a draw's value — directly, or through an invertible transform —
/// pinning that draw is spec-mandated, and a downstream `w = y + 1.0` correctly
/// evaluates at the query point. When it does not, pinning fabricates a value for a
/// draw the query never mentioned: for `y = draw(truncate(lawof(z), S))` the
/// `lawof(z)` sub-measure is scored at `y`'s point, but `z` is an INDEPENDENT draw
/// and that number was never `z`'s value.
///
/// Only [`lower_value_law`] reads this, and only to decide whether to pin.
/// Variate-preserving positions propagate it (a `lawof` unwrap, `truncate`'s base,
/// a `joint` field, a `likelihoodof` kernel, a reified body, a pushforward's
/// invertible preimage); a record field resets it, since a record field's measure
/// describes the FIELD's draw and any `lawof` inside it names some third value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum VariateOrigin {
    /// `v` is this measure's own variate, supplied by the query point.
    Point,
    /// `v` belongs to some other value; this measure's draw is independent of it.
    Other,
}

/// Compute the log-density of `measure_expr` at `v`, returning a deterministic node.
/// `measure_expr` may be a record-of-draws, a combinator, a `(%ref self x)` pointing
/// to one of those, or a bare primitive constructor.
///
/// Entry point for a measure whose variate the query point does NOT determine.
/// A measure the point does determine goes through
/// [`lower_measure_density_at_point`]; see [`VariateOrigin`].
pub(crate) fn lower_measure_density(
    m: &mut Module,
    measure_expr: NodeId,
    v: NodeId,
) -> Result<NodeId, RefuseError> {
    lower_measure_density_at(m, measure_expr, v, VariateOrigin::Other)
}

/// [`lower_measure_density`] for a measure whose variate IS the query point —
/// the query's own measure, and every variate-preserving position under it.
pub(crate) fn lower_measure_density_at_point(
    m: &mut Module,
    measure_expr: NodeId,
    v: NodeId,
) -> Result<NodeId, RefuseError> {
    lower_measure_density_at(m, measure_expr, v, VariateOrigin::Point)
}

/// The dispatcher proper. A variate-PRESERVING position calls this directly,
/// passing its own caller's `origin` through unchanged, so the point's reach is
/// neither lost nor invented; every other position goes through
/// [`lower_measure_density`].
fn lower_measure_density_at(
    m: &mut Module,
    measure_expr: NodeId,
    v: NodeId,
    origin: VariateOrigin,
) -> Result<NodeId, RefuseError> {
    lower_measure_density_in_reference(m, measure_expr, v, origin, &[])
}

/// Fixed scalar atoms extend the continuous reference throughout a mixture.
/// Pass them through weights so an inactive weight sees zero base density.
fn lower_measure_density_in_reference(
    m: &mut Module,
    measure_expr: NodeId,
    v: NodeId,
    origin: VariateOrigin,
    atoms: &[f64],
) -> Result<NodeId, RefuseError> {
    // Resolve `(%ref self x)` indirection on the measure side. A CHAIN, not one
    // level: `M = g1` is a §04 bare-name alias of `g1`'s expression, so stopping
    // at `M`'s ref-node right-hand side would refuse it as a non-constructor.
    check_weight(m, measure_expr)?;
    let (measure_expr, empty) = active_sum(m, measure_expr, None)?;
    if !empty.is_empty() {
        let score = lower_measure_density_in_reference(m, measure_expr, v, origin, atoms)?;
        return include_empty_terms(m, score, &empty, Some(v));
    }
    let (measure_node, _binding_opt) = resolve_ref_chain(m, measure_expr);
    if let Some(expanded) = crate::canon::expand_composed_call(m, measure_node) {
        return lower_measure_density_in_reference(m, expanded, v, origin, atoms);
    }

    // A reified-kernel *application* `k(input)` (a `%call(User(k), [input])`)
    // is not a builtin-named op; β-reduce it to its measure body and recurse.
    // β-reduction does not move the measure, so the position carries over.
    if let Some(mut app) = crate::kernel::reduce_kernel_application_bound(
        m,
        measure_node,
        crate::kernel::Substitute::LocalOnly,
    ) {
        app.body = resolve_product_sizes(m, app.body, &app.bound);
        // A local boundary (a lambda parameter or placeholder) is substituted
        // before lowering, unlike a named one, so type what it rebuilt.
        crate::kernel::annotate_rebuilt(m, app.body);
        refuse_boundary_named_query_point(m, v, &app.bound)?;
        // A kernel application retains the reference over its input domain.
        if let Some(reason) = kernel_location_error(
            m,
            app.body,
            &app.bound.iter().map(|(r, _)| *r).collect::<Vec<_>>(),
        ) {
            return Err(refuse(measure_node, m, reason));
        }
        // The reference keeps all kernel locations. Density lowering
        // still substitutes their boundaries after scoring, as before.
        let application_atoms = if atoms.is_empty() {
            match superposition_reference(m, measure_node, &mut Vec::new()) {
                Some(
                    SuperpositionReference::Mixed(atoms) | SuperpositionReference::Atoms(atoms),
                ) => atoms,
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let atoms = if atoms.is_empty() {
            application_atoms.as_slice()
        } else {
            atoms
        };
        // §04 *Kernels and `kernelof`* makes `kernelof(x, kwargs...)` equivalent to
        // `functionof(lawof(x), kwargs...)`, so the APPLIED body sits under a `lawof`
        // whose boundary is now bound. Every stochastic node still free in it is
        // therefore an internal node of the traced sub-DAG and not a boundary input,
        // which §04 *Reification to measures* integrates out: "they are internal
        // stochastic nodes in the traced sub-DAG, **not boundary inputs**, so `lawof`
        // integrates them out". Run the same marginalization guard the unapplied
        // `lawof(record(…))` spelling gets, so the two agree instead of the applied one
        // silently conditioning on the latent (or, for a record body, leaving its `draw`
        // for the driver's generic refusal).
        // LocalOnly leaves named boundaries for the substitution finish below.
        // They are already given here, even when their ambient bindings are draws.
        let conditioned: Vec<_> = app
            .bound
            .iter()
            .filter(|(reference, _)| reference.ns == RefNs::SelfMod)
            .map(|(reference, _)| reference.name)
            .collect();
        m.push_conditioned_inputs(&conditioned);
        let density =
            marginalize_or_refuse_stochastic_law(m, app.body, v).and_then(
                |marginal| match marginal {
                    Some(density) => marginal_in_reference(m, app.body, v, density, atoms),
                    None => lower_measure_density_in_reference(m, app.body, v, origin, atoms),
                },
            );
        m.pop_conditioned_inputs(conditioned.len());
        return substitute_applied_boundary(m, measure_node, density?, &app.bound);
    }

    // Dispatch on the measure op.
    if !atoms.is_empty()
        && !matches!(
            builtin_op(m, measure_node),
            Some(
                BuiltinId::Weighted
                    | BuiltinId::Logweighted
                    | BuiltinId::Superpose
                    | BuiltinId::Normalize
                    | BuiltinId::Truncate
                    | BuiltinId::Lawof
                    | BuiltinId::Functionof
                    | BuiltinId::Kernelof
                    | BuiltinId::Dirac
                    | BuiltinId::Counting
            )
        )
    {
        match superposition_reference(m, measure_node, &mut Vec::new()) {
            Some(SuperpositionReference::Lebesgue) => {
                let (away, point) = continuous_reference_point(m, measure_node, v, atoms)?;
                let density = lower_measure_density_at(m, measure_expr, point, origin)?;
                return Ok(gate_density(m, away, density));
            }
            Some(SuperpositionReference::Mixed(own)) => {
                let score = lower_measure_density_at(m, measure_expr, v, origin)?;
                return Ok(convert_product_density(
                    m,
                    &SuperpositionReference::Mixed(own),
                    &SuperpositionReference::Mixed(atoms.to_vec()),
                    v,
                    score,
                ));
            }
            Some(SuperpositionReference::Atoms(_) | SuperpositionReference::Counting) => {}
            _ => {
                return Err(refuse(
                    measure_node,
                    m,
                    "mixed reference conversion needs a proven scalar component",
                ));
            }
        }
    }

    // An applied fan-out kernel `joint(K1, K2, …)(a)` — not a reification, so the
    // reduction above declines it. §06 defines it pointwise, which is the rewrite
    // [`lower_applied_kernel_joint`] performs before handing the result to the measure
    // `joint` path.
    if let Some(lowered) = lower_applied_kernel_joint(m, measure_node, v, origin) {
        return lowered;
    }

    // A direct weighted superposition — also not a
    // reification, so the β-reduction above declines it too. §06 defines its
    // density directly over the family axis ([`lower_ksuperpose`]).
    if let Some(lowered) = lower_ksuperpose(m, measure_node, v) {
        return lowered;
    }
    if let Some(lowered) = tilt::lower_application(m, measure_node, v) {
        return lowered;
    }

    match builtin_op(m, measure_node) {
        Some(BuiltinId::Record) => lower_record_of_draws(m, measure_node, v),
        Some(BuiltinId::Vector) if vector_of_draws(m, measure_node) => {
            lower_vector_of_draws(m, measure_node, v)
        }
        // A `lawof`-wrapped measure reached as a SUB-measure (e.g. a
        // `bayesupdate` prior — `lower_bayesupdate` hands its prior straight to
        // this dispatcher, unlike the `logdensityof(lawof(M), v)` query ENTRY
        // point, which strips a top-level `lawof` via `measure_of_arg` before
        // ever reaching here). Unwrap to `M` and recurse — idempotent-safe: an
        // already-stripped `lawof` never re-enters this arm, since the entry
        // point's strip means `measure_node` is `M` itself by the time it's
        // dispatched, so there's no double count.
        Some(BuiltinId::Lawof) => lower_lawof(m, measure_node, v, origin, atoms),
        Some(BuiltinId::Weighted) => lower_weighted(m, measure_node, v, atoms),
        Some(BuiltinId::Logweighted) => lower_logweighted(m, measure_node, v, atoms),
        Some(BuiltinId::Superpose) => lower_superpose(m, measure_node, v, atoms),
        Some(BuiltinId::Normalize) => lower_normalize(m, measure_node, v, atoms),
        Some(BuiltinId::Tilt) => tilt::lower_density(m, measure_node, v),
        Some(BuiltinId::Truncate) => lower_truncate(m, measure_node, v, origin, atoms),
        Some(BuiltinId::Pushfwd) => lower_pushfwd(m, measure_node, v, origin),
        // kchain marginal: discrete-finite latent → mass-weighted logsumexp;
        // continuous / infinite-discrete / non-enumerable → refuse (Task 5).
        // A row's marginal is a fresh constructor with no inferred domain, so the
        // variate is checked against the kchain's own domain first.
        Some(BuiltinId::Kchain) => {
            refuse_domain_kind_mismatch(m, measure_node, v)?;
            crate::marginal::lower_kchain_marginal(m, measure_node, v)
        }
        Some(BuiltinId::Jointchain) => crate::jointchain::lower_jointchain(m, measure_node, v),
        Some(BuiltinId::Iid) => lower_iid(m, measure_node, v),
        Some(BuiltinId::PoissonProcess) => lower_poisson_process(m, measure_node, v),
        Some(BuiltinId::Dist(DistId::BinnedPoissonProcess)) => {
            lower_binned_poisson_process(m, measure_node, v)
        }
        // `Lebesgue` is a reference measure, not a distribution constructor: its
        // density is the support gate, not a backend density builder. Lowering
        // it here keeps it out of FlatPDL ([`lower_lebesgue`]).
        Some(BuiltinId::Lebesgue) => lower_lebesgue(m, measure_node, v),
        Some(BuiltinId::Counting) => lower_counting(m, measure_node, v),
        Some(BuiltinId::Broadcast) => lower_broadcast_kernel(m, measure_node, v, origin),
        Some(BuiltinId::Joint) => lower_joint(m, measure_node, v, origin),
        // A reified measure (`functionof` / `kernelof`) used AS a measure — its
        // body is the measure expression it reifies. Unwrap to the body and recurse
        // so a `broadcast(K, params)` body reaches the broadcast-kernel arm and a
        // bare constructor body reaches `build_density_term` (histfactory's
        // `functionof(Poisson.(expected))` scored via `likelihoodof`).
        Some(BuiltinId::Functionof | BuiltinId::Kernelof) => {
            lower_reified_measure(m, measure_node, v, origin, atoms)
        }
        // The driver resolves the likelihood against its module bundle on
        // the next pass. The prior retains its locations inside a sum.
        Some(BuiltinId::Bayesupdate) => {
            let call = graph::expect_call(m, measure_node, BuiltinId::Bayesupdate).unwrap();
            let [likelihood, prior] = *call.args else {
                return Err(refuse_op(measure_node, m));
            };
            let term = lower_measure_density_in_reference(m, prior, v, origin, atoms)?;
            let score = graph::call(m, BuiltinId::Logdensityof, &[likelihood, v]);
            Ok(graph::call(m, BuiltinId::Add, &[term, score]))
        }
        Some(BuiltinId::Relabel) => {
            let call = graph::expect_call(m, measure_node, BuiltinId::Relabel).unwrap();
            let [base, labels] = *call.args else {
                return Err(refuse_op(measure_node, m));
            };
            let labels = string_literal_vector(m, resolve_ref(m, labels).0)
                .ok_or_else(|| refuse(measure_node, m, "relabel needs fixed field names"))?;
            let (domain, _) = measure_domain_and_support(m, base);
            let fields: Vec<_> = labels
                .iter()
                .map(|name| {
                    let key = m.intern(name);
                    flatppl_core::calling::project_field(m, v, key)
                })
                .collect();
            let point = match domain {
                Type::Array { .. } => graph::call(m, BuiltinId::Vector, &fields),
                Type::Record(entries) if entries.len() == fields.len() => {
                    let pairs: Vec<_> = entries
                        .iter()
                        .zip(fields)
                        .map(|((name, _), x)| (*name, x))
                        .collect();
                    graph::build_record(m, &pairs)
                }
                Type::Scalar(_) if fields.len() == 1 => fields[0],
                _ => {
                    return Err(refuse(
                        measure_node,
                        m,
                        "relabel needs one field per component",
                    ));
                }
            };
            lower_measure_density_in_reference(m, base, point, origin, atoms)
        }
        // `locscale(m, shift, scale)` = `pushfwd(x -> scale * x + shift, m)`
        // (§06 line 369/402): the affine change-of-variables, reusing the same
        // scalar / matrix-affine synthesis as `pushfwd` (Task 5).
        Some(BuiltinId::Locscale) => lower_locscale(m, measure_node, v, origin),

        Some(BuiltinId::Markovchain) => crate::chain::lower_markovchain(m, measure_node, v),
        Some(BuiltinId::Kscan) => crate::chain::lower_kscan(m, measure_node, v),
        Some(
            BuiltinId::Disintegrate
            | BuiltinId::Restrict
            | BuiltinId::Likelihoodof
            | BuiltinId::JointLikelihood,
        ) => Err(refuse_op(measure_node, m)),
        // Fallthrough: treat as a primitive distribution constructor — and, only
        // if that refuses, as a stochastic VALUE whose law a bare `lawof(x)`
        // reified ([`lower_value_law`]).
        //
        // The constructor read goes FIRST, and that order is load-bearing: a
        // constructor whose parameters reference a draw
        // (`Normal(mu = z, sigma = 1.0)`) is a dependent product the chain rule
        // scores with `z` pinned, yet it also passes the value-law shape test
        // (one distinct draw reached), so offering it to the value law first
        // would read the whole dependent product as a map of `z`
        // (`dependent_constructor_is_read_as_a_product_not_a_map`).
        //
        // Reusing `build_density_term`'s own refusal as the gate keeps the two
        // paths' precedence exact without a second copy of
        // [`split_kernel_constructor`]'s notion of a well-formed constructor
        // call. When neither matches, the primitive refusal is the one reported.
        _ => match build_density_term(m, measure_node, v) {
            Ok(term) => Ok(term),
            // `measure_expr`, NOT the ref-resolved `measure_node`: the value law
            // pins the binding its value came from, which the resolution discards.
            Err(not_a_constructor) => match lower_value_law(m, measure_expr, v, origin) {
                Some(scored) => scored,
                None => Err(not_a_constructor),
            },
        },
    }
}

/// Score a value law reached as a sub-measure, preserving its shared draws.
fn lower_lawof(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    origin: VariateOrigin,
    atoms: &[f64],
) -> Result<NodeId, RefuseError> {
    let arg = {
        let c = graph::expect_call(m, node, BuiltinId::Lawof)
            .ok_or_else(|| refuse(node, m, "expected lawof"))?;
        if c.args.len() != 1 {
            return Err(refuse(node, m, "lawof expects 1 arg"));
        }
        c.args[0]
    };
    validate_law_argument(m, arg)?;
    if let Some(marginal) = marginalize_or_refuse_stochastic_law(m, arg, v)? {
        return marginal_in_reference(m, arg, v, marginal, atoms);
    }
    lower_measure_density_in_reference(m, arg, v, origin, atoms)
}

pub(crate) fn validate_law_argument(m: &Module, arg: NodeId) -> Result<(), RefuseError> {
    let resolved = resolve_ref_chain(m, arg).0;
    if is_measure_expr_type(m, arg)
        || is_measure_expr_type(m, resolved)
        || matches!(
            m.type_of(arg),
            Some(Type::Tuple(_) | Type::Function { .. } | Type::Likelihood { .. } | Type::Module)
        )
        || matches!(
            builtin_op(m, resolved),
            Some(BuiltinId::Functionof | BuiltinId::Kernelof | BuiltinId::Tuple)
        )
    {
        return Err(refuse(
            arg,
            m,
            "lawof requires a value node, not a measure or callable",
        ));
    }
    Ok(())
}

/// Marginalize a value law or an already-applied kernel body. The latter may
/// be a measure constructor after its draw was unwrapped by beta reduction.
fn marginalize_or_refuse_stochastic_law(
    m: &mut Module,
    arg: NodeId,
    v: NodeId,
) -> Result<Option<NodeId>, RefuseError> {
    let resolved = resolve_ref_chain(m, arg).0;
    if vector_of_draws(m, resolved) {
        return lower_vector_of_draws(m, resolved, v).map(Some);
    }
    if let Some(product) = marginalize_or_refuse_record_law(m, resolved, v)? {
        return Ok(Some(product));
    }
    if is_measure_expr_type(m, resolved) && measure_reaches_draw(m, resolved, &[]) {
        if let Some(marginal) = crate::marginal::conjugate_marginal_measure(m, resolved, &[]) {
            return score_marginal_form(m, &marginal?, v).map(Some);
        }
        if let Some(numerical) = integral::marginal(m, resolved, v) {
            return numerical.map(Some);
        }
        return Err(refuse(
            resolved,
            m,
            "the applied kernel retains a latent dependency without a supported marginal",
        ));
    }
    Ok(None)
}

/// A vector of scalar draw sites uses the same conditional-product machinery
/// as a record DAG. Only the point projections differ.
fn vector_of_draws(m: &Module, node: NodeId) -> bool {
    graph::expect_call(m, node, BuiltinId::Vector).is_some_and(|call| {
        !call.args.is_empty()
            && call
                .args
                .iter()
                .all(|id| resolve_component_draw(m, *id).is_some())
    })
}

fn lower_vector_of_draws(
    m: &mut Module,
    node: NodeId,
    value: NodeId,
) -> Result<NodeId, RefuseError> {
    let values = graph::expect_call(m, node, BuiltinId::Vector)
        .map(|c| c.args.to_vec())
        .ok_or_else(|| refuse(node, m, "expected a vector of scalar draws"))?;
    if values.is_empty()
        || values
            .iter()
            .any(|id| resolve_component_draw(m, *id).is_none())
    {
        return Err(refuse(
            node,
            m,
            "vector law requires explicit scalar draw components",
        ));
    }
    if let Some(Type::Array { shape, .. }) = m.type_of(value) {
        if shape.as_ref() != [flatppl_core::Dim::Static(values.len() as u32)] {
            return Err(refuse(
                value,
                m,
                "vector law point must match its component count",
            ));
        }
    } else if m
        .type_of(value)
        .is_some_and(|t| !matches!(t, Type::Any | Type::Deferred))
    {
        return Err(refuse(value, m, "vector law needs a vector point"));
    }
    let mut fields = Vec::with_capacity(values.len());
    let mut point = Vec::with_capacity(values.len());
    for (i, source) in values.into_iter().enumerate() {
        let name = m.intern(&format!("component_{}", i + 1));
        let index = m.alloc(Node::Lit(Scalar::Int(i as i64)));
        let part = graph::call(m, BuiltinId::Get0, &[value, index]);
        fields.push((name, source));
        point.push((name, part));
    }
    let record = build_record(m, &fields);
    let point = build_record(m, &point);
    if let Some(marginal) = marginalize_or_refuse_record_law(m, record, point)? {
        return Ok(marginal);
    }
    lower_record_of_draws(m, record, point)
}

/// Score a conjugate row's closed form at the variate `v`. A [`MarginalForm::Measure`] goes
/// through the ordinary density path; a [`MarginalForm::LogDensity`] IS the scored term
/// already — the row emitted the log-density because §08 names no constructor for it
/// (§13 *Signature: `inputs` and `outputs`* admits "any other **deterministic expression**
/// over the inputs").
fn score_marginal_form(
    m: &mut Module,
    form: &crate::marginal::MarginalForm,
    v: NodeId,
) -> Result<NodeId, RefuseError> {
    match form {
        crate::marginal::MarginalForm::Measure(measure) => lower_measure_density(m, *measure, v),
        crate::marginal::MarginalForm::LogDensity(ld) => Ok(ld.at(m, &[v])),
    }
}

/// Marginalize — or refuse — `lawof(record(…))` one of whose fields' laws is parameterized
/// by a draw the record does not carry: `lawof(record(y = y))` with
/// `y ~ Normal(mu = z, sigma = 1)` and `z` a latent of the model but no field here.
///
/// §04 "Reification to measures" makes `lawof(x)` the TOTAL law and names which
/// ancestors get integrated out: "they are internal stochastic nodes in the traced
/// sub-DAG, **not boundary inputs**, so `lawof` integrates them out". A SIBLING
/// field's draw is neither — `lower_record_of_draws` pins it to its own field of the
/// query point, so `lawof(record(z = z, y = y))` is the chain-rule joint and must
/// keep lowering. Only an ancestor the record does not carry needs the `kchain`
/// integral; scoring it instead emits `p(y | z)` at whatever value `z` takes, in
/// EITHER statement order.
///
/// Sited at the `lawof` strip points, NOT in the record lowering:
/// `lower_record_of_draws` also scores a `kernelof` / `functionof` body, and a
/// reification CONDITIONS on its free stochastic params as boundary inputs — §04's
/// exception. A guard in the record lowering refused
/// `fixtures/flatppl/queries/bayesian_inference_2_posterior.flatppl`.
///
/// Match the full record before partitioning its marginalized fields by shared
/// ancestry. Each independent block uses a supported singleton or joint law.
/// Unsupported connected blocks retain the whole-record numerical fallback.
/// Conditional fields and carried latents keep their ordinary chain-rule score.
///
/// Marginal parameters freeze sibling values for this query before any binding
/// is pinned. A later output can then score the same record at another point.
fn marginalize_or_refuse_record_law(
    m: &mut Module,
    record_node: NodeId,
    v: NodeId,
) -> Result<Option<NodeId>, RefuseError> {
    if graph::expect_call(m, record_node, BuiltinId::Record).is_none() {
        return Ok(None);
    }
    // Match the whole record once. Field-point pairing and the global rank
    // check must precede partitioning, including aliases across separate blocks.
    let components = match_independent_record(m, record_node, v)?;
    let siblings: Vec<_> = components.iter().map(|comp| comp.draw_site).collect();
    if let Some((fields, point)) = expand_carried_record(m, record_node, &components, &siblings) {
        let law = graph::call(m, BuiltinId::Lawof, &[fields]);
        return lower_measure_density(m, law, point).map(Some);
    }
    let fields: Vec<_> = components
        .iter()
        .map(|comp| RecordField {
            measure: comp.measure,
            transform: comp.transform,
        })
        .collect();
    let blocks = plan_record_marginals(m, &fields, &siblings);
    if blocks.is_empty() {
        return Ok(None);
    }
    let substitutions: Vec<_> = components
        .iter()
        .filter_map(|comp| {
            comp.draw_binding
                .map(|bid| (m.binding(bid).name, comp.pinned))
        })
        .collect();
    let fallback =
        |m: &mut Module, node, reason: &str| match integral::record_marginal(m, record_node, v) {
            Some(result) => result.map(Some),
            None => Err(refuse(node, m, reason)),
        };

    // A matched block can build its joint score directly. Other fields still take
    // the scalar path in source order, including its malformed-parameter diagnostics.
    let mut needs_scalar = vec![false; components.len()];
    for block in &blocks {
        if block.shared.is_none() {
            for &i in &block.fields {
                needs_scalar[i] = true;
            }
        }
    }
    let mut marginals: Vec<_> = (0..components.len()).map(|_| None).collect();
    for (i, comp) in components.iter().enumerate() {
        if !needs_scalar[i] {
            continue;
        }
        let form = if comp.transform.is_none() {
            crate::marginal::conjugate_marginal_measure(m, comp.measure, &siblings)
        } else {
            None
        };
        let Some(form) = form else {
            return fallback(
                m,
                comp.measure,
                "lawof of a record field parameterized by an uncarried draw needs a supported marginal law",
            );
        };
        marginals[i] = Some(form?);
    }

    let mut terms: Vec<_> = (0..components.len())
        .map(|_| RecordTerm::Conditional)
        .collect();
    for block in blocks {
        let first = block.fields[0];
        let term = if let Some(shared) = block.shared {
            let mut law = crate::marginal::shared_record_density(m, shared.law);
            let mut variates = Vec::with_capacity(block.fields.len());
            for &i in &block.fields {
                let comp = &components[i];
                refuse_domain_kind_mismatch(m, comp.measure, comp.pinned)?;
                variates.push(comp.pinned);
            }
            law.map_parameters(m, |m, p| substitute_siblings(m, p, &substitutions));
            law.at(m, &variates)
        } else if block.fields.len() == 1 {
            let mut form = marginals[first].take().expect("singleton marginal");
            form.map_parameters(m, |m, p| substitute_siblings(m, p, &substitutions));
            score_marginal_form(m, &form, components[first].pinned)?
        } else {
            return fallback(
                m,
                components[first].measure,
                "lawof of record fields marginalizing over the SAME latent is a CORRELATED joint, and no closed form covers this block",
            );
        };
        terms[first] = RecordTerm::Score(term);
        for &i in &block.fields[1..] {
            terms[i] = RecordTerm::Included;
        }
    }
    lower_record_components(m, &components, &terms).map(Some)
}

/// Is `node`'s inferred type a measure EXPRESSION's — a measure, or a reification
/// standing for one? A reified measure is `Kernel`-typed (`driver::is_measure_typed_rhs`
/// relies on the same fact to sweep a dead `functionof` measure binding), never a
/// value type, so admitting `Kernel` here cannot capture the VALUE argument the
/// value-versus-measure discriminator depends on excluding.
fn is_measure_expr_type(m: &Module, node: NodeId) -> bool {
    matches!(
        m.type_of(node),
        Some(Type::Measure { .. }) | Some(Type::Kernel { .. })
    )
}

// ---------------------------------------------------------------------------
// Record-of-independent-draws (Task 3)
// ---------------------------------------------------------------------------

/// One scored component of an independent product: the component measure node
/// (a `draw`'s argument, e.g. the `Normal(..)` constructor), the pinned variate
/// value node from `v`, and — when the component reached us through a binding
/// reference — that binding, so the driver can pin it to the scored value.
struct Component {
    /// The record field this component is, so a caller that pre-computed a
    /// closed-form marginal for it can say WHICH field
    /// ([`lower_record_components`]).
    name: Symbol,
    /// The distribution-constructor (or combinator) node `mᵢ`. For a
    /// transformed field (`transform = Some(call)`), this is the INNER draw's
    /// measure `Mᵢ`; the driver wraps it as `pushfwd(g, Mᵢ)` before scoring.
    measure: NodeId,
    /// The matching part of `v` to score `mᵢ` at.
    pinned: NodeId,
    /// `Some(bid)` when the component reached us through a `(%ref self x)`
    /// binding, so the driver can pin that binding to the scored value. For a
    /// transformed field this is the OUTER binding (`sigma` in `sigma =
    /// sqrt(sigma2)`) — pinning it to the scored value feeds sibling measures
    /// and the likelihood that reference `sigma`.
    draw_binding: Option<BindingId>,
    /// `Some(call)` when the field is a built-in call over its draw (spec §06
    /// pushfwd) rather than a bare `draw`: the field's law is the pushforward of
    /// the inner draw's law under that call read as a function of the draw. The
    /// WHOLE call node is carried, not just its head symbol, because a composed
    /// map (`2.0 * x + 1.0`) is not named by any single builtin;
    /// [`build_forward_map`] turns it into the forward map `pushfwd` consumes.
    transform: Option<NodeId>,
    /// The `draw(Mᵢ)` node this field's law comes from — the identity of the
    /// UNDERLYING draw, which `draw_binding` is not: for a transformed field
    /// `b = exp(y)` the binding is `b` while the draw site is `y`'s. Used to
    /// detect two fields resolving to the same draw, which makes the record law
    /// rank-deficient and hence density-free.
    draw_site: NodeId,
}

/// Lower `record(a = draw(Mₐ), ...)` at `record_node` with value `v`.
fn lower_record_of_draws(
    m: &mut Module,
    record_node: NodeId,
    v: NodeId,
) -> Result<NodeId, RefuseError> {
    let components = match_independent_record(m, record_node, v)?;
    let terms = (0..components.len())
        .map(|_| RecordTerm::Conditional)
        .collect::<Vec<_>>();
    lower_record_components(m, &components, &terms)
}

enum RecordTerm {
    Conditional,
    Score(NodeId),
    Included,
}

/// Score each component once, then pin the original draws only after every
/// independent block and conditional field succeeds.
fn lower_record_components(
    m: &mut Module,
    components: &[Component],
    scores: &[RecordTerm],
) -> Result<NodeId, RefuseError> {
    // Empty record (degenerate joint): a sum over no components. The independent-
    // product density is Σᵢ logdensityof(Mᵢ, xᵢ) (§06 "Density of composed measures"),
    // whose empty case is 0.
    if components.is_empty() {
        return Ok(m.alloc(Node::Lit(Scalar::Real(0.0))));
    }

    // Build density terms per component. A marginalized field is scored from its
    // closed form, which may be a log-density EXPRESSION rather than a measure — so the
    // substitution happens here, at the term, not on `comp.measure`. A transformed field
    // (`transform = Some(call)`) is scored as the pushforward `pushfwd(g, Mᵢ)` of
    // the inner draw's law under `g` — `lower_pushfwd` applies the §06
    // change-of-variables (`logdensityof(Mᵢ, g⁻¹(y)) − logvol(g⁻¹(y))`),
    // reusing the recorded/derived inverse; a non-invertible `g` refuses there.
    let mut terms: Vec<NodeId> = Vec::with_capacity(components.len());
    for (comp, score) in components.iter().zip(scores) {
        match score {
            RecordTerm::Score(term) => {
                terms.push(*term);
                continue;
            }
            RecordTerm::Included => continue,
            RecordTerm::Conditional => {}
        }
        // A sibling's value is substituted INTO this component's measure, not left as a
        // `(%ref self sibling)` for the binding pin below to supply. §13 "Output
        // reduction" reduces PER OUTPUT, and a SECOND query over the same record re-pins
        // those bindings — an emitted term still holding the ref would then read the
        // other query's point, which is a wrong number rather than a refusal. Same
        // leak-free discipline [`substitute_refs_by_name`] already applies on the
        // likelihood path, for the same reason.
        //
        // Keyed on the BINDING name, which a measure references it by, not the field
        // name: `record(a = y1, …)` scores `y1`'s measure. The component's own binding is
        // excluded, and its `draw_site` never sits inside what is substituted — the
        // measure is the draw's ARGUMENT, and the forward map has already replaced the
        // draw with its placeholder — so the substitution cannot rebuild the draw node
        // the pushforward is taken over.
        let subs: Vec<(Symbol, NodeId)> = components
            .iter()
            .filter(|other| other.name != comp.name)
            .filter_map(|other| {
                other
                    .draw_binding
                    .map(|bid| (m.binding(bid).name, other.pinned))
            })
            .collect();
        let measure = match comp.transform {
            None => substitute_siblings(m, comp.measure, &subs),
            Some(call) => {
                let fwd = build_forward_map(m, call, comp.draw_site);
                let fwd = substitute_siblings(m, fwd, &subs);
                let inner = substitute_siblings(m, comp.measure, &subs);
                graph::call(m, BuiltinId::Pushfwd, &[fwd, inner])
            }
        };
        terms.push(lower_measure_density(m, measure, comp.pinned)?);
    }

    // Pin each referenced draw binding to its scored value, recording that a QUERY
    // put the literal there — a later query must not read it as a model constant
    // (see [`measure_reaches_draw`]).
    for comp in components {
        if let Some(bid) = comp.draw_binding {
            m.pin_binding_to_query_point(bid, comp.pinned);
        }
    }

    Ok(fold_add(m, &terms))
}

/// Substitute through derived sibling dependencies, preserving inferred shapes.
///
/// Substituting a sibling's value for a `(%ref self sibling)` changes no shape, so the
/// original type still describes the copy — and lowerings READ that type: `lower_iid`
/// takes its repeat count from the `iid` node's own const-evaluated domain shape, so an
/// untyped copy of `iid(Normal(mu, tau), J)` refuses as a dynamic size. Inference does not
/// re-run until the driver's next iteration, which is after this rule finishes.
fn substitute_siblings(m: &mut Module, root: NodeId, subs: &[(Symbol, NodeId)]) -> NodeId {
    let bound: Vec<_> = subs
        .iter()
        .map(|&(name, value)| {
            (
                Ref {
                    ns: RefNs::SelfMod,
                    name,
                },
                value,
            )
        })
        .collect();
    let rebuilt = crate::kernel::substitute_admitted(
        m,
        root,
        &bound,
        crate::kernel::Substitute::Siblings,
        false,
    );
    carry_types(m, root, rebuilt, subs);
    rebuilt
}

/// [`substitute_siblings`]'s type copier: walk the original and the rebuilt tree in step
/// and give each rebuilt node its original's type. A shared subtree (same id) is already
/// typed; a SUBSTITUTED node keeps the replacement value's own type, not the reference's.
fn carry_types(m: &mut Module, old: NodeId, new: NodeId, subs: &[(Symbol, NodeId)]) {
    if old == new || subs.iter().any(|(_, value)| *value == new) {
        return;
    }
    if let Some(ty) = m.type_of(old).cloned() {
        m.set_type(new, ty);
    }
    // Follow the same model definition as dependency substitution, not a query pin.
    if let Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }) = m.node(old)
        && let Some(binding) = m.binding_by_name(*name)
    {
        carry_types(m, m.declared_binding_rhs(binding), new, subs);
        return;
    }
    let (olds, news) = (m.node(old).children(), m.node(new).children());
    if olds.len() == news.len() {
        for (o, n) in olds.into_iter().zip(news) {
            carry_types(m, o, n, subs);
        }
    }
}

/// A field can reveal the draw needed by another field. Recover the input
/// using exactly the inverse the field score will use.
fn carried_draw(
    m: &mut Module,
    value: NodeId,
    pinned: NodeId,
    law: NodeId,
    transform: Option<NodeId>,
    site: NodeId,
) -> Option<(Symbol, NodeId)> {
    let (name, _) = sole_named_ancestor(&measure_stochastic_ancestors(m, value, &[]))?;
    let point = if let Some(call) = transform {
        let map = build_forward_map(m, call, site);
        let (domain, support) = image_input(m, law);
        let carrier = image_carrier(m, law, &support).ok()?;
        let bij = crate::invert::derive_bijection(m, map, &domain, &support, carrier).ok()??;
        apply_change_of_variables(m, map, bij.f_inv, pinned, &[], "f_inv").ok()?
    } else {
        pinned
    };
    Some((name, point))
}

/// Match `record(%field nameᵢ valueᵢ ...)` and pair each component with the
/// matching field of `v`. Returns one `Component` per field.
fn match_independent_record(
    m: &mut Module,
    record_node: NodeId,
    v: NodeId,
) -> Result<Vec<Component>, RefuseError> {
    let mut rec = graph::expect_call(m, record_node, BuiltinId::Record)
        .cloned()
        .ok_or_else(|| refuse(record_node, m, "expected record"))?;
    if !rec.args.is_empty() {
        return Err(refuse(
            record_node,
            m,
            "record with positional args is not a field-keyed product",
        ));
    }

    let v = materialize_record_value(m, v);
    let vrec = graph::expect_call(m, v, BuiltinId::Record)
        .cloned()
        .ok_or_else(|| refuse(v, m, "value must be a record"))?;
    if !vrec.args.is_empty() {
        return Err(refuse(v, m, "value record with positional args"));
    }

    // A point carrying an otherwise hidden parent observes that parent
    // through its location. If another field already observes it, retain
    // the conditional point so its reference is checked before substitution.
    let observed: Vec<_> = rec
        .named
        .iter()
        .filter_map(|f| resolve_component_draw(m, f.value).map(|(_, _, _, site)| site))
        .collect();
    for field in &mut rec.named {
        if let Some(law) = draw_argument(m, crate::kernel::declared_body(m, field.value))
            && let Some(atom) = applied_point(m, law)
            && measure_reaches_draw(m, atom, &[])
            && let Some((_, _, _, parent)) = resolve_component_draw(m, atom)
            && !observed.contains(&parent)
        {
            field.value = atom;
        }
    }

    // Prefer a directly observed draw to a transformed coordinate,
    // independently of the order in which the fields are written.
    let mut carried = Vec::new();
    let mut preimages = Vec::new();
    for field in &rec.named {
        let Some((law, _, map, site)) = resolve_component_draw(m, field.value) else {
            continue;
        };
        let Some(pin) = lookup_field(m, &vrec.named, field.name) else {
            continue;
        };
        if let Some((name, point)) = carried_draw(m, field.value, pin, law, map, site) {
            if map.is_none() {
                if !carried.iter().any(|&(_, seen, _, _)| seen == site) {
                    carried.push((field.name, site, name, point));
                }
            } else {
                preimages.push((field.name, site, name, point));
            }
        }
    }
    let mut pins = Vec::new();
    for entry @ (_, site, name, point) in preimages {
        if !carried.iter().any(|&(_, seen, _, _)| seen == site) {
            carried.push(entry);
            pins.push((name, point));
        }
    }

    let mut components = Vec::with_capacity(rec.named.len());
    for field in rec.named.iter() {
        if field.kind != NamedKind::Field {
            return Err(refuse(
                record_node,
                m,
                "non-field named arg in measure record",
            ));
        }
        let pinned = lookup_field(m, &vrec.named, field.name)
            .ok_or_else(|| refuse(v, m, "missing field in value record"))?;

        let mut value = field.value;
        let sites = field_draw_sites(m, value);
        let known: Vec<_> = carried
            .iter()
            .filter(|&&(source, site, _, _)| {
                source != field.name
                    && sites.contains(&site)
                    && m.type_of(site).and_then(reference_measure) == Some(Reference::Counting)
            })
            .map(|&(_, _, name, point)| (name, point))
            .collect();
        if !known.is_empty() {
            value = substitute_siblings(m, value, &known);
            if field_draw_sites(m, value).is_empty() {
                let point = graph::call(m, BuiltinId::Dirac, &[value]);
                value = graph::call(m, BuiltinId::Draw, &[point]);
            }
        }
        let (measure, draw_binding, transform, draw_site) = match resolve_component_draw(m, value) {
            Some(resolved) => resolved,
            // A field whose expression reaches TWO OR MORE draws is refused with
            // its own reason: the rank check below counts DISTINCT draws, which
            // equals rank J_Φ only while every field is a map of a single draw
            // (Φ block-diagonal). A multi-draw field breaks that — `a = y1 + y2`
            // and `b = y1 + y2` reach two distinct draws each, pass any pairwise
            // distinctness test, and still have rank 1 — so admitting one would
            // need a real rank computation on J_Φ, not a draw count. Nothing here
            // says the map is non-invertible: §06 case 2 requires density support
            // for the non-injective structural projections, so invertibility is
            // not the criterion.
            None if field_draw_sites(m, field.value).len() > 1 => {
                return Err(refuse(
                    field.value,
                    m,
                    "record field reaches more than one draw: the distinct-draw count equals \
                         the joint map's rank only when each field maps one draw, and there is no \
                         rank test here",
                ));
            }
            None => {
                return Err(refuse(
                    field.value,
                    m,
                    "field is not a draw, a reference to a draw, or a bijection of a draw",
                ));
            }
        };
        components.push(Component {
            name: field.name,
            measure,
            pinned,
            draw_binding,
            transform,
            draw_site,
        });
    }

    let sites: Vec<_> = components.iter().map(|c| c.draw_site).collect();
    for c in &mut components {
        c.measure = substitute_point_parent(m, c.measure, &sites);
    }

    // Check the conditional reference before pinning sibling values. A
    // scalar Dirac can move through a continuum even though its own draw
    // site is distinct. Only draws actually used by the point are inputs.
    for c in &components {
        if let Some(atom) = applied_point(m, c.measure) {
            let inputs: Vec<_> = measure_stochastic_ancestors(m, atom, &[])
                .into_iter()
                .filter(|a| {
                    sites.contains(&a.draw)
                        && !superposition_reference(m, a.prior, &mut Vec::new())
                            .is_some_and(|r| r.is_atomic())
                })
                .filter_map(|a| {
                    a.name.map(|name| Ref {
                        ns: RefNs::SelfMod,
                        name,
                    })
                })
                .collect();
            if !inputs.is_empty() {
                let point = graph::call(m, BuiltinId::Dirac, &[atom]);
                if let Some(error) = kernel_location_error(m, point, &inputs) {
                    return Err(refuse(record_node, m, error));
                }
            }
        }
    }

    // Directly observed fields are pinned by the usual record lowering.
    // For a transformed field also pin its source at the inverse image.
    if !pins.is_empty() {
        for c in &mut components {
            c.measure = substitute_siblings(m, c.measure, &pins);
        }
    }

    // Rank check. Within the shapes this guard admits, each field is a map of
    // exactly ONE draw, so Φ (draws → fields) is diagonal and
    // rank J_Φ = the number of DISTINCT draws reached. A density w.r.t. the
    // product base measure exists iff rank J_Φ = k (Φ an a.e. submersion), so
    // fewer distinct draws than fields means the law is carried by a
    // lower-dimensional set and has no density at all — refuse rather than emit
    // a product of marginals, which is the density of a DIFFERENT (mutually
    // singular) measure. Holds because FlatPPL field expressions are smooth; for
    // a merely Borel map the dimension argument would not apply.
    for (i, c) in components.iter().enumerate() {
        if components[i + 1..]
            .iter()
            .any(|o| o.draw_site == c.draw_site)
        {
            return Err(refuse(
                record_node,
                m,
                "record law has fewer distinct draws than fields, so its joint is \
                 carried by a lower-dimensional set and has no density (two fields \
                 resolve to the same draw)",
            ));
        }
    }

    Ok(components)
}

/// A nested kernel can expose its random input as one of its outputs.
/// Include that coordinate in the outer rank and ancestry checks, so
/// other draws sharing the input are conditioned on its observed value.
fn expand_carried_record(
    m: &mut Module,
    record: NodeId,
    components: &[Component],
    observed: &[NodeId],
) -> Option<(NodeId, NodeId)> {
    for field in components {
        if field.transform.is_some()
            || !matches!(m.type_of(field.pinned), Some(Type::Record(_)))
            || !measure_reaches_draw(m, field.measure, observed)
        {
            continue;
        }
        let Some(nested) = point_output(m, field.measure)
            .and_then(|id| graph::expect_call(m, id, BuiltinId::Record))
            .map(|rec| rec.named.clone())
        else {
            continue;
        };
        let inner = materialize_record_value(m, field.pinned);
        let inner = graph::expect_call(m, inner, BuiltinId::Record)?
            .named
            .clone();
        let fields = &graph::expect_call(m, record, BuiltinId::Record)?.named;
        let mut pairs = Vec::new();
        for sibling in components.iter().filter(|c| c.name != field.name) {
            pairs.push((lookup_field(m, fields, sibling.name)?, sibling.pinned));
        }
        for f in &nested {
            pairs.push((f.value, lookup_field(m, &inner, f.name)?));
        }
        let mut sources = Vec::new();
        let mut values = Vec::new();
        for (source, value) in pairs {
            let key = m.intern(&format!("component_{}", sources.len() + 1));
            sources.push((key, source));
            values.push((key, value));
        }
        return Some((build_record(m, &sources), build_record(m, &values)));
    }
    None
}

/// Resolve a record-field value to the measure to score it at. Returns
/// `(measure_node, outer_binding, transform, draw_site)`:
/// * `measure_node` — the inner draw's measure argument `Mᵢ` (the
///   distribution-constructor node);
/// * `outer_binding` — `Some(bid)` when the field reached us through a
///   `(%ref self x)` binding, so the driver can pin `x` to the scored value;
/// * `transform` — `Some(call)` when the field is a built-in call over its draw
///   (§06 pushfwd) rather than a bare draw; the driver turns that call into a
///   forward map and wraps `Mᵢ` as `pushfwd(g, Mᵢ)` before scoring.
/// * `draw_site` — the `draw(Mᵢ)` node itself, i.e. the underlying draw's
///   identity (NOT `outer_binding`: for `b = exp(y)`, `outer_binding` is `b`'s
///   binding while `draw_site` is `y`'s `draw(...)` node). Used by the caller
///   to detect two fields resolving to the same draw.
///
/// Cases: **A** `(%ref self x)` whose binding RHS is `draw(Mᵢ)`; **B** inline
/// `draw(Mᵢ)`; **C** a builtin call (either inline or the RHS of a
/// `(%ref self x)` binding) whose operands reach EXACTLY ONE distinct draw.
/// `sigma = sqrt(sigma2)` and `y = 2.0 * x + 1.0` are both Case C.
///
/// Case C tests the SHAPE only — how many draws the field's expression is a
/// function of — never which maps are invertible. §06 case 1's known-bijection
/// registry is implemented once, in [`crate::invert`], and reached through the
/// `pushfwd(g, Mᵢ)` the driver builds; mirroring it here would duplicate the
/// table and drift from it. A map outside the registry refuses there (as `abs`
/// does today), so widening the shape test cannot mislower, and every future
/// registry entry is admitted here for free.
fn resolve_component_draw(
    m: &Module,
    value: NodeId,
) -> Option<(NodeId, Option<BindingId>, Option<NodeId>, NodeId)> {
    // The field either IS a self-ref to a binding, through any alias chain
    // (Cases A / ref-C), or is spelled inline (Cases B / inline-C).
    //
    // Declared right-hand sides, not current ones: an EARLIER query over the same
    // measure pinned this latent to its own point, overwriting the `draw` with a
    // literal. §13 reduces per output, so this query must still see the draw.
    let (effective, outer_binding) = crate::kernel::declared_binding(m, value);

    // Cases A / B: the effective RHS is a bare `draw(Mᵢ)` — `effective` IS the
    // draw site.
    if let Some(measure) = draw_argument(m, effective) {
        return Some((measure, outer_binding, None, effective));
    }

    // Case C: the effective RHS is a built-in call whose operands reach EXACTLY
    // ONE distinct draw `draw(Mᵢ)` (literal / draw-free operands alongside are
    // fine). The field's law is the pushforward of that draw's law under the call
    // read as a function of the draw. The call need not be a recognised bijection
    // here — the driver's `pushfwd(g, Mᵢ)` lowering refuses a non-invertible `g`
    // (refuse-don't-mislower).
    if let Node::Call(c) = m.node(effective)
        && matches!(c.head, CallHead::Builtin(_))
    {
        let sites = field_draw_sites(m, effective);
        if let [site] = sites[..] {
            let measure = draw_argument(m, site)?;
            return Some((measure, outer_binding, Some(effective), site));
        }
    }
    None
}

/// Every DISTINCT `draw(…)` node the expression at `node` is a function of, in
/// first-reached order.
///
/// Walks call operands (positional AND named, under either head kind) and hops
/// through `(%ref self x)` bindings, stopping at each `draw(…)`. A draw's own measure
/// ARGUMENT is not entered: `y = draw(Normal(mu = z, …))` is a dependent product the
/// caller scores by the chain rule with `z` pinned, not a map of `z`.
///
/// Missing a draw is unsound, not merely imprecise — it would pass as a fixed operand:
/// `derive_matrix_affine` accepts `mu + L * x` whenever `mu` does not mention the map's
/// input, so a random `mu` must be caught HERE.
///
/// Does NOT descend the CALLEE expression of a `CallHead::User` head. That is safe
/// only because [`resolve_component_draw`] admits a transformed field only under a
/// `CallHead::Builtin` head. Widening that gate requires teaching this walk to enter
/// callees first.
///
/// The `path` guard makes a cyclic binding graph terminate (it then reports the
/// draws found before the cycle, and the leftover self-ref refuses downstream).
fn field_draw_sites(m: &Module, node: NodeId) -> Vec<NodeId> {
    let mut sites = Vec::new();
    let mut path = Vec::new();
    collect_draw_sites(m, node, &mut path, &mut sites);
    sites
}

/// [`field_draw_sites`]'s recursor. `path` is the chain of bindings currently
/// being expanded (the cycle guard); `sites` accumulates the distinct draws.
fn collect_draw_sites(
    m: &Module,
    node: NodeId,
    path: &mut Vec<BindingId>,
    sites: &mut Vec<NodeId>,
) {
    match m.node(node) {
        Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) => {
            if m.is_conditioned_input(*name) {
                return;
            }
            let Some(bid) = m.binding_by_name(*name) else {
                return;
            };
            if path.contains(&bid) {
                return; // cyclic definition — stop rather than recurse forever
            }
            path.push(bid);
            collect_draw_sites(m, m.declared_binding_rhs(bid), path, sites);
            path.pop();
        }
        Node::Call(c) => {
            if draw_argument(m, node).is_some() {
                if !sites.contains(&node) {
                    sites.push(node);
                }
                return;
            }
            for &arg in c.args.iter() {
                collect_draw_sites(m, arg, path, sites);
            }
            for named in c.named.iter() {
                collect_draw_sites(m, named.value, path, sites);
            }
        }
        _ => {}
    }
}

/// Build the forward map `g` for `pushfwd(g, Mᵢ)` from a transformed field's
/// `call` over its single `draw_site`, as the lambda `x -> <call with the draw
/// replaced by x>` — the surface form [`lower_pushfwd`] consumes, so the
/// `lawof(record(…))` and explicit-`pushfwd` spellings §06 declares equivalent
/// reach `crate::invert` identically.
///
/// One form suffices for every shape, from a lone unary (`sqrt(sigma2)`) to a
/// composed multi-operand map (`2.0 * sigma2 + 1.0`): `crate::invert` reads the
/// §06 case-1 registry through a single lookup that does not distinguish a bare
/// builtin from a lambda body, so `x -> sqrt(x)` and the bare `sqrt` synthesize
/// the same change of variables.
fn build_forward_map(m: &mut Module, call: NodeId, draw_site: NodeId) -> NodeId {
    let x = m.intern("x");
    let ph = m.intern("_x_");
    let mut path = Vec::new();
    let body = abstract_over_draw(m, call, draw_site, ph, &mut path);
    let body = if let Some(add) = graph::expect_call(m, body, BuiltinId::Add)
        && let [x, y] = *add.args
        && m.structural_eq(x, y)
        && matches!(m.node(x), Node::Ref(r) if r.name == ph)
    {
        let two = m.alloc(Node::Lit(Scalar::Int(2)));
        graph::call(m, BuiltinId::Mul, &[two, x])
    } else {
        body
    };
    crate::invert::wrap_functionof(m, x, ph, body)
}

/// Rebuild `node` as an expression in the lambda placeholder `ph`, replacing
/// `draw_site` with `(%ref %local ph)`. Subtrees that do not reach the draw are
/// returned unchanged (shared, not copied); a `(%ref self x)` whose binding does
/// reach the draw is INLINED, since a lambda body may not reach its input through
/// a module-level binding. Mirrors [`collect_draw_sites`]'s walk, including its
/// `path` guard: an unrelated self-ref is left in place and refused downstream by
/// `crate::invert` (it is neither the placeholder nor a literal).
fn abstract_over_draw(
    m: &mut Module,
    node: NodeId,
    draw_site: NodeId,
    ph: Symbol,
    path: &mut Vec<BindingId>,
) -> NodeId {
    if node == draw_site {
        return m.alloc(Node::Ref(Ref {
            ns: RefNs::Local,
            name: ph,
        }));
    }
    match m.node(node).clone() {
        Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) => {
            if m.is_conditioned_input(name) {
                return node;
            }
            let Some(bid) = m.binding_by_name(name) else {
                return node;
            };
            if path.contains(&bid) {
                return node;
            }
            path.push(bid);
            let rhs = m.declared_binding_rhs(bid);
            let rebuilt = abstract_over_draw(m, rhs, draw_site, ph, path);
            path.pop();
            if rebuilt == rhs { node } else { rebuilt }
        }
        Node::Call(c) => {
            let mut changed = false;
            let mut args: Vec<NodeId> = Vec::with_capacity(c.args.len());
            for &arg in c.args.iter() {
                let rebuilt = abstract_over_draw(m, arg, draw_site, ph, path);
                changed |= rebuilt != arg;
                args.push(rebuilt);
            }
            let mut named: Vec<NamedArg> = Vec::with_capacity(c.named.len());
            for entry in c.named.iter() {
                let rebuilt = abstract_over_draw(m, entry.value, draw_site, ph, path);
                changed |= rebuilt != entry.value;
                named.push(NamedArg {
                    value: rebuilt,
                    ..*entry
                });
            }
            if !changed {
                return node;
            }
            m.alloc(Node::Call(Call {
                head: c.head,
                args: args.into(),
                named: named.into(),
                inputs: c.inputs,
            }))
        }
        _ => node,
    }
}

/// Score the law of a single stochastic VALUE — the bare, non-record `lawof(x)`
/// spelling — at `v`. `None` leaves the caller's constructor refusal in force.
///
/// The query entry strips the `lawof` ([`measure_of_arg`]), so a scalar `x` reaches
/// the measure dispatcher's constructor fallthrough, which is where this is called
/// from.
///
/// §06 "Transformation and projection" declares two spellings equivalent, so both
/// lower here:
///
/// * `x = draw(M)` — §04 "Reification to measures", *Identity law*:
///   "`lawof(draw(m))` is equivalent to `m`". Score `M` at `v`; no volume element
///   enters.
/// * `y = g(x)` over one draw — §06's stochastic-node pushforward. Score
///   `pushfwd(g, M)`; a map outside the §06 case-1 registry refuses in
///   `crate::invert`.
///
/// A function of several draws needs its own marginal. Try the affine Gaussian
/// rule separately so no coupled joint reads as a map of one draw.
///
/// `M`'s own parameters must reach no draw. §04 defines `lawof(x)` as the TOTAL law
/// of `x`, so for `y ~ Normal(mu = z, sigma = 1)` with `z` latent, `lawof(y)` is the
/// MARGINAL; [`crate::marginal::conjugate_marginal_measure`] supplies it in closed
/// form and a pair with no row refuses. A fixed or parametric `mu` is not a
/// stochastic ancestor — [`measure_reaches_draw`] tests for a reachable `draw`, not
/// for a non-literal parameter, and reads the pin provenance
/// [`Module::query_pinned_rhs`] records so a pinned latent still counts
/// (`a_pinned_latent_is_not_a_fixed_parameter_bare_spelling`,
/// `bare_lawof_scored_before_a_later_query_pins_the_latent_marginalizes`).
///
/// Pin the binding `x` came from AFTER the density is built — [`build_forward_map`]
/// recovers `g` by inlining through that very binding — and only at
/// [`VariateOrigin::Point`]. Without the pin the residual `x = draw(M)` survives
/// into the conformance check.
fn lower_value_law(
    m: &mut Module,
    value: NodeId,
    v: NodeId,
    origin: VariateOrigin,
) -> Option<Result<NodeId, RefuseError>> {
    let value = if draw_argument(m, crate::kernel::declared_body(m, value)).is_none() {
        substitute_point_parent(m, value, &[])
    } else {
        value
    };
    let Some((measure, binding, transform, draw_site)) = resolve_component_draw(m, value) else {
        let (expr, _) = crate::kernel::declared_binding(m, value);
        if field_draw_sites(m, expr).len() < 2 {
            return None;
        }
        return Some(match crate::marginal::affine_normal_law(m, expr, None) {
            Some(law) => lower_measure_density(m, law, v),
            None => Err(refuse(
                expr,
                m,
                "no supported marginal for this function of multiple draws",
            )),
        });
    };
    let measure = substitute_point_parent(m, measure, &[]);
    if measure_reaches_draw(m, measure, &[]) {
        // A draw from a conditional point is its location. The output law
        // marginalizes the random input, so it needs no conditional density.
        if transform.is_none()
            && let Some(output) = point_output(m, measure)
        {
            let law = graph::call(m, BuiltinId::Lawof, &[output]);
            let scored = lower_measure_density(m, law, v);
            if scored.is_ok()
                && origin == VariateOrigin::Point
                && let Some(bid) = binding
            {
                m.pin_binding_to_query_point(bid, v);
            }
            return Some(scored);
        }
        // A TRANSFORMED value's law is the pushforward of the marginal under that map,
        // which the table's row does not return — refuse rather than score the marginal
        // at the transformed variate.
        let marginal = if transform.is_some() {
            None
        } else {
            crate::marginal::conjugate_marginal_measure(m, measure, &[])
        };
        if let Some(built) = marginal {
            let scored = built.and_then(|form| score_marginal_form(m, &form, v));
            // Pin as the ancestor-free path does: the marginal consumed this value's
            // `draw`, so the binding must not survive into the conformance check.
            if scored.is_ok()
                && origin == VariateOrigin::Point
                && let Some(bid) = binding
            {
                m.pin_binding_to_query_point(bid, v);
            }
            return Some(scored);
        }
        if transform.is_none()
            && let Some(scored) = integral::marginal(m, measure, v)
        {
            if scored.is_ok()
                && origin == VariateOrigin::Point
                && let Some(bid) = binding
            {
                m.pin_binding_to_query_point(bid, v);
            }
            return Some(scored);
        }
        return Some(Err(refuse(
            measure,
            m,
            "this value's law marginalizes over a stochastic ancestor of its own measure (§04: \
             lawof reifies the TOTAL law), and no conjugate row covers this kchain marginal",
        )));
    }
    let scored = match transform {
        None => lower_measure_density(m, measure, v),
        Some(call) => {
            // Deliberately NOT gated on the transform's inferred type. A `%deferred`
            // result type does not mean the op is unreadable as a map: `%deferred`
            // propagates OUTWARD from any operand, so `A * x + b` types as deferred
            // at the `add` — because `mul(matrix, vector)` has no type rule — while
            // `add` itself is perfectly ordinary and `crate::invert`'s affine grammar
            // inverts the whole thing correctly. Refusing on the result type cost
            // that lowering and split this spelling from the record one, which
            // reaches the same measure through `lower_record_of_draws`.
            //
            // An op that genuinely has no type rule (an unimplemented MEASURE op such
            // as `mixture`, reached here as a pseudo-transform) instead falls through
            // to `crate::invert` and is refused there as having no analytic inverse.
            // That diagnosis is imprecise — the real reason is that nothing knows it
            // is a map at all — but a merely imprecise message on an unimplemented op
            // is a far better trade than losing a correct lowering.
            let fwd = build_forward_map(m, call, draw_site);
            // A value law can integrate the fibres of a non-injective
            // map directly. Explicit pushfwd retains its bijection contract.
            if let Some(score) = conditioned_scale(m, call, draw_site, measure, v) {
                score
            } else if matches!(
                m.valueset_of(resolve_ref_chain(m, measure).0),
                Some(ValueSet::Reals)
            ) && let Some(score) = folded_scalar_image(m, fwd, measure, v)
            {
                score
            } else {
                let law = graph::call(m, BuiltinId::Pushfwd, &[fwd, measure]);
                lower_measure_density(m, law, v)
            }
        }
    };
    if scored.is_ok()
        && origin == VariateOrigin::Point
        && let Some(bid) = binding
    {
        m.pin_binding_to_query_point(bid, v);
    }
    Some(scored)
}

// A boundary scale whose domain includes zero gives a common reference
// with one atom at zero. At other scales the continuous part contributes
// only away from that atom.
fn conditioned_scale(
    m: &mut Module,
    call: NodeId,
    draw: NodeId,
    base: NodeId,
    v: NodeId,
) -> Option<Result<NodeId, RefuseError>> {
    let [x, y] = *graph::expect_call(m, call, BuiltinId::Mul)?.args else {
        return None;
    };
    let scale = if crate::kernel::declared_body(m, x) == draw {
        y
    } else if crate::kernel::declared_body(m, y) == draw {
        x
    } else {
        return None;
    };
    let Node::Ref(r) = m.node(scale) else {
        return None;
    };
    let base = resolve_ref_chain(m, base).0;
    if !m.is_conditioned_input(r.name) || !is_atomless_scalar_leaf(m, base) {
        return None;
    }
    match m
        .valueset_of(scale)
        .or_else(|| m.valueset_of(resolve_ref(m, scale).0))?
    {
        ValueSet::Integers | ValueSet::NonNegIntegers | ValueSet::Reals | ValueSet::NonNegReals => {
        }
        ValueSet::Interval(a, b) if *a <= 0. && 0. <= *b => {}
        _ => return None,
    }
    Some((|| {
        let zero = m.alloc(Node::Lit(Scalar::Real(0.)));
        let one = m.alloc(Node::Lit(Scalar::Real(1.)));
        let scale = graph::call(m, BuiltinId::Real, &[scale]);
        let collapsed = graph::call(m, BuiltinId::Iszero, &[scale]);
        let divisor = graph::call(m, BuiltinId::Ifelse, &[collapsed, one, scale]);
        let preimage = graph::call(m, BuiltinId::Divide, &[v, divisor]);
        let score =
            lower_measure_density_in_reference(m, base, preimage, VariateOrigin::Other, &[0.])?;
        let magnitude = graph::call(m, BuiltinId::Abs, &[divisor]);
        let correction = graph::call(m, BuiltinId::Log, &[magnitude]);
        let diffuse = graph::call(m, BuiltinId::Sub, &[score, correction]);
        let hit = graph::call(m, BuiltinId::Iszero, &[v]);
        let point = gate_density(m, hit, zero);
        Ok(graph::call(
            m,
            BuiltinId::Ifelse,
            &[collapsed, point, diffuse],
        ))
    })())
}

// If a product directly returns a random input in one field, that field
// carries its draw. The other fields are conditional on that same draw.
pub(crate) fn point_output(m: &mut Module, measure: NodeId) -> Option<NodeId> {
    let measure = resolve_ref_chain(m, measure).0;
    let body = crate::kernel::reduce_kernel_application(m, measure).unwrap_or(measure);
    if let Some(atom) = point_mass_atom(m, body) {
        return measure_reaches_draw(m, atom, &[]).then_some(atom);
    }
    let Node::Call(mut product) = m.node(body).clone() else {
        return None;
    };
    if !matches!(
        product.head.builtin(),
        Some(BuiltinId::Record | BuiltinId::Vector)
    ) {
        return None;
    }
    let mut carried = false;
    for field in product
        .args
        .iter_mut()
        .chain(product.named.iter_mut().map(|f| &mut f.value))
    {
        if let Some(law) = draw_argument(m, crate::kernel::declared_body(m, *field))
            && let Some(atom) = point_mass_atom(m, law)
            && resolve_component_draw(m, atom).is_some()
            && measure_reaches_draw(m, atom, &[])
        {
            *field = atom;
            carried = true;
        }
    }
    carried.then(|| m.alloc(Node::Call(product)))
}

/// A latent drawn from a conditional point is its location. Substitute
/// that expression before asking which stochastic ancestor to integrate.
fn substitute_point_parent(m: &mut Module, measure: NodeId, observed: &[NodeId]) -> NodeId {
    let mut replacements = Vec::new();
    for ancestor in measure_stochastic_ancestors(m, measure, observed) {
        if let Some(name) = ancestor.name
            && !replacements.iter().any(|&(n, _)| n == name)
            && let Some(atom) = applied_point(m, ancestor.prior)
            && measure_reaches_draw(m, atom, &[])
        {
            replacements.push((name, atom));
        }
    }
    substitute_siblings(m, measure, &replacements)
}

/// Does the measure expression at `node` reach a `draw` — i.e. is its law
/// parameterized by a value that is itself random, so that [`lower_value_law`]
/// would have to marginalize?
///
/// A binding an earlier query pinned counts as a draw
/// ([`Module::declared_binding_rhs`]).
/// Pinning rewrites `z = draw(Normal(0, 1))` to `z = 0.3`, after which nothing in the
/// binding tells it from a fixed `mu = elementof(reals)` — so `y ~ Normal(mu = z,
/// sigma = 1)` scored by a LATER query emitted `p(y | z = 0.3)` where §04 asks for
/// y's marginal. Only the provenance makes that decidable; no local shape check can.
///
/// `exempt` lists draw sites the CALLER accounts for itself — the sibling fields of a
/// record product, whose dependence [`lower_record_of_draws`] already scores by the
/// chain rule with the sibling pinned. Every other caller passes `&[]`. An exempt
/// draw is not descended into, for [`field_draw_sites`]'s reason: its own parameters
/// are checked when that component is walked in its turn.
///
/// Deliberately NOT [`field_draw_sites`]: this walk stops at a `lawof(…)` ARGUMENT.
/// §04 "Reification to measures", *Phase of the reified law*: "`lawof` absorbs
/// stochasticity into the reified law rather than propagating it outward." So in
/// `y = draw(pushfwd(exp, lawof(z)))` the base consumes `z`'s LAW, `z` is no ancestor
/// of `y`, and walking into `lawof(z)` would refuse an honest LogNormal.
///
/// The skip is safe only because [`marginalize_or_refuse_stochastic_law`] guards the
/// `lawof` strip sites. `lawof`'s argument reaches this walk again only when it is a
/// VALUE; for a measure EXPRESSION `lower_lawof` unwraps it, `build_density_term`
/// succeeds, and this function is never entered — which silently emitted the
/// conditional for `lawof(Normal(mu = a, …))` at a later-pinned latent `a`.
///
/// Reified callables are fixed (§04). A nested likelihood's kernel binds its
/// own inputs and observations. Walk the supplied point and the application
/// arguments, since either can still contain a free draw.
pub(crate) fn measure_reaches_draw(m: &Module, node: NodeId, exempt: &[NodeId]) -> bool {
    // Reachability depends only on the node while the query boundary is fixed.
    // The ancestor list used by marginalization also counts repeated occurrences.
    let mut seen = std::collections::HashSet::new();
    let mut pending = vec![node];
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        match m.node(id) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => {
                if !m.is_conditioned_input(*name)
                    && let Some(binding) = m.binding_by_name(*name)
                {
                    pending.push(m.declared_binding_rhs(binding));
                }
            }
            Node::Call(call) => {
                if draw_argument(m, id).is_some() {
                    if !exempt.contains(&id) {
                        return true;
                    }
                } else if !matches!(
                    call.head.builtin(),
                    Some(
                        BuiltinId::Lawof
                            | BuiltinId::Kernelof
                            | BuiltinId::Functionof
                            | BuiltinId::Fn
                    )
                ) {
                    pending.extend(
                        call.args
                            .iter()
                            .chain(call.named.iter().map(|arg| &arg.value)),
                    );
                }
            }
            _ => {}
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Combinator rules (Task 4)
// ---------------------------------------------------------------------------

/// Is `w_node` a **variate-dependent** weight — i.e. a function of the variate
/// rather than a constant/scalar (spec §06, "Density of composed measures":
/// `log densityof(weighted(w, M), x) = log w(x) + log densityof(M, x)`, where `w`
/// is a constant OR a function of the variate)?
///
/// The scalar/constant case lowers correctly with the weight node AS-IS (`log w`
/// / `lw`). A function-valued weight does NOT: it must be APPLIED to the variate
/// (`log w(v)` / `lw(v)`) before scoring. Emitting `log(w)` / `add(w, …)` on a
/// function object is a silent mislowering — and it *passes* `is_flatpdl` (the
/// weight is `Function`/`Kernel`-typed, not measure-typed), so the conformance
/// gate would not catch it. We therefore detect the function-valued case here so
/// [`lower_weighted`] / [`lower_logweighted`] apply the weight at the variate
/// (`build_user_call(m, w_node, v)`) rather than lowering it as a scalar.
///
/// Two surface shapes both reach us (dump-verified):
/// * inline `functionof(…)` / `kernelof(…)` reification — a builtin call whose
///   head is `functionof`/`kernelof` (carrying `inputs = Some(..)`);
/// * a reified callable bound by name — `(%ref self f)` whose inferred type is
///   `Type::Function` / `Type::Kernel`.
///
/// We catch both: resolve the alias chain and test the reification head, and test
/// the inferred type of the (original) weight node. Either positive ⇒ refuse.
pub(crate) fn weight_is_variate_dependent(m: &Module, w_node: NodeId) -> bool {
    // Inferred type of the weight (catches the bound-by-name `(%ref self f)` form,
    // whose call head we never see): a reified callable types to Function/Kernel,
    // a constant/scalar weight does not.
    if matches!(
        m.type_of(w_node),
        Some(Type::Function { .. }) | Some(Type::Kernel { .. })
    ) {
        return true;
    }
    // Reification head (catches an inline `functionof(…)`/`kernelof(…)` weight even
    // if inference left its type `%deferred`); resolve the alias chain so a named
    // reification is seen by its constructor.
    let (resolved, _) = resolve_ref(m, w_node);
    if matches!(
        builtin_op(m, resolved),
        Some(BuiltinId::Functionof | BuiltinId::Kernelof)
    ) {
        return true;
    }
    if matches!(
        m.type_of(resolved),
        Some(Type::Function { .. }) | Some(Type::Kernel { .. })
    ) {
        return true;
    }
    false
}

/// `logdensityof(weighted(w, M), v)` = `log w(v) + logdensityof(M, v)`, where `w`
/// is a constant/scalar OR a function of the variate (§06 "Density of composed measures").
/// A constant/scalar
/// weight is used as-is (`log(w) + density`); a variate-dependent (function)
/// weight is **applied at the variate** per §06 "Weight arity" — see
/// [`build_callback_call`].
fn lower_weighted(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    atoms: &[f64],
) -> Result<NodeId, RefuseError> {
    let (w_node, m_inner) = {
        let c = graph::expect_call(m, node, BuiltinId::Weighted)
            .ok_or_else(|| refuse(node, m, "expected weighted"))?;
        if c.args.len() < 2 {
            return Err(refuse(node, m, "weighted expects a weight and a measure"));
        }
        (c.args[0], c.args[1])
    };
    let parameters = crate::extras::bind_extras(m, node, w_node, 2, 1)?;
    let base_density =
        lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
    let (gate, inner_density, point) = split_support_gate(m, m_inner, v, base_density);
    // log w + density; a variate-dependent (function) weight is applied at v: log w(v).
    let w_scored = if !parameters.is_empty() || weight_is_variate_dependent(m, w_node) {
        let applied = build_callback_call(m, w_node, point, &parameters)?;
        crate::canon::inline_expression(m, applied)
    } else {
        w_node
    };
    let stable_log = match static_real(m, w_scored) {
        Some(0.) => return Ok(zero_log_density(m, base_density)),
        Some(w) if (w as f32).is_normal() => None,
        _ => match crate::canon::folded_weight(m, w_scored) {
            Some(crate::canon::FoldedWeight::Zero) => return Ok(zero_log_density(m, base_density)),
            Some(crate::canon::FoldedWeight::Log(log)) => Some(log),
            None if w_scored == w_node => linked_log_weight(m, w_scored),
            None => None,
        },
    };
    // In a fixed-atom mixture, an absent component contributes zero for every
    // weight. Keep this guard within that proven reference: a density comparison
    // would introduce an implicit breakpoint in ordinary numerical normalizers.
    // The component is absent where its whole base density is −∞, its support
    // gate included, so the comparison reads the density before the gate is peeled.
    let positive = static_real(m, w_scored).is_some_and(|w| w > 0.0 && w.is_finite())
        || matches!(m.valueset_of(w_scored), Some(ValueSet::PosReals));
    let safe_weight = if atoms.is_empty() || positive {
        w_scored
    } else {
        let inf = m.intern("inf");
        let inf = m.alloc(Node::Const(inf));
        let neg_inf = graph::call(m, BuiltinId::Neg, &[inf]);
        let absent = graph::call(m, BuiltinId::Le, &[base_density, neg_inf]);
        let absent = if weight_is_variate_dependent(m, w_node) {
            absent
        } else {
            // A scalar NaN is invalid even away from the atom.
            let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
            let valid = graph::call(m, BuiltinId::Ge, &[w_scored, zero]);
            graph::call(m, BuiltinId::Land, &[absent, valid])
        };
        let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
        graph::call(m, BuiltinId::Ifelse, &[absent, one, w_scored])
    };
    let log_w = stable_log.unwrap_or_else(|| graph::call(m, BuiltinId::Log, &[safe_weight]));
    let density = graph::call(m, BuiltinId::Add, &[log_w, inner_density]);
    Ok(match gate {
        Some(cond) => gate_density(m, cond, density),
        None => density,
    })
}

/// The base density's support gate, peeled so a weight applies inside it.
///
/// §06 gives `weighted(f, M)` the density `f(x)` times `M`'s density, and `M`'s
/// density is zero outside its support, so the product is zero there whatever `f`
/// is: `f` need only be defined on the support. Adding `log f(x)` to a gated −∞
/// evaluates `f` at the excluded point, and a NaN there (a square root of a negative
/// Källén function below threshold, say) turns `NaN + (−∞)` into NaN. So when the
/// base density is a [`gate_density`], the weight is evaluated at the
/// [`gate_point`] and the sum is gated by the same condition.
///
/// Returns the gate condition (`None` for an ungated base), the density inside the
/// gate, and the point the weight is applied at.
fn split_support_gate(
    m: &mut Module,
    base: NodeId,
    v: NodeId,
    density: NodeId,
) -> (Option<NodeId>, NodeId, NodeId) {
    let Some(c) = graph::expect_call(m, density, BuiltinId::Ifelse) else {
        return (None, density, v);
    };
    let [cond, inside, outside] = c.args[..] else {
        return (None, density, v);
    };
    let is_neg_inf = graph::expect_call(m, outside, BuiltinId::Neg).is_some_and(
        |n| matches!(n.args[..], [x] if m.const_ref(x) == Some(ConstRef::Builtin(BuiltinId::Inf))),
    );
    if !is_neg_inf {
        return (None, density, v);
    }
    let witness = support_witness_point(m, base, v);
    let point = match witness.and_then(|w| record_gate_point(m, cond, v, w)) {
        Some(point) => point,
        None => gate_point(m, cond, v, witness),
    };
    (Some(cond), inside, point)
}

/// [`gate_point`] for a record variate, field by field, so the point stays a record
/// literal that a several-input weight splats over (§04 "Calling conventions").
/// `None` unless `witness` is a record literal whose every field `v` has.
fn record_gate_point(m: &mut Module, cond: NodeId, v: NodeId, witness: NodeId) -> Option<NodeId> {
    let fields: Vec<(Symbol, NodeId)> = graph::expect_call(m, witness, BuiltinId::Record)?
        .named
        .iter()
        .map(|field| (field.name, field.value))
        .collect();
    let mut gated = Vec::with_capacity(fields.len());
    for (name, w) in fields {
        let value = crate::kernel::record_field(m, v, name)?;
        gated.push((name, graph::call(m, BuiltinId::Ifelse, &[cond, value, w])));
    }
    Some(build_record(m, &gated))
}

/// `logdensityof(logweighted(ℓ, M), v)` = `ℓ(v) + logdensityof(M, v)`, where `ℓ`
/// is a constant/scalar OR a function of the variate (§06 "Density of composed measures").
/// The log-weight is
/// already in log space, so there is no outer `log`: a constant/scalar `ℓ` is used
/// as-is, and a variate-dependent (function) log-weight is **applied at the
/// variate** per §06 "Weight arity" — see [`build_callback_call`].
fn lower_logweighted(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    atoms: &[f64],
) -> Result<NodeId, RefuseError> {
    let (lw_node, m_inner) = {
        let c = graph::expect_call(m, node, BuiltinId::Logweighted)
            .ok_or_else(|| refuse(node, m, "expected logweighted"))?;
        if c.args.len() < 2 {
            return Err(refuse(
                node,
                m,
                "logweighted expects a log-weight and a measure",
            ));
        }
        (c.args[0], c.args[1])
    };
    let parameters = crate::extras::bind_extras(m, node, lw_node, 2, 1)?;
    let inner_density =
        lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
    if folded_real(m, lw_node) == Some(f64::NEG_INFINITY) {
        return Ok(zero_log_density(m, inner_density));
    }
    let (gate, inner_density, point) = split_support_gate(m, m_inner, v, inner_density);
    let lw_scored = if !parameters.is_empty() || weight_is_variate_dependent(m, lw_node) {
        let applied = build_callback_call(m, lw_node, point, &parameters)?;
        crate::canon::inline_expression(m, applied)
    } else {
        lw_node
    };
    let density = graph::call(m, BuiltinId::Add, &[lw_scored, inner_density]);
    Ok(match gate {
        Some(cond) => gate_density(m, cond, density),
        None => density,
    })
}

/// Apply a callback with its variate and the bound additional arguments intact.
/// Naming a unary input prevents ordinary record/table auto-splatting.
pub(crate) fn build_callback_call(
    m: &mut Module,
    callback: NodeId,
    value: NodeId,
    parameters: &[NodeId],
) -> Result<NodeId, RefuseError> {
    crate::extras::apply_callback(m, callback, value, parameters)
}

/// A symbolic variate and the instantiated weight expression. This view feeds
/// closed-form recognizers without creating a callable that captures `parameter`.
fn weight_function_body(
    m: &mut Module,
    weight: NodeId,
    parameters: &[NodeId],
) -> Option<(NodeId, Ref)> {
    let function = crate::kernel::resolve_reified(m, weight)?;
    let ([(_, variate), rest @ ..], true) = (
        function.inputs.as_slice(),
        parameters.is_empty() || !function.auto,
    ) else {
        return None;
    };
    if rest.len() != parameters.len() {
        return None;
    }
    // Substitute a distinct coordinate through the ancestor DAG. Merely reading
    // the body misses aliases of its input and confuses supplied arguments with
    // that input when they reference the same ambient binding.
    let coordinate = Ref {
        ns: RefNs::Local,
        name: m.intern(&format!("%weight_variate_{}", m.node_count())),
    };
    let point = m.alloc(Node::Ref(coordinate));
    let mut bound = vec![(*variate, point)];
    bound.extend(
        rest.iter()
            .zip(parameters)
            .map(|((_, input), parameter)| (*input, *parameter)),
    );
    let body = crate::kernel::substitute_admitted(
        m,
        function.body,
        &bound,
        crate::kernel::Substitute::All,
        false,
    );
    Some((body, coordinate))
}

// These operations keep the reference and all declared locations,
// even if the resulting density is zero there.
fn reference_base(call: &Call) -> Option<NodeId> {
    let i = match call.head.builtin()? {
        BuiltinId::Weighted | BuiltinId::Logweighted | BuiltinId::Tilt | BuiltinId::Bayesupdate => {
            1
        }
        BuiltinId::Normalize | BuiltinId::Truncate | BuiltinId::Draw | BuiltinId::Lawof => 0,
        _ => return None,
    };
    call.args.get(i).copied()
}

// Cuts can prove that supports are disjoint. Only the reference sets
// determine whether two densities add or take a common limit.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RegionKind {
    Support,
    Reference,
}

// The overlap test is a proof about both references. A dimension
// difference alone says nothing about a corner or a gap.
#[derive(Clone)]
enum Region {
    Empty,
    Point(Option<f64>),
    Union(Vec<Self>),
    Box(Vec<(f64, f64)>),
    // A coordinate projection can prove a null intersection, but it
    // does not imply the image fills its bounding box.
    Projections(Projections),
    Sum {
        n: usize,
        total: f64,
        offset: f64,
        range: (f64, f64),
    },
    Matrix(MatrixShape, usize),
    Product(Vec<(Option<Symbol>, Self)>),
    Counting,
    Unknown,
}

#[derive(Clone)]
struct Projections {
    axes: Vec<(f64, f64)>,
    // Retain the terms of a fixed total until the exact comparison.
    total: Option<Vec<f64>>,
}

impl Projections {
    // At an extreme of the sum all coordinates are fixed, even when
    // every pair of projected intervals overlaps in its interior.
    fn overlap(&self, other: &Self, closed: bool) -> Option<bool> {
        if self.axes.len() != other.axes.len() {
            return None;
        }
        let axes = || {
            self.axes
                .iter()
                .zip(&other.axes)
                .map(|(&(a, b), &(c, d))| (a.max(c), b.min(d)))
        };
        if axes().any(|(l, h)| l > h || (!closed && l == h)) {
            return Some(false);
        }
        let outside = |x: f64| x > 0. || (!closed && x == 0.);
        for total in [&self.total, &other.total].into_iter().flatten() {
            let lo = axes().map(|(l, _)| l).chain(total.iter().map(|x| -*x));
            let hi = axes().map(|(_, h)| -h).chain(total.iter().copied());
            if outside(bound_difference(lo, 0.)?) || outside(bound_difference(hi, 0.)?) {
                return Some(false);
            }
        }
        Some(true)
    }
}

#[derive(Clone, Copy)]
enum MatrixShape {
    Symmetric,
    SymmetricUnitDiagonal,
    LowerUnitRows,
}

// For these smooth charts, a drop in any projection's dimension
// cuts out a null set. Counting varying axes detects a lost marginal
// even when the two supports have the same dimension.
#[derive(Default)]
struct Dimensions {
    whole: usize,
    varying_axes: usize,
    sum: bool,
    // Ranks of the strict upper triangle and of X - transpose(X).
    matrix: Option<[usize; 2]>,
}

impl Dimensions {
    fn loses_dimension(&self, other: &Self) -> bool {
        self.whole > other.whole
            || self.varying_axes > other.varying_axes
            || self.sum && !other.sum
            || self
                .matrix
                .zip(other.matrix)
                .is_some_and(|(a, b)| a.into_iter().zip(b).any(|(x, y)| x > y))
    }
}

// Compare a sum of bounds to the constraint without rounding a thin slice
// to one point. FastTwoSum keeps each residual below the leading part.
fn bound_difference(terms: impl Iterator<Item = f64>, total: f64) -> Option<f64> {
    if !total.is_finite() {
        return None;
    }
    let mut parts = vec![-total];
    for mut x in terms {
        if x.is_infinite() {
            return Some(x);
        }
        let mut n = 0;
        for i in 0..parts.len() {
            let mut y = parts[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let sum = x + y;
            if !sum.is_finite() {
                return None;
            }
            let residual = y - (sum - x);
            if residual != 0. {
                parts[n] = residual;
                n += 1;
            }
            x = sum;
        }
        parts.truncate(n);
        if x != 0. {
            parts.push(x);
        }
    }
    Some(parts.last().copied().unwrap_or(0.))
}

impl Region {
    fn from_set(set: &ValueSet) -> Self {
        use ValueSet as V;
        match set {
            V::Reals => Self::Box(vec![(f64::NEG_INFINITY, f64::INFINITY)]),
            V::UnitInterval => Self::Box(vec![(0., 1.)]),
            V::Interval(lo, hi) if lo < hi => Self::Box(vec![(*lo, *hi)]),
            V::StdSimplex(Dim::Static(n)) => Self::Sum {
                n: *n as usize,
                total: 1.,
                offset: 0.,
                range: (0., f64::INFINITY),
            },
            V::ZeroSum(Dim::Static(n)) => Self::Sum {
                n: *n as usize,
                total: 0.,
                offset: 0.,
                range: (f64::NEG_INFINITY, f64::INFINITY),
            },
            V::CartPow(elem, Dim::Static(n)) => {
                let part = Self::from_set(elem);
                Self::Product(vec![(None, part); *n as usize])
            }
            V::CartProd(parts) => {
                Self::Product(parts.iter().map(|p| (None, Self::from_set(p))).collect())
            }
            V::RecordSet(parts) => Self::Product(
                parts
                    .iter()
                    .map(|(k, p)| (Some(*k), Self::from_set(p)))
                    .collect(),
            ),
            _ => Self::Unknown,
        }
    }

    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        match self {
            Self::Box(v) => Some(v.clone()),
            Self::Union(parts) => {
                let mut diffuse = parts.iter().filter(|p| !matches!(p, Self::Point(_)));
                let b = diffuse.next()?.bounds()?;
                diffuse
                    .all(|p| p.bounds().as_ref() == Some(&b))
                    .then_some(b)
            }
            Self::Product(parts) => {
                let mut out = Vec::new();
                for (_, p) in parts {
                    out.extend(p.bounds()?);
                }
                Some(out)
            }
            _ => None,
        }
    }

    // A type can widen a computed interval to reals. Only the written
    // endpoints prove where the reference starts and ends.
    fn written_box(m: &Module, id: NodeId) -> Option<Vec<(f64, f64)>> {
        let id = resolve_ref(m, id).0;
        match m.const_ref(id) {
            Some(ConstRef::Builtin(BuiltinId::Unitinterval)) => return Some(vec![(0., 1.)]),
            Some(ConstRef::Builtin(BuiltinId::Reals)) => {
                return Some(vec![(f64::NEG_INFINITY, f64::INFINITY)]);
            }
            _ => {}
        }
        let Node::Call(call) = m.node(id) else {
            return None;
        };
        match (call.head.builtin()?, call.args.as_ref()) {
            (BuiltinId::Interval, [a, b]) => {
                let (l, h) = (static_real(m, *a)?, static_real(m, *b)?);
                (l < h).then_some(vec![(l, h)])
            }
            (BuiltinId::Cartpow, [set, n]) => {
                let Node::Lit(Scalar::Int(n)) = m.node(resolve_ref(m, *n).0) else {
                    return None;
                };
                Some(Self::written_box(m, *set)?.repeat(usize::try_from(*n).ok()?))
            }
            (BuiltinId::Cartprod, parts) if call.named.is_empty() => {
                let mut out = Vec::new();
                for &p in parts {
                    out.extend(Self::written_box(m, p)?);
                }
                Some(out)
            }
            _ => None,
        }
    }

    fn unknown_bounds(m: &Module, set: NodeId) -> bool {
        let Node::Call(call) = m.node(resolve_ref(m, set).0) else {
            return false;
        };
        match call.head.builtin() {
            Some(BuiltinId::Interval) => call.args.iter().any(|&a| static_real(m, a).is_none()),
            Some(BuiltinId::Cartprod | BuiltinId::Cartpow) => call
                .args
                .iter()
                .copied()
                .chain(call.named.iter().map(|a| a.value))
                .any(|a| Self::unknown_bounds(m, a)),
            _ => false,
        }
    }

    // A cut on a sum intersects each region, never the hull of their union.
    fn restrict(self, cut: &[(f64, f64)]) -> Self {
        if matches!(self, Self::Empty)
            || matches!(self, Self::Sum { .. }) && self.meets_box(cut) == Some(false)
        {
            return Self::Empty;
        }
        if let Self::Union(parts) = self {
            return Self::Union(parts.into_iter().map(|p| p.restrict(cut)).collect());
        }
        if let Self::Sum {
            n,
            total,
            offset,
            range,
        } = self
            && n == cut.len()
            && let Some(&(lo, hi)) = cut.first()
            && cut.iter().all(|&b| b == (lo, hi))
        {
            return Self::Sum {
                n,
                total,
                offset,
                range: (range.0.max(lo), range.1.min(hi)),
            };
        }
        let Some(mut bounds) = self.bounds() else {
            return Self::Unknown;
        };
        if bounds.len() != cut.len() {
            return Self::Unknown;
        }
        for ((l, h), &(a, b)) in bounds.iter_mut().zip(cut) {
            *l = l.max(a);
            *h = h.min(b);
            if *l >= *h {
                return Self::Empty;
            }
        }
        Self::Box(bounds)
    }

    fn of(m: &mut Module, id: NodeId, kind: RegionKind) -> Self {
        let id = resolve_ref(m, id).0;
        let Node::Call(call) = m.node(id).clone() else {
            return Self::Unknown;
        };
        let args = &call.args;
        let Some(op) = call.head.builtin() else {
            return Self::Unknown;
        };
        if kind == RegionKind::Support && op == BuiltinId::Truncate && args.len() == 2 {
            let Some(cut) = Self::written_box(m, args[1]) else {
                return Self::Unknown;
            };
            return Self::of(m, args[0], kind).restrict(&cut);
        }
        if op == BuiltinId::Superpose {
            return Self::Union(args.iter().map(|&a| Self::of(m, a, kind)).collect());
        }
        if op == BuiltinId::Dirac {
            return Self::Point(args.first().and_then(|&v| static_real(m, v)));
        }
        if matches!(op, BuiltinId::Lebesgue | BuiltinId::Dist(DistId::Uniform))
            && let Some(&set) = args.first()
            && Self::unknown_bounds(m, set)
        {
            return Self::Unknown;
        }
        if let Some(base) = reference_base(&call) {
            return Self::of(m, base, kind);
        }
        match op {
            BuiltinId::Relabel => {
                let base = Self::of(m, args[0], kind);
                if let Self::Product(mut parts) = base {
                    let Some(names) = string_literal_vector(m, resolve_ref(m, args[1]).0) else {
                        return Self::Unknown;
                    };
                    if names.len() != parts.len() {
                        return Self::Unknown;
                    }
                    for ((key, _), name) in parts.iter_mut().zip(names) {
                        *key = m.symbol(&name);
                    }
                    return Self::Product(parts);
                }
                return base;
            }
            BuiltinId::Joint | BuiltinId::Record => {
                let mut parts = Vec::new();
                for &p in args.iter() {
                    parts.push((None, Self::of(m, p, kind)));
                }
                for a in &call.named {
                    parts.push((Some(a.name), Self::of(m, a.value, kind)));
                }
                return Self::Product(parts);
            }
            BuiltinId::Iid => {
                if let Some(n) = iid_static_size(m, id) {
                    return Self::Product(vec![(None, Self::of(m, args[0], kind)); n]);
                }
            }
            BuiltinId::Dist(
                d @ (DistId::LKJ | DistId::LKJCholesky | DistId::Wishart | DistId::InverseWishart),
            ) => {
                if let (Type::Array { shape, .. }, _) = measure_domain_and_support(m, id)
                    && let [Dim::Static(n), Dim::Static(k)] = shape.as_ref()
                    && n == k
                {
                    let shape = match d {
                        DistId::LKJ => MatrixShape::SymmetricUnitDiagonal,
                        DistId::LKJCholesky => MatrixShape::LowerUnitRows,
                        _ => MatrixShape::Symmetric,
                    };
                    return Self::Matrix(shape, *n as usize);
                }
            }
            BuiltinId::Pushfwd => {
                if let Some(p) = recognize_get_projection(m, args[0]) {
                    let Some(parts) = flatppl_infer::projection::retained(m, args[1], &p) else {
                        return Self::Unknown;
                    };
                    return Self::Product(
                        parts
                            .into_iter()
                            .map(|(k, f)| (k, Self::of(m, f, kind)))
                            .collect(),
                    );
                }
                let base = Self::of(m, args[1], kind);
                if let Some(image) = base.translated_image(m, args[0]) {
                    return image;
                }
                let f = match measure_domain_and_support(m, args[1]).0 {
                    Type::Scalar(_) => args[0],
                    _ => match crate::invert::component_map(m, args[0]) {
                        Some(f) => f,
                        None => return Self::Unknown,
                    },
                };
                if let Some(mut bounds) = base.bounds() {
                    if bounds
                        .iter()
                        .all(|&(a, b)| a == f64::NEG_INFINITY && b == f64::INFINITY)
                        && crate::invert::fixed_affine(m, f).is_some()
                    {
                        return Self::Box(bounds);
                    }
                    for (a, b) in &mut bounds {
                        let mut ends = [*a, *b];
                        if crate::invert::map_locations(m, f, &mut ends).is_none() {
                            return Self::Unknown;
                        }
                        *a = ends[0].min(ends[1]);
                        *b = ends[0].max(ends[1]);
                    }
                    return Self::Box(bounds);
                }
                if let Self::Sum {
                    n,
                    total,
                    offset,
                    range: (a, b),
                } = base
                {
                    if m.const_ref(f) == Some(ConstRef::Builtin(BuiltinId::Neg)) {
                        return Self::Sum {
                            n,
                            total: -total,
                            offset: -offset,
                            range: (-b, -a),
                        };
                    }
                    if offset == 0.
                        && total.abs() <= 1.
                        && matches!(total, -1. | 0. | 1.)
                        && let Some((scale, shift)) = crate::invert::fixed_affine(m, args[0])
                    {
                        let (lo, hi) = (scale * a + shift, scale * b + shift);
                        return Self::Sum {
                            n,
                            total: scale * total,
                            offset: shift,
                            range: (lo.min(hi), lo.max(hi)),
                        };
                    }
                }
                return Self::Unknown;
            }
            BuiltinId::Locscale => {
                let base = Self::of(m, args[0], kind);
                return static_real(m, args[2])
                    .and_then(|scale| base.affine_projections(m, args[1], scale, 1.))
                    .unwrap_or(Self::Unknown);
            }
            _ => {}
        }
        let (domain, support) = measure_domain_and_support(m, id);
        if reference_measure(&domain) == Some(Reference::Counting) {
            return Self::Counting;
        }
        // Scalar continuous distributions have Lebesgue(reals) as
        // their reference. Uniform instead declares its own set.
        if kind == RegionKind::Reference
            && matches!(domain, Type::Scalar(ScalarType::Real))
            && matches!(op, BuiltinId::Dist(d) if d != DistId::Uniform)
        {
            return Self::from_set(&ValueSet::Reals);
        }
        Self::from_set(&support)
    }

    // Only use coordinates that vary diffusely.
    fn projections(&self) -> Option<Projections> {
        match self {
            Self::Projections(p) => Some(p.clone()),
            Self::Sum {
                n,
                total,
                offset,
                range,
            } if *n > 1 => {
                let mut terms = vec![*total];
                if *offset != 0. {
                    terms.extend(std::iter::repeat_n(*offset, *n));
                }
                Some(Projections {
                    axes: vec![*range; *n],
                    total: Some(terms),
                })
            }
            _ => Some(Projections {
                axes: self.bounds()?,
                total: None,
            }),
        }
    }

    // A vector translation changes the coordinate bounds separately.
    // Its sum constraint transforms just as for locscale.
    fn translated_image(&self, m: &Module, f: NodeId) -> Option<Self> {
        use flatppl_infer::AffineStep::*;
        let map = crate::kernel::resolve_reified(m, f)?;
        let [(_, input)] = *map.inputs.as_slice() else {
            return None;
        };
        let steps = flatppl_infer::uniform_affine_steps(
            m,
            map.body,
            &|n| resolve_ref(m, n).0,
            &|n| is_ref_to(m, n, input),
            &|n| references_ref(m, n, input),
            &|n| static_real(m, n).is_some(),
        )?;
        let (&step, inner) = steps.split_first()?;
        let (scale, offset) = crate::invert::affine_coefficients(m, inner)?;
        let (shift, scale, sign) = match step {
            Add(b) => (b, scale, 1.),
            Sub(b) => (b, scale, -1.),
            RSub(b) => (b, -scale, 1.),
            _ => return None,
        };
        if offset != 0. || static_real(m, shift).is_some() {
            return None;
        }
        self.affine_projections(m, shift, scale, sign)
    }

    fn affine_projections(&self, m: &Module, shift: NodeId, scale: f64, sign: f64) -> Option<Self> {
        if scale == 0. || !scale.is_finite() {
            return None;
        }
        let mut p = self.projections()?;
        if let Some(total) = &mut p.total {
            for x in total {
                *x *= scale;
            }
        }
        let shift = resolve_ref(m, shift).0;
        let offsets = graph::expect_call(m, shift, BuiltinId::Vector);
        for (i, (lo, hi)) in p.axes.iter_mut().enumerate() {
            let at = if let Some(v) = offsets {
                *v.args.get(i)?
            } else {
                shift
            };
            let b = sign * static_real(m, at)?;
            if let Some(total) = &mut p.total {
                total.push(b);
            }
            let (x, y) = (scale * *lo + b, scale * *hi + b);
            if x == y || x.is_nan() || y.is_nan() {
                return None;
            }
            (*lo, *hi) = (x.min(y), x.max(y));
        }
        Some(if p.total.is_some() {
            Self::Projections(p)
        } else {
            Self::Box(p.axes)
        })
    }

    // Some(true) proves disagreement, Some(false) proves a null overlap.
    // Unknown bounds or an unrecognised chart supply neither proof.
    fn meets_box(&self, bounds: &[(f64, f64)]) -> Option<bool> {
        self.intersects_box(bounds, false)
    }

    fn intersects_box(&self, bounds: &[(f64, f64)], closed: bool) -> Option<bool> {
        match self {
            Self::Projections(p) => p.overlap(
                &Projections {
                    axes: bounds.to_vec(),
                    total: None,
                },
                closed,
            ),
            Self::Sum {
                n,
                total,
                offset,
                range,
            } if *n == bounds.len() && *n > 0 => {
                for &(a, b) in bounds {
                    let l = a.max(range.0);
                    let h = b.min(range.1);
                    if l > h || (l == h && *n > 1 && !closed) {
                        return Some(false);
                    }
                }
                // Compare sum(bounds) - n*offset with scale*total without
                // rounding either the shifted plane or an inverse image.
                let lo = bound_difference(
                    bounds.iter().flat_map(|(a, _)| [a.max(range.0), -*offset]),
                    *total,
                )?;
                let hi = bound_difference(
                    bounds.iter().flat_map(|(_, b)| [b.min(range.1), -*offset]),
                    *total,
                )?;
                Some(if closed || *n == 1 {
                    lo <= 0. && 0. <= hi
                } else {
                    lo < 0. && 0. < hi
                })
            }
            Self::Counting => Some(bounds.iter().all(|(a, b)| a.ceil() <= *b)),
            Self::Matrix(d, n) if bounds.len() == n * n && *n > 1 => bounds
                .iter()
                .enumerate()
                .all(|(i, &(l, h))| {
                    if i % (n + 1) != 0 {
                        l < 0. && 0. < h
                    } else {
                        match d {
                            MatrixShape::SymmetricUnitDiagonal => l <= 1. && 1. <= h,
                            MatrixShape::LowerUnitRows => l < 1. && 1. <= h,
                            MatrixShape::Symmetric => l < 1. && 1. < h,
                        }
                    }
                })
                .then_some(true),
            Self::Product(parts) if parts.len() == 1 => parts[0].1.intersects_box(bounds, closed),
            _ => None,
        }
    }

    fn disjoint_projections(&self, other: &Self, closed: bool) -> bool {
        let (Some(a), Some(b)) = (self.projections(), other.projections()) else {
            return false;
        };
        a.overlap(&b, closed) == Some(false)
    }

    // A non-atomic product slice has positive mass in the product and
    // zero volume in a whole box. At least one axis must be fixed and a
    // different axis must vary over an interval of positive length.
    fn charges_slice(&self, bounds: &[(f64, f64)]) -> bool {
        let parts = self.factors();
        if parts.len() != bounds.len() {
            return false;
        }
        let (mut fixed, mut varying, mut slice) = (false, false, false);
        for ((key, part), &(lo, hi)) in parts.iter().zip(bounds) {
            if key.is_some() {
                return false;
            }
            let axes = match part {
                Self::Union(axes) => axes.as_slice(),
                _ => std::slice::from_ref(part),
            };
            let point = axes
                .iter()
                .any(|a| a.location().is_some_and(|x| lo <= x && x <= hi));
            let interval = axes.iter().any(|a| {
                a.bounds()
                    .is_some_and(|b| b.len() == 1 && lo < b[0].1 && b[0].0 < hi)
            });
            if !point && !interval {
                return false;
            }
            slice |= point && varying || interval && fixed;
            fixed |= point;
            varying |= interval;
        }
        slice
    }

    // Only product references with matching factors can supply each other's
    // missing diffuse coordinates. A whole point supplies no factors.
    fn combined_box(&self, others: &[Self]) -> Option<Vec<(f64, f64)>> {
        let Self::Product(parts) = self else {
            return None;
        };
        if parts.iter().any(|(key, p)| {
            key.is_some()
                || !matches!(p, Self::Point(_)) && !matches!(p.bounds(),Some(b) if b.len()==1)
        }) {
            return None;
        }
        let mut bounds = Vec::new();
        for (i, (_, p)) in parts.iter().enumerate() {
            if let Some(b) = p.bounds() {
                bounds.extend(b);
                continue;
            }
            let b = others.iter().find_map(|r| {
                let Self::Product(ps) = r else { return None };
                if ps.len() != parts.len()
                    || ps.iter().any(|(key, x)| {
                        key.is_some()
                            || !matches!(x, Self::Point(_))
                                && !matches!(x.bounds(),Some(b) if b.len()==1)
                    })
                {
                    return None;
                }
                ps[i].1.bounds()
            })?;
            bounds.extend(b);
        }
        Some(bounds)
    }

    fn dimensions(&self) -> Option<Dimensions> {
        let (whole, varying_axes, sum, matrix) = match self {
            Self::Point(_) | Self::Counting => (0, 0, false, None),
            Self::Box(b) => (b.len(), b.len(), !b.is_empty(), None),
            Self::Projections(p) => (p.axes.len() - 1, p.axes.len(), false, None),
            Self::Sum { n, .. } if *n > 0 => (n - 1, if *n > 1 { *n } else { 0 }, false, None),
            Self::Matrix(shape, n) if *n > 0 => {
                let strict = n * (n - 1) / 2;
                match shape {
                    MatrixShape::Symmetric => (strict + n, n * n, true, Some([strict, 0])),
                    MatrixShape::SymmetricUnitDiagonal => {
                        (strict, 2 * strict, strict > 0, Some([strict, 0]))
                    }
                    MatrixShape::LowerUnitRows => {
                        (strict, strict + n - 1, strict > 0, Some([0, strict]))
                    }
                }
            }
            Self::Product(parts) => {
                let mut d = Dimensions::default();
                for (_, part) in parts {
                    let p = part.dimensions()?;
                    d.whole += p.whole;
                    d.varying_axes += p.varying_axes;
                    d.sum |= p.sum;
                }
                return Some(d);
            }
            _ => return None,
        };
        Some(Dimensions {
            whole,
            varying_axes,
            sum,
            matrix,
        })
    }

    fn factors(&self) -> &[(Option<Symbol>, Self)] {
        match self {
            Self::Product(parts) => parts,
            _ => &[],
        }
    }

    fn location(&self) -> Option<f64> {
        match self {
            Self::Point(x) => *x,
            _ => None,
        }
    }

    // Each direction can lose dimension on a different projection.
    fn null_in(&self, other: &Self) -> bool {
        if let Self::Union(parts) = self {
            return parts.iter().all(|p| p.null_in(other));
        }
        if let Self::Union(parts) = other {
            return parts.iter().all(|p| self.null_in(p));
        }
        if self.conflict(other) == Some(false)
            || self
                .dimensions()
                .zip(other.dimensions())
                .is_some_and(|(a, b)| a.loses_dimension(&b))
        {
            return true;
        }
        let (a, b) = (self.factors(), other.factors());
        a.len() == b.len()
            && a.iter().enumerate().any(|(i, (key, p))| {
                let right = if key.is_some() {
                    b.iter().find(|r| r.0 == *key)
                } else {
                    b.get(i)
                };
                right.is_some_and(|(_, q)| p.null_in(q))
            })
    }

    fn mutual_null(&self, other: &Self) -> bool {
        self.null_in(other) && other.null_in(self)
    }

    // Do not turn two strictly disjoint sets into a crossing just
    // because floating point membership admits a nearby point.
    fn crosses(&self, other: &Self) -> bool {
        if !self.mutual_null(other) || self.disjoint_projections(other, true) {
            return false;
        }
        match (self.bounds(), other.bounds()) {
            (Some(a), Some(b)) => a.iter().zip(b).all(|(&(l, h), (x, y))| l <= y && x <= h),
            (Some(a), _) => other.intersects_box(&a, true) != Some(false),
            (_, Some(b)) => self.intersects_box(&b, true) != Some(false),
            _ => true,
        }
    }

    fn conflict(&self, other: &Self) -> Option<bool> {
        if matches!(self, Self::Empty) || matches!(other, Self::Empty) {
            return Some(false);
        }
        if let Self::Union(parts) = self {
            let mut answer = Some(false);
            for part in parts {
                match part.conflict(other) {
                    Some(true) => return Some(true),
                    None => answer = None,
                    Some(false) => {}
                }
            }
            return answer;
        }
        if matches!(other, Self::Union(_)) {
            return other.conflict(self);
        }
        if matches!(self, Self::Point(_)) || matches!(other, Self::Point(_)) {
            // Adding a point changes the charge, not the diffuse overlap.
            return (self.location()? != other.location()?).then_some(false);
        }
        if self.disjoint_projections(other, false) {
            return Some(false);
        }
        if let (Self::Product(a), Self::Product(b)) = (self, other)
            && a.len() == b.len()
        {
            let mut answer = None;
            for (i, (key, left)) in a.iter().enumerate() {
                let right = if key.is_some() {
                    &b.iter().find(|p| p.0 == *key)?.1
                } else {
                    &b[i].1
                };
                match left.conflict(right) {
                    // A disjoint block or a null slice makes the full
                    // intersection null in either traversal order.
                    Some(false) => return Some(false),
                    Some(true) => answer = Some(true),
                    None => {}
                }
            }
            if answer.is_some() {
                return answer;
            }
        }
        if let Some(b) = other.bounds() {
            self.meets_box(&b)
        } else if let Some(a) = self.bounds() {
            other.meets_box(&a)
        } else {
            None
        }
    }
}

/// Whether two summands provably disagree on a non-null overlap.
/// A dimension difference by itself is insufficient.
pub fn references_conflict(m: &Module, mix: NodeId) -> bool {
    let Some(c) = graph::expect_call(m, mix, BuiltinId::Superpose) else {
        return false;
    };
    let mut scratch = m.clone();
    let regions: Vec<_> = c
        .args
        .iter()
        .map(|&x| Region::of(&mut scratch, x, RegionKind::Support))
        .collect();
    regions.iter().enumerate().any(|(i, a)| {
        regions[..i]
            .iter()
            .any(|b| a.conflict(b) == Some(true) && !a.mutual_null(b))
    })
}

fn check_overlaps(
    m: &mut Module,
    node: NodeId,
    measures: &[NodeId],
    refs: &[SuperpositionReference],
) -> Result<Vec<Region>, RefuseError> {
    use flatppl_infer::{MeasureChart as Chart, measure_chart};
    let regions: Vec<_> = measures
        .iter()
        .map(|&a| Region::of(m, a, RegionKind::Support))
        .collect();
    for (i, &a) in measures.iter().enumerate() {
        let left = measure_chart(m, a);
        if left == Chart::NoReference {
            return Err(refuse(
                node,
                m,
                "unsupported reference: unknown coordinate set",
            ));
        }
        for (j, &b) in measures[..i].iter().enumerate() {
            let right = measure_chart(m, b);
            let mismatch = matches!((left,right),(Chart::Deficit(x),Chart::Deficit(y)) if x!=y);
            let (x, y) = (&regions[i], &regions[j]);
            for (k, whole, product) in [(i, x, y), (j, y, x)] {
                if matches!(whole, Region::Sum { .. } | Region::Projections(_))
                    && product
                        .combined_box(&regions)
                        .is_some_and(|b| whole.meets_box(&b) == Some(true))
                {
                    return Err(crate::invert::refuse_mixed_dimension(node, m));
                }
                if product_width(m, measures[k], &refs[k]).is_none()
                    && whole.bounds().is_some_and(|b| product.charges_slice(&b))
                {
                    return Err(crate::invert::refuse_mixed_dimension(node, m));
                }
            }
            // A single coordinate count cannot describe all strata of a sum.
            if !mismatch
                && ![left, right].contains(&Chart::MixedDimension)
                && SuperpositionReference::common(&[refs[i].clone(), refs[j].clone()]).is_some()
            {
                continue;
            }
            if x.mutual_null(y) {
                continue;
            }
            match x.conflict(y) {
                Some(true) => return Err(crate::invert::refuse_mixed_dimension(node, m)),
                Some(false) => {}
                None => {
                    return Err(refuse(
                        node,
                        m,
                        "unsupported reference comparison: overlap is unresolved",
                    ));
                }
            }
        }
    }
    Ok(regions)
}

fn product_component(m: &mut Module, v: NodeId, key: Option<Symbol>, i: usize) -> NodeId {
    match key {
        Some(k) => flatppl_core::calling::project_field(m, v, k),
        None => {
            let idx = m.alloc(Node::Lit(Scalar::Int(i as i64)));
            graph::call(m, BuiltinId::Get0, &[v, idx])
        }
    }
}

// Restrict a term to the strata it charges. A zero factor suppresses the
// whole density, even when the term is correlated across several fields.
fn convert_product_density(
    m: &mut Module,
    from: &SuperpositionReference,
    to: &SuperpositionReference,
    v: NodeId,
    mut term: NodeId,
) -> NodeId {
    use SuperpositionReference as R;
    match (from, to) {
        (R::Coordinates(d), R::Product(target)) => {
            if *d == target.len() as u64 {
                return term;
            }
            // A simplex is one block. It loses density only at a whole
            // point of the product, never on a single marginal line.
            let mut hit = m.alloc(Node::Lit(Scalar::Bool(true)));
            for (i, (key, factor)) in target.iter().enumerate() {
                if factor.scalar_atoms().is_empty() {
                    return term;
                }
                let x = product_component(m, v, *key, i);
                let mut any = m.alloc(Node::Lit(Scalar::Bool(false)));
                for &location in factor.scalar_atoms() {
                    let a = m.alloc(Node::Lit(Scalar::Real(location)));
                    let delta = graph::call(m, BuiltinId::Sub, &[x, a]);
                    let same = graph::call(m, BuiltinId::Iszero, &[delta]);
                    any = graph::call(m, BuiltinId::Lor, &[any, same]);
                }
                hit = graph::call(m, BuiltinId::Land, &[hit, any]);
            }
            let away = graph::call(m, BuiltinId::Lnot, &[hit]);
            term = gate_density(m, away, term);
        }
        (R::Product(_) | R::Lebesgue, R::Product(target)) => {
            for (i, (key, reference)) in target.iter().enumerate() {
                let field = product_component(m, v, *key, i);
                let component = if let R::Product(source) = from {
                    let j = key
                        .and_then(|k| source.iter().position(|(name, _)| *name == Some(k)))
                        .unwrap_or(i);
                    &source[j].1
                } else {
                    from
                };
                term = convert_product_density(m, component, reference, field, term);
            }
        }
        (_, R::VectorAtoms(points, base)) => {
            if let Some(target) = base {
                let source = match from {
                    R::VectorAtoms(_, inner) => inner.as_deref(),
                    r => Some(r),
                };
                if let Some(source) = source {
                    term = convert_product_density(m, source, target, v, term);
                }
            }
            for point in points {
                if from.keeps_point(point) {
                    continue;
                }
                let mut same = m.alloc(Node::Lit(Scalar::Bool(true)));
                for (i, &x) in point.iter().enumerate() {
                    let idx = m.alloc(Node::Lit(Scalar::Int(i as i64)));
                    let value = graph::call(m, BuiltinId::Get0, &[v, idx]);
                    let literal = m.alloc(Node::Lit(Scalar::Real(x)));
                    let delta = graph::call(m, BuiltinId::Sub, &[value, literal]);
                    let zero = graph::call(m, BuiltinId::Iszero, &[delta]);
                    same = graph::call(m, BuiltinId::Land, &[same, zero]);
                }
                let away = graph::call(m, BuiltinId::Lnot, &[same]);
                term = gate_density(m, away, term);
            }
        }
        (_, R::Mixed(atoms) | R::IntegerLocations(atoms, _)) => {
            if to.lattices() != from.lattices()
                && matches!(from, R::Lebesgue | R::Mixed(_) | R::IntegerLocations(..))
            {
                let mut keep = m.alloc(Node::Lit(Scalar::Bool(true)));
                // Exclude every new lattice before restoring the old locations.
                let mut own_hits = m.alloc(Node::Lit(Scalar::Bool(false)));
                for &(step, offset) in to.lattices() {
                    let a = m.alloc(Node::Lit(Scalar::Real(step)));
                    let b = m.alloc(Node::Lit(Scalar::Real(offset)));
                    let delta = graph::call(m, BuiltinId::Sub, &[v, b]);
                    let z = graph::call(m, BuiltinId::Divide, &[delta, a]);
                    let floor = graph::call(m, BuiltinId::Floor, &[z]);
                    let frac = graph::call(m, BuiltinId::Sub, &[z, floor]);
                    let hit = graph::call(m, BuiltinId::Iszero, &[frac]);
                    if from.lattices().contains(&(step, offset)) {
                        own_hits = graph::call(m, BuiltinId::Lor, &[own_hits, hit]);
                    } else {
                        let away = graph::call(m, BuiltinId::Lnot, &[hit]);
                        keep = graph::call(m, BuiltinId::Land, &[keep, away]);
                    }
                }
                keep = graph::call(m, BuiltinId::Lor, &[keep, own_hits]);
                for &location in from.scalar_atoms() {
                    let x = m.alloc(Node::Lit(Scalar::Real(location)));
                    let delta = graph::call(m, BuiltinId::Sub, &[v, x]);
                    let same = graph::call(m, BuiltinId::Iszero, &[delta]);
                    keep = graph::call(m, BuiltinId::Lor, &[keep, same]);
                }
                term = gate_density(m, keep, term);
            }
            for &location in atoms {
                if !from.keeps_atom(location) {
                    let x = m.alloc(Node::Lit(Scalar::Real(location)));
                    let delta = graph::call(m, BuiltinId::Sub, &[v, x]);
                    let equal = graph::call(m, BuiltinId::Iszero, &[delta]);
                    let away = graph::call(m, BuiltinId::Lnot, &[equal]);
                    term = gate_density(m, away, term);
                }
            }
        }
        _ => {}
    }
    term
}

fn summand_references(
    m: &mut Module,
    measures: &[NodeId],
    path: &mut Vec<NodeId>,
) -> Option<Vec<SuperpositionReference>> {
    measures
        .iter()
        .map(|&id| superposition_reference(m, id, path))
        .collect()
}

fn checked_references(
    m: &mut Module,
    node: NodeId,
    inner_measures: &[NodeId],
) -> Result<(Vec<SuperpositionReference>, Vec<Region>), RefuseError> {
    let references = summand_references(m, inner_measures, &mut Vec::new());
    let references = references.ok_or_else(|| {
        let reason = inner_measures
            .iter()
            .find_map(|&a| kernel_location_error(m, a, &[]))
            .unwrap_or("unsupported reference: cannot resolve the factors or point locations");
        refuse(node, m, reason)
    })?;
    let regions = check_overlaps(m, node, inner_measures, &references)?;

    Ok((references, regions))
}

fn image_carrier(
    m: &mut Module,
    base: NodeId,
    support: &ValueSet,
) -> Result<crate::invert::Carrier, RefuseError> {
    let carrier = crate::invert::carrier(m, base, support);
    if matches!(carrier, crate::invert::Carrier::MixedDimension) {
        let mut inner = resolve_ref(m, base).0;
        while let Node::Call(call) = m.node(inner)
            && let Some(n) = reference_base(call)
        {
            inner = resolve_ref(m, n).0;
        }
        let mut parts = Vec::new();
        collect_superposition_components(m, inner, &mut parts);
        if parts.len() > 1 {
            checked_references(m, inner, &parts)?;
        }
        return Err(refuse(
            base,
            m,
            "unsupported image of a sum with different chart dimensions",
        ));
    }
    Ok(carrier)
}

// The compact reference of an iid can be just Lebesgue or Counting.
// Retain its factors when adding densities. A single measure over a
// Cartesian set has no such factorization.
fn product_width(m: &Module, measure: NodeId, reference: &SuperpositionReference) -> Option<usize> {
    if let SuperpositionReference::Product(parts) = reference {
        return Some(parts.len());
    }
    let measure = resolve_ref(m, measure).0;
    let Node::Call(call) = m.node(measure) else {
        return None;
    };
    if let Some(base) = reference_base(call) {
        return product_width(m, base, reference);
    }
    if !matches!(
        call.head.builtin(),
        Some(BuiltinId::Iid | BuiltinId::Broadcast | BuiltinId::Dist(DistId::MvNormal))
    ) {
        return None;
    }
    iid_static_shape(m, measure)?
        .into_iter()
        .try_fold(1, usize::checked_mul)
}

// Add coincident terms first. On a mutual null intersection the
// maximum of the incident limits selects their common value if it
// exists. Off the intersection absent terms have log density -inf.
fn sum_on_supports(
    m: &mut Module,
    regions: &[Region],
    terms: &[NodeId],
    combined: &[Option<usize>],
) -> NodeId {
    // Product terms already converted factor by factor add even at
    // a crossing of atom lines beside another, whole support.
    let crosses = |i: usize, j: usize| {
        let by_factor = matches!(combined.get(i), Some(Some(n)) if combined[j] == Some(*n));
        !by_factor && regions[i].crosses(&regions[j])
    };
    let mut sides: Vec<Vec<usize>> = Vec::new();
    let mut shared = Vec::new();
    for (i, &term) in terms.iter().enumerate() {
        if !(0..regions.len()).any(|j| crosses(i, j)) {
            shared.push(term);
        } else if let Some(side) = sides
            .iter_mut()
            .find(|side| side.iter().all(|&j| !crosses(i, j)))
        {
            side.push(i);
        } else {
            sides.push(vec![i]);
        }
    }
    let mut limit = None;
    for side in sides {
        let terms: Vec<_> = side.into_iter().map(|i| terms[i]).collect();
        let value = sum_terms(m, &terms);
        limit = Some(match limit {
            Some(prev) => graph::call(m, BuiltinId::Max, &[prev, value]),
            None => value,
        });
    }
    shared.extend(limit);
    sum_terms(m, &shared)
}

fn sum_terms(m: &mut Module, terms: &[NodeId]) -> NodeId {
    if let [term] = terms {
        return *term;
    }
    let vector = graph::call(m, BuiltinId::Vector, terms);
    graph::call(m, BuiltinId::Logsumexp, &[vector])
}

// At an atom with base probability P the mixture has mass (1-w) + w P.
// Keep its difference from one for likely events, including P ≈ 1.
fn complementary_atom_mass(m: &mut Module, w: NodeId, q: NodeId, score: NodeId) -> NodeId {
    let p = graph::call(m, BuiltinId::Exp, &[score]);
    let included = graph::call(m, BuiltinId::Mul, &[w, p]);
    let mass = graph::call(m, BuiltinId::Add, &[q, included]);
    // The correction above half a unit is at most a few rounding errors.
    // Below half a unit use the direct sum of nonnegative terms.
    let half = m.alloc(Node::Lit(Scalar::Real(0.5)));
    let near = graph::call(m, BuiltinId::Ge, &[mass, half]);
    let diff = graph::call(m, BuiltinId::Expm1, &[score]);
    let delta = graph::call(m, BuiltinId::Mul, &[w, diff]);
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    let rounded = graph::call(m, BuiltinId::Sub, &[mass, one]);
    let error = graph::call(m, BuiltinId::Sub, &[delta, rounded]);
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let error = graph::call(m, BuiltinId::Ifelse, &[near, error, zero]);
    // At q = 0 the log score is the base score. Use it directly in
    // the subnormal tail where the reciprocal in d log(mass) overflows.
    let tiny = m.alloc(Node::Lit(Scalar::Real(f64::MIN_POSITIVE)));
    let small = graph::call(m, BuiltinId::Le, &[mass, tiny]);
    let boundary = graph::call(m, BuiltinId::Iszero, &[q]);
    let empty = graph::call(m, BuiltinId::Land, &[boundary, small]);
    let held = graph::call(m, BuiltinId::Ifelse, &[empty, one, mass]);
    let log = graph::call(m, BuiltinId::Log, &[held]);
    let correction = graph::call(m, BuiltinId::Divide, &[error, held]);
    let log = graph::call(m, BuiltinId::Add, &[log, correction]);
    graph::call(m, BuiltinId::Ifelse, &[empty, score, log])
}

// For w = invlogit(eta), log((1-w) + w p) equals
// logaddexp(-eta, log(p)) - softplus(-eta). Use the change
// from one instead when the logarithms nearly cancel.
fn logit_atom_mass(m: &mut Module, eta: NodeId, score: NodeId) -> NodeId {
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let cut = m.alloc(Node::Lit(Scalar::Real(-std::f64::consts::LN_2)));
    let likely = graph::call(m, BuiltinId::Ge, &[score, cut]);
    let small_weight = graph::call(m, BuiltinId::Le, &[eta, zero]);
    let near = graph::call(m, BuiltinId::Lor, &[likely, small_weight]);
    let w = graph::call(m, BuiltinId::Invlogit, &[eta]);
    let safe = graph::call(m, BuiltinId::Ifelse, &[near, w, zero]);
    let diff = graph::call(m, BuiltinId::Expm1, &[score]);
    let change = graph::call(m, BuiltinId::Mul, &[safe, diff]);
    let likely = graph::call(m, BuiltinId::Log1p, &[change]);
    let negative = graph::call(m, BuiltinId::Neg, &[eta]);
    let total = sum_terms(m, &[negative, score]);
    let shift = graph::call(m, BuiltinId::Softplus, &[negative]);
    let rare = graph::call(m, BuiltinId::Sub, &[total, shift]);
    graph::call(m, BuiltinId::Ifelse, &[near, likely, rare])
}

/// Express all summands against the common reference before adding densities.
fn lower_superpose(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    atoms: &[f64],
) -> Result<NodeId, RefuseError> {
    // Read the args list before any mutable borrow.
    let mut inner_measures = Vec::new();
    collect_superposition_components(m, node, &mut inner_measures);
    if inner_measures.len() < 2 {
        return Err(refuse(node, m, "superpose needs at least 2 components"));
    }
    let (references, supports) = checked_references(m, node, &inner_measures)?;
    let mut regions: Vec<_> = inner_measures
        .iter()
        .map(|&law| Region::of(m, law, RegionKind::Reference))
        .collect();
    let Some(common) = SuperpositionReference::common(&references) else {
        // If the factors cannot combine, two distinct references may
        // still meet only on a null set. Neither needs a conversion there.
        for (i, r) in references.iter().enumerate() {
            if references[..i]
                .iter()
                .enumerate()
                .any(|(j, q)| r != q && !supports[i].mutual_null(&supports[j]))
            {
                return Err(refuse(
                    node,
                    m,
                    "unsupported conversion between these reference measures",
                ));
            }
        }
        let terms = inner_measures
            .iter()
            .map(|&law| lower_measure_density(m, law, v))
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(sum_on_supports(m, &regions, &terms, &[]));
    };
    // A fixed point and a count law use the same counting measure.
    if let [a, b] = inner_measures.as_slice()
        && let Some((main, spike)) = match references.as_slice() {
            [
                SuperpositionReference::Counting,
                SuperpositionReference::Atoms(_),
            ] => Some((*a, *b)),
            [
                SuperpositionReference::Atoms(_),
                SuperpositionReference::Counting,
            ] => Some((*b, *a)),
            _ => None,
        }
        && let Some((atom, _, q)) = fixed_atom_weight(m, spike)
        && let Some((w, base)) = weighted_component(m, main)
        && let Some(weights) = complementary_weights(m, w, q)
        && probability_component(m, base)
    {
        check_weight(m, main)?;
        check_weight(m, spike)?;
        let difference = graph::call(m, BuiltinId::Sub, &[v, atom]);
        let hit = graph::call(m, BuiltinId::Iszero, &[difference]);
        let event = lower_measure_density(m, base, v)?;
        return Ok(match weights {
            BinaryWeights::Probability(input) => {
                // Away from the atom this is a single component, not a
                // logsumexp. Guard its log even when the hit arm wins:
                // a zero cotangent through log(0) would still divide by zero.
                let log_w = linked_log_weight(m, w).unwrap_or_else(|| log_nonnegative_mass(m, w));
                let single = graph::call(m, BuiltinId::Add, &[log_w, event]);
                let together = complementary_atom_mass(m, w, q, event);
                let score = graph::call(m, BuiltinId::Ifelse, &[hit, together, single]);
                let valid = unit_weight(m, input);
                exponential_tilt::checked_mass(m, score, valid)
            }
            BinaryWeights::Logit(eta) => {
                // Evaluate the log sum only at the fixed point. Broadcasts
                // over observations can share it across the whole row.
                let at_atom = lower_measure_density(m, base, atom)?;
                let negative = graph::call(m, BuiltinId::Neg, &[eta]);
                let penalty = graph::call(m, BuiltinId::Softplus, &[negative]);
                let log_w = graph::call(m, BuiltinId::Neg, &[penalty]);
                let single = graph::call(m, BuiltinId::Add, &[log_w, event]);
                let together = logit_atom_mass(m, eta, at_atom);
                graph::call(m, BuiltinId::Ifelse, &[hit, together, single])
            }
        });
    }
    let combined: Vec<_> = inner_measures
        .iter()
        .zip(&references)
        .map(|(&law, r)| product_width(m, law, r))
        .collect();
    if matches!(
        common,
        SuperpositionReference::Product(_)
            | SuperpositionReference::VectorAtoms(..)
            | SuperpositionReference::IntegerLocations(..)
    ) {
        let mut terms = Vec::new();
        for ((&measure, source), factors) in inner_measures.iter().zip(&references).zip(&combined) {
            let term = lower_measure_density(m, measure, v)?;
            let chart;
            let source = if matches!(source, SuperpositionReference::Lebesgue)
                && let flatppl_infer::MeasureChart::Deficit(d) =
                    flatppl_infer::measure_chart(m, measure)
                && (d > 0
                    || factors.is_none()
                        && !matches!(common, SuperpositionReference::IntegerLocations(..)))
            {
                // A whole set loses density at a whole atom only,
                // even when all of its coordinates are free.
                chart = SuperpositionReference::Coordinates(d);
                &chart
            } else {
                source
            };
            terms.push(convert_product_density(m, source, &common, v, term));
        }
        if references
            .iter()
            .all(|r| matches!(r, SuperpositionReference::Product(_)))
        {
            return Ok(sum_terms(m, &terms));
        }
        return Ok(sum_on_supports(m, &regions, &terms, &combined));
    }
    let atoms = if atoms.is_empty() {
        common.scalar_atoms()
    } else {
        atoms
    };

    let mut atom_groups: Vec<CoincidentAtoms> = Vec::new();
    let mut other_measures = Vec::new();
    for &measure in &inner_measures {
        if let Some((atom, base, weight)) = fixed_atom_weight(m, measure) {
            if let Some(group) = atom_groups
                .iter_mut()
                .find(|group| m.structural_eq(group.atom, atom))
            {
                group.components.push((measure, weight));
            } else {
                atom_groups.push(CoincidentAtoms {
                    atom,
                    base,
                    components: vec![(measure, weight)],
                });
            }
            continue;
        }
        other_measures.push(measure);
    }
    let coalesced = atom_groups.iter().any(|group| group.components.len() > 1);
    if !coalesced {
        // Keep the written order when no atom masses combine.
        other_measures = inner_measures;
        atom_groups.clear();
    } else {
        regions = other_measures
            .iter()
            .map(|&law| Region::of(m, law, RegionKind::Reference))
            .collect();
    }
    let mut density_terms = Vec::new();
    for measure in other_measures {
        density_terms.push(lower_measure_density_in_reference(
            m,
            measure,
            v,
            VariateOrigin::Other,
            atoms,
        )?);
    }
    if coalesced && density_terms.len() > 1 {
        density_terms = vec![sum_on_supports(m, &regions, &density_terms, &[])];
    }
    for CoincidentAtoms {
        base,
        components: group,
        ..
    } in atom_groups
    {
        density_terms.push(if group.len() == 1 {
            lower_measure_density_in_reference(m, group[0].0, v, VariateOrigin::Other, atoms)?
        } else {
            let weights: Vec<_> = group.iter().map(|(_, weight)| *weight).collect();
            let density =
                lower_measure_density_in_reference(m, base, v, VariateOrigin::Other, atoms)?;
            coincident_atom_density(m, density, &weights)
        });
    }
    if coalesced {
        // Binary logsumexp preserves an all-absent sum as -inf. Flattening into
        // a larger reduction would otherwise introduce inf - inf arithmetic.
        let mut terms = density_terms.into_iter();
        let first = terms.next().expect("superposition has components");
        return Ok(terms.fold(first, |left, right| {
            let pair = graph::call(m, BuiltinId::Vector, &[left, right]);
            graph::call(m, BuiltinId::Logsumexp, &[pair])
        }));
    }

    Ok(sum_on_supports(m, &regions, &density_terms, &combined))
}

struct CoincidentAtoms {
    atom: NodeId,
    base: NodeId,
    components: Vec<(NodeId, NodeId)>,
}

pub(crate) fn collect_superposition_components(
    m: &mut Module,
    node: NodeId,
    components: &mut Vec<NodeId>,
) {
    let resolved = resolve_ref_chain(m, node).0;
    if let Some(parts) = graph::expect_call(m, resolved, BuiltinId::Superpose)
        .filter(|c| c.args.len() >= 2)
        .map(|c| c.args.to_vec())
    {
        for part in parts {
            collect_superposition_components(m, part, components);
        }
    } else {
        components.push(node);
    }
}

/// Keep other wrappers opaque: distributing weights or exponentiating logweights
/// can overflow even when the existing log-space density is finite.
fn fixed_atom_weight(m: &mut Module, node: NodeId) -> Option<(NodeId, NodeId, NodeId)> {
    let node = resolve_ref_chain(m, node).0;
    let (base, weight) = match graph::expect_call(m, node, BuiltinId::Weighted) {
        Some(c) if c.args.len() == 2 => (c.args[1], Some(c.args[0])),
        _ => (node, None),
    };
    let base = resolve_ref_chain(m, base).0;
    let atom = named_or_positional(m, graph::expect_call(m, base, BuiltinId::Dirac)?, "value")?;
    static_real(m, weight_expression(m, atom)?).filter(|a| a.is_finite())?;
    // Compare typed expressions, not lossy f64 keys: distinct integer atoms may
    // round to the same real, and the Dirac gate must retain integer equality.
    let atom = resolve_ref_chain(m, atom).0;
    let weight = match weight {
        Some(w) if weight_is_variate_dependent(m, w) => return None,
        Some(w) => w,
        None => m.alloc(Node::Lit(Scalar::Real(1.0))),
    };
    Some((atom, base, weight))
}

/// Sum coincident atom masses before taking logs. Separate log(w) terms have
/// singular derivatives at w=0 even when another component supplies positive mass.
fn coincident_atom_density(m: &mut Module, base_density: NodeId, weights: &[NodeId]) -> NodeId {
    let present = graph::call(m, BuiltinId::Iszero, &[base_density]);
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    let mut valid = m.alloc(Node::Lit(Scalar::Bool(true)));
    let weights: Vec<_> = weights
        .iter()
        .map(|&weight| {
            // An absent atom must not inject log(0) derivatives into another term.
            let weight = graph::call(m, BuiltinId::Ifelse, &[present, weight, one]);
            let nonnegative = graph::call(m, BuiltinId::Ge, &[weight, zero]);
            valid = graph::call(m, BuiltinId::Land, &[valid, nonnegative]);
            weight
        })
        .collect();
    let vector = graph::call(m, BuiltinId::Vector, &weights);
    let scale = graph::call(m, BuiltinId::Maximum, &[vector]);
    let positive = graph::call(m, BuiltinId::Gt, &[scale, zero]);
    let finite = graph::call(m, BuiltinId::Isfinite, &[scale]);
    let scalable = graph::call(m, BuiltinId::Land, &[positive, finite]);
    let scale = graph::call(m, BuiltinId::Ifelse, &[scalable, scale, one]);
    let scaled: Vec<_> = weights
        .iter()
        .map(|&weight| graph::call(m, BuiltinId::Divide, &[weight, scale]))
        .collect();
    let mass = fold_add(m, &scaled);
    let log_mass = graph::call(m, BuiltinId::Log, &[mass]);
    let log_scale = graph::call(m, BuiltinId::Log, &[scale]);
    let density = graph::call(m, BuiltinId::Add, &[log_scale, log_mass]);
    let density = exponential_tilt::guard(m, density, valid);
    gate_density(m, present, density)
}

#[derive(Clone, PartialEq)]
enum SuperpositionReference {
    Lebesgue,
    Counting,
    Atoms(Vec<f64>),
    Mixed(Vec<f64>),
    // A reduced block within a product. Equal total dimensions do not
    // imply that the same factors carry the coordinate volumes.
    Coordinates(u64),
    Product(Vec<(Option<Symbol>, Self)>),
    // A whole-vector location never splits into marginal locations.
    VectorAtoms(Vec<Vec<f64>>, Option<Box<Self>>),
    // A whole point with integral cells but no static flat coordinates.
    // Its type proves lattice membership, never a counting reference.
    IntegralPoint,
    // Fixed atoms and affine images (step, offset) of integer inputs.
    IntegerLocations(Vec<f64>, Vec<(f64, f64)>),
}

fn continuous_reference_point(
    m: &mut Module,
    measure: NodeId,
    v: NodeId,
    atoms: &[f64],
) -> Result<(NodeId, NodeId), RefuseError> {
    let witness = support_witness_point(m, measure, v)
        .ok_or_else(|| refuse(measure, m, "mixed density needs a proven support witness"))?;
    let mut away = m.alloc(Node::Lit(Scalar::Bool(true)));
    for atom in atoms {
        let atom = m.alloc(Node::Lit(Scalar::Real(*atom)));
        let difference = graph::call(m, BuiltinId::Sub, &[v, atom]);
        let equal = graph::call(m, BuiltinId::Iszero, &[difference]);
        let unequal = graph::call(m, BuiltinId::Lnot, &[equal]);
        away = graph::call(m, BuiltinId::Land, &[away, unequal]);
    }
    Ok((away, gate_point(m, away, v, Some(witness))))
}

fn marginal_in_reference(
    m: &mut Module,
    measure: NodeId,
    v: NodeId,
    density: NodeId,
    atoms: &[f64],
) -> Result<NodeId, RefuseError> {
    if atoms.is_empty() {
        return Ok(density);
    }
    match superposition_reference(m, measure, &mut Vec::new()) {
        Some(SuperpositionReference::Lebesgue) => {
            let (away, point) = continuous_reference_point(m, measure, v, atoms)?;
            let density = crate::driver::substitute_in_tree(m, density, v, point);
            Ok(gate_density(m, away, density))
        }
        Some(SuperpositionReference::Atoms(_) | SuperpositionReference::Counting) => Ok(density),
        _ => Err(refuse(
            measure,
            m,
            "marginal density needs a proven common reference",
        )),
    }
}

impl SuperpositionReference {
    fn scalar_atoms(&self) -> &[f64] {
        match self {
            Self::Atoms(v) | Self::Mixed(v) | Self::IntegerLocations(v, _) => v,
            _ => &[],
        }
    }

    // At an added atom only a diffuse contribution disappears. A counting
    // factor already returns zero away from its own (possibly mapped) sites.
    fn keeps_atom(&self, x: f64) -> bool {
        matches!(self, Self::Counting)
            || self.scalar_atoms().contains(&x)
            || self
                .lattices()
                .iter()
                .any(|&(step, offset)| ((x - offset) / step).fract() == 0.)
    }

    fn lattices(&self) -> &[(f64, f64)] {
        match self {
            Self::IntegerLocations(_, lattices) => lattices,
            _ => &[],
        }
    }

    fn keeps_point(&self, xs: &[f64]) -> bool {
        match self {
            Self::Counting => true,
            Self::Product(parts) => {
                parts.len() == xs.len() && parts.iter().zip(xs).all(|((_, r), &x)| r.keeps_atom(x))
            }
            Self::Coordinates(d) => *d == xs.len() as u64,
            Self::VectorAtoms(points, base) => {
                points.iter().any(|p| p == xs) || base.as_ref().is_some_and(|r| r.keeps_point(xs))
            }
            _ => false,
        }
    }

    fn is_counting(&self) -> bool {
        match self {
            Self::Counting => true,
            Self::Product(parts) => !parts.is_empty() && parts.iter().all(|(_, r)| r.is_counting()),
            _ => false,
        }
    }

    fn is_atomic(&self) -> bool {
        match self {
            Self::Counting | Self::IntegralPoint | Self::Atoms(_) => true,
            Self::Product(parts) => parts.iter().all(|(_, r)| r.is_atomic()),
            Self::VectorAtoms(_, base) => base.as_deref().is_none_or(Self::is_atomic),
            _ => false,
        }
    }

    fn common(references: &[Self]) -> Option<Self> {
        // Counting on the union of the sites gives each site unit mass.
        // Each summand checks its own sites, which need not be integers
        // after a change of variables.
        if references.iter().any(Self::is_counting) && references.iter().all(Self::is_atomic) {
            return Some(Self::Counting);
        }
        if references.contains(&Self::IntegralPoint) {
            return references
                .iter()
                .all(Self::is_atomic)
                .then_some(Self::IntegralPoint);
        }
        if references.iter().any(|r| matches!(r, Self::Coordinates(_))) {
            let first = references.first()?;
            return references.iter().all(|r| r == first).then(|| first.clone());
        }
        if references
            .iter()
            .any(|r| matches!(r, Self::VectorAtoms(..)))
        {
            let mut points = Vec::new();
            let mut bases = Vec::new();
            for r in references {
                if let Self::VectorAtoms(locations, base) = r {
                    points.extend_from_slice(locations);
                    bases.extend(base.as_deref().cloned());
                } else {
                    bases.push(r.clone());
                }
            }
            // Combine the factor references first. Only then add whole points.
            let base = if bases.is_empty() {
                None
            } else {
                let r = Self::common(&bases)?;
                if !matches!(&r, Self::Lebesgue | Self::Counting)
                    && !matches!(&r,Self::Product(parts) if parts.iter().all(|(k,_)| k.is_none()) && points.iter().all(|p| p.len()==parts.len()))
                {
                    return None;
                }
                Some(Box::new(r))
            };
            return Some(Self::VectorAtoms(points, base));
        }
        if let Some(Self::Product(first)) =
            references.iter().find(|r| matches!(r, Self::Product(_)))
        {
            // A flat product supplies the same reference on every axis.
            let mut out = Vec::new();
            for (i, (key, _)) in first.iter().enumerate() {
                let mut group = Vec::new();
                for r in references {
                    match r {
                        Self::Lebesgue | Self::Counting => group.push(r.clone()),
                        Self::Product(parts) if parts.len() == first.len() => {
                            let j = if key.is_some() {
                                parts.iter().position(|(name, _)| name == key)?
                            } else {
                                i
                            };
                            if parts[j].0 != *key {
                                return None;
                            }
                            group.push(parts[j].1.clone());
                        }
                        _ => return None,
                    }
                }
                out.push((*key, Self::common(&group)?));
            }
            return Some(Self::Product(out));
        }
        let continuous = references
            .iter()
            .any(|r| matches!(r, Self::Lebesgue | Self::Mixed(_)));
        let counting = references.contains(&Self::Counting);
        if continuous && counting {
            return None;
        }
        let mut atoms = Vec::new();
        for reference in references {
            atoms.extend_from_slice(reference.scalar_atoms());
        }
        atoms.sort_by(f64::total_cmp);
        atoms.dedup();
        let mut lattices = Vec::new();
        for r in references {
            for &lattice in r.lattices() {
                if !lattices.contains(&lattice) {
                    lattices.push(lattice);
                }
            }
        }
        if counting && !lattices.contains(&(1., 0.)) {
            lattices.push((1., 0.));
        }
        Some(if !lattices.is_empty() {
            Self::IntegerLocations(atoms, lattices)
        } else if continuous && !atoms.is_empty() {
            Self::Mixed(atoms)
        } else if continuous {
            Self::Lebesgue
        } else {
            Self::Atoms(atoms)
        })
    }
}

fn factor_reference(
    m: &mut Module,
    node: NodeId,
    path: &mut Vec<NodeId>,
) -> Option<SuperpositionReference> {
    if flatppl_infer::measure_chart(m, node) == flatppl_infer::MeasureChart::NoReference {
        return None;
    }
    let reference = superposition_reference(m, node, path)?;
    if matches!(reference, SuperpositionReference::Lebesgue)
        && let flatppl_infer::MeasureChart::Deficit(d) = flatppl_infer::measure_chart(m, node)
        && d > 0
    {
        return Some(SuperpositionReference::Coordinates(d));
    }
    Some(reference)
}

fn input_domain(m: &Module, id: NodeId) -> Option<BuiltinId> {
    let decl = graph::expect_call(m, resolve_ref(m, id).0, BuiltinId::Elementof)?;
    let ConstRef::Builtin(b) = m.const_ref(*decl.args.first()?)? else {
        return None;
    };
    Some(b)
}

// Boolean cells, including arrays of them, carry counting measure.
// Integer-valued atom locations can instead be embedded in the reals.
fn boolean_domain(t: &Type) -> bool {
    match t {
        Type::Array { elem, .. } | Type::TVector { elem, .. } => boolean_domain(elem),
        _ => matches!(t, Type::Scalar(ScalarType::Boolean)),
    }
}

fn integral_point(m: &Module, value: NodeId) -> bool {
    let v = resolve_ref(m, value).0;
    if let Some(record) = graph::expect_call(m, v, BuiltinId::Record) {
        return record
            .named
            .iter()
            .all(|field| integral_point(m, field.value));
    }
    static_real(m, value).is_some_and(|x| x.fract() == 0.)
        || m.type_of(v).and_then(reference_measure) == Some(Reference::Counting)
}

fn static_point(m: &Module, value: NodeId) -> Option<Vec<f64>> {
    let v = resolve_ref(m, value).0;
    if let Some(vector) = graph::expect_call(m, v, BuiltinId::Vector) {
        return vector.args.iter().map(|&x| static_real(m, x)).collect();
    }
    let fill = graph::expect_call(m, v, BuiltinId::Fill)?;
    let [cell, _] = *fill.args else { return None };
    Some(vec![
        static_real(m, cell)?;
        static_array_variate_len(m, v)? as usize
    ])
}

fn integer_affine(m: &Module, value: NodeId) -> Option<(f64, f64)> {
    let literal = |n| static_real(m, n).is_some();
    let steps = flatppl_infer::uniform_affine_steps(
        m,
        value,
        &|n| resolve_ref(m, n).0,
        &|n| input_domain(m, n) == Some(BuiltinId::Integers),
        &|n| !literal(n),
        &literal,
    )?;
    crate::invert::affine_coefficients(m, &steps)
}

fn integer_lattice(m: &Module, value: NodeId) -> Option<(f64, f64)> {
    let (a, b) = integer_affine(m, value)?;
    (a.fract() == 0. && b.fract() == 0.).then_some((a.abs(), b.rem_euclid(a.abs())))
}

// A promoted input ranges over its type, even if its initial value is a literal.
fn promoted_input(m: &Module, id: NodeId) -> bool {
    matches!(m.node(id), Node::Ref(r)
        if r.ns == RefNs::SelfMod && crate::canon::promoted_input_names(m).contains(&r.name))
}

fn location_terms(m: &Module, id: NodeId) -> Option<Vec<(NodeId, f64)>> {
    // Collect coefficients of equal terms. Fold a scale only
    // when the arithmetic is exact, so rounding cannot erase
    // a dependence on a continuous input.
    let mut pending = vec![(id, 1_f64)];
    let mut terms: Vec<(NodeId, f64)> = vec![];
    while let Some((x, weight)) = pending.pop() {
        if let Node::Call(c) = m.node(resolve_ref(m, x).0) {
            match (c.head.builtin(), c.args.as_ref()) {
                (Some(op @ (BuiltinId::Add | BuiltinId::Sub)), [a, b]) => {
                    let sign = if op == BuiltinId::Sub {
                        -weight
                    } else {
                        weight
                    };
                    pending.extend([(*a, weight), (*b, sign)]);
                    continue;
                }
                (Some(BuiltinId::Neg), [a]) => {
                    pending.push((*a, -weight));
                    continue;
                }
                (Some(BuiltinId::Mul), [a, b]) => {
                    let factor = static_real(m, *a)
                        .map(|k| (*b, k))
                        .or_else(|| static_real(m, *b).map(|k| (*a, k)));
                    if let Some((term, k)) = factor {
                        let w = weight * k;
                        if w.is_normal() && weight.mul_add(k, -w) == 0. {
                            pending.push((term, w));
                            continue;
                        }
                    }
                }
                (Some(BuiltinId::Divide), [a, b]) => {
                    if let Some(k) = static_real(m, *b) {
                        let w = weight / k;
                        if w.is_normal() && w.mul_add(k, -weight) == 0. {
                            pending.push((*a, w));
                            continue;
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some((_, old)) = terms.iter_mut().find(|(y, _)| m.structural_eq(x, *y)) {
            let sum = *old + weight;
            if sum - *old != weight || sum - weight != *old {
                return None;
            }
            *old = sum;
        } else {
            terms.push((x, weight));
        }
    }
    Some(terms)
}

// A nonconstant polynomial has finite fibres. Require the same argument
// in each monomial and distinct degrees after exact cancellation.
fn polynomial_argument(m: &Module, id: NodeId) -> Option<NodeId> {
    let mut argument = None;
    let mut degrees = Vec::new();
    for (term, coefficient) in location_terms(m, id)? {
        if coefficient == 0. || static_real(m, term).is_some() {
            continue;
        }
        let mut factors = vec![term];
        let mut degree = 0;
        while let Some(x) = factors.pop() {
            if let Some(product) = graph::expect_call(m, resolve_ref(m, x).0, BuiltinId::Mul)
                && product.args.len() == 2
            {
                factors.extend_from_slice(&product.args);
            } else {
                if !m.structural_eq(*argument.get_or_insert(x), x) {
                    return None;
                }
                degree += 1;
            }
        }
        if degrees.contains(&degree) {
            return None;
        }
        degrees.push(degree);
    }
    argument
}

// A boundary may be reached through aliases, and another query may already
// have replaced its draw with a point. Only the declaration gives its domain.
fn boundary_draw_type<'a>(m: &'a Module, mut id: NodeId, inputs: &[Ref]) -> Option<&'a Type> {
    for _ in 0..=m.binding_count() {
        let Node::Ref(r) = m.node(id) else { break };
        if inputs.contains(r) {
            let draw = crate::kernel::declared_body(m, id);
            graph::draw_argument(m, draw)?;
            return m.type_of(draw).or_else(|| m.type_of(id));
        }
        if r.ns != RefNs::SelfMod {
            break;
        }
        id = m.declared_binding_rhs(m.binding_by_name(r.name)?);
    }
    None
}

// A map with countable fibres cannot take an uncountable set of
// locations to a countable one. Follow it back to a real input.
fn spans_reals(m: &Module, mut id: NodeId, inputs: &[Ref]) -> bool {
    for _ in 0..=m.node_count() {
        if matches!(
            input_domain(m, id),
            Some(
                BuiltinId::Reals
                    | BuiltinId::Posreals
                    | BuiltinId::Nonnegreals
                    | BuiltinId::Unitinterval
            )
        ) {
            return true;
        }
        let node = resolve_ref(m, id).0;
        if let Some(t) = boundary_draw_type(m, id, inputs) {
            return reference_measure(t) == Some(Reference::Lebesgue);
        }
        if promoted_input(m, id) {
            return matches!(m.node(node), Node::Lit(Scalar::Real(_)));
        }
        let Node::Call(call) = m.node(node) else {
            return false;
        };
        let Some(op) = call.head.builtin() else {
            return false;
        };
        match (op, call.args.as_ref()) {
            (BuiltinId::Elementof, [set]) => {
                let Some(c) = graph::expect_call(m, resolve_ref(m, *set).0, BuiltinId::Interval)
                else {
                    return false;
                };
                return matches!(c.args.as_ref(),[a,b] if matches!((static_real(m,*a),static_real(m,*b)),(Some(x),Some(y)) if x<y));
            }
            (op, [x])
                if crate::invert::is_scalar_bijection(op)
                    || matches!(
                        op,
                        BuiltinId::Abs
                            | BuiltinId::Sin
                            | BuiltinId::Cos
                            | BuiltinId::Tan
                            | BuiltinId::Cosh
                    ) =>
            {
                id = *x
            }
            (BuiltinId::Mul | BuiltinId::Add, [x, y]) if m.structural_eq(*x, *y) => id = *x,
            (BuiltinId::Pow, [x, c])
                if static_real(m, *c).is_some_and(|p| p != 0. && p.is_finite()) =>
            {
                id = *x
            }
            (BuiltinId::Vector | BuiltinId::Record, _) => {
                return call
                    .args
                    .iter()
                    .copied()
                    .chain(call.named.iter().map(|a| a.value))
                    .any(|x| spans_reals(m, x, inputs));
            }
            (BuiltinId::Add | BuiltinId::Sub | BuiltinId::Mul | BuiltinId::Divide, [x, y]) => {
                // Fix an independent integer input at a nonzero image.
                // The remaining map still has countable fibres.
                let nonconstant_integer = |n| integer_affine(m, n).is_some_and(|(a, _)| a != 0.);
                let (next, c) = if nonconstant_integer(*y) {
                    (*x, 1.)
                } else if op != BuiltinId::Divide && nonconstant_integer(*x) {
                    (*y, 1.)
                } else if let Some(c) = static_real(m, *y) {
                    (*x, c)
                } else if op != BuiltinId::Divide
                    && let Some(c) = static_real(m, *x)
                {
                    (*y, c)
                } else if matches!(op, BuiltinId::Add | BuiltinId::Sub)
                    && let Some(arg) = polynomial_argument(m, id)
                {
                    (arg, 1.)
                } else {
                    return false;
                };
                if !c.is_finite() || (c == 0.0 && matches!(op, BuiltinId::Mul | BuiltinId::Divide))
                {
                    return false;
                }
                id = next;
            }
            _ => return false,
        }
    }
    false
}

// Failure to prove uncountability does not establish a countable range.
// A finite choice between countable sets is countable for any selector.
fn unresolved_location(m: &Module, id: NodeId, inputs: &[Ref]) -> bool {
    if let Some(t) = boundary_draw_type(m, id, inputs) {
        return reference_measure(t) != Some(Reference::Counting);
    }
    if promoted_input(m, id) {
        return spans_reals(m, id, &[]);
    }
    let Node::Call(call) = m.node(resolve_ref(m, id).0) else {
        return false;
    };
    match (call.head.builtin(), call.args.as_ref()) {
        (Some(BuiltinId::Elementof), [set]) => {
            if let Some(c) = graph::expect_call(m, resolve_ref(m, *set).0, BuiltinId::Interval)
                && let [l, h] = *c.args
                && let (Some(a), Some(b)) = (static_real(m, l), static_real(m, h))
                && a == b
            {
                return false;
            }
            !matches!(
                input_domain(m, id),
                Some(
                    BuiltinId::Integers
                        | BuiltinId::Posintegers
                        | BuiltinId::Nonnegintegers
                        | BuiltinId::Booleans
                )
            )
        }
        (Some(BuiltinId::Ifelse), [cond, left, right]) => match fixed_condition(m, *cond) {
            Some(b) => unresolved_location(m, if b { *left } else { *right }, inputs),
            None => unresolved_location(m, *left, inputs) || unresolved_location(m, *right, inputs),
        },
        (Some(BuiltinId::Mul), xs)
            if xs.iter().any(|&x| {
                static_real(m, x) == Some(0.)
                    || graph::expect_call(m, resolve_ref(m, x).0, BuiltinId::Sub).is_some_and(
                        |c| matches!(c.args.as_ref(), [a, b] if m.structural_eq(*a, *b)),
                    )
            }) =>
        {
            false
        }
        (Some(BuiltinId::Add | BuiltinId::Sub | BuiltinId::Neg), _) => location_terms(m, id)
            .is_none_or(|terms| {
                terms
                    .iter()
                    .any(|&(x, weight)| weight != 0. && unresolved_location(m, x, inputs))
            }),
        (Some(BuiltinId::Pow), [_, c]) if static_real(m, *c) == Some(0.) => false,
        (Some(BuiltinId::Integer | BuiltinId::Floor | BuiltinId::Ceil | BuiltinId::Round), _) => {
            false
        }
        _ => call
            .args
            .iter()
            .copied()
            .chain(call.named.iter().map(|a| a.value))
            .any(|a| unresolved_location(m, a, inputs)),
    }
}

fn kernel_location_error(m: &Module, id: NodeId, inputs: &[Ref]) -> Option<&'static str> {
    // A boundary replaces the draw before any inner law is formed (§04).
    // Its conditional law is a point at that input, not the draw's old law.
    if matches!(m.node(id), Node::Ref(r) if inputs.contains(r)) {
        return spans_reals(m, id, inputs)
            .then_some("no density exists for a kernel with uncountably many point locations");
    }
    let Node::Call(call) = m.node(resolve_ref(m, id).0) else {
        return None;
    };
    if let CallHead::User(head) = call.head
        && let Some(kernel) = crate::kernel::resolve_reified(m, head)
    {
        let mut bound = inputs.to_vec();
        bound.extend(kernel.inputs.iter().map(|(_, r)| *r));
        return kernel_location_error(m, kernel.body, &bound);
    }
    if let Some(base) = reference_base(call) {
        return kernel_location_error(m, base, inputs);
    }
    match call.head.builtin() {
        Some(BuiltinId::Superpose | BuiltinId::Joint | BuiltinId::Record | BuiltinId::Vector) => {
            call.args
                .iter()
                .copied()
                .chain(call.named.iter().map(|a| a.value))
                .find_map(|a| kernel_location_error(m, a, inputs))
        }
        Some(BuiltinId::Iid | BuiltinId::Relabel | BuiltinId::Locscale) => call
            .args
            .first()
            .and_then(|&a| kernel_location_error(m, a, inputs)),
        Some(BuiltinId::Pushfwd) => call
            .args
            .get(1)
            .and_then(|&a| kernel_location_error(m, a, inputs)),
        Some(BuiltinId::Dirac) => {
            let value = named_or_positional(m, call, "value")?;
            if let Some(input) =
                graph::expect_call(m, resolve_ref_chain(m, value).0, BuiltinId::Elementof)
                && let [set] = *input.args
                && graph::expect_call(m, resolve_ref_chain(m, set).0, BuiltinId::Vector).is_some()
            {
                return Some("elementof expects a set, got a vector");
            }
            if spans_reals(m, value, inputs) {
                Some("no density exists for a kernel with uncountably many point locations")
            } else if unresolved_location(m, value, inputs) {
                Some("unsupported reference: cannot determine the kernel's point locations")
            } else {
                None
            }
        }
        _ => None,
    }
}

fn fixed_condition(m: &Module, condition: NodeId) -> Option<bool> {
    if promoted_input(m, condition) {
        return None;
    }
    let condition = resolve_ref(m, condition).0;
    match m.node(condition) {
        Node::Lit(Scalar::Bool(b)) => Some(*b),
        Node::Call(c) => {
            if let (Some(BuiltinId::Lnot), [x]) = (c.head.builtin(), c.args.as_ref()) {
                return Some(!fixed_condition(m, *x)?);
            }
            let [x, y] = *c.args else {
                return None;
            };
            match c.head.builtin()? {
                BuiltinId::Land => return Some(fixed_condition(m, x)? && fixed_condition(m, y)?),
                BuiltinId::Lor => return Some(fixed_condition(m, x)? || fixed_condition(m, y)?),
                _ => {}
            }
            let (x, y) = (static_real(m, x)?, static_real(m, y)?);
            match c.head.builtin()? {
                BuiltinId::Lt => Some(x < y),
                BuiltinId::Le => Some(x <= y),
                BuiltinId::Gt => Some(x > y),
                BuiltinId::Ge => Some(x >= y),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Follow output measures only. A Dirac among a Normal's parameters does not
/// make that Normal atomic, while a real-valued Dirac is never Lebesgue density.
fn superposition_reference(
    m: &mut Module,
    node: NodeId,
    path: &mut Vec<NodeId>,
) -> Option<SuperpositionReference> {
    if path.contains(&node) {
        return None;
    }
    path.push(node);
    let result = (|| {
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(node)
        {
            let rhs = m.declared_binding_rhs(m.binding_by_name(*name)?);
            return superposition_reference(m, rhs, path);
        }
        if let Some(app) = crate::kernel::reduce_kernel_application_bound(
            m,
            node,
            crate::kernel::Substitute::LocalOnly,
        ) {
            return superposition_reference(m, app.body, path);
        }
        let Node::Call(call) = m.node(node).clone() else {
            return None;
        };
        let id = match call.head {
            CallHead::Builtin(op) => CatalogueId::Base(op),
            CallHead::User(_) => graph::constructor_id(m, node)?,
            CallHead::Member(_) | CallHead::Unresolved(_) => return None,
        };
        let op = match id {
            CatalogueId::Base(op) => Some(op),
            CatalogueId::Member(_) => None,
        };
        if let Some(base) = reference_base(&call) {
            return superposition_reference(m, base, path);
        }
        match op {
            Some(BuiltinId::Dirac) => {
                let value = named_or_positional(m, &call, "value")?;
                if let Some(atom) = static_real(m, value).filter(|x| x.is_finite()) {
                    Some(SuperpositionReference::Atoms(vec![atom]))
                } else if let Some(lattice) = integer_lattice(m, value) {
                    Some(SuperpositionReference::IntegerLocations(
                        Vec::new(),
                        vec![lattice],
                    ))
                } else if known_type(m, value).as_ref().is_some_and(boolean_domain) {
                    Some(SuperpositionReference::Counting)
                } else if let Some(values) = static_point(m, value) {
                    Some(SuperpositionReference::VectorAtoms(vec![values], None))
                } else if let Some(choice) =
                    graph::expect_call(m, resolve_ref(m, value).0, BuiltinId::Ifelse)
                {
                    let [cond, yes, no] = *choice.args else {
                        return None;
                    };
                    let locations = match fixed_condition(m, cond) {
                        Some(b) => vec![static_real(m, if b { yes } else { no })?],
                        None if input_domain(m, cond) == Some(BuiltinId::Booleans) => {
                            vec![static_real(m, yes)?, static_real(m, no)?]
                        }
                        None => return None,
                    };
                    Some(SuperpositionReference::Atoms(locations))
                } else {
                    integral_point(m, value).then_some(SuperpositionReference::IntegralPoint)
                }
            }
            Some(BuiltinId::Counting) => Some(SuperpositionReference::Counting),
            Some(BuiltinId::Lebesgue) => Some(SuperpositionReference::Lebesgue),
            Some(BuiltinId::Markovchain | BuiltinId::Kscan) => {
                let ty = m.type_of(node).cloned().or_else(|| {
                    flatppl_infer::infer_expression(m, node, &[])
                        .0
                        .remove(&node)
                })?;
                let Type::Measure { domain, .. } = ty else {
                    return None;
                };
                (reference_measure(&domain) == Some(Reference::Counting))
                    .then_some(SuperpositionReference::Counting)
            }
            Some(BuiltinId::Iid) => {
                let base = factor_reference(m, *call.args.first()?, path)?;
                match base {
                    SuperpositionReference::Lebesgue | SuperpositionReference::Counting => {
                        Some(base)
                    }
                    _ => Some(SuperpositionReference::Product(vec![
                        (None, base);
                        iid_static_size(
                            m, node
                        )?
                    ])),
                }
            }
            Some(BuiltinId::Relabel) => {
                let labels = string_literal_vector(m, resolve_ref(m, *call.args.get(1)?).0)?;
                let base = superposition_reference(m, *call.args.first()?, path)?;
                let mut factors = match base {
                    SuperpositionReference::Product(parts) if parts.len() == labels.len() => parts,
                    SuperpositionReference::Lebesgue
                        if flatppl_infer::measure_chart(m, node)
                            == flatppl_infer::MeasureChart::Deficit(0) =>
                    {
                        vec![(None, base); labels.len()]
                    }
                    _ => return Some(base),
                };
                for ((name, _), label) in factors.iter_mut().zip(labels) {
                    *name = Some(m.intern(&label));
                }
                Some(SuperpositionReference::Product(factors))
            }
            Some(BuiltinId::Pushfwd | BuiltinId::Locscale) => {
                let base = *call.args.get(usize::from(op == Some(BuiltinId::Pushfwd)))?;
                if op == Some(BuiltinId::Pushfwd)
                    && let Some(projection) = recognize_get_projection(m, call.args[0])
                    && let Some(parts) = flatppl_infer::projection::retained(m, base, &projection)
                {
                    let factors: Option<Vec<_>> = parts
                        .into_iter()
                        .map(|(key, law)| Some((key, factor_reference(m, law, path)?)))
                        .collect();
                    return Some(SuperpositionReference::Product(factors?));
                }
                let mut reference = superposition_reference(m, base, path)?;
                match &mut reference {
                    SuperpositionReference::Lebesgue | SuperpositionReference::Counting => {}
                    SuperpositionReference::Atoms(points)
                    | SuperpositionReference::Mixed(points) => {
                        if op == Some(BuiltinId::Pushfwd) {
                            let [f, _] = *call.args else { return None };
                            crate::invert::map_locations(m, f, points)?;
                        } else {
                            let [_, shift, scale] = *call.args else {
                                return None;
                            };
                            let (shift, scale) = (static_real(m, shift)?, static_real(m, scale)?);
                            for x in points {
                                *x = scale * *x + shift;
                                if !x.is_finite() {
                                    return None;
                                }
                            }
                        }
                    }
                    _ => return None,
                }
                Some(reference)
            }
            Some(BuiltinId::Superpose) => {
                SuperpositionReference::common(&summand_references(m, &call.args, path)?)
            }
            Some(BuiltinId::Joint | BuiltinId::Record) => {
                let factors = call
                    .args
                    .iter()
                    .map(|&a| (None, a))
                    .chain(call.named.iter().map(|a| (Some(a.name), a.value)));
                let mut parts = Vec::new();
                for (key, factor) in factors {
                    // Reference conversion projects each positional factor
                    // with one scalar index. A vector block in a flat cat
                    // needs its own slice and overlap proof before conversion.
                    if key.is_none()
                        && matches!(known_type(m, factor), Some(Type::Measure { domain, .. }) if matches!(*domain, Type::Array { .. }))
                    {
                        return None;
                    }
                    parts.push((key, factor_reference(m, factor, path)?));
                }
                Some(SuperpositionReference::Product(parts))
            }
            // A broadcast contributes one reference per cell, including each point mass.
            Some(BuiltinId::Broadcast) => {
                let ctor = CatalogueId::of_const(m.const_ref(*call.args.first()?)?)?;
                if ctor == CatalogueId::Base(BuiltinId::Dirac) {
                    let parts = static_point(m, *call.args.get(1)?)?
                        .into_iter()
                        .map(|x| (None, SuperpositionReference::Atoms(vec![x])))
                        .collect();
                    return Some(SuperpositionReference::Product(parts));
                }
                flatppl_infer::distribution_param_names_of(ctor)?;
                let ty = known_type(m, node)?;
                let Type::Measure { domain, .. } = ty else {
                    return None;
                };
                reference_measure(&domain).map(|reference| match reference {
                    Reference::Lebesgue => SuperpositionReference::Lebesgue,
                    Reference::Counting => SuperpositionReference::Counting,
                })
            }
            _ if flatppl_infer::distribution_param_names_of(id).is_some() => {
                // Applying a row kernel rebuilds its constructor without the
                // original annotations. Infer that expression, not the module.
                let ty = m.type_of(node).cloned().or_else(|| {
                    flatppl_infer::infer_expression(m, node, &[])
                        .0
                        .remove(&node)
                })?;
                let Type::Measure { domain, .. } = ty else {
                    return None;
                };
                reference_measure(&domain).map(|reference| match reference {
                    Reference::Lebesgue => SuperpositionReference::Lebesgue,
                    Reference::Counting => SuperpositionReference::Counting,
                })
            }
            _ => None,
        }
    })();
    path.pop();
    result
}

// A product 0*x cannot give a positive normalizer. It proves zero mass
// only if x is finite. In particular 0*inf is an invalid weight.
#[derive(Clone, Copy)]
enum MassCheck {
    Zero,
    CannotNormalize,
    At(f64),
}

fn folded_real(m: &mut Module, id: NodeId) -> Option<f64> {
    static_real(m, id).or_else(|| match crate::canon::folded_scalar(m, id)? {
        Scalar::Int(x) => Some(x as f64),
        Scalar::Real(x) => Some(x),
        _ => None,
    })
}

fn zero_mass(m: &mut Module, id: NodeId, check: MassCheck) -> bool {
    if let Some(sign) = crate::canon::fixed_sign(m, id) {
        return sign.is_eq();
    }
    if let Some(value) = folded_real(m, id) {
        return value == 0.;
    }
    let id = resolve_ref_chain(m, id).0;
    let Node::Call(call) = m.node(id).clone() else {
        return false;
    };
    match call.head.builtin() {
        Some(BuiltinId::Add) => call.args.iter().all(|&x| zero_mass(m, x, check)),
        Some(BuiltinId::Mul) => {
            call.args.iter().any(|&x| zero_mass(m, x, check))
                && (matches!(check, MassCheck::CannotNormalize)
                    || call.args.iter().all(|&x| {
                        folded_real(m, x).is_some_and(f64::is_finite)
                            || matches!(m.type_of(x), Some(Type::Scalar(ScalarType::Integer)))
                    }))
        }
        _ => false,
    }
}

fn zero_measure(m: &mut Module, law: NodeId, check: MassCheck) -> bool {
    let node = resolve_ref_chain(m, law).0;
    let Node::Call(c) = m.node(node).clone() else {
        return false;
    };
    match (c.head.builtin(), c.args.as_ref()) {
        (Some(BuiltinId::Weighted), [w, inner]) => {
            zero_mass(m, *w, check) || zero_measure(m, *inner, check)
        }
        (Some(BuiltinId::Logweighted), [w, inner]) => {
            folded_real(m, *w) == Some(f64::NEG_INFINITY) || zero_measure(m, *inner, check)
        }
        (Some(BuiltinId::Superpose), parts) if !parts.is_empty() => {
            parts.iter().all(|&part| zero_measure(m, part, check))
        }
        (Some(BuiltinId::Joint | BuiltinId::Record), parts)
            if !matches!(check, MassCheck::At(_)) =>
        {
            parts
                .iter()
                .copied()
                .chain(c.named.iter().map(|arg| arg.value))
                .any(|factor| zero_measure(m, factor, check))
        }
        (Some(BuiltinId::Iid), [inner, _]) if !matches!(check, MassCheck::At(_)) => {
            // An empty product has unit mass even when each factor is zero.
            iid_static_shape(m, node).is_some_and(|shape| !shape.contains(&0))
                && zero_measure(m, *inner, check)
        }
        (Some(BuiltinId::Pushfwd), [_, inner, ..])
        | (Some(BuiltinId::Locscale | BuiltinId::Relabel), [inner, ..])
            if !matches!(check, MassCheck::At(_)) =>
        {
            zero_measure(m, *inner, check)
        }
        (Some(BuiltinId::Truncate), [inner, _]) => {
            zero_measure(m, *inner, check)
                || (matches!(check, MassCheck::CannotNormalize)
                    && tilt::finite_mass_positive(m, node) == Some(false))
        }
        (Some(BuiltinId::Normalize), [inner]) if matches!(check, MassCheck::At(_)) => {
            zero_measure(m, *inner, check)
        }
        _ => {
            let MassCheck::At(x) = check else {
                return false;
            };
            match superposition_reference(m, node, &mut Vec::new()) {
                Some(SuperpositionReference::Atoms(xs) | SuperpositionReference::Mixed(xs)) => {
                    !xs.contains(&x)
                }
                Some(SuperpositionReference::Lebesgue) => {
                    flatppl_infer::measure_chart(m, node) == flatppl_infer::MeasureChart::Deficit(0)
                }
                _ => false,
            }
        }
    }
}

// Empty supports play no part in the common reference or the domain of a
// map. Keep their scores: the ordinary lowering and evaluation of each law
// still have to succeed. A zero-weight location with an image stays in C.
fn active_sum(
    m: &mut Module,
    law: NodeId,
    map: Option<NodeId>,
) -> Result<(NodeId, Vec<NodeId>), RefuseError> {
    let node = resolve_ref_chain(m, law).0;
    let Some(c) = graph::expect_call(m, node, BuiltinId::Superpose) else {
        return Ok((law, Vec::new()));
    };
    if c.args.len() < 2 {
        return Ok((law, Vec::new()));
    }
    let mut parts = Vec::new();
    collect_superposition_components(m, node, &mut parts);
    let mut empty = Vec::new();
    let mut active = Vec::with_capacity(parts.len());
    for part in parts {
        let valid = check_weights(m, part)?;
        if valid && zero_measure(m, part, MassCheck::Zero) {
            use SuperpositionReference::*;
            match superposition_reference(m, part, &mut Vec::new()) {
                Some(Atoms(xs) | Mixed(xs)) => {
                    if let Some(f) = map
                        && xs.iter().all(|&x| {
                            let at = m.alloc(Node::Lit(Scalar::Real(x)));
                            crate::invert::check_atom(m, f, at).is_err()
                        })
                    {
                        empty.push(part);
                        continue;
                    }
                }
                Some(VectorAtoms(..) | IntegralPoint | IntegerLocations(..)) => {}
                _ => {
                    empty.push(part);
                    continue;
                }
            }
        }
        active.push(part);
    }
    match active.as_slice() {
        [] => Ok((law, Vec::new())),
        [only] => Ok((*only, empty)),
        _ if empty.is_empty() => Ok((law, empty)),
        _ => {
            let sum = graph::call(m, BuiltinId::Superpose, &active);
            crate::kernel::annotate_rebuilt(m, sum);
            Ok((sum, empty))
        }
    }
}

// A zero weight annihilates even a pole. Retain the base score so its
// parameter checks and any NaN still reach the caller.
fn zero_log_density(m: &mut Module, score: NodeId) -> NodeId {
    let invalid = graph::call(m, BuiltinId::Isnan, &[score]);
    gate_density(m, invalid, score)
}

fn include_empty_terms(
    m: &mut Module,
    mut score: NodeId,
    empty: &[NodeId],
    point: Option<NodeId>,
) -> Result<NodeId, RefuseError> {
    for &law in empty {
        let term = match point {
            Some(x) => lower_measure_density(m, law, x)?,
            None => empty_image_density(m, law)?,
        };
        let pair = graph::call(m, BuiltinId::Vector, &[score, term]);
        score = graph::call(m, BuiltinId::Logsumexp, &[pair]);
    }
    Ok(score)
}

// A known invalid weight is an error. An unknown weight must stay in
// the emitted expression, even under a zero outer weight.
fn check_weight(m: &mut Module, law: NodeId) -> Result<bool, RefuseError> {
    let node = resolve_ref_chain(m, law).0;
    let Node::Call(call) = m.node(node) else {
        return Ok(true);
    };
    let Some(op @ (BuiltinId::Weighted | BuiltinId::Logweighted)) = call.head.builtin() else {
        return Ok(true);
    };
    let [weight, _] = *call.args else {
        return Ok(false);
    };
    if op == BuiltinId::Weighted
        && let Some(sign) = crate::canon::fixed_sign(m, weight)
    {
        if sign.is_lt() {
            return Err(refuse(node, m, "a measure weight cannot be negative"));
        }
        return Ok(true);
    }
    let Some(value) = folded_real(m, weight) else {
        return Ok(false);
    };
    if value.is_nan() {
        return Err(refuse(node, m, "a measure weight cannot be NaN"));
    }
    if op == BuiltinId::Weighted && value < 0. {
        return Err(refuse(node, m, "a measure weight cannot be negative"));
    }
    Ok(if op == BuiltinId::Logweighted {
        value.exp().is_finite()
    } else {
        value.is_finite()
    })
}

// Both mass evaluation and its diagnostics need the actual parameters of
// an applied law. Preserve inferred failures such as a negative scale.
fn applied_mass_law(m: &mut Module, node: NodeId) -> Option<NodeId> {
    let inner = crate::kernel::reduce_kernel_application(m, node)?;
    let locals = typed_locals(m, inner);
    for (expr, ty) in flatppl_infer::infer_expression(m, inner, &locals).0 {
        if m.type_of(expr).is_none() {
            m.set_type(expr, ty);
        }
    }
    Some(inner)
}

// A zero summand may be discarded only when all its weights and
// normalizations are defined. Otherwise preserve the usual density checks.
pub(crate) fn check_weights(m: &mut Module, law: NodeId) -> Result<bool, RefuseError> {
    let mut valid = true;
    let mut pending = vec![law];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = pending.pop() {
        let node = resolve_ref_chain(m, id).0;
        if !seen.insert(node) {
            continue;
        }
        // Check the same specialized weights as the mass calculation,
        // including a broadcast with no collection axes.
        if let Some(inner) = applied_mass_law(m, node).or_else(|| broadcast::cell_measure(m, node))
        {
            if let Some(Type::Failed(reason)) = m.type_of(inner) {
                return Err(refuse(node, m, reason));
            }
            pending.push(inner);
            continue;
        }
        valid &= check_weight(m, node)?;
        if let Some(inner) = graph::expect_call(m, node, BuiltinId::Normalize)
            .and_then(|call| call.args.first().copied())
        {
            if zero_measure(m, inner, MassCheck::CannotNormalize) {
                return Err(refuse(node, m, "normalize requires nonzero total mass"));
            }
            valid &= closed_form_totalmass(m, inner)
                .and_then(|mass| folded_real(m, mass))
                .is_some_and(|z| z > 0. && z.is_finite());
        }
        let Node::Call(call) = m.node(node) else {
            continue;
        };
        if let (Some(BuiltinId::Ifelse), [cond, left, right]) =
            (call.head.builtin(), call.args.as_ref())
            && let Some(take_left) = fixed_condition(m, *cond)
        {
            pending.push(if take_left { *left } else { *right });
            continue;
        }
        pending.extend(m.node(node).children().into_iter().filter(|&child| {
            is_measure_expr_type(m, child) || is_measure_expr_type(m, resolve_ref_chain(m, child).0)
        }));
    }
    Ok(valid)
}

pub(crate) fn check_normalization(
    m: &mut Module,
    node: NodeId,
    base: NodeId,
) -> Result<(), RefuseError> {
    check_weights(m, base)?;
    if zero_measure(m, base, MassCheck::CannotNormalize) {
        return Err(refuse(node, m, "normalize requires nonzero total mass"));
    }
    Ok(())
}

/// `logdensityof(normalize(M), v)` = `logdensityof(M, v) - logZ`, where
/// `Z = totalmass(M)` must be a **closed-form** deterministic expression — never
/// the `totalmass` query op, which is OUT of FlatPDL (measures are not values).
///
/// Closed-form mass rules include:
/// * If `M` is already a probability measure (`Type::Measure { mass:
///   Mass::Normalized, .. }`) then `Z = 1`, `logZ = 0`, so `normalize(M)` is
///   the identity on the density — it lowers to just `logdensityof(M, v)`.
/// * If `M` is an atomless iid law truncated to the matching ordered set,
///   exchangeability gives `Z = 1/n!`.
/// * If `M` is `truncate(base, interval(lo, hi))` with `base` a **normalized
///   univariate continuous** probability measure (a primitive constructor such as
///   `Normal`, `domain = Scalar(Real)`), `Z = CDF(hi) - CDF(lo)` via the
///   `builtin_touniform` CDF transport (§06 "Density of composed measures", the
///   `normalize` rule `Z = totalmass(M)`): `logZ = log(touniform(base, hi) -
///   touniform(base, lo))`. The `-inf` outside-support gate is already handled by
///   the existing `truncate` lowering, so the emitted density term is just
///   `lower_measure_density(m, m_inner, v)` minus this `logZ`. The base must be
///   univariate-continuous-normalized AND a **leaf** built-in distribution
///   constructor (`Normal`, `Beta`, …), NOT a measure-combinator: the CDF-Z
///   identity holds only there, since `builtin_touniform` is the CDF `F` only for
///   univariate continuous kernels (§07 "Measure kernel evaluation primitives")
///   and the transport is defined only for continuous built-in kernels — use of
///   an undefined transport is a static error (§07 "Measure kernel evaluation
///   primitives"). A base that is NOT univariate-continuous-normalized, or IS
///   univariate-continuous-normalized but a composed combinator, does NOT take
///   this path:
///   - an unnormalized base (e.g. `Lebesgue(reals)`, true `Z = hi − lo`,
///     `touniform` undefined) falls through to the unnormalized refuse below;
///   - a normalized but DISCRETE base (`Binomial`/`Poisson`/`Categorical`,
///     `domain = Scalar(Integer)`) or MULTIVARIATE base (`MvNormal`,
///     `domain = Vector`) has no defined `touniform`, so it refuses with a
///     DISTINCT message (a discrete/multivariate truncation Z — e.g. a CMF /
///     finite-support sum — is a legitimate future follow-on, not an invalid
///     model), rather than mislowering to an undefined transport;
///   - a composed/`pushfwd` base (e.g. `pushfwd(exp_bijection, Normal(0,1))`, a
///     truncated log-normal) whose head is a measure-combinator, not a leaf
///     kernel, has no defined `touniform` head — it refuses with its OWN
///     leaf-constructor message ([`base_is_measure_combinator`]).
///
/// * If `M = logweighted(x → logdensityof(g2, x), g1)` is a POINTWISE PRODUCT OF
///   TWO GAUSSIANS (`g1`, `g2` both `Normal`), the normalizer is the Gaussian
///   overlap integral — itself a Gaussian (§08 Normal):
///   `Z = ∫ N(x; μ1, σ1)·N(x; μ2, σ2) dx = N(μ1; μ2, sqrt(σ1² + σ2²))`. So the
///   density is `logdensityof(g1, v) + logdensityof(g2, v) − logZ`, with
///   `logZ = logdensityof(Normal(mu = μ2, sigma = sqrt(σ1² + σ2²)), μ1)`
///   ([`recognize_gaussian_product`]). Only this exact shape takes the path —
///   any other `logweighted` base (a non-`Gaussian` factor, or ℓ scoring g2 at
///   something other than the reified argument) falls through to the refuse.
///
/// * If `M = truncate(weighted(x → polynomial(c, x), Lebesgue(reals)),
///   interval(lo, hi))` — a POLYNOMIAL DENSITY over a bounded interval, the shape
///   a HS3 `polynomial_dist` imports to — then `Z = ∫_lo^hi p(x) dx` is the
///   term-wise power rule on §07's coefficient order
///   ([`polynomial_interval_mass`]). Both endpoints must be static and finite; an
///   unbounded interval gives the polynomial infinite mass and refuses with its
///   own message.
///
/// Any other unnormalized `M` (`Finite`, `LocallyFinite`, a non-truncate
/// combinator, a `logweighted` that is not a Gaussian product, …) has no
/// closed-form mass rule here, so we **refuse** rather than emit `totalmass`
/// (refuse-don't-mislower).
///
/// Interval normalization requires finite log mass. A zero interval mass is
/// valid for a bin, but cannot normalize a measure.
fn lower_normalize(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    atoms: &[f64],
) -> Result<NodeId, RefuseError> {
    if let Some(base) =
        graph::expect_call(m, node, BuiltinId::Normalize).and_then(|c| c.args.first().copied())
    {
        check_normalization(m, node, base)?;
    }
    if let Some(posterior) =
        flatppl_model_analysis::posterior::normalized_conjugate_product(m, node)
    {
        let matching_fields = flatppl_core::calling::splat_fields(m, v).is_some_and(|labels| {
            labels.len() == posterior.fields.len()
                && posterior
                    .fields
                    .iter()
                    .all(|field| labels.contains(&field.field))
        });
        if !matching_fields {
            return Err(refuse(
                v,
                m,
                "a conjugate posterior point must have the prior's fields",
            ));
        }
        let mut scores = Vec::with_capacity(posterior.fields.len());
        for field in posterior.fields {
            let point = flatppl_core::calling::project_field(m, v, field.field);
            scores.push(lower_measure_density_at(
                m,
                field.distribution,
                point,
                VariateOrigin::Other,
            )?);
        }
        let score = flatppl_core::graph::fold_add(m, &scores);
        return Ok(exponential_tilt::guard(m, score, posterior.valid));
    }
    if let Some(block) = flatppl_model_analysis::posterior::gaussian_block::normalized(m, node) {
        let matching_fields = flatppl_core::calling::splat_fields(m, v).is_some_and(|labels| {
            labels.len() == block.fields.len() && block.fields.iter().all(|f| labels.contains(f))
        });
        if !matching_fields {
            return Err(refuse(
                v,
                m,
                "a Gaussian posterior point must have the prior's fields",
            ));
        }
        let fields: Vec<_> = block
            .fields
            .iter()
            .map(|&field| flatppl_core::calling::project_field(m, v, field))
            .collect();
        let point = graph::call(m, BuiltinId::Vector, &fields);
        return Ok(block.log_density(m, point));
    }
    if let Some(law) = exponential_tilt::recognize(m, node) {
        if !atoms.is_empty() && !law.integer {
            let score =
                lower_measure_density_in_reference(m, law.measure, v, VariateOrigin::Other, atoms)?;
            return Ok(exponential_tilt::guard(m, score, law.valid));
        }
        return exponential_tilt::density(m, law, v);
    }
    if let Some((base, valid)) = normalized_scalar_weight(m, node) {
        let score = lower_measure_density_in_reference(m, base, v, VariateOrigin::Other, atoms)?;
        return Ok(exponential_tilt::guard(m, score, valid));
    }
    let m_inner = {
        let c = graph::expect_call(m, node, BuiltinId::Normalize)
            .ok_or_else(|| refuse(node, m, "expected normalize"))?;
        if c.args.len() != 1 {
            return Err(refuse(node, m, "normalize expects 1 arg"));
        }
        c.args[0]
    };

    // Read the inferred total-mass class of M. Resolve the alias chain
    // so `m = Normal(...)` referenced by name is classified by the
    // constructor's mass, not the (typeless) ref node.
    let (m_inner_resolved, _) = resolve_ref(m, m_inner);
    let inner_mass = match m.type_of(m_inner_resolved) {
        Some(Type::Measure { mass, .. }) => Some(*mass),
        _ => None,
    };

    if let Some(valid) = unit_mixture(m, m_inner_resolved) {
        let density =
            lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
        return Ok(exponential_tilt::checked_mass(m, density, valid));
    }
    if inner_mass == Some(Mass::Normalized) {
        // Probability measure: Z = 1, logZ = 0. `normalize(M)` ≡ density(M, v).
        return lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms);
    }

    // A positive scalar factor cancels on restriction as well. Keep its
    // validity check, then use the base law's interval mass in log space.
    if let Some((base, set)) = graph::expect_call(m, m_inner_resolved, BuiltinId::Truncate)
        .and_then(|call| match call.args.as_ref() {
            [base, set] => Some((*base, *set)),
            _ => None,
        })
        && let Some((base, valid)) = scalar_probability_base(m, base)
    {
        let cut = graph::call(m, BuiltinId::Truncate, &[base, set]);
        let normalized = graph::call(m, BuiltinId::Normalize, &[cut]);
        let score = lower_normalize(m, normalized, v, atoms)?;
        return Ok(exponential_tilt::guard(m, score, valid));
    }

    if let Some(correction) = tilt::ordered_log_factorial(m, m_inner, tilt::Use::Restriction) {
        let density =
            lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
        return Ok(graph::call(m, BuiltinId::Add, &[density, correction]));
    }

    if let Some((log_z, true)) = composite_log_mass(m, m_inner_resolved)? {
        let density =
            lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
        return Ok(checked_mass_ratio(m, density, log_z));
    }

    // Closed-form Z for a truncated univariate measure: Z = CDF(hi) − CDF(lo),
    // via the builtin_touniform (CDF) transport (§06 "Density of composed
    // measures"). Extract the truncate/interval shape and its endpoints BEFORE any
    // mutable builds below (immutable reads of `m` must precede `m.alloc`/`build_*`
    // calls).
    //
    // `non_interval_truncation_set` distinguishes "this IS a `truncate(base, set)`
    // node, but `set` is not a literal `interval(lo, hi)` call" (e.g. a named set
    // like `posreals`/`nonnegreals`) from "the outer node is not a `truncate` at
    // all" — the former gets its own refusal, rather than falling through to
    // the generic unnormalized-measure message, which would misleadingly imply
    // the base itself is the problem.
    let mut non_interval_truncation_set = false;
    let truncate_shape: Option<(NodeId, NodeId, NodeId)> = {
        if let Some(tc) = graph::expect_call(m, m_inner_resolved, BuiltinId::Truncate) {
            if tc.args.len() == 2 {
                let (base, set) = (tc.args[0], tc.args[1]);
                // Resolve the alias chain: a truncation set is usually a named
                // binding (`window = interval(0.0, 10.0)`), and the interval is
                // then its RHS rather than the argument node itself.
                let (set, _) = resolve_ref(m, set);
                if let Some(ic) = graph::expect_call(m, set, BuiltinId::Interval) {
                    if ic.args.len() == 2 {
                        Some((base, ic.args[0], ic.args[1]))
                    } else {
                        None
                    }
                } else {
                    non_interval_truncation_set = true;
                    None
                }
            } else {
                None
            }
        } else {
            None
        }
    };

    if let Some(cut) = graph::expect_call(m, m_inner_resolved, BuiltinId::Truncate)
        && let [base, _] = *cut.args
        && applied_point(m, base).is_some()
        && let Some(mass) = closed_form_totalmass(m, m_inner_resolved)
    {
        let density =
            lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
        let log_z = log_nonnegative_mass(m, mass);
        return Ok(checked_mass_ratio(m, density, log_z));
    }

    if let Some((base, lo, hi)) = truncate_shape
        && let Some(log_z) = integral::positive_count_log_mass(m, base, lo, hi)
    {
        let density = lower_measure_density(m, m_inner, v)?;
        return Ok(checked_mass_ratio(m, density, log_z));
    }
    // A discrete law keeps the atoms of S, a static interval or a §03 named set.
    if let Some((base, lo, hi)) = integral::discrete_truncate(m, m_inner_resolved)
        && let Some(log_z) = integral::discrete_log_mass(m, base, lo, hi)
    {
        let density =
            lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
        return Ok(checked_mass_ratio(m, density, log_z));
    }

    if non_interval_truncation_set {
        return Err(RefuseError {
            node,
            construct: "normalize".to_string(),
            reason: "normalize(truncate): cannot use the interval(lo, hi) formula or establish \
                     the ordered permutation mass"
                .to_string(),
        });
    }

    if let Some((base, lo, hi)) = truncate_shape {
        // The CDF-Z identity `Z = touniform(base, hi) − touniform(base, lo) =
        // totalmass(truncate(base, S))` (§06 "Density of composed measures", the
        // `normalize` rule `Z = totalmass(M)`) holds ONLY when `base` is a
        // normalized *univariate continuous* probability measure — `builtin_touniform`
        // is the CDF `F` only for univariate continuous kernels (§07 "Measure
        // kernel evaluation primitives") and the transport is defined only for
        // continuous built-in kernels; use of an undefined transport is a static
        // error (§07 "Measure kernel evaluation primitives"). So the base must be
        // BOTH `Mass::Normalized` AND have a real (continuous) SCALAR domain:
        // * an unnormalized base (e.g. `Lebesgue(reals)`) has true `Z = hi − lo`
        //   and no `touniform` — the CDF path would mislower;
        // * a normalized *discrete* base (`Binomial`/`Poisson`/`Categorical`,
        //   `domain = Scalar(Integer)`) or a normalized *multivariate* base
        //   (`MvNormal`, `domain = Vector`) has NO defined `touniform` transport,
        //   so `builtin_touniform(base, …)` is an undefined transport / silent
        //   mislowering that still passes `is_flatpdl`.
        // If the base is not univariate-continuous-normalized, do NOT take the
        // CDF-Z path — fall through to the refuse below (exactly as the
        // unnormalized `Lebesgue` base already does).
        let (base_resolved, _) = resolve_ref(m, base);
        let base_ty = m.type_of(base_resolved);
        let base_normalized = matches!(
            base_ty,
            Some(Type::Measure {
                mass: Mass::Normalized,
                ..
            })
        );
        let base_univariate_continuous = matches!(
            base_ty,
            Some(Type::Measure { domain, mass: Mass::Normalized })
                if matches!(**domain, Type::Scalar(ScalarType::Real))
        );
        // The type gate above is necessary but NOT sufficient: `kernel_and_input`
        // emits `builtin_touniform(<head>, …)` for ANY `CallHead::Builtin` head,
        // so a *composed* base whose head is a measure-combinator (`pushfwd`,
        // `weighted`, `superpose`, …) — e.g. a truncated log-normal
        // `pushfwd(exp_bijection, Normal(0,1))` — would emit
        // `builtin_touniform(pushfwd, …)`, an UNDEFINED transport (a static error,
        // §07 "Measure kernel evaluation primitives"). `touniform` is the CDF only
        // for a *leaf* built-in distribution kernel (`Normal`, `Beta`, …), never a
        // measure-algebra combinator. A combinator base may even infer to
        // `Scalar(Real)`, passing the type gate — so we must reject it on its HEAD,
        // not rely on downstream re-inference. Refuse with a message DISTINCT from
        // the discrete/multivariate one below.
        if base_univariate_continuous
            && let Some(log_z) = locscale_log_interval_mass(m, base_resolved, lo, hi)
        {
            let density =
                lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
            return Ok(normalized_logdensity(m, density, log_z));
        }
        if base_univariate_continuous && base_is_measure_combinator(m, base_resolved) {
            return Err(RefuseError {
                node,
                construct: "normalize".to_string(),
                reason: "normalize(truncate): closed-form Z needs a leaf built-in distribution \
                         base; a composed/pushfwd base has no defined touniform transport"
                    .to_string(),
            });
        }
        if is_atomless_scalar_leaf(m, base_resolved) {
            let density =
                lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?; // truncate handles the -inf gate
            let log_z = graph::call(m, BuiltinId::LogIntervalMass, &[base_resolved, lo, hi]);
            return Ok(normalized_logdensity(m, density, log_z));
        }
        if base_normalized {
            // Normalized but NOT univariate continuous — a discrete base
            // (`Binomial`/`Poisson`/`Categorical`, `domain = Scalar(Integer)`) or a
            // multivariate base (`MvNormal`, `domain = Vector`). This is a valid
            // model, but its closed-form Z is NOT `builtin_touniform(base, hi) −
            // touniform(base, lo)`: `touniform` is the CDF `F` only for a univariate
            // *continuous* kernel (§07 "Measure kernel evaluation primitives"), and use of the
            // transport on a non-continuous / multivariate kernel is a static error
            // there — plus `Z = F(hi) − F(lo)` is a univariate identity regardless.
            // Refuse with its OWN message (a discrete/multivariate truncation Z —
            // e.g. a CMF / finite-support sum — is a legitimate future follow-on),
            // distinct from the unnormalized-base refuse below.
            return Err(RefuseError {
                node,
                construct: "normalize".to_string(),
                reason: "normalize(truncate): closed-form Z via builtin_touniform is only \
                         defined for a univariate continuous base (touniform is the CDF only \
                         there, §07); a discrete base needs static interval bounds that leave \
                         at most 256 atoms to sum, and a multivariate base has no closed-form \
                         Z yet"
                    .to_string(),
            });
        }
    }

    // Closed-form Z for a POINTWISE PRODUCT OF TWO GAUSSIANS:
    // `normalize(logweighted(x → logdensityof(g2, x), g1))` with `g1`, `g2` both
    // `Normal` is `N(x; μ1, σ1)·N(x; μ2, σ2) / Z`, whose normalizer is the
    // Gaussian overlap integral — itself a Gaussian (§08 Normal):
    //   Z = ∫ N(x; μ1, σ1)·N(x; μ2, σ2) dx = N(μ1; μ2, sqrt(σ1² + σ2²)).
    // So `logdensityof(prod, v)` = logdensityof(g1, v) + logdensityof(g2, v) −
    // logZ, with logZ = logdensityof(Normal(mu = μ2, sigma = sqrt(σ1² + σ2²)), μ1)
    // (symmetric in g1/g2). The recognizer below matches ONLY this exact shape
    // (both factors `Normal`, ℓ a reified `x → logdensityof(g2, x)` scoring g2 AT
    // the variate); any OTHER `logweighted` base falls through to the refuse (a
    // non-Gaussian factor has no Gaussian-overlap Z — refuse-don't-mislower).
    if let Some(gp) = recognize_gaussian_product(m, m_inner_resolved) {
        // g1's density at the variate. `gp.g1` is the base's ORIGINAL (typed)
        // `Normal` constructor, so `build_density_term`'s domain-kind guard fires
        // if the variate is somehow not the Gaussians' scalar domain — the product
        // here is over a scalar variate, so a non-scalar `v` refuses (both factors
        // share `v`, so g1's guard suffices).
        let t1 = lower_measure_density_in_reference(m, gp.g1, v, VariateOrigin::Other, atoms)?;
        // g2's density at the variate. g2's factor is read as `(μ2, σ2)` value
        // nodes (the reified body may already be lowered to `builtin_logdensityof`,
        // so there is no g2 constructor node to reuse); rebuild the constructor.
        let g2_ctor = build_normal_ctor(m, gp.mu2, gp.sigma2);
        let t2 = lower_measure_density_in_reference(m, g2_ctor, v, VariateOrigin::Other, atoms)?;
        // logZ stddev = sqrt(add(pow(σ1, 2), pow(σ2, 2))): the overlap variance is
        // the SUM of the two variances (§08 Normal), not their difference.
        let two_a = m.alloc(Node::Lit(Scalar::Real(2.0)));
        let var1 = graph::call(m, BuiltinId::Pow, &[gp.sigma1, two_a]);
        let two_b = m.alloc(Node::Lit(Scalar::Real(2.0)));
        let var2 = graph::call(m, BuiltinId::Pow, &[gp.sigma2, two_b]);
        let var_sum = graph::call(m, BuiltinId::Add, &[var1, var2]);
        let overlap_sigma = graph::call(m, BuiltinId::Sqrt, &[var_sum]);
        // logZ = logdensityof(Normal(mu = μ2, sigma = overlap_sigma), μ1). The
        // synthetic constructor is freshly built (untyped) so `build_density_term`
        // scores it as a leaf Normal at the scalar point μ1.
        let overlap_normal = build_normal_ctor(m, gp.mu2, overlap_sigma);
        let log_z = build_density_term(m, overlap_normal, gp.mu1)?;
        let sum = graph::call(m, BuiltinId::Add, &[t1, t2]);
        return Ok(graph::call(m, BuiltinId::Sub, &[sum, log_z]));
    }

    // For scalar weights the mass of the sum is Σ wᵢ Mᵢ(Ω).
    // Only unit-mass terms contribute their weight alone.
    if let Some(weights) = weighted_component_masses(m, m_inner_resolved) {
        let z = fold_add(m, &weights);
        if zero_mass(m, z, MassCheck::CannotNormalize) {
            return Err(refuse(node, m, "normalize requires nonzero total mass"));
        }
        let sup_density =
            lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
        let log_z = match stable_component_logs(m, &weights) {
            Some(logs) => graph::call(m, BuiltinId::Logsumexp, &[logs]),
            None => graph::call(m, BuiltinId::Log, &[z]),
        };
        return Ok(normalized_mixture_density(m, sup_density, z, log_z));
    }

    // Proper components have unit mass, so the normalizer sums the weights
    // over the full broadcast, including singleton expansion.
    if let Some(z) = recognize_markov_ksuperpose(m, m_inner_resolved) {
        let mix_density =
            lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
        let log_z = graph::call(m, BuiltinId::Log, &[z]);
        return Ok(normalized_mixture_density(m, mix_density, z, log_z));
    }

    // Closed-form Z for a POLYNOMIAL DENSITY over a bounded interval:
    // Integrate a polynomial over the intersection of its reference support
    // and outer truncations. The existing density lowering retains support gates.
    if let Some(shape) = recognize_polynomial_over_interval(m, m_inner_resolved) {
        if let Some((lo, hi)) = bounded_interval_endpoints(m, &shape) {
            if lo >= hi {
                return Err(RefuseError {
                    node,
                    construct: "normalize".to_string(),
                    reason: "normalize of an empty polynomial support has zero mass".to_string(),
                });
            }
            let density =
                lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
            let z = polynomial_interval_mass(m, &shape.coefficients, lo, hi);
            let log_z = graph::call(m, BuiltinId::Log, &[z]);
            return Ok(normalized_logdensity(m, density, log_z));
        }
        if shape
            .intervals
            .iter()
            .all(|&(lo, hi)| static_real(m, lo).is_some() && static_real(m, hi).is_some())
        {
            return Err(RefuseError {
                node,
                construct: "normalize".to_string(),
                reason: "normalize(truncate(weighted(polynomial, Lebesgue))): closed-form Z \
                         needs both interval endpoints static and finite; a polynomial has \
                         infinite mass over an unbounded interval, and §06 requires Z finite \
                         and nonzero"
                    .to_string(),
            });
        }
        // Dynamic bounds retain the existing explicit numerical-integral route.
    }

    let start = m.node_count();
    if let Some(normalizer) = integral::mass(m, m_inner) {
        let log_z = normalizer?;
        let checked = integral::log_mass_for_check(m, start, log_z);
        let density =
            lower_measure_density_in_reference(m, m_inner, v, VariateOrigin::Other, atoms)?;
        if checked != log_z {
            // A failed lane keeps its NaN score and zero pullback.
            let score = normalized_logdensity(m, density, log_z);
            return Ok(with_normalizer_check(m, score, checked));
        }
        return Ok(checked_mass_ratio(m, density, log_z));
    }

    // No closed-form or numerical rule covers this measure.
    Err(RefuseError {
        node,
        construct: "normalize".to_string(),
        reason: "normalize of an unnormalized measure needs a closed-form mass rule; \
                 `totalmass` is not FlatPDL"
            .to_string(),
    })
}

fn normalized_mixture_density(m: &mut Module, density: NodeId, z: NodeId, log_z: NodeId) -> NodeId {
    // Keep a proved positive sum in its original form. A sum of live
    // component masses can vanish even when each summand is admissible.
    if crate::canon::fixed_sign(m, z).is_some_and(|sign| sign.is_gt()) {
        return graph::call(m, BuiltinId::Sub, &[density, log_z]);
    }
    checked_mass_ratio(m, density, log_z)
}

fn checked_mass_ratio(m: &mut Module, density: NodeId, log_z: NodeId) -> NodeId {
    let score = graph::call(m, BuiltinId::Sub, &[density, log_z]);
    with_normalizer_check(m, score, log_z)
}

fn with_normalizer_check(m: &mut Module, value: NodeId, log_z: NodeId) -> NodeId {
    if static_real(m, log_z).is_some_and(f64::is_finite) {
        return value;
    }
    let finite = graph::call(m, BuiltinId::Isfinite, &[log_z]);
    exponential_tilt::checked_mass(m, value, finite)
}

fn normalized_logdensity(m: &mut Module, density: NodeId, log_z: NodeId) -> NodeId {
    let score = graph::call(m, BuiltinId::Sub, &[density, log_z]);
    let finite = graph::call(m, BuiltinId::Isfinite, &[log_z]);
    exponential_tilt::guard(m, score, finite)
}

/// A scalar weighting of a probability law has mass w (or exp(logw)).
/// Normalization removes that weight only where the mass is finite and positive.
/// Keep the validity predicate separate from the cancelled density arithmetic.
pub(crate) fn normalized_scalar_weight(m: &mut Module, node: NodeId) -> Option<(NodeId, NodeId)> {
    let node = resolve_ref_chain(m, node).0;
    let call = graph::expect_call(m, node, BuiltinId::Normalize)?;
    let [inner] = *call.args else { return None };
    scalar_probability_base(m, inner)
}

fn scalar_probability_base(m: &mut Module, mut current: NodeId) -> Option<(NodeId, NodeId)> {
    let mut valid = None;
    for _ in 0..=m.node_count() {
        let (base, check) = scalar_weight_guard(m, current)?;
        valid = Some(match valid {
            None => check,
            Some(previous) => graph::call(m, BuiltinId::Land, &[previous, check]),
        });
        if matches!(
            m.type_of(resolve_ref_chain(m, base).0),
            Some(Type::Measure {
                mass: Mass::Normalized,
                ..
            })
        ) {
            return Some((base, valid?));
        }
        current = base;
    }
    None
}

fn scalar_weight_guard(m: &mut Module, inner: NodeId) -> Option<(NodeId, NodeId)> {
    let inner = resolve_ref_chain(m, inner).0;
    let logarithmic = match builtin_op(m, inner)? {
        BuiltinId::Weighted => false,
        BuiltinId::Logweighted => true,
        _ => return None,
    };
    let Node::Call(call) = m.node(inner) else {
        return None;
    };
    let [weight, base] = *call.args else {
        return None;
    };
    let resolved_base = resolve_ref_chain(m, base).0;
    if m.type_of(weight).is_none() || m.type_of(resolved_base).is_none() {
        // Callback substitution rebuilds these nodes without their annotations.
        let mut inferred = flatppl_infer::infer_expression(m, inner, &[]).0;
        for node in [weight, resolved_base] {
            if m.type_of(node).is_none()
                && let Some(ty) = inferred.remove(&node)
            {
                m.set_type(node, ty);
            }
        }
    }
    if !matches!(
        m.type_of(weight),
        Some(Type::Scalar(ScalarType::Real | ScalarType::Integer))
    ) {
        return None;
    }
    let literal = match m.node(weight) {
        Node::Lit(Scalar::Real(value)) => Some(*value),
        Node::Lit(Scalar::Int(value)) => Some(*value as f64),
        _ => None,
    };
    let valid = if !logarithmic && let Some(log) = linked_log_weight(m, weight) {
        graph::call(m, BuiltinId::Isfinite, &[log])
    } else if let Some(value) = literal {
        m.alloc(Node::Lit(Scalar::Bool(
            value.is_finite() && (logarithmic || value > 0.0),
        )))
    } else if !logarithmic
        && matches!(
            crate::canon::folded_weight(m, weight),
            Some(crate::canon::FoldedWeight::Log(_))
        )
    {
        // Forming a strictly positive constant in linear space can underflow.
        m.alloc(Node::Lit(Scalar::Bool(true)))
    } else {
        let finite = graph::call(m, BuiltinId::Isfinite, &[weight]);
        if logarithmic {
            finite
        } else {
            let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
            let positive = graph::call(m, BuiltinId::Gt, &[weight, zero]);
            graph::call(m, BuiltinId::Land, &[finite, positive])
        }
    };
    Some((base, valid))
}

/// Join only collection axes; nested element axes remain inside each cell.
pub(crate) fn broadcast_collection_shape(m: &Module, operands: &[NodeId]) -> Option<Vec<Dim>> {
    let mut shape: Option<Vec<Dim>> = None;
    for &operand in operands {
        let axes = match m.type_of(operand) {
            Some(Type::Array { shape, .. }) => Some(shape.to_vec()),
            Some(Type::Table { nrows, .. }) => Some(vec![*nrows]),
            _ => None,
        };
        if let Some(axes) = axes {
            shape = Some(match shape {
                None => axes,
                Some(previous) => {
                    if previous.len() != axes.len() {
                        return None;
                    }
                    previous
                        .into_iter()
                        .zip(axes)
                        .map(|(a, b)| match (a, b) {
                            (a, b) if a == b => Some(a),
                            (Dim::Static(1), b) => Some(b),
                            (a, Dim::Static(1)) => Some(a),
                            (Dim::Dynamic, _) | (_, Dim::Dynamic) => Some(Dim::Dynamic),
                            _ => None,
                        })
                        .collect::<Option<Vec<_>>>()?
                }
            });
        }
    }
    Some(shape.unwrap_or_default())
}

/// For proper components the normalizer is the sum of the expanded weights.
fn recognize_markov_ksuperpose(m: &mut Module, node: NodeId) -> Option<NodeId> {
    let call = graph::expect_call(m, node, BuiltinId::Ksuperpose)?.clone();
    let (&component, tail) = call.args.split_first()?;
    let (&weights, positional) = tail.split_first()?;
    let (resolved, _) = resolve_ref(m, component);
    let proper = match m.type_of(component).or_else(|| m.type_of(resolved)) {
        Some(Type::Kernel {
            mass: Mass::Normalized,
            ..
        }) => true,
        _ => match *m.node(resolved) {
            Node::Const(sym)
            | Node::Ref(Ref {
                ns: RefNs::Module(_),
                name: sym,
            }) => {
                flatppl_infer::builtin_catalogue().distribution_mass(m.resolve(sym))
                    == Some(Mass::Normalized)
                    || m.resolve(sym) == "Dirac"
            }
            _ => false,
        },
    };
    if !proper {
        return None;
    }
    let operands: Vec<_> = std::iter::once(weights)
        .chain(positional.iter().copied())
        .chain(
            call.named
                .iter()
                .filter(|a| a.kind == NamedKind::Kwarg)
                .map(|a| a.value),
        )
        .collect();
    let shape = broadcast_collection_shape(m, &operands)?;
    if shape.contains(&Dim::Static(0)) {
        return Some(m.alloc(Node::Lit(Scalar::Real(0.0))));
    }
    let expanded = ksuperpose_expanded_weights(m, &operands, &shape)?;
    if shape.is_empty() {
        return Some(expanded);
    }
    Some(graph::call(m, BuiltinId::Sum, &[expanded]))
}

/// The weights of every broadcast element, in the broadcast shape. `operands`
/// starts with the weights; `shape` is their joint broadcast shape.
pub(crate) fn ksuperpose_expanded_weights(
    m: &mut Module,
    operands: &[NodeId],
    shape: &[Dim],
) -> Option<NodeId> {
    let weights = *operands.first()?;
    let weight_shape = match m.type_of(weights) {
        Some(Type::Array { shape, .. }) => shape.to_vec(),
        _ => Vec::new(),
    };
    let unexpanded = shape == weight_shape && shape.iter().all(|d| matches!(d, Dim::Static(_)));
    if shape.is_empty() || unexpanded {
        return Some(weights);
    }
    let mut inputs = Vec::new();
    let mut args = Vec::new();
    let mut weight_cell = weights;
    for (i, &operand) in operands.iter().enumerate() {
        if m.type_of(operand).is_some_and(|t| outer_rank(t) > 0) {
            let cell = broadcast::cell_input(m, operand, &mut inputs, &mut args).ok()?;
            if i == 0 {
                weight_cell = cell;
            }
        }
    }
    Some(broadcast::map_body(
        m,
        weight_cell,
        inputs,
        args,
        shape.len(),
    ))
}

// A query, derivative or applied kernel can supply a probability directly.
// In that case the defining link no longer gives its value.
fn weight_expression(m: &Module, weight: NodeId) -> Option<NodeId> {
    let (id, binding) = resolve_ref(m, weight);
    if let Some(binding) = binding {
        let name = m.binding(binding).name;
        let inputs = if m.has_graph_ad() {
            crate::query_analysis::input_names(m)
        } else {
            crate::canon::promoted_input_names(m)
        };
        if inputs.contains(&name)
            || matches!(m.node(weight), Node::Ref(r)
                if m.alias_chain(r.name).iter().any(|&a| m.is_conditioned_input(a)))
        {
            return None;
        }
    }
    Some(id)
}

fn complement_of(m: &Module, weight: NodeId) -> Option<NodeId> {
    let c = graph::expect_call(m, weight_expression(m, weight)?, BuiltinId::Sub)?;
    let [one, p] = *c.args else { return None };
    (static_real(m, weight_expression(m, one)?) == Some(1.0)).then_some(p)
}

enum WeightLink {
    Exp(NodeId),
    Logit(NodeId),
    Complement(NodeId),
}

// Read the link before the probability or its complement rounds to zero.
fn weight_link(m: &Module, weight: NodeId) -> Option<WeightLink> {
    let id = weight_expression(m, weight)?;
    let Node::Call(call) = m.node(id) else {
        return None;
    };
    match (call.head.builtin()?, call.args.as_ref()) {
        (BuiltinId::Exp, &[x]) => Some(WeightLink::Exp(x)),
        (BuiltinId::Invlogit, &[x]) => Some(WeightLink::Logit(x)),
        (BuiltinId::Sub, _) => {
            let p = weight_expression(m, complement_of(m, id)?)?;
            let link = graph::expect_call(m, p, BuiltinId::Invlogit)?;
            let [x] = *link.args else { return None };
            Some(WeightLink::Complement(x))
        }
        _ => None,
    }
}

fn linked_log_weight(m: &mut Module, weight: NodeId) -> Option<NodeId> {
    let negative = match weight_link(m, weight)? {
        WeightLink::Exp(x) => return Some(x),
        WeightLink::Logit(x) => graph::call(m, BuiltinId::Neg, &[x]),
        WeightLink::Complement(x) => x,
    };
    let penalty = graph::call(m, BuiltinId::Softplus, &[negative]);
    Some(graph::call(m, BuiltinId::Neg, &[penalty]))
}

/// Return the log of a single scalar factor, before multiplying by the base mass.
pub(crate) fn component_logmass(m: &mut Module, id: NodeId) -> Result<NodeId, RefuseError> {
    let law = resolve_ref_chain(m, id).0;
    check_weight(m, law)?;
    let Node::Call(call) = m.node(law) else {
        return Err(refuse(law, m, "expected a weighted measure"));
    };
    let [w, _] = *call.args else {
        return Err(refuse(law, m, "expected a scalar weight"));
    };
    if weight_is_variate_dependent(m, w) {
        return Err(refuse(
            law,
            m,
            "a variate-dependent weight needs an integral",
        ));
    }
    if call.head.builtin() == Some(BuiltinId::Logweighted) {
        return Ok(w);
    }
    Ok(match crate::canon::folded_weight(m, w) {
        Some(crate::canon::FoldedWeight::Zero) => {
            m.alloc(Node::Lit(Scalar::Real(f64::NEG_INFINITY)))
        }
        Some(crate::canon::FoldedWeight::Log(log)) => log,
        // Keep the live factor visible to the derivative of logsumexp.
        // A separate zero branch would erase its one-sided derivative.
        None => linked_log_weight(m, w).unwrap_or_else(|| graph::call(m, BuiltinId::Log, &[w])),
    })
}

/// The flag selects log-space normalization only when a weight needs it.
/// Ordinary mixtures keep their simpler linear normalizer.
fn composite_log_mass(m: &mut Module, law: NodeId) -> Result<Option<(NodeId, bool)>, RefuseError> {
    let node = resolve_ref_chain(m, law).0;
    let Node::Call(c) = m.node(node).clone() else {
        return Ok(None);
    };
    match (c.head.builtin(), c.args.as_ref()) {
        (Some(op @ (BuiltinId::Weighted | BuiltinId::Logweighted)), &[w, base])
            if !weight_is_variate_dependent(m, w) =>
        {
            let Some((inner, special)) = composite_log_mass(m, base)? else {
                return Ok(None);
            };
            let log = component_logmass(m, node)?;
            let required = special
                || op == BuiltinId::Logweighted
                || weight_link(m, w).is_some()
                || matches!(
                    crate::canon::folded_weight(m, w),
                    Some(crate::canon::FoldedWeight::Log(_))
                );
            Ok(Some((
                graph::call(m, BuiltinId::Add, &[log, inner]),
                required,
            )))
        }
        (Some(BuiltinId::Iid), &[base, _]) if iid_static_size(m, node).is_some() => {
            let n = iid_static_size(m, node).unwrap();
            let Some((log, _)) = composite_log_mass(m, base)? else {
                return Ok(None);
            };
            let count = m.alloc(Node::Lit(Scalar::Int(n as i64)));
            Ok(Some((graph::call(m, BuiltinId::Mul, &[log, count]), true)))
        }
        (Some(BuiltinId::Joint), _) => {
            let mut logs = Vec::new();
            for part in c
                .args
                .iter()
                .copied()
                .chain(c.named.iter().map(|a| a.value))
            {
                let Some((log, _)) = composite_log_mass(m, part)? else {
                    return Ok(None);
                };
                logs.push(log);
            }
            Ok(Some((fold_add(m, &logs), true)))
        }
        (Some(BuiltinId::Pushfwd), &[_, base, ..]) => {
            Ok(composite_log_mass(m, base)?.map(|(log, _)| (log, true)))
        }
        (Some(BuiltinId::Truncate), &[base, set]) => {
            let base = resolve_ref(m, base).0;
            if let Some(parts) =
                graph::expect_call(m, base, BuiltinId::Superpose).map(|p| p.args.to_vec())
            {
                let cuts: Vec<_> = parts
                    .iter()
                    .map(|&law| graph::call(m, BuiltinId::Truncate, &[law, set]))
                    .collect();
                let sum = graph::call(m, BuiltinId::Superpose, &cuts);
                return Ok(composite_log_mass(m, sum)?.map(|(log, _)| (log, true)));
            }
            if let Some(op @ (BuiltinId::Weighted | BuiltinId::Logweighted)) = builtin_op(m, base)
                && let Some(w) = graph::expect_call(m, base, op)
                && let [weight, inner] = *w.args
                && !weight_is_variate_dependent(m, weight)
            {
                let cut = graph::call(m, BuiltinId::Truncate, &[inner, set]);
                let law = graph::call(m, op, &[weight, cut]);
                return Ok(composite_log_mass(m, law)?.map(|(log, _)| (log, true)));
            }
            if let Some(interval) = integral::stable_interval(m, node) {
                return Ok(Some((
                    graph::call(m, BuiltinId::LogIntervalMass, &interval),
                    false,
                )));
            }
            Ok(closed_form_totalmass(m, node).map(|mass| (log_nonnegative_mass(m, mass), false)))
        }
        (Some(BuiltinId::Superpose), parts) if !parts.is_empty() => {
            let mut required = false;
            let mut terms = Vec::with_capacity(parts.len());
            for &part in parts {
                let Some((log, special)) = composite_log_mass(m, part)? else {
                    return Ok(None);
                };
                terms.push(log);
                required |= special;
            }
            let logs = graph::call(m, BuiltinId::Vector, &terms);
            Ok(Some((
                graph::call(m, BuiltinId::Logsumexp, &[logs]),
                required,
            )))
        }
        _ => Ok(closed_form_totalmass(m, node).map(|mass| (log_nonnegative_mass(m, mass), false))),
    }
}

/// Keep the same component masses in density normalization and sampling.
/// Ordinary weights can stay in linear space unless a contribution lost
/// magnitude there. A zero component then has log mass minus infinity.
pub(crate) fn stable_component_logs(m: &mut Module, weights: &[NodeId]) -> Option<NodeId> {
    use crate::canon::FoldedWeight;
    let folded: Vec<_> = weights
        .iter()
        .map(|&w| crate::canon::folded_weight(m, w))
        .collect();
    if !folded
        .iter()
        .any(|w| matches!(w, Some(FoldedWeight::Log(_))))
    {
        return None;
    }
    let logs: Vec<_> = weights
        .iter()
        .zip(folded)
        .map(|(&w, fixed)| match fixed {
            Some(FoldedWeight::Log(log)) => log,
            Some(FoldedWeight::Zero) => m.alloc(Node::Lit(Scalar::Real(f64::NEG_INFINITY))),
            None => graph::call(m, BuiltinId::Log, &[w]),
        })
        .collect();
    Some(graph::call(m, BuiltinId::Vector, &logs))
}

/// §06 requires each scalar weight to be nonnegative, even when the sum
/// is positive. A normalizer already checks the sum, where any invalid
/// contribution propagates as NaN. A standalone mass needs its own check.
fn weighted_mass(
    m: &mut Module,
    law: NodeId,
    weight: NodeId,
    mass: NodeId,
    guard: fn(&mut Module, NodeId, NodeId) -> NodeId,
) -> Option<NodeId> {
    if check_weight(m, law).ok()? {
        return Some(mass);
    }
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let nonnegative = graph::call(m, BuiltinId::Ge, &[weight, zero]);
    Some(guard(m, mass, nonnegative))
}

fn probability_component(m: &mut Module, base: NodeId) -> bool {
    let (base, _) = resolve_ref(m, base);
    let ty = m.type_of(base).cloned().or_else(|| {
        flatppl_infer::infer_expression(m, base, &[])
            .0
            .remove(&base)
    });
    matches!(
        ty,
        Some(Type::Measure {
            mass: Mass::Normalized,
            ..
        })
    ) || is_constructor_broadcast(m, base)
}

fn weighted_component(m: &Module, id: NodeId) -> Option<(NodeId, NodeId)> {
    let c = graph::expect_call(m, resolve_ref(m, id).0, BuiltinId::Weighted)?;
    let [weight, base] = *c.args else { return None };
    (!weight_is_variate_dependent(m, weight)).then_some((weight, base))
}

// Compare repeated deterministic operands or references. Two separate
// draws with the same syntax need not have the same value.
fn same_operand(m: &Module, x: NodeId, y: NodeId) -> bool {
    x == y
        || (matches!(m.node(x), Node::Ref(_))
            || matches!(
                m.phase_of(x),
                Some(flatppl_core::Phase::Fixed | flatppl_core::Phase::Parametric)
            ))
            && m.structural_eq(x, y)
}

enum BinaryWeights {
    Probability(NodeId),
    Logit(NodeId),
}

// Match (w, 1-w) or (invlogit(x), invlogit(-x)) in either order.
fn complementary_weights(m: &mut Module, w: NodeId, q: NodeId) -> Option<BinaryWeights> {
    let complement = |x, y| complement_of(m, y).is_some_and(|arg| same_operand(m, x, arg));
    let logit = |id| match weight_link(m, id)? {
        WeightLink::Logit(x) => Some(x),
        _ => None,
    };
    if complement(w, q) {
        return Some(logit(w).map_or(BinaryWeights::Probability(w), BinaryWeights::Logit));
    }
    if complement(q, w) {
        return Some(match logit(q) {
            Some(y) => BinaryWeights::Logit(graph::call(m, BuiltinId::Neg, &[y])),
            None => BinaryWeights::Probability(q),
        });
    }
    let (x, y) = (logit(w)?, logit(q)?);
    let opposite = |x, y| {
        graph::expect_call(m, y, BuiltinId::Neg)
            .is_some_and(|c| matches!(c.args.as_ref(), &[arg] if same_operand(m, x, arg)))
    };
    (opposite(x, y) || opposite(y, x)).then_some(BinaryWeights::Logit(x))
}

fn unit_weight(m: &mut Module, w: NodeId) -> NodeId {
    // Test the original operand. Subtracting a tiny negative value from one can round to one.
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    let left = graph::call(m, BuiltinId::Ge, &[w, zero]);
    let right = graph::call(m, BuiltinId::Le, &[w, one]);
    graph::call(m, BuiltinId::Land, &[left, right])
}

// A redundant normalizer can still cancel a small derivative when its
// unit contributions accumulate in the same adjoint. Keep only the guard.
fn unit_mixture(m: &mut Module, node: NodeId) -> Option<NodeId> {
    let c = graph::expect_call(m, node, BuiltinId::Superpose)?;
    let [a, b] = *c.args else { return None };
    let (w, left) = weighted_component(m, a)?;
    let (q, right) = weighted_component(m, b)?;
    let weights = complementary_weights(m, w, q)?;
    if !probability_component(m, left) || !probability_component(m, right) {
        return None;
    }
    Some(match weights {
        BinaryWeights::Probability(input) => unit_weight(m, input),
        BinaryWeights::Logit(_) => m.alloc(Node::Lit(Scalar::Bool(true))),
    })
}

/// Return the weighted masses in summand order. A weight depending on
/// the variate requires an integral, so the scalar product rule cannot apply.
fn weighted_component_masses(m: &mut Module, node: NodeId) -> Option<Vec<NodeId>> {
    let components: Vec<NodeId> = {
        let sup = graph::expect_call(m, node, BuiltinId::Superpose)?;
        if sup.args.len() < 2 {
            return None;
        }
        sup.args.to_vec()
    };
    let mut weights = Vec::with_capacity(components.len());
    for comp in components {
        let (comp_resolved, _) = resolve_ref(m, comp);
        let (weight, base) = {
            let w = graph::expect_call(m, comp_resolved, BuiltinId::Weighted)?;
            if w.args.len() != 2 {
                return None;
            }
            (w.args[0], w.args[1])
        };
        let (base_resolved, _) = resolve_ref(m, base);
        let base_normalized = probability_component(m, base_resolved);
        // The weight must be variate-independent: a v-dependent weight makes
        // `totalmass(weighted(w, A)) = ∫ w(x) dA(x)` a v-dependent integral, not
        // the scalar Σ wᵢ closed form.
        if weight_is_variate_dependent(m, weight) {
            return None;
        }
        let contribution = if base_normalized {
            weight
        } else {
            // A nested sum need not be a probability measure. Its weight
            // multiplies the sum of its components' masses.
            let mass = closed_form_totalmass(m, base_resolved)?;
            graph::call(m, BuiltinId::Mul, &[weight, mass])
        };
        weights.push(weighted_mass(
            m,
            comp_resolved,
            weight,
            contribution,
            exponential_tilt::guard,
        )?);
    }
    Some(weights)
}

/// The type of `node`, inferred again when its annotation is missing or still
/// deferred. An applied kernel's body keeps the annotations of its definition,
/// where the cells were not yet known.
pub(crate) fn known_type(m: &mut Module, node: NodeId) -> Option<Type> {
    let deferred = |ty: &Type| {
        matches!(ty, Type::Deferred)
            || matches!(ty, Type::Measure { domain, .. } if **domain == Type::Deferred)
    };
    if let Some(ty) = m.type_of(node).filter(|ty| !deferred(ty)) {
        return Some(ty.clone());
    }
    let locals = typed_locals(m, node);
    flatppl_infer::infer_expression(m, node, &locals)
        .0
        .remove(&node)
        .filter(|ty| !deferred(ty))
}

/// The typed local references under `root`. An applied kernel's body reads its
/// cell through such placeholders, and inference needs their types as inputs.
fn typed_locals(m: &Module, root: NodeId) -> Vec<(NodeId, Type)> {
    let mut found = Vec::new();
    let mut stack = vec![root];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Node::Ref(Ref {
            ns: RefNs::Local, ..
        }) = m.node(id)
            && let Some(ty) = m.type_of(id)
        {
            found.push((id, ty.clone()));
        }
        m.for_each_child(id, |child| stack.push(child));
    }
    found
}

/// A broadcast of a distribution constructor is the product of its cells' laws,
/// so it is a probability measure whatever its arguments. Inside an applied
/// kernel the arguments are placeholders, which leave the inferred mass unknown.
fn is_constructor_broadcast(m: &Module, node: NodeId) -> bool {
    graph::expect_call(m, node, BuiltinId::Broadcast)
        .and_then(|c| c.args.first().copied())
        .is_some_and(|ctor| {
            m.const_ref(ctor)
                .and_then(CatalogueId::of_const)
                .and_then(flatppl_infer::distribution_param_names_of)
                .is_some()
        })
}

/// A recognized `normalize(logweighted(…))` pointwise product of two Gaussians.
/// `g1` is the base's ORIGINAL (typed) `Normal` constructor node — scored at the
/// variate directly, so its domain-kind guard applies. The four `mu`/`sigma`
/// value nodes drive the closed-form overlap Z ([`lower_normalize`]); g2 is read
/// as loose `(μ2, σ2)` nodes rather than a constructor because the reified body
/// may already be lowered to `builtin_logdensityof` (no g2 constructor survives).
struct GaussianProduct {
    g1: NodeId,
    mu1: NodeId,
    sigma1: NodeId,
    mu2: NodeId,
    sigma2: NodeId,
}

/// Recognize `logweighted(ℓ, base)` as a pointwise product of two Gaussians:
/// `base` a `Normal` constructor (g1) and `ℓ` a reified `x → logdensityof(g2, x)`
/// with `g2` a `Normal` scored AT the reified argument `x`. Returns g1 and the
/// two factors' `mu`/`sigma` nodes, or `None` if the shape does not match (any
/// other `logweighted` base keeps [`lower_normalize`]'s refuse —
/// refuse-don't-mislower). Structural matching; takes `&mut` only so the shared
/// [`normal_ctor`]/[`split_kernel_constructor`] can intern positional-arg names.
fn recognize_gaussian_product(m: &mut Module, logweighted: NodeId) -> Option<GaussianProduct> {
    let (lw_node, base) = {
        let c = graph::expect_call(m, logweighted, BuiltinId::Logweighted)?;
        if c.args.len() < 2 {
            return None;
        }
        (c.args[0], c.args[1])
    };
    let parameter = crate::extras::bind_extras(m, logweighted, lw_node, 2, 1).ok()?;

    // Factor 1 (g1): the logweighted base is a `Normal` constructor.
    let (g1, g1_kwargs) = normal_ctor(m, base)?;
    let mu1 = find_kwarg(m, &g1_kwargs, "mu")?;
    let sigma1 = find_kwarg(m, &g1_kwargs, "sigma")?;

    // Factor 2 (g2): ℓ is a reified function `x → logdensityof(g2, x)` — a
    // `functionof` whose single positional body scores a `Normal` AT the reified
    // argument `x` (not at a constant, which would make ℓ a constant weight, not a
    // second Gaussian factor).
    let (g2_body, arg_ref) = weight_function_body(m, lw_node, &parameter)?;
    let (mu2, sigma2) = gaussian_factor_scored_at(m, g2_body, arg_ref)?;

    Some(GaussianProduct {
        g1,
        mu1,
        sigma1,
        mu2,
        sigma2,
    })
}

/// Read the `(mu, sigma)` of a `Normal` factor scored at the reified argument
/// `arg_ref`, from the reified body — which may be in EITHER form, since the
/// driver lowers the inner `logdensityof` independently and binding order does
/// not fix which fires first:
/// * not-yet-lowered `logdensityof(Normal(mu, sigma), arg)`, or
/// * already-lowered `builtin_logdensityof(Normal, record(mu, sigma), arg)`.
///
/// In both forms the point the factor is scored at must be exactly `arg_ref`
/// (the lambda argument) — scoring at anything else means ℓ is not the second
/// Gaussian factor of a product, so we return `None` and the caller refuses.
/// Likewise, `mu`/`sigma` themselves must NOT reference `arg_ref`: e.g.
/// `Normal(mu = x, sigma = 1.0)` scored at `x` is `N(x; x, 1)`, a constant, not a
/// second Gaussian *factor* of `x` — g1's params are checked outside the lambda,
/// so only g2 needs the guard.
fn gaussian_factor_scored_at(
    m: &mut Module,
    body: NodeId,
    arg_ref: Ref,
) -> Option<(NodeId, NodeId)> {
    // Not-yet-lowered: logdensityof(Normal(...), arg). Read the scored ctor node
    // out of the `&Call` (and check it is scored at `arg_ref`) before handing it
    // to the `&mut`-borrowing `normal_ctor`.
    let g2_ctor = {
        match graph::expect_call(m, body, BuiltinId::Logdensityof) {
            Some(ld) if ld.args.len() == 2 && is_ref_to(m, ld.args[1], arg_ref) => Some(ld.args[0]),
            Some(_) => return None,
            None => None,
        }
    };
    if let Some(g2_ctor) = g2_ctor {
        let (_g2, kwargs) = normal_ctor(m, g2_ctor)?;
        let mu2 = find_kwarg(m, &kwargs, "mu")?;
        let sigma2 = find_kwarg(m, &kwargs, "sigma")?;
        if references_ref(m, mu2, arg_ref) || references_ref(m, sigma2, arg_ref) {
            return None;
        }
        return Some((mu2, sigma2));
    }
    // Already-lowered: builtin_logdensityof(Normal, record(mu, sigma), arg).
    if let Some(bl) = graph::expect_call(m, body, BuiltinId::BuiltinLogdensityof) {
        if bl.args.len() != 3
            || !is_normal_const(m, bl.args[0])
            || !is_ref_to(m, bl.args[2], arg_ref)
        {
            return None;
        }
        let mu2 = find_field(m, bl.args[1], "mu")?;
        let sigma2 = find_field(m, bl.args[1], "sigma")?;
        if references_ref(m, mu2, arg_ref) || references_ref(m, sigma2, arg_ref) {
            return None;
        }
        return Some((mu2, sigma2));
    }
    None
}

/// If `node` (after its alias chain) is a `Normal(...)` constructor (positional or
/// keyword arguments), return `(constructor_node, args)` with each argument
/// bound to its parameter name; otherwise `None`.
fn normal_ctor(m: &mut Module, node: NodeId) -> Option<(NodeId, Vec<(Symbol, NodeId)>)> {
    let (resolved, _) = resolve_ref(m, node);
    let (sym, kwargs) = split_kernel_constructor(m, resolved)?;
    if sym != CatalogueId::Base(BuiltinId::Dist(DistId::Normal)) {
        return None;
    }
    Some((resolved, kwargs))
}

/// True iff `node` is exactly the reference `target` (the reified argument).
fn is_ref_to(m: &Module, node: NodeId, target: Ref) -> bool {
    matches!(m.node(node), Node::Ref(r) if *r == target)
}

/// Does the subtree rooted at `node` reference `target` anywhere (mirrors
/// `marginal::references_input`, but keyed on a `Ref` rather than a boundary-input
/// `Symbol`)? Used to reject a g2 `mu`/`sigma` that still depends on the lambda
/// argument — such a param is not a constant second Gaussian factor, it's an
/// expression of the variate, so the "product of two Gaussians" shape doesn't apply.
fn references_ref(m: &Module, node: NodeId, target: Ref) -> bool {
    is_ref_to(m, node, target)
        || m.node(node)
            .children()
            .into_iter()
            .any(|child| references_ref(m, child, target))
}

/// True iff `node` is the `Normal` kernel constant (a lowered `builtin_logdensityof`'s arg 0).
fn is_normal_const(m: &Module, node: NodeId) -> bool {
    m.const_ref(node) == Some(ConstRef::Builtin(BuiltinId::Dist(DistId::Normal)))
}

/// The value of the `name` keyword argument in a constructor's kwargs, if present.
fn find_kwarg(m: &Module, kwargs: &[(Symbol, NodeId)], name: &str) -> Option<NodeId> {
    kwargs
        .iter()
        .find(|(sym, _)| m.resolve(*sym) == name)
        .map(|&(_, value)| value)
}

/// The value of the `%field name` entry in a `record(...)` call node, if present.
fn find_field(m: &Module, record: NodeId, name: &str) -> Option<NodeId> {
    let Node::Call(c) = m.node(record) else {
        return None;
    };
    c.named
        .iter()
        .find(|n| n.kind == NamedKind::Field && m.resolve(n.name) == name)
        .map(|n| n.value)
}

/// Allocate a bare-kwarg `Normal(mu = mu, sigma = sigma)` constructor call — the
/// shape [`split_kernel_constructor`] / [`build_density_term`] consume.
fn build_normal_ctor(m: &mut Module, mu: NodeId, sigma: NodeId) -> NodeId {
    let mu_sym = m.intern("mu");
    let sigma_sym = m.intern("sigma");
    let normal_sym = flatppl_core::BuiltinId::Dist(flatppl_core::DistId::Normal);
    let named = vec![
        NamedArg {
            kind: NamedKind::Kwarg,
            name: mu_sym,
            value: mu,
        },
        NamedArg {
            kind: NamedKind::Kwarg,
            name: sigma_sym,
            value: sigma,
        },
    ];
    m.alloc(Node::Call(Call {
        head: CallHead::Builtin(normal_sym),
        args: Vec::<NodeId>::new().into(),
        named: named.into(),
        inputs: None,
    }))
}

/// The measure-algebra combinator / operator heads. A `truncate` base whose
/// builtin head is one of these is a COMPOSED measure, not a leaf distribution
/// constructor, so it has no defined `builtin_touniform` (CDF) transport — the
/// CDF-Z `normalize(truncate)` path must refuse it (composed/pushfwd-style
/// truncation base, see `normalize_truncate_pushfwd_base_refuses` in
/// `tests/refuse.rs`). Leaf constructors (`Normal`, `Beta`, …) are NOT in this
/// set, which is why membership is the cleanest "is this a combinator, not a
/// leaf kernel?" test (the constructor set is open-ended; the combinator
/// vocabulary is fixed, spec §06 measure algebra).
///
/// Cross-reference: `driver.rs::COMBINATOR_OPS` encodes the same measure-
/// combinator vocabulary for a DIFFERENT purpose (DCE eligibility of a
/// `Measure`-typed binding) and intentionally has different membership. A new
/// measure-algebra op may need adding to both lists — check `driver.rs` too.
pub(crate) const MEASURE_COMBINATOR_OPS: &[BuiltinId] = &[
    BuiltinId::Pushfwd,
    BuiltinId::Weighted,
    BuiltinId::Logweighted,
    BuiltinId::Superpose,
    BuiltinId::Normalize,
    BuiltinId::Tilt,
    BuiltinId::Truncate,
    BuiltinId::Joint,
    BuiltinId::Jointchain,
    BuiltinId::Iid,
    BuiltinId::Lawof,
    BuiltinId::Draw,
    BuiltinId::Kchain,
    BuiltinId::Kscan,
    BuiltinId::Markovchain,
    BuiltinId::Locscale,
    BuiltinId::Restrict,
    BuiltinId::Bayesupdate,
    BuiltinId::Disintegrate,
    BuiltinId::Likelihoodof,
    BuiltinId::JointLikelihood,
];

/// The log mass of `interval(lo, hi)` under `locscale(... locscale(D, ...) ...)`
/// for an atomless scalar leaf `D`. The §06 pushforward under
/// `x -> scale * x + shift` gives the interval `I` the mass
/// `P_D((I - shift) / scale)`, so a negative scale swaps the preimage bounds. A
/// scale of unknown sign selects between the two orientations, which keeps every
/// infinite bound a constant.
fn locscale_log_interval_mass(
    m: &mut Module,
    base: NodeId,
    lo: NodeId,
    hi: NodeId,
) -> Option<NodeId> {
    let [inner, shift, scale] = *graph::expect_call(m, base, BuiltinId::Locscale)?
        .args
        .as_ref()
    else {
        return None;
    };
    if [shift, scale].iter().any(|&x| {
        !matches!(
            m.type_of(resolve_ref(m, x).0),
            None | Some(Type::Scalar(ScalarType::Real | ScalarType::Integer))
        )
    }) {
        return None;
    }
    let inner = resolve_ref(m, inner).0;
    let oriented = |m: &mut Module, sign: f64| {
        let a = preimage_bound(m, lo, shift, scale, sign);
        let b = preimage_bound(m, hi, shift, scale, sign);
        let (lo, hi) = if sign > 0.0 { (a, b) } else { (b, a) };
        if is_atomless_scalar_leaf(m, inner) {
            Some(graph::call(m, BuiltinId::LogIntervalMass, &[inner, lo, hi]))
        } else {
            locscale_log_interval_mass(m, inner, lo, hi)
        }
    };
    match static_real(m, scale) {
        Some(s) if s > 0.0 => oriented(m, 1.0),
        Some(s) if s < 0.0 => oriented(m, -1.0),
        Some(_) => None,
        None => {
            let positive = oriented(m, 1.0)?;
            let negative = oriented(m, -1.0)?;
            let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
            let is_positive = graph::call(m, BuiltinId::Gt, &[scale, zero]);
            Some(graph::call(
                m,
                BuiltinId::Ifelse,
                &[is_positive, positive, negative],
            ))
        }
    }
}

/// `(bound - shift) / scale` for a scale of the given sign, folded when static.
/// An infinite bound keeps no arithmetic: `inf * 0` in reverse mode would turn
/// finite gradients into NaN.
fn preimage_bound(
    m: &mut Module,
    bound: NodeId,
    shift: NodeId,
    scale: NodeId,
    sign: f64,
) -> NodeId {
    match (
        static_real(m, bound),
        static_real(m, shift),
        static_real(m, scale),
    ) {
        (Some(b), _, _) if b.is_infinite() => m.alloc(Node::Lit(Scalar::Real(b * sign))),
        (Some(b), Some(t), _) if b == t => m.alloc(Node::Lit(Scalar::Real(0.0))),
        (Some(b), Some(t), Some(s)) => m.alloc(Node::Lit(Scalar::Real((b - t) / s))),
        _ => {
            let offset = graph::call(m, BuiltinId::Sub, &[bound, shift]);
            graph::call(m, BuiltinId::Divide, &[offset, scale])
        }
    }
}

/// True iff `base`'s builtin head is a measure-algebra combinator (in
/// [`MEASURE_COMBINATOR_OPS`]) rather than a leaf distribution constructor.
fn base_is_measure_combinator(m: &Module, base: NodeId) -> bool {
    matches!(builtin_op(m, base), Some(op) if MEASURE_COMBINATOR_OPS.contains(&op))
}

/// The normalized leaf constructors over the reals that have no atom: the
/// continuous §08 rows and the continuous §09 `particle-physics` rows. A CDF
/// difference is an interval mass only for these. The list is closed on
/// purpose, so a new leaf refuses until someone checks it and adds it. `Dirac`
/// is the leaf it keeps out: its point mass on a bound is lost by `F(hi) − F(lo)`.
const ATOMLESS_REAL_LEAVES: &[CatalogueId] = &[
    // §08
    CatalogueId::Base(BuiltinId::Dist(DistId::Normal)),
    CatalogueId::Base(BuiltinId::Dist(DistId::GeneralizedNormal)),
    CatalogueId::Base(BuiltinId::Dist(DistId::Cauchy)),
    CatalogueId::Base(BuiltinId::Dist(DistId::StudentT)),
    CatalogueId::Base(BuiltinId::Dist(DistId::Logistic)),
    CatalogueId::Base(BuiltinId::Dist(DistId::VonMises)),
    CatalogueId::Base(BuiltinId::Dist(DistId::Laplace)),
    CatalogueId::Base(BuiltinId::Dist(DistId::LogNormal)),
    CatalogueId::Base(BuiltinId::Dist(DistId::Gamma)),
    CatalogueId::Base(BuiltinId::Dist(DistId::InverseGamma)),
    CatalogueId::Base(BuiltinId::Dist(DistId::ChiSquared)),
    CatalogueId::Base(BuiltinId::Dist(DistId::Exponential)),
    CatalogueId::Base(BuiltinId::Dist(DistId::Weibull)),
    CatalogueId::Base(BuiltinId::Dist(DistId::Rayleigh)),
    CatalogueId::Base(BuiltinId::Dist(DistId::Beta)),
    CatalogueId::Base(BuiltinId::Dist(DistId::Pareto)),
    CatalogueId::Base(BuiltinId::Dist(DistId::Uniform)),
    // §09 particle-physics
    CatalogueId::Member(MemberId::ParticlePhysics(
        members::ParticlePhysics::CrystalBall,
    )),
    CatalogueId::Member(MemberId::ParticlePhysics(
        members::ParticlePhysics::DoubleSidedCrystalBall,
    )),
    CatalogueId::Member(MemberId::ParticlePhysics(members::ParticlePhysics::Argus)),
    CatalogueId::Member(MemberId::ParticlePhysics(
        members::ParticlePhysics::RelativisticBreitWigner,
    )),
    CatalogueId::Member(MemberId::ParticlePhysics(
        members::ParticlePhysics::Voigtian,
    )),
    CatalogueId::Member(MemberId::ParticlePhysics(members::ParticlePhysics::Landau)),
    CatalogueId::Member(MemberId::ParticlePhysics(
        members::ParticlePhysics::BifurcatedNormal,
    )),
];

/// True iff `node` is a normalized leaf constructor over the reals with no atom
/// ([`ATOMLESS_REAL_LEAVES`]). Only then is the CDF difference
/// `touniform(hi) − touniform(lo)` its mass on an interval, for a closed and a
/// half-open interval alike.
fn is_atomless_scalar_leaf(m: &Module, node: NodeId) -> bool {
    let ctor = graph::constructor_id(m, node);
    matches!(
        m.type_of(node),
        Some(Type::Measure { domain, mass: Mass::Normalized })
            if matches!(**domain, Type::Scalar(ScalarType::Real))
    ) && ctor.is_some_and(|ctor| ATOMLESS_REAL_LEAVES.contains(&ctor))
}

/// Extract `(kernel_const, kernel_input_record)` from a primitive constructor
/// `Normal(mu = …, sigma = …)` — the `builtin_*` primitive's arg 0/1 shape.
/// Resolves `(%ref self x)` alias chains first, so a truncation
/// base bound by name (`g = Normal(...); truncate(g, ...)`) is classified by
/// its constructor.
///
/// **Positional-first-class.** Delegates to [`split_kernel_constructor`] — the
/// same helper [`build_density_term`] and `sample::split_constructor` use — so
/// a positionally-written base (`Normal(0.0, 1.0)`), a keyword base, or a mixed
/// form all read to the identical `(ctor_sym, kwargs)` pair (spec §04 calling
/// conventions: positional args bind to the constructor's ordered §08
/// parameter names). `None` (not a builtin constructor call, or a malformed
/// positional/keyword mix) refuses cleanly rather than mislowering.
fn kernel_and_input(m: &mut Module, ctor: NodeId) -> Result<(NodeId, NodeId), RefuseError> {
    let (ctor_resolved, _) = resolve_ref(m, ctor);
    let (ctor_sym, kwargs) = split_kernel_constructor(m, ctor_resolved).ok_or_else(|| {
        refuse(
            ctor_resolved,
            m,
            "truncation base must be a built-in constructor call with well-formed positional or keyword arguments",
        )
    })?;
    let kernel = crate::density::constructor_tag(m, ctor_sym);
    let input = build_record(m, &kwargs);
    Ok((kernel, input))
}

// The standard Student-t CDF is exact at its centre and at infinite endpoints
// for every valid degree of freedom.
fn student_t_endpoint_cdf(m: &Module, kernel: NodeId, input: NodeId, x: NodeId) -> Option<f64> {
    if m.const_ref(kernel) != Some(ConstRef::Builtin(BuiltinId::Dist(DistId::StudentT)))
        || static_real(m, find_field(m, input, "nu")?).is_some_and(|nu| nu <= 0.0 || nu.is_nan())
    {
        return None;
    }
    match static_real(m, x)? {
        0.0 => Some(0.5),
        f64::NEG_INFINITY => Some(0.0),
        f64::INFINITY => Some(1.0),
        _ => None,
    }
}

/// `builtin_touniform(kernel, kernel_input, x)` — the CDF transport (§07).
fn build_touniform(m: &mut Module, kernel: NodeId, input: NodeId, x: NodeId) -> NodeId {
    if let Some(cdf) = student_t_endpoint_cdf(m, kernel, input, x) {
        return m.alloc(Node::Lit(Scalar::Real(cdf)));
    }
    let sym = flatppl_core::BuiltinId::BuiltinTouniform;
    m.alloc(Node::Call(Call {
        head: CallHead::Builtin(sym),
        args: vec![kernel, input, x].into(),
        named: Vec::<NamedArg>::new().into(),
        inputs: None,
    }))
}

/// `logdensityof(truncate(M, S), v)` = `ifelse(in(v, S), logdensityof(M, v'),
/// neg(inf))`, where `v'` is `v` sanitised against the gate ([`gate_point`]).
///
/// The gate is the `_ in R` membership builtin (FlatPIR head `in`), which infers
/// to a boolean — the spec's membership idiom (§06, `fn(_ in R)`). `elementof`
/// is a *set-valued parameter declaration* (`elementof(R)`), not a 2-arg
/// membership predicate, so it must not be used here (a 2-arg `elementof` infers
/// to `%deferred`, an ill-typed `ifelse` condition).
///
/// A set whose space is provably not the variate's refuses first
/// ([`refuse_truncation_set_kind_mismatch`]).
fn lower_truncate(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    origin: VariateOrigin,
    atoms: &[f64],
) -> Result<NodeId, RefuseError> {
    let (m_inner, s_node) = {
        let c = graph::expect_call(m, node, BuiltinId::Truncate)
            .ok_or_else(|| refuse(node, m, "expected truncate"))?;
        if c.args.len() != 2 {
            return Err(refuse(node, m, "truncate expects 2 args (measure, set)"));
        }
        (c.args[0], c.args[1])
    };

    refuse_truncation_set_kind_mismatch(m, node, m_inner, s_node)?;

    let cond = graph::call(m, BuiltinId::In, &[v, s_node]);
    // Lowered at the RAW point, so a §13 pin records the query point itself: `truncate`
    // does not move the variate, so outside `S` a draw the point determines still takes
    // that value — the gate is about the measure's density, not about the draw. The
    // sanitised point goes into the emitted ARM only.
    let inner_density = lower_measure_density_in_reference(m, m_inner, v, origin, atoms)?;
    // The dangerous op in a truncation's gated arm is the base density itself, so the
    // witness is a point in the BASE's support. It need not be in `S` — it is never the
    // gate's value, only the point the excluded arm is differentiated at.
    let witness = support_witness_point(m, m_inner, v);
    let point = gate_point(m, cond, v, witness);
    let arm = crate::driver::substitute_in_tree(m, inner_density, v, point);
    Ok(gate_density(m, cond, arm))
}

/// Refuse `truncate(M, S)` when `S`'s elements are PROVABLY not of `M`'s variate
/// kind — a record-variate law truncated by a scalar `interval`, say.
///
/// §06 "Support restriction" gives `truncate(M, S)` as ν(A) = M(A ∩ S). A set from
/// another space makes A ∩ S empty, ν the zero measure, and −∞ its density
/// everywhere — the emitted number is CORRECT, but a modelling error then reads as a
/// computation, with no diagnostic.
///
/// No repair is licensed instead: §03 "Sets" spells no record-valued `interval`, and
/// §04 "Calling conventions"' auto-splat does not reach a record "given alongside
/// other arguments" — `truncate(M, S)` has two.
///
/// Refuse on PROOF, not on absence of evidence: an unprovable variate kind or set
/// kind keeps lowering, so a working model does not start refusing.
fn refuse_truncation_set_kind_mismatch(
    m: &Module,
    node: NodeId,
    m_inner: NodeId,
    s_node: NodeId,
) -> Result<(), RefuseError> {
    let Some(Type::Measure { domain, .. }) = m.type_of(m_inner) else {
        return Ok(());
    };
    let (Some(vk), Some((sk, set_label))) = (variate_kind(domain), truncation_set_kind(m, s_node))
    else {
        return Ok(());
    };
    if vk == sk {
        return Ok(());
    }
    Err(refuse(
        node,
        m,
        &format!(
            "truncate's set is a set of {} ({set_label}) but the variate is {} ({}): §06 \
             \"Support restriction\" ν(A) = M(A ∩ S) is then the zero measure, −∞ everywhere",
            sk.plural(),
            vk.article_noun(),
            m.display_type(domain),
        ),
    ))
}

/// The element kind of a truncation set argument, in [`VariateKind`] — the same
/// vocabulary the variate is read into, so the two compare directly — with a
/// rendering of the set to name it in the refusal. `None` where the argument proves
/// no kind.
///
/// The rendering is the §03 name for a predefined set, and otherwise the CANONICAL
/// value-set rendering, which need not be what the user typed:
/// `cartprod(a = interval(0, inf))` renders `cartprod(a = interval(0, inf))`.
///
/// Alias chains are resolved, so a preset set binding
/// (`S = interval(0, 1)` … `truncate(M, S)`) is covered too.
fn truncation_set_kind(m: &Module, s_node: NodeId) -> Option<(VariateKind, String)> {
    let (s, _) = resolve_ref(m, s_node);
    // A named set first: a bare `Node::Const`'s own value-set annotation is
    // `anything`, which would both prove nothing and misname the set.
    if let Some(named) = predefined_set_kind(m, s) {
        return Some(named);
    }
    let set = m.valueset_of(s)?;
    Some((set_element_kind(set)?, m.display_valueset(set)))
}

/// The element kind of an inferred value-set (§03 "Sets").
fn set_element_kind(set: &ValueSet) -> Option<VariateKind> {
    use ValueSet::*;
    match set {
        Reals | PosReals | NonNegReals | UnitInterval | Integers | PosIntegers | NonNegIntegers
        | Booleans | Complexes | Interval(..) => Some(VariateKind::Scalar),
        // §03: a positional `cartprod`'s members are `cat`s of one element per
        // component — "a set of arrays, not a set of tuples"; `stdsimplex(n)`,
        // `ordered(n)` and `zerosum(n)` are sets of n-vectors; `corrcholesky(n)`
        // is a set of n×n matrices, as `cartpow(reals, [n, n])` is.
        CartProd(_) | StdSimplex(_) | Ordered(_) | ZeroSum(_) | CorrCholesky(_) => {
            Some(VariateKind::Vector)
        }
        // §03 keyword form: "produces a set of records".
        RecordSet(_) => Some(VariateKind::Record),
        // §03: "When `S` is a record set, the power is the set of tables" — but
        // `ValueSet::natural_of` maps an array-OF-records TYPE to this same
        // value-set, so a power over a record set proves neither Table nor Vector.
        CartPow(elem, _) => match &**elem {
            RecordSet(_) | Deferred | Unknown => None,
            _ => Some(VariateKind::Vector),
        },
        // `anything` "signals that no specific type constraint is imposed" (§03);
        // `rngstates` members are "opaque values" with no variate kind.
        Anything | RngStates | Deferred | Unknown => None,
    }
}

/// The element kind and name of a §03 predefined set named by a bare `Node::Const`,
/// which carries no value-set annotation of its own. Every predefined set is a set of
/// scalars except `anything` and `rngstates`, which prove no kind.
fn predefined_set_kind(m: &Module, s: NodeId) -> Option<(VariateKind, String)> {
    let Node::Const(sym) = m.node(s) else {
        return None;
    };
    let name = m.resolve(*sym);
    match name {
        "reals" | "posreals" | "nonnegreals" | "unitinterval" | "integers" | "posintegers"
        | "nonnegintegers" | "booleans" | "complexes" => {
            Some((VariateKind::Scalar, name.to_string()))
        }
        _ => None,
    }
}

/// The point a −∞ gate's TAKEN arm must be built over: the query point where `cond`
/// holds, and `witness` — a point the arm is safe at — where it does not.
///
/// §07: "`ifelse` and `land`/`lor` do not guarantee short-circuit evaluation". The
/// StableHLO lowering is `stablehlo.select`, which evaluates both operands. The VALUE
/// is fine — select returns one arm. The GRADIENT is not: reverse mode sends a ZERO
/// cotangent to the untaken arm, and `0 · ±inf` and `0 · NaN` are both NaN, which
/// propagates into every parameter that arm reaches. Measured with jax 0.4.36:
/// `where(y >= 0, sqrt(y), -inf)` at `y = -0.5` has value −inf and gradient **NaN**;
/// with the input sanitised, gradient 0. The emitted FlatPDL IS differentiated
/// (Enzyme-JAX over the StableHLO lowering).
///
/// So the arm is built over a point INSIDE the gate and no dangerous op sees the
/// excluded value. Do NOT instead argue operator by operator about which derivative
/// stays finite: `log` survives only because `1/y` is finite for negative `y`, and even
/// that breaks at `y = 0`. Same discipline as `log_bessel_i0` in
/// `crates/stablehlo/src/registry.rs` — prove the dangerous op never sees a bad input.
///
/// `witness = None` (no point is derivable) leaves the arm over the raw query point.
fn gate_point(m: &mut Module, cond: NodeId, v: NodeId, witness: Option<NodeId>) -> NodeId {
    match witness {
        Some(w) => graph::call(m, BuiltinId::Ifelse, &[cond, v, w]),
        None => v,
    }
}

/// `ifelse(cond, density, neg(inf))` — `density` where the gate holds, −∞ outside it.
/// The other half of [`gate_point`], and the emitted shape of BOTH gates
/// ([`lower_truncate`]'s set membership and [`lower_pushfwd`]'s image), so the two
/// cannot drift. `density` must be built over [`gate_point`]'s result, never over the
/// raw query point.
fn gate_density(m: &mut Module, cond: NodeId, density: NodeId) -> NodeId {
    let inf_sym = m.intern("inf");
    let inf_node = m.alloc(Node::Const(inf_sym));
    let neg_inf = graph::call(m, BuiltinId::Neg, &[inf_node]);
    graph::call(m, BuiltinId::Ifelse, &[cond, density, neg_inf])
}

// The image of a zero measure is zero even for a projection. Validate
// the input at its own variate type and size, independently of the output.
fn empty_image_density(m: &mut Module, law: NodeId) -> Result<NodeId, RefuseError> {
    let point = support_point(m, law, None).ok_or_else(|| {
        refuse(
            law,
            m,
            "unsupported validation of an empty image with unknown input shape",
        )
    })?;
    crate::kernel::annotate_rebuilt(m, point);
    lower_measure_density(m, law, point)
}

/// A point inside measure `measure`'s SUPPORT, shaped like its variate — a gate
/// witness for a base density ([`gate_point`]). A vector variate takes the element
/// point in every cell, sized off the query point `v` so a dynamic length is covered
/// too.
///
/// `None` when no such point can be derived from the support and variate.
fn support_witness_point(m: &mut Module, measure: NodeId, v: NodeId) -> Option<NodeId> {
    support_point(m, measure, Some(v))
}

fn support_point(m: &mut Module, measure: NodeId, like: Option<NodeId>) -> Option<NodeId> {
    if let Some(rectangle) = integral::rectangular_bounds(m, measure) {
        let [xlo, xhi, ylo, yhi] = rectangle.bounds;
        let half = m.alloc(Node::Lit(Scalar::Real(0.5)));
        let midpoint = |m: &mut Module, lo, hi| {
            let a = graph::call(m, BuiltinId::Mul, &[half, lo]);
            let b = graph::call(m, BuiltinId::Mul, &[half, hi]);
            graph::call(m, BuiltinId::Add, &[a, b])
        };
        let x = midpoint(m, xlo, xhi);
        let y = midpoint(m, ylo, yhi);
        return Some(rectangle.variate(m, [x, y]));
    }
    let (ty, support) = match (m.type_of(measure), m.valueset_of(measure)) {
        (Some(ty), Some(support))
            if crate::invert::support_witness(support).is_some()
                || matches!(support, ValueSet::RecordSet(_)) =>
        {
            (ty.clone(), support.clone())
        }
        _ => flatppl_infer::infer_expression_support(m, measure)?,
    };
    // A record variate over a record set takes each field's point (§03 keyword
    // `cartprod`: "produces a set of records").
    if let (Type::Measure { domain, .. }, ValueSet::RecordSet(sets)) = (&ty, &support)
        && let Type::Record(fields) = &**domain
    {
        let mut values = Vec::with_capacity(fields.len());
        for (name, field) in fields.iter() {
            let (_, set) = sets.iter().find(|(n, _)| n == name)?;
            let w = crate::invert::support_witness(set)?;
            let value = match field {
                Type::Scalar(ScalarType::Integer) if w.fract() == 0.0 => Scalar::Int(w as i64),
                Type::Scalar(_) => Scalar::Real(w),
                _ => return None,
            };
            values.push((*name, m.alloc(Node::Lit(value))));
        }
        return Some(build_record(m, &values));
    }
    // Only a gate needs a proof of membership. To check a zero input
    // law, any correctly typed query also checks invalid parameters.
    let w = crate::invert::support_witness(&support).or_else(|| like.is_none().then_some(1.0))?;
    // An integer variate takes an integer witness: a kernel such as Categorical
    // accepts only integer observations.
    let integer = matches!(&ty, Type::Measure { domain, .. }
        if matches!(**domain, Type::Scalar(ScalarType::Integer)));
    let scalar = if integer && w.fract() == 0.0 {
        m.alloc(Node::Lit(Scalar::Int(w as i64)))
    } else {
        m.alloc(Node::Lit(Scalar::Real(w)))
    };
    match ty {
        Type::Measure { domain, .. } => match &*domain {
            Type::Scalar(_) => Some(scalar),
            Type::Array { shape, .. } if shape.len() == 1 => {
                let n = match like {
                    Some(v) => graph::call(m, BuiltinId::Lengthof, &[v]),
                    None => match shape[0] {
                        Dim::Static(n) => m.alloc(Node::Lit(Scalar::Int(n.into()))),
                        Dim::Dynamic => return None,
                    },
                };
                Some(graph::call(m, BuiltinId::Fill, &[scalar, n]))
            }
            _ => None,
        },
        _ => None,
    }
}

// Invert a fieldwise map before scoring the original joint law. Dependencies
// between fields belong to the joint score, not to the diagonal Jacobian.
fn record_image(
    m: &mut Module,
    base: NodeId,
    forward: NodeId,
    v: NodeId,
    origin: VariateOrigin,
) -> Result<Option<NodeId>, RefuseError> {
    let Some(map) = crate::kernel::resolve_reified(m, forward) else {
        return Ok(None);
    };
    let [(_, input)] = *map.inputs.as_slice() else {
        return Ok(None);
    };
    let Some(out) = graph::expect_call(m, map.body, BuiltinId::Record).cloned() else {
        return Ok(None);
    };
    let (Type::Record(fields), support) = measure_domain_and_support(m, base) else {
        return Ok(None);
    };
    if fields.len() != out.named.len() {
        return Ok(None);
    }
    let mut original = Vec::new();
    let mut volumes = Vec::new();
    for (name, domain) in &fields {
        let Some(expr) = lookup_field(m, &out.named, *name) else {
            return Ok(None);
        };
        let val = flatppl_core::calling::project_field(m, v, *name);
        let (label, ph, point) = broadcast::placeholder(m, domain.clone());
        let body = crate::driver::map_tree(m, expr, &mut |m, id| {
            let [r, k] = *graph::expect_call(m, id, BuiltinId::Get)?.args else {
                return None;
            };
            (is_ref_to(m, r, input)
                && matches!(m.node(k),Node::Lit(Scalar::Str(s)) if s.as_ref()==m.resolve(*name)))
            .then_some(point)
        });
        if references_ref(m, body, input) {
            return Ok(None);
        }
        if body == point {
            original.push((*name, val));
            continue;
        }
        if reference_measure(domain) != Some(Reference::Lebesgue) {
            return Ok(None);
        }
        let set = match &support {
            ValueSet::RecordSet(parts) => parts.iter().find(|(k, _)| k == name).map(|p| &p.1),
            _ => None,
        }
        .unwrap_or(&ValueSet::Unknown);
        let field_map = crate::invert::wrap_functionof(m, label, ph.name, body);
        let carrier = if fields.len() == 1 {
            image_carrier(m, base, set)?
        } else {
            match set.chart_deficit() {
                Some(0) if *set != ValueSet::Unknown => crate::invert::Carrier::Full,
                Some(deficit) if deficit > 0 => crate::invert::Carrier::Chart { deficit },
                _ => return Ok(None),
            }
        };
        if !matches!(
            carrier,
            crate::invert::Carrier::Full | crate::invert::Carrier::Chart { .. }
        ) {
            return Ok(None);
        }
        let Some(bij) = crate::invert::derive_bijection(m, field_map, domain, set, carrier)
            .map_err(|mut e| {
                if e.node == field_map {
                    e.node = forward;
                }
                e
            })?
        else {
            return Ok(None);
        };
        let inv = apply_change_of_variables(m, field_map, bij.f_inv, val, &[], "f_inv")?;
        m.set_type(inv, domain.clone());
        original.push((*name, inv));
        volumes.push(apply_change_of_variables(
            m,
            field_map,
            bij.logvol,
            val,
            &[],
            "logvol",
        )?);
    }
    let preimage = graph::build_record(m, &original);
    m.set_type(preimage, Type::Record(fields));
    let mut score = lower_measure_density_at(m, base, preimage, origin)?;
    for vol in volumes {
        score = crate::volume::subtract(m, score, vol)
    }
    Ok(Some(score))
}

// Test the forward images exactly. Inverting an image can miss its atom
// by one rounding step. At a hit, score the atom and charge no volume.
fn mixed_preimage(
    m: &mut Module,
    base: NodeId,
    v: NodeId,
    mut point: NodeId,
    domain: &Type,
    mut image: impl FnMut(&mut Module, NodeId) -> Result<NodeId, RefuseError>,
) -> Result<(NodeId, Option<NodeId>), RefuseError> {
    if flatppl_infer::measure_chart(m, base) != flatppl_infer::MeasureChart::PointMassMix
        || reference_measure(domain) != Some(Reference::Lebesgue)
    {
        return Ok((point, None));
    }
    let Some(SuperpositionReference::Mixed(atoms) | SuperpositionReference::Atoms(atoms)) =
        superposition_reference(m, base, &mut Vec::new())
    else {
        return Err(crate::invert::refuse_point_mass_mix(base, m));
    };
    let mut at = None;
    for location in atoms {
        let c = m.alloc(Node::Lit(Scalar::Real(location)));
        let back = match image(m, c) {
            Ok(back) => back,
            Err(_) if zero_measure(m, base, MassCheck::At(location)) && check_weights(m, base)? => {
                continue;
            }
            Err(e) => return Err(e),
        };
        let hit = lattice_test(m, v, back, domain);
        point = graph::call(m, BuiltinId::Ifelse, &[hit, c, point]);
        at = Some(match at {
            None => hit,
            Some(previous) => graph::call(m, BuiltinId::Lor, &[previous, hit]),
        });
    }
    Ok((point, at))
}

// A neighbouring value can round to the same inverse as an atom. Decide
// which part of the sum contributes by comparing in the image instead.
fn image_score(
    m: &mut Module,
    base: NodeId,
    point: NodeId,
    origin: VariateOrigin,
    hit: Option<NodeId>,
) -> Result<NodeId, RefuseError> {
    let Some(hit) = hit else {
        return lower_measure_density_at(m, base, point, origin);
    };
    let resolved = resolve_ref_chain(m, base).0;
    // Preserve the image comparison through wrappers. A round trip to
    // the preimage cannot distinguish neighbouring output floats.
    let Node::Call(call) = m.node(resolved).clone() else {
        return Err(crate::invert::refuse_point_mass_mix(base, m));
    };
    match call.head.builtin() {
        Some(op @ (BuiltinId::Weighted | BuiltinId::Logweighted)) => {
            let value = image_score(m, call.args[1], point, origin, Some(hit))?;
            let weight = call.args[0];
            let params = crate::extras::bind_extras(m, resolved, weight, 2, 1)?;
            let w = if !params.is_empty() || weight_is_variate_dependent(m, weight) {
                build_callback_call(m, weight, point, &params)?
            } else {
                weight
            };
            let log_w = if op == BuiltinId::Weighted {
                graph::call(m, BuiltinId::Log, &[w])
            } else {
                w
            };
            return Ok(graph::call(m, BuiltinId::Add, &[log_w, value]));
        }
        Some(BuiltinId::Normalize) => {
            let inner = call.args[0];
            let value = image_score(m, inner, point, origin, Some(hit))?;
            let mass = closed_form_totalmass(m, inner)
                .ok_or_else(|| refuse(resolved, m, "unsupported total mass of a mapped mixture"))?;
            let log_mass = graph::call(m, BuiltinId::Log, &[mass]);
            return Ok(normalized_logdensity(m, value, log_mass));
        }
        Some(BuiltinId::Truncate) => {
            let inner = call.args[0];
            refuse_truncation_set_kind_mismatch(m, resolved, inner, call.args[1])?;
            let cond = graph::call(m, BuiltinId::In, &[point, call.args[1]]);
            let value = image_score(m, inner, point, origin, Some(hit))?;
            return Ok(gate_density(m, cond, value));
        }
        Some(BuiltinId::Superpose) => {}
        _ => {
            return Err(refuse(
                base,
                m,
                "unsupported image of nested mixed references",
            ));
        }
    }
    let mut parts = Vec::new();
    collect_superposition_components(m, resolved, &mut parts);
    let mut terms = Vec::new();
    let away = graph::call(m, BuiltinId::Lnot, &[hit]);
    for part in parts {
        let term = match superposition_reference(m, part, &mut Vec::new()) {
            Some(SuperpositionReference::Lebesgue) => {
                let witness = support_witness_point(m, part, point);
                let safe = gate_point(m, away, point, witness);
                let density = lower_measure_density_at(m, part, safe, origin)?;
                gate_density(m, away, density)
            }
            Some(SuperpositionReference::Atoms(_)) => {
                let density = lower_measure_density_at(m, part, point, origin)?;
                gate_density(m, hit, density)
            }
            Some(SuperpositionReference::Mixed(_)) => {
                image_score(m, part, point, origin, Some(hit))?
            }
            _ => {
                return Err(refuse(
                    base,
                    m,
                    "unsupported image of nested mixed references",
                ));
            }
        };
        terms.push(term)
    }
    let terms = graph::call(m, BuiltinId::Vector, &terms);
    Ok(graph::call(m, BuiltinId::Logsumexp, &[terms]))
}

// The type of a mapped count can lose the lower bound of its support.
// Recover positivity from the same endpoint images used in the forward gate.
fn image_input(m: &mut Module, law: NodeId) -> (Type, ValueSet) {
    let (domain, support) = measure_domain_and_support(m, law);
    if !matches!(domain, Type::Scalar(_))
        || !matches!(
            support,
            ValueSet::Reals | ValueSet::Integers | ValueSet::Unknown
        )
        || !superposition_reference(m, law, &mut Vec::new()).is_some_and(|r| r.is_counting())
    {
        return (domain, support);
    }
    let Node::Call(call) = m.node(resolve_ref_chain(m, law).0).clone() else {
        return (domain, support);
    };
    if let Some(base) = reference_base(&call) {
        return (domain, image_input(m, base).1);
    }
    let base = match (call.head.builtin(), call.args.as_ref()) {
        (Some(BuiltinId::Pushfwd), &[_, base]) | (Some(BuiltinId::Locscale), &[base, _, _]) => base,
        _ => return (domain, support),
    };
    let (_, source) = image_input(m, base);
    if crate::invert::positive_image(m, &call, &source) == Some(true) {
        return (domain, ValueSet::PosReals);
    }
    (domain, support)
}

// A map transports each summand's sites. Only the original lattice
// coordinates are integers, even when the image keeps an integer type.
fn counting_sites(m: &mut Module, law: NodeId, x: NodeId) -> Option<Vec<NodeId>> {
    let law = resolve_ref_chain(m, law).0;
    let Node::Call(call) = m.node(law).clone() else {
        return None;
    };
    if let Some(base) = reference_base(&call) {
        return counting_sites(m, base, x);
    }
    match (call.head.builtin(), call.args.as_ref()) {
        (Some(BuiltinId::Dirac), _) => Some(vec![named_or_positional(m, &call, "value")?]),
        (Some(BuiltinId::Superpose), parts) => {
            let mut sites = Vec::new();
            for &part in parts {
                sites.extend(counting_sites(m, part, x)?);
            }
            Some(sites)
        }
        (Some(BuiltinId::Pushfwd), &[f, base]) => {
            let f = resolve_ref(m, f).0;
            let (domain, support) = image_input(m, base);
            let (forward, inverse) = if let Some(c) = graph::expect_call(m, f, BuiltinId::Bijection)
            {
                (c.args[0], c.args[1])
            } else {
                let carrier = image_carrier(m, base, &support).ok()?;
                let bij =
                    crate::invert::derive_bijection(m, f, &domain, &support, carrier).ok()??;
                (f, bij.f_inv)
            };
            let u = apply_change_of_variables(m, f, inverse, x, &[], "f_inv").ok()?;
            let mut sites = counting_sites(m, base, u)?;
            for site in &mut sites {
                *site = apply_change_of_variables(m, f, forward, *site, &[], "f").ok()?;
            }
            Some(sites)
        }
        (Some(BuiltinId::Locscale), &[base, shift, scale]) => {
            let (domain, _) = measure_domain_and_support(m, base);
            let bij = crate::invert::derive_locscale(m, law, shift, scale, &domain, 0).ok()?;
            let u = apply_change_of_variables(m, law, bij.f_inv, x, &[], "f_inv").ok()?;
            let mut sites = counting_sites(m, base, u)?;
            for site in &mut sites {
                let scaled = graph::call(m, BuiltinId::Mul, &[scale, *site]);
                *site = graph::call(m, BuiltinId::Add, &[scaled, shift]);
            }
            Some(sites)
        }
        _ => {
            let (domain, _) = measure_domain_and_support(m, law);
            (reference_measure(&domain) == Some(Reference::Counting))
                .then(|| vec![snap_to_lattice(m, x, &domain)])
        }
    }
}

// Compare in the final image. Select one preimage and score the entire
// law there, so coincident sites contribute each summand exactly once.
fn mapped_counting(
    m: &mut Module,
    base: NodeId,
    domain: &Type,
    point: NodeId,
    mut matches: impl FnMut(&mut Module, NodeId) -> Result<NodeId, RefuseError>,
) -> Result<Option<(NodeId, NodeId)>, RefuseError> {
    let integer = reference_measure(domain) == Some(Reference::Counting);
    let reference = superposition_reference(m, base, &mut Vec::new());
    let counting = reference
        .as_ref()
        .is_some_and(SuperpositionReference::is_counting);
    if !integer
        && !counting
        && !matches!(
            reference,
            Some(SuperpositionReference::IntegerLocations(..))
        )
    {
        return Ok(None);
    }
    let mut sites = counting_sites(m, base, point)
        .unwrap_or_default()
        .into_iter();
    let mut site = match sites.next() {
        Some(site) => site,
        None if integer => snap_to_lattice(m, point, domain),
        None if counting => return Ok(Some((point, m.alloc(Node::Lit(Scalar::Bool(true)))))),
        None => return Ok(None),
    };
    let mut hit = matches(m, site)?;
    for candidate in sites {
        let at = matches(m, candidate)?;
        site = graph::call(m, BuiltinId::Ifelse, &[at, candidate, site]);
        hit = graph::call(m, BuiltinId::Lor, &[hit, at]);
    }
    Ok(Some((site, hit)))
}

fn image_volume(m: &mut Module, at: Option<NodeId>, volume: NodeId) -> NodeId {
    let Some(at) = at else { return volume };
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    graph::call(m, BuiltinId::Ifelse, &[at, zero, volume])
}

/// A scalar image can have a density without a single inverse. Count
/// the mass of each quantization cell or sum the two square roots.
fn folded_scalar_image(
    m: &mut Module,
    map: NodeId,
    base: NodeId,
    v: NodeId,
) -> Option<Result<NodeId, RefuseError>> {
    let base = resolve_ref_chain(m, base).0;
    if !is_atomless_scalar_leaf(m, base) {
        return None;
    }
    let f = crate::kernel::resolve_reified(m, map)?;
    let [(_, input)] = *f.inputs.as_slice() else {
        return None;
    };
    let Node::Call(call) = m.node(f.body) else {
        return None;
    };
    match (call.head.builtin(), call.args.as_ref()) {
        (Some(op @ (BuiltinId::Floor | BuiltinId::Ceil | BuiltinId::Round)), [x])
            if is_ref_to(m, *x, input) =>
        {
            let offset = match op {
                BuiltinId::Floor => 0.,
                BuiltinId::Ceil => 1.,
                _ => 0.5,
            };
            let low = m.alloc(Node::Lit(Scalar::Real(offset)));
            let high = m.alloc(Node::Lit(Scalar::Real(1. - offset)));
            let lo = graph::call(m, BuiltinId::Sub, &[v, low]);
            let hi = graph::call(m, BuiltinId::Add, &[v, high]);
            let score = graph::call(m, BuiltinId::LogIntervalMass, &[base, lo, hi]);
            let rounded = graph::call(m, BuiltinId::Floor, &[v]);
            let diff = graph::call(m, BuiltinId::Sub, &[v, rounded]);
            let hit = graph::call(m, BuiltinId::Iszero, &[diff]);
            return Some(Ok(gate_density(m, hit, score)));
        }
        (Some(BuiltinId::Mul), [x, y])
            if (is_ref_to(m, *x, input) && static_real(m, *y) == Some(0.))
                || (is_ref_to(m, *y, input) && static_real(m, *x) == Some(0.)) =>
        {
            let hit = graph::call(m, BuiltinId::Iszero, &[v]);
            let zero = m.alloc(Node::Lit(Scalar::Real(0.)));
            let point = gate_density(m, hit, zero);
            return Some(empty_image_density(m, base).map(|witness| {
                let check = zero_log_density(m, witness);
                sum_terms(m, &[point, check])
            }));
        }
        (Some(BuiltinId::Mul), [x, y]) if is_ref_to(m, *x, input) && is_ref_to(m, *y, input) => {}
        (Some(BuiltinId::Pow), [x, k])
            if is_ref_to(m, *x, input) && static_real(m, *k) == Some(2.) => {}
        _ => return None,
    }
    Some((|| {
        let zero = m.alloc(Node::Lit(Scalar::Real(0.)));
        let two = m.alloc(Node::Lit(Scalar::Real(2.)));
        let inside = graph::call(m, BuiltinId::Ge, &[v, zero]);
        let safe = graph::call(m, BuiltinId::Ifelse, &[inside, v, two]);
        let root = graph::call(m, BuiltinId::Sqrt, &[safe]);
        let neg = graph::call(m, BuiltinId::Neg, &[root]);
        let a = lower_measure_density(m, base, root)?;
        let b = lower_measure_density(m, base, neg)?;
        let combined = sum_terms(m, &[a, b]);
        let volume = graph::call(m, BuiltinId::Mul, &[two, root]);
        let log_volume = graph::call(m, BuiltinId::Log, &[volume]);
        let density = graph::call(m, BuiltinId::Sub, &[combined, log_volume]);
        Ok(gate_density(m, inside, density))
    })())
}

/// `logdensityof(pushfwd(bij, M), v)` = `logdensityof(M, f_inv(v)) - logvol(f_inv(v))`
/// where `bij = bijection(f, f_inv, logvol)`, over a base with a LEBESGUE
/// reference. Over a discrete (counting-reference) base the volume term is
/// dropped — see [`reference_measure`], which also refuses a base whose variate
/// proves neither reference.
///
/// The forward map may be given explicitly as a `bijection(f, f_inv, logvol)`
/// node (directly or via an alias chain), OR — per §06 case 1 — as a known
/// invertible builtin (`pushfwd(exp, M)`, `pushfwd(x -> exp(x), M)`), for which
/// `(f_inv, logvol)` is synthesised analytically by [`crate::invert`]. Anything
/// else refuses.
fn lower_pushfwd(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    origin: VariateOrigin,
) -> Result<NodeId, RefuseError> {
    let (bij_node, m_inner) = {
        let c = graph::expect_call(m, node, BuiltinId::Pushfwd)
            .ok_or_else(|| refuse(node, m, "expected pushfwd"))?;
        if c.args.len() < 2 {
            return Err(refuse(node, m, "pushfwd expects a map and a measure"));
        }
        (c.args[0], c.args[1])
    };
    let parameter = crate::extras::bind_extras(m, node, bij_node, 2, 1)?;

    let (bij_resolved, _) = resolve_ref(m, bij_node);
    // Analytic recognition sees the map at this parameter point. The temporary
    // unary map is consumed here; the source callable keeps its full interface.
    let (bij_resolved, parameter) = if !parameter.is_empty()
        && graph::expect_call(m, bij_resolved, BuiltinId::Bijection).is_none()
    {
        let (body, variate) =
            if let Some(function) = crate::kernel::resolve_reified(m, bij_resolved) {
                let ([variate, rest @ ..], true) = (
                    function.inputs.as_slice(),
                    function.inputs.len() == 1 + parameter.len(),
                ) else {
                    return Err(refuse(
                        bij_resolved,
                        m,
                        "pushfwd map must take a variate and its additional arguments",
                    ));
                };
                let bound: Vec<(Ref, NodeId)> = rest
                    .iter()
                    .zip(&parameter)
                    .map(|((_, input), value)| (*input, *value))
                    .collect();
                (
                    crate::kernel::substitute_admitted(
                        m,
                        function.body,
                        &bound,
                        crate::kernel::Substitute::All,
                        false,
                    ),
                    *variate,
                )
            } else if let Node::Const(operator) = *m.node(bij_resolved) {
                let (label, reference, point) = broadcast::placeholder(m, Type::Any);
                let args: Vec<NodeId> = std::iter::once(point)
                    .chain(parameter.iter().copied())
                    .collect();
                let body = m.alloc(Node::Call(Call {
                    head: CallHead::of_symbol(m, operator),
                    args: args.into(),
                    named: Box::new([]),
                    inputs: None,
                }));
                (body, (label, reference))
            } else {
                return Err(refuse(
                    bij_resolved,
                    m,
                    "pushfwd map must be a builtin or reified function",
                ));
            };
        let body = crate::canon::inline_expression(m, body);
        let head = CallHead::Builtin(flatppl_core::BuiltinId::Functionof);
        let specialized = m.alloc(Node::Call(Call {
            head,
            args: vec![body].into(),
            named: Box::new([]),
            inputs: Some(Inputs::Spec(vec![variate].into())),
        }));
        (specialized, Vec::new())
    } else {
        (bij_resolved, parameter)
    };

    let (m_inner, empty) = active_sum(m, m_inner, Some(bij_resolved))?;
    if !empty.is_empty() {
        let mut image = graph::expect_call(m, node, BuiltinId::Pushfwd)
            .unwrap()
            .clone();
        image.args[1] = m_inner;
        let image = m.alloc(Node::Call(image));
        let score = lower_pushfwd(m, image, v, origin)?;
        return include_empty_terms(m, score, &empty, None);
    }
    // A map of a zero measure has no domain to check. The input law must
    // still be defined, even when the map has no inverse on its support.
    if check_weights(m, m_inner)? && zero_measure(m, m_inner, MassCheck::Zero) {
        return empty_image_density(m, m_inner);
    }
    // Extract f_inv and logvol: from an explicit bijection node if present,
    // otherwise synthesise them for a known invertible forward builtin.
    // Structural projection (§06 case 2): `pushfwd(fn(get(_, [sel])), M)` is a
    // MARGINALIZATION, not a bijection — `get` has no inverse, so it never reaches
    // the change-of-variables path. Recognise it up front and lower the closed-form
    // marginal over the SELECTED components (the unselected components integrate to
    // 1 and drop). Only over an explicit product; otherwise refuse — and refuse
    // NAMING the missing product structure, which is why recognition happens here
    // rather than leaving a projection to be misreported as an unrecognised
    // forward map by the bijection synthesis below.
    if parameter.is_empty()
        && let Some(proj) = recognize_get_projection(m, bij_resolved)
    {
        return lower_projection_pushfwd(m, m_inner, &proj, v);
    }

    // `M`'s variate domain: what the analytic synthesis dispatches its
    // scalar/vector forms on, and what §06's density convention reads to decide
    // whether a volume element applies at all ([`reference_measure`]). An unknown
    // domain defaults to `%any` — refused by both.
    //
    // `M`'s refined SUPPORT (`valueset_of`, e.g. `posreals` for `Gamma`,
    // `nonnegreals` for `Exponential`): the coarse variate type is `scalar real`
    // (natural extent `reals`), which would refuse every positive-support base for
    // `log`/`pow`. `None`/`%unknown` falls back to `Unknown` — conservatively refused
    // by the domain guard (refuse-don't-mislower), NOT defaulted to positive. Read
    // for BOTH spellings: the image gate's witness comes off it too, so it cannot
    // depend on which spelling supplied the inverse.
    let (domain, support) = image_input(m, m_inner);

    if parameter.is_empty()
        && matches!(domain, Type::Array { .. })
        && flatppl_infer::measure_chart(m, m_inner) == flatppl_infer::MeasureChart::PointMassMix
        && let Some(map) = crate::invert::component_map(m, bij_resolved)
        && let Ok(parts) = independent_product_components(m, m_inner)
    {
        let mut terms = Vec::new();
        for (i, base) in parts.into_iter().enumerate() {
            let index = m.alloc(Node::Lit(Scalar::Int(i as i64)));
            let cell = graph::call(m, BuiltinId::Get0, &[v, index]);
            let law = graph::call(m, BuiltinId::Pushfwd, &[map, base]);
            terms.push(lower_pushfwd(m, law, cell, VariateOrigin::Other)?);
        }
        return Ok(fold_add(m, &terms));
    }
    if matches!(domain, Type::Record(_))
        && parameter.is_empty()
        && let Some(score) = record_image(m, m_inner, bij_resolved, v, origin)?
    {
        return Ok(score);
    }

    // `forward` is the map itself, kept beside the change of variables for the image
    // gate ([`crate::invert::forward_image`]) — arg 0 of an explicit `bijection`, else
    // the whole forward argument.
    //
    // `logvol_in_query_point` records which POINT the volume term is a function of,
    // because the two sources do not agree. An explicit `bijection`'s third argument
    // is the spec's `logvol(f_inv(v))` (§06 → "Engine contract for `pushfwd` density
    // evaluation": "The forward log-volume is evaluated at the preimage f⁻¹(y) and
    // **subtracted**") — a function of the forward input, which
    // the annotation's author wrote and this pass must not reinterpret. A SYNTHESISED
    // one is a function of the query point (`crate::invert::Bijection`), because
    // spelling it at the preimage round-trips through the forward and saturates.
    let (f_inv_node, logvol_node, forward, logvol_in_query_point) =
        if let Some(bij) = graph::expect_call(m, bij_resolved, BuiltinId::Bijection) {
            if bij.args.len() != 3 {
                return Err(refuse(
                    bij_resolved,
                    m,
                    "bijection expects 3 args (f, f_inv, logvol)",
                ));
            }
            // Its forward is the map: a scalar-domain name is no map of an array.
            if let Node::Const(op) = *m.node(resolve_ref(m, bij.args[0]).0)
                && flatppl_infer::scalar_domain_function(m.resolve(op))
                && matches!(domain, Type::Array { .. } | Type::TVector { .. })
            {
                let name = m.resolve(op).to_string();
                return Err(crate::invert::refuse_scalar_name_over_array(
                    bij.args[0],
                    m,
                    &name,
                ));
            }
            (bij.args[1], bij.args[2], bij.args[0], false)
        } else {
            // Not an explicit bijection: try analytic synthesis (§06 case 1).
            let carrier = image_carrier(m, m_inner, &support)?;
            if reference_measure(&domain) == Some(Reference::Lebesgue) {
                match carrier {
                    crate::invert::Carrier::PointMass if point_mass_atom(m, m_inner).is_none() => {
                        return Err(refuse_unwritten_point_mass(node, m));
                    }
                    _ => {}
                }
            }
            match crate::invert::derive_bijection(m, bij_resolved, &domain, &support, carrier)? {
                Some(bij) => {
                    // Only a recognised inverse establishes that the map preserves kind.
                    refuse_variate_kind_mismatch(m, &domain, v)?;
                    (bij.f_inv, bij.logvol, bij_resolved, true)
                }
                None => {
                    return Err(refuse(
                        bij_resolved,
                        m,
                        "pushfwd bijection arg must be a bijection(f, f_inv, logvol) node",
                    ));
                }
            }
        };

    // preimage = f_inv(v)
    let preimage = apply_change_of_variables(m, bij_resolved, f_inv_node, v, &parameter, "f_inv")?;
    // Applying f_inv rebuilt the point without a type, and a multi-axis base reads it.
    let counting = mapped_counting(m, m_inner, &domain, preimage, |m, site| {
        on_lattice(m, bij_resolved, forward, v, site, &domain, &parameter)
    })?;
    let (preimage, hit) = if counting.is_some() {
        (preimage, None)
    } else {
        mixed_preimage(m, m_inner, v, preimage, &domain, |m, c| {
            crate::invert::check_atom(m, forward, c)?;
            apply_change_of_variables(m, bij_resolved, forward, c, &parameter, "f")
        })?
    };
    crate::kernel::annotate_rebuilt(m, preimage);
    // The inverse has the base variate's shape, even off the integer lattice;
    // retain real leaves so an off-support point is not coerced to an integer.
    if m.type_of(preimage).is_none()
        && let Some(shape) = numeric_array_shape(&domain)
    {
        m.set_type(preimage, shape);
    }
    // inner_density = logdensityof(M, preimage)
    let inner_density = image_score(m, m_inner, preimage, origin, hit)?;
    // Decided AFTER the base has lowered, so a base that refuses for its own
    // reason reports that reason rather than this one.
    reference_measure(&domain).ok_or_else(|| refuse_unproven_reference(node, m))?;
    let atom = point_mass_atom(m, m_inner);
    let (density, lattice) = match (counting, atom) {
        (Some((site, at_site)), _) => {
            let score = crate::driver::substitute_in_tree(m, inner_density, preimage, site);
            (score, Some(at_site))
        }
        // A point mass over a continuous variate: `pushfwd(f, Dirac(c))` is
        // `Dirac(f(c))`, scored against the counting measure on its atom, so no
        // volume element applies. The inverse need not return `c` exactly
        // (`(1.2 − 1)/2 ≠ 0.1`), so the base is scored at `c` and the point is gated
        // on the forward round trip `f(c) = v`, as the counting reference below
        // snaps to the lattice.
        (None, Some(atom)) => {
            crate::invert::check_atom(m, forward, atom)?;
            let at_atom = on_lattice(m, bij_resolved, forward, v, atom, &domain, &parameter)?;
            let density = crate::driver::substitute_in_tree(m, inner_density, preimage, atom);
            (density, Some(at_atom))
        }
        // logvol_val = logvol(v) for a synthesised change of variables, logvol(preimage)
        // for an annotated one (see `logvol_in_query_point`).
        (None, None) => {
            let at = if logvol_in_query_point { v } else { preimage };
            let logvol_val = if scalar_value(m, logvol_node) {
                // §06 admits a scalar log-volume: the same value at every point.
                logvol_node
            } else {
                apply_change_of_variables(m, bij_resolved, logvol_node, at, &parameter, "logvol")?
            };
            let logvol_val = image_volume(m, hit, logvol_val);
            (crate::volume::subtract(m, inner_density, logvol_val), None)
        }
    };
    // The image gate. §06 `(f_*M)(Y) = M(f⁻¹(Y))`: outside the image the preimage is
    // empty, the measure 0 and the log-density −∞ — computable, hence a gate and not a
    // refusal. Ungated, `pushfwd(exp, Normal)` at `y ≤ 0` scores the base at `log y`
    // and returns a finite number.
    //
    // `None` leaves the density unwrapped: the image is not determinable for every
    // forward map (an explicit `bijection` over an unrecognised `f`, a dynamic-length
    // elementwise map), and the gate is an addition to the change of variables.
    //
    // The WHOLE change of variables is gated, not just the base term — outside the
    // image there is no mass to weigh. The sanitised point is substituted into the
    // emitted arm rather than fed to the change of variables, so a §13 pin still
    // records the raw preimage (as in [`lower_truncate`]).
    //
    // Image and lattice are ONE gate: they exclude the same kind of point, so they take
    // one sanitisation and one selection rather than a nested pair.
    let image = crate::invert::forward_image(m, forward, &domain, v, &support);
    let cond = match (image.as_ref().map(|g| g.cond), lattice) {
        (Some(a), Some(b)) => Some(graph::call(m, BuiltinId::Land, &[a, b])),
        (Some(c), None) | (None, Some(c)) => Some(c),
        (None, None) => None,
    };
    match cond {
        Some(cond) => {
            let point = gate_point(m, cond, v, image.and_then(|g| g.witness));
            let arm = crate::driver::substitute_in_tree(m, density, v, point);
            Ok(gate_density(m, cond, arm))
        }
        None => Ok(density),
    }
}

/// Preserve collection shape while allowing an off-lattice real preimage.
fn numeric_array_shape(ty: &Type) -> Option<Type> {
    match ty {
        Type::Array { shape, elem } => Some(Type::Array {
            shape: shape.clone(),
            elem: Box::new(match elem.as_ref() {
                Type::Scalar(ScalarType::Integer | ScalarType::Real) => {
                    Type::Scalar(ScalarType::Real)
                }
                inner => numeric_array_shape(inner)?,
            }),
        }),
        _ => None,
    }
}

/// Snap each preimage coordinate to the integer lattice before scoring. A
/// pushforward atom's inverse can be off by a rounding error; `on_lattice`
/// checks the forward round trip so an actual off-lattice point still has zero
/// mass. Convert the rounded values to real so the forward map is evaluated in
/// real arithmetic rather than truncated integer arithmetic.
fn snap_to_lattice(m: &mut Module, x: NodeId, domain: &Type) -> NodeId {
    // Scalar rounding must descend through every nested collection layer.
    if let Type::Array { elem, .. } = domain
        && matches!(elem.as_ref(), Type::Array { .. })
    {
        let (label, reference, point) = broadcast::placeholder(m, *elem.clone());
        let body = snap_to_lattice(m, point, elem);
        let head = CallHead::Builtin(flatppl_core::BuiltinId::Functionof);
        let f = m.alloc(Node::Call(Call {
            head,
            args: vec![body].into(),
            named: Box::new([]),
            inputs: Some(Inputs::Spec(vec![(label, reference)].into())),
        }));
        return graph::call(m, BuiltinId::Broadcast, &[f, x]);
    }
    // Over a vector variate `round` and `real` are scalar functions, so they apply per cell.
    if variate_is_vector(domain) {
        let round = m.intern("round");
        let round = m.alloc(Node::Const(round));
        let real = m.intern("real");
        let real = m.alloc(Node::Const(real));
        let snapped = graph::call(m, BuiltinId::Broadcast, &[round, x]);
        return graph::call(m, BuiltinId::Broadcast, &[real, snapped]);
    }
    let snapped = graph::call(m, BuiltinId::Round, &[x]);
    graph::call(m, BuiltinId::Real, &[snapped])
}

/// The lattice test: is the query point EXACTLY the forward image of the snapped
/// preimage? The pushforward of a counting measure through an injective `f` has atoms
/// only at `{f(k)}`, so this is the membership test on that set, and it is the test
/// [`snap_to_lattice`] must be paired with — snapping alone would score the nearest
/// atom at an off-lattice point, where the truth is −∞.
///
/// Round-TRIP through the forward rather than a tolerance on `|x − round(x)|`: an atom
/// of the pushforward is produced by evaluating `f` at an integer, so `f(round(f⁻¹(y)))`
/// reproduces it bit for bit, while the inverse leg alone need not land on the integer
/// (the `√2` case above). §07's `iszero` is the exact-zero test that admits reals
/// ("`iszero(x)`, unlike `x == 0`, allows non-discrete inputs"; `equal` is restricted to
/// discrete domains). Over a vector variate the per-cell differences are reduced first —
/// `sum(abs(·))` is zero exactly when every cell is.
fn on_lattice(
    m: &mut Module,
    node: NodeId,
    forward: NodeId,
    v: NodeId,
    snapped: NodeId,
    domain: &Type,
    parameter: &[NodeId],
) -> Result<NodeId, RefuseError> {
    // A bare operator over a vector variate is `neg`, the one array-domain name in
    // the registry (a scalar-domain name refuses before this), and it acts cell by
    // cell, so its forward is `broadcast(neg, snapped)`.
    let back = if parameter.is_empty()
        && variate_is_vector(domain)
        && matches!(m.node(resolve_ref(m, forward).0), Node::Const(_))
    {
        graph::call(m, BuiltinId::Broadcast, &[forward, snapped])
    } else {
        apply_change_of_variables(m, node, forward, snapped, parameter, "f")?
    };
    Ok(lattice_test(m, v, back, domain))
}

/// [`on_lattice`]'s comparison, over a `back` the caller built — shared with
/// [`lower_locscale`], whose forward is §06's `scale * x + shift` rather than a
/// callable.
fn lattice_test(m: &mut Module, v: NodeId, back: NodeId, domain: &Type) -> NodeId {
    let diff = graph::call(m, BuiltinId::Sub, &[v, back]);
    // For two applications of the same injection, compare the written
    // arguments. Folding one image and evaluating the other at runtime can
    // both lose a true atom and accept its neighbour. Never infer the
    // argument of a raw input by taking a rounded inverse.
    if matches!(domain, Type::Scalar(_))
        && let Node::Call(image) = m.node(back)
        && let [site] = *image.args
        && let Some(op @ (BuiltinId::Exp | BuiltinId::Log)) = (match image.head {
            CallHead::User(f) => match m.const_ref(resolve_ref(m, f).0) {
                Some(ConstRef::Builtin(op)) => Some(op),
                _ => None,
            },
            head => head.builtin(),
        })
        && let Some(query) = graph::expect_call(
            m,
            crate::canon::authored_container(m, v, &crate::canon::promoted_input_names(m)),
            op,
        )
        && let [argument] = *query.args
    {
        let delta = graph::call(m, BuiltinId::Sub, &[argument, site]);
        let equal = graph::call(m, BuiltinId::Iszero, &[delta]);
        let finite = graph::call(m, BuiltinId::Isfinite, &[diff]);
        return graph::call(m, BuiltinId::Land, &[finite, equal]);
    }
    let scalar = if variate_is_vector(domain) {
        let abs = m.intern("abs");
        let abs = m.alloc(Node::Const(abs));
        let mag = graph::call(m, BuiltinId::Broadcast, &[abs, diff]);
        graph::call(m, BuiltinId::Sum, &[mag])
    } else {
        diff
    };
    graph::call(m, BuiltinId::Iszero, &[scalar])
}

/// Is the base measure's variate a VECTOR — a 1-D array? The elementwise spellings of
/// the discrete lattice gate key on this (`crate::invert::domain_is_vector`'s
/// counterpart on the density side; a matrix variate is refused there).
fn variate_is_vector(domain: &Type) -> bool {
    matches!(domain, Type::Array { shape, .. } if shape.len() == 1)
}

/// Refuse a query point whose structural KIND differs from the base measure's
/// variate kind, checked on the ORIGINAL typed `v` — before the preimage is
/// synthesised.
///
/// Only for a SYNTHESISED forward (§06 case 1): every map [`crate::invert`] recognises
/// is kind-PRESERVING (§06 case 2's projection, the one kind-changing form, is
/// dispatched before this), so a scalar-domain law scored at a record or vector has no
/// change of variables and no correct value to emit.
///
/// An explicit `bijection` is NOT checked here — §06 sanctions a kind-changing
/// annotation, since `logvolume` "generalizes the log-absolute-determinant of the
/// Jacobian to mappings between spaces of different dimension" and implementations "are
/// not required to verify" the asserted inverse. A `functionof`/lambda `f_inv` that
/// cannot bind the point's fields refuses in
/// [`crate::kernel::reduce_kernel_application`]; a BARE operator applied at a record
/// refuses in [`apply_change_of_variables`].
///
/// [`build_density_term`]'s downstream guard cannot see this: by then the point is
/// `f_inv(v)`, a node inference never typed, so `variate_kind` is `None` there.
fn refuse_variate_kind_mismatch(m: &Module, domain: &Type, v: NodeId) -> Result<(), RefuseError> {
    if let (Some(dk), Some(vk)) = (variate_kind(domain), m.type_of(v).and_then(variate_kind))
        && dk != vk
    {
        return Err(refuse(
            v,
            m,
            "the query point's kind does not match the pushforward base variate, and every \
                 synthesised forward map preserves kind (§06 \"Engine contract for pushfwd\")",
        ));
    }
    Ok(())
}

/// The reference measure a base measure's density is taken with respect to, which
/// decides whether a pushforward carries a volume element at all. §06 "Density
/// convention": "All density formulas in this section are with respect to a
/// reference measure implied by the constituent distribution types: Lebesgue for
/// continuous variates, counting measure for discrete variates."
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reference {
    /// Continuous variate — Lebesgue reference; the §06 change of variables
    /// subtracts `logvol(f_inv(v))`.
    Lebesgue,
    /// Discrete variate — counting reference. A counting-measure density has NO
    /// volume element, so an injective `f` gives `(f_*M)({y}) = M({f⁻¹(y)})` —
    /// §06's `(f_*M)(Y) = M(f⁻¹(Y))` at a singleton — i.e. the base's pmf at the
    /// preimage, unscaled. Subtracting a `logvol` there rescales every atom and
    /// the result is not a probability measure: `pushfwd(exp, Poisson(3))` would
    /// total `exp(−3 + 3/e) ≈ 0.150`, `locscale(Poisson(3), 1, 2)` exactly ½.
    Counting,
}

/// §06's reference measure for a base measure whose VARIATE type is `variate` —
/// the slot §06's density convention keys on, declared per distribution in the
/// infer catalogue (`Poisson`: `domain: Scalar(Integer)`, `Normal`:
/// `Scalar(Real)`).
///
/// `None` where the variate does not prove one reference or the other, and the
/// caller then refuses: `%any`/`%deferred` (an inference gap — e.g. a base that
/// is itself a `pushfwd`, whose codomain this pass does not track), and a
/// record/tuple variate, whose components may mix the two references (§06
/// "Reference measure for product measures" gives such a joint the product
/// reference `Lebesgue ⊗ Counting`, over which a single volume element is not the
/// change of variables).
fn reference_measure(variate: &Type) -> Option<Reference> {
    match variate {
        Type::Scalar(ScalarType::Real | ScalarType::Complex) => Some(Reference::Lebesgue),
        Type::Scalar(ScalarType::Integer | ScalarType::Boolean) => Some(Reference::Counting),
        // A homogeneous product shares its cells' reference measure.
        Type::Array { elem, .. } => reference_measure(elem),
        Type::TVector { elem, .. } => reference_measure(elem),
        _ => None,
    }
}

/// The refusal for a map of a point mass written other than as `Dirac(c)` (a map or
/// a wrapper of one): its pushforward is `Dirac(f(c))`, scored at an atom this pass
/// reads only from a written `Dirac`.
fn refuse_unwritten_point_mass(node: NodeId, m: &Module) -> RefuseError {
    refuse(
        node,
        m,
        "the base is a point mass that is not written as `Dirac(c)` (a map or a wrapper of \
         one); its pushforward is the point mass at the image of the atom, which takes no \
         volume element, and this pass reads the atom only from a written `Dirac`",
    )
}

/// The atom `c` of a `Dirac(c)` base measure, through alias hops.
pub(crate) fn point_mass_atom(m: &Module, measure: NodeId) -> Option<NodeId> {
    let (base, _) = resolve_ref_chain(m, measure);
    named_or_positional(m, graph::expect_call(m, base, BuiltinId::Dirac)?, "value")
}

fn applied_point(m: &mut Module, measure: NodeId) -> Option<NodeId> {
    let measure = resolve_ref_chain(m, measure).0;
    let body = crate::kernel::reduce_kernel_application(m, measure).unwrap_or(measure);
    point_mass_atom(m, body)
}

/// The variate domain and support of a change-of-variables base measure.
///
/// Applying a callable substitutes into its body, and that rebuilds the dependent
/// constructors without their annotations ([`crate::kernel::annotate_rebuilt`]
/// restores types only). Infer a missing annotation locally. An unknown domain is
/// `%any` and an unknown support is `Unknown`, and the callers refuse both.
fn measure_domain_and_support(m: &mut Module, measure: NodeId) -> (Type, ValueSet) {
    let mut ty = m.type_of(measure).cloned();
    let mut support = m.valueset_of(measure).cloned();
    if ty.is_none() || support.is_none() {
        if let Some((inferred, inferred_support)) =
            flatppl_infer::infer_expression_support(m, measure)
        {
            ty = ty.or(Some(inferred));
            support = support.or(Some(inferred_support));
        } else if ty.is_none() {
            ty = flatppl_infer::infer_expression(m, measure, &[])
                .0
                .remove(&measure);
        }
    }
    let domain = match ty {
        Some(Type::Measure { domain, .. }) => *domain,
        _ => Type::Any,
    };
    (domain, support.unwrap_or(ValueSet::Unknown))
}

/// The refusal for a base measure whose reference measure is not proven — shared
/// by the `pushfwd` and `locscale` change-of-variables tails, which must not
/// guess it. See [`reference_measure`].
fn refuse_unproven_reference(node: NodeId, m: &Module) -> RefuseError {
    refuse(
        node,
        m,
        "the variate does not prove a reference measure (§06 \"Density convention\": Lebesgue for \
         continuous, counting for discrete), so the volume element is undecided",
    )
}

/// Whether `node` is a scalar value rather than a callable, through alias hops.
fn scalar_value(m: &Module, node: NodeId) -> bool {
    let (node, _) = resolve_ref(m, node);
    matches!(m.node(node), Node::Lit(Scalar::Real(_) | Scalar::Int(_)))
        || matches!(
            m.type_of(node),
            Some(Type::Scalar(ScalarType::Real | ScalarType::Integer))
        )
}

/// Apply a change-of-variables callable (`f_inv` or `logvol`) at `point`, requiring
/// the application to actually resolve to FlatPDL. The density-side counterpart of
/// the check [`crate::sample::lower_pushfwd_sample`] performs on its FORWARD
/// application, and it exists for the same reason.
///
/// A residual `CallHead::User` refuses at exit anyway
/// (`NonConformKind::ResidualUserCall`); reducing HERE names WHICH map failed to bind
/// against WHICH point. Two forms resolve, and only these two are admitted:
///
/// * a **bare builtin** callee — a [`Node::Const`], or a `(%ref self f)` whose binding
///   is one (`f = log`), which `canon::fold` inlines before `canon::inline`'s
///   `builtin_callee_head` rewrites the head. Nothing to beta-reduce, so it is emitted
///   as written — EXCEPT at a record point, which refuses;
/// * a **reified** `functionof`/lambda that beta-reduces under
///   [`crate::kernel::reduce_kernel_application`].
///
/// The shape this catches is a map applied to a variate it cannot bind against — a
/// record-valued variate scored against a scalar-domain law.
fn apply_change_of_variables(
    m: &mut Module,
    node: NodeId,
    callee: NodeId,
    point: NodeId,
    parameter: &[NodeId],
    role: &str,
) -> Result<NodeId, RefuseError> {
    let applied = build_callback_call(m, callee, point, parameter)?;
    // A bare operator (possibly reached through one alias hop) has no body to
    // substitute into; `canon`'s head rewrite is what lands it on a direct builtin
    // call, so admit it unreduced exactly as the sample side does.
    if matches!(m.node(resolve_ref(m, callee).0), Node::Const(_)) {
        // Scalar builtins cannot consume a whole record variate.
        if parameter.is_empty() && graph::expect_call(m, point, BuiltinId::Record).is_some() {
            return Err(refuse(
                node,
                m,
                &format!(
                    "`{role}` is a bare built-in applied to a whole record: use a \
                     functionof or lambda that selects the required fields"
                ),
            ));
        }
        return Ok(applied);
    }
    crate::kernel::reduce_kernel_application(m, applied).ok_or_else(|| {
        refuse(
            node,
            m,
            &format!(
                "`{role}` does not reduce at the variate: its parameters do not bind the scored \
                 value (§04 binds a record's fields by name), leaving an unreduced `%call`"
            ),
        )
    })
}

/// `logdensityof(locscale(m, shift, scale), v)` — the affine (location-scale)
/// pushforward `pushfwd(x -> scale * x + shift, m)` (§06 line 369/402). We derive
/// the change-of-variables `(f_inv, logvol)` from the affine parameters directly
/// ([`crate::invert::derive_locscale`], which reuses the same scalar / matrix-
/// affine emission as [`lower_pushfwd`]'s synthesis path) and apply the §06
/// change-of-variables formula `logdensityof(m, f_inv(v)) − logvol(f_inv(v))` —
/// structurally identical to [`lower_pushfwd`]'s tail, including its
/// [`reference_measure`] split (no volume term over a discrete base).
fn lower_locscale(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    origin: VariateOrigin,
) -> Result<NodeId, RefuseError> {
    let (m_inner, shift, scale) = {
        let c = graph::expect_call(m, node, BuiltinId::Locscale)
            .ok_or_else(|| refuse(node, m, "expected locscale"))?;
        if c.args.len() != 3 {
            return Err(refuse(
                node,
                m,
                "locscale expects 3 positional args (m, shift, scale)",
            ));
        }
        (c.args[0], c.args[1], c.args[2])
    };
    let (domain, support) = measure_domain_and_support(m, m_inner);
    // Over a lower-dimensional support only a scalar scale has a density (see
    // `crate::invert::Carrier`); `derive_locscale` refuses a matrix one there.
    let deficit = match image_carrier(m, m_inner, &support)? {
        crate::invert::Carrier::Full => 0,
        crate::invert::Carrier::PointMass
            if point_mass_atom(m, m_inner).is_some()
                || reference_measure(&domain) != Some(Reference::Lebesgue) =>
        {
            0
        }
        crate::invert::Carrier::PointMass => return Err(refuse_unwritten_point_mass(node, m)),
        crate::invert::Carrier::PointMassMix => {
            if matches!(domain, Type::Array { .. })
                && reference_measure(&domain) == Some(Reference::Lebesgue)
            {
                if let Some(what) = crate::invert::shift_confirmed_shape_mismatch(m, shift, &domain)
                {
                    return Err(refuse(
                        shift,
                        m,
                        &format!(
                            "locscale requires a shift of the same shape as the vector variate, got {what}"
                        ),
                    ));
                }
                let factor = if scalar_value(m, scale) {
                    scale
                } else {
                    crate::invert::identity_scale(m, scale, &domain)
                        .ok_or_else(|| crate::invert::refuse_point_mass_mix(node, m))?
                };
                let components = independent_product_components(m, m_inner)?;
                let mut terms = Vec::new();
                for (i, base) in components.into_iter().enumerate() {
                    let index = m.alloc(Node::Lit(Scalar::Int(i as i64)));
                    let offset = graph::call(m, BuiltinId::Get0, &[shift, index]);
                    let cell = graph::call(m, BuiltinId::Get0, &[v, index]);
                    let law = graph::call(m, BuiltinId::Locscale, &[base, offset, factor]);
                    terms.push(lower_locscale(m, law, cell, VariateOrigin::Other)?);
                }
                return Ok(fold_add(m, &terms));
            }
            0
        }
        crate::invert::Carrier::MixedDimension => {
            return Err(refuse(
                node,
                m,
                "unsupported matrix image of a sum with different chart dimensions",
            ));
        }
        crate::invert::Carrier::Chart { deficit } => deficit,
        crate::invert::Carrier::Unreferenced => {
            return Err(crate::invert::refuse_lower_dimensional(node, m));
        }
    };
    let bij = crate::invert::derive_locscale(m, node, shift, scale, &domain, deficit)?;
    // §06 change-of-variables: logdensityof(m, f_inv(v)) − logvol(f_inv(v)). Both
    // applications go through the same reduce-or-refuse check as [`lower_pushfwd`]'s
    // tail — this shares that tail's shape, so it shares its residual-`%call` risk.
    let preimage = apply_change_of_variables(m, node, bij.f_inv, v, &[], "f_inv")?;
    let image = |m: &mut Module, c| {
        let scaled = graph::call(m, BuiltinId::Mul, &[scale, c]);
        Ok(graph::call(m, BuiltinId::Add, &[scaled, shift]))
    };
    let counting = mapped_counting(m, m_inner, &domain, preimage, |m, site| {
        let back = image(m, site)?;
        Ok(lattice_test(m, v, back, &domain))
    })?;
    let (preimage, hit) = if counting.is_some() {
        (preimage, None)
    } else {
        mixed_preimage(m, m_inner, v, preimage, &domain, image)?
    };
    let inner_density = image_score(m, m_inner, preimage, origin, hit)?;
    reference_measure(&domain).ok_or_else(|| refuse_unproven_reference(node, m))?;
    match (counting, point_mass_atom(m, m_inner)) {
        (Some((site, cond)), _) => {
            let score = crate::driver::substitute_in_tree(m, inner_density, preimage, site);
            Ok(gate_density(m, cond, score))
        }
        // A point mass: no volume element, the base scored at its atom and the
        // point gated on the forward round trip, as in [`lower_pushfwd`].
        (None, Some(atom)) => {
            let back = image(m, atom)?;
            let cond = lattice_test(m, v, back, &domain);
            let at_atom = crate::driver::substitute_in_tree(m, inner_density, preimage, atom);
            Ok(gate_density(m, cond, at_atom))
        }
        (None, None) => {
            // Applied at `v`, the query point: `derive_locscale`'s logvol is the
            // synthesis convention (`crate::invert::Bijection`). It is CONSTANT in the
            // variate either way — `log|scale|` / `logabsdet(L)` ignore the argument —
            // so the emission is unchanged by which point it reads.
            let logvol_val = apply_change_of_variables(m, node, bij.logvol, v, &[], "logvol")?;
            let logvol_val = image_volume(m, hit, logvol_val);
            Ok(crate::volume::subtract(m, inner_density, logvol_val))
        }
    }
}

use flatppl_infer::projection::{
    GetProjection, Selector, recognize_get_projection, string_literal_vector,
};

/// Lower `pushfwd(fn(get(_, [fields])), M)` — the §06 case-2 structural
/// projection — as the closed-form MARGINAL over the SELECTED components of an
/// explicit field-keyed product `M`. The marginal density is the density of the
/// SUB-PRODUCT over just the selected fields: for an independent product the
/// unselected components integrate to 1, so they drop cleanly and the marginal
/// is the sum of the kept components' densities at the projected point's matching
/// fields (§06 "joint and iid (independent products)").
///
/// We realise this by building the field-keyed SUB-PRODUCT (a keyword `joint`
/// or a record-of-draws over the selected fields) and re-dispatching it through
/// [`lower_measure_density`] against the projected point `v` (a record over the
/// selected fields) — reusing the exact keyword-joint / record-of-draws
/// machinery ([`lower_keyword_joint`] / [`lower_record_of_draws`]) rather than
/// re-deriving the marginal.
///
/// **Index-keyed products via `relabel`.** An `iid(M, n)` or a positional
/// `joint(M₁, …, Mₖ)` carries no field labels, but `relabel(product, [labels])`
/// (§06) names its component slots. The `relabel` arm materialises that named
/// product as a keyword `joint(label₀ = M₀, …)` and re-dispatches through THIS
/// function's keyword-joint arm, so the labels supply the field names and the
/// selected-name projection, the mass-preservation drop guard, and the sub-joint
/// density all reuse the field-keyed path (the §06 canonical example
/// `pushfwd(fn(get(_, ["a","c"])), relabel(iid(Normal(0,1),3), ["a","b","c"]))`).
///
/// **Scope (refuse-don't-mislower).** `jointchain` is a DEPENDENT product — a
/// component's kernel reads earlier variates, so marginalizing one is a `kchain`
/// integral, not the free drop the independent-product identity permits; it
/// REFUSES (naming jointchain), both directly and through `relabel`. A bare
/// `iid` / positional `joint` projected by field NAME (no `relabel` to name its
/// slots), or a NON-product measure, likewise has no closed-form field-keyed
/// marginal here and refuses (§06 case 2 permits "compute numerically or report a
/// static error").
fn lower_projection_pushfwd(
    m: &mut Module,
    m_inner_expr: NodeId,
    proj: &GetProjection,
    v: NodeId,
) -> Result<NodeId, RefuseError> {
    // §06 case 2's pattern is the SUBSET selector `get(_, [...])`. Single-element
    // access `get(_, k)` projects onto ONE component and changes the variate KIND
    // (the point is the component's own variate, not a sub-product's), so it needs
    // its own point mapping and is not covered by the sub-product marginal below.
    // Refuse by name — the diagnostic is the whole value of recognising it here.
    if !proj.subset {
        let (m_inner, _) = resolve_ref(m, m_inner_expr);
        return Err(refuse(
            m_inner,
            m,
            "§06 case 2 projection needs the SUBSET selector `pushfwd(fn(get(_, [k, …])), M)`; \
             `get(_, k)` projects onto one component, changing the variate kind",
        ));
    }
    let base = resolve_ref(m, m_inner_expr).0;
    if let Some(normalized) = graph::expect_call(m, base, BuiltinId::Normalize)
        && let Some(&inner) = normalized.args.first()
        && matches!(
            m.type_of(resolve_ref(m, inner).0),
            Some(Type::Measure {
                mass: Mass::Normalized,
                ..
            })
        )
    {
        return lower_projection_pushfwd(m, inner, proj, v);
    }
    if let Some(map) = graph::expect_call(m, base, BuiltinId::Pushfwd)
        && let [f, source] = *map.args
        && let Some(inner) = recognize_get_projection(m, f)
        && inner.subset
        && let Selector::Indices { raw, one_based } = &inner.sel
        && let Selector::Indices {
            raw: outer,
            one_based: outer_one,
        } = &proj.sel
        && let Some(n) = iid_static_size(m, resolve_ref(m, source).0)
    {
        let indices = normalize_selected_indices(m, base, raw, *one_based, n)?;
        let kept = normalize_selected_indices(m, base, outer, *outer_one, indices.len())?;
        let composed: Vec<_> = kept.iter().map(|&i| indices[i] as i64).collect();
        return lower_index_projection(m, source, &composed, false, v);
    }
    match &proj.sel {
        Selector::Names(fields) => lower_named_projection(m, m_inner_expr, fields, v),
        Selector::Indices { raw, one_based } => {
            lower_index_projection(m, m_inner_expr, raw, *one_based, v)
        }
        Selector::Unsupported(what) => {
            let (m_inner, _) = resolve_ref(m, m_inner_expr);
            Err(refuse(
                m_inner,
                m,
                &format!(
                    "structural projection (§06 case 2) uses {what}; the supported selectors are a \
                     vector of field names `get(_, [\"a\", …])` or of component indices `get(_, \
                     [1, …])`"
                ),
            ))
        }
    }
}

/// The FIELD-NAME arm of [`lower_projection_pushfwd`].
fn lower_named_projection(
    m: &mut Module,
    m_inner_expr: NodeId,
    fields: &[Box<str>],
    v: NodeId,
) -> Result<NodeId, RefuseError> {
    let (m_inner, _) = resolve_ref(m, m_inner_expr);
    match builtin_op(m, m_inner) {
        // Keyword `joint(a = Mₐ, …)`: the selected components form a sub-joint.
        Some(BuiltinId::Joint) => {
            let named = {
                let c = graph::expect_call(m, m_inner, BuiltinId::Joint)
                    .ok_or_else(|| refuse(m_inner, m, "expected joint"))?;
                if !c.args.is_empty() {
                    return Err(refuse(
                        m_inner,
                        m,
                        "structural projection needs a FIELD-KEYED product; a positional joint has \
                         no field labels to select — refuse rather than mislower",
                    ));
                }
                c.named.to_vec()
            };
            // A joint field's value IS its component measure directly.
            refuse_unnormalized_dropped_fields(m, m_inner, &named, fields, |_m, value| {
                Some(value)
            })?;
            let selected = select_projection_fields(m, m_inner, &named, fields)?;
            let joint_sym = flatppl_core::BuiltinId::Joint;
            let sub = m.alloc(Node::Call(Call {
                head: CallHead::Builtin(joint_sym),
                args: Vec::<NodeId>::new().into(),
                named: selected.into(),
                inputs: None,
            }));
            lower_measure_density(m, sub, v)
        }
        // Record-of-draws `record(a = draw(Mₐ), …)`: the selected draws form a
        // sub-record.
        Some(BuiltinId::Record) => {
            let named = {
                let c = graph::expect_call(m, m_inner, BuiltinId::Record)
                    .ok_or_else(|| refuse(m_inner, m, "expected record"))?;
                if !c.args.is_empty() {
                    return Err(refuse(
                        m_inner,
                        m,
                        "structural projection needs a field-keyed record; positional args present \
                         — refuse rather than mislower",
                    ));
                }
                c.named.to_vec()
            };
            // A record field's value is `draw(Mₐ)` (or a ref to one) — unwrap to
            // the underlying measure argument before reading its mass.
            refuse_unnormalized_dropped_fields(m, m_inner, &named, fields, |m, value| {
                resolve_component_draw(m, value).map(|(measure, _, _, _)| measure)
            })?;
            let selected = select_projection_fields(m, m_inner, &named, fields)?;
            let record_sym = flatppl_core::BuiltinId::Record;
            let sub = m.alloc(Node::Call(Call {
                head: CallHead::Builtin(record_sym),
                args: Vec::<NodeId>::new().into(),
                named: selected.into(),
                inputs: None,
            }));
            lower_measure_density(m, sub, v)
        }
        // `relabel(product, [labels])`: the labels name an index-keyed product's
        // component slots (§06). Materialise the named product as a keyword
        // `joint(label₀ = M₀, …)` and re-dispatch through the keyword-joint arm
        // above — reusing the field-keyed projection, the drop guard, and the
        // sub-joint density rather than re-deriving an index-remapped marginal.
        Some(BuiltinId::Relabel) => {
            let (inner, labels_node) = {
                let c = graph::expect_call(m, m_inner, BuiltinId::Relabel)
                    .ok_or_else(|| refuse(m_inner, m, "expected relabel"))?;
                if c.args.len() != 2 {
                    return Err(refuse(
                        m_inner,
                        m,
                        "relabel expects 2 args (measure, labels)",
                    ));
                }
                (c.args[0], c.args[1])
            };
            let labels = string_literal_vector(m, labels_node).ok_or_else(|| {
                refuse(
                    m_inner,
                    m,
                    "relabel labels must be a vector of string literals to name the \
                     projected product's component slots",
                )
            })?;
            // `relabel(jointchain, [labels])`: a jointchain is a DEPENDENT product
            // whose variates are ALREADY field-keyed (the base variate's field,
            // then each kernel's field). A relabel here does not rename the chain's
            // record domain — inference leaves it unchanged — so labels that DIFFER
            // from the chain's own variate fields are an ill-formed rename with no
            // well-defined point mapping (refuse). An IDENTITY relabel (labels equal
            // the chain's variate fields, in order) is a no-op wrapper: strip it and
            // re-dispatch to the bare `jointchain` prefix-keep arm below — the
            // projected names and the point are already keyed by the internal
            // field names.
            let (inner_resolved, _) = resolve_ref(m, inner);
            if builtin_op(m, inner_resolved) == Some(BuiltinId::Jointchain) {
                let chain_fields = crate::jointchain::record_variate_fields(m, inner_resolved)
                    .ok_or_else(|| refuse_jointchain_projection(m, inner_resolved))?;
                let identity = chain_fields.len() == labels.len()
                    && chain_fields
                        .iter()
                        .zip(labels.iter())
                        .all(|(sym, label)| m.resolve(*sym) == label.as_ref());
                if !identity {
                    return Err(refuse_jointchain_relabel_rename(m, inner_resolved));
                }
                return lower_named_projection(m, inner, fields, v);
            }
            let components = independent_product_components(m, inner)?;
            if labels.len() != components.len() {
                return Err(refuse(
                    m_inner,
                    m,
                    &format!(
                        "relabel gives {} label(s) for a {}-component product — a relabel \
                         names each component slot exactly once — refuse rather than mislower",
                        labels.len(),
                        components.len()
                    ),
                ));
            }
            let mut named = Vec::with_capacity(labels.len());
            for (label, &comp) in labels.iter().zip(components.iter()) {
                let name = m.intern(label.as_ref());
                named.push(NamedArg {
                    kind: NamedKind::Field,
                    name,
                    value: comp,
                });
            }
            let joint_sym = flatppl_core::BuiltinId::Joint;
            let materialized = m.alloc(Node::Call(Call {
                head: CallHead::Builtin(joint_sym),
                args: Vec::<NodeId>::new().into(),
                named: named.into(),
                inputs: None,
            }));
            lower_named_projection(m, materialized, fields, v)
        }
        // `jointchain` is a DEPENDENT product: a component's kernel reads earlier
        // variates. A projection keeping a dependency-respecting LEADING PREFIX of
        // the chain is closed-form (the dropped trailing kernels are normalized
        // Markov kernels that integrate to 1 and drop, so the marginal is the
        // sub-jointchain over the kept prefix); ANY other keep drops a
        // depended-upon variate — the intractable `kchain` integral — and refuses.
        // Reached for a bare jointchain projected by name and for the identity
        // `relabel(jointchain, …)` re-dispatch above.
        Some(BuiltinId::Jointchain) => lower_jointchain_projection(m, m_inner, fields, v),
        other => Err(refuse(
            m_inner,
            m,
            &format!(
                "structural projection (§06 case 2) by FIELD NAME needs a field-keyed product \
                 (keyword `joint` / record-of-draws / `jointchain`) or a `relabel`; got `{}`",
                other.map_or("<non-builtin>", BuiltinId::name)
            ),
        )),
    }
}

/// The INDEX arm of [`lower_projection_pushfwd`]: `pushfwd(fn(get(_, [i, …])), M)`
/// over an INDEX-KEYED product — an `iid`, a positional `joint`, or a scalar-cat
/// `jointchain` — whose variate is an array / `cat` vector addressed by position.
///
/// The marginal is the sub-product over the selected slots, scored at the projected
/// point's own slots `0 … k-1`: for an independent product the unselected components
/// integrate to 1 and drop (§06 "joint and iid (independent products)"). The sum is
/// emitted directly against `get0(v, j)` — the per-slot unroll [`lower_iid`] and
/// [`lower_joint`] use — because a synthesised sub-`iid` node would carry no inferred
/// domain for [`iid_static_size`] to read.
///
/// A FIELD-keyed product has a record variate that an integer slot does not address —
/// refuse and name the by-field spelling. A `jointchain` is DEPENDENT: only a leading
/// PREFIX keep is closed-form (the dropped trailing kernels are normalized Markov
/// kernels that integrate to 1); any other keep is the `kchain` integral and refuses.
///
/// The query point is checked before any slot is built: `get0(v, j)` is meaningful only
/// for a point of the base's variate KIND and of the SELECTED length — a scalar point
/// would emit `get0(0.5, 0)` and an over-long point would drop its tail, both silently.
fn lower_index_projection(
    m: &mut Module,
    m_inner_expr: NodeId,
    raw: &[i64],
    one_based: bool,
    v: NodeId,
) -> Result<NodeId, RefuseError> {
    let (m_inner, _) = resolve_ref(m, m_inner_expr);
    // The point checks run INSIDE each supported arm, not here: dispatching on the
    // base shape first lets a field-keyed base report the by-name spelling rather
    // than a variate-kind mismatch its point would also trip.
    match builtin_op(m, m_inner) {
        // `iid(M, n)`: every slot is the SAME `M`, so the marginal over any k slots
        // is `M^⊗k` — the k-fold sum of `M`'s density at the projected point's
        // slots. Correct for a non-scalar `M` too: `iid`'s variate has a leading
        // repeat axis, so `get0(v, j)` recovers a whole `M`-variate row (the
        // asymmetry [`lower_iid`]'s unroll documents).
        Some(BuiltinId::Iid) => {
            refuse_bad_index_point(m, m_inner, v, raw.len())?;
            let n = iid_static_size(m, m_inner).ok_or_else(|| {
                refuse(
                    m_inner,
                    m,
                    "structural projection over an iid whose size is not a statically-resolved 1-D \
                     count (dynamic / multi-axis / unresolved): its slots have no positions to \
                     select",
                )
            })?;
            let inner = {
                let c = graph::expect_call(m, m_inner, BuiltinId::Iid)
                    .ok_or_else(|| refuse(m_inner, m, "expected iid"))?;
                if c.args.len() != 2 {
                    return Err(refuse(m_inner, m, "iid expects 2 args (measure, size)"));
                }
                c.args[0]
            };
            let kept = normalize_selected_indices(m, m_inner, raw, one_based, n)?;
            // Every dropped slot is a copy of this one `M`, so one mass read covers
            // them all.
            if kept.len() < n {
                refuse_unnormalized_dropped_component(m, m_inner, inner, "iid component")?;
            }
            let terms = kept
                .iter()
                .enumerate()
                .map(|(j, _)| {
                    let idx = m.alloc(Node::Lit(Scalar::Int(j as i64)));
                    let elem = graph::call(m, BuiltinId::Get0, &[v, idx]);
                    lower_measure_density(m, inner, elem)
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(fold_add(m, &terms))
        }
        // Positional `joint(M₁, …, Mₖ)`: the variate is the flat `cat` of the
        // components' variates, so a slot index addresses a component only when
        // EVERY component is scalar — the same guard [`lower_joint`] applies before
        // its own `get0` slicing, and required of dropped components too, since a
        // non-scalar one would shift every later slot.
        Some(BuiltinId::Joint) => {
            let comps = {
                let c = graph::expect_call(m, m_inner, BuiltinId::Joint)
                    .ok_or_else(|| refuse(m_inner, m, "expected joint"))?;
                // The keyword form is field-keyed; report that before the point.
                if !c.named.is_empty() {
                    return Err(refuse(
                        m_inner,
                        m,
                        "structural projection by INDEX over a KEYWORD joint: its variate is a \
                         record keyed by field name — project it by name, `get(_, [\"a\", …])`",
                    ));
                }
                if c.args.is_empty() {
                    return Err(refuse(m_inner, m, "joint needs at least one component"));
                }
                c.args.to_vec()
            };
            refuse_bad_index_point(m, m_inner, v, raw.len())?;
            for &comp in &comps {
                let (resolved, _) = resolve_ref(m, comp);
                let kind = match m.type_of(resolved) {
                    Some(Type::Measure { domain, .. }) => variate_kind(domain),
                    _ => None,
                };
                if kind != Some(VariateKind::Scalar) {
                    return Err(refuse(
                        comp,
                        m,
                        "structural projection by index over a positional joint needs every \
                         component's variate CONFIRMED scalar; a non-scalar one occupies several \
                         `cat` slots",
                    ));
                }
            }
            let kept = normalize_selected_indices(m, m_inner, raw, one_based, comps.len())?;
            for (i, &comp) in comps.iter().enumerate() {
                if !kept.contains(&i) {
                    refuse_unnormalized_dropped_component(
                        m,
                        m_inner,
                        comp,
                        &format!("joint component {}", i + 1),
                    )?;
                }
            }
            let terms = kept
                .iter()
                .enumerate()
                .map(|(j, &i)| {
                    let idx = m.alloc(Node::Lit(Scalar::Int(j as i64)));
                    let elem = graph::call(m, BuiltinId::Get0, &[v, idx]);
                    lower_measure_density(m, comps[i], elem)
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(fold_add(m, &terms))
        }
        Some(BuiltinId::Jointchain) => {
            lower_scalar_chain_index_projection(m, m_inner, raw, one_based, v)
        }
        // A `relabel` names an index-keyed product's slots, giving it a RECORD
        // variate (§06); a record-of-draws is field-keyed from the start. Neither is
        // addressed by an integer slot.
        Some(BuiltinId::Relabel | BuiltinId::Record) => Err(refuse(
            m_inner,
            m,
            "structural projection by INDEX over a field-keyed measure (`relabel`, \
             record-of-draws): its variate is a record, not integer slots — project it by name",
        )),
        other => Err(refuse(
            m_inner,
            m,
            &format!(
                "structural projection (§06 case 2) by INDEX needs an index-keyed product (`iid`, \
                 positional `joint`, scalar-cat `jointchain`); got `{}`",
                other.map_or("<non-builtin>", BuiltinId::name)
            ),
        )),
    }
}

/// Lower an INDEX projection over a SCALAR-CAT `jointchain` (variate = the `cat`
/// of the components' scalar draws) that keeps a **dependency-respecting leading
/// prefix**, the index-keyed twin of [`lower_jointchain_projection`].
///
/// A record-family chain refuses here: its variate is a record, addressed by field
/// name, not by slot.
///
/// **The keep must be ASCENDING as written, not merely a prefix set.** The sub-chain
/// is rebuilt from `args[..k]` and scored positionally by
/// [`crate::jointchain::lower_jointchain`] — slot `j` of the point feeds component
/// `j` — so a permuted selection such as `get(_, [2, 1])` would score the components
/// against the wrong slots and return a different number with no diagnostic. §07's
/// subset selection does not state whether the result follows selector order or
/// container order, so a permutation has no settled meaning to lower; refuse it. (The
/// by-name arm has no such hazard: its point is a record read by field name.)
fn lower_scalar_chain_index_projection(
    m: &mut Module,
    node: NodeId,
    raw: &[i64],
    one_based: bool,
    v: NodeId,
) -> Result<NodeId, RefuseError> {
    if crate::jointchain::record_variate_fields(m, node).is_some() {
        return Err(refuse(
            node,
            m,
            "structural projection by INDEX over a RECORD-family `jointchain`: its variate is a \
             record keyed by the components' field names — project it by name",
        ));
    }
    let args: Vec<NodeId> = {
        let c = graph::expect_call(m, node, BuiltinId::Jointchain)
            .ok_or_else(|| refuse_jointchain_projection(m, node))?;
        if !c.named.is_empty() || c.args.len() < 2 {
            return Err(refuse_jointchain_projection(m, node));
        }
        c.args.to_vec()
    };
    refuse_bad_index_point(m, node, v, raw.len())?;
    let kept = normalize_selected_indices(m, node, raw, one_based, args.len())?;
    let k = kept.len();
    // Dependency-respecting PREFIX keep ⇔ the kept slots are the leading
    // {0, …, k-1} AS WRITTEN. A different SET drops a slot a kept or later kernel
    // reads — the intractable `kchain` integral. The same set in a different ORDER
    // is a permutation the positional sub-chain cannot express (see the doc
    // comment); both refuse, distinguished so the message is actionable.
    if !kept.iter().copied().eq(0..k) {
        let mut sorted = kept.clone();
        sorted.sort_unstable();
        if sorted.iter().copied().eq(0..k) {
            return Err(refuse(
                node,
                m,
                "projection over a `jointchain` keeps a PERMUTED prefix: the sub-chain scores \
                 positionally and §07 leaves subset order unspecified — write it ascending",
            ));
        }
        return Err(refuse_jointchain_nonprefix(m, node));
    }
    // Each dropped trailing kernel must be a confirmed normalized Markov kernel to
    // integrate to 1 and drop — read from the kernel BODY, never the kernel-type
    // mass (see [`lower_jointchain_projection`]).
    for &dropped in &args[k..] {
        if !crate::jointchain::kernel_body_is_normalized(m, dropped) {
            return Err(refuse(
                node,
                m,
                "structural projection over a `jointchain` drops a trailing kernel whose body is \
                 not a confirmed normalized probability measure, so mass would go missing",
            ));
        }
    }
    if k == 1 {
        // Keep the base slot alone: the marginal is the base measure's density at
        // the projected point's slot 0.
        let idx = m.alloc(Node::Lit(Scalar::Int(0)));
        let elem = graph::call(m, BuiltinId::Get0, &[v, idx]);
        lower_measure_density(m, args[0], elem)
    } else {
        let jointchain_sym = flatppl_core::BuiltinId::Jointchain;
        let sub = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(jointchain_sym),
            args: args[..k].to_vec().into(),
            named: Vec::<NamedArg>::new().into(),
            inputs: None,
        }));
        crate::jointchain::lower_jointchain(m, sub, v)
    }
}

/// Refuse a query point the index arm cannot slice: one of the wrong variate KIND,
/// or of the wrong LENGTH for the `k` selected components.
///
/// Every slot the index arm emits is a `get0(v, j)` for `j` in `0..k`. A scalar point
/// would emit `get0(0.5, 0)` — ill-typed FlatPDL, which inference does not reject on
/// the projected law — and a longer point would have its tail silently dropped. The
/// `lower_pushfwd` entry runs the kind check only on the bijection path, which the
/// projection early return precedes, so the index arms run it themselves.
fn refuse_bad_index_point(
    m: &Module,
    m_inner: NodeId,
    v: NodeId,
    k: usize,
) -> Result<(), RefuseError> {
    // A projection preserves the base's variate kind (an index-keyed product's array
    // / `cat` vector stays one), so the base domain's kind is the point's.
    if let Some(Type::Measure { domain, .. }) = m.type_of(m_inner) {
        let domain = (**domain).clone();
        refuse_variate_kind_mismatch(m, &domain, v)?;
    }
    refuse_point_length_mismatch(m, v, k)
}

/// Refuse a query point whose leading axis length disagrees with the `k` selected
/// components. Only a statically-resolved leading `Dim` can be checked; a dynamic or
/// unresolved length passes, matching how the other lowerings read a point.
fn refuse_point_length_mismatch(m: &Module, v: NodeId, k: usize) -> Result<(), RefuseError> {
    let Some(Type::Array { shape, .. }) = m.type_of(v) else {
        return Ok(());
    };
    let Some(Dim::Static(n)) = shape.first().copied() else {
        return Ok(());
    };
    if n as usize != k {
        return Err(refuse(
            v,
            m,
            &format!(
                "structural projection selects {k} component(s) but the query point has {n}; the \
                 projected variate is the sub-product, so the point's tail would be dropped"
            ),
        ));
    }
    Ok(())
}

/// Normalize a projection's written indices to 0-based component positions over an
/// `n`-slot product, in selection order.
///
/// Refuses an out-of-range index (reported in the user's own convention — `get` is
/// 1-based, `get0` 0-based, §07 `get0`) and a DUPLICATE selection, which would
/// score one component twice and double-count its density term.
fn normalize_selected_indices(
    m: &Module,
    node: NodeId,
    raw: &[i64],
    one_based: bool,
    n: usize,
) -> Result<Vec<usize>, RefuseError> {
    let (lo, hi) = if one_based {
        (1, n as i64)
    } else {
        (0, n as i64 - 1)
    };
    let mut out = Vec::with_capacity(raw.len());
    for &i in raw {
        if i < lo || i > hi {
            return Err(refuse(
                node,
                m,
                &format!(
                    "structural projection selects index {i}, outside {lo}..={hi} for this \
                     {n}-component product ({} indexing, §07 `get0`)",
                    if one_based {
                        "`get` is 1-based"
                    } else {
                        "`get0` is 0-based"
                    }
                ),
            ));
        }
        let idx = (i - lo) as usize;
        if out.contains(&idx) {
            return Err(refuse(
                node,
                m,
                &format!(
                    "structural projection selects index {i} twice — the sub-product would score \
                     that component twice, double-counting its density term"
                ),
            ));
        }
        out.push(idx);
    }
    Ok(out)
}

/// Refuse if a DROPPED component of an index-keyed product is not a CONFIRMED
/// `Mass::Normalized` probability measure — the index-keyed counterpart of
/// [`refuse_unnormalized_dropped_fields`], and the same identity: `∫ M_dropped = 1`
/// holds only at total mass exactly 1, so dropping an unnormalized component would
/// silently omit its mass from the marginal.
fn refuse_unnormalized_dropped_component(
    m: &Module,
    node: NodeId,
    component: NodeId,
    what: &str,
) -> Result<(), RefuseError> {
    let (resolved, _) = resolve_ref(m, component);
    let mass = match m.type_of(resolved) {
        Some(Type::Measure { mass, .. }) => Some(*mass),
        _ => None,
    };
    if mass != Some(Mass::Normalized) {
        return Err(refuse(
            node,
            m,
            &format!(
                "projection drops a non-normalized component ({what}); §06 case 2 requires each \
                 dropped component to be a normalized probability measure"
            ),
        ));
    }
    Ok(())
}

/// The refusal for a structural projection over a `jointchain` whose shape is not
/// a record-family single-draw chain (scalar-cat family, keyword-form, or
/// malformed) — there are no field-keyed variates to project by name.
fn refuse_jointchain_projection(m: &Module, node: NodeId) -> RefuseError {
    refuse(
        node,
        m,
        "structural projection over a `jointchain` is unsupported here: jointchain is a \
         DEPENDENT product (a component's kernel reads earlier variates), and this chain has \
         no field-keyed variates to select by name (scalar-cat / keyword-form / malformed) — \
         marginalizing a component is otherwise a `kchain` integral — refuse rather than \
         mislower",
    )
}

/// The refusal for a NON-PREFIX keep over a `jointchain`: the kept field set is
/// not a leading prefix, so it drops a leading or interior variate that a kept or
/// later kernel depends on — the intractable `kchain` integral, not the free drop
/// a dependency-respecting prefix keep permits.
fn refuse_jointchain_nonprefix(m: &Module, node: NodeId) -> RefuseError {
    refuse(
        node,
        m,
        "structural projection over a `jointchain` keeps a NON-PREFIX field set: it drops a \
         leading or interior variate that a kept or later kernel depends on, so marginalizing \
         it is the intractable `kchain` integral, not the free drop a dependency-respecting \
         prefix keep permits — only a leading prefix of the chain's variates is closed-form — \
         refuse rather than mislower",
    )
}

/// The refusal for `relabel(jointchain, [labels])` whose labels DIFFER from the
/// chain's own variate fields — an ill-formed rename (inference leaves the
/// jointchain's record domain unchanged, so the relabeled names have no
/// well-defined point mapping onto the dependent chain).
fn refuse_jointchain_relabel_rename(m: &Module, node: NodeId) -> RefuseError {
    refuse(
        node,
        m,
        "structural projection over a `relabel(jointchain, …)` whose labels differ from the \
         chain's own variate fields is an ill-formed rename: inference keeps the jointchain's \
         record domain unchanged, so the relabeled names have no well-defined mapping onto the \
         dependent chain — only an identity relabel (or a bare jointchain) exposes a \
         dependency-respecting prefix keep; marginalizing a depended-upon variate is otherwise \
         the `kchain` integral — refuse rather than mislower",
    )
}

/// Lower a structural projection over a record-family `jointchain` `node` that
/// keeps a **dependency-respecting leading prefix** of the chain's variates
/// (§06 "Density of composed measures").
///
/// jointchain kernels read only PRIOR variates, so keeping the first `k` variate
/// fields is dependency-closed: the dropped trailing kernels are normalized
/// Markov kernels that integrate to 1 and drop, and the marginal is exactly the
/// SUB-jointchain over the kept prefix. We recover the chain's ordered variate
/// fields ([`crate::jointchain::record_variate_fields`]), confirm the kept set is
/// the leading `{0, …, k-1}` (else it drops a depended-upon variate — the
/// intractable `kchain` integral — and refuses), verify each dropped trailing
/// kernel's BODY is a confirmed normalized probability measure
/// ([`crate::jointchain::kernel_body_is_normalized`] — reading the body measure's
/// OWN mass, NOT the kernel-type mass, which inference types as `Normalized`
/// unconditionally; a non-normalized dropped body would silently omit mass,
/// mirroring [`refuse_unnormalized_dropped_fields`] for the independent-product
/// arms), then re-dispatch: the base measure alone for a length-1 prefix, else the
/// sub-`jointchain(base, K₁, …, K_{k-1})` through the existing jointchain density
/// lowering.
fn lower_jointchain_projection(
    m: &mut Module,
    node: NodeId,
    fields: &[Box<str>],
    v: NodeId,
) -> Result<NodeId, RefuseError> {
    // The chain's ordered variate fields (base field, then each kernel's field).
    // `None` ⇒ not a record-family single-draw chain — no field-keyed projection.
    let chain_fields = crate::jointchain::record_variate_fields(m, node)
        .ok_or_else(|| refuse_jointchain_projection(m, node))?;
    let chain_names: Vec<&str> = chain_fields.iter().map(|s| m.resolve(*s)).collect();

    // Map each kept field to its position in the chain; a kept name that is not a
    // chain variate is a mis-projection — refuse.
    let mut kept_idx = Vec::with_capacity(fields.len());
    for f in fields {
        let idx = chain_names
            .iter()
            .position(|n| *n == f.as_ref())
            .ok_or_else(|| {
                refuse(
                    node,
                    m,
                    &format!(
                        "structural projection keeps field `{f}` which is not a variate of this \
                         jointchain — refuse rather than mislower"
                    ),
                )
            })?;
        kept_idx.push(idx);
    }
    let k = kept_idx.len();
    // Dependency-respecting PREFIX keep ⇔ the kept indices are exactly the leading
    // {0, …, k-1}. Anything else (a dropped leading/interior variate) is the
    // intractable kchain integral.
    kept_idx.sort_unstable();
    if !kept_idx.iter().copied().eq(0..k) {
        return Err(refuse_jointchain_nonprefix(m, node));
    }

    let args: Vec<NodeId> = {
        let c = graph::expect_call(m, node, BuiltinId::Jointchain)
            .ok_or_else(|| refuse_jointchain_projection(m, node))?;
        // The components in chain order, positional or keyword.
        if c.args.is_empty() {
            c.named.iter().map(|arg| arg.value).collect()
        } else {
            c.args.to_vec()
        }
    };
    // The dropped components are the trailing kernels `args[k..]`; each must be a
    // confirmed normalized Markov kernel (∫ K = 1) to drop cleanly. We must NOT
    // read the kernel-TYPE mass here: inference types EVERY `kernelof(...)` as
    // `Mass::Normalized` regardless of body (crates/infer/src/ops.rs), so a
    // trailing kernel whose BODY is an improper (infinite-mass) measure —
    // `Lebesgue`/`Counting` or an un-normalized combinator — would falsely pass a
    // kernel-type mass check and be dropped as if it integrated to 1, silently
    // lowering to a finite WRONG density. Verify the kernel BODY's own output
    // measure is a confirmed normalized probability measure instead.
    for &dropped in &args[k..] {
        if !crate::jointchain::kernel_body_is_normalized(m, dropped) {
            return Err(refuse(
                node,
                m,
                "structural projection over a `jointchain` drops a trailing kernel whose body is \
                 not a confirmed normalized probability measure (its output measure's own mass is \
                 not `Normalized` — e.g. a base/reference measure `Lebesgue`/`Counting`, or an \
                 un-normalized combinator, whose total mass is infinite or unknown); the \
                 kernel-TYPE mass is unreliable here (inference types every `kernelof` as \
                 normalized regardless of body), and dropping such a kernel would silently omit \
                 mass from the marginal — refuse rather than mislower",
            ));
        }
    }

    if k == 1 && crate::jointchain::keyword_components(m, node).is_none() {
        // Keep only the base variate: the marginal is the base measure's density.
        lower_measure_density(m, args[0], v)
    } else {
        // Keep a prefix: the marginal is the sub-jointchain over the first `k`
        // components (base + first `k-1` kernels). Re-dispatch through the existing
        // jointchain density lowering rather than re-deriving it. A keyword chain
        // keeps its labels, so a single kept component scores at its own field.
        let sub = crate::jointchain::prefix_chain(m, node, k)
            .ok_or_else(|| refuse_jointchain_projection(m, node))?;
        crate::jointchain::lower_jointchain(m, sub, v)
    }
}

/// Extract the ordered component measures of an INDEPENDENT index-keyed product
/// `inner` under a `relabel(inner, [labels])` projection: `iid(M, n)` yields `n`
/// copies of the SAME `M` node (its independent repeats); a positional
/// `joint(M₁, …, Mₖ)` yields its positional args in order. These are the ONLY two
/// forms whose components are independent AND positionally addressable, so a
/// relabel can name each slot and the unselected slots drop cleanly.
///
/// **Refuses (refuse-don't-mislower):**
/// * `jointchain` — a DEPENDENT product; marginalizing a component is a `kchain`
///   integral (see [`refuse_jointchain_projection`]).
/// * a KEYWORD `joint` — already field-keyed; project it by name directly rather
///   than relabeling.
/// * an `iid` whose size is not a statically-resolved 1-D count — a
///   dynamic/multi-axis product's components can't be named slot-by-slot here.
/// * any other measure — not an index-keyed product with nameable slots.
fn independent_product_components(m: &Module, inner: NodeId) -> Result<Vec<NodeId>, RefuseError> {
    let (inner_resolved, _) = resolve_ref(m, inner);
    match builtin_op(m, inner_resolved) {
        Some(BuiltinId::Iid) => {
            let n = iid_static_size(m, inner_resolved).ok_or_else(|| {
                refuse(
                    inner_resolved,
                    m,
                    "relabel over an iid whose size is not a statically-resolved 1-D count \
                     (dynamic / multi-axis / unresolved) — its components cannot be named \
                     slot-by-slot — refuse rather than mislower",
                )
            })?;
            let mm = {
                let c = graph::expect_call(m, inner_resolved, BuiltinId::Iid)
                    .ok_or_else(|| refuse(inner_resolved, m, "expected iid"))?;
                if c.args.len() != 2 {
                    return Err(refuse(
                        inner_resolved,
                        m,
                        "iid expects 2 args (measure, size)",
                    ));
                }
                c.args[0]
            };
            // `n` copies of the SAME measure node — the independent repeats of the
            // iid. Sharing one NodeId across the materialised joint fields is safe:
            // lowering reads the constructor, it does not mutate it per field.
            Ok(vec![mm; n])
        }
        Some(BuiltinId::Joint) => {
            let c = graph::expect_call(m, inner_resolved, BuiltinId::Joint)
                .ok_or_else(|| refuse(inner_resolved, m, "expected joint"))?;
            if !c.named.is_empty() {
                return Err(refuse(
                    inner_resolved,
                    m,
                    "relabel over a KEYWORD joint (already field-keyed) — project it by name \
                     directly rather than relabeling — refuse rather than mislower",
                ));
            }
            if c.args.is_empty() {
                return Err(refuse(
                    inner_resolved,
                    m,
                    "joint needs at least one component",
                ));
            }
            Ok(c.args.to_vec())
        }
        Some(BuiltinId::Jointchain) => Err(refuse_jointchain_projection(m, inner_resolved)),
        other => Err(refuse(
            inner_resolved,
            m,
            &format!(
                "relabel base `{}` is not an INDEPENDENT index-keyed product (iid / positional \
                 joint) — no closed-form field-keyed marginal here — refuse rather than mislower",
                other.map_or("<non-builtin>", BuiltinId::name)
            ),
        )),
    }
}

/// Refuse if any DROPPED field of a field-keyed product (a component in
/// `named` whose name is NOT in the selected `fields`) is not a CONFIRMED
/// `Mass::Normalized` probability measure.
///
/// §06 case 2's closed-form marginal ("the unselected components integrate to
/// 1 and drop") is an identity of an INDEPENDENT PRODUCT OF PROBABILITY
/// MEASURES: `∫ M_dropped = 1` only when `M_dropped`'s total mass is exactly 1.
/// An unnormalized dropped component — `weighted(c, M)` with `c ≠ 1`
/// (`Mass::Finite`), an unbounded `Lebesgue` (`Mass::LocallyFinite`), or an
/// unresolved/`%deferred` mass (`None`/`Mass::Unknown`/`Mass::Deferred`) —
/// integrates to its OWN total mass, not 1; dropping it unchecked would
/// silently omit that mass as a multiplicative (additive in log-space) factor
/// from the marginal. Refuse rather than mislower (a wrong marginal is the
/// worst outcome) — mirroring [`lower_normalize`]'s own reading of the mass
/// via `resolve_ref` + `Module::type_of`.
///
/// `measure_of` extracts the scored measure node from a field's raw value:
/// for a keyword `joint` the value IS the measure; for a record-of-draws it is
/// `draw(Mₐ)` (or a ref to one), unwrapped via [`resolve_component_draw`]. A
/// field whose value does not resolve to a recognisable measure component is
/// left to the caller's own subsequent match (e.g. [`select_projection_fields`]
/// / the density dispatcher) to refuse.
fn refuse_unnormalized_dropped_fields(
    m: &Module,
    node: NodeId,
    named: &[NamedArg],
    fields: &[Box<str>],
    measure_of: impl Fn(&Module, NodeId) -> Option<NodeId>,
) -> Result<(), RefuseError> {
    for field in named {
        if field.kind != NamedKind::Field {
            continue; // a non-field named arg is refused elsewhere by the caller
        }
        let name = m.resolve(field.name);
        if fields.iter().any(|f| f.as_ref() == name) {
            continue; // selected — kept, not dropped
        }
        let Some(measure) = measure_of(m, field.value) else {
            continue;
        };
        let (resolved, _) = resolve_ref(m, measure);
        let mass = match m.type_of(resolved) {
            Some(Type::Measure { mass, .. }) => Some(*mass),
            _ => None,
        };
        if mass != Some(Mass::Normalized) {
            return Err(refuse(
                node,
                m,
                &format!(
                    "projection drops a non-normalized component (field `{name}`); the marginal \
                     is not closed-form here (§06 case 2 requires each dropped component to be a \
                     normalized probability measure) — refuse rather than mislower",
                ),
            ));
        }
    }
    Ok(())
}

/// Pick, in `fields` order, the `%field` component of `source` whose name
/// resolves to each selected field string. Refuse (rather than silently drop) a
/// selected field with no matching component — a projection that names a field
/// the product does not carry is malformed.
///
/// Also refuse a DUPLICATE selected field (`get(_, ["a", "a"])`): building a
/// sub-joint/sub-record with the same `%field a` twice would make
/// [`lower_keyword_joint`] / [`lower_record_of_draws`] sum ONE density term
/// per named entry — double-counting `a`'s contribution to the marginal.
/// Refuse rather than silently double-count.
fn select_projection_fields(
    m: &Module,
    node: NodeId,
    source: &[NamedArg],
    fields: &[Box<str>],
) -> Result<Vec<NamedArg>, RefuseError> {
    let mut seen: Vec<&str> = Vec::with_capacity(fields.len());
    let mut out = Vec::with_capacity(fields.len());
    for f in fields {
        if seen.contains(&f.as_ref()) {
            return Err(refuse(
                node,
                m,
                &format!(
                    "projection selects a duplicate field `{f}` — the sub-product would score it \
                     twice, double-counting its density term — refuse rather than mislower"
                ),
            ));
        }
        seen.push(f.as_ref());
        let found = source
            .iter()
            .find(|n| n.kind == NamedKind::Field && m.resolve(n.name) == f.as_ref())
            .ok_or_else(|| {
                refuse(
                    node,
                    m,
                    &format!(
                        "projection selects field `{f}` that is not a component of the product \
                         measure — refuse rather than mislower"
                    ),
                )
            })?;
        out.push(*found);
    }
    Ok(out)
}

/// The statically-known trajectory length of a `markovchain` / `kscan` node,
/// read from its own inferred domain shape. `flatppl_infer`'s
/// `trajectory_measure` types the node as `Measure{Array{[len], init-type}}`,
/// folding `markovchain`'s `n` at `Level::Shape` and taking `kscan`'s from
/// `xs`'s leading dim — so a named or computed length resolves as readily as a
/// literal.
///
/// `None` for a dynamic length and for a RECORD-state chain, whose trajectory
/// is a table (§06 `markovchain`: "If `init` and `traj[i]` are records, then the
/// trajectories are tables, not arrays") and which inference leaves with a
/// deferred domain. Both refuse in [`crate::chain`] rather than unroll on a
/// guess.
pub(crate) fn trajectory_static_len(m: &Module, chain_node: NodeId) -> Option<usize> {
    let Some(Type::Measure { domain, .. }) = m.type_of(chain_node) else {
        return None;
    };
    let Type::Array { shape, .. } = domain.as_ref() else {
        return None;
    };
    if shape.len() != 1 {
        return None;
    }
    match shape[0] {
        Dim::Static(n) => Some(n as usize),
        Dim::Dynamic => None,
    }
}

/// A density in a generic function can need the caller's axes both to
/// select the reduction and to resolve the product size. Apply that function
/// before lowering its query, leaving ordinary fixed-shape scores shared.
pub(crate) fn apply_deferred_score(m: &mut Module, id: NodeId) -> Option<NodeId> {
    let Node::Call(call) = m.node(id) else {
        return None;
    };
    let callee = match call.head {
        CallHead::User(callee) => callee,
        CallHead::Builtin(BuiltinId::Broadcast) => *call.args.first()?,
        _ => return None,
    };
    let callee = resolve_ref_chain(m, callee).0;
    let function = graph::expect_call(m, callee, BuiltinId::Functionof)?;
    let mut pending = vec![*function.args.first()?];
    let mut seen = std::collections::HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        let Node::Call(query) = m.node(node) else {
            continue;
        };
        match query.head.builtin() {
            Some(BuiltinId::Functionof | BuiltinId::Kernelof) => continue,
            Some(BuiltinId::Logdensityof | BuiltinId::Densityof | BuiltinId::Totalmass) => {
                let mut laws = vec![*query.args.first()?];
                let mut visited = std::collections::HashSet::new();
                while let Some(law) = laws.pop() {
                    let law = resolve_ref_chain(m, law).0;
                    if !visited.insert(law) {
                        continue;
                    }
                    // A callable can hide a broadcast under another measure
                    // operation. Inspect its definition before choosing axes.
                    if let Node::Call(call) = m.node(law)
                        && let CallHead::User(callee) = call.head
                        && let Some(body) = graph::expect_call(
                            m,
                            resolve_ref_chain(m, callee).0,
                            BuiltinId::Functionof,
                        )
                        .and_then(|f| f.args.first())
                    {
                        laws.push(*body);
                    }
                    if dynamic_product(m, law)
                        || (builtin_op(m, law) == Some(BuiltinId::Broadcast)
                            && (matches!(m.type_of(law), Some(Type::Measure { domain, .. }) if **domain == Type::Deferred)
                                || query.args.get(1).is_some_and(|&point| {
                                    matches!(
                                        m.type_of(point),
                                        None | Some(Type::Any | Type::Deferred)
                                    )
                                })))
                    {
                        if builtin_op(m, id) == Some(BuiltinId::Broadcast) {
                            return broadcast::apply_cell_score(m, id);
                        }
                        return crate::kernel::reduce_kernel_application(m, id);
                    }
                    if let Node::Call(inner) = m.node(law) {
                        laws.extend(
                            inner
                                .args
                                .iter()
                                .copied()
                                .chain(inner.named.iter().map(|a| a.value))
                                .filter(|&arg| {
                                    matches!(m.type_of(arg), Some(Type::Measure { .. }))
                                        || matches!(m.node(arg), Node::Call(call) if matches!(call.head, CallHead::User(_)))
                                }),
                        );
                    }
                }
            }
            _ => {}
        }
        pending.extend(m.node(node).children());
    }
    None
}

fn dynamic_product(m: &Module, law: NodeId) -> bool {
    matches!(m.type_of(law), Some(Type::Measure { domain, .. })
        if matches!(domain.as_ref(), Type::Array { shape, .. } if shape.contains(&Dim::Dynamic)))
}

/// A named input stays symbolic through lowering to preserve the identity
/// of shared draws. Infer its application with the caller's types, keeping
/// those annotations on a private copy for this invocation.
fn resolve_product_sizes(m: &mut Module, body: NodeId, bound: &[(Ref, NodeId)]) -> NodeId {
    if !dynamic_product(m, body) {
        return body;
    }
    let seeds: Vec<_> = bound
        .iter()
        .filter(|(r, _)| r.ns == RefNs::SelfMod)
        .filter_map(|(r, value)| {
            let input = m.binding_by_name(r.name)?;
            Some((m.binding(input).rhs, m.type_of(*value)?.clone()))
        })
        .collect();
    if seeds.is_empty() {
        return body;
    }
    let (types, _) = flatppl_infer::infer_expression(m, body, &seeds);
    let mut copies = std::collections::HashMap::new();
    let applied = crate::graph_calls::clone_body(m, body, &mut copies);
    for (node, ty) in types {
        if let Some(&copy) = copies.get(&node)
            && copy != node
        {
            m.set_type(copy, ty);
        }
    }
    applied
}

/// Static outer product axes, excluding the inner measure's event shape.
/// Shape inference has already resolved fixed expressions such as lengthof;
/// genuinely dynamic dimensions and unresolved domains remain unsupported.
pub(crate) fn iid_static_shape(m: &Module, iid_node: NodeId) -> Option<Vec<usize>> {
    let Some(Type::Measure { domain, .. }) = m.type_of(iid_node) else {
        return None;
    };
    let Type::Array { shape, .. } = domain.as_ref() else {
        return None;
    };
    shape
        .iter()
        .map(|dim| match dim {
            Dim::Static(n) => Some(*n as usize),
            Dim::Dynamic => None,
        })
        .collect()
}

/// Whether an `iid`'s scalar size folds to 0 (see [`flatppl_infer::fixed_int_value`]).
fn iid_size_folds_to_zero(m: &mut Module, iid_node: NodeId) -> bool {
    let Some(size) =
        graph::expect_call(m, iid_node, BuiltinId::Iid).and_then(|c| c.args.get(1).copied())
    else {
        return false;
    };
    flatppl_infer::fixed_int_value(m, size) == Some(0)
}

/// One-dimensional repeat count for position-based projections and set laws.
pub(crate) fn iid_static_size(m: &Module, iid_node: NodeId) -> Option<usize> {
    let shape = iid_static_shape(m, iid_node)?;
    let [n] = shape.as_slice() else {
        return None;
    };
    Some(*n)
}

/// The static ROW COUNT of an `iid` whose variate is a **table** — a
/// record-valued `M` under a scalar size (§06 `iid`: "When `M` is record-valued
/// and `size` is a scalar length, the variate is an $N$-row table — one row per
/// draw of `M`'s record"). `flatppl_infer::iid_type` types that case
/// `Type::Table`, not `Type::Array`, so [`iid_static_size`] reads `None` for it.
///
/// **Deliberately separate from [`iid_static_size`] rather than a widening of
/// it.** That reader is shared with `sample::lower_draw`'s `iid(K, n)` fan-out,
/// which batches `builtin_sample` over an ARRAY leading axis; a table variate
/// needs a different sample form, so teaching the shared reader about tables
/// would silently change the sampling path too. Only the density unroll in
/// [`lower_iid`] indexes a table row (`get0(t, i)` → the `i`-th row as a record,
/// §03 "Indexing"), so only it reads this.
///
/// A `Dim::Dynamic` row count yields `None` (refuse, same as the array case). A
/// `Dim::Static(0)` also yields `None`: §06 makes a zero-resolving size over a
/// record-valued `M` "an error rather than the empty product measure ..., as a
/// table has no zero-row form", so the caller must refuse instead of emitting
/// the empty-product `0.0` that the array case is entitled to.
/// `flatppl_infer::ops::iid_type` refuses that shape upstream (`5aee522`), so a
/// zero-row table type no longer reaches here; the arm stays as the local floor,
/// since this reader must never hand a caller a count the spec forbids.
fn iid_static_table_rows(m: &Module, iid_node: NodeId) -> Option<usize> {
    let Some(Type::Measure { domain, .. }) = m.type_of(iid_node) else {
        return None;
    };
    let Type::Table { nrows, .. } = domain.as_ref() else {
        return None;
    };
    match nrows {
        Dim::Static(0) | Dim::Dynamic => None,
        Dim::Static(n) => Some(*n as usize),
    }
}

/// IID log density is a sum over independent observations (§06).
/// Primitive scalar kernels use a direct axis expression. Nested primitive
/// products flatten independent sums. Other array-valued observations map one
/// reified density over the outer collection, preserving each observation cell.
/// Static product axes are required; an empty product returns the empty sum.
fn lower_iid(m: &mut Module, node: NodeId, v: NodeId) -> Result<NodeId, RefuseError> {
    // Applying a reified component rebuilds its product node. Recover the
    // concrete shape without borrowing the unapplied kernel's annotations.
    if m.type_of(node).is_none()
        && let Some(ty) = flatppl_infer::infer_expression(m, node, &[])
            .0
            .remove(&node)
    {
        m.set_type(node, ty);
    }
    // A derived scalar size that folds to 0 types as `%dynamic` (the
    // 2026-08-20 zero-size ruling), so read its value: an array `iid` of size
    // 0 is the empty product measure, log-density 0 (§06 `iid`), whatever the
    // observation. (A record-valued M at size 0 is refused in inference.)
    if iid_static_shape(m, node).is_none() && iid_size_folds_to_zero(m, node) {
        return Ok(m.alloc(Node::Lit(Scalar::Real(0.0))));
    }
    // Record-valued products with a scalar size are tables, whose row count
    // comes from a separate reader. Their row remains the whole inner event.
    let shape = iid_static_shape(m, node)
        .or_else(|| iid_static_table_rows(m, node).map(|n| vec![n]))
        .ok_or_else(|| {
            refuse(
                node,
                m,
                "iid size is not a statically-resolved shape (dynamic or unresolved domain)",
            )
        })?;
    let m_inner = {
        let c = graph::expect_call(m, node, BuiltinId::Iid)
            .ok_or_else(|| refuse(node, m, "expected iid"))?;
        if c.args.len() != 2 {
            return Err(refuse(node, m, "iid expects 2 args (measure, size)"));
        }
        c.args[0]
    };
    let (resolved, _) = resolve_ref(m, v);
    let observed_shape = match m.type_of(v).or_else(|| m.type_of(resolved)) {
        Some(Type::Array { shape, .. }) => Some(shape.to_vec()),
        Some(Type::Table { nrows, .. }) => Some(vec![*nrows]),
        _ => None,
    };
    // Synthesized inverse maps have no annotation until the next infer pass.
    if observed_shape.is_some_and(|observed| {
        observed
            != shape
                .iter()
                .map(|&n| Dim::Static(n as u32))
                .collect::<Vec<_>>()
    }) {
        return Err(refuse(
            v,
            m,
            "iid observation shape must match its static size",
        ));
    }
    // The empty product has log density zero without evaluating a density body.
    if shape.contains(&0) {
        return Ok(m.alloc(Node::Lit(Scalar::Real(0.0))));
    }
    if shape.len() > 1 {
        return broadcast::sum_density(m, m_inner, v);
    }

    // Primitive-kernel fast path: M is a bare distribution constructor
    // (`split_kernel_constructor` succeeds) with a CONFIRMED SCALAR variate
    // domain (`is_scalar_domain_kernel`) — a non-scalar-domain bare constructor
    // (e.g. `MvNormal`) structurally matches `split_kernel_constructor` but
    // fails the domain gate and falls through to the unroll fallback below
    // (see the doc comment above for why). Emit the axis-native broadcast form
    // — a length-1 array-of-params-record singleton-expanded across the obs
    // axis `v`, summed. This is the card's target and reuses the tested
    // `lower_broadcast_kernel` tail.
    if let Some((ctor_sym, kwargs)) = split_kernel_constructor(m, m_inner)
        && is_scalar_domain_kernel(m, m_inner)
        && ctor_sym != CatalogueId::Base(BuiltinId::Lebesgue)
    {
        let kernel_input = singleton_kernel_input(m, &kwargs, 1);
        let ctor_sym = m.intern(ctor_sym.name());
        return Ok(emit_kernel_broadcast_density(m, ctor_sym, kernel_input, v));
    }

    // Nested-`iid`-of-primitive-kernel fast path: peel through as many further
    // `iid(K, size)` layers as are themselves statically sized, stopping at
    // either a bare constructor (flatten — see the doc comment above) or
    // anything else (fall through to the unroll below unchanged). `depth`
    // counts the peeled layers (the outer `iid` itself is layer 1), which is
    // exactly how many `vector(...)` wraps each kernel param needs — one
    // size-1 axis per peeled layer, singleton-broadcasting against `v`'s own
    // full rank-`depth` shape.
    let mut depth = 1usize;
    let mut cur = m_inner;
    while let Some(c) = graph::expect_call(m, cur, BuiltinId::Iid) {
        if c.args.len() != 2 {
            break;
        }
        let next_inner = c.args[0];
        // Every peeled layer must itself be a statically-resolved 1-D size —
        // the same discipline as the outer size above — before its axis can
        // be folded into the flattened broadcast; a dynamic/multi-axis inner
        // size falls through to the safe unroll fallback instead of guessing
        // a rank.
        if iid_static_size(m, cur).is_none() {
            break;
        }
        if let Some((ctor_sym, kwargs)) = split_kernel_constructor(m, next_inner) {
            if !is_scalar_domain_kernel(m, next_inner)
                || ctor_sym == CatalogueId::Base(BuiltinId::Lebesgue)
            {
                break;
            }
            let kernel_input = singleton_kernel_input(m, &kwargs, depth + 1);
            let ctor_sym = m.intern(ctor_sym.name());
            return Ok(emit_kernel_broadcast_density(m, ctor_sym, kernel_input, v));
        }
        depth += 1;
        cur = next_inner;
    }

    broadcast::sum_density(m, m_inner, v)
}

/// `logdensityof(PoissonProcess(M), v)` — the extended unbinned
/// log-likelihood
/// ```text
/// Σ_j logdensityof(M, v[j]) − totalmass(M)
/// ```
/// which is §06 `PoissonProcess`'s density w.r.t. `iid(Lebesgue, k)`,
/// $\left(\prod_i \lambda(t_i)\right)\exp\left(-\int\lambda\right)$, in log
/// space, with $\lambda$ the intensity's own density. §06's note names it: "In
/// particle physics, a likelihood based on a Poisson process is often called an
/// extended likelihood."
///
/// Two limits, each refused rather than mis-lowered:
///
/// * **The event count is random**, so `PoissonProcess` carries no count
///   argument for [`lower_iid`]'s `iid_static_size` to read. The per-event sum is
///   unrolled over the VARIATE's own statically-known length instead
///   ([`static_array_variate_len`]). A dynamic-length variate is refused; so is a
///   TABLE variate (§06's record-valued points), whose per-row access is not
///   `get0`.
/// * **`Λ = totalmass(M)` must be closed form**, since `totalmass` is a
///   measure-layer query and not FlatPDL ([`closed_form_totalmass`]).
///
/// The per-event term goes back through [`lower_measure_density`], so a composed
/// intensity — §06's own `superpose(weighted(s, sig), weighted(b, bkg))` idiom —
/// scores through the existing `superpose`/`weighted` rules with no new arm.
fn lower_poisson_process(m: &mut Module, node: NodeId, v: NodeId) -> Result<NodeId, RefuseError> {
    let intensity = {
        let c = graph::expect_call(m, node, BuiltinId::PoissonProcess)
            .ok_or_else(|| refuse(node, m, "expected PoissonProcess"))?;
        match c.args.as_ref() {
            [intensity] if c.named.is_empty() => *intensity,
            _ => {
                return Err(refuse(
                    node,
                    m,
                    "PoissonProcess expects one positional `intensity` measure (spec §06)",
                ));
            }
        }
    };

    let n = static_array_variate_len(m, v).ok_or_else(|| {
        refuse(
            node,
            m,
            "PoissonProcess is scored by unrolling over the variate's events, so \
             the variate must be an array of a statically-known length; a \
             dynamic-length array or a record-valued (table) variate is not yet \
             supported",
        )
    })?;

    let total_mass = closed_form_totalmass(m, intensity).ok_or_else(|| {
        refuse(
            node,
            m,
            "PoissonProcess needs a closed-form total mass for its intensity \
             (`totalmass` is not FlatPDL); only a `%normalized` measure, a \
             `superpose` of such, a `weighted` by a variate-independent scalar, \
             and a `Lebesgue` over a bounded `interval(lo, hi)` are derived",
        )
    })?;

    // k = 0 leaves the intensity term empty; the density is then exp(−Λ).
    let events_term = if n == 0 {
        m.alloc(Node::Lit(Scalar::Real(0.0)))
    } else {
        broadcast::sum_density(m, intensity, v)?
    };
    Ok(graph::call(m, BuiltinId::Sub, &[events_term, total_mass]))
}

/// `logdensityof(BinnedPoissonProcess(bins, intensity), n)` through §06's
/// fixed-bins equivalence `pushfwd(fn(bincounts(bins, _)), PoissonProcess(intensity))`.
/// A Poisson process puts independent Poisson counts in disjoint sets, each with
/// mean the intensity's mass there, so with edges $e_0 < \dots < e_k$
/// ```text
/// Σ_j logdensityof(Poisson(rate = μ([e_j, e_{j+1}])), n[j])
/// ```
/// Events outside every bin are dropped, as §07 `bincounts` drops them. The
/// per-bin densities share one `broadcast(Poisson, rates)` body.
///
/// Refused rather than mis-lowered: a record of edge vectors (multi-dimensional
/// bins), edges of no static count, and an intensity whose bin mass has no closed
/// form ([`bin_mass`]).
fn lower_binned_poisson_process(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
) -> Result<NodeId, RefuseError> {
    let (bins, intensity) = {
        let c = graph::expect_call(m, node, BuiltinId::Dist(DistId::BinnedPoissonProcess))
            .ok_or_else(|| refuse(node, m, "expected BinnedPoissonProcess"))?;
        match c.args.as_ref() {
            [bins, intensity] if c.named.is_empty() => (*bins, *intensity),
            _ => {
                return Err(refuse(
                    node,
                    m,
                    "BinnedPoissonProcess expects positional `bins` and `intensity` (spec §06)",
                ));
            }
        }
    };

    let record_bins = {
        let (resolved, _) = resolve_ref_chain(m, bins);
        matches!(
            m.type_of(bins).or_else(|| m.type_of(resolved)),
            Some(Type::Record(_))
        )
    };
    if record_bins {
        return Err(refuse(
            node,
            m,
            "BinnedPoissonProcess with a record of edge vectors (multi-dimensional \
             bins) is not yet supported",
        ));
    }
    let edges = bin_edges(m, bins).ok_or_else(|| {
        refuse(
            node,
            m,
            "BinnedPoissonProcess's edge vector has no static length",
        )
    })?;
    // §07 `bincounts`: "Each edge vector must be strictly increasing".
    let values: Vec<Option<f64>> = edges.iter().map(|&edge| static_real(m, edge)).collect();
    let not_increasing = values
        .windows(2)
        .any(|pair| matches!(pair, [Some(lo), Some(hi)] if hi <= lo));
    if not_increasing {
        return Err(refuse(
            node,
            m,
            "BinnedPoissonProcess's bin edges must be strictly increasing (spec §07 `bincounts`)",
        ));
    }
    let bins_count = edges.len().saturating_sub(1);
    if static_array_variate_len(m, v).is_some_and(|n| n as usize != bins_count) {
        return Err(refuse(
            node,
            m,
            "the count array's length differs from the number of bins",
        ));
    }

    if intensity_has_atom(m, intensity) {
        return Err(refuse(
            node,
            m,
            "BinnedPoissonProcess's intensity has an atom (a `Dirac` or a law over the \
             integers): §07 `bincounts` puts an atom on an inner edge in the upper bin, \
             which a CDF difference misses, so its bin masses are not derived",
        ));
    }
    let mut numerical_masses = Vec::new();
    let rates = match broadcast_bin_masses(m, bins, &edges, &values, intensity) {
        Some(rates) => rates,
        None => {
            let mut rates = Vec::with_capacity(bins_count);
            for pair in edges.windows(2) {
                let rate = bin_mass(m, intensity, pair[0], pair[1], None, &mut numerical_masses)
                    .ok_or_else(|| {
                        refuse(
                            node,
                            m,
                            "BinnedPoissonProcess cannot derive this intensity mass per bin; \
                             closed forms cover normalized univariate continuous constructors, \
                             scalar weights, superpositions, interval restrictions, normalized \
                             restricted constructors, Lebesgue intervals and bounded polynomial \
                             weights. Numerical integration supports function-weighted \
                             finite Lebesgue intervals with static bin edges and requires explicit opt-in",
                        )
                    })?;
                rates.push(rate);
            }
            graph::call(m, BuiltinId::Vector, &rates)
        }
    };
    m.set_type(
        rates,
        Type::Array {
            shape: Box::new([Dim::Static(bins_count as u32)]),
            elem: Box::new(Type::Scalar(ScalarType::Real)),
        },
    );
    let poisson = m.intern("Poisson");
    let rate = m.intern("rate");
    let per_bin = family_per_cell(m, poisson, &[(rate, rates)], v);
    let mut score = graph::call(m, BuiltinId::Sum, &[per_bin]);
    for NumericalBinMass { mass, raw, .. } in numerical_masses {
        // A finite nonnegative raw mass, or a finite log mass or -infinity,
        // is valid. NaN and +infinity include quadrature failures.
        let inf = m.alloc(Node::Lit(Scalar::Real(f64::INFINITY)));
        let valid = graph::call(m, BuiltinId::Lt, &[mass, inf]);
        let valid = if raw {
            let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
            let nonnegative = graph::call(m, BuiltinId::Ge, &[mass, zero]);
            graph::call(m, BuiltinId::Land, &[valid, nonnegative])
        } else {
            valid
        };
        let nan = m.alloc(Node::Lit(Scalar::Real(f64::NAN)));
        score = graph::call(m, BuiltinId::Ifelse, &[valid, score, nan]);
    }
    if values.iter().any(Option::is_none) {
        score = add_bin_edge_check(m, bins, score);
    }
    Ok(score)
}

/// The bin masses as one `(lo, hi)` mass body mapped over the lower and upper
/// edges. Bins are independent, so the program size does not grow with the bin
/// count, as in [`crate::chain`].
///
/// `None` keeps the per-bin form for a mass that needs each bin's static edges:
/// a polynomial weight, numerical integration, or a static infinite edge, whose
/// constant CDF keeps `inf * 0` out of the gradient.
fn broadcast_bin_masses(
    m: &mut Module,
    bins: NodeId,
    edges: &[NodeId],
    values: &[Option<f64>],
    intensity: NodeId,
) -> Option<NodeId> {
    if edges.len() < 2 || values.iter().flatten().any(|value| value.is_infinite()) {
        return None;
    }
    let count = edges.len() - 1;
    let (resolved, _) = resolve_ref_chain(m, bins);
    let edge_type = match m.type_of(bins).or_else(|| m.type_of(resolved)) {
        Some(Type::Array { elem, .. }) => (**elem).clone(),
        _ => Type::Scalar(ScalarType::Real),
    };
    let (lo_label, lo_ref, lo) = broadcast::placeholder(m, edge_type.clone());
    let (hi_label, hi_ref, hi) = broadcast::placeholder(m, edge_type.clone());
    // Numerical masses need static bin edges. Their batched integral runs the
    // lanes in sequence and was slower than one adaptive loop per bin.
    let mass = bin_mass(m, intensity, lo, hi, None, &mut Vec::new())?;
    let written = graph::expect_call(m, resolved, BuiltinId::Vector).is_some()
        || matches!(m.node(resolved), Node::Packed(_));
    let (lower, upper) = if written {
        (
            graph::call(m, BuiltinId::Vector, &edges[..count]),
            graph::call(m, BuiltinId::Vector, &edges[1..]),
        )
    } else {
        let length = m.alloc(Node::Lit(Scalar::Int(count as i64)));
        let zeros = graph::call(m, BuiltinId::Zeros, &[length]);
        let first = graph::call(m, BuiltinId::Indicesof0, &[zeros]);
        let second = graph::call(m, BuiltinId::Indicesof, &[zeros]);
        (
            graph::call(m, BuiltinId::Get0, &[bins, first]),
            graph::call(m, BuiltinId::Get0, &[bins, second]),
        )
    };
    let slice_type = Type::Array {
        shape: Box::new([Dim::Static(count as u32)]),
        elem: Box::new(edge_type),
    };
    m.set_type(lower, slice_type.clone());
    m.set_type(upper, slice_type);
    let inputs = vec![(lo_label, lo_ref), (hi_label, hi_ref)];
    Some(broadcast::map_body(m, mass, inputs, vec![lower, upper], 1))
}

/// Add the edge-validity check of edges known only at run time to `score`.
///
/// Status 9 checks only the parameters of distributions that survive determinization,
/// and the closed form drops the edges. So
/// the score keeps a `bincounts` call, whose own edge check (§07 "Each edge vector
/// must be strictly increasing") fails at run time, as StableHLO status 8 or a JS
/// error. FlatPDL has no empty vector literal, so the edges bin themselves: for
/// strictly increasing edges every edge lands in a bin, and the term
/// `sum(bincounts(bins, bins)) - lengthof(bins)` is zero. It is bound to a synthetic
/// `__bin_edge_check_<n>` binding so the output names it.
fn add_bin_edge_check(m: &mut Module, bins: NodeId, score: NodeId) -> NodeId {
    let counts = graph::call(m, BuiltinId::Bincounts, &[bins, bins]);
    let total = graph::call(m, BuiltinId::Sum, &[counts]);
    let length = graph::call(m, BuiltinId::Lengthof, &[bins]);
    let check = graph::call(m, BuiltinId::Sub, &[total, length]);
    let mut index = m.binding_count();
    let name = loop {
        let name = m.intern(&format!("__bin_edge_check_{index}"));
        if m.binding_by_name(name).is_none() {
            break name;
        }
        index += 1;
    };
    m.add_binding(flatppl_core::Binding {
        name,
        rhs: check,
        doc: None,
        public: false,
        synthetic: true,
    });
    let check = m.alloc(Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }));
    graph::call(m, BuiltinId::Add, &[score, check])
}

/// Whether an atom-bearing leaf, a `Dirac` or a law over the integers, sits under
/// the `superpose`/`weighted` structure [`bin_mass`] walks.
fn intensity_has_atom(m: &Module, measure: NodeId) -> bool {
    let (node, _) = resolve_ref(m, measure);
    if let Some(c) = graph::expect_call(m, node, BuiltinId::Superpose) {
        return c.args.iter().any(|&part| intensity_has_atom(m, part));
    }
    if let Some(c) = graph::expect_call(m, node, BuiltinId::Weighted).filter(|c| c.args.len() == 2)
    {
        return intensity_has_atom(m, c.args[1]);
    }
    builtin_op(m, node) == Some(BuiltinId::Dirac)
        || matches!(
            m.type_of(node),
            Some(Type::Measure { domain, .. }) if matches!(**domain, Type::Scalar(ScalarType::Integer))
        )
}

/// The edge nodes of a one-dimensional `bins`: a written vector's elements, or
/// `get0` of each position of a static-length vector.
fn bin_edges(m: &mut Module, bins: NodeId) -> Option<Vec<NodeId>> {
    let (resolved, _) = resolve_ref_chain(m, bins);
    if let Some(edges) = m.vector_elements(resolved) {
        return Some(edges);
    }
    let len = static_array_variate_len(m, bins)?;
    Some(
        (0..len)
            .map(|j| {
                let j = m.alloc(Node::Lit(Scalar::Int(j.into())));
                graph::call(m, BuiltinId::Get0, &[bins, j])
            })
            .collect(),
    )
}

/// The mass $\mu([lo, hi])$ of the intensity `measure` on one bin, or `None` when
/// no rule applies. Each rule is a §06 identity: `superpose` adds masses,
/// `weighted` by a variate-independent `w` scales them by `w`, `Lebesgue` measures
/// the overlap's length, and an atomless leaf ([`is_atomless_scalar_leaf`]) gives
/// its CDF difference. The constructor's interval mass is a
/// [`flatppl_core::LOG_INTERVAL_MASS`] placeholder, lowered per target later.
///
/// Every rule holds for a closed or a half-open bin alike only because no measure
/// it admits has an atom. A discrete intensity and a `Dirac` are refused for that
/// reason: §07 `bincounts` puts an atom on an inner edge in the upper bin.
fn bin_mass(
    m: &mut Module,
    measure: NodeId,
    lo: NodeId,
    hi: NodeId,
    restriction: Option<(NodeId, NodeId)>,
    numerical_masses: &mut Vec<NumericalBinMass>,
) -> Option<NodeId> {
    let (node, _) = resolve_ref(m, measure);

    // The whole intensity must have finite support, even if this bin is finite.
    // Intersect it with the bin before integrating; a disjoint bin has zero mass.
    if let Some(shape) = recognize_polynomial_over_interval(m, node) {
        let (support_lo, support_hi) = bounded_interval_endpoints(m, &shape)?;
        let (lo, hi) = (static_real(m, lo)?, static_real(m, hi)?);
        if !lo.is_finite() || !hi.is_finite() {
            return None;
        }
        return Some(polynomial_interval_mass(
            m,
            &shape.coefficients,
            lo.max(support_lo),
            hi.min(support_hi),
        ));
    }

    if let Some(parts) = graph::expect_call(m, node, BuiltinId::Superpose)
        .filter(|c| !c.args.is_empty())
        .map(|c| c.args.to_vec())
    {
        let mut masses = Vec::with_capacity(parts.len());
        for part in parts {
            masses.push(bin_mass(m, part, lo, hi, restriction, numerical_masses)?);
        }
        return Some(fold_add(m, &masses));
    }

    if let Some((w, base)) = graph::expect_call(m, node, BuiltinId::Weighted)
        .filter(|c| c.args.len() == 2)
        .map(|c| (c.args[0], c.args[1]))
    {
        if weight_is_variate_dependent(m, w) {
            return numerical_bin_mass(m, node, lo, hi, restriction, numerical_masses);
        }
        let inner = bin_mass(m, base, lo, hi, restriction, numerical_masses)?;
        return Some(graph::call(m, BuiltinId::Mul, &[w, inner]));
    }

    if let Some(base) = graph::expect_call(m, node, BuiltinId::Normalize)
        .filter(|c| c.args.len() == 1)
        .map(|c| c.args[0])
    {
        return normalized_bin_mass(m, base, lo, hi);
    }

    if let Some((base, set)) = graph::expect_call(m, node, BuiltinId::Truncate)
        .filter(|c| c.args.len() == 2)
        .map(|c| (c.args[0], c.args[1]))
    {
        let set = resolve_ref_chain(m, set).0;
        let interval = graph::expect_call(m, set, BuiltinId::Interval)?;
        let [a, b] = *interval.args else { return None };
        let (lo, hi) = intersect_bin_interval(m, lo, hi, a, b);
        let restriction =
            restriction.map_or((a, b), |(x, y)| intersect_bin_interval(m, x, y, a, b));
        return bin_mass(m, base, lo, hi, Some(restriction), numerical_masses);
    }

    // The bin's overlap with an `interval(a, b)`, or the whole bin over `reals`.
    let overlap = |m: &mut Module, set: NodeId| -> Option<(NodeId, Option<(NodeId, NodeId)>)> {
        let (set, _) = resolve_ref_chain(m, set);
        let (lo, hi, bounds) = if m.const_ref(set) == Some(ConstRef::Builtin(BuiltinId::Reals)) {
            (lo, hi, None)
        } else {
            let c =
                graph::expect_call(m, set, BuiltinId::Interval).filter(|c| c.args.len() == 2)?;
            let (a, b) = (c.args[0], c.args[1]);
            let lo = graph::call(m, BuiltinId::Max, &[lo, a]);
            let hi = graph::call(m, BuiltinId::Min, &[hi, b]);
            (lo, hi, Some((a, b)))
        };
        let width = graph::call(m, BuiltinId::Sub, &[hi, lo]);
        let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
        Some((graph::call(m, BuiltinId::Max, &[width, zero]), bounds))
    };

    if let Some(support) = graph::expect_call(m, node, BuiltinId::Lebesgue)
        .and_then(|c| named_or_positional(m, c, "support"))
    {
        return overlap(m, support).map(|(width, _)| width);
    }

    // §08 `Uniform(support)` is flat on its support, so a bin gets its share of
    // the support's length. No target needs a `Uniform` CDF for this.
    if let Some(support) = graph::expect_call(m, node, BuiltinId::Dist(DistId::Uniform))
        .and_then(|c| named_or_positional(m, c, "support"))
    {
        let (width, (a, b)) = match overlap(m, support)? {
            (width, Some(bounds)) => (width, bounds),
            (_, None) => return None,
        };
        let length = graph::call(m, BuiltinId::Sub, &[b, a]);
        return Some(graph::call(m, BuiltinId::Divide, &[width, length]));
    }

    if is_atomless_scalar_leaf(m, node) {
        let log_mass = graph::call(m, BuiltinId::LogIntervalMass, &[node, lo, hi]);
        return Some(graph::call(m, BuiltinId::Exp, &[log_mass]));
    }
    numerical_bin_mass(m, node, lo, hi, restriction, numerical_masses)
}

/// Intersect atomless bins before applying an interval rule. Folding constants
/// here preserves polynomial rules and exact infinite-endpoint specializations.
fn intersect_bin_interval(
    m: &mut Module,
    lo: NodeId,
    hi: NodeId,
    a: NodeId,
    b: NodeId,
) -> (NodeId, NodeId) {
    fn bound(m: &mut Module, a: NodeId, b: NodeId, maximum: bool) -> NodeId {
        let (x, y) = (static_real(m, a), static_real(m, b));
        if let (Some(x), Some(y)) = (x, y) {
            let value = if maximum { x.max(y) } else { x.min(y) };
            return m.alloc(Node::Lit(Scalar::Real(value)));
        }
        let neutral = if maximum {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        if x == Some(neutral) {
            return b;
        }
        if y == Some(neutral) {
            return a;
        }
        graph::call(
            m,
            if maximum {
                BuiltinId::Max
            } else {
                BuiltinId::Min
            },
            &[a, b],
        )
    }
    let lo = bound(m, lo, a, true);
    let hi = bound(m, hi, b, false);
    // The lower endpoint still propagates invalid values through the mass.
    let hi = if static_real(m, hi) == Some(f64::INFINITY) {
        hi
    } else {
        bound(m, lo, hi, true)
    };
    (lo, hi)
}

/// Normalize a restricted scalar constructor or flat reference. Positive scalar
/// factors cancel; other compositions still need a proved normalizer.
fn normalized_bin_mass(
    m: &mut Module,
    measure: NodeId,
    bin_lo: NodeId,
    bin_hi: NodeId,
) -> Option<NodeId> {
    let mut base = resolve_ref_chain(m, measure).0;
    let mut lo = m.alloc(Node::Lit(Scalar::Real(f64::NEG_INFINITY)));
    let mut hi = m.alloc(Node::Lit(Scalar::Real(f64::INFINITY)));
    let mut valid = m.alloc(Node::Lit(Scalar::Bool(true)));
    loop {
        if let Some(call) = graph::expect_call(m, base, BuiltinId::Truncate) {
            let [inner, set] = *call.args else {
                return None;
            };
            let set = resolve_ref_chain(m, set).0;
            let interval = graph::expect_call(m, set, BuiltinId::Interval)?;
            let [a, b] = *interval.args else { return None };
            (lo, hi) = intersect_bin_interval(m, lo, hi, a, b);
            base = resolve_ref_chain(m, inner).0;
        } else if matches!(
            builtin_op(m, base),
            Some(BuiltinId::Weighted | BuiltinId::Logweighted)
        ) {
            let Node::Call(call) = m.node(base) else {
                return None;
            };
            let [weight, inner] = *call.args else {
                return None;
            };
            if weight_is_variate_dependent(m, weight) {
                return None;
            }
            let logarithmic = builtin_op(m, base) == Some(BuiltinId::Logweighted);
            let finite = graph::call(m, BuiltinId::Isfinite, &[weight]);
            valid = graph::call(m, BuiltinId::Land, &[valid, finite]);
            if !logarithmic {
                let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
                let positive = graph::call(m, BuiltinId::Gt, &[weight, zero]);
                valid = graph::call(m, BuiltinId::Land, &[valid, positive]);
            }
            base = resolve_ref_chain(m, inner).0;
        } else {
            break;
        }
    }
    let flat = matches!(
        builtin_op(m, base),
        Some(BuiltinId::Lebesgue | BuiltinId::Dist(DistId::Uniform))
    );
    if flat {
        let Node::Call(call) = m.node(base) else {
            return None;
        };
        let support = named_or_positional(m, call, "support")?;
        let support = resolve_ref_chain(m, support).0;
        if m.const_ref(support) != Some(ConstRef::Builtin(BuiltinId::Reals)) {
            let interval = graph::expect_call(m, support, BuiltinId::Interval)?;
            let [a, b] = *interval.args else { return None };
            if builtin_op(m, base) == Some(BuiltinId::Dist(DistId::Uniform)) {
                let width = graph::call(m, BuiltinId::Sub, &[b, a]);
                let finite = graph::call(m, BuiltinId::Isfinite, &[width]);
                valid = graph::call(m, BuiltinId::Land, &[valid, finite]);
            }
            (lo, hi) = intersect_bin_interval(m, lo, hi, a, b);
        } else if builtin_op(m, base) == Some(BuiltinId::Dist(DistId::Uniform)) {
            return None;
        }
    } else if !is_atomless_scalar_leaf(m, base) {
        return None;
    }
    let log_mass = |m: &mut Module, a, b| {
        if flat {
            let width = graph::call(m, BuiltinId::Sub, &[b, a]);
            log_nonnegative_mass(m, width)
        } else {
            graph::call(m, BuiltinId::LogIntervalMass, &[base, a, b])
        }
    };
    // Z uses the full restricted support, not the observed bins. Keeping both
    // masses logarithmic avoids underflow before their ratio is formed.
    let total = log_mass(m, lo, hi);
    let (lo, hi) = intersect_bin_interval(m, bin_lo, bin_hi, lo, hi);
    let numerator = log_mass(m, lo, hi);
    let share = normalized_logdensity(m, numerator, total);
    let share = graph::call(m, BuiltinId::Exp, &[share]);
    Some(exponential_tilt::guard(m, share, valid))
}

/// Log zero mass is -infinity. Sanitize log's argument before differentiation,
/// while preserving NaN for a negative or invalid mass.
fn log_nonnegative_mass(m: &mut Module, mass: NodeId) -> NodeId {
    if let Some(value) = static_real(m, mass) {
        return if value == 0.0 {
            m.alloc(Node::Lit(Scalar::Real(f64::NEG_INFINITY)))
        } else {
            graph::call(m, BuiltinId::Log, &[mass])
        };
    }
    let empty = graph::call(m, BuiltinId::Iszero, &[mass]);
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    let safe = graph::call(m, BuiltinId::Ifelse, &[empty, one, mass]);
    let log_mass = graph::call(m, BuiltinId::Log, &[safe]);
    let neg_inf = m.alloc(Node::Lit(Scalar::Real(f64::NEG_INFINITY)));
    graph::call(m, BuiltinId::Ifelse, &[empty, neg_inf, log_mass])
}

struct NumericalBinMass {
    intensity: NodeId,
    bounds: (f64, f64),
    mass: NodeId,
    raw: bool,
}

/// Approximate only direct function-weighted scalar Lebesgue intervals. The
/// separate full-support mass detects invalid or nonconvergent intensities even
/// when all observed bins miss the support. Conformance requires opt-in.
fn numerical_bin_mass(
    m: &mut Module,
    node: NodeId,
    lo: NodeId,
    hi: NodeId,
    restriction: Option<(NodeId, NodeId)>,
    numerical_masses: &mut Vec<NumericalBinMass>,
) -> Option<NodeId> {
    let Node::Call(call) = m.node(node).clone() else {
        return None;
    };
    let CallHead::Builtin(head) = call.head else {
        return None;
    };
    if !matches!(head, BuiltinId::Weighted | BuiltinId::Logweighted) || call.args.len() < 2 {
        return None;
    }
    crate::kernel::resolve_reified(m, call.args[0])?;
    let reference = resolve_ref_chain(m, call.args[1]).0;
    let lebesgue = graph::expect_call(m, reference, BuiltinId::Lebesgue)?;
    let support = named_or_positional(m, lebesgue, "support")?;
    let support = resolve_ref_chain(m, support).0;
    let interval = graph::expect_call(m, support, BuiltinId::Interval)?;
    let [a, b] = *interval.args else { return None };
    let (mut a, mut b, lo, hi) = (
        static_real(m, a)?,
        static_real(m, b)?,
        static_real(m, lo)?,
        static_real(m, hi)?,
    );
    if ![a, b, lo, hi].iter().all(|v| v.is_finite()) || a >= b {
        return None;
    }
    if let Some((lower, upper)) = restriction {
        a = a.max(static_real(m, lower)?);
        b = b.min(static_real(m, upper)?).max(a);
    }
    let reference_type = m.type_of(reference)?.clone();
    let raw = head == BuiltinId::Weighted;
    if !numerical_masses
        .iter()
        .any(|entry| entry.intensity == node && entry.bounds == (a, b))
    {
        let lower = m.alloc(Node::Lit(Scalar::Real(a)));
        let upper = m.alloc(Node::Lit(Scalar::Real(b)));
        let support = graph::call(m, BuiltinId::Interval, &[lower, upper]);
        let reference = graph::call(m, BuiltinId::Lebesgue, &[support]);
        m.set_type(reference, reference_type.clone());
        let mut restricted = call.clone();
        restricted.args[1] = reference;
        let restricted = m.alloc(Node::Call(restricted));
        let full = if raw {
            integral::raw_weighted_mass(m, restricted)?
        } else {
            integral::mass(m, restricted)?.ok()?
        };
        numerical_masses.push(NumericalBinMass {
            intensity: node,
            bounds: (a, b),
            mass: full,
            raw,
        });
    }
    let (lo, hi) = (lo.max(a), hi.min(b));
    if lo >= hi {
        return Some(m.alloc(Node::Lit(Scalar::Real(0.0))));
    }
    let lo = m.alloc(Node::Lit(Scalar::Real(lo)));
    let hi = m.alloc(Node::Lit(Scalar::Real(hi)));
    let support = graph::call(m, BuiltinId::Interval, &[lo, hi]);
    let reference = graph::call(m, BuiltinId::Lebesgue, &[support]);
    m.set_type(reference, reference_type);
    let mut clipped = call;
    clipped.args[1] = reference;
    let clipped = m.alloc(Node::Call(clipped));
    if raw {
        integral::raw_weighted_mass(m, clipped)
    } else {
        let log_mass = integral::mass(m, clipped)?.ok()?;
        Some(graph::call(m, BuiltinId::Exp, &[log_mass]))
    }
}

/// `logdensityof(Lebesgue(support = S), v)` = `0` on `S`, `−inf` outside.
///
/// §06 *Fundamental measures* makes `Lebesgue(support = S)` "the canonical
/// continuous reference measure on the support set `S`, restricted to `S`" and
/// says "the `support` parameter specifies where the measure is nonzero; density
/// is zero outside". A measure's density with respect to itself is 1, so the
/// log-density is 0 inside `S` — the same `in(v, S)` gate [`lower_truncate`]
/// builds, over a constant arm.
///
/// Lowering it here rather than leaving a residual
/// `builtin_logdensityof(Lebesgue, …)` leaf keeps the reference measure out of
/// FlatPDL, so no backend needs a `Lebesgue` density builder. `Counting` has the
/// same rule over the integers and is deliberately NOT added in this change.
/// §06 `Counting(support = S)` is the counting measure on the integers restricted
/// to `S`, so its density with respect to itself is 1 on `S ∩ ℤ` and 0 elsewhere:
/// the support gate of [`lower_lebesgue`], plus integrality for a point that is not
/// integer by type.
fn lower_counting(m: &mut Module, node: NodeId, v: NodeId) -> Result<NodeId, RefuseError> {
    let support = {
        let c = graph::expect_call(m, node, BuiltinId::Counting)
            .ok_or_else(|| refuse(node, m, "expected Counting"))?;
        named_or_positional(m, c, "support").ok_or_else(|| {
            refuse(
                node,
                m,
                "Counting expects a `support` set (spec §06 `Counting`)",
            )
        })?
    };
    let mut cond = reference_membership(m, v, support);
    // A point that is integer by type lies on the lattice. A real point does when its
    // fractional part `x - floor(x)`, which lies in [0, 1), is not positive, in every
    // cell of a vector point. §07 `equal` is not defined on reals.
    let whole = match m.type_of(resolve_ref_chain(m, v).0) {
        Some(Type::Scalar(ScalarType::Integer | ScalarType::Boolean)) => None,
        Some(Type::Array { elem, .. })
            if matches!(
                elem.as_ref(),
                Type::Scalar(ScalarType::Integer | ScalarType::Boolean)
            ) =>
        {
            None
        }
        Some(Type::Array { shape, .. }) => {
            if shape.len() != 1 {
                return Err(refuse(
                    node,
                    m,
                    "Counting density of a real point needs a scalar or a vector",
                ));
            }
            let floor = m.intern("floor");
            let floor = m.alloc(Node::Const(floor));
            let floored = graph::call(m, BuiltinId::Broadcast, &[floor, v]);
            let sub = m.intern("sub");
            let sub = m.alloc(Node::Const(sub));
            let fraction = graph::call(m, BuiltinId::Broadcast, &[sub, v, floored]);
            let le = m.intern("le");
            let le = m.alloc(Node::Const(le));
            let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
            let cells = graph::call(m, BuiltinId::Broadcast, &[le, fraction, zero]);
            Some(graph::call(m, BuiltinId::Lall, &[cells]))
        }
        _ => {
            let floored = graph::call(m, BuiltinId::Floor, &[v]);
            let fraction = graph::call(m, BuiltinId::Sub, &[v, floored]);
            let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
            Some(graph::call(m, BuiltinId::Le, &[fraction, zero]))
        }
    };
    if let Some(whole) = whole {
        cond = graph::call(m, BuiltinId::Land, &[cond, whole]);
    }
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    Ok(gate_density(m, cond, zero))
}

fn lower_lebesgue(m: &mut Module, node: NodeId, v: NodeId) -> Result<NodeId, RefuseError> {
    let support = {
        let c = graph::expect_call(m, node, BuiltinId::Lebesgue)
            .ok_or_else(|| refuse(node, m, "expected Lebesgue"))?;
        named_or_positional(m, c, "support").ok_or_else(|| {
            refuse(
                node,
                m,
                "Lebesgue expects a `support` set (spec §06 `Lebesgue`)",
            )
        })?
    };
    let cond = if let Some(integral::Rectangle {
        bounds: [xlo, xhi, ylo, yhi],
        fields: None,
    }) = integral::rectangular_support_bounds(m, support)
    {
        // A broadcast can bind numeric endpoints, but its cells cannot take
        // the set itself as an argument. Keep the membership structure here.
        let x = graph::call(m, BuiltinId::Interval, &[xlo, xhi]);
        let y = graph::call(m, BuiltinId::Interval, &[ylo, yhi]);
        let rectangle = graph::call(m, BuiltinId::Cartprod, &[x, y]);
        graph::call(m, BuiltinId::In, &[v, rectangle])
    } else {
        reference_membership(m, v, support)
    };
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    Ok(gate_density(m, cond, zero))
}

fn reference_membership(m: &mut Module, v: NodeId, support: NodeId) -> NodeId {
    let set = resolve_ref_chain(m, support).0;
    if let Some(fields) = graph::expect_call(m, set, BuiltinId::Cartprod)
        .filter(|c| !c.named.is_empty())
        .map(|c| c.named.to_vec())
    {
        let mut result = m.alloc(Node::Lit(Scalar::Bool(true)));
        for field in fields {
            let key = m.alloc(Node::Lit(Scalar::Str(m.resolve(field.name).into())));
            let value = graph::call(m, BuiltinId::Get, &[v, key]);
            let member = reference_membership(m, value, field.value);
            result = graph::call(m, BuiltinId::Land, &[result, member]);
        }
        return result;
    }
    graph::call(m, BuiltinId::In, &[v, support])
}

/// The argument named `name` of `c`: the keyword/field entry, the same name
/// inside a positional `record(name = …)` splat (§04), or the plain first
/// positional argument. Immutable read, so it compares resolved strings rather
/// than interning `name`.
fn named_or_positional(m: &Module, c: &Call, name: &str) -> Option<NodeId> {
    let field = |named: &[NamedArg]| -> Option<NodeId> {
        named
            .iter()
            .find(|n| n.kind != NamedKind::Assign && m.resolve(n.name) == name)
            .map(|n| n.value)
    };
    if let Some(v) = field(&c.named) {
        return Some(v);
    }
    let arg = *c.args.first()?;
    Some(arg)
}

/// The statically-known length of an ARRAY variate, following one `(%ref self x)`
/// level (an observed array is usually a named binding). `None` for a dynamic
/// length, a multi-axis shape, or any non-array variate — including a `%table`,
/// whose rows `get0` does not index.
fn static_array_variate_len(m: &Module, v: NodeId) -> Option<u32> {
    let ty = match m.type_of(v) {
        Some(t) => t,
        None => {
            let (resolved, _) = resolve_ref(m, v);
            m.type_of(resolved)?
        }
    };
    match ty {
        Type::Array { shape, .. } if shape.len() == 1 => match shape[0] {
            Dim::Static(n) => Some(n),
            Dim::Dynamic => None,
        },
        _ => None,
    }
}

/// A polynomial weight and the intervals whose intersection bounds its support.
struct PolynomialOverInterval {
    /// `polynomial`'s coefficient vector, element-wise. The elements are arbitrary
    /// deterministic expressions (`[1.0, a]` in a HS3 `polynomial_dist` carries a
    /// free parameter); only the LENGTH has to be static, which is what makes the
    /// degree — and hence the antiderivative — statically known.
    coefficients: Vec<NodeId>,
    intervals: Vec<(NodeId, NodeId)>,
}

/// Recognize `weighted(x -> polynomial(c, x), Lebesgue(S))`, optionally truncated
/// by intervals. `S` is `reals` or an interval. Keep every bound for intersection,
/// and require a literal coefficient vector and the weight's own coordinate.
fn recognize_polynomial_over_interval(
    m: &mut Module,
    node: NodeId,
) -> Option<PolynomialOverInterval> {
    let mut intervals = Vec::new();
    let mut base = resolve_ref_chain(m, node).0;
    while let Some(c) = graph::expect_call(m, base, BuiltinId::Truncate) {
        let [inner, set] = *c.args else { return None };
        let (set, _) = resolve_ref_chain(m, set);
        let ic = graph::expect_call(m, set, BuiltinId::Interval)?;
        let [lo, hi] = *ic.args else { return None };
        intervals.push((lo, hi));
        base = resolve_ref_chain(m, inner).0;
    }

    let (weight, reference, parameter) = {
        let (base, _) = resolve_ref_chain(m, base);
        let c = graph::expect_call(m, base, BuiltinId::Weighted)?;
        if c.args.len() < 2 {
            return None;
        }
        let (weight, reference) = (c.args[0], c.args[1]);
        let weighted = base;
        let parameter = crate::extras::bind_extras(m, weighted, weight, 2, 1).ok()?;
        (weight, reference, parameter)
    };

    // A bounded reference contributes its own interval even under truncation.
    {
        let (reference, _) = resolve_ref_chain(m, reference);
        let c = graph::expect_call(m, reference, BuiltinId::Lebesgue)?;
        let support = named_or_positional(m, c, "support")?;
        let (support, _) = resolve_ref_chain(m, support);
        match m.node(support) {
            Node::Const(_) if m.const_ref(support) == Some(ConstRef::Builtin(BuiltinId::Reals)) => {
            }
            _ => {
                let interval = graph::expect_call(m, support, BuiltinId::Interval)?;
                let [lo, hi] = *interval.args else {
                    return None;
                };
                intervals.push((lo, hi));
            }
        }
    }
    if intervals.is_empty() {
        return None;
    }

    // `x -> polynomial(c, x)`: a single-input reification whose body applies
    // `polynomial` to that input's own placeholder.
    let (body, arg_ref) = weight_function_body(m, weight, &parameter)?;

    let coefficients = {
        let p = graph::expect_call(m, body, BuiltinId::Polynomial)?;
        if p.args.len() != 2 || !p.named.is_empty() {
            return None;
        }
        match m.node(p.args[1]) {
            Node::Ref(r) if *r == arg_ref => {}
            _ => return None,
        }
        let (coeff_node, _) = resolve_ref_chain(m, p.args[0]);
        if matches!(m.node(coeff_node), Node::Packed(_)) {
            m.vector_elements(coeff_node)?
        } else {
            let v = graph::expect_call(m, coeff_node, BuiltinId::Vector)?;
            if v.args.is_empty()
                || !v.named.is_empty()
                || v.args.iter().any(|&c| references_ref(m, c, arg_ref))
            {
                return None;
            }
            v.args.to_vec()
        }
    };

    Some(PolynomialOverInterval {
        coefficients,
        intervals,
    })
}

/// A node's value as a static real, folding the `neg` that a negative literal
/// parses to (`interval(-10.0, 10.0)` reads as `(interval (neg 10.0) 10.0)`) and
/// admitting the built-in `inf`, so an unbounded endpoint is RECOGNIZED as
/// infinite rather than merely unreadable. `None` for anything not static.
pub(crate) fn static_real(m: &Module, id: NodeId) -> Option<f64> {
    let mut promoted = None;
    let mut node = id;
    let mut sign = 1.0;
    for _ in 0..=m.node_count() {
        match m.node(node) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => {
                // A kernel argument can replace a constant just like a query input.
                if m.is_conditioned_input(*name)
                    || promoted
                        .get_or_insert_with(|| crate::canon::promoted_input_names(m))
                        .contains(name)
                {
                    return None;
                }
                node = m.binding(m.binding_by_name(*name)?).rhs;
            }
            Node::Call(c) if c.head.builtin() == Some(BuiltinId::Integer) && c.args.len() == 1 => {
                let x = static_real(m, c.args[0])?;
                return (x.fract() == 0.).then_some(sign * x);
            }
            Node::Lit(Scalar::Real(x)) => return Some(sign * x),
            Node::Lit(Scalar::Int(i)) => return Some(sign * *i as f64),
            Node::Const(_) if m.const_ref(node) == Some(ConstRef::Builtin(BuiltinId::Inf)) => {
                return Some(sign * f64::INFINITY);
            }
            Node::Call(c)
                if matches!(c.head, CallHead::Builtin(BuiltinId::Neg)) && c.args.len() == 1 =>
            {
                sign = -sign;
                node = c.args[0];
            }
            _ => return None,
        }
    }
    None
}

/// Both FINITE endpoints of a [`recognize_polynomial_over_interval`] shape.
///
/// `None` when either endpoint is not a static real, or is not finite: over an
/// unbounded interval a polynomial has infinite mass, which violates §06's
/// "`Z` … finite and nonzero" precondition on `normalize`.
fn bounded_interval_endpoints(m: &Module, shape: &PolynomialOverInterval) -> Option<(f64, f64)> {
    let mut lo = f64::NEG_INFINITY;
    let mut hi = f64::INFINITY;
    for &(lower, upper) in &shape.intervals {
        let lower = static_real(m, lower)?;
        let upper = static_real(m, upper)?;
        if lower.is_nan() || upper.is_nan() {
            return None;
        }
        lo = lo.max(lower);
        hi = hi.min(upper);
    }
    if lo >= hi {
        return Some((0.0, 0.0));
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

/// `Λ = ∫_lo^hi polynomial(c, x) dx` as a deterministic scalar node.
///
/// §07 *Approximation functions* fixes the coefficient order: `polynomial(c, x)`
/// is $\sum_{i=0}^{n-1} c_{i+1} x^i$, where "the first element is the constant
/// term; the $i$-th element is the coefficient of $x^{i-1}$". So term-wise
/// integration gives
///
/// $$\Lambda = \int_{lo}^{hi} \sum_{i=0}^{n-1} c_{i+1}\,x^i \,\mathrm{d}x
///           = \sum_{i=0}^{n-1} c_{i+1}\,\frac{hi^{i+1} - lo^{i+1}}{i+1}.$$
///
/// Evaluate the antiderivative's divided difference by paired Horner recurrences.
/// This avoids subtracting nearby endpoint powers and scales coefficients before
/// forming large powers. As with `polynomial`, ill-conditioned coefficients can
/// still lose precision near a root.
fn polynomial_interval_mass(m: &mut Module, coefficients: &[NodeId], lo: f64, hi: f64) -> NodeId {
    if lo >= hi {
        return m.alloc(Node::Lit(Scalar::Real(0.0)));
    }
    let width = m.alloc(Node::Lit(Scalar::Real(hi - lo)));
    let lo = m.alloc(Node::Lit(Scalar::Real(lo)));
    let hi = m.alloc(Node::Lit(Scalar::Real(hi)));
    let degree = m.alloc(Node::Lit(Scalar::Real(coefficients.len() as f64)));
    let mut value = graph::call(
        m,
        BuiltinId::Divide,
        &[coefficients[coefficients.len() - 1], degree],
    );
    let mut difference = m.alloc(Node::Lit(Scalar::Real(0.0)));
    for (i, &coefficient) in coefficients[..coefficients.len() - 1]
        .iter()
        .enumerate()
        .rev()
    {
        let scaled_difference = graph::call(m, BuiltinId::Mul, &[hi, difference]);
        difference = graph::call(m, BuiltinId::Add, &[scaled_difference, value]);
        let degree = m.alloc(Node::Lit(Scalar::Real((i + 1) as f64)));
        let coefficient = graph::call(m, BuiltinId::Divide, &[coefficient, degree]);
        let scaled_value = graph::call(m, BuiltinId::Mul, &[lo, value]);
        value = graph::call(m, BuiltinId::Add, &[scaled_value, coefficient]);
    }
    // The antiderivative has zero constant term, so its last step only updates
    // the divided difference. Multiplication by the width gives F(hi) - F(lo).
    let scaled_difference = graph::call(m, BuiltinId::Mul, &[hi, difference]);
    difference = graph::call(m, BuiltinId::Add, &[scaled_difference, value]);
    graph::call(m, BuiltinId::Mul, &[width, difference])
}

/// [`polynomial_interval_mass`] for a whole measure node, for
/// [`closed_form_totalmass`]. `None` when the node is not the recognized shape or
/// its interval is not bounded.
fn closed_form_polynomial_interval_mass(m: &mut Module, node: NodeId) -> Option<NodeId> {
    let shape = recognize_polynomial_over_interval(m, node)?;
    let (lo, hi) = bounded_interval_endpoints(m, &shape)?;
    Some(polynomial_interval_mass(m, &shape.coefficients, lo, hi))
}

/// The total mass `Λ = totalmass(M)` of `measure` as a closed-form deterministic
/// scalar node, or `None` when no rule applies.
///
/// `totalmass` is a measure-layer query and is not FlatPDL, so a rule needing
/// `Λ` must synthesize it from the measure's structure. Each rule is a §06
/// identity:
///
/// * a statically `%normalized` measure — `Λ = 1`, since §06 `normalize` defines
///   `Z = totalmass(M)` and returns `M / Z`;
/// * `truncate(iid(D, n), ordered(n))` for atomless scalar probabilities — `Λ = 1/n!`;
/// * `superpose(M₁, …, Mₖ)` — `Λ = Σ Λᵢ` (§06 "measure addition");
/// * `weighted(w, M)` with a variate-INDEPENDENT `w` — `Λ = w · totalmass(M)`,
///   from §06 `weighted`'s $\mathrm{d}\nu = \text{weight}\cdot\mathrm{d}M$. A
///   variate-dependent weight makes `Λ = ∫ w(x)\,\mathrm{d}M(x)` an integral with
///   no closed form, the same guard [`weighted_component_masses`] applies;
/// * `Lebesgue` over `interval(lo, hi)` with mass proved FINITE —
///   `Λ = hi − lo`, the support's length. The `Mass::Finite` check is what rules
///   out an unbounded interval, whose mass is infinite.
/// * `truncate(weighted(x → polynomial(c, x), Lebesgue(reals)), interval(lo, hi))` —
///   the term-wise power rule over the interval
///   ([`closed_form_polynomial_interval_mass`]).
///
/// Anything else yields `None` and the caller refuses. [`lower_normalize`]
/// recognizes an overlapping but different set of `Z` shapes inline; merging the
/// two is left out of this change.
pub(crate) fn closed_form_totalmass(m: &mut Module, measure: NodeId) -> Option<NodeId> {
    let (node, _) = resolve_ref(m, measure);

    // Mass is a property of the applied law, including its fixed inputs.
    if let Some(inner) = applied_mass_law(m, node) {
        return closed_form_totalmass(m, inner);
    }
    if let Some(mass) = broadcast::product_mass(m, node) {
        return Some(mass);
    }
    if let Some(iid) = graph::expect_call(m, node, BuiltinId::Iid)
        && let Some(&law) = iid.args.first()
        && let Some(size) = iid_static_size(m, node)
        && let Some(mass) = closed_form_totalmass(m, law)
    {
        let n = m.alloc(Node::Lit(Scalar::Int(size as i64)));
        return Some(graph::call(m, BuiltinId::Pow, &[mass, n]));
    }
    if let Some(c) = graph::expect_call(m, node, BuiltinId::Joint) {
        let fields: Vec<_> = c
            .args
            .iter()
            .copied()
            .chain(c.named.iter().map(|a| a.value))
            .collect();
        let mut product = m.alloc(Node::Lit(Scalar::Real(1.0)));
        for field in fields {
            let mass = closed_form_totalmass(m, field)?;
            product = graph::call(m, BuiltinId::Mul, &[product, mass]);
        }
        return Some(product);
    }

    // Restriction distributes over addition even when the summands
    // have no common density. Add masses, without comparing references.
    if let Some(cut) = graph::expect_call(m, node, BuiltinId::Truncate)
        && let [base, set] = *cut.args
        && let Some(parts) = graph::expect_call(m, resolve_ref(m, base).0, BuiltinId::Superpose)
            .filter(|sum| !sum.args.is_empty())
            .map(|sum| sum.args.to_vec())
    {
        let mut masses = Vec::with_capacity(parts.len());
        for part in parts {
            let restricted = graph::call(m, BuiltinId::Truncate, &[part, set]);
            masses.push(closed_form_totalmass(m, restricted)?);
        }
        return Some(fold_add(m, &masses));
    }

    if let Some(cut) = graph::expect_call(m, node, BuiltinId::Truncate)
        && let [base, set] = *cut.args
        && let Some(op @ (BuiltinId::Weighted | BuiltinId::Logweighted)) =
            builtin_op(m, resolve_ref(m, base).0)
        && let Some(w) = graph::expect_call(m, resolve_ref(m, base).0, op)
        && let [factor, inner] = *w.args
        && !weight_is_variate_dependent(m, factor)
    {
        let restricted = graph::call(m, BuiltinId::Truncate, &[inner, set]);
        let weighted = graph::call(m, op, &[factor, restricted]);
        return closed_form_totalmass(m, weighted);
    }

    if let Some(cut) = graph::expect_call(m, node, BuiltinId::Truncate)
        && let [base, set] = *cut.args
        && let Some(atom) = applied_point(m, base)
    {
        refuse_truncation_set_kind_mismatch(m, node, base, set).ok()?;
        let keep = graph::call(m, BuiltinId::In, &[atom, set]);
        let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
        let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
        return Some(graph::call(m, BuiltinId::Ifelse, &[keep, one, zero]));
    }

    if let Some(log_mass) = flatppl_model_analysis::posterior::conjugate_log_evidence(m, node) {
        return Some(graph::call(m, BuiltinId::Exp, &[log_mass]));
    }

    if let Some(cut) = graph::expect_call(m, node, BuiltinId::Truncate)
        && let [base, set] = *cut.args
        && let Some(&inner) = graph::expect_call(m, resolve_ref(m, base).0, BuiltinId::Iid)
            .and_then(|iid| iid.args.first())
        && let Some(n) = iid_static_size(m, resolve_ref(m, base).0)
        && let Some(&size) = graph::expect_call(m, resolve_ref(m, set).0, BuiltinId::Ordered)
            .and_then(|s| s.args.first())
        && flatppl_infer::fixed_int_value(m, size) == Some(n as i64)
        && applied_point(m, inner).is_some()
    {
        return Some(m.alloc(Node::Lit(Scalar::Real(if n > 1 { 0.0 } else { 1.0 }))));
    }

    if let Some(correction) = tilt::ordered_log_factorial(m, node, tilt::Use::Mass) {
        let log_mass = graph::call(m, BuiltinId::Neg, &[correction]);
        return Some(graph::call(m, BuiltinId::Exp, &[log_mass]));
    }

    if let Some(mass) = recognize_markov_ksuperpose(m, node) {
        return Some(mass);
    }

    // The unit-mass identity for normalize applies only when its denominator
    // exists. Retain the same check as the score for an exact mass expression.
    if let Some(&inner) =
        graph::expect_call(m, node, BuiltinId::Normalize).and_then(|call| call.args.first())
    {
        check_normalization(m, node, inner).ok()?;
        if tilt::finite_mass_positive(m, inner) != Some(true)
            && let Some((log_z, _)) = composite_log_mass(m, inner).ok()?
        {
            let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
            return Some(with_normalizer_check(m, one, log_z));
        }
    }

    if matches!(
        m.type_of(node),
        Some(Type::Measure {
            mass: Mass::Normalized,
            ..
        })
    ) {
        return Some(m.alloc(Node::Lit(Scalar::Real(1.0))));
    }

    if let Some(parts) = graph::expect_call(m, node, BuiltinId::Superpose)
        .filter(|c| !c.args.is_empty())
        .map(|c| c.args.to_vec())
    {
        let mut masses = Vec::with_capacity(parts.len());
        for part in parts {
            masses.push(closed_form_totalmass(m, part)?);
        }
        return Some(fold_add(m, &masses));
    }

    if let Some(mass) = closed_form_polynomial_interval_mass(m, node) {
        return Some(mass);
    }

    if let Some(interval) = integral::stable_interval(m, node) {
        let log_mass = graph::call(m, BuiltinId::LogIntervalMass, &interval);
        return Some(graph::call(m, BuiltinId::Exp, &[log_mass]));
    }

    if let Some((w, base)) = graph::expect_call(m, node, BuiltinId::Weighted)
        .filter(|c| c.args.len() == 2)
        .map(|c| (c.args[0], c.args[1]))
    {
        if weight_is_variate_dependent(m, w) {
            return None;
        }
        let inner = closed_form_totalmass(m, base)?;
        let mass = graph::call(m, BuiltinId::Mul, &[w, inner]);
        return weighted_mass(m, node, w, mass, exponential_tilt::checked_mass);
    }

    if let Some(c) = graph::expect_call(m, node, BuiltinId::Logweighted)
        && let [w, base] = *c.args
        && !weight_is_variate_dependent(m, w)
    {
        let inner = closed_form_totalmass(m, base)?;
        let factor = graph::call(m, BuiltinId::Exp, &[w]);
        return Some(graph::call(m, BuiltinId::Mul, &[factor, inner]));
    }
    let bounded_reference = matches!(
        m.type_of(node),
        Some(Type::Measure {
            mass: Mass::Finite,
            ..
        })
    );
    // A discrete law restricted to an interval keeps the atoms inside it.
    if let Some((base, lo, hi)) = integral::discrete_truncate(m, node) {
        let log_mass = integral::discrete_log_mass(m, base, lo, hi)?;
        return Some(graph::call(m, BuiltinId::Exp, &[log_mass]));
    }

    if bounded_reference {
        let bounds = {
            let c = graph::expect_call(m, node, BuiltinId::Lebesgue)?;
            let support = named_or_positional(m, c, "support")?;
            let (set, _) = resolve_ref(m, support);
            let ic = graph::expect_call(m, set, BuiltinId::Interval)?;
            if ic.args.len() != 2 {
                return None;
            }
            (ic.args[0], ic.args[1])
        };
        return Some(graph::call(m, BuiltinId::Sub, &[bounds.1, bounds.0]));
    }
    None
}

/// `logdensityof(broadcast(K, arg0, arg1, …), obs)` where `K` is a distribution
/// **constructor** broadcast over per-cell parameter arrays — an array-of-kernels
/// measure (§04 broadcasting; its inferred type is `Measure{Array{shape, cell}}`).
/// Its density at the observed array `obs` is the sum over cells of the per-cell
/// kernel log-density: `Σ_cell logdensityof(K(paramsᵢ), obsᵢ)` (§06 "Density of
/// composed measures", the independent-product Σ rule lifted to an axis).
///
/// **Axis-native, no unroll.** The emitted density is a single axis-level
/// expression — identical for length-3 or length-3000, static or dynamic — so it
/// deliberately does NOT use the `get0`/`iid_static_size`/`fold_add` element
/// unrolling of [`lower_iid`]:
/// ```text
/// kernel_inputs = broadcast(record, p0 = arg0, p1 = arg1, …)   # array-of-records, per cell {pᵢ: argᵢ}
/// lp            = sum( broadcast(builtin_logdensityof, K, kernel_inputs, obs) )
/// ```
/// The positional data-args (`arg0, arg1, …`, everything after the head `K`) bind
/// to `K`'s ordered constructor parameter names (§08, via
/// [`flatppl_infer::distribution_param_names`]) IN ORDER; a data-arg passed by
/// keyword (`broadcast(K, mu = arr)`) keeps its given name. In the outer
/// broadcast, `builtin_logdensityof` is the broadcast head, `K` (the `Const`
/// constructor tag) rides along scalar, and `kernel_inputs` (array of records)
/// and `obs` (array) are zipped to per-cell log-densities; `sum` reduces to the
/// scalar joint. `broadcast`/`record`/`sum` are §04/§07 ops legal in FlatPDL.
///
/// **Head shapes.** The broadcast head resolves to a constructor name from either
/// a bare built-in `Const(sym)` (`broadcast(Poisson, …)`) or a standard-module
/// member `Ref { ns: Module(_), name }` (`broadcast(hepphys.ContinuedPoisson, …)`,
/// §09); both reduce to the member name and emit the BARE `Const(name)` kernel.
///
/// Reified kernels share one lowered density body across argument cells.
/// A value-broadcast (head a deterministic op like `add`) is not a kernel.
/// A head whose resolved name is not a known distribution constructor
/// (`distribution_param_names` → `None`, e.g. a module *function* member) is
/// likewise refused.
fn lower_broadcast_kernel(
    m: &mut Module,
    measure: NodeId,
    obs: NodeId,
    origin: VariateOrigin,
) -> Result<NodeId, RefuseError> {
    // Read the broadcast: args[0] is the head being broadcast; args[1..] the
    // positional data-args; `named` the keyword data-args.
    let (head, pos_args, kw_args) = {
        let c = graph::expect_call(m, measure, BuiltinId::Broadcast)
            .ok_or_else(|| refuse(measure, m, "expected broadcast"))?;
        let Some((&head, pos_args)) = c.args.split_first() else {
            return Err(refuse(measure, m, "broadcast has no head argument"));
        };
        let pos_args = pos_args.to_vec();
        let kw_args: Vec<(Symbol, NodeId)> = c.named.iter().map(|n| (n.name, n.value)).collect();
        (head, pos_args, kw_args)
    };

    if crate::kernel::resolve_reified(m, head).is_some() {
        return broadcast::call_density(m, CallHead::User(head), &pos_args, &kw_args, obs);
    }

    // With no collection operands §04 makes broadcast an ordinary call. In
    // particular, a measure operand is constant even when its variate is a vector.
    if pos_args
        .iter()
        .chain(kw_args.iter().map(|(_, v)| v))
        .all(|&arg| {
            let (resolved, _) = resolve_ref_chain(m, arg);
            matches!(
                m.type_of(arg).or_else(|| m.type_of(resolved)),
                Some(
                    Type::Scalar(_)
                        | Type::Measure { .. }
                        | Type::Function { .. }
                        | Type::Kernel { .. }
                        | Type::Likelihood { .. }
                )
            )
        })
        && let Node::Const(op) = *m.node(head)
        && m.const_ref(head)
            .and_then(CatalogueId::of_const)
            .and_then(flatppl_infer::constructor_param_names_of)
            .is_none()
    {
        let named = kw_args
            .iter()
            .map(|&(name, value)| NamedArg {
                kind: NamedKind::Kwarg,
                name,
                value,
            })
            .collect::<Vec<_>>();
        let call = m.alloc(Node::Call(Call {
            head: CallHead::of_symbol(m, op),
            args: pos_args.into(),
            named: named.into(),
            inputs: None,
        }));
        return lower_measure_density_at(m, call, obs, origin);
    }

    if m.const_ref(head) == Some(ConstRef::Builtin(BuiltinId::Locscale)) {
        let head = CallHead::Builtin(BuiltinId::Locscale);
        return broadcast::call_density(m, head, &pos_args, &kw_args, obs);
    }

    // Table operands need row records (including constructor auto-splatting).
    // Multi-axis observations likewise need the general per-cell density.
    let (resolved_obs, _) = resolve_ref_chain(m, obs);
    let has_table = pos_args
        .iter()
        .chain(kw_args.iter().map(|(_, v)| v))
        .any(|&arg| {
            let (resolved, _) = resolve_ref_chain(m, arg);
            matches!(
                m.type_of(arg).or_else(|| m.type_of(resolved)),
                Some(Type::Table { .. })
            )
        });
    if has_table
        || matches!(m.type_of(obs).or_else(|| m.type_of(resolved_obs)),
        Some(Type::Array { shape, .. }) if shape.len() > 1)
    {
        let head = match *m.node(head) {
            Node::Const(op) => CallHead::of_symbol(m, op),
            _ => CallHead::User(head),
        };
        return broadcast::call_density(m, head, &pos_args, &kw_args, obs);
    }

    // The head must resolve to a distribution CONSTRUCTOR NAME. Two shapes carry
    // one: a bare built-in `Node::Const(sym)` (`broadcast(Poisson, …)`), or a
    // standard-module member `Node::Ref { ns: Module(_), name }`
    // (`broadcast(hepphys.ContinuedPoisson, …)`, §09). Both reduce to the member
    // name symbol; the kernel is emitted BARE as `Const(name)` (below) — the same
    // tag the engine's kernel registry keys, module-qualified or not.
    //
    // A value-broadcast (`broadcast(add, a, b)`, head a deterministic op) reaching
    // the measure dispatcher must NOT be mislowered as a kernel; nor must a
    // non-module ref (`%ref self …` / `%ref %local …`, which are bindings, not
    // constructors). Refuse.
    let ctor_sym = match *m.node(head) {
        Node::Const(sym) => sym,
        Node::Ref(Ref {
            ns: RefNs::Module(_),
            name,
        }) => name,
        _ => {
            return Err(refuse(
                measure,
                m,
                "broadcast head is not a distribution constructor (value-broadcast used as a measure)",
            ));
        }
    };

    // Ordered constructor parameter names (spec §08 distributions + §06
    // fundamental measures). `None` ⇒ the head is not a known measure
    // constructor (e.g. a deterministic op) ⇒ refuse.
    let param_names =
        flatppl_infer::constructor_param_names(m.resolve(ctor_sym)).ok_or_else(|| {
            refuse(
                measure,
                m,
                "broadcast head is not a known distribution constructor",
            )
        })?;

    // More positional data-args than the constructor has parameters cannot bind
    // by position — refuse rather than drop or misname.
    if pos_args.len() > param_names.len() {
        return Err(refuse(
            measure,
            m,
            "broadcast has more positional data-args than the constructor has parameters",
        ));
    }

    // Per-cell record fields: positional args bind to param names in order; a
    // keyword data-arg keeps its given name.
    let mut fields: Vec<(Symbol, NodeId)> = Vec::with_capacity(pos_args.len() + kw_args.len());
    for (i, &arg) in pos_args.iter().enumerate() {
        let name = m.intern(&param_names[i]);
        fields.push((name, arg));
    }
    fields.extend(kw_args);

    // lp = sum(broadcast(builtin_logdensityof, K, kernel_inputs, obs)): the
    // `builtin_logdensityof` head is applied per cell to the scalar constructor
    // tag `K` and the zipped (kernel_input, obs) pair; `sum` reduces the array of
    // per-cell log-densities to the scalar joint density.
    let per_cell = family_per_cell(m, ctor_sym, &fields, obs);
    // A scalar point has no broadcast axes to reduce, even if a parameter
    // only acquires its shape when the enclosing function is applied.
    let point = known_type(m, obs);
    if matches!(point, Some(Type::Scalar(_))) {
        Ok(per_cell)
    } else {
        Ok(graph::call(m, BuiltinId::Sum, &[per_cell]))
    }
}

/// The per-cell log-densities of a kernel broadcast or a mixture family: the kernel `K`
/// evaluated at the record `record(p0 = arg0[cell], …)` of each cell's parameters and at
/// `obs[cell]`.
///
/// When some argument is an array, `broadcast(record, p0 = arg0, …)` is an array of per-cell
/// records, and `broadcast(builtin_logdensityof, K, kernel_inputs, obs)` zips it with the
/// observations. Otherwise there is no axis to iterate, that broadcast would be a bare
/// record, and §04 "Broadcasting", "Disallowed inputs" does not allow a record as an operand
/// of the outer `broadcast`. The per-cell callee then takes the record's fields, and the
/// observations, as operands of its own and builds the record itself:
/// `broadcast(fn(builtin_logdensityof(K, record(p0 = _, …), _)), arg0, …, obs)`. A scalar
/// argument is held constant and an array argument is iterated, as in the record form, and
/// the callee captures nothing: every parameter reaches it as an operand.
fn family_per_cell(
    m: &mut Module,
    ctor_sym: Symbol,
    fields: &[(Symbol, NodeId)],
    obs: NodeId,
) -> NodeId {
    let iterated = fields
        .iter()
        .any(|&(_, arg)| m.type_of(arg).map(outer_rank).unwrap_or(0) > 0);
    if iterated || fields.is_empty() {
        let broadcast_sym = flatppl_core::BuiltinId::Broadcast;
        let record_head = {
            let record_sym = m.intern("record");
            m.alloc(Node::Const(record_sym))
        };
        let record_kwargs: Vec<NamedArg> = fields
            .iter()
            .map(|&(name, value)| NamedArg {
                kind: NamedKind::Kwarg,
                name,
                value: broadcast::vector_link(m, ctor_sym, name, value, obs).unwrap_or(value),
            })
            .collect();
        let kernel_inputs = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(broadcast_sym),
            args: vec![record_head].into(),
            named: record_kwargs.into(),
            inputs: None,
        }));
        return emit_kernel_broadcast_per_cell(m, ctor_sym, kernel_inputs, obs);
    }
    let mut inputs = Vec::with_capacity(fields.len() + 1);
    let mut record_fields = Vec::with_capacity(fields.len());
    for &(name, _) in fields {
        let (label, reference, point) = broadcast::placeholder(m, Type::Any);
        inputs.push((label, reference));
        record_fields.push(NamedArg {
            kind: NamedKind::Field,
            name,
            value: point,
        });
    }
    let (label, reference, point) = broadcast::placeholder(m, Type::Any);
    inputs.push((label, reference));
    let record_sym = flatppl_core::BuiltinId::Record;
    let kernel_input = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(record_sym),
        args: Box::default(),
        named: record_fields.into(),
        inputs: None,
    }));
    let kernel = m.alloc(Node::Const(ctor_sym));
    let body = graph::call(
        m,
        BuiltinId::BuiltinLogdensityof,
        &[kernel, kernel_input, point],
    );
    let functionof_sym = flatppl_core::BuiltinId::Functionof;
    let per_cell = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(functionof_sym),
        args: vec![body].into(),
        named: Box::default(),
        inputs: Some(Inputs::Spec(inputs.into())),
    }));
    let mut operands = vec![per_cell];
    operands.extend(fields.iter().map(|&(_, value)| value));
    operands.push(obs);
    graph::call(m, BuiltinId::Broadcast, &operands)
}

/// Build the singleton (all-size-1-axes) kernel-params array-of-records for
/// [`lower_iid`]'s primitive and nested-`iid` fast paths: `broadcast(record,
/// p0 = vector^depth(arg0), …)`, where `vector^depth` is `depth` nested
/// `vector(...)` wraps (`vector(arg)` for `depth == 1`, `vector(vector(arg))`
/// for `depth == 2`, …). `depth` is the number of `iid` layers being
/// flattened together — one size-1 axis per layer — so the result is a
/// rank-`depth` array-of-records whose every axis broadcasts (§04 "Size-one
/// array axes are implicitly expanded by repetition") against the
/// corresponding axis of the full-rank obs collection.
///
/// `broadcast` disallows a bare record/tuple input (§04 "Broadcasting",
/// "Disallowed inputs"): the params must be a COLLECTION. Building
/// `vector(record(...))` directly does NOT work — §03 forbids a record as an
/// array LITERAL element (`vector_type` in `flatppl_infer::ops::vector_type`
/// rejects it outright), so a `vector`-of-records is not constructible that
/// way. Instead this reuses exactly the mechanism [`lower_broadcast_kernel`]
/// uses to produce its (real, multi-cell) array-of-records: `broadcast(record,
/// p0 = arr0, …)` synthesizes `Array{elem: Record}` structurally in
/// `broadcast_type`, which is NOT subject to the literal-vector element
/// restriction.
fn singleton_kernel_input(m: &mut Module, kwargs: &[(Symbol, NodeId)], depth: usize) -> NodeId {
    debug_assert!(depth >= 1, "singleton_kernel_input: depth must be >= 1");
    let broadcast_sym = flatppl_core::BuiltinId::Broadcast;
    let record_head = {
        let record_sym = m.intern("record");
        m.alloc(Node::Const(record_sym))
    };
    let record_kwargs: Vec<NamedArg> = kwargs
        .iter()
        .map(|&(name, value)| {
            let mut wrapped = value;
            for _ in 0..depth {
                wrapped = graph::call(m, BuiltinId::Vector, &[wrapped]);
            }
            NamedArg {
                kind: NamedKind::Kwarg,
                name,
                value: wrapped,
            }
        })
        .collect();
    m.alloc(Node::Call(Call {
        head: CallHead::Builtin(broadcast_sym),
        args: vec![record_head].into(),
        named: record_kwargs.into(),
        inputs: None,
    }))
}

/// Emit `sum(broadcast(builtin_logdensityof, K, kernel_input, obs))` — the
/// axis-native kernel-broadcast density tail. `kernel_input` is the array of
/// per-cell constructor records — a length-`n` array for a value-broadcast, or a
/// length-1 array for `iid`'s primitive fast path, whose size-1 axis broadcast
/// replicates across the obs axis (a bare record is NOT a legal broadcast input,
/// §04; see [`lower_iid`]). Shared by [`lower_broadcast_kernel`] and
/// [`lower_iid`]'s primitive fast path.
fn emit_kernel_broadcast_density(
    m: &mut Module,
    ctor_sym: Symbol,
    kernel_input: NodeId,
    obs: NodeId,
) -> NodeId {
    let per_cell = emit_kernel_broadcast_per_cell(m, ctor_sym, kernel_input, obs);
    graph::call(m, BuiltinId::Sum, &[per_cell])
}

/// The per-cell half of [`emit_kernel_broadcast_density`]:
/// `broadcast(builtin_logdensityof, K, kernel_input, obs)`, the ARRAY of
/// per-cell log-densities before any reduction. Split out because the two
/// reductions differ by construct — an independent product reduces it with
/// `sum` (`iid`, value-`broadcast`), a mixture with `logsumexp` after adding
/// the log-weights ([`lower_ksuperpose`]).
fn emit_kernel_broadcast_per_cell(
    m: &mut Module,
    ctor_sym: Symbol,
    kernel_input: NodeId,
    obs: NodeId,
) -> NodeId {
    let broadcast_sym = flatppl_core::BuiltinId::Broadcast;
    let kernel = m.alloc(Node::Const(ctor_sym));
    let ldo_head = {
        let ldo_sym = m.intern("builtin_logdensityof");
        m.alloc(Node::Const(ldo_sym))
    };
    m.alloc(Node::Call(Call {
        head: CallHead::Builtin(broadcast_sym),
        args: vec![ldo_head, kernel, kernel_input, obs].into(),
        named: Vec::<NamedArg>::new().into(),
        inputs: None,
    }))
}

/// `logdensityof(joint(M₁,…,Mₖ), v)` — the positional `cat` form of `joint`
/// (§06 "Joint composition", §06 "Density of composed measures"). This is
/// Score each component at its slice of the concatenated point. Scalar
/// components take one index, vectors take a contiguous range (even when
/// their length is one), and records route through [`lower_keyword_joint`].
///
/// Keyword `joint(name₁ = M₁, …)` (named components → RECORD variate) shares
/// the `joint` op name with the positional form, so it also reaches this
/// function — its components live in `named` rather than `args`, so the
/// dispatch below reads which of `args`/`named` is populated and routes to
/// [`lower_keyword_joint`] for the record form. A call with BOTH populated
/// (mixing positional and keyword components) is neither form — refused,
/// rather than guessing which one was meant.
fn lower_joint(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    origin: VariateOrigin,
) -> Result<NodeId, RefuseError> {
    let (positional, named): (Vec<NodeId>, Vec<NamedArg>) = {
        let c = graph::expect_call(m, node, BuiltinId::Joint)
            .ok_or_else(|| refuse(node, m, "expected joint"))?;
        (c.args.to_vec(), c.named.to_vec())
    };
    for component in positional
        .iter()
        .copied()
        .chain(named.iter().map(|n| n.value))
    {
        let (resolved, _) = resolve_ref_chain(m, component);
        if matches!(m.type_of(resolved), Some(Type::Kernel { inputs, .. }) if !inputs.is_empty()) {
            return Err(refuse(
                node,
                m,
                "a joint of kernels must be applied before its density can be scored",
            ));
        }
    }

    if !positional.is_empty() && !named.is_empty() {
        return Err(refuse(
            node,
            m,
            "joint mixes positional and keyword components; a joint is either the \
             positional cat-variate form or the keyword record-variate form, not both",
        ));
    }

    if !named.is_empty() {
        return lower_keyword_joint(m, node, &named, v, origin);
    }

    let inner = positional;
    if inner.is_empty() {
        return Err(refuse(node, m, "joint needs at least one component"));
    }
    let record_fields: Option<Vec<Vec<Symbol>>> = inner
        .iter()
        .map(|&component| {
            let (resolved, _) = resolve_ref_chain(m, component);
            match m.type_of(resolved) {
                Some(Type::Measure { domain, .. }) => match domain.as_ref() {
                    Type::Record(fields) => Some(fields.iter().map(|(name, _)| *name).collect()),
                    _ => None,
                },
                _ => None,
            }
        })
        .collect();
    if let Some(record_fields) = record_fields {
        // Positional records concatenate fields. Reassemble each component's
        // subrecord, then reuse the named joint's independent scoring.
        let value = materialize_record_value(m, v);
        let value_fields = graph::expect_call(m, value, BuiltinId::Record)
            .filter(|call| call.args.is_empty())
            .ok_or_else(|| refuse(v, m, "joint value must be a record"))?
            .named
            .to_vec();
        let mut components = Vec::with_capacity(inner.len());
        let mut values = Vec::with_capacity(inner.len());
        let mut seen = std::collections::HashSet::new();
        for (i, (&component, fields)) in inner.iter().zip(record_fields).enumerate() {
            let mut subrecord = Vec::with_capacity(fields.len());
            for field in fields {
                if !seen.insert(field) {
                    return Err(refuse(
                        node,
                        m,
                        "joint record components have duplicate fields",
                    ));
                }
                let value = lookup_field(m, &value_fields, field).ok_or_else(|| {
                    refuse(
                        v,
                        m,
                        &format!("missing field {} in joint value record", m.resolve(field)),
                    )
                })?;
                subrecord.push((field, value));
            }
            let name = m.intern(&format!("_j{i}"));
            components.push(NamedArg {
                kind: NamedKind::Field,
                name,
                value: component,
            });
            values.push((name, build_record(m, &subrecord)));
        }
        let value = build_record(m, &values);
        return lower_keyword_joint(m, node, &components, value, origin);
    }
    let mut offset = 0usize;
    let mut terms = Vec::with_capacity(inner.len());
    for mi in inner {
        let resolved = resolve_ref_chain(m, mi).0;
        let domain = match known_type(m, resolved) {
            Some(Type::Measure { domain, .. }) => *domain,
            _ => Type::Deferred,
        };
        let start = m.alloc(Node::Lit(Scalar::Int(offset as i64)));
        let idx = match &domain {
            Type::Scalar(_) => {
                offset += 1;
                start
            }
            Type::Array { shape, elem }
                if matches!(elem.as_ref(), Type::Scalar(_))
                    && matches!(shape.as_ref(), [Dim::Static(_)]) =>
            {
                let Dim::Static(n) = shape[0] else {
                    unreachable!()
                };
                let size = m.alloc(Node::Lit(Scalar::Int(n.into())));
                let zeros = graph::call(m, BuiltinId::Zeros, &[size]);
                let range = graph::call(m, BuiltinId::Indicesof0, &[zeros]);
                offset += n as usize;
                tilt::elementwise(m, BuiltinId::Add, &[range, start])
            }
            _ => {
                return Err(refuse(
                    mi,
                    m,
                    if variate_kind(&domain).is_none() {
                        "unsupported positional joint: cannot split the point into the required component shapes because one shape is unknown"
                    } else {
                        "unsupported positional joint: cannot split the point without scalar or fixed vector domains"
                    },
                ));
            }
        };
        let elem = graph::call(m, BuiltinId::Get0, &[v, idx]);
        m.set_type(elem, domain);
        terms.push(lower_measure_density(m, mi, elem)?);
    }
    refuse_point_length_mismatch(m, v, offset)?;
    Ok(fold_add(m, &terms))
}

/// `logdensityof(joint(name₁ = M₁, …, nameₖ = Mₖ), v)` — the keyword/record form of
/// `joint` (§04 example: `prior = joint(theta1 = Normal(...), theta2 = Exponential(...))`;
/// §06 "Joint composition"). The variate `v` is a RECORD keyed by the SAME field names as
/// the joint's named components — unlike the positional form's flat `cat` vector, so there
/// is no `get0`-slicing.
///
/// Each component is scored independently at its own record field.
///
/// Called only from [`lower_joint`] once it has confirmed `named` is
/// non-empty and `args` is empty, so `named` here is always non-empty.
///
/// **Refuses** (rather than mislowering) when: a named component is not a
/// `%field` (a malformed named arg); the value `v` has no known record shape;
/// `v`'s record carries a positional (non-named) element alongside its
/// named fields; `v`'s record is missing a field that one of the joint's
/// named components expects.
///
/// An extra value-record field NOT named by the joint (e.g. `record(x=.., y=..,
/// z=..)` against `joint(x=.., y=..)`) is silently ignored — this matches the
/// pre-existing leniency of the record-of-draws helper
/// ([`match_independent_record`]) and is not tightened here.
fn lower_keyword_joint(
    m: &mut Module,
    node: NodeId,
    named: &[NamedArg],
    v: NodeId,
    origin: VariateOrigin,
) -> Result<NodeId, RefuseError> {
    for n in named {
        if n.kind != NamedKind::Field {
            return Err(refuse(
                node,
                m,
                "non-field named arg in keyword joint (expected `name = measure` components)",
            ));
        }
    }

    let v = materialize_record_value(m, v);
    let vrec = graph::expect_call(m, v, BuiltinId::Record)
        .ok_or_else(|| refuse(v, m, "joint value must be a record"))?;
    // A stray positional element mixed with the named fields (e.g. `record(0.9,
    // x = 0.5, y = 1.0)`) is not a well-formed field-keyed value record — refuse
    // rather than silently drop the positional slot, mirroring the equivalent
    // guard on `match_independent_record` ("value record with positional args").
    if !vrec.args.is_empty() {
        return Err(refuse(v, m, "joint value record carries positional args"));
    }
    let vrec_named: Vec<NamedArg> = vrec.named.to_vec();

    let mut terms = Vec::with_capacity(named.len());
    for field in named {
        let pinned = lookup_field(m, &vrec_named, field.name).ok_or_else(|| {
            refuse(
                v,
                m,
                &format!(
                    "missing field {} in joint value record",
                    m.resolve(field.name)
                ),
            )
        })?;
        terms.push(lower_measure_density_at(m, field.value, pinned, origin)?);
    }
    Ok(fold_add(m, &terms))
}

/// `functionof` / `kernelof` used AS a measure (spec §04 reification, §11 reified
/// callables). A reification reifies one body expression — the measure it stands
/// for (`broadcast(K, …)`, `Normal(…)`, a `record`-of-draws, …) — held as its
/// single positional `args[0]`; its `Inputs` boundary maps each input name to a
/// `Ref`. Scoring the reified measure is scoring its body, so we UNWRAP to `args[0]`
/// and recurse through the dispatcher: a `broadcast(K, params)` body then reaches
/// [`lower_broadcast_kernel`], a bare constructor body reaches [`build_density_term`]
/// (histfactory's `model = functionof(Poisson.(expected))` applied via
/// `likelihoodof` / `logdensityof(L, θ)`). This adds no new density emission — it
/// only routes the reified body to the existing arm.
///
/// **Boundary threading (refuse-don't-mislower).** Histfactory's boundary is a
/// SELF-REF (`(lam, %ref self lam)`): the body references the param as
/// `(%ref self lam)` — exactly what the per-query θ-inliner
/// ([`substitute_refs_by_name`]) rewrites — so unwrapping the wrapper and recursing
/// binds the θ point unchanged (an `Inputs::Auto` boundary is auto-traced to the
/// same self-refs). But a `Spec` entry whose `Ref` is a LOCAL placeholder
/// (`(x, %ref local _x_)` — a genuine lambda argument) is NOT θ-inlinable: the
/// SelfMod-keyed inliner cannot reach a `(%ref local _x_)` left in the body, and
/// once the wrapper is unwrapped the [`subtree_has_theta_capturing_input`] guard
/// (which scans for a SURVIVING reification's inputs) no longer sees the boundary.
/// Rather than emit a density with a dangling placeholder, we REFUSE.
fn lower_reified_measure(
    m: &mut Module,
    node: NodeId,
    v: NodeId,
    origin: VariateOrigin,
    atoms: &[f64],
) -> Result<NodeId, RefuseError> {
    // The names this reification declares as inputs. Scoring its body conditions
    // on them (§04 "Reification to measures"), so they are held on the module's
    // conditioned-input stack for the duration of the body's lowering below and
    // popped straight after — a sibling measure outside the reification must keep
    // marginalizing over the same latent.
    let entries = match m.node(node) {
        Node::Call(Call {
            inputs: Some(Inputs::Spec(entries)),
            ..
        }) => Some(entries.as_ref()),
        Node::Call(Call {
            inputs: Some(Inputs::Auto),
            ..
        }) => m.auto_inputs_of(node),
        _ => None,
    };
    let declared_inputs: Vec<_> = entries
        .into_iter()
        .flatten()
        .filter(|(_, target)| target.ns == RefNs::SelfMod)
        .map(|(_, target)| target.name)
        .collect();
    let body = {
        let Node::Call(c) = m.node(node) else {
            return Err(refuse(node, m, "expected functionof/kernelof"));
        };
        if c.args.len() != 1 {
            return Err(refuse(
                node,
                m,
                "functionof/kernelof reifies exactly one body expression",
            ));
        }
        // A LOCAL placeholder boundary input is a genuine lambda argument the
        // per-query θ-inliner (SelfMod-keyed) cannot reach once the wrapper is
        // unwrapped — refuse rather than leave a dangling `(%ref local …)` in the
        // scored density.
        if let Some(flatppl_core::Inputs::Spec(entries)) = &c.inputs
            && entries.iter().any(|(_, r)| r.ns == RefNs::Local)
        {
            return Err(refuse(
                node,
                m,
                "functionof/kernelof used as a measure has a placeholder boundary input that \
                     cannot be inlined per query; this reified measure is not yet lowerable — \
                     refuse rather than mislower",
            ));
        }
        c.args[0]
    };
    // The screen above reads boundary ENTRIES, so it misses an `%autoinputs`
    // boundary: the auto-trace records `elementof` self-refs only, never a
    // placeholder, so a placeholder in the body is declared NOWHERE. Scoring it
    // would put a dangling `(%ref %local …)` in the density. §04 *Placeholders and
    // holes*: "All placeholders must appear both in the expression to be reified
    // and the boundary input keyword arguments." `infer`'s undeclared-placeholder
    // error is the front door and stops any caller that acts on diagnostics; a
    // caller that ignores them still reaches here, and this names the obstacle
    // rather than leaving the refusal to the `%failed` type inference left behind.
    if crate::kernel::has_free_local(m, body) {
        return Err(refuse(
            node,
            m,
            "functionof/kernelof used as a measure reaches a placeholder that no boundary input \
             declares (spec §04: a placeholder must appear in the reified expression AND the \
             boundary keyword arguments); scoring it would leave a dangling `%local` ref in the \
             density — refuse rather than mislower",
        ));
    }
    if entries.is_none_or(|inputs| inputs.is_empty()) {
        return Err(refuse(
            node,
            m,
            "functionof/kernelof requires at least one resolved input",
        ));
    }
    m.push_conditioned_inputs(&declared_inputs);
    let scored = lower_measure_density_in_reference(m, body, v, origin, atoms);
    m.pop_conditioned_inputs(declared_inputs.len());
    scored
}

// ---------------------------------------------------------------------------
// Primitive distribution constructor density term (Task 3 helper)
// ---------------------------------------------------------------------------

/// `true` only when `measure_node`'s OWN inferred type is a CONFIRMED
/// scalar-domain measure — `Some(Type::Measure { domain, .. })` with
/// `variate_kind(domain) == Some(VariateKind::Scalar)`. Used by [`lower_iid`]
/// to gate its axis-native broadcast fast paths: a non-scalar-domain kernel
/// (`MvNormal`, `Dirichlet`, `Multinomial`, `Wishart`, `LKJ`, …) must NOT take
/// the size-1-array-of-records flatten (verified only for a scalar-domain
/// kernel's scalar params), so it needs to fail this check and fall through to
/// the `get0` unroll fallback instead. **Fail-closed**: an unknown/deferred
/// domain (`m.type_of` not yet `Some(Type::Measure { .. })`, or `variate_kind`
/// returning `None` for the domain) is NOT scalar — never fast-path on an
/// unconfirmed domain, per refuse-don't-mislower (same discipline as
/// [`lower_joint`]'s component guard, which fails closed the same way).
fn is_scalar_domain_kernel(m: &Module, measure_node: NodeId) -> bool {
    matches!(
        m.type_of(measure_node),
        Some(Type::Measure { domain, .. }) if variate_kind(domain) == Some(VariateKind::Scalar)
    )
}

/// Refuse scoring a measure at a variate whose structural KIND clearly
/// mismatches the measure's variate domain — a scalar `Normal` scored at a
/// record / tuple / vector. Inference does not reject this, so guard here per
/// the refuse-don't-mislower discipline rather than emit an ill-typed
/// `builtin_logdensityof`. Conservative: an unknown side or a matching kind
/// passes; only a definite kind mismatch refuses.
fn refuse_domain_kind_mismatch(
    m: &Module,
    measure: NodeId,
    variate: NodeId,
) -> Result<(), RefuseError> {
    let domain_kind = match m.type_of(measure) {
        Some(Type::Measure { domain, .. }) => variate_kind(domain),
        _ => None,
    };
    let obs_kind = m.type_of(variate).and_then(variate_kind);
    if let (Some(dk), Some(ok)) = (domain_kind, obs_kind)
        && dk != ok
    {
        return Err(refuse(
            variate,
            m,
            "variate type does not match the measure's domain",
        ));
    }
    Ok(())
}

/// Score a primitive constructor at the pinned variate with `builtin_logdensityof`.
pub(crate) fn build_density_term(
    m: &mut Module,
    measure: NodeId,
    pinned: NodeId,
) -> Result<NodeId, RefuseError> {
    // The determinizer recursion descends into record fields, so a nested
    // mismatch surfaces here as a scalar measure meeting a structured value.
    refuse_domain_kind_mismatch(m, measure, pinned)?;

    let (ctor_sym, kwargs) = split_kernel_constructor(m, measure).ok_or_else(|| {
        refuse(
            measure,
            m,
            "primitive measure must be a built-in constructor call with well-formed positional or keyword arguments",
        )
    })?;

    let kernel = crate::density::constructor_tag(m, ctor_sym);
    let kernel_input = build_record(m, &kwargs);
    let builtin = flatppl_core::BuiltinId::BuiltinLogdensityof;
    Ok(m.alloc(Node::Call(Call {
        head: CallHead::Builtin(builtin),
        args: vec![kernel, kernel_input, pinned].into(),
        named: Vec::<NamedArg>::new().into(),
        inputs: None,
    })))
}

// ---------------------------------------------------------------------------
// Helper: reduce a logdensityof measure argument to its underlying measure
// ---------------------------------------------------------------------------

/// Reduce a `logdensityof` measure argument to the measure expression the
/// recursive dispatcher expects.
///
/// The measure argument comes in two shapes that both reduce to "the underlying
/// measure":
///
/// * `lawof(M_value)` — `lawof` reifies a (stochastic) value to its law; we
///   score the value's law, i.e. `M_value` (a record-of-draws, a combinator,
///   …). This is the inline form the Task-3/4 record/combinator goldens use.
/// * a bare measure expression — e.g. `(%ref self pp)` where `pp = kchain(…)`
///   (or any combinator binding), or a grafted cross-module measure handle
///   (`logdensityof(m.d, v)`). Here the measure is already a measure; there is
///   no `lawof` wrapper to strip.
///
/// We resolve the ref-indirection chain and strip a `lawof` if present;
/// otherwise we hand the (original, unresolved) measure node straight to the
/// dispatcher, which resolves the same chain and dispatches by op.
///
/// The `bool` reports whether a `lawof` was stripped. The strip bypasses the
/// dispatcher's `"lawof"` arm entirely, so §04's total-law reading — and hence the
/// caller's [`marginalize_or_refuse_stochastic_law`] — has to be applied here too:
/// `logdensityof(lawof(draw(Normal(mu = a, …))), 0.5)` with `a` latent reaches
/// `build_density_term` directly and would otherwise score the conditional.
///
/// Takes the measure argument node directly (not the enclosing `logdensityof`
/// query), so it works on a grafted node the caller substituted for the original
/// cross-module ref.
fn measure_of_arg(m: &Module, measure_arg: NodeId) -> Result<(NodeId, bool), RefuseError> {
    // A chain, so `M2 = M`, `M = lawof(x)` strips the same `lawof` the direct
    // spelling does (§04 bare-name alias).
    let (resolved, _) = resolve_ref_chain(m, measure_arg);
    if let Some(law) = graph::expect_call(m, resolved, BuiltinId::Lawof) {
        if law.args.len() != 1 {
            return Err(refuse(resolved, m, "lawof expects 1 arg"));
        }
        validate_law_argument(m, law.args[0])?;
        return Ok((law.args[0], true));
    }
    Ok((measure_arg, false))
}

// ---------------------------------------------------------------------------
// Utility: IR construction helpers
// ---------------------------------------------------------------------------

/// Allocate a positional user-function call `(%call callee arg1 arg2 …)`.
pub(crate) fn build_user_call_n(m: &mut Module, callee: NodeId, args: Vec<NodeId>) -> NodeId {
    m.alloc(Node::Call(Call {
        head: CallHead::User(callee),
        args: args.into(),
        named: Vec::<NamedArg>::new().into(),
        inputs: None,
    }))
}

/// The value of the `%field`-named entry `name` in `named`, if present.
pub(crate) fn lookup_field(_m: &Module, named: &[NamedArg], name: Symbol) -> Option<NodeId> {
    named
        .iter()
        .find(|n| n.kind == NamedKind::Field && n.name == name)
        .map(|n| n.value)
}

/// Expose a typed record input through projections, as for a literal query point.
/// Keep the field types: density rules use them before the next inference pass.
pub(crate) fn materialize_record_value(m: &mut Module, v: NodeId) -> NodeId {
    let (resolved, _) = resolve_ref(m, v);
    if !promoted_input(m, v) && graph::expect_call(m, resolved, BuiltinId::Record).is_some() {
        return resolved;
    }
    let Some(Type::Record(fields)) = m.type_of(v).or_else(|| m.type_of(resolved)).cloned() else {
        return resolved;
    };
    let mut values = Vec::with_capacity(fields.len());
    for (name, ty) in fields.iter() {
        let key = m.alloc(Node::Lit(Scalar::Str(m.resolve(*name).into())));
        let field = graph::call(m, BuiltinId::Get, &[v, key]);
        m.set_type(field, ty.clone());
        values.push((*name, field));
    }
    build_record(m, &values)
}

/// The kernel tag naming the constructor `ctor`, as `builtin_logdensityof` takes it.
pub(crate) fn constructor_tag(m: &mut Module, ctor: CatalogueId) -> NodeId {
    let tag = m.intern(ctor.name());
    m.alloc(Node::Const(tag))
}

/// The built-in head of `id`, or `None` if it is not a builtin call.
pub(crate) fn builtin_op(m: &Module, id: NodeId) -> Option<BuiltinId> {
    match m.node(id) {
        Node::Call(c) => c.head.builtin(),
        _ => None,
    }
}

/// Like [`resolve_ref`], but also folds a `get` of a record or tuple literal
/// (through promoted inputs) to the projected field, then keeps resolving.
///
/// Bounded by the node count: a cyclic module is a static error, but the
/// determiniser must not hang on one.
pub(crate) fn resolve_ref_chain(m: &Module, id: NodeId) -> (NodeId, Option<BindingId>) {
    let (mut node, mut bid) = resolve_ref(m, id);
    for _ in 0..m.node_count() {
        let (next, next_bid) = resolve_ref(m, node);
        match next_bid {
            Some(b) => {
                node = next;
                bid = Some(b);
            }
            None => {
                if !matches!(builtin_op(m, node), Some(BuiltinId::Get | BuiltinId::Get0)) {
                    break;
                }
                let promoted = crate::canon::promoted_input_names(m);
                let Some(projected) = crate::canon::project_tuple(m, node, &promoted)
                    .or_else(|| crate::canon::project(m, node, &promoted))
                else {
                    break;
                };
                node = projected;
            }
        }
    }
    (node, bid)
}

/// A refusal naming the construct at `id`.
pub(crate) fn refuse(id: NodeId, m: &Module, reason: &str) -> RefuseError {
    RefuseError {
        node: id,
        construct: name_construct(m, id),
        reason: reason.to_string(),
    }
}

/// Name the construct at `id` the way the SOURCE spells it — the reader has to find
/// this node in their own model, and `Ref(Ref { ns: SelfMod, name: Symbol(5) })` names
/// nothing they wrote. A call reports its op, a reference the binding it names, a
/// literal its value.
pub(crate) fn name_construct(m: &Module, id: NodeId) -> String {
    match m.node(id) {
        Node::Call(c) => c.head.bare_name(m).unwrap_or("user-call").to_string(),
        Node::Ref(Ref { ns, name }) => match ns {
            RefNs::SelfMod | RefNs::Local => format!("`{}`", m.resolve(*name)),
            RefNs::Module(alias) => {
                format!("`{}.{}`", m.resolve(*alias), m.resolve(*name))
            }
        },
        Node::Const(sym) => format!("`{}`", m.resolve(*sym)),
        Node::Lit(s) => match s {
            Scalar::BigInt(v) | Scalar::Decimal(v) => format!("`{v}`"),
            Scalar::Int(v) => format!("`{v}`"),
            Scalar::Real(v) => format!("`{v}`"),
            Scalar::Bool(v) => format!("`{v}`"),
            Scalar::Str(v) => format!("`{v:?}`"),
        },
        Node::Hole => "`_`".to_string(),
        Node::Axis(_) => "axis label".to_string(),
        // Its source spelling is a `vector` literal.
        Node::Packed(_) => "vector".to_string(),
    }
}

/// A refusal for an unhandled measure op (for the combinator refused-list).
pub(crate) fn refuse_op(id: NodeId, m: &Module) -> RefuseError {
    let op = builtin_op(m, id)
        .map_or("unknown", BuiltinId::name)
        .to_string();
    RefuseError {
        node: id,
        construct: op.clone(),
        reason: format!(
            "density lowering for `{op}` is not implemented (deferred to a later task)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_reads_follow_matched_refs_and_keep_nested_scopes_distinct() {
        let mut m = flatppl_syntax::parse("a = 1.0\nb = a\nc = 2.0").unwrap();
        let [a, b, c] = ["a", "b", "c"].map(|name| Ref {
            ns: RefNs::SelfMod,
            name: m.intern(name),
        });
        let local = Ref {
            ns: RefNs::Local,
            name: m.intern("x"),
        };
        let local_value = m.alloc(Node::Ref(local));
        let b_value = m.alloc(Node::Ref(b));
        let shared = graph::call(&mut m, BuiltinId::Add, &[local_value, b_value]);
        let functionof = flatppl_core::BuiltinId::Functionof;
        let nested = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(functionof),
            args: Box::new([shared]),
            named: Box::new([]),
            inputs: Some(Inputs::Spec(Box::new([(local.name, local)]))),
        }));
        assert_eq!(subtree_reaches_boundary_ref(&m, nested, &[local]), None);
        let bound = [(a, shared), (b, nested), (c, nested), (local, nested)];
        assert_eq!(unread_boundary_refs(&m, &bound), [c]);
    }

    #[test]
    fn many_independently_shadowed_locals_share_argument_graphs() {
        let mut m = Module::new();
        let pi = m.intern("pi");
        let seed = m.alloc(Node::Const(pi));
        let functionof = flatppl_core::BuiltinId::Functionof;
        let mut value = seed;
        let mut locals = Vec::new();
        for i in 0..24 {
            let local = Ref {
                ns: RefNs::Local,
                name: m.intern(&format!("x{i}")),
            };
            locals.push(local);
            let arg = m.alloc(Node::Ref(local));
            let body = graph::call(&mut m, BuiltinId::Add, &[value, arg]);
            let nested = m.alloc(Node::Call(Call {
                head: CallHead::Builtin(functionof),
                args: Box::new([body]),
                named: Box::new([]),
                inputs: Some(Inputs::Spec(Box::new([(local.name, local)]))),
            }));
            let applied = m.alloc(Node::Call(Call {
                head: CallHead::User(nested),
                args: Box::new([seed]),
                named: Box::new([]),
                inputs: None,
            }));
            value = graph::call(&mut m, BuiltinId::Add, &[value, applied]);
        }
        let bound: Vec<_> = locals.iter().map(|r| (*r, value)).collect();
        assert_eq!(unread_boundary_refs(&m, &bound), locals);
    }

    #[test]
    fn a_reified_kernel_closes_its_draws_but_its_argument_can_still_be_random() {
        let mut m = flatppl_syntax::parse(
            "mu ~ Normal(0, 1)\ny ~ Normal(mu, 1)\nK = kernelof(y, mu)\n\
             x ~ Normal(0, 1)\nfixed = K(mu = 1.0)\nrandom = K(mu = x)",
        )
        .unwrap();
        let [fixed, random] = ["fixed", "random"].map(|name| {
            let symbol = m.intern(name);
            m.binding(m.binding_by_name(symbol).unwrap()).rhs
        });
        assert!(!measure_reaches_draw(&m, fixed, &[]));
        assert!(measure_reaches_draw(&m, random, &[]));
    }

    #[test]
    fn draw_reachability_respects_the_query_boundary_on_shared_paths() {
        let mut m = flatppl_syntax::parse(
            "z = draw(Normal(0.0, 1.0))\nmu = exp(z)\nmodel = Normal(mu = mu, sigma = 1.0)\nclosed = lawof(z)\np = 0.25",
        ).unwrap();
        let [z, model, closed, point] = ["z", "model", "closed", "p"].map(|name| {
            let name = m.intern(name);
            m.binding_by_name(name).unwrap()
        });
        let draw = m.binding(z).rhs;
        let model = m.binding(model).rhs;
        let closed = m.binding(closed).rhs;
        let point = m.binding(point).rhs;
        let mut shared = point;
        for _ in 0..40 {
            shared = graph::call(&mut m, BuiltinId::Add, &[shared, shared]);
        }
        m.pin_binding_to_query_point(z, point);
        assert!(!measure_reaches_draw(&m, shared, &[]));
        assert!(!measure_reaches_draw(&m, closed, &[]));
        assert!(measure_reaches_draw(&m, model, &[]));
        assert!(!measure_reaches_draw(&m, model, &[draw]));
        let name = m.binding(z).name;
        m.push_conditioned_inputs(&[name]);
        assert!(!measure_reaches_draw(&m, model, &[]));
        m.pop_conditioned_inputs(1);
        assert!(measure_reaches_draw(&m, model, &[]));
    }

    #[test]
    fn empty_multi_axis_ksuperpose_has_zero_mass_and_negative_infinite_density() {
        let mut m = flatppl_syntax::parse("w = external(cartpow(nonnegreals, [1,2]))\nmeans = external(cartpow(reals, [7,1]))\nm = ksuperpose(Normal, w, means, sigma = 1.)").unwrap();
        flatppl_infer::infer(&mut m);
        use flatppl_core::Idx;
        // Derived zero extents infer dynamically. Instantiate a static empty
        // backend frame on the legal source, as the StableHLO zero-input tests do.
        for i in 0..m.node_count() {
            let id = NodeId::from_usize(i);
            if let Some(Type::Array { mut shape, elem }) = m.type_of(id).cloned() {
                for dim in &mut shape {
                    if *dim == Dim::Static(7) {
                        *dim = Dim::Static(0);
                    }
                }
                m.set_type(id, Type::Array { shape, elem });
            }
        }
        let name = m.intern("m");
        let mixture = m.binding(m.binding_by_name(name).unwrap()).rhs;
        let point = m.alloc(Node::Lit(Scalar::Real(0.5)));
        let density = lower_measure_density(&mut m, mixture, point).unwrap();
        let mass = closed_form_totalmass(&mut m, mixture).unwrap();
        assert_eq!(m.node(mass), &Node::Lit(Scalar::Real(0.0)));
        assert_eq!(m.node(density), &Node::Lit(Scalar::Real(f64::NEG_INFINITY)));
    }

    /// Direct unit test of the leaf-constructor gate in `lower_normalize`
    /// (companion to `normalize_truncate_pushfwd_base_refuses` in
    /// `tests/refuse.rs`, which exercises the same gate black-box).
    ///
    /// Through the normal parse+infer path, inference classifies a composed base
    /// (`pushfwd(bij, Normal)`, `superpose(…)`, …) as `domain = %any` or
    /// `mass ≠ Normalized`, so it never reaches the `base_univariate_continuous`
    /// CDF-Z arm — the black-box `tests/refuse.rs` shape refuses via the
    /// discrete/multivariate arm instead. But the type gate is NOT a reliable
    /// guard against a composed head: if inference ever DID classify a `pushfwd`
    /// base as `Scalar(Real)` + `Normalized` it would pass the type gate and
    /// `kernel_and_input` would emit `builtin_touniform(pushfwd, …)`, an undefined
    /// transport (§07 "Measure kernel evaluation primitives"). We must reject on
    /// the HEAD, not rely on re-inference. This test builds exactly that adverse
    /// case by hand — a `pushfwd`-headed base FORCED to `Scalar(Real)` +
    /// `Normalized` — and asserts `lower_normalize` refuses with the DISTINCT
    /// leaf-constructor message (not the discrete/multivariate one).
    #[test]
    fn normalize_truncate_composed_head_refuses_leaf_constructor_message() {
        let mut m = Module::new();

        // A `pushfwd`-headed Call standing in for a composed base. Its two args
        // are inert leaves — the gate rejects it on the HEAD before touching them.
        let pushfwd_sym = flatppl_core::BuiltinId::Pushfwd;
        let a0 = m.alloc(Node::Lit(Scalar::Real(0.0)));
        let a1 = m.alloc(Node::Lit(Scalar::Real(0.0)));
        let base = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(pushfwd_sym),
            args: vec![a0, a1].into(),
            named: Vec::<NamedArg>::new().into(),
            inputs: None,
        }));
        // FORCE the adversarial classification the type gate would wave through.
        m.set_type(
            base,
            Type::Measure {
                domain: Box::new(Type::Scalar(ScalarType::Real)),
                mass: Mass::Normalized,
            },
        );

        // interval(1.0, 3.0)
        let lo = m.alloc(Node::Lit(Scalar::Real(1.0)));
        let hi = m.alloc(Node::Lit(Scalar::Real(3.0)));
        let interval = graph::call(&mut m, BuiltinId::Interval, &[lo, hi]);
        // truncate(base, interval) — typed non-normalized so it does not hit the
        // `inner_mass == Normalized` identity short-circuit.
        let truncate = graph::call(&mut m, BuiltinId::Truncate, &[base, interval]);
        m.set_type(
            truncate,
            Type::Measure {
                domain: Box::new(Type::Scalar(ScalarType::Real)),
                mass: Mass::Finite,
            },
        );
        let normalize = graph::call(&mut m, BuiltinId::Normalize, &[truncate]);
        let v = m.alloc(Node::Lit(Scalar::Real(2.0)));

        let err = lower_normalize(&mut m, normalize, v, &[])
            .expect_err("composed (pushfwd) base must refuse, not emit builtin_touniform(pushfwd)");
        assert!(
            err.reason.contains("leaf built-in distribution"),
            "refusal names the leaf-constructor requirement: {err:?}"
        );
        assert!(
            err.reason.contains("composed") || err.reason.contains("pushfwd"),
            "refusal points at the composed/pushfwd base: {err:?}"
        );
        // DISTINCT from the discrete/multivariate refuse.
        assert!(
            !err.reason.contains("discrete") && !err.reason.contains("multivariate"),
            "leaf-constructor refuse must be distinct from the discrete/multivariate one: {err:?}"
        );
    }

    /// Drift guard between the two hand-maintained measure-op vocabulary
    /// lists: [`MEASURE_COMBINATOR_OPS`] here and `driver::COMBINATOR_OPS`.
    /// They intentionally have DIFFERENT membership (see the cross-reference
    /// comments on both), so this is deliberately NOT an equality check —
    /// it only guards the specific hazard the two comments warn about: "a new
    /// measure-algebra op may need adding to both lists — check the other
    /// file too" is easy to forget in practice.
    ///
    /// The op names [`lower_measure_density`] dispatches to a DEDICATED
    /// combinator-lowering rule (i.e. every match arm other than the
    /// `record`-of-draws case and the primitive-constructor fallthrough) are
    /// exactly the measure-algebra combinator vocabulary this module
    /// classifies elsewhere (`base_is_measure_combinator`) — so every one of
    /// them belongs in [`MEASURE_COMBINATOR_OPS`]. If a future combinator is
    /// added to the dispatch match in `lower_measure_density` but the author
    /// forgets to also add it to `MEASURE_COMBINATOR_OPS`, this test catches
    /// it (a composed base with that head would otherwise slip past
    /// `base_is_measure_combinator` and `kernel_and_input` would emit an
    /// undefined `builtin_touniform(<that-head>, …)` transport).
    #[test]
    fn measure_combinator_ops_covers_lower_measure_density_dispatch() {
        // Mirrors the non-fallthrough, non-`record` arms of
        // `lower_measure_density`'s match — kept in sync BY HAND with that
        // function; that is the drift this test exists to catch.
        const DISPATCHED_COMBINATOR_OPS: &[BuiltinId] = &[
            BuiltinId::Weighted,
            BuiltinId::Logweighted,
            BuiltinId::Superpose,
            BuiltinId::Normalize,
            BuiltinId::Truncate,
            BuiltinId::Pushfwd,
            BuiltinId::Kchain,
            BuiltinId::Iid,
            BuiltinId::Joint,
            BuiltinId::Markovchain,
            BuiltinId::Kscan,
            BuiltinId::Jointchain,
            BuiltinId::Bayesupdate,
            BuiltinId::Disintegrate,
            BuiltinId::Restrict,
            BuiltinId::Likelihoodof,
            BuiltinId::JointLikelihood,
            BuiltinId::Locscale,
        ];
        for op in DISPATCHED_COMBINATOR_OPS {
            assert!(
                MEASURE_COMBINATOR_OPS.contains(op),
                "`{op}` is dispatched by lower_measure_density as a measure combinator \
                 but is missing from MEASURE_COMBINATOR_OPS — the two hand-maintained \
                 op-vocab lists have drifted; add `{op}` to MEASURE_COMBINATOR_OPS"
            );
        }
    }
}
