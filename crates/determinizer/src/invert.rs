//! Analytic `(f_inv, logvol)` synthesis for known-bijection forward functions
//! (spec §06 case 1: the engine MUST recognise the standard invertible maps —
//! exp/log, affine, pow — and their scalar COMPOSITIONS analytically). Used by
//! [`lower_pushfwd`] when a `pushfwd`'s forward argument is a bare builtin, a
//! one-op lambda, or a chain/affine lambda rather than an explicit
//! `bijection(f, f_inv, logvol)` node.
//!
//! `logvol` is the FORWARD log-volume element, spelled in the QUERY POINT: the
//! single-input callable `y -> log|f'(f_inv(y))|`, which `lower_pushfwd` applies at
//! the query point itself (`logdensityof(M, f_inv(v)) - logvol(v)`) rather than at
//! the preimage. An EXPLICIT `bijection(f, f_inv, logvol)` keeps the spec's own
//! convention — a function of the forward input, applied at `f_inv(v)`: §06 →
//! "Engine contract for `pushfwd` density evaluation" says "The forward log-volume
//! is evaluated at the preimage f⁻¹(y) and **subtracted**", and §06 →
//! "Transformation and projection"'s `bijection` entry that "The convention is that
//! `logvolume` describes the forward map". So the two differ, and `lower_pushfwd`
//! names which point each is applied at.
//!
//! ## Why the query point, and not the forward input
//!
//! `log|f'|` composed with `f_inv` is the same real number either way, but the
//! ROUND TRIP through `f` at the inverse point is lossy in float where it
//! saturates, and the emission is a SUBTRACTION: `sub(-inf, -inf)` is NaN and
//! `sub(finite, -inf)` is `+inf` where §06 gives a value. Measured through
//! Enzyme-JAX (f32): `pushfwd(asinh, N(0,1))` at `y = 50` had `1 + sinh(y)²`
//! overflow to `+inf`; `pushfwd(tanh, N(0,1))` at `y = 1 − 1.2e-7` had
//! `tanh(atanh(y))` return exactly `1.0`, so `log(1 − tanh²)` was `-inf`;
//! `pushfwd(log, Gamma)` at `y = 100` had `log(exp(y))` overflow. Each entry's
//! column is therefore the ALGEBRAICALLY IDENTICAL spelling in `y` — `-log(cosh y)`,
//! `log1p(-y²)`, `-y` — which cannot saturate where the round trip did.
//!
//! ## One registry, two spellings
//!
//! §06 case 1 nowhere distinguishes `pushfwd(g, M)` from `pushfwd(x -> g(x), M)`, so
//! the spelling must not change the outcome. [`REGISTRY`] is the single table of §06's
//! named unary bijections, reached through ONE lookup ([`unary_entry`]) from both
//! [`bare_bijection`] (a bare builtin value) and [`classify`] (an op inside a lambda
//! body). Each entry carries its inverse, its log-volume `log|g'∘g⁻¹|` in the op's
//! OUTPUT point, its §06 domain restriction and its ENDPOINT MAP. The two emissions
//! are BUILDERS parameterised by the point they are built at, because a chain needs
//! the term at a node it already holds, not a callable to apply. [`forward_image`]
//! reads the endpoint map from the same table, so no spelling of `pushfwd` gates
//! differently from another.
//!
//! ## Scalar-chain inversion
//!
//! The forward body is a linear chain of ops `f = gₙ∘…∘g₁` terminating at the
//! single input placeholder — each op either a [`REGISTRY`] unary or an AFFINE
//! node with ONE variate-independent operand `c` and ONE sub-expression `u`
//! (`mul`/`divide`/`add`/`sub`). We invert it by:
//!
//! * **`f_inv(y) = g₁_inv(…(gₙ_inv(y))…)`** — apply the per-op inverses
//!   outermost-first to a fresh placeholder (undo `gₙ` first, `g₁` last).
//! * **`logvol(y) = Σᵢ logvolᵢ(gₙ∘…∘gᵢ(f_inv(y)))`** — the chain rule
//!   `log|f'| = Σᵢ log|gᵢ'|`, with each op's term taken at its OWN OUTPUT. Both
//!   legs come out of ONE outermost-first walk: the accumulator holds `gᵢ`'s output
//!   expressed in `y` at the moment `gᵢ⁻¹` is about to be applied to it, so the term
//!   is the entry's column built at the accumulator (`exp`: `log acc`; `log`:
//!   `−acc`; `tanh`: `log1p(−acc²)`), and the accumulator then becomes `gᵢ`'s input
//!   for the next op. The affine ops contribute a constant (`mul`: `log|c|`;
//!   `divide`: `−log|c|`) or zero (`add`/`sub`, and a volume-preserving registry op
//!   such as `neg`), so zero terms are dropped and an all-zero sum collapses to the
//!   literal `0`.
//!
//! Affine per-op table (`acc` = the accumulating inverse argument, which IS the op's
//! output point; local logvol = `log|gᵢ'|` there; the unary ops are [`REGISTRY`]'s
//! two columns):
//! | op            | inverse of `acc`   | local logvol        |
//! |---------------|--------------------|---------------------|
//! | `mul(c, u)`   | `divide(acc, c)`   | `log(abs(c))`       |
//! | `divide(u, c)`| `mul(acc, c)`      | `neg(log(abs(c)))`  |
//! | `add(c, u)`   | `sub(acc, c)`      | `0`                 |
//! | `sub(u, c)`   | `add(acc, c)`      | `0`                 |
//! | `sub(c, u)`   | `sub(c, acc)`      | `0`  (g'(z) = −1)   |
//!
//! Closed-form checks: `x -> 2·x + 1` ⇒ `f_inv = (y−1)/2`, `f'(x) = 2`, `logvol =
//! log 2`. `x -> exp(2·x)` ⇒ `f_inv = log(y)/2`, `f'(x) = 2·e^{2x}`, `logvol =
//! log y + log 2` — `exp`'s term sits at `exp`'s own output, which is `y` itself,
//! where the forward-input spelling had `2x` and needed the round trip to reach it.
//!
//! A domain-restricted registry op (`log`, `log10`, `log1p`, `logit`, `probit`,
//! `sqrt`) is admitted in a chain ONLY as the innermost op, where the base measure's
//! support decides (§06 case 1). An interior one refuses, over-refusing well-defined
//! maps like `x -> log(2·x)` — see the chain domain check for what would recover them.
//!
//! ## Matrix-affine (vector variate) — the MvNormal construction
//!
//! Over a VECTOR variate, a forward body `mu + L * x` (plain `add`) or `mu .+ L *
//! x` (`broadcast(add, …)`) is a matrix-vector affine map (spec §06 case 1
//! mandates recognising `mu + lower_cholesky(cov) * _`; §08 `MvNormal(mu, cov) ≡
//! pushfwd(fn(mu + lower_cholesky(cov) * _), iid(Normal(0,1), n))`). We synthesise
//! * **`f_inv(y) = linsolve(L, y − mu)`** — solve `L x = y − mu` for `x =
//!   L⁻¹(y − mu)` (§07 `linsolve`), and
//! * **`logvol = logabsdet(L)`** — the forward log-volume `log|det L|`, CONSTANT
//!   in the variate (§07 `logabsdet`), emitted as an argument-ignoring lambda, so
//!   the query-point convention below costs it nothing.
//!
//! The map is refused (Err) when `mu` or `L` references the input (a
//! coupled/nonlinear map — Jacobian ≠ constant `L`) or `L` is confirmed
//! non-square; a vector-variate body that is not this shape is also refused
//! (not fallen through to the scalar chain, whose per-op log-volume would not be
//! summed over the vector axes). See [`derive_matrix_affine`] for the MvNormal
//! change-of-variables cross-check.
//!
//! ## Multivariate elementwise (vector variate) — diagonal Jacobian
//!
//! Over a VECTOR variate, a forward body `broadcast(g, x)` (a single scalar-
//! invertible `g` applied to every cell of `x`; spec §06 case 1, the user-requested
//! elementwise extension) has a DIAGONAL Jacobian `diag(g'(x₁), …, g'(xₙ))`, so its
//! log-det is the SUM of the per-cell scalar forward log-derivatives. We derive
//! `(g_inv, g_logvol)` by RECURSING [`derive_bijection`] on the scalar `g` over the
//! vector's ELEMENT domain (`g` then takes the bare-builtin / scalar-chain path —
//! a scalar domain is not a vector, so the recursion never re-enters this arm) and
//! wrap:
//! * **`f_inv(y) = broadcast(g_inv, y)`** — apply the scalar inverse cell-wise;
//! * **`logvol(y) = sum(broadcast(g_logvol, y))`** — `Σᵢ log|g'(g⁻¹(yᵢ))|`, the
//!   diagonal log-det in the query point (§07 `sum` reduces a real vector to a
//!   scalar).
//!
//! A COUPLED broadcast mixing two or more variate slots (`broadcast(add, x, x)`,
//! `broadcast(mul, x, x)`) is refused (Err) — its Jacobian is not diagonal in the
//! single-variate sense; a non-`broadcast(g, x)` vector body returns `Ok(None)`
//! (the caller refuses). See [`derive_elementwise`] for the LogNormal-vector
//! cross-check.
//!
//! Refuse-don't-mislower: an UNRECOGNISED forward function returns `Ok(None)`
//! (the caller refuses); a RECOGNISED-but-non-invertible shape returns `Err`
//! (refuse) — a non-affine `mul`/`add`/`sub` (both operands depend on the variate,
//! e.g. `x*x`, or neither does), a `mul`/`divide` whose coefficient is not proven
//! nonzero (`0.0 * u` collapses to the constant 0; `u / 0.0` is undefined), a
//! symbolic affine coefficient in a nonlinear composition, a `pow` inside a composition
//! unless its exponent is an odd positive integer literal (any other exponent restricts
//! its input domain, which is not verifiable here), or any other recognised builtin op.
//! A wrong `(f_inv, logvol)` is never synthesised.
//!
//! Single-op `pow(_, k)` (`x -> pow(x, k)`) takes its own domain-restricted
//! derivation ([`derive_pow`]) since the exponent comes from the call rather than
//! the op name; a `pow` reached inside a composition is refused. An odd positive
//! INTEGER literal exponent is the exception (§06: "`pow`, except odd integer
//! exponents, on `nonnegreals`"): `x^k` is then a bijection of the reals and is a
//! chain op ([`ChainOp::OddPow`]) alone or composed. `sqrt` is the same
//! derivation at a fixed `k = 1/2` ([`pow_inverse`]/[`pow_logvol`]), reached
//! through the registry like any other named op. A bare builtin value
//! (`pushfwd(exp, M)`) is byte-equality-pinned against the explicit
//! `bijection(exp, log, x -> x)`.

use crate::density::{fold_add, name_construct, refuse, resolve_ref, static_real};
use crate::refuse::RefuseError;
use flatppl_core::graph;
use flatppl_core::{BuiltinId, ConstRef};
use flatppl_core::{
    Call, CallHead, Dim, Inputs, Module, NamedArg, Node, NodeId, Ref, RefNs, Scalar, Symbol, Type,
    ValueSet,
};

/// A synthesised change-of-variables: the inverse map `f_inv` and the FORWARD
/// log-volume element `logvol`, each a single-input FlatPIR callable the caller
/// applies via `build_user_call`.
///
/// `logvol` is a function of the QUERY POINT (`y -> log|f'(f_inv(y))|`), so the
/// caller applies it at `v` and NOT at the preimage — see the module docs for why
/// the round trip through `f` at the preimage is the defect this avoids. An
/// explicit `bijection`'s third argument keeps the forward-input convention of §06
/// → "Engine contract for `pushfwd` density evaluation" instead, so
/// `crate::density::lower_pushfwd` applies the two at different points.
pub(crate) struct Bijection {
    pub f_inv: NodeId,
    pub logvol: NodeId,
}

/// What §03 fixes as the reference measure of a `pushfwd` base's support, which
/// decides the maps whose image has a density (§06).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Carrier {
    /// A full-dimensional support.
    Full,
    /// The number of constrained coordinates, summed across product factors.
    Chart { deficit: u64 },
    /// The reference or its coordinate count could not be established.
    Unreferenced,
    /// The sum needs a proof of compatibility on its overlap.
    MixedDimension,
    /// A point mass that is not a plain `Dirac(c)` at the top of the base (a map
    /// of a `Dirac`, a wrapped `Dirac`).
    PointMass,
    /// A scalar atom or a product with atomic factors beside continuous ones.
    PointMassMix,
}

/// The [`Carrier`] of the base measure `base`, whose refined support is `support`:
/// [`flatppl_infer::measure_chart`], which reads a map's base through any depth
/// (a bijection keeps the dimension of its support), joined with `support`.
pub(crate) fn carrier(m: &Module, base: NodeId, support: &ValueSet) -> Carrier {
    use flatppl_infer::MeasureChart;
    match (
        flatppl_infer::measure_chart(m, base),
        support.chart_deficit(),
    ) {
        (MeasureChart::Deficit(d), Some(own)) => match d.max(own) {
            0 => Carrier::Full,
            deficit => Carrier::Chart { deficit },
        },
        (MeasureChart::Deficit(_), None) | (MeasureChart::NoReference, _) => Carrier::Unreferenced,
        (MeasureChart::MixedDimension, _) => Carrier::MixedDimension,
        (MeasureChart::PointMass, _) => Carrier::PointMass,
        (MeasureChart::PointMassMix, _) => Carrier::PointMassMix,
    }
}

pub(crate) fn refuse_mixed_dimension(node: NodeId, m: &Module) -> RefuseError {
    refuse(
        node,
        m,
        "no common reference: the references disagree on the overlap",
    )
}

/// The refusal for a synthesised map of a superposition or product that holds a
/// point mass, over a continuous variate.
pub(crate) fn refuse_point_mass_mix(f: NodeId, m: &Module) -> RefuseError {
    refuse(
        f,
        m,
        "the base holds a point mass beside other components (in a superposition or a \
         product): the inverse does not locate the atom exactly, and the map is not yet \
         lowered component by component",
    )
}

pub(crate) fn refuse_lower_dimensional(f: NodeId, m: &Module) -> RefuseError {
    refuse(
        f,
        m,
        "unsupported map on a lower-dimensional support: cannot compute the volume on its free coordinates",
    )
}

/// One op `gᵢ` in a scalar chain, carrying what its inverse and local logvol
/// need: for a [`REGISTRY`] unary the shared entry, for the affine ops the independent
/// operand `c`. Neither leg needs a node off the FORWARD body — both are built at
/// the op's output point, which [`derive_chain`]'s inverse walk already holds.
enum ChainOp {
    /// A registry unary: inverse and local log-volume both come from the shared
    /// [`REGISTRY`] entry.
    Registry {
        op: BuiltinId,
        entry: &'static UnaryEntry,
    },
    /// `c·z`: inverse `divide(acc, c)`; local logvol `log(abs(c))`.
    MulBy(NodeId),
    /// `z/c`: inverse `mul(acc, c)`; local logvol `neg(log(abs(c)))`.
    DivBy(NodeId),
    /// `c/z` on a positive input. The inverse is `c/y`.
    Reciprocal(NodeId),
    /// `z+c`: inverse `sub(acc, c)`; local logvol `0`.
    AddConstant(NodeId),
    /// `z−c`: inverse `add(acc, c)`; local logvol `0`.
    SubConstant(NodeId),
    /// `c−z`: inverse `sub(c, acc)`; local logvol `0` (derivative −1, log|−1| = 0).
    RSubConstant(NodeId),
    /// `zᵏ` for an odd positive INTEGER literal `k` (the node): a bijection of the
    /// reals (§06), so it needs no domain. Inverse `sign(acc)·|acc|^(1/k)`; local
    /// logvol `log|k| + ((k−1)/k)·log|acc|`.
    OddPow(NodeId),
}

/// The recognised surface shape of a `pushfwd`'s forward argument.
enum Recognized {
    /// A bare builtin value used as a function (`pushfwd(exp, M)`).
    BareConst { op: Option<BuiltinId>, name: String },
    /// A one-input `functionof` lambda `x -> body` (chain / affine / single op).
    Lambda { body: NodeId, ph: Symbol },
    /// Anything else — not a recognised forward function.
    Unrecognized,
}

/// Derive `(f_inv, logvol)` for the forward function `f` of a `pushfwd` over a
/// base measure whose variate domain is `domain`.
///
/// * `Ok(Some(_))` — `f` is a recognised, invertible forward map (bare builtin,
///   single-op `pow`, or a scalar chain of unary/affine ops); the derived
///   change-of-variables is returned.
/// * `Ok(None)` — `f` is not a recognised forward function (the caller refuses).
/// * `Err(_)` — `f` is recognised but not invertible here, or `domain` is a rank the
///   §06 case-1 forms do not cover (a matrix) — refuse.
pub(crate) fn derive_bijection(
    m: &mut Module,
    f: NodeId,
    domain: &Type,
    support: &ValueSet,
    carrier: Carrier,
) -> Result<Option<Bijection>, RefuseError> {
    // Resolve the self-ref alias chain (`pushfwd(g, M)` where `g = exp`).
    let (f_resolved, _) = resolve_ref(m, f);
    match carrier {
        Carrier::Unreferenced => return Err(refuse_lower_dimensional(f, m)),
        Carrier::MixedDimension => {
            return Err(refuse(
                f,
                m,
                "unsupported map of different chart dimensions",
            ));
        }
        // A point mass derives as a full-dimensional base; the density takes no
        // volume element or refuses (`crate::density::lower_pushfwd`).
        Carrier::Full | Carrier::PointMass | Carrier::PointMassMix | Carrier::Chart { .. } => {}
    }
    if let Carrier::Chart { deficit } = carrier {
        return derive_uniform_affine(m, f, f_resolved, domain, support, deficit);
    }
    // A MATRIX variate has no recognised forward map here: §06 case 1's set is
    // scalar, elementwise-over-a-vector, and matrix-VECTOR affine (`mu + L * x`).
    // Unrefused it took the scalar derivation, which emits one scalar log-volume
    // against the whole matrix — the rank-2 analogue of the vector defect the
    // dispatch below closes, where the log-det is the SUM over all r·c cells.
    if domain_is_matrix(domain) {
        if matches!(
            carrier,
            Carrier::Full | Carrier::PointMass | Carrier::PointMassMix
        ) && let Recognized::Lambda { body, ph } = recognise(m, f_resolved)
            && let Some(bij) = derive_array_affine(m, body, ph, domain)?
        {
            return Ok(Some(bij));
        }
        return Err(refuse(
            f,
            m,
            "the pushforward base variate is a matrix and §06 case 1 recognises no matrix forward \
             map here except a scalar-scaled affine map (a * x + c)",
        ));
    }
    // The VECTOR variate dispatch comes BEFORE the bare/lambda split: a bare name
    // over a vector is either a scalar-domain name, which is no map of a vector
    // (written `fn(g.(_))`), or an array-domain one such as `neg`, whose Jacobian
    // is over the whole vector. Neither may take the SCALAR derivation, whose one
    // scalar log-volume does not sum over the cells.
    if domain_is_vector(domain) {
        return derive_vector_bijection(m, f, f_resolved, domain, support);
    }
    match recognise(m, f_resolved) {
        // Bare builtin value: Task-1 single-op form (byte-equality-pinned).
        Recognized::BareConst { op, .. } => bare_bijection(m, op, f, support),
        Recognized::Lambda { body, ph } => {
            // Single-op `pow(x, k)` keeps its Task-1 domain-restricted derivation,
            // except at an odd positive integer `k`, which the chain walk takes as
            // a bijection of the reals. A restricted `pow` anywhere else in a chain
            // is refused by the chain walk (its input domain is not verifiable here).
            if let Some(k_node) = single_pow(m, body, ph)
                && !odd_power(m, k_node).is_some_and(|k| k > 0)
            {
                return derive_pow(m, f, k_node, support);
            }
            derive_chain(m, body, ph, support)
        }
        Recognized::Unrecognized => Ok(None),
    }
}

/// Derive `(f_inv, logvol)` for a forward map over a VECTOR variate — the
/// vector forms §06 case 1 mandates, and nothing else:
///
/// * a matrix-vector affine map `mu + L * x` ([`derive_matrix_affine`], the
///   MvNormal construction, §08 `MvNormal`);
/// * an elementwise affine map `x .* a .+ b` ([`derive_broadcast_affine`]);
/// * an ELEMENTWISE unary map, whose diagonal Jacobian makes `logvol` the SUM of
///   the per-cell scalar forward log-derivatives: `broadcast(g, x)` recurses on `g`
///   over the vector's ELEMENT domain and support ([`derive_elementwise`]) and goes
///   through [`wrap_elementwise`];
/// * `neg`, the one array-domain name in the registry, as its per-cell entry.
///
/// A scalar-domain name (`pushfwd(exp, MvNormal)`) refuses: it is no map of a
/// vector, and inference reports it first.
///
/// Anything else refuses rather than falling through to the scalar chain, whose
/// per-op log-volume is not summed over the vector's axes and would silently
/// mislower (a scalar scale `k·x` over an n-vector has log-volume `n·log|k|`, not
/// `log|k|`).
fn derive_vector_bijection(
    m: &mut Module,
    f: NodeId,
    f_resolved: NodeId,
    domain: &Type,
    support: &ValueSet,
) -> Result<Option<Bijection>, RefuseError> {
    let elem_domain = vector_elem_domain(domain);
    let elem_sup = elem_support(support);
    match recognise(m, f_resolved) {
        Recognized::BareConst { op: Some(op), name }
            if flatppl_infer::scalar_domain_function_of(op) =>
        {
            Err(refuse_scalar_name_over_array(f, m, &name))
        }
        // An array-domain name (`neg`, §07) acts on the whole variate, and the only
        // one in the registry acts cell by cell too, so its per-cell entry is checked
        // against the ELEMENT support.
        Recognized::BareConst { op, .. } => match bare_bijection(m, op, f, &elem_sup)? {
            Some(per_cell) => Ok(Some(wrap_elementwise(m, &per_cell, None))),
            None => Ok(None),
        },
        Recognized::Lambda { body, ph, .. } => {
            if let Some(bij) = derive_matrix_affine(m, body, ph)? {
                return Ok(Some(bij));
            }
            if let Some(bij) = derive_broadcast_affine(m, body, ph, domain, None)? {
                return Ok(Some(bij));
            }
            if let Some(bij) = derive_elementwise(m, body, ph, &elem_domain, &elem_sup, None)? {
                return Ok(Some(bij));
            }
            if let Some(bij) = derive_array_affine(m, body, ph, domain)? {
                return Ok(Some(bij));
            }
            Err(refuse(
                f,
                m,
                "forward map over a vector variate is not a recognised matrix-affine (mu + L * x), \
                 scalar-scaled affine (a * x + c), elementwise affine (x .* a .+ b) or elementwise \
                 (broadcast(g, x)) map",
            ))
        }
        Recognized::Unrecognized => Ok(None),
    }
}

/// A scalar-domain name over an array variate. Inference reports it first; this
/// keeps the determinizer from reading the name per cell on its own.
pub(crate) fn refuse_scalar_name_over_array(f: NodeId, m: &Module, name: &str) -> RefuseError {
    refuse(
        f,
        m,
        &format!(
            "pushfwd's map `{name}` takes a scalar, and the base measure's variate is an array. \
             Write the elementwise map `fn({name}.(_))` (spec §04 \"Broadcasting\")"
        ),
    )
}

/// Uniform affine maps use the number of free cells. Coordinate-dependent
/// maps also need the positions of those cells.
fn derive_uniform_affine(
    m: &mut Module,
    f: NodeId,
    f_resolved: NodeId,
    domain: &Type,
    support: &ValueSet,
    deficit: u64,
) -> Result<Option<Bijection>, RefuseError> {
    let (body, ph) = match recognise(m, f_resolved) {
        Recognized::BareConst { op: Some(op), name }
            if flatppl_infer::scalar_domain_function_of(op) =>
        {
            return Err(refuse_scalar_name_over_array(f, m, &name));
        }
        // The uniform scale −1: a volume term of 0 at any deficit.
        Recognized::BareConst {
            op: Some(BuiltinId::Neg),
            ..
        } => {
            return Ok(Some(uniform_affine_bijection(
                m,
                &[flatppl_infer::AffineStep::Neg],
                domain,
                deficit,
            )));
        }
        Recognized::BareConst { .. } => return Err(refuse_lower_dimensional(f, m)),
        Recognized::Lambda { body, ph } => (body, ph),
        Recognized::Unrecognized => return Ok(None),
    };
    let scalar = |m: &Module, c: NodeId| {
        matches!(m.node(resolve_ref(m, c).0), Node::Lit(_))
            || matches!(m.type_of(c), Some(Type::Scalar(_)))
    };
    let Some(steps) = flatppl_infer::uniform_affine_steps(
        m,
        body,
        &|n| resolve_ref(m, n).0,
        &|n| is_placeholder_ref(m, n, ph),
        &|n| refs_placeholder(m, n, ph),
        &|n| scalar(m, n),
    ) else {
        // The inverse needs all entries, but only the first n-1 contribute
        // volume on a simplex or zero-sum chart.
        if deficit == 1
            && domain_is_vector(domain)
            && !domain_is_matrix(domain)
            && let Some(n) = static_vector_len(domain)
        {
            let free = Some(n - 1);
            if let Some(bij) = derive_broadcast_affine(m, body, ph, domain, free)? {
                return Ok(Some(bij));
            }
            if let Some(bij) = derive_elementwise(
                m,
                body,
                ph,
                &vector_elem_domain(domain),
                &elem_support(support),
                free,
            )? {
                return Ok(Some(bij));
            }
        }
        return Err(refuse_lower_dimensional(f, m));
    };
    refuse_zero_scale_step(m, &steps)?;
    Ok(Some(uniform_affine_bijection(m, &steps, domain, deficit)))
}

/// A fixed zero scale collapses a uniform affine map onto a hyperplane.
fn refuse_zero_scale_step(
    m: &Module,
    steps: &[flatppl_infer::AffineStep],
) -> Result<(), RefuseError> {
    use flatppl_infer::AffineStep;
    for step in steps {
        if let AffineStep::Mul(a) | AffineStep::Div(a) = step
            && has_static_zero(m, *a)
        {
            return Err(refuse(
                *a,
                m,
                "unsupported elementwise affine inverse: zero scale entry",
            ));
        }
    }
    Ok(())
}

/// The change of variables of the uniform affine map `steps` (outermost first) of
/// a law whose support lacks `deficit` dimensions: the inverse undoes the steps
/// cell by cell, and each of the cells − deficit free coordinates scales by the
/// product of the scales. Shared by the written map ([`derive_uniform_affine`])
/// and `locscale` with a scalar scale ([`derive_locscale`]).
fn uniform_affine_bijection(
    m: &mut Module,
    steps: &[flatppl_infer::AffineStep],
    domain: &Type,
    deficit: u64,
) -> Bijection {
    use flatppl_infer::AffineStep;
    let f_inv = lambda(m, |m, y| {
        steps.iter().fold(y, |acc, step| {
            let (op, args) = match *step {
                AffineStep::Neg => ("neg", vec![acc]),
                AffineStep::Add(c) => ("sub", vec![acc, c]),
                AffineStep::Sub(c) => ("add", vec![acc, c]),
                AffineStep::RSub(c) => ("sub", vec![c, acc]),
                AffineStep::Mul(c) => ("divide", vec![acc, c]),
                AffineStep::Div(c) => ("mul", vec![acc, c]),
            };
            let op = bare_const(m, op);
            let args: Vec<NodeId> = std::iter::once(op).chain(args).collect();
            graph::call(m, BuiltinId::Broadcast, &args)
        })
    });
    // Each of the cells − deficit free coordinates scales by the product of the scales.
    let log_scale = |m: &mut Module| -> Option<NodeId> {
        let terms: Vec<NodeId> = steps
            .iter()
            .filter_map(|step| match *step {
                AffineStep::Mul(c) => Some((c, false)),
                AffineStep::Div(c) => Some((c, true)),
                _ => None,
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|(c, inverse)| {
                let abs = graph::call(m, BuiltinId::Abs, &[c]);
                let log = graph::call(m, BuiltinId::Log, &[abs]);
                if inverse {
                    graph::call(m, BuiltinId::Neg, &[log])
                } else {
                    log
                }
            })
            .collect();
        (!terms.is_empty()).then(|| fold_add(m, &terms))
    };
    let logvol = match scalar_count(domain) {
        Some(n) => lambda(m, |m, _y| match log_scale(m) {
            Some(term) => {
                let free = real_lit(m, n.saturating_sub(deficit) as f64);
                graph::call(m, BuiltinId::Mul, &[free, term])
            }
            None => real_lit(m, 0.0),
        }),
        // A dynamic length: every cell's term, less the deficit's.
        None => lambda(m, |m, y| match log_scale(m) {
            Some(term) => {
                let per_cell = lambda(m, |_m, _c| term);
                let cells = graph::call(m, BuiltinId::Broadcast, &[per_cell, y]);
                let total = graph::call(m, BuiltinId::Sum, &[cells]);
                let lost = real_lit(m, deficit as f64);
                let lost = graph::call(m, BuiltinId::Mul, &[lost, term]);
                graph::call(m, BuiltinId::Sub, &[total, lost])
            }
            None => real_lit(m, 0.0),
        }),
    };
    Bijection { f_inv, logvol }
}

/// An elementwise location-scale map `x .* a .+ b` over a vector has the diagonal
/// Jacobian `diag(a)`, so `f_inv(y) = (y .- b) ./ a` and `logvol = Σᵢ log|aᵢ|`.
/// Either coefficient may be absent, a scalar, or a vector of the variate's length.
/// A scalar `a` contributes `log|a|` once per cell.
fn derive_broadcast_affine(
    m: &mut Module,
    body: NodeId,
    ph: Symbol,
    domain: &Type,
    free: Option<i64>,
) -> Result<Option<Bijection>, RefuseError> {
    let Some((scale, shift)) = broadcast_affine_operands(m, body, ph) else {
        return Ok(None);
    };
    let mut vector_scale = false;
    for (name, c) in [("scale", scale), ("shift", shift)] {
        let Some(c) = c else { continue };
        match coefficient_shape(m, c, domain) {
            Some(Ok(is_vector)) => vector_scale |= name == "scale" && is_vector,
            Some(Err(what)) => {
                return Err(refuse(
                    c,
                    m,
                    &format!(
                        "elementwise affine forward map over a vector variate needs a {name} \
                         that is a scalar or a vector of the variate's length, and this one is \
                         {what} — §04 broadcasting would expand or reject it, so the map is not \
                         provably elementwise affine. Refuse rather than mislower"
                    ),
                ));
            }
            None => return Ok(None),
        }
    }
    if let Some(a) = scale
        && has_static_zero(m, a)
    {
        return Err(refuse(
            a,
            m,
            "unsupported elementwise affine inverse: zero scale entry",
        ));
    }
    let f_inv = lambda(m, |m, y| {
        let mut x = y;
        for (op, c) in [("sub", shift), ("divide", scale)] {
            if let Some(c) = c {
                let op = bare_const(m, op);
                x = graph::call(m, BuiltinId::Broadcast, &[op, x, c]);
            }
        }
        x
    });
    let logvol = match scale {
        None => lambda(m, |m, _y| real_lit(m, 0.0)),
        Some(a) if vector_scale => lambda(m, |m, _y| {
            let abs = bare_const(m, "abs");
            let abs_a = graph::call(m, BuiltinId::Broadcast, &[abs, a]);
            let log = bare_const(m, "log");
            let log_abs_a = graph::call(m, BuiltinId::Broadcast, &[log, abs_a]);
            sum_free(m, log_abs_a, free)
        }),
        Some(a) => {
            let per_cell = lambda(m, |m, _y| {
                let abs_a = graph::call(m, BuiltinId::Abs, &[a]);
                graph::call(m, BuiltinId::Log, &[abs_a])
            });
            lambda(m, |m, y| {
                let cells = graph::call(m, BuiltinId::Broadcast, &[per_cell, y]);
                sum_free(m, cells, free)
            })
        }
    };
    Ok(Some(Bijection { f_inv, logvol }))
}

/// A scalar-scaled affine map over an array variate, such as `2.0 * x`,
/// `(x - m) / s` or `a * x + c`. §07 defines `mul` for a scalar and an array,
/// `divide` for an array and a scalar, and `add`/`sub` for arrays of one shape,
/// so every scale is a scalar and every shift has the variate's shape. The
/// Jacobian is `a·I`. `f_inv` is the scalar chain's inverse, which §07 applies
/// cell by cell, and `logvol` is the cell count times the chain's `log|a|`.
/// The chain walk refuses a scale it cannot prove nonzero, as on a scalar variate.
fn derive_array_affine(
    m: &mut Module,
    body: NodeId,
    ph: Symbol,
    domain: &Type,
) -> Result<Option<Bijection>, RefuseError> {
    let Type::Array { shape, elem } = domain else {
        return Ok(None);
    };
    let cells: Option<u64> = shape.iter().try_fold(1u64, |n, d| match d {
        Dim::Static(k) => Some(n * u64::from(*k)),
        Dim::Dynamic => None,
    });
    let (Some(cells), Type::Scalar(_)) = (cells, elem.as_ref()) else {
        return Ok(None);
    };
    let body = same_shape_broadcast_as_plain(m, body, ph, shape);
    let Some(ops) = flatten_chain(m, body, ph)? else {
        return Ok(None);
    };
    for op in &ops {
        let (c, is_scale) = match op {
            ChainOp::MulBy(c) | ChainOp::DivBy(c) => (*c, true),
            ChainOp::AddConstant(c) | ChainOp::SubConstant(c) | ChainOp::RSubConstant(c) => {
                (*c, false)
            }
            // §07 defines `neg` on arrays, and its log-volume is 0.
            ChainOp::Registry {
                op: BuiltinId::Neg, ..
            } => continue,
            ChainOp::Registry { .. } | ChainOp::OddPow(_) | ChainOp::Reciprocal(_) => {
                return Ok(None);
            }
        };
        match m.type_of(c) {
            Some(Type::Scalar(_)) if is_scale => {}
            Some(Type::Array { shape: s, .. }) if !is_scale && s == shape => {}
            Some(_) => {
                return Err(refuse(
                    c,
                    m,
                    if is_scale {
                        "an affine forward map over an array variate needs a scalar scale; an \
                         elementwise scale is spelled x .* a"
                    } else {
                        "an affine forward map over an array variate needs a shift of the \
                         variate's shape: §07 adds and subtracts only arrays of one shape"
                    },
                ));
            }
            None => return Ok(None),
        }
    }
    let f_inv = lambda(m, |m, y| {
        ops.iter().fold(y, |acc, op| apply_inverse(m, op, acc))
    });
    let logvol = lambda(m, |m, y| {
        let terms: Vec<_> = ops.iter().filter_map(|op| local_logvol(m, op, y)).collect();
        if terms.is_empty() {
            return real_lit(m, 0.0);
        }
        let per_cell = fold_add(m, &terms);
        let count = real_lit(m, cells as f64);
        graph::call(m, BuiltinId::Mul, &[count, per_cell])
    });
    Ok(Some(Bijection { f_inv, logvol }))
}

/// Rewrite `x .+ c` and `x .- c` (and `c .- x`) as plain `add`/`sub` where `c` has
/// the variate's exact shape: §04 broadcasting of two same-shape arrays is the §07
/// same-shape `add`/`sub`. Only the subtrees that read the input are walked. A shift of
/// any other shape stays a broadcast, and the chain walk refuses it.
fn same_shape_broadcast_as_plain(
    m: &mut Module,
    node: NodeId,
    ph: Symbol,
    shape: &[Dim],
) -> NodeId {
    if !refs_placeholder(m, node, ph) {
        return node;
    }
    let Node::Call(c) = m.node(node) else {
        return node;
    };
    if c.is_reification() {
        return node;
    }
    let children = m.node(node).children();
    let rewritten: Vec<NodeId> = children
        .iter()
        .map(|&child| same_shape_broadcast_as_plain(m, child, ph, shape))
        .collect();
    let node = if rewritten == children {
        node
    } else {
        crate::driver::rebuild_with_children(m, node, &rewritten)
    };
    let Some(call) = graph::expect_call(m, node, BuiltinId::Broadcast) else {
        return node;
    };
    let [head, a, b] = *call.args else {
        return node;
    };
    if !call.named.is_empty() {
        return node;
    }
    let op = [BuiltinId::Add, BuiltinId::Sub]
        .into_iter()
        .find(|&op| is_const_named(m, head, op));
    let shift = match (refs_placeholder(m, a, ph), refs_placeholder(m, b, ph)) {
        (true, false) => b,
        (false, true) => a,
        _ => return node,
    };
    match (op, m.type_of(shift)) {
        (Some(op), Some(Type::Array { shape: s, .. })) if s.as_ref() == shape => {
            graph::call(m, op, &[a, b])
        }
        _ => node,
    }
}

/// The `(scale, shift)` of a forward body `x .* a .+ b`, in either operand order,
/// with either term optional. `None` for any other body, including bare `x`.
fn broadcast_affine_operands(
    m: &Module,
    body: NodeId,
    ph: Symbol,
) -> Option<(Option<NodeId>, Option<NodeId>)> {
    fn operands(m: &Module, node: NodeId, op: BuiltinId) -> Option<(NodeId, NodeId)> {
        let call = graph::expect_call(m, node, BuiltinId::Broadcast)?;
        let [head, a, b] = *call.args else {
            return None;
        };
        if !call.named.is_empty() || !is_const_named(m, head, op) {
            return None;
        }
        Some((a, b))
    }
    // `Some(None)` is the bare input, `Some(Some(a))` is `x .* a`.
    let scaled_input = |node: NodeId| -> Option<Option<NodeId>> {
        if is_placeholder_ref(m, node, ph) {
            return Some(None);
        }
        let (a, b) = operands(m, node, BuiltinId::Mul)?;
        [(a, b), (b, a)]
            .into_iter()
            .find(|&(input, scale)| {
                is_placeholder_ref(m, input, ph) && !refs_placeholder(m, scale, ph)
            })
            .map(|(_, scale)| Some(scale))
    };
    let terms = match operands(m, body, BuiltinId::Add) {
        Some((a, b)) => vec![(a, Some(b)), (b, Some(a))],
        None => vec![(body, None)],
    };
    terms.into_iter().find_map(|(linear, shift)| {
        if shift.is_some_and(|s| refs_placeholder(m, s, ph)) {
            return None;
        }
        match scaled_input(linear)? {
            None if shift.is_none() => None,
            scale => Some((scale, shift)),
        }
    })
}

/// Whether coefficient `c` fits a vector `domain` cell by cell: `Some(Ok(false))` for a
/// scalar, `Some(Ok(true))` for a vector of the same static length, `Some(Err(_))` for a
/// shape that broadcasting would expand or reject, and `None` for an unresolved type.
/// A length-1 vector against a longer variate broadcasts legally (§04), but `Σᵢ log|aᵢ|`
/// would then count `log|a₁|` once instead of n times. A dynamic length cannot exclude
/// that, so it refuses too.
fn coefficient_shape(m: &Module, c: NodeId, domain: &Type) -> Option<Result<bool, String>> {
    let want = static_vector_len(domain);
    Some(match m.type_of(c)? {
        Type::Scalar(_) => Ok(false),
        Type::Array { shape, elem } if shape.len() == 1 && matches!(**elem, Type::Scalar(_)) => {
            match (shape[0], want) {
                (Dim::Static(got), Some(want)) if i64::from(got) == want => Ok(true),
                (Dim::Static(got), Some(want)) => {
                    Err(format!("a vector of length {got}, not {want}"))
                }
                _ => Err("a vector whose length is not statically that of the variate".to_string()),
            }
        }
        Type::Array { .. } => Err("a matrix or higher-rank array".to_string()),
        Type::TVector { .. } => Err("a transposed (row) vector".to_string()),
        _ => return None,
    })
}

/// Whether a fixed scale has a zero entry. A query input or a non-literal entry is
/// trusted, as [`derive_locscale`] trusts a symbolic scalar scale.
fn has_static_zero(m: &Module, a: NodeId) -> bool {
    let promoted = crate::canon::promoted_input_names(m);
    let mut node = a;
    for _ in 0..m.node_count() {
        let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(node)
        else {
            break;
        };
        let Some(b) = m
            .binding_by_name(*name)
            .filter(|_| !promoted.contains(name))
        else {
            return false;
        };
        node = m.binding(b).rhs;
    }
    if let Node::Packed(p) = m.node(node) {
        return p.numbers().is_some_and(|scales| scales.contains(&0.0));
    }
    match graph::expect_call(m, node, BuiltinId::Vector) {
        Some(c) => c.args.iter().any(|&e| static_real(m, e) == Some(0.0)),
        None => static_real(m, node) == Some(0.0),
    }
}

/// Lift a PER-CELL scalar change of variables to a vector variate whose forward
/// Jacobian is diagonal:
///
/// * **`f_inv(y) = broadcast(g_inv, y)`** — the scalar inverse applied cell-wise;
/// * **`logvol(y) = sum(broadcast(g_logvol, y))`** — `log|det J_f| =
///   Σᵢ log|g'(g⁻¹(yᵢ))|`, the diagonal log-det in the QUERY point (§07 `sum`
///   reduces a real vector to a scalar). `g_logvol` is the per-cell column, already
///   composed with `g⁻¹`, so the reduction reads the query vector directly rather
///   than the preimage — for `g = exp` that is `sum(broadcast(y -> log y, y))`, and
///   `broadcast(log, …)` appears once in the whole emission (as `f_inv`) instead of
///   twice.
///
/// The single emission site for both spellings of the elementwise map, so neither
/// can drift from the other. A logvol that failed to `sum` would be a vector where
/// a scalar log-det belongs.
fn wrap_elementwise(m: &mut Module, per_cell: &Bijection, free: Option<i64>) -> Bijection {
    let (g_inv, g_logvol) = (per_cell.f_inv, per_cell.logvol);
    let f_inv = lambda(m, |m, y| graph::call(m, BuiltinId::Broadcast, &[g_inv, y]));
    let logvol = lambda(m, |m, x| {
        let per_cell = graph::call(m, BuiltinId::Broadcast, &[g_logvol, x]);
        sum_free(m, per_cell, free)
    });
    Bijection { f_inv, logvol }
}

fn sum_free(m: &mut Module, cells: NodeId, free: Option<i64>) -> NodeId {
    let Some(n) = free else {
        return graph::call(m, BuiltinId::Sum, &[cells]);
    };
    if n == 0 {
        return real_lit(m, 0.0);
    }
    let end = m.alloc(Node::Lit(Scalar::Int(n)));
    let zeros = graph::call(m, BuiltinId::Zeros, &[end]);
    let indices = graph::call(m, BuiltinId::Indicesof, &[zeros]);
    let values = graph::call(m, BuiltinId::Get, &[cells, indices]);
    graph::call(m, BuiltinId::Sum, &[values])
}

/// The −∞ image gate for a `pushfwd`'s forward map `f`: the membership CONDITION on
/// the query point `y`, plus a WITNESS the gated arm is safe to be built over. `None`
/// where this pass cannot determine an image (no gate then).
pub(crate) struct ImageGate {
    /// The boolean condition "`y` is in `f`'s image".
    pub(crate) cond: NodeId,
    /// A point IN the image — the value the gate substitutes for an excluded `y`
    /// (`crate::density::gate_point`), so no dangerous op in the gated arm ever sees
    /// one. Usually interior, but ON the boundary where a CLOSED endpoint comes from a
    /// discrete support's hull (`booleans`' witness is 1, and `exp(1) = e` is the hull
    /// image's own endpoint) — which is enough, since the arm only needs every op in it
    /// to stay finite there. `None` where no point is derivable: the base's support
    /// names none, or it lies outside the forward's own §06 domain.
    pub(crate) witness: Option<NodeId>,
}

/// Read from `f` and the BASE'S SUPPORT alone, through the same [`REGISTRY`] entry
/// the change of variables comes from, so the explicit `bijection(f, f_inv, logvol)`
/// spelling gates identically to the synthesised one: the annotation records an
/// inverse and a log-volume but never an image, while §06 makes its result "a
/// function that is semantically `f`".
///
/// The image is COMPUTED, never tabulated: §06 `(f_*M)(Y) = M(f⁻¹(Y))` makes it
/// `f`'s image of the support, and every §06 case-1 forward is monotone on its
/// domain, so mapping the support's two endpoints gives it ([`Extent`]). A
/// COMPOSITION propagates the support innermost-first, one op at a time, so
/// `x -> 2·exp(x) + 1` over a real base gates on its own (1, ∞) rather than on
/// `exp`'s (0, ∞) or on nothing.
pub(crate) fn forward_image(
    m: &mut Module,
    f: NodeId,
    domain: &Type,
    y: NodeId,
    support: &ValueSet,
) -> Option<ImageGate> {
    let (f_resolved, _) = resolve_ref(m, f);
    // A scalar interval cannot guard a matrix argument to `in`.
    if domain_is_matrix(domain) {
        return None;
    }
    if domain_is_vector(domain) {
        // An elementwise map applies one scalar `g` per cell, so its image is `g`'s in
        // every cell. A dynamic length has no static `n` for the `cartpow` spelling,
        // and a matrix-affine map is onto.
        let g = elementwise_operator(m, f_resolved)?;
        let elem_sup = elem_support(support);
        let (image, per_cell) = scalar_image(m, g, &elem_sup)?;
        let n = static_vector_len(domain)?;
        let cond = image.vector_condition(m, y, n)?;
        // Every cell of the witness is the per-cell one: the image of a vector
        // elementwise map is the per-cell image in every cell.
        let witness = per_cell.map(|w| {
            let n_node = m.alloc(Node::Lit(Scalar::Int(n)));
            graph::call(m, BuiltinId::Fill, &[w, n_node])
        });
        return Some(ImageGate { cond, witness });
    }
    let (image, witness) = scalar_image(m, f_resolved, support)?;
    let cond = image.condition(m, y)?;
    Some(ImageGate { cond, witness })
}

/// A SCALAR forward map's image and its witness, both walks reading ONE reading of
/// the map's ops ([`image_ops`]) so a spelling cannot change either.
fn scalar_image(m: &mut Module, f: NodeId, support: &ValueSet) -> Option<(Extent, Option<NodeId>)> {
    let ops = image_ops(m, f)?;
    let image = image_extent(&ops, support)?;
    let witness = image_witness(m, &ops, support);
    Some((image, witness))
}

/// The ops of a recognised scalar forward map, OUTERMOST-first: one for a bare
/// builtin (`pushfwd(exp, M)`) or a one-op lambda, `pow`'s own for `pow(_, k)`, and
/// the whole chain for a longer composition. `None` for a map this pass does not
/// recognise (no gate then).
fn image_ops(m: &mut Module, f: NodeId) -> Option<Vec<ImageOp>> {
    match recognise(m, f) {
        Recognized::BareConst { op, .. } => {
            let (op, entry) = unary_entry(op?)?;
            Some(vec![ImageOp::unary(op, entry)])
        }
        Recognized::Lambda { body, ph, .. } => {
            if let Some(k_node) = single_pow(m, body, ph)
                && !odd_power(m, k_node).is_some_and(|k| k > 0)
            {
                let k_node = folded_exponent(m, k_node);
                return pow_op(m, k_node).map(|op| vec![op]);
            }
            let ops = flatten_chain(m, body, ph).ok().flatten()?;
            ops.iter().map(|op| ImageOp::of_chain_op(m, op)).collect()
        }
        Recognized::Unrecognized => None,
    }
}

/// The fixed locations a scalar map contributes to an enclosing sum.
pub(crate) fn map_locations(m: &mut Module, f: NodeId, locations: &mut [f64]) -> Option<()> {
    let f = resolve_ref(m, f).0;
    let ops = image_ops(m, f)?;
    for x in locations {
        *x = map_point(&ops, *x).ok()?;
    }
    Some(())
}

fn map_point(ops: &[ImageOp], mut x: f64) -> Result<f64, &'static str> {
    for op in ops.iter().rev() {
        if op.domain.is_some_and(|d| !d.contains(x)) {
            return Err("pushfwd: a point mass lies outside the supported domain of the map");
        }
        x = op.map.at(x);
        if !x.is_finite() {
            return Err("unsupported pushfwd: the image of a point mass is not finite");
        }
    }
    Ok(x)
}

// A boundary may be null for the continuous part and charged by the same law.
pub(crate) fn check_atom(m: &mut Module, f: NodeId, atom: NodeId) -> Result<(), RefuseError> {
    if let Some(x) = crate::density::static_real(m, atom)
        && let Some(ops) = image_ops(m, resolve_ref(m, f).0)
    {
        map_point(&ops, x).map_err(|why| crate::density::refuse(f, m, why))?;
    }
    Ok(())
}

/// The image of a base whose support is `support` under `ops`: the support's extent
/// pushed through them INNERMOST-first ([`push_extent`]). `None` where the walk has no
/// op to take a range from and the support proves no extent, and where an op leaves
/// nothing to map ([`Extent::nonempty`]).
fn image_extent(ops: &[ImageOp], support: &ValueSet) -> Option<Extent> {
    let mut ext = Extent::of_support(support);
    for op in ops.iter().rev() {
        ext = Some(push_extent(ext, op)?);
    }
    ext
}

// A discrete endpoint can carry mass. A closed zero endpoint does
// not establish positivity, even though its continuous hull would.
pub(crate) fn positive_image(m: &mut Module, call: &Call, support: &ValueSet) -> Option<bool> {
    let extent = match (call.head.builtin()?, call.args.as_ref()) {
        (BuiltinId::Pushfwd, &[f, _]) => {
            let f = resolve_ref(m, f).0;
            image_extent(&image_ops(m, f)?, support)?
        }
        (BuiltinId::Locscale, &[_, shift, scale]) => Extent::of_support(support)?
            .map(EndpointMap::Scale(static_real(m, scale)?))
            .map(EndpointMap::Shift(static_real(m, shift)?)),
        _ => return None,
    };
    Some(match extent.lo {
        Bound::Closed(x) => x > 0.,
        Bound::Open(x) => x >= 0.,
        Bound::Unbounded => false,
    })
}

/// Push `ext` through ONE op: intersect the op's §06 domain, map the endpoints, and
/// cap the result at the op's own RANGE — the image over its whole domain, which is
/// also what an unproven support falls back to (exactly the static per-op image this
/// walk replaced) and what supplies a bound the map cannot evaluate
/// ([`EndpointMap::at`]).
///
/// Capping at the range is what makes the walk MONOTONE in the safe direction: every
/// result is a subset of the op's own range, hence of the static image it replaced, so
/// an image can only tighten and never widen.
fn push_extent(ext: Option<Extent>, op: &ImageOp) -> Option<Extent> {
    let domain = op.domain.map_or(Extent::REALS, Domain::extent);
    let range = domain.map(op.map);
    let Some(e) = ext else { return Some(range) };
    let inside = e.intersect(domain).nonempty()?;
    range.intersect(inside.map(op.map)).nonempty()
}

/// A point in the base measure's `support` carried THROUGH the forward: in the image
/// by construction, and with that support point as its preimage, so the gated arm
/// reads the base density and the volume term where both are finite
/// (`crate::density::gate_point`).
///
/// `None` where the support names no point ([`support_witness`]), where the point or
/// an intermediate leaves an op's §06 domain — which the annotated `bijection`
/// spelling reaches with no domain check having run — or where an op carries it to
/// ±inf. The gate then goes unsanitised, exactly as it did before.
fn image_witness(m: &mut Module, ops: &[ImageOp], support: &ValueSet) -> Option<NodeId> {
    let mut x = support_witness(support)?;
    let mut node = m.alloc(Node::Lit(Scalar::Real(x)));
    for op in ops.iter().rev() {
        if op.domain.is_some_and(|d| !d.contains(x)) {
            return None;
        }
        x = op.map.at(x);
        if !x.is_finite() {
            return None;
        }
        node = op.build.at(m, node);
    }
    Some(node)
}

/// One op of a forward map as the IMAGE walks read it. Built from a bare [`REGISTRY`]
/// entry, from `pow`'s literal exponent and from a [`ChainOp`] alike, so the image
/// and the witness are computed by one walk each over every spelling.
struct ImageOp {
    /// The op's §06 case-1 domain restriction, intersected in before it maps.
    domain: Option<Domain>,
    map: EndpointMap,
    build: Build,
}

/// How the witness leg APPLIES an [`ImageOp`] to a node.
enum Build {
    /// `op(x)` — a [`REGISTRY`] unary.
    Unary(BuiltinId),
    /// `op(x, c)` with the literal operand `c` (`pow(x, k)`, `mul(x, c)`), or
    /// `op(c, x)` where `literal_first` (`sub(c, x)`).
    WithLit {
        op: BuiltinId,
        c: NodeId,
        literal_first: bool,
    },
}

impl Build {
    fn at(&self, m: &mut Module, x: NodeId) -> NodeId {
        match self {
            Build::Unary(op) => graph::call(m, *op, &[x]),
            Build::WithLit {
                op,
                c,
                literal_first: false,
            } => graph::call(m, *op, &[x, *c]),
            Build::WithLit {
                op,
                c,
                literal_first: true,
            } => graph::call(m, *op, &[*c, x]),
        }
    }
}

impl ImageOp {
    /// A [`REGISTRY`] unary, applied by name.
    fn unary(op: BuiltinId, entry: &UnaryEntry) -> ImageOp {
        ImageOp {
            domain: entry.domain,
            map: entry.map,
            build: Build::Unary(op),
        }
    }

    /// The image reading of one chain op. `None` where an affine op's coefficient is
    /// not a numeric literal. Such coefficients are admitted for purely affine maps;
    /// the base density then supplies their support check through the inverse.
    fn of_chain_op(m: &Module, op: &ChainOp) -> Option<ImageOp> {
        let affine = |c: NodeId, map: EndpointMap, op: BuiltinId, literal_first: bool| {
            Some(ImageOp {
                domain: None,
                map,
                build: Build::WithLit {
                    op,
                    c,
                    literal_first,
                },
            })
        };
        match op {
            ChainOp::Registry { op, entry, .. } => Some(ImageOp::unary(*op, entry)),
            ChainOp::MulBy(c) => affine(
                *c,
                EndpointMap::Scale(literal_real(m, *c)?),
                BuiltinId::Mul,
                false,
            ),
            ChainOp::DivBy(c) => affine(
                *c,
                EndpointMap::Divide(literal_real(m, *c)?),
                BuiltinId::Divide,
                false,
            ),
            ChainOp::Reciprocal(c) => Some(ImageOp {
                domain: Some(Domain::PosReals),
                map: EndpointMap::Reciprocal(crate::density::static_real(m, *c)?),
                build: Build::WithLit {
                    op: BuiltinId::Divide,
                    c: *c,
                    literal_first: true,
                },
            }),
            ChainOp::AddConstant(c) => affine(
                *c,
                EndpointMap::Shift(literal_real(m, *c)?),
                BuiltinId::Add,
                false,
            ),
            ChainOp::SubConstant(c) => affine(
                *c,
                EndpointMap::Shift(-literal_real(m, *c)?),
                BuiltinId::Sub,
                false,
            ),
            ChainOp::RSubConstant(c) => affine(
                *c,
                EndpointMap::Reflect(literal_real(m, *c)?),
                BuiltinId::Sub,
                true,
            ),
            ChainOp::OddPow(k) => Some(ImageOp {
                domain: None,
                map: EndpointMap::Pow(odd_power(m, *k)? as f64),
                build: Build::WithLit {
                    op: BuiltinId::Pow,
                    c: *k,
                    literal_first: false,
                },
            }),
        }
    }
}

/// `pow(_, k)` as one [`ImageOp`]: §06's literal-exponent case, whose domain splits
/// on the sign of `k` — `xᵏ` is undefined at 0 for `k < 0` ([`derive_pow`], which
/// refuses `k = 0`).
fn pow_op(m: &Module, k_node: NodeId) -> Option<ImageOp> {
    let k = exponent_value(m, k_node)?;
    if k == 0.0 || !k.is_finite() {
        return None;
    }
    let domain = if k < 0.0 {
        Domain::PosReals
    } else {
        Domain::NonNegReals
    };
    Some(ImageOp {
        domain: Some(domain),
        map: EndpointMap::Pow(k),
        build: Build::WithLit {
            op: BuiltinId::Pow,
            c: k_node,
            literal_first: false,
        },
    })
}

/// How a forward carries an ENDPOINT. Every §06 case-1 forward is monotone on its own
/// domain, so an interval's image is its two endpoint images ([`Extent::map`]) — the
/// whole mechanism the image comes from, in place of a per-op static image that could
/// not see the base's support.
#[derive(Clone, Copy)]
enum EndpointMap {
    /// A [`REGISTRY`] unary's own numeric forward, INCREASING on its domain (`neg`,
    /// the one reflection in the table, is `Scale(-1)`).
    Unary(fn(f64) -> f64),
    /// `atan`, kept its own variant rather than a [`Unary`](Self::Unary) so the
    /// SPELLING of its range endpoints travels with the op ([`Spelling::HalfPi`]):
    /// ±π/2 emit as §07 `pi / 2`, which a decimal literal would hide. No other op
    /// can pick that spelling up.
    Atan,
    /// `c·x` — `mul` by a literal, and `neg` at `c = −1`.
    Scale(f64),
    /// `x/c` — `divide` by a literal, kept a division so the endpoint is the value
    /// the emitted map produces (`x·(1/c)` is not `x/c`).
    Divide(f64),
    Reciprocal(f64),
    /// `x + c` — `add` a literal, and `sub` one at `−c`.
    Shift(f64),
    /// `c − x` — `sub` FROM a literal.
    Reflect(f64),
    /// `xᵏ` — §06's literal-exponent `pow`, `k ≠ 0`.
    Pow(f64),
}

impl EndpointMap {
    /// The op at an extended-real endpoint. `f64::NAN` where this pass has no
    /// implementation (`probit`/`invprobit` away from their limits, which need an
    /// inverse error function), which drops that bound to the op's range rather than
    /// guessing it.
    fn at(self, x: f64) -> f64 {
        match self {
            EndpointMap::Unary(f) => f(x),
            EndpointMap::Atan => x.atan(),
            EndpointMap::Scale(c) => x * c,
            EndpointMap::Divide(c) => x / c,
            EndpointMap::Reciprocal(c) => c / x,
            EndpointMap::Shift(c) => x + c,
            EndpointMap::Reflect(c) => c - x,
            EndpointMap::Pow(k) => x.powf(k),
        }
    }

    /// Does the op REVERSE the two endpoints?
    fn decreasing(self) -> bool {
        match self {
            EndpointMap::Unary(_) | EndpointMap::Atan | EndpointMap::Shift(_) => false,
            EndpointMap::Scale(c) | EndpointMap::Divide(c) => c < 0.0,
            EndpointMap::Reflect(_) => true,
            EndpointMap::Reciprocal(c) => c > 0.,
            EndpointMap::Pow(k) => k < 0.0,
        }
    }

    /// How the endpoints this op produces are SPELLED — a property of the op, so no
    /// other op's endpoint can take a symbolic spelling by numeric coincidence.
    fn spelling(self) -> Spelling {
        match self {
            EndpointMap::Atan => Spelling::HalfPi,
            _ => Spelling::Literal,
        }
    }
}

/// How an [`Extent`]'s endpoints are SPELLED, decided by the op that produced them
/// ([`EndpointMap::spelling`]).
#[derive(Clone, Copy, PartialEq)]
enum Spelling {
    /// A decimal literal, which `f64`'s shortest-round-trip `Display` recovers
    /// exactly.
    Literal,
    /// The op's range endpoints are ±π/2 and emit as §07 `pi / 2`.
    HalfPi,
}

/// A point strictly inside `support` — what a −∞ gate substitutes for an excluded
/// query point so the gated arm is never differentiated at one
/// (`crate::density::gate_point`). `1` for every support that contains it, which is
/// also the point every gated [`REGISTRY`] entry's domain admits; `0.5` inside the
/// unit interval; the interior of a literal `interval`.
///
/// `None` where the support names no point — `%unknown`/`%deferred`/`anything`, and a
/// simplex or product support whose interior is not a repeated scalar. The gate then
/// goes unsanitised, exactly as it did before.
pub(crate) fn support_witness(support: &ValueSet) -> Option<f64> {
    use ValueSet::*;
    match support {
        Reals | PosReals | NonNegReals | Integers | PosIntegers | NonNegIntegers | Booleans => {
            Some(1.0)
        }
        UnitInterval => Some(0.5),
        Interval(lo, hi) => interval_witness(*lo, *hi),
        // A homogeneous power's cells each take the element support's point.
        CartPow(inner, _) => support_witness(inner),
        _ => None,
    }
}

/// A point strictly inside the OPEN interval `(lo, hi)` — `1` where that lies inside,
/// else the midpoint of a bounded interval or one step in from a half-bounded one.
/// `None` for an empty or degenerate interval, and for one with no finite endpoint at
/// all (`reals` is spelled by its own [`ValueSet`] variant).
fn interval_witness(lo: f64, hi: f64) -> Option<f64> {
    // `partial_cmp` rather than `<`, so a NaN endpoint reports no witness.
    if lo.partial_cmp(&hi) != Some(std::cmp::Ordering::Less) {
        return None;
    }
    if lo < 1.0 && 1.0 < hi {
        return Some(1.0);
    }
    match (lo.is_finite(), hi.is_finite()) {
        (true, true) => Some(0.5 * (lo + hi)),
        (true, false) => Some(lo + 1.0),
        (false, true) => Some(hi - 1.0),
        (false, false) => None,
    }
}

/// The scalar per-cell operator of an elementwise forward map over a vector
/// variate: the map ITSELF for a bare name (only `neg`, an array-domain name in the
/// registry, reaches here: a scalar-domain name over a vector refuses), or
/// the [`elementwise_cell`] map for the lambda spelling (`x -> broadcast(exp, x)`,
/// `x -> x .^ 3`).
/// `None` for any other vector body — a matrix-affine map, or a coupled broadcast
/// (both refused or onto, neither gated).
fn elementwise_operator(m: &mut Module, f: NodeId) -> Option<NodeId> {
    match recognise(m, f) {
        Recognized::BareConst { .. } => Some(f),
        Recognized::Lambda { body, ph, .. } => elementwise_cell(m, body, ph),
        Recognized::Unrecognized => None,
    }
}

pub(crate) fn fixed_affine(m: &Module, f: NodeId) -> Option<(f64, f64)> {
    let Recognized::Lambda { body, ph } = recognise(m, resolve_ref(m, f).0) else {
        return None;
    };
    let steps = flatppl_infer::uniform_affine_steps(
        m,
        body,
        &|n| resolve_ref(m, n).0,
        &|n| is_placeholder_ref(m, n, ph),
        &|n| refs_placeholder(m, n, ph),
        &|n| crate::density::static_real(m, n).is_some(),
    )?;
    affine_coefficients(m, &steps)
}

pub(crate) fn affine_coefficients(
    m: &Module,
    steps: &[flatppl_infer::AffineStep],
) -> Option<(f64, f64)> {
    use crate::density::static_real;
    use flatppl_infer::AffineStep::*;
    let (mut a, mut b) = (1.0_f64, 0.0_f64);
    // Only collapse steps whose coefficients stay exact. A rounded
    // intercept can turn a positive overlap into a single point.
    for step in steps.iter().rev() {
        match *step {
            Add(c) | Sub(c) | RSub(c) => {
                let x = static_real(m, c)?;
                if matches!(step, RSub(_)) {
                    a = -a;
                    b = -b;
                }
                let y = if matches!(step, Sub(_)) { -x } else { x };
                let z = b + y;
                if z - b != y || z - y != b {
                    return None;
                }
                b = z;
            }
            Mul(c) | Div(c) => {
                let x = static_real(m, c)?;
                for v in [&mut a, &mut b] {
                    if matches!(step, Div(_)) {
                        let q = *v / x;
                        if q.mul_add(x, -*v) != 0. {
                            return None;
                        }
                        *v = q;
                    } else {
                        let p = *v * x;
                        if v.mul_add(x, -p) != 0. {
                            return None;
                        }
                        *v = p;
                    }
                }
            }
            Neg => {
                a = -a;
                b = -b;
            }
        }
    }
    (a.is_finite() && a != 0. && b.is_finite()).then_some((a, b))
}

/// Scalar action of a separable map, shared by product scores and support tests.
pub(crate) fn component_map(m: &mut Module, f: NodeId) -> Option<NodeId> {
    let f = resolve_ref(m, f).0;
    if let Recognized::Lambda { body, ph } = recognise(m, f)
        && let Some(steps) = flatppl_infer::uniform_affine_steps(
            m,
            body,
            &|n| resolve_ref(m, n).0,
            &|n| is_placeholder_ref(m, n, ph),
            &|n| refs_placeholder(m, n, ph),
            &|n| {
                matches!(m.node(resolve_ref(m, n).0), Node::Lit(_))
                    || matches!(m.type_of(n), Some(Type::Scalar(_)))
            },
        )
    {
        use flatppl_infer::AffineStep::*;
        return Some(lambda(m, |m, mut x| {
            for step in steps.iter().rev() {
                x = match *step {
                    Neg => graph::call(m, BuiltinId::Neg, &[x]),
                    Add(b) => graph::call(m, BuiltinId::Add, &[x, b]),
                    Sub(b) => graph::call(m, BuiltinId::Sub, &[x, b]),
                    RSub(b) => graph::call(m, BuiltinId::Sub, &[b, x]),
                    Mul(b) => graph::call(m, BuiltinId::Mul, &[x, b]),
                    Div(b) => graph::call(m, BuiltinId::Divide, &[x, b]),
                };
            }
            x
        }));
    }
    elementwise_operator(m, f)
}

/// The STATIC length of a vector `domain`, or `None` for a dynamic one.
fn scalar_count(domain: &Type) -> Option<u64> {
    match domain {
        Type::Scalar(_) => Some(1),
        Type::Array { shape, elem } => {
            shape
                .iter()
                .try_fold(scalar_count(elem)?, |size, d| match d {
                    Dim::Static(n) => size.checked_mul(u64::from(*n)),
                    Dim::Dynamic => None,
                })
        }
        _ => None,
    }
}

fn static_vector_len(domain: &Type) -> Option<i64> {
    match domain {
        Type::Array { shape, .. } if shape.len() == 1 => match shape[0] {
            Dim::Static(n) => Some(i64::from(n)),
            Dim::Dynamic => None,
        },
        _ => None,
    }
}

/// One entry of the §06 case-1 known-bijection registry for a unary builtin
/// forward op `g`, expressed as BUILDERS parameterised by the point `g`'s
/// derivative is taken at. Both `pushfwd` spellings consume the same entry:
///
/// * the BARE spelling (`pushfwd(g, M)`, [`bare_bijection`]) builds at a fresh
///   lambda placeholder, yielding the single-input callables `lower_pushfwd`
///   applies;
/// * the LAMBDA spelling (`pushfwd(x -> g(x), M)` and any deeper composition,
///   [`derive_chain`]) builds at `g`'s own OUTPUT node in the inverse walk — the
///   point the chain rule evaluates `log|gᵢ'∘gᵢ⁻¹|` at.
///
/// Keeping the two columns as builders rather than as finished callables is what
/// lets one table serve both: a chain needs the term AT a node it already holds,
/// not a function it must apply.
struct UnaryEntry {
    /// `g⁻¹` — the inverse leg of the change of variables.
    inverse: Inverse,
    /// `log|g'(g⁻¹(u))|` at the op's OUTPUT point `u` — the log-volume already
    /// composed with the inverse, so no consumer re-applies `g` to reach it.
    logvol_out: LogVol,
    /// The §06 case-1 domain restriction on `g`'s input, if any.
    domain: Option<Domain>,
    /// `g` at an ENDPOINT — the one fact the image gate is computed from. `g` is
    /// monotone on `domain`, so the image of the base's support is its endpoints
    /// mapped ([`Extent::map`]); the image over the whole `domain` is `g`'s range,
    /// which is what a base with an unproven support gates on.
    map: EndpointMap,
}

/// The inverse column of a [`UnaryEntry`], carried so that BOTH spellings a
/// consumer can need are derived from one fact.
enum Inverse {
    /// The inverse is exactly one builtin: `g⁻¹(y) = <name>(y)`. Kept as the NAME
    /// rather than only as a builder because a consumer may need it as an OPERATOR
    /// VALUE — [`derive_elementwise`] passes the per-cell inverse to `broadcast`,
    /// where the bare operator (`broadcast(log, y)`) is the canonical spelling and
    /// a lambda would nest a second `_x_` placeholder inside the outer one.
    Builtin(BuiltinId),
    /// The inverse needs a compound expression (`log10⁻¹(y) = pow(10, y)`).
    Build(fn(&mut Module, NodeId) -> NodeId),
}

impl Inverse {
    /// The inverse APPLIED at `point` — what a chain accumulates.
    fn at(&self, m: &mut Module, point: NodeId) -> NodeId {
        match self {
            Inverse::Builtin(name) => graph::call(m, *name, &[point]),
            Inverse::Build(build) => build(m, point),
        }
    }

    /// The inverse as a single-input CALLABLE value — what `lower_pushfwd` applies
    /// and what `broadcast` takes as its operator: the bare builtin where there is
    /// one, else a lambda around the builder.
    fn callable(&self, m: &mut Module) -> NodeId {
        match self {
            Inverse::Builtin(name) => {
                let sym = m.intern(name.name());
                m.alloc(Node::Const(sym))
            }
            Inverse::Build(build) => lambda(m, *build),
        }
    }
}

/// The log-volume column of a [`UnaryEntry`], in the op's OUTPUT point.
enum LogVol {
    /// Identically zero (`|g'| = 1`, so `g` is volume-preserving): the bare
    /// spelling emits the constant-`0` lambda, and a chain DROPS the term from its
    /// sum (an all-zero sum collapses to the literal `0`).
    Zero,
    /// `log|g'(g⁻¹(u))|` built at the output point `u`.
    At(fn(&mut Module, NodeId) -> NodeId),
}

/// A §06 case-1 domain restriction: "A domain-restricted forward — `log`/`log10`
/// on `posreals`, `sqrt` (and `pow`) on `nonnegreals`, `log1p` on
/// `interval(-1, inf)`, `logit`/`probit` on `interval(0, 1)` — additionally
/// requires the base measure's support to lie within that domain; where it does
/// not, density evaluation is refused rather than yielding a silently
/// sub-probability measure."
///
/// One variant per §06 set, so an entry carries the domain §06 gives it and no
/// other. Containment is decided against the base's refined SUPPORT, and an
/// endpoint the forward sends to ±inf reads differently by measure class: it is a
/// measure-zero boundary under a CONTINUOUS base (full mass survives) but a
/// positive-mass ATOM under a discrete one (that mass is lost), so a discrete
/// support must exclude it outright. Discrete supports are otherwise admitted —
/// `nonnegintegers ⊆ nonnegreals`, and since the pushforward of a discrete base
/// carries no volume element (`crate::density::reference_measure`) there is no
/// Jacobian over it to be wrong.
#[derive(Clone, Copy)]
enum Domain {
    /// `posreals` — `log`, `log10`, and `pow` with a NEGATIVE exponent (`x^k` is
    /// undefined at 0 there). 0 is outside the domain.
    PosReals,
    /// `nonnegreals` — `sqrt`, and `pow` with a positive exponent. 0 is INSIDE
    /// the domain, so a discrete atom at 0 is admitted (`sqrt(0) = 0`).
    NonNegReals,
    /// `interval(-1, inf)` — `log1p`.
    AboveMinusOne,
    /// `interval(0, 1)` — `logit`, `probit`.
    Unit,
}

impl Domain {
    /// Is a base measure whose refined support is `support` PROVABLY inside this
    /// domain? Conservative: every support that does not prove containment
    /// refuses, including `%unknown`/`anything`/`%deferred` and the caller's
    /// `None → Unknown` fallback (refuse-don't-mislower). This reads the inferred
    /// support (`Module::valueset_of`), NOT the coarse structural type of the
    /// variate — a `scalar real` variate has natural extent `reals`, which would
    /// refuse every scalar base, so the caller threads the refined support here.
    fn admits(self, support: &ValueSet) -> bool {
        use ValueSet::*;
        match self {
            // `log 0 = −inf`: a continuous base may touch 0 (measure-zero
            // boundary), a discrete one may not, so only the strictly-positive
            // integers qualify among the discrete supports.
            Domain::PosReals => match support {
                PosReals | NonNegReals | UnitInterval => true,
                Interval(lo, _) => *lo >= 0.0,
                PosIntegers => true,
                _ => false,
            },
            // 0 is in the domain, so `nonnegintegers` (`Poisson`, `Binomial`,
            // `Geometric`) and `booleans` (`Bernoulli`) are admitted alongside the
            // continuous non-negative sets.
            Domain::NonNegReals => match support {
                PosReals | NonNegReals | UnitInterval => true,
                Interval(lo, _) => *lo >= 0.0,
                PosIntegers | NonNegIntegers | Booleans => true,
                _ => false,
            },
            // `log1p(−1) = −inf`; no integer support has −1 as its least element
            // (`integers` is unbounded below and refuses anyway), so the discrete
            // sets need no endpoint carve-out here.
            Domain::AboveMinusOne => match support {
                PosReals | NonNegReals | UnitInterval => true,
                Interval(lo, _) => *lo >= -1.0,
                PosIntegers | NonNegIntegers | Booleans => true,
                _ => false,
            },
            // `logit`/`probit` are ±inf at BOTH endpoints. A continuous base may
            // touch them; `booleans` is exactly {0, 1} — both atoms — so no
            // discrete support lies inside this domain.
            Domain::Unit => match support {
                UnitInterval => true,
                Interval(lo, hi) => *lo >= 0.0 && *hi <= 1.0,
                _ => false,
            },
        }
    }

    /// Does this domain contain the POINT `x`? Used on a gate's witness, which must
    /// lie inside the forward's domain for the forward to carry it into the image
    /// ([`image_witness`]) — the annotated `bijection` spelling reaches that with no
    /// [`admits`](Self::admits) check having run.
    fn contains(self, x: f64) -> bool {
        match self {
            Domain::PosReals => x > 0.0,
            Domain::NonNegReals => x >= 0.0,
            Domain::AboveMinusOne => x > -1.0,
            Domain::Unit => x > 0.0 && x < 1.0,
        }
    }

    /// The §06 set, for a message that only names the domain.
    fn set(self) -> &'static str {
        match self {
            Domain::PosReals => "the positive reals",
            Domain::NonNegReals => "the non-negative reals",
            Domain::AboveMinusOne => "(−1, ∞)",
            Domain::Unit => "(0, 1)",
        }
    }

    /// The §06 set PLUS what [`admits`](Self::admits) actually allows at an
    /// endpoint the forward sends to ±inf — for a message reporting a failed
    /// containment check, where the endpoint rule is usually why it failed.
    fn describe(self) -> &'static str {
        match self {
            Domain::PosReals => {
                "the positive reals (a continuous base may touch 0, a discrete one may not)"
            }
            Domain::NonNegReals => "the non-negative reals",
            Domain::AboveMinusOne => "(−1, ∞) (a continuous base may touch −1)",
            Domain::Unit => "(0, 1) (a continuous base may touch 0 or 1)",
        }
    }

    /// This domain as an [`Extent`]: the set a base support is intersected with
    /// before it maps, and the set the forward's own RANGE is the image of.
    ///
    /// `Unit` is OPEN at both ends, matching [`contains`](Self::contains) — §06 writes
    /// the domain `interval(0, 1)` and §03's `interval` is closed, but `logit`/`probit`
    /// are ±inf AT the endpoints, so the open reading is the one that maps.
    fn extent(self) -> Extent {
        let (lo, hi) = match self {
            Domain::PosReals => (Bound::Open(0.0), Bound::Unbounded),
            Domain::NonNegReals => (Bound::Closed(0.0), Bound::Unbounded),
            Domain::AboveMinusOne => (Bound::Open(-1.0), Bound::Unbounded),
            Domain::Unit => (Bound::Open(0.0), Bound::Open(1.0)),
        };
        Extent {
            lo,
            hi,
            spell: Spelling::Literal,
        }
    }
}

/// One endpoint of an [`Extent`].
#[derive(Clone, Copy)]
enum Bound {
    /// No bound on this side.
    Unbounded,
    /// The endpoint is IN the set — `nonnegreals`' 0 (§03 `[0, +inf]`).
    Closed(f64),
    /// The endpoint is NOT in the set — `posreals`' 0 (§03 `(0, +inf]`), and every
    /// endpoint a forward reaches only in a limit.
    Open(f64),
}

impl Bound {
    /// The endpoint as an extended real; `side` is the infinity an unbounded side
    /// stands for.
    fn value(self, side: f64) -> f64 {
        match self {
            Bound::Unbounded => side,
            Bound::Closed(x) | Bound::Open(x) => x,
        }
    }

    fn is_closed(self) -> bool {
        matches!(self, Bound::Closed(_))
    }

    /// `point <op> endpoint` — the STRICT op where this bound excludes its endpoint,
    /// the inclusive one where it does not. `None` for an unbounded side.
    fn compare(
        self,
        m: &mut Module,
        point: NodeId,
        [strict, inclusive]: [BuiltinId; 2],
        spell: Spelling,
    ) -> Option<NodeId> {
        let (op, x) = match self {
            Bound::Unbounded => return None,
            Bound::Open(x) => (strict, x),
            Bound::Closed(x) => (inclusive, x),
        };
        let bound = bound_node(m, x, spell);
        Some(graph::call(m, op, &[point, bound]))
    }
}

/// A connected extent of the reals with per-endpoint openness: a base measure's
/// SUPPORT (for a discrete one, its convex hull) and, mapped through a monotone
/// forward, the pushforward's IMAGE — the set outside which it has no mass. §06
/// `(f_*M)(Y) = M(f⁻¹(Y))`: at a `y` outside the image the preimage is EMPTY, so the
/// measure is 0 and the log-density −∞. That is a computable value, not an
/// intractable one, so the density path gates on this extent instead of refusing.
///
/// The gate must be EXACT at an open endpoint; a closed superset is not harmless
/// there. At the endpoint the inverse is ±inf, so the base density is −∞ AND the
/// volume term diverges, and the emission is a SUBTRACTION: `sub(−∞, −∞)` is NaN
/// where §06 gives −∞ (`pushfwd(invlogit, Normal(0,1))` at `y = 1` — `logit(1) = +∞`,
/// `logvol = log σ(∞) + log(1 − σ(∞)) = −∞`). It also breaks the GRADIENT, which is
/// why the endpoints are computed from the base's support rather than tabulated per
/// op: over `InverseGamma` (§08 support `posreals`) `sqrt`'s image is open at 0, and
/// a closed `nonnegreals` admitted `y = 0`, where the gate was TAKEN and the change
/// of variables differentiated to +inf.
/// An extent is always NON-EMPTY: `lo` below `hi`, or one point both sides include.
/// [`intersect`](Extent::intersect) is the only operation that can violate that, and
/// [`nonempty`](Extent::nonempty) is where it is caught.
#[derive(Clone, Copy)]
struct Extent {
    lo: Bound,
    hi: Bound,
    /// How both endpoints are SPELLED — set by the op that produced them, never read
    /// off their values ([`EndpointMap::spelling`]).
    spell: Spelling,
}

impl Extent {
    /// ℝ — the extent of an unrestricted domain, and the identity of [`intersect`](Self::intersect).
    const REALS: Extent = Extent {
        lo: Bound::Unbounded,
        hi: Bound::Unbounded,
        spell: Spelling::Literal,
    };

    /// The extent of a base measure's inferred support (§03's sets, read via
    /// `Module::valueset_of`). A DISCRETE support gives its convex HULL: the hull's
    /// image is a superset of the atoms' image, and the lattice test
    /// (`crate::density::on_lattice`) is what cuts it back to the atoms.
    ///
    /// `None` for a support that proves no extent — `%unknown`/`%deferred`/`anything`,
    /// a product, a simplex, the complexes — where the image falls back to the
    /// forward's own range ([`push_extent`]).
    fn of_support(support: &ValueSet) -> Option<Extent> {
        use ValueSet::*;
        let (lo, hi) = match support {
            Reals | Integers => (Bound::Unbounded, Bound::Unbounded),
            PosReals => (Bound::Open(0.0), Bound::Unbounded),
            NonNegReals | NonNegIntegers => (Bound::Closed(0.0), Bound::Unbounded),
            PosIntegers => (Bound::Closed(1.0), Bound::Unbounded),
            // §03: `booleans` is {false, true}, whose numeric hull is [0, 1].
            UnitInterval | Booleans => (Bound::Closed(0.0), Bound::Closed(1.0)),
            // §03: `interval(lo, hi)` "denotes the closed interval". An infinite
            // endpoint is no bound; `partial_cmp` rather than `<` so a NaN endpoint
            // proves no extent.
            Interval(lo, hi) => {
                if lo.partial_cmp(hi) != Some(std::cmp::Ordering::Less) {
                    return None;
                }
                (finite_bound(*lo), finite_bound(*hi))
            }
            _ => return None,
        };
        Some(Extent {
            lo,
            hi,
            spell: Spelling::Literal,
        })
    }

    /// This extent mapped through `map`, monotone on it: the two endpoint images,
    /// swapped where `map` decreases. An endpoint the map sends to ±inf (or cannot
    /// evaluate) leaves that side unbounded, and a closed endpoint stays closed only
    /// where its image is finite — the openness §06's image inherits from the
    /// support's own and from the map's endpoint behaviour.
    fn map(self, map: EndpointMap) -> Extent {
        let lo = map_bound(self.lo, f64::NEG_INFINITY, map);
        let hi = map_bound(self.hi, f64::INFINITY, map);
        let (lo, hi) = if map.decreasing() { (hi, lo) } else { (lo, hi) };
        Extent {
            lo,
            hi,
            spell: map.spelling(),
        }
    }

    /// The tighter of two extents on each side. A symbolic spelling survives only
    /// where both sides agree on it — the two partners in [`push_extent`] are one
    /// op's range and its mapped support, so they always do.
    fn intersect(self, other: Extent) -> Extent {
        Extent {
            lo: tighter(self.lo, other.lo, f64::NEG_INFINITY, |a, b| a > b),
            hi: tighter(self.hi, other.hi, f64::INFINITY, |a, b| a < b),
            spell: if self.spell == other.spell {
                self.spell
            } else {
                Spelling::Literal
            },
        }
    }

    /// `None` where this extent contains NO point: `lo` above `hi`, or one point that
    /// either side excludes. Only [`intersect`](Self::intersect) can produce one, and
    /// only where the base's support is disjoint from the op's §06 domain — reachable
    /// through an explicit `bijection`, which skips the `Domain::admits` check
    /// (`crate::density::lower_pushfwd`).
    ///
    /// An inverted extent must not reach [`named_set`](Self::named_set), which would
    /// spell it `interval(lo, hi)` backwards — and the StableHLO `in` lowering reads
    /// that as the COMPLEMENT of the intended set, since its closed-interval identity
    /// `(v − lo)·(hi − v) >= 0` holds BETWEEN an inverted pair. A map UNDEFINED outside
    /// its domain cannot get there (the out-of-domain endpoint maps to NaN or ±inf and
    /// collapses to `Unbounded`), but one merely RESTRICTED there can: `pow`'s domain is
    /// `nonnegreals` while `x³` is finite on negatives.
    ///
    /// No gate is the honest answer, not an always-false one: an empty intersection
    /// means this pass's domain reasoning does not describe the map the user ASSERTED,
    /// on a model §06 case 1 would refuse outright. Emitting nothing falls back to the
    /// ungated change of variables, which is what the same model got before the image
    /// was computed from the support at all.
    fn nonempty(self) -> Option<Extent> {
        let (lo, hi) = (
            self.lo.value(f64::NEG_INFINITY),
            self.hi.value(f64::INFINITY),
        );
        let holds = lo < hi || (lo == hi && self.lo.is_closed() && self.hi.is_closed());
        holds.then_some(self)
    }

    /// The membership condition on a SCALAR query point. `None` for an unbounded
    /// extent — an onto map, which needs no gate.
    fn condition(&self, m: &mut Module, y: NodeId) -> Option<NodeId> {
        if let Some(set) = self.named_set(m) {
            return Some(graph::call(m, BuiltinId::In, &[y, set]));
        }
        self.comparisons(m, y, y)
    }

    /// The membership condition on an `n`-cell VECTOR query point, whose image is this
    /// one in EVERY cell: `cartpow(S, n)` (§03) where a set names it, else the same
    /// bounds against the point's extremes — every cell exceeds `lo` exactly when the
    /// minimum does.
    fn vector_condition(&self, m: &mut Module, y: NodeId, n: i64) -> Option<NodeId> {
        if let Some(elem) = self.named_set(m) {
            let n_node = m.alloc(Node::Lit(Scalar::Int(n)));
            let set = graph::call(m, BuiltinId::Cartpow, &[elem, n_node]);
            return Some(graph::call(m, BuiltinId::In, &[y, set]));
        }
        let min = graph::call(m, BuiltinId::Minimum, &[y]);
        let max = graph::call(m, BuiltinId::Maximum, &[y]);
        self.comparisons(m, min, max)
    }

    /// The §03 set this extent IS, where one spells it EXACTLY — `posreals` is
    /// (0, +inf] and `nonnegreals` [0, +inf], and `interval(lo, hi)` "denotes the
    /// closed interval". Preferred over comparisons because `in(y, S)` is what the
    /// StableHLO lowering takes for those three sets. §03's `unitinterval` is the
    /// same set as `interval(0, 1)` and is not spelled here: that lowering does not
    /// recognise the name.
    ///
    /// `None` for an extent with a HALF-open or an open FINITE endpoint, which no §03
    /// set spells, and for an unbounded one.
    fn named_set(&self, m: &mut Module) -> Option<NodeId> {
        match (self.lo, self.hi) {
            (Bound::Open(0.0), Bound::Unbounded) => Some(bare_const(m, "posreals")),
            (Bound::Closed(0.0), Bound::Unbounded) => Some(bare_const(m, "nonnegreals")),
            (Bound::Closed(lo), Bound::Closed(hi)) => {
                let lo = bound_node(m, lo, self.spell);
                let hi = bound_node(m, hi, self.spell);
                Some(graph::call(m, BuiltinId::Interval, &[lo, hi]))
            }
            _ => None,
        }
    }

    /// `lo < lo_point` and `hi_point < hi` (`≤` where the bound includes its
    /// endpoint), conjoined, with an unbounded side dropped. `None` when neither side
    /// is bounded.
    fn comparisons(&self, m: &mut Module, lo_point: NodeId, hi_point: NodeId) -> Option<NodeId> {
        let above = self
            .lo
            .compare(m, lo_point, [BuiltinId::Gt, BuiltinId::Ge], self.spell);
        let below = self
            .hi
            .compare(m, hi_point, [BuiltinId::Lt, BuiltinId::Le], self.spell);
        match (above, below) {
            (Some(a), Some(b)) => Some(graph::call(m, BuiltinId::Land, &[a, b])),
            (Some(c), None) | (None, Some(c)) => Some(c),
            (None, None) => None,
        }
    }
}

/// A §03 `interval` endpoint as a [`Bound`]: closed where finite, no bound where
/// infinite.
fn finite_bound(x: f64) -> Bound {
    if x.is_finite() {
        Bound::Closed(x)
    } else {
        Bound::Unbounded
    }
}

/// One endpoint through `map`; `side` is the infinity an unbounded endpoint stands
/// for. A non-finite image is no bound at all.
fn map_bound(b: Bound, side: f64, map: EndpointMap) -> Bound {
    // `+ 0.0` normalises the `-0.0` a reflection produces at 0 (`neg`'s image of
    // `[0, inf)` is `(-inf, -0.0]`): the two compare equal, so the sign only shows up
    // in the emitted literal and in the `named_set` patterns.
    let y = map.at(b.value(side)) + 0.0;
    if !y.is_finite() {
        Bound::Unbounded
    } else if b.is_closed() {
        Bound::Closed(y)
    } else {
        Bound::Open(y)
    }
}

/// The tighter of two bounds on the same side: the one whose endpoint cuts more, and
/// on an EQUAL endpoint the open one (which excludes it).
fn tighter(a: Bound, b: Bound, side: f64, cuts_more: impl Fn(f64, f64) -> bool) -> Bound {
    let (x, y) = (a.value(side), b.value(side));
    if cuts_more(x, y) || (x == y && b.is_closed()) {
        a
    } else {
        b
    }
}

/// An [`Extent`] endpoint as a node: a decimal literal, except where the OP that
/// produced the endpoint declares a symbolic spelling for it ([`Spelling`]).
///
/// The magnitude check is not the key, it is the CONFIRMATION: `spell` says this op's
/// range endpoints are ±π/2, and the check says this bound is one of them rather than
/// an interior image point. `atan` over a BOUNDED support has finite interior
/// endpoints (`atan([0, 1])` is `[0, 0.7853981633974483]`) and they are literals like
/// any other.
fn bound_node(m: &mut Module, x: f64, spell: Spelling) -> NodeId {
    if spell == Spelling::HalfPi && x.abs() == std::f64::consts::FRAC_PI_2 {
        let h = half_pi(m);
        return if x < 0.0 {
            graph::call(m, BuiltinId::Neg, &[h])
        } else {
            h
        };
    }
    real_lit(m, x)
}

/// A bare builtin constant node (`posreals`, `unitinterval`, `inf`, `pi`).
fn bare_const(m: &mut Module, name: &str) -> NodeId {
    let sym = m.intern(name);
    m.alloc(Node::Const(sym))
}

/// A real literal node — an [`Extent`] endpoint.
fn real_lit(m: &mut Module, x: f64) -> NodeId {
    m.alloc(Node::Lit(Scalar::Real(x)))
}

/// `pi / 2` — `atan`'s image endpoint.
fn half_pi(m: &mut Module) -> NodeId {
    let pi = bare_const(m, "pi");
    let two = real_lit(m, 2.0);
    graph::call(m, BuiltinId::Divide, &[pi, two])
}

/// The §06 case-1 known-bijection registry: the built-in unary forwards every
/// conforming engine must recognise by name, each with its inverse, its log-volume
/// `log|g'∘g⁻¹|` in the op's OUTPUT point, and its domain restriction. This is the
/// SINGLE table both `pushfwd` entry points read (see [`unary_entry`]) — §06 nowhere
/// distinguishes `pushfwd(g, M)` from `pushfwd(x -> g(x), M)`, and `bijection`'s
/// own entry describes its annotated result as "a function that is semantically
/// `f`", so the spelling must not change the outcome.
///
/// Every row's column is `log|g'(g⁻¹(u))|`, and each comment carries the algebra
/// that puts it in `u`. Three rows reach `u` through their own inverse and stay that
/// way DELIBERATELY, because the composition is the numerically stable one and the
/// closed form in `u` is worse or absent: `sinh`'s `log(cosh(asinh u))` is
/// `√(1+u²)` computed without ever forming `u²` (which overflows f32 at
/// `u ≈ 1.8e19`, where `cosh∘asinh` survives to `≈ 8e37`); `atan`'s
/// `−log(1 + tan(u)²)` cannot saturate, since `tan` is finite by `1.6e7` at the
/// nearest f32 inside `±π/2`; and `invprobit`'s `log φ(probit u)` has no elementary
/// form in `u` at all. In all three the inverse is the SAME expression the base
/// density already reads, so it is not a round trip through the forward.
///
/// `exp`/`log`, `log10`, `log1p`/`expm1`, `logit`/`invlogit`,
/// `probit`/`invprobit`, `atan`, `sinh`/`asinh` and `tanh` are §06's named
/// members; `neg` is the volume-preserving reflection of §06's affine set; `sqrt`
/// is §06's "`pow` with literal exponent (of which `sqrt` = `pow(_, 1/2)` is a
/// case)" and so reuses [`pow_inverse`]/[`pow_logvol`] verbatim rather than
/// carrying a parallel derivation. Each log-volume was cross-checked against
/// numerical differentiation; §06's `cis` (complex) is out of scope here.
///
/// Every entry's endpoint map is INCREASING on its domain except `neg`, the one
/// reflection, so the image of a base support is its endpoints mapped in place
/// ([`Extent::map`]) — see [`EndpointMap`], which replaced a static per-entry image
/// that could not see the base's support. Mapping an entry's own DOMAIN through its
/// map reproduces that static image exactly, which is what an unproven support still
/// gates on.
static REGISTRY: &[(BuiltinId, UnaryEntry)] = &[
    // d/dx eˣ = eˣ ⇒ log|g'(x)| = x; at x = ln u that is ln u.
    (
        BuiltinId::Exp,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Log),
            logvol_out: LogVol::At(|m, u| graph::call(m, BuiltinId::Log, &[u])),
            domain: None,
            map: EndpointMap::Unary(f64::exp),
        },
    ),
    // d/dx ln x = 1/x ⇒ log|g'(x)| = −ln x; at x = eᵘ that is −u, which is where
    // the round-trip spelling `−log(exp(u))` overflowed (f32 `u ≳ 88.7`).
    // Domain posreals: over a base whose support is not PROVABLY positive,
    // `f_inv = exp` / `logvol = neg(u)` would still typecheck and "lower", but the
    // density is valid only on the positive part of the support — a silently
    // SUB-probability measure.
    (
        BuiltinId::Log,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Exp),
            logvol_out: LogVol::At(|m, u| graph::call(m, BuiltinId::Neg, &[u])),
            domain: Some(Domain::PosReals),
            map: EndpointMap::Unary(f64::ln),
        },
    ),
    // f'(x) = −1 ⇒ log|f'| = 0. The one DECREASING entry, spelled as its affine
    // scale so the endpoint map needs no direction column.
    (
        BuiltinId::Neg,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Neg),
            logvol_out: LogVol::Zero,
            domain: None,
            map: EndpointMap::Scale(-1.0),
        },
    ),
    // sqrt(x) = pow(x, 0.5) — §06's literal-exponent `pow` case, so the inverse
    // `pow(u, 1/k)` and log-volume `log|k| + ((k−1)/k)·log u` come from the shared
    // `pow` builders at k = 0.5. Domain nonnegreals, §06's own set for `sqrt`
    // (`pow` at a positive exponent takes the same one, see `derive_pow`).
    (
        BuiltinId::Sqrt,
        UnaryEntry {
            inverse: Inverse::Build(|m, y| pow_inverse(m, SQRT_EXPONENT, y)),
            logvol_out: LogVol::At(|m, u| {
                let k_node = m.alloc(Node::Lit(Scalar::Real(SQRT_EXPONENT)));
                pow_logvol_out(m, k_node, SQRT_EXPONENT, u)
            }),
            domain: Some(Domain::NonNegReals),
            map: EndpointMap::Unary(f64::sqrt),
        },
    ),
    // log10(x) = ln x / ln 10 ⇒ log|g'(x)| = −ln x − ln(ln 10); at x = 10ᵘ,
    // ln x = u·ln 10, so the term is −(u·ln 10 + ln(ln 10)) and the `10ᵘ` the
    // round trip formed (overflowing at f32 `u ≳ 38.5`) is gone. Domain posreals
    // (same guard as `log`).
    (
        BuiltinId::Log10,
        UnaryEntry {
            inverse: Inverse::Build(|m, y| {
                let ten = m.alloc(Node::Lit(Scalar::Real(10.0)));
                graph::call(m, BuiltinId::Pow, &[ten, y])
            }),
            logvol_out: LogVol::At(|m, u| {
                let ten = m.alloc(Node::Lit(Scalar::Real(10.0)));
                let ln10 = graph::call(m, BuiltinId::Log, &[ten]);
                let scaled = graph::call(m, BuiltinId::Mul, &[ln10, u]);
                let ln_ln10 = graph::call(m, BuiltinId::Log, &[ln10]);
                let s = graph::call(m, BuiltinId::Add, &[scaled, ln_ln10]);
                graph::call(m, BuiltinId::Neg, &[s])
            }),
            domain: Some(Domain::PosReals),
            map: EndpointMap::Unary(f64::log10),
        },
    ),
    // log1p(x) = ln(1 + x) ⇒ log|g'(x)| = −log1p(x); at x = expm1(u) that is −u,
    // where the round trip `−log1p(expm1(u))` overflowed (f32 `u ≳ 88.7`).
    (
        BuiltinId::Log1p,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Expm1),
            logvol_out: LogVol::At(|m, u| graph::call(m, BuiltinId::Neg, &[u])),
            domain: Some(Domain::AboveMinusOne),
            map: EndpointMap::Unary(f64::ln_1p),
        },
    ),
    // expm1(x) = eˣ − 1 ⇒ log|g'(x)| = x; at x = log1p(u) that is log1p(u).
    // Domain ℝ, range (−1, ∞) open at −1 — `exp_m1(−inf) = −1` is a limit, and
    // `log1p(−1) = −∞` with the volume term diverging there too.
    (
        BuiltinId::Expm1,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Log1p),
            logvol_out: LogVol::At(|m, u| graph::call(m, BuiltinId::Log1p, &[u])),
            domain: None,
            map: EndpointMap::Unary(f64::exp_m1),
        },
    ),
    // logit(p) = ln(p / (1 − p)) ⇒ log|g'(p)| = −ln p − ln(1 − p); at p = σ(u) that
    // is softplus(u) + softplus(−u) — `−ln σ(u) = softplus(−u)` and
    // `−ln(1 − σ(u)) = −ln σ(−u) = softplus(u)` — which is even in `u` and equals
    // `|u| + 2·log1p(exp(−|u|))`. The `σ(u)` spelling saturated to exactly 1.0 at
    // f32 `u ≳ 16.6`, where `ln(1 − σ)` is `−inf`.
    (
        BuiltinId::Logit,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Invlogit),
            logvol_out: LogVol::At(|m, u| {
                let a = graph::call(m, BuiltinId::Abs, &[u]);
                let neg_a = graph::call(m, BuiltinId::Neg, &[a]);
                let e = graph::call(m, BuiltinId::Exp, &[neg_a]);
                let l = graph::call(m, BuiltinId::Log1p, &[e]);
                let two = m.alloc(Node::Lit(Scalar::Real(2.0)));
                let doubled = graph::call(m, BuiltinId::Mul, &[two, l]);
                graph::call(m, BuiltinId::Add, &[a, doubled])
            }),
            domain: Some(Domain::Unit),
            map: EndpointMap::Unary(logit_at),
        },
    ),
    // invlogit(x) = 1 / (1 + e⁻ˣ) ⇒ log|g'(x)| = ln σ(x) + ln(1 − σ(x)); at
    // x = logit(u), σ(x) IS u, so the term is `ln u + log1p(−u)`. The round trip
    // returned exactly 1.0 from `σ(logit u)` at f32 `u = 1 − 6e-8`, making
    // `ln(1 − σ)` `−inf` and the whole density `+inf`. Domain ℝ.
    (
        BuiltinId::Invlogit,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Logit),
            logvol_out: LogVol::At(|m, u| {
                let log_u = graph::call(m, BuiltinId::Log, &[u]);
                let neg_u = graph::call(m, BuiltinId::Neg, &[u]);
                let log1m = graph::call(m, BuiltinId::Log1p, &[neg_u]);
                graph::call(m, BuiltinId::Add, &[log_u, log1m])
            }),
            domain: None,
            // Range (0, 1), open at BOTH endpoints (both are limits): the inverse is
            // ±∞ there and the volume term diverges with it.
            map: EndpointMap::Unary(invlogit_at),
        },
    ),
    // probit(p) = Φ⁻¹(p) ⇒ log|g'(p)| = ½ln(2π) + ½·probit(p)²; at p = Φ(u),
    // probit(p) IS u, so the term is `½ln(2π) + ½u²`. The round trip
    // `probit(invprobit(u))` returned ±inf once `Φ(u)` saturated to 0 or 1
    // (f32 `|u| ≳ 5.2`).
    (
        BuiltinId::Probit,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Invprobit),
            logvol_out: LogVol::At(|m, u| {
                let half_ln2pi = half_ln_two_pi(m);
                let two = m.alloc(Node::Lit(Scalar::Real(2.0)));
                let sq = graph::call(m, BuiltinId::Pow, &[u, two]);
                let half = m.alloc(Node::Lit(Scalar::Real(0.5)));
                let half_sq = graph::call(m, BuiltinId::Mul, &[half, sq]);
                graph::call(m, BuiltinId::Add, &[half_ln2pi, half_sq])
            }),
            domain: Some(Domain::Unit),
            map: EndpointMap::Unary(probit_at),
        },
    ),
    // invprobit(x) = Φ(x) ⇒ log|g'(x)| = ln φ(x) = −½ln(2π) − ½x²; at x = probit(u)
    // that is `ln φ(probit u)`, which has no elementary form in `u`. The `probit(u)`
    // that stays is the INVERSE — the same expression the base density is scored at
    // — not the forward, so this row is not a round trip. It is the one row where a
    // saturating inverse still poisons both terms: §07 gives `probit` as `-inf` only
    // "at p = 0", so a finite `u` reaching `-inf` is the emitter's
    // `√2·erf_inv(2u − 1)` losing `u` entirely once `2u − 1` rounds to `−1`, which
    // no spelling here can undo. Domain ℝ.
    (
        BuiltinId::Invprobit,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Probit),
            logvol_out: LogVol::At(|m, u| {
                let half_ln2pi = half_ln_two_pi(m);
                let pr = graph::call(m, BuiltinId::Probit, &[u]);
                let two = m.alloc(Node::Lit(Scalar::Real(2.0)));
                let sq = graph::call(m, BuiltinId::Pow, &[pr, two]);
                let half = m.alloc(Node::Lit(Scalar::Real(0.5)));
                let half_sq = graph::call(m, BuiltinId::Mul, &[half, sq]);
                let s = graph::call(m, BuiltinId::Add, &[half_ln2pi, half_sq]);
                graph::call(m, BuiltinId::Neg, &[s])
            }),
            domain: None,
            // Range (0, 1), open at BOTH endpoints (both are limits): the inverse is
            // ±∞ there and the volume term diverges with it.
            map: EndpointMap::Unary(invprobit_at),
        },
    ),
    // atan(x) ⇒ log|g'(x)| = −ln(1 + x²); at x = tan(u) that is `−ln(1 + tan(u)²)`,
    // kept over the equivalent `2·ln(cos u)` because it cannot saturate: `tan` at the
    // nearest f32 inside `±π/2` is only `1.6e7`, so `tan(u)²` never overflows, and
    // `tan(u)` is the inverse the base density is scored at anyway. Inverse `tan` is
    // valid on atan's range (−π/2, π/2), where it is the single-valued inverse.
    // Domain ℝ.
    (
        BuiltinId::Atan,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Tan),
            logvol_out: LogVol::At(|m, u| {
                let t = graph::call(m, BuiltinId::Tan, &[u]);
                let two = m.alloc(Node::Lit(Scalar::Real(2.0)));
                let sq = graph::call(m, BuiltinId::Pow, &[t, two]);
                let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
                let onepx2 = graph::call(m, BuiltinId::Add, &[one, sq]);
                let l = graph::call(m, BuiltinId::Log, &[onepx2]);
                graph::call(m, BuiltinId::Neg, &[l])
            }),
            domain: None,
            // `tan` is the single-valued inverse only on `atan`'s range (−π/2, π/2) —
            // outside it `tan(y)` is still finite, so an ungated query would read a
            // preimage that is not one. Open at both: `tan(±π/2) = ±∞`. Its own
            // [`EndpointMap`] variant, which is what carries the symbolic `pi / 2`
            // spelling of those two endpoints.
            map: EndpointMap::Atan,
        },
    ),
    // sinh(x) ⇒ log|g'(x)| = ln cosh(x); at x = asinh(u) that is `ln(cosh(asinh u))`,
    // i.e. `½·log1p(u²)`. The composition is kept because it is the STABLER of the
    // two: `cosh∘asinh` computes `√(1+u²)` without forming `u²`, so it survives to
    // f32 `u ≈ 8e37` where `log1p(u²)` overflows at `1.8e19`. Domain ℝ.
    (
        BuiltinId::Sinh,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Asinh),
            logvol_out: LogVol::At(|m, u| {
                let a = graph::call(m, BuiltinId::Asinh, &[u]);
                let ch = graph::call(m, BuiltinId::Cosh, &[a]);
                graph::call(m, BuiltinId::Log, &[ch])
            }),
            domain: None,
            map: EndpointMap::Unary(f64::sinh),
        },
    ),
    // asinh(x) ⇒ log|g'(x)| = −½ln(1 + x²); at x = sinh(u), `1 + sinh²u = cosh²u`, so
    // the term is `−ln cosh u` = `−(|u| + log1p(exp(−2|u|)) − ln 2)` (from
    // `cosh u = e^{|u|}(1 + e^{−2|u|})/2`). Overflow-free, where the round trip's
    // `sinh(u)²` overflowed f32 at `|u| ≳ 45.5` and `−ln(cosh u)` alone would only
    // move that to `≈ 88.7`.
    (
        BuiltinId::Asinh,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Sinh),
            logvol_out: LogVol::At(|m, u| {
                let a = graph::call(m, BuiltinId::Abs, &[u]);
                // §11 "Literal values": a scalar literal carries no leading sign, so
                // -2.0 is built as `neg(2.0)`, not a negative `Lit` atom.
                let two_pos = m.alloc(Node::Lit(Scalar::Real(2.0)));
                let mtwo = graph::call(m, BuiltinId::Neg, &[two_pos]);
                let scaled = graph::call(m, BuiltinId::Mul, &[mtwo, a]);
                let e = graph::call(m, BuiltinId::Exp, &[scaled]);
                let l = graph::call(m, BuiltinId::Log1p, &[e]);
                let s = graph::call(m, BuiltinId::Add, &[a, l]);
                let two = m.alloc(Node::Lit(Scalar::Real(2.0)));
                let ln2 = graph::call(m, BuiltinId::Log, &[two]);
                let ln_cosh = graph::call(m, BuiltinId::Sub, &[s, ln2]);
                graph::call(m, BuiltinId::Neg, &[ln_cosh])
            }),
            domain: None,
            map: EndpointMap::Unary(f64::asinh),
        },
    ),
    // tanh(x) ⇒ log|g'(x)| = ln(1 − tanh(x)²); at x = atanh(u), tanh(x) IS u, so the
    // term is `log1p(−u²)`. The round trip returned exactly 1.0 from
    // `tanh(atanh u)` at f32 `u = 1 − 1.2e-7`, making the term `−inf` and the whole
    // density `+inf`. Inverse atanh. Domain ℝ.
    (
        BuiltinId::Tanh,
        UnaryEntry {
            inverse: Inverse::Builtin(BuiltinId::Atanh),
            logvol_out: LogVol::At(|m, u| {
                let two = m.alloc(Node::Lit(Scalar::Real(2.0)));
                let sq = graph::call(m, BuiltinId::Pow, &[u, two]);
                let neg_sq = graph::call(m, BuiltinId::Neg, &[sq]);
                graph::call(m, BuiltinId::Log1p, &[neg_sq])
            }),
            domain: None,
            // Range (−1, 1), open at both (limits): `atanh(±1) = ±∞` and
            // `log(1 − tanh²)` diverges there.
            map: EndpointMap::Unary(f64::tanh),
        },
    ),
];

/// `logit(p) = ln(p / (1 − p))` at an endpoint: −inf at 0 and +inf at 1, so
/// `logit`'s range over its (0, 1) domain is ℝ and it carries no gate.
fn logit_at(p: f64) -> f64 {
    (p / (1.0 - p)).ln()
}

/// `invlogit(x) = 1 / (1 + e⁻ˣ)` at an endpoint: 0 and 1 in the two limits.
fn invlogit_at(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `probit(p) = Φ⁻¹(p)` at an endpoint. Only the two DOMAIN endpoints are reachable
/// without an inverse error function, which this pass has no implementation of; a
/// finite interior point reports NaN, which leaves the image bound at `probit`'s own
/// range ([`push_extent`]) rather than guessing one.
fn probit_at(p: f64) -> f64 {
    if p <= 0.0 {
        f64::NEG_INFINITY
    } else if p >= 1.0 {
        f64::INFINITY
    } else {
        f64::NAN
    }
}

/// `invprobit(x) = Φ(x)` at an endpoint — 0 and 1 in the two limits, and NaN at a
/// finite point, on the same argument as [`probit_at`].
fn invprobit_at(x: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        0.0
    } else if x == f64::INFINITY {
        1.0
    } else {
        f64::NAN
    }
}

/// `sqrt` as §06's literal-exponent `pow`: `sqrt(x) = pow(x, 1/2)`.
const SQRT_EXPONENT: f64 = 0.5;

pub(super) fn is_scalar_bijection(op: BuiltinId) -> bool {
    unary_entry(op).is_some()
}

/// Look `name` up in the shared [`REGISTRY`]. The ONE lookup both `pushfwd`
/// entry points use — [`bare_bijection`] for the bare-builtin spelling and
/// [`classify`] for the lambda/chain spelling — so their coverage cannot drift.
fn unary_entry(op: BuiltinId) -> Option<(BuiltinId, &'static UnaryEntry)> {
    REGISTRY
        .iter()
        .find(|(n, _)| *n == op)
        .map(|(n, e)| (*n, e))
}

/// The single-builtin bijection for a bare builtin value (`pushfwd(exp, M)`):
/// the shared [`REGISTRY`] entry's two builders, each wrapped in a fresh lambda
/// to give the single-input callables `lower_pushfwd` applies. Any builtin
/// outside the registry (including bare `pow`, which needs an exponent) is not a
/// recognised bare bijection → `Ok(None)`.
///
/// A registry entry carrying a [`Domain`] refuses here unless the base measure's
/// support provably lies within it (§06 case 1) — refuse rather than mislower a
/// silently sub-probability measure.
fn bare_bijection(
    m: &mut Module,
    op: Option<BuiltinId>,
    f: NodeId,
    support: &ValueSet,
) -> Result<Option<Bijection>, RefuseError> {
    let Some((op, entry)) = op.and_then(unary_entry) else {
        return Ok(None);
    };
    if let Some(domain) = entry.domain
        && !domain.admits(support)
    {
        return Err(refuse(
            f,
            m,
            &format!(
                "pushfwd({op}, M) requires M's support to lie within {op}'s domain, {}",
                domain.describe()
            ),
        ));
    }
    let f_inv = entry.inverse.callable(m);
    let logvol = match &entry.logvol_out {
        LogVol::Zero => lambda(m, |m, _ph| m.alloc(Node::Lit(Scalar::Real(0.0)))),
        LogVol::At(build) => lambda(m, *build),
    };
    Ok(Some(Bijection { f_inv, logvol }))
}

/// Derive the change-of-variables for a scalar-chain forward body `f = gₙ∘…∘g₁`
/// (`ph` is the forward lambda's placeholder, read only to flatten the chain — both
/// emitted callables carry their own fresh one). See the module docs for the
/// inverse / chain-rule construction.
///
/// * `Ok(Some(_))` — every op in the chain is invertible.
/// * `Ok(None)` — the chain hit an unrecognised shape (a non-builtin head, or a
///   leaf that is not the input placeholder).
/// * `Err(_)` — the chain hit a recognised-but-non-invertible op (refuse), or a
///   `log` anywhere in the chain over a base whose `support` is not provably
///   positive (see the guard below).
fn derive_chain(
    m: &mut Module,
    body: NodeId,
    ph: Symbol,
    support: &ValueSet,
) -> Result<Option<Bijection>, RefuseError> {
    let Some(ops) = flatten_chain(m, body, ph)? else {
        return Ok(None);
    };
    let symbolic_affine = ops.iter().any(|op| match op {
        ChainOp::MulBy(c)
        | ChainOp::DivBy(c)
        | ChainOp::AddConstant(c)
        | ChainOp::SubConstant(c)
        | ChainOp::RSubConstant(c) => !is_lit(m, *c),
        _ => false,
    });
    if symbolic_affine
        && ops.iter().any(|op| {
            matches!(
                op,
                ChainOp::Registry { .. } | ChainOp::OddPow(_) | ChainOp::Reciprocal(_)
            )
        })
    {
        return Err(refuse(
            body,
            m,
            "symbolic affine coefficients in nonlinear compositions require an explicit bijection",
        ));
    }

    // §06 case 1's domain restriction, applied to the chain. A domain-restricted op
    // (`log`, `log10`, `log1p`, `logit`, `probit`, `sqrt`) lowered outside its domain
    // yields a silently SUB-probability measure. The base `support` bounds only the
    // INNERMOST op's input, so a domain-restricted op is admitted ONLY as the last
    // element of the outermost-first chain; anywhere else it refuses, per §06:
    // "refused rather than yielding a silently sub-probability measure".
    //
    // CONSERVATIVE, pending interval propagation through the chain. Sound maps refuse
    // here too — `x -> log(2.0 * x)`, `x -> log(x + 1.0)`, `x -> sqrt(2.0 * x)` over a
    // positive base. Recovering them needs each op's propagated input interval checked
    // for CONTAINMENT in its domain (every registry forward is monotone on its own
    // domain, so endpoint mapping with orientation tracking suffices); the same check
    // keeps `x -> log(neg(x))` refusing. Read a refusal here as "not proven", NOT as
    // "unsound".
    for (i, op) in ops.iter().enumerate() {
        let (name, domain) = match op {
            ChainOp::Registry { op, entry } => (op.name(), entry.domain),
            ChainOp::Reciprocal(_) => {
                if i + 1 != ops.len() || !Domain::PosReals.admits(support) {
                    return Err(refuse(
                        body,
                        m,
                        "unsupported reciprocal: cannot prove positive input apart from a null boundary",
                    ));
                }
                continue;
            }
            _ => continue,
        };
        let Some(domain) = domain else { continue };
        if i + 1 != ops.len() {
            return Err(refuse(
                body,
                m,
                &format!(
                    "{name} is restricted to {} and sits inside a composition, where its input is \
                     an intermediate value this pass cannot bound",
                    domain.set()
                ),
            ));
        }
        if !domain.admits(support) {
            return Err(refuse(
                body,
                m,
                &format!(
                    "a forward map through {name} requires the base measure's support to lie \
                     within {name}'s domain, {}",
                    domain.describe()
                ),
            ));
        }
    }

    // f_inv(y) = g₁_inv(…(gₙ_inv(y))…): thread the per-op inverses through a fresh
    // placeholder, outermost-first (the chain is stored outermost-first).
    let f_inv = lambda(m, |m, y| {
        let mut acc = y;
        for op in &ops {
            acc = apply_inverse(m, op, acc);
        }
        acc
    });

    // logvol(y) = Σᵢ logvolᵢ(gᵢ's own output). The SAME outermost-first walk as
    // `f_inv`: at each step the accumulator is the op's output expressed in `y`, so
    // the term is built there BEFORE the inverse is applied. Drop the zero
    // contributions (neg / add / sub); an all-zero sum is the constant 0.
    let logvol = lambda(m, |m, y| {
        let mut acc = y;
        let mut terms = Vec::new();
        for op in &ops {
            if let Some(term) = local_logvol(m, op, acc) {
                terms.push(term);
            }
            acc = apply_inverse(m, op, acc);
        }
        if terms.is_empty() {
            m.alloc(Node::Lit(Scalar::Real(0.0)))
        } else {
            fold_add(m, &terms)
        }
    });

    Ok(Some(Bijection { f_inv, logvol }))
}

/// Flatten the linear forward chain rooted at `body` into its ops, OUTERMOST-
/// FIRST, walking down each op's single sub-expression until the input `ph`.
///
/// * `Ok(Some(ops))` — reached `ph`; every intermediate op was invertible.
/// * `Ok(None)` — hit an unrecognised shape (a non-builtin head or a non-`ph`
///   leaf): the whole forward function is not recognised.
/// * `Err(_)` — hit a recognised-but-non-invertible op (refuse).
fn flatten_chain(
    m: &Module,
    body: NodeId,
    ph: Symbol,
) -> Result<Option<Vec<ChainOp>>, RefuseError> {
    let mut ops = Vec::new();
    let mut cur = body;
    // The forward body is a finite tree; each step descends to a strict subterm.
    loop {
        if is_placeholder_ref(m, cur, ph) {
            return Ok(Some(ops));
        }
        match classify(m, cur, ph)? {
            Some((op, child)) => {
                ops.push(op);
                cur = child;
            }
            None => return Ok(None),
        }
    }
}

/// Classify the single op at `cur`: `Ok(Some((op, child)))` for an invertible
/// unary/affine op (with its sub-expression `child` to descend into), `Ok(None)`
/// for an unrecognised head (a user-function call, or a non-call leaf that is not
/// the placeholder), `Err` for a recognised builtin with no analytic inverse
/// here (refuse-don't-mislower).
fn classify(m: &Module, cur: NodeId, ph: Symbol) -> Result<Option<(ChainOp, NodeId)>, RefuseError> {
    let (op, args) = match m.node(cur) {
        Node::Call(c) => match c.head {
            CallHead::Builtin(id) => (Some(id), c.args.to_vec()),
            CallHead::Member(_) | CallHead::Unresolved(_) => (None, c.args.to_vec()),
            // A user-function application is not a recognised builtin forward op.
            CallHead::User(_) => return Ok(None),
        },
        // A non-call leaf that is not the placeholder: the chain does not
        // terminate at the input, so this is not a recognised forward function.
        _ => return Ok(None),
    };
    // A unary op in the shared §06 registry — the SAME lookup the bare spelling
    // does, so the two cannot cover different sets of ops. Its inverse and local
    // log-volume are built later, at the op's OUTPUT in the inverse walk; `args[0]`
    // is returned only as the subterm to descend into.
    if args.len() == 1
        && let Some((op, entry)) = op.and_then(unary_entry)
    {
        return Ok(Some((ChainOp::Registry { op, entry }, args[0])));
    }
    match op {
        // Affine multiply: exactly one independent coefficient (the scale `c`),
        // proven nonzero — `0.0 * u` collapses the forward map to the
        // constant 0, which is not injective (refuse rather than synthesize a
        // degenerate `f_inv = divide(acc, 0.0)`).
        Some(BuiltinId::Mul) if args.len() == 2 => {
            match (
                is_nonzero_coefficient(m, args[0], ph),
                is_nonzero_coefficient(m, args[1], ph),
            ) {
                (true, false) => Ok(Some((ChainOp::MulBy(args[0]), args[1]))),
                (false, true) => Ok(Some((ChainOp::MulBy(args[1]), args[0]))),
                _ => Err(refuse(
                    cur,
                    m,
                    "mul needs one variate-independent, provably nonzero coefficient",
                )),
            }
        }
        // A fixed nonzero scale can occur on either side of division.
        Some(BuiltinId::Divide) if args.len() == 2 => match (
            !refs_placeholder(m, args[0], ph),
            is_nonzero_coefficient(m, args[1], ph),
        ) {
            (false, true) => Ok(Some((ChainOp::DivBy(args[1]), args[0]))),
            (true, false)
                if crate::density::static_real(m, args[0])
                    .is_some_and(|x| x.is_finite() && x != 0.)
                    && refs_placeholder(m, args[1], ph) =>
            {
                Ok(Some((ChainOp::Reciprocal(args[0]), args[1])))
            }
            _ => Err(refuse(
                cur,
                m,
                "divide needs a variate-independent, provably nonzero denominator",
            )),
        },
        // Affine add: exactly one independent operand (the shift `c`).
        Some(BuiltinId::Add) if args.len() == 2 => match (
            !refs_placeholder(m, args[0], ph),
            !refs_placeholder(m, args[1], ph),
        ) {
            (true, false) => Ok(Some((ChainOp::AddConstant(args[0]), args[1]))),
            (false, true) => Ok(Some((ChainOp::AddConstant(args[1]), args[0]))),
            _ => Err(refuse(
                cur,
                m,
                "add needs exactly one variate-independent shift",
            )),
        },
        // Affine subtract: `u − c` (shift) or `c − u` (reflect+shift).
        Some(BuiltinId::Sub) if args.len() == 2 => match (
            !refs_placeholder(m, args[0], ph),
            !refs_placeholder(m, args[1], ph),
        ) {
            (false, true) => Ok(Some((ChainOp::SubConstant(args[1]), args[0]))),
            (true, false) => Ok(Some((ChainOp::RSubConstant(args[0]), args[1]))),
            _ => Err(refuse(
                cur,
                m,
                "sub needs exactly one variate-independent shift",
            )),
        },
        // An odd positive integer power is a bijection of the reals (§06), so it
        // composes like any other op.
        Some(BuiltinId::Pow)
            if args.len() == 2
                && odd_power(m, args[1]).is_some_and(|k| k > 0)
                && refs_placeholder(m, args[0], ph) =>
        {
            Ok(Some((ChainOp::OddPow(args[1]), args[0])))
        }
        // Any other `pow` is restricted to a domain (§06: "`pow`, except odd integer
        // exponents, on `nonnegreals`"), invertible only as the single top-level op
        // ([`derive_pow`], handled before the chain walk). Inside a composition its
        // input is an intermediate value this pass cannot bound.
        Some(BuiltinId::Pow) => Err(refuse(
            cur,
            m,
            "pow inside a composition is invertible here only with an odd positive integer \
             exponent; any other exponent restricts pow to a domain, and its input is an \
             intermediate value this pass cannot bound — refuse rather than mislower",
        )),
        // A recognised builtin with no analytic inverse in this grammar.
        _ => Err(refuse(
            cur,
            m,
            "unsupported forward map: no analytic inverse is implemented for this operation",
        )),
    }
}

/// Apply `op`'s per-op inverse to the accumulating argument `acc` (see the module
/// per-op table).
fn apply_inverse(m: &mut Module, op: &ChainOp, acc: NodeId) -> NodeId {
    match op {
        ChainOp::Registry { entry, .. } => entry.inverse.at(m, acc),
        ChainOp::MulBy(c) => graph::call(m, BuiltinId::Divide, &[acc, *c]),
        ChainOp::DivBy(c) => graph::call(m, BuiltinId::Mul, &[acc, *c]),
        ChainOp::Reciprocal(c) => graph::call(m, BuiltinId::Divide, &[*c, acc]),
        ChainOp::AddConstant(c) => graph::call(m, BuiltinId::Sub, &[acc, *c]),
        ChainOp::SubConstant(c) => graph::call(m, BuiltinId::Add, &[acc, *c]),
        ChainOp::RSubConstant(c) => graph::call(m, BuiltinId::Sub, &[*c, acc]),
        ChainOp::OddPow(k) => odd_pow_inverse(m, *k, acc),
    }
}

/// `op`'s LOCAL log-volume at `out`, its own output point, or `None` when the term
/// is identically zero (a volume-preserving registry op such as `neg`, or an affine
/// shift). A registry op's term is built by its [`UnaryEntry`]'s already-composed
/// column, so `out` is the accumulating inverse argument and no forward
/// sub-expression is read.
fn local_logvol(m: &mut Module, op: &ChainOp, out: NodeId) -> Option<NodeId> {
    match op {
        ChainOp::Registry { entry, .. } => match &entry.logvol_out {
            LogVol::Zero => None,
            LogVol::At(build) => Some(build(m, out)),
        },
        // log|d/dz (c·z)| = log|c|.
        ChainOp::MulBy(c) => {
            let absc = graph::call(m, BuiltinId::Abs, &[*c]);
            Some(graph::call(m, BuiltinId::Log, &[absc]))
        }
        // log|d/dz (z/c)| = −log|c|.
        ChainOp::DivBy(c) => {
            let absc = graph::call(m, BuiltinId::Abs, &[*c]);
            let logabs = graph::call(m, BuiltinId::Log, &[absc]);
            Some(graph::call(m, BuiltinId::Neg, &[logabs]))
        }
        // At x = c/y the forward derivative has magnitude y²/|c|.
        ChainOp::Reciprocal(c) => {
            let y = graph::call(m, BuiltinId::Abs, &[out]);
            let log_y = graph::call(m, BuiltinId::Log, &[y]);
            let twice = graph::call(m, BuiltinId::Add, &[log_y, log_y]);
            let scale = graph::call(m, BuiltinId::Abs, &[*c]);
            let log_scale = graph::call(m, BuiltinId::Log, &[scale]);
            Some(graph::call(m, BuiltinId::Sub, &[twice, log_scale]))
        }
        // Derivative ±1 ⇒ log|g'| = 0: contributes nothing to the sum.
        ChainOp::AddConstant(_) | ChainOp::SubConstant(_) | ChainOp::RSubConstant(_) => None,
        ChainOp::OddPow(k) => odd_pow_logvol(m, *k, out),
    }
}

/// `zᵏ`'s inverse at `out` for an odd integer `k`: `sign(out)·|out|^(1/k)`, spelled
/// `ifelse(out < 0, −1, 1) · pow(abs(out), 1/k)`. `pow` of a negative base with a
/// non-integer exponent has no real value, so the root is taken of `|out|`.
fn odd_pow_inverse(m: &mut Module, k_node: NodeId, out: NodeId) -> NodeId {
    let k = odd_power(m, k_node).expect("an odd power has an integer exponent");
    if k == 1 {
        return out;
    }
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let negative = graph::call(m, BuiltinId::Lt, &[out, zero]);
    let minus_one = m.alloc(Node::Lit(Scalar::Real(-1.0)));
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    let sign = graph::call(m, BuiltinId::Ifelse, &[negative, minus_one, one]);
    let magnitude = graph::call(m, BuiltinId::Abs, &[out]);
    let root = pow_inverse(m, k as f64, magnitude);
    graph::call(m, BuiltinId::Mul, &[sign, root])
}

/// `zᵏ`'s log-volume at its output `out` for an odd integer `k`:
/// `log|k| + ((k−1)/k)·log|out|`, from `log|k·zᵏ⁻¹| = log|k| + (k−1)·log|z|` at
/// `|z| = |out|^(1/k)`, on the whole real line. At `out = ±0` this is `−inf`, so the
/// density there is `+inf`: the forward's derivative `k·zᵏ⁻¹` vanishes at 0. `None`
/// for `k = 1`, the identity.
fn odd_pow_logvol(m: &mut Module, k_node: NodeId, out: NodeId) -> Option<NodeId> {
    let k = odd_power(m, k_node).expect("an odd power has an integer exponent");
    if k == 1 {
        return None;
    }
    let magnitude = graph::call(m, BuiltinId::Abs, &[out]);
    Some(pow_logvol_out(m, k_node, k as f64, magnitude))
}

/// `pow(_, k)`: f_inv `y -> pow(y, 1/k)`; logvol `y -> add(log(abs(k)), mul((k-1)/k, log(y)))`.
/// Requires a nonzero literal exponent and a base whose `support` lies inside
/// `pow`'s §06 domain — the inverse `x^{1/k}` and the log-volume's `log x` are
/// defined only there (d/dx xᵏ = k·xᵏ⁻¹ ⇒ log|f'| = log|k| + (k−1)·log x). An odd
/// positive integer exponent never reaches here: it is a bijection of the reals
/// and takes the chain's [`ChainOp::OddPow`].
///
/// §06 gives that domain as `nonnegreals`. A NEGATIVE exponent needs the stricter
/// `posreals`: `x^k` is undefined at 0, so an atom there is not mapped anywhere
/// and its mass is lost (under a continuous base 0 is a measure-zero boundary and
/// either domain admits it, so the split only bites on a discrete base). An odd
/// negative integer exponent maps the nonzero reals onto themselves, but that
/// image is two rays, which the density's image gate cannot express, so it keeps
/// the `posreals` restriction too.
fn derive_pow(
    m: &mut Module,
    f: NodeId,
    k_node: NodeId,
    support: &ValueSet,
) -> Result<Option<Bijection>, RefuseError> {
    let Some(k) = exponent_value(m, k_node) else {
        return Err(refuse(
            f,
            m,
            "pow(_, k) is recognised here only when k is a numeric literal or a quotient of \
             literals (such as 1/3), and this exponent is an expression this pass does not \
             evaluate; write it as a literal, or wrap the map in bijection(f, f_inv, logvol)",
        ));
    };
    let written = match literal_exponent(m, k_node) {
        Some(Scalar::Int(i)) => i.to_string(),
        _ => format!("{k:?}"),
    };
    if k == 0.0 {
        return Err(refuse(f, m, "pow with exponent 0 is not invertible"));
    }
    if !k.is_finite() {
        return Err(refuse(
            f,
            m,
            &format!("pow with exponent {written} is not invertible"),
        ));
    }
    let domain = if k < 0.0 {
        Domain::PosReals
    } else {
        Domain::NonNegReals
    };
    if !domain.admits(support) {
        // Two rays only where the support reaches below 0. A support at or above 0
        // fails on its atom at 0, which the domain message names.
        let below_zero = Extent::of_support(support)
            .is_some_and(|extent| extent.lo.value(f64::NEG_INFINITY) < 0.0);
        let reason = if odd_power(m, k_node).is_some() && below_zero {
            format!(
                "pow(_, {written}) maps the nonzero reals onto the nonzero reals; that image is two \
                 rays, and the density's image gate needs an interval to score 0 as outside \
                 it, so M's support must lie within {}",
                domain.describe()
            )
        } else {
            format!(
                "pow(_, {written}) requires M's support to lie within its domain, {}",
                domain.describe()
            )
        };
        return Err(refuse(f, m, &reason));
    }
    let k_node = folded_exponent(m, k_node);
    let f_inv = lambda(m, |m, ph| pow_inverse(m, k, ph));
    let logvol = lambda(m, |m, ph| pow_logvol_out(m, k_node, k, ph));
    Ok(Some(Bijection { f_inv, logvol }))
}

/// `pow(_, k)`'s inverse at `point`: `point^{1/k}`. Shared by [`derive_pow`] (the
/// single-op `pow(x, k)` form) and the registry's `sqrt` entry (`k = 1/2`), so
/// §06's "`sqrt` = `pow(_, 1/2)`" is one derivation, not two.
fn pow_inverse(m: &mut Module, k: f64, point: NodeId) -> NodeId {
    let inv_exp = m.alloc(Node::Lit(Scalar::Real(1.0 / k)));
    graph::call(m, BuiltinId::Pow, &[point, inv_exp])
}

/// `pow(_, k)`'s log-volume at its OUTPUT `point`: `log|k| + ((k−1)/k)·log point`.
/// From `log|g'(x)| = log|k| + (k−1)·log x` (d/dx xᵏ = k·xᵏ⁻¹) at `x = point^{1/k}`,
/// where `log x = (1/k)·log point`. That folds the inverse into the coefficient, so
/// the `point^{1/k}` the forward-input spelling formed — overflowing f32 at
/// `point ≳ 1.8e19` for `k = 1/2` — is gone. `k_node` is the exponent node reused
/// inside `abs`, `k` its value. Shared by [`derive_pow`] and the registry's `sqrt`
/// entry.
fn pow_logvol_out(m: &mut Module, k_node: NodeId, k: f64, point: NodeId) -> NodeId {
    let abs_k = graph::call(m, BuiltinId::Abs, &[k_node]);
    let log_abs_k = graph::call(m, BuiltinId::Log, &[abs_k]);
    let coeff = m.alloc(Node::Lit(Scalar::Real((k - 1.0) / k)));
    let logx = graph::call(m, BuiltinId::Log, &[point]);
    let term = graph::call(m, BuiltinId::Mul, &[coeff, logx]);
    graph::call(m, BuiltinId::Add, &[log_abs_k, term])
}

/// Derive `(f_inv, logvol)` for a matrix-vector affine forward body
/// `mu + L * x` (plain `add`) or `mu .+ L * x` (`broadcast(add, …)`) over a
/// VECTOR variate — the MvNormal construction (§06 case 1; §08
/// `MvNormal(mu, cov)` ≡ `pushfwd(fn(mu + lower_cholesky(cov) * _), iid(Normal(0,1), n))`).
///
/// * **`f_inv(y) = linsolve(L, y − mu)`** — solve `L x = y − mu` for the preimage
///   `x = L⁻¹(y − mu)` (spec §07 `linsolve`: square `A`, vector `b`; `inv(L)` is
///   avoided in favour of the direct solve).
/// * **`logvol = logabsdet(L)`** — the FORWARD log-volume `log|det J_f| =
///   log|det L|`, CONSTANT in the variate (a linear map has constant Jacobian `L`;
///   spec §07 `logabsdet(A) = log|det A|`, square matrix → real scalar). Emitted as
///   a lambda that IGNORES its argument, so the point it is applied at cannot
///   matter: the caller applies a synthesised logvol at the QUERY point
///   ([`Bijection`]), and `logvol(v)` β-reduces to the same constant `logvol(f_inv(v))`
///   would have.
///
/// MvNormal cross-check (Σ = L Lᵀ): the caller emits `logdensityof(iid N(0,1),
/// f_inv(v)) − logvol(v)` (§06 → "Engine contract for `pushfwd` density
/// evaluation", whose change-of-variables formula subtracts the forward log-volume;
/// its own spelling evaluates that at the preimage, which for a constant is the
/// same number) =
/// `−n/2·log 2π − ½‖L⁻¹(v−mu)‖² − log|det L|`. With `‖L⁻¹u‖² = uᵀ(LLᵀ)⁻¹u =
/// uᵀΣ⁻¹u` and `log|det L| = ½·log|det Σ|`, this is exactly
/// `log N(v; mu, Σ)` — the standard-normal inner density plus `−logabsdet(L)`
/// reproduces both the quadratic form AND the `−½log|det Σ|` normaliser. A
/// wrong/absent log-det would be a silently wrong density; `logabsdet(L)`
/// (neither doubled nor halved) is the correct forward log-volume.
///
/// * `Ok(Some(_))` — a recognised, invertible matrix-affine map.
/// * `Ok(None)` — `body` is not an `add`/`broadcast(add, …)` of a shift and a
///   `mul(L, x)` (the caller refuses).
/// * `Err(_)` — recognised-but-non-invertible (refuse): the shift `mu` or the
///   matrix `L` REFERENCES the input placeholder (a coupled/nonlinear map whose
///   Jacobian is not the constant `L`), or `L` is a CONFIRMED non-square matrix
///   (`linsolve`/`logabsdet` need a square matrix).
fn derive_matrix_affine(
    m: &mut Module,
    body: NodeId,
    ph: Symbol,
) -> Result<Option<Bijection>, RefuseError> {
    // All structural reads (immutable) BEFORE the mutable f_inv/logvol builds.
    let Some((a, b)) = affine_add_operands(m, body) else {
        return Ok(None);
    };
    // Identify the linear term `mul(L, x)` (matrix first, placeholder second) and
    // take the OTHER summand as the shift `mu`.
    let (mu, l) = if let Some(l) = matrix_times_ph(m, b, ph) {
        (a, l)
    } else if let Some(l) = matrix_times_ph(m, a, ph) {
        (b, l)
    } else {
        return Ok(None);
    };
    // A scalar `L` is a scalar-scaled affine map ([`derive_array_affine`]).
    if matches!(m.type_of(l), Some(Type::Scalar(_))) || literal_real(m, l).is_some() {
        return Ok(None);
    }
    // Coupled/nonlinear guard: a fixed matrix-affine map has `mu` and `L`
    // independent of the input. If either references the placeholder, the
    // forward Jacobian is not the constant `L` — refuse rather than emit a
    // wrong `logabsdet(L)`.
    if refs_placeholder(m, mu, ph) || refs_placeholder(m, l, ph) {
        return Err(refuse(
            body,
            m,
            "coupled/nonlinear multivariate forward map (the shift or matrix depends on the \
             input) is not a fixed matrix-affine map — refuse rather than mislower",
        ));
    }
    // Non-square guard: `linsolve`/`logabsdet` require a square `L` (§07). Only a
    // CONFIRMED non-square matrix refuses; unknown/dynamic dims are the standard
    // (square-by-construction) MvNormal factor and are not over-refused.
    if matrix_confirmed_non_square(m, l) {
        return Err(refuse(
            body,
            m,
            "matrix factor L is not square (linsolve/logabsdet need a square matrix) — \
             refuse rather than mislower",
        ));
    }
    check_literal_matrix(m, l)?;
    // f_inv(y) = linsolve(L, sub(y, mu)) — solve L x = y − mu.
    let f_inv = lambda(m, |m, y| {
        let diff = graph::call(m, BuiltinId::Sub, &[y, mu]);
        graph::call(m, BuiltinId::Linsolve, &[l, diff])
    });
    // logvol(_) = logabsdet(L) — constant; the argument is ignored.
    let logvol = lambda(m, |m, _y| graph::call(m, BuiltinId::Logabsdet, &[l]));
    Ok(Some(Bijection { f_inv, logvol }))
}

// A scalar times the identity scales each free coordinate. A permutation
// preserves the coordinate volume of a simplex or a zero-sum vector.
pub(crate) fn identity_scale(m: &mut Module, scale: NodeId, domain: &Type) -> Option<NodeId> {
    let n = static_vector_len(domain)?;
    let scale = resolve_ref(m, scale).0;
    let eye = |x| {
        graph::expect_call(m, resolve_ref(m, x).0, BuiltinId::Eye)
            .and_then(|c| c.args.first())
            .is_some_and(
                |&n0| matches!(m.node(resolve_ref(m,n0).0),Node::Lit(Scalar::Int(k)) if *k==n),
            )
    };
    if eye(scale) {
        return Some(real_lit(m, 1.0));
    }
    if let Some(rows) = graph::expect_call(m, scale, BuiltinId::Rowstack) {
        let rows = graph::expect_call(m, resolve_ref(m, *rows.args.first()?).0, BuiltinId::Vector)?;
        if rows.args.len() != n as usize {
            return None;
        }
        let mut common = None;
        for (i, &id) in rows.args.iter().enumerate() {
            let row = graph::expect_call(m, resolve_ref(m, id).0, BuiltinId::Vector)?;
            if row.args.len() != n as usize {
                return None;
            }
            for (j, &entry) in row.args.iter().enumerate() {
                if i == j {
                    if common.is_some_and(|c| !m.structural_eq(c, entry)) {
                        return None;
                    }
                    common = Some(entry);
                } else if signed_literal(m, entry) != Some(0.0) {
                    return None;
                }
            }
        }
        return common;
    }
    let (a, b) = if let Some(c) = graph::expect_call(m, scale, BuiltinId::Broadcast) {
        let [op, a, b] = *c.args else { return None };
        if !is_const_named(m, op, BuiltinId::Mul) {
            return None;
        }
        (a, b)
    } else {
        let [a, b] = *graph::expect_call(m, scale, BuiltinId::Mul)?.args else {
            return None;
        };
        (a, b)
    };
    let factor = if eye(a) {
        b
    } else if eye(b) {
        a
    } else {
        return None;
    };
    (matches!(m.node(resolve_ref(m, factor).0), Node::Lit(_))
        || matches!(m.type_of(factor), Some(Type::Scalar(_))))
    .then_some(factor)
}

fn permutation_invariant(m: &Module, base: NodeId) -> bool {
    let base = resolve_ref(m, base).0;
    let Node::Call(call) = m.node(base) else {
        return false;
    };
    match call.head {
        CallHead::Builtin(BuiltinId::Locscale)
            if matches!(m.type_of(call.args[2]), Some(Type::Scalar(_))) =>
        {
            permutation_invariant(m, call.args[0])
        }
        CallHead::Builtin(
            BuiltinId::Normalize | BuiltinId::Truncate | BuiltinId::Lawof | BuiltinId::Draw,
        ) => permutation_invariant(m, call.args[0]),
        CallHead::Builtin(
            BuiltinId::Weighted | BuiltinId::Logweighted | BuiltinId::Bayesupdate | BuiltinId::Tilt,
        ) => permutation_invariant(m, call.args[1]),
        CallHead::Builtin(BuiltinId::Dist(_) | BuiltinId::Lebesgue) => matches!(
            m.valueset_of(base),
            Some(ValueSet::StdSimplex(_) | ValueSet::ZeroSum(_))
        ),
        _ => false,
    }
}

// A literal matrix needs a nonzero pivot in each column. Test the
// matrix, since a zero entry alone says nothing about invertibility.
fn check_literal_matrix(m: &Module, scale: NodeId) -> Result<(), RefuseError> {
    let Some(c) = graph::expect_call(m, resolve_ref(m, scale).0, BuiltinId::Rowstack) else {
        return Ok(());
    };
    let Some(rows) = c
        .args
        .first()
        .and_then(|&v| graph::expect_call(m, resolve_ref(m, v).0, BuiltinId::Vector))
    else {
        return Ok(());
    };
    let n = rows.args.len();
    let mut a = Vec::new();
    for &arg in &rows.args {
        let Some(row) = graph::expect_call(m, resolve_ref(m, arg).0, BuiltinId::Vector) else {
            return Ok(());
        };
        let Some(values) = row
            .args
            .iter()
            .map(|&v| signed_literal(m, v))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(());
        };
        if values.len() != n {
            return Ok(());
        }
        a.push(values);
    }
    for i in 0..n {
        let Some(p) = (i..n).max_by(|&j, &k| a[j][i].abs().total_cmp(&a[k][i].abs())) else {
            break;
        };
        a.swap(p, i);
        if a[i][i] == 0. || !a[i][i].is_finite() {
            return Err(refuse(
                scale,
                m,
                "unsupported affine inverse: singular matrix or unresolved pivot",
            ));
        }
        let (top, rest) = a.split_at_mut(i + 1);
        for row in rest {
            let ratio = row[i] / top[i][i];
            for j in i + 1..n {
                row[j] -= ratio * top[i][j];
            }
        }
    }
    Ok(())
}

fn permutation(m: &Module, scale: NodeId, domain: &Type) -> bool {
    let Some(c) = graph::expect_call(m, resolve_ref(m, scale).0, BuiltinId::Rowstack) else {
        return false;
    };
    let Some(rows) = c
        .args
        .first()
        .and_then(|&arg| graph::expect_call(m, resolve_ref(m, arg).0, BuiltinId::Vector))
    else {
        return false;
    };
    let n = rows.args.len();
    if Some(n as i64) != static_vector_len(domain) {
        return false;
    }
    let mut used = vec![false; n];
    for &arg in &rows.args {
        let Some(row) = graph::expect_call(m, resolve_ref(m, arg).0, BuiltinId::Vector) else {
            return false;
        };
        if row.args.len() != n {
            return false;
        }
        let mut found = false;
        for (i, &entry) in row.args.iter().enumerate() {
            match signed_literal(m, entry) {
                Some(0.0) => {}
                Some(1.0) if !found && !used[i] => {
                    used[i] = true;
                    found = true
                }
                _ => return false,
            }
        }
        if !found {
            return false;
        }
    }
    true
}

/// Derive the change-of-variables for `locscale(m, shift, scale)` — the
/// affine (location-scale) pushforward `pushfwd(x -> scale * x + shift, m)`
/// (spec §06 line 369/402). Rather than materialise the forward node and
/// re-recognise it, we emit `(f_inv, logvol)` directly, which reuses the exact
/// two affine forms [`derive_chain`] (scalar) and [`derive_matrix_affine`]
/// (matrix) synthesise — but WITHOUT their forward-recognition literal
/// constraints, so a SYMBOLIC `shift`/`scale` (a model parameter) lowers too.
///
/// The scalar-vs-matrix split is keyed on `m`'s variate `domain` (mirroring
/// [`derive_bijection`]'s own dispatch), so it stays consistent with the
/// pushfwd path:
///
/// * **Scalar variate** — `f_inv(y) = (y − shift) / scale`, `logvol =
///   log|scale|` (constant; a scalar affine map's forward derivative is
///   `scale`). Cross-check: `locscale(Normal(0,1), s, c)` emits
///   `logdensityof(Normal(0,1), (y−s)/c) − log|c|` = `log N(y; s, c)`.
/// * **Vector variate, scalar scale** — the uniform affine map of the chart rule
///   ([`uniform_affine_bijection`]): `f_inv(y) = (y .- shift) ./ scale`, `logvol =
///   (n − deficit)·log|scale|`, where `deficit` is the dimensions the base's support
///   lacks (0 off a `stdsimplex`/`zerosum` support). The same emission as the
///   written map `scale .* x .+ shift` over that support.
/// * **Vector variate, matrix scale** — the MvNormal Cholesky case: `scale` must be a square
///   matrix `L`, `f_inv(y) = linsolve(L, y − shift)`, `logvol = logabsdet(L)`
///   (constant; §07). Identical emission to [`derive_matrix_affine`].
///
/// Refuse (never mislower) when: the base variate domain is neither confirmed
/// scalar nor a vector; a vector variate is paired with a `scale` that is neither
/// a scalar nor a matrix; a fixed scalar `scale` over a vector is zero;
/// the matrix `scale` is a CONFIRMED non-square matrix; a vector variate is paired
/// with a `shift` of CONFIRMED disagreeing shape ([`shift_confirmed_shape_mismatch`]);
/// or a scalar variate is paired with a CONFIRMED non-scalar `shift` or `scale`. The
/// last two are the two halves of §06's requirement that `shift` and `scale` be
/// "value-compatible with the variate of `m`", and they are different tests: over a
/// SCALAR variate anything non-scalar is wrong, while over a VECTOR variate a vector
/// `shift` is what is right and only a differing shape is wrong. A literal-zero scalar
/// `scale` (a non-injective collapse) also refuses, matching [`classify`]'s
/// affine-`mul` guard.
///
/// `shift` and `scale` are the raw `locscale` argument nodes; they are shared
/// (not cloned) into the emitted callables, exactly as [`derive_matrix_affine`]
/// shares `mu`/`L`.
pub(crate) fn derive_locscale(
    m: &mut Module,
    node: NodeId,
    shift: NodeId,
    scale: NodeId,
    domain: &Type,
    deficit: u64,
) -> Result<Bijection, RefuseError> {
    if deficit > 0 && domain_is_matrix(domain) && matches!(m.type_of(scale), Some(Type::Scalar(_)))
    {
        if m.type_of(shift) != Some(domain) {
            return Err(refuse(shift, m, "matrix shift must have the variate shape"));
        }
        let steps = [
            flatppl_infer::AffineStep::Add(shift),
            flatppl_infer::AffineStep::Mul(scale),
        ];
        refuse_zero_scale_step(m, &steps)?;
        return Ok(uniform_affine_bijection(m, &steps, domain, deficit));
    }
    if domain_is_vector(domain) {
        // §07 `mul` scales every cell by a scalar, so a scalar scale is the uniform
        // affine map of the chart rule. Otherwise the MvNormal construction: a square
        // matrix L.
        let scale = if deficit > 0 {
            identity_scale(m, scale, domain).unwrap_or(scale)
        } else {
            scale
        };
        let scalar_scale = matches!(m.node(resolve_ref(m, scale).0), Node::Lit(_))
            || matches!(m.type_of(scale), Some(Type::Scalar(_)));
        if !scalar_scale
            && deficit > 0
            && !(deficit == 1
                && permutation(m, scale, domain)
                && graph::expect_call(m, node, BuiltinId::Locscale)
                    .and_then(|c| c.args.first())
                    .is_some_and(|&base| permutation_invariant(m, base)))
        {
            return Err(refuse_lower_dimensional(node, m));
        }
        if !scalar_scale && !type_is_matrix(m, scale) {
            return Err(refuse(
                scale,
                m,
                "locscale over a vector variate requires a scalar or a square matrix scale — \
                 refuse rather than mislower",
            ));
        }
        if !scalar_scale && matrix_confirmed_non_square(m, scale) {
            return Err(refuse(
                scale,
                m,
                "locscale matrix scale is not square (linsolve/logabsdet need a square matrix) — \
                 refuse rather than mislower",
            ));
        }
        // The `shift` half of §06's value-compatibility requirement, mirroring the scalar
        // branch below. `sub(y, shift)` puts `shift` against the VECTOR variate, and §07
        // "Operator-equivalent functions" gives `sub` the domain "scalars or arrays of same
        // shape (real or complex)" — so a scalar `shift`, or a vector of a different length,
        // is outside it. Unlike the scalar branch this cannot be a non-scalar test: a vector
        // shift of the WRONG LENGTH is equally invalid, so the check is shape AGREEMENT
        // against the variate domain.
        if let Some(what) = shift_confirmed_shape_mismatch(m, shift, domain) {
            return Err(refuse(
                shift,
                m,
                &format!(
                    "locscale over a vector variate requires a `shift` of the SAME shape as the \
                     variate, and this one is {what} — §06 requires `shift` and `scale` to be \
                     value-compatible with the variate of `m`, and §07 gives `sub` the domain \
                     \"scalars or arrays of same shape\", so `y − shift` has no meaning here. \
                     Refuse rather than mislower"
                ),
            ));
        }
        if scalar_scale {
            // x ↦ scale·x + shift, outermost step first: (cells − deficit)·log|scale|.
            let steps = [
                flatppl_infer::AffineStep::Add(shift),
                flatppl_infer::AffineStep::Mul(scale),
            ];
            refuse_zero_scale_step(m, &steps)?;
            return Ok(uniform_affine_bijection(m, &steps, domain, deficit));
        }
        check_literal_matrix(m, scale)?;
        // f_inv(y) = linsolve(scale, y − shift); logvol(_) = logabsdet(scale).
        let f_inv = lambda(m, |m, y| {
            let diff = graph::call(m, BuiltinId::Sub, &[y, shift]);
            graph::call(m, BuiltinId::Linsolve, &[scale, diff])
        });
        let logvol = lambda(m, |m, _y| {
            if deficit > 0 {
                real_lit(m, 0.0)
            } else {
                graph::call(m, BuiltinId::Logabsdet, &[scale])
            }
        });
        return Ok(Bijection { f_inv, logvol });
    }
    if matches!(domain, Type::Scalar(_)) {
        // Scalar affine. §06 `locscale`: "`shift` and `scale` must be value-compatible
        // with the variate of `m`", so any CONFIRMED non-scalar `shift` or `scale` is
        // variate-incompatible here — refuse. `type_is_matrix` alone let a VECTOR through,
        // and the emitted `divide(y − shift, scale)` then had a vector DIVISOR, outside
        // §07 `divide`'s "scalars, array-scalar, transposed-vector–scalar (real or complex)"
        // domain (flatppl-design#77, pending owner review), with a vector `log|scale|` for a
        // log-volume that has to be a scalar. #77 widens the DIVIDEND to any rank and leaves
        // the divisor scalar in every form, so it does not rescue this site — the narrower
        // #75 row it supersedes refused it for the same reason.
        for (name, arg) in [("shift", shift), ("scale", scale)] {
            if let Some(kind) = crate::density::confirmed_non_scalar(m, arg) {
                return Err(refuse(
                    arg,
                    m,
                    &format!(
                        "locscale over a scalar variate requires a scalar {name}, and this one is \
                         {} — §06 requires `shift` and `scale` to be value-compatible with the \
                         variate of `m`, and the affine map onto a higher-dimensional variate has \
                         no density w.r.t. that variate's reference measure. For a general \
                         matrix-vector affine map use `pushfwd` directly (§06) — refuse rather \
                         than mislower",
                        kind.article_noun(),
                    ),
                ));
            }
        }
        // A literal-zero scale collapses the forward map to the constant `shift`
        // (not injective) and makes `log|scale| = −∞`; refuse (mirrors the
        // affine-`mul` literal-zero guard in `classify`). A symbolic scale is
        // trusted (as the matrix branch trusts `det L ≠ 0`).
        if literal_real(m, scale) == Some(0.0) {
            return Err(refuse(
                scale,
                m,
                "locscale with a literal-zero scale is not an injective affine map — refuse",
            ));
        }
        // f_inv(y) = (y − shift) / scale; logvol(_) = log|scale|.
        let f_inv = lambda(m, |m, y| {
            let diff = graph::call(m, BuiltinId::Sub, &[y, shift]);
            graph::call(m, BuiltinId::Divide, &[diff, scale])
        });
        let logvol = lambda(m, |m, _y| {
            let abss = graph::call(m, BuiltinId::Abs, &[scale]);
            graph::call(m, BuiltinId::Log, &[abss])
        });
        return Ok(Bijection { f_inv, logvol });
    }
    Err(refuse(
        scale,
        m,
        "locscale base measure variate domain is not confirmed scalar or vector — refuse rather \
         than guess the affine form",
    ))
}

/// Is `id`'s inferred type a MATRIX — a flat rank-2 array `Array{shape:[r, c]}`
/// or a nested vec-of-vec `Array{shape:[r], elem: Array}`? (Recognises the same
/// two representations as [`matrix_confirmed_non_square`].) A vector
/// (`Array{shape:[n], elem: Scalar}`) or scalar is NOT a matrix; an unresolved
/// type is conservatively NOT a matrix (so a vector-variate `locscale` with an
/// untyped `scale` refuses rather than assumes a matrix).
fn type_is_matrix(m: &Module, id: NodeId) -> bool {
    match m.type_of(id) {
        Some(Type::Array { shape, .. }) if shape.len() == 2 => true,
        Some(Type::Array { shape, elem }) if shape.len() == 1 => {
            matches!(elem.as_ref(), Type::Array { .. })
        }
        _ => false,
    }
}

/// Derive `(f_inv, logvol)` for a multivariate ELEMENTWISE unary forward body
/// `broadcast(g, x)` over a VECTOR variate — a single scalar-invertible `g`
/// applied to EVERY cell of `x` (spec §06 case 1, the user-requested elementwise
/// extension). The forward Jacobian is DIAGONAL (`J_f = diag(g'(x₁), …, g'(xₙ))`),
/// so its log-det is the SUM of the per-cell scalar forward log-derivatives:
///
/// * **`f_inv(y) = broadcast(g_inv, y)`** — apply `g`'s scalar inverse cell-wise.
/// * **`logvol(y) = sum(broadcast(g_logvol, y))`** — `log|det J_f| =
///   Σᵢ log|g'(g⁻¹(yᵢ))|` in the QUERY point (§07 `sum` reduces a real vector to a
///   scalar; `broadcast` lifts the scalar `g_logvol` over the cells).
///
/// `(g_inv, g_logvol)` are obtained by RECURSING [`derive_bijection`] on the
/// scalar operator `g` over the vector's ELEMENT `domain` — `g` then takes the
/// bare-builtin / scalar-chain path (a scalar domain is not a vector, so the
/// recursion never re-enters this arm), reusing every scalar inversion verbatim.
/// `g_logvol` therefore arrives already composed with `g⁻¹`.
///
/// LogNormal-vector cross-check: for `g = exp` over an n-vector of iid `N(0,1)`,
/// `g_inv = log` and `g_logvol = y -> log y` (`log|d/dx eˣ| = x` at `x = log y`).
/// The caller emits `logdensityof(iid N(0,1), broadcast(log, v)) −
/// sum(broadcast(y -> log y, v))` = `Σᵢ [logN(0,1)(log vᵢ) − log vᵢ]` — exactly n
/// independent LogNormals (the standard-normal density at `log vᵢ` minus the
/// per-cell `log vᵢ` change-of-variables term, summed by the diagonal log-det).
/// The volume reduction reads `v` itself, so `broadcast(log, …)` appears once in
/// the emission rather than nested inside the sum as well. A logvol that failed to
/// `sum` (a vector, not the scalar log-det) or read the wrong point would be a
/// silently wrong density.
///
/// * `Ok(Some(_))` — `body` is `broadcast(g, x)` with `x` the bare input
///   placeholder and `g` scalar-invertible.
/// * `Ok(None)` — the arm does not apply (not a `broadcast`, a keyword-arg
///   broadcast, a single operand that is not the bare placeholder, or `g` is not a
///   recognised scalar map): the caller refuses via the vector guard.
/// * `Err(_)` — a COUPLED broadcast mixing TWO OR MORE variate slots
///   (`broadcast(add, x, x)`, `broadcast(mul, x, x)`) whose Jacobian is not diagonal
///   in the single-variate sense (refuse); or a recognised-but-non-invertible
///   scalar `g` (the recursion's refuse, propagated).
fn derive_elementwise(
    m: &mut Module,
    body: NodeId,
    ph: Symbol,
    elem_domain: &Type,
    elem_support: &ValueSet,
    free: Option<i64>,
) -> Result<Option<Bijection>, RefuseError> {
    // Structural read (immutable) BEFORE the recursion / mutable builds. Only the
    // pure positional `broadcast(g, operand…)` form is this arm; a keyword data-arg
    // or a headless broadcast is not the recognised elementwise shape.
    let operands: Vec<NodeId> = {
        let Some(c) = graph::expect_call(m, body, BuiltinId::Broadcast) else {
            return Ok(None); // not a broadcast — this arm does not apply
        };
        if !c.named.is_empty() || c.args.is_empty() {
            return Ok(None);
        }
        c.args.to_vec()
    };
    let g = operands[0];
    let data = &operands[1..];
    // Coupled map: the input feeds two OR MORE distinct broadcast operand slots
    // (`broadcast(add, x, x)` = x .+ x, `broadcast(mul, x, x)` = x .* x). Such a map
    // is not a single-input elementwise unary — its Jacobian is not diagonal in the
    // single-variate sense (a slot-coupling / squaring) — so refuse rather than
    // synthesize a wrong per-cell diagonal log-det.
    let variate_slots = data.iter().filter(|&&a| refs_placeholder(m, a, ph)).count();
    if variate_slots >= 2 {
        return Err(refuse(
            body,
            m,
            "coupled multivariate broadcast (the input feeds two or more operand slots, \
             e.g. broadcast(add, x, x) / broadcast(mul, x, x)) is not a single-input \
             elementwise unary map with a diagonal Jacobian — refuse rather than mislower",
        ));
    }
    // The recognised shapes are `broadcast(g, x)` and `broadcast(pow, x, k)`, with
    // `x` the bare input placeholder. Anything else (a non-placeholder operand such
    // as `broadcast(exp, add(x, 1.0))`, or a lone constant) is not this arm —
    // Ok(None), the caller refuses.
    // `x .^ [1, 3]` is a per-cell exponent: a different power in each cell, which
    // no single cell map describes.
    if let [g, data, k] = operands[..]
        && is_const_named(m, g, BuiltinId::Pow)
        && is_placeholder_ref(m, data, ph)
        && matches!(m.type_of(k), Some(Type::Array { .. }))
    {
        return Err(refuse(
            body,
            m,
            "x .^ k over a vector is recognised here only with one scalar exponent for every \
             cell, and this exponent is an array; wrap the map in bijection(f, f_inv, logvol)",
        ));
    }
    let Some(cell) = elementwise_cell(m, body, ph) else {
        return Ok(None);
    };
    // Recurse on the scalar per-cell map over the vector's element domain +
    // element support (the per-cell scalar support the domain guard reads for a
    // `log`/`pow` cell op). `None` → arm does not apply; `Err` → propagate (a
    // recognised-but-non-invertible `g`). A synthesised `pow` cell has no source
    // location, so its refusal points at the broadcast.
    let g_bij =
        derive_bijection(m, cell, elem_domain, elem_support, Carrier::Full).map_err(|mut e| {
            if cell != g {
                e.node = body;
                e.construct = name_construct(m, body);
            }
            e
        })?;
    let Some(g_bij) = g_bij else {
        return Ok(None);
    };
    Ok(Some(wrap_elementwise(m, &g_bij, free)))
}

/// The scalar map an elementwise forward body applies to every cell: `g` for
/// `broadcast(g, x)`, and `y -> pow(y, k)` for `broadcast(pow, x, k)` (`x .^ k`),
/// whose exponent does not read the input and so is the same in every cell. The
/// derivation and the image gate both read the cell map here, so they agree.
fn elementwise_cell(m: &mut Module, body: NodeId, ph: Symbol) -> Option<NodeId> {
    let args = {
        let c = graph::expect_call(m, body, BuiltinId::Broadcast)?;
        if !c.named.is_empty() {
            return None;
        }
        c.args.to_vec()
    };
    match args[..] {
        [g, data] => is_placeholder_ref(m, data, ph).then_some(g),
        [g, data, k]
            if is_const_named(m, g, BuiltinId::Pow)
                && is_placeholder_ref(m, data, ph)
                && !refs_placeholder(m, k, ph) =>
        {
            Some(lambda(m, |m, y| graph::call(m, BuiltinId::Pow, &[y, k])))
        }
        _ => None,
    }
}

/// The element type of a vector (1-D array) `domain` — the SCALAR domain a
/// `broadcast(g, x)`'s per-cell operator `g` acts on (recursed into by
/// [`derive_elementwise`]). Falls back to `Any` for a non-array domain
/// (unreachable here — guarded by [`domain_is_vector`]).
fn vector_elem_domain(domain: &Type) -> Type {
    match domain {
        Type::Array { elem, .. } => (**elem).clone(),
        _ => Type::Any,
    }
}

/// The per-cell SUPPORT of a vector value-set — the scalar support the
/// elementwise operator `g` acts on (`cartpow(elem, n)` → `elem`), threaded into
/// the scalar recursion's [`Domain`] guard. Conservative `Unknown` for any
/// non-power support (so a `log`/`pow` cell op over an unrefined vector base
/// refuses rather than mislowers).
fn elem_support(support: &ValueSet) -> ValueSet {
    match support {
        ValueSet::CartPow(elem, _) => (**elem).clone(),
        ValueSet::StdSimplex(_) => ValueSet::UnitInterval,
        _ => ValueSet::Unknown,
    }
}

/// The two summands of a plain `add(x, y)` or a `broadcast(add, x, y)` forward
/// body (the two pinned matrix-affine outer forms); `None` for any other head.
/// A `broadcast`'s first arg is the operator constant `(%const add)`.
fn affine_add_operands(m: &Module, body: NodeId) -> Option<(NodeId, NodeId)> {
    let Node::Call(c) = m.node(body) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    match m.resolve(sym) {
        "add" if c.args.len() == 2 => Some((c.args[0], c.args[1])),
        "broadcast" if c.args.len() == 3 && is_const_named(m, c.args[0], BuiltinId::Add) => {
            Some((c.args[1], c.args[2]))
        }
        _ => None,
    }
}

/// If `id` is `mul(L, x)` — a matrix-vector product whose SECOND operand is the
/// input placeholder `x` — return the matrix operand `L`; otherwise `None`. (The
/// pinned forward product is `L * x` = `mul(L, ph)`, matrix first.)
fn matrix_times_ph(m: &Module, id: NodeId, ph: Symbol) -> Option<NodeId> {
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    if sym != BuiltinId::Mul || c.args.len() != 2 {
        return None;
    }
    is_placeholder_ref(m, c.args[1], ph).then_some(c.args[0])
}

/// Is `id` the bare builtin-operator constant `(%const <name>)` (e.g. the `add`
/// operator passed as `broadcast`'s first argument)?
fn is_const_named(m: &Module, id: NodeId, op: BuiltinId) -> bool {
    m.const_ref(id) == Some(ConstRef::Builtin(op))
}

/// Does the subtree at `id` reference the input placeholder `(%ref %local ph)`
/// anywhere? A shift `mu` or matrix `L` that does is input-dependent — the map
/// is coupled/nonlinear, not a fixed matrix-affine map.
fn refs_placeholder(m: &Module, id: NodeId, ph: Symbol) -> bool {
    let mut stack = vec![id];
    while let Some(cur) = stack.pop() {
        if is_placeholder_ref(m, cur, ph) {
            return true;
        }
        m.for_each_child(cur, |c| stack.push(c));
    }
    false
}

/// Is `l`'s inferred type a matrix with CONFIRMED unequal static row/column
/// counts? Such an `L` is not invertible. A matrix with dynamic/unknown dims,
/// or an unresolved type, is NOT confirmed non-square (the standard MvNormal
/// factor is square by construction) and is not over-refused.
///
/// Two matrix representations are recognised:
/// * the FLAT rank-2 array `Array{shape: [rows, cols], elem: Real}` — produced
///   by `rowstack`/`colstack`/`lower_cholesky`;
/// * the NESTED vec-of-vec array `Array{shape: [rows], elem: Array{shape:
///   [cols], ..}}` — produced by a bracket-literal matrix `[[..], [..]]`
///   (mirrors how `rowstack_type`, `crates/infer/src/ops.rs`, recognises the
///   same nested shape when converting an array-of-vectors to a matrix).
fn matrix_confirmed_non_square(m: &Module, l: NodeId) -> bool {
    let Some(ty) = m.type_of(l) else {
        return false;
    };
    match ty {
        // Flat rank-2 matrix: shape = [rows, cols].
        Type::Array { shape, .. } if shape.len() == 2 => {
            matches!((shape[0], shape[1]), (Dim::Static(rows), Dim::Static(cols)) if rows != cols)
        }
        // Nested vec-of-vec matrix: outer shape = [rows], element is itself an
        // Array whose own shape = [cols].
        Type::Array { shape, elem } if shape.len() == 1 => {
            let Dim::Static(rows) = shape[0] else {
                return false;
            };
            let Type::Array { shape: inner, .. } = elem.as_ref() else {
                return false;
            };
            if inner.len() != 1 {
                return false;
            }
            matches!(inner[0], Dim::Static(cols) if rows != cols)
        }
        _ => false,
    }
}

/// How `shift`'s inferred type CONFIRMEDLY disagrees with a vector `domain`, as a noun
/// phrase for the refusal, or `None` when the two agree or the disagreement cannot be
/// proven.
///
/// The vector-branch counterpart of the scalar branch's `confirmed_non_scalar` check, and
/// deliberately a different test: there, anything non-scalar is wrong; here, a vector shift
/// is exactly what is RIGHT, and only a different shape is wrong. `sub(y, shift)` needs
/// §07's "arrays of same shape".
///
/// **Prove-it-is-wrong, not fail-closed** — the same discipline as
/// [`matrix_confirmed_non_square`] beside it. A `Dim::Dynamic` on either side, an
/// unresolved/`%deferred`/`%any` type, or an element-type this cannot compare all answer
/// `None`, so a shape that merely cannot be checked keeps the path it has today and the
/// StableHLO bare-op domain guard stays its backstop. Only a statically-decidable
/// disagreement refuses.
pub(crate) fn shift_confirmed_shape_mismatch(
    m: &Module,
    shift: NodeId,
    domain: &Type,
) -> Option<String> {
    let Type::Array {
        shape: dom_shape, ..
    } = domain
    else {
        return None;
    };
    let [dom_len] = dom_shape.as_ref() else {
        return None;
    };
    match m.type_of(shift)? {
        // A scalar against a vector variate: `sub(vector, scalar)` is outside §07's row
        // whatever the length, so this needs no static dimension to be decidable. It is the
        // case the branch was missing entirely.
        Type::Scalar(_) => Some("a scalar".to_string()),
        // §03 makes a transposed (row) vector a distinct type from a 1-D array, so an
        // orientation difference is a shape difference even at equal length.
        Type::TVector { .. } => Some("a transposed (row) vector, not a column vector".to_string()),
        Type::Array { shape, .. } if shape.len() != 1 => {
            Some(format!("an array of rank {}, not a vector", shape.len()))
        }
        Type::Array { shape, .. } => match (shape[0], *dom_len) {
            (Dim::Static(got), Dim::Static(want)) if got != want => {
                Some(format!("a vector of length {got}, not {want}"))
            }
            // Either side dynamic — not statically decidable, so not confirmed.
            _ => None,
        },
        // Records, tuples, tables, measures, unresolved types: a `shift` of one of these is
        // ill-formed for a different reason, and this guard is not the place to rule on it.
        _ => None,
    }
}

/// Is the base measure's variate domain a VECTOR — a 1-D array? The matrix-
/// affine arm applies only over a vector variate (`mu + L * x`); a scalar domain
/// takes the scalar-chain path, and a higher-rank array is not a recognised
/// matrix-affine variate here.
fn domain_is_vector(domain: &Type) -> bool {
    matches!(domain, Type::Array { shape, .. } if shape.len() == 1)
}

/// Is the base measure's variate domain a MATRIX — rank 2 or higher? Recognises
/// the same two representations as [`type_is_matrix`]: a flat rank-2+ array
/// (`Wishart`, `LKJ`: `Array{shape:[dyn, dyn]}`) and a nested array of arrays.
/// An UNRESOLVED domain is conservatively not a matrix, so the callers' existing
/// unknown-domain paths (refused later by `density::reference_measure`) are
/// unchanged.
fn domain_is_matrix(domain: &Type) -> bool {
    match domain {
        Type::Array { shape, .. } if shape.len() >= 2 => true,
        Type::Array { shape, elem } if shape.len() == 1 => {
            matches!(elem.as_ref(), Type::Array { .. })
        }
        _ => false,
    }
}

/// Recognise the surface shape of a `pushfwd`'s (ref-resolved) forward argument:
/// a bare builtin value (`Const`), or a one-input `functionof` lambda `x -> body`
/// whose boundary is exactly one `%local` placeholder.
///
/// A CLOSED reification wrapping either of those — `functionof(v -> get(v, [1]))`,
/// which has no boundary input of its own — is unwrapped first and recognised as
/// what it wraps. §04 forbids a nullary callable "as this would make them
/// equivalent to known values", so the wrapper carries no meaning the shapes below
/// need; without this the reified spelling misses the recogniser its plain spelling
/// reaches, and refuses with a bijection-annotation misdiagnosis.
/// [`crate::kernel::classify_reification`] unwraps nested wrappers to a fixpoint, so
/// no recursion is needed here.
fn recognise(m: &Module, f: NodeId) -> Recognized {
    let f = crate::kernel::resolve_closed_reification(m, f).unwrap_or(f);
    match m.node(f) {
        Node::Const(sym) => Recognized::BareConst {
            op: match m.const_ref(f) {
                Some(ConstRef::Builtin(op)) => Some(op),
                _ => None,
            },
            name: m.resolve(*sym).to_string(),
        },
        Node::Call(c) => {
            if let CallHead::Builtin(sym) = c.head
                && sym == BuiltinId::Functionof
                && c.args.len() == 1
                && let Some(Inputs::Spec(entries)) = &c.inputs
                && entries.len() == 1
                && entries[0].1.ns == RefNs::Local
            {
                return Recognized::Lambda {
                    body: c.args[0],
                    ph: entries[0].1.name,
                };
            }
            Recognized::Unrecognized
        }
        _ => Recognized::Unrecognized,
    }
}

/// If `body` is exactly `pow(<ph>, k)` — a single top-level `pow` applied to the
/// input placeholder — return its exponent node `k`; otherwise `None`.
fn single_pow(m: &Module, body: NodeId, ph: Symbol) -> Option<NodeId> {
    let Node::Call(c) = m.node(body) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    if sym != BuiltinId::Pow || c.args.len() != 2 {
        return None;
    }
    if !is_placeholder_ref(m, c.args[0], ph) {
        return None;
    }
    Some(c.args[1])
}

/// Is `id` the placeholder ref `(%ref %local <ph>)`?
fn is_placeholder_ref(m: &Module, id: NodeId, ph: Symbol) -> bool {
    matches!(m.node(id), Node::Ref(Ref { ns: RefNs::Local, name }) if *name == ph)
}

/// Is `id` a numeric literal (an affine-operand `c`)?
fn is_lit(m: &Module, id: NodeId) -> bool {
    literal_real(m, id).is_some()
}

/// Is `id` a numeric literal that is also nonzero (an affine `mul`/`divide`
/// coefficient `c`)? `c != 0.0` also rejects `-0.0` — in Rust `f64`,
/// `-0.0 == 0.0`, so a literal-zero-with-negative-sign is caught too. A
/// literal-zero scale/divisor is not a Task-1 recognised invertible affine
/// map: `mul(0.0, u)` collapses to the constant 0 (not injective) and
/// `divide(u, 0.0)` is undefined everywhere.
fn is_nonzero_coefficient(m: &Module, id: NodeId, ph: Symbol) -> bool {
    if refs_placeholder(m, id, ph) {
        return false;
    }
    // `static_real` reads a signed literal (`-3.0` is `neg(3.0)`) and a fixed binding.
    crate::density::static_real(m, id).is_some_and(|c| c != 0.0 && c.is_finite())
        || match m.valueset_of(id) {
            Some(ValueSet::PosReals | ValueSet::PosIntegers) => true,
            Some(ValueSet::Interval(lo, hi)) => *lo > 0.0 || *hi < 0.0,
            _ => false,
        }
}

/// Build a `functionof` lambda `<input_name> -> <body>` with the given boundary
/// (input name + `%local` placeholder symbol). This is the exact shape
/// [`recognise`] admits as `Recognized::Lambda`, and the shape the parser emits
/// for surface `x -> …`; the density path's record-field pushforward wrapper
/// builds its composed forward maps with it so the two `pushfwd` spellings §06
/// declares equivalent are byte-identical here.
pub(crate) fn wrap_functionof(
    m: &mut Module,
    input_name: Symbol,
    ph: Symbol,
    body: NodeId,
) -> NodeId {
    let functionof = flatppl_core::BuiltinId::Functionof;
    m.alloc(Node::Call(Call {
        head: CallHead::Builtin(functionof),
        args: vec![body].into(),
        named: Vec::<NamedArg>::new().into(),
        inputs: Some(Inputs::Spec(
            vec![(
                input_name,
                Ref {
                    ns: RefNs::Local,
                    name: ph,
                },
            )]
            .into(),
        )),
    }))
}

/// Build a single-input `functionof` lambda `x -> <body>`, spelled exactly as the
/// parser emits `x -> …` (input name `x`, placeholder `_x_`). `body(m, ph)`
/// receives the placeholder node id.
fn lambda(m: &mut Module, body: impl FnOnce(&mut Module, NodeId) -> NodeId) -> NodeId {
    let x = m.intern("x");
    let ph = m.intern("_x_");
    let ph_node = m.alloc(Node::Ref(Ref {
        ns: RefNs::Local,
        name: ph,
    }));
    let body_node = body(m, ph_node);
    wrap_functionof(m, x, ph, body_node)
}

/// A `pow` exponent §06 counts as a literal: an integer or real literal, or a
/// quotient of two (`sqrt` = `pow(_, 1/2)`), possibly negated (`_^(-1)` parses as
/// `pow(_, neg(1))`). A quotient is a real (§03), so it is never an odd integer.
fn literal_exponent(m: &Module, id: NodeId) -> Option<Scalar> {
    match m.node(id) {
        Node::Lit(lit @ (Scalar::Int(_) | Scalar::Real(_))) => Some(lit.clone()),
        Node::Call(c)
            if matches!(c.head, CallHead::Builtin(BuiltinId::Divide)) && c.args.len() == 2 =>
        {
            let num = signed_literal(m, c.args[0])?;
            let den = signed_literal(m, c.args[1])?;
            Some(Scalar::Real(num / den))
        }
        Node::Call(c)
            if matches!(c.head, CallHead::Builtin(BuiltinId::Neg)) && c.args.len() == 1 =>
        {
            match literal_exponent(m, c.args[0])? {
                Scalar::Int(i) => Some(Scalar::Int(-i)),
                Scalar::Real(x) => Some(Scalar::Real(-x)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// A numeric literal's value, possibly negated: one operand of a quotient exponent.
fn signed_literal(m: &Module, id: NodeId) -> Option<f64> {
    match m.node(id) {
        Node::Lit(_) => literal_real(m, id),
        Node::Call(c)
            if matches!(c.head, CallHead::Builtin(BuiltinId::Neg)) && c.args.len() == 1 =>
        {
            literal_real(m, c.args[0]).map(|x| -x)
        }
        _ => None,
    }
}

/// The exponent node to emit: a quotient exponent folds to its value, spelled as
/// the parser spells that decimal (a negative one under `neg`), so it emits the same
/// bytes. Any other node is kept as written.
fn folded_exponent(m: &mut Module, k_node: NodeId) -> NodeId {
    match exponent_value(m, k_node) {
        Some(k) if is_quotient(m, k_node) => {
            let magnitude = m.alloc(Node::Lit(Scalar::Real(k.abs())));
            if k < 0.0 {
                graph::call(m, BuiltinId::Neg, &[magnitude])
            } else {
                magnitude
            }
        }
        _ => k_node,
    }
}

/// Is `id` a `divide`, possibly negated?
fn is_quotient(m: &Module, id: NodeId) -> bool {
    let Node::Call(c) = m.node(id) else {
        return false;
    };
    let CallHead::Builtin(sym) = c.head else {
        return false;
    };
    match m.resolve(sym) {
        "divide" => true,
        "neg" => c.args.len() == 1 && is_quotient(m, c.args[0]),
        _ => false,
    }
}

/// A literal `pow` exponent's value.
fn exponent_value(m: &Module, id: NodeId) -> Option<f64> {
    match literal_exponent(m, id)? {
        Scalar::Int(i) => Some(i as f64),
        Scalar::Real(x) => Some(x),
        _ => None,
    }
}

/// The exponent of an odd integer power. Decided by the literal's TYPE: §06 exempts
/// odd INTEGER exponents, so `_^3.0` is a real power and keeps the domain.
fn odd_power(m: &Module, id: NodeId) -> Option<i64> {
    match literal_exponent(m, id)? {
        Scalar::Int(k) if k % 2 != 0 => Some(k),
        _ => None,
    }
}

/// The real value of a numeric literal node (`Int` widens to `Real`), or `None`.
fn literal_real(m: &Module, id: NodeId) -> Option<f64> {
    match m.node(id) {
        Node::Lit(Scalar::Real(r)) => Some(*r),
        Node::Lit(Scalar::Int(i)) => Some(*i as f64),
        _ => None,
    }
}

/// The node `½·ln(2π) = mul(0.5, log(mul(2, pi)))` — the Gaussian
/// log-normalizing constant, shared by the `probit` / `invprobit` log-volumes.
fn half_ln_two_pi(m: &mut Module) -> NodeId {
    let two = m.alloc(Node::Lit(Scalar::Real(2.0)));
    let pi_sym = m.intern("pi");
    let pi = m.alloc(Node::Const(pi_sym));
    let two_pi = graph::call(m, BuiltinId::Mul, &[two, pi]);
    let ln_2pi = graph::call(m, BuiltinId::Log, &[two_pi]);
    let half = m.alloc(Node::Lit(Scalar::Real(0.5)));
    graph::call(m, BuiltinId::Mul, &[half, ln_2pi])
}
