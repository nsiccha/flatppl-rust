//! The `base` namespace — every name FlatPPL resolves without a module binding.
//!
//! Two consumers: spec-§04 name resolution ([`is_base_name`], called from the
//! trace's bare-atom arm and from the determiniser's FlatPDL conformance scan)
//! and the lint `shadows-builtin` rule.
//!
//! [`BUILTINS`] is generated from `flatppl-grammars/keyword-lists.json`; kept in
//! sync by `crates/lint/tests/builtins_sync.rs`. It is the highlighter's word
//! list, so it is still not a superset of the `base` namespace, and
//! [`is_base_name`] adds what it omits: `catalogue.ron` carries one row the
//! keyword list does not (`in`).
//!
//! It is no longer a SUPERSET either. It used to carry the 21 §09
//! `particle-physics` members — 8 distribution constructors (`CrystalBall`,
//! `Argus`, `Voigtian`, `Landau`, `DoubleSidedCrystalBall`,
//! `RelativisticBreitWigner`, `BifurcatedNormal`, `ContinuedPoisson`) and 13
//! functions (`kallen`, `wignerd`, `blatt_weisskopf`, the `interp_*` family, …),
//! and [`is_base_name`] subtracted them again. flatppl-grammars #37 (`9e66b2f`)
//! dropped them from the keyword list, since each is reachable ONLY behind its
//! module alias and a bare occurrence is unresolvable, so they are gone from
//! here too. [`is_base_name`]'s `is_module_member` exclusion is kept as a
//! standing invariant, not because any member is in the list today.
//!
//! What the keyword list uniquely and correctly carries: the §03 set names, the
//! constants, the measure ops and structural constructs `ops.rs` types by hand,
//! and the four §06 measure constructors with no catalogue row at all — `Dirac`,
//! `Lebesgue`, `Counting`, `PoissonProcess`.

use flatppl_core::BuiltinId;
use flatppl_core::{Call, CallHead, Module, Node, NodeId};

/// Names FlatPPL treats as built-ins (functions, distributions, constants,
/// sets). A user binding with one of these names shadows the built-in.
///
/// The lint roster, synced to the grammars keyword list — **not** the `base`
/// namespace. Use [`is_base_name`] for name resolution.
pub const BUILTINS: &[&str] = &[
    "Bernoulli",
    "Beta",
    "BinnedPoissonProcess",
    "Binomial",
    "Categorical",
    "Categorical0",
    "Cauchy",
    "ChiSquared",
    "Counting",
    "Dirac",
    "Dirichlet",
    "Exponential",
    "Gamma",
    "GeneralizedNormal",
    "Geometric",
    "InverseGamma",
    "InverseWishart",
    "LKJ",
    "LKJCholesky",
    "Laplace",
    "Lebesgue",
    "LogNormal",
    "Logistic",
    "Multinomial",
    "MvNormal",
    "NegativeBinomial",
    "NegativeBinomial2",
    "Normal",
    "Pareto",
    "Poisson",
    "PoissonProcess",
    "Rayleigh",
    "StudentT",
    "Uniform",
    "VonMises",
    "Weibull",
    "Wishart",
    "abs",
    "abs2",
    "acos",
    "acosh",
    "add",
    "addaxes",
    "adjoint",
    "aggregate",
    "all",
    "anything",
    "array",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "bandedmat",
    "base",
    "bayesupdate",
    "bernstein",
    "bijection",
    "bincounts",
    "blockdiagmat",
    "boolean",
    "booleans",
    "broadcast",
    "broadcasted",
    "builtin_fromnormal",
    "builtin_fromuniform",
    "builtin_logdensityof",
    "builtin_sample",
    "builtin_tonormal",
    "builtin_touniform",
    "cartpow",
    "cartprod",
    "cat",
    "ceil",
    "checked",
    "cis",
    "col_gram",
    "colstack",
    "complex",
    "complexes",
    "conj",
    "conv",
    // Fork-only (not in flatppl-grammars yet): the support set of `LKJCholesky`.
    // `crates/lint/tests/builtins_sync.rs` lists it as a known divergence.
    "corrcholesky",
    "cos",
    "cosh",
    "cotangent",
    "cotangentset",
    "cross",
    "crosscorr",
    "cummax",
    "cummin",
    "cumprod",
    "cumsum",
    "densityof",
    "det",
    "diag",
    "diagmat",
    "disintegrate",
    "div",
    "divide",
    "draw",
    "elementof",
    "equal",
    "exp",
    "expm1",
    "external",
    "extlinspace",
    "eye",
    "false",
    "fchain",
    "fill",
    "filter",
    "fixed",
    "flatppl_compat",
    "floor",
    "fn",
    "functionof",
    "gamma",
    "ge",
    "get",
    "get0",
    "gradient",
    "gt",
    "identity",
    "ifelse",
    "iid",
    "im",
    "imag",
    "indicesof",
    "indicesof0",
    "inf",
    "integer",
    "integers",
    "interval",
    "inv",
    "inverseof",
    "invlogit",
    "invprobit",
    "isfinite",
    "isinf",
    "isnan",
    "iszero",
    "joinblocks",
    "joint",
    "joint_likelihood",
    "jointchain",
    "jvp",
    "kchain",
    "kernelof",
    "kscan",
    "ksuperpose",
    "l1norm",
    "l1unit",
    "l2norm",
    "l2unit",
    "lall",
    "land",
    "lany",
    "lawof",
    "le",
    "lengthof",
    "likelihoodof",
    "linfnorm",
    "linsolve",
    "linspace",
    "lnot",
    "load_data",
    "load_module",
    "locscale",
    "log",
    "log10",
    "log1mexp",
    "log1p",
    "log2",
    "logabsdet",
    "logaddexp",
    "logdensityof",
    "loggamma",
    "logit",
    "logsoftmax",
    "logsumexp",
    "logweighted",
    "lor",
    "lower_cholesky",
    "lt",
    "lxor",
    "markovchain",
    "max",
    "maximum",
    "mean",
    "median",
    "metricsum",
    "min",
    "minimum",
    "mod",
    "mul",
    "neg",
    "nonnegintegers",
    "nonnegreals",
    "normalize",
    "odesolve",
    "onehot",
    "ones",
    "only",
    "ordered",
    "partition",
    "pi",
    "polynomial",
    "posintegers",
    "posreals",
    "pow",
    "probit",
    "prod",
    "pushfwd",
    "qr",
    "quadform",
    "quantile",
    "rand",
    "real",
    "reals",
    "record",
    "reduce",
    "relabel",
    "restrict",
    "reverse",
    "rnginit",
    "rngstate",
    "rngstates",
    "round",
    "row_gram",
    "rowstack",
    "scan",
    "scatter",
    "scatter0",
    "selectbins",
    "self",
    "self_outer",
    "sin",
    "sinh",
    "sizeof",
    "softmax",
    "softplus",
    "sort",
    "splitblocks",
    "sqrt",
    "standard_module",
    "std",
    "stdsimplex",
    "stepwise",
    "string",
    "sub",
    "sum",
    "superpose",
    "table",
    "tan",
    "tangent",
    "tangentset",
    "tanh",
    "tile",
    "tilt",
    "totalmass",
    "trace",
    "transpose",
    "true",
    "truncate",
    "tuple",
    "unequal",
    "unitinterval",
    "untangent",
    "valuemap",
    "valueset",
    "var",
    "vector",
    "vjp",
    "weighted",
    "zeros",
    "zerosum",
];

/// True iff `name` resolves in the `base` namespace — spec §04 "Name resolution"
/// step 2, "Otherwise, it resolves to the FlatPPL built-in of that name". A name
/// that is neither a current-module binding nor a base built-in is unresolvable,
/// and §04 makes that a static error.
///
/// Bare names only. A `§09` member behind its alias is a `RefNs::Module` ref
/// resolved against the module catalogue and never reaches here.
pub fn is_base_name(name: &str) -> bool {
    let Some(id) = flatppl_core::BuiltinId::from_name(name) else {
        return false;
    };
    if id.is_intrinsic() {
        return false;
    }
    let cat = crate::catalogue::builtin();
    // A base row wins outright, so a name that is somehow BOTH a base row and a
    // §09 member keeps resolving. Nothing collides today
    // (`no_base_row_is_also_a_module_member` pins that), but the order makes the
    // §09 exclusion below unable to shadow a real builtin if one ever does.
    // `builtin_ids_match_the_base_namespace` pins the id list to `BUILTINS` and
    // the base rows. The `is_module_member` exclusion no longer subtracts
    // anything — grammars #37 dropped the 21 §09 members from the keyword list —
    // but it is what makes a bare §09 member unresolvable independently of which
    // side of the sync is stale, so it stays.
    cat.base_of(id).is_some() || !cat.is_module_member(name)
}

/// True iff `name` is a distribution constructor — base (§08) or standard-module
/// (§09).
///
/// Such a name legitimately appears BARE in emitted FlatPDL as a kernel TAG: the
/// determiniser resolves `broadcast(hepphys.ContinuedPoisson, rates)` to
/// `broadcast(builtin_logdensityof, ContinuedPoisson, …)`, dropping the module
/// qualification because both engines' registries key the constructor bare (see
/// `determinizer/tests/broadcast_golden.rs`, the histfactory
/// `hepphys.ContinuedPoisson.(…)` shape). A tag is not a variable reference —
/// every evaluator resolves it — so it is not a free name.
///
/// This is NOT a resolution rule: [`is_base_name`] still rejects a bare §09
/// constructor in source, because §09 gives it no unqualified spelling. Necessary
/// but not sufficient — a caller must ALSO check that the node is in the tag SLOT
/// ([`kernel_tag_node`]); the name alone would exempt a constructor sitting in the
/// observed-value or rngstate argument.
pub fn is_kernel_tag_name(name: &str) -> bool {
    flatppl_core::RestrictedSample::from_tag(name).is_some()
        || flatppl_core::LinkDensity::from_tag(name).is_some()
        || crate::catalogue::builtin()
            .distribution_param_names(name)
            .is_some()
}

/// True iff `name` is one of spec §03's sixteen "Predefined constants" —
/// `true`, `false`, `inf`, `pi`, `im`, and the eleven named value-sets
/// (`reals`, `posreals`, `nonnegreals`, `unitinterval`, `posintegers`,
/// `nonnegintegers`, `integers`, `booleans`, `complexes`, `rngstates`,
/// `anything`). Each is a KNOWN VALUE, never a callable: §04 "Language design"
/// states "No callables may have nullary inputs, as this would make them
/// equivalent to known values", so a predefined constant — which by
/// definition takes no inputs — can never be one. `all` and `_` are excluded
/// on purpose: §03's own note calls them "syntactic elements, not value
/// constants".
pub fn is_predefined_constant(name: &str) -> bool {
    matches!(
        name,
        "true"
            | "false"
            | "inf"
            | "pi"
            | "im"
            | "reals"
            | "posreals"
            | "nonnegreals"
            | "unitinterval"
            | "posintegers"
            | "nonnegintegers"
            | "integers"
            | "booleans"
            | "complexes"
            | "rngstates"
            | "anything"
    )
}

/// The argument INDEX carrying the kernel tag, for a call head that carries one.
///
/// Spec §07 "Measure kernel evaluation primitives" fixes each signature, and the
/// index differs between them — which is exactly why this is data and not prose.
/// `determinizer::conformance::builtin_primitive_arity` is its arity counterpart;
/// both would sit together but for the crate direction (`flatppl-determinizer`
/// depends on `flatppl-infer`, not the reverse, and name resolution needs this
/// table), so the tag table lives here and the determiniser reads it.
pub fn kernel_tag_index(name: &str) -> Option<usize> {
    match name {
        // `kernel, kernel_input, x` — §07 table rows.
        "builtin_logdensityof"
        | "builtin_touniform"
        | "builtin_fromuniform"
        | "builtin_tonormal"
        | "builtin_fromnormal" => Some(0),
        // `rngstate, kernel, kernel_input, n, m, …` — the tag is the SECOND argument.
        "builtin_sample" => Some(1),
        _ => None,
    }
}

/// The single node in `call`'s arguments that carries the kernel tag, if any.
///
/// The one place the tag SLOT is decided, shared by spec-§04 name resolution
/// (`trace::collect_kernel_tag_nodes`) and the determiniser's FlatPDL conformance
/// scan, so the two cannot disagree. Three shapes:
///
/// - a `builtin_*` primitive: [`kernel_tag_index`] positionally;
/// - the same primitive spelled with keyword arguments: the parameter is always
///   named `kernel` (§07), and `arity_check` accepts that spelling;
/// - `broadcast` / `broadcasted` over a primitive: `broadcast(P, a₀, a₁, …)` zips
///   `P` over cells, so broadcast argument `i + 1` is `P`'s argument `i`, putting
///   the tag at `1 + kernel_tag_index(P)`. This is the determiniser's emitted
///   `broadcast(builtin_logdensityof, ContinuedPoisson, broadcast(record, …), obs)`.
///
/// A plain `broadcast(K, args…)` whose head is NOT a primitive has no tag slot:
/// its head is an ordinary callable, and a bare §09 constructor there is
/// unresolvable like anywhere else. `broadcast(Poisson, rates)` is unaffected
/// because `Poisson` is a base name.
pub fn kernel_tag_node(m: &Module, call: &Call) -> Option<NodeId> {
    let CallHead::Builtin(op) = call.head else {
        return None;
    };
    let name = m.resolve(op);
    if let Some(i) = kernel_tag_index(name) {
        let tag = call
            .named
            .iter()
            .find(|na| m.resolve(na.name) == "kernel")
            .map(|na| na.value)
            .or_else(|| call.args.get(i).copied())?;
        return match m.node(tag) {
            Node::Call(wrapper)
                if matches!(wrapper.head, CallHead::Builtin(BuiltinId::Broadcasted))
                    && wrapper.args.len() == 1 =>
            {
                Some(wrapper.args[0])
            }
            _ => Some(tag),
        };
    }
    if name == "broadcast" || name == "broadcasted" {
        let head = *call.args.first()?;
        if let Node::Const(p) = m.node(head) {
            let i = kernel_tag_index(m.resolve(*p))?;
            return call.args.get(i + 1).copied();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `is_base_name` reaches `BUILTINS` by `binary_search`. Pinned here rather
    /// than only in `crates/lint/tests/builtins_sync.rs`, whose sibling-repo
    /// guard is skipped in a git worktree (see that file).
    #[test]
    fn builtins_are_sorted_and_unique() {
        assert!(
            BUILTINS.windows(2).all(|w| w[0] < w[1]),
            "BUILTINS must be strictly sorted for binary_search"
        );
    }

    /// The §09 exclusion in `is_base_name` is subtractive, so it would silently
    /// remove a real builtin if a base row and a module member ever shared a
    /// name. They do not; the base-row-first order handles it if they ever do.
    #[test]
    fn no_base_row_is_also_a_module_member() {
        let cat = crate::catalogue::builtin();
        let both: Vec<&str> = cat
            .base_names()
            .filter(|n| cat.is_module_member(n))
            .collect();
        assert!(
            both.is_empty(),
            "a base row that is also a §09 member needs the ordering argument re-checked: {both:?}"
        );
    }

    /// Spec §09: a standard-module member is reachable only behind its alias, so
    /// a bare occurrence is not in the `base` namespace.
    #[test]
    fn bare_module_members_are_not_base_names() {
        for name in [
            "kallen",
            "wignerd",
            "blatt_weisskopf",
            "interp_pwlin",
            "CrystalBall",
            "Argus",
            "Voigtian",
            "Landau",
        ] {
            assert!(
                !is_base_name(name),
                "`{name}` is a §09 member and must not resolve bare"
            );
        }
    }

    /// The four §06 measure constructors with no catalogue row of any kind still
    /// resolve — they are base builtins the keyword list is the only record of.
    #[test]
    fn rowless_base_distributions_are_base_names() {
        for name in ["Dirac", "Lebesgue", "Counting", "PoissonProcess"] {
            assert!(is_base_name(name), "`{name}` is a §06 measure constructor");
        }
    }

    /// The one `catalogue.ron` row the keyword list omits. `in` is an operator the
    /// grammars handle structurally, so it is a deliberate keyword-list exclusion
    /// (`check-spec-keywords.py` `INTENTIONAL_EXCLUSIONS`) rather than a lag.
    #[test]
    fn catalogue_only_rows_are_base_names() {
        assert!(is_base_name("in"), "`in` has a catalogue.ron row");
    }

    /// Every built-in id outside the compiler intrinsics is a keyword-list name
    /// or a base row, and every such name has an id.
    #[test]
    fn builtin_ids_match_the_base_namespace() {
        use std::collections::BTreeSet;
        let cat = crate::catalogue::builtin();
        let ids: BTreeSet<&str> = flatppl_core::BuiltinId::all()
            .filter(|id| !id.is_intrinsic())
            .map(|id| id.name())
            .collect();
        let names: BTreeSet<&str> = BUILTINS.iter().copied().chain(cat.base_names()).collect();
        assert_eq!(
            ids, names,
            "BuiltinId must list exactly BUILTINS and the base rows"
        );
    }

    /// `DistId` lists exactly the `Distribution` rows of `catalogue.ron`.
    #[test]
    fn dist_ids_match_the_distribution_rows() {
        use std::collections::BTreeSet;
        let cat = crate::catalogue::builtin();
        let ids: BTreeSet<&str> = flatppl_core::DistId::ALL.iter().map(|d| d.name()).collect();
        let rows: BTreeSet<&str> = cat
            .base
            .iter()
            .filter(|row| matches!(row.sig, crate::catalogue::Sig::Distribution { .. }))
            .map(|row| row.name.as_str())
            .collect();
        assert_eq!(ids, rows);
    }

    /// `MemberId` lists exactly the bindings of the built-in standard modules.
    #[test]
    fn member_ids_match_the_module_catalogues() {
        use std::collections::BTreeSet;
        let cat = crate::catalogue::builtin();
        let ids: BTreeSet<(&str, &str, &str)> = flatppl_core::MemberId::all()
            .map(|m| (m.module().name(), m.module().version(), m.member()))
            .collect();
        let rows: BTreeSet<(&str, &str, &str)> = cat
            .modules
            .iter()
            .flat_map(|m| {
                m.bindings
                    .iter()
                    .map(|b| (m.name.as_str(), m.version.as_str(), b.name.as_str()))
            })
            .collect();
        assert_eq!(ids, rows);
    }

    /// `length` was superseded by `lengthof` and its row is gone, so the name no
    /// longer resolves bare. `lengthof` is the §07 spelling and still does.
    #[test]
    fn the_superseded_length_name_no_longer_resolves() {
        assert!(
            !is_base_name("length"),
            "`length` has no row and no §07 entry"
        );
        assert!(is_base_name("lengthof"), "`lengthof` is the §07 spelling");
    }
}
