//! Type, shape, and phase inference for [`flatppl_core`] modules.
//!
//! The **type-domain trace** (engine-concepts §17): a memoised walk of the IR
//! in dependency order, dispatching each call to a per-op rule and filling the
//! module's type/phase side-tables. Inference is **structure-preserving** —
//! it reads and annotates, never rewrites ("resolve, don't rewrite",
//! engine-concepts §17.1); the annotated module projects to spec-§11
//! `(%meta <type> <phase>)` on FlatPIR write.
//!
//! **Honesty over coverage.** The op catalogue ([`ops`]) grows with the
//! toolchain. An op without a rule yields `%deferred` plus a once-per-op
//! note diagnostic — never a guess; genuine type errors (reference cycles,
//! unresolved names) yield `(%failed …)` plus an error diagnostic.
//! Cross-module references (`load_module` / `standard_module`) are resolved
//! against the [`ModuleBundle`] supplied to [`infer_module`]; a missing
//! dependency or an unknown binding yields `(%failed …)` plus an error
//! diagnostic, never a silent `%deferred`.
//!
//! Phases follow the spec-§04 ancestor rule: `stochastic > parametric >
//! fixed`, with `elementof` introducing *parametric*, `draw` *stochastic*,
//! and `external` / loaded data / reifications *fixed*.

mod axes;
mod boundary;
pub mod builtins;
mod callable;
mod catalogue;
mod consteval;
pub mod constructors;
pub mod extras;
mod modules;
mod ops;
pub mod projection;
mod rule;
mod trace;

use crate::modules::InferSession;

use flatppl_core::BuiltinId;
use flatppl_core::{Module, NodeId, Type};
use std::collections::HashMap;

pub use catalogue::{Catalogue, ParamSet, parse_catalogue};
pub use modules::{ModuleBundle, module_source, reintern_type};

/// Return the process-global built-in catalogue (parsed once from the bundled
/// `catalogue.ron`).
///
/// Exposes the same singleton as the crate-internal `catalogue::builtin()` but
/// makes it accessible to crates that drive the LSP — e.g. `flatppl-lsp` uses
/// this to enumerate base distribution/function names and standard-module
/// binding names for completion suggestions without duplicating the catalogue.
pub fn builtin_catalogue() -> &'static Catalogue {
    catalogue::builtin()
}

/// Whether the base builtin `name` is a function of one argument whose §07
/// domain is a scalar (`exp`, `log`, `logit`). Over an array variate such a
/// name is no `pushfwd` map: the map is written `fn(name.(_))`. Array-domain
/// names (`neg`, `inv`, `sum`) and distribution names are not.
/// [`scalar_domain_function`] for the base builtin `op`.
pub fn scalar_domain_function_of(op: flatppl_core::BuiltinId) -> bool {
    use catalogue::{ParamSig, Sig};
    matches!(
        catalogue::builtin().base_of(op),
        Some(Sig::Function { params, .. } | Sig::Structural { params, .. })
            if matches!(params[..], [ParamSig::Scalar(_)])
    )
}

pub fn scalar_domain_function(name: &str) -> bool {
    use catalogue::{ParamSig, Sig};
    matches!(
        catalogue::builtin().base(name),
        Some(Sig::Function { params, .. } | Sig::Structural { params, .. })
            if matches!(params[..], [ParamSig::Scalar(_)])
    )
}

/// What the spec fixes as the reference measure of a measure's support, read
/// for the change of variables of `pushfwd` and for the density of `superpose`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeasureChart {
    /// A support of this many fewer dimensions than its cells under the
    /// coordinate Lebesgue measure §03 gives `stdsimplex(n)` and `zerosum(n)`
    /// (0: full-dimensional).
    Deficit(u64),
    /// A point mass (`Dirac`).
    PointMass,
    /// The reference or its coordinate count could not be established.
    NoReference,
    /// A `superpose` whose components have reference measures of different
    /// dimension.
    MixedDimension,
    /// A `superpose` or `joint` that holds a point mass.
    PointMassMix,
}

/// The [`MeasureChart`] of `node`. A bijection keeps the dimension of its
/// base's support, so a `pushfwd` or `locscale` takes its base's chart, through
/// bindings and through `normalize`, `truncate`, `weighted` and `logweighted`,
/// which keep the support. Elsewhere the inferred value set decides.
pub fn measure_chart(module: &Module, node: NodeId) -> MeasureChart {
    use flatppl_core::{CallHead, Dim, DistId, Node, RefNs};
    let own = || match module.valueset_of(node).map(|s| s.chart_deficit()) {
        Some(Some(d)) => MeasureChart::Deficit(d),
        Some(None) => MeasureChart::NoReference,
        None => MeasureChart::Deficit(0),
    };
    let call = match module.node(node) {
        Node::Ref(r) if r.ns == RefNs::SelfMod => {
            return match module.binding_by_name(r.name) {
                Some(b) => measure_chart(module, module.binding(b).rhs),
                None => own(),
            };
        }
        Node::Call(c) => c,
        _ => return own(),
    };
    let head = match call.head {
        CallHead::Builtin(head) => head,
        CallHead::Member(_) | CallHead::Unresolved(_) => return own(),
        // An applied kernel or callable yields the measure its body builds.
        CallHead::User(callee) => {
            return match (applied_body(module, callee), own()) {
                (Some(body), MeasureChart::Deficit(b)) => match measure_chart(module, body) {
                    MeasureChart::Deficit(a) => MeasureChart::Deficit(a.max(b)),
                    w => w,
                },
                (Some(body), _) => measure_chart(module, body),
                (None, own) => own,
            };
        }
    };
    let inner = |i: usize| call.args.get(i).map(|&a| measure_chart(module, a));
    let product = |factors: Vec<NodeId>| {
        let mut deficit = 0_u64;
        let mut atomic = false;
        for factor in factors {
            match measure_chart(module, factor) {
                MeasureChart::PointMass | MeasureChart::PointMassMix => {
                    atomic = true;
                }
                MeasureChart::Deficit(d) => {
                    let Some(total) = deficit.checked_add(d) else {
                        return MeasureChart::NoReference;
                    };
                    deficit = total;
                }
                other => return other,
            }
        }
        if atomic {
            MeasureChart::PointMassMix
        } else {
            MeasureChart::Deficit(deficit)
        }
    };
    let walked = match head {
        BuiltinId::Dist(
            id @ (DistId::LKJ | DistId::LKJCholesky | DistId::Wishart | DistId::InverseWishart),
        ) => {
            // Shape inference folds the size expression and resolves the scale.
            let Some(Type::Measure { domain, .. }) = module.type_of(node) else {
                return MeasureChart::NoReference;
            };
            let Type::Array { shape, .. } = domain.as_ref() else {
                return MeasureChart::NoReference;
            };
            let [Dim::Static(n), Dim::Static(k)] = shape.as_ref() else {
                return MeasureChart::NoReference;
            };
            if n != k || *n == 0 {
                return MeasureChart::NoReference;
            }
            let n = u64::from(*n);
            let free = if matches!(id, DistId::Wishart | DistId::InverseWishart) {
                n * (n + 1) / 2
            } else {
                n * (n - 1) / 2
            };
            Some(MeasureChart::Deficit(n * n - free))
        }
        BuiltinId::Dirac => Some(MeasureChart::PointMass),
        BuiltinId::Pushfwd => {
            if let Some(proj) = call
                .args
                .first()
                .and_then(|&f| projection::recognize_get_projection(module, f))
            {
                return call
                    .args
                    .get(1)
                    .and_then(|&base| projection::retained(module, base, &proj))
                    .map_or(MeasureChart::NoReference, |parts| {
                        product(parts.into_iter().map(|(_, x)| x).collect())
                    });
            }
            inner(1)
        }
        BuiltinId::Weighted | BuiltinId::Logweighted | BuiltinId::Bayesupdate => inner(1),
        BuiltinId::Locscale | BuiltinId::Normalize | BuiltinId::Truncate | BuiltinId::Relabel => {
            inner(0)
        }
        // The tilted measure lives on its base measure `B` (§06 `tilt(M, B)`).
        BuiltinId::Tilt => inner(1),
        BuiltinId::Iid => match inner(0) {
            Some(MeasureChart::Deficit(d)) if d > 0 => {
                let copies = match module.type_of(node) {
                    Some(Type::Measure { domain, .. }) => match domain.as_ref() {
                        Type::Array { shape, .. } => {
                            shape.iter().try_fold(1u64, |acc, n| match n {
                                Dim::Static(n) => acc.checked_mul(u64::from(*n)),
                                Dim::Dynamic => None,
                            })
                        }
                        _ => None,
                    },
                    _ => None,
                };
                Some(
                    copies
                        .and_then(|k| d.checked_mul(k))
                        .map_or(MeasureChart::NoReference, MeasureChart::Deficit),
                )
            }
            other => other,
        },
        BuiltinId::Lawof => call.args.first().and_then(|&a| {
            if let Some(law) = drawn_law(module, a) {
                if module.phase_of(law) == Some(flatppl_core::Phase::Stochastic) {
                    return None;
                }
                return Some(measure_chart(module, law));
            }
            let Node::Call(c) = module.node(a) else {
                return None;
            };
            let CallHead::Builtin(h) = c.head else {
                return None;
            };
            if !matches!(h, BuiltinId::Record | BuiltinId::Tuple | BuiltinId::Vector) {
                return None;
            }
            let laws = c
                .args
                .iter()
                .copied()
                .chain(c.named.iter().map(|f| f.value))
                .map(|f| drawn_law(module, f))
                .collect::<Option<Vec<_>>>()?;
            Some(product(laws))
        }),
        BuiltinId::Joint => Some(product(
            call.args
                .iter()
                .copied()
                .chain(call.named.iter().map(|a| a.value))
                .collect(),
        )),
        BuiltinId::Superpose => {
            let parts: Vec<MeasureChart> = call
                .args
                .iter()
                .map(|&a| measure_chart(module, a))
                .collect();
            let deficits: Vec<u64> = parts
                .iter()
                .filter_map(|p| match p {
                    MeasureChart::Deficit(d) => Some(*d),
                    _ => None,
                })
                .collect();
            Some(if parts.contains(&MeasureChart::NoReference) {
                MeasureChart::NoReference
            } else if parts.contains(&MeasureChart::PointMass) {
                MeasureChart::PointMassMix
            } else if let Some(bad) = parts.iter().find(|p| {
                matches!(
                    p,
                    MeasureChart::NoReference
                        | MeasureChart::MixedDimension
                        | MeasureChart::PointMassMix
                )
            }) {
                *bad
            } else if deficits.windows(2).any(|w| w[0] != w[1]) {
                MeasureChart::MixedDimension
            } else {
                MeasureChart::Deficit(deficits.first().copied().unwrap_or(0))
            })
        }
        _ => None,
    };
    match (walked, own()) {
        (None, own) => own,
        (Some(MeasureChart::Deficit(a)), MeasureChart::Deficit(b)) => {
            MeasureChart::Deficit(a.max(b))
        }
        (Some(w), _) => w,
    }
}

/// The measure `M` of the binding `x = draw(M)` (`x ~ M`) that `node` names.
fn drawn_law(module: &Module, node: NodeId) -> Option<NodeId> {
    use flatppl_core::{CallHead, Node, RefNs};
    let Node::Ref(r) = module.node(node) else {
        return None;
    };
    if r.ns != RefNs::SelfMod {
        return None;
    }
    let rhs = module.binding(module.binding_by_name(r.name)?).rhs;
    match module.node(rhs) {
        Node::Call(c) if matches!(c.head, CallHead::Builtin(BuiltinId::Draw)) => {
            c.args.first().copied()
        }
        Node::Ref(_) => drawn_law(module, rhs),
        _ => None,
    }
}

/// The body of the callable `callee` names: a `functionof`/`kernelof`
/// reification, through bindings. `None` where it does not resolve to one.
fn applied_body(module: &Module, mut callee: NodeId) -> Option<NodeId> {
    use flatppl_core::{Node, RefNs};
    for _ in 0..=module.binding_count() {
        match module.node(callee) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => {
                callee = module.binding(module.binding_by_name(r.name)?).rhs;
            }
            Node::Call(c) if c.is_reification() => return c.args.first().copied(),
            _ => return None,
        }
    }
    None
}

/// One step of a uniform affine map, outermost first. `Mul` and `Div` carry a
/// scalar; `Add`, `Sub` and `RSub` carry a scalar or an array of the variate's
/// shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineStep {
    Neg,
    Add(NodeId),
    Sub(NodeId),
    /// `c - u`.
    RSub(NodeId),
    Mul(NodeId),
    Div(NodeId),
}

/// The steps of `body` as a uniform affine map of the input: `neg`, `add`, `sub`,
/// and `mul` or `divide` by a scalar with the input in the numerator, each
/// written plainly or broadcast (`.*`, `./`, `.+`, `.-`), composed. This is the
/// one set of maps whose image of a `stdsimplex(n)` or `zerosum(n)` support keeps
/// a reference measure (§03), read by the determinizer and the Stan emitter
/// alike. `None` for any other body. The closures resolve an alias, tell the
/// input, tell a node that reads the input, and tell a scalar.
pub fn uniform_affine_steps(
    module: &Module,
    body: NodeId,
    resolve: &dyn Fn(NodeId) -> NodeId,
    is_input: &dyn Fn(NodeId) -> bool,
    reads_input: &dyn Fn(NodeId) -> bool,
    is_scalar: &dyn Fn(NodeId) -> bool,
) -> Option<Vec<AffineStep>> {
    use flatppl_core::{CallHead, Node};
    let mut steps = Vec::new();
    let mut node = resolve(body);
    loop {
        if is_input(node) {
            return Some(steps);
        }
        let Node::Call(call) = module.node(node) else {
            return None;
        };
        if !call.named.is_empty() {
            return None;
        }
        let CallHead::Builtin(head) = call.head else {
            return None;
        };
        let (op, args): (&str, &[NodeId]) = match (module.resolve(head), &call.args[..]) {
            ("broadcast", [f, rest @ ..]) => match module.node(resolve(*f)) {
                Node::Const(name) => (module.resolve(*name), rest),
                _ => return None,
            },
            (h, args) => (h, args),
        };
        let reads: Vec<bool> = args.iter().map(|&a| reads_input(a)).collect();
        let (step, next) = match (op, args, reads.as_slice()) {
            ("neg", [u], [true]) => (AffineStep::Neg, *u),
            ("add", [u, c], [true, false]) | ("add", [c, u], [false, true]) => {
                (AffineStep::Add(*c), *u)
            }
            ("sub", [u, c], [true, false]) => (AffineStep::Sub(*c), *u),
            ("sub", [c, u], [false, true]) => (AffineStep::RSub(*c), *u),
            ("mul", [u, c], [true, false]) | ("mul", [c, u], [false, true]) if is_scalar(*c) => {
                (AffineStep::Mul(*c), *u)
            }
            ("divide", [u, c], [true, false]) if is_scalar(*c) => (AffineStep::Div(*c), *u),
            _ => return None,
        };
        steps.push(step);
        node = resolve(next);
    }
}

/// Ordered constructor parameter names for a built-in distribution (spec
/// §08/§09 "Parameters" column), e.g. `Normal` → `["mu", "sigma"]`. Looked up
/// across base builtins and every standard module's bindings. `None` if
/// `name` isn't a known distribution.
pub fn distribution_param_names(name: &str) -> Option<Vec<String>> {
    catalogue::builtin().distribution_param_names(name)
}

/// Declared parameter RANKS for a built-in distribution, parallel to
/// [`distribution_param_names`] — `MvNormal` → `[1, 2]` for a mean vector and an
/// $n \times n$ covariance matrix. Used by ordinary constructor argument shape checks.
/// `None` if `name` isn't a known distribution.
pub fn distribution_param_ranks(name: &str) -> Option<Vec<usize>> {
    catalogue::builtin().distribution_param_ranks(name)
}

/// Declared parameter value sets for a built-in distribution, parallel to
/// [`distribution_param_names`] — `Normal` → `[Reals, PosReals]` (§08 "`sigma =
/// elementof(posreals)`"). A scalar set on a rank-1 parameter applies to every
/// element. `None` if `name` isn't a known distribution.
pub fn distribution_param_sets(name: &str) -> Option<Vec<ParamSet>> {
    catalogue::builtin().distribution_param_sets(name)
}

/// The fixed scalar support of distribution `name` (§08/§09), e.g. `Gamma` →
/// `NonNegReals`. `None` for a non-scalar, structural or unknown support.
pub fn distribution_scalar_support(name: &str) -> Option<ParamSet> {
    catalogue::builtin().distribution_scalar_support(name)
}

/// [`distribution_scalar_support`] for the catalogue row `id`.
pub fn distribution_scalar_support_of(id: flatppl_core::CatalogueId) -> Option<ParamSet> {
    catalogue::builtin().distribution_scalar_support_of(id)
}

/// [`distribution_param_names`] for the catalogue row `id`.
pub fn distribution_param_names_of(id: flatppl_core::CatalogueId) -> Option<Vec<String>> {
    catalogue::builtin().distribution_param_names_of(id)
}

/// [`distribution_param_ranks`] for the catalogue row `id`.
pub fn distribution_param_ranks_of(id: flatppl_core::CatalogueId) -> Option<Vec<usize>> {
    catalogue::builtin().distribution_param_ranks_of(id)
}

/// [`distribution_param_sets`] for the catalogue row `id`.
pub fn distribution_param_sets_of(id: flatppl_core::CatalogueId) -> Option<Vec<ParamSet>> {
    catalogue::builtin().distribution_param_sets_of(id)
}

/// [`constructor_param_names`] for the catalogue row `id`.
pub fn constructor_param_names_of(id: flatppl_core::CatalogueId) -> Option<Vec<String>> {
    use flatppl_core::{BuiltinId, CatalogueId};
    distribution_param_names_of(id).or_else(|| match id {
        CatalogueId::Base(BuiltinId::Dirac) => Some(vec!["value".to_string()]),
        CatalogueId::Base(BuiltinId::Lebesgue | BuiltinId::Counting) => {
            Some(vec!["support".to_string()])
        }
        _ => None,
    })
}

/// The value set of every real result of base function `name`, when §07 states
/// one tighter than the result type: `exp` → `PosReals`, `invlogit` →
/// `UnitInterval`. A NaN argument still gives NaN.
pub fn function_result_set(name: &str) -> Option<ParamSet> {
    catalogue::builtin().function_result_set(name)
}

/// Ordered constructor parameter names for a §06 *fundamental measure* —
/// `Dirac(value)`, `Lebesgue(support)`, `Counting(support)` (spec §06
/// "Fundamental measures" table). These are built-in measure constructors that
/// are deliberately NOT in the §08 distribution catalogue (they have their own
/// inference handling in `ops.rs`), so `distribution_param_names` returns `None`
/// for them. `None` if `name` is not a fundamental measure.
pub fn fundamental_measure_param_names(name: &str) -> Option<Vec<String>> {
    match name {
        "Dirac" => Some(vec!["value".to_string()]),
        "Lebesgue" | "Counting" => Some(vec!["support".to_string()]),
        _ => None,
    }
}

/// Ordered constructor parameter names for any built-in *measure* constructor
/// that may appear as a primitive measure the determiniser positionalizes: a
/// §08/§09 distribution ([`distribution_param_names`]) or a §06 fundamental
/// measure ([`fundamental_measure_param_names`]). This is the union the
/// determiniser needs to map a positional constructor call
/// (`Dirac(0)`, `Normal(0, 1)`) onto its by-name `record` kernel-input; a
/// distribution catalogue lookup alone misses `Dirac`/`Lebesgue`/`Counting`.
/// `None` if `name` is neither.
pub fn constructor_param_names(name: &str) -> Option<Vec<String>> {
    distribution_param_names(name).or_else(|| fundamental_measure_param_names(name))
}

/// Every built-in head whose §07 Domains cell is a COLLECTION — arrays, vectors or
/// tables, never a scalar — as `(head, §07 table, Domains cell)`, e.g.
/// `("sum", "Reductions", "real/complex arrays")`.
///
/// Exposed so the two halves of the §04 broadcast rule cannot drift apart. Inference
/// refuses `sum.(v)` over scalar elements against this domain; the StableHLO emitter
/// refuses the same head under a `broadcast` rather than discarding the wrapper and
/// emitting the whole-array reduction. That emitter takes this crate as a
/// dev-dependency only, so it keeps its own copy and asserts equality against this one.
/// A head in one list and not the other is exactly how the mislowering survived: the
/// emitter lowered a family inference never typed.
pub fn collection_domain_heads() -> &'static [(&'static str, &'static str, &'static str)] {
    ops::COLLECTION_DOMAIN_HEADS
}

/// The built-ins §04 "Multi-axis aggregation" admits as an `aggregate` reduction: "The
/// eligible built-ins are `sum`, `prod`, `mean`, `var`, `std`, `maximum`, `minimum`,
/// `median`, `lany` and `lall`." Exposed beside [`collection_domain_heads`] so the
/// StableHLO emitter's copy can be checked against it — a refusal that offers
/// `aggregate` for an ineligible head sends the reader into a second refusal.
pub fn aggregate_eligible_reductions() -> &'static [&'static str] {
    ops::AGGREGATE_ELIGIBLE_REDUCTIONS
}

/// A message produced during inference. `Error` marks an ill-formed module
/// (the offending nodes carry `(%failed …)` types); `Note` records an
/// honest gap (op not yet in the catalogue, deferred feature).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub message: String,
    /// The IR node the diagnostic is about, when known. `None` for module-level
    /// diagnostics with no single offending node.
    pub node: Option<NodeId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Error,
    Note,
}

impl Diagnostic {
    pub(crate) fn error(message: impl Into<String>) -> Self {
        Diagnostic {
            severity: Severity::Error,
            message: message.into(),
            node: None,
        }
    }
    pub(crate) fn note(message: impl Into<String>) -> Self {
        Diagnostic {
            severity: Severity::Note,
            message: message.into(),
            node: None,
        }
    }
    /// An error anchored to the offending node.
    pub(crate) fn error_at(node: NodeId, message: impl Into<String>) -> Self {
        Diagnostic {
            severity: Severity::Error,
            message: message.into(),
            node: Some(node),
        }
    }
}

/// How far to take the trace. The levels form a hierarchy — each includes
/// everything below it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// Phases only (the spec-§04 ancestor classification). Types are not
    /// annotated — `%meta` carries `%deferred` in the type slot.
    Phase,
    /// Phases + structural types. Array dimensions are static only where
    /// they are syntactically literal; measure/kernel masses stay
    /// `%deferred`.
    Type,
    /// Phases + types + value sets: the strongest statically known set
    /// containing each node's value (a measure node's support), from the
    /// spec-§03 set vocabulary — the third `%meta` slot. Producers: the §08
    /// Domain/Support catalogue, `elementof`/`truncate` set arguments,
    /// normalization functions (`softmax`, guarded `l1unit`).
    Valueset,
    /// Phases + types + value sets + total-mass classes on measure/kernel
    /// types (spec §11 "Total-mass classes"), composed per op — and static
    /// rejection of `normalize` on measures with known zero/infinite mass.
    Normalization,
    /// Everything + shape resolution: fixed-phase integer expressions at
    /// shape positions (`iid` counts, `cartpow` sizes, distribution dims)
    /// are resolved demand-driven (engine-concepts §17.1 — "resolve, don't
    /// rewrite"; the source IR is never modified).
    Shape,
}

/// Infer at [`Level::Shape`] (everything) — see [`infer_with`].
pub fn infer(module: &mut Module) -> Vec<Diagnostic> {
    infer_with(module, Level::Shape)
}

/// Infer types and phases for every binding of `module` at the given
/// [`Level`], resolving cross-module (`load_module`) references against
/// `bundle`. The host supplies parsed dependencies in `bundle`; the engine
/// does no file I/O.
pub fn infer_module(module: &mut Module, bundle: &ModuleBundle, level: Level) -> Vec<Diagnostic> {
    let session = InferSession::new(bundle);
    trace::Inferencer::new(module, level, &session).run()
}

/// Recover known empty extents in a private compiler copy of an already
/// inferred and determinized module. Portable inference and FlatPIR keep
/// derived zero extents dynamic.
#[doc(hidden)]
pub fn specialize_empty_axes(module: &Module) -> Option<Module> {
    use flatppl_core::{CallHead, Dim, Idx, Node, Phase};

    // Both a fixed filter and an explicitly sized array can hide a known
    // zero behind %dynamic. The array's elements may themselves be inputs.
    if !(0..module.node_count()).any(|index| {
        let id = NodeId::from_usize(index);
        let (Node::Call(call), Some(Type::Array { shape, .. })) =
            (module.node(id), module.type_of(id))
        else {
            return false;
        };
        shape.contains(&Dim::Dynamic)
            && match call.head {
                CallHead::Builtin(BuiltinId::Filter) => module.phase_of(id) == Some(Phase::Fixed),
                CallHead::Builtin(op) => ops::has_size_argument(op),
                _ => false,
            }
    }) {
        return None;
    }
    let mut specialized = module.clone();
    let bundle = ModuleBundle::new();
    let session = InferSession::new(&bundle);
    let mut infer = trace::Inferencer::new(&mut specialized, Level::Shape, &session);
    infer.concrete_empty_axes = true;
    if infer
        .run()
        .iter()
        .any(|diagnostic| diagnostic.severity == Severity::Error)
    {
        return None;
    }
    (0..specialized.node_count())
        .any(|index| {
            matches!(specialized.type_of(NodeId::from_usize(index)),
                Some(Type::Array { shape, .. }) if shape.contains(&Dim::Static(0)))
        })
        .then_some(specialized)
}

/// Infer a local expression with substituted input types, without replacing the
/// module's annotations. The module must already contain its dependencies.
/// This preserves array nesting and vector orientation when lowering a callable
/// body at a concrete application site.
pub fn infer_expression(
    module: &mut Module,
    root: NodeId,
    inputs: &[(NodeId, Type)],
) -> (HashMap<NodeId, Type>, Vec<Diagnostic>) {
    let bundle = ModuleBundle::new();
    let session = InferSession::new(&bundle);
    let (types, _, diagnostics) =
        trace::Inferencer::new(module, Level::Shape, &session).run_expression(root, inputs);
    (types, diagnostics)
}

/// Fill missing types in a rebuilt expression. Keep existing types and apply
/// only resolved types from expression inference.
pub fn annotate_rebuilt(m: &mut Module, root: NodeId) {
    if m.type_of(root).is_some() {
        return;
    }
    let (types, _) = infer_expression(m, root, &[]);
    for (node, ty) in types {
        if m.type_of(node).is_none() && !matches!(ty, Type::Any | Type::Deferred | Type::Failed(_))
        {
            m.set_type(node, ty);
        }
    }
}

/// The fixed integer value of `root`, as the shape const-evaluator folds it
/// (engine-concepts §17.1), without replacing module annotations. A derived
/// size that folds to 0 types as `%dynamic` (the 2026-08-20 zero-size
/// ruling), so a consumer that must tell an empty product from an unresolved
/// size reads the value here.
pub fn fixed_int_value(module: &mut Module, root: NodeId) -> Option<i64> {
    let bundle = ModuleBundle::new();
    let session = InferSession::new(&bundle);
    trace::Inferencer::new(module, Level::Shape, &session).run_fixed_int(root)
}

/// Check §07 assertions after the host has supplied their fixed data.
#[doc(hidden)]
pub fn check_conditions(module: &mut Module, conditions: &[NodeId]) -> Result<(), Diagnostic> {
    let bundle = ModuleBundle::new();
    let session = InferSession::new(&bundle);
    trace::Inferencer::new(module, Level::Shape, &session).check_conditions(conditions)
}

/// Infer one expression's type and support without replacing module annotations.
/// Used when callable substitution rebuilt a measure whose density needs a safe
/// point inside its support. Failed inference does not provide such a proof.
pub fn infer_expression_support(
    module: &mut Module,
    root: NodeId,
) -> Option<(Type, flatppl_core::ValueSet)> {
    let bundle = ModuleBundle::new();
    let session = InferSession::new(&bundle);
    let (mut types, support, diagnostics) =
        trace::Inferencer::new(module, Level::Shape, &session).run_expression(root, &[]);
    if diagnostics.iter().any(|d| d.severity == Severity::Error) {
        return None;
    }
    Some((types.remove(&root)?, support))
}

/// Like [`infer_module`], retaining automatic callable inputs for later lowering.
///
/// The returned bundle owns only source-relative input lists, not inferred
/// instance types or graph copies. Source/resolution edits invalidate them.
/// Failed, phase-only, substituted-only and unvisited dependencies keep the
/// normal inference fallback. Existing annotations on `module` behave unchanged.
pub fn infer_module_with_inputs(
    module: &mut Module,
    mut bundle: ModuleBundle,
    level: Level,
) -> (Vec<Diagnostic>, ModuleBundle) {
    let session = InferSession::new(&bundle);
    let diagnostics = trace::Inferencer::new(module, level, &session).run();
    let inputs =
        if level >= Level::Type && !diagnostics.iter().any(|d| d.severity == Severity::Error) {
            session.input_metadata()
        } else {
            Default::default()
        };
    drop(session);
    bundle.input_metadata = inputs;
    (diagnostics, bundle)
}

/// Infer types and phases for every binding of `module` at the given
/// [`Level`], filling its type/phase side-tables in place. Best-effort:
/// always annotates as much as it can; returned diagnostics report errors
/// (ill-formed module) and notes (honest `%deferred` gaps).
pub fn infer_with(module: &mut Module, level: Level) -> Vec<Diagnostic> {
    let bundle = ModuleBundle::new();
    infer_module(module, &bundle, level)
}

/// Like [`infer_module`], but also resolves `standard_module` references
/// against host-supplied external catalogues (merged with the built-in
/// catalogue).
///
/// The host pre-parses each external `.ron` catalogue file via
/// [`parse_catalogue`] and passes the slice here. If any external catalogue
/// introduces a module name that already exists in the built-in catalogue (or
/// in an earlier external catalogue in the slice), one module-level
/// `Severity::Error` diagnostic is emitted per collision; inference then
/// proceeds using the built-in-only catalogue for colliding names (the
/// external entry is shadowed, never silently merged).
///
/// Passing an empty `catalogues` slice is equivalent to calling
/// [`infer_module`] directly.
pub fn infer_module_ext(
    module: &mut Module,
    bundle: &ModuleBundle,
    catalogues: &[Catalogue],
    level: Level,
) -> Vec<Diagnostic> {
    let session = InferSession::with_external_catalogues(bundle, catalogues);
    // Surface collision errors before (or alongside) the trace run so the host
    // always sees them regardless of whether the colliding module is referenced.
    let mut diags = match session.catalogues.check_collisions() {
        Ok(()) => Vec::new(),
        Err(msg) => msg.lines().map(Diagnostic::error).collect::<Vec<_>>(),
    };
    diags.extend(trace::Inferencer::new(module, level, &session).run());
    diags
}

#[cfg(test)]
mod infer_module_entry_tests {
    use super::*;

    #[test]
    fn infer_module_empty_bundle_matches_infer_with() {
        let mut a = flatppl_syntax::parse("x = add(1, 2)").expect("parses");
        let mut b = a.clone();
        let bundle = ModuleBundle::new();
        let da = infer_with(&mut a, Level::Type);
        let db = infer_module(&mut b, &bundle, Level::Type);
        assert_eq!(da.len(), db.len());
        let (_id, ba) = a.bindings().next().unwrap();
        let (_id2, bb) = b.bindings().next().unwrap();
        assert_eq!(a.type_of(ba.rhs), b.type_of(bb.rhs));
    }

    // §06 fundamental measures are NOT in the §08 distribution catalogue, so
    // `distribution_param_names` misses them, but `constructor_param_names`
    // (the union the determiniser uses to positionalize a primitive-measure
    // call) must resolve their spec §06 "Fundamental measures" param order.
    #[test]
    fn constructor_param_names_covers_fundamental_measures() {
        assert_eq!(distribution_param_names("Dirac"), None);
        assert_eq!(
            fundamental_measure_param_names("Dirac"),
            Some(vec!["value".to_string()])
        );
        assert_eq!(
            fundamental_measure_param_names("Lebesgue"),
            Some(vec!["support".to_string()])
        );
        assert_eq!(
            fundamental_measure_param_names("Counting"),
            Some(vec!["support".to_string()])
        );
        assert_eq!(fundamental_measure_param_names("Normal"), None);
        // The union resolves both a distribution and a fundamental measure.
        assert_eq!(
            constructor_param_names("Normal"),
            Some(vec!["mu".to_string(), "sigma".to_string()])
        );
        assert_eq!(
            constructor_param_names("Dirac"),
            Some(vec!["value".to_string()])
        );
        assert_eq!(constructor_param_names("NotAMeasure"), None);
    }
}

#[cfg(test)]
mod cross_module_value_tests {
    use super::*;

    fn bundle_with(path: &str, src: &str) -> ModuleBundle {
        let dep = flatppl_syntax::parse(src).expect("dep parses");
        let mut b = ModuleBundle::new();
        b.insert(path, std::sync::Arc::new(dep));
        b
    }

    #[test]
    fn cross_module_value_ref_resolves_to_dep_type() {
        let bundle = bundle_with(
            "helpers.flatppl",
            "center = elementof(reals)\nshifted_value = add(center, 1.0)",
        );
        let mut model = flatppl_syntax::parse(
            "helpers = load_module(\"helpers.flatppl\")\nv = add(helpers.shifted_value, 2.0)",
        )
        .expect("model parses");
        let diags = infer_module(&mut model, &bundle, Level::Type);
        assert!(
            !diags.iter().any(|d| d.message.contains("deferred")),
            "no deferred note for a resolved cross-module ref; got {diags:?}"
        );
        let (_id, vb) = model
            .bindings()
            .find(|(_, b)| model.resolve(b.name) == "v")
            .expect("binding `v` not found");
        assert_eq!(
            model.type_of(vb.rhs),
            Some(&flatppl_core::Type::Scalar(flatppl_core::ScalarType::Real))
        );
    }

    #[test]
    fn missing_dependency_is_an_error() {
        let mut model =
            flatppl_syntax::parse("helpers = load_module(\"absent.flatppl\")\nv = helpers.x")
                .expect("parses");
        let bundle = ModuleBundle::new();
        let diags = infer_module(&mut model, &bundle, Level::Type);
        assert!(diags.iter().any(|d| d.message.contains("not found")));
    }

    /// A `load_module` of an `http`/`https` URL that isn't in the bundle must not
    /// read like a 404 / "use a filename instead" — the reference is fine, its
    /// source just hasn't been fetched into the local module set. The message
    /// says so (remote / not available), distinctly from a missing local file
    /// (which still reads as "not found", a file lookup).
    #[test]
    fn missing_remote_dependency_reads_as_unfetched_not_404() {
        let url = "https://h.example/ex/common.flatppl";
        let mut model =
            flatppl_syntax::parse(&format!("c = load_module(\"{url}\")\nv = c.x")).expect("parses");
        let diags = infer_module(&mut model, &ModuleBundle::new(), Level::Type);
        let msg = diags
            .iter()
            .map(|d| d.message.as_str())
            .find(|m| m.contains(url))
            .expect("a diagnostic mentions the URL");
        assert!(
            msg.contains("remote module") && msg.contains("not available"),
            "remote dep should read as not-fetched, not a bare 'not found'; got: {msg}"
        );

        let mut local =
            flatppl_syntax::parse("h = load_module(\"absent.flatppl\")\nv = h.x").expect("parses");
        let ldiags = infer_module(&mut local, &ModuleBundle::new(), Level::Type);
        assert!(
            ldiags.iter().any(|d| d.message.contains("not found")),
            "a missing local file still reads as 'not found'"
        );
    }

    #[test]
    fn private_binding_reference_is_an_error() {
        let bundle = bundle_with("h.flatppl", "_secret = 1.0\npublic_v = 2.0");
        let mut model =
            flatppl_syntax::parse("h = load_module(\"h.flatppl\")\nv = h._secret").expect("parses");
        let diags = infer_module(&mut model, &bundle, Level::Type);
        assert!(diags.iter().any(|d| d.message.contains("private")));
    }

    /// The `not-a-module` path in `load_directive` is defensive: the parser's
    /// name pre-pass only lowers `m.x` to `RefNs::Module` when `m` is a
    /// `load_module` / `standard_module` binding, so well-formed surface syntax
    /// cannot produce a `RefNs::Module` ref where the alias is a plain value.
    /// (Writing `helpers = 1.0; v = helpers.x` makes `helpers.x` desugar to
    /// `get(helpers, "x")`, NOT a cross-module ref — the dot becomes field
    /// access.) This test confirms the hand-built IR path that could reach it.
    #[test]
    fn not_a_module_path_is_defensive_unreachable_from_surface_syntax() {
        // Surface syntax: `helpers` is a plain value, not a load_module call.
        // The parser will lower `helpers.x` as field access `get(helpers, "x")`,
        // never as a cross-module ref — so no "not a module" error is produced.
        let mut model = flatppl_syntax::parse("helpers = 1.0\nv = helpers.x").expect("parses");
        let diags = infer_module(&mut model, &ModuleBundle::new(), Level::Type);
        // No "not a module" error — instead `get(1.0, "x")` is a type gap.
        assert!(
            !diags.iter().any(|d| d.message.contains("is not a module")),
            "surface syntax cannot trigger not-a-module; got {diags:?}"
        );
    }

    #[test]
    fn unknown_binding_in_dep_is_an_error() {
        let bundle = bundle_with("h.flatppl", "x = 1.0");
        let mut model = flatppl_syntax::parse("h = load_module(\"h.flatppl\")\nv = h.nonexistent")
            .expect("parses");
        let diags = infer_module(&mut model, &bundle, Level::Type);
        assert!(
            diags.iter().any(|d| d.message.contains("has no binding")),
            "expected unknown-binding error; got {diags:?}"
        );
    }

    /// Spec §04 stochastic boundary: a `stochastic`-phase binding in the loaded
    /// module is invisible to the importer. A `draw` that has not been reified
    /// via `lawof`/`kernelof` may not be referenced across the module boundary.
    #[test]
    fn stochastic_dep_binding_is_invisible() {
        let bundle = bundle_with("h.flatppl", "x ~ Normal(0.0, 1.0)\nmu = 1.0");
        let mut model =
            flatppl_syntax::parse("h = load_module(\"h.flatppl\")\nv = h.x").expect("parses");
        let diags = infer_module(&mut model, &bundle, Level::Type);
        assert!(
            diags
                .iter()
                .any(|d| d.severity == Severity::Error && d.message.contains("stochastic")),
            "a stochastic dep binding must be invisible; got {diags:?}"
        );
    }

    /// A `fixed`/`parametric` binding right beside the stochastic one stays
    /// visible — the boundary hides only stochastic bindings.
    #[test]
    fn non_stochastic_dep_binding_stays_visible() {
        let bundle = bundle_with("h.flatppl", "x ~ Normal(0.0, 1.0)\nmu = 1.0");
        let mut model =
            flatppl_syntax::parse("h = load_module(\"h.flatppl\")\nv = h.mu").expect("parses");
        let diags = infer_module(&mut model, &bundle, Level::Type);
        assert!(
            !diags
                .iter()
                .any(|d| d.severity == Severity::Error && d.message.contains("stochastic")),
            "a fixed dep binding must stay visible; got {diags:?}"
        );
    }

    /// Spec §04: access to loaded modules is NOT transitive. The importer reaches
    /// names in `mid`, but not names in `leaf` that `mid` loads but does not
    /// re-export — `m.seed` (seed lives in leaf) is "has no binding", not a
    /// silent two-hop reach.
    #[test]
    fn access_is_not_transitive() {
        let mut bundle = bundle_with("leaf.flatppl", "seed = 5");
        bundle.insert(
            "mid.flatppl",
            std::sync::Arc::new(
                flatppl_syntax::parse("leaf = load_module(\"leaf.flatppl\")").expect("mid parses"),
            ),
        );
        let mut model =
            flatppl_syntax::parse("m = load_module(\"mid.flatppl\")\nv = m.seed").expect("parses");
        let diags = infer_module(&mut model, &bundle, Level::Type);
        assert!(
            diags
                .iter()
                .any(|d| d.message.contains("has no binding `seed`")),
            "leaf's `seed` must not be reachable through mid; got {diags:?}"
        );
    }
}

#[cfg(test)]
mod substitution_tests {
    use super::*;
    use flatppl_core::ScalarType;

    #[test]
    fn substitution_flows_into_dependency() {
        // Unsubstituted, the dep gives `out: Real` (add(Real, Integer)). Seeding
        // `p` with an Integer-typed argument narrows `out` to Integer, so this
        // assertion fails if seeding is disabled. The source `a` is parametric
        // and its set (`integers`) lies within the input's declared `reals` —
        // spec §04 compatible (phase + value set).
        let dep = flatppl_syntax::parse("p = elementof(reals)\nout = add(p, 1)").expect("dep");
        let mut bundle = ModuleBundle::new();
        bundle.insert("d.flatppl", std::sync::Arc::new(dep));
        let mut model = flatppl_syntax::parse(
            "a = elementof(integers)\nd = load_module(\"d.flatppl\", p = a)\nv = d.out",
        )
        .expect("model");
        let _ = infer_module(&mut model, &bundle, Level::Type);
        let (_id, vb) = model
            .bindings()
            .find(|(_, b)| model.resolve(b.name) == "v")
            .expect("binding `v` not found");
        assert_eq!(
            model.type_of(vb.rhs),
            Some(&flatppl_core::Type::Scalar(
                flatppl_core::ScalarType::Integer
            )),
            "out narrows to integer because substituted p is integer (Real otherwise)"
        );
    }

    #[test]
    fn same_dep_two_substitutions_memoize_separately() {
        let dep = flatppl_syntax::parse("p = elementof(reals)\nout = p").expect("dep");
        let mut bundle = ModuleBundle::new();
        bundle.insert("d.flatppl", std::sync::Arc::new(dep));
        // Both substitution sources are parametric (spec §04: `elementof`
        // input ← parametric) but carry distinct types, so the two loads
        // memoize separately (Integer vs Real).
        let mut model = flatppl_syntax::parse(
            "a = elementof(integers)\nb = elementof(reals)\nd1 = load_module(\"d.flatppl\", p = a)\nd2 = load_module(\"d.flatppl\", p = b)\nv1 = d1.out\nv2 = d2.out",
        ).expect("model");
        let _ = infer_module(&mut model, &bundle, Level::Type);
        let v1 = model
            .bindings()
            .find(|(_, b)| model.resolve(b.name) == "v1")
            .expect("binding `v1` not found")
            .1
            .rhs;
        let v2 = model
            .bindings()
            .find(|(_, b)| model.resolve(b.name) == "v2")
            .expect("binding `v2` not found")
            .1
            .rhs;
        assert_eq!(
            model.type_of(v1),
            Some(&flatppl_core::Type::Scalar(
                flatppl_core::ScalarType::Integer
            ))
        );
        assert_eq!(
            model.type_of(v2),
            Some(&flatppl_core::Type::Scalar(flatppl_core::ScalarType::Real))
        );
    }

    fn result_types(source: &str, bundle: &ModuleBundle, names: [&str; 2]) -> [Type; 2] {
        let mut model = flatppl_syntax::parse(source).expect("model");
        let diagnostics = infer_module(&mut model, bundle, Level::Shape);
        assert!(diagnostics.is_empty(), "{diagnostics:?}");
        names.map(|name| {
            let (_, binding) = model
                .bindings()
                .find(|(_, b)| model.resolve(b.name) == name)
                .expect("binding");
            model.type_of(binding.rhs).expect("type").clone()
        })
    }

    /// A reused function body must still follow the arguments of each call.
    #[test]
    fn repeated_calls_follow_the_arguments_of_an_imported_function() {
        let dep = flatppl_syntax::parse("h(x) = x + x").expect("dep");
        let mut bundle = ModuleBundle::new();
        bundle.insert("d.flatppl", std::sync::Arc::new(dep));
        let source = "i = elementof(integers)\nr = elementof(reals)\n\
                      d = load_module(\"d.flatppl\")\nf(x) = d.h(x)\ng(x) = f(x)\n\
                      first = g(i)\nsecond = g(r)";
        assert_eq!(
            result_types(source, &bundle, ["first", "second"]),
            [
                Type::Scalar(ScalarType::Integer),
                Type::Scalar(ScalarType::Real)
            ]
        );
    }

    /// The same for a `functionof` without declared inputs.
    #[test]
    fn repeated_calls_follow_the_arguments_of_undeclared_inputs() {
        let source = "i = elementof(integers)\nr = elementof(reals)\na = elementof(reals)\n\
                      f = functionof(a + a)\ng(x) = f(a = x)\nfirst = g(i)\nsecond = g(r)";
        assert_eq!(
            result_types(source, &ModuleBundle::new(), ["first", "second"]),
            [
                Type::Scalar(ScalarType::Integer),
                Type::Scalar(ScalarType::Real)
            ]
        );
    }
}

#[cfg(test)]
mod substitution_phase_tests {
    //! Spec §04 (Module composition → Load-time substitution): the phase of a
    //! loaded module's input governs what it may be bound to —
    //! `external` ← **fixed** only, `elementof` ← **parametric** only.
    use super::*;

    fn bundle_with(path: &str, src: &str) -> ModuleBundle {
        let dep = flatppl_syntax::parse(src).expect("dep parses");
        let mut b = ModuleBundle::new();
        b.insert(path, std::sync::Arc::new(dep));
        b
    }

    /// `external` input ← fixed value: the allowed case, no diagnostic.
    /// (Mirrors the corrected `bayesian_inference_common`: `c = external(reals)`
    /// bound to a fixed `c_scaling = 5`.)
    #[test]
    fn external_input_bound_to_fixed_is_ok() {
        let bundle = bundle_with("d.flatppl", "c = external(reals)\nout = mul(c, 2.0)");
        let mut model = flatppl_syntax::parse(
            "c_scaling = 5\nd = load_module(\"d.flatppl\", c = c_scaling)\nv = d.out",
        )
        .expect("model");
        let diags = infer_module(&mut model, &bundle, Level::Type);
        assert!(
            !diags
                .iter()
                .any(|d| d.severity == Severity::Error && d.message.contains("may only be bound")),
            "external ← fixed is valid; got {diags:?}"
        );
    }

    /// `elementof` input ← fixed value: the spec violation (this was the bug in
    /// the pre-fix `bayesian_inference_common`). Must be an anchored Error.
    #[test]
    fn elementof_input_bound_to_fixed_is_an_error() {
        let bundle = bundle_with("d.flatppl", "c = elementof(reals)\nout = mul(c, 2.0)");
        let mut model = flatppl_syntax::parse(
            "c_scaling = 5\nd = load_module(\"d.flatppl\", c = c_scaling)\nv = d.out",
        )
        .expect("model");
        let diags = infer_module(&mut model, &bundle, Level::Type);
        let err = diags
            .iter()
            .find(|d| d.severity == Severity::Error && d.message.contains("may only be bound"));
        let err = err.unwrap_or_else(|| {
            panic!("elementof ← fixed must be an error; got {diags:?}");
        });
        assert!(
            err.message.contains("parametric") && err.node.is_some(),
            "error must cite the parametric requirement and anchor to the value node; got {err:?}"
        );
    }

    /// `external` input ← parametric value: also a violation (external is a
    /// load-time-fixed hyperparameter).
    #[test]
    fn external_input_bound_to_parametric_is_an_error() {
        let bundle = bundle_with("d.flatppl", "c = external(reals)\nout = mul(c, 2.0)");
        let mut model = flatppl_syntax::parse(
            "p = elementof(reals)\nd = load_module(\"d.flatppl\", c = p)\nv = d.out",
        )
        .expect("model");
        let diags = infer_module(&mut model, &bundle, Level::Type);
        assert!(
            diags.iter().any(|d| d.severity == Severity::Error
                && d.message.contains("may only be bound")
                && d.message.contains("fixed")),
            "external ← parametric must be an error; got {diags:?}"
        );
    }

    /// `elementof` input ← parametric value: the allowed case (the
    /// `load_module/` fixture's `center = a` shape), no phase diagnostic.
    #[test]
    fn elementof_input_bound_to_parametric_is_ok() {
        let bundle = bundle_with("d.flatppl", "c = elementof(reals)\nout = mul(c, 2.0)");
        let mut model = flatppl_syntax::parse(
            "p = elementof(reals)\nd = load_module(\"d.flatppl\", c = p)\nv = d.out",
        )
        .expect("model");
        let diags = infer_module(&mut model, &bundle, Level::Type);
        assert!(
            !diags
                .iter()
                .any(|d| d.severity == Severity::Error && d.message.contains("may only be bound")),
            "elementof ← parametric is valid; got {diags:?}"
        );
    }

    /// Spec §04: "Value sets must be compatible." Binding an input declared over
    /// `posreals` with a value whose set is `reals` (a proven strict superset)
    /// is incompatible — the value can take points outside the input's domain.
    #[test]
    fn substitution_value_set_wider_than_input_is_an_error() {
        let bundle = bundle_with("d.flatppl", "c = elementof(posreals)\nout = mul(c, 2.0)");
        let mut model = flatppl_syntax::parse(
            "p = elementof(reals)\nd = load_module(\"d.flatppl\", c = p)\nv = d.out",
        )
        .expect("model");
        let diags = infer_module(&mut model, &bundle, Level::Valueset);
        assert!(
            diags.iter().any(|d| d.severity == Severity::Error
                && d.message.contains("value set")
                && d.message.contains("posreals")),
            "reals ⊋ posreals substitution must be flagged; got {diags:?}"
        );
    }

    /// The compatible direction (`posreals` value into a `reals` input) is fine —
    /// and the conservative check must NOT false-positive when it cannot prove a
    /// strict superset.
    #[test]
    fn substitution_value_set_within_input_is_ok() {
        let bundle = bundle_with("d.flatppl", "c = elementof(reals)\nout = mul(c, 2.0)");
        let mut model = flatppl_syntax::parse(
            "p = elementof(posreals)\nd = load_module(\"d.flatppl\", c = p)\nv = d.out",
        )
        .expect("model");
        let diags = infer_module(&mut model, &bundle, Level::Valueset);
        assert!(
            !diags.iter().any(|d| d.message.contains("value set")),
            "posreals ⊆ reals is compatible; got {diags:?}"
        );
    }
}

#[cfg(test)]
mod unknown_input_tests {
    use super::*;
    #[test]
    fn substitution_for_unknown_input_is_an_error() {
        let dep = flatppl_syntax::parse("p = elementof(reals)\nout = p").expect("dep");
        let mut bundle = ModuleBundle::new();
        bundle.insert("d.flatppl", std::sync::Arc::new(dep));
        let mut model =
            flatppl_syntax::parse("a = 1.0\nd = load_module(\"d.flatppl\", q = a)\nv = d.out")
                .expect("model");
        let diags = infer_module(&mut model, &bundle, Level::Type);
        assert!(
            diags.iter().any(|d| d.message.contains("has no input `q`")),
            "expected unknown-input error; got {diags:?}"
        );
    }
}

#[cfg(test)]
mod cycle_tests {
    use super::*;

    #[test]
    fn import_cycle_is_reported_not_infinite() {
        // a.flatppl loads b.flatppl which loads a.flatppl.
        let a = flatppl_syntax::parse("bb = load_module(\"b.flatppl\")\nx = bb.y").expect("a");
        let b = flatppl_syntax::parse("aa = load_module(\"a.flatppl\")\ny = aa.x").expect("b");
        let mut bundle = ModuleBundle::new();
        bundle.insert("a.flatppl", std::sync::Arc::new(a.clone()));
        bundle.insert("b.flatppl", std::sync::Arc::new(b));
        // Infer `a` as root; resolving bb.y → b, whose aa.x → a closes the loop.
        let mut root = a;
        let diags = infer_module(&mut root, &bundle, Level::Type);
        assert!(
            diags.iter().any(|d| d.message.contains("cycle")),
            "expected a module cycle diagnostic; got {diags:?}"
        );
    }
}

#[cfg(test)]
mod cross_module_callable_tests {
    use super::*;

    #[test]
    fn cross_module_kernel_likelihood_infers() {
        let helpers = flatppl_syntax::parse(
            "center = elementof(reals)\nspread = elementof(posreals)\n\
             obs_kernel = functionof(Normal(mu = add(center, _x_), sigma = spread), center = center, spread = spread, x = _x_)",
        ).expect("helpers");
        let mut bundle = ModuleBundle::new();
        bundle.insert("helpers.flatppl", std::sync::Arc::new(helpers));
        let mut model = flatppl_syntax::parse(
            "a = elementof(reals)\nhelpers = load_module(\"helpers.flatppl\", center = a)\n\
             input_data = 2.5\nL = likelihoodof(helpers.obs_kernel, input_data)",
        )
        .expect("model");
        let diags = infer_module(&mut model, &bundle, Level::Normalization);
        let lb = model
            .bindings()
            .find(|(_, b)| model.resolve(b.name) == "L")
            .expect("binding `L` not found")
            .1
            .rhs;
        let ty = model.type_of(lb);
        // Pin the concrete result: a `%likelihood` whose observation domain is
        // the kernel body's measure domain — `Normal(...)` is real-valued, so
        // `obstype` is `(%scalar real)`. A bare `Kernel`, a wrong obstype, or
        // `Any` would all fail here (the negative `!Deferred` check would not).
        assert!(
            matches!(
                ty,
                Some(flatppl_core::Type::Likelihood { obstype, .. })
                    if **obstype == flatppl_core::Type::Scalar(flatppl_core::ScalarType::Real)
            ),
            "L should be a Likelihood over (%scalar real); got {ty:?}; diags {diags:?}"
        );
    }

    /// Gold-standard parity guard: applying a cross-module reified callable must
    /// produce an IDENTICAL result type to applying the same callable defined
    /// locally. This pins that approach (a) — riding the dependency's
    /// body-result type over `Resolved` — never diverges from the single-module
    /// `reified_result_type` path. (Substituting `center = a` cross-module
    /// changes the value's *location*, not its TYPE, so the types must match.)
    ///
    /// Parity is asserted on the RENDERED types, not on the `Type` values: an
    /// input name is a `Symbol`, and the two modules intern independently, so
    /// equal `Symbol` indices across them would be a coincidence rather than
    /// agreement (`display_type` resolves the names).
    #[test]
    fn cross_module_callable_matches_local_application() {
        // Local: the kernel and its likelihood inlined in one module.
        let mut local = flatppl_syntax::parse(
            "center = elementof(reals)\nspread = elementof(posreals)\n\
             obs_kernel = functionof(Normal(mu = add(center, _x_), sigma = spread), center = center, spread = spread, x = _x_)\n\
             input_data = 2.5\nL = likelihoodof(obs_kernel, input_data)",
        )
        .expect("local");
        let _ = infer_module(&mut local, &ModuleBundle::new(), Level::Normalization);
        let l_local = local
            .bindings()
            .find(|(_, b)| local.resolve(b.name) == "L")
            .expect("binding `L` not found in local")
            .1
            .rhs;
        let local_ty = local.type_of(l_local).cloned();

        // Cross-module: the same kernel in a loaded dependency.
        let helpers = flatppl_syntax::parse(
            "center = elementof(reals)\nspread = elementof(posreals)\n\
             obs_kernel = functionof(Normal(mu = add(center, _x_), sigma = spread), center = center, spread = spread, x = _x_)",
        )
        .expect("helpers");
        let mut bundle = ModuleBundle::new();
        bundle.insert("helpers.flatppl", std::sync::Arc::new(helpers));
        let mut model = flatppl_syntax::parse(
            "a = elementof(reals)\nhelpers = load_module(\"helpers.flatppl\", center = a)\n\
             input_data = 2.5\nL = likelihoodof(helpers.obs_kernel, input_data)",
        )
        .expect("model");
        let _ = infer_module(&mut model, &bundle, Level::Normalization);
        let l_cross = model
            .bindings()
            .find(|(_, b)| model.resolve(b.name) == "L")
            .expect("binding `L` not found in cross-module model")
            .1
            .rhs;
        let cross_ty = model.type_of(l_cross).cloned();

        let local_ty = local_ty.expect("local infer failed");
        let cross_ty = cross_ty.expect("cross infer failed");
        assert_eq!(
            local.display_type(&local_ty),
            model.display_type(&cross_ty),
            "cross-module callable application must match local application"
        );
    }
}

#[cfg(test)]
mod diag_anchor_tests {
    use super::*;
    use flatppl_core::{Binding, Module, Node, Ref, RefNs, Span};

    /// Build a module programmatically: one binding `y` whose RHS is a
    /// `SelfMod` reference to the undeclared name `nope`.  The parser can
    /// never produce this configuration (it only emits `SelfMod` refs for
    /// names on some LHS, which always get a corresponding binding), so we
    /// construct the IR directly via `flatppl_core`.
    fn module_with_dangling_ref() -> (Module, Span) {
        let mut m = Module::default();
        let nope_sym = m.intern("nope");
        let y_sym = m.intern("y");
        // The ref node — this is the "offending node" the diagnostic should anchor to.
        let ref_span = Span { start: 8, end: 12 }; // offset into "y = add(nope, 1)"
        let ref_id = m.alloc(Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name: nope_sym,
        }));
        m.set_span(ref_id, ref_span);
        m.add_binding(Binding {
            name: y_sym,
            rhs: ref_id,
            doc: None,
            public: true,
            synthetic: false,
        });
        (m, ref_span)
    }

    #[test]
    fn unresolved_reference_diagnostic_is_anchored() {
        let (mut m, ref_span) = module_with_dangling_ref();
        let diags = infer_with(&mut m, Level::Type);
        let unresolved = diags
            .iter()
            .find(|d| d.message.contains("unresolved reference"))
            .expect("an unresolved-reference diagnostic");
        let node = unresolved.node.expect("diagnostic carries a node anchor");
        let span = m.span_of(node).expect("anchored node has a span");
        assert_eq!(span, ref_span, "anchored span matches the ref node's span");
    }
}

#[cfg(test)]
mod infer_module_ext_tests {
    use super::*;
    use flatppl_core::{Mass, ScalarType, Type, ValueSet};

    /// RON source for a minimal external catalogue that defines one module
    /// `"myext"` with a single normalized real distribution `"MyDist"`.
    const MYEXT_RON: &str = r#"Catalogue(
        base: [],
        modules: [
            Module(name: "myext", version: "0.1", bindings: [
                Binding(name: "MyDist", sig: Distribution(
                    domain: Scalar(Real),
                    support: Reals,
                    mass: Normalized,
                )),
            ]),
        ],
    )"#;

    /// RON source for an external catalogue whose module name collides with
    /// the built-in `"particle-physics"` module.
    const COLLIDING_RON: &str = r#"Catalogue(
        base: [],
        modules: [
            Module(name: "particle-physics", version: "9.9", bindings: [
                Binding(name: "Dummy", sig: Distribution(
                    domain: Scalar(Real),
                    support: Reals,
                    mass: Normalized,
                )),
            ]),
        ],
    )"#;

    fn errors(diags: &[Diagnostic]) -> Vec<&Diagnostic> {
        diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect()
    }

    fn binding_ty<'m>(module: &'m flatppl_core::Module, name: &str) -> Option<&'m Type> {
        let rhs = module
            .bindings()
            .find(|(_, b)| module.resolve(b.name) == name)?
            .1
            .rhs;
        module.type_of(rhs)
    }

    /// An external module's distribution applied via `standard_module` infers
    /// to a normalized real measure — proving a third-party module resolves
    /// end-to-end without built-in catalogue changes.
    #[test]
    fn external_distribution_resolves_and_infers_measure() {
        let ext = parse_catalogue(MYEXT_RON).expect("myext parses");
        let bundle = ModuleBundle::new();
        let src = r#"
e = standard_module("myext", "0.1")
x = e.MyDist(0.0, 1.0)
"#;
        let mut module = flatppl_syntax::parse(src).expect("source parses");
        let diags = infer_module_ext(&mut module, &bundle, &[ext], Level::Normalization);

        assert!(
            errors(&diags).is_empty(),
            "no errors expected for a valid external module; got {diags:?}"
        );

        let ty = binding_ty(&module, "x");
        assert!(
            matches!(
                ty,
                Some(Type::Measure { domain, mass: Mass::Normalized })
                    if **domain == Type::Scalar(ScalarType::Real)
            ),
            "x should be Measure(Real, Normalized); got {ty:?}"
        );

        let rhs = module
            .bindings()
            .find(|(_, b)| module.resolve(b.name) == "x")
            .unwrap()
            .1
            .rhs;
        let vset = module.valueset_of(rhs).cloned();
        assert_eq!(
            vset,
            Some(ValueSet::Reals),
            "x's support should be Reals; got {vset:?}"
        );
    }

    /// An external catalogue whose module name collides with a built-in module
    /// surfaces a `"duplicate standard module"` error diagnostic.  The
    /// built-in wins: the colliding external entry is shadowed, so a reference
    /// to the built-in binding (`hepphys.CrystalBall`) still resolves to the
    /// built-in type (`Measure{real, Normalized}`).
    #[test]
    fn collision_with_builtin_emits_error_diagnostic() {
        let colliding = parse_catalogue(COLLIDING_RON).expect("colliding parses");
        let bundle = ModuleBundle::new();
        let src = r#"
hepphys = standard_module("particle-physics", "0.1")
y = hepphys.CrystalBall(0.0, 1.0, 1.5, 2.0)
"#;
        let mut module = flatppl_syntax::parse(src).expect("source parses");
        let diags = infer_module_ext(&mut module, &bundle, &[colliding], Level::Normalization);

        let collision_errors: Vec<_> = diags
            .iter()
            .filter(|d| {
                d.severity == Severity::Error && d.message.contains("duplicate standard module")
            })
            .collect();
        assert!(
            !collision_errors.is_empty(),
            "expected a 'duplicate standard module' error; got {diags:?}"
        );
        assert!(
            collision_errors
                .iter()
                .any(|d| d.message.contains("particle-physics")),
            "collision error should name the colliding module; got {collision_errors:?}"
        );

        // Built-in wins: despite the collision, `hepphys.CrystalBall` must
        // still resolve to the built-in type — the external entry is shadowed,
        // never merged.  A regression that ejects the catalogue on collision
        // would leave `y` as Deferred or Failed.
        let ty = binding_ty(&module, "y");
        assert!(
            matches!(
                ty,
                Some(Type::Measure { domain, mass: Mass::Normalized })
                    if **domain == Type::Scalar(ScalarType::Real)
            ),
            "built-in wins: y should be Measure(Real, Normalized) despite the collision; got {ty:?}"
        );
    }

    /// `infer_module_ext` with an empty external slice produces identical
    /// results to `infer_module` on the same input.
    #[test]
    fn empty_external_is_equivalent_to_infer_module() {
        let src = r#"
hepphys = standard_module("particle-physics", "0.1")
y = hepphys.CrystalBall(0.0, 1.0, 1.5, 2.0)
"#;
        let bundle = ModuleBundle::new();

        let mut m_base = flatppl_syntax::parse(src).expect("parses");
        let diags_base = infer_module(&mut m_base, &bundle, Level::Normalization);

        let mut m_ext = flatppl_syntax::parse(src).expect("parses");
        let diags_ext = infer_module_ext(&mut m_ext, &bundle, &[], Level::Normalization);

        let ty_base = binding_ty(&m_base, "y").cloned();
        let ty_ext = binding_ty(&m_ext, "y").cloned();

        assert_eq!(
            ty_base, ty_ext,
            "empty-external infer_module_ext must match infer_module"
        );
        assert_eq!(
            errors(&diags_base).len(),
            errors(&diags_ext).len(),
            "error counts must match"
        );
    }
}

/// `div` / `mod` are integer-domain (spec §07): a real or complex operand is a
/// static error, integer operands type to `integer`, and real division stays
/// available as the separate `divide` op.
#[cfg(test)]
mod int_domain_div_mod_tests {
    use super::*;
    use flatppl_core::{ScalarType, Type};

    fn infer_src(src: &str) -> (flatppl_core::Module, Vec<Diagnostic>) {
        let mut module = flatppl_syntax::parse(src).expect("source parses");
        let diags = infer_with(&mut module, Level::Normalization);
        (module, diags)
    }

    fn errs(diags: &[Diagnostic]) -> Vec<&Diagnostic> {
        diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect()
    }

    fn ty<'m>(module: &'m flatppl_core::Module, name: &str) -> Option<&'m Type> {
        let rhs = module
            .bindings()
            .find(|(_, b)| module.resolve(b.name) == name)?
            .1
            .rhs;
        module.type_of(rhs)
    }

    #[test]
    fn real_operand_to_div_is_an_integer_domain_error() {
        // One real operand (arg 1), one integer (arg 2): exactly one error,
        // anchored to the real operand — pins the per-operand check.
        let (_m, diags) = infer_src("a = 7.0\nb = 2\nq = div(a, b)\n");
        let e = errs(&diags);
        assert_eq!(e.len(), 1, "one error expected; got {diags:?}");
        assert!(
            e[0].message.contains("`div` is integer-domain")
                && e[0].message.contains("argument 1 is real")
                && e[0].message.contains("use `divide` for real division"),
            "message should name argument 1 (real) + the divide hint; got {:?}",
            e[0].message
        );
    }

    #[test]
    fn real_operand_to_mod_is_an_integer_domain_error() {
        let (_m, diags) = infer_src("a = 7\nb = 2.0\nr = mod(a, b)\n");
        let e = errs(&diags);
        assert_eq!(e.len(), 1, "one error expected; got {diags:?}");
        assert!(
            e[0].message.contains("`mod` is integer-domain")
                && e[0].message.contains("argument 2 is real"),
            "message should name argument 2 (real); got {:?}",
            e[0].message
        );
        // `mod` is not real division, so it carries no `divide` hint.
        assert!(!e[0].message.contains("use `divide`"));
    }

    #[test]
    fn both_real_operands_flag_each_argument() {
        // Both operands real → one diagnostic per offending operand.
        let (_m, diags) = infer_src("a = 7.0\nb = 2.0\nq = div(a, b)\n");
        assert_eq!(
            errs(&diags).len(),
            2,
            "both operands flagged; got {diags:?}"
        );
    }

    #[test]
    fn integer_operands_to_div_mod_type_to_integer_with_no_error() {
        let (m, diags) = infer_src("a = 7\nb = 2\nq = div(a, b)\nr = mod(a, b)\n");
        assert!(errs(&diags).is_empty(), "no errors expected; got {diags:?}");
        assert_eq!(ty(&m, "q"), Some(&Type::Scalar(ScalarType::Integer)));
        assert_eq!(ty(&m, "r"), Some(&Type::Scalar(ScalarType::Integer)));
    }

    #[test]
    fn divide_keeps_real_division_no_integer_domain_check() {
        let (m, diags) = infer_src("a = 7.0\nb = 2.0\nq = divide(a, b)\n");
        assert!(errs(&diags).is_empty(), "no errors expected; got {diags:?}");
        assert_eq!(ty(&m, "q"), Some(&Type::Scalar(ScalarType::Real)));
    }

    #[test]
    fn broadcast_div_mod_keep_the_integer_operand_domain() {
        // Collection cells and held scalars have the same domain as an
        // ordinary call; positional and named broadcasts must agree.
        for call in [
            "div.([7.0, 8.0], 2)",
            "broadcast(mod, a = [7, 8], b = 2.0)",
            "broadcast(div, b = [complex(2, 1)], a = 7)",
            "mod.([7, 8], complex(2, 1))",
            "div(complex(7, 1), 2)",
            "mod(7, complex(2, 1))",
            "div.(7.0, 2)",
        ] {
            let (_, diags) = infer_src(&format!("q = {call}\n"));
            assert!(
                errs(&diags)
                    .iter()
                    .any(|d| d.node.is_some() && d.message.contains("integer-domain")),
                "{call} must report its non-integer operand: {diags:?}",
            );
        }
    }

    #[test]
    fn integer_broadcasts_type_the_cells_and_preserve_real_division() {
        let (m, diags) = infer_src(
            "q = div.([7, -7], 2)\n\
             r = broadcast(mod, b = [2, 3], a = true)\n\
             scalar = mod.(7, 2)\n\
             ratio = divide.([7.0, 8.0], 2)\n",
        );
        assert!(errs(&diags).is_empty(), "{diags:?}");
        assert_eq!(ty(&m, "scalar"), Some(&Type::Scalar(ScalarType::Integer)));
        for (name, scalar) in [
            ("q", ScalarType::Integer),
            ("r", ScalarType::Integer),
            ("ratio", ScalarType::Real),
        ] {
            assert_eq!(
                ty(&m, name),
                Some(&Type::Array {
                    shape: Box::new([flatppl_core::Dim::Static(2)]),
                    elem: Box::new(Type::Scalar(scalar)),
                }),
            );
        }
    }
}

/// Indices of source bins that intersect a fixed interval.
/// Interior bins are right-open and the last bin is closed.
pub fn selected_bins(
    edges: &[f64],
    lo: f64,
    lo_open: bool,
    hi: f64,
) -> impl Iterator<Item = usize> + '_ {
    let count = edges.len().saturating_sub(1);
    edges.windows(2).enumerate().filter_map(move |(i, edge)| {
        let (a, b) = (edge[0], edge[1]);
        let starts = a <= hi;
        let ends = if i + 1 == count { b >= lo } else { b > lo };
        (lo <= hi && starts && ends && !(lo_open && b <= lo)).then_some(i)
    })
}
