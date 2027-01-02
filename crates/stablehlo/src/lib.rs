//! `flatppl-stablehlo` — prints textual StableHLO from post-`determinize`
//! FlatPDL.
//!
//! This crate only *emits*: it takes a FlatPDL [`Module`] (the deterministic
//! profile produced by `flatppl-determinizer`, which has already eliminated
//! the measure layer) and lowers it to StableHLO's textual MLIR dialect. It
//! never determinizes on its own — callers run `flatppl_determinizer::determinize`
//! first, and `emit` refuses (never mis-lowers) if the input still carries
//! measure-layer constructs.
//!
//! The crate is a walk-and-print emitter: [`mlir_type_of`]/[`MlirTy`] map
//! FlatPDL `Type`/`Dim` to MLIR `tensor<…>` types, [`Emitter`] does SSA
//! bookkeeping (the `NodeId` → `Value` memo map, `stablehlo.rng`, and a typed
//! op-helper API — elementary ops, CHLO special functions, reductions, matrix
//! helpers, and `finish`'s module/func assembly), `ops::lower_builtin` maps
//! every non-distribution `Call` head to its op sequence, and `registry.rs`
//! holds the distribution registry: a ctor-name-keyed table from a
//! distribution constructor (e.g. `Normal`) to its closed-form `logpdf` and
//! `sample` builders, covering every distribution in the spec's base catalogue.
//!
//! `modes.rs` builds the two emitted programs `emit` routes to:
//! `modes::emit_logdensity_abi` (`Mode::LogDensity`, the `@logdensity`
//! function) and `modes::emit_sample_abi` (`Mode::Sample`, the `@sample`
//! function, `mu + sigma * Z`-style reparameterised sampling seeded via
//! `Emitter::rng`).
//!
//! # The `inputs` / `outputs` compilation ABI
//!
//! FlatPDL carries no marker for "which binding is a function argument" or
//! "which is the result", so a model designates them explicitly with two
//! reserved top-level bindings — `inputs = …` and `outputs = …`, each a single
//! value or a tuple. **Tuple order is the ABI order** of the emitted function.
//! The host (`flatppl stablehlo`) roots dead-code elimination on
//! `{inputs, outputs}` (keeping the outputs' backward cone plus the declared
//! inputs) and the emitter reads the ABI off the determinized module
//! (`modes::read_abi` → `modes::emit_logdensity_abi` / `emit_sample_abi`). The
//! ABI is **required for both modes**: a module declaring neither reserved
//! binding is refused — the older last-public-binding / source-order query
//! heuristic has been removed, so there is no fallback.
//!
//! Each `inputs` entry becomes a `func.func` argument, typed by phase (spec
//! §04):
//! - an `elementof` parameter → an argument in its inferred element kind (an
//!   integer-domain parameter such as `posintegers` arrives as a `tensor<i32>`
//!   argument and is converted to float only where it enters real-valued math);
//! - an `external(S)` input → an argument typed from `S`;
//! - a `load_data(source, valueset)` input → argument(s) shaped from the
//!   declared `valueset`, never from reading `source` (spec §07 `load_data`:
//!   "`valueset` fully determines the result's shape"; §13
//!   `sec:determinization-signature`: "function argument (shape from its
//!   `valueset`, contents at runtime)"). The emitter never opens the file, so a
//!   model emits whether or not the source exists. `anything` declares no shape
//!   and refuses;
//! - any other fixed-phase binding, `rnginit(seed)` included → an argument
//!   "replacing the computed value" (§13's phase table). §13 states the
//!   relaxation outright: "Fixed values do not change after module
//!   initialization; listing one in `inputs` relaxes this: the caller supplies
//!   the value on each call." So a binding whose value the emitter could have
//!   baked is a runtime argument once it is declared.
//!
//! **Every declared element becomes an argument, once.** An `inputs` element
//! that names no binding refuses, as does a repeated one, and the emitted
//! argument list is checked against the declared count. Silently dropping an
//! element used to shrink the signature at exit 0 (`inputs = (mu, 1.0)`
//! declared two arguments and emitted one), so every caller was wrong with no
//! diagnostic.
//!
//! **Orientation is absent from the emitted signature, deliberately.** §03 makes
//! a transposed vector a distinct type from a one-dimensional array, but MLIR has
//! no such distinction: a `TVector{N}` argument or result renders
//! `tensor<Nxf32>`, indistinguishable from a column of the same length. So a
//! caller cannot tell from the signature whether an argument is a row or a
//! column, and a `@logdensity` whose output is a transposed vector looks exactly
//! like one returning a column. This is not a wrong number — the orientation is
//! enforced inside the emitter, where `crate::ops` reads the INFERRED types (a
//! row/column mix refuses, whether spelled `*`, `.+`, a comparison or an `ifelse`
//! branch pair) — it is a limit of what the boundary can express. A host that
//! needs the distinction must carry it out of band.
//!
//! ## Aggregate results flatten depth-first at the function boundary
//!
//! Inside the emitter a record is an ordered map of field name to value, in
//! declared field order, and a field may itself be a record (spec §03
//! "Records"). A table is the record of its columns, each column carrying the
//! row axis first (§03 "Tables"). A function boundary never sees a record: an
//! input or output record becomes one `func.func` argument or result per tensor
//! leaf, depth-first in declared field order. No `stablehlo.tuple` is used.
//!
//! An `inputs` entry whose type is a table (`cartpow(cartprod(a = S1, b = S2,
//! …), N)`) or a record (`cartprod(a = S1, …)`) therefore becomes several
//! arguments — a scalar column of an `N`-row table is `tensor<N×f32>`, a
//! `cartpow(reals, k)` column is `tensor<N×k×f32>`, a scalar field of a record
//! is `tensor<f32>`, and a nested record field contributes its own leaves in
//! place. Field access (`data.y`, `p.inner.v`) resolves to that leaf's
//! argument. Argument numbering is positional over the flattened list, so an
//! entry after a destructured one shifts by its leaf count.
//! A promoted fixed tuple input follows the same depth-first convention in
//! positional order. Its projections read the corresponding runtime arguments.
//!
//! An output whose value is a record — a `record(...)`, a §07 table reduction,
//! a table row `t[i]`, a record-valued `ifelse` or broadcast — contributes one
//! result per leaf in the same order. The CLI writes no metadata, so this
//! order is the ABI; `flatppl-host`'s query `Schema` records the field path of
//! each leaf.
//! A tuple output contributes its components in positional order, recursively
//! flattening tuple and record components into the same tensor result list.
//!
//! `inputs` is authoritative and exhaustive: every `elementof` parameter in
//! the module must be listed, or emission refuses. Each `outputs` entry is a
//! deterministic FlatPDL result in declared order — a `logdensityof(M, point)`
//! density query, or (`Mode::Sample`) a sampled value.
//!
//! ## `Mode::Sample` results are positional
//!
//! `@sample` threads a `%key : tensor<2xui64>` rng argument (spec §07 `rand`)
//! and emits ONE `func.func` result per declared output, in declared order,
//! plus the final RNG state — appended unless an output already names it. §13
//! output reduction licenses several sampled outputs directly ("Sampled outputs
//! consume the RNG-state input sequentially in `outputs` order … an exported
//! RNG state is the state after the last sampled output"), so `outputs =
//! (v1, v2, s3)` emits three results. A record-shaped output contributes one
//! result per tensor leaf, depth-first in declared field order.
//!
//! Results are never wrapped in a `stablehlo.tuple`. A tuple-typed result
//! fails `hlo_call` import in Enzyme-JAX before any gradient runs, while a
//! multi-result `func.func` imports, executes and differentiates.
//!
//! ## Worked examples
//!
//! Ordered arguments, single result — `inputs` names the three parameters, so
//! they become `%arg0..%arg2` in that order:
//!
//! ```text
//! alpha = elementof(reals)
//! beta  = elementof(reals)
//! sigma = elementof(posreals)
//! mu    = alpha .+ beta .* [1.0, 2.0]
//! y     = draw(Normal.(mu, sigma))
//! inputs  = (alpha, beta, sigma)
//! outputs = logdensityof(lawof(record(y = y)), record(y = [1.1, 2.2]))
//! ```
//! →
//! ```mlir
//! func.func @logdensity(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<f32>) -> tensor<f32>
//! ```
//!
//! Multiple outputs — the function returns a tuple in `outputs` order (here the
//! likelihood and the posterior, both a function of the one input `mu`):
//!
//! ```text
//! mu = elementof(reals)
//! inputs  = mu
//! outputs = (logdensityof(L, record(a = mu)), logdensityof(post, record(a = 0.5)))
//! ```
//! →
//! ```mlir
//! func.func @logdensity(%arg0: tensor<f32>) -> (tensor<f32>, tensor<f32>)
//! ```
//!
//! Data as a runtime argument — a `load_data` input listed in `inputs` is a
//! tensor shaped from its `valueset`, so one compiled module scores any
//! 3-vector without re-emitting; its values are not constants:
//!
//! ```text
//! mu = elementof(reals)
//! y  = load_data("d.csv", cartpow(reals, 3))
//! inputs  = (mu, y)
//! outputs = logdensityof(post, record(a = mu))
//! ```
//! →
//! ```mlir
//! func.func @logdensity(%arg0: tensor<f32>, %arg1: tensor<3xf32>) -> tensor<f32>
//! ```
//!
//! One CSV holding several columns — the single `data` entry destructures into
//! its two columns in declared order, so `data.y` is `%arg2`:
//!
//! ```text
//! mu   = elementof(reals)
//! data = load_data("d.csv", cartpow(cartprod(x = reals, y = reals), 3))
//! inputs  = (mu, data)
//! outputs = logdensityof(L, record(a = mu))
//! ```
//! →
//! ```mlir
//! func.func @logdensity(%arg0: tensor<f32>, %arg1: tensor<3xf32>, %arg2: tensor<3xf32>) -> tensor<f32>
//! ```
//!
//! A column of 3-vectors against a vector parameter — the `x` column is
//! `tensor<4x3xf32>` and `x_data * beta` is a matrix product (spec §07 "Linear
//! algebra"), one `stablehlo.dot_general`. `x_data` is not an argument: the
//! query point pins it to `data.x`, so it is substituted away:
//!
//! ```text
//! beta   = elementof(cartpow(reals, 3))
//! x_data = elementof(cartpow(reals, [4, 3]))
//! means  = alpha .+ x_data * beta
//! data   = load_data("d.json", cartpow(cartprod(x = cartpow(reals, 3), y = reals), 4))
//! inputs  = (alpha, beta, sigma, data)
//! outputs = logdensityof(L, record(alpha = alpha, beta = beta, sigma = sigma, x_data = data.x))
//! ```
//! →
//! ```mlir
//! func.func @logdensity(%arg0: tensor<f32>, %arg1: tensor<3xf32>, %arg2: tensor<f32>,
//!                       %arg3: tensor<4x3xf32>, %arg4: tensor<4xf32>) -> tensor<f32>
//! ```
//!
//! Caveat for `load_module` query modules: an `inputs` parameter's *binding*
//! name must not shadow a binding of the loaded model (a bare `alpha` scoring a
//! model that itself binds `alpha` collides across the independent namespaces
//! and refuses) — give the free parameters distinct names (e.g. `t_alpha`) and
//! map them onto the variate field names in the `outputs` `record(…)`.
//!
//! See `crates/stablehlo/docs/inputs-outputs-abi.md` for the full reference —
//! every refusal rule and query-module usage.

mod aggregate;
mod approx;
mod arrays;
mod call_batch;
mod complex;
mod emitter;
mod indexing;
mod indices;
mod mlir;
mod modes;
mod norms;
mod ops;
mod order;
mod refuse;
mod registry;
mod runtime;
mod types;

pub use call_batch::BatchSpec;
pub use emitter::Emitter;
pub use flatppl_optimise::{RulePolicy, RuleSelector};
pub use mlir::{ElemKind, Lowered, MlirTy, Value};
pub use modes::signature::{QuerySignature, TensorField};
pub use modes::{check_query_inputs, check_query_inputs_for_dtype};
pub use refuse::EmitError;
pub use types::mlir_type_of;

use flatppl_core::member::members::{PyhfHelpers, SpecialFunctions, Splines};
use flatppl_core::{MemberId, Module, NodeId};

/// Which computation to emit: the model's log-density, or a sampling program.
pub enum Mode {
    LogDensity,
    Sample,
}

/// Floating-point element type for emitted StableHLO tensors.
#[derive(Clone, Copy)]
pub enum Dtype {
    F32,
    F64,
}

/// Lowering profile for the backend that runs the StableHLO. It selects
/// between equivalent lowerings; the output runs on any backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Target {
    #[default]
    Cpu,
    Gpu,
}

impl Target {
    /// Whether a prefix scan runs as a `stablehlo.while`: an affine `scan` and
    /// `cumsum` and kin. Otherwise both use a log-depth doubling scan. Measured
    /// 2026-11-05, f64, on spark (X925 cores, GB10) and an M4: on CPU the loop
    /// beats the doubling scan at a 1000-step scan by 3-6x and ties at 24
    /// steps; on GPU the doubling scan beats the loop by 7x at 24 steps and
    /// over 200x at 1000.
    pub(crate) fn serial_scans(self) -> bool {
        self == Target::Cpu
    }

    /// The longest scan that runs as straight-line steps instead of a loop. Measured
    /// 2026-12-07, f64, CPU: unrolled 3-, 6- and 8-step scans match or beat their loop
    /// (gradient 7.0 vs 7.9 us at 3 steps, 7.8 vs 9.0 us at 8), while the 32-step loop
    /// beats its unrolled form (19.9 vs 42.1 us). No measured scan has 9 to 31 steps,
    /// so the bound stays at the largest supported count. A GPU loop keeps the code
    /// size of one step.
    pub(crate) fn unrolled_scan_steps(self) -> u64 {
        match self {
            Target::Cpu => 8,
            Target::Gpu => 0,
        }
    }

    /// Whether Multinomial counts its trials in a `stablehlo.while`.
    /// Otherwise one `[n, k]` one-hot is summed over the trials. The draws are
    /// bit-identical. Measured 2026-11-05, f64, on spark: on GB10 the one-hot
    /// beats the loop 25x at n = 100, k = 10 and 9.7x at n = 1000, k = 100;
    /// on X925 cores the loop wins 1.8x at n = 1000, k = 100.
    pub(crate) fn serial_draw_counts(self) -> bool {
        self == Target::Cpu
    }
}

/// Emitter configuration. `dtype` defaults to [`Dtype::F32`] — the emitter
/// never assumes/hardcodes 64-bit floats. Restrictions for known Enzyme
/// limitations are enabled by default.
pub struct EmitOptions {
    /// Enable shared likelihood reductions and fixed-data emitter reductions.
    pub sufficient_statistics: bool,
    pub dtype: Dtype,
    /// Restrict lowering to avoid known Enzyme limitations.
    /// Refuse known unsupported paths. This does not invoke Enzyme or prove AD support.
    pub restrict_enzyme_compatible: bool,
    /// The module is a source derivative, which no Enzyme pass differentiates.
    /// Refusals that exist only for Enzyme's sake are lifted where the restricted
    /// lowering handles the case. The score can share work with its pullback.
    pub source_derivative: bool,
    /// Opt in to adaptive numerical integration. `None` requires exact lowering.
    pub integration: Option<IntegrationOptions>,
    /// Lowering profile. Values and derivatives do not depend on it.
    pub target: Target,
    /// Check distribution parameters against their declared value sets at run
    /// time (status 9). Constants are always checked at emit time.
    pub check_parameters: bool,
    /// Take derivatives on Stan's coupled forward-sensitivity steps, whose
    /// error norm covers odesolve's sensitivities too, so gradients match
    /// Stan's gradient call; values keep the value-only steps of Stan's
    /// `log_density`. Applies to logdensity mode and to host exports; sample
    /// mode refuses it. The sensitivities' Jacobian-vector products are
    /// `enzyme.fwddiff` operations, which need an Enzyme-JAX build whose
    /// `hlo_call` accepts Enzyme's dialect.
    pub ode_sensitivity_control: bool,
}

/// Error estimates for positive scalar integrals, evaluated in log space.
#[derive(Clone, Copy, Debug)]
pub struct IntegrationOptions {
    pub rtol: f64,
    pub atol: f64,
    pub max_intervals: u32,
}

impl Default for IntegrationOptions {
    fn default() -> Self {
        Self {
            rtol: 1e-5,
            atol: 0.0,
            max_intervals: 128,
        }
    }
}

impl EmitOptions {
    /// Compress the shared count coefficient before source AD would emit a
    /// digamma per observation. The GPU keeps the native pullbacks.
    pub fn prepare_source_ad(&self, score: Module, rules: &RulePolicy) -> Module {
        if self.sufficient_statistics && self.target == Target::Cpu {
            flatppl_optimise::optimise_count_tails(&score, rules).unwrap_or(score)
        } else {
            score
        }
    }

    pub fn lowering_options(&self) -> flatppl_determinizer::LoweringOptions<'static> {
        flatppl_determinizer::LoweringOptions {
            disable_sufficient_statistics: !self.sufficient_statistics,
            share_normal_scale: matches!((self.dtype, self.target), (Dtype::F32, Target::Gpu)),
            numerical_integrals: self.integration.is_some(),
            compact_log_cdf_difference: self.target == Target::Cpu,
            retain_standard_functions: if self.source_derivative {
                SOURCE_DERIVATIVE_RETAINED
            } else {
                LOWERING_OPTIONS.retain_standard_functions
            },
            ..LOWERING_OPTIONS
        }
    }
}

/// Source AD has derivative rules for these retained calls. It has none for the
/// pyhf helpers, so a source derivative reads their portable bodies.
const SOURCE_DERIVATIVE_RETAINED: &[MemberId] = &[
    MemberId::SpecialFunctions(SpecialFunctions::LogNdtr),
    MemberId::SpecialFunctions(SpecialFunctions::LogGammainc),
    MemberId::SpecialFunctions(SpecialFunctions::LogGammaincc),
    MemberId::Splines(Splines::InterpLinear),
    MemberId::Splines(Splines::InterpCubic),
    MemberId::Splines(Splines::InterpPchip),
    MemberId::Splines(Splines::BsplineBasis),
    MemberId::Splines(Splines::BsplineDerivative),
    MemberId::Splines(Splines::BsplineIntegral),
    MemberId::Splines(Splines::BsplinePenalty),
];

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            sufficient_statistics: true,
            dtype: Dtype::F32,
            restrict_enzyme_compatible: true,
            source_derivative: false,
            integration: None,
            target: Target::Cpu,
            check_parameters: true,
            ode_sensitivity_control: false,
        }
    }
}

/// Optimise a validated query for the selected backend. The returned node is
/// the updated `outputs` binding's RHS. Sampling retains its authored RNG walk.
pub fn optimise_query(m: &Module, opts: &EmitOptions) -> Option<(Module, NodeId)> {
    optimise_query_with_rules(m, opts, &RulePolicy::default())
}

/// Optimise a validated query using the caller's egglog rules.
pub fn optimise_query_with_rules(
    m: &Module,
    opts: &EmitOptions,
    rules: &RulePolicy,
) -> Option<(Module, NodeId)> {
    use flatppl_optimise::{Dtype as Precision, Target as Backend};

    let (outputs, binding) = m.bindings().find(|(_, b)| m.resolve(b.name) == "outputs")?;
    if modes::reaches_sample(m, binding.rhs) {
        return None;
    }
    let mut optimised = flatppl_optimise::optimise_stablehlo_with_rules(
        m,
        Some(&[binding.name]),
        match opts.target {
            Target::Cpu => Backend::Cpu,
            Target::Gpu => Backend::Gpu,
        },
        match opts.dtype {
            Dtype::F32 => Precision::F32,
            Dtype::F64 => Precision::F64,
        },
        opts.sufficient_statistics,
        rules,
    )?;
    if flatppl_determinizer::has_alias_chains(&optimised) {
        flatppl_determinizer::resolve_alias_chains(&mut optimised);
    }
    let rhs = optimised.binding(outputs).rhs;
    Some((optimised, rhs))
}

/// Keep these calls intact so the emitter can use model and modifier structure.
/// The default determinizer still expands their portable reference definitions.
pub const LOWERING_OPTIONS: flatppl_determinizer::LoweringOptions<'static> =
    flatppl_determinizer::LoweringOptions {
        compact_log_cdf_difference: false,
        disable_optimizations: false,
        disable_sufficient_statistics: false,
        // The emitter reads the laws, and the StableHLO rules run on them.
        disable_lowered_stage: true,
        share_normal_scale: false,
        preserve_rand_tuple: false,
        numerical_integrals: false,
        vector_sort: true,
        restricted_sampling: true,
        supports_cdf: Some(|ctor| {
            registry::lookup(ctor).is_some_and(|dist| dist.touniform.is_some())
        }),
        retain_standard_functions: &[
            MemberId::SpecialFunctions(SpecialFunctions::LogNdtr),
            MemberId::SpecialFunctions(SpecialFunctions::LogGammainc),
            MemberId::SpecialFunctions(SpecialFunctions::LogGammaincc),
            MemberId::Splines(Splines::InterpLinear),
            MemberId::Splines(Splines::InterpCubic),
            MemberId::Splines(Splines::InterpPchip),
            MemberId::Splines(Splines::BsplineBasis),
            MemberId::Splines(Splines::BsplineDerivative),
            MemberId::Splines(Splines::BsplineIntegral),
            MemberId::Splines(Splines::BsplinePenalty),
            MemberId::PyhfHelpers(PyhfHelpers::NormsysFactor),
            MemberId::PyhfHelpers(PyhfHelpers::HistosysShift),
            MemberId::PyhfHelpers(PyhfHelpers::SampleYields),
            MemberId::PyhfHelpers(PyhfHelpers::ExpectedCounts),
        ],
    };

/// Emit textual StableHLO for a determinized module. Pass [`LOWERING_OPTIONS`]
/// to `flatppl_determinizer::determinize_with_options` to retain calls with
/// specialized lowering. Portable fully expanded FlatPDL also remains valid.
/// Refuses if `m` still carries measure-layer constructs.
///
/// Requires the `inputs`/`outputs` compilation ABI (`modes::read_abi` is
/// `Some`) and routes to the mode builder for `mode`: [`Mode::LogDensity`] →
/// `modes::emit_logdensity_abi`, [`Mode::Sample`] → `modes::emit_sample_abi`.
/// A module declaring neither reserved binding is refused — the older
/// last-public-binding/source-order query heuristic has been removed, so there
/// is no fallback.
pub fn emit(m: &Module, mode: Mode, opts: &EmitOptions) -> Result<String, EmitError> {
    emit_with_rules(m, mode, opts, &RulePolicy::default())
}

/// Emit a determinized query using the caller's egglog rules. Use the same
/// policy during determinization to control its portable rewrites as well.
pub fn emit_with_rules(
    m: &Module,
    mode: Mode,
    opts: &EmitOptions,
    rules: &RulePolicy,
) -> Result<String, EmitError> {
    emit_inner(m, mode, opts, rules, None)
}

/// Emit a logdensity query and its ordered tensor ABI in the same pass.
pub fn emit_with_signature(
    m: &Module,
    opts: &EmitOptions,
    rules: &RulePolicy,
) -> Result<(String, QuerySignature), EmitError> {
    let mut signature = QuerySignature::default();
    let text = emit_inner(m, Mode::LogDensity, opts, rules, Some(&mut signature))?;
    Ok((text, signature))
}

fn emit_inner(
    m: &Module,
    mode: Mode,
    opts: &EmitOptions,
    rules: &RulePolicy,
    signature: Option<&mut QuerySignature>,
) -> Result<String, EmitError> {
    flatppl_determinizer::is_flatpdl_with_options(m, &opts.lowering_options())
        .map_err(|_| EmitError::whole("input is not FlatPDL (determinize first)"))?;
    // Retain declared result names even when a derivative aliases an input.
    let signature = signature.map(|s| (s, m));
    // The emitter reads fixed operands through one ref hop (`Emitter::resolve_ref_one`).
    let resolved;
    let m = if flatppl_determinizer::has_alias_chains(m) {
        let mut owned = m.clone();
        flatppl_determinizer::resolve_alias_chains(&mut owned);
        resolved = owned;
        &resolved
    } else {
        m
    };
    match modes::read_abi(m)? {
        Some(abi) => match mode {
            Mode::LogDensity => modes::emit_logdensity_abi(m, &abi, opts, rules, signature),
            Mode::Sample => modes::emit_sample_abi(m, &abi, opts, rules),
        },
        None => Err(EmitError::whole(
            "no inputs/outputs ABI declared; the last-public-binding query \
             heuristic has been removed — declare `inputs = (…)` and \
             `outputs = (…)` (typically in a query module) to designate the \
             compiled function's arguments and results",
        )),
    }
}
