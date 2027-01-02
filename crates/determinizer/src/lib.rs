//! FlatPPL → FlatPDL determiniser: a greedy directional legalizer that eliminates
//! the measure layer, leaving deterministic ops + the six `builtin_*` primitives.
//! Type-level transform — flatppl-rust does not evaluate densities.
mod canon;
mod chain;
mod conformance;
mod crossmodule;
mod density;
pub use density::references_conflict;
mod disintegrate;
mod driver;
mod extras;
mod free_draw;
mod graph_calls;
mod inspection;
mod invert;
mod jointchain;
mod kernel;
mod log_mass;
mod marginal;
mod pathwise;
mod preparation;
mod primitives;
pub use inspection::{InspectionTerm, inspection_query};
mod query_analysis;
mod refuse;
mod sample;
mod stdfn;
mod surface_integrals;
mod volume;
pub use canon::{
    has_alias_chains, prepare_serialization, resolve_alias_chains, resolve_fixed_values,
};
pub use conformance::{is_flatpdl, is_flatpdl_with_options};
pub use crossmodule::{Grafted, Import, graft_imports};
pub use disintegrate::{rewrite_restrict, split_disintegrate};
#[doc(hidden)]
pub use driver::extract_checks;
pub use driver::{
    SamplingObserver, desugar_restrict_and_disintegrate, determinize, determinize_before_ad,
    determinize_with, determinize_with_options, determinize_with_options_and_report,
    determinize_with_options_and_rules, determinize_with_options_report_and_rules,
    determinize_with_roots, determinize_with_sampling_report,
    determinize_with_sampling_report_and_rules, lowered_stage, prepare_graph_requests,
};
pub use flatppl_model_analysis::{
    AnalysisError, ConjugateMatch, ConjugateRowId, CoordinatePrecision, GaussianProjection,
    GroupPartition, IncrementalScorePlan, IncrementalTerm, InputArray, InputCell, InputPath,
    ModelAnalysis, NormalCoordinate, NormalCoordinateQueries, NormalCoordinatesQueries, OutputTerm,
    PreparationOptions, PreparedLikelihood, RealPrecision, ReductionDecision, ReductionOutcome,
    ReductionReport, browser_gaussian_regression, browser_poisson_rates, compact_count_scores,
    gaussian_blocks, gaussian_projection, geometric_projection, likelihood_projection,
    prepare_fixed_likelihood, prepare_fixed_likelihood_for_precision, prepare_mergeable_likelihood,
    repeated_pairs, sufficient_statistics, sufficient_statistics_for_target,
    sufficient_statistics_with_report,
};
pub use graph_calls::specialize as specialize_graph_calls;
pub use pathwise::pathwise_transport;
pub use sample::isolate_query_draws;

pub use flatppl_model_analysis::posterior::gaussian_block::update as gaussian_posterior_block;
pub use flatppl_model_analysis::posterior::{conjugate_product, conjugate_update};
pub use flatppl_optimise::{RulePolicy, RuleSelector};
pub use marginal::match_conjugate_marginal;
pub use preparation::{
    prepare_likelihood, prepare_likelihood_with_options, prepare_likelihood_with_report,
};
pub use query_analysis::{
    analyze_model, prepare_incremental_score, prepare_normal_coordinate,
    prepare_normal_coordinate_at_path, prepare_normal_coordinates, projected_child,
};
pub use refuse::{NonConformKind, NonConformance, RefuseError};
pub use stdfn::expand_spline;
pub use surface_integrals::reify_numerical_integrals;

/// Deterministic standard functions a backend lowers without portable expansion.
/// The default keeps the backend-independent FlatPDL form.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoweringOptions<'a> {
    /// Skip optional graph optimizations before and after measure lowering.
    pub disable_optimizations: bool,
    /// Leave independent likelihood factors unreduced.
    pub disable_sufficient_statistics: bool,
    /// Skip the portable rules of the lowered stage. A backend that reads the
    /// laws of the lowered module, such as StableHLO, runs its own. A caller
    /// that reduces the likelihood after determinizing runs `lowered_stage`
    /// after its reductions.
    pub disable_lowered_stage: bool,
    /// Share regular grouped Normal scale reciprocals across residual terms.
    pub share_normal_scale: bool,
    pub retain_standard_functions: &'a [flatppl_core::MemberId],
    /// Keep log-CDF subtraction opaque for fixed one-sided interval lanes.
    pub compact_log_cdf_difference: bool,
    /// Keep rand's (value, state) result even without a tuple projection.
    /// False preserves the legacy value-terminal convention.
    pub preserve_rand_tuple: bool,
    /// Admit compiler-only numerical integrals. Exact FlatPDL remains the default.
    pub numerical_integrals: bool,
    /// Admit the compiler-only ascending vector sort used by ordered sampling.
    pub vector_sort: bool,
    /// Admit compiler-only samplers for normalized restrictions and hurdle laws.
    pub restricted_sampling: bool,
    /// Target CDF support for scalar continuous constructors. None keeps the
    /// portable CDF rule. Missing CDFs use quadrature only with numerical_integrals.
    pub supports_cdf: Option<fn(&str) -> bool>,
}

impl LoweringOptions<'_> {
    pub(crate) fn retains(&self, member: flatppl_core::MemberId) -> bool {
        self.retain_standard_functions.contains(&member)
    }
}
