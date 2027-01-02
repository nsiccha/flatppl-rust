//! Statistical analysis of typed FlatPPL modules. Structural factor planning uses
//! the target's explicit input boundary. Scalar conjugacy uses the query's observed
//! draws. Query analysis and preparation take FlatPDL.

mod ancestry;
mod conjugacy;
mod dependencies;
pub mod fixed_values;
mod incremental;
mod normal_coordinates;
pub mod posterior;
pub mod record_marginals;
mod sufficient_statistics;

pub use ancestry::{StochasticAncestor, measure_stochastic_ancestors, sole_named_ancestor};
pub use conjugacy::{ConjugateMatch, ConjugateRowId, match_conjugate_marginal};
pub use dependencies::{
    AnalysisError, InputArray, InputCell, InputPath, ModelAnalysis, NormalCoordinate, OutputTerm,
    analyze_lowered_query, references_latent,
};

pub use incremental::{IncrementalScorePlan, IncrementalTerm, prepare_incremental_score};
/// Floating-point arithmetic used to emit a prepared query.
#[derive(Clone, Copy, Debug)]
pub enum RealPrecision {
    F32,
    F64,
}

/// Arithmetic used to validate a coordinate map and emit its companions.
/// Coordinate checks describe a point in this precision.
pub use RealPrecision as CoordinatePrecision;
pub use normal_coordinates::{
    NormalCoordinateQueries, NormalCoordinatesQueries, prepare_normal_coordinate,
    prepare_normal_coordinate_at_path, prepare_normal_coordinates,
};

pub use sufficient_statistics::{
    GaussianProjection, GroupPartition, IidNormalPlan, PreparationError, PreparationOptions,
    PreparedLikelihood, ReductionDecision, ReductionOutcome, ReductionReport,
    browser_gaussian_regression, browser_poisson_rates, compact_count_scores, gaussian_blocks,
    gaussian_projection, geometric_projection, likelihood_projection, plan_iid_normal,
    prepare_fixed_likelihood, prepare_fixed_likelihood_for_precision, prepare_likelihood,
    prepare_likelihood_with_options, prepare_likelihood_with_report, prepare_mergeable_likelihood,
    repeated_pairs, sufficient_statistics, sufficient_statistics_for_target,
    sufficient_statistics_with_report,
};
