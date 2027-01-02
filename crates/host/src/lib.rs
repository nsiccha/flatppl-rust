//! Immutable source contexts and typed StableHLO query exports for native hosts.
//!
//! A [`Context`] loads files or inline source and registers modules under explicit
//! import names. Loaded modules retain their source and import closure. Create a
//! new context to replace a registered definition or reload changed files.
//!
//! [`LoadedModule::compile`] lowers explicit FlatPPL `inputs` and `outputs` to
//! StableHLO plus a tensor ABI. The host chooses execution and differentiation.

pub use flatppl_autodiff::Mode as DerivativeMode;
pub use flatppl_determinizer::InspectionTerm;
mod analysis;
mod checks;
mod compiler;
mod constants;
mod data;
mod export;
mod formula;
mod incremental;
mod inspect;
mod mergeable;
mod normal_coordinates;
mod posterior;
mod readers;
mod supports;
mod transforms;

pub use analysis::QueryAnalysis;
pub use checks::validate_checks;
pub use compiler::{
    BindingInfo, Context, Diagnostic, LoadedModule, MathFormat, MathRow, Position,
    PreparedLikelihood,
};
pub use constants::{ArrayData, Constant};
pub use data::{DataError, load_fixed_data, load_fixed_data_for_dtype, resolve_data_sources};
pub use export::{Export, Field, RuntimeStatus, Schema};
pub use flatppl_determinizer::PreparationOptions;
pub use flatppl_determinizer::{
    AnalysisError, InputArray, InputCell, InputPath, ModelAnalysis, NormalCoordinate, OutputTerm,
    ReductionOutcome,
};
pub use flatppl_formula;
pub use flatppl_pyhf::{Auxiliary, Observations, PyhfOptions};
pub use flatppl_stablehlo::{
    BatchSpec, Dtype, EmitOptions, IntegrationOptions, RulePolicy, RuleSelector, Target,
};
pub use formula::{FormulaModel, FormulaTableSource, PreparedFormulaPrediction};
pub use incremental::{IncrementalScoreQueries, IncrementalTermQuery, ScoreRevisions, ScoreTicket};
pub use inspect::{BindingKind, Bound, Domain, DomainField, InputInfo};
pub use mergeable::MergeableLikelihood;
pub use normal_coordinates::{
    NormalCoordinateExports, PreparedNormalCoordinate, PreparedNormalCoordinates,
};
pub use posterior::{PosteriorSampling, PosteriorUpdate};
pub use transforms::TransformedQueries;
