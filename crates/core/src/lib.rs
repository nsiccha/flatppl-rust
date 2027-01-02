//! `flatppl-core` — the in-memory model for FlatPPL.
//!
//! The foundational crate every other `flatppl-*` crate depends on. It holds a
//! single **multi-level IR** (MLIR-style): sugar-stripped, construct-preserving
//! FlatPIR that can represent high-level constructs (`metricsum`, measures,
//! distributions) *and* their lowered forms — lowering between levels is a
//! separate, deliberate pass. No parsing or serialization lives here (see
//! `flatppl-syntax` for canonical FlatPPL and `flatppl-flatpir` for FlatPIR
//! S-expressions).
//!
//! Shape: a [`Module`] owns an [`Arena`] of [`Node`]s addressed by integer
//! handles ([`NodeId`] / [`BindingId`]), with analysis results (types, phases,
//! spans) in [`SecondaryMap`] side-tables. See `ARCHITECTURE.md` for the
//! rationale behind these choices.

pub mod builtin;
pub mod calling;
pub mod decimal;
pub mod depth;
pub mod graph;
pub mod id;
pub mod landau;
mod literal;
pub mod member;
mod module;
pub mod node;
mod packed;
pub mod query;
pub mod text;
pub mod ty;
pub mod voigt;
pub mod width_classes;

pub use builtin::{BuiltinId, CatalogueId, ConstRef, DistId};
pub use depth::{DEFAULT_MAX_DEPTH, Depth, TooDeep};
pub use id::{Arena, BindingId, Idx, Interner, NodeId, SecondaryMap, Spelled, Symbol};
pub use member::{MemberId, MemberRef, StdModule};
pub use module::{Binding, Doc, Markup, Module, Span};
pub use node::{
    Axis, Call, CallHead, Inputs, NamedArg, NamedKind, Node, Ref, RefNs, Scalar, Variance,
};
pub use packed::Packed;
pub use ty::{Dim, Mass, Phase, ScalarType, Type, ValueSet};

/// The FlatPPL language version this toolchain targets — the string stamped into
/// a generated module's `flatppl_compat` binding (spec §11). The whole ecosystem
/// is pinned to `0.1` pre-release (see `flatppl-dev/CONVENTIONS.md`, "Version
/// state"); this constant is the single source of truth for that value.
pub const FLATPPL_COMPAT: &str = "0.1";

/// Compiler-only positive integral: `(log_body, bound_point, lower, upper)`.
/// A bounded rectangle appends `(second_point, second_lower, second_upper)`.
/// Backends must explicitly admit numerical evaluation. This is not FlatPDL.
pub const LOG_INTEGRAL: &str = "%log_integral";
/// Log of the difference of two CDF values supplied in log space.
pub const LOG_CDF_DIFFERENCE: &str = "%log_cdf_difference";

/// Compiler-only integral of a nonnegative scalar body, returning its mass.
/// Uses the same coordinate and endpoint layout as `LOG_INTEGRAL`.
pub const MASS_INTEGRAL: &str = "%mass_integral";

/// Deferred log mass of a continuous constructor on `(lower, upper)`.
/// Determinization resolves `(constructor, lower, upper)` before FlatPDL checks.
pub const LOG_INTERVAL_MASS: &str = "%log_interval_mass";

/// Exact mass represented by its logarithm until query arguments have been substituted.
pub const MASS_FROM_LOG: &str = "%mass_from_log";

/// A real coordinate owned by one integral, with a unique integer token.
/// It has no value outside its owning integral and no source-language spelling.
pub const INTEGRATION_POINT: &str = "%integration_point";

/// Compiler-only ascending vector sort used by exact ordered-law sampling.
/// A backend must admit this intrinsic; it has no source-language spelling.
pub const SORT_VECTOR: &str = "%sort_vector";

/// Compiler-only `builtin_sample` tags for normalized restrictions and hurdle laws.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RestrictedSample {
    NormalInterval,
    CauchyHalfLine,
    LaplaceHalfLine,
    LogisticHalfLine,
    StudentTHalfLine,
    PositivePoisson,
    PositiveNegativeBinomial,
    HurdlePoisson,
    HurdleNegativeBinomial,
}

impl RestrictedSample {
    pub fn from_tag(tag: &str) -> Option<Self> {
        [
            Self::NormalInterval,
            Self::CauchyHalfLine,
            Self::LaplaceHalfLine,
            Self::LogisticHalfLine,
            Self::StudentTHalfLine,
            Self::PositivePoisson,
            Self::PositiveNegativeBinomial,
            Self::HurdlePoisson,
            Self::HurdleNegativeBinomial,
        ]
        .into_iter()
        .find(|sample| sample.tag() == tag)
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::NormalInterval => "%sample_normal_interval",
            Self::CauchyHalfLine => "%sample_cauchy_half_line",
            Self::LaplaceHalfLine => "%sample_laplace_half_line",
            Self::LogisticHalfLine => "%sample_logistic_half_line",
            Self::StudentTHalfLine => "%sample_student_t_half_line",
            Self::PositivePoisson => "%sample_positive_poisson",
            Self::PositiveNegativeBinomial => "%sample_positive_negative_binomial",
            Self::HurdlePoisson => "%sample_hurdle_poisson",
            Self::HurdleNegativeBinomial => "%sample_hurdle_negative_binomial",
        }
    }

    pub fn constructor(self) -> &'static str {
        match self {
            Self::NormalInterval => "Normal",
            Self::CauchyHalfLine => "Cauchy",
            Self::LaplaceHalfLine => "Laplace",
            Self::LogisticHalfLine => "Logistic",
            Self::StudentTHalfLine => "StudentT",
            Self::PositivePoisson | Self::HurdlePoisson => "Poisson",
            Self::PositiveNegativeBinomial | Self::HurdleNegativeBinomial => "NegativeBinomial",
        }
    }
}

/// Compiler-only `builtin_logdensityof` tags for a law whose parameter is a link
/// of `eta`: the law scored from `eta` directly. A backend that reads the laws
/// rewrites to them on its lowered stage; they have no source-language spelling
/// and no FlatPDL form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinkDensity {
    /// `Bernoulli(invlogit(eta))`.
    BernoulliLogit,
    /// `Binomial(n, invlogit(eta))`.
    BinomialLogit,
    /// `Poisson(exp(eta))`.
    PoissonLog,
    /// `ContinuedPoisson(exp(eta))`.
    ContinuedPoissonLog,
    /// `Categorical(softmax(eta))`.
    CategoricalLogit,
}

impl LinkDensity {
    pub const ALL: [Self; 5] = [
        Self::BernoulliLogit,
        Self::BinomialLogit,
        Self::PoissonLog,
        Self::ContinuedPoissonLog,
        Self::CategoricalLogit,
    ];

    pub fn from_tag(tag: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|law| law.tag() == tag)
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::BernoulliLogit => "%density_bernoulli_logit",
            Self::BinomialLogit => "%density_binomial_logit",
            Self::PoissonLog => "%density_poisson_log",
            Self::ContinuedPoissonLog => "%density_continued_poisson_log",
            Self::CategoricalLogit => "%density_categorical_logit",
        }
    }

    /// The law the tag scores.
    pub fn constructor(self) -> &'static str {
        match self {
            Self::BernoulliLogit => "Bernoulli",
            Self::BinomialLogit => "Binomial",
            Self::PoissonLog => "Poisson",
            Self::ContinuedPoissonLog => "ContinuedPoisson",
            Self::CategoricalLogit => "Categorical",
        }
    }

    /// The record fields of the tag, in order.
    pub fn fields(self) -> &'static [&'static str] {
        match self {
            Self::BinomialLogit => &["n", "eta"],
            _ => &["eta"],
        }
    }
}
