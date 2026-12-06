//! Identity of a built-in call head: the `base` namespace of spec §04 "Name
//! resolution", plus the compiler intrinsics that have no source spelling.
//!
//! Passes match on these ids, never on a spelled name. The spelling is data
//! at the edges: the parsers map name to id, and the printers map id to name.
//! Sync tests in `flatppl-infer` pin these lists to the grammars keyword list
//! and to the `catalogue.ron` rows.

use std::collections::HashMap;
use std::sync::OnceLock;

macro_rules! dist_ids {
    ($($variant:ident => $name:expr,)*) => {
        /// A spec §08 distribution constructor: one `Distribution` row of `catalogue.ron`.
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
        pub enum DistId {
            $($variant,)*
        }

        impl DistId {
            /// Every id, in declaration order.
            pub const ALL: &'static [DistId] = &[$(DistId::$variant,)*];

            /// The spelling of this id.
            pub const fn name(self) -> &'static str {
                match self {
                    $(DistId::$variant => $name,)*
                }
            }
        }
    };
}

macro_rules! builtin_ids {
    ($($variant:ident => $name:expr,)*) => {
        /// A built-in call head. A distribution constructor is [`BuiltinId::Dist`].
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
        pub enum BuiltinId {
            Dist(DistId),
            $($variant,)*
        }

        impl BuiltinId {
            /// Every id: the distributions first, then the rest in declaration order.
            pub fn all() -> impl Iterator<Item = BuiltinId> {
                DistId::ALL
                    .iter()
                    .map(|&d| BuiltinId::Dist(d))
                    .chain([$(BuiltinId::$variant,)*])
            }

            /// The spelling of this id.
            pub const fn name(self) -> &'static str {
                match self {
                    BuiltinId::Dist(d) => d.name(),
                    $(BuiltinId::$variant => $name,)*
                }
            }
        }
    };
}

dist_ids! {
Normal => "Normal",
GeneralizedNormal => "GeneralizedNormal",
Cauchy => "Cauchy",
StudentT => "StudentT",
Logistic => "Logistic",
VonMises => "VonMises",
Laplace => "Laplace",
LogNormal => "LogNormal",
Gamma => "Gamma",
InverseGamma => "InverseGamma",
ChiSquared => "ChiSquared",
Exponential => "Exponential",
Weibull => "Weibull",
Rayleigh => "Rayleigh",
Beta => "Beta",
Pareto => "Pareto",
Uniform => "Uniform",
Bernoulli => "Bernoulli",
Categorical => "Categorical",
Categorical0 => "Categorical0",
Binomial => "Binomial",
Geometric => "Geometric",
NegativeBinomial => "NegativeBinomial",
NegativeBinomial2 => "NegativeBinomial2",
Poisson => "Poisson",
MvNormal => "MvNormal",
Dirichlet => "Dirichlet",
Multinomial => "Multinomial",
Wishart => "Wishart",
InverseWishart => "InverseWishart",
LKJ => "LKJ",
LKJCholesky => "LKJCholesky",
BinnedPoissonProcess => "BinnedPoissonProcess",}

builtin_ids! {
Abs => "abs",
Abs2 => "abs2",
Acos => "acos",
Acosh => "acosh",
Add => "add",
Addaxes => "addaxes",
Adjoint => "adjoint",
Aggregate => "aggregate",
All => "all",
Anything => "anything",
Array => "array",
Asin => "asin",
Asinh => "asinh",
Atan => "atan",
Atan2 => "atan2",
Atanh => "atanh",
Bandedmat => "bandedmat",
Base => "base",
Bayesupdate => "bayesupdate",
Bernstein => "bernstein",
Bijection => "bijection",
Bincounts => "bincounts",
Blockdiagmat => "blockdiagmat",
Boolean => "boolean",
Booleans => "booleans",
Broadcast => "broadcast",
Broadcasted => "broadcasted",
BuiltinFromnormal => "builtin_fromnormal",
BuiltinFromuniform => "builtin_fromuniform",
BuiltinLogdensityof => "builtin_logdensityof",
BuiltinSample => "builtin_sample",
BuiltinTonormal => "builtin_tonormal",
BuiltinTouniform => "builtin_touniform",
Cartpow => "cartpow",
Cartprod => "cartprod",
Cat => "cat",
Ceil => "ceil",
Checked => "checked",
Cis => "cis",
ColGram => "col_gram",
Colstack => "colstack",
Complex => "complex",
Complexes => "complexes",
Conj => "conj",
Conv => "conv",
// Fork-only: the support set of `LKJCholesky` (not in flatppl-grammars yet).
Corrcholesky => "corrcholesky",
Cos => "cos",
Cosh => "cosh",
Cotangent => "cotangent",
CotangentSet => "cotangentset",
Counting => "Counting",
Cross => "cross",
Crosscorr => "crosscorr",
Cummax => "cummax",
Cummin => "cummin",
Cumprod => "cumprod",
Cumsum => "cumsum",
Densityof => "densityof",
Det => "det",
Diag => "diag",
Diagmat => "diagmat",
Dirac => "Dirac",
Disintegrate => "disintegrate",
Div => "div",
Divide => "divide",
Draw => "draw",
Elementof => "elementof",
Equal => "equal",
Exp => "exp",
Expm1 => "expm1",
External => "external",
Extlinspace => "extlinspace",
Eye => "eye",
False => "false",
Fchain => "fchain",
Fill => "fill",
Filter => "filter",
Fixed => "fixed",
FlatpplCompat => "flatppl_compat",
Floor => "floor",
Fn => "fn",
Functionof => "functionof",
Gamma => "gamma",
Ge => "ge",
Get => "get",
Gradient => "gradient",
Jvp => "jvp",
Get0 => "get0",
Gt => "gt",
Identity => "identity",
Ifelse => "ifelse",
Iid => "iid",
Im => "im",
Imag => "imag",
In => "in",
Indicesof => "indicesof",
Indicesof0 => "indicesof0",
Inf => "inf",
Integer => "integer",
Integers => "integers",
Interval => "interval",
Inv => "inv",
Inverseof => "inverseof",
Invlogit => "invlogit",
Invprobit => "invprobit",
Isfinite => "isfinite",
Isinf => "isinf",
Isnan => "isnan",
Iszero => "iszero",
Joinblocks => "joinblocks",
Joint => "joint",
JointLikelihood => "joint_likelihood",
Jointchain => "jointchain",
Kchain => "kchain",
Kernelof => "kernelof",
Kscan => "kscan",
Ksuperpose => "ksuperpose",
L1norm => "l1norm",
L1unit => "l1unit",
L2norm => "l2norm",
L2unit => "l2unit",
Lall => "lall",
Land => "land",
Lany => "lany",
Lawof => "lawof",
Le => "le",
Lebesgue => "Lebesgue",
Lengthof => "lengthof",
Likelihoodof => "likelihoodof",
Linfnorm => "linfnorm",
Linsolve => "linsolve",
Linspace => "linspace",
Lnot => "lnot",
LoadData => "load_data",
LoadModule => "load_module",
Locscale => "locscale",
Log => "log",
Log10 => "log10",
Log1p => "log1p",
Log1mexp => "log1mexp",
Log2 => "log2",
Logabsdet => "logabsdet",
Logaddexp => "logaddexp",
Logdensityof => "logdensityof",
Loggamma => "loggamma",
Logit => "logit",
Logsoftmax => "logsoftmax",
Logsumexp => "logsumexp",
Logweighted => "logweighted",
Lor => "lor",
LowerCholesky => "lower_cholesky",
Lt => "lt",
Lxor => "lxor",
Markovchain => "markovchain",
Max => "max",
Maximum => "maximum",
Mean => "mean",
Median => "median",
Metricsum => "metricsum",
Min => "min",
Minimum => "minimum",
Mod => "mod",
Mul => "mul",
Neg => "neg",
Nonnegintegers => "nonnegintegers",
Nonnegreals => "nonnegreals",
Normalize => "normalize",
// Fork-only: adaptive ODE solutions (not in flatppl-grammars yet).
Odesolve => "odesolve",
Onehot => "onehot",
Ones => "ones",
Only => "only",
Ordered => "ordered",
Partition => "partition",
Pi => "pi",
PoissonProcess => "PoissonProcess",
Polynomial => "polynomial",
Posintegers => "posintegers",
Posreals => "posreals",
Pow => "pow",
Probit => "probit",
Prod => "prod",
Pushfwd => "pushfwd",
Qr => "qr",
Quadform => "quadform",
Quantile => "quantile",
Rand => "rand",
Real => "real",
Reals => "reals",
Record => "record",
Reduce => "reduce",
Relabel => "relabel",
Restrict => "restrict",
Reverse => "reverse",
Rnginit => "rnginit",
Rngstate => "rngstate",
Rngstates => "rngstates",
Round => "round",
RowGram => "row_gram",
Rowstack => "rowstack",
Scan => "scan",
Scatter => "scatter",
Scatter0 => "scatter0",
Selectbins => "selectbins",
SelfModule => "self",
SelfOuter => "self_outer",
Sin => "sin",
Sinh => "sinh",
Sizeof => "sizeof",
Softmax => "softmax",
Softplus => "softplus",
Sort => "sort",
Splitblocks => "splitblocks",
Sqrt => "sqrt",
StandardModule => "standard_module",
Std => "std",
Stdsimplex => "stdsimplex",
Stepwise => "stepwise",
String => "string",
Sub => "sub",
Sum => "sum",
Superpose => "superpose",
Table => "table",
Tan => "tan",
Tanh => "tanh",
Tangent => "tangent",
TangentSet => "tangentset",
Tile => "tile",
Tilt => "tilt",
Totalmass => "totalmass",
Trace => "trace",
Transpose => "transpose",
True => "true",
Truncate => "truncate",
Tuple => "tuple",
Unequal => "unequal",
Unitinterval => "unitinterval",
Untangent => "untangent",
Vjp => "vjp",
Valuemap => "valuemap",
Valueset => "valueset",
Var => "var",
Vector => "vector",
Weighted => "weighted",
Zeros => "zeros",
Zerosum => "zerosum",
// Compiler intrinsics: no source spelling, never in the base namespace.
LogIntegral => crate::LOG_INTEGRAL,
LogCdfDifference => crate::LOG_CDF_DIFFERENCE,
MassIntegral => crate::MASS_INTEGRAL,
LogIntervalMass => crate::LOG_INTERVAL_MASS,
MassFromLog => crate::MASS_FROM_LOG,
IntegrationPoint => crate::INTEGRATION_POINT,
SortVector => crate::SORT_VECTOR,}

impl DistId {
    /// The distribution spelled `name`, if any.
    pub fn from_name(name: &str) -> Option<Self> {
        static INDEX: OnceLock<HashMap<&'static str, DistId>> = OnceLock::new();
        INDEX
            .get_or_init(|| DistId::ALL.iter().map(|&d| (d.name(), d)).collect())
            .get(name)
            .copied()
    }
}

impl BuiltinId {
    /// The built-in spelled `name`, if any.
    pub fn from_name(name: &str) -> Option<Self> {
        static INDEX: OnceLock<HashMap<&'static str, BuiltinId>> = OnceLock::new();
        INDEX
            .get_or_init(|| BuiltinId::all().map(|b| (b.name(), b)).collect())
            .get(name)
            .copied()
    }

    /// The distribution this head constructs, if it is one.
    pub const fn dist(self) -> Option<DistId> {
        match self {
            BuiltinId::Dist(d) => Some(d),
            _ => None,
        }
    }

    /// A compiler intrinsic: no source spelling, never in the `base` namespace.
    pub const fn is_intrinsic(self) -> bool {
        matches!(
            self,
            BuiltinId::LogIntegral
                | BuiltinId::LogCdfDifference
                | BuiltinId::MassIntegral
                | BuiltinId::LogIntervalMass
                | BuiltinId::MassFromLog
                | BuiltinId::IntegrationPoint
                | BuiltinId::SortVector
        )
    }
}

impl std::fmt::Display for BuiltinId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl From<DistId> for BuiltinId {
    fn from(d: DistId) -> Self {
        BuiltinId::Dist(d)
    }
}

/// What a bare value name (`Node::Const`) denotes: a built-in, a §09 distribution
/// member written bare as a kernel tag, or a compiler-only kernel tag.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ConstRef {
    Builtin(BuiltinId),
    Member(crate::MemberId),
    Sample(crate::RestrictedSample),
    Density(crate::LinkDensity),
}

impl ConstRef {
    /// The value `name` denotes, if any. A base name wins over a member tag.
    pub fn from_name(name: &str) -> Option<Self> {
        BuiltinId::from_name(name)
            .map(ConstRef::Builtin)
            .or_else(|| crate::RestrictedSample::from_tag(name).map(ConstRef::Sample))
            .or_else(|| crate::LinkDensity::from_tag(name).map(ConstRef::Density))
            .or_else(|| crate::MemberId::distribution_named(name).map(ConstRef::Member))
    }

    /// The spelling of this value.
    pub fn name(self) -> &'static str {
        match self {
            ConstRef::Builtin(id) => id.name(),
            ConstRef::Member(member) => member.member(),
            ConstRef::Sample(tag) => tag.tag(),
            ConstRef::Density(tag) => tag.tag(),
        }
    }
}

/// A catalogue row: a base built-in, or a §09 standard-module member.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CatalogueId {
    Base(BuiltinId),
    Member(crate::MemberId),
}

impl CatalogueId {
    /// The row a bare value name denotes. A compiler-only tag has no row.
    pub fn of_const(value: ConstRef) -> Option<Self> {
        match value {
            ConstRef::Builtin(id) => Some(CatalogueId::Base(id)),
            ConstRef::Member(member) => Some(CatalogueId::Member(member)),
            ConstRef::Sample(_) | ConstRef::Density(_) => None,
        }
    }

    /// The spelling of the row's name.
    pub fn name(self) -> &'static str {
        match self {
            CatalogueId::Base(id) => id.name(),
            CatalogueId::Member(member) => member.member(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        let mut seen = std::collections::HashSet::new();
        for b in BuiltinId::all() {
            assert!(seen.insert(b.name()), "duplicate spelling `{}`", b.name());
            assert_eq!(BuiltinId::from_name(b.name()), Some(b));
        }
        for &d in DistId::ALL {
            assert_eq!(DistId::from_name(d.name()), Some(d));
            assert_eq!(BuiltinId::from_name(d.name()), Some(BuiltinId::Dist(d)));
        }
        assert_eq!(BuiltinId::from_name("nromal"), None);
    }

    #[test]
    fn const_refs_round_trip() {
        for b in BuiltinId::all() {
            assert_eq!(ConstRef::from_name(b.name()), Some(ConstRef::Builtin(b)));
        }
        for m in crate::MemberId::all().filter(|m| m.is_distribution()) {
            assert_eq!(ConstRef::from_name(m.member()), Some(ConstRef::Member(m)));
        }
        let tag = crate::LinkDensity::PoissonLog.tag();
        assert_eq!(ConstRef::from_name(tag).map(ConstRef::name), Some(tag));
        assert_eq!(ConstRef::from_name("kallen"), None);
    }
}
