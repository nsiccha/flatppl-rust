//! Types, shapes, and phases — the inference domain.
//!
//! Mirrors the FlatPIR type categories (spec §11). Two design points from
//! `ARCHITECTURE.md`: array *nesting* is preserved (`Array.elem` may itself be an
//! `Array`, so vec-of-vec ≠ matrix, spec §03), and a dimension is either a static
//! size or `%dynamic` — never a sentinel.

use crate::id::Symbol;
use std::fmt;

/// Structural kind used to compare a measure domain with its variate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariateKind {
    Scalar,
    Vector,
    Record,
    Tuple,
    Table,
}

impl VariateKind {
    /// Plural noun, for naming what a SET's members are.
    pub fn plural(self) -> &'static str {
        match self {
            VariateKind::Scalar => "scalars",
            VariateKind::Vector => "vectors",
            VariateKind::Record => "records",
            VariateKind::Tuple => "tuples",
            VariateKind::Table => "tables",
        }
    }

    /// Singular with its article, for naming what a VARIATE is.
    pub fn article_noun(self) -> &'static str {
        match self {
            VariateKind::Scalar => "a scalar",
            VariateKind::Vector => "a vector",
            VariateKind::Record => "a record",
            VariateKind::Tuple => "a tuple",
            VariateKind::Table => "a table",
        }
    }
}

/// Classify a known value type. Unknown and non-variate types have no kind.
pub fn variate_kind(t: &Type) -> Option<VariateKind> {
    match t {
        Type::Scalar(_) => Some(VariateKind::Scalar),
        Type::Array { .. } | Type::TVector { .. } => Some(VariateKind::Vector),
        Type::Record(_) => Some(VariateKind::Record),
        Type::Tuple(_) => Some(VariateKind::Tuple),
        Type::Table { .. } => Some(VariateKind::Table),
        _ => None,
    }
}

/// The structural category of a value / object (the FlatPIR `%meta` type slot).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    /// `%deferred` — not yet inferred.
    Deferred,
    /// `(%failed "reason")` — inference attempted but failed; the module is ill-formed.
    Failed(Box<str>),
    /// `%any` — no concrete constraint (e.g. the input of `fn(sum(_))`).
    Any,
    /// `(%scalar real|integer|boolean|complex)`.
    Scalar(ScalarType),
    /// `(%array <ndims> <shape> <elem>)`. `<ndims>` (the number of dimensions /
    /// axes) is `shape.len()`, so it is not stored here — it is recomputed on
    /// write and validated against `shape.len()` on read. `elem` may itself be an
    /// `Array`: nested arrays (vec-of-vec) stay distinct from higher-dimensional
    /// arrays / matrices (spec §03).
    Array {
        shape: Box<[Dim]>,
        elem: Box<Type>,
    },
    /// `(%tvector len elem)` — a transposed (row) vector; distinct from a
    /// 1-dimensional `Array`.
    TVector {
        len: Dim,
        elem: Box<Type>,
    },
    /// `(%record (name ty) …)` — ordered named fields.
    Record(Box<[(Symbol, Type)]>),
    /// `(%tuple ty …)` — ≥ 2 positional components.
    Tuple(Box<[Type]>),
    /// Structured derivative components; scalar and array products keep their ordinary types.
    Tangent(Box<Type>),
    Cotangent(Box<Type>),
    /// `(%table (%columns …) (%nrows N))` — column element types + row count.
    Table {
        columns: Box<[(Symbol, Type)]>,
        nrows: Dim,
    },
    /// `(%measure (%domain ty) (%mass m))` — a closed measure over `domain`
    /// with total-mass class `mass`.
    // TODO: the additive sample/batch/event shape triple (engine-concepts §20.10)
    // attaches here when fusion/dispatch needs it.
    Measure {
        domain: Box<Type>,
        mass: Mass,
    },
    /// `(%kernel (%inputs …) (%mass m))` — a user-defined transition kernel;
    /// `mass` is the total-mass class of the output measure, uniform over all
    /// inputs (`Normalized` ⇔ a Markov kernel).
    Kernel {
        inputs: Box<[Symbol]>,
        mass: Mass,
    },
    /// `(%function (%inputs …))` — a user-defined function.
    Function {
        inputs: Box<[Symbol]>,
    },
    /// `(%likelihood (%inputs …) (%obstype ty))`.
    Likelihood {
        inputs: Box<[Symbol]>,
        obstype: Box<Type>,
    },
    /// `rngstate`.
    RngState,
    /// `%module` — a loaded-module reference (not a first-class value).
    Module,
    /// An inference type variable.
    Var(u32),
}

impl Type {
    /// Real derivative coordinates, preserving tuple positions and ordered real fields.
    pub fn tangent_components(&self) -> Option<Type> {
        self.components(false)
    }

    /// The host query ABI can also pair complex coordinates with complex
    /// sensitivities under the real inner product. Keep language tangents real.
    pub fn query_tangent_components(&self) -> Option<Type> {
        self.components(true)
    }

    fn components(&self, complex: bool) -> Option<Type> {
        match self {
            Type::Scalar(ScalarType::Complex) if complex => Some(self.clone()),
            Type::Scalar(ScalarType::Real) => Some(self.clone()),
            Type::Array { shape, elem } => Some(Type::Array {
                shape: shape.clone(),
                elem: Box::new(elem.components(complex)?),
            }),
            Type::TVector { len, elem } => Some(Type::TVector {
                len: *len,
                elem: Box::new(elem.components(complex)?),
            }),
            Type::Record(fields) => Some(Type::Record(Self::tangent_fields(fields, complex)?)),
            Type::Table { columns, nrows } => Some(Type::Table {
                columns: Self::tangent_fields(columns, complex)?,
                nrows: *nrows,
            }),
            Type::Tuple(parts) => Some(Type::Tuple(
                parts
                    .iter()
                    .map(|ty| {
                        ty.components(complex)
                            .or_else(|| ty.discrete_zero_components())
                    })
                    .collect::<Option<Box<[_]>>>()?,
            )),
            Type::Tangent(inner) | Type::Cotangent(inner) => inner.components(complex),
            _ => None,
        }
    }

    /// Component type at a tuple position, including zeros for discrete coordinates.
    pub fn tuple_tangent_component(&self) -> Option<Type> {
        self.tangent_components()
            .or_else(|| self.discrete_zero_components())
    }

    fn tangent_fields(fields: &[(Symbol, Type)], complex: bool) -> Option<Box<[(Symbol, Type)]>> {
        fields
            .iter()
            .filter(|(_, ty)| !ty.is_discrete())
            .map(|(name, ty)| Some((*name, ty.components(complex)?)))
            .collect()
    }

    fn is_discrete(&self) -> bool {
        match self {
            Type::Scalar(ScalarType::Integer | ScalarType::Boolean) => true,
            Type::Array { elem, .. } | Type::TVector { elem, .. } => elem.is_discrete(),
            Type::Tuple(parts) => parts.iter().all(Type::is_discrete),
            Type::Record(fields) => fields.iter().all(|(_, t)| t.is_discrete()),
            Type::Table { columns, .. } => columns.iter().all(|(_, t)| t.is_discrete()),
            _ => false,
        }
    }

    fn discrete_zero_components(&self) -> Option<Type> {
        match self {
            Type::Scalar(ScalarType::Integer | ScalarType::Boolean) => {
                Some(Type::Scalar(ScalarType::Real))
            }
            Type::Array { shape, elem } => Some(Type::Array {
                shape: shape.clone(),
                elem: Box::new(elem.discrete_zero_components()?),
            }),
            Type::TVector { len, elem } => Some(Type::TVector {
                len: *len,
                elem: Box::new(elem.discrete_zero_components()?),
            }),
            _ => None,
        }
    }

    /// Whether a primal contains at least one real derivative coordinate.
    pub fn has_real_components(&self) -> bool {
        match self {
            Type::Scalar(ScalarType::Real) => true,
            Type::Array { elem, .. }
            | Type::TVector { elem, .. }
            | Type::Tangent(elem)
            | Type::Cotangent(elem) => elem.has_real_components(),
            Type::Record(fields) => fields.iter().any(|(_, ty)| ty.has_real_components()),
            Type::Table { columns, .. } => columns.iter().any(|(_, ty)| ty.has_real_components()),
            Type::Tuple(parts) => parts.iter().any(Type::has_real_components),
            _ => false,
        }
    }

    /// Representation used by execution and query ABIs.
    pub fn erase_tangent(&self) -> Type {
        match self {
            Type::Tangent(inner) | Type::Cotangent(inner) => inner.erase_tangent(),
            Type::Array { shape, elem } => Type::Array {
                shape: shape.clone(),
                elem: Box::new(elem.erase_tangent()),
            },
            Type::TVector { len, elem } => Type::TVector {
                len: *len,
                elem: Box::new(elem.erase_tangent()),
            },
            Type::Record(fields) => Type::Record(
                fields
                    .iter()
                    .map(|(n, t)| (*n, t.erase_tangent()))
                    .collect(),
            ),
            Type::Tuple(parts) => Type::Tuple(parts.iter().map(Type::erase_tangent).collect()),
            Type::Table { columns, nrows } => Type::Table {
                columns: columns
                    .iter()
                    .map(|(n, t)| (*n, t.erase_tangent()))
                    .collect(),
                nrows: *nrows,
            },
            Type::Measure { domain, mass } => Type::Measure {
                domain: Box::new(domain.erase_tangent()),
                mass: *mass,
            },
            Type::Likelihood { inputs, obstype } => Type::Likelihood {
                inputs: inputs.clone(),
                obstype: Box::new(obstype.erase_tangent()),
            },
            _ => self.clone(),
        }
    }

    /// Whether this is an ordinary scalar or an aggregate of ordinary values.
    pub fn is_concrete_value(&self) -> bool {
        match self {
            Type::Scalar(_) => true,
            Type::Tangent(inner) | Type::Cotangent(inner) => inner.is_concrete_value(),
            Type::Array { elem, .. } | Type::TVector { elem, .. } => elem.is_concrete_value(),
            Type::Record(fields) => fields.iter().all(|(_, t)| t.is_concrete_value()),
            Type::Tuple(parts) => parts.iter().all(Type::is_concrete_value),
            Type::Table { columns, .. } => columns.iter().all(|(_, t)| t.is_concrete_value()),
            _ => false,
        }
    }
}

/// The four scalar value types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarType {
    Real,
    Integer,
    Boolean,
    Complex,
}

/// The total-mass class of a measure (spec §11 "Total-mass classes"): the
/// strongest statically known class, in a strict hierarchy — `LocallyFinite`
/// implies *infinite* total mass (a locally finite measure with finite total
/// mass is `Finite`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mass {
    /// `%deferred` — not yet inferred.
    Deferred,
    /// `%null` — the zero measure.
    Null,
    /// `%normalized` — total mass one (a probability measure).
    Normalized,
    /// `%finite` — finite total mass (possibly zero).
    Finite,
    /// `%locallyfinite` — infinite total mass, but finite mass on every
    /// bounded set (e.g. `Lebesgue(reals)`, `Counting(integers)`).
    LocallyFinite,
    /// `%unknown` — nothing beyond the ambient s-finiteness is known.
    Unknown,
}

/// A statically known value set (spec §03), the `valueset` annotation domain:
/// the strongest known set containing a node's value. For measure-typed nodes
/// this is the measure's support. Engines may be conservative — the set
/// vocabulary is not intersection-closed, so `Unknown` is always sound.
#[derive(Clone, Debug, PartialEq)]
pub enum ValueSet {
    /// `%deferred` — not yet inferred.
    Deferred,
    /// `%unknown` — inferred, but no constraint is known.
    Unknown,
    /// `reals` — ℝ (±∞ admitted).
    Reals,
    /// `posreals` — (0, +∞].
    PosReals,
    /// `nonnegreals` — [0, +∞].
    NonNegReals,
    /// `unitinterval` — [0, 1].
    UnitInterval,
    /// `integers` — ℤ.
    Integers,
    /// `posintegers` — {1, 2, …}.
    PosIntegers,
    /// `nonnegintegers` — {0, 1, …}.
    NonNegIntegers,
    /// `booleans`.
    Booleans,
    /// `complexes` — ℂ.
    Complexes,
    /// `rngstates`.
    RngStates,
    /// `anything` — no constraint by construction.
    Anything,
    /// `stdsimplex(n)` — the standard probability simplex.
    StdSimplex(Dim),
    /// `ordered(n)` — strictly increasing real n-vectors, open in ℝⁿ.
    Ordered(Dim),
    /// `zerosum(n)` — real n-vectors summing to zero, an (n-1)-dim subspace.
    ZeroSum(Dim),
    /// `corrcholesky(n)` — Cholesky factors of n×n correlation matrices:
    /// lower-triangular real n×n matrices with positive diagonal and unit-norm
    /// rows, an n(n-1)/2-dim manifold (the support of `LKJCholesky(n, eta)`).
    /// Fork-only until flatppl-design adopts it.
    CorrCholesky(Dim),
    /// `interval(lo, hi)` with static literal bounds.
    Interval(f64, f64),
    /// `cartpow(set, n)` — arrays with every element in `set`.
    CartPow(Box<ValueSet>, Dim),
    /// `cartprod(S1, S2, …)` — heterogeneous product: the set of `cat`s of one
    /// element per component set (spec §03, "Cartesian product", positional
    /// form). A set of ARRAYS, not tuples — scalar components occupy one position
    /// each, vector components concatenate; the array element type is the common
    /// type of the components.
    CartProd(Box<[ValueSet]>),
    /// `cartprod(a = S1, b = S2, …)` — a record / table-column set: field `a`
    /// in `S1`, … (spec §03, keyword form). Field names are interned
    /// `Symbol`s, so this renders via `Module::display_valueset`, not the
    /// symbol-free `Display` impl.
    RecordSet(Box<[(Symbol, ValueSet)]>),
}

impl ValueSet {
    /// The value set inference gives a literal: an integer's sign class, a
    /// real's singleton interval, `booleans`; a string is unconstrained.
    pub fn of_literal(s: &crate::Scalar) -> Self {
        use crate::Scalar;
        match s {
            Scalar::BigInt(_) => ValueSet::PosIntegers,
            Scalar::Decimal(_) => ValueSet::PosReals,
            Scalar::Int(n) if *n > 0 => ValueSet::PosIntegers,
            Scalar::Int(n) if *n == 0 => ValueSet::NonNegIntegers,
            Scalar::Int(_) => ValueSet::Integers,
            Scalar::Real(r) => ValueSet::Interval(*r, *r),
            Scalar::Bool(_) => ValueSet::Booleans,
            Scalar::Str(_) => ValueSet::Unknown,
        }
    }

    /// The unrestricted free real coordinate set; dependent supports need a chart first.
    pub fn free_tangent_set(&self) -> Option<ValueSet> {
        match self {
            ValueSet::Reals
            | ValueSet::PosReals
            | ValueSet::NonNegReals
            | ValueSet::UnitInterval
            | ValueSet::Interval(..) => Some(ValueSet::Reals),
            ValueSet::Ordered(n) => Some(ValueSet::CartPow(Box::new(ValueSet::Reals), *n)),
            ValueSet::CartPow(inner, n) => {
                Some(ValueSet::CartPow(Box::new(inner.free_tangent_set()?), *n))
            }
            ValueSet::RecordSet(fields) => {
                let mut real = Vec::new();
                for (name, set) in fields {
                    if !set.is_discrete() {
                        real.push((*name, set.free_tangent_set()?));
                    }
                }
                Some(ValueSet::RecordSet(real.into()))
            }
            ValueSet::CartProd(parts) => Some(ValueSet::CartProd(
                parts
                    .iter()
                    .map(ValueSet::free_tangent_set)
                    .collect::<Option<Box<[_]>>>()?,
            )),
            _ => None,
        }
    }

    fn is_discrete(&self) -> bool {
        match self {
            ValueSet::Integers
            | ValueSet::PosIntegers
            | ValueSet::NonNegIntegers
            | ValueSet::Booleans => true,
            ValueSet::CartPow(inner, _) => inner.is_discrete(),
            ValueSet::RecordSet(fields) => fields.iter().all(|(_, s)| s.is_discrete()),
            ValueSet::CartProd(parts) => parts.iter().all(ValueSet::is_discrete),
            _ => false,
        }
    }

    /// The dimensions this set lacks against its scalar cell count: one per
    /// `stdsimplex(n)`/`zerosum(n)` factor, whose §03 reference measure is the
    /// coordinate Lebesgue measure of its n − 1 free coordinates, and
    /// n(n + 1)/2 per `corrcholesky(n)` factor, whose reference measure is the
    /// one of `LKJCholesky` (§08): coordinate Lebesgue measure on the
    /// n(n − 1)/2 strictly lower-triangular entries. `None` for a
    /// `corrcholesky(n)` of dynamic size and for a lower-dimensional factor
    /// repeated a dynamic number of times.
    pub fn chart_deficit(&self) -> Option<u64> {
        match self {
            ValueSet::StdSimplex(_) | ValueSet::ZeroSum(_) => Some(1),
            ValueSet::CorrCholesky(Dim::Static(n)) => {
                let n = u64::from(*n);
                Some(n * (n + 1) / 2)
            }
            ValueSet::CorrCholesky(Dim::Dynamic) => None,
            ValueSet::CartPow(inner, n) => match (inner.chart_deficit()?, n) {
                (0, _) => Some(0),
                (d, Dim::Static(n)) => Some(d * u64::from(*n)),
                (_, Dim::Dynamic) => None,
            },
            ValueSet::CartProd(parts) => parts.iter().map(ValueSet::chart_deficit).sum(),
            ValueSet::RecordSet(fields) => fields.iter().map(|(_, set)| set.chart_deficit()).sum(),
            _ => Some(0),
        }
    }

    /// The **natural extent** of a type: the maximal set its values inhabit
    /// (`(%scalar real)` → `reals`, a 1-D real array → `cartpow(reals, n)`,
    /// a measure → its domain's extent). `Unknown` for non-value types
    /// (callables, modules) and for types without a set vocabulary. The
    /// value-set slot of a value-typed call is at least this (spec §11).
    pub fn natural_of(ty: &Type) -> ValueSet {
        match ty {
            Type::Tangent(inner) | Type::Cotangent(inner) => ValueSet::natural_of(inner),
            Type::Scalar(ScalarType::Real) => ValueSet::Reals,
            Type::Scalar(ScalarType::Integer) => ValueSet::Integers,
            Type::Scalar(ScalarType::Boolean) => ValueSet::Booleans,
            Type::Scalar(ScalarType::Complex) => ValueSet::Complexes,
            Type::Array { shape, elem } => match ValueSet::natural_of(elem) {
                ValueSet::Unknown => ValueSet::Unknown,
                inner => cartpow_over(inner, shape),
            },
            Type::TVector { len, elem } => match ValueSet::natural_of(elem) {
                ValueSet::Unknown => ValueSet::Unknown,
                inner => ValueSet::CartPow(Box::new(inner), *len),
            },
            // Tuples are objects, not values (spec §04): a tuple has no
            // value-set. Its components carry their own value-sets through their
            // own types; the tuple itself contributes none.
            Type::Tuple(_) => ValueSet::Unknown,
            Type::Record(fields) => record_natural(fields),
            // A table's value-set is the `cartpow` of its row-record set over the
            // row count (spec §03: `cartpow(recordset, n)` is "the set of n-row
            // tables"). The row record is `Record(columns)` — each column stores
            // its per-row element type (scalar, array, or — for a table-valued
            // column — a record). This matches the value-set a table SET
            // expression carries (`cartpow(recordset, n)`, whatever construct
            // declares it — `elementof`, `external`, `load_data`), so the two
            // representations of one table agree.
            Type::Table { columns, nrows } => match record_natural(columns) {
                ValueSet::Unknown => ValueSet::Unknown,
                rec => ValueSet::CartPow(Box::new(rec), *nrows),
            },
            Type::Measure { domain, .. } => ValueSet::natural_of(domain),
            Type::RngState => ValueSet::RngStates,
            Type::Any => ValueSet::Anything,
            _ => ValueSet::Unknown,
        }
    }

    /// Is the set bounded? `None` when not statically known. (Drives the
    /// `Lebesgue`/`truncate` total-mass rules.)
    pub fn is_bounded(&self) -> Option<bool> {
        use ValueSet::*;
        match self {
            // Unit-norm rows keep every `corrcholesky(n)` entry in [-1, 1].
            UnitInterval | Booleans | StdSimplex(_) | CorrCholesky(_) => Some(true),
            // `ordered(1)` is all of ℝ; `zerosum(1)` is the single point {[0]}.
            Ordered(Dim::Static(n)) => Some(*n == 0),
            ZeroSum(Dim::Static(n)) => Some(*n <= 1),
            Ordered(Dim::Dynamic) | ZeroSum(Dim::Dynamic) => None,
            Interval(lo, hi) => Some(lo.is_finite() && hi.is_finite()),
            Reals | PosReals | NonNegReals | Integers | PosIntegers | NonNegIntegers
            | Complexes => Some(false),
            CartPow(elem, Dim::Static(_)) => elem.is_bounded(),
            CartPow(_, Dim::Dynamic) => None,
            CartProd(parts) => product_bounded(parts.iter()),
            RecordSet(fields) => product_bounded(fields.iter().map(|(_, s)| s)),
            Deferred | Unknown | Anything | RngStates => None,
        }
    }

    /// Conservative subset check: `true` means `self ⊆ other` is proven;
    /// `false` means unproven (NOT disproven).
    pub fn subset_of(&self, other: &ValueSet) -> bool {
        use ValueSet::*;
        if self == other {
            return !matches!(self, Deferred | Unknown);
        }
        match (self, other) {
            (_, Anything) => !matches!(self, Deferred | Unknown),
            (PosReals | NonNegReals | UnitInterval, Reals) => true,
            (PosReals | UnitInterval, NonNegReals) => true,
            (PosIntegers | NonNegIntegers, Integers | Reals) => true,
            (PosIntegers, NonNegIntegers | PosReals | NonNegReals) => true,
            (NonNegIntegers, NonNegReals) => true,
            (Integers, Reals) => true,
            (Interval(lo, hi), other) => match other {
                Reals => true,
                NonNegReals => *lo >= 0.0,
                PosReals => *lo > 0.0,
                UnitInterval => *lo >= 0.0 && *hi <= 1.0,
                _ => false,
            },
            (StdSimplex(n), CartPow(elem, d)) => {
                (n == d || matches!(d, Dim::Dynamic)) && UnitInterval.subset_of(elem.as_ref())
            }
            (Ordered(n) | ZeroSum(n), CartPow(elem, d)) => {
                (n == d || matches!(d, Dim::Dynamic)) && Reals.subset_of(elem.as_ref())
            }
            // An n×n matrix with entries in [-1, 1]: rows of a right-nested
            // `cartpow(cartpow(S, n), n)` whose element set holds [-1, 1].
            (CorrCholesky(n), CartPow(row, d)) => {
                let fits = |d: &Dim| n == d || matches!(d, Dim::Dynamic);
                fits(d)
                    && matches!(row.as_ref(), CartPow(elem, c)
                        if fits(c) && Interval(-1.0, 1.0).subset_of(elem.as_ref()))
            }
            (CartPow(a, n), CartPow(b, d)) => {
                (n == d || matches!(d, Dim::Dynamic)) && a.subset_of(b)
            }
            // A heterogeneous product is a subset of a homogeneous power when the
            // flattened lengths agree and every component's element set refines
            // the power's element — e.g. `cartprod(reals, integers) ⊆
            // cartpow(reals, 2)`. This is what lets a positional `cartprod`'s
            // value-set be a refinement of its array type's natural extent (§11
            // refinement invariant). A `cartprod` member is the `cat` of one
            // element per component (spec §03), so a component contributes its
            // own flattened BLOCK of positions: a rank-0 scalar set one position
            // of that set, a rank-1 power `cartpow(e, n)` n positions of `e`, a
            // `stdsimplex(n)` n unit-interval positions — so the total length is
            // the SUM of block lengths, not the component count (all-scalar is
            // the special case where every block is length one).
            (CartProd(parts), CartPow(elem, d)) => {
                let mut total: u32 = 0;
                let elements_refine = parts.iter().all(|p| match p {
                    CartPow(e, Dim::Static(n)) => {
                        total += *n;
                        e.subset_of(elem)
                    }
                    StdSimplex(Dim::Static(n)) => {
                        total += *n;
                        UnitInterval.subset_of(elem)
                    }
                    Ordered(Dim::Static(n)) | ZeroSum(Dim::Static(n)) => {
                        total += *n;
                        Reals.subset_of(elem)
                    }
                    // A block whose flattened length isn't statically known
                    // (a dynamic power / simplex) can't prove a length match.
                    CartPow(_, Dim::Dynamic)
                    | StdSimplex(Dim::Dynamic)
                    | Ordered(Dim::Dynamic)
                    | ZeroSum(Dim::Dynamic) => false,
                    // Otherwise treat the component as a single rank-0 position:
                    // scalar sets refine directly; nested products / record sets
                    // fail `subset_of(elem)` (they don't cat into a scalar power).
                    other => {
                        total += 1;
                        other.subset_of(elem)
                    }
                });
                elements_refine && (matches!(d, Dim::Dynamic) || *d == Dim::Static(total))
            }
            (CartProd(a), CartProd(b)) if a.len() == b.len() => {
                a.iter().zip(b.iter()).all(|(x, y)| x.subset_of(y))
            }
            (RecordSet(a), RecordSet(b))
                if a.len() == b.len() && a.iter().zip(b.iter()).all(|((n, _), (m, _))| n == m) =>
            {
                a.iter()
                    .zip(b.iter())
                    .all(|((_, x), (_, y))| x.subset_of(y))
            }
            _ => false,
        }
    }
}

/// Right-nested Cartesian power over a multi-axis shape:
/// `[d0, d1, …, dk]` → `CartPow(… CartPow(elem, dk) …, d0)`. An empty shape
/// returns `elem` unchanged (rank-0 = a scalar set).
pub fn cartpow_over(elem: ValueSet, shape: &[Dim]) -> ValueSet {
    shape
        .iter()
        .rev()
        .fold(elem, |acc, &d| ValueSet::CartPow(Box::new(acc), d))
}

fn record_natural(fields: &[(Symbol, Type)]) -> ValueSet {
    let sets: Vec<(Symbol, ValueSet)> = fields
        .iter()
        .map(|(n, t)| (*n, ValueSet::natural_of(t)))
        .collect();
    if sets.iter().any(|(_, s)| matches!(s, ValueSet::Unknown)) {
        ValueSet::Unknown
    } else {
        ValueSet::RecordSet(sets.into())
    }
}

fn product_bounded<'a>(parts: impl Iterator<Item = &'a ValueSet>) -> Option<bool> {
    // bounded ⇔ every component bounded; an unbounded component short-circuits
    // to Some(false); an unknown component (and no unbounded one) is None; the
    // empty product is Some(true).
    let mut saw_none = false;
    for p in parts {
        match p.is_bounded() {
            Some(true) => {}
            Some(false) => return Some(false),
            None => saw_none = true,
        }
    }
    if saw_none { None } else { Some(true) }
}

/// An array dimension: a concrete size, or `%dynamic` (resolved at load / run time).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
    Static(u32),
    Dynamic,
}

/// Phase classification (spec §04): governs life-cycle and closure behaviour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Fixed,
    Parametric,
    Stochastic,
}

// ── Human-facing rendering (concise, code-like surface notation) ─────────────
//
// These `Display` impls render the inference domain in a compact, readable
// notation for IDE surfaces, unlike the derived `Debug` (which prints Rust
// struct syntax). `Type` itself is rendered by `Module::display_type`, because
// naming its interned fields/inputs needs the module interner. Symbol-free
// domains (value-sets, phases, masses, scalars, dims) need no interner, so they
// get plain `Display` impls here.

impl ScalarType {
    /// The spec §11 scalar keyword (`real` / `integer` / `boolean` / `complex`).
    pub fn name(self) -> &'static str {
        match self {
            ScalarType::Real => "real",
            ScalarType::Integer => "integer",
            ScalarType::Boolean => "boolean",
            ScalarType::Complex => "complex",
        }
    }
}

impl fmt::Display for ScalarType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl Mass {
    /// Friendly total-mass word (`normalized`, `finite`, `locally-finite`, …).
    pub fn name(self) -> &'static str {
        match self {
            Mass::Deferred => "deferred",
            Mass::Null => "null",
            Mass::Normalized => "normalized",
            Mass::Finite => "finite",
            Mass::LocallyFinite => "locally-finite",
            Mass::Unknown => "unknown",
        }
    }
}

impl fmt::Display for Mass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dim::Static(n) => write!(f, "{n}"),
            Dim::Dynamic => f.write_str("?"),
        }
    }
}

impl Phase {
    /// The spec §04 phase keyword (`fixed` / `parametric` / `stochastic`).
    pub fn name(self) -> &'static str {
        match self {
            Phase::Fixed => "fixed",
            Phase::Parametric => "parametric",
            Phase::Stochastic => "stochastic",
        }
    }
}

impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl fmt::Display for ValueSet {
    /// The value-set surface vocabulary (`reals`, `cartpow(set, n)`, …).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use ValueSet::*;
        match self {
            Deferred => f.write_str("deferred"),
            Unknown => f.write_str("unknown"),
            Reals => f.write_str("reals"),
            PosReals => f.write_str("posreals"),
            NonNegReals => f.write_str("nonnegreals"),
            UnitInterval => f.write_str("unitinterval"),
            Integers => f.write_str("integers"),
            PosIntegers => f.write_str("posintegers"),
            NonNegIntegers => f.write_str("nonnegintegers"),
            Booleans => f.write_str("booleans"),
            Complexes => f.write_str("complexes"),
            RngStates => f.write_str("rngstates"),
            Anything => f.write_str("anything"),
            StdSimplex(d) => write!(f, "stdsimplex({d})"),
            Ordered(d) => write!(f, "ordered({d})"),
            ZeroSum(d) => write!(f, "zerosum({d})"),
            CorrCholesky(d) => write!(f, "corrcholesky({d})"),
            Interval(lo, hi) => write!(f, "interval({lo}, {hi})"),
            CartPow(set, d) => write!(f, "cartpow({set}, {d})"),
            CartProd(parts) => {
                let inner: Vec<String> = parts.iter().map(ToString::to_string).collect();
                write!(f, "cartprod({})", inner.join(", "))
            }
            RecordSet(fields) => {
                let inner: Vec<String> = fields.iter().map(|(_, s)| format!("_ = {s}")).collect();
                write!(f, "cartprod({})", inner.join(", "))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correlation_factors_lack_their_diagonal_and_upper_triangle() {
        let factor = |n| ValueSet::CorrCholesky(Dim::Static(n));
        assert_eq!(factor(1).chart_deficit(), Some(1));
        assert_eq!(factor(3).chart_deficit(), Some(6));
        let pair = ValueSet::CartPow(Box::new(factor(3)), Dim::Static(2));
        assert_eq!(pair.chart_deficit(), Some(12));
        assert_eq!(ValueSet::CorrCholesky(Dim::Dynamic).chart_deficit(), None);
        let unknown = ValueSet::CartPow(Box::new(factor(3)), Dim::Dynamic);
        assert_eq!(unknown.chart_deficit(), None);
    }

    #[test]
    fn cartpow_over_nests_multi_axis() {
        use ValueSet::*;
        // [2, 3] → CartPow(CartPow(reals, 3), 2)
        let got = cartpow_over(Reals, &[Dim::Static(2), Dim::Static(3)]);
        assert_eq!(
            got,
            CartPow(
                Box::new(CartPow(Box::new(Reals), Dim::Static(3))),
                Dim::Static(2)
            )
        );
        // empty shape returns the element unchanged
        assert_eq!(cartpow_over(Reals, &[]), Reals);
        // single axis is a plain rank-1 power
        assert_eq!(
            cartpow_over(Integers, &[Dim::Static(4)]),
            CartPow(Box::new(Integers), Dim::Static(4))
        );
    }

    #[test]
    fn natural_of_lifts_rank2_and_products() {
        use crate::ty::{ScalarType, Type};
        use ValueSet::*;
        // flat rank-2 real array → nested CartPow
        let flat = Type::Array {
            shape: Box::new([Dim::Static(2), Dim::Static(3)]),
            elem: Box::new(Type::Scalar(ScalarType::Real)),
        };
        assert_eq!(
            ValueSet::natural_of(&flat),
            CartPow(
                Box::new(CartPow(Box::new(Reals), Dim::Static(3))),
                Dim::Static(2)
            )
        );
        // nested rank-1 array (matrix-as-vec-of-vec) → same nested CartPow
        let nested = Type::Array {
            shape: Box::new([Dim::Static(2)]),
            elem: Box::new(Type::Array {
                shape: Box::new([Dim::Static(3)]),
                elem: Box::new(Type::Scalar(ScalarType::Real)),
            }),
        };
        assert_eq!(ValueSet::natural_of(&nested), ValueSet::natural_of(&flat));
        // tuple → no value-set (spec §04: tuples are objects, not values)
        let tup = Type::Tuple(Box::new([
            Type::Scalar(ScalarType::Real),
            Type::Scalar(ScalarType::Integer),
        ]));
        assert_eq!(ValueSet::natural_of(&tup), Unknown);
    }

    #[test]
    fn natural_of_table_nests_array_and_table_columns() {
        use crate::ty::{ScalarType, Type};
        use ValueSet::*;
        let mut m = crate::module::Module::new();
        let a = m.intern("a");
        let b = m.intern("b");
        let hits = m.intern("hits");
        let x = m.intern("x");
        // A table whose columns store per-row elements: a scalar, a 3-vector
        // (array-valued column), and a record (a table-valued column).
        let table = Type::Table {
            columns: Box::new([
                (a, Type::Scalar(ScalarType::Real)),
                (
                    b,
                    Type::Array {
                        shape: Box::new([Dim::Static(3)]),
                        elem: Box::new(Type::Scalar(ScalarType::Real)),
                    },
                ),
                (
                    hits,
                    Type::Record(Box::new([(x, Type::Scalar(ScalarType::Real))])),
                ),
            ]),
            nrows: Dim::Static(2),
        };
        // The table value-set is `cartpow(rowRecord, nrows)` (spec §03 "set of
        // n-row tables"). The row record carries the 3-vector verbatim (NOT
        // stripped to a scalar) and nests the sub-table's record.
        assert_eq!(
            ValueSet::natural_of(&table),
            CartPow(
                Box::new(RecordSet(Box::new([
                    (a, Reals),
                    (b, CartPow(Box::new(Reals), Dim::Static(3))),
                    (hits, RecordSet(Box::new([(x, Reals)]))),
                ]))),
                Dim::Static(2)
            )
        );
    }

    #[test]
    fn product_subset_and_bounded() {
        use ValueSet::*;
        // componentwise subset, same length
        assert!(
            CartProd(Box::new([PosReals, UnitInterval]))
                .subset_of(&CartProd(Box::new([Reals, Reals])))
        );
        // length mismatch is not a subset
        assert!(!CartProd(Box::new([Reals])).subset_of(&CartProd(Box::new([Reals, Reals]))));
        // a heterogeneous product is a subset of a homogeneous power when the
        // lengths agree and each component lies in the element set
        assert!(
            CartProd(Box::new([Reals, Integers]))
                .subset_of(&CartPow(Box::new(Reals), Dim::Static(2)))
        );
        assert!(
            CartProd(Box::new([PosReals, UnitInterval]))
                .subset_of(&CartPow(Box::new(Reals), Dim::Dynamic))
        );
        // wrong length or an out-of-set component is not a subset
        assert!(
            !CartProd(Box::new([Reals, Integers]))
                .subset_of(&CartPow(Box::new(Reals), Dim::Static(3)))
        );
        assert!(
            !CartProd(Box::new([Reals, Integers]))
                .subset_of(&CartPow(Box::new(PosReals), Dim::Static(2)))
        );
        // bounded iff every component bounded
        assert_eq!(
            CartProd(Box::new([UnitInterval, Booleans])).is_bounded(),
            Some(true)
        );
        assert_eq!(
            CartProd(Box::new([UnitInterval, Reals])).is_bounded(),
            Some(false)
        );
        // multi-axis power bounded follows the element
        assert_eq!(
            cartpow_over(UnitInterval, &[Dim::Static(2), Dim::Static(2)]).is_bounded(),
            Some(true)
        );
        assert_eq!(
            cartpow_over(Reals, &[Dim::Static(2), Dim::Static(2)]).is_bounded(),
            Some(false)
        );
    }

    #[test]
    fn product_of_vector_components_subset_of_flat_power() {
        use ValueSet::*;
        // Spec §03 (clarified): a `cartprod` member is the `cat` of one element
        // per component, so VECTOR components concatenate —
        // `cartprod(cartpow(reals,2), cartpow(reals,3))` is the set of flat
        // 5-vectors. Its value-set must be provable ⊆ the type's natural extent
        // `cartpow(reals, 5)` (§11 refinement invariant): the flattened length is
        // the SUM of block lengths (5), not the component count (2), and every
        // block's element set must refine the power's element.
        assert!(
            CartProd(Box::new([
                CartPow(Box::new(Reals), Dim::Static(2)),
                CartPow(Box::new(Reals), Dim::Static(3)),
            ]))
            .subset_of(&CartPow(Box::new(Reals), Dim::Static(5)))
        );
        // Heterogeneous block element sets: a reals block ++ an integers block is
        // still a real 5-vector (integers ⊂ reals) — matches the §03 element-type
        // rule (`cartprod(reals, integers)` is real-valued).
        assert!(
            CartProd(Box::new([
                CartPow(Box::new(Reals), Dim::Static(2)),
                CartPow(Box::new(Integers), Dim::Static(3)),
            ]))
            .subset_of(&CartPow(Box::new(Reals), Dim::Static(5)))
        );
        // A scalar block contributes one position; mixing with a vector block is
        // still sound set algebra (the scalar occupies one flattened slot).
        assert!(
            CartProd(Box::new([
                Reals,
                CartPow(Box::new(Integers), Dim::Static(3))
            ]))
            .subset_of(&CartPow(Box::new(Reals), Dim::Static(4)))
        );
        // A `stdsimplex(n)` block contributes n unit-interval positions.
        assert!(
            CartProd(Box::new([StdSimplex(Dim::Static(3)), Reals]))
                .subset_of(&CartPow(Box::new(Reals), Dim::Static(4)))
        );
        // `ordered(n)` and `zerosum(n)` blocks contribute n real positions each.
        assert!(
            CartProd(Box::new([Ordered(Dim::Static(2)), ZeroSum(Dim::Static(3))]))
                .subset_of(&CartPow(Box::new(Reals), Dim::Static(5)))
        );
        assert!(
            !CartProd(Box::new([Ordered(Dim::Static(2)), Reals]))
                .subset_of(&CartPow(Box::new(PosReals), Dim::Static(3)))
        );
        // Wrong total length is not a subset (2 + 3 = 5, not 6).
        assert!(
            !CartProd(Box::new([
                CartPow(Box::new(Reals), Dim::Static(2)),
                CartPow(Box::new(Reals), Dim::Static(3)),
            ]))
            .subset_of(&CartPow(Box::new(Reals), Dim::Static(6)))
        );
        // A dynamic block length can't prove the total → not a provable subset.
        assert!(
            !CartProd(Box::new([
                CartPow(Box::new(Reals), Dim::Dynamic),
                CartPow(Box::new(Reals), Dim::Static(3)),
            ]))
            .subset_of(&CartPow(Box::new(Reals), Dim::Static(5)))
        );
        // An out-of-set block element is not a subset (an integers block ⊄ a
        // posreals power).
        assert!(
            !CartProd(Box::new([
                CartPow(Box::new(Reals), Dim::Static(2)),
                CartPow(Box::new(Integers), Dim::Static(3)),
            ]))
            .subset_of(&CartPow(Box::new(PosReals), Dim::Static(5)))
        );
    }

    #[test]
    fn recordset_subset_matches_fields() {
        use ValueSet::*;
        let mut m = crate::module::Module::new();
        let a = m.intern("a");
        let b = m.intern("b");
        let lhs = RecordSet(Box::new([(a, PosReals), (b, UnitInterval)]));
        let rhs = RecordSet(Box::new([(a, Reals), (b, Reals)]));
        assert!(lhs.subset_of(&rhs));
        // mismatched field order / names is not a subset
        let swapped = RecordSet(Box::new([(b, Reals), (a, Reals)]));
        assert!(!lhs.subset_of(&swapped));
    }

    #[test]
    fn subset_chains() {
        use ValueSet::*;
        assert!(PosReals.subset_of(&Reals));
        assert!(PosIntegers.subset_of(&NonNegIntegers));
        assert!(PosIntegers.subset_of(&NonNegReals));
        assert!(UnitInterval.subset_of(&NonNegReals));
        assert!(!UnitInterval.subset_of(&PosReals)); // contains 0
        assert!(!NonNegReals.subset_of(&PosReals));
        assert!(Interval(0.25, 0.75).subset_of(&UnitInterval));
        assert!(Interval(0.0, f64::INFINITY).subset_of(&NonNegReals));
        assert!(!Interval(-1.0, 1.0).subset_of(&NonNegReals));
        // Deferred/Unknown prove nothing, not even reflexively.
        assert!(!Unknown.subset_of(&Unknown));
        assert!(!Deferred.subset_of(&Anything));
        // The simplex sits inside nonnegative unit vectors.
        let nn = CartPow(Box::new(NonNegReals), Dim::Dynamic);
        assert!(StdSimplex(Dim::Static(3)).subset_of(&nn));
        // ordered(n) and zerosum(n) are real n-vectors with no sign constraint.
        let r3 = CartPow(Box::new(Reals), Dim::Static(3));
        assert!(Ordered(Dim::Static(3)).subset_of(&r3));
        assert!(ZeroSum(Dim::Static(3)).subset_of(&r3));
        assert!(ZeroSum(Dim::Static(3)).subset_of(&CartPow(Box::new(Reals), Dim::Dynamic)));
        assert!(!Ordered(Dim::Static(3)).subset_of(&CartPow(Box::new(Reals), Dim::Static(4))));
        assert!(
            !ZeroSum(Dim::Static(3)).subset_of(&CartPow(Box::new(NonNegReals), Dim::Static(3)))
        );
        assert!(!Ordered(Dim::Static(3)).subset_of(&ZeroSum(Dim::Static(3))));
        // corrcholesky(n) is a set of n×n matrices with entries in [-1, 1].
        let square = |elem: ValueSet, rows: Dim, cols: Dim| {
            CartPow(Box::new(CartPow(Box::new(elem), cols)), rows)
        };
        let l3 = CorrCholesky(Dim::Static(3));
        assert!(l3.subset_of(&square(Reals, Dim::Static(3), Dim::Static(3))));
        assert!(l3.subset_of(&square(Reals, Dim::Dynamic, Dim::Dynamic)));
        assert!(l3.subset_of(&square(Interval(-1.0, 1.0), Dim::Static(3), Dim::Static(3))));
        assert!(!l3.subset_of(&square(NonNegReals, Dim::Static(3), Dim::Static(3))));
        assert!(!l3.subset_of(&square(Reals, Dim::Static(3), Dim::Static(4))));
        assert!(!l3.subset_of(&CartPow(Box::new(Reals), Dim::Static(9))));
        assert!(!l3.subset_of(&CorrCholesky(Dim::Static(2))));
        assert!(
            CartPow(Box::new(UnitInterval), Dim::Static(3))
                .subset_of(&CartPow(Box::new(Reals), Dim::Static(3)))
        );
        assert!(
            !CartPow(Box::new(Reals), Dim::Static(3))
                .subset_of(&CartPow(Box::new(Reals), Dim::Static(4)))
        );
    }

    #[test]
    fn boundedness() {
        use ValueSet::*;
        assert_eq!(UnitInterval.is_bounded(), Some(true));
        assert_eq!(StdSimplex(Dim::Dynamic).is_bounded(), Some(true));
        assert_eq!(Ordered(Dim::Static(1)).is_bounded(), Some(false));
        assert_eq!(Ordered(Dim::Static(3)).is_bounded(), Some(false));
        assert_eq!(ZeroSum(Dim::Static(1)).is_bounded(), Some(true));
        assert_eq!(ZeroSum(Dim::Static(2)).is_bounded(), Some(false));
        assert_eq!(ZeroSum(Dim::Dynamic).is_bounded(), None);
        assert_eq!(CorrCholesky(Dim::Static(3)).is_bounded(), Some(true));
        assert_eq!(CorrCholesky(Dim::Dynamic).is_bounded(), Some(true));
        assert_eq!(Interval(0.0, 1.0).is_bounded(), Some(true));
        assert_eq!(Interval(0.0, f64::INFINITY).is_bounded(), Some(false));
        assert_eq!(Reals.is_bounded(), Some(false));
        assert_eq!(
            CartPow(Box::new(UnitInterval), Dim::Static(3)).is_bounded(),
            Some(true)
        );
        assert_eq!(
            CartPow(Box::new(UnitInterval), Dim::Dynamic).is_bounded(),
            None
        );
        assert_eq!(Unknown.is_bounded(), None);
    }

    #[test]
    fn display_surface_vocab() {
        use ValueSet::*;
        assert_eq!(ScalarType::Real.to_string(), "real");
        assert_eq!(Mass::Normalized.to_string(), "normalized");
        assert_eq!(Mass::LocallyFinite.to_string(), "locally-finite");
        assert_eq!(Phase::Stochastic.to_string(), "stochastic");
        assert_eq!(Dim::Static(3).to_string(), "3");
        assert_eq!(Dim::Dynamic.to_string(), "?");
        assert_eq!(Reals.to_string(), "reals");
        assert_eq!(StdSimplex(Dim::Static(4)).to_string(), "stdsimplex(4)");
        assert_eq!(Ordered(Dim::Static(4)).to_string(), "ordered(4)");
        assert_eq!(ZeroSum(Dim::Dynamic).to_string(), "zerosum(?)");
        assert_eq!(CorrCholesky(Dim::Static(2)).to_string(), "corrcholesky(2)");
        assert_eq!(Interval(0.0, 1.0).to_string(), "interval(0, 1)");
        assert_eq!(
            CartPow(Box::new(Reals), Dim::Dynamic).to_string(),
            "cartpow(reals, ?)"
        );
    }

    #[test]
    fn natural_extents() {
        assert_eq!(
            ValueSet::natural_of(&Type::Scalar(ScalarType::Real)),
            ValueSet::Reals
        );
        let vec3 = Type::Array {
            shape: Box::new([Dim::Static(3)]),
            elem: Box::new(Type::Scalar(ScalarType::Integer)),
        };
        assert_eq!(
            ValueSet::natural_of(&vec3),
            ValueSet::CartPow(Box::new(ValueSet::Integers), Dim::Static(3))
        );
        // A measure's extent is its domain's; callables have none.
        let m = Type::Measure {
            domain: Box::new(Type::Scalar(ScalarType::Real)),
            mass: Mass::Normalized,
        };
        assert_eq!(ValueSet::natural_of(&m), ValueSet::Reals);
        let k = Type::Kernel {
            inputs: Box::new([]),
            mass: Mass::Normalized,
        };
        assert_eq!(ValueSet::natural_of(&k), ValueSet::Unknown);
    }
}
