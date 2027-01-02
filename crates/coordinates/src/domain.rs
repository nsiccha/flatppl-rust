use flatppl_core::{Dim, Module, Type, ValueSet};
use serde::Serialize;

/// A value set as JSON, written from the inferred [`ValueSet`].
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "set", rename_all = "lowercase")]
pub enum Domain {
    Reals,
    PosReals,
    NonNegReals,
    UnitInterval,
    Integers,
    PosIntegers,
    NonNegIntegers,
    Booleans,
    Complexes,
    RngStates,
    Anything,
    Interval {
        lo: Bound,
        hi: Bound,
    },
    StdSimplex {
        n: Option<u32>,
    },
    Ordered {
        n: Option<u32>,
    },
    ZeroSum {
        n: Option<u32>,
    },
    /// `corrcholesky(n)`: n×n Cholesky factors of correlation matrices.
    CorrCholesky {
        n: Option<u32>,
    },
    /// A power of scalars flattens its per-axis powers into one shape; an
    /// array of arrays keeps one level per array (its type says which, see
    /// [`Domain::of_value`]). `None` is a dynamic extent.
    CartPow {
        of: Box<Domain>,
        shape: Vec<Option<u32>>,
    },
    CartProd {
        of: Vec<Domain>,
    },
    Record {
        fields: Vec<DomainField>,
    },
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DomainField {
    pub name: String,
    pub set: Domain,
}

/// An interval bound. JSON has no infinity, so the infinite bounds are strings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bound(pub f64);

impl Serialize for Bound {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            f64::INFINITY => serializer.serialize_str("inf"),
            f64::NEG_INFINITY => serializer.serialize_str("-inf"),
            value => serializer.serialize_f64(value),
        }
    }
}

impl Domain {
    /// Preserve the distinction between multi-axis arrays and arrays of arrays
    /// when a host needs to reconstruct the value rather than inspect its shape.
    pub fn of_value(module: &Module, set: &ValueSet, ty: &Type) -> Self {
        match (set, ty) {
            (ValueSet::CartPow(_, _), Type::Array { elem, shape }) => {
                let mut cell = set;
                for _ in shape {
                    let ValueSet::CartPow(inner, _) = cell else {
                        return Self::of(module, set);
                    };
                    cell = inner;
                }
                Self::CartPow {
                    of: Box::new(Self::of_value(module, cell, elem)),
                    shape: shape.iter().map(|&dim| extent(dim)).collect(),
                }
            }
            // A positional product merges the record types. Keep each factor's
            // fields together and recover their array shapes from the merged type.
            (ValueSet::CartProd(parts), Type::Record(fields)) => Self::CartProd {
                of: parts
                    .iter()
                    .map(|part| {
                        let ValueSet::RecordSet(sets) = part else {
                            return Self::of_value(module, part, ty);
                        };
                        let fields = fields
                            .iter()
                            .filter(|(name, _)| sets.iter().any(|(key, _)| key == name))
                            .cloned()
                            .collect();
                        Self::of_value(module, part, &Type::Record(fields))
                    })
                    .collect(),
            },
            (ValueSet::RecordSet(sets), Type::Record(fields)) => Self::Record {
                fields: fields
                    .iter()
                    .map(|(name, ty)| {
                        let set = sets
                            .iter()
                            .find(|(key, _)| key == name)
                            .map(|(_, set)| set)
                            .unwrap_or(&ValueSet::Unknown);
                        DomainField {
                            name: module.resolve(*name).into(),
                            set: Self::of_value(module, set, ty),
                        }
                    })
                    .collect(),
            },
            (ValueSet::CartPow(row, n), Type::Table { columns, .. }) => Self::CartPow {
                of: Box::new(Self::of_value(module, row, &Type::Record(columns.clone()))),
                shape: vec![extent(*n)],
            },
            _ => Self::of(module, set),
        }
    }

    pub fn of(module: &Module, set: &ValueSet) -> Self {
        match set {
            ValueSet::Reals => Self::Reals,
            ValueSet::PosReals => Self::PosReals,
            ValueSet::NonNegReals => Self::NonNegReals,
            ValueSet::UnitInterval => Self::UnitInterval,
            ValueSet::Integers => Self::Integers,
            ValueSet::PosIntegers => Self::PosIntegers,
            ValueSet::NonNegIntegers => Self::NonNegIntegers,
            ValueSet::Booleans => Self::Booleans,
            ValueSet::Complexes => Self::Complexes,
            ValueSet::RngStates => Self::RngStates,
            ValueSet::Anything => Self::Anything,
            ValueSet::Interval(lo, hi) => Self::Interval {
                lo: Bound(*lo),
                hi: Bound(*hi),
            },
            ValueSet::StdSimplex(n) => Self::StdSimplex { n: extent(*n) },
            ValueSet::Ordered(n) => Self::Ordered { n: extent(*n) },
            ValueSet::ZeroSum(n) => Self::ZeroSum { n: extent(*n) },
            ValueSet::CorrCholesky(n) => Self::CorrCholesky { n: extent(*n) },
            ValueSet::CartPow(elem, n) => {
                let mut shape = vec![extent(*n)];
                let mut elem = elem.as_ref();
                while let ValueSet::CartPow(inner, n) = elem {
                    shape.push(extent(*n));
                    elem = inner;
                }
                Self::CartPow {
                    of: Box::new(Self::of(module, elem)),
                    shape,
                }
            }
            ValueSet::CartProd(parts) => Self::CartProd {
                of: parts.iter().map(|s| Self::of(module, s)).collect(),
            },
            ValueSet::RecordSet(fields) => Self::Record {
                fields: fields
                    .iter()
                    .map(|(name, set)| DomainField {
                        name: module.resolve(*name).into(),
                        set: Self::of(module, set),
                    })
                    .collect(),
            },
            ValueSet::Deferred | ValueSet::Unknown => Self::Unknown,
        }
    }
}

fn extent(dim: Dim) -> Option<u32> {
    match dim {
        Dim::Static(n) => Some(n),
        Dim::Dynamic => None,
    }
}
