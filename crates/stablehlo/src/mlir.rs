//! The MLIR-side type model + textual rendering the StableHLO emitter needs
//! for every SSA value: a shaped-tensor type and its `render` to text.
//!
//! `MlirTy` deliberately carries no element dtype — FlatPPL never mandates a
//! precision (spec grounding), so the element type (`f32`/`f64`) is supplied
//! by the caller's [`crate::Dtype`] only at [`MlirTy::render`] time. The
//! FlatPDL `Type`/`Dim` → `MlirTy` mapping itself lives in `types.rs`.
//!
//! [`ElemKind`] is the orthogonal axis `MlirTy`/`Dtype` don't carry: which
//! element *family* (spec §03) a value's tensor holds.
//! Every [`Value`] carries one; [`MlirTy::render`] combines it with `Dtype`
//! to pick the concrete element string.

use crate::Dtype;

/// An MLIR tensor type, shape-only (no baked-in element dtype).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MlirTy {
    /// A rank-0 tensor (`tensor<f32>`) — FlatPDL scalars.
    Scalar,
    /// A ranked tensor with a (possibly partially dynamic) static shape.
    /// `None` entries render as MLIR's `?` (a dynamic dimension).
    Ranked(Vec<Option<u64>>),
    /// A tuple of MLIR types (`tuple<...>`).
    Tuple(Vec<MlirTy>),
    /// The rng-state key tensor (spec §07 rng ABI) — always `tensor<2xui64>`,
    /// independent of [`Dtype`] (the key is never a float).
    Key,
}

/// The element family of a value's tensor, orthogonal to shape (`MlirTy`)
/// and float precision (`Dtype`). Resolved from a value's inferred scalar
/// kind (spec §03).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElemKind {
    Real,
    Complex,
    Int,
    Bool,
}

/// One SSA value: its name (`%0`, `%arg0`, …), MLIR type, and element kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Value {
    pub ssa: String,
    pub ty: MlirTy,
    pub elem: ElemKind,
}

/// One lowered FlatPDL value: a tensor, or a record of lowered fields in
/// declared field order (spec §03 "Records"). A table is the record of its
/// columns, each column carrying the row axis first. At a function boundary its
/// leaves become positional tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lowered {
    Tensor(Value),
    Record(Vec<(String, Lowered)>),
}

impl Lowered {
    /// Append the tensor leaves depth-first in declared field order — the
    /// order of the emitted arguments and results.
    pub(crate) fn leaves(self, out: &mut Vec<Value>) {
        match self {
            Lowered::Tensor(value) => out.push(value),
            Lowered::Record(fields) => {
                for (_, field) in fields {
                    field.leaves(out);
                }
            }
        }
    }

    /// Rebuild this structure with tensor leaves taken from `values`, in
    /// [`Lowered::leaves`] order.
    pub(crate) fn with_leaves(&self, values: &mut impl Iterator<Item = Value>) -> Lowered {
        match self {
            Lowered::Tensor(_) => Lowered::Tensor(values.next().expect("one value per leaf")),
            Lowered::Record(fields) => Lowered::Record(
                fields
                    .iter()
                    .map(|(name, field)| (name.clone(), field.with_leaves(values)))
                    .collect(),
            ),
        }
    }

    /// Whether both have the same field names and nesting.
    pub(crate) fn same_structure(&self, other: &Lowered) -> bool {
        match (self, other) {
            (Lowered::Tensor(_), Lowered::Tensor(_)) => true,
            (Lowered::Record(a), Lowered::Record(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|((n, x), (m, y))| n == m && x.same_structure(y))
            }
            _ => false,
        }
    }
}

impl MlirTy {
    /// Element type spelling used in the emitted signature.
    pub fn element_type(&self, dtype: Dtype, elem: ElemKind) -> &'static str {
        if self == &Self::Key {
            return "ui64";
        }
        match elem {
            ElemKind::Real => match dtype {
                Dtype::F32 => "f32",
                Dtype::F64 => "f64",
            },
            ElemKind::Complex => match dtype {
                Dtype::F32 => "complex<f32>",
                Dtype::F64 => "complex<f64>",
            },
            ElemKind::Int => match dtype {
                Dtype::F32 => "i32",
                Dtype::F64 => "i64",
            },
            ElemKind::Bool => "i1",
        }
    }

    /// Render as textual MLIR: `tensor<f32>` (rank-0), `tensor<3xf32>`,
    /// `tensor<2x3xf32>`, `tensor<?x3xf32>` for a dynamic leading dim, and
    /// `tuple<...>` for a tuple of MLIR types. `dtype` supplies the float
    /// precision, `elem` the element family. Complex tensors use
    /// `complex<f32>` or `complex<f64>`. An empty `Ranked` shape renders the same as
    /// `Scalar` (both are rank-0).
    pub fn render(&self, dtype: Dtype, elem: ElemKind) -> String {
        let e = self.element_type(dtype, elem);
        match self {
            MlirTy::Scalar => format!("tensor<{e}>"),
            MlirTy::Ranked(dims) => {
                let mut out = String::from("tensor<");
                for dim in dims {
                    match dim {
                        Some(n) => out.push_str(&n.to_string()),
                        None => out.push('?'),
                    }
                    out.push('x');
                }
                out.push_str(e);
                out.push('>');
                out
            }
            MlirTy::Tuple(parts) => {
                let inner: Vec<String> = parts.iter().map(|p| p.render(dtype, elem)).collect();
                format!("tuple<{}>", inner.join(", "))
            }
            // Pinned in the rng-threaded-rand plan's Task-1 spike: dtype-
            // independent, always `ui64` (never `f32`/`f64`).
            MlirTy::Key => "tensor<2xui64>".to_string(),
        }
    }
}
