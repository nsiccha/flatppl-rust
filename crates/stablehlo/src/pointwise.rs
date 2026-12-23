//! Typed pointwise recipes shared by consumer expansion and horizontal packing.
//! Expansion keeps batch-invariant work hoisted and preserves arithmetic order.
//! Reductions participate only in packing, never pointwise expansion.

use super::*;

#[derive(Clone)]
pub(super) struct GatherDimensions {
    pub offsets: Vec<usize>,
    pub collapsed: Vec<usize>,
    pub operand_batches: Vec<usize>,
    pub index_batches: Vec<usize>,
    pub index_map: Vec<usize>,
    pub index_vector: usize,
    pub slice_sizes: Vec<u64>,
}

#[derive(Clone)]
pub(super) enum Pointwise {
    Unary(String, Value),
    LogNdtr(Value),
    ChloUnary(String, Value),
    ChloBinary(String, Value, Value),
    Binary(String, Value, Value),
    Compare(String, Value, Value),
    Select(Value, Value, Value),
    Convert(Value, ElemKind),
    JoinComplex(Value, Value),
    ComplexPart(Value, bool),
    Bitcast(Value, ElemKind),
    Broadcast(Value, Vec<u64>),
    Reshape(Value),
    Slice(Value, Vec<u64>, Vec<u64>, Vec<u64>),
    Transpose(Value, Vec<u64>),
    // In-bounds, zero-based selections, including equivalent vector concatenations.
    Gather(Value, usize, Vec<u64>),
    DynamicGather(Value, Value, GatherDimensions),
    // Physical contraction axes and the existing shared batch prefix.
    Dot(Value, Value, usize, usize, usize),
    Concat(Vec<Value>, usize),
    Reduce(Value, usize, String, String),
    // Native factor and solve; solve flags select right-side and lower forms.
    Cholesky(Value),
    TriSolve(Value, Value, bool, bool),
}

#[derive(Clone)]
pub(super) struct Producer {
    pub value: Value,
    pub op: Pointwise,
}

impl Pointwise {
    pub(super) fn inputs(&self) -> Vec<&Value> {
        match self {
            Self::Unary(_, a)
            | Self::LogNdtr(a)
            | Self::ChloUnary(_, a)
            | Self::Convert(a, _)
            | Self::ComplexPart(a, _)
            | Self::Bitcast(a, _)
            | Self::Broadcast(a, _)
            | Self::Reshape(a)
            | Self::Slice(a, ..)
            | Self::Transpose(a, _)
            | Self::Gather(a, ..)
            | Self::Reduce(a, ..)
            | Self::Cholesky(a) => vec![a],
            Self::Binary(_, a, b)
            | Self::ChloBinary(_, a, b)
            | Self::JoinComplex(a, b)
            | Self::Compare(_, a, b)
            | Self::DynamicGather(a, b, _)
            | Self::Dot(a, b, ..)
            | Self::TriSolve(a, b, ..) => {
                vec![a, b]
            }
            Self::Select(c, a, b) => vec![c, a, b],
            Self::Concat(values, _) => values.iter().collect(),
        }
    }

    pub(super) fn signature(&self) -> Option<(String, Vec<u64>)> {
        let name = match self {
            Self::Unary(op, _)
            | Self::ChloUnary(op, _)
            | Self::Binary(op, ..)
            | Self::ChloBinary(op, ..) => op.clone(),
            Self::Compare(dir, ..) => format!("compare {dir}"),
            // Packets stack inputs column-wise, so predicate shapes must agree.
            Self::Select(c, a, _) if c.ty != a.ty => return None,
            Self::Select(..) => "select".to_owned(),
            Self::Convert(..) => "convert".to_owned(),
            Self::Broadcast(_, dims) => return Some(("broadcast".to_owned(), dims.clone())),
            Self::Reduce(_, axis, op, init) => {
                return Some((format!("reduce {op} {init}"), vec![*axis as u64]));
            }
            Self::Bitcast(..)
            | Self::JoinComplex(..)
            | Self::ComplexPart(..)
            | Self::LogNdtr(_)
            | Self::Reshape(_)
            | Self::Slice(..)
            | Self::Transpose(..)
            | Self::Gather(..)
            | Self::DynamicGather(..)
            | Self::Dot(..)
            | Self::Concat(..)
            | Self::Cholesky(_)
            | Self::TriSolve(..) => {
                return None;
            }
        };
        Some((name, vec![]))
    }

    /// Preserve segment provenance through opaque replay without exposing new
    /// broadcast recipes to the horizontal packer's hoisting decisions.
    pub(super) fn remap_segment(&self, mut rename: impl FnMut(&Value) -> Value) -> Option<Self> {
        Some(match self {
            Self::Reshape(a) => Self::Reshape(rename(a)),
            Self::Transpose(a, perm) => Self::Transpose(rename(a), perm.clone()),
            Self::Gather(a, axis, indices) => Self::Gather(rename(a), *axis, indices.clone()),
            Self::Slice(a, starts, limits, strides) => {
                Self::Slice(rename(a), starts.clone(), limits.clone(), strides.clone())
            }
            Self::Concat(values, axis) => Self::Concat(values.iter().map(rename).collect(), *axis),
            Self::Reduce(a, axis, op, init) => {
                Self::Reduce(rename(a), *axis, op.clone(), init.clone())
            }
            _ => return None,
        })
    }
}

/// What a link-law density reads in place of the rounded value of a link.
#[derive(Clone, Copy, PartialEq)]
enum Inverse {
    /// The logit of an `invlogit`.
    Logit,
    /// The log of an `exp` or of a `softmax`.
    Log,
}

impl Inverse {
    /// The value whose inverse is zero, which a summary may select as a stand-in.
    fn stand_in(self) -> f64 {
        match self {
            Self::Logit => 0.5,
            Self::Log => 1.0,
        }
    }
}

impl Emitter<'_> {
    /// Recover a logit through layout operations that only copy its probability.
    /// Group summaries may select the exact stand-in probability 0.5 (logit 0).
    pub(crate) fn invlogit_operand(&mut self, p: &Value) -> Option<Value> {
        self.inverse_view(p, Inverse::Logit, &mut HashMap::new())
    }

    /// Recover the log of an `exp` or `softmax` value through layout operations
    /// that only copy it. The log stays finite where the value underflows.
    pub(crate) fn log_operand(&mut self, p: &Value) -> Option<Value> {
        self.inverse_view(p, Inverse::Log, &mut HashMap::new())
    }

    /// `softmax` writes `exp(shifted) / sum`, whose log is `shifted - log(sum)`.
    pub(crate) fn remember_softmax(&mut self, p: &Value) {
        self.softmaxes.insert(p.ssa.clone());
    }

    fn softmax_log(&mut self, exponentials: &Value, sums: &Value) -> Option<Value> {
        let Pointwise::Unary(_, shifted) = self.pointwise.get(&exponentials.ssa)?.op.clone() else {
            return None;
        };
        // Take one log per sum, not one per category.
        let log_sums = match self.pointwise.get(&sums.ssa).map(|p| p.op.clone()) {
            Some(Pointwise::Broadcast(sum, dims)) if !shape(&sums.ty).contains(&None) => {
                let log_sum = self.log(&sum);
                self.expand_axes(&log_sum, &dims, sums.ty.clone(), self.axes_of(sums))
            }
            _ => self.log(sums),
        };
        Some(self.sub(&shifted, &log_sums))
    }

    fn inverse_view(
        &mut self,
        p: &Value,
        inverse: Inverse,
        seen: &mut HashMap<String, Option<Value>>,
    ) -> Option<Value> {
        if let Some(result) = seen.get(&p.ssa) {
            return result.clone();
        }
        let op = self.pointwise.get(&p.ssa)?.op.clone();
        if let Pointwise::Unary(op, z) = op {
            let link = match inverse {
                Inverse::Logit => "stablehlo.logistic",
                Inverse::Log => "stablehlo.exponential",
            };
            return (op == link).then(|| self.axes_view(&z, self.axes_of(p)));
        }
        seen.insert(p.ssa.clone(), None);
        let operand = match op {
            Pointwise::Binary(_, exponentials, sums)
                if inverse == Inverse::Log && self.softmaxes.contains(&p.ssa) =>
            {
                self.softmax_log(&exponentials, &sums)?
            }
            Pointwise::Reshape(input) => {
                let z = self.inverse_view(&input, inverse, seen)?;
                self.reshape_axes(&z, p.ty.clone(), self.axes_of(p))
            }
            Pointwise::Broadcast(input, dims) if !shape(&p.ty).contains(&None) => {
                let z = self.inverse_view(&input, inverse, seen)?;
                self.expand_axes(&z, &dims, p.ty.clone(), self.axes_of(p))
            }
            Pointwise::Slice(input, starts, limits, strides) => {
                let z = self.inverse_view(&input, inverse, seen)?;
                self.slice(&z, &starts, &limits, &strides)
            }
            Pointwise::Transpose(input, perm) => {
                let z = self.inverse_view(&input, inverse, seen)?;
                self.transpose(&z, &perm)
            }
            Pointwise::Concat(parts, axis) => {
                let operands = parts
                    .iter()
                    .map(|v| self.inverse_view(v, inverse, seen))
                    .collect::<Option<Vec<_>>>()?;
                self.concatenate_parts(operands, axis, p.ty.clone(), self.axes_of(p))
            }
            Pointwise::Gather(input, axis, indices) => {
                let cell_axis = axis.checked_sub(self.batch_rank(&input))?;
                let z = self.inverse_view(&input, inverse, seen)?;
                let ty = MlirTy::Ranked(vec![Some(indices.len() as u64)]);
                let cells = indices
                    .into_iter()
                    .map(|i| i64::try_from(i).ok().map(Scalar::Int))
                    .collect::<Option<Vec<_>>>()?;
                let index = self.folded_constant(cells, ty, Axes::default())?;
                self.gather_axis(&z, &index, 0, cell_axis)
            }
            Pointwise::Select(test, yes, no) => {
                let stand_in = |e: &Self, v: &Value| {
                    matches!(
                        e.constants.get(&v.ssa),
                        Some(flatppl_core::Packed::Real(data)) if **data == [inverse.stand_in()]
                    )
                };
                let (a, b) = match (
                    self.inverse_view(&yes, inverse, seen),
                    self.inverse_view(&no, inverse, seen),
                ) {
                    (Some(a), Some(b)) => (a, b),
                    (Some(a), None) if stand_in(self, &no) => (a, self.constant_like(0.0, &no)),
                    (None, Some(b)) if stand_in(self, &yes) => (self.constant_like(0.0, &yes), b),
                    _ => return None,
                };
                self.select(&test, &a, &b)
            }
            _ => return None,
        };
        let operand = self.axes_view(&operand, self.axes_of(p));
        seen.insert(p.ssa.clone(), Some(operand.clone()));
        Some(operand)
    }

    pub(super) fn remember_pointwise(&mut self, ssa: &str, shape_source: &Value, op: Pointwise) {
        let elem = match &op {
            Pointwise::Compare(..) => ElemKind::Bool,
            Pointwise::Convert(_, target) | Pointwise::Bitcast(_, target) => *target,
            Pointwise::JoinComplex(..) => ElemKind::Complex,
            Pointwise::ComplexPart(..) => ElemKind::Real,
            _ => shape_source.elem,
        };
        let value = Value {
            ssa: ssa.to_owned(),
            ty: shape_source.ty.clone(),
            elem,
        };
        self.pointwise
            .insert(ssa.to_owned(), Producer { value, op });
    }

    pub(super) fn expand_pointwise(
        &mut self,
        value: &Value,
        dims: &[u64],
        ty: &MlirTy,
        axes: &Axes,
    ) -> Option<Value> {
        let source = shape(&value.ty);
        let target = shape(ty);
        // Keep batch-invariant scalar work hoisted. Only add cell axes to an
        // existing batch; never enlarge or reinterpret its prefix.
        if source.is_empty()
            || self.batch_rank(value) != source.len()
            || axes.batch != source.len()
            || target.len() <= source.len()
            || target[..source.len()] != *source
            || !dims.iter().copied().eq(0..source.len() as u64)
        {
            return None;
        }
        let key = (value.ssa.clone(), target.to_vec(), axes.clone());
        if let Some(out) = self.expanded.get(&key) {
            return Some(out.clone());
        }
        let mut op = self.pointwise.get(&value.ssa)?.op.clone();
        // A semantic axes view has the same physical shape. Follow it while
        // retaining the viewed value's expansion guard and target layout.
        while let Pointwise::Reshape(ref a) = op {
            if a.ty != value.ty {
                return None;
            }
            op = self.pointwise.get(&a.ssa)?.op.clone();
        }
        let mut expand = |v: &Value| self.expand_axes(v, dims, ty.clone(), axes.clone());
        let out = match op {
            // Compute parameter-only functions once per point, then broadcast
            // their values instead of repeating them along every cell axis.
            Pointwise::Unary(..)
            | Pointwise::LogNdtr(_)
            | Pointwise::ChloUnary(..)
            | Pointwise::ChloBinary(..) => {
                return None;
            }
            Pointwise::Binary(op, a, b) => {
                let a = expand(&a);
                let b = expand(&b);
                self.emit_binary(&op, &a, &b)
            }
            Pointwise::Compare(dir, a, b) => {
                let a = expand(&a);
                let b = expand(&b);
                self.compare(&dir, &a, &b)
            }
            Pointwise::Select(c, ..) if c.ty == MlirTy::Scalar => return None,
            Pointwise::Select(c, a, b) => {
                let c = expand(&c);
                let a = expand(&a);
                let b = expand(&b);
                self.select(&c, &a, &b)
            }
            Pointwise::Convert(a, elem) => {
                let a = expand(&a);
                self.convert(&a, elem)
            }
            Pointwise::Bitcast(..)
            | Pointwise::JoinComplex(..)
            | Pointwise::ComplexPart(..)
            | Pointwise::Broadcast(..)
            | Pointwise::Reshape(_)
            | Pointwise::Slice(..)
            | Pointwise::Transpose(..)
            | Pointwise::Gather(..)
            | Pointwise::DynamicGather(..)
            | Pointwise::Dot(..)
            | Pointwise::Concat(..)
            | Pointwise::Reduce(..)
            | Pointwise::Cholesky(_)
            | Pointwise::TriSolve(..) => return None,
        };
        self.expanded.insert(key, out.clone());
        Some(out)
    }
}
