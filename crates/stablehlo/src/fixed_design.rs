//! Share pointwise work and count binary outcomes on repeated fixed data.

use super::constants::{MAX_FOLDED_ELEMENTS, element_count};
use super::*;
use std::collections::HashSet;

const LOGIT_BLOCK: u64 = 32;

#[derive(Default)]
struct Design {
    // One fixed, typed column per component of a row key. Compare the real bits,
    // including signed zero, after conversion to the emitted precision.
    columns: Vec<Vec<u64>>,
    visited: HashSet<String>,
}

impl Design {
    /// Visit each row with its group number, returning the first row of each
    /// group. Require enough reuse to pay for the gather and its adjoint.
    fn partition(
        &self,
        rows: usize,
        min_reuse: usize,
        mut visit: impl FnMut(usize, usize) -> Option<()>,
    ) -> Option<Vec<Scalar>> {
        if self.columns.is_empty() {
            return None;
        }
        let mut indices = Vec::new();
        let mut groups = HashMap::new();
        let mut key = Vec::with_capacity(self.columns.len());
        for i in 0..rows {
            key.clear();
            key.extend(self.columns.iter().map(|col| col[i]));
            let group = if let Some(&group) = groups.get(&key) {
                group
            } else {
                let group = indices.len();
                if group >= rows / min_reuse {
                    return None;
                }
                groups.insert(key.clone(), group);
                indices.push(Scalar::Int(i as i64));
                group
            };
            visit(i, group)?;
        }
        Some(indices)
    }

    fn fixed_rows(&mut self, e: &Emitter, value: &Value, rows: usize, width: usize) -> Option<()> {
        if self.columns.len().checked_add(width)?.checked_mul(rows)? > MAX_FOLDED_ELEMENTS {
            return None;
        }
        for j in 0..width {
            let keys = (0..rows)
                .map(|i| match e.fixed_scalar_at(value, i * width + j)? {
                    Scalar::Real(x) => Some(x.to_bits()),
                    Scalar::Int(x) => Some(x as u64),
                    Scalar::Bool(x) => Some(u64::from(x)),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            self.columns.push(keys);
        }
        Some(())
    }

    /// A scalar broadcast shares all of its live inputs. For a pointwise
    /// operation, equal input rows imply equal results, whatever the operation.
    /// Row projection must keep this arithmetic in its original order.
    fn visit(&mut self, e: &Emitter, value: &Value, rows: usize) -> Option<()> {
        let elements = element_count(&value.ty)?;
        if elements == 1 || !self.visited.insert(value.ssa.clone()) {
            return Some(());
        }
        if elements != rows || self.visited.len() > 64 {
            return None;
        }
        if let Some(values) = e.constants.get(&value.ssa) {
            return if values.len() == 1 {
                Some(())
            } else {
                self.fixed_rows(e, value, rows, 1)
            };
        }
        let op = &e.pointwise.get(&value.ssa)?.op;
        match op {
            Pointwise::Reshape(_)
            | Pointwise::Unary(..)
            | Pointwise::Binary(..)
            | Pointwise::ChloUnary(..)
            | Pointwise::ChloBinary(..)
            | Pointwise::Compare(..)
            | Pointwise::Convert(..)
            | Pointwise::Select(..) => {
                for input in op.inputs() {
                    self.visit(e, input, rows)?;
                }
                Some(())
            }
            Pointwise::Broadcast(input, _) if element_count(&input.ty) == Some(1) => Some(()),
            // A fixed matrix times one shared vector. Compare every ordered
            // component of each matrix row, preserving the original contraction.
            Pointwise::Dot(matrix, coefficients, 1, 0, 0) => {
                let [Some(n), Some(k)] = shape(&matrix.ty) else {
                    return None;
                };
                if *n != rows as u64 || shape(&coefficients.ty) != [Some(*k)] {
                    return None;
                }
                self.fixed_rows(e, matrix, rows, usize::try_from(*k).ok()?)
            }
            // Fixed, possibly strided views are already understood by the cache.
            _ => self.fixed_rows(e, value, rows, 1),
        }
    }
}

impl Emitter<'_> {
    /// Evaluate an expensive scalar operation on one representative per
    /// fixed design row. Preserve all output cells in their original order.
    pub(super) fn repeated_unary(&mut self, op: &str, x: &Value) -> Option<Value> {
        let n = element_count(&x.ty)?;
        if x.elem != ElemKind::Real
            || !(64..=MAX_FOLDED_ELEMENTS).contains(&n)
            || self.batch_rank(x) != 0
        {
            return None;
        }
        let mut design = Design::default();
        design.visit(self, x, n)?;
        let mut restore = Vec::new();
        let indices = design.partition(n, 4, |_, j| {
            restore.push(Scalar::Int(j as i64));
            Some(())
        })?;
        let axes = Axes {
            batch: 0,
            layers: vec![1],
        };
        let ty = MlirTy::Ranked(vec![Some(indices.len() as u64)]);
        let indices = self.folded_constant(indices, ty, axes.clone())?;
        let ty = MlirTy::Ranked(vec![Some(n as u64)]);
        let restore = self.folded_constant(restore, ty.clone(), axes.clone())?;
        let reps = self
            .design_rows(x, &indices, &mut HashMap::new())
            .unwrap_or_else(|| {
                let flat = self.reshape_axes(x, ty, axes);
                self.gather(&flat, &indices, 0)
            });
        let values = self.unary(op, &reps);
        // Keep XLA from recomputing the map in each lane of the gather.
        let values = self.unary("stablehlo.optimization_barrier", &values);
        let flat = self.gather(&values, &restore, 0);
        Some(self.reshape_axes(&flat, x.ty.clone(), self.axes_of(x)))
    }

    /// A binary law on a fixed design and response. `parameter` is the
    /// linear predictor of a link density (`logit`), or a probability whose
    /// logit the emitter recovers.
    pub(super) fn reduce_binary_design(
        &mut self,
        parameter: NodeId,
        observed: NodeId,
        logit: bool,
        trials: Option<NodeId>,
    ) -> Option<Value> {
        if self.target != crate::Target::Cpu
            || self.fold_design_scans
            || !self.call_frame.is_empty()
        {
            return None;
        }
        let observed_type = self.type_of(observed)?;
        let (ty, _) = crate::types::mlir_type_of_ty(observed, observed_type, self.dtype).ok()?;
        let rows = element_count(&ty)?;
        let group = (2..=MAX_FOLDED_ELEMENTS).contains(&rows);
        let block = trials.is_none() && self.block_binary_rows(&ty, rows as u64);
        if !group && !block {
            return None;
        }
        // A bound argument has no fixed cells. This also catches the usual
        // self-module reference to a promoted file-backed observation.
        for id in [observed, self.resolve_ref_one(observed)] {
            if let Some(y) = self.bound_tensor(id) {
                self.fixed_scalar_at(&y, 0)?;
                break;
            }
        }
        // A failed proof must leave the latent predictor, its status checks
        // and the backend's original scan choice intact.
        let mut trial = self.clone();
        let y = trial.lower_node(observed).ok()?;
        if y.ty != ty || trial.batch_rank(&y) != 0 || trial.fixed_scalar_at(&y, 0).is_none() {
            return None;
        }
        let trials = match trials {
            Some(id) => {
                let t = trial.lower_node(id).ok()?;
                if t.ty != ty || trial.batch_rank(&t) != 0 || trial.fixed_scalar_at(&t, 0).is_none()
                {
                    return None;
                }
                Some(t)
            }
            None => None,
        };
        trial.fold_design_scans = group;
        let p = trial.lower_node(parameter).ok()?;
        trial.fold_design_scans = false;
        if p.ty != y.ty || trial.batch_rank(&p) != 0 {
            return None;
        }
        let z = if logit {
            p
        } else {
            trial.invlogit_operand(&p)?
        };
        let result = if group && let Some(score) = trial.count_binary_rows(&z, &y, trials.as_ref())
        {
            score
        } else if block {
            trial.block_bernoulli_logits(&z, &y, rows as u64)?
        } else {
            return None;
        };
        *self = trial;
        Some(result)
    }

    // Padding a flattened matrix forces a copy before the reduction.
    // Block a matrix only when the factors fit without padding.
    pub(crate) fn block_binary_rows(&self, ty: &MlirTy, rows: u64) -> bool {
        self.target == crate::Target::Cpu
            && matches!(self.dtype, Dtype::F64)
            && !self.host_batch
            && (shape(ty).len() == 1 || rows.is_multiple_of(4))
            && rows >= LOGIT_BLOCK
    }

    /// Combine up to 32 factors (1 + exp(-|z|)) before taking a logarithm. Carry
    /// the excess above one to preserve small tails. Each product is at most
    /// 2^32, and zero padding contributes a factor of one.
    pub(crate) fn block_bernoulli_logits(
        &mut self,
        z: &Value,
        y: &Value,
        rows: u64,
    ) -> Option<Value> {
        let one = self.scalar(1.0);
        let zero = self.scalar(0.0);
        let success = self.compare("EQ", y, &one);
        let failure = self.compare("EQ", y, &zero);
        let supported = self.or(&success, &failure);
        if !self.always_true(&supported) {
            return None;
        }
        let magnitude = self.abs(z);
        let log_odds = self.neg(&magnitude);
        let offset = crate::registry::bernoulli_offset(self, z, &success, &log_odds);
        let linear = self.reduce_sum(&offset);
        let mut excess = self.exp(&log_odds);
        let mut height = LOGIT_BLOCK;
        if shape(&excess.ty).len() > 1 {
            height = height.min(1 << rows.trailing_zeros());
            excess = self.reshape(&excess, MlirTy::Ranked(vec![Some(rows)]));
        }
        let width = rows.div_ceil(height);
        if !rows.is_multiple_of(height) {
            excess = self.pad_zeros(&excess, &[0], &[width * height - rows]);
        }
        excess = self.reshape(&excess, MlirTy::Ranked(vec![Some(height), Some(width)]));
        while height > 1 {
            height /= 2;
            let a = self.slice(&excess, &[0, 0], &[height, width], &[1, 1]);
            let b = self.slice(&excess, &[height, 0], &[height * 2, width], &[1, 1]);
            let sum = self.add(&a, &b);
            let product = self.mul(&a, &b);
            excess = self.add(&sum, &product);
        }
        let excess = self.reshape(&excess, MlirTy::Ranked(vec![Some(width)]));
        let logs = self.log1p(&excess);
        let common = self.reduce_sum(&logs);
        Some(self.sub(&linear, &common))
    }

    /// Select fixed rows before applying a shared GLM coefficient vector.
    pub(crate) fn bernoulli_regression_rows(
        &mut self,
        x: &Value,
        y: &Value,
    ) -> Option<(Value, Value, Value)> {
        let [Some(rows), Some(width)] = shape(&x.ty) else {
            return None;
        };
        if self.fold_design_scans
            || !self.call_frame.is_empty()
            || self.batch_rank(x) != 0
            || self.batch_rank(y) != 0
            || shape(&y.ty) != [Some(*rows)]
            || !matches!(element_count(&y.ty), Some(2..=MAX_FOLDED_ELEMENTS))
            || self.fixed_scalar_at(y, 0).is_none()
        {
            return None;
        }
        let (rows, width) = (usize::try_from(*rows).ok()?, *width);
        let mut design = Design::default();
        design.fixed_rows(self, x, rows, usize::try_from(width).ok()?)?;
        let (indices, hits, misses, _) = self.binary_partition(&design, y, rows, None)?;
        let ty = MlirTy::Ranked(vec![shape(&indices.ty)[0], Some(width)]);
        let representatives = self.fold_gather_cells(x, &indices, ty, self.axes_of(x))?;
        Some((representatives, hits, misses))
    }

    fn count_binary_rows(&mut self, z: &Value, y: &Value, trials: Option<&Value>) -> Option<Value> {
        let rows = element_count(&y.ty)?;
        let mut design = Design::default();
        design.visit(self, z, rows)?;
        let (indices, hits, misses, constant) = self.binary_partition(&design, y, rows, trials)?;
        let reps = self
            .design_rows(z, &indices, &mut HashMap::new())
            .unwrap_or_else(|| {
                let flat = self.reshape_axes(
                    z,
                    MlirTy::Ranked(vec![Some(rows as u64)]),
                    self.axes_of(&indices),
                );
                self.gather(&flat, &indices, 0)
            });
        let scores = crate::registry::binomial_logit_score(self, &reps, &hits, &misses);
        let total = self.reduce_sum(&scores);
        if constant == 0.0 {
            return Some(total);
        }
        let coefficient = self.scalar(constant);
        Some(self.add(&total, &coefficient))
    }

    // Select fixed cells before the live arithmetic. Gathering the finished
    // logits would require the reverse pass to scatter back to every row.
    fn design_rows(
        &mut self,
        value: &Value,
        indices: &Value,
        cache: &mut HashMap<String, Value>,
    ) -> Option<Value> {
        if let Some(hit) = cache.get(&value.ssa) {
            return Some(hit.clone());
        }
        if self.batch_rank(value) != 0 {
            return None;
        }
        let ty = indices.ty.clone();
        let axes = self.axes_of(indices);
        let reduced = if self.constants.contains_key(&value.ssa) {
            let flat = if shape(&value.ty).len() == 1 {
                value.clone()
            } else {
                let len = element_count(&value.ty)? as u64;
                self.reshape_axes(value, MlirTy::Ranked(vec![Some(len)]), axes.clone())
            };
            self.fold_gather_cells(&flat, indices, ty, axes)?
        } else {
            match self.pointwise.get(&value.ssa)?.op.clone() {
                Pointwise::Broadcast(a, dims) if a.ty == MlirTy::Scalar => {
                    self.expand_axes(&a, &dims, ty, axes)
                }
                Pointwise::Dot(matrix, coeff, 1, 0, 0) => {
                    let dims = MlirTy::Ranked(vec![shape(&indices.ty)[0], shape(&matrix.ty)[1]]);
                    let selected =
                        self.fold_gather_cells(&matrix, indices, dims, self.axes_of(&matrix))?;
                    self.matvec(&selected, &coeff)
                }
                Pointwise::Unary(op, a) => {
                    let a = self.design_rows(&a, indices, cache)?;
                    self.unary(&op, &a)
                }
                Pointwise::Select(c, a, b) => {
                    let c = self.design_rows(&c, indices, cache)?;
                    let a = self.design_rows(&a, indices, cache)?;
                    let b = self.design_rows(&b, indices, cache)?;
                    self.select(&c, &a, &b)
                }
                Pointwise::Binary(op, a, b) => {
                    let a = self.design_rows(&a, indices, cache)?;
                    let b = self.design_rows(&b, indices, cache)?;
                    self.emit_binary(&op, &a, &b)
                }
                _ => return None,
            }
        };
        cache.insert(value.ssa.clone(), reduced.clone());
        Some(reduced)
    }

    fn binary_partition(
        &mut self,
        design: &Design,
        y: &Value,
        rows: usize,
        trials: Option<&Value>,
    ) -> Option<(Value, Value, Value, f64)> {
        let mut counts: Vec<[u32; 2]> = Vec::new();
        let mut constant = 0.;
        let indices = design.partition(rows, 2, |i, group| {
            let y = self.fixed_scalar_at(y, i)?;
            let (n, k) = if let Some(trials) = trials {
                // A product of Binomial laws keeps the original coefficients.
                // With at most 4096 rows these totals are exact even in f32.
                let (Scalar::Int(n), Scalar::Int(k)) = (self.fixed_scalar_at(trials, i)?, y) else {
                    return None;
                };
                if !(1..=4096).contains(&n) || !(0..=n).contains(&k) {
                    return None;
                }
                constant += constants::log_choose(n, k);
                (n as u32, k as u32)
            } else {
                let hit = match y {
                    Scalar::Int(0) | Scalar::Real(0.0) | Scalar::Bool(false) => 0,
                    Scalar::Int(1) | Scalar::Real(1.0) | Scalar::Bool(true) => 1,
                    _ => return None,
                };
                (1, hit)
            };
            if group == counts.len() {
                counts.push([0; 2]);
            }
            counts[group][0] += n - k;
            counts[group][1] += k;
            Some(())
        })?;
        let ty = MlirTy::Ranked(vec![Some(indices.len() as u64)]);
        let axes = Axes {
            batch: 0,
            layers: vec![1],
        };
        let hits = counts
            .iter()
            .map(|c| Scalar::Real(f64::from(c[1])))
            .collect();
        let misses = counts
            .iter()
            .map(|c| Scalar::Real(f64::from(c[0])))
            .collect();
        let hits = self.folded_constant(hits, ty.clone(), axes.clone())?;
        let misses = self.folded_constant(misses, ty.clone(), axes.clone())?;
        let indices = self.folded_constant(indices, ty, axes)?;
        Some((indices, hits, misses, constant))
    }
}
