//! Count Bernoulli and Binomial outcomes whose emitted logits agree for every scoring input.

use super::constants::{MAX_FOLDED_ELEMENTS, element_count};
use super::*;
use std::collections::HashSet;

#[derive(Default)]
struct Design {
    // One fixed, typed column per component of a row key. Compare the real bits,
    // including signed zero, after conversion to the emitted precision.
    columns: Vec<Vec<u64>>,
    visited: HashSet<String>,
}

impl Design {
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
        if !matches!(element_count(&ty), Some(2..=MAX_FOLDED_ELEMENTS)) {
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
        trial.fold_design_scans = true;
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
        let result = trial.count_binary_rows(&z, &y, trials.as_ref())?;
        *self = trial;
        Some(result)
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
        if shape(&value.ty).len() != 1 || self.batch_rank(value) != 0 {
            return None;
        }
        let ty = indices.ty.clone();
        let axes = self.axes_of(indices);
        let reduced = if self.constants.contains_key(&value.ssa) {
            self.fold_gather_cells(value, indices, ty, axes)?
        } else {
            match self.pointwise.get(&value.ssa)?.op.clone() {
                Pointwise::Broadcast(a, dims) if a.ty == MlirTy::Scalar => {
                    self.expand_axes(&a, &dims, ty, axes)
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
        if design.columns.is_empty() {
            return None;
        }
        let mut groups = HashMap::new();
        let mut indices = Vec::new();
        let mut counts: Vec<[u32; 2]> = Vec::new();
        let mut key = Vec::with_capacity(design.columns.len());
        let mut constant = 0.;
        for i in 0..rows {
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
            key.clear();
            key.extend(design.columns.iter().map(|c| c[i]));
            let group = if let Some(&group) = groups.get(&key) {
                group
            } else {
                let group = indices.len();
                groups.insert(key.clone(), group);
                indices.push(Scalar::Int(i as i64));
                counts.push([0; 2]);
                group
            };
            // A gather and its reverse scatter have a cost. Require at least
            // two observations per representative on average.
            if indices.len() > rows / 2 {
                return None;
            }
            counts[group][0] += n - k;
            counts[group][1] += k;
        }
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
