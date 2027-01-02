//! Pivoted elimination and tensor-axis contractions using portable StableHLO.

use super::batching::tensor;
use super::*;

/// XLA CPU runs each loop-body fusion as a separate thunk. Unrolling a
/// two-step loop lets the whole elimination fuse.
const CPU_MATRIX_UNROLL_LIMIT: u64 = 2;

impl Emitter<'_> {
    /// Thin, unpivoted Householder QR. The zero-column case uses the identity
    /// reflector, retaining an orthonormal basis even for rank-deficient input.
    pub(crate) fn matrix_qr(
        &mut self,
        id: NodeId,
        input: &Value,
    ) -> Result<(Value, Value), EmitError> {
        let MlirTy::Ranked(dims) = self.cell_ty(input) else {
            return Err(EmitError::at(
                id,
                "`qr` requires a static matrix (spec §07)",
            ));
        };
        let [Some(m), Some(n)] = dims.as_slice() else {
            return Err(EmitError::at(
                id,
                "`qr` requires a static matrix (spec §07)",
            ));
        };
        if *m == 0 || *n == 0 || m < n || *m > i32::MAX as u64 {
            return Err(EmitError::at(
                id,
                "`qr` requires a nonempty matrix with rows >= columns (spec §07)",
            ));
        }
        let (m, n) = (*m, *n);
        if input.elem == ElemKind::Complex {
            if shape(&input.ty)[..self.batch_rank(input)]
                .iter()
                .any(Option::is_none)
            {
                return Err(EmitError::at(id, "`qr` requires static batch dimensions"));
            }
            return Ok(self.matrix_complex_qr(input, m, n));
        }
        // Keep tall designs in rectangular workspace, including rolled GPU QR.
        let compact = m >= 8 * n;
        let unroll_limit = match self.target {
            // Unrolling both QR passes pays off only for tall inputs.
            crate::Target::Cpu if m < 256 || n <= 4 => CPU_MATRIX_UNROLL_LIMIT,
            _ => MATRIX_UNROLL_LIMIT,
        };
        let input = self.convert(input, ElemKind::Real);
        let batch = self.batch_rank(&input);
        let batch_dims = shape(&input.ty)[..batch]
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| EmitError::at(id, "`qr` requires static batch dimensions"))?;
        let r_axes = self.axes_of(&input);
        let q_axes = Axes {
            batch,
            layers: vec![2],
        };
        let mut q_dims: Vec<Option<u64>> = batch_dims.iter().copied().map(Some).collect();
        q_dims.extend([Some(m), Some(if compact { n } else { m })]);
        let zero_q = self.constant(0.0, tensor(q_dims));
        let zero_q = self.axes_view(&zero_q, q_axes.clone());
        let rows_q = self.axis_indices(&zero_q, batch);
        let cols_q = self.axis_indices(&zero_q, batch + 1);
        let identity = self.compare("EQ", &rows_q, &cols_q);
        let q = self.convert(&identity, ElemKind::Real);
        let cols_r = self.axis_indices(&input, batch + 1);
        let mut transpose: Vec<u64> = (0..batch as u64).collect();
        transpose.extend([batch as u64 + 1, batch as u64]);
        let initial = [input, if compact { zero_q } else { q.clone() }];
        let result = self.matrix_loop_with_limit(n, unroll_limit, &initial, |e, index, args| {
            let r = e.axes_view(&args[0], r_axes.clone());
            let reflectors = e.axes_view(&args[1], q_axes.clone());
            let at_col = e.compare("EQ", &cols_r, index);
            let zeros = e.constant_like(0.0, &r);
            let col = e.select(&at_col, &r, &zeros);
            let col = e.reduce_sum_last_axis(&col);
            let indices = e.axis_indices(&col, batch);
            let active = e.compare("GE", &indices, index);
            let zeros = e.constant_like(0.0, &col);
            let col = e.select(&active, &col, &zeros);
            let magnitude = e.abs(&col);
            let scale = e.reduce_max(&magnitude);
            let zero = e.scalar(0.0);
            let nonzero = e.compare("NE", &scale, &zero);
            let one = e.scalar(1.0);
            let safe_scale = e.select(&nonzero, &scale, &one);
            let x = e.div(&col, &safe_scale);
            let square = e.mul(&x, &x);
            let norm2 = e.reduce_sum(&square);
            let norm = e.sqrt(&norm2);
            let at_pivot = e.compare("EQ", &indices, index);
            let pivot = e.select(&at_pivot, &x, &zeros);
            let pivot = e.reduce_sum(&pivot);
            let negative = e.compare("LT", &pivot, &zero);
            let minus_one = e.scalar(-1.0);
            let sign = e.select(&negative, &minus_one, &one);
            let alpha = e.mul(&sign, &norm);
            let correction = e.select(&at_pivot, &alpha, &zero);
            let v = e.add(&x, &correction);
            let v2 = e.mul(&v, &v);
            let v2 = e.reduce_sum(&v2);
            let nonzero_v = e.compare("NE", &v2, &zero);
            let safe_v2 = e.select(&nonzero_v, &v2, &one);
            let two = e.scalar(2.0);
            let beta = e.div(&two, &safe_v2);
            let beta = e.select(&nonzero_v, &beta, &zero);
            let rt = e.transpose(&r, &transpose);
            let rt = e.axes_view(&rt, r_axes.clone());
            let r_projection = e.matvec(&rt, &v);
            let r_projection = e.mul(&beta, &r_projection);
            let vr = e.matrix_expand(&v, &r, batch);
            let pr = e.matrix_expand(&r_projection, &r, batch + 1);
            let change_r = e.mul(&vr, &pr);
            let r = e.sub(&r, &change_r);
            let state = if compact {
                e.select(&at_col, &vr, &reflectors)
            } else {
                let projection = e.matvec(&reflectors, &v);
                let projection = e.mul(&beta, &projection);
                let column = e.matrix_expand(&projection, &reflectors, batch);
                let row = e.matrix_expand(&v, &reflectors, batch + 1);
                let change = e.mul(&column, &row);
                e.sub(&reflectors, &change)
            };
            vec![r, state]
        });
        let r = self.axes_view(&result[0], r_axes);
        let reflectors = self.axes_view(&result[1], q_axes.clone());
        // Q = H0 H1 ... H(n-1) I[:, :n]. Apply saved reflectors from
        // the left in reverse order, without ever constructing an m×m Q.
        let q = if compact {
            let result = self.matrix_loop_with_limit(n, unroll_limit, &[q], |e, index, args| {
                let last = e.int_value_const(n as i64 - 1);
                let k = e.sub(&last, index);
                let at_col = e.compare("EQ", &cols_r, &k);
                let zero = e.constant_like(0.0, &reflectors);
                let v = e.select(&at_col, &reflectors, &zero);
                let v = e.reduce_sum_last_axis(&v);
                let v2 = e.mul(&v, &v);
                let v2 = e.reduce_sum(&v2);
                let zero = e.scalar(0.0);
                let nonzero = e.compare("NE", &v2, &zero);
                let one = e.scalar(1.0);
                let safe_v2 = e.select(&nonzero, &v2, &one);
                let two = e.scalar(2.0);
                let beta = e.div(&two, &safe_v2);
                let beta = e.select(&nonzero, &beta, &zero);
                let q = e.axes_view(&args[0], q_axes.clone());
                let qt = e.transpose(&q, &transpose);
                let qt = e.axes_view(&qt, q_axes.clone());
                let projection = e.matvec(&qt, &v);
                let projection = e.mul(&beta, &projection);
                let column = e.matrix_expand(&v, &q, batch);
                let row = e.matrix_expand(&projection, &q, batch + 1);
                let change = e.mul(&column, &row);
                vec![e.sub(&q, &change)]
            });
            result[0].clone()
        } else {
            reflectors
        };
        let q = self.axes_view(&q, q_axes);
        let mut starts = vec![0; batch];
        starts.extend([0, 0]);
        let mut q_limits = batch_dims.clone();
        q_limits.extend([m, n]);
        let mut r_limits = batch_dims;
        r_limits.extend([n, n]);
        let strides = vec![1; batch + 2];
        let q = self.slice(&q, &starts, &q_limits, &strides);
        let r = self.slice(&r, &starts, &r_limits, &strides);
        let rows = self.axis_indices(&r, batch);
        let cols = self.axis_indices(&r, batch + 1);
        let upper = self.compare("LE", &rows, &cols);
        let zero = self.constant_like(0.0, &r);
        let r = self.select(&upper, &r, &zero);
        Ok((q, r))
    }
    /// Enzyme's reverse-loop tape uses i64 slice offsets. Keep its induction
    /// variable i64 too; convert only the index consumed by tensor arithmetic.
    pub(crate) fn matrix_loop(
        &mut self,
        n: u64,
        unroll_limit: u64,
        inits: &[Value],
        body: impl FnMut(&mut Self, &Value, &[Value]) -> Vec<Value>,
    ) -> Vec<Value> {
        // Pivoted elimination needs a tighter limit than rank-one updates:
        // larger bodies increase compilation cost and can slow GPU gradients.
        let limit = match self.target {
            crate::Target::Cpu => unroll_limit.min(CPU_MATRIX_UNROLL_LIMIT),
            crate::Target::Gpu => unroll_limit,
        };
        self.matrix_loop_with_limit(n, limit, inits, body)
    }

    /// Fixed matrix loop with an operation-specific unrolling threshold.
    fn matrix_loop_with_limit(
        &mut self,
        n: u64,
        limit: u64,
        inits: &[Value],
        mut body: impl FnMut(&mut Self, &Value, &[Value]) -> Vec<Value>,
    ) -> Vec<Value> {
        if n <= limit {
            let mut state = inits.to_vec();
            for i in 0..n {
                let index = self.int_value_const(i as i64);
                state = body(self, &index, &state);
            }
            return state;
        }
        let counter = Value {
            ssa: self.pure("stablehlo.constant dense<0> : tensor<i64>".into()),
            ty: MlirTy::Scalar,
            elem: ElemKind::Int,
        };
        let mut states = vec![counter];
        states.extend_from_slice(inits);
        // The control value uses the explicit carried type, not the ABI's Int
        // width. It never escapes this helper or enters the typed arithmetic.
        let mut types = vec!["tensor<i64>".to_owned()];
        types.extend(inits.iter().map(|v| v.ty.render(self.dtype, v.elem)));
        let result = self.while_loop(
            &states,
            &types,
            |e, args| {
                let limit = e.pure(format!("stablehlo.constant dense<{n}> : tensor<i64>"));
                let ssa = e.pure(format!(
                    "stablehlo.compare LT, {}, {limit}, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>",
                    args[0].ssa,
                ));
                Value { ssa, ty: MlirTy::Scalar, elem: ElemKind::Bool }
            },
            |e, args| {
                let ty = MlirTy::Scalar.render(e.dtype, ElemKind::Int);
                let ssa = e.pure(format!("stablehlo.convert {} : (tensor<i64>) -> {ty}", args[0].ssa));
                let index = Value { ssa, ty: MlirTy::Scalar, elem: ElemKind::Int };
                let one = e.pure("stablehlo.constant dense<1> : tensor<i64>".into());
                let ssa = e.pure(format!("stablehlo.add {}, {one} : tensor<i64>", args[0].ssa));
                let mut next = vec![Value { ssa, ..args[0].clone() }];
                next.extend(body(e, &index, &args[1..]));
                next
            },
        );
        result.into_iter().skip(1).collect()
    }

    pub(super) fn decompose_small_matrix(&self, input: &Value) -> bool {
        let limit = match self.target {
            crate::Target::Gpu => MATRIX_UNROLL_LIMIT,
            crate::Target::Cpu if self.restrict_enzyme_compatible => CPU_MATRIX_UNROLL_LIMIT,
            crate::Target::Cpu => return false,
        };
        shape(&input.ty)[self.batch_rank(input)].is_some_and(|n| n <= limit)
    }

    /// Right-looking Cholesky through rank-one Schur updates.
    pub(super) fn cholesky_decomposed(&mut self, input: &Value) -> Value {
        let batch = self.batch_rank(input);
        let axes = self.axes_of(input);
        let n = shape(&input.ty)[batch].expect("static Cholesky dimension");
        let zero = self.constant_like(0.0, input);
        let cols = self.axis_indices(input, batch + 1);
        let initial = [input.clone(), zero.clone()];
        let result = self.matrix_loop(n, MATRIX_UNROLL_LIMIT, &initial, |e, index, args| {
            let schur = e.axes_view(&args[0], axes.clone());
            let factor = e.axes_view(&args[1], axes.clone());
            let at_col = e.compare("EQ", &cols, index);
            let column = e.select(&at_col, &schur, &zero);
            let column = e.reduce_sum_last_axis(&column);
            let indices = e.axis_indices(&column, batch);
            let at_pivot = e.compare("EQ", &indices, index);
            let column_zero = e.constant_like(0.0, &column);
            let pivot = e.select(&at_pivot, &column, &column_zero);
            let pivot = e.reduce_sum_last_axis(&pivot);
            let diagonal = e.sqrt(&pivot);
            let active = e.compare("GT", &indices, index);
            let column = e.select(&active, &column, &column_zero);
            let column = e.div(&column, &diagonal);
            let column = e.select(&at_pivot, &diagonal, &column);
            let col = e.matrix_expand(&column, &schur, batch);
            let row = e.matrix_expand(&column, &schur, batch + 1);
            let product = e.mul(&col, &row);
            vec![e.sub(&schur, &product), e.select(&at_col, &col, &factor)]
        });
        self.axes_view(&result[1], axes)
    }

    /// Hermitian Cholesky through rank-one updates of the real and imaginary parts.
    pub(crate) fn complex_cholesky(&mut self, input: &Value) -> Value {
        let (real, imag) = crate::complex::split(self, input);
        let batch = self.batch_rank(&real);
        let axes = self.axes_of(&real);
        let n = shape(&real.ty)[batch].expect("static Cholesky dimension");
        let zero = self.constant_like(0.0, &real);
        let cols = self.axis_indices(&real, batch + 1);
        let result = self.matrix_loop(
            n,
            MATRIX_UNROLL_LIMIT,
            &[real, imag, zero.clone(), zero],
            |e, index, state| {
                let [rr, ri, lr, li] =
                    std::array::from_fn(|i| e.axes_view(&state[i], axes.clone()));
                let re = e.indexed_matrix_axis(&rr, index, 1);
                let im = e.indexed_matrix_axis(&ri, index, 1);
                let indices = e.axis_indices(&re, batch);
                let diagonal = e.compare("EQ", &indices, index);
                let below = e.compare("GT", &indices, index);
                let zero = e.constant_like(0.0, &re);
                let pivot = e.select(&diagonal, &re, &zero);
                let pivot = e.reduce_sum(&pivot);
                let d = e.sqrt(&pivot);
                let re = e.select(&below, &re, &zero);
                let im = e.select(&below, &im, &zero);
                let re = e.div(&re, &d);
                let im = e.div(&im, &d);
                let re = e.select(&diagonal, &d, &re);
                let cr = e.matrix_expand(&re, &rr, batch);
                let ci = e.matrix_expand(&im, &ri, batch);
                let ar = e.matrix_expand(&re, &rr, batch + 1);
                let ai = e.matrix_expand(&im, &ri, batch + 1);
                let ai = e.neg(&ai);
                let (dr, di) = crate::complex::multiply_parts(
                    e,
                    (cr.clone(), ci.clone()),
                    (ar, ai),
                    Emitter::mul,
                );
                let at_col = e.compare("EQ", &cols, index);
                vec![
                    e.sub(&rr, &dr),
                    e.sub(&ri, &di),
                    e.select(&at_col, &cr, &lr),
                    e.select(&at_col, &ci, &li),
                ]
            },
        );
        let re = self.axes_view(&result[2], axes.clone());
        let im = self.axes_view(&result[3], axes);
        self.join_complex(&re, &im)
    }

    /// Forward or backward substitution for triangular matrix cells and matrix RHSs.
    /// Unrolling avoids native kernel-launch overhead for small GPU matrices.
    pub(super) fn tri_solve_decomposed(&mut self, l: &Value, b: &Value, lower: bool) -> Value {
        let batch = self.batch_rank(l);
        let n = shape(&l.ty)[batch].expect("static triangular solve dimension");
        let axes = self.axes_of(b);
        let rhs_rows = self.axis_indices(b, batch);
        let zero = self.constant_like(0.0, b);
        let result = self.matrix_loop(n, MATRIX_UNROLL_LIMIT, &[zero], |e, step, args| {
            let index = if lower {
                step.clone()
            } else {
                let last = e.int_value_const(n as i64 - 1);
                e.sub(&last, step)
            };
            let x = e.axes_view(&args[0], axes.clone());
            let rhs_at_row = e.compare("EQ", &rhs_rows, &index);
            let row = e.indexed_matrix_axis(l, &index, 0);
            let rhs = e.indexed_matrix_axis(b, &index, 0);
            let indices = e.axis_indices(&row, batch);
            let at_pivot = e.compare("EQ", &indices, &index);
            let row_zero = e.constant_like(0.0, &row);
            let pivot = e.select(&at_pivot, &row, &row_zero);
            let pivot = e.reduce_sum_last_axis(&pivot);
            let before = e.compare(if lower { "LT" } else { "GT" }, &indices, &index);
            let coefficients = e.select(&before, &row, &row_zero);
            let coefficients = e.matrix_expand(&coefficients, &x, batch);
            let products = e.mul(&coefficients, &x);
            let sum = e.reduce_axis("stablehlo.add", "0.000000e+00", &products, batch);
            let residual = e.sub(&rhs, &sum);
            let solution = e.div(&residual, &pivot);
            let solution = e.matrix_expand(&solution, &x, batch + 1);
            vec![e.select(&rhs_at_row, &solution, &x)]
        });
        self.axes_view(&result[0], axes)
    }

    pub(crate) fn diagonal_axes(&mut self, value: &Value, first: usize, second: usize) -> Value {
        let first = self.axis_indices(value, first);
        let second_indices = self.axis_indices(value, second);
        let mask = self.compare("EQ", &first, &second_indices);
        let zero = self.int_value_const(0);
        let zero = self.convert(&zero, value.elem);
        let selected = self.select(&mask, value, &zero);
        self.reduce_axis("stablehlo.add", "0.000000e+00", &selected, second)
    }

    pub(crate) fn axis_indices(&mut self, value: &Value, axis: usize) -> Value {
        let ty = value.ty.render(self.dtype, ElemKind::Int);
        let ssa = self.pure_like(format!("stablehlo.iota dim = {axis} : {ty}"), value);
        Value {
            ssa,
            ty: value.ty.clone(),
            elem: ElemKind::Int,
        }
    }

    /// Apply a matrix to one tensor cell axis, preserving its original position.
    pub(crate) fn transform_axis(&mut self, value: &Value, matrix: &Value, axis: usize) -> Value {
        match (
            value.elem == ElemKind::Complex,
            matrix.elem == ElemKind::Complex,
        ) {
            (true, true) => {
                let a = crate::complex::split(self, value);
                let b = crate::complex::split(self, matrix);
                let (re, im) = crate::complex::multiply_parts(self, a, b, |e, a, b| {
                    e.transform_axis(a, b, axis)
                });
                return self.join_complex(&re, &im);
            }
            (true, false) => {
                let (re, im) = crate::complex::split(self, value);
                let re = self.transform_axis(&re, matrix, axis);
                let im = self.transform_axis(&im, matrix, axis);
                return self.join_complex(&re, &im);
            }
            (false, true) => {
                let (re, im) = crate::complex::split(self, matrix);
                let re = self.transform_axis(value, &re, axis);
                let im = self.transform_axis(value, &im, axis);
                return self.join_complex(&re, &im);
            }
            _ => {}
        }
        let value = self.convert(value, ElemKind::Real);
        let matrix = self.convert(matrix, ElemKind::Real);
        let (value, matrix) = self.broadcast_batches(&value, &matrix);
        let batch = self.batch_rank(&value);
        let physical = batch + axis;
        let mut dims = shape(&value.ty).to_vec();
        dims.remove(physical);
        dims.push(shape(&matrix.ty)[batch]);
        let ty = tensor(dims);
        let batches = (0..batch)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let batching = if batch == 0 {
            String::new()
        } else {
            format!("batching_dims = [{batches}] x [{batches}], ")
        };
        let ssa = self.pure_like(format!(
            "stablehlo.dot_general {}, {}, {batching}contracting_dims = [{physical}] x [{}], precision = [HIGHEST, HIGHEST] : ({}, {}) -> {}",
            value.ssa, matrix.ssa, batch + 1, value.ty.render(self.dtype, value.elem),
            matrix.ty.render(self.dtype, matrix.elem), ty.render(self.dtype, ElemKind::Real),
        ), &value);
        let product = Value {
            ssa,
            ty,
            elem: ElemKind::Real,
        };
        self.remember_pointwise(
            &product.ssa,
            &product,
            Pointwise::Dot(value.clone(), matrix, physical, batch + 1, batch),
        );
        let rank = shape(&product.ty).len();
        let mut permutation = (0..rank - 1).map(|i| i as u64).collect::<Vec<_>>();
        permutation.insert(physical, (rank - 1) as u64);
        let result = self.transpose(&product, &permutation);
        self.axes_view(&result, self.axes_of(&value))
    }

    pub(super) fn matrix_expand(&mut self, vector: &Value, matrix: &Value, axis: usize) -> Value {
        let batch = self.batch_rank(matrix);
        let map = (0..batch as u64).chain([axis as u64]).collect::<Vec<_>>();
        self.expand_axes(vector, &map, matrix.ty.clone(), self.axes_of(matrix))
    }

    fn selected_row(&mut self, matrix: &Value, mask: &Value) -> Value {
        let zero = self.constant_like(0.0, matrix);
        let selected = self.select(mask, matrix, &zero);
        self.reduce_axis(
            "stablehlo.add",
            "0.000000e+00",
            &selected,
            self.batch_rank(matrix),
        )
    }

    /// Read an in-bounds row or column shared by all batch cells.
    pub(super) fn indexed_matrix_axis(
        &mut self,
        matrix: &Value,
        index: &Value,
        axis: usize,
    ) -> Value {
        // Gather adjoints win on CPU, but cost more than masked reductions on GPU.
        if self.target == crate::Target::Gpu {
            let axis = self.batch_rank(matrix) + axis;
            let indices = self.axis_indices(matrix, axis);
            let selected = self.compare("EQ", &indices, index);
            let zero = self.constant_like(0.0, matrix);
            let selected = self.select(&selected, matrix, &zero);
            return self.reduce_axis("stablehlo.add", "0.000000e+00", &selected, axis);
        }
        let MlirTy::Ranked(mut dims) = self.cell_ty(matrix) else {
            unreachable!("matrix access requires ranked cells");
        };
        dims.remove(axis);
        let index = self.reshape_cell(index, tensor(vec![Some(1)]));
        let selected = self.gather_axis(matrix, &index, 0, axis);
        self.reshape_cell(&selected, tensor(dims))
    }

    pub(super) fn swap_rows(&mut self, matrix: &Value, current: &Value, pivot: &Value) -> Value {
        let batch = self.batch_rank(matrix);
        let current_row = self.selected_row(matrix, current);
        let pivot_row = self.selected_row(matrix, pivot);
        let current_row = self.matrix_expand(&current_row, matrix, batch + 1);
        let pivot_row = self.matrix_expand(&pivot_row, matrix, batch + 1);
        let swapped = self.select(pivot, &current_row, matrix);
        self.select(current, &pivot_row, &swapped)
    }

    fn swap_indexed_rows(&mut self, matrix: &Value, current: &Value, pivot: &Value) -> Value {
        let dims = shape(&matrix.ty);
        let n = dims[0].expect("static rows");
        let width = dims[1].expect("static columns");
        let index_zero = self.int_value_const(0);
        let ty = matrix.ty.render(self.dtype, matrix.elem);
        let row_ty = tensor(vec![Some(1), Some(width)]);
        let row_type = row_ty.render(self.dtype, matrix.elem);
        let index_ty = current.ty.render(self.dtype, current.elem);
        let read_row = |e: &mut Self, index: &Value| {
            let ssa = e.pure(format!(
                "stablehlo.dynamic_slice {}, {}, {}, sizes = [1, {width}] : ({ty}, {index_ty}, {index_ty}) -> {row_type}",
                matrix.ssa, index.ssa, index_zero.ssa,
            ));
            let row = Value {
                ssa,
                ty: row_ty.clone(),
                elem: matrix.elem,
            };
            e.reshape_cell(&row, tensor(vec![Some(width)]))
        };
        let current_row = read_row(self, current);
        let pivot_row = read_row(self, pivot);
        let limit = self.int_value_const(n as i64);
        let in_range = self.compare("LT", pivot, &limit);
        // The pivot search uses n for a missing candidate. Match its empty mask
        // rather than allowing dynamic_slice's clamp to choose the last row.
        let zero = self.constant_like(0.0, &pivot_row);
        let pivot_row = self.select(&in_range, &pivot_row, &zero);
        let current_row = self.reshape_cell(&current_row, tensor(vec![Some(1), Some(width)]));
        let pivot_row = self.reshape_cell(&pivot_row, tensor(vec![Some(1), Some(width)]));
        let row_ty = current_row.ty.render(self.dtype, current_row.elem);
        let ssa = self.pure(format!(
            "stablehlo.dynamic_update_slice {}, {}, {}, {} : ({ty}, {row_ty}, {index_ty}, {index_ty}) -> {ty}",
            matrix.ssa, current_row.ssa, pivot.ssa, index_zero.ssa,
        ));
        let swapped = Value {
            ssa,
            ..matrix.clone()
        };
        let swapped = self.select(&in_range, &swapped, matrix);
        let ssa = self.pure(format!(
            "stablehlo.dynamic_update_slice {}, {}, {}, {} : ({ty}, {row_ty}, {index_ty}, {index_ty}) -> {ty}",
            swapped.ssa, pivot_row.ssa, current.ssa, index_zero.ssa,
        ));
        let result = Value {
            ssa,
            ..matrix.clone()
        };
        self.axes_view(&result, self.axes_of(matrix))
    }

    /// Complete pivoting moves rank deficiency to the final diagonal entries.
    /// This retains the determinant's cofactor derivative at a zero column.
    pub(crate) fn matrix_determinant(&mut self, input: &Value, n: u64, logarithm: bool) -> Value {
        if n >= 8 && self.batch_rank(input) == 0 && !self.host_batch {
            let (value, valid) = self.matrix_determinant_helper(input, n, logarithm);
            if logarithm {
                return value;
            }
            // The inverse formula cannot supply singular cofactors, or recover
            // finite derivatives after determinant underflow/overflow.
            let fallback = self.not(&valid);
            return self.matrix_if_for_reverse(&fallback, &value, |e| {
                e.matrix_determinant_body(input, n, false)
            });
        }
        self.matrix_determinant_body(input, n, logarithm)
    }

    /// Expose the inverse for implicit AD, retaining a portable decomposition.
    fn matrix_determinant_helper(
        &mut self,
        input: &Value,
        n: u64,
        logarithm: bool,
    ) -> (Value, Value) {
        let dtype = match self.dtype {
            Dtype::F32 => "f32",
            Dtype::F64 => "f64",
        };
        let target = match self.target {
            crate::Target::Cpu => "cpu",
            crate::Target::Gpu => "gpu",
        };
        let operation = if logarithm { "logabsdet" } else { "det" };
        let name = format!("__enzyme_linalg_{operation}_v1_{dtype}_{target}_n{n}");
        if !self.solve_helpers.contains_key(&name) {
            let mut helper = self.scratch_emitter();
            let args = [("%a".to_owned(), input.ty.clone(), ElemKind::Real)];
            let a = Value {
                ssa: "%a".into(),
                ..input.clone()
            };
            let value = helper.matrix_determinant_body(&a, n, logarithm);
            let rows = helper.axis_indices(&a, 0);
            let cols = helper.axis_indices(&a, 1);
            let diagonal = helper.compare("EQ", &rows, &cols);
            let identity = helper.convert(&diagonal, ElemKind::Real);
            let (inverse, mut valid) = helper.matrix_solve_body(a, identity, n);
            let invalid_inverse = if logarithm {
                helper.constant_like(f64::NAN, &inverse)
            } else {
                let zero = helper.scalar(0.0);
                let nonzero = helper.compare("NE", &value, &zero);
                let magnitude = helper.abs(&value);
                let infinity = helper.inf_like(&value);
                let finite = helper.compare("LT", &magnitude, &infinity);
                let representable = helper.and(&finite, &nonzero);
                valid = helper.and(&valid, &representable);
                helper.constant_like(0.0, &inverse)
            };
            let inverse = helper.select(&valid, &inverse, &invalid_inverse);
            let definition =
                helper.finish_function(&name, &args, &[&value, &inverse, &valid], true);
            self.solve_helpers.insert(name.clone(), definition);
        }
        let matrix = input.ty.render(self.dtype, ElemKind::Real);
        let scalar = MlirTy::Scalar.render(self.dtype, ElemKind::Real);
        let result = self.fresh();
        self.push(&format!(
            "{result}:3 = func.call @{name}({}) : ({matrix}) -> ({scalar}, {matrix}, tensor<i1>)",
            input.ssa,
        ));
        (
            Value {
                ssa: format!("{result}#0"),
                ty: MlirTy::Scalar,
                elem: ElemKind::Real,
            },
            Value {
                ssa: format!("{result}#2"),
                ty: MlirTy::Scalar,
                elem: ElemKind::Bool,
            },
        )
    }

    fn matrix_determinant_body(&mut self, input: &Value, n: u64, logarithm: bool) -> Value {
        if !logarithm || self.target != crate::Target::Cpu || n < 32 {
            return self.matrix_determinant_impl(input, n, logarithm, false);
        }
        let magnitude = self.abs(input);
        let infinity = self.inf_like(input);
        let finite = self.compare("LT", &magnitude, &infinity);
        let finite = self.reduce_all(&finite);
        let nonfinite = self.not(&finite);
        let fast = self.matrix_determinant_impl(input, n, true, true);
        self.matrix_if(&nonfinite, &fast, |e| {
            let fallback = e.matrix_determinant_impl(input, n, true, false);
            e.select(&nonfinite, &fallback, &fast)
        })
    }

    fn matrix_determinant_impl(
        &mut self,
        input: &Value,
        n: u64,
        logarithm: bool,
        partial: bool,
    ) -> Value {
        if n == 1 {
            let value = self.reduce_sum(input);
            return if logarithm {
                let magnitude = self.abs(&value);
                self.log(&magnitude)
            } else {
                value
            };
        }
        let batch = self.batch_rank(input);
        let axes = self.axes_of(input);
        let scalar_axes = Axes {
            batch,
            layers: vec![],
        };
        let parity = self.constant(1.0, tensor(shape(&input.ty)[..batch].to_vec()));
        let parity = self.axes_view(&parity, scalar_axes.clone());
        let rows = self.axis_indices(input, batch);
        let cols = self.axis_indices(input, batch + 1);
        let mut permutation = (0..batch as u64).collect::<Vec<_>>();
        permutation.extend([batch as u64 + 1, batch as u64]);
        let result = self.matrix_loop(n - 1, 4, &[input.clone(), parity], |e, index, args| {
            let a = e.axes_view(&args[0], axes.clone());
            let parity = e.axes_view(&args[1], scalar_axes.clone());
            let row_active = e.compare("GE", &rows, index);
            // The determinant needs complete pivoting for its cofactor derivative;
            // logabsdet only needs a nonzero pivot from the current column.
            let col_active = e.compare(if partial { "EQ" } else { "GE" }, &cols, index);
            let active = e.and(&row_active, &col_active);
            let magnitude = e.abs(&a);
            let infinity = e.inf_like(&a);
            let minus_inf = e.neg(&infinity);
            let magnitude = e.select(&active, &magnitude, &minus_inf);
            let largest = e.reduce_max(&magnitude);
            let candidates = e.compare("EQ", &magnitude, &largest);
            let limit = e.int_value_const(n as i64);
            let candidate_rows = e.select(&candidates, &rows, &limit);
            let pivot_row = e.reduce_axis_lit(
                "stablehlo.minimum",
                &n.to_string(),
                &candidate_rows,
                batch + 1,
            );
            let pivot_row =
                e.reduce_axis_lit("stablehlo.minimum", &n.to_string(), &pivot_row, batch);
            let pivot_rows = e.compare("EQ", &rows, &pivot_row);
            let (a, parity, at_row) = if partial {
                let at_row = e.compare("EQ", &rows, index);
                (e.swap_rows(&a, &at_row, &pivot_rows), parity, at_row)
            } else {
                let candidates = e.and(&candidates, &pivot_rows);
                let candidate_cols = e.select(&candidates, &cols, &limit);
                let pivot_col = e.reduce_axis_lit(
                    "stablehlo.minimum",
                    &n.to_string(),
                    &candidate_cols,
                    batch + 1,
                );
                let pivot_col =
                    e.reduce_axis_lit("stablehlo.minimum", &n.to_string(), &pivot_col, batch);
                let row_changed = e.compare("NE", &pivot_row, index);
                let col_changed = e.compare("NE", &pivot_col, index);
                let negative = e.neg(&parity);
                let parity = e.select(&row_changed, &negative, &parity);
                let negative = e.neg(&parity);
                let parity = e.select(&col_changed, &negative, &parity);
                let at_row = e.compare("EQ", &rows, index);
                let a = e.swap_rows(&a, &at_row, &pivot_rows);
                let a = e.transpose(&a, &permutation);
                let a = e.axes_view(&a, axes.clone());
                let pivot_rows = e.compare("EQ", &rows, &pivot_col);
                let a = e.swap_rows(&a, &at_row, &pivot_rows);
                let a = e.transpose(&a, &permutation);
                (e.axes_view(&a, axes.clone()), parity, at_row)
            };
            let zero = e.constant_like(0.0, &a);
            let at_col = e.compare("EQ", &cols, index);
            let column = e.select(&at_col, &a, &zero);
            let column = e.reduce_sum_last_axis(&column);
            let row = e.selected_row(&a, &at_row);
            let indices = e.axis_indices(&row, batch);
            let at_pivot = e.compare("EQ", &indices, index);
            let zero = e.constant_like(0.0, &row);
            let pivot = e.select(&at_pivot, &row, &zero);
            let pivot = e.reduce_sum_last_axis(&pivot);
            let pivot_zero = e.scalar(0.0);
            let is_zero = e.compare("EQ", &pivot, &pivot_zero);
            let one = e.scalar(1.0);
            let safe_pivot = e.select(&is_zero, &one, &pivot);
            let below = e.compare("GT", &indices, index);
            let column = e.select(&below, &column, &zero);
            let factors = e.div(&column, &safe_pivot);
            let factors = e.matrix_expand(&factors, &a, batch);
            let row = e.matrix_expand(&row, &a, batch + 1);
            let change = e.mul(&factors, &row);
            vec![e.sub(&a, &change), parity]
        });
        let upper = self.axes_view(&result[0], axes);
        let parity = self.axes_view(&result[1], scalar_axes.clone());
        let diagonal = self.diag(&upper);
        let magnitude = self.abs(&diagonal);
        if logarithm {
            let logs = self.log(&magnitude);
            return self.reduce_sum(&logs);
        }
        let indices = self.axis_indices(&diagonal, batch);
        let last = self.int_value_const(n as i64 - 1);
        let at_last = self.compare("EQ", &indices, &last);
        let one = self.scalar(1.0);
        let zero = self.scalar(0.0);
        let prefix = self.select(&at_last, &one, &diagonal);
        let nonzero = self.compare("NE", &prefix, &zero);
        let regular_prefix = self.reduce_boolean("stablehlo.and", "true", &nonzero);
        let last_value = self.select(&at_last, &diagonal, &zero);
        let last_value = self.reduce_sum(&last_value);
        let nonzero_last = self.compare("NE", &last_value, &zero);
        let nonsingular = self.and(&regular_prefix, &nonzero_last);
        let negative = self.scalar(-1.0);
        let is_negative = self.compare("LT", &prefix, &zero);
        let signs = self.select(&is_negative, &negative, &one);
        let prefix_sign = self.reduce_full("stablehlo.multiply", "1.000000e+00", &signs);
        let prefix_sign = self.mul(&parity, &prefix_sign);
        let prefix = self.abs(&prefix);
        let prefix = self.select(&regular_prefix, &prefix, &one);
        let logs = self.log(&prefix);
        let prefix_log = self.reduce_sum(&logs);
        let last_magnitude = self.abs(&last_value);
        let last_magnitude = self.select(&nonsingular, &last_magnitude, &one);
        let last_log = self.log(&last_magnitude);
        let log_magnitude = self.add(&prefix_log, &last_log);
        let log_magnitude = self.select(&nonsingular, &log_magnitude, &zero);
        let magnitude = self.exp(&log_magnitude);
        let negative_last = self.compare("LT", &last_value, &zero);
        let last_sign = self.select(&negative_last, &negative, &one);
        let sign = self.mul(&prefix_sign, &last_sign);
        let determinant = self.mul(&sign, &magnitude);

        // At corank one, retain the final pivot's derivative. Equal bounded
        // factors avoid overflowing a prefix product with finite cofactors.
        let zero_last = self.compare("EQ", &last_value, &zero);
        let corank_one = self.and(&regular_prefix, &zero_last);
        let prefix_log = self.select(&corank_one, &prefix_log, &zero);
        let steps = 2 * (n - 1);
        let divisor = self.scalar(steps as f64);
        let mean_log = self.div(&prefix_log, &divisor);
        let factor = self.exp(&mean_log);
        let initial = self.select(&corank_one, &last_value, &zero);
        let singular = self.matrix_loop(steps, 4, &[initial], |e, _, args| {
            let value = e.axes_view(&args[0], scalar_axes.clone());
            vec![e.mul(&value, &factor)]
        });
        let singular = self.axes_view(&singular[0], scalar_axes);
        let singular = self.mul(&prefix_sign, &singular);
        self.select(&nonsingular, &determinant, &singular)
    }

    /// Scalar-cell GEPP: packed L/U and `permutation` satisfy P A = L U.
    /// Each panel searches all remaining rows; its permutation also reorders
    /// earlier L columns before the trailing TRSM and Schur update.
    fn matrix_lu_blocked(&mut self, input: &Value, n: u64) -> (Value, Value, Value) {
        let mut a = input.clone();
        let mut permutation = self.index_vector(n, true);
        let mut valid = self.bool_value_const(true);
        let panel_width = match self.target {
            crate::Target::Cpu if n < 128 => 8,
            crate::Target::Gpu if n < 64 => 8,
            _ => 16,
        };
        for start in (0..n).step_by(panel_width as usize) {
            let width = panel_width.min(n - start);
            let height = n - start;
            let end = start + width;
            let panel = self.slice(&a, &[start, start], &[n, end], &[1, 1]);
            let panel_axes = self.axes_of(&panel);
            let rows = self.axis_indices(&panel, 0);
            let cols = self.axis_indices(&panel, 1);
            let local_permutation = self.index_vector(height, true);
            let indices = local_permutation.clone();
            // Keep the fallback graph compact in compatibility mode.
            let result = self.matrix_loop_with_limit(
                width,
                if self.target == crate::Target::Gpu
                    && (!self.restrict_enzyme_compatible || self.host_batch)
                {
                    16
                } else {
                    0
                },
                &[panel, local_permutation, valid],
                |e, index, args| {
                    let panel = e.axes_view(&args[0], panel_axes.clone());
                    let permutation = &args[1];
                    let column = e.indexed_matrix_axis(&panel, index, 1);
                    let eligible = e.compare("GE", &indices, index);
                    let magnitude = e.abs(&column);
                    let infinity = e.inf_like(&column);
                    let minus_inf = e.neg(&infinity);
                    let magnitude = e.select(&eligible, &magnitude, &minus_inf);
                    let largest = e.reduce_max(&magnitude);
                    let candidates = e.compare("EQ", &magnitude, &largest);
                    let limit = e.int_value_const(height as i64);
                    let candidates = e.select(&candidates, &indices, &limit);
                    let pivot_row =
                        e.reduce_axis_lit("stablehlo.minimum", &height.to_string(), &candidates, 0);
                    let current = e.compare("EQ", &rows, index);
                    let pivot = e.compare("EQ", &rows, &pivot_row);
                    let panel = if e.target == crate::Target::Cpu && height >= 32 {
                        e.swap_indexed_rows(&panel, index, &pivot_row)
                    } else {
                        e.swap_rows(&panel, &current, &pivot)
                    };
                    let current_index = e.reshape_cell(index, tensor(vec![Some(1)]));
                    let pivot_index = e.reshape_cell(&pivot_row, tensor(vec![Some(1)]));
                    let current_value = e.gather_axis(permutation, &current_index, 0, 0);
                    let current_value = e.reshape_cell(&current_value, MlirTy::Scalar);
                    let pivot_value = e.gather_axis(permutation, &pivot_index, 0, 0);
                    let pivot_value = e.reshape_cell(&pivot_value, MlirTy::Scalar);
                    let current = e.compare("EQ", &indices, index);
                    let pivot = e.compare("EQ", &indices, &pivot_row);
                    let permutation = e.select(&pivot, &current_value, permutation);
                    let permutation = e.select(&current, &pivot_value, &permutation);

                    let column = e.indexed_matrix_axis(&panel, index, 1);
                    let row = e.indexed_matrix_axis(&panel, index, 0);
                    let pivot = e.gather_axis(&row, &current_index, 0, 0);
                    let pivot = e.reshape_cell(&pivot, MlirTy::Scalar);
                    let zero = e.scalar(0.0);
                    let nonzero = e.compare("NE", &pivot, &zero);
                    let magnitude = e.abs(&pivot);
                    let infinity = e.inf_like(&pivot);
                    let finite = e.compare("LT", &magnitude, &infinity);
                    let step_valid = e.and(&nonzero, &finite);
                    let valid = e.and(&args[2], &step_valid);
                    let one = e.scalar(1.0);
                    let safe_pivot = e.select(&step_valid, &pivot, &one);
                    let below = e.compare("GT", &indices, index);
                    let zero = e.constant_like(0.0, &column);
                    let column = e.select(&below, &column, &zero);
                    let factors = e.div(&column, &safe_pivot);
                    let factors = e.matrix_expand(&factors, &panel, 0);
                    let row = e.matrix_expand(&row, &panel, 1);
                    let change = e.mul(&factors, &row);
                    let below = e.compare("GT", &rows, index);
                    let after = e.compare("GT", &cols, index);
                    let active = e.and(&below, &after);
                    let zero = e.constant_like(0.0, &panel);
                    let change = e.select(&active, &change, &zero);
                    let panel = e.sub(&panel, &change);
                    let at_col = e.compare("EQ", &cols, index);
                    let store_factor = e.and(&below, &at_col);
                    let panel = e.select(&store_factor, &factors, &panel);
                    vec![panel, permutation, valid]
                },
            );
            let panel = self.axes_view(&result[0], panel_axes);
            let local_permutation = &result[1];
            valid = result[2].clone();
            let tail = self.slice(&permutation, &[start], &[n], &[1]);
            let tail = self.gather_axis(&tail, local_permutation, 0, 0);
            permutation = if start == 0 {
                tail
            } else {
                let prefix = self.slice(&permutation, &[0], &[start], &[1]);
                self.matrix_join(&[prefix, tail], 0)
            };
            let tail = self.slice(&a, &[start, 0], &[n, n], &[1, 1]);
            let tail = self.gather_axis(&tail, local_permutation, 0, 0);
            let mut columns = Vec::new();
            if start > 0 {
                columns.push(self.slice(&tail, &[0, 0], &[height, start], &[1, 1]));
            }
            // No empty blocks: the final panel needs neither TRSM nor GEMM.
            if end < n {
                let l11 = self.slice(&panel, &[0, 0], &[width, width], &[1, 1]);
                let rows = self.axis_indices(&l11, 0);
                let cols = self.axis_indices(&l11, 1);
                let diagonal = self.compare("EQ", &rows, &cols);
                let one = self.scalar(1.0);
                let l11 = self.select(&diagonal, &one, &l11);
                let identity = self.convert(&diagonal, ElemKind::Real);
                let l11 = self.select(&valid, &l11, &identity);
                let a12 = self.slice(&tail, &[0, end], &[width, n], &[1, 1]);
                let zero = self.constant_like(0.0, &a12);
                let a12 = self.select(&valid, &a12, &zero);
                let u12 = self.tri_solve_matrix(&l11, &a12, false, true);
                let l21 = self.slice(&panel, &[width, 0], &[height, width], &[1, 1]);
                let a22 = self.slice(&tail, &[width, end], &[height, n], &[1, 1]);
                let change = self.matmat(&l21, &u12);
                let a22 = self.sub(&a22, &change);
                let right = self.matrix_join(&[u12, a22], 0);
                columns.push(panel);
                columns.push(right);
            } else {
                columns.push(panel);
            }
            let tail = self.matrix_join(&columns, 1);
            a = if start == 0 {
                tail
            } else {
                let prefix = self.slice(&a, &[0, 0], &[start, n], &[1, 1]);
                self.matrix_join(&[prefix, tail], 0)
            };
        }
        (a, permutation, valid)
    }

    /// Join nonempty scalar-cell blocks, retaining host replay metadata.
    fn matrix_join(&mut self, parts: &[Value], axis: usize) -> Value {
        if parts.len() == 1 {
            return parts[0].clone();
        }
        let first = &parts[0];
        let mut dims = shape(&first.ty).to_vec();
        dims[axis] = Some(parts.iter().map(|v| shape(&v.ty)[axis].unwrap()).sum());
        let ty = tensor(dims);
        let operands = parts
            .iter()
            .map(|v| v.ssa.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let types = parts
            .iter()
            .map(|v| v.ty.render(self.dtype, v.elem))
            .collect::<Vec<_>>()
            .join(", ");
        let result = ty.render(self.dtype, first.elem);
        let ssa = self.pure_axes(
            format!("stablehlo.concatenate {operands}, dim = {axis} : ({types}) -> {result}"),
            self.axes_of(first),
        );
        let value = Value {
            ssa,
            ty,
            elem: first.elem,
        };
        self.remember_pointwise(&value.ssa, &value, Pointwise::Concat(parts.to_vec(), axis));
        value
    }

    /// A Cholesky factor and its transpose have a nonzero diagonal. No
    /// further pivot search or singularity test is needed for either.
    fn cholesky_triangle(&self, a: &Value) -> Option<bool> {
        match &self.pointwise.get(&a.ssa)?.op {
            Pointwise::Cholesky(_) => Some(true),
            Pointwise::Transpose(l, perm)
                if perm.ends_with(&[self.batch_rank(l) as u64 + 1, self.batch_rank(l) as u64])
                    && matches!(self.pointwise.get(&l.ssa)?.op, Pointwise::Cholesky(_)) =>
            {
                Some(false)
            }
            _ => None,
        }
    }

    /// Partial-pivot solve for vector or matrix RHS cells, carrying a singularity
    /// predicate through the elimination. Matrix RHSs share one factorization;
    /// the language's `linsolve` caller still requires a vector.
    pub(crate) fn matrix_solve(
        &mut self,
        id: NodeId,
        a: &Value,
        b: &Value,
    ) -> Result<Value, EmitError> {
        if crate::complex::has_complex(a, b) {
            return self.matrix_complex_solve(id, a, b);
        }
        let a = self.convert(a, ElemKind::Real);
        let b = self.convert(b, ElemKind::Real);
        let (a, b) = self.broadcast_batches(&a, &b);
        let batch = self.batch_rank(&a);
        let n = shape(&a.ty)[batch].expect("static square checked by caller");
        let vector_rhs = matches!(self.cell_ty(&b), MlirTy::Ranked(dims) if dims.len() == 1);
        let triangle = self.cholesky_triangle(&a);
        if vector_rhs && triangle == Some(true) {
            return Ok(self.tri_solve_vector(&a, &b, n));
        }
        let b = if vector_rhs {
            self.reshape_cell(&b, tensor(vec![Some(n), Some(1)]))
        } else {
            b
        };
        if let Some(lower) = triangle {
            let x = self.tri_solve_matrix(&a, &b, false, lower);
            return Ok(if vector_rhs {
                self.reshape_cell(&x, tensor(vec![Some(n)]))
            } else {
                x
            });
        }
        // Keep tiny solves available for scalar fusion. Explicit host batches
        // retain primitive replay until helper calls have a batching recipe.
        let (x, valid) = if (n >= 8
            || self.target == crate::Target::Cpu && self.restrict_enzyme_compatible && n >= 3)
            && batch == 0
            && !self.host_batch
        {
            self.matrix_solve_helper(&a, &b, n)
        } else {
            self.matrix_solve_body(a, b, n)
        };
        self.record_runtime_error(&valid, 4);
        Ok(if vector_rhs {
            self.reshape_cell(&x, tensor(vec![Some(n)]))
        } else {
            x
        })
    }

    /// The versioned private boundary is ordinary portable IR. Consumers that
    /// do not recognize its contract can inline and differentiate the body.
    fn matrix_solve_helper(&mut self, a: &Value, b: &Value, n: u64) -> (Value, Value) {
        let k = shape(&b.ty)[1].expect("static matrix RHS checked by caller");
        let dtype = match self.dtype {
            Dtype::F32 => "f32",
            Dtype::F64 => "f64",
        };
        let target = match self.target {
            crate::Target::Cpu => "cpu",
            crate::Target::Gpu => "gpu",
        };
        let name = format!(
            "__enzyme_linalg_solve_v1_{dtype}_{target}_n{n}_k{k}_r{}",
            u8::from(self.restrict_enzyme_compatible),
        );
        if !self.solve_helpers.contains_key(&name) {
            let mut helper = self.scratch_emitter();
            let args = [
                ("%a".to_owned(), a.ty.clone(), ElemKind::Real),
                ("%b".to_owned(), b.ty.clone(), ElemKind::Real),
            ];
            let a = Value {
                ssa: "%a".into(),
                ..a.clone()
            };
            let b = Value {
                ssa: "%b".into(),
                ..b.clone()
            };
            let (x, valid) = helper.matrix_solve_body(a, b, n);
            let definition = helper.finish_function(&name, &args, &[&x, &valid], true);
            self.solve_helpers.insert(name.clone(), definition);
        }
        let a_ty = a.ty.render(self.dtype, ElemKind::Real);
        let b_ty = b.ty.render(self.dtype, ElemKind::Real);
        let result = self.fresh();
        self.push(&format!(
            "{result}:2 = func.call @{name}({}, {}) : ({a_ty}, {b_ty}) -> ({b_ty}, tensor<i1>)",
            a.ssa, b.ssa,
        ));
        (
            Value {
                ssa: format!("{result}#0"),
                ..b.clone()
            },
            Value {
                ssa: format!("{result}#1"),
                ty: MlirTy::Scalar,
                elem: ElemKind::Bool,
            },
        )
    }

    /// Complete portable solve implementation, independent of caller status.
    fn matrix_solve_body(&mut self, a: Value, b: Value, n: u64) -> (Value, Value) {
        let batch = self.batch_rank(&a);
        // CPU indexed elimination remains faster for medium cells. GPU panels
        // amortize kernel launches earlier; unrestricted emission unrolls them.
        let blocked_min = match self.target {
            crate::Target::Cpu => 64,
            crate::Target::Gpu => 32,
        };
        if batch == 0 && n >= blocked_min {
            let (lu, permutation, valid) = self.matrix_lu_blocked(&a, n);
            let rows = self.axis_indices(&lu, 0);
            let cols = self.axis_indices(&lu, 1);
            let diagonal = self.compare("EQ", &rows, &cols);
            let identity = self.convert(&diagonal, ElemKind::Real);
            let upper = self.select(&valid, &lu, &identity);
            let one = self.scalar(1.0);
            let lower = self.select(&diagonal, &one, &upper);
            let b = self.gather_axis(&b, &permutation, 0, 0);
            let zero = self.constant_like(0.0, &b);
            let b = self.select(&valid, &b, &zero);
            let y = self.tri_solve_matrix(&lower, &b, false, true);
            let x = self.tri_solve_matrix(&upper, &y, false, false);
            let x = self.select(&valid, &x, &zero);
            return (x, valid);
        }
        let a_axes = self.axes_of(&a);
        let b_axes = self.axes_of(&b);
        let scalar_axes = Axes {
            batch,
            layers: vec![],
        };
        let zero = self.constant(0.0, tensor(shape(&a.ty)[..batch].to_vec()));
        let zero = self.axes_view(&zero, scalar_axes.clone());
        let valid = self.compare("EQ", &zero, &zero);
        let rows = self.axis_indices(&a, batch);
        let rhs_rows = self.axis_indices(&b, batch);
        let eliminated = self.matrix_loop(n, 4, &[a, b, valid], |e, index, args| {
            let a = e.axes_view(&args[0], a_axes.clone());
            let b = e.axes_view(&args[1], b_axes.clone());
            let valid = e.axes_view(&args[2], scalar_axes.clone());
            let at_row = e.compare("EQ", &rows, index);
            let at_rhs_row = e.compare("EQ", &rhs_rows, index);
            let column = e.indexed_matrix_axis(&a, index, 1);
            let indices = e.axis_indices(&column, batch);
            let eligible = e.compare("GE", &indices, index);
            let magnitude = e.abs(&column);
            let infinity = e.inf_like(&column);
            let minus_inf = e.neg(&infinity);
            let magnitude = e.select(&eligible, &magnitude, &minus_inf);
            let largest = e.reduce_max(&magnitude);
            let candidates = e.compare("EQ", &magnitude, &largest);
            let limit = e.int_value_const(n as i64);
            let candidates = e.select(&candidates, &indices, &limit);
            let pivot_row =
                e.reduce_axis_lit("stablehlo.minimum", &n.to_string(), &candidates, batch);
            let (a, b) = if e.target == crate::Target::Cpu && batch == 0 && n >= 32 {
                (
                    e.swap_indexed_rows(&a, index, &pivot_row),
                    e.swap_indexed_rows(&b, index, &pivot_row),
                )
            } else {
                let pivot_rows = e.compare("EQ", &rows, &pivot_row);
                let pivot_rhs_rows = e.compare("EQ", &rhs_rows, &pivot_row);
                (
                    e.swap_rows(&a, &at_row, &pivot_rows),
                    e.swap_rows(&b, &at_rhs_row, &pivot_rhs_rows),
                )
            };
            let column = e.indexed_matrix_axis(&a, index, 1);
            let row_a = e.indexed_matrix_axis(&a, index, 0);
            let row_b = e.indexed_matrix_axis(&b, index, 0);
            let indices = e.axis_indices(&row_a, batch);
            let at_pivot = e.compare("EQ", &indices, index);
            let row_zero = e.constant_like(0.0, &row_a);
            let pivot = e.select(&at_pivot, &row_a, &row_zero);
            let pivot = e.reduce_sum_last_axis(&pivot);
            let zero = e.scalar(0.0);
            let nonzero = e.compare("NE", &pivot, &zero);
            let magnitude = e.abs(&pivot);
            let infinity = e.inf_like(&pivot);
            let finite = e.compare("LT", &magnitude, &infinity);
            let step_valid = e.and(&nonzero, &finite);
            let valid = e.and(&valid, &step_valid);
            let one = e.scalar(1.0);
            let safe_pivot = e.select(&step_valid, &pivot, &one);
            let below = e.compare("GT", &indices, index);
            let column = e.select(&below, &column, &row_zero);
            let factors = e.div(&column, &safe_pivot);
            let factors_a = e.matrix_expand(&factors, &a, batch);
            let factors_b = e.matrix_expand(&factors, &b, batch);
            let row_a = e.matrix_expand(&row_a, &a, batch + 1);
            let row_b = e.matrix_expand(&row_b, &b, batch + 1);
            let change_a = e.mul(&factors_a, &row_a);
            let change_b = e.mul(&factors_b, &row_b);
            vec![e.sub(&a, &change_a), e.sub(&b, &change_b), valid]
        });
        let a = self.axes_view(&eliminated[0], a_axes);
        let b = self.axes_view(&eliminated[1], b_axes.clone());
        let valid = self.axes_view(&eliminated[2], scalar_axes);
        if self.target == crate::Target::Gpu && n >= 8 {
            // Invalid cells must not enter the native solve: masking its result
            // alone can leave NaNs in the reverse pass.
            let cols = self.axis_indices(&a, batch + 1);
            let diagonal = self.compare("EQ", &rows, &cols);
            let identity = self.convert(&diagonal, ElemKind::Real);
            let safe_a = self.select(&valid, &a, &identity);
            let zero = self.constant_like(0.0, &b);
            let safe_b = self.select(&valid, &b, &zero);
            let x = self.tri_solve_matrix(&safe_a, &safe_b, false, false);
            let x = self.select(&valid, &x, &zero);
            return (x, valid);
        }
        let initial = self.constant_like(0.0, &b);
        let solved = self.matrix_loop(n, 4, &[initial], |e, index, args| {
            let last = e.int_value_const(n as i64 - 1);
            let k = e.sub(&last, index);
            let at_rhs_row = e.compare("EQ", &rhs_rows, &k);
            let row_a = e.indexed_matrix_axis(&a, &k, 0);
            let row_b = e.indexed_matrix_axis(&b, &k, 0);
            let indices = e.axis_indices(&row_a, batch);
            let at_pivot = e.compare("EQ", &indices, &k);
            let zero = e.constant_like(0.0, &row_a);
            let pivot = e.select(&at_pivot, &row_a, &zero);
            let pivot = e.reduce_sum_last_axis(&pivot);
            let zero_scalar = e.scalar(0.0);
            let nonzero = e.compare("NE", &pivot, &zero_scalar);
            let not_nan = e.compare("EQ", &pivot, &pivot);
            let pivot_ok = e.and(&nonzero, &not_nan);
            let one = e.scalar(1.0);
            let safe_pivot = e.select(&pivot_ok, &pivot, &one);
            let above = e.compare("GT", &indices, &k);
            let offdiag = e.select(&above, &row_a, &zero);
            let x = e.axes_view(&args[0], b_axes.clone());
            let offdiag = e.matrix_expand(&offdiag, &x, batch);
            let products = e.mul(&offdiag, &x);
            let sum = e.reduce_axis("stablehlo.add", "0.000000e+00", &products, batch);
            let residual = e.sub(&row_b, &sum);
            let row = e.div(&residual, &safe_pivot);
            let row = e.matrix_expand(&row, &x, batch + 1);
            vec![e.select(&at_rhs_row, &row, &x)]
        });
        let x = self.axes_view(&solved[0], b_axes);
        let zero = self.constant_like(0.0, &x);
        let safe = self.select(&valid, &x, &zero);
        (safe, valid)
    }

    /// Partial pivoting handles indefinite metrics and zero leading pivots.
    /// Keep a portable solve boundary for larger unbatched inverses.
    pub(crate) fn matrix_inverse(&mut self, id: NodeId, input: &Value) -> Result<Value, EmitError> {
        let MlirTy::Ranked(dims) = self.cell_ty(input) else {
            return Err(EmitError::at(id, "matrix inverse requires a square matrix"));
        };
        let [Some(n), Some(m)] = dims.as_slice() else {
            return Err(EmitError::at(
                id,
                "matrix inverse requires a static square matrix",
            ));
        };
        if n != m || *n == 0 || *n > i32::MAX as u64 {
            return Err(EmitError::at(
                id,
                "matrix inverse requires a nonempty square matrix",
            ));
        }
        let n = *n;
        if input.elem == ElemKind::Complex {
            let batch = self.batch_rank(input);
            let rows = self.axis_indices(input, batch);
            let cols = self.axis_indices(input, batch + 1);
            let diagonal = self.compare("EQ", &rows, &cols);
            let identity = self.convert(&diagonal, ElemKind::Real);
            return self.matrix_complex_solve(id, input, &identity);
        }
        let input = self.convert(input, ElemKind::Real);
        if let Some(diagonal) = self.constant_diagonal(&input) {
            let rows = diagonal
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    let row = (0..diagonal.len())
                        .map(|j| self.scalar(if i == j { 1.0 / d } else { 0.0 }))
                        .collect::<Vec<_>>();
                    self.vector(&row)
                })
                .collect::<Vec<_>>();
            let result = self.vector(&rows);
            return Ok(self.axes_view(&result, self.axes_of(&input)));
        }
        let batch = self.batch_rank(&input);
        let axes = self.axes_of(&input);
        let rows = self.axis_indices(&input, batch);
        let cols = self.axis_indices(&input, batch + 1);
        let diagonal = self.compare("EQ", &rows, &cols);
        let identity = self.convert(&diagonal, ElemKind::Real);
        if let Some(lower) = self.cholesky_triangle(&input) {
            return Ok(self.tri_solve_matrix(&input, &identity, false, lower));
        }
        if (n >= 8
            || self.target == crate::Target::Cpu && self.restrict_enzyme_compatible && n >= 3)
            && batch == 0
            && !self.host_batch
        {
            let (inverse, valid) = self.matrix_solve_helper(&input, &identity, n);
            let nan = self.constant_like(f64::NAN, &inverse);
            return Ok(self.select(&valid, &inverse, &nan));
        }
        let reduced = self.matrix_loop(n, 4, &[input, identity], |e, index, args| {
            let a = e.axes_view(&args[0], axes.clone());
            let b = e.axes_view(&args[1], axes.clone());
            let at_row = e.compare("EQ", &rows, index);
            let column = e.indexed_matrix_axis(&a, index, 1);
            let indices = e.axis_indices(&column, batch);
            let eligible = e.compare("GE", &indices, index);
            let magnitude = e.abs(&column);
            let infinity = e.inf_like(&column);
            let minus_inf = e.neg(&infinity);
            let magnitude = e.select(&eligible, &magnitude, &minus_inf);
            let largest = e.reduce_max(&magnitude);
            let candidates = e.compare("EQ", &magnitude, &largest);
            let limit = e.int_value_const(n as i64);
            let candidates = e.select(&candidates, &indices, &limit);
            let pivot = e.reduce_axis_lit("stablehlo.minimum", &n.to_string(), &candidates, batch);
            let (a, b) = if e.target == crate::Target::Cpu && batch == 0 && n >= 32 {
                (
                    e.swap_indexed_rows(&a, index, &pivot),
                    e.swap_indexed_rows(&b, index, &pivot),
                )
            } else {
                let pivot = e.fill_cell(&pivot, tensor(vec![Some(n), Some(n)]));
                let pivot_rows = e.compare("EQ", &rows, &pivot);
                (
                    e.swap_rows(&a, &at_row, &pivot_rows),
                    e.swap_rows(&b, &at_row, &pivot_rows),
                )
            };
            let column = e.indexed_matrix_axis(&a, index, 1);
            let row_a = e.indexed_matrix_axis(&a, index, 0);
            let row_b = e.indexed_matrix_axis(&b, index, 0);
            let indices = e.axis_indices(&row_a, batch);
            let at_pivot = e.compare("EQ", &indices, index);
            let row_zero = e.constant_like(0.0, &row_a);
            let pivot = e.select(&at_pivot, &row_a, &row_zero);
            let pivot = e.reduce_sum_last_axis(&pivot);
            let below = e.compare("GT", &indices, index);
            let column = e.select(&below, &column, &row_zero);
            let factors = e.div(&column, &pivot);
            let factors = e.matrix_expand(&factors, &a, batch);
            let row_a = e.matrix_expand(&row_a, &a, batch + 1);
            let row_b = e.matrix_expand(&row_b, &b, batch + 1);
            let change_a = e.mul(&factors, &row_a);
            let change_b = e.mul(&factors, &row_b);
            vec![e.sub(&a, &change_a), e.sub(&b, &change_b)]
        });
        let a = self.axes_view(&reduced[0], axes.clone());
        let b = self.axes_view(&reduced[1], axes.clone());
        let zero = self.constant_like(0.0, &a);
        let result = self.matrix_loop(n, 4, &[zero], |e, index, args| {
            let last = e.int_value_const(n as i64 - 1);
            let k = e.sub(&last, index);
            let at_row = e.compare("EQ", &rows, &k);
            let row_a = e.indexed_matrix_axis(&a, &k, 0);
            let row_b = e.indexed_matrix_axis(&b, &k, 0);
            let indices = e.axis_indices(&row_a, batch);
            let at_pivot = e.compare("EQ", &indices, &k);
            let zero = e.constant_like(0.0, &row_a);
            let pivot = e.select(&at_pivot, &row_a, &zero);
            let pivot = e.reduce_sum_last_axis(&pivot);
            let above = e.compare("GT", &indices, &k);
            let offdiag = e.select(&above, &row_a, &zero);
            let offdiag = e.matrix_expand(&offdiag, &a, batch);
            let x = e.axes_view(&args[0], axes.clone());
            let products = e.mul(&offdiag, &x);
            let sum = e.reduce_axis("stablehlo.add", "0.000000e+00", &products, batch);
            let residual = e.sub(&row_b, &sum);
            let row = e.div(&residual, &pivot);
            let row = e.matrix_expand(&row, &x, batch + 1);
            vec![e.select(&at_row, &row, &x)]
        });
        Ok(self.axes_view(&result[0], axes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flatppl_core::Idx;

    #[test]
    fn solve_helper_thresholds_preserve_gpu_and_batch_dispatch() {
        use crate::Target::{Cpu, Gpu};
        let module = Module::new();
        let id = NodeId::from_usize(0);
        for (target, n, restricted, host_batch, batch, expected) in [
            (Cpu, 2, true, false, 0, 0),
            (Cpu, 3, true, false, 0, 2),
            (Cpu, 3, false, false, 0, 0),
            (Cpu, 7, true, false, 0, 2),
            (Cpu, 7, false, false, 0, 0),
            (Cpu, 8, true, false, 0, 2),
            (Cpu, 8, false, false, 0, 2),
            (Gpu, 3, true, false, 0, 0),
            (Gpu, 8, true, false, 0, 2),
            (Cpu, 3, true, true, 0, 0),
            (Cpu, 3, true, false, 1, 0),
        ] {
            let mut emitter = Emitter::with_options(
                &module,
                &crate::EmitOptions {
                    target,
                    restrict_enzyme_compatible: restricted,
                    ..Default::default()
                },
            );
            if host_batch {
                emitter.lower_for_host_batch();
            }
            let mut dims = vec![Some(3); batch];
            dims.extend([Some(n), Some(n)]);
            let b = Value {
                ssa: "%arg1".into(),
                ty: tensor(dims[..dims.len() - 1].to_vec()),
                elem: ElemKind::Real,
            };
            let a = Value {
                ssa: "%arg0".into(),
                ty: tensor(dims),
                elem: ElemKind::Real,
            };
            for (value, rank) in [(&a, 2), (&b, 1)] {
                emitter.remember_axes(
                    &value.ssa,
                    Axes {
                        batch,
                        layers: vec![rank],
                    },
                );
            }
            let x = emitter.matrix_solve(id, &a, &b).unwrap();
            let inverse = emitter.matrix_inverse(id, &a).unwrap();
            let args = [
                (a.ssa.clone(), a.ty.clone(), a.elem),
                (b.ssa.clone(), b.ty.clone(), b.elem),
            ];
            let ir = emitter.finish("main", &args, &[&x, &inverse]);
            assert_eq!(
                ir.matches("func.call @__enzyme_linalg_solve_v1_").count(),
                expected,
                "{target:?}, n={n}, restricted={restricted}, host_batch={host_batch}, batch={batch}:\n{ir}"
            );
        }
    }

    #[test]
    fn solve_definitions_survive_region_and_module_assembly() {
        let module = Module::new();
        let mut emitter = Emitter::new(&module, Dtype::F32);
        let id = NodeId::from_usize(0);
        let a = Value {
            ssa: "%arg0".into(),
            ty: tensor(vec![Some(8), Some(8)]),
            elem: ElemKind::Real,
        };
        let b = Value {
            ssa: "%arg1".into(),
            ty: tensor(vec![Some(8)]),
            elem: ElemKind::Real,
        };
        let x = emitter.matrix_solve(id, &a, &b).unwrap();
        let result = emitter.matrix_loop(3, 0, &[x], |e, _, state| {
            vec![e.matrix_solve(id, &a, &state[0]).unwrap()]
        });
        let args = [
            (a.ssa.clone(), a.ty.clone(), a.elem),
            (b.ssa.clone(), b.ty.clone(), b.elem),
        ];
        let plain = emitter.clone().finish("main", &args, &[&result[0]]);
        let mapped = emitter
            .finish_batched(
                "main",
                &args,
                &[&result[0]],
                &crate::BatchSpec {
                    shape: vec![2],
                    input_axes: vec![vec![None], vec![Some(0)]],
                },
            )
            .unwrap();
        for ir in [plain, mapped] {
            assert_eq!(
                ir.lines()
                    .filter(
                        |line| line.starts_with("  func.func private @__enzyme_linalg_solve_v1_")
                    )
                    .count(),
                1,
                "{ir}"
            );
            assert_eq!(
                ir.matches("func.call @__enzyme_linalg_solve_v1_").count(),
                2,
                "{ir}"
            );
            assert!(ir.contains("-> (tensor<8x1xf32>, tensor<i1>)"), "{ir}");
            assert!(ir.contains("flatppl.runtime_status"), "{ir}");
        }
    }
}
