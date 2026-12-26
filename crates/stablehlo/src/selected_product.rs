//! Evaluate fixed paired reads of a matrix product, including checked categorical scores.

use super::*;

#[derive(Clone, Copy)]
struct Demand {
    product: NodeId,
    rows: NodeId,
    columns: NodeId,
    row_base: i64,
    column_base: i64,
}

/// Count only occupied pairs. The logarithm of an unobserved, zero
/// probability must never enter the score, even with zero weight.
struct Pairs(Vec<(i64, i64, u32)>);

impl Pairs {
    fn column(&self, e: &mut Emitter, f: impl Fn(&(i64, i64, u32)) -> Scalar) -> Option<Value> {
        let ty = MlirTy::Ranked(vec![Some(self.0.len() as u64)]);
        e.folded_constant(self.0.iter().map(f).collect(), ty, Axes::default())
    }
}

impl Emitter<'_> {
    /// The dense product, including broadcast((row, P) -> transpose(P) * row,
    /// rows, fill(P, n)).
    fn product_factors(&self, id: NodeId, rows: u32) -> Option<(NodeId, NodeId)> {
        if let Some((_, [left, right])) = self.projection_call(id, "mul") {
            return Some((left, right));
        }
        let (_, [function, left, repeated]) = self.projection_call(id, "broadcast")?;
        let (right, length) = self.filled_factor(repeated)?;
        if length != rows {
            return None;
        }
        let Node::Call(function) = self.unbound_node(function)? else {
            return None;
        };
        if function.head != CallHead::Builtin(BuiltinId::Functionof) || !function.named.is_empty() {
            return None;
        }
        let (Some(Inputs::Spec(params)), &[body]) = (&function.inputs, function.args.as_ref())
        else {
            return None;
        };
        let [(_, row), (_, matrix)] = params.as_ref() else {
            return None;
        };
        let (_, [transpose, vector]) = self.projection_call(body, "mul")?;
        let (_, [inner]) = self.projection_call(transpose, "transpose")?;
        (matches!(self.node(vector), Node::Ref(r) if r == row)
            && matches!(self.node(inner), Node::Ref(r) if r == matrix))
        .then_some((left, right))
    }

    fn filled_factor(&self, repeated: NodeId) -> Option<(NodeId, u32)> {
        let (_, [value, length]) = self.projection_call(repeated, "fill")?;
        let Node::Lit(Scalar::Int(size)) = self.unbound_node(length)? else {
            return None;
        };
        Some((value, u32::try_from(*size).ok()?))
    }

    fn product_dims<const N: usize>(&self, id: NodeId, elem: ElemKind) -> Option<[u32; N]> {
        let (ty, kind) = self.node_ty(id).ok()?;
        if kind != elem {
            return None;
        }
        let dims: &[Option<u64>; N] = shape(&ty).try_into().ok()?;
        let mut result = [0; N];
        for (size, &dim) in result.iter_mut().zip(dims) {
            *size = u32::try_from(dim?).ok()?;
        }
        Some(result)
    }

    pub(super) fn selected_categorical(
        &mut self,
        sum: NodeId,
        cells: NodeId,
        parameter: NodeId,
        observed: NodeId,
        category_base: i64,
    ) -> Result<Option<Value>, EmitError> {
        let Some(Node::Call(gather)) = self.unbound_node(parameter) else {
            return Ok(None);
        };
        let row_base = match gather.head.builtin() {
            Some(BuiltinId::Get) => 1,
            Some(BuiltinId::Get0) => 0,
            _ => return Ok(None),
        };
        let &[product, row_ids] = gather.args.as_ref() else {
            return Ok(None);
        };
        if !gather.named.is_empty() {
            return Ok(None);
        }
        let demand = Demand {
            product,
            rows: row_ids,
            columns: observed,
            row_base,
            column_base: category_base,
        };
        self.selected_product(sum, cells, demand, Some(parameter))
    }

    /// The public paired-read spelling, get.(fill(A * B, n), rows, columns).
    /// Multiple vector selectors in a single get have Cartesian semantics.
    pub(super) fn selected_reads(
        &mut self,
        id: NodeId,
        args: &[NodeId],
    ) -> Result<Option<Value>, EmitError> {
        let &[get, repeated, rows, columns] = args else {
            return Ok(None);
        };
        let base = match self.const_ref(get) {
            Some(ConstRef::Builtin(BuiltinId::Get)) => 1,
            Some(ConstRef::Builtin(BuiltinId::Get0)) => 0,
            _ => return Ok(None),
        };
        let Some((product, n)) = self.filled_factor(repeated) else {
            return Ok(None);
        };
        if self.product_dims(rows, ElemKind::Int) != Some([n])
            || !matches!(self.node(id), Node::Call(call) if call.named.is_empty())
        {
            return Ok(None);
        }
        let demand = Demand {
            product,
            rows,
            columns,
            row_base: base,
            column_base: base,
        };
        self.selected_product(id, id, demand, None)
    }

    // Even when the whole table is already available, count repeated cells
    // before gathering. Keep simplex checks on the original selected rows.
    fn counted_table(
        &mut self,
        field: NodeId,
        demand: Demand,
        shape: [u32; 2],
        pairs: &Pairs,
        weights: &Value,
    ) -> Result<Option<Value>, EmitError> {
        let [m, v] = shape;
        let extent = u64::from(m) * u64::from(v);
        if extent > i32::MAX as u64 {
            return Ok(None);
        }
        let Some(ids) = pairs.column(self, |&(i, j, _)| {
            Scalar::Int((i - demand.row_base) * i64::from(v) + (j - demand.column_base))
        }) else {
            return Ok(None);
        };
        let ctor = if demand.column_base == 0 {
            "Categorical0"
        } else {
            "Categorical"
        };
        self.check_parameter_domains(ctor, &[("p", field, flatppl_infer::ParamSet::StdSimplex)])?;
        let table = self.lower_node(demand.product)?;
        if self.batch_rank(&table) != 0 {
            return Ok(None);
        }
        let flat = self.reshape(&table, MlirTy::Ranked(vec![Some(extent)]));
        let selected = self.gather(&flat, &ids, 0);
        let logs = self.log(&selected);
        let terms = self.mul(weights, &logs);
        Ok(Some(self.reduce_sum(&terms)))
    }

    fn selected_product(
        &mut self,
        consumer: NodeId,
        cells: NodeId,
        demand: Demand,
        parameter: Option<NodeId>,
    ) -> Result<Option<Value>, EmitError> {
        // The CPU host batch maps this scalar cell. On GPU the native
        // tensorized forward is faster than serializing its guarded cells.
        if self.host_batch && self.target == crate::Target::Gpu
            || self.region_depth != 0
            || !self.call_frame.is_empty()
            || !self.broadcast_frame.is_empty()
            || !self.rules.enables_ruleset("selected-product")
            || self.rules.disables_rule("selected-product.paired-dots")
        {
            return Ok(None);
        }
        let score = parameter.is_some();
        let Demand {
            product,
            rows: row_ids,
            columns: observed,
            row_base,
            column_base,
        } = demand;
        let Some([m, v]) = self.product_dims(product, ElemKind::Real) else {
            return Ok(None);
        };
        let Some([n]) = self.product_dims(observed, ElemKind::Int) else {
            return Ok(None);
        };
        if self.product_dims(row_ids, ElemKind::Int) != Some([n]) {
            return Ok(None);
        }
        // Only a sparse product bypasses the native simplex check.
        let tolerance = param_domains::simplex_tolerance(v as usize, self.dtype) / 16.0;
        let factors = self.product_factors(product, m).and_then(|(left, right)| {
            let [lrows, k] = self.product_dims(left, ElemKind::Real)?;
            (m == lrows
                && self.product_dims(right, ElemKind::Real) == Some([k, v])
                && (!score || k <= v && tolerance <= 0.005))
                .then_some((left, right, k))
        });
        let plan = |count| {
            factors.is_some_and(|(left, right, k)| {
                flatppl_optimise::plan_selected_product(
                    [product, left, right],
                    [row_ids, observed],
                    [m, v, k, count],
                    &self.rules,
                )
            })
        };
        // One small GPU gather and reduction costs less than the extra
        // launches for multiplying by counts. Keep its original plan.
        let count_pairs =
            score && (64..=65_536).contains(&n) && (self.target != crate::Target::Gpu || n >= 2048);
        if !count_pairs && !plan(n) {
            return Ok(None);
        }
        // Bind before grouping. A promoted literal selector is a live input.
        let mut trial = self.clone();
        let mut rows = trial.lower_node(row_ids)?;
        let mut labels = trial.lower_node(observed)?;
        if trial.runtime_status != self.runtime_status {
            return Ok(None);
        }
        let indices = |value: &Value, base: i64, size: u32| {
            trial.constant_integer_vector(value).filter(|indices| {
                indices.len() == n as usize
                    && indices
                        .iter()
                        .all(|&i| i >= base && i - base < i64::from(size))
            })
        };
        let (Some(row_values), Some(label_values)) = (
            indices(&rows, row_base, m),
            indices(&labels, column_base, v),
        ) else {
            return Ok(None);
        };
        let pairs = if count_pairs {
            flatppl_determinizer::repeated_pairs(&row_values, &label_values).map(Pairs)
        } else {
            None
        };
        let unique = pairs.as_ref().map_or(n, |p| p.0.len() as u32);
        // On GPU the checked sparse branch has a synchronization cost.
        // Count its work after choosing the product layout, not before.
        let selected = !count_pairs
            || plan(if self.target == crate::Target::Gpu {
                n
            } else {
                unique
            });
        if !selected && pairs.is_none() {
            return Ok(None);
        }
        let source = self.resolve_ref_one(product);
        let other = factors.and_then(|_| self.shared_dense_product(source, consumer));
        // Prefer a product that another output already needs. Share the
        // materialized dense value even for structurally equal expressions.
        if let Some(other) = other
            && other != source
        {
            let dense = match trial.memo.get(&other) {
                Some(value) => value.clone(),
                None => trial.lower_node(source)?,
            };
            if trial.runtime_status != self.runtime_status {
                return Ok(None);
            }
            trial.memo.insert(source, dense.clone());
            trial.memo.insert(other, dense);
        }
        let weights = if let (Some(pairs), Some(field)) = (&pairs, parameter) {
            let Some(weights) = pairs.column(&mut trial, |&(_, _, n)| Scalar::Real(n.into()))
            else {
                return Ok(None);
            };
            if !selected || other.is_some() {
                let result = trial.counted_table(field, demand, [m, v], pairs, &weights)?;
                if result.is_some() {
                    *self = trial;
                }
                return Ok(result);
            }
            let (Some(i), Some(j)) = (
                pairs.column(&mut trial, |&(i, _, _)| Scalar::Int(i)),
                pairs.column(&mut trial, |&(_, j, _)| Scalar::Int(j)),
            ) else {
                return Ok(None);
            };
            rows = i;
            labels = j;
            Some(weights)
        } else {
            if let Some(other) = other {
                if other != source {
                    *self = trial;
                }
                return Ok(None);
            }
            None
        };
        let Some((left, right, k)) = factors else {
            return Ok(None);
        };
        let left_value = trial.lower_node(left)?;
        let right_value = trial.lower_node(right)?;
        // A checked operand must retain its written order among the native
        // parameter, selector and observation diagnostics.
        if trial.runtime_status != self.runtime_status {
            return Ok(None);
        }
        let matrix_axes = Axes {
            batch: 0,
            layers: vec![2],
        };
        let lhs = trial.axes_view(&left_value, matrix_axes.clone());
        let rhs = trial.axes_view(&right_value, matrix_axes);
        let certified = if score {
            // Every normalized left row has an entry >= 1/(2K). This
            // lower bound on B ensures every selected dot is a normal,
            // positive number even on targets that flush subnormals.
            let tiny = match self.dtype {
                Dtype::F32 => f64::from(f32::MIN_POSITIVE),
                Dtype::F64 => f64::MIN_POSITIVE,
            };
            let left_ok = trial.normalized_factors(&lhs, tolerance, 0.0);
            let right_ok = trial.normalized_factors(&rhs, tolerance, 4.0 * f64::from(k) * tiny);
            trial.and(&left_ok, &right_ok)
        } else {
            // The dense pullback multiplies unused entries by zero. Keep
            // its IEEE result when either factor contains NaN or infinity.
            let left_ok = trial.finite_matrix(&lhs);
            let right_ok = trial.finite_matrix(&rhs);
            trial.and(&left_ok, &right_ok)
        };

        let zero = trial.int_value_const(0);
        let mut has_status = false;
        let result = trial.try_if_else_values(
            &certified,
            true,
            |e| {
                let mut native = e.clone();
                native.runtime_status = None;
                let value = native.lower_node(cells)?;
                let value = if score {
                    native.reduce_sum(&value)
                } else {
                    value
                };
                has_status = native.runtime_status.is_some();
                let axes = native.axes_of(&value);
                let status = native.runtime_status.unwrap_or_else(|| zero.clone());
                e.body = native.body;
                e.next = native.next;
                e.runtime_codes.extend(native.runtime_codes);
                e.solve_helpers.extend(native.solve_helpers);
                e.remember_axes(&value.ssa, axes);
                Ok(vec![value, status])
            },
            |e| {
                let a = e.gather_axis(&lhs, &rows, row_base, 0);
                let transposed = e.transpose(&rhs, &[1, 0]);
                let b = e.gather_axis(&transposed, &labels, column_base, 0);
                let batch = Axes {
                    batch: 1,
                    layers: vec![1],
                };
                let a = e.axes_view(&a, batch.clone());
                let b = e.axes_view(&b, batch);
                let p = e.dot_contract(&a, &b, 0, 0, MlirTy::Scalar);
                let p = e.axes_view(
                    &p,
                    Axes {
                        batch: 0,
                        layers: vec![1],
                    },
                );
                let value = if score {
                    let logs = e.log(&p);
                    let terms = match &weights {
                        Some(counts) => e.mul(counts, &logs),
                        None => logs,
                    };
                    e.reduce_sum(&terms)
                } else {
                    p
                };
                Ok(vec![value, zero.clone()])
            },
        )?;
        if has_status {
            let status = match trial.runtime_status.take() {
                Some(prior) => trial.merge_runtime_status(&prior, &result[1]),
                None => result[1].clone(),
            };
            trial.runtime_status = Some(status);
        }
        *self = trial;
        Ok(Some(result[0].clone()))
    }

    fn shared_dense_product(&self, product: NodeId, consumer: NodeId) -> Option<NodeId> {
        let Some(output) = self
            .m
            .symbol("outputs")
            .and_then(|name| self.m.binding_by_name(name))
        else {
            return Some(product);
        };
        let mut pending = vec![self.m.binding(output).rhs];
        let mut seen = std::collections::HashSet::new();
        while let Some(node) = pending.pop() {
            if !seen.insert(node)
                || self.m.structural_eq(node, consumer)
                || self
                    .memo
                    .get(&node)
                    .is_some_and(|v| v.ssa.starts_with("%arg"))
            {
                continue;
            }
            if self.m.structural_eq(node, product) {
                return Some(node);
            }
            let rhs = self.resolve_ref_one(node);
            if rhs != node {
                pending.push(rhs);
            }
            self.m.for_each_child(node, |child| pending.push(child));
        }
        None
    }

    /// Both factors have nonnegative finite entries and row sums near one.
    /// For K <= V and V*eps <= .01, the two factor sums, a K-term dot,
    /// and the final V-term sum together incur less than 8*V*eps.
    fn normalized_factors(&mut self, matrix: &Value, tolerance: f64, least: f64) -> Value {
        let min = self.reduce_min(matrix);
        let floor = self.scalar(least);
        let nonnegative = self.compare("GE", &min, &floor);
        let sums = self.reduce_sum_last_axis(matrix);
        let one = self.scalar(1.0);
        let error = self.sub(&sums, &one);
        let error = self.abs(&error);
        let worst = self.reduce_max(&error);
        let margin = self.scalar(tolerance);
        let normalized = self.compare("LE", &worst, &margin);
        self.and(&nonnegative, &normalized)
    }

    fn finite_matrix(&mut self, matrix: &Value) -> Value {
        let abs = self.abs(matrix);
        let max = self.reduce_max(&abs);
        let inf = self.scalar(f64::INFINITY);
        self.compare("LT", &max, &inf)
    }
}
