//! A bounded GPU solve for a companion scan's last-register history.

use super::*;

impl Emitter<'_> {
    pub(super) fn lower_companion_history(
        &mut self,
        args: &[NodeId],
    ) -> Option<Result<Value, EmitError>> {
        let &[project, scan] = args else { return None };
        if self.target != crate::Target::Gpu
            || self.region_depth != 0
            || !self.broadcast_frame.is_empty()
            || !self.call_frame.is_empty()
            || self.host_batch
            || self.runtime_batch_rank != 0
        {
            return None;
        }
        let scan = self.resolve_ref_one(scan);
        let call = flatppl_core::graph::expect_call(self.m, scan, BuiltinId::Scan)?;
        let &[function, initial, items, weights] = call.args.as_ref() else {
            return None;
        };
        // Transposed vectors share the physical shape but have different products.
        if !call.named.is_empty()
            || ![initial, weights].into_iter().all(|node| {
                matches!(self.type_of(node), Some(Type::Array { elem, .. })
                    if matches!(elem.as_ref(), Type::Scalar(flatppl_core::ScalarType::Real)))
            })
        {
            return None;
        }
        let (body, entries) = self.callable_parts(project).ok()?;
        let &[(_, formal)] = entries.as_slice() else {
            return None;
        };
        let call = flatppl_core::graph::expect_call(self.m, body, BuiltinId::Get)?;
        let &[state, index] = call.args.as_ref() else {
            return None;
        };
        if !call.named.is_empty() || !matches!(self.m.node(state), Node::Ref(r) if *r == formal) {
            return None;
        }
        let mut trial = self.clone();
        let [initial, items, weights] =
            [initial, items, weights].map(|node| trial.lower_node(node));
        let (initial, items, weights) = (initial.ok()?, items.ok()?, weights.ok()?);
        let vector_length = |value: &Value| match &value.ty {
            MlirTy::Ranked(dims)
                if value.elem == ElemKind::Real && trial.batch_rank(value) == 0 =>
            {
                match dims.as_slice() {
                    [Some(n)] => Some(*n),
                    _ => None,
                }
            }
            _ => None,
        };
        let n = vector_length(&items)?;
        let k = vector_length(&initial)?;
        // Bound GPU code and data. Tiny scans already unroll cheaply.
        if !(8..=128).contains(&n) || !(1..=32).contains(&k) || vector_length(&weights)? != k {
            return None;
        }
        let inputs = flatppl_core::query::promoted_input_names(self.m)
            .into_iter()
            .filter_map(|name| self.m.binding_by_name(name))
            .collect();
        flatppl_optimise::companion_scan_step(self.m, &inputs, function, k as u32)?;
        let last = flatppl_core::graph::expect_call(self.m, index, BuiltinId::Lengthof)
            .is_some_and(|c| {
                matches!(c.args.as_ref(), [node]
                if matches!(self.m.node(*node), Node::Ref(r) if *r == formal))
            });
        if !last {
            let index = trial.lower_node(index).ok()?;
            if trial.constant_int(&index) != Some(k as i64) {
                return None;
            }
        }
        let result = trial.companion_history(scan, initial, items, weights, n, k);
        if result.is_ok() {
            *self = trial;
        }
        Some(result)
    }

    fn companion_history(
        &mut self,
        id: NodeId,
        initial: Value,
        items: Value,
        weights: Value,
        n: u64,
        k: u64,
    ) -> Result<Value, EmitError> {
        // Use wider blocks once four complete 32-step blocks fit.
        let block_size = if n >= 4 * 32 { 32 } else { 16 };
        // The extra block applications pay off in reverse mode. A value-only
        // GPU target can apply the full powers directly to one vector.
        let rows = if self.restrict_enzyme_compatible && n > 64 {
            block_size
        } else {
            n
        };
        let band = self.companion_band(id, weights, rows, k)?;
        let prefix = self.slice(&band, &[0, 0], &[rows, k], &[1, 1]);
        if rows == n {
            let rhs = self.matvec(&prefix, &initial);
            let mut rhs = self.mul(&items, &rhs);
            let band = self.slice(&band, &[0, k], &[n, k + n], &[1, 1]);
            let factors = self.broadcast_in_dim(&items, &[0], band.ty.clone());
            let mut power = self.mul(&factors, &band);
            // P is strictly lower triangular. Each level doubles the number
            // of terms of the finite Neumann series included in rhs.
            let mut span = 1;
            while span < n {
                let contribution = self.matvec(&power, &rhs);
                rhs = self.add(&rhs, &contribution);
                span *= 2;
                if span < n {
                    power = self.matmat(&power, &power);
                }
            }
            return Ok(rhs);
        }

        // Compute the strictly lower powers for all blocks independently.
        let band = self.slice(&band, &[0, k], &[block_size, k + block_size], &[1, 1]);
        let blocks = n.div_ceil(block_size);
        let padded = self.pad_zeros(&items, &[0], &[blocks * block_size - n]);
        let factors = self.reshape_axes(
            &padded,
            MlirTy::Ranked(vec![Some(blocks), Some(block_size), Some(1)]),
            Axes {
                batch: 1,
                layers: vec![2],
            },
        );
        let mut power = self.mul(&factors, &band);
        let mut powers = Vec::new();
        let mut span = 1;
        while span < block_size {
            powers.push(self.reshape_axes(
                &power,
                MlirTy::Ranked(vec![Some(blocks * block_size), Some(block_size)]),
                self.axes_of(&prefix),
            ));
            span *= 2;
            if span < block_size {
                power = self.matmat(&power, &power);
            }
        }
        let mut carry = initial;
        let mut chunks = Vec::new();
        for block in 0..blocks {
            let start = block * block_size;
            let end = (start + block_size).min(n);
            let len = end - start;
            let items = self.slice(&items, &[start], &[end], &[1]);
            let mut output =
                self.companion_rhs(&prefix, &carry, &items, len, k, k.saturating_sub(start));
            for power in powers.iter().take(len.next_power_of_two().ilog2() as usize) {
                let local = self.slice(power, &[start, 0], &[end, len], &[1, 1]);
                let contribution = self.matvec(&local, &output);
                output = self.add(&output, &contribution);
            }
            if end < n {
                // The next register is the last k entries of [carry, output].
                carry = if k <= block_size {
                    self.slice(&output, &[block_size - k], &[block_size], &[1])
                } else {
                    let old = self.slice(&carry, &[block_size], &[k], &[1]);
                    self.concatenate(id, &[old, output.clone()])?
                };
            }
            chunks.push(output);
        }
        self.concatenate(id, &chunks)
    }

    // Keep the product order of the original y = b + P y. Initial registers
    // contribute to b = items * (prefix @ initial). Previously computed
    // outputs enter through P, whose rows are scaled before the dot product.
    fn companion_rhs(
        &mut self,
        prefix: &Value,
        carry: &Value,
        items: &Value,
        rows: u64,
        k: u64,
        seed_cols: u64,
    ) -> Value {
        let columns = |e: &mut Self, start, end| {
            (
                e.slice(prefix, &[0, start], &[rows, end], &[1, 1]),
                e.slice(carry, &[start], &[end], &[1]),
            )
        };
        let initial = |e: &mut Self| {
            let (coefficients, state) = columns(e, 0, seed_cols);
            let dot = e.matvec(&coefficients, &state);
            e.mul(items, &dot)
        };
        if seed_cols == k {
            return initial(self);
        }
        let (coefficients, history) = columns(self, seed_cols, k);
        let factors = self.broadcast_in_dim(items, &[0], coefficients.ty.clone());
        let coefficients = self.mul(&factors, &coefficients);
        let contribution = self.matvec(&coefficients, &history);
        if seed_cols == 0 {
            contribution
        } else {
            let b = initial(self);
            self.add(&b, &contribution)
        }
    }

    fn companion_band(
        &mut self,
        id: NodeId,
        weights: Value,
        n: u64,
        k: u64,
    ) -> Result<Value, EmitError> {
        let zero = self.constant(0.0, MlirTy::Ranked(vec![Some(1)]));
        let padded = self.concatenate(id, &[zero.clone(), weights, zero])?;
        // Row t reads z[t..t+k] in original register/coefficient order,
        // where z = [initial, output]. All other coefficients are zero.
        let indices = (0..n)
            .flat_map(|t| (0..k + n).map(move |j| if j >= t && j < t + k { j - t + 1 } else { 0 }))
            .map(|index| index.to_string())
            .collect::<Vec<_>>();
        let count = n * (k + n);
        let ty = MlirTy::Ranked(vec![Some(count)]);
        let text = ty.render(self.dtype, ElemKind::Int);
        let ssa = self.pure(format!(
            "stablehlo.constant dense<[{}]> : {text}",
            indices.join(", ")
        ));
        let indices = Value {
            ssa,
            ty,
            elem: ElemKind::Int,
        };
        let band = self.gather_axis(&padded, &indices, 0, 0);
        Ok(self.reshape(&band, MlirTy::Ranked(vec![Some(n), Some(k + n)])))
    }
}
