use super::*;
use crate::Target;
use std::ops::Range;

impl Emitter<'_> {
    /// Once the identity arm is taken, no later item can reactivate this guard.
    pub(super) fn scan_freeze_guard(
        &self,
        body: NodeId,
        entries: &[(Symbol, Ref)],
    ) -> Option<(NodeId, bool)> {
        let body = self.resolve_ref_one(body);
        let call = flatppl_core::graph::expect_call(self.m, body, BuiltinId::Ifelse)?;
        let &[predicate, yes, no] = call.args.as_ref() else {
            return None;
        };
        let is_state = |n| matches!(self.m.node(n), Node::Ref(r) if *r == entries[0].1);
        let active = match (is_state(yes), is_state(no)) {
            (false, true) => true,
            (true, false) => false,
            _ => return None,
        };
        let mut pending = vec![predicate];
        let mut seen = HashSet::new();
        while let Some(node) = pending.pop() {
            if !seen.insert(node) {
                continue;
            }
            if let Node::Ref(r) = self.m.node(node) {
                if *r == entries[1].1 {
                    return None;
                }
                if *r == entries[0].1 || entries.get(2).is_some_and(|(_, p)| r == p) {
                    continue;
                }
            }
            let resolved = self.resolve_ref_one(node);
            if resolved != node {
                pending.push(resolved);
            }
            self.m.for_each_child(node, |child| pending.push(child));
        }
        Some((predicate, active))
    }

    /// Fixed-size segments keep reverse-mode tapes statically shaped. Each
    /// active segment writes its end position so the caller can fill the tail.
    pub(super) fn guarded_scan_segments(
        &mut self,
        inits: &[Value],
        types: &[String],
        steps: u64,
        width: u64,
        guard: impl Fn(&mut Self, &[Value]) -> Result<Value, EmitError>,
        block: impl Fn(&mut Self, &[Value], &Value, u64) -> Result<Vec<Value>, EmitError>,
    ) -> Option<Vec<Value>> {
        let mut trial = self.clone();
        let status = trial.runtime_status.take();
        let unmapped = std::mem::take(&mut trial.runtime_unmapped_check);
        let mut segments = Vec::new();
        let mut begin = 0;
        let mut end = width.max(4).min(steps);
        while begin < steps {
            segments.push(begin..end);
            begin = end;
            end = end.saturating_mul(4).min(steps);
        }
        let values = if trial.target == Target::Gpu {
            trial
                .nested_guarded_scan_segments(inits, types, &segments, width, &guard, &block)
                .ok()?
        } else {
            let mut values = inits.to_vec();
            for range in segments {
                let active = guard(&mut trial, &values).ok()?;
                if active.ty != MlirTy::Scalar || active.elem != ElemKind::Bool {
                    return None;
                }
                values = trial
                    .try_if_values(&active, &values, false, |e| {
                        let mut args = values.clone();
                        args[0] = e.int_value_const(0);
                        let mut out = e.scan_blocks(&args, types, range.clone(), width, &block)?;
                        out[0] = e.int_value_const(range.end as i64);
                        Ok(out)
                    })
                    .ok()?;
                if trial.runtime_status.is_some() || trial.runtime_unmapped_check {
                    return None;
                }
            }
            values
        };
        // A checked callback may also produce a region-local runtime status.
        // The ordinary scan transports that additional result.
        if trial.runtime_status.is_some() || trial.runtime_unmapped_check {
            return None;
        }
        trial.runtime_status = status;
        trial.runtime_unmapped_check = unmapped;
        *self = trial;
        Some(values)
    }

    /// An inactive segment also freezes every later segment. Nesting avoids
    /// their GPU control-flow predicates once the carry has frozen.
    fn nested_guarded_scan_segments(
        &mut self,
        values: &[Value],
        types: &[String],
        segments: &[Range<u64>],
        width: u64,
        guard: &impl Fn(&mut Self, &[Value]) -> Result<Value, EmitError>,
        block: &impl Fn(&mut Self, &[Value], &Value, u64) -> Result<Vec<Value>, EmitError>,
    ) -> Result<Vec<Value>, EmitError> {
        let Some((range, remaining)) = segments.split_first() else {
            return Ok(values.to_vec());
        };
        let active = guard(self, values)?;
        if active.ty != MlirTy::Scalar || active.elem != ElemKind::Bool {
            return Err(EmitError::whole("scan guard must be a scalar boolean"));
        }
        self.try_if_values(&active, values, false, |e| {
            let mut args = values.to_vec();
            args[0] = e.int_value_const(0);
            let mut out = e.scan_blocks(&args, types, range.clone(), width, block)?;
            out[0] = e.int_value_const(range.end as i64);
            e.nested_guarded_scan_segments(&out, types, remaining, width, guard, block)
        })
    }

    /// Count blocks from zero for Enzyme's reverse-pass tape. The final block
    /// consumes only the remaining items, in order.
    pub(super) fn scan_blocks(
        &mut self,
        inits: &[Value],
        types: &[String],
        range: Range<u64>,
        width: u64,
        block: &impl Fn(&mut Self, &[Value], &Value, u64) -> Result<Vec<Value>, EmitError>,
    ) -> Result<Vec<Value>, EmitError> {
        let count = range.end - range.start;
        let mut rows = self.try_while_loop(
            inits,
            types,
            |e, args| {
                let limit = e.int_value_const((count / width) as i64);
                e.compare("LT", &args[0], &limit)
            },
            |e, args| {
                let mut index = args[0].clone();
                if width != 1 {
                    let width = e.int_value_const(width as i64);
                    index = e.mul(&index, &width);
                }
                if range.start != 0 {
                    let offset = e.int_value_const(range.start as i64);
                    index = e.add(&index, &offset);
                }
                let mut next = block(e, args, &index, width)?;
                let one = e.int_value_const(1);
                next[0] = e.add(&args[0], &one);
                Ok(next)
            },
        )?;
        let tail = count % width;
        if tail != 0 {
            let index = self.int_value_const((range.end - tail) as i64);
            rows = block(self, &rows, &index, tail)?;
        }
        Ok(rows)
    }

    pub(super) fn fill_frozen_scan_tail(
        &mut self,
        buffer: &Value,
        state: &Value,
        prefix: &Value,
    ) -> Value {
        let time = self.axis_indices(buffer, 0);
        let cutoff = self.broadcast_in_dim(prefix, &[], buffer.ty.clone());
        let frozen = self.compare("GE", &time, &cutoff);
        let axes = (1..=shape(&state.ty).len() as u64).collect::<Vec<_>>();
        let state = self.broadcast_in_dim(state, &axes, buffer.ty.clone());
        self.select(&frozen, &state, buffer)
    }
}
