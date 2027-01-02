//! Differentiate logsumexp(log(w) + l) before forming the singular
//! derivative of log(w). The partials in w and l have log numerators
//! l and log(w) + l respectively, including at a zero weight (§06).

use crate::{Boundary, Emitter, Error, Key, callbacks, pointwise_call, real, tensor};
use flatppl_core::{BuiltinId, ConstRef, Module, Node, NodeId, Scalar, graph};

pub(super) struct WeightedSum {
    terms: NodeId,
    layout: Layout,
    partials: Vec<Partial>,
}

enum Layout {
    Scalars,
    Vector,
    Rows(Vec<NodeId>),
}

pub(super) fn weighted_columns(
    m: &Module,
    inputs: &std::collections::HashSet<flatppl_core::BindingId>,
    cells: &[NodeId],
) -> bool {
    partials(m, cells, |id| callbacks::resolve_unpromoted(m, inputs, id)).is_some()
}

struct Partial {
    argument: NodeId,
    numerator: Option<NodeId>,          // None denotes log(1).
    weighted: Option<(NodeId, NodeId)>, // weighted term and its log weight
    gate: Option<NodeId>,
}

fn partials(
    m: &Module,
    cells: &[NodeId],
    resolve: impl Fn(NodeId) -> Option<NodeId>,
) -> Option<Vec<Partial>> {
    let call = |id| pointwise_call(m, resolve(id)?);
    let log_arg = |id| {
        let (BuiltinId::Log, &[w], _) = call(id)? else {
            return None;
        };
        // Preserve the existing log(exp(x)) chain rule.
        if matches!(call(w), Some((BuiltinId::Exp, _, _))) {
            return None;
        }
        Some(w)
    };
    let mut partials = Vec::new();
    let mut weighted = false;
    for &cell in cells {
        // A support gate drops the entire summand, including its weight derivative.
        let (term, gate) = match call(cell) {
            Some((BuiltinId::Ifelse, &[cond, yes, no], _))
                if matches!(m.node(no),Node::Lit(Scalar::Real(x)) if *x == f64::NEG_INFINITY)
                    || matches!(call(no),Some((BuiltinId::Neg,&[inf],false)) if m.const_ref(inf)==Some(ConstRef::Builtin(BuiltinId::Inf))) =>
            {
                (yes, Some(cond))
            }
            _ => (cell, None),
        };
        let mut add = |argument, numerator, weighted| {
            partials.push(Partial {
                argument,
                numerator,
                weighted,
                gate,
            })
        };
        if let Some(w) = log_arg(term) {
            weighted = true;
            add(w, None, None);
        } else if let Some((BuiltinId::Add, &[a, b], _)) = call(term)
            && (log_arg(a).is_some() || log_arg(b).is_some())
        {
            weighted = true;
            for (factor, other) in [(a, b), (b, a)] {
                if let Some(w) = log_arg(factor) {
                    add(w, Some(other), Some((cell, factor)));
                } else {
                    add(factor, Some(term), None);
                }
            }
        } else {
            add(term, Some(term), None);
        }
    }
    weighted.then_some(partials)
}

impl WeightedSum {
    pub(super) fn read(m: &Module, query: &Boundary, node: NodeId) -> Option<Self> {
        // Never look through a selected input, even if its definition is known.
        let resolve = |id| match query.key(m, id).ok()? {
            Key::Node(id) => Some(id),
            _ => None,
        };
        let (terms, layout, partials) =
            if let Some(cells) = callbacks::mapped_vector(m, node, Some(BuiltinId::Logsumexp)) {
                (
                    node,
                    Layout::Rows(cells.to_vec()),
                    partials(m, cells, resolve)?,
                )
            } else {
                let [terms] = *graph::expect_call(m, node, BuiltinId::Logsumexp)?.args else {
                    return None;
                };
                let [_] = tensor::real_shape(m, terms)? else {
                    return None;
                };
                let (cells, layout) = match pointwise_call(m, resolve(terms)?)? {
                    (BuiltinId::Vector, cells, false) => (cells, Layout::Scalars),
                    _ => (std::slice::from_ref(&terms), Layout::Vector),
                };
                (terms, layout, partials(m, cells, resolve)?)
            };
        Some(Self {
            terms,
            layout,
            partials,
        })
    }

    pub(super) fn args(&self) -> Vec<NodeId> {
        self.partials.iter().map(|p| p.argument).collect()
    }

    pub(super) fn prepare<'a>(&'a self, emitter: &mut Emitter) -> Shifted<'a> {
        // Shift the weighted terms together, retaining relative precision
        // even when a large common offset would round away the log total.
        let mut inverse_sum = None;
        let mut pair = None;
        let (shift, total) = if let Layout::Rows(columns) = &self.layout {
            let columns: Vec<_> = columns.iter().map(|&id| emitter.primal(id)).collect();
            let shift = columns
                .iter()
                .copied()
                .reduce(|a, b| tensor::broadcast(&mut emitter.module, BuiltinId::Max, &[a, b]))
                .unwrap();
            let shift = emitter.name_adjoint("_ad_max", shift);
            // Match the primal logaddexp, including its saturation guard,
            // so the forward pass and the partials share the same correction.
            let m = &mut emitter.module;
            let total = if let &[a, b] = columns.as_slice() {
                let saturated = tensor::broadcast(m, BuiltinId::Isinf, &[shift]);
                let zero = real(m, 0.);
                let gap = tensor::broadcast(m, BuiltinId::Sub, &[a, b]);
                let gap = tensor::broadcast(m, BuiltinId::Ifelse, &[saturated, zero, gap]);
                let gap = tensor::broadcast(m, BuiltinId::Abs, &[gap]);
                let gap = tensor::broadcast(m, BuiltinId::Neg, &[gap]);
                let relative = tensor::broadcast(m, BuiltinId::Exp, &[gap]);
                let one = real(m, 1.);
                let sum = tensor::broadcast(m, BuiltinId::Add, &[one, relative]);
                inverse_sum = Some(tensor::broadcast(m, BuiltinId::Divide, &[one, sum]));
                pair = Some(relative);
                tensor::broadcast(m, BuiltinId::Log1p, &[relative])
            } else {
                let zero = real(m, 0.);
                let sum = columns.into_iter().fold(zero, |acc, x| {
                    let gap = tensor::broadcast(m, BuiltinId::Sub, &[x, shift]);
                    let x = tensor::broadcast(m, BuiltinId::Exp, &[gap]);
                    tensor::broadcast(m, BuiltinId::Add, &[acc, x])
                });
                let one = real(m, 1.);
                inverse_sum = Some(tensor::broadcast(m, BuiltinId::Divide, &[one, sum]));
                tensor::broadcast(m, BuiltinId::Log, &[sum])
            };
            (shift, total)
        } else {
            let terms = emitter.primal(self.terms);
            let shift = graph::call(&mut emitter.module, BuiltinId::Maximum, &[terms]);
            let shift = emitter.name_adjoint("_ad_max", shift);
            let shifted = tensor::broadcast(&mut emitter.module, BuiltinId::Sub, &[terms, shift]);
            let total = graph::call(&mut emitter.module, BuiltinId::Logsumexp, &[shifted]);
            (shift, total)
        };
        let total = emitter.name_adjoint("_ad_log_total", total);
        // Share the two-column reduction with the primal. An infinite
        // maximum absorbs the finite log1p correction at either sign.
        if pair.is_some()
            && let Some(&name) = emitter.names.get(&self.terms)
            && let Some(binding) = emitter.module.binding_by_name(name)
        {
            let m = &mut emitter.module;
            let value = tensor::broadcast(m, BuiltinId::Add, &[shift, total]);
            m.set_binding_rhs(binding, value);
        }
        let inverse_sum = inverse_sum.map(|d| emitter.name_adjoint("_ad_inverse_sum", d));
        let pair_slopes = match (&self.layout, inverse_sum, pair) {
            (Layout::Rows(columns), Some(inverse), Some(relative)) => {
                self.pair_slopes(emitter, columns, shift, total, inverse, relative)
            }
            _ => None,
        };
        Shifted {
            inverse_sum,
            pair_slopes,
            pair,
            sum: self,
            shift,
            total,
        }
    }

    // Only the smaller term can have zero weight when the total is
    // finite. Compute its derivative from the log density. For the larger
    // term the normalised mass is already available, even at a tie.
    fn pair_slopes(
        &self,
        emitter: &mut Emitter,
        columns: &[NodeId],
        shift: NodeId,
        total: NodeId,
        inverse: NodeId,
        relative: NodeId,
    ) -> Option<[PairSlope; 2]> {
        let term = |i| {
            let mut entries = self
                .partials
                .iter()
                .filter(|p| p.weighted.is_some_and(|(c, _)| c == columns[i]));
            let p = entries.next()?;
            if entries.next().is_some() || p.gate.is_some() {
                return None;
            }
            Some((p.argument, p.numerator?, p.weighted?.1))
        };
        let (wa, la, _) = term(0)?;
        let (wb, lb, log_wb) = term(1)?;
        let [a, b, wa, wb, la, lb, log_wb] =
            [columns[0], columns[1], wa, wb, la, lb, log_wb].map(|id| emitter.primal(id));
        let m = &mut emitter.module;
        let call = tensor::broadcast;
        let first = call(m, BuiltinId::Ge, &[a, b]);
        let weight = call(m, BuiltinId::Ifelse, &[first, wa, wb]);
        let peak = call(m, BuiltinId::Divide, &[inverse, weight]);
        let other = call(m, BuiltinId::Ifelse, &[first, lb, la]);
        let gap = call(m, BuiltinId::Sub, &[other, shift]);
        // At a tie recover the second residual exactly even when
        // the common log density dwarfs the log weight.
        let difference = call(m, BuiltinId::Sub, &[a, b]);
        let tied = call(m, BuiltinId::Iszero, &[difference]);
        let residual = call(m, BuiltinId::Neg, &[log_wb]);
        let gap = call(m, BuiltinId::Ifelse, &[tied, residual, gap]);
        let ratio = call(m, BuiltinId::Sub, &[gap, total]);
        let tail = call(m, BuiltinId::Exp, &[ratio]);
        let s1 = call(m, BuiltinId::Ifelse, &[first, peak, tail]);
        let s2 = call(m, BuiltinId::Ifelse, &[first, tail, peak]);
        // The same comparison selects the normalized component masses.
        let small = call(m, BuiltinId::Mul, &[relative, inverse]);
        let d1 = call(m, BuiltinId::Ifelse, &[first, inverse, small]);
        let d2 = call(m, BuiltinId::Ifelse, &[first, small, inverse]);
        Some([
            PairSlope {
                cell: columns[0],
                weight: s1,
                density: d1,
            },
            PairSlope {
                cell: columns[1],
                weight: s2,
                density: d2,
            },
        ])
    }
}

struct PairSlope {
    cell: NodeId,
    weight: NodeId,
    density: NodeId,
}

pub(super) struct Shifted<'a> {
    pair_slopes: Option<[PairSlope; 2]>,
    sum: &'a WeightedSum,
    inverse_sum: Option<NodeId>,
    pair: Option<NodeId>,
    shift: NodeId,
    total: NodeId,
}

impl Shifted<'_> {
    // Reduce shared scalar partials together so the backend reads the common
    // normalizer once instead of fusing a copy into each scalar reduction.
    pub(super) fn pullback_rows(
        &self,
        emitter: &mut Emitter,
        plan: &crate::Plan<'_>,
        step: &crate::Step<'_>,
        bar: NodeId,
        contributions: &mut crate::Contributions,
    ) -> Result<bool, Error> {
        if !matches!(self.sum.layout, Layout::Rows(_))
            || !matches!(tensor::real_shape(plan.module, step.node), Some([_]))
        {
            return Ok(false);
        }
        let mut active = Vec::new();
        for (i, target) in step.targets.iter().enumerate() {
            if let Some(key) = target.filter(|key| plan.activity[key]) {
                if tensor::real_shape(plan.module, step.args[i]) != Some(&[]) {
                    return Ok(false);
                }
                active.push((i, key));
            }
        }
        if active.len() <= 2 {
            return Ok(false);
        }
        let columns = active
            .iter()
            .map(|&(i, _)| self.product(emitter, i, bar, false))
            .collect::<Result<Vec<_>, _>>()?;
        let m = &mut emitter.module;
        let rows = graph::call(m, BuiltinId::Vector, &columns);
        let matrix = graph::call(m, BuiltinId::Rowstack, &[rows]);
        let totals = tensor::reduce_rows(m, BuiltinId::Sum, matrix);
        let totals = emitter.name_adjoint("_ad_weight_totals", totals);
        for (i, (_, key)) in active.into_iter().enumerate() {
            let index = tensor::int(&mut emitter.module, i as i64 + 1);
            let total = graph::call(&mut emitter.module, BuiltinId::Get, &[totals, index]);
            contributions
                .entry(key)
                .or_default()
                .push(crate::record::Cotangent::Whole(total));
        }
        Ok(true)
    }

    pub(super) fn product(
        &self,
        emitter: &mut Emitter,
        slot: usize,
        seed: NodeId,
        forward: bool,
    ) -> Result<NodeId, Error> {
        let p = &self.sum.partials[slot];
        if let Some(pair) = &self.pair_slopes
            && let Some(cell) = p.weighted.map(|(cell, _)| cell).or(p.numerator)
            && let Some(partial) = pair.iter().find(|entry| entry.cell == cell)
        {
            let slope = if p.weighted.is_some() {
                partial.weight
            } else {
                partial.density
            };
            return Ok(tensor::broadcast(
                &mut emitter.module,
                BuiltinId::Mul,
                &[slope, seed],
            ));
        }
        let call = if !matches!(self.sum.layout, Layout::Scalars) {
            tensor::broadcast
        } else {
            graph::call
        };
        let log = match p.numerator {
            Some(id) => emitter.primal(id),
            None => real(&mut emitter.module, 0.),
        };
        let weighted = p
            .weighted
            .map(|(cell, weight)| (emitter.primal(cell), emitter.primal(weight)));
        let m = &mut emitter.module;
        let mut shifted = call(m, BuiltinId::Sub, &[log, self.shift]);
        if let Some((cell, weight)) = weighted {
            // At the maximum, l_i - (log(w_i) + l_i) is exactly -log(w_i).
            // Subtracting the large, rounded log densities loses that residual.
            let gap = call(m, BuiltinId::Sub, &[cell, self.shift]);
            let largest = call(m, BuiltinId::Iszero, &[gap]);
            let residual = call(m, BuiltinId::Neg, &[weight]);
            shifted = call(m, BuiltinId::Ifelse, &[largest, residual, shifted]);
        }
        // A log-density partial uses the shifted exponential already
        // present in the forward row. A weight partial instead needs
        // the unweighted numerator, including when its weight is zero.
        let mut slope = if let Some(inverse) = self.inverse_sum
            && weighted.is_none()
            && p.numerator.is_some()
        {
            let exp = if let Some(relative) = self.pair {
                let one = real(m, 1.);
                let largest = call(m, BuiltinId::Iszero, &[shifted]);
                call(m, BuiltinId::Ifelse, &[largest, one, relative])
            } else {
                call(m, BuiltinId::Exp, &[shifted])
            };
            call(m, BuiltinId::Mul, &[exp, inverse])
        } else {
            let ratio = call(m, BuiltinId::Sub, &[shifted, self.total]);
            call(m, BuiltinId::Exp, &[ratio])
        };
        if let Some(cond) = p.gate {
            let zero = real(m, 0.);
            slope = call(m, BuiltinId::Ifelse, &[cond, slope, zero]);
        }
        let mut product = call(m, BuiltinId::Mul, &[slope, seed]);
        if !matches!(self.sum.layout, Layout::Vector) {
            return Ok(product);
        }
        let terms = self.sum.terms;
        if p.numerator.and_then(|id| tensor::numeric_shape(m, id)) != tensor::real_shape(m, terms) {
            product = tensor::expand_like(emitter, product, terms)?;
        }
        if forward {
            Ok(graph::call(&mut emitter.module, BuiltinId::Sum, &[product]))
        } else {
            tensor::sum_to_shape(emitter, product, terms, p.argument)
        }
    }
}
