//! Real-coordinate derivatives of complex eigenvalue and eigenvector projections.

use flatppl_core::BuiltinId;
use flatppl_core::graph;

use super::factorization::{field, guarded};
use super::spectrum::{phase_separated, strict_extreme_mask};
use super::*;
use crate::{Boundary, Key};

pub(crate) fn is_eigen_projection(op: &str) -> bool {
    matches!(
        op,
        "eigen real values" | "eigen imag values" | "eigen real vectors" | "eigen imag vectors"
    )
}

pub(crate) fn eigen_projection(
    m: &Module,
    query: &Boundary,
    broadcast: Option<(Option<BuiltinId>, &[NodeId])>,
) -> Option<(&'static str, Vec<NodeId>)> {
    let (part, [projected]) = broadcast? else {
        return None;
    };
    let Key::Node(projection) = query.key(m, *projected).ok()? else {
        return None;
    };
    let projection = graph::expect_call(m, projection, BuiltinId::Get)?;
    let [factors, key] = *projection.args.as_ref() else {
        return None;
    };
    let Node::Lit(Scalar::Str(name)) = m.node(key) else {
        return None;
    };
    let op = match (part, name.as_ref()) {
        (Some(BuiltinId::Real), "values") => "eigen real values",
        (Some(BuiltinId::Imag), "values") => "eigen imag values",
        (Some(BuiltinId::Real), "vectors") => "eigen real vectors",
        (Some(BuiltinId::Imag), "vectors") => "eigen imag vectors",
        _ => return None,
    };
    let Key::Node(factors) = query.key(m, factors).ok()? else {
        return None;
    };
    let Node::Call(call) = m.node(factors) else {
        return None;
    };
    let CallHead::User(callee) = call.head else {
        return None;
    };
    if flatppl_core::graph::callee_member(m, callee) != Some(EIGEN) {
        return None;
    }
    let [a] = *call.args.as_ref() else {
        return None;
    };
    math::square_size(m, a)?;
    Some((op, vec![a, factors]))
}

pub(super) fn check_types(module: &Module, step: &Step<'_>) -> Result<(), Error> {
    if tensor::real_shape(module, step.node).is_some() {
        Ok(())
    } else {
        Err(Error::new(
            Some(step.node),
            "eigen projection AD needs a fixed real vector or matrix",
        ))
    }
}

fn separation(m: &mut Module, values: NodeId, n: i64) -> (NodeId, NodeId, NodeId) {
    let axis = indices(m, 1, n);
    let row_indices = column(m, axis);
    let col_indices = transpose(m, row_indices);
    let diagonal = tensor::broadcast(m, BuiltinId::Equal, &[row_indices, col_indices]);
    let row_values = column(m, values);
    let col_values = transpose(m, row_values);
    let gap = tensor::broadcast(m, BuiltinId::Sub, &[col_values, row_values]);
    let modulus = tensor::broadcast(m, BuiltinId::Abs, &[gap]);
    let zero = real(m, 0.0);
    let distinct = tensor::broadcast(m, BuiltinId::Lt, &[zero, modulus]);
    let allowed = tensor::broadcast(m, BuiltinId::Lor, &[diagonal, distinct]);
    let simple = graph::call(m, BuiltinId::Lall, &[allowed]);
    let one = real(m, 1.0);
    let safe_gap = tensor::broadcast(m, BuiltinId::Ifelse, &[diagonal, one, gap]);
    (diagonal, safe_gap, simple)
}

pub(crate) fn projection_part(
    emitter: &mut Emitter,
    step: &Step<'_>,
    bar: NodeId,
    forward: bool,
) -> Option<NodeId> {
    let [a, factors] = *step.args.as_slice() else {
        return None;
    };
    let n = math::square_size(&emitter.module, a)?;
    let factors = emitter.primal(factors);
    let m = &mut emitter.module;
    let values = field(m, factors, "values");
    let v = field(m, factors, "vectors");
    let (diagonal, gaps, simple) = separation(m, values, n);
    let inv = graph::call(m, BuiltinId::Inv, &[v]);
    let imaginary = matches!(step.op, "eigen imag values" | "eigen imag vectors");
    if matches!(step.op, "eigen real vectors" | "eigen imag vectors") {
        let pair = Eigenbasis {
            vectors: v,
            inverse: inv,
            diagonal,
            gaps,
            simple,
            size: n,
        };
        return Some(pair.vector_part(m, bar, imaginary, forward));
    }
    let value = if forward {
        let x = product(m, inv, bar);
        let x = product(m, x, v);
        graph::call(m, BuiltinId::Diag, &[x])
    } else {
        // For a real perturbation the real/imag projection commutes with
        // the bilinear trace pairing without conjugating the eigenbasis.
        let weights = graph::call(m, BuiltinId::Diagmat, &[bar]);
        let x = product(m, v, weights);
        let x = product(m, x, inv);
        transpose(m, x)
    };
    let part = if imaginary {
        BuiltinId::Imag
    } else {
        BuiltinId::Real
    };
    let value = tensor::broadcast(m, part, &[value]);
    Some(guarded(m, value, simple))
}

struct Eigenbasis {
    vectors: NodeId,
    inverse: NodeId,
    diagonal: NodeId,
    gaps: NodeId,
    simple: NodeId,
    size: i64,
}

struct PhaseChart {
    weights: NodeId,
    pivot: NodeId,
    valid: NodeId,
}

fn row(m: &mut Module, value: NodeId) -> NodeId {
    let value = column(m, value);
    transpose(m, value)
}

impl PhaseChart {
    fn new(m: &mut Module, v: NodeId, n: i64) -> Self {
        let magnitude = tensor::broadcast(m, BuiltinId::Abs, &[v]);
        let real_vectors = tensor::broadcast(m, BuiltinId::Real, &[v]);
        let all = m.intern("all");
        let all = m.alloc(Node::Const(all));
        let zero = real(m, 0.0);
        let one = real(m, 1.0);
        let mut columns = Vec::new();
        let mut pivots = Vec::new();
        let mut regular = Vec::new();
        for j in 1..=n {
            let j = tensor::int(m, j);
            let mag = graph::call(m, BuiltinId::Get, &[magnitude, all, j]);
            let at = strict_extreme_mask(m, mag, n, true);
            regular.push(phase_separated(m, mag));
            let weights = tensor::broadcast(m, BuiltinId::Ifelse, &[at, one, zero]);
            let re = graph::call(m, BuiltinId::Get, &[real_vectors, all, j]);
            pivots.push(math::dot(m, weights, re));
            columns.push(weights);
        }
        let columns = graph::call(m, BuiltinId::Vector, &columns);
        let weights = graph::call(m, BuiltinId::Colstack, &[columns]);
        let pivot = graph::call(m, BuiltinId::Vector, &pivots);
        let regular = graph::call(m, BuiltinId::Vector, &regular);
        let valid = graph::call(m, BuiltinId::Lall, &[regular]);
        Self {
            weights,
            pivot,
            valid,
        }
    }

    fn phase_rate(&self, m: &mut Module, value: NodeId, n: i64) -> NodeId {
        let im = tensor::broadcast(m, BuiltinId::Imag, &[value]);
        let all = m.intern("all");
        let all = m.alloc(Node::Const(all));
        let coordinates: Vec<_> = (1..=n)
            .map(|j| {
                let j = tensor::int(m, j);
                let im = graph::call(m, BuiltinId::Get, &[im, all, j]);
                let weights = graph::call(m, BuiltinId::Get, &[self.weights, all, j]);
                math::dot(m, im, weights)
            })
            .collect();
        let coordinates = graph::call(m, BuiltinId::Vector, &coordinates);
        tensor::broadcast(m, BuiltinId::Divide, &[coordinates, self.pivot])
    }
}

impl Eigenbasis {
    fn offdiag(&self, m: &mut Module, input: NodeId, reverse: bool) -> NodeId {
        let gaps = if reverse {
            tensor::broadcast(m, BuiltinId::Conj, &[self.gaps])
        } else {
            self.gaps
        };
        let divided = tensor::broadcast(m, BuiltinId::Divide, &[input, gaps]);
        let zero = real(m, 0.0);
        tensor::broadcast(m, BuiltinId::Ifelse, &[self.diagonal, zero, divided])
    }

    fn vector_part(&self, m: &mut Module, bar: NodeId, imaginary: bool, forward: bool) -> NodeId {
        let v = self.vectors;
        let vh = graph::call(m, BuiltinId::Adjoint, &[v]);
        let phase = PhaseChart::new(m, v, self.size);
        let valid = graph::call(m, BuiltinId::Land, &[self.simple, phase.valid]);
        let real_dot = |m: &mut Module, x| {
            let inner = product(m, vh, x);
            graph::call(m, BuiltinId::Diag, &[inner])
        };
        if forward {
            let transformed = product(m, self.inverse, bar);
            let transformed = product(m, transformed, v);
            let rates = self.offdiag(m, transformed, false);
            let raw = product(m, v, rates);
            // Remove the parallel component required by unit norm and the
            // imaginary component at the positive-real phase pivot.
            let along = real_dot(m, raw);
            let norm = tensor::broadcast(m, BuiltinId::Real, &[along]);
            let theta = phase.phase_rate(m, raw, self.size);
            let scale = tensor::broadcast(m, BuiltinId::Complex, &[norm, theta]);
            let scale = row(m, scale);
            let correction = tensor::broadcast(m, BuiltinId::Mul, &[v, scale]);
            let tangent = graph::call(m, BuiltinId::Sub, &[raw, correction]);
            let part = if imaginary {
                BuiltinId::Imag
            } else {
                BuiltinId::Real
            };
            let tangent = tensor::broadcast(m, part, &[tangent]);
            return guarded(m, tangent, valid);
        }
        let zero = real(m, 0.0);
        let bar = if imaginary {
            tensor::broadcast(m, BuiltinId::Complex, &[zero, bar])
        } else {
            bar
        };
        let inner = real_dot(m, bar);
        let norm = tensor::broadcast(m, BuiltinId::Real, &[inner]);
        let norm = row(m, norm);
        let norm_part = tensor::broadcast(m, BuiltinId::Mul, &[v, norm]);
        let im = tensor::broadcast(m, BuiltinId::Imag, &[inner]);
        let theta = tensor::broadcast(m, BuiltinId::Divide, &[im, phase.pivot]);
        let theta = row(m, theta);
        let phase_part = tensor::broadcast(m, BuiltinId::Mul, &[phase.weights, theta]);
        let phase_part = tensor::broadcast(m, BuiltinId::Complex, &[zero, phase_part]);
        let raw = graph::call(m, BuiltinId::Sub, &[bar, norm_part]);
        let raw = graph::call(m, BuiltinId::Sub, &[raw, phase_part]);
        let rates = product(m, vh, raw);
        let rates = self.offdiag(m, rates, true);
        let inverse_h = graph::call(m, BuiltinId::Adjoint, &[self.inverse]);
        let result = product(m, inverse_h, rates);
        let result = product(m, result, vh);
        let result = tensor::broadcast(m, BuiltinId::Real, &[result]);
        guarded(m, result, valid)
    }
}
