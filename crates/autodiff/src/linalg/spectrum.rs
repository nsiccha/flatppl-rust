//! Local real spectral derivatives at a simple spectrum.

use super::factorization::{field, guarded};
use super::*;
use flatppl_core::BuiltinId;
use flatppl_core::graph;

pub(super) fn check_types(module: &Module, step: &Step<'_>) -> Result<(), Error> {
    if let [input] = step.args.as_slice()
        && math::square_size(module, *input).is_some()
        && module
            .type_of(step.node)
            .is_some_and(record::is_differentiable)
    {
        return Ok(());
    }
    Err(Error::new(
        Some(step.node),
        format!(
            "`{}` AD needs a fixed real square matrix and a real result",
            step.op
        ),
    ))
}

fn nonzero(m: &mut Module, value: NodeId) -> NodeId {
    let zero = tensor::broadcast(m, BuiltinId::Iszero, &[value]);
    tensor::broadcast(m, BuiltinId::Lnot, &[zero])
}

fn spectral_gaps(m: &mut Module, values: NodeId, n: i64) -> (NodeId, NodeId, NodeId) {
    let idx = indices(m, 1, n);
    let row_idx = column(m, idx);
    let col_idx = transpose(m, row_idx);
    let diag = tensor::broadcast(m, BuiltinId::Equal, &[row_idx, col_idx]);
    let row_values = column(m, values);
    let col_values = transpose(m, row_values);
    let diffs = tensor::broadcast(m, BuiltinId::Sub, &[col_values, row_values]);
    let one = real(m, 1.0);
    let gaps = tensor::broadcast(m, BuiltinId::Ifelse, &[diag, one, diffs]);
    let distinct = nonzero(m, gaps);
    let simple = graph::call(m, BuiltinId::Lall, &[distinct]);
    (diag, gaps, simple)
}

fn off_diagonal_rates(m: &mut Module, perturbation: NodeId, diag: NodeId, gaps: NodeId) -> NodeId {
    let raw = tensor::broadcast(m, BuiltinId::Divide, &[perturbation, gaps]);
    let zero = real(m, 0.0);
    tensor::broadcast(m, BuiltinId::Ifelse, &[diag, zero, raw])
}

// Compare each candidate directly with its other lanes. A reduction
// followed by exact scalar equality can recompute a lane at a different
// precision on CPU and fail to select it.
pub(super) fn strict_extreme_mask(m: &mut Module, values: NodeId, n: i64, maximum: bool) -> NodeId {
    let axis = indices(m, 1, n);
    let selectors: Vec<_> = (1..=n)
        .map(|i| {
            let i = tensor::int(m, i);
            let ignore = tensor::broadcast(m, BuiltinId::Equal, &[axis, i]);
            let value = graph::call(m, BuiltinId::Get, &[values, i]);
            let args = if maximum {
                [values, value]
            } else {
                [value, values]
            };
            let wins = tensor::broadcast(m, BuiltinId::Lt, &args);
            let wins = tensor::broadcast(m, BuiltinId::Lor, &[ignore, wins]);
            graph::call(m, BuiltinId::Lall, &[wins])
        })
        .collect();
    graph::call(m, BuiltinId::Vector, &selectors)
}

// Leave a guard band for both backend precisions. A true tie can be
// emitted as unequal magnitudes by the numerical eigensolver.
pub(super) fn phase_separated(m: &mut Module, magnitudes: NodeId) -> NodeId {
    let maximum = graph::call(m, BuiltinId::Maximum, &[magnitudes]);
    let margin = real(m, 1.0 - 8.0 * f64::from(f32::EPSILON));
    let cutoff = product(m, maximum, margin);
    let contenders = tensor::broadcast(m, BuiltinId::Le, &[cutoff, magnitudes]);
    let zero = tensor::int(m, 0);
    let one = tensor::int(m, 1);
    let counts = tensor::broadcast(m, BuiltinId::Ifelse, &[contenders, one, zero]);
    let count = graph::call(m, BuiltinId::Sum, &[counts]);
    graph::call(m, BuiltinId::Equal, &[count, one])
}

// A tie for the largest coordinate can switch the sign convention.
fn unique_phases(m: &mut Module, vectors: NodeId, n: i64) -> NodeId {
    let all = m.intern("all");
    let all = m.alloc(Node::Const(all));
    let columns: Vec<_> = (1..=n)
        .map(|j| {
            let j = tensor::int(m, j);
            let vector = graph::call(m, BuiltinId::Get, &[vectors, all, j]);
            let magnitudes = tensor::broadcast(m, BuiltinId::Abs, &[vector]);
            phase_separated(m, magnitudes)
        })
        .collect();
    let columns = graph::call(m, BuiltinId::Vector, &columns);
    graph::call(m, BuiltinId::Lall, &[columns])
}

pub(crate) fn spectrum_part(
    emitter: &mut Emitter,
    step: &Step<'_>,
    bar: NodeId,
    forward: bool,
) -> Option<NodeId> {
    let [a] = *step.args.as_slice() else {
        return None;
    };
    let n = math::square_size(&emitter.module, a)?;
    let callee = callee(&emitter.module, step.node)?;
    let a = emitter.primal(a);
    let m = &mut emitter.module;
    if matches!(step.op, "eigmax" | "eigmin") {
        let eigen = member(m, callee, EIGEN)?;
        let factors = user_call(m, eigen, &[a]);
        return Some(extremum_part(
            m,
            factors,
            bar,
            n,
            step.op == "eigmax",
            forward,
        ));
    }
    let eigh = member(m, callee, EIGH)?;
    let factors = user_call(m, eigh, &[a]);
    Some(hermitian_part(
        m,
        factors,
        bar,
        n,
        step.op == "eigh",
        forward,
    ))
}

fn hermitian_part(
    m: &mut Module,
    factors: NodeId,
    bar: NodeId,
    n: i64,
    with_vectors: bool,
    forward: bool,
) -> NodeId {
    let values = field(m, factors, "values");
    let vectors = field(m, factors, "vectors");
    let vt = transpose(m, vectors);
    let (diag, gaps, simple) = spectral_gaps(m, values, n);
    if forward {
        let bar = math::symmetric(m, bar);
        let transformed = product(m, vt, bar);
        let transformed = product(m, transformed, vectors);
        let values = graph::call(m, BuiltinId::Diag, &[transformed]);
        let values = guarded(m, values, simple);
        if !with_vectors {
            return values;
        }
        // Off-diagonal rates are (V^T dA V)_ij / (lambda_j - lambda_i).
        let rates = off_diagonal_rates(m, transformed, diag, gaps);
        let dv = product(m, vectors, rates);
        let phase = unique_phases(m, vectors, n);
        let valid = graph::call(m, BuiltinId::Land, &[simple, phase]);
        let dv = guarded(m, dv, valid);
        let values_name = m.intern("values");
        let vectors_name = m.intern("vectors");
        return record::build_named(
            m,
            BuiltinId::Record,
            &[(values_name, values), (vectors_name, dv)],
        );
    }
    let values_bar = if with_vectors {
        field(m, bar, "values")
    } else {
        bar
    };
    let diagonal = graph::call(m, BuiltinId::Diagmat, &[values_bar]);
    let (weights, valid) = if with_vectors {
        let vectors_bar = field(m, bar, "vectors");
        let transformed = product(m, vt, vectors_bar);
        let rates = off_diagonal_rates(m, transformed, diag, gaps);
        let weights = graph::call(m, BuiltinId::Add, &[diagonal, rates]);
        let inactive = tensor::broadcast(m, BuiltinId::Iszero, &[vectors_bar]);
        let inactive = graph::call(m, BuiltinId::Lall, &[inactive]);
        let phase = unique_phases(m, vectors, n);
        let phase = graph::call(m, BuiltinId::Lor, &[inactive, phase]);
        (weights, graph::call(m, BuiltinId::Land, &[simple, phase]))
    } else {
        (diagonal, simple)
    };
    let result = product(m, vectors, weights);
    let result = product(m, result, vt);
    let result = math::symmetric(m, result);
    guarded(m, result, valid)
}

fn extremum_part(
    m: &mut Module,
    factors: NodeId,
    bar: NodeId,
    n: i64,
    maximum: bool,
    forward: bool,
) -> NodeId {
    let complex_values = field(m, factors, "values");
    let complex_vectors = field(m, factors, "vectors");
    let values = tensor::broadcast(m, BuiltinId::Real, &[complex_values]);
    let vectors = tensor::broadcast(m, BuiltinId::Real, &[complex_vectors]);
    let inverse = graph::call(m, BuiltinId::Inv, &[vectors]);
    let imag_values = tensor::broadcast(m, BuiltinId::Imag, &[complex_values]);
    let imag_vectors = tensor::broadcast(m, BuiltinId::Imag, &[complex_vectors]);
    let real_values = tensor::broadcast(m, BuiltinId::Iszero, &[imag_values]);
    let real_values = graph::call(m, BuiltinId::Lall, &[real_values]);
    let real_vectors = tensor::broadcast(m, BuiltinId::Iszero, &[imag_vectors]);
    let real_vectors = graph::call(m, BuiltinId::Lall, &[real_vectors]);
    let real_spectrum = graph::call(m, BuiltinId::Land, &[real_values, real_vectors]);
    let (_, _, simple) = spectral_gaps(m, values, n);
    let valid = graph::call(m, BuiltinId::Land, &[real_spectrum, simple]);
    let selected = strict_extreme_mask(m, values, n, maximum);
    let has_selection = graph::call(m, BuiltinId::Lany, &[selected]);
    let valid = graph::call(m, BuiltinId::Land, &[valid, has_selection]);
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let selector = tensor::broadcast(m, BuiltinId::Ifelse, &[selected, one, zero]);
    // V^-1 dA V yields the rates of simple eigenvalues on its diagonal.
    let result = if forward {
        let transformed = product(m, inverse, bar);
        let transformed = product(m, transformed, vectors);
        let rates = graph::call(m, BuiltinId::Diag, &[transformed]);
        math::dot(m, rates, selector)
    } else {
        let weights = product(m, bar, selector);
        let diagonal = graph::call(m, BuiltinId::Diagmat, &[weights]);
        let pullback = product(m, vectors, diagonal);
        let pullback = product(m, pullback, inverse);
        transpose(m, pullback)
    };
    guarded(m, result, valid)
}
