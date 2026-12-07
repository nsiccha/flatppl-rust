//! Normalizer moments for the kernel u^(a-1) exp(c u), 0 < u < 1.

use super::{Graph, NodeId, callbacks, graph, real, special_call, tensor};
use crate::gamma_shape;
use flatppl_core::BuiltinId as B;
use flatppl_core::member::members::SpecialFunctions as S;

pub(super) fn normalizer_moment(
    g: &mut Graph<'_>,
    c: NodeId,
    power: NodeId,
    slot: usize,
) -> (NodeId, NodeId) {
    let zero = real(g.module, 0.0);
    let one = real(g.module, 1.0);
    let a = op!(g, B::Add, power, one);
    // The leading fraction denominator contains a+c. Switch before it
    // approaches zero, but use the fraction while the Gamma CDFs are tiny.
    let half = real(g.module, 0.5);
    let four = real(g.module, 4.0);
    let width = op!(g, B::Mul, four, op!(g, B::Sqrt, a));
    let cutoff = op!(
        g,
        B::Min,
        op!(g, B::Sub, width, a),
        op!(g, B::Neg, op!(g, B::Mul, half, a))
    );
    let endpoint = op!(g, B::Ge, c, cutoff);
    let c_endpoint = op!(g, B::Ifelse, endpoint, c, zero);
    let direct = endpoint_moment(g, a, c_endpoint, slot);

    // At negative slope -b, the normalizer is Gamma(a) P(a,b) / b^a.
    let b = op!(g, B::Ifelse, endpoint, one, op!(g, B::Neg, c));
    let a = op!(g, B::Ifelse, endpoint, one, a);
    let log_p = special_call(g.module, S::LogGammainc, vec![a, b], false);
    let gamma = if slot == 1 {
        let next = op!(g, B::Add, a, one);
        let log_next = special_call(g.module, S::LogGammainc, vec![next, b], false);
        let ratio = op!(g, B::Exp, op!(g, B::Sub, log_next, log_p));
        op!(g, B::Mul, op!(g, B::Divide, a, b), ratio)
    } else {
        let psi = special_call(g.module, S::Digamma, vec![a], false);
        let score =
            gamma_shape::scalar_contribution(g.module, "log_gammainc", a, b, one, Some(log_p));
        let log_scale = op!(g, B::Sub, op!(g, B::Log, b), psi);
        op!(g, B::Sub, log_scale, score)
    };
    (endpoint, op!(g, B::Ifelse, endpoint, direct, gamma))
}

// Write H(a,c) for the integral of the kernel and D(a) = exp(c)/H(a,c).
// For c >= 0, 1/D(a) = E[1/(a+N)], N ~ Poisson(c). Its Charlier
// continued fraction (DLMF 18.22) has denominators
// D_j = a+c+j - (j+1)c/D_{j+1} and extends to negative c.
// With Δ = D(a+1)-D(a), E[1-u] = Δ/(D+Δ) and -E[log u] = D'(a)/D(a).
fn endpoint_moment(g: &mut Graph<'_>, a: NodeId, c: NodeId, slot: usize) -> NodeId {
    const DEPTH: i64 = 64;
    let m = &mut *g.module;
    let mut entries = Vec::new();
    let state = callbacks::callback_input(m, "argus_state", &mut entries);
    let k = callbacks::callback_input(m, "argus_index", &mut entries);
    let fixed = callbacks::callback_input(m, "argus_parameters", &mut entries);
    let one = tensor::int(m, 1);
    let two = tensor::int(m, 2);
    let depth = tensor::int(m, DEPTH);
    let denominator = graph::call(m, B::Get, &[state, one]);
    let change = graph::call(m, B::Get, &[state, two]);
    let offset = graph::call(m, B::Get, &[fixed, one]);
    let slope = graph::call(m, B::Get, &[fixed, two]);
    let j = graph::call(m, B::Sub, &[depth, k]);
    let next = graph::call(m, B::Add, &[j, one]);
    let ratio = graph::call(m, B::Divide, &[slope, denominator]);
    let coefficient = graph::call(m, B::Mul, &[next, ratio]);
    let shifted = if slot == 1 {
        graph::call(m, B::Add, &[denominator, change])
    } else {
        denominator
    };
    let ratio = graph::call(m, B::Divide, &[change, shifted]);
    let correction = graph::call(m, B::Mul, &[coefficient, ratio]);
    let change = graph::call(m, B::Add, &[one, correction]);
    let diagonal = graph::call(m, B::Add, &[offset, j]);
    let denominator = graph::call(m, B::Sub, &[diagonal, coefficient]);
    let step = graph::call(m, B::Vector, &[denominator, change]);
    let step = callbacks::reify(m, step, entries);

    let offset = graph::call(m, B::Add, &[a, c]);
    let fixed = graph::call(m, B::Vector, &[offset, c]);
    let terminal = graph::call(m, B::Add, &[offset, depth]);
    let initial = graph::call(m, B::Vector, &[terminal, one]);
    let zeros = graph::call(m, B::Zeros, &[depth]);
    let indices = graph::call(m, B::Indicesof, &[zeros]);
    let states = graph::call(m, B::Scan, &[step, initial, indices, fixed]);
    let last = graph::call(m, B::Get, &[states, depth]);
    let d = graph::call(m, B::Get, &[last, one]);
    let change = graph::call(m, B::Get, &[last, two]);
    let denominator = if slot == 1 {
        graph::call(m, B::Add, &[d, change])
    } else {
        d
    };
    graph::call(m, B::Divide, &[change, denominator])
}
