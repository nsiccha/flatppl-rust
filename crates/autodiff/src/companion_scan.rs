//! Products of a companion-matrix recurrence. Each step shifts the state left
//! and appends the current input times a fixed linear functional of the state.

use std::collections::HashMap;

use flatppl_core::BuiltinId;
use flatppl_core::graph::{build_record, call};
use flatppl_core::{Module, Node, NodeId, Ref, Symbol};

use crate::affine_scan::{function_of, lag, placeholder};
use crate::vector_scan::{field, positional, row};
use crate::{Emitter, Error, Key, Step, real, tensor};

pub(super) const OP: &str = "companion scan";

pub(super) use flatppl_optimise::companion_scan_operands as operands;

fn previous_states(emitter: &mut Emitter, step: &Step<'_>, steps: u32) -> NodeId {
    let initial = emitter.primal(step.args[0]);
    let trajectory = emitter.primal(step.node);
    let previous = lag(&mut emitter.module, initial, trajectory, steps);
    let matrix = call(&mut emitter.module, BuiltinId::Rowstack, &[previous]);
    emitter.primal(matrix)
}

fn inputs(m: &mut Module) -> ([(Symbol, Ref); 3], [NodeId; 3]) {
    let formals = ["carry", "time", "params"].map(|name| placeholder(m, name));
    let nodes = formals.map(|(_, r)| m.alloc(Node::Ref(r)));
    (formals, nodes)
}

fn indices(m: &mut Module, n: u32) -> NodeId {
    let n = tensor::int(m, i64::from(n));
    let zeros = call(m, BuiltinId::Zeros, &[n]);
    call(m, BuiltinId::Indicesof, &[zeros])
}

pub(super) fn pullback(
    emitter: &mut Emitter,
    step: &Step<'_>,
    bar: NodeId,
) -> Result<[NodeId; 3], Error> {
    let (steps, width) = tensor::nested_vector(&emitter.module, step.node)
        .ok_or_else(|| Error::new(Some(step.node), "expected fixed-width scan states"))?;
    let previous = previous_states(emitter, step, steps);
    let items = emitter.primal(step.args[1]);
    let weights = emitter.primal(step.args[2]);
    let bar = tensor::restack(emitter, bar, false);
    let m = &mut emitter.module;
    // At time t, add the cotangent from this output to the one from the next
    // step. Transposing the shift pads at the left. Only the last component
    // differentiates the input and the weights.
    let (formals, [carry, t, p]) = inputs(m);
    let [state, tail, u, w, bars] =
        ["state", "tail", "sequence", "weights", "bars"].map(|n| m.intern(n));
    let context = build_record(m, &[(u, items), (w, weights), (bars, bar)]);
    let incoming = field(m, p, bars);
    let incoming = row(m, incoming, t);
    let propagated = field(m, carry, state);
    let total = call(m, BuiltinId::Add, &[propagated, incoming]);
    let last = tensor::int(m, i64::from(width));
    let z = call(m, BuiltinId::Get, &[total, last]);
    let zero = real(m, 0.0);
    let first = call(m, BuiltinId::Vector, &[zero]);
    let shifted = if width == 1 {
        first
    } else {
        let kept = indices(m, width - 1);
        let old = call(m, BuiltinId::Get, &[total, kept]);
        call(m, BuiltinId::Cat, &[first, old])
    };
    let u_values = field(m, p, u);
    let u_t = call(m, BuiltinId::Get, &[u_values, t]);
    let scaled = call(m, BuiltinId::Mul, &[u_t, z]);
    let coeff = field(m, p, w);
    let weighted = tensor::broadcast(m, BuiltinId::Mul, &[scaled, coeff]);
    let new_state = call(m, BuiltinId::Add, &[shifted, weighted]);
    let body = build_record(m, &[(state, new_state), (tail, z)]);
    let callback = function_of(m, body, &formals);
    let zeros = call(m, BuiltinId::Zeros, &[last]);
    let start = build_record(m, &[(state, zeros), (tail, zero)]);
    let times = call(m, BuiltinId::Indicesof, &[items]);
    let reversed = call(m, BuiltinId::Reverse, &[times]);
    let backwards = call(m, BuiltinId::Scan, &[callback, start, reversed, context]);
    let backwards = emitter.primal(backwards);
    let m = &mut emitter.module;
    let end = tensor::int(m, i64::from(steps));
    let carried = field(m, backwards, state);
    let initial_bar = call(m, BuiltinId::Get, &[carried, end]);
    let tails = field(m, backwards, tail);
    let tails = call(m, BuiltinId::Reverse, &[tails]);
    let tails = emitter.primal(tails);
    let m = &mut emitter.module;
    let prediction = call(m, BuiltinId::Mul, &[previous, weights]);
    let item_bars = tensor::broadcast(m, BuiltinId::Mul, &[tails, prediction]);
    let scaled = tensor::broadcast(m, BuiltinId::Mul, &[tails, items]);
    let previous_transposed = call(m, BuiltinId::Transpose, &[previous]);
    let weight_bar = call(m, BuiltinId::Mul, &[previous_transposed, scaled]);
    Ok([initial_bar, item_bars, weight_bar])
}

pub(super) fn pushforward(
    emitter: &mut Emitter,
    step: &Step<'_>,
    tangents: &HashMap<Key, NodeId>,
) -> Result<NodeId, Error> {
    let (steps, width) = tensor::nested_vector(&emitter.module, step.node)
        .ok_or_else(|| Error::new(Some(step.node), "expected fixed-width scan states"))?;
    let tangent = |i: usize| step.targets[i].and_then(|k| tangents.get(&k).copied());
    let initial = match tangent(0) {
        Some(node) => node,
        None => emitter.zero_like(step.args[0])?,
    };
    let items = emitter.primal(step.args[1]);
    let weights = emitter.primal(step.args[2]);
    if tangent(1).is_none() && tangent(2).is_none() {
        let function = positional(&emitter.module, step.node, BuiltinId::Scan).unwrap()[0];
        return Ok(call(
            &mut emitter.module,
            BuiltinId::Scan,
            &[function, initial, items, weights],
        ));
    }
    let previous = previous_states(emitter, step, steps);
    let m = &mut emitter.module;
    // The tangent state follows the same shift. Its last component also
    // receives du * (previous · w) and u * (previous · dw) at each step.
    let mut projected = |coeff, multiplier| {
        let projection = call(m, BuiltinId::Mul, &[previous, coeff]);
        tensor::broadcast(m, BuiltinId::Mul, &[projection, multiplier])
    };
    let from_items = tangent(1).map(|du| projected(weights, du));
    let from_weights = tangent(2).map(|dw| projected(dw, items));
    let forcing = match (from_items, from_weights) {
        (Some(a), Some(b)) => call(m, BuiltinId::Add, &[a, b]),
        (Some(term), None) | (None, Some(term)) => term,
        (None, None) => unreachable!("the initial-only product reuses the original scan"),
    };
    let (formals, [carry, t, p]) = inputs(m);
    let [u, w, extra] = ["sequence", "weights", "forcing"].map(|n| m.intern(n));
    let context = build_record(m, &[(u, items), (w, weights), (extra, forcing)]);
    let u = field(m, p, u);
    let u = call(m, BuiltinId::Get, &[u, t]);
    let w = field(m, p, w);
    let prod = tensor::broadcast(m, BuiltinId::Mul, &[carry, w]);
    let inner = call(m, BuiltinId::Sum, &[prod]);
    let scaled = call(m, BuiltinId::Mul, &[u, inner]);
    let extra = field(m, p, extra);
    let extra = call(m, BuiltinId::Get, &[extra, t]);
    let tail = call(m, BuiltinId::Add, &[scaled, extra]);
    let tail = call(m, BuiltinId::Vector, &[tail]);
    let body = if width == 1 {
        tail
    } else {
        let next = indices(m, width - 1);
        let one = tensor::int(m, 1);
        let next = tensor::broadcast(m, BuiltinId::Add, &[next, one]);
        let kept = call(m, BuiltinId::Get, &[carry, next]);
        call(m, BuiltinId::Cat, &[kept, tail])
    };
    let callback = function_of(m, body, &formals);
    let times = call(m, BuiltinId::Indicesof, &[items]);
    Ok(call(
        m,
        BuiltinId::Scan,
        &[callback, initial, times, context],
    ))
}
