use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::{Dim, Module, Node, NodeId};

use crate::{Emitter, Step, contract, real, tensor};

/// Transpose a valid convolution or correlation with respect to one operand.
pub(super) fn window_transpose(
    emitter: &mut Emitter,
    step: &Step<'_>,
    bar: NodeId,
    slot: usize,
) -> Option<NodeId> {
    let &[signal, kernel] = step.args.as_slice() else {
        return None;
    };
    let &[Dim::Static(width)] = tensor::numeric_shape(&emitter.module, kernel)? else {
        return None;
    };
    if width == 0 {
        return emitter.zero_like(*step.args.get(slot)?).ok();
    }
    let conv = step.operator == Some(BuiltinId::Conv);
    if slot == 1 {
        let signal = emitter.primal(signal);
        let corr = graph::call(&mut emitter.module, BuiltinId::Crosscorr, &[signal, bar]);
        return Some(if conv {
            graph::call(&mut emitter.module, BuiltinId::Reverse, &[corr])
        } else {
            corr
        });
    }
    let kernel = emitter.primal(kernel);
    let module = &mut emitter.module;
    let padded = if width == 1 {
        bar
    } else {
        let length = tensor::int(module, i64::from(width - 1));
        let zeros = graph::call(module, BuiltinId::Zeros, &[length]);
        graph::call(module, BuiltinId::Cat, &[zeros, bar, zeros])
    };
    Some(graph::call(
        module,
        if conv {
            BuiltinId::Crosscorr
        } else {
            BuiltinId::Conv
        },
        &[padded, kernel],
    ))
}

fn vector_length(module: &Module, value: NodeId) -> Option<u32> {
    match tensor::numeric_shape(module, value)? {
        [Dim::Static(n)] => Some(*n),
        _ => None,
    }
}

pub(super) fn grid_weight(emitter: &mut Emitter, step: &Step<'_>, slot: usize) -> Option<NodeId> {
    let extra = i64::from(step.operator == Some(BuiltinId::Extlinspace));
    let length = i64::from(vector_length(&emitter.module, step.node)?) - 2 * extra;
    if slot > 1 || length <= 0 {
        return None;
    }
    let module = &mut emitter.module;
    let zero = real(module, 0.0);
    let one = real(module, 1.0);
    let weights = if length == 1 {
        // On the constrained line from == to, both endpoints move together.
        let half = real(module, 0.5);
        graph::call(module, BuiltinId::Vector, &[half])
    } else {
        let count = tensor::int(module, length);
        let (start, end) = if slot == 0 { (one, zero) } else { (zero, one) };
        graph::call(module, BuiltinId::Linspace, &[start, end, count])
    };
    Some(if extra == 1 {
        let end = graph::call(module, BuiltinId::Vector, &[zero]);
        graph::call(module, BuiltinId::Cat, &[end, weights, end])
    } else {
        weights
    })
}

/// Locate both order statistics from the primal quantile in one linear pass
/// over the data. Equal observations share the weight of their rank block.
pub(super) fn order_partial(emitter: &mut Emitter, step: &Step<'_>, slot: usize) -> Option<NodeId> {
    let data = step.args[0];
    let n = tensor::real_shape(&emitter.module, data)?
        .iter()
        .try_fold(1u64, |n, d| {
            if let Dim::Static(k) = d {
                n.checked_mul(u64::from(*k))
            } else {
                None
            }
        })?;
    if n == 0 {
        return None;
    }
    if n == 1 {
        let unit = real(&mut emitter.module, if slot == 0 { 1.0 } else { 0.0 });
        return if slot == 0 {
            tensor::fill_like(emitter, unit, data)
        } else {
            Some(unit)
        };
    }
    let data = emitter.primal(data);
    let q = emitter.primal(step.node);
    let p = if let Some(&p) = step.args.get(1) {
        emitter.primal(p)
    } else {
        real(&mut emitter.module, 0.5)
    };
    let m = &mut emitter.module;
    let one = tensor::int(m, 1);
    let scale = real(m, (n - 1) as f64);
    let last_pair = tensor::int(m, i64::try_from(n - 2).ok()?);
    let position = graph::call(m, BuiltinId::Mul, &[p, scale]);
    let rank = graph::call(m, BuiltinId::Floor, &[position]);
    let lower = graph::call(m, BuiltinId::Min, &[rank, last_pair]);
    let upper = graph::call(m, BuiltinId::Add, &[lower, one]);
    let fraction = graph::call(m, BuiltinId::Sub, &[position, lower]);
    let less = tensor::broadcast(m, BuiltinId::Lt, &[data, q]);
    let greater = tensor::broadcast(m, BuiltinId::Gt, &[data, q]);
    let at_most = tensor::broadcast(m, BuiltinId::Le, &[data, q]);
    let n_less = graph::call(m, BuiltinId::Sum, &[less]);
    let n_at_most = graph::call(m, BuiltinId::Sum, &[at_most]);
    let neg_inf = real(m, f64::NEG_INFINITY);
    let inf = real(m, f64::INFINITY);
    let left = tensor::broadcast(m, BuiltinId::Ifelse, &[less, data, neg_inf]);
    let right = tensor::broadcast(m, BuiltinId::Ifelse, &[greater, data, inf]);
    let left = graph::call(m, BuiltinId::Maximum, &[left]);
    let right = graph::call(m, BuiltinId::Minimum, &[right]);
    let mut value_at = |rank| {
        let before = graph::call(m, BuiltinId::Lt, &[rank, n_less]);
        let within = graph::call(m, BuiltinId::Lt, &[rank, n_at_most]);
        let rest = graph::call(m, BuiltinId::Ifelse, &[within, q, right]);
        graph::call(m, BuiltinId::Ifelse, &[before, left, rest])
    };
    let lo = value_at(lower);
    let hi = value_at(upper);
    if slot == 1 {
        let spacing = graph::call(m, BuiltinId::Sub, &[hi, lo]);
        return Some(graph::call(m, BuiltinId::Mul, &[scale, spacing]));
    }
    let first = graph::call(m, BuiltinId::Sub, &[one, fraction]);
    let mut distribute = |value, weight| {
        let diff = tensor::broadcast(m, BuiltinId::Sub, &[data, value]);
        let matches = tensor::broadcast(m, BuiltinId::Iszero, &[diff]);
        let count = graph::call(m, BuiltinId::Sum, &[matches]);
        let share = graph::call(m, BuiltinId::Divide, &[weight, count]);
        let zero = real(m, 0.0);
        tensor::broadcast(m, BuiltinId::Ifelse, &[matches, share, zero])
    };
    let a = distribute(lo, first);
    let b = distribute(hi, fraction);
    Some(tensor::broadcast(m, BuiltinId::Add, &[a, b]))
}

/// dB/dx is a Bernstein polynomial of degree n-1 in the forward differences
/// of the coefficients. Coefficient derivatives are the binomial basis.
pub(super) fn bernstein(emitter: &mut Emitter, step: &Step<'_>, slope: bool) -> Option<NodeId> {
    let &[coefficients, point] = step.args.as_slice() else {
        return None;
    };
    let n = vector_length(&emitter.module, coefficients)?.checked_sub(1)?;
    let coefficients = emitter.primal(coefficients);
    let x = emitter.primal(point);
    let m = &mut emitter.module;
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    if n == 0 {
        return Some(if slope {
            zero
        } else {
            graph::call(m, BuiltinId::Vector, &[one])
        });
    }
    let count = tensor::int(m, i64::from(n));
    if slope {
        let indices = index_prefix(m, count);
        let one = tensor::int(m, 1);
        let following = tensor::broadcast(m, BuiltinId::Add, &[indices, one]);
        let lo = graph::call(m, BuiltinId::Get, &[coefficients, indices]);
        let hi = graph::call(m, BuiltinId::Get, &[coefficients, following]);
        let delta = tensor::broadcast(m, BuiltinId::Sub, &[hi, lo]);
        let value = graph::call(m, BuiltinId::Bernstein, &[delta, x]);
        return Some(graph::call(m, BuiltinId::Mul, &[count, value]));
    }
    let k = graph::call(m, BuiltinId::Indicesof0, &[coefficients]);
    let r = tensor::broadcast(m, BuiltinId::Sub, &[count, k]);
    let n1 = real(m, f64::from(n) + 1.0);
    let cn = graph::call(m, BuiltinId::Loggamma, &[n1]);
    let k1 = tensor::broadcast(m, BuiltinId::Add, &[k, one]);
    let r1 = tensor::broadcast(m, BuiltinId::Add, &[r, one]);
    let ck = tensor::broadcast(m, BuiltinId::Loggamma, &[k1]);
    let cr = tensor::broadcast(m, BuiltinId::Loggamma, &[r1]);
    let log_c = tensor::broadcast(m, BuiltinId::Sub, &[cn, ck]);
    let log_c = tensor::broadcast(m, BuiltinId::Sub, &[log_c, cr]);
    let at_zero = graph::call(m, BuiltinId::Iszero, &[x]);
    let one_minus_x = graph::call(m, BuiltinId::Sub, &[one, x]);
    let at_one = graph::call(m, BuiltinId::Iszero, &[one_minus_x]);
    let boundary = graph::call(m, BuiltinId::Lor, &[at_zero, at_one]);
    let middle = real(m, 0.5);
    let safe = graph::call(m, BuiltinId::Ifelse, &[boundary, middle, x]);
    let lx = graph::call(m, BuiltinId::Log, &[safe]);
    let minus_x = graph::call(m, BuiltinId::Neg, &[safe]);
    let ly = graph::call(m, BuiltinId::Log1p, &[minus_x]);
    let tx = tensor::broadcast(m, BuiltinId::Mul, &[k, lx]);
    let ty = tensor::broadcast(m, BuiltinId::Mul, &[r, ly]);
    let exponent = tensor::broadcast(m, BuiltinId::Add, &[log_c, tx]);
    let exponent = tensor::broadcast(m, BuiltinId::Add, &[exponent, ty]);
    let interior = tensor::broadcast(m, BuiltinId::Exp, &[exponent]);
    let first = tensor::broadcast(m, BuiltinId::Iszero, &[k]);
    let last = tensor::broadcast(m, BuiltinId::Iszero, &[r]);
    let first = tensor::broadcast(m, BuiltinId::Ifelse, &[first, one, zero]);
    let last = tensor::broadcast(m, BuiltinId::Ifelse, &[last, one, zero]);
    let interior = graph::call(m, BuiltinId::Ifelse, &[at_one, last, interior]);
    Some(graph::call(
        m,
        BuiltinId::Ifelse,
        &[at_zero, first, interior],
    ))
}

fn index_prefix(m: &mut Module, length: NodeId) -> NodeId {
    let shape = graph::call(m, BuiltinId::Zeros, &[length]);
    graph::call(m, BuiltinId::Indicesof, &[shape])
}

pub(super) fn diagonal_scatter(
    emitter: &mut Emitter,
    step: &Step<'_>,
    bar: NodeId,
) -> Option<NodeId> {
    let matrix = step.args[0];
    let &[Dim::Static(rows), Dim::Static(cols)] = tensor::tangent_axes(&emitter.module, matrix)?
    else {
        return None;
    };
    let offset = emitter.primal(step.args[1]);
    if rows == cols
        && matches!(
            emitter.module.node(offset),
            Node::Lit(flatppl_core::Scalar::Int(0))
        )
    {
        return Some(graph::call(&mut emitter.module, BuiltinId::Diagmat, &[bar]));
    }
    let [Dim::Static(length)] = *tensor::tangent_axes(&emitter.module, step.node)? else {
        return None;
    };
    if length == 0 {
        return emitter.zero_like(matrix).ok();
    }
    let m = &mut emitter.module;
    let zero = tensor::int(m, 0);
    let negative = graph::call(m, BuiltinId::Neg, &[offset]);
    let start = graph::call(m, BuiltinId::Max, &[zero, negative]);
    let axis_i = contract::axis(m, "adrow");
    let axis_j = contract::axis(m, "adcol");
    let rows = tensor::int(m, i64::from(rows));
    let cols = tensor::int(m, i64::from(cols));
    let row_ids = index_prefix(m, rows);
    let col_ids = index_prefix(m, cols);
    let row = contract::indexed(m, row_ids, &[axis_i]);
    let col = contract::indexed(m, col_ids, &[axis_j]);
    let delta = graph::call(m, BuiltinId::Sub, &[col, row]);
    let delta = graph::call(m, BuiltinId::Sub, &[delta, offset]);
    let diagonal = graph::call(m, BuiltinId::Iszero, &[delta]);
    let index = tensor::broadcast(m, BuiltinId::Sub, &[row_ids, start]);
    let one = tensor::int(m, 1);
    let length = tensor::int(m, i64::from(length));
    let index = tensor::broadcast(m, BuiltinId::Max, &[index, one]);
    let index = tensor::broadcast(m, BuiltinId::Min, &[index, length]);
    let values = graph::call(m, BuiltinId::Get, &[bar, index]);
    let value = contract::indexed(m, values, &[axis_i]);
    let zero = real(m, 0.0);
    let entry = graph::call(m, BuiltinId::Ifelse, &[diagonal, value, zero]);
    let sum = m.intern("sum");
    let sum = m.alloc(Node::Const(sum));
    Some(contract::aggregate(m, sum, &[axis_i, axis_j], entry))
}

pub(super) fn step_mask(emitter: &mut Emitter, step: &Step<'_>) -> Option<NodeId> {
    let &[edges, values, point] = step.args.as_slice() else {
        return None;
    };
    let values = emitter.primal(values);
    let edges = emitter.primal(edges);
    let point = emitter.primal(point);
    let m = &mut emitter.module;
    let positions = graph::call(m, BuiltinId::Indicesof, &[values]);
    let indices = tensor::broadcast(m, BuiltinId::Real, &[positions]);
    let chosen = graph::call(m, BuiltinId::Stepwise, &[edges, indices, point]);
    let difference = tensor::broadcast(m, BuiltinId::Sub, &[indices, chosen]);
    let selected = tensor::broadcast(m, BuiltinId::Iszero, &[difference]);
    Some(tensor::broadcast(m, BuiltinId::Real, &[selected]))
}
