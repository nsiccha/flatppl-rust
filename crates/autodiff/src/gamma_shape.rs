//! Shape scores from the incomplete-gamma series and continued fraction
//! (DLMF 8.7, 8.9), with the large-parameter expansion from DLMF 8.12.

use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::{Module, NodeId};

use crate::{Emitter, Step, callbacks, real, rules::special_call, tensor};
use flatppl_core::member::members::SpecialFunctions;

pub(super) fn contribution(emitter: &mut Emitter, step: &Step<'_>, bar: NodeId) -> NodeId {
    let (a, x) = match *step.args.as_slice() {
        [shape, argument] => (emitter.primal(shape), emitter.primal(argument)),
        [shape, rate, _] if step.op == "Gamma from normal" => {
            // At a quantile x, differentiate P(shape, rate*x) at fixed x.
            let rate = emitter.primal(rate);
            let value = emitter.primal(step.node);
            let x = graph::call(&mut emitter.module, BuiltinId::Mul, &[rate, value]);
            (emitter.primal(shape), x)
        }
        _ => unreachable!("gamma shape rule operands"),
    };
    let log_mass = match step.op {
        "log_gammainc" | "log_gammaincc" => Some(emitter.primal(step.node)),
        _ => None,
    };

    let pointwise = step.pointwise(&emitter.module);
    let module = &mut emitter.module;
    if !pointwise {
        return scalar_contribution(module, step.op, a, x, bar, log_mass);
    }

    let mut entries = Vec::new();
    let shape = callbacks::callback_input(module, "gamma_shape", &mut entries);
    let argument = callbacks::callback_input(module, "gamma_argument", &mut entries);
    let seed = callbacks::callback_input(module, "gamma_seed", &mut entries);
    let output =
        log_mass.map(|_| callbacks::callback_input(module, "gamma_log_mass", &mut entries));
    let body = scalar_body(module, step.op, shape, argument, seed, output);
    let function = callbacks::reify(module, body, entries);
    let function = crate::source::named_callback(module, function);
    let mut arguments = vec![function, a, x, bar];
    arguments.extend(log_mass);
    graph::call(module, BuiltinId::Broadcast, &arguments)
}

/// A shape pullback shared by the incomplete tails and distribution rules.
pub(super) fn scalar_contribution(
    m: &mut Module,
    op: &str,
    a: NodeId,
    x: NodeId,
    bar: NodeId,
    log_mass: Option<NodeId>,
) -> NodeId {
    let mut entries = Vec::new();
    let shape = callbacks::callback_input(m, "gamma_a", &mut entries);
    let argument = callbacks::callback_input(m, "gamma_x", &mut entries);
    let seed = callbacks::callback_input(m, "gamma_bar", &mut entries);
    let mass = log_mass.map(|_| callbacks::callback_input(m, "gamma_mass", &mut entries));
    let body = scalar_body(m, op, shape, argument, seed, mass);
    let function = callbacks::reify(m, body, entries);
    let function = crate::source::named_callback(m, function);
    let mut args = vec![function];
    args.extend([a, x, bar].map(|arg| graph::call(m, BuiltinId::Vector, &[arg])));
    args.extend(log_mass.map(|arg| graph::call(m, BuiltinId::Vector, &[arg])));
    let result = graph::call(m, BuiltinId::Broadcast, &args);
    component(m, result, 1)
}

fn scalar_body(
    m: &mut Module,
    op: &str,
    a: NodeId,
    x: NodeId,
    bar: NodeId,
    log_mass: Option<NodeId>,
) -> NodeId {
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let nan = real(m, f64::NAN);
    let positive = graph::call(m, BuiltinId::Gt, &[a, zero]);
    let finite = graph::call(m, BuiltinId::Isfinite, &[a]);
    let nonnegative = graph::call(m, BuiltinId::Ge, &[x, zero]);
    let valid = graph::call(m, BuiltinId::Land, &[positive, finite]);
    let valid = graph::call(m, BuiltinId::Land, &[valid, nonnegative]);
    let a = graph::call(m, BuiltinId::Ifelse, &[valid, a, one]);
    let x = graph::call(m, BuiltinId::Ifelse, &[valid, x, one]);
    // Match the primal's logarithm, including targets that flush subnormals.
    let log_x = graph::call(m, BuiltinId::Log, &[x]);
    let endpoint = graph::call(m, BuiltinId::Isinf, &[log_x]);
    let x = graph::call(m, BuiltinId::Ifelse, &[endpoint, one, x]);

    let million = real(m, 1e6);
    let half = real(m, 0.5);
    let delta = graph::call(m, BuiltinId::Sub, &[x, a]);
    let delta = graph::call(m, BuiltinId::Divide, &[delta, a]);
    let distance = graph::call(m, BuiltinId::Abs, &[delta]);
    let central = graph::call(m, BuiltinId::Le, &[distance, half]);
    let large = graph::call(m, BuiltinId::Ge, &[a, million]);
    let uniform = graph::call(m, BuiltinId::Land, &[large, central]);
    let a1 = graph::call(m, BuiltinId::Add, &[a, one]);
    let lower = graph::call(m, BuiltinId::Lt, &[x, a1]);

    // Keep unused iterations in their convergent domains on eager targets.
    let ordinary = graph::call(m, BuiltinId::Lnot, &[uniform]);
    let series_active = graph::call(m, BuiltinId::Land, &[ordinary, lower]);
    let not_lower = graph::call(m, BuiltinId::Lnot, &[lower]);
    let fraction_active = graph::call(m, BuiltinId::Land, &[ordinary, not_lower]);
    let series_a = graph::call(m, BuiltinId::Ifelse, &[series_active, a, one]);
    let series_x = graph::call(m, BuiltinId::Ifelse, &[series_active, x, one]);
    let three = real(m, 3.0);
    let fraction_a = graph::call(m, BuiltinId::Ifelse, &[fraction_active, a, one]);
    let fraction_x = graph::call(m, BuiltinId::Ifelse, &[fraction_active, x, three]);
    let lower_score = series_score(m, series_a, series_x);
    let upper_score = fraction_score(m, fraction_a, fraction_x);
    let score = graph::call(m, BuiltinId::Ifelse, &[lower, lower_score, upper_score]);
    let uniform_a = graph::call(m, BuiltinId::Ifelse, &[uniform, a, million]);
    let uniform_delta = graph::call(m, BuiltinId::Ifelse, &[uniform, delta, zero]);
    let uniform_score = uniform_score(m, uniform_a, uniform_delta);
    let score = graph::call(m, BuiltinId::Ifelse, &[uniform, uniform_score, score]);
    let uniform_lower = graph::call(m, BuiltinId::Lt, &[delta, zero]);
    let lower = graph::call(m, BuiltinId::Ifelse, &[uniform, uniform_lower, lower]);
    let log_score = graph::call(m, BuiltinId::Log, &[score]);

    // Work with a conditional score, then rescale between tails in log space.
    // This also covers a log tail whose probability underflows to zero.
    let tail = |m: &mut Module, upper| {
        special_call(
            m,
            if upper {
                SpecialFunctions::LogGammaincc
            } else {
                SpecialFunctions::LogGammainc
            },
            vec![a, x],
            false,
        )
    };
    let requested_upper = op.ends_with("cc");
    let difference = if let Some(log_mass) = log_mass {
        let opposite = tail(m, !requested_upper);
        let ratio = graph::call(m, BuiltinId::Sub, &[opposite, log_mass]);
        let (yes, no) = if requested_upper {
            (ratio, zero)
        } else {
            (zero, ratio)
        };
        graph::call(m, BuiltinId::Ifelse, &[lower, yes, no])
    } else {
        let p = tail(m, false);
        let q = tail(m, true);
        graph::call(m, BuiltinId::Ifelse, &[lower, p, q])
    };
    let log_derivative = graph::call(m, BuiltinId::Add, &[log_score, difference]);
    let derivative = graph::call(m, BuiltinId::Exp, &[log_derivative]);
    let derivative = if requested_upper {
        derivative
    } else {
        graph::call(m, BuiltinId::Neg, &[derivative])
    };
    let weighted = graph::call(m, BuiltinId::Mul, &[bar, derivative]);
    let result = graph::call(m, BuiltinId::Ifelse, &[endpoint, zero, weighted]);
    graph::call(m, BuiltinId::Ifelse, &[valid, result, nan])
}

fn component(m: &mut Module, value: NodeId, index: i64) -> NodeId {
    let index = tensor::int(m, index);
    graph::call(m, BuiltinId::Get, &[value, index])
}

fn converged(m: &mut Module, value: NodeId, width: i64) -> NodeId {
    let flag = component(m, value, width);
    let zero = real(m, 0.0);
    graph::call(m, BuiltinId::Gt, &[flag, zero])
}

fn unchanged(m: &mut Module, a: NodeId, b: NodeId) -> NodeId {
    // Compare the rounded operands directly. Testing iszero(a - b) lets a
    // fused multiply-add retain a residual below the working precision.
    let le = graph::call(m, BuiltinId::Le, &[a, b]);
    let ge = graph::call(m, BuiltinId::Ge, &[a, b]);
    graph::call(m, BuiltinId::Land, &[le, ge])
}

/// A short first block keeps the common small-parameter path short.
/// A converged carry is unchanged; an exhausted, unconverged result is NaN.
fn iterate(
    m: &mut Module,
    initial: NodeId,
    parameters: NodeId,
    width: i64,
    step: fn(&mut Module, NodeId, NodeId) -> NodeId,
) -> NodeId {
    let mut entries = Vec::new();
    let carry = callbacks::callback_input(m, "gamma_carry", &mut entries);
    let _item = callbacks::callback_input(m, "gamma_iteration", &mut entries);
    let params = callbacks::callback_input(m, "gamma_parameters", &mut entries);
    let body = step(m, carry, params);
    let body = crate::source::numeric_body(m, body);
    let done = converged(m, carry, width);
    let body = graph::call(m, BuiltinId::Ifelse, &[done, carry, body]);
    let callback = callbacks::reify(m, body, entries);
    let callback = crate::source::named_callback(m, callback);
    let mut state = initial;
    for count in [64, 8128] {
        let n = tensor::int(m, count);
        let items = graph::call(m, BuiltinId::Zeros, &[n]);
        let history = graph::call(m, BuiltinId::Scan, &[callback, state, items, parameters]);
        let terminal = graph::call(m, BuiltinId::Get, &[history, n]);
        let done = converged(m, state, width);
        state = graph::call(m, BuiltinId::Ifelse, &[done, state, terminal]);
    }
    state
}

/// -d log P / da from the positive lower incomplete-gamma series.
fn series_score(m: &mut Module, a: NodeId, x: NodeId) -> NodeId {
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    // r, term, derivative(term), sum, derivative(sum), convergence flag.
    let init = graph::call(m, BuiltinId::Vector, &[a, one, zero, one, zero, zero]);
    let state = iterate(m, init, x, 6, series_step);
    let sum = component(m, state, 4);
    let dsum = component(m, state, 5);
    let ratio = graph::call(m, BuiltinId::Divide, &[dsum, sum]);
    let center = centered_score(m, a, x, true);
    let score = graph::call(m, BuiltinId::Add, &[center, ratio]);
    let score = graph::call(m, BuiltinId::Neg, &[score]);
    checked_score(m, state, score, 6)
}

fn checked_score(m: &mut Module, state: NodeId, score: NodeId, width: i64) -> NodeId {
    let done = converged(m, state, width);
    let nan = real(m, f64::NAN);
    graph::call(m, BuiltinId::Ifelse, &[done, score, nan])
}

fn series_step(m: &mut Module, state: NodeId, x: NodeId) -> NodeId {
    let [r, c, dc, sum, dsum] = [1, 2, 3, 4, 5].map(|i| component(m, state, i));
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let eps = real(m, 1e-15);
    let mut call = |op, args: &[_]| graph::call(m, op, args);
    let r = call(BuiltinId::Add, &[r, one]);
    let ratio = call(BuiltinId::Divide, &[x, r]);
    let correction = call(BuiltinId::Divide, &[c, r]);
    let dc = call(BuiltinId::Sub, &[dc, correction]);
    let dc = call(BuiltinId::Mul, &[dc, ratio]);
    let c = call(BuiltinId::Mul, &[c, ratio]);
    let sum = call(BuiltinId::Add, &[sum, c]);
    let dsum = call(BuiltinId::Add, &[dsum, dc]);
    let limit = call(BuiltinId::Mul, &[eps, sum]);
    let small = call(BuiltinId::Le, &[c, limit]);
    let abs_dc = call(BuiltinId::Abs, &[dc]);
    let abs_dsum = call(BuiltinId::Abs, &[dsum]);
    let limit = call(BuiltinId::Mul, &[eps, abs_dsum]);
    let small_d = call(BuiltinId::Le, &[abs_dc, limit]);
    let done = call(BuiltinId::Land, &[small, small_d]);
    // At a narrower host precision both sums can stop changing before the
    // double-precision relative bound is reached.
    let old_sum = component(m, state, 4);
    let old_dsum = component(m, state, 5);
    let change = unchanged(m, sum, old_sum);
    let dchange = unchanged(m, dsum, old_dsum);
    let stagnant = graph::call(m, BuiltinId::Land, &[change, dchange]);
    let done = graph::call(m, BuiltinId::Lor, &[done, stagnant]);
    let done = graph::call(m, BuiltinId::Ifelse, &[done, one, zero]);
    graph::call(m, BuiltinId::Vector, &[r, c, dc, sum, dsum, done])
}

/// d log Q / da from the differentiated upper-tail continued fraction.
fn fraction_score(m: &mut Module, a: NodeId, x: NodeId) -> NodeId {
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let big = real(m, 1e30);
    let b = graph::call(m, BuiltinId::Sub, &[x, a]);
    let b = graph::call(m, BuiltinId::Add, &[b, one]);
    let d = graph::call(m, BuiltinId::Divide, &[one, b]);
    let done = graph::call(m, BuiltinId::Iszero, &[d]);
    let done = graph::call(m, BuiltinId::Ifelse, &[done, one, zero]);
    // n, b, C, D, dlog(C), dlog(D), dlog(fraction), convergence flag.
    let init = graph::call(m, BuiltinId::Vector, &[zero, b, big, d, zero, d, d, done]);
    let state = iterate(m, init, a, 8, fraction_step);
    let slope = component(m, state, 7);
    let center = centered_score(m, a, x, false);
    let score = graph::call(m, BuiltinId::Add, &[center, slope]);
    checked_score(m, state, score, 8)
}

fn fraction_step(m: &mut Module, state: NodeId, a: NodeId) -> NodeId {
    let [n, b, c, d, lc, ld, slope] = [1, 2, 3, 4, 5, 6, 7].map(|i| component(m, state, i));
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let two = real(m, 2.0);
    let eps = real(m, 1e-15);
    let mut call = |op, args: &[_]| graph::call(m, op, args);
    let n = call(BuiltinId::Add, &[n, one]);
    let b = call(BuiltinId::Add, &[b, two]);
    let an = call(BuiltinId::Sub, &[a, n]);
    let an = call(BuiltinId::Mul, &[n, an]);
    let ad = call(BuiltinId::Mul, &[an, d]);
    let den = call(BuiltinId::Add, &[b, ad]);
    let nd = call(BuiltinId::Mul, &[n, d]);
    let dd = call(BuiltinId::Mul, &[ad, ld]);
    let dd = call(BuiltinId::Add, &[nd, dd]);
    let dd = call(BuiltinId::Sub, &[dd, one]);
    let ld = call(BuiltinId::Divide, &[dd, den]);
    let ld = call(BuiltinId::Neg, &[ld]);
    let ac = call(BuiltinId::Divide, &[an, c]);
    let nc = call(BuiltinId::Divide, &[n, c]);
    let dc = call(BuiltinId::Mul, &[ac, lc]);
    let dc = call(BuiltinId::Sub, &[nc, dc]);
    let dc = call(BuiltinId::Sub, &[dc, one]);
    let c = call(BuiltinId::Add, &[b, ac]);
    let lc = call(BuiltinId::Divide, &[dc, c]);
    let d = call(BuiltinId::Divide, &[one, den]);
    let delta = call(BuiltinId::Mul, &[c, d]);
    let increment = call(BuiltinId::Add, &[lc, ld]);
    let slope = call(BuiltinId::Add, &[slope, increment]);
    let gap = call(BuiltinId::Sub, &[delta, one]);
    let gap = call(BuiltinId::Abs, &[gap]);
    let small = call(BuiltinId::Le, &[gap, eps]);
    let abs_inc = call(BuiltinId::Abs, &[increment]);
    let abs_slope = call(BuiltinId::Abs, &[slope]);
    let limit = call(BuiltinId::Mul, &[eps, abs_slope]);
    let small_d = call(BuiltinId::Le, &[abs_inc, limit]);
    let done = call(BuiltinId::Land, &[small, small_d]);
    let old_slope = component(m, state, 7);
    let same_value = unchanged(m, c, den);
    let same_slope = unchanged(m, slope, old_slope);
    let stagnant = graph::call(m, BuiltinId::Land, &[same_value, same_slope]);
    let done = graph::call(m, BuiltinId::Lor, &[done, stagnant]);
    let done = graph::call(m, BuiltinId::Ifelse, &[done, one, zero]);
    graph::call(m, BuiltinId::Vector, &[n, b, c, d, lc, ld, slope, done])
}

fn polynomial(m: &mut Module, coefficients: &[f64], x: NodeId) -> NodeId {
    let coefficients: Vec<_> = coefficients.iter().map(|&c| real(m, c)).collect();
    let coefficients = graph::call(m, BuiltinId::Vector, &coefficients);
    graph::call(m, BuiltinId::Polynomial, &[coefficients, x])
}

/// log(x) - psi(a), or log(x) - psi(a+1), without cancellation at large a.
fn centered_score(m: &mut Module, a: NodeId, x: NodeId, shifted: bool) -> NodeId {
    let one = real(m, 1.0);
    let eight = real(m, 8.0);
    let small = graph::call(m, BuiltinId::Lt, &[a, eight]);
    let argument = if shifted {
        graph::call(m, BuiltinId::Add, &[a, one])
    } else {
        a
    };
    let psi = special_call(m, SpecialFunctions::Digamma, vec![argument], false);
    let log_x = graph::call(m, BuiltinId::Log, &[x]);
    let direct = graph::call(m, BuiltinId::Sub, &[log_x, psi]);
    let inverse = graph::call(m, BuiltinId::Divide, &[one, a]);
    let square = graph::call(m, BuiltinId::Mul, &[inverse, inverse]);
    let remainder = polynomial(
        m,
        &[
            1.0 / 12.0,
            -1.0 / 120.0,
            1.0 / 252.0,
            -1.0 / 240.0,
            1.0 / 132.0,
            -691.0 / 32760.0,
            1.0 / 12.0,
            -3617.0 / 8160.0,
        ],
        square,
    );
    let remainder = graph::call(m, BuiltinId::Mul, &[square, remainder]);
    let half = real(m, if shifted { -0.5 } else { 0.5 });
    let linear = graph::call(m, BuiltinId::Mul, &[half, inverse]);
    let remainder = graph::call(m, BuiltinId::Add, &[linear, remainder]);
    let delta = graph::call(m, BuiltinId::Sub, &[x, a]);
    let delta = graph::call(m, BuiltinId::Divide, &[delta, a]);
    let ratio = graph::call(m, BuiltinId::Log1p, &[delta]);
    let distance = graph::call(m, BuiltinId::Abs, &[delta]);
    let half = real(m, 0.5);
    let near = graph::call(m, BuiltinId::Lt, &[distance, half]);
    let log_a = graph::call(m, BuiltinId::Log, &[a]);
    let far = graph::call(m, BuiltinId::Sub, &[log_x, log_a]);
    let ratio = graph::call(m, BuiltinId::Ifelse, &[near, ratio, far]);
    let stable = graph::call(m, BuiltinId::Add, &[ratio, remainder]);
    graph::call(m, BuiltinId::Ifelse, &[small, direct, stable])
}

/// Differentiate the two-term Temme expansion at fixed x (DLMF 8.12).
/// Scaling by exp(z²) preserves the small-tail score far from the mean.
fn uniform_score(m: &mut Module, a: NodeId, delta: NodeId) -> NodeId {
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let two = real(m, 2.0);
    let half = real(m, 0.5);
    let abs_delta = graph::call(m, BuiltinId::Abs, &[delta]);
    let threshold = real(m, 0.125);
    let near = graph::call(m, BuiltinId::Lt, &[abs_delta, threshold]);
    let coefficients: Vec<_> = (0..22)
        .map(|k| if k % 2 == 0 { 1.0 } else { -1.0 } / f64::from(k + 2))
        .collect();
    let poly = polynomial(m, &coefficients, delta);
    let poly = graph::call(m, BuiltinId::Mul, &[two, poly]);
    let t = graph::call(m, BuiltinId::Sqrt, &[poly]);
    let near_eta = graph::call(m, BuiltinId::Mul, &[delta, t]);
    let log = graph::call(m, BuiltinId::Log1p, &[delta]);
    let far = graph::call(m, BuiltinId::Sub, &[delta, log]);
    let far = graph::call(m, BuiltinId::Mul, &[two, far]);
    let far = graph::call(m, BuiltinId::Sqrt, &[far]);
    let negative = graph::call(m, BuiltinId::Lt, &[delta, zero]);
    let neg_far = graph::call(m, BuiltinId::Neg, &[far]);
    let far_eta = graph::call(m, BuiltinId::Ifelse, &[negative, neg_far, far]);
    let eta = graph::call(m, BuiltinId::Ifelse, &[near, near_eta, far_eta]);
    let near_ratio = graph::call(m, BuiltinId::Divide, &[one, t]);
    let far_ratio = graph::call(m, BuiltinId::Divide, &[delta, far_eta]);
    let ratio = graph::call(m, BuiltinId::Ifelse, &[near, near_ratio, far_ratio]);
    let root_a = graph::call(m, BuiltinId::Sqrt, &[a]);
    let inv_root = graph::call(m, BuiltinId::Divide, &[one, root_a]);
    let root_half = real(m, std::f64::consts::FRAC_1_SQRT_2);
    let z = graph::call(m, BuiltinId::Mul, &[eta, root_a]);
    let z = graph::call(m, BuiltinId::Mul, &[z, root_half]);
    let dz = graph::call(m, BuiltinId::Mul, &[eta, half]);
    let dz = graph::call(m, BuiltinId::Sub, &[dz, ratio]);
    let dz = graph::call(m, BuiltinId::Mul, &[dz, inv_root]);
    let dz = graph::call(m, BuiltinId::Mul, &[dz, root_half]);

    let c0 = [
        -1.0 / 3.0,
        1.0 / 12.0,
        -23.0 / 540.0,
        353.0 / 12960.0,
        -589.0 / 30240.0,
        81083.0 / 5443200.0,
        -7783.0 / 653184.0,
        514303.0 / 52254720.0,
        -646245559.0 / 77598259200.0,
    ];
    let c1 = [
        -1.0 / 540.0,
        -1.0 / 288.0,
        23.0 / 6048.0,
        -3733.0 / 1088640.0,
        3253.0 / 1088640.0,
        -135719.0 / 52254720.0,
        176215213.0 / 77598259200.0,
    ];
    let threshold = real(m, 0.01);
    let near = graph::call(m, BuiltinId::Lt, &[abs_delta, threshold]);
    let c0_near = polynomial(m, &c0, delta);
    let c1_near = polynomial(m, &c1, delta);
    let derivative = |c: &[f64]| {
        c.iter()
            .enumerate()
            .skip(1)
            .map(|(i, &c)| i as f64 * c)
            .collect::<Vec<_>>()
    };
    let dc0_near = polynomial(m, &derivative(&c0), delta);
    let dc1_near = polynomial(m, &derivative(&c1), delta);
    let inv_d = graph::call(m, BuiltinId::Divide, &[one, delta]);
    let inv_e = graph::call(m, BuiltinId::Divide, &[one, eta]);
    let inv_d2 = graph::call(m, BuiltinId::Mul, &[inv_d, inv_d]);
    let inv_e2 = graph::call(m, BuiltinId::Mul, &[inv_e, inv_e]);
    let inv_d3 = graph::call(m, BuiltinId::Mul, &[inv_d2, inv_d]);
    let inv_e3 = graph::call(m, BuiltinId::Mul, &[inv_e2, inv_e]);
    let c0_far = graph::call(m, BuiltinId::Sub, &[inv_d, inv_e]);
    let twelfth = real(m, 1.0 / 12.0);
    let tail = graph::call(m, BuiltinId::Mul, &[twelfth, inv_d]);
    let c1_far = graph::call(m, BuiltinId::Sub, &[inv_e3, inv_d3]);
    let c1_far = graph::call(m, BuiltinId::Sub, &[c1_far, inv_d2]);
    let c1_far = graph::call(m, BuiltinId::Sub, &[c1_far, tail]);
    let lambda = graph::call(m, BuiltinId::Add, &[one, delta]);
    let deta = graph::call(m, BuiltinId::Divide, &[ratio, lambda]);
    let dc0_far = graph::call(m, BuiltinId::Mul, &[deta, inv_e2]);
    let dc0_far = graph::call(m, BuiltinId::Sub, &[dc0_far, inv_d2]);
    let inv_d4 = graph::call(m, BuiltinId::Mul, &[inv_d2, inv_d2]);
    let inv_e4 = graph::call(m, BuiltinId::Mul, &[inv_e2, inv_e2]);
    let three = real(m, 3.0);
    let dc1_far = graph::call(m, BuiltinId::Mul, &[deta, inv_e4]);
    let dc1_far = graph::call(m, BuiltinId::Neg, &[dc1_far]);
    let dc1_far = graph::call(m, BuiltinId::Add, &[inv_d4, dc1_far]);
    let dc1_far = graph::call(m, BuiltinId::Mul, &[three, dc1_far]);
    let tail = graph::call(m, BuiltinId::Mul, &[two, inv_d3]);
    let dc1_far = graph::call(m, BuiltinId::Add, &[dc1_far, tail]);
    let tail = graph::call(m, BuiltinId::Mul, &[twelfth, inv_d2]);
    let dc1_far = graph::call(m, BuiltinId::Add, &[dc1_far, tail]);
    let c0 = graph::call(m, BuiltinId::Ifelse, &[near, c0_near, c0_far]);
    let c1 = graph::call(m, BuiltinId::Ifelse, &[near, c1_near, c1_far]);
    let dc0 = graph::call(m, BuiltinId::Ifelse, &[near, dc0_near, dc0_far]);
    let dc1 = graph::call(m, BuiltinId::Ifelse, &[near, dc1_near, dc1_far]);
    let inverse = graph::call(m, BuiltinId::Divide, &[one, a]);
    let c1_over_a = graph::call(m, BuiltinId::Mul, &[c1, inverse]);
    let c = graph::call(m, BuiltinId::Add, &[c0, c1_over_a]);
    let dc1_over_a = graph::call(m, BuiltinId::Mul, &[dc1, inverse]);
    let dc = graph::call(m, BuiltinId::Add, &[dc0, dc1_over_a]);
    let dd = graph::call(m, BuiltinId::Mul, &[lambda, inverse]);
    let dd = graph::call(m, BuiltinId::Neg, &[dd]);
    let dc = graph::call(m, BuiltinId::Mul, &[dc, dd]);
    let extra = graph::call(m, BuiltinId::Mul, &[c1_over_a, inverse]);
    let dc = graph::call(m, BuiltinId::Sub, &[dc, extra]);
    let half_inverse = graph::call(m, BuiltinId::Mul, &[half, inverse]);
    let zd = graph::call(m, BuiltinId::Mul, &[z, dz]);
    let zd = graph::call(m, BuiltinId::Mul, &[two, zd]);
    let factor = graph::call(m, BuiltinId::Add, &[half_inverse, zd]);
    let factor = graph::call(m, BuiltinId::Mul, &[c, factor]);
    let correction = graph::call(m, BuiltinId::Sub, &[dc, factor]);
    let inv_root_2pi = real(m, 1.0 / (2.0 * std::f64::consts::PI).sqrt());
    let scale = graph::call(m, BuiltinId::Mul, &[inv_root, inv_root_2pi]);
    let correction = graph::call(m, BuiltinId::Mul, &[correction, scale]);
    let inv_root_pi = real(m, 1.0 / std::f64::consts::PI.sqrt());
    let main = graph::call(m, BuiltinId::Mul, &[dz, inv_root_pi]);
    let numerator = graph::call(m, BuiltinId::Sub, &[correction, main]);
    let abs_z = graph::call(m, BuiltinId::Abs, &[z]);
    let erfcx = special_call(m, SpecialFunctions::Erfcx, vec![abs_z], false);
    let gaussian = graph::call(m, BuiltinId::Mul, &[half, erfcx]);
    let correction = graph::call(m, BuiltinId::Mul, &[c, scale]);
    let neg_correction = graph::call(m, BuiltinId::Neg, &[correction]);
    let correction = graph::call(
        m,
        BuiltinId::Ifelse,
        &[negative, neg_correction, correction],
    );
    let denominator = graph::call(m, BuiltinId::Add, &[gaussian, correction]);
    graph::call(m, BuiltinId::Divide, &[numerator, denominator])
}
