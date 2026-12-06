use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::{Module, NodeId};

use crate::{real, rules::special_call, tensor};
use flatppl_core::member::members::SpecialFunctions;

// DLMF 10.15.1. For 0 <= ν <= 16 and 1/8 <= x <= 4 the first
// omitted derivative term is bounded by 2^16 (4^32/(32!)^2)
// (log(16) + log(49)). Subsequent bounds have ratio below 0.004.
pub(super) fn bessel_order(
    module: &mut Module,
    order: NodeId,
    argument: NodeId,
    kind: &str,
) -> NodeId {
    use crate::callbacks::{callback_input, reify};

    let mut parameters = Vec::new();
    let k = callback_input(module, "term", &mut parameters);
    let nu = callback_input(module, "order", &mut parameters);
    let log_half = callback_input(module, "loghalf", &mut parameters);
    let zero = tensor::int(module, 0);
    let one = tensor::int(module, 1);
    let two = tensor::int(module, 2);
    let one_real = real(module, 1.0);
    let minus_one = real(module, -1.0);
    let parity = graph::call(module, BuiltinId::Mod, &[k, two]);
    let even = graph::call(module, BuiltinId::Equal, &[parity, zero]);
    let sign = graph::call(module, BuiltinId::Ifelse, &[even, one_real, minus_one]);
    let kp1 = graph::call(module, BuiltinId::Add, &[k, one]);
    let gamma_arg = graph::call(module, BuiltinId::Add, &[nu, kp1]);
    let log_k_factorial = graph::call(module, BuiltinId::Loggamma, &[kp1]);
    let log_gamma = graph::call(module, BuiltinId::Loggamma, &[gamma_arg]);
    let twice_k = graph::call(module, BuiltinId::Mul, &[two, k]);
    let power = graph::call(module, BuiltinId::Add, &[nu, twice_k]);
    let log_power = graph::call(module, BuiltinId::Mul, &[power, log_half]);
    let exponent = graph::call(module, BuiltinId::Sub, &[log_power, log_k_factorial]);
    let exponent = graph::call(module, BuiltinId::Sub, &[exponent, log_gamma]);
    let magnitude = graph::call(module, BuiltinId::Exp, &[exponent]);
    let coefficient = if kind == "j" {
        graph::call(module, BuiltinId::Mul, &[sign, magnitude])
    } else {
        magnitude
    };
    let digamma = special_call(module, SpecialFunctions::Digamma, vec![gamma_arg], false);
    let factor = graph::call(module, BuiltinId::Sub, &[log_half, digamma]);
    let term = graph::call(module, BuiltinId::Mul, &[coefficient, factor]);
    let function = reify(module, term, parameters);

    let terms = tensor::int(module, 32);
    let zeros = graph::call(module, BuiltinId::Zeros, &[terms]);
    let indices = graph::call(module, BuiltinId::Indicesof0, &[zeros]);
    let abs_x = graph::call(module, BuiltinId::Abs, &[argument]);
    let log_x = graph::call(module, BuiltinId::Log, &[abs_x]);
    let log_two = real(module, std::f64::consts::LN_2);
    let log_half = graph::call(module, BuiltinId::Sub, &[log_x, log_two]);
    let held_order = graph::call(module, BuiltinId::Vector, &[order]);
    let held_log_half = graph::call(module, BuiltinId::Vector, &[log_half]);
    let terms = graph::call(
        module,
        BuiltinId::Broadcast,
        &[function, indices, held_order, held_log_half],
    );
    let slope = graph::call(module, BuiltinId::Sum, &[terms]);
    if kind == "i-log" {
        let value = special_call(
            module,
            SpecialFunctions::LogBesselI,
            vec![order, abs_x],
            false,
        );
        let value = graph::call(module, BuiltinId::Exp, &[value]);
        return graph::call(module, BuiltinId::Divide, &[slope, value]);
    }
    let scaled = kind.ends_with("-scaled");
    let slope = if scaled {
        let negative = graph::call(module, BuiltinId::Neg, &[abs_x]);
        let factor = graph::call(module, BuiltinId::Exp, &[negative]);
        graph::call(module, BuiltinId::Mul, &[factor, slope])
    } else {
        slope
    };
    let function = if kind == "j" {
        SpecialFunctions::BesselJ
    } else if scaled {
        SpecialFunctions::BesselIScaled
    } else {
        SpecialFunctions::BesselI
    };
    let base = special_call(module, function, vec![order, abs_x], false);
    let base = graph::call(module, BuiltinId::Real, &[base]);
    let zero = real(module, 0.0);
    let negative = graph::call(module, BuiltinId::Lt, &[argument, zero]);
    let pi = real(module, std::f64::consts::PI);
    let phase = graph::call(module, BuiltinId::Mul, &[pi, order]);
    let sin = graph::call(module, BuiltinId::Sin, &[phase]);
    let cos = graph::call(module, BuiltinId::Cos, &[phase]);
    let base = graph::call(module, BuiltinId::Mul, &[pi, base]);
    let re_slope = graph::call(module, BuiltinId::Mul, &[slope, cos]);
    let re_phase = graph::call(module, BuiltinId::Mul, &[base, sin]);
    let re = graph::call(module, BuiltinId::Sub, &[re_slope, re_phase]);
    let re = graph::call(module, BuiltinId::Ifelse, &[negative, re, slope]);
    let im_slope = graph::call(module, BuiltinId::Mul, &[slope, sin]);
    let im_phase = graph::call(module, BuiltinId::Mul, &[base, cos]);
    let im = graph::call(module, BuiltinId::Add, &[im_slope, im_phase]);
    let im = graph::call(module, BuiltinId::Ifelse, &[negative, im, zero]);
    graph::call(module, BuiltinId::Complex, &[re, im])
}

// DLMF 10.17.1, 10.17.5 and 10.40.2. Differentiate the large-argument
// expansions through a₃₂/x³² for |ν| <= 16 and x >= 20. The product rule
// remains regular when a coefficient vanishes at half-integer order.
pub(super) fn bessel_asymptotic_order(
    module: &mut Module,
    order: NodeId,
    x: NodeId,
    member: &str,
) -> NodeId {
    use crate::callbacks::{callback_input, reify};
    use BuiltinId as B;
    use graph::call;

    let hankel = member == "bessel_y";
    let zero = real(module, 0.0);
    let one = real(module, 1.0);
    let first = tensor::int(module, 1);
    let second = tensor::int(module, 2);
    let pairs = tensor::int(module, 16);
    let zeros = call(module, B::Zeros, &[pairs]);
    let indices = call(module, B::Indicesof, &[zeros]);
    let reverse = call(module, B::Reverse, &[indices]);

    // Y has coefficients sin(phase), cos(phase), -sin(phase), -cos(phase), …
    // Each pair changes sign. K has unit coefficients throughout.
    let half_pi = real(module, std::f64::consts::FRAC_PI_2);
    let (params, initial) = if hankel {
        let quarter_pi = real(module, std::f64::consts::FRAC_PI_4);
        let offset = call(module, B::Mul, &[half_pi, order]);
        let phase = call(module, B::Sub, &[x, offset]);
        let phase = call(module, B::Sub, &[phase, quarter_pi]);
        let sin = call(module, B::Sin, &[phase]);
        let cos = call(module, B::Cos, &[phase]);
        let dsin = call(module, B::Mul, &[half_pi, cos]);
        let dsin = call(module, B::Neg, &[dsin]);
        let dcos = call(module, B::Mul, &[half_pi, sin]);
        let params = call(module, B::Tuple, &[order, x, sin, dsin, cos, dcos]);
        (params, call(module, B::Tuple, &[sin, dsin]))
    } else {
        let params = call(module, B::Tuple, &[order, x]);
        (params, call(module, B::Tuple, &[one, zero]))
    };

    let mut formals = Vec::new();
    let state = callback_input(module, "expansion", &mut formals);
    let pair = callback_input(module, "pair", &mut formals);
    let context = callback_input(module, "parameters", &mut formals);
    let nu = call(module, B::Get, &[context, first]);
    let z = call(module, B::Get, &[context, second]);
    let value = call(module, B::Get, &[state, first]);
    let slope = call(module, B::Get, &[state, second]);
    let (sin, cos) = if hankel {
        let [s, ds, c, dc] = [3, 4, 5, 6].map(|i| {
            let i = tensor::int(module, i);
            call(module, B::Get, &[context, i])
        });
        ([s, ds], [c, dc])
    } else {
        ([one, zero], [one, zero])
    };
    let even = call(module, B::Mul, &[pair, second]);
    let odd = call(module, B::Sub, &[even, first]);
    let sign = if hankel { B::Sub } else { B::Add };
    let tail = bessel_horner(module, nu, z, even, cos, [value, slope], sign);
    let next = bessel_horner(module, nu, z, odd, sin, tail, B::Add);
    let step = call(module, B::Tuple, &next);
    let step = reify(module, step, formals);
    let states = call(module, B::Scan, &[step, initial, reverse, params]);
    let slopes = call(module, B::Get, &[states, second]);
    let slope = call(module, B::Get, &[slopes, pairs]);
    if member == "log_bessel_k" {
        let values = call(module, B::Get, &[states, first]);
        let value = call(module, B::Get, &[values, pairs]);
        return call(module, B::Divide, &[slope, value]);
    }
    let norm = if hankel {
        real(module, std::f64::consts::FRAC_2_PI)
    } else {
        half_pi
    };
    let factor = call(module, B::Divide, &[norm, x]);
    let factor = call(module, B::Sqrt, &[factor]);
    let scaled = call(module, B::Mul, &[factor, slope]);
    if member == "bessel_k" {
        let neg = call(module, B::Neg, &[x]);
        let decay = call(module, B::Exp, &[neg]);
        call(module, B::Mul, &[decay, scaled])
    } else {
        scaled
    }
}

// One Horner step with r = (4ν² - (2k-1)²)/(8kx) and ∂r/∂ν = ν/(kx).
fn bessel_horner(
    module: &mut Module,
    nu: NodeId,
    x: NodeId,
    k: NodeId,
    [base, dbase]: [NodeId; 2],
    [value, slope]: [NodeId; 2],
    sign: BuiltinId,
) -> [NodeId; 2] {
    use BuiltinId as B;
    use graph::call;
    let [one, two, four, eight] = [1, 2, 4, 8].map(|i| tensor::int(module, i));
    let kx = call(module, B::Mul, &[k, x]);
    let denom = call(module, B::Mul, &[eight, kx]);
    let odd = call(module, B::Mul, &[two, k]);
    let odd = call(module, B::Sub, &[odd, one]);
    let odd_sq = call(module, B::Mul, &[odd, odd]);
    let nu_sq = call(module, B::Mul, &[nu, nu]);
    let four_nu_sq = call(module, B::Mul, &[four, nu_sq]);
    let numerator = call(module, B::Sub, &[four_nu_sq, odd_sq]);
    let ratio = call(module, B::Divide, &[numerator, denom]);
    let dratio = call(module, B::Divide, &[nu, kx]);
    let product = call(module, B::Mul, &[ratio, value]);
    let direct = call(module, B::Mul, &[dratio, value]);
    let indirect = call(module, B::Mul, &[ratio, slope]);
    let derivative = call(module, B::Add, &[direct, indirect]);
    [
        call(module, sign, &[base, product]),
        call(module, sign, &[dbase, derivative]),
    ]
}

pub(super) fn bessel_k_order(
    module: &mut Module,
    order: NodeId,
    z: NodeId,
    member: &str,
) -> NodeId {
    let zero = real(module, 0.0);
    let one = real(module, 1.0);
    let half = real(module, 0.5);
    let neg_two = real(module, -2.0);
    let log_half = real(module, -std::f64::consts::LN_2);
    let inf = real(module, f64::INFINITY);
    let token = tensor::int(module, module.node_count() as i64);
    let u = graph::call(module, BuiltinId::IntegrationPoint, &[token]);
    let log_k = if member == "log_bessel_k" {
        Some(special_call(
            module,
            SpecialFunctions::LogBesselK,
            vec![order, z],
            false,
        ))
    } else {
        None
    };
    let mut call = |op: BuiltinId, args: &[NodeId]| graph::call(module, op, args);
    let zero_order = call(BuiltinId::Iszero, &[order]);
    let abs_order = call(BuiltinId::Abs, &[order]);
    let abs_order = call(BuiltinId::Ifelse, &[zero_order, one, abs_order]);
    // DLMF 10.32.9, differentiate cosh(v*t), then use u = exp(t)-1.
    // cosh(t)-1 = u*u/(2*(1+u)); the scaled exponent avoids large exp terms.
    let t = call(BuiltinId::Log1p, &[u]);
    let y = call(BuiltinId::Add, &[one, u]);
    let ratio = call(BuiltinId::Divide, &[u, y]);
    let cosh_minus_one = call(BuiltinId::Mul, &[u, ratio]);
    let cosh_minus_one = call(BuiltinId::Mul, &[half, cosh_minus_one]);
    let decay = call(BuiltinId::Mul, &[z, cosh_minus_one]);
    let phase = call(BuiltinId::Mul, &[abs_order, t]);
    let sinh_correction = call(BuiltinId::Mul, &[neg_two, phase]);
    let sinh_correction = call(BuiltinId::Expm1, &[sinh_correction]);
    let sinh_correction = call(BuiltinId::Neg, &[sinh_correction]);
    let sinh_correction = call(BuiltinId::Log, &[sinh_correction]);
    let log_t = call(BuiltinId::Log, &[t]);
    let weight = call(BuiltinId::Sub, &[phase, decay]);
    let weight = call(BuiltinId::Add, &[weight, sinh_correction]);
    let weight = call(BuiltinId::Add, &[weight, log_t]);
    let weight = call(BuiltinId::Add, &[weight, log_half]);
    let weight = call(BuiltinId::Sub, &[weight, t]);
    let log_slope = call(BuiltinId::LogIntegral, &[weight, u, zero, inf]);
    let log_slope = if let Some(log_k) = log_k {
        let scale = call(BuiltinId::Add, &[log_k, z]);
        call(BuiltinId::Sub, &[log_slope, scale])
    } else if member == "bessel_k" {
        call(BuiltinId::Sub, &[log_slope, z])
    } else {
        log_slope
    };
    let slope = call(BuiltinId::Exp, &[log_slope]);
    let negative = call(BuiltinId::Lt, &[order, zero]);
    let minus = call(BuiltinId::Neg, &[slope]);
    let signed = call(BuiltinId::Ifelse, &[negative, minus, slope]);
    call(BuiltinId::Ifelse, &[zero_order, zero, signed])
}

pub(super) fn bessel_y_order(module: &mut Module, order: NodeId, z: NodeId) -> NodeId {
    let zero = real(module, 0.0);
    let one = real(module, 1.0);
    let half = real(module, 0.5);
    let pi = real(module, std::f64::consts::PI);
    let angular_shift = real(module, std::f64::consts::PI.powi(2) / 2.0);
    let inf = real(module, f64::INFINITY);
    let token = tensor::int(module, module.node_count() as i64);
    let u = graph::call(module, BuiltinId::IntegrationPoint, &[token]);
    let mut call = |op: BuiltinId, args: &[NodeId]| graph::call(module, op, args);
    // Differentiate DLMF 10.9.7. Shift the cosine to integrate a positive
    // angular weight, then subtract its exact constant contribution.
    let sin_u = call(BuiltinId::Sin, &[u]);
    let angle = call(BuiltinId::Mul, &[z, sin_u]);
    let order_u = call(BuiltinId::Mul, &[order, u]);
    let angle = call(BuiltinId::Sub, &[angle, order_u]);
    let cosine = call(BuiltinId::Cos, &[angle]);
    let shifted = call(BuiltinId::Add, &[one, cosine]);
    let weight = call(BuiltinId::Mul, &[u, shifted]);
    let angular = call(BuiltinId::MassIntegral, &[weight, u, zero, pi]);
    let angular = call(BuiltinId::Sub, &[angular, angular_shift]);

    // The improper terms remain positive when integrated separately.
    // With t = log(1+u), sinh(t) = (u + u/(1+u))/2.
    let y = call(BuiltinId::Add, &[one, u]);
    let t = call(BuiltinId::Log1p, &[u]);
    let ratio = call(BuiltinId::Divide, &[u, y]);
    let sinh = call(BuiltinId::Add, &[u, ratio]);
    let sinh = call(BuiltinId::Mul, &[half, sinh]);
    let decay = call(BuiltinId::Mul, &[z, sinh]);
    let decay = call(BuiltinId::Add, &[t, decay]);
    let phase = call(BuiltinId::Mul, &[order, t]);
    let minus = call(BuiltinId::Add, &[phase, decay]);
    let minus = call(BuiltinId::Neg, &[minus]);
    let plus = call(BuiltinId::Sub, &[phase, decay]);
    let log_t = call(BuiltinId::Log, &[t]);
    let weighted_plus = call(BuiltinId::Add, &[plus, log_t]);
    let weighted_minus = call(BuiltinId::Add, &[minus, log_t]);
    let plus = call(BuiltinId::LogIntegral, &[weighted_plus, u, zero, inf]);
    let minus_t = call(BuiltinId::LogIntegral, &[weighted_minus, u, zero, inf]);
    let minus_plain = call(BuiltinId::LogIntegral, &[minus, u, zero, inf]);
    let plus = call(BuiltinId::Exp, &[plus]);
    let minus_t = call(BuiltinId::Exp, &[minus_t]);
    let minus_plain = call(BuiltinId::Exp, &[minus_plain]);
    let pi_order = call(BuiltinId::Mul, &[pi, order]);
    let cos = call(BuiltinId::Cos, &[pi_order]);
    let sin = call(BuiltinId::Sin, &[pi_order]);
    let t_part = call(BuiltinId::Mul, &[cos, minus_t]);
    let endpoint = call(BuiltinId::Mul, &[sin, minus_plain]);
    let first = call(BuiltinId::Add, &[angular, plus]);
    let first = call(BuiltinId::Sub, &[t_part, first]);
    let first = call(BuiltinId::Divide, &[first, pi]);
    call(BuiltinId::Add, &[first, endpoint])
}

pub(super) fn airy_slope(module: &mut Module, x: NodeId) -> NodeId {
    // DLMF 9.6.3–6. Near zero, Ai'' = x Ai gives the Taylor coefficients.
    let zero = real(module, 0.0);
    let two_thirds = real(module, 2.0 / 3.0);
    let minus_order = real(module, -2.0 / 3.0);
    let small = real(module, 1e-3);
    let near = real(module, 0.5);
    let abs_x = graph::call(module, BuiltinId::Abs, &[x]);
    let small_x = graph::call(module, BuiltinId::Lt, &[abs_x, small]);
    let abs_safe = graph::call(module, BuiltinId::Ifelse, &[small_x, near, abs_x]);
    let root = graph::call(module, BuiltinId::Sqrt, &[abs_safe]);
    let z = graph::call(module, BuiltinId::Mul, &[abs_safe, root]);
    let z = graph::call(module, BuiltinId::Mul, &[two_thirds, z]);
    let finite = graph::call(module, BuiltinId::Isfinite, &[z]);
    let z = graph::call(module, BuiltinId::Ifelse, &[finite, z, near]);
    let left = special_call(
        module,
        SpecialFunctions::BesselJ,
        vec![minus_order, z],
        false,
    );
    let right = special_call(
        module,
        SpecialFunctions::BesselJ,
        vec![two_thirds, z],
        false,
    );
    let left = graph::call(module, BuiltinId::Real, &[left]);
    let right = graph::call(module, BuiltinId::Real, &[right]);
    let difference = graph::call(module, BuiltinId::Sub, &[left, right]);
    let third = real(module, 1.0 / 3.0);
    let scale = graph::call(module, BuiltinId::Mul, &[third, x]);
    let negative = graph::call(module, BuiltinId::Mul, &[scale, difference]);
    let log_k = special_call(
        module,
        SpecialFunctions::LogBesselK,
        vec![two_thirds, z],
        false,
    );
    let log_x = graph::call(module, BuiltinId::Log, &[abs_safe]);
    let log_scale = real(module, (std::f64::consts::PI * 3.0_f64.sqrt()).ln());
    let log_magnitude = graph::call(module, BuiltinId::Add, &[log_x, log_k]);
    let log_magnitude = graph::call(module, BuiltinId::Sub, &[log_magnitude, log_scale]);
    let magnitude = graph::call(module, BuiltinId::Exp, &[log_magnitude]);
    let positive = graph::call(module, BuiltinId::Neg, &[magnitude]);
    let positive = graph::call(module, BuiltinId::Ifelse, &[finite, positive, zero]);
    let nan = real(module, f64::NAN);
    let negative = graph::call(module, BuiltinId::Ifelse, &[finite, negative, nan]);
    let is_negative = graph::call(module, BuiltinId::Lt, &[x, zero]);
    let main = graph::call(
        module,
        BuiltinId::Ifelse,
        &[is_negative, negative, positive],
    );

    let constant = real(module, -0.2588194037928068);
    let c2 = real(module, 0.3550280538878172 / 2.0);
    let c3 = real(module, -0.2588194037928068 / 3.0);
    let square = graph::call(module, BuiltinId::Mul, &[x, x]);
    let cubic_factor = graph::call(module, BuiltinId::Mul, &[x, c3]);
    let polynomial = graph::call(module, BuiltinId::Add, &[c2, cubic_factor]);
    let correction = graph::call(module, BuiltinId::Mul, &[square, polynomial]);
    let near_origin = graph::call(module, BuiltinId::Add, &[constant, correction]);
    let slope = graph::call(module, BuiltinId::Ifelse, &[small_x, near_origin, main]);
    let undefined = graph::call(module, BuiltinId::Isnan, &[x]);
    graph::call(module, BuiltinId::Ifelse, &[undefined, nan, slope])
}
