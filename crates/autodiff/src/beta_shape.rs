use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::{Module, NodeId};

use crate::{Emitter, Step, callbacks, real, rules::special_call, tensor};
use flatppl_core::member::members::SpecialFunctions;

pub(super) fn contribution(
    emitter: &mut Emitter,
    step: &Step<'_>,
    bar: NodeId,
    second: bool,
) -> Option<NodeId> {
    let [a, b, x] = *step.args.as_slice() else {
        return None;
    };
    // Implicit quantile derivatives use the CDF at the returned variate.
    let x = if matches!(step.op, "Beta quantile" | "Beta from normal") {
        step.node
    } else {
        x
    };
    let operands = [a, b, x].map(|arg| emitter.primal(arg));
    let log_mass = step
        .op
        .starts_with("log_")
        .then(|| emitter.primal(step.node));
    let pointwise = step.pointwise(&emitter.module);
    let numerical_integrals = emitter.numerical_integrals;
    let module = &mut emitter.module;
    let mut entries = Vec::new();
    let local = ["beta_shape_a", "beta_shape_b", "beta_bound"]
        .map(|name| callbacks::callback_input(module, name, &mut entries));
    let seed = callbacks::callback_input(module, "beta_seed", &mut entries);
    let mass = log_mass.map(|_| callbacks::callback_input(module, "beta_log_mass", &mut entries));
    let body = scalar_contribution(
        module,
        step.op,
        local,
        seed,
        mass,
        second,
        numerical_integrals,
    );
    let function = callbacks::reify(module, body, entries);
    let function = crate::source::named_callback(module, function);
    let mut values = vec![operands[0], operands[1], operands[2], bar];
    values.extend(log_mass);
    if !pointwise {
        values = values
            .into_iter()
            .map(|value| graph::call(module, BuiltinId::Vector, &[value]))
            .collect();
    }
    let mut args = vec![function];
    args.extend(values);
    let result = graph::call(module, BuiltinId::Broadcast, &args);
    Some(if pointwise {
        result
    } else {
        let first = tensor::int(module, 1);
        graph::call(module, BuiltinId::Get, &[result, first])
    })
}

// DLMF 8.17.22--23, differentiated modified Lentz iteration. Carry the
// logarithmic derivative, so the continued-fraction value cannot overflow.
#[derive(Clone, Copy)]
struct Dual {
    value: NodeId,
    slope: NodeId,
}

fn unchanged(module: &mut Module, a: NodeId, b: NodeId) -> NodeId {
    // Compare the rounded operands; subtraction can retain an FMA residual.
    let le = graph::call(module, BuiltinId::Le, &[a, b]);
    let ge = graph::call(module, BuiltinId::Ge, &[a, b]);
    graph::call(module, BuiltinId::Land, &[le, ge])
}

struct Fraction<'a> {
    module: &'a mut Module,
    zero: NodeId,
    one: NodeId,
}

impl Fraction<'_> {
    fn call(&mut self, op: BuiltinId, args: &[NodeId]) -> NodeId {
        graph::call(self.module, op, args)
    }

    fn constant(&self, value: NodeId) -> Dual {
        Dual {
            value,
            slope: self.zero,
        }
    }

    fn add(&mut self, x: Dual, y: Dual) -> Dual {
        Dual {
            value: self.call(BuiltinId::Add, &[x.value, y.value]),
            slope: self.call(BuiltinId::Add, &[x.slope, y.slope]),
        }
    }

    fn neg(&mut self, x: Dual) -> Dual {
        Dual {
            value: self.call(BuiltinId::Neg, &[x.value]),
            slope: self.call(BuiltinId::Neg, &[x.slope]),
        }
    }

    fn mul(&mut self, x: Dual, y: Dual) -> Dual {
        let left = self.call(BuiltinId::Mul, &[x.slope, y.value]);
        let right = self.call(BuiltinId::Mul, &[x.value, y.slope]);
        Dual {
            value: self.call(BuiltinId::Mul, &[x.value, y.value]),
            slope: self.call(BuiltinId::Add, &[left, right]),
        }
    }

    fn divide(&mut self, x: Dual, y: Dual) -> Dual {
        let value = self.call(BuiltinId::Divide, &[x.value, y.value]);
        let product = self.call(BuiltinId::Mul, &[value, y.slope]);
        let difference = self.call(BuiltinId::Sub, &[x.slope, product]);
        Dual {
            value,
            slope: self.call(BuiltinId::Divide, &[difference, y.value]),
        }
    }

    fn protect(&mut self, x: Dual) -> Dual {
        let tiny = real(self.module, 1e-300);
        let negative_tiny = real(self.module, -1e-300);
        let magnitude = self.call(BuiltinId::Abs, &[x.value]);
        let small = self.call(BuiltinId::Lt, &[magnitude, tiny]);
        let positive = self.call(BuiltinId::Ge, &[x.value, self.zero]);
        let replacement = self.call(BuiltinId::Ifelse, &[positive, tiny, negative_tiny]);
        Dual {
            value: self.call(BuiltinId::Ifelse, &[small, replacement, x.value]),
            slope: self.call(BuiltinId::Ifelse, &[small, self.zero, x.slope]),
        }
    }

    fn at(&mut self, value: NodeId, index: i64) -> NodeId {
        let index = tensor::int(self.module, index);
        self.call(BuiltinId::Get, &[value, index])
    }

    fn half_step(
        &mut self,
        c: Dual,
        d: Dual,
        coefficient: Dual,
    ) -> (Dual, Dual, NodeId, NodeId, NodeId) {
        let one = self.constant(self.one);
        let product = self.mul(coefficient, d);
        let denominator = self.add(one, product);
        let denominator = self.protect(denominator);
        let d = self.divide(one, denominator);
        let ratio = self.divide(coefficient, c);
        let c = self.add(one, ratio);
        let c = self.protect(c);
        let delta = self.mul(c, d);
        let increment = self.call(BuiltinId::Divide, &[delta.slope, delta.value]);
        let error = self.call(BuiltinId::Sub, &[delta.value, self.one]);
        let error = self.call(BuiltinId::Abs, &[error]);
        let same = unchanged(self.module, c.value, denominator.value);
        (c, d, increment, error, same)
    }
}

fn fraction_slope(
    module: &mut Module,
    a: NodeId,
    b: NodeId,
    x: NodeId,
    da: NodeId,
    db: NodeId,
) -> NodeId {
    const TERMS: i64 = 4096;
    let zero = real(module, 0.0);
    let one = real(module, 1.0);
    let infinity = real(module, f64::INFINITY);
    let tolerance = real(module, 4.0 * f64::EPSILON);
    let mut f = Fraction { module, zero, one };
    let one_d = f.constant(one);
    let initial_a = Dual {
        value: a,
        slope: da,
    };
    let initial_b = Dual {
        value: b,
        slope: db,
    };
    let plus_one = f.add(initial_a, one_d);
    let ratio_a = f.divide(initial_a, plus_one);
    let ratio_b = f.divide(initial_b, plus_one);
    let ratio = f.add(ratio_a, ratio_b);
    let x_d = f.constant(x);
    let ratio = f.mul(ratio, x_d);
    let ratio = f.neg(ratio);
    let denominator = f.add(one_d, ratio);
    let denominator = f.protect(denominator);
    let d = f.divide(one_d, denominator);
    let starting_slope = f.call(BuiltinId::Divide, &[d.slope, d.value]);
    let initial = f.call(
        BuiltinId::Vector,
        &[one, zero, d.value, d.slope, starting_slope, infinity],
    );

    let mut entries = Vec::new();
    let state = callbacks::callback_input(f.module, "beta_fraction_state", &mut entries);
    let m = callbacks::callback_input(f.module, "beta_fraction_iteration", &mut entries);
    let parameters = callbacks::callback_input(f.module, "beta_fraction_parameters", &mut entries);
    let a = Dual {
        value: f.at(parameters, 1),
        slope: f.at(parameters, 4),
    };
    let b = Dual {
        value: f.at(parameters, 2),
        slope: f.at(parameters, 5),
    };
    let x = f.at(parameters, 3);
    let x = f.constant(x);
    let c = Dual {
        value: f.at(state, 1),
        slope: f.at(state, 2),
    };
    let d = Dual {
        value: f.at(state, 3),
        slope: f.at(state, 4),
    };
    let previous = f.at(state, 5);
    let previous_error = f.at(state, 6);
    let m = f.constant(m);
    let twice_m = f.add(m, m);
    let t = f.add(a, twice_m);
    let negative_one = f.neg(one_d);
    let t_minus_one = f.add(t, negative_one);
    let t_plus_one = f.add(t, one_d);
    let negative_m = f.neg(m);
    let b_minus_m = f.add(b, negative_m);
    let left = f.divide(m, t);
    let right = f.divide(b_minus_m, t_minus_one);
    let even = f.mul(left, right);
    let even = f.mul(even, x);
    let a_plus_m = f.add(a, m);
    let left = f.divide(a_plus_m, t);
    // Divide before adding: a+b may overflow for valid finite shapes.
    let right_a = f.divide(a, t_plus_one);
    let b_plus_m = f.add(b, m);
    let right_b = f.divide(b_plus_m, t_plus_one);
    let right = f.add(right_a, right_b);
    let odd = f.mul(left, right);
    let odd = f.mul(odd, x);
    let odd = f.neg(odd);
    let (c, d, even_slope, even_error, even_same) = f.half_step(c, d, even);
    let (c, d, odd_slope, odd_error, odd_same) = f.half_step(c, d, odd);
    let middle_slope = f.call(BuiltinId::Add, &[previous, even_slope]);
    let slope = f.call(BuiltinId::Add, &[middle_slope, odd_slope]);
    let even_stable = unchanged(f.module, middle_slope, previous);
    let odd_stable = unchanged(f.module, slope, middle_slope);
    let stable_value = f.call(BuiltinId::Land, &[even_same, odd_same]);
    let stable_slope = f.call(BuiltinId::Land, &[even_stable, odd_stable]);
    let stagnant = f.call(BuiltinId::Land, &[stable_value, stable_slope]);
    let magnitude = f.call(BuiltinId::Abs, &[slope]);
    let scale = f.call(BuiltinId::Max, &[one, magnitude]);
    let even_change = f.call(BuiltinId::Abs, &[even_slope]);
    let odd_change = f.call(BuiltinId::Abs, &[odd_slope]);
    let change = f.call(BuiltinId::Max, &[even_change, odd_change]);
    let change = f.call(BuiltinId::Divide, &[change, scale]);
    let error = f.call(BuiltinId::Max, &[even_error, odd_error]);
    let error = f.call(BuiltinId::Max, &[error, change]);
    let error = f.call(BuiltinId::Ifelse, &[stagnant, zero, error]);
    let next = f.call(
        BuiltinId::Vector,
        &[c.value, c.slope, d.value, d.slope, slope, error],
    );
    let next = crate::source::numeric_body(f.module, next);
    let active = f.call(BuiltinId::Gt, &[previous_error, tolerance]);
    let next = f.call(BuiltinId::Ifelse, &[active, next, state]);
    let callback = callbacks::reify(f.module, next, entries);
    let callback = crate::source::named_callback(f.module, callback);
    let first_count = tensor::int(f.module, 64);
    let zeros = f.call(BuiltinId::Zeros, &[first_count]);
    let iterations = f.call(BuiltinId::Indicesof, &[zeros]);
    let parameters = f.call(
        BuiltinId::Vector,
        &[initial_a.value, initial_b.value, x_d.value, da, db],
    );
    let first_history = f.call(
        BuiltinId::Scan,
        &[callback, initial, iterations, parameters],
    );
    let first = f.call(BuiltinId::Get, &[first_history, first_count]);
    let mut final_state = first;
    let mut completed = 64;
    for end in [256, 1024, TERMS] {
        let error = f.at(final_state, 6);
        let needs_more = f.call(BuiltinId::Gt, &[error, tolerance]);
        let count = tensor::int(f.module, end - completed);
        let offset = tensor::int(f.module, completed);
        let zeros = f.call(BuiltinId::Zeros, &[count]);
        let iterations = f.call(BuiltinId::Indicesof, &[zeros]);
        let add = f.module.intern(BuiltinId::Add.name());
        let add = f.module.alloc(flatppl_core::Node::Const(add));
        let iterations = f.call(BuiltinId::Broadcast, &[add, iterations, offset]);
        let history = f.call(
            BuiltinId::Scan,
            &[callback, final_state, iterations, parameters],
        );
        let continued = f.call(BuiltinId::Get, &[history, count]);
        let next = f.call(BuiltinId::Ifelse, &[needs_more, continued, final_state]);
        final_state = next;
        completed = end;
    }
    let slope = f.at(final_state, 5);
    let error = f.at(final_state, 6);
    let converged = f.call(BuiltinId::Le, &[error, tolerance]);
    let nan = real(f.module, f64::NAN);
    f.call(BuiltinId::Ifelse, &[converged, slope, nan])
}

// DLMF 8.17.7: I_x = x^a/(a B(a,b)) * sum_n a/(a+n) (1-b)_n x^n/n!.
// With b*x <= 1 and x <= 1/2, the terms are small and then geometrically
// decreasing. Unlike the fraction, its b derivative retains the factor a,
// avoiding subtraction of log(1-x) when a is tiny.
fn series_slope(
    module: &mut Module,
    a: NodeId,
    b: NodeId,
    x: NodeId,
    da: NodeId,
    db: NodeId,
) -> NodeId {
    let operands = [a, b, x, da, db];
    let zero = real(module, 0.0);
    let one = real(module, 1.0);
    let infinity = real(module, f64::INFINITY);
    let tolerance = real(module, 4.0 * f64::EPSILON);
    let mut f = Fraction { module, zero, one };
    let initial = f.call(BuiltinId::Vector, &[one, zero, one, zero, infinity]);
    let mut entries = Vec::new();
    let state = callbacks::callback_input(f.module, "beta_series_state", &mut entries);
    let n = callbacks::callback_input(f.module, "beta_series_iteration", &mut entries);
    let parameters = callbacks::callback_input(f.module, "beta_series_parameters", &mut entries);
    let a = Dual {
        value: f.at(parameters, 1),
        slope: f.at(parameters, 4),
    };
    let b = Dual {
        value: f.at(parameters, 2),
        slope: f.at(parameters, 5),
    };
    let x = f.at(parameters, 3);
    let x = f.constant(x);
    let n = f.constant(n);
    let u = Dual {
        value: f.at(state, 1),
        slope: f.at(state, 2),
    };
    let sum = Dual {
        value: f.at(state, 3),
        slope: f.at(state, 4),
    };
    let previous_error = f.at(state, 5);
    let negative_b = f.neg(b);
    let numerator = f.add(n, negative_b);
    let coefficient = f.divide(numerator, n);
    let coefficient = f.mul(coefficient, x);
    let u = f.mul(u, coefficient);
    let denominator = f.add(a, n);
    let coefficient = f.divide(a, denominator);
    let term = f.mul(coefficient, u);
    let previous_sum = sum;
    let sum = f.add(sum, term);
    let stable_value = unchanged(f.module, sum.value, previous_sum.value);
    let stable_slope = unchanged(f.module, sum.slope, previous_sum.slope);
    let stagnant = f.call(BuiltinId::Land, &[stable_value, stable_slope]);
    let magnitude = f.call(BuiltinId::Abs, &[term.value]);
    let total = f.call(BuiltinId::Abs, &[sum.value]);
    let primal_error = f.call(BuiltinId::Divide, &[magnitude, total]);
    let magnitude = f.call(BuiltinId::Abs, &[term.slope]);
    let total = f.call(BuiltinId::Abs, &[sum.slope]);
    let tiny = real(f.module, 1e-300);
    let total = f.call(BuiltinId::Max, &[total, tiny]);
    let slope_error = f.call(BuiltinId::Divide, &[magnitude, total]);
    let error = f.call(BuiltinId::Max, &[primal_error, slope_error]);
    let error = f.call(BuiltinId::Ifelse, &[stagnant, zero, error]);
    let next = f.call(
        BuiltinId::Vector,
        &[u.value, u.slope, sum.value, sum.slope, error],
    );
    let next = crate::source::numeric_body(f.module, next);
    let active = f.call(BuiltinId::Gt, &[previous_error, tolerance]);
    let next = f.call(BuiltinId::Ifelse, &[active, next, state]);
    let callback = callbacks::reify(f.module, next, entries);
    let callback = crate::source::named_callback(f.module, callback);
    let count = tensor::int(f.module, 128);
    let zeros = f.call(BuiltinId::Zeros, &[count]);
    let iterations = f.call(BuiltinId::Indicesof, &[zeros]);
    let parameters = f.call(BuiltinId::Vector, &operands);
    let history = f.call(
        BuiltinId::Scan,
        &[callback, initial, iterations, parameters],
    );
    let final_state = f.call(BuiltinId::Get, &[history, count]);
    let value = f.at(final_state, 3);
    let slope = f.at(final_state, 4);
    let slope = f.call(BuiltinId::Divide, &[slope, value]);
    let error = f.at(final_state, 5);
    let converged = f.call(BuiltinId::Le, &[error, tolerance]);
    let nan = real(f.module, f64::NAN);
    f.call(BuiltinId::Ifelse, &[converged, slope, nan])
}

// Evaluate ψ(z)-ψ(x), with y=z-x supplied independently. Recurrence removes
// small arguments; factored Bernoulli differences retain tiny y accurately.
fn digamma_difference(module: &mut Module, x: NodeId, z: NodeId, y: NodeId) -> NodeId {
    let zero = real(module, 0.0);
    let one = real(module, 1.0);
    let mut f = Fraction { module, zero, one };
    let shift = real(f.module, 16.0);
    let shifted_x = f.call(BuiltinId::Add, &[x, shift]);
    let shifted_z = f.call(BuiltinId::Add, &[z, shift]);
    let ratio = f.call(BuiltinId::Divide, &[y, shifted_x]);
    let magnitude = f.call(BuiltinId::Abs, &[ratio]);
    let half = real(f.module, 0.5);
    let small = f.call(BuiltinId::Le, &[magnitude, half]);
    let close = f.call(BuiltinId::Log1p, &[ratio]);
    let log_x = f.call(BuiltinId::Log, &[shifted_x]);
    let log_z = f.call(BuiltinId::Log, &[shifted_z]);
    let far = f.call(BuiltinId::Sub, &[log_z, log_x]);
    let logarithm = f.call(BuiltinId::Ifelse, &[small, close, far]);
    let u = f.call(BuiltinId::Divide, &[one, shifted_x]);
    let v = f.call(BuiltinId::Divide, &[one, shifted_z]);
    let difference = f.call(BuiltinId::Divide, &[y, shifted_z]);
    let difference = f.call(BuiltinId::Divide, &[difference, shifted_x]);
    let mut divided_power = one;
    let mut power_v = one;
    let mut polynomial = half;
    for coefficient in [
        1.0 / 12.0,
        0.0,
        -1.0 / 120.0,
        0.0,
        1.0 / 252.0,
        0.0,
        -1.0 / 240.0,
        0.0,
        1.0 / 132.0,
        0.0,
        -691.0 / 32760.0,
        0.0,
        1.0 / 12.0,
    ] {
        power_v = f.call(BuiltinId::Mul, &[power_v, v]);
        let product = f.call(BuiltinId::Mul, &[u, divided_power]);
        divided_power = f.call(BuiltinId::Add, &[product, power_v]);
        if coefficient != 0.0 {
            let coefficient = real(f.module, coefficient);
            let term = f.call(BuiltinId::Mul, &[coefficient, divided_power]);
            polynomial = f.call(BuiltinId::Add, &[polynomial, term]);
        }
    }
    let correction = f.call(BuiltinId::Mul, &[difference, polynomial]);
    let asymptotic = f.call(BuiltinId::Add, &[logarithm, correction]);

    let mut entries = Vec::new();
    let k = callbacks::callback_input(f.module, "beta_psi_shift", &mut entries);
    let local_x = callbacks::callback_input(f.module, "beta_psi_x", &mut entries);
    let local_z = callbacks::callback_input(f.module, "beta_psi_z", &mut entries);
    let local_y = callbacks::callback_input(f.module, "beta_psi_difference", &mut entries);
    let denominator_z = f.call(BuiltinId::Add, &[local_z, k]);
    let denominator_x = f.call(BuiltinId::Add, &[local_x, k]);
    let term = f.call(BuiltinId::Divide, &[local_y, denominator_z]);
    let term = f.call(BuiltinId::Divide, &[term, denominator_x]);
    let function = callbacks::reify(f.module, term, entries);
    let function = crate::source::named_callback(f.module, function);
    let count = tensor::int(f.module, 16);
    let zeros = f.call(BuiltinId::Zeros, &[count]);
    let indices = f.call(BuiltinId::Indicesof0, &[zeros]);
    let x = f.call(BuiltinId::Vector, &[x]);
    let z = f.call(BuiltinId::Vector, &[z]);
    let y = f.call(BuiltinId::Vector, &[y]);
    let terms = f.call(BuiltinId::Broadcast, &[function, indices, x, z, y]);
    let recurrence = f.call(BuiltinId::Sum, &[terms]);
    f.call(BuiltinId::Add, &[asymptotic, recurrence])
}

fn scalar_contribution(
    module: &mut Module,
    op: &str,
    [a, b, x]: [NodeId; 3],
    bar: NodeId,
    log_mass: Option<NodeId>,
    second: bool,
    numerical_integrals: bool,
) -> NodeId {
    let original = [a, b, x];
    let zero = real(module, 0.0);
    let one = real(module, 1.0);
    let half = real(module, 0.5);
    let nan = real(module, f64::NAN);
    let mut f = Fraction { module, zero, one };
    let finite_a = f.call(BuiltinId::Isfinite, &[a]);
    let finite_b = f.call(BuiltinId::Isfinite, &[b]);
    let positive_a = f.call(BuiltinId::Gt, &[a, zero]);
    let positive_b = f.call(BuiltinId::Gt, &[b, zero]);
    let valid_a = f.call(BuiltinId::Land, &[finite_a, positive_a]);
    let valid_b = f.call(BuiltinId::Land, &[finite_b, positive_b]);
    let valid = f.call(BuiltinId::Land, &[valid_a, valid_b]);
    let left = f.call(BuiltinId::Ge, &[x, zero]);
    let right = f.call(BuiltinId::Le, &[x, one]);
    let support = f.call(BuiltinId::Land, &[left, right]);
    let valid = f.call(BuiltinId::Land, &[valid, support]);
    // Match the primal's effective endpoint on targets that flush tiny
    // logarithm arguments, as well as at the exact support endpoints.
    let original_log_x = f.call(BuiltinId::Log, &[x]);
    let negative_x = f.call(BuiltinId::Neg, &[x]);
    let original_log_complement = f.call(BuiltinId::Log1p, &[negative_x]);
    let left_endpoint = f.call(BuiltinId::Isinf, &[original_log_x]);
    let right_endpoint = f.call(BuiltinId::Isinf, &[original_log_complement]);
    let endpoint = f.call(BuiltinId::Lor, &[left_endpoint, right_endpoint]);
    let interior = f.call(BuiltinId::Lnot, &[endpoint]);
    let safe = f.call(BuiltinId::Land, &[valid, interior]);
    let a = f.call(BuiltinId::Ifelse, &[safe, a, one]);
    let b = f.call(BuiltinId::Ifelse, &[safe, b, one]);
    let x = f.call(BuiltinId::Ifelse, &[safe, x, half]);
    let complement = f.call(BuiltinId::Sub, &[one, x]);
    let a_plus_one = f.call(BuiltinId::Add, &[a, one]);
    let b_plus_one = f.call(BuiltinId::Add, &[b, one]);
    let ratio = f.call(BuiltinId::Divide, &[b_plus_one, a_plus_one]);
    let denominator = f.call(BuiltinId::Add, &[one, ratio]);
    let threshold = f.call(BuiltinId::Divide, &[one, denominator]);
    let lower = f.call(BuiltinId::Le, &[x, threshold]);
    let alpha = f.call(BuiltinId::Ifelse, &[lower, a, b]);
    let beta = f.call(BuiltinId::Ifelse, &[lower, b, a]);
    let bound = f.call(BuiltinId::Ifelse, &[lower, x, complement]);
    let chosen = if second {
        f.call(BuiltinId::Lnot, &[lower])
    } else {
        lower
    };
    let da = f.call(BuiltinId::Ifelse, &[chosen, one, zero]);
    let db = f.call(BuiltinId::Ifelse, &[chosen, zero, one]);
    let product = f.call(BuiltinId::Mul, &[beta, bound]);
    let small_product = f.call(BuiltinId::Le, &[product, one]);
    let small_bound = f.call(BuiltinId::Le, &[bound, half]);
    let series = f.call(BuiltinId::Land, &[small_product, small_bound]);
    let series_value = series_slope(f.module, alpha, beta, bound, da, db);
    let fraction = fraction_slope(f.module, alpha, beta, bound, da, db);
    let fraction = f.call(BuiltinId::Ifelse, &[series, series_value, fraction]);
    let sum = f.call(BuiltinId::Add, &[alpha, beta]);
    let plus_one = f.call(BuiltinId::Add, &[alpha, one]);
    // ψ(a)+1/a = ψ(a+1) avoids cancellation for small first shapes.
    let origin = f.call(BuiltinId::Ifelse, &[chosen, plus_one, beta]);
    let beta_minus_one = f.call(BuiltinId::Sub, &[beta, one]);
    let difference = f.call(BuiltinId::Ifelse, &[chosen, beta_minus_one, alpha]);
    let normalizer = digamma_difference(f.module, origin, sum, difference);
    let log_x = f.call(BuiltinId::Log, &[bound]);
    let negative = f.call(BuiltinId::Neg, &[bound]);
    let log_complement = f.call(BuiltinId::Log1p, &[negative]);
    let log_complement = f.call(BuiltinId::Ifelse, &[series, zero, log_complement]);
    let logarithm = f.call(BuiltinId::Ifelse, &[chosen, log_x, log_complement]);
    let score = f.call(BuiltinId::Add, &[normalizer, logarithm]);
    let score = f.call(BuiltinId::Add, &[score, fraction]);
    let requested_upper = op.ends_with("cc");
    let log_p = special_call(f.module, SpecialFunctions::LogBetainc, vec![a, b, x], false);
    let log_q = special_call(
        f.module,
        SpecialFunctions::LogBetaincc,
        vec![a, b, x],
        false,
    );
    let selected = f.call(BuiltinId::Ifelse, &[lower, log_p, log_q]);
    let log_scale = if let Some(log_mass) = log_mass {
        let requested_same = if requested_upper {
            f.call(BuiltinId::Lnot, &[lower])
        } else {
            lower
        };
        let difference = f.call(BuiltinId::Sub, &[selected, log_mass]);
        f.call(BuiltinId::Ifelse, &[requested_same, zero, difference])
    } else {
        selected
    };
    let magnitude = f.call(BuiltinId::Abs, &[score]);
    let log_score = f.call(BuiltinId::Log, &[magnitude]);
    let log_derivative = f.call(BuiltinId::Add, &[log_score, log_scale]);
    let slope = f.call(BuiltinId::Exp, &[log_derivative]);
    let slope = if requested_upper == second {
        f.call(BuiltinId::Neg, &[slope])
    } else {
        slope
    };
    let contribution = f.call(BuiltinId::Mul, &[bar, slope]);
    let contribution = f.call(BuiltinId::Ifelse, &[endpoint, zero, contribution]);
    let contribution = f.call(BuiltinId::Ifelse, &[valid, contribution, nan]);
    if numerical_integrals {
        // Preserve the explicitly enabled numerical route beyond the fraction's
        // convergence budget; the ordinary browser source remains integral-free.
        let converged = f.call(BuiltinId::Isfinite, &[score]);
        let fallback = integral_fallback(f.module, op, original, bar, log_mass, second);
        f.call(BuiltinId::Ifelse, &[converged, contribution, fallback])
    } else {
        contribution
    }
}

fn integral_fallback(
    module: &mut Module,
    op: &str,
    operands: [NodeId; 3],
    bar: NodeId,
    log_mass: Option<NodeId>,
    second: bool,
) -> NodeId {
    let mut inputs = Vec::new();
    let local = ["beta_integral_a", "beta_integral_b", "beta_integral_x"]
        .map(|name| callbacks::callback_input(module, name, &mut inputs));
    let seed = callbacks::callback_input(module, "beta_integral_seed", &mut inputs);
    let mass =
        log_mass.map(|_| callbacks::callback_input(module, "beta_integral_mass", &mut inputs));
    let body = integral_contribution(module, op, local, seed, mass, second);
    let function = callbacks::reify(module, body, inputs);
    let function = crate::source::named_callback(module, function);
    let mut arguments = vec![function];
    for value in operands.into_iter().chain([bar]).chain(log_mass) {
        arguments.push(graph::call(module, BuiltinId::Vector, &[value]));
    }
    let result = graph::call(module, BuiltinId::Broadcast, &arguments);
    let first = tensor::int(module, 1);
    graph::call(module, BuiltinId::Get, &[result, first])
}

fn integral_contribution(
    module: &mut Module,
    op: &str,
    [a, b, x]: [NodeId; 3],
    bar: NodeId,
    log_mass: Option<NodeId>,
    second: bool,
) -> NodeId {
    let zero = real(module, 0.0);
    let half = real(module, 0.5);
    let one = real(module, 1.0);
    let inf = real(module, f64::INFINITY);
    let nan = real(module, f64::NAN);
    let token = tensor::int(module, module.node_count() as i64);
    let u = graph::call(module, BuiltinId::IntegrationPoint, &[token]);
    let mut call = |op: BuiltinId, args: &[NodeId]| graph::call(module, op, args);

    let sum = call(BuiltinId::Add, &[a, b]);
    let finite = call(BuiltinId::Isfinite, &[sum]);
    let positive_a = call(BuiltinId::Gt, &[a, zero]);
    let positive_b = call(BuiltinId::Gt, &[b, zero]);
    let valid = call(BuiltinId::Land, &[positive_a, positive_b]);
    let valid = call(BuiltinId::Land, &[finite, valid]);
    let in_left = call(BuiltinId::Ge, &[x, zero]);
    let in_right = call(BuiltinId::Le, &[x, one]);
    let in_support = call(BuiltinId::Land, &[in_left, in_right]);
    let valid = call(BuiltinId::Land, &[valid, in_support]);

    let log_x = call(BuiltinId::Log, &[x]);
    let negative_x = call(BuiltinId::Neg, &[x]);
    let log_complement = call(BuiltinId::Log1p, &[negative_x]);
    let left_endpoint = call(BuiltinId::Isinf, &[log_x]);
    let right_endpoint = call(BuiltinId::Isinf, &[log_complement]);
    let endpoint = call(BuiltinId::Lor, &[left_endpoint, right_endpoint]);
    let interior = call(BuiltinId::Lnot, &[endpoint]);
    let safe = call(BuiltinId::Land, &[valid, interior]);
    // Internal tail evaluations are checked even for an unchecked primal.
    let a = call(BuiltinId::Ifelse, &[safe, a, one]);
    let b = call(BuiltinId::Ifelse, &[safe, b, one]);
    let x = call(BuiltinId::Ifelse, &[safe, x, half]);
    let complement = call(BuiltinId::Sub, &[one, x]);
    let [shape, other, bound, remainder] = if second {
        [b, a, complement, x]
    } else {
        [a, b, x, complement]
    };
    let shape_bound_log = if second { log_complement } else { log_x };
    let log_half = real(module, -std::f64::consts::LN_2);
    let psi = special_call(module, SpecialFunctions::Digamma, vec![shape], false);
    let sum = graph::call(module, BuiltinId::Add, &[shape, other]);
    let psi_sum = special_call(module, SpecialFunctions::Digamma, vec![sum], false);
    let mut call = |op: BuiltinId, args: &[NodeId]| graph::call(module, op, args);

    // The beta shape score has mean zero. Pick the side where its sign
    // is fixed throughout, reflecting the upper side onto a lower interval.
    let log_bound = call(BuiltinId::Ifelse, &[safe, shape_bound_log, log_half]);
    let center = call(BuiltinId::Sub, &[psi, psi_sum]);
    let score = call(BuiltinId::Sub, &[log_bound, center]);
    let lower = call(BuiltinId::Le, &[score, zero]);
    let limit = call(BuiltinId::Ifelse, &[lower, bound, remainder]);
    let gap = call(BuiltinId::Ifelse, &[lower, remainder, bound]);
    let alpha = call(BuiltinId::Ifelse, &[lower, shape, other]);
    let beta = call(BuiltinId::Ifelse, &[lower, other, shape]);
    let beta_minus_one = call(BuiltinId::Sub, &[beta, one]);

    // t = limit * exp(-u / rate). The Jacobian removes the endpoint
    // power singularity. Constant factors cancel in the conditional ratio.
    let ratio = call(BuiltinId::Divide, &[limit, gap]);
    let linear = call(BuiltinId::Mul, &[beta_minus_one, ratio]);
    let linear = call(BuiltinId::Sub, &[alpha, linear]);
    let root_alpha = call(BuiltinId::Sqrt, &[alpha]);
    let rate = call(BuiltinId::Max, &[linear, root_alpha]);
    let rate = call(BuiltinId::Min, &[rate, alpha]);
    let v = call(BuiltinId::Divide, &[u, rate]);
    let v = call(BuiltinId::Neg, &[v]);
    let change = call(BuiltinId::Expm1, &[v]);
    let change = call(BuiltinId::Neg, &[change]);
    let delta = call(BuiltinId::Mul, &[limit, change]);
    let relative_change = call(BuiltinId::Divide, &[delta, gap]);
    let finite = call(BuiltinId::Isfinite, &[relative_change]);
    let complement_change = call(BuiltinId::Log1p, &[relative_change]);
    let moved_gap = call(BuiltinId::Add, &[gap, delta]);
    let log_moved_gap = call(BuiltinId::Log, &[moved_gap]);
    let log_gap = call(BuiltinId::Log, &[gap]);
    let alternative = call(BuiltinId::Sub, &[log_moved_gap, log_gap]);
    let complement_change = call(BuiltinId::Ifelse, &[finite, complement_change, alternative]);
    let power = call(BuiltinId::Mul, &[alpha, v]);
    let complement_power = call(BuiltinId::Mul, &[beta_minus_one, complement_change]);
    let kernel = call(BuiltinId::Add, &[power, complement_power]);
    let lower_magnitude = call(BuiltinId::Add, &[score, v]);
    let lower_magnitude = call(BuiltinId::Neg, &[lower_magnitude]);
    let upper_magnitude = call(BuiltinId::Add, &[score, complement_change]);
    let magnitude = call(
        BuiltinId::Ifelse,
        &[lower, lower_magnitude, upper_magnitude],
    );
    let magnitude = call(BuiltinId::Log, &[magnitude]);
    let weighted = call(BuiltinId::Add, &[kernel, magnitude]);
    let weighted = call(BuiltinId::LogIntegral, &[weighted, u, zero, inf]);
    let mass = call(BuiltinId::LogIntegral, &[kernel, u, zero, inf]);
    let log_expectation = call(BuiltinId::Sub, &[weighted, mass]);

    let selected_lower = if second {
        call(BuiltinId::Lnot, &[lower])
    } else {
        lower
    };
    let requested_upper = op.ends_with("cc");
    let tail = |module: &mut Module, upper| {
        special_call(
            module,
            if upper {
                SpecialFunctions::LogBetaincc
            } else {
                SpecialFunctions::LogBetainc
            },
            vec![a, b, x],
            false,
        )
    };
    let log_scale = if let Some(log_mass) = log_mass {
        let opposite = tail(module, !requested_upper);
        let difference = graph::call(module, BuiltinId::Sub, &[opposite, log_mass]);
        if requested_upper {
            graph::call(
                module,
                BuiltinId::Ifelse,
                &[selected_lower, difference, zero],
            )
        } else {
            graph::call(
                module,
                BuiltinId::Ifelse,
                &[selected_lower, zero, difference],
            )
        }
    } else {
        let log_p = tail(module, false);
        let log_q = tail(module, true);
        graph::call(module, BuiltinId::Ifelse, &[selected_lower, log_p, log_q])
    };
    let log_derivative = graph::call(module, BuiltinId::Add, &[log_expectation, log_scale]);
    let slope = graph::call(module, BuiltinId::Exp, &[log_derivative]);
    let slope = if requested_upper == second {
        graph::call(module, BuiltinId::Neg, &[slope])
    } else {
        slope
    };
    let contribution = graph::call(module, BuiltinId::Mul, &[bar, slope]);
    let contribution = graph::call(module, BuiltinId::Ifelse, &[endpoint, zero, contribution]);
    graph::call(module, BuiltinId::Ifelse, &[valid, contribution, nan])
}
