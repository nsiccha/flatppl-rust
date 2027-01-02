//! Regularized incomplete gamma and beta ratios. DLMF 8.7.1, 8.9.2, 8.17.22.
//! Input-derived trip counts retain reverse AD. Converged lanes stop accumulating, and
//! nonconvergence returns NaN rather than a silently truncated approximation.

use super::*;

/// Taylor coefficients of the first five uniform-expansion terms in δ=x/a−1.
/// DLMF 8.12.8–10 gives c₀=(1−δ/η)/δ and (δ/η)²=δ²/[2(δ−log(1+δ))].
/// For later rows the nonnegative powers come from (1+δ)c'ₙ₋₁/δ.
const fn temme_coefficients() -> [[f64; 32]; 5] {
    let mut inverse_root = [0.0; 33];
    inverse_root[0] = 1.0;
    let mut rows = [[0.0; 32]; 5];
    let mut n = 1;
    while n <= 32 {
        let mut sum = 0.0;
        let mut j = 1_usize;
        while j <= n {
            let sign = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
            sum += (2 * n - j) as f64 * sign * inverse_root[n - j] / (j + 2) as f64;
            j += 1;
        }
        inverse_root[n] = -sum / n as f64;
        rows[0][n - 1] = -inverse_root[n];
        n += 1;
    }
    let mut order = 1;
    while order < rows.len() {
        let mut k = 0;
        while k < 32 - 2 * order {
            rows[order][k] =
                (k + 2) as f64 * rows[order - 1][k + 2] + (k + 1) as f64 * rows[order - 1][k + 1];
            k += 1;
        }
        order += 1;
    }
    rows
}

const TEMME: [[f64; 32]; 5] = temme_coefficients();

impl Emitter<'_> {
    /// Uniform Temme expansion around x=a, with the smaller tail evaluated directly.
    fn temme_gamma_log_tail(&mut self, a: &Value, x: &Value) -> (Value, Value) {
        let zero = self.scalar(0.0);
        let one = self.scalar(1.0);
        let half = self.scalar(0.5);
        let difference = self.sub(x, a);
        let delta = self.div(&difference, a);
        let minus_half = self.scalar(-0.5);
        let bounded = self.max(&delta, &minus_half);
        let bounded = self.min(&bounded, &half);
        let magnitude = self.abs(&bounded);
        let threshold = self.scalar(0.125);
        let small = self.compare("LT", &magnitude, &threshold);
        let safe_delta = self.select(&small, &zero, &bounded);
        let logarithm = self.special_log1pmx(&safe_delta);
        let square = self.mul(&safe_delta, &safe_delta);
        let square = self.select(&small, &one, &square);
        let minus_two = self.scalar(-2.0);
        let direct_ratio = self.mul(&minus_two, &logarithm);
        let direct_ratio = self.div(&direct_ratio, &square);
        let coefficients: Vec<_> = (0..23)
            .map(|k| {
                if k % 2 == 0 {
                    2.0 / (k + 2) as f64
                } else {
                    -2.0 / (k + 2) as f64
                }
            })
            .collect();
        let ratio = crate::registry::horner(self, &bounded, &coefficients);
        let ratio = self.select(&small, &ratio, &direct_ratio);
        let ratio = self.sqrt(&ratio);
        let eta = self.mul(&bounded, &ratio);
        let near_threshold = self.scalar(0.25);
        let near = self.compare("LT", &magnitude, &near_threshold);
        let safe_d = self.select(&near, &one, &bounded);
        let safe_eta = self.select(&near, &one, &eta);
        let inverse_d = self.div(&one, &safe_d);
        let inverse_eta = self.div(&one, &safe_eta);
        let c0_direct = self.sub(&inverse_d, &inverse_eta);
        let d2 = self.mul(&inverse_d, &inverse_d);
        let d3 = self.mul(&d2, &inverse_d);
        let eta2 = self.mul(&inverse_eta, &inverse_eta);
        let eta3 = self.mul(&eta2, &inverse_eta);
        let c1_direct = self.sub(&eta3, &d3);
        let c1_direct = self.sub(&c1_direct, &d2);
        let one_twelfth = self.scalar(1.0 / 12.0);
        let correction = self.mul(&one_twelfth, &inverse_d);
        let c1_direct = self.sub(&c1_direct, &correction);
        let c0 = crate::registry::horner(self, &bounded, &TEMME[0][..24]);
        let c1 = crate::registry::horner(self, &bounded, &TEMME[1][..19]);
        let c0 = self.select(&near, &c0, &c0_direct);
        let c1 = self.select(&near, &c1, &c1_direct);
        let c2 = crate::registry::horner(self, &bounded, &TEMME[2][..15]);
        let c3 = crate::registry::horner(self, &bounded, &TEMME[3][..12]);
        let c4 = crate::registry::horner(self, &bounded, &TEMME[4][..8]);
        let coefficient = [c3, c2, c1, c0].into_iter().fold(c4, |s, c| {
            let scaled = self.div(&s, a);
            self.add(&c, &scaled)
        });
        let loga = self.log(a);
        let log_two_pi = self.scalar((2.0 * std::f64::consts::PI).ln());
        let log_scale = self.add(&loga, &log_two_pi);
        let log_scale = self.mul(&log_scale, &half);
        let half_a = self.mul(a, &half);
        let root = self.sqrt(&half_a);
        let argument = self.mul(&eta, &root);
        let magnitude = self.abs(&argument);
        let leading = self.erfcx(&magnitude, false);
        let leading = self.mul(&leading, &half);
        let log_scale = self.neg(&log_scale);
        let scale = self.exp(&log_scale);
        let correction = self.mul(&scale, &coefficient);
        let positive_eta = self.compare("GE", &eta, &zero);
        let negative_correction = self.neg(&correction);
        let correction = self.select(&positive_eta, &correction, &negative_correction);
        let scaled_tail = self.add(&leading, &correction);
        let log_tail = self.log(&scaled_tail);
        let square = self.mul(&argument, &argument);
        let log_tail = self.sub(&log_tail, &square);
        (log_tail, positive_eta)
    }
    /// a log(x) - x - log Gamma(a), with the large-shape cancellation
    /// removed analytically near x=a.
    pub(crate) fn gamma_log_prefactor(&mut self, a: &Value, x: &Value) -> Value {
        let logx = self.log(x);
        let power = self.mul(a, &logx);
        let gamma = self.lgamma(a);
        let direct = self.sub(&power, x);
        let direct = self.sub(&direct, &gamma);
        let difference = self.sub(x, a);
        let delta = self.div(&difference, a);
        let magnitude = self.abs(&delta);
        let half = self.scalar(0.5);
        let nearby = self.compare("LT", &magnitude, &half);
        let eight = self.scalar(8.0);
        let large = self.compare("GE", a, &eight);
        let stable = self.and(&nearby, &large);
        let zero = self.scalar(0.0);
        let safe_delta = self.select(&stable, &delta, &zero);
        let logarithm = self.special_log1pmx(&safe_delta);
        let logarithm = self.mul(a, &logarithm);
        let loga = self.log(a);
        let half_loga = self.mul(&half, &loga);
        let constant = self.scalar(0.5 * (2.0 * std::f64::consts::PI).ln());
        let remainder = self.stirling_remainder(a);
        let corrected = self.add(&logarithm, &half_loga);
        let corrected = self.sub(&corrected, &constant);
        let corrected = self.sub(&corrected, &remainder);
        self.select(&stable, &corrected, &direct)
    }
    pub(crate) fn special_log1pmx(&mut self, delta: &Value) -> Value {
        let magnitude = self.abs(delta);
        let threshold = self.scalar(0.125);
        let small = self.compare("LT", &magnitude, &threshold);
        let zero = self.scalar(0.0);
        let safe_small = self.select(&small, delta, &zero);
        let mut polynomial = self.scalar(-1.0 / 24.0);
        for k in (2..24).rev() {
            polynomial = self.mul(&polynomial, &safe_small);
            let coefficient = self.scalar(if k % 2 == 0 {
                -1.0 / k as f64
            } else {
                1.0 / k as f64
            });
            polynomial = self.add(&polynomial, &coefficient);
        }
        let square = self.mul(&safe_small, &safe_small);
        let polynomial = self.mul(&polynomial, &square);
        let logarithm = self.log1p(delta);
        let logarithm = self.sub(&logarithm, delta);
        self.select(&small, &polynomial, &logarithm)
    }

    /// log(1-exp(x)) for x≤0, without cancellation near zero.
    pub(crate) fn special_log1mexp(&mut self, x: &Value) -> Value {
        let split = self.constant_like(-std::f64::consts::LN_2, x);
        let far = self.compare("LT", x, &split);
        let safe_far = self.select(&far, x, &split);
        let exponential = self.exp(&safe_far);
        let negative = self.neg(&exponential);
        let far_value = self.log1p(&negative);
        let safe_near = self.select(&far, &split, x);
        let difference = self.expm1(&safe_near);
        let difference = self.neg(&difference);
        let near_value = self.log(&difference);
        self.select(&far, &far_value, &near_value)
    }

    /// DLMF 5.7.3, retaining log Gamma(1+a)/a when 1+a rounds to one.
    pub(super) fn special_log_gamma1p_over_a(&mut self, a: &Value) -> Value {
        let threshold = self.scalar(0.125);
        let small = self.compare("LT", a, &threshold);
        let safe = self.max(a, &threshold);
        let one = self.scalar(1.0);
        let argument = self.add(&one, &safe);
        let gamma = self.lgamma(&argument);
        let direct = self.div(&gamma, &safe);
        let polynomial = crate::registry::horner(
            self,
            a,
            &[
                -std::f64::consts::EULER_GAMMA,
                0.8224670334241132,
                -0.40068563438653143,
                0.27058080842778455,
                -0.20738555102867399,
                0.1695571769974082,
                -0.144_049_896_768_846_1,
                0.12550966952474304,
                -0.11133426586956469,
                0.100_099_457_512_781_8,
                -0.09095401714582904,
                0.083353840546109,
                -0.0769325164113522,
                0.07143294629536134,
                -0.06666870588242047,
                0.06250095514121304,
            ],
        );
        self.select(&small, &polynomial, &direct)
    }

    /// expm1(x)/x or log1p(x)/x, including its derivative at zero.
    fn special_relative(&mut self, x: &Value, exponential: bool) -> Value {
        let threshold = self.scalar(1e-4);
        let magnitude = self.abs(x);
        let small = self.compare("LT", &magnitude, &threshold);
        let one = self.scalar(1.0);
        let safe = self.select(&small, &one, x);
        let numerator = if exponential {
            self.expm1(&safe)
        } else {
            self.log1p(&safe)
        };
        let direct = self.div(&numerator, &safe);
        let coefficients = if exponential {
            [1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0]
        } else {
            [1.0, -0.5, 1.0 / 3.0, -0.25, 0.2]
        };
        let zero = self.scalar(0.0);
        let safe_small = self.select(&small, x, &zero);
        let polynomial = crate::registry::horner(self, &safe_small, &coefficients);
        self.select(&small, &polynomial, &direct)
    }

    fn small_gamma_log_tail(&mut self, a: &Value, x: &Value) -> (Value, Value) {
        let one = self.constant_like(1.0, x);
        let zero = self.constant_like(0.0, x);
        let axes = self.axes_of(&one);
        let state = self.matrix_loop(32, 0, &[one.clone(), zero], |e, index, state| {
            let state: Vec<_> = state.iter().map(|v| e.axes_view(v, axes.clone())).collect();
            let n = e.convert(index, ElemKind::Real);
            let n = e.add(&n, &one);
            let negative_x = e.neg(x);
            let factor = e.div(&negative_x, &n);
            let term = e.mul(&state[0], &factor);
            let denominator = e.add(a, &n);
            let addend = e.div(&term, &denominator);
            let sum = e.add(&state[1], &addend);
            vec![term, sum]
        });
        let sum = self.axes_view(&state[1], axes);
        let logx = self.log(x);
        let gamma = self.special_log_gamma1p_over_a(a);
        let coefficient = self.sub(&logx, &gamma);
        let logarithm = self.mul(a, &coefficient);
        let relative = self.special_relative(&logarithm, true);
        let left = self.mul(&relative, &coefficient);
        let left = self.neg(&left);
        let scale = self.exp(&logarithm);
        let right = self.mul(&scale, &sum);
        let q_over_a = self.sub(&left, &right);
        let log_q = self.log(&q_over_a);
        let loga = self.log(a);
        let log_q = self.add(&loga, &log_q);
        let correction = self.mul(a, &sum);
        let correction = self.log1p(&correction);
        let log_p = self.add(&logarithm, &correction);
        let split = self.scalar(-std::f64::consts::LN_2);
        let upper = self.compare("GE", &log_p, &split);
        (self.select(&upper, &log_q, &log_p), upper)
    }

    /// DLMF 8.17.7 with its leading one excluded from the series. The
    /// log-gamma increment is factored by a before it can round away Q.
    fn small_beta_logs(
        &mut self,
        a: &Value,
        b: &Value,
        x: &Value,
        active: &Value,
    ) -> (Value, Value, Value) {
        let one = self.constant_like(1.0, x);
        let zero = self.constant_like(0.0, x);
        let shifted = self.compare("LT", b, &one);
        let bp1 = self.add(b, &one);
        let argument = self.select(&shifted, &bp1, b);
        let mut difference = self.scalar(0.0);
        for (n, denominator) in [
            (5.0, 720.0),
            (4.0, 120.0),
            (3.0, 24.0),
            (2.0, 6.0),
            (1.0, 2.0),
        ] {
            difference = self.mul(&difference, a);
            let order = self.scalar(n);
            let derivative = self.chlo_binary("chlo.polygamma", &order, &argument);
            let divisor = self.scalar(denominator);
            let derivative = self.div(&derivative, &divisor);
            difference = self.add(&difference, &derivative);
        }
        difference = self.mul(&difference, a);
        let psi = self.chlo_unary("chlo.digamma", &argument);
        difference = self.add(&difference, &psi);
        let gamma = self.special_log_gamma1p_over_a(a);
        let normalization = self.sub(&gamma, &difference);
        let ordered = self.compare("LE", a, b);
        let largest = self.select(&ordered, b, a);
        let ratio = self.div(a, &largest);
        let log_ratio_near = self.log1p(&ratio);
        let inverse = self.div(b, &largest);
        let correction = self.log1p(&inverse);
        let loga = self.log(a);
        let logb = self.log(b);
        let log_ratio_far = self.sub(&loga, &logb);
        let log_ratio_far = self.add(&log_ratio_far, &correction);
        let log_ratio = self.select(&ordered, &log_ratio_near, &log_ratio_far);
        let log_ratio = self.select(&shifted, &log_ratio, &zero);
        let tolerance = self.scalar(self.ratio_tolerance());
        let budget = self.selected_terms(256, active);
        let state = self.special_loop(
            256,
            &budget,
            &[one.clone(), zero.clone(), zero.clone()],
            |e, index, state| {
                let n = e.convert(index, ElemKind::Real);
                let n = e.add(&n, &one);
                let factor = e.sub(&n, b);
                let factor = e.mul(&factor, x);
                let factor = e.div(&factor, &n);
                let term = e.mul(&state[0], &factor);
                let denominator = e.add(a, &n);
                let addend = e.div(&term, &denominator);
                let sum = e.add(&state[1], &addend);
                let magnitude = e.abs(&addend);
                let scale = e.abs(&sum);
                let bound = e.mul(&tolerance, &scale);
                let converged = e.compare("LE", &magnitude, &bound);
                let done = e.compare("NE", &state[2], &zero);
                let keep = e.or(&converged, &done);
                // At integer b, zero-valued terms still carry nonzero b
                // tangents. Complete the bounded series after certification.
                let flag = e.convert(&keep, ElemKind::Real);
                vec![term, sum, flag]
            },
        );
        let z = self.mul(a, &state[1]);
        let relative = self.special_relative(&z, false);
        let correction = self.mul(&state[1], &relative);
        let logx = self.log(x);
        let base = self.sub(&logx, &normalization);
        let base = self.add(&base, &correction);
        let log_p = self.mul(a, &base);
        let log_p = self.sub(&log_p, &log_ratio);
        let ratio_over_a = self.div(&log_ratio, a);
        let coefficient = self.sub(&base, &ratio_over_a);
        let negative = self.neg(&coefficient);
        let log_coefficient = self.log(&negative);
        let relative = self.special_relative(&log_p, true);
        let log_relative = self.log(&relative);
        let factored = self.add(&loga, &log_coefficient);
        let factored = self.add(&factored, &log_relative);
        let split = self.scalar(-std::f64::consts::LN_2);
        let small_p = self.compare("LT", &log_p, &split);
        let finite = self.special_finite(&coefficient);
        let finite = self.not(&finite);
        let use_complement = self.or(&small_p, &finite);
        let complement = self.special_log1mexp(&log_p);
        let log_q = self.select(&use_complement, &complement, &factored);
        (log_p, log_q, state[2].clone())
    }

    fn beta_log_prefactor(&mut self, a: &Value, b: &Value, x: &Value) -> Value {
        let logx = self.log(x);
        let negative = self.neg(x);
        let log_complement = self.log1p(&negative);
        let left = self.mul(a, &logx);
        let right = self.mul(b, &log_complement);
        let log_beta = self.log_beta(a, b);
        let direct = self.add(&left, &right);
        let direct = self.sub(&direct, &log_beta);
        let sum = self.add(a, b);
        let p = self.div(a, &sum);
        let q = self.div(b, &sum);
        let delta = self.sub(x, &p);
        let first = self.div(&delta, &p);
        let negative_delta = self.neg(&delta);
        let second = self.div(&negative_delta, &q);
        let half = self.scalar(0.5);
        let eight = self.scalar(8.0);
        let a_large = self.compare("GE", a, &eight);
        let b_large = self.compare("GE", b, &eight);
        let first_magnitude = self.abs(&first);
        let second_magnitude = self.abs(&second);
        let first_near = self.compare("LT", &first_magnitude, &half);
        let second_near = self.compare("LT", &second_magnitude, &half);
        let large = self.and(&a_large, &b_large);
        let near = self.and(&first_near, &second_near);
        let stable = self.and(&large, &near);
        let zero = self.scalar(0.0);
        let first = self.select(&stable, &first, &zero);
        let second = self.select(&stable, &second, &zero);
        let first = self.special_log1pmx(&first);
        let second = self.special_log1pmx(&second);
        let first = self.mul(a, &first);
        let second = self.mul(b, &second);
        let loga = self.log(a);
        let logb = self.log(b);
        let logs = self.log(&sum);
        let scale = self.add(&loga, &logb);
        let scale = self.sub(&scale, &logs);
        let scale = self.mul(&scale, &half);
        let constant = self.scalar(0.5 * (2.0 * std::f64::consts::PI).ln());
        let scale = self.sub(&scale, &constant);
        let ra = self.stirling_remainder(a);
        let rb = self.stirling_remainder(b);
        let rs = self.stirling_remainder(&sum);
        let scale = self.sub(&scale, &ra);
        let scale = self.sub(&scale, &rb);
        let scale = self.add(&scale, &rs);
        let value = self.add(&first, &second);
        let value = self.add(&value, &scale);
        self.select(&stable, &value, &direct)
    }

    fn ratio_tolerance(&self) -> f64 {
        match self.dtype {
            Dtype::F32 => 4.0 * f32::EPSILON as f64,
            Dtype::F64 => 4.0 * f64::EPSILON,
        }
    }

    fn lentz_nonzero(&mut self, x: &Value) -> Value {
        let tiny = self.scalar(match self.dtype {
            Dtype::F32 => 1e-30,
            Dtype::F64 => 1e-300,
        });
        let magnitude = self.abs(x);
        let small = self.compare("LT", &magnitude, &tiny);
        let zero = self.scalar(0.0);
        let negative = self.compare("LT", x, &zero);
        let minus = self.neg(&tiny);
        let signed = self.select(&negative, &minus, &tiny);
        self.select(&small, &signed, x)
    }

    pub(crate) fn regularized_gamma(&mut self, a: &Value, x: &Value) -> Value {
        self.regularized_gamma_tail(a, x, false, false, false)
    }

    pub(super) fn regularized_gamma_tail(
        &mut self,
        a: &Value,
        x: &Value,
        upper: bool,
        logarithmic: bool,
        checked: bool,
    ) -> Value {
        let a = self.convert(a, ElemKind::Real);
        let x = self.convert(x, ElemKind::Real);
        let (a, x) = self.broadcast_pair(&a, &x);
        let (log_tail, tail_is_upper, valid, converged) = self.gamma_log_tail(&a, &x);
        if checked {
            self.record_runtime_error(&valid, 12);
            let invalid = self.not(&valid);
            let status_ok = self.or(&invalid, &converged);
            self.record_runtime_error(&status_ok, 10);
        }
        let direct = if upper {
            tail_is_upper
        } else {
            self.not(&tail_is_upper)
        };
        let output = if logarithmic {
            let complement = self.special_log1mexp(&log_tail);
            self.select(&direct, &log_tail, &complement)
        } else {
            let tail = self.exp(&log_tail);
            let complement = self.expm1(&log_tail);
            let complement = self.neg(&complement);
            self.select(&direct, &tail, &complement)
        };
        let zero = self.constant_like(0.0, &x);
        let one = self.constant_like(1.0, &x);
        let at_zero = self.compare("EQ", &x, &zero);
        let first_shape = self.compare("EQ", &a, &one);
        let linear = self.and(&at_zero, &first_shape);
        let first_order = self.select(&linear, &x, &zero);
        let minus_infinity = self.scalar(f64::NEG_INFINITY);
        let endpoint = match (upper, logarithmic) {
            (true, true) => {
                let negative = self.neg(&first_order);
                self.log1p(&negative)
            }
            (false, true) => minus_infinity.clone(),
            (true, false) => self.sub(&one, &first_order),
            (false, false) => first_order,
        };
        let output = self.select(&at_zero, &endpoint, &output);
        let infinity = self.scalar(f64::INFINITY);
        let at_infinity = self.compare("EQ", &x, &infinity);
        let endpoint = match (upper, logarithmic) {
            (true, true) => minus_infinity,
            (false, false) => one,
            _ => zero,
        };
        let output = self.select(&at_infinity, &endpoint, &output);
        let ok = self.and(&valid, &converged);
        let nan = self.scalar(f64::NAN);
        self.select(&ok, &output, &nan)
    }

    /// Both tails use the same series or continued fraction. A shape-specialized
    /// call lets consumers share it while retaining each tail's stable formula.
    fn gamma_log_tail(&mut self, a: &Value, x: &Value) -> (Value, Value, Value, Value) {
        if self.constants.contains_key(&a.ssa) || self.constants.contains_key(&x.ssa) {
            return self.gamma_log_tail_body(a, x);
        }
        let ty = x.ty.render(self.dtype, ElemKind::Real);
        let pred = render_i1(&x.ty);
        let shape_and_dtype = ty[7..ty.len() - 1].replace('?', "dyn");
        let name = format!("__flatppl_gamma_log_tail_{shape_and_dtype}");
        if !self.solve_helpers.contains_key(&name) {
            let mut helper = self.scratch_emitter();
            let a = Value {
                ssa: "%a".into(),
                ..a.clone()
            };
            let x = Value {
                ssa: "%x".into(),
                ..x.clone()
            };
            let (tail, upper, valid, converged) = helper.gamma_log_tail_body(&a, &x);
            let args = [(a.ssa, a.ty, a.elem), (x.ssa, x.ty, x.elem)];
            let definition =
                helper.finish_function(&name, &args, &[&tail, &upper, &valid, &converged], true);
            self.solve_helpers.insert(name.clone(), definition);
        }
        let rhs = format!(
            "func.call @{name}({}, {}) : ({ty}, {ty}) -> ({ty}, {pred}, {pred}, {pred})",
            a.ssa, x.ssa
        );
        let axes = self.axes_of(x);
        let key = (rhs, None);
        let result = if let Some(ssa) = self.pure_ops.get(&key) {
            ssa.clone()
        } else {
            let ssa = self.fresh();
            self.push(&format!("{ssa}:4 = {}", key.0));
            self.pure_ops.insert(key, ssa.clone());
            ssa
        };
        let mut field = |i, elem| {
            let ssa = format!("{result}#{i}");
            self.remember_axes(&ssa, axes.clone());
            Value {
                ssa,
                ty: x.ty.clone(),
                elem,
            }
        };
        (
            field(0, ElemKind::Real),
            field(1, ElemKind::Bool),
            field(2, ElemKind::Bool),
            field(3, ElemKind::Bool),
        )
    }

    fn gamma_log_tail_body(&mut self, a: &Value, x: &Value) -> (Value, Value, Value, Value) {
        let zero = self.constant_like(0.0, x);
        let one = self.constant_like(1.0, x);
        let positive_a = self.compare("GT", a, &zero);
        let nonnegative_x = self.compare("GE", x, &zero);
        let valid = self.and(&positive_a, &nonnegative_x);
        let finite_a = self.special_finite(a);
        let finite_x = self.special_finite(x);
        let valid = self.and(&valid, &finite_a);
        let positive_x = self.compare("GT", x, &zero);
        let interior = self.and(&finite_x, &positive_x);
        let interior = self.and(&valid, &interior);
        let a = self.select(&interior, a, &one);
        let x = self.select(&interior, x, &one);
        let half = self.scalar(0.5);
        let eighth = self.scalar(0.125);
        let eight = self.scalar(8.0);
        let a_min = self.compare("GE", &a, &half);
        let a_max = self.compare("LE", &a, &eight);
        let x_min = self.compare("GE", &x, &eighth);
        let x_max = self.compare("LE", &x, &eight);
        let shapes = self.and(&a_min, &a_max);
        let arguments = self.and(&x_min, &x_max);
        let moderate = self.and(&shapes, &arguments);
        let safe_a = self.select(&moderate, &a, &one);
        let safe_x = self.select(&moderate, &x, &one);
        let (tail, upper) = self.native_products(|e| e.moderate_gamma_log_tail(&safe_a, &safe_x));
        let ok = self.compare("GT", &one, &zero);
        let other = self.not(&moderate);
        let values = self.matrix_if_values(&other, &[tail, upper, ok], |e| {
            let (tail, upper, converged) = e.gamma_tail_finite(a, x);
            vec![tail, upper, converged]
        });
        (
            values[0].clone(),
            values[1].clone(),
            valid,
            values[2].clone(),
        )
    }

    fn moderate_gamma_log_tail(&mut self, a: &Value, x: &Value) -> (Value, Value) {
        let one = self.constant_like(1.0, x);
        let two = self.scalar(2.0);
        let a_plus_one = self.add(a, &one);
        let beyond_mean = self.compare("GT", x, &a_plus_one);
        let beyond_two = self.compare("GT", x, &two);
        let direct_upper = self.and(&beyond_mean, &beyond_two);
        let safe_x = self.add(a, &two);
        let safe_x = self.select(&direct_upper, x, &safe_x);
        let b = self.add(&safe_x, &one);
        let b = self.sub(&b, a);
        let mut series_num = one.clone();
        let mut series_den = one.clone();
        let mut frac_num = b.clone();
        let mut prev_num = one.clone();
        let mut frac_den = one.clone();
        let mut prev_den = self.constant_like(0.0, x);
        let terms = match self.dtype {
            Dtype::F32 => 24,
            Dtype::F64 => 40,
        };
        // The positive series remainder is at most the next term divided by
        // 1−x/(a+N+2). Its maximum here occurs at (a,x)=(0.5,2) or (7,8):
        // below 1e-9 after 24 terms and 6e-21 after 40. Scale each backwards
        // Horner step by its (a+n)/n factor to avoid a divide at every step.
        // For the upper tail use the DLMF 8.9.2 convergents, divided by
        // (k+1)! so the forward numerators and denominators stay in range.
        for k in 1..=terms {
            let reciprocal = self.scalar(1.0 / (terms + 1 - k) as f64);
            let ratio = self.mul(a, &reciprocal);
            let factor = self.add(&one, &ratio);
            series_den = self.mul(&series_den, &factor);
            let ratio = self.mul(x, &reciprocal);
            let term = self.mul(&ratio, &series_num);
            series_num = self.add(&series_den, &term);
            let n = self.scalar(k as f64);
            let twice = self.scalar((2 * k) as f64);
            let reciprocal = self.scalar(1.0 / (k + 1) as f64);
            let d = self.add(&b, &twice);
            let d = self.mul(&d, &reciprocal);
            let c = self.sub(a, &n);
            let c = self.mul(&c, &reciprocal);
            let num = self.mul(&frac_num, &d);
            let prev = self.mul(&prev_num, &c);
            prev_num = frac_num;
            frac_num = self.add(&num, &prev);
            let den = self.mul(&frac_den, &d);
            let prev = self.mul(&prev_den, &c);
            prev_den = frac_den;
            frac_den = self.add(&den, &prev);
        }
        let logx = self.log(x);
        let prefactor = self.mul(a, &logx);
        let prefactor = self.sub(&prefactor, x);
        let gamma = self.lgamma(a);
        let prefactor = self.sub(&prefactor, &gamma);
        let series_den = self.mul(&series_den, a);
        let sum = self.div(&series_num, &series_den);
        let log_sum = self.log(&sum);
        let log_p = self.add(&prefactor, &log_sum);
        let fraction = self.div(&frac_den, &frac_num);
        let log_fraction = self.log(&fraction);
        let log_q = self.add(&prefactor, &log_fraction);
        let log_direct = self.select(&direct_upper, &log_q, &log_p);
        (log_direct, direct_upper)
    }

    fn gamma_tail_finite(&mut self, actual_a: Value, actual_x: Value) -> (Value, Value, Value) {
        let zero = self.constant_like(0.0, &actual_x);
        let one = self.constant_like(1.0, &actual_x);
        // Below 256 the series budget is at most 12 sqrt(a)+64 <= 256.
        // Above it, the uniform expansion covers the central band. On its
        // lower side the ratio of successive series terms is at most 0.75.
        let temme_threshold = self.scalar(256.0);
        let large_shape = self.compare("GE", &actual_a, &temme_threshold);
        let difference = self.sub(&actual_x, &actual_a);
        let delta = self.div(&difference, &actual_a);
        let magnitude = self.abs(&delta);
        let half = self.scalar(0.5);
        let quarter = self.scalar(0.25);
        let near = self.compare("LE", &magnitude, &quarter);
        let use_temme = self.and(&large_shape, &near);
        let million = self.scalar(1e6);
        let very_large = self.compare("GE", &actual_a, &million);
        let wide = self.compare("LT", &magnitude, &half);
        let use_wide_temme = self.and(&very_large, &wide);
        let use_temme = self.or(&use_temme, &use_wide_temme);
        let small_shape = self.compare("LT", &actual_a, &half);
        // Just above one the upper fraction can exhaust its budget for small shapes.
        // At x = 1.5 the first omitted term of the alternating sum is below 2.3e-33.
        let small_limit = self.scalar(1.5);
        let small_argument = self.compare("LE", &actual_x, &small_limit);
        let positive_argument = self.compare("GT", &actual_x, &zero);
        let use_small = self.and(&small_shape, &small_argument);
        let use_small = self.and(&use_small, &positive_argument);
        let special = self.or(&use_temme, &use_small);
        let a = self.select(&special, &one, &actual_a);
        let x = self.select(&special, &one, &actual_x);
        let threshold = self.add(&a, &one);
        let use_series = self.compare("LT", &x, &threshold);
        let xs = self.min(&x, &threshold);
        let xs_positive = self.compare("GT", &xs, &zero);
        let safe_xs = self.select(&xs_positive, &xs, &one);
        let initial = self.div(&one, &a);
        let tolerance = self.scalar(self.ratio_tolerance());
        let root_a = self.sqrt(&a);
        let twelve = self.scalar(12.0);
        let sixty_four = self.scalar(64.0);
        let series_budget = self.mul(&root_a, &twelve);
        let series_budget = self.add(&series_budget, &sixty_four);
        let maximum = self.scalar(256.0);
        let series_budget = self.min(&series_budget, &maximum);
        let series = self.convergent_loop(
            256,
            &series_budget,
            &[initial.clone(), initial, zero.clone()],
            |e, index, state| {
                let n = e.convert(index, ElemKind::Real);
                let n = e.add(&n, &one);
                let denominator = e.add(&a, &n);
                let factor = e.div(&xs, &denominator);
                let term = e.mul(&state[0], &factor);
                let sum = e.add(&state[1], &term);
                let mag_term = e.abs(&term);
                let mag_sum = e.abs(&sum);
                let eps_sum = e.mul(&tolerance, &mag_sum);
                let converged = e.compare("LE", &mag_term, &eps_sum);
                let done = e.compare("NE", &state[2], &zero);
                let keep = e.or(&done, &converged);
                let sum = e.select(&done, &state[1], &sum);
                let term = e.select(&keep, &zero, &term);
                let flag = e.convert(&keep, ElemKind::Real);
                vec![term, sum, flag]
            },
        );
        let log_scale = self.gamma_log_prefactor(&a, &safe_xs);
        let log_sum = self.log(&series[1]);
        let log_p = self.add(&log_scale, &log_sum);
        let minus_infinity = self.scalar(f64::NEG_INFINITY);
        let log_p = self.select(&xs_positive, &log_p, &minus_infinity);

        let xc = self.max(&x, &threshold);
        // Keep the unit when xc and a coincide beyond unit precision.
        let b = self.sub(&xc, &a);
        let b = self.add(&b, &one);
        let inverse = self.div(&one, &b);
        let c = self.scalar(match self.dtype {
            Dtype::F32 => 1e30,
            Dtype::F64 => 1e300,
        });
        let c = self.add(&zero, &c);
        let fourth_root = self.sqrt(&root_a);
        let sixteen = self.scalar(16.0);
        let fraction_budget = self.mul(&fourth_root, &sixteen);
        let fraction_budget = self.add(&fraction_budget, &sixty_four);
        let maximum = self.scalar(128.0);
        let fraction_budget = self.min(&fraction_budget, &maximum);
        let fraction = self.special_loop(
            128,
            &fraction_budget,
            &[b, c, inverse.clone(), inverse, zero.clone()],
            |e, index, state| {
                let n = e.convert(index, ElemKind::Real);
                let n = e.add(&n, &one);
                let difference = e.sub(&a, &n);
                let coefficient = e.mul(&n, &difference);
                let two = e.scalar(2.0);
                let b = e.add(&state[0], &two);
                let product = e.mul(&coefficient, &state[2]);
                let d = e.add(&b, &product);
                let d = e.lentz_nonzero(&d);
                let d = e.div(&one, &d);
                let ratio = e.div(&coefficient, &state[1]);
                let c = e.add(&b, &ratio);
                let c = e.lentz_nonzero(&c);
                let delta = e.mul(&c, &d);
                let h = e.mul(&state[3], &delta);
                let diff = e.sub(&delta, &one);
                let diff = e.abs(&diff);
                let converged = e.compare("LE", &diff, &tolerance);
                let done = e.compare("NE", &state[4], &zero);
                let keep = e.or(&done, &converged);
                // At a positive integer shape a, a-n first vanishes at n=a.
                // Subsequent factors can still contribute to the shape tangent.
                let flag = e.convert(&keep, ElemKind::Real);
                vec![b, c, d, h, flag]
            },
        );
        let log_scale = self.gamma_log_prefactor(&a, &xc);
        let log_fraction = self.log(&fraction[3]);
        let log_q = self.add(&log_scale, &log_fraction);
        let tail = self.select(&use_series, &log_p, &log_q);
        let upper = self.not(&use_series);
        let temme_a = self.select(&use_temme, &actual_a, &temme_threshold);
        let temme_x = self.select(&use_temme, &actual_x, &temme_threshold);
        let (temme_tail, temme_upper) = self.temme_gamma_log_tail(&temme_a, &temme_x);
        let tail = self.select(&use_temme, &temme_tail, &tail);
        let upper = self.select(&use_temme, &temme_upper, &upper);
        let small_a = self.scalar(0.1);
        let small_a = self.select(&use_small, &actual_a, &small_a);
        let small_x = self.select(&use_small, &actual_x, &half);
        let (small_tail, small_upper) = self.small_gamma_log_tail(&small_a, &small_x);
        let tail = self.select(&use_small, &small_tail, &tail);
        let upper = self.select(&use_small, &small_upper, &upper);
        let converged = self.select(&use_series, &series[2], &fraction[4]);
        let converged = self.compare("GT", &converged, &zero);
        let converged = self.or(&converged, &use_temme);
        let converged = self.or(&converged, &use_small);
        (tail, upper, converged)
    }

    /// log x - digamma(z). Near z >= 16 it reads log1p((x - z)/z) + (log z - digamma(z)), the
    /// second term by its asymptotic series (DLMF 5.11.2), so x near z does not cancel.
    fn log_minus_digamma(&mut self, x: &Value, z: &Value) -> Value {
        let log_x = self.log(x);
        let psi = self.chlo_unary("chlo.digamma", z);
        let direct = self.sub(&log_x, &psi);
        let sixteen = self.scalar(16.0);
        let large = self.compare("GE", z, &sixteen);
        let zl = self.select(&large, z, &sixteen);
        let one = self.scalar(1.0);
        let inverse = self.div(&one, &zl);
        let square = self.mul(&inverse, &inverse);
        // 1/(2z) + sum_k B_2k / (2k z^2k), k = 1..7.
        let series = crate::registry::horner(
            self,
            &square,
            &[
                1.0 / 12.0,
                -1.0 / 120.0,
                1.0 / 252.0,
                -1.0 / 240.0,
                1.0 / 132.0,
                -691.0 / 32760.0,
                1.0 / 12.0,
            ],
        );
        let series = self.mul(&series, &square);
        let half = self.scalar(0.5);
        let leading = self.mul(&half, &inverse);
        let correction = self.add(&leading, &series);
        let difference = self.sub(x, &zl);
        let ratio = self.div(&difference, &zl);
        // Far below z, (x-z)/z may round to -1 even though x is positive.
        let magnitude = self.abs(&ratio);
        let near = self.compare("LT", &magnitude, &half);
        let stable = self.and(&large, &near);
        let zero = self.scalar(0.0);
        let ratio = self.select(&stable, &ratio, &zero);
        let logarithm = self.log1p(&ratio);
        let corrected = self.add(&logarithm, &correction);
        self.select(&stable, &corrected, &direct)
    }

    // Factor dQ/da = x^a exp(-x) H / Gamma(a+1). Differentiating in x gives
    // d H - (1+d) H'/a = log(1+d) + log(a) - psi(a), d=(x-a)/a.
    // Expand H through 1/a² and evaluate each coefficient near d=0.
    fn large_gamma_slope(&mut self, a: &Value, x: &Value) -> Value {
        let zero = self.scalar(0.0);
        let difference = self.sub(a, x);
        let d = self.div(&difference, a);
        let magnitude = self.abs(&d);
        let limit = self.scalar(0.15);
        let near = self.compare("LE", &magnitude, &limit);
        let d = self.select(&near, &d, &zero);
        let mut h = zero.clone();
        for (row, terms) in [(2, 8), (1, 13), (0, 20)] {
            let coefficients: Vec<_> = (0..terms)
                .map(|k| {
                    let k = k as f64;
                    match row {
                        0 => 1.0 / (k + 1.0),
                        1 => 1.0 / ((k + 2.0) * (k + 3.0)),
                        _ => (1.0 - k) / ((k + 3.0) * (k + 4.0) * (k + 5.0)),
                    }
                })
                .collect();
            let coefficient = crate::registry::horner(self, &d, &coefficients);
            let scaled = self.div(&h, a);
            h = self.add(&coefficient, &scaled);
        }
        let x = self.select(&near, x, a);
        let log_scale = self.gamma_log_prefactor(a, &x);
        let log_a = self.log(a);
        let log_scale = self.sub(&log_scale, &log_a);
        let scale = self.exp(&log_scale);
        let scale = self.neg(&scale);
        let slope = self.mul(&scale, &h);
        // For a >= 1e5 and |x/a - 1| > 0.15 the derivative underflows.
        self.select(&near, &slope, &zero)
    }

    /// dP(a, x)/da. Below max(2, a+1) it differentiates the series
    /// P = x^a e^-x / Gamma(a + 1) sum_n x^n / ((a + 1) ... (a + n)) (DLMF 8.7.1) term by
    /// term; above, the continued fraction of Q (DLMF 8.9.2) by its convergents, and negates.
    /// Each branch reads clamped inputs, so the branch not taken adds no inf or NaN.
    pub(super) fn gammainc_grad_a(&mut self, a: &Value, x: &Value) -> Value {
        let a = self.convert(a, ElemKind::Real);
        let x = self.convert(x, ElemKind::Real);
        let (a, x) = self.broadcast_pair(&a, &x);
        let zero = self.constant_like(0.0, &x);
        let one = self.constant_like(1.0, &x);
        let two = self.scalar(2.0);
        let positive_a = self.compare("GT", &a, &zero);
        let nonnegative_x = self.compare("GE", &x, &zero);
        let valid = self.and(&positive_a, &nonnegative_x);
        let finite_a = self.special_finite(&a);
        let valid = self.and(&valid, &finite_a);
        self.record_runtime_error(&valid, 12);
        let a = self.select(&valid, &a, &one);
        let finite_x = self.special_finite(&x);
        let positive_x = self.compare("GT", &x, &zero);
        // dP/da is 0 at x = 0 and at x = +inf.
        let interior = self.and(&finite_x, &positive_x);
        let interior = self.and(&interior, &valid);
        let x = self.select(&interior, &x, &one);
        let threshold = self.scalar(1e5);
        let large = self.compare("GE", &a, &threshold);
        let large_a = self.select(&large, &a, &threshold);
        let large_x = self.select(&large, &x, &threshold);
        let large_slope = self.large_gamma_slope(&large_a, &large_x);
        let a = self.select(&large, &one, &a);
        let far = self.scalar(1e6);
        let x = self.min(&x, &far); // a < 1e5 here, so all larger x underflow
        let x = self.select(&large, &one, &x);
        let a_plus_one = self.add(&a, &one);
        let split = self.max(&two, &a_plus_one);
        let use_fraction = self.compare("GE", &x, &split);
        let tolerance = self.scalar(self.ratio_tolerance());

        // Series: c_n = c_(n-1) x / (a + n), with dc_n/da carried alongside.
        let half = self.scalar(0.5);
        let xs = self.select(&use_fraction, &half, &x);
        let root_a = self.sqrt(&a);
        let twelve = self.scalar(12.0);
        let sixty_four = self.scalar(64.0);
        let series_budget = self.mul(&root_a, &twelve);
        let series_budget = self.add(&series_budget, &sixty_four);
        let skip_series = self.convert(&use_fraction, ElemKind::Real);
        let series = self.convergent_loop(
            4096,
            &series_budget,
            &[
                one.clone(),
                one.clone(),
                zero.clone(),
                zero.clone(),
                skip_series,
            ],
            |e, index, state| {
                let n = e.convert(index, ElemKind::Real);
                let n = e.add(&n, &one);
                let r = e.add(&a, &n);
                let ratio = e.div(&xs, &r);
                let shrink = e.div(&state[0], &r);
                let dc = e.sub(&state[2], &shrink);
                let dc = e.mul(&dc, &ratio);
                let dsum = e.add(&state[3], &dc);
                let c = e.mul(&state[0], &ratio);
                let sum = e.add(&state[1], &c);
                let size = e.abs(&dc);
                let total = e.abs(&dsum);
                let bound = e.mul(&tolerance, &total);
                let converged = e.compare("LE", &size, &bound);
                let done = e.compare("NE", &state[4], &zero);
                let keep = e.or(&done, &converged);
                let c = e.select(&done, &state[0], &c);
                let sum = e.select(&done, &state[1], &sum);
                let dc = e.select(&done, &state[2], &dc);
                let dsum = e.select(&done, &state[3], &dsum);
                let flag = e.convert(&keep, ElemKind::Real);
                vec![c, sum, dc, dsum, flag]
            },
        );
        // Both branches use x^a exp(-x) / Gamma(a+1). Shift tiny a before
        // evaluating gamma and digamma so neither 1/a nor Gamma(a) overflows.
        let score = self.log_minus_digamma(&x, &a_plus_one);
        let small = self.compare("LT", &a, &one);
        let safe_a = self.max(&a, &one);
        let log_scale = self.gamma_log_prefactor(&safe_a, &x);
        let log_a = self.log(&safe_a);
        let log_scale = self.sub(&log_scale, &log_a);
        let log_x = self.log(&x);
        let power = self.mul(&a, &log_x);
        let power = self.sub(&power, &x);
        let gamma = self.lgamma(&a_plus_one);
        let direct = self.sub(&power, &gamma);
        let log_scale = self.select(&small, &direct, &log_scale);
        let scale = self.exp(&log_scale);
        let weighted = self.mul(&series[1], &score);
        let derivative = self.add(&series[3], &weighted);
        let series_slope = self.mul(&derivative, &scale);

        // Continued fraction of Q by its convergents p_k / q_k and their a-derivatives.
        let shifted = self.add(&a, &two);
        let xc = self.select(&use_fraction, &x, &shifted);
        let y = self.sub(&one, &a);
        let z = self.add(&xc, &y);
        let z = self.add(&z, &one);
        let p1 = self.add(&xc, &one);
        let q1 = self.mul(&z, &xc);
        let ans = self.div(&p1, &q1);
        let dq1 = self.neg(&xc);
        let shift = self.mul(&ans, &dq1);
        let dans = self.sub(&zero, &shift);
        let dans = self.div(&dans, &q1);
        let fourth_root = self.sqrt(&root_a);
        let thirty_two = self.scalar(32.0);
        let fraction_budget = self.mul(&fourth_root, &thirty_two);
        let fraction_budget = self.add(&fraction_budget, &sixty_four);
        let big = self.scalar(4503599627370496.0);
        let big_inverse = self.scalar(1.0 / 4503599627370496.0);
        let skip_fraction = self.not(&use_fraction);
        let skip_fraction = self.convert(&skip_fraction, ElemKind::Real);
        let fraction = self.convergent_loop(
            640,
            &fraction_budget,
            &[
                y,
                z,
                one.clone(),
                xc.clone(),
                p1,
                q1,
                zero.clone(),
                zero.clone(),
                zero.clone(),
                dq1,
                ans,
                dans,
                skip_fraction,
            ],
            |e, index, state| {
                let [y, z, p2, q2, p1, q1, dp2, dq2, dp1, dq1, ans, dans, flag] = state else {
                    unreachable!("continued fraction state");
                };
                let c = e.convert(index, ElemKind::Real);
                let c = e.add(&c, &one);
                let y = e.add(y, &one);
                let z = e.add(z, &two);
                let yc = e.mul(&y, &c);
                let pz = e.mul(p1, &z);
                let pyc = e.mul(p2, &yc);
                let pk = e.sub(&pz, &pyc);
                let qz = e.mul(q1, &z);
                let qyc = e.mul(q2, &yc);
                let qk = e.sub(&qz, &qyc);
                let nonzero = e.compare("NE", &qk, &zero);
                let safe_qk = e.select(&nonzero, &qk, &one);
                let r = e.div(&pk, &safe_qk);
                let ans_next = e.select(&nonzero, &r, ans);
                // d(p_k)/da = dp_(k-1) z - p_(k-1) - dp_(k-2) y c + p_(k-2) c, since dz/da =
                // dy/da = -1; the same for q.
                let t = e.mul(dp1, &z);
                let t = e.sub(&t, p1);
                let u = e.mul(dp2, &yc);
                let t = e.sub(&t, &u);
                let u = e.mul(p2, &c);
                let dpk = e.add(&t, &u);
                let t = e.mul(dq1, &z);
                let t = e.sub(&t, q1);
                let u = e.mul(dq2, &yc);
                let t = e.sub(&t, &u);
                let u = e.mul(q2, &c);
                let dqk = e.add(&t, &u);
                let t = e.mul(&ans_next, &dqk);
                let t = e.sub(&dpk, &t);
                let t = e.div(&t, &safe_qk);
                let dans_next = e.select(&nonzero, &t, dans);
                let change = e.sub(&dans_next, dans);
                let change = e.abs(&change);
                let size = e.abs(&dans_next);
                let bound = e.mul(&tolerance, &size);
                let converged = e.compare("LE", &change, &bound);
                let converged = e.and(&converged, &nonzero);
                let done = e.compare("NE", flag, &zero);
                let keep = e.or(&done, &converged);
                // Rescale every convergent together when they grow large.
                let magnitude = e.abs(&pk);
                let rescale = e.compare("GT", &magnitude, &big);
                let factor = e.select(&rescale, &big_inverse, &one);
                let scaled = |e: &mut Self, v: &Value| e.mul(v, &factor);
                let next = vec![
                    y,
                    z,
                    scaled(e, p1),
                    scaled(e, q1),
                    scaled(e, &pk),
                    scaled(e, &qk),
                    scaled(e, dp1),
                    scaled(e, dq1),
                    scaled(e, &dpk),
                    scaled(e, &dqk),
                    ans_next,
                    dans_next,
                    e.convert(&keep, ElemKind::Real),
                ];
                next.into_iter()
                    .zip(state)
                    .enumerate()
                    .map(|(i, (next, old))| {
                        if i == 12 {
                            next
                        } else {
                            e.select(&done, old, &next)
                        }
                    })
                    .collect()
            },
        );
        // Q = a * ans * scale.
        let slope = self.mul(&a, &fraction[11]);
        let factor = self.mul(&a, &score);
        let factor = self.add(&one, &factor);
        let weighted = self.mul(&fraction[10], &factor);
        let derivative = self.add(&slope, &weighted);
        let tail_slope = self.mul(&derivative, &scale);
        let fraction_slope = self.neg(&tail_slope);

        let slope = self.select(&use_fraction, &fraction_slope, &series_slope);
        let slope = self.select(&large, &large_slope, &slope);
        let slope = self.select(&interior, &slope, &zero);
        let converged = self.select(&use_fraction, &fraction[12], &series[4]);
        let converged = self.compare("GT", &converged, &zero);
        // The endpoints need no loop.
        let endpoint = self.not(&interior);
        let converged = self.or(&converged, &endpoint);
        let invalid = self.not(&valid);
        let status_ok = self.or(&invalid, &converged);
        self.record_runtime_error(&status_ok, 10);
        let nan = self.scalar(f64::NAN);
        self.select(&valid, &slope, &nan)
    }

    // Differentiate DLMF 8.17.7 in the second shape before multiplying by
    // the tiny first shape. The reflected branch ensures z <= 0.501 and
    // r*z <= 1.001, so 96 terms suffice, even at integer r where the value
    // series terminates but its derivative continues.
    fn small_beta_score_r(&mut self, l: &Value, r: &Value, z: &Value, active: &Value) -> Value {
        let one = self.constant_like(1.0, z);
        let zero = self.constant_like(0.0, z);
        let shifted = self.compare("LT", r, &one);
        let rp1 = self.add(r, &one);
        let b = self.select(&shifted, &rp1, r);
        // (psi(b+l)-psi(b))/l, with b >= 1 and l <= .001.
        let mut psi = zero.clone();
        for (n, factorial) in [(5., 120.), (4., 24.), (3., 6.), (2., 2.), (1., 1.)] {
            let order = self.scalar(n);
            let derivative = self.chlo_binary("chlo.polygamma", &order, &b);
            let factorial = self.scalar(factorial);
            let coefficient = self.div(&derivative, &factorial);
            let product = self.mul(&psi, l);
            psi = self.add(&coefficient, &product);
        }
        let total = self.add(l, r);
        let shift = self.div(l, &total);
        let shift = self.div(&shift, r);
        let shift = self.select(&shifted, &shift, &zero);
        let budget = self.selected_terms(96, active);
        let state = self.special_loop(
            96,
            &budget,
            &[one.clone(), zero.clone(), zero.clone(), zero.clone()],
            |e, index, state| {
                let n = e.convert(index, ElemKind::Real);
                let n = e.add(&n, &one);
                let factor = e.sub(&n, r);
                let factor = e.mul(&factor, z);
                let factor = e.div(&factor, &n);
                let u = e.mul(&state[0], &factor);
                let du = e.mul(&state[1], &factor);
                let correction = e.mul(&state[0], z);
                let correction = e.div(&correction, &n);
                let du = e.sub(&du, &correction);
                let denominator = e.add(l, &n);
                let term = e.div(&u, &denominator);
                let slope = e.div(&du, &denominator);
                let sum = e.add(&state[2], &term);
                let derivative = e.add(&state[3], &slope);
                vec![u, du, sum, derivative]
            },
        );
        let scaled = self.mul(l, &state[2]);
        let denominator = self.add(&one, &scaled);
        let slope = self.div(&state[3], &denominator);
        let score = self.add(&psi, &slope);
        let score = self.mul(l, &score);
        self.add(&shift, &score)
    }

    /// Shape slopes of I_x(a,b). Differentiate both denominators in the
    /// modified Lentz iteration (DLMF 8.17.22) and sum their log derivatives.
    pub(super) fn betainc_grad(&mut self, a: &Value, b: &Value, x: &Value, shape_b: bool) -> Value {
        let a = self.convert(a, ElemKind::Real);
        let b = self.convert(b, ElemKind::Real);
        let x = self.convert(x, ElemKind::Real);
        let (a, x) = self.broadcast_pair(&a, &x);
        let (b, x) = self.broadcast_pair(&b, &x);
        let zero = self.constant_like(0.0, &x);
        let one = self.constant_like(1.0, &x);
        let two = self.scalar(2.0);
        let a_positive = self.compare("GT", &a, &zero);
        let b_positive = self.compare("GT", &b, &zero);
        let x_lower = self.compare("GE", &x, &zero);
        let x_upper = self.compare("LE", &x, &one);
        let valid = self.and(&a_positive, &b_positive);
        let valid_x = self.and(&x_lower, &x_upper);
        let valid = self.and(&valid, &valid_x);
        let finite_a = self.special_finite(&a);
        let finite_b = self.special_finite(&b);
        let finite = self.and(&finite_a, &finite_b);
        let valid = self.and(&valid, &finite);
        self.record_runtime_error(&valid, 12);
        let a = self.select(&valid, &a, &one);
        let b = self.select(&valid, &b, &one);
        // Both shape slopes vanish at x = 0 and x = 1.
        let x_positive = self.compare("GT", &x, &zero);
        let x_below_one = self.compare("LT", &x, &one);
        let interior = self.and(&x_positive, &x_below_one);
        let interior = self.and(&interior, &valid);
        let half = self.scalar(0.5);
        let x = self.select(&interior, &x, &half);
        let numerator = self.add(&a, &one);
        let sum = self.add(&a, &b);
        let denominator = self.add(&sum, &two);
        let threshold = self.div(&numerator, &denominator);
        let flip = self.compare("GT", &x, &threshold);
        let left = self.select(&flip, &b, &a);
        let right = self.select(&flip, &a, &b);
        let complement = self.sub(&one, &x);
        let z = self.select(&flip, &complement, &x);
        let total = self.add(&left, &right);
        let use_right = if shape_b {
            self.not(&flip)
        } else {
            flip.clone()
        };
        let left_plus_one = self.add(&left, &one);
        let complement = self.sub(&one, &z);
        let d = self.sub(&one, &right);
        let d = self.div(&d, &left_plus_one);
        let d = self.mul(&z, &d);
        let d = self.add(&complement, &d);
        let d = self.lentz_nonzero(&d);
        let d_r = self.div(&z, &left_plus_one);
        let right_minus_one = self.sub(&right, &one);
        let d_l = self.mul(&right_minus_one, &d_r);
        let d_l = self.div(&d_l, &left_plus_one);
        let d_r = self.neg(&d_r);
        let slope = self.select(&use_right, &d_r, &d_l);
        let log_d = self.div(&slope, &d);
        let h = self.div(&one, &d);
        let log_h = self.neg(&log_d);
        let tolerance = self.scalar(self.ratio_tolerance());
        let root = self.sqrt(&total);
        let fourth_root = self.sqrt(&root);
        let sixteen = self.scalar(16.0);
        let sixty_four = self.scalar(64.0);
        let budget = self.mul(&fourth_root, &sixteen);
        let budget = self.add(&budget, &sixty_four);
        let maximum = self.scalar(4096.0);
        let budget = self.min(&budget, &maximum);
        // C, D, H, their logarithmic derivatives, and a done flag.
        let state = self.convergent_loop(
            4096,
            &budget,
            &[one.clone(), d, h, zero.clone(), log_d, log_h, zero.clone()],
            |e, index, state| {
                let m = e.convert(index, ElemKind::Real);
                let m = e.add(&m, &one);
                let m2 = e.mul(&m, &two);
                // d_2m = m (r - m) z / ((l + 2m - 1)(l + 2m)).
                let l2m = e.add(&left, &m2);
                let l2m1 = e.sub(&l2m, &one);
                let den = e.mul(&l2m1, &l2m);
                let rm = e.sub(&right, &m);
                let mz = e.mul(&m, &z);
                let even_r = e.div(&mz, &den);
                let even = e.mul(&even_r, &rm);
                let inverse_first = e.div(&one, &l2m1);
                let inverse_second = e.div(&one, &l2m);
                let rate = e.add(&inverse_first, &inverse_second);
                let even_l = e.mul(&even, &rate);
                let even_l = e.neg(&even_l);
                // d_(2m+1) = -(l + m)(l + r + m) z / ((l + 2m)(l + 2m + 1)).
                let lm = e.add(&left, &m);
                let lrm = e.add(&total, &m);
                let l2m_next = e.add(&l2m, &one);
                let den = e.mul(&l2m, &l2m_next);
                let lmz = e.mul(&lm, &z);
                let odd_r = e.div(&lmz, &den);
                let odd_r = e.neg(&odd_r);
                let odd = e.mul(&odd_r, &lrm);
                let inverse_lm = e.div(&one, &lm);
                let inverse_lrm = e.div(&one, &lrm);
                let inverse_next = e.div(&one, &l2m_next);
                let rate = e.add(&inverse_lm, &inverse_lrm);
                let rate = e.sub(&rate, &inverse_second);
                let rate = e.sub(&rate, &inverse_next);
                let odd_l = e.mul(&odd, &rate);
                let mut s = state[..6].to_vec();
                let mut settled = Vec::new();
                for (u, u_l, u_r) in [(&even, &even_l, &even_r), (&odd, &odd_l, &odd_r)] {
                    let du = e.select(&use_right, u_r, u_l);
                    // If C' = 1 + u/C, then d log C' = (du - u d log C)/(C + u).
                    let advance = |e: &mut Self, c: &Value, log_c: &Value| {
                        let ratio = e.div(u, c);
                        let next = e.add(&one, &ratio);
                        let next = e.lentz_nonzero(&next);
                        let denominator = e.add(c, u);
                        let denominator = e.lentz_nonzero(&denominator);
                        let product = e.mul(u, log_c);
                        let numerator = e.sub(&du, &product);
                        let slope = e.div(&numerator, &denominator);
                        (next, slope)
                    };
                    let (c, log_c) = advance(e, &s[0], &s[3]);
                    let (d, log_d) = advance(e, &s[1], &s[4]);
                    let delta = e.div(&c, &d);
                    let h = e.mul(&s[2], &delta);
                    let increment = e.sub(&log_c, &log_d);
                    let log_h = e.add(&s[5], &increment);
                    let change = e.sub(&delta, &one);
                    let change = e.abs(&change);
                    let value_ok = e.compare("LE", &change, &tolerance);
                    let size = e.abs(&log_h);
                    let size = e.max(&one, &size);
                    let bound = e.mul(&tolerance, &size);
                    let change = e.abs(&increment);
                    let slope_ok = e.compare("LE", &change, &bound);
                    settled.push(e.and(&value_ok, &slope_ok));
                    s = vec![c, d, h, log_c, log_d, log_h];
                }
                let converged = e.and(&settled[0], &settled[1]);
                let done = e.compare("NE", &state[6], &zero);
                let keep = e.or(&done, &converged);
                let mut next: Vec<Value> = s
                    .iter()
                    .zip(state)
                    .map(|(new, old)| e.select(&done, old, new))
                    .collect();
                next.push(e.convert(&keep, ElemKind::Real));
                next
            },
        );
        let log_scale = self.beta_log_prefactor(&left, &right, &z);
        let log_left = self.log(&left);
        let log_h = self.log(&state[2]);
        let log_j = self.sub(&log_scale, &log_left);
        let log_j = self.add(&log_j, &log_h);
        let j = self.exp(&log_j);
        // psi(l+1) combines psi(l)+1/l without cancellation at small l.
        let origin = self.select(&use_right, &right, &left_plus_one);
        let psi = self.chlo_unary("chlo.digamma", &origin);
        let psi_total = self.chlo_unary("chlo.digamma", &total);
        let log_z = self.log(&z);
        let negative_z = self.neg(&z);
        let log_complement = self.log1p(&negative_z);
        let logarithm = self.select(&use_right, &log_complement, &log_z);
        let normalizer = self.sub(&psi_total, &psi);
        let score = self.add(&logarithm, &normalizer);
        let score = self.add(&score, &state[5]);
        let threshold = self.scalar(0.001);
        let small = self.compare("LE", &left, &threshold);
        let small = self.and(&small, &use_right);
        let small_l = self.select(&small, &left, &threshold);
        let small_r = self.select(&small, &right, &one);
        let small_z = self.select(&small, &z, &half);
        let series = self.small_beta_score_r(&small_l, &small_r, &small_z, &small);
        let score = self.select(&small, &series, &score);
        let slope = self.mul(&j, &score);
        let negative = self.neg(&slope);
        let slope = self.select(&flip, &negative, &slope);
        let slope = self.select(&interior, &slope, &zero);
        let converged = self.compare("GT", &state[6], &zero);
        let endpoint = self.not(&interior);
        let converged = self.or(&converged, &endpoint);
        let invalid = self.not(&valid);
        let status_ok = self.or(&invalid, &converged);
        self.record_runtime_error(&status_ok, 10);
        let nan = self.scalar(f64::NAN);
        self.select(&valid, &slope, &nan)
    }

    pub(super) fn regularized_beta(&mut self, a: &Value, b: &Value, x: &Value) -> Value {
        self.regularized_beta_tail(a, b, x, false, false, false)
    }

    pub(super) fn regularized_beta_tail(
        &mut self,
        a: &Value,
        b: &Value,
        x: &Value,
        upper: bool,
        logarithmic: bool,
        checked: bool,
    ) -> Value {
        let a = self.convert(a, ElemKind::Real);
        let b = self.convert(b, ElemKind::Real);
        let x = self.convert(x, ElemKind::Real);
        let (a, x) = self.broadcast_pair(&a, &x);
        let (b, x) = self.broadcast_pair(&b, &x);
        let zero = self.constant_like(0.0, &x);
        let one = self.constant_like(1.0, &x);
        let a_positive = self.compare("GT", &a, &zero);
        let b_positive = self.compare("GT", &b, &zero);
        let x_lower = self.compare("GE", &x, &zero);
        let x_upper = self.compare("LE", &x, &one);
        let valid_shapes = self.and(&a_positive, &b_positive);
        let valid_x = self.and(&x_lower, &x_upper);
        let valid = self.and(&valid_shapes, &valid_x);
        let finite_a = self.special_finite(&a);
        let finite_b = self.special_finite(&b);
        let finite_x = self.special_finite(&x);
        let finite = self.and(&finite_a, &finite_b);
        let finite = self.and(&finite, &finite_x);
        let valid = self.and(&valid, &finite);
        if checked {
            self.record_runtime_error(&valid, 12);
        }
        let a = self.select(&valid, &a, &one);
        let b = self.select(&valid, &b, &one);
        let half = self.scalar(0.5);
        let x = self.select(&valid, &x, &half);
        let two = self.scalar(2.0);
        let numerator = self.add(&a, &one);
        let sum = self.add(&a, &b);
        let denominator = self.add(&sum, &two);
        let threshold = self.div(&numerator, &denominator);
        let flip = self.compare("GT", &x, &threshold);
        let left = self.select(&flip, &b, &a);
        let right = self.select(&flip, &a, &b);
        let complement = self.sub(&one, &x);
        let z = self.select(&flip, &complement, &x);
        let interior = self.compare("GT", &z, &zero);
        let half = self.scalar(0.5);
        let z = self.select(&interior, &z, &half);
        let qab = self.add(&left, &right);
        let qap = self.add(&left, &one);
        let qam = self.sub(&left, &one);
        let initial = self.mul(&qab, &z);
        let initial = self.div(&initial, &qap);
        let initial = self.sub(&one, &initial);
        let initial = self.lentz_nonzero(&initial);
        let initial = self.div(&one, &initial);
        let tolerance = self.scalar(self.ratio_tolerance());
        let root = self.sqrt(&qab);
        let fourth_root = self.sqrt(&root);
        let sixteen = self.scalar(16.0);
        let sixty_four = self.scalar(64.0);
        let budget = self.mul(&fourth_root, &sixteen);
        let budget = self.add(&budget, &sixty_four);
        let state = self.convergent_loop(
            4096,
            &budget,
            &[one.clone(), initial.clone(), initial, zero.clone()],
            |e, index, state| {
                let m = e.convert(index, ElemKind::Real);
                let m = e.add(&m, &one);
                let m2 = e.mul(&m, &two);
                let bm = e.sub(&right, &m);
                let numerator = e.mul(&m, &bm);
                let numerator = e.mul(&numerator, &z);
                let d1 = e.add(&qam, &m2);
                let d2 = e.add(&left, &m2);
                let denominator = e.mul(&d1, &d2);
                let aa = e.div(&numerator, &denominator);
                let (c, d, h) = e.beta_lentz_step(&aa, &state[0], &state[1], &state[2]);
                let am = e.add(&left, &m);
                let abm = e.add(&qab, &m);
                let numerator = e.mul(&am, &abm);
                let numerator = e.mul(&numerator, &z);
                let numerator = e.neg(&numerator);
                let d1 = e.add(&left, &m2);
                let d2 = e.add(&qap, &m2);
                let denominator = e.mul(&d1, &d2);
                let aa = e.div(&numerator, &denominator);
                let (c, d, h) = e.beta_lentz_step(&aa, &c, &d, &h);
                let delta = e.mul(&c, &d);
                let difference = e.sub(&delta, &one);
                let difference = e.abs(&difference);
                let converged = e.compare("LE", &difference, &tolerance);
                let done = e.compare("NE", &state[3], &zero);
                let keep = e.or(&done, &converged);
                let h = e.select(&done, &state[2], &h);
                let flag = e.convert(&keep, ElemKind::Real);
                vec![c, d, h, flag]
            },
        );
        let log_scale = self.beta_log_prefactor(&left, &right, &z);
        let log_fraction = self.log(&state[2]);
        let log_left = self.log(&left);
        let log_fraction = self.sub(&log_fraction, &log_left);
        let log_value = self.add(&log_scale, &log_fraction);
        let small_threshold = self.scalar(0.01);
        let small_shape = self.compare("LT", &left, &small_threshold);
        let product = self.mul(&z, &right);
        let small_product = self.compare("LE", &product, &one);
        let use_small = self.and(&small_shape, &small_product);
        let small_a = self.scalar(0.001);
        let small_a = self.select(&use_small, &left, &small_a);
        let small_b = self.scalar(2.0);
        let small_b = self.select(&use_small, &right, &small_b);
        let small_x = self.scalar(0.25);
        let small_x = self.select(&use_small, &z, &small_x);
        let (small_log_p, small_log_q, small_done) =
            self.small_beta_logs(&small_a, &small_b, &small_x, &use_small);
        let log_value = self.select(&use_small, &small_log_p, &log_value);
        let (tail, complement) = if logarithmic {
            let direct_complement = self.special_log1mexp(&log_value);
            let complement = self.select(&use_small, &small_log_q, &direct_complement);
            (log_value.clone(), complement)
        } else {
            let tail = self.exp(&log_value);
            let complement = self.expm1(&log_value);
            let complement = self.neg(&complement);
            let small_complement = self.exp(&small_log_q);
            let complement = self.select(&use_small, &small_complement, &complement);
            (tail, complement)
        };
        let flipped = if upper { self.not(&flip) } else { flip.clone() };
        let value = self.select(&flipped, &complement, &tail);
        let endpoint = self.select(&flip, &one, &zero);
        let first_left = self.compare("EQ", &a, &one);
        let unflipped = self.not(&flip);
        let first_left = self.and(&first_left, &unflipped);
        let left_endpoint = self.mul(&b, &x);
        let endpoint = self.select(&first_left, &left_endpoint, &endpoint);
        let first_right = self.compare("EQ", &b, &one);
        let first_right = self.and(&first_right, &flip);
        let complement = self.sub(&one, &x);
        let right_delta = self.mul(&a, &complement);
        let right_endpoint = self.sub(&one, &right_delta);
        let endpoint = self.select(&first_right, &right_endpoint, &endpoint);
        let endpoint = if upper {
            self.sub(&one, &endpoint)
        } else {
            endpoint
        };
        let endpoint = if logarithmic {
            let minus_infinity = self.scalar(f64::NEG_INFINITY);
            let linear = if upper { &first_left } else { &first_right };
            let at_boundary = self.not(&interior);
            let linear = self.and(linear, &at_boundary);
            let delta = if upper { &left_endpoint } else { &right_delta };
            let delta = self.select(&linear, delta, &zero);
            let negative = self.neg(&delta);
            let finite_endpoint = self.log1p(&negative);
            self.select(&flipped, &finite_endpoint, &minus_infinity)
        } else {
            endpoint
        };
        let value = self.select(&interior, &value, &endpoint);
        let converged = self.select(&use_small, &small_done, &state[3]);
        let converged = self.compare("GT", &converged, &zero);
        let endpoint = self.not(&interior);
        let converged = self.or(&converged, &endpoint);
        let invalid = self.not(&valid);
        let status_ok = self.or(&invalid, &converged);
        if checked {
            self.record_runtime_error(&status_ok, 10);
        }
        let converged = self.and(&valid, &converged);
        let nan = self.scalar(f64::NAN);
        self.select(&converged, &value, &nan)
    }

    fn beta_lentz_step(
        &mut self,
        aa: &Value,
        c: &Value,
        d: &Value,
        h: &Value,
    ) -> (Value, Value, Value) {
        let one = self.scalar(1.0);
        let product = self.mul(aa, d);
        let d = self.add(&one, &product);
        let d = self.lentz_nonzero(&d);
        let d = self.div(&one, &d);
        let ratio = self.div(aa, c);
        let c = self.add(&one, &ratio);
        let c = self.lentz_nonzero(&c);
        let delta = self.mul(&c, &d);
        let h = self.mul(h, &delta);
        (c, d, h)
    }
}
