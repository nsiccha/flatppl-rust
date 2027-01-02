//! Real-order Bessel and Airy functions, DLMF 10.2.2, 10.9.6–7, 10.25.2,
//! 10.32.9, 10.17 and 10.40. Integral rules use composite Gauss–Legendre.
//! Miller's recurrence avoids cancellation in J when the order exceeds x/2.

use super::*;

#[path = "order.rs"]
mod order;

impl Emitter<'_> {
    pub(super) fn bessel_principal_parts(
        &mut self,
        member: &str,
        order: &Value,
        x: &Value,
    ) -> (Value, Value) {
        let derivative = member.strip_suffix("_grad_v");
        let magnitude = if derivative.is_some() {
            self.bessel_order_grad(member, order, x)
        } else {
            self.bessel_real(member, order, x)
        };
        let (sine, cosine) = self.special_sincospi(order);
        let zero = self.scalar(0.0);
        let negative = self.compare("LT", x, &zero);
        let real_part = self.mul(&cosine, &magnitude);
        let imag_part = self.mul(&sine, &magnitude);
        let cosine_zero = self.compare("EQ", &cosine, &zero);
        let sine_zero = self.compare("EQ", &sine, &zero);
        let absolute = self.abs(&magnitude);
        let infinity = self.constant_like(f64::INFINITY, &magnitude);
        let infinite = self.compare("EQ", &absolute, &infinity);
        let zero_real = self.and(&cosine_zero, &infinite);
        let zero_imag = self.and(&sine_zero, &infinite);
        let real_part = self.select(&zero_real, &zero, &real_part);
        let imag_part = self.select(&zero_imag, &zero, &imag_part);
        // On the cut, differentiate the factor exp(iπv) even at integer v.
        let (real_part, imag_part) = if let Some(base) = derivative {
            let b = self.bessel_real(base, order, x);
            let pi = self.scalar(std::f64::consts::PI);
            let b = self.mul(&b, &pi);
            let sin_b = self.mul(&sine, &b);
            let cos_b = self.mul(&cosine, &b);
            let sin_b = self.select(&sine_zero, &zero, &sin_b);
            let cos_b = self.select(&cosine_zero, &zero, &cos_b);
            (self.sub(&real_part, &sin_b), self.add(&imag_part, &cos_b))
        } else {
            (real_part, imag_part)
        };
        (
            self.select(&negative, &real_part, &magnitude),
            self.select(&negative, &imag_part, &zero),
        )
    }
    fn special_quad(
        &mut self,
        upper: &Value,
        template: &Value,
        frequency: &Value,
        f: impl FnMut(&mut Self, &Value) -> Value,
    ) -> Value {
        let one = self.scalar(1.0);
        self.special_quad_with_roundoff(upper, template, frequency, &one, f)
    }

    fn special_quad_with_roundoff(
        &mut self,
        upper: &Value,
        template: &Value,
        frequency: &Value,
        roundoff: &Value,
        mut f: impl FnMut(&mut Self, &Value) -> Value,
    ) -> Value {
        // Resolve the oscillation before testing global
        // refinement. The roundoff floor scales with the integral of |f|.
        let four = self.scalar(4.0);
        let minimum = self.scalar(32.0);
        let requested = self.div(frequency, &four);
        let requested = self.ceil(&requested);
        let requested = self.max(&requested, &minimum);
        let rank = shape(&requested.ty).len();
        let requested = self.axes_view(
            &requested,
            Axes {
                batch: 0,
                layers: if rank == 0 { vec![] } else { vec![rank] },
            },
        );
        let panels = self.reduce_max(&requested);
        let (coarse, _) = self.gauss_legendre16(upper, template, &panels, 65536, &mut f);
        let two = self.scalar(2.0);
        let panels = self.mul(&panels, &two);
        let (fine, magnitude) = self.gauss_legendre16(upper, template, &panels, 65536, &mut f);
        let eps = self.scalar(match self.dtype {
            Dtype::F32 => 32.0 * f32::EPSILON as f64,
            Dtype::F64 => 32.0 * f64::EPSILON,
        });
        let eps = self.mul(&eps, roundoff);
        let mut previous = coarse;
        let mut fine = fine;
        let mut magnitude = magnitude;
        let mut panels = panels;
        let mut chosen = self.scalar(f64::NAN);
        let mut accepted = self.bool_value_const(false);
        // Three known trip-count refinements preserve reverse AD in Enzyme.
        // Each failed certificate remains a failure, never an unchecked value.
        for refinement in 0..3 {
            let difference = self.sub(&fine, &previous);
            let difference = self.abs(&difference);
            let tolerance = self.mul(&eps, &magnitude);
            let passed = self.compare("LE", &difference, &tolerance);
            let not_accepted = self.not(&accepted);
            let take = self.and(&not_accepted, &passed);
            chosen = self.select(&take, &fine, &chosen);
            accepted = self.or(&accepted, &passed);
            if refinement < 2 {
                previous = fine;
                panels = self.mul(&panels, &two);
                (fine, magnitude) = self.gauss_legendre16(upper, template, &panels, 65536, &mut f);
            }
        }
        chosen
    }

    fn special_sincospi(&mut self, x: &Value) -> (Value, Value) {
        let half = self.scalar(0.5);
        let shifted = self.add(x, &half);
        let n = self.floor(&shifted);
        let fraction = self.sub(x, &n);
        let half = self.scalar(0.5);
        let two = self.scalar(2.0);
        let one = self.scalar(1.0);
        let half_n = self.mul(&n, &half);
        let half_n = self.floor(&half_n);
        let even = self.mul(&half_n, &two);
        let parity = self.sub(&n, &even);
        let parity = self.mul(&parity, &two);
        let sign = self.sub(&one, &parity);
        let pi = self.scalar(std::f64::consts::PI);
        let angle = self.mul(&fraction, &pi);
        let sine = self.sin(&angle);
        let sine = self.mul(&sine, &sign);
        let abs_fraction = self.abs(&fraction);
        let complement = self.sub(&half, &abs_fraction);
        let complement = self.mul(&complement, &pi);
        let cosine = self.sin(&complement);
        let cosine = self.mul(&cosine, &sign);
        (sine, cosine)
    }

    fn bessel_series(
        &mut self,
        order: &Value,
        x: &Value,
        modified: bool,
        logarithmic: bool,
        order_grad: bool,
    ) -> Value {
        let one = self.constant_like(1.0, x);
        let zero = self.constant_like(0.0, x);
        let half = self.scalar(0.5);
        let half_x = self.mul(x, &half);
        let square = self.mul(&half_x, &half_x);
        let square = if modified { square } else { self.neg(&square) };
        let tolerance = self.scalar(match self.dtype {
            Dtype::F32 => f32::EPSILON as f64,
            Dtype::F64 => f64::EPSILON,
        });
        let scale = self.scalar(match self.dtype {
            Dtype::F32 => 1e15,
            Dtype::F64 => 1e150,
        });
        let inverse_scale = self.div(&one, &scale);
        let log_scale = self.log(&scale);
        let half_order = self.mul(order, &half);
        let order_square = self.mul(&half_order, &half_order);
        let positive_square = self.mul(&half_x, &half_x);
        let radius = self.add(&order_square, &positive_square);
        let radius = self.sqrt(&radius);
        let denominator = self.add(&radius, &half_order);
        let peak = self.div(&positive_square, &denominator);
        let peak_plus_one = self.add(&peak, &one);
        let spread = self.sqrt(&peak_plus_one);
        let twelve = self.scalar(12.0);
        let spread = self.mul(&spread, &twelve);
        let sixty_four = self.scalar(64.0);
        let budget = self.add(&peak, &spread);
        let budget = self.add(&budget, &sixty_four);
        let logx = self.log(&half_x);
        let op1 = self.add(order, &one);
        let mut initial = vec![one.clone(), one.clone(), zero.clone(), zero.clone()];
        if order_grad {
            // The kth term's order derivative is the term times
            // log(x/2) - ψ(v+k+1). Update the latter by recurrence.
            let psi = self.chlo_unary("chlo.digamma", &op1);
            let score = self.sub(&logx, &psi);
            initial.extend([score.clone(), score]);
        }
        let state = self.special_loop(4096, &budget, &initial, |e, index, state| {
            let k = e.convert(index, ElemKind::Real);
            let k = e.add(&k, &one);
            let vk = e.add(order, &k);
            let denominator = e.mul(&vk, &k);
            let factor = e.div(&square, &denominator);
            let term = e.mul(&state[0], &factor);
            let sum = e.add(&state[1], &term);
            let mag_term = e.abs(&term);
            let mag_sum = e.abs(&sum);
            let bound = e.mul(&tolerance, &mag_sum);
            let converged = e.compare("LE", &mag_term, &bound);
            let done = e.compare("NE", &state[3], &zero);
            let keep = e.or(&done, &converged);
            let sum = e.select(&done, &state[1], &sum);
            let large = e.compare("GT", &mag_sum, &scale);
            let factor = e.select(&large, &inverse_scale, &one);
            let sum = e.mul(&sum, &factor);
            let scaled_term = e.mul(&term, &factor);
            let term = e.select(&keep, &zero, &scaled_term);
            let add_scale = e.select(&large, &log_scale, &zero);
            let saved_scale = e.add(&state[2], &add_scale);
            let flag = e.convert(&keep, ElemKind::Real);
            let mut next = vec![term, sum, saved_scale, flag];
            if order_grad {
                let step = e.div(&one, &vk);
                let score = e.sub(&state[4], &step);
                let partial = e.mul(&scaled_term, &score);
                let old = e.mul(&state[5], &factor);
                let slope = e.add(&old, &partial);
                next.extend([score, slope]);
            }
            next
        });
        let power = self.mul(order, &logx);
        let gamma = self.lgamma(&op1);
        let log_value = self.sub(&power, &gamma);
        let total = &state[if order_grad { 5 } else { 1 }];
        let magnitude = self.abs(total);
        let log_sum = self.log(&magnitude);
        let log_value = self.add(&log_value, &log_sum);
        let log_value = self.add(&log_value, &state[2]);
        let value = if logarithmic {
            log_value
        } else {
            self.exp(&log_value)
        };
        let negative = self.compare("LT", total, &zero);
        let minus = self.neg(&value);
        let value = self.select(&negative, &minus, &value);
        let converged = self.compare("GT", &state[3], &zero);
        let nan = self.scalar(f64::NAN);
        self.select(&converged, &value, &nan)
    }

    fn bessel_hankel(&mut self, order: &Value, x: &Value, order_grad: bool) -> (Value, Value) {
        let one = self.constant_like(1.0, x);
        let zero = self.constant_like(0.0, x);
        let four = self.scalar(4.0);
        let square = self.mul(order, order);
        let mu = self.mul(&square, &four);
        let mut initial = vec![one.clone(), one, zero.clone()];
        if order_grad {
            initial.extend([zero.clone(), zero.clone(), zero.clone()]);
        }
        let axes = self.axes_of(&initial[0]);
        let state = self.matrix_loop(32, 0, &initial, |e, index, state| {
            let state: Vec<_> = state.iter().map(|v| e.axes_view(v, axes.clone())).collect();
            let k = e.convert(index, ElemKind::Real);
            let one = e.scalar(1.0);
            let two = e.scalar(2.0);
            let four = e.scalar(4.0);
            let eight = e.scalar(8.0);
            let k = e.add(&k, &one);
            let odd = e.mul(&k, &two);
            let odd = e.sub(&odd, &one);
            let odd = e.mul(&odd, &odd);
            let numerator = e.sub(&mu, &odd);
            let denominator = e.mul(&eight, &k);
            let denominator = e.mul(&denominator, x);
            let factor = e.div(&numerator, &denominator);
            let term = e.mul(&state[0], &factor);
            let half_k = e.div(&k, &two);
            let floor_half = e.floor(&half_k);
            let twice = e.mul(&floor_half, &two);
            let rem2 = e.sub(&k, &twice);
            let is_even = e.compare("EQ", &rem2, &zero);
            let quarter = e.div(&k, &four);
            let quarter = e.floor(&quarter);
            let multiples = e.mul(&quarter, &four);
            let rem4 = e.sub(&k, &multiples);
            let positive = e.compare("LE", &rem4, &one);
            let minus = e.neg(&term);
            let signed = e.select(&positive, &term, &minus);
            let p_term = e.select(&is_even, &signed, &zero);
            let q_term = e.select(&is_even, &zero, &signed);
            let p = e.add(&state[1], &p_term);
            let q = e.add(&state[2], &q_term);
            let mut next = vec![term, p, q];
            if order_grad {
                // Use the product rule. A zero coefficient at a half-integer
                // order need not have zero derivative.
                let denom = e.mul(&k, x);
                let dr = e.div(order, &denom);
                let a = e.mul(&dr, &state[0]);
                let b = e.mul(&factor, &state[3]);
                let dt = e.add(&a, &b);
                let minus = e.neg(&dt);
                let signed = e.select(&positive, &dt, &minus);
                let dp = e.select(&is_even, &signed, &zero);
                let dq = e.select(&is_even, &zero, &signed);
                next.extend([dt, e.add(&state[4], &dp), e.add(&state[5], &dq)]);
            }
            next
        });
        let state: Vec<_> = state
            .iter()
            .map(|v| self.axes_view(v, axes.clone()))
            .collect();
        let pi = self.scalar(std::f64::consts::PI);
        let half_pi = self.scalar(std::f64::consts::FRAC_PI_2);
        let quarter_pi = self.scalar(std::f64::consts::FRAC_PI_4);
        let shift = self.mul(order, &half_pi);
        let phase = self.sub(x, &shift);
        let phase = self.sub(&phase, &quarter_pi);
        let cosine = self.cos(&phase);
        let sine = self.sin(&phase);
        let (p, q) = if order_grad {
            let dp = self.mul(&half_pi, &state[2]);
            let dq = self.mul(&half_pi, &state[1]);
            (self.add(&state[4], &dp), self.sub(&state[5], &dq))
        } else {
            (state[1].clone(), state[2].clone())
        };
        let pc = self.mul(&p, &cosine);
        let qs = self.mul(&q, &sine);
        let ps = self.mul(&p, &sine);
        let qc = self.mul(&q, &cosine);
        let j = self.sub(&pc, &qs);
        let y = self.add(&ps, &qc);
        let two = self.scalar(2.0);
        let denominator = self.mul(&pi, x);
        let scale = self.div(&two, &denominator);
        let scale = self.sqrt(&scale);
        (self.mul(&scale, &j), self.mul(&scale, &y))
    }

    fn bessel_tail_log(&mut self, order: &Value, x: &Value, kind: u8, scaled: bool) -> Value {
        self.bessel_tail_log_impl(order, x, kind, scaled, false)
    }

    fn bessel_tail_log_impl(
        &mut self,
        order: &Value,
        x: &Value,
        kind: u8,
        scaled: bool,
        order_grad: bool,
    ) -> Value {
        let actual_order = order;
        let actual_x = x;
        let one = self.constant_like(1.0, x);
        let uniform_threshold = self.scalar(64.0);
        let use_uniform = if kind == 0 {
            self.compare("GE", order, &uniform_threshold)
        } else {
            self.bool_value_const(false)
        };
        let safe_order = self.select(&use_uniform, &one, order);
        let safe_x = self.select(&use_uniform, &one, x);
        let order = &safe_order;
        let x = &safe_x;
        let two = self.scalar(2.0);
        let forty = self.scalar(40.0);
        let square = self.mul(order, order);
        let cutoff = self.mul(&two, &square);
        let cutoff = self.max(&cutoff, &forty);
        let quadrature_x = if kind == 0 {
            self.min(x, &cutoff)
        } else {
            x.clone()
        };
        let x = &quadrature_x;
        let zero = self.scalar(0.0);
        let one = self.scalar(1.0);
        let two = self.scalar(2.0);
        let fifty = self.scalar(50.0);
        let ratio = self.div(order, x);
        let saddle = if kind == 2 {
            self.add(&zero, &zero)
        } else {
            self.asinh(&ratio)
        };
        let at_zero = self.bessel_tail_exponent(order, x, &zero, kind);
        let at_saddle = self.bessel_tail_exponent(order, x, &saddle, kind);
        let peak = self.max(&at_zero, &at_saddle);
        let upper = self.add(order, &fifty);
        let upper = self.div(&upper, x);
        let upper = self.log1p(&upper);
        let upper = self.add(&upper, &two);
        let upper = self.max(&upper, &one);
        let frequency = self.scalar(0.0);
        // Exponent normalization subtracts numbers of size |peak|. Its
        // absolute rounding floor survives even when the normalized integrand
        // is near one, so refinement must account for that conditioning.
        let roundoff = self.abs(&peak);
        let roundoff = self.max(&roundoff, &one);
        let value = self.special_quad_with_roundoff(&upper, x, &frequency, &roundoff, |e, t| {
            let exponent = e.bessel_tail_exponent(order, x, t, kind);
            let exponent = e.sub(&exponent, &peak);
            let value = e.exp(&exponent);
            if order_grad {
                // d cosh(vt)/dv = t tanh(vt) cosh(vt).
                let vt = e.mul(order, t);
                let ratio = e.tanh(&vt);
                let weight = e.mul(t, &ratio);
                e.mul(&weight, &value)
            } else {
                value
            }
        });
        let log_value = self.log(&value);
        let log_value = self.add(&peak, &log_value);
        let log_value = if kind == 0 {
            let safe_large = self.max(&safe_x, &cutoff);
            let asymptotic = self.bessel_k_asymptotic_log(order, &safe_large, order_grad);
            let large = self.compare("GT", &safe_x, &cutoff);
            self.select(&large, &asymptotic, &log_value)
        } else {
            log_value
        };
        let log_value = if kind == 0 {
            let uniform_order = self.select(&use_uniform, actual_order, &uniform_threshold);
            let uniform_x = self.select(&use_uniform, actual_x, &one);
            let uniform = self.bessel_uniform_modified_log(
                &uniform_order,
                &uniform_x,
                false,
                true,
                order_grad,
            );
            self.select(&use_uniform, &uniform, &log_value)
        } else {
            log_value
        };
        if kind == 0 && !scaled {
            self.sub(&log_value, actual_x)
        } else {
            log_value
        }
    }

    /// DLMF 10.40.1–2. I alternates the signs of the K coefficients.
    /// For an order derivative return the magnitude of the differentiated sum.
    fn bessel_modified_sum(
        &mut self,
        order: &Value,
        x: &Value,
        modified_i: bool,
        order_grad: bool,
    ) -> Value {
        let one = self.constant_like(1.0, x);
        let four = self.scalar(4.0);
        let square = self.mul(order, order);
        let mu = self.mul(&four, &square);
        let axes = self.axes_of(&one);
        let mut initial = vec![one.clone(), one.clone()];
        if order_grad {
            let zero = self.constant_like(0.0, x);
            initial.extend([zero.clone(), zero]);
        }
        let state = self.matrix_loop(32, 0, &initial, |e, index, state| {
            let state: Vec<_> = state.iter().map(|v| e.axes_view(v, axes.clone())).collect();
            let k = e.convert(index, ElemKind::Real);
            let k = e.add(&k, &one);
            let two = e.scalar(2.0);
            let eight = e.scalar(8.0);
            let odd = e.mul(&two, &k);
            let odd = e.sub(&odd, &one);
            let odd = e.mul(&odd, &odd);
            let numerator = e.sub(&mu, &odd);
            let denominator = e.mul(&eight, &k);
            let denominator = e.mul(&denominator, x);
            let ratio = e.div(&numerator, &denominator);
            let factor = if modified_i { e.neg(&ratio) } else { ratio };
            let term = e.mul(&state[0], &factor);
            let sum = e.add(&state[1], &term);
            let mut next = vec![term, sum];
            if order_grad {
                // I decreases in v, so propagate the negative derivative for I.
                let kx = e.mul(&k, x);
                let dr = e.div(order, &kx);
                let dt = e.mul(&state[0], &dr);
                let carry = e.mul(&state[2], &factor);
                let dt = e.add(&dt, &carry);
                let ds = e.add(&state[3], &dt);
                next.extend([dt, ds]);
            }
            next
        });
        self.axes_view(&state[if order_grad { 3 } else { 1 }], axes)
    }

    fn bessel_k_asymptotic_log(&mut self, order: &Value, x: &Value, order_grad: bool) -> Value {
        let sum = self.bessel_modified_sum(order, x, false, order_grad);
        let log_sum = self.log(&sum);
        let logx = self.log(x);
        let constant = self.scalar((std::f64::consts::PI / 2.0).ln());
        let normalization = self.sub(&constant, &logx);
        let half = self.scalar(0.5);
        let normalization = self.mul(&half, &normalization);
        self.add(&normalization, &log_sum)
    }

    fn bessel_tail(&mut self, order: &Value, x: &Value, kind: u8) -> Value {
        let logarithm = self.bessel_tail_log(order, x, kind, false);
        self.exp(&logarithm)
    }

    // kind 0: K, 1: growing Y correction, 2: decaying J/Y correction.
    fn bessel_tail_exponent(&mut self, order: &Value, x: &Value, t: &Value, kind: u8) -> Value {
        let logx = self.log(x);
        let log_two = self.scalar(std::f64::consts::LN_2);
        let base = self.sub(&logx, &log_two);
        let forward = self.add(&base, t);
        let forward = self.exp(&forward);
        let backward = self.sub(&base, t);
        let backward = self.exp(&backward);
        let vt = self.mul(order, t);
        if kind == 0 {
            // cosh(t)-1 = expm1(t)^2/(2 exp(t)); subtracting x*cosh(t)
            // from the peak would erase the scaled integral at large x.
            let difference = self.expm1(t);
            let square = self.mul(&difference, &difference);
            let exponential = self.exp(t);
            let two = self.scalar(2.0);
            let denominator = self.mul(&two, &exponential);
            let coshm1 = self.div(&square, &denominator);
            let decay = self.mul(x, &coshm1);
            let decay = self.neg(&decay);
            let magnitude = self.abs(&vt);
            let minus_two = self.scalar(-2.0);
            let correction = self.mul(&magnitude, &minus_two);
            let correction = self.exp(&correction);
            let correction = self.log1p(&correction);
            let logcosh = self.add(&magnitude, &correction);
            let logcosh = self.sub(&logcosh, &log_two);
            self.add(&decay, &logcosh)
        } else {
            let decay = self.sub(&backward, &forward);
            if kind == 1 {
                self.add(&decay, &vt)
            } else {
                self.sub(&decay, &vt)
            }
        }
    }

    fn bessel_j_base(&mut self, order: &Value, x: &Value) -> Value {
        let ten = self.scalar(10.0);
        let one = self.scalar(1.0);
        let eight = self.scalar(8.0);
        let op1 = self.add(order, &one);
        let limit = self.mul(&eight, &op1);
        let limit = self.sqrt(&limit);
        let limit = self.max(&limit, &ten);
        let xs = self.min(x, &limit);
        let series = self.bessel_series(order, &xs, false, false, false);
        let use_series = self.compare("LT", x, &limit);
        let pi = self.scalar(std::f64::consts::PI);
        let two = self.scalar(2.0);
        let forty = self.scalar(40.0);
        let square = self.mul(order, order);
        let cutoff = self.mul(&two, &square);
        let cutoff = self.max(&cutoff, &forty);
        let large = self.compare("GT", x, &cutoff);
        let safe_large = self.max(x, &cutoff);
        // Quadrature uses one panel count across the batch. A lane evaluated
        // by another method must not inflate that count for its neighbours.
        let frequency = self.add(order, x);
        let zero = self.scalar(0.0);
        let skip = self.or(&large, &use_series);
        let frequency = self.select(&skip, &zero, &frequency);
        let integral = self.special_quad(&pi, x, &frequency, |e, t| {
            let phase = e.mul(order, t);
            let sin = e.sin(t);
            let phase2 = e.mul(x, &sin);
            let phase = e.sub(&phase, &phase2);
            e.cos(&phase)
        });
        let (sinpi, _) = self.special_sincospi(order);
        let tail = self.bessel_tail(order, x, 2);
        let tail = self.mul(&sinpi, &tail);
        let integral = self.sub(&integral, &tail);
        let integral = self.div(&integral, &pi);
        let (asymptotic, _) = self.bessel_hankel(order, &safe_large, false);
        let value = self.select(&large, &asymptotic, &integral);
        self.select(&use_series, &series, &value)
    }

    fn bessel_positive_j(&mut self, order: &Value, x: &Value) -> Value {
        let base = self.bessel_j_base(order, x);
        let use_miller = self.use_miller(order, x, 10.0);
        let miller = self.bessel_miller(order, x, &use_miller, false);
        self.select(&use_miller, &miller, &base)
    }

    fn use_miller(&mut self, order: &Value, x: &Value, small: f64) -> Value {
        let eight = self.scalar(8.0);
        let one = self.scalar(1.0);
        let large_order = self.compare("GT", order, &eight);
        let half = self.scalar(0.5);
        let half_x = self.mul(x, &half);
        let order_above = self.compare("GT", order, &half_x);
        let use_miller = self.and(&large_order, &order_above);
        let square = self.mul(x, x);
        let limit = self.add(order, &one);
        let limit = self.mul(&limit, &eight);
        let not_series = self.compare("GE", &square, &limit);
        let small = self.scalar(small);
        let not_small = self.compare("GE", x, &small);
        let not_series = self.and(&not_series, &not_small);
        self.and(&use_miller, &not_series)
    }

    // Differentiate the Miller recurrence before normalizing at the larger
    // of two adjacent orders. Common scale factors cancel in the ratio.
    fn bessel_miller(
        &mut self,
        order: &Value,
        x: &Value,
        active: &Value,
        order_grad: bool,
    ) -> Value {
        let one = self.scalar(1.0);
        let order = &self.select(active, order, &one);
        let x = &self.select(active, x, &one);
        let integer = self.floor(order);
        let fraction = self.sub(order, &integer);
        let next_fraction = self.add(&fraction, &one);
        let top = self.max(order, x);
        let top = self.ceil(&top);
        let forty = self.scalar(40.0);
        let extra = self.mul(&forty, x);
        let extra = self.sqrt(&extra);
        let extra = self.ceil(&extra);
        let thirty_two = self.scalar(32.0);
        let extra = self.add(&extra, &thirty_two);
        let top = self.add(&top, &extra);
        let zero = self.constant_like(0.0, x);
        let initial_one = self.constant_like(1.0, x);
        let scale = self.scalar(match self.dtype {
            Dtype::F32 => 1e20,
            Dtype::F64 => 1e150,
        });
        let inverse_scale = self.div(&one, &scale);
        let mut initial = vec![initial_one, zero.clone(), zero.clone()];
        if order_grad {
            initial.extend([zero.clone(), zero.clone(), zero.clone()]);
        }
        let state = self.special_loop(4096, &top, &initial, |e, index, state| {
            let i = e.convert(index, ElemKind::Real);
            let n = e.sub(&top, &i);
            let active = e.compare("GT", &n, &zero);
            let n = e.max(&n, &zero);
            let target = e.compare("EQ", &n, &integer);
            let selected = e.select(&target, &state[0], &state[2]);
            let nf = e.add(&n, &fraction);
            let two = e.scalar(2.0);
            let coefficient = e.mul(&two, &nf);
            let coefficient = e.div(&coefficient, x);
            let current = e.mul(&coefficient, &state[0]);
            let current = e.sub(&current, &state[1]);
            let magnitude = e.abs(&current);
            let large = e.compare("GT", &magnitude, &scale);
            let factor = e.select(&large, &inverse_scale, &one);
            let current = e.mul(&current, &factor);
            let next = e.mul(&state[0], &factor);
            let selected = e.mul(&selected, &factor);
            let current = e.select(&active, &current, &state[0]);
            let next = e.select(&active, &next, &state[1]);
            let selected = e.select(&active, &selected, &state[2]);
            let mut values = vec![current, next, selected];
            if order_grad {
                let ds = e.select(&target, &state[3], &state[5]);
                let dc = e.mul(&coefficient, &state[3]);
                let dc = e.sub(&dc, &state[4]);
                let slope = e.div(&two, x);
                let slope = e.mul(&slope, &state[0]);
                let dc = e.add(&dc, &slope);
                for (i, value) in [dc, state[3].clone(), ds].iter().enumerate() {
                    let scaled = e.mul(value, &factor);
                    values.push(e.select(&active, &scaled, &state[i + 3]));
                }
            }
            values
        });
        let a0 = self.abs(&state[0]);
        let a1 = self.abs(&state[1]);
        let normalize_zero = self.compare("GT", &a0, &a1);
        let denominator = self.select(&normalize_zero, &state[0], &state[1]);
        let nu = self.select(&normalize_zero, &fraction, &next_fraction);
        let normalization = self.bessel_j_base(&nu, x);
        let ratio = self.div(&state[2], &denominator);
        if !order_grad {
            return self.mul(&ratio, &normalization);
        }
        let dn = self.bessel_jy_order_base(&nu, x, false);
        let dd = self.select(&normalize_zero, &state[3], &state[4]);
        let product = self.mul(&ratio, &dd);
        let dr = self.sub(&state[5], &product);
        let dr = self.div(&dr, &denominator);
        let left = self.mul(&dr, &normalization);
        let right = self.mul(&ratio, &dn);
        self.add(&left, &right)
    }

    fn bessel_positive_y(&mut self, order: &Value, x: &Value) -> Value {
        let pi = self.scalar(std::f64::consts::PI);
        let two = self.scalar(2.0);
        let forty = self.scalar(40.0);
        let square = self.mul(order, order);
        let cutoff = self.mul(&two, &square);
        let cutoff = self.max(&cutoff, &forty);
        let large = self.compare("GT", x, &cutoff);
        let safe_large = self.max(x, &cutoff);
        // Quadrature uses one panel count across the batch. A lane evaluated
        // by another method must not inflate that count for its neighbours.
        let frequency = self.add(order, x);
        let zero = self.scalar(0.0);
        let frequency = self.select(&large, &zero, &frequency);
        let integral = self.special_quad(&pi, x, &frequency, |e, t| {
            let sine = e.sin(t);
            let left = e.mul(x, &sine);
            let right = e.mul(order, t);
            let phase = e.sub(&left, &right);
            e.sin(&phase)
        });
        let (_, cospi) = self.special_sincospi(order);
        let positive = self.bessel_tail(order, x, 1);
        let negative = self.bessel_tail(order, x, 2);
        let correction = self.mul(&cospi, &negative);
        let integral = self.sub(&integral, &positive);
        let integral = self.sub(&integral, &correction);
        let value = self.div(&integral, &pi);
        let (_, asymptotic) = self.bessel_hankel(order, &safe_large, false);
        self.select(&large, &asymptotic, &value)
    }

    /// DLMF 10.41.3 and 10.41.9, ten Debye terms for order >=64.
    fn bessel_uniform_modified_log(
        &mut self,
        order: &Value,
        x: &Value,
        modified_i: bool,
        scaled: bool,
        order_grad: bool,
    ) -> Value {
        let one = self.constant_like(1.0, x);
        let largest = self.max(order, x);
        let ratio_order = self.div(order, &largest);
        let ratio_x = self.div(x, &largest);
        let square_order = self.mul(&ratio_order, &ratio_order);
        let square_x = self.mul(&ratio_x, &ratio_x);
        let radius = self.add(&square_order, &square_x);
        let radius = self.sqrt(&radius);
        let radius = self.mul(&largest, &radius);
        let t = self.div(order, &radius);
        let ratio = self.div(order, x);
        let saddle = self.asinh(&ratio);
        let exponent = if scaled {
            let xr = self.div(x, &radius);
            let denominator = self.add(&one, &xr);
            let numerator = self.mul(order, &t);
            self.div(&numerator, &denominator)
        } else {
            radius.clone()
        };
        let shift = self.mul(order, &saddle);
        let exponent = self.sub(&exponent, &shift);
        let exponent = if modified_i {
            exponent
        } else {
            self.neg(&exponent)
        };
        let mut coefficients = vec![1.0];
        let inverse = self.div(&one, order);
        let inverse = if modified_i {
            inverse
        } else {
            self.neg(&inverse)
        };
        let mut inverse_power = one.clone();
        let mut sum = one;
        let mut slope = self.constant_like(0.0, x);
        let dt = if order_grad {
            let xr = self.div(x, &radius);
            let square = self.mul(&xr, &xr);
            self.div(&square, &radius)
        } else {
            slope.clone()
        };
        for k in 1..=10 {
            let mut next = vec![0.0; coefficients.len() + 3];
            for (p, &c) in coefficients.iter().enumerate() {
                next[p + 1] += c * (p as f64 / 2.0 + 1.0 / (8.0 * (p + 1) as f64));
                next[p + 3] -= c * (p as f64 / 2.0 + 5.0 / (8.0 * (p + 3) as f64));
            }
            coefficients = next;
            inverse_power = self.mul(&inverse_power, &inverse);
            let polynomial = crate::registry::horner(self, &t, &coefficients);
            let term = self.mul(&polynomial, &inverse_power);
            sum = self.add(&sum, &term);
            if order_grad {
                let dc: Vec<_> = coefficients
                    .iter()
                    .enumerate()
                    .skip(1)
                    .map(|(i, c)| i as f64 * c)
                    .collect();
                let du = crate::registry::horner(self, &t, &dc);
                let du = self.mul(&du, &dt);
                let k = self.scalar(k as f64);
                let k = self.div(&k, order);
                let change = self.mul(&polynomial, &k);
                let change = self.sub(&du, &change);
                let change = self.mul(&change, &inverse_power);
                slope = self.add(&slope, &change);
            }
        }
        let log_sum = self.log(&sum);
        let log_radius = self.log(&radius);
        let constant = self.scalar((2.0 * std::f64::consts::PI).ln());
        let normalization = self.add(&log_radius, &constant);
        let half = self.scalar(0.5);
        let normalization = self.mul(&half, &normalization);
        let value = self.sub(&exponent, &normalization);
        let mut value = self.add(&value, &log_sum);
        if order_grad {
            // d(r - v asinh(v/x))/dv = -asinh(v/x). Keep the
            // magnitude in log space even when the primal overflows.
            let norm = self.mul(&half, &t);
            let norm = self.div(&norm, &radius);
            let slope = self.div(&slope, &sum);
            let slope = self.sub(&slope, &norm);
            let slope = if modified_i {
                self.sub(&saddle, &slope)
            } else {
                self.add(&saddle, &slope)
            };
            let log_slope = self.log(&slope);
            value = self.add(&value, &log_slope);
        }
        if modified_i {
            value
        } else {
            let log_pi = self.scalar(std::f64::consts::PI.ln());
            self.add(&value, &log_pi)
        }
    }

    fn bessel_small_i_log(&mut self, order: &Value, x: &Value, scaled: bool) -> Value {
        let one = self.constant_like(1.0, x);
        let zero = self.constant_like(0.0, x);
        let half = self.scalar(0.5);
        let half_x = self.mul(x, &half);
        let square = self.mul(&half_x, &half_x);
        let axes = self.axes_of(&one);
        let state = self.matrix_loop(32, 0, &[one.clone(), zero], |e, index, state| {
            let state: Vec<_> = state.iter().map(|v| e.axes_view(v, axes.clone())).collect();
            let k = e.convert(index, ElemKind::Real);
            let k = e.add(&k, &one);
            let denominator = e.add(order, &k);
            let denominator = e.mul(&denominator, &k);
            let factor = e.div(&square, &denominator);
            let term = e.mul(&state[0], &factor);
            let sum = e.add(&state[1], &term);
            vec![term, sum]
        });
        let sum = self.axes_view(&state[1], axes);
        let log_sum = self.log1p(&sum);
        let logx = self.log(&half_x);
        let power = self.mul(order, &logx);
        let threshold = self.scalar(0.125);
        let small_order = self.compare("LT", order, &threshold);
        let safe_order = self.min(order, &threshold);
        let gamma_ratio = self.special_log_gamma1p_over_a(&safe_order);
        let gamma_small = self.mul(&safe_order, &gamma_ratio);
        let op1 = self.add(order, &one);
        let gamma = self.lgamma(&op1);
        let gamma = self.select(&small_order, &gamma_small, &gamma);
        let value = self.sub(&power, &gamma);
        let value = self.add(&value, &log_sum);
        if scaled { self.sub(&value, x) } else { value }
    }

    fn bessel_positive_i(
        &mut self,
        order: &Value,
        x: &Value,
        logarithmic: bool,
        scaled: bool,
    ) -> Value {
        if logarithmic {
            let one = self.constant_like(1.0, x);
            let threshold = self.scalar(64.0);
            let large_order = self.compare("GE", order, &threshold);
            let small_x = self.compare("LE", x, &one);
            let ordinary_x = self.not(&small_x);
            let use_uniform = self.and(&large_order, &ordinary_x);
            let uniform_order = self.select(&use_uniform, order, &threshold);
            let uniform_x = self.select(&use_uniform, x, &one);
            let uniform =
                self.bessel_uniform_modified_log(&uniform_order, &uniform_x, true, scaled, false);
            let safe_small = self.min(x, &one);
            let small = self.bessel_small_i_log(order, &safe_small, scaled);
            let special = self.or(&small_x, &use_uniform);
            let ordinary_order = self.select(&special, &one, order);
            let ordinary_x = self.select(&special, &one, x);
            let ordinary = self.bessel_positive_i_base(&ordinary_order, &ordinary_x, true, scaled);
            let value = self.select(&use_uniform, &uniform, &ordinary);
            return self.select(&small_x, &small, &value);
        }
        self.bessel_positive_i_base(order, x, logarithmic, scaled)
    }

    fn bessel_positive_i_base(
        &mut self,
        order: &Value,
        x: &Value,
        logarithmic: bool,
        scaled: bool,
    ) -> Value {
        let square = self.mul(order, order);
        let two = self.scalar(2.0);
        let forty = self.scalar(40.0);
        let cutoff = self.mul(&two, &square);
        let cutoff = self.max(&cutoff, &forty);
        let safe_series = self.min(x, &cutoff);
        let series = self.bessel_series(order, &safe_series, true, logarithmic, false);
        let series = if scaled {
            self.sub(&series, &safe_series)
        } else {
            series
        };
        let safe_large = self.max(x, &cutoff);
        let sum = self.bessel_modified_sum(order, &safe_large, true, false);
        let two_pi = self.scalar(2.0 * std::f64::consts::PI);
        let denominator = self.mul(&two_pi, &safe_large);
        let log_denominator = self.log(&denominator);
        let half = self.scalar(0.5);
        let log_denominator = self.mul(&half, &log_denominator);
        let log_sum = self.log(&sum);
        let log_value = if scaled {
            self.neg(&log_denominator)
        } else {
            self.sub(&safe_large, &log_denominator)
        };
        let log_value = self.add(&log_value, &log_sum);
        let asymptotic = if logarithmic {
            log_value
        } else {
            self.exp(&log_value)
        };
        let large = self.compare("GT", x, &cutoff);
        self.select(&large, &asymptotic, &series)
    }

    pub(super) fn bessel_modified_log(
        &mut self,
        order: &Value,
        x: &Value,
        modified_i: bool,
        scaled: bool,
    ) -> Value {
        let order = self.convert(order, ElemKind::Real);
        let x = self.convert(x, ElemKind::Real);
        let (order, x) = self.broadcast_pair(&order, &x);
        let zero = self.constant_like(0.0, &x);
        let one = self.constant_like(1.0, &x);
        let positive = self.compare("GT", &x, &zero);
        let safe_x = self.select(&positive, &x, &one);
        let value = if modified_i {
            let safe_order = self.max(&order, &zero);
            self.bessel_positive_i(&safe_order, &safe_x, true, scaled)
        } else {
            let order = self.abs(&order);
            self.bessel_tail_log(&order, &safe_x, 0, scaled)
        };
        let value = if modified_i {
            let order_zero = self.compare("EQ", &order, &zero);
            let minus_infinity = self.constant_like(f64::NEG_INFINITY, &x);
            let endpoint = self.select(&order_zero, &zero, &minus_infinity);
            self.select(&positive, &value, &endpoint)
        } else {
            let infinity = self.constant_like(f64::INFINITY, &x);
            self.select(&positive, &value, &infinity)
        };
        let valid = if modified_i {
            let nonnegative_order = self.compare("GE", &order, &zero);
            let nonnegative_x = self.compare("GE", &x, &zero);
            self.and(&nonnegative_order, &nonnegative_x)
        } else {
            self.compare("GE", &x, &zero)
        };
        let finite_order = self.special_finite(&order);
        let finite_x = self.special_finite(&x);
        let finite = self.and(&finite_order, &finite_x);
        let valid = self.and(&valid, &finite);
        self.record_runtime_error(&valid, 12);
        let not_nan = self.compare("EQ", &value, &value);
        let invalid = self.not(&valid);
        let converged = self.or(&invalid, &not_nan);
        self.record_runtime_error(&converged, 10);
        let nan = self.constant_like(f64::NAN, &x);
        self.select(&valid, &value, &nan)
    }

    // I_0 and I_1 occur together in the von Mises score. Their derivatives
    // also use I_{-1} and I_2. For these fixed integer orders I_{-n} = I_n.
    fn scaled_i_low_order(&mut self, n: f64, x: &Value) -> Value {
        // At the split the first omitted terms for both polynomials are
        // below the target relative precision. They decrease away from it.
        let (cut, degree, tail) = match self.dtype {
            Dtype::F32 => (12.0, 19, 10),
            Dtype::F64 => (24.0, 40, 22),
        };
        // DLMF 10.25.2 in (x/16)^2. All terms have the same sign.
        // Keep both polynomials in range even on the inactive branch.
        let split = self.scalar(cut);
        let small = self.compare("LE", x, &split);
        let lo = self.select(&small, x, &split);
        let hi = self.select(&small, &split, x);
        let mut a = [1.0; 41];
        for i in 1..=degree {
            let k = i as f64;
            a[i] = a[i - 1] * (64.0 / (k * (k + n)));
        }
        let scale = self.scalar(1.0 / 16.0);
        let z = self.mul(&lo, &scale);
        let z = self.mul(&z, &z);
        let mut series = crate::registry::horner(self, &z, &a[..=degree]);
        for i in 1..=n as usize {
            let factor = self.scalar(0.5 / i as f64);
            let factor = self.mul(&factor, &lo);
            series = self.mul(&series, &factor);
        }
        let negative = self.neg(&lo);
        let decay = self.exp(&negative);
        let series = self.mul(&decay, &series);

        // DLMF 10.40.1, 10.17.1. Cancel exp(x) analytically and avoid
        // multiplying 2π by x before taking the square root.
        let mut b = [1.0; 23];
        for i in 1..=tail {
            let k = i as f64;
            b[i] = b[i - 1] * (((2.0 * k - 1.0).powi(2) - 4.0 * n * n) / (8.0 * k));
        }
        let one = self.scalar(1.0);
        let inv = self.div(&one, &hi);
        let poly = crate::registry::horner(self, &inv, &b[..=tail]);
        let scale = self.scalar(std::f64::consts::TAU.sqrt().recip());
        let poly = self.mul(&poly, &scale);
        let root = self.sqrt(&hi);
        let asymptotic = self.div(&poly, &root);
        self.select(&small, &series, &asymptotic)
    }

    pub(super) fn bessel_real(&mut self, member: &str, order: &Value, x: &Value) -> Value {
        let order = self.convert(order, ElemKind::Real);
        let fixed = self.constant_real(&order).map(f64::abs);
        let x = self.convert(x, ElemKind::Real);
        let (order, x) = self.broadcast_pair(&order, &x);
        let positive = self.abs(&x);
        let zero = self.constant_like(0.0, &positive);
        let one = self.constant_like(1.0, &positive);
        let negative_order = self.compare("LT", &order, &zero);
        let minus_order = self.neg(&order);
        let n = self.select(&negative_order, &minus_order, &order);
        let is_positive = self.compare("GT", &positive, &zero);
        let safe_x = self.select(&is_positive, &positive, &one);
        let (sinpi, cospi) = self.special_sincospi(&order);
        let reflected_order = self.select(&negative_order, &n, &one);
        let value = match (member, fixed) {
            ("bessel_i_scaled", Some(v @ (0.0 | 1.0 | 2.0))) => self.scaled_i_low_order(v, &safe_x),
            ("bessel_k", _) => self.bessel_tail(&n, &safe_x, 0),
            ("bessel_y", _) => {
                let base = self.bessel_positive_y(&n, &safe_x);
                let j = self.bessel_positive_j(&n, &safe_x);
                let c = self.mul(&cospi, &base);
                let s = self.mul(&sinpi, &j);
                let reflected = self.sub(&c, &s);
                self.select(&negative_order, &reflected, &base)
            }
            ("bessel_i" | "bessel_i_scaled", _) => {
                let scaled = member == "bessel_i_scaled";
                let base = if scaled {
                    let logarithm = self.bessel_positive_i(&n, &safe_x, true, true);
                    self.exp(&logarithm)
                } else {
                    self.bessel_positive_i(&n, &safe_x, false, false)
                };
                let k = if scaled {
                    let logarithm = self.bessel_tail_log(&reflected_order, &safe_x, 0, false);
                    let logarithm = self.sub(&logarithm, &safe_x);
                    let maximum = self.scalar(match self.dtype {
                        Dtype::F32 => (f32::MAX as f64).ln(),
                        Dtype::F64 => f64::MAX.ln(),
                    });
                    let overflows = self.compare("GT", &logarithm, &maximum);
                    let integer = self.compare("EQ", &sinpi, &zero);
                    let zero_correction = self.and(&integer, &overflows);
                    let logarithm = self.select(&zero_correction, &zero, &logarithm);
                    self.exp(&logarithm)
                } else {
                    self.bessel_tail(&reflected_order, &safe_x, 0)
                };
                let coefficient = self.scalar(2.0 / std::f64::consts::PI);
                let coefficient = self.mul(&coefficient, &sinpi);
                let correction = self.mul(&coefficient, &k);
                let reflected = self.sub(&base, &correction);
                self.select(&negative_order, &reflected, &base)
            }
            _ => {
                let base = self.bessel_positive_j(&n, &safe_x);
                let y = self.bessel_positive_y(&reflected_order, &safe_x);
                let c = self.mul(&cospi, &base);
                let s = self.mul(&sinpi, &y);
                let reflected = self.add(&c, &s);
                self.select(&negative_order, &reflected, &base)
            }
        };
        let order_zero = self.compare("EQ", &order, &zero);
        let at_zero = if member == "bessel_k" {
            self.constant_like(f64::INFINITY, &positive)
        } else if member == "bessel_y" {
            self.constant_like(f64::NEG_INFINITY, &positive)
        } else {
            let integer = self.compare("EQ", &sinpi, &zero);
            let noninteger = self.not(&integer);
            let diverges = self.and(&negative_order, &noninteger);
            let negative_sine = self.compare("LT", &sinpi, &zero);
            let infinity = self.constant_like(f64::INFINITY, &positive);
            let minus_infinity = self.neg(&infinity);
            let divergent = self.select(&negative_sine, &infinity, &minus_infinity);
            let endpoint = self.select(&order_zero, &one, &zero);
            let half = self.scalar(0.5);
            let linear = self.mul(&half, &x);
            let linear = if member == "bessel_j" {
                self.mul(&linear, &cospi)
            } else {
                linear
            };
            let first_order = self.compare("EQ", &n, &one);
            let first_order = self.and(&integer, &first_order);
            let endpoint = self.select(&first_order, &linear, &endpoint);
            self.select(&diverges, &divergent, &endpoint)
        };
        let value = self.select(&is_positive, &value, &at_zero);
        if member == "bessel_i_scaled" {
            let finite_order = self.special_finite(&order);
            let finite_x = self.special_finite(&x);
            let valid = self.and(&finite_order, &finite_x);
            self.record_runtime_error(&valid, 12);
            let not_nan = self.compare("EQ", &value, &value);
            let invalid = self.not(&valid);
            let converged = self.or(&invalid, &not_nan);
            self.record_runtime_error(&converged, 10);
            let nan = self.constant_like(f64::NAN, &value);
            self.select(&valid, &value, &nan)
        } else {
            value
        }
    }

    pub(super) fn airy_ai(&mut self, x: &Value, derivative: bool) -> Value {
        let x = self.convert(x, ElemKind::Real);
        let magnitude = self.abs(&x);
        let one = self.scalar(1.0);
        let near_origin = self.compare("LT", &magnitude, &one);
        let magnitude = self.select(&near_origin, &one, &magnitude);
        // DLMF 9.6. For Ai' the orders change from ±1/3 to ±2/3.
        let order = if derivative { 2.0 / 3.0 } else { 1.0 / 3.0 };
        let nu = self.scalar(order);
        let root = self.sqrt(&magnitude);
        let z = self.mul(&magnitude, &root);
        let coefficient = self.scalar(2.0 / 3.0);
        let z = self.mul(&z, &coefficient);
        let zero = self.scalar(0.0);
        let (nu, z) = self.broadcast_pair(&nu, &z);
        let log_k = self.bessel_tail_log(&nu, &z, 0, false);
        let scale = if derivative { &magnitude } else { &root };
        let constant = self.scalar((std::f64::consts::PI * 3.0_f64.sqrt()).ln());
        let log_scale = self.log(scale);
        let log_scale = self.sub(&log_scale, &constant);
        let log_positive = self.add(&log_k, &log_scale);
        let positive = self.exp(&log_positive);
        let positive = if derivative {
            self.neg(&positive)
        } else {
            positive
        };
        // Reflect J_{-ν} once. Neither fractional order needs Miller recursion.
        let j = self.bessel_j_base(&nu, &z);
        let y = self.bessel_positive_y(&nu, &z);
        let half = self.scalar(0.5);
        let factor = self.scalar(if derivative {
            3.0_f64.sqrt() / 6.0
        } else {
            -3.0_f64.sqrt() / 6.0
        });
        let j = self.mul(&half, &j);
        let y = self.mul(&factor, &y);
        let negative = self.add(&j, &y);
        let negative = self.mul(scale, &negative);
        let is_positive = self.compare("GT", &x, &zero);
        let value = self.select(&is_positive, &positive, &negative);
        // Ai''(x) = x Ai(x). This entire series retains Ai'(0) and avoids
        // multiplying singular fractional-order Bessels by sqrt(x) near zero.
        let mut coefficients = [0.0; 33];
        coefficients[0] = 0.355_028_053_887_817_2;
        coefficients[1] = -0.258_819_403_792_806_8;
        for n in 3..coefficients.len() {
            coefficients[n] = coefficients[n - 3] / (n * (n - 1)) as f64;
        }
        if derivative {
            for n in 1..coefficients.len() {
                coefficients[n - 1] = n as f64 * coefficients[n];
            }
            coefficients[32] = 0.0;
        }
        let mut series = self.scalar(coefficients[32]);
        for &coefficient in coefficients[..32].iter().rev() {
            series = self.mul(&series, &x);
            let coefficient = self.scalar(coefficient);
            series = self.add(&series, &coefficient);
        }
        self.select(&near_origin, &series, &value)
    }
}
