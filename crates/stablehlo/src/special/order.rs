//! Order derivatives on the real axis. The J and I continuation to negative
//! arguments, including the derivative of the phase, lives in the caller.

use super::*;
use std::f64::consts::PI;

impl Emitter<'_> {
    pub(in super::super) fn bessel_order_grad(
        &mut self,
        member: &str,
        order: &Value,
        x: &Value,
    ) -> Value {
        let v = self.convert(order, ElemKind::Real);
        let x = self.convert(x, ElemKind::Real);
        let (v, x) = self.broadcast_pair(&v, &x);
        let zero = self.constant_like(0.0, &x);
        let one = self.constant_like(1.0, &x);
        let x = if matches!(member, "bessel_j_grad_v" | "bessel_i_grad_v") {
            self.abs(&x)
        } else {
            x
        };
        let positive = self.compare("GT", &x, &zero);
        let safe = self.select(&positive, &x, &one);
        let slope = match member {
            "bessel_j_grad_v" => {
                let use_miller = self.use_miller(&v, &safe, 5.0);
                let miller = self.bessel_miller(&v, &safe, &use_miller, true);
                let order = self.select(&use_miller, &one, &v);
                let arg = self.select(&use_miller, &one, &safe);
                let base = self.bessel_jy_order_base(&order, &arg, false);
                self.select(&use_miller, &miller, &base)
            }
            "bessel_y_grad_v" => self.bessel_jy_order_base(&v, &safe, true),
            "bessel_i_grad_v" => self.bessel_i_order(&v, &safe),
            "bessel_k_grad_v" => {
                let n = self.abs(&v);
                let log = self.bessel_tail_log_impl(&n, &safe, 0, false, true);
                let dk = self.exp(&log);
                let negative = self.compare("LT", &v, &zero);
                let minus = self.neg(&dk);
                self.select(&negative, &minus, &dk)
            }
            _ => unreachable!(),
        };
        let nan = self.constant_like(f64::NAN, &x);
        let endpoint = if matches!(member, "bessel_j_grad_v" | "bessel_i_grad_v") {
            let at_zero = self.compare("EQ", &x, &zero);
            let vanishes = self.compare("GT", &v, &zero);
            let vanishes = self.and(&at_zero, &vanishes);
            self.select(&vanishes, &zero, &nan)
        } else {
            nan
        };
        self.select(&positive, &slope, &endpoint)
    }

    /// Integrate (c + d t) exp(v t - x sinh(t)) on the half line.
    /// The I correction has cosh(t) instead. Scale at the saddle so that
    /// the integrand remains finite for large negative orders of J and Y.
    fn order_tail(&mut self, v: &Value, x: &Value, c: &Value, d: &Value, modified: bool) -> Value {
        let zero = self.scalar(0.0);
        let one = self.scalar(1.0);
        let growth = self.max(v, &zero);
        let limit = self.scalar(50.0);
        let upper = self.add(&growth, &limit);
        let upper = self.div(&upper, x);
        let upper = self.log1p(&upper);
        let two = self.scalar(2.0);
        let upper = self.add(&upper, &two);
        let peak = if modified {
            self.neg(x)
        } else {
            let ratio = self.div(&growth, x);
            let saddle = self.asinh(&ratio);
            let value = self.bessel_tail_exponent(v, x, &saddle, 1);
            self.max(&zero, &value)
        };
        let roundoff = self.abs(&peak);
        let roundoff = self.max(&one, &roundoff);
        let integral = self.special_quad_with_roundoff(&upper, x, &zero, &roundoff, |e, t| {
            let exponent = if modified {
                let decay = e.cosh(t);
                let decay = e.mul(x, &decay);
                let vt = e.mul(v, t);
                e.sub(&vt, &decay)
            } else {
                e.bessel_tail_exponent(v, x, t, 1)
            };
            let exponent = e.sub(&exponent, &peak);
            let weight = e.exp(&exponent);
            let term = e.mul(t, d);
            let term = e.add(c, &term);
            e.mul(&weight, &term)
        });
        let magnitude = self.abs(&integral);
        let log = self.log(&magnitude);
        let log = self.add(&peak, &log);
        let value = self.exp(&log);
        let minus = self.neg(&value);
        let negative = self.compare("LT", &integral, &zero);
        self.select(&negative, &minus, &value)
    }

    /// Differentiate Schläfli's integrals (DLMF 10.9.6–7) at the signed
    /// order, avoiding reflection quotients singular at integer orders.
    pub(super) fn bessel_jy_order_base(&mut self, v: &Value, x: &Value, second: bool) -> Value {
        let zero = self.scalar(0.0);
        let one = self.scalar(1.0);
        let two = self.scalar(2.0);
        let forty = self.scalar(40.0);
        let square = self.mul(v, v);
        let limit = self.mul(&two, &square);
        let limit = self.max(&forty, &limit);
        let large = self.compare("GT", x, &limit);
        let safe = self.max(x, &limit);
        let (dj, dy) = self.bessel_hankel(v, &safe, true);
        let asymptotic = if second { dy } else { dj };
        let series = if second {
            None
        } else {
            let positive = self.compare("GE", v, &zero);
            let n = self.max(v, &zero);
            let next = self.add(&n, &one);
            let eight = self.scalar(8.0);
            let bound = self.mul(&eight, &next);
            let bound = self.sqrt(&bound);
            let five = self.scalar(5.0);
            let bound = self.max(&five, &bound);
            let small = self.compare("LT", x, &bound);
            let use_series = self.and(&small, &positive);
            let arg = self.select(&use_series, x, &one);
            let slope = self.bessel_series(&n, &arg, false, false, true);
            Some((use_series, slope))
        };
        // The panel count is shared across lanes. Exclude inactive arguments.
        let skip = if let Some((small, _)) = &series {
            self.or(small, &large)
        } else {
            large.clone()
        };
        let arg = self.select(&skip, &one, x);
        let order = self.select(&skip, &one, v);
        let pi = self.scalar(PI);
        let n = self.abs(&order);
        let frequency = self.add(&n, &arg);
        let roundoff = self.max(&frequency, &one);
        let angular = self.special_quad_with_roundoff(&pi, &arg, &frequency, &roundoff, |e, t| {
            let sine = e.sin(t);
            let xs = e.mul(&arg, &sine);
            let vt = e.mul(&order, t);
            let phase = e.sub(&xs, &vt);
            let factor = if second {
                let c = e.cos(&phase);
                e.neg(&c)
            } else {
                e.sin(&phase)
            };
            e.mul(t, &factor)
        });
        let angular = self.div(&angular, &pi);
        let (sin, cos) = self.special_sincospi(&order);
        let minus = self.neg(&order);
        let value = if second {
            let d = self.div(&cos, &pi);
            let m = self.order_tail(&minus, &arg, &sin, &d, false);
            let d = self.scalar(1.0 / PI);
            let p = self.order_tail(&order, &arg, &zero, &d, false);
            let a = self.add(&angular, &m);
            self.sub(&a, &p)
        } else {
            let c = self.neg(&cos);
            let d = self.div(&sin, &pi);
            let m = self.order_tail(&minus, &arg, &c, &d, false);
            self.add(&angular, &m)
        };
        let value = self.select(&large, &asymptotic, &value);
        if let Some((small, slope)) = series {
            self.select(&small, &slope, &value)
        } else {
            value
        }
    }

    fn bessel_i_order(&mut self, v: &Value, x: &Value) -> Value {
        let n = self.abs(v);
        let one = self.constant_like(1.0, x);
        let zero = self.constant_like(0.0, x);
        let threshold = self.scalar(64.0);
        let high = self.compare("GE", &n, &threshold);
        let above_one = self.compare("GT", x, &one);
        let uniform = self.and(&high, &above_one);
        let nu = self.select(&uniform, &n, &threshold);
        let xu = self.select(&uniform, x, &one);
        let du = self.bessel_uniform_modified_log(&nu, &xu, true, false, true);
        let du = self.exp(&du);
        let du = self.neg(&du);
        let two = self.scalar(2.0);
        let forty = self.scalar(40.0);
        let square = self.mul(&n, &n);
        let limit = self.mul(&two, &square);
        let limit = self.max(&forty, &limit);
        let large = self.compare("GT", x, &limit);
        let xl = self.max(&limit, x);
        let sum = self.bessel_modified_sum(&n, &xl, true, true);
        let sum = self.log(&sum);
        let two_pi = self.scalar(2.0 * PI);
        let factor = self.mul(&two_pi, &xl);
        let factor = self.log(&factor);
        let factor = self.div(&factor, &two);
        let log = self.sub(&xl, &factor);
        let log = self.add(&log, &sum);
        let asymptotic = self.exp(&log);
        let asymptotic = self.neg(&asymptotic);
        let skip = self.or(&uniform, &large);
        let xs = self.select(&skip, &one, x);
        let series = self.bessel_series(&n, &xs, true, false, true);
        // Near order zero the differentiated series cancels. DLMF 10.32.4
        // isolates the exponentially small term that gives -K₀ at v = 0.
        let small = self.compare("LT", &n, &one);
        let integral = self.and(&small, &above_one);
        let xi = self.min(x, &forty);
        let vi = self.min(&n, &one);
        let pi = self.scalar(PI);
        let angular = self.special_quad(&pi, &xi, &zero, |e, t| {
            let phase = e.mul(&vi, t);
            let sin = e.sin(&phase);
            let factor = e.mul(t, &sin);
            let cos = e.cos(t);
            let power = e.mul(&xi, &cos);
            let value = e.exp(&power);
            e.mul(&factor, &value)
        });
        let angular = self.div(&angular, &pi);
        let (sine, cosine) = self.special_sincospi(&vi);
        let c = self.neg(&cosine);
        let d = self.div(&sine, &pi);
        let minus = self.neg(&vi);
        let tail = self.order_tail(&minus, &xi, &c, &d, true);
        let slope = self.sub(&tail, &angular);
        let slope = self.select(&integral, &slope, &series);
        let slope = self.select(&large, &asymptotic, &slope);
        let slope = self.select(&uniform, &du, &slope);
        // Reflect I at negative order, combining both K terms before exp.
        let k = self.bessel_tail_log(&n, x, 0, false);
        // The large-x expansion loses the subdominant -K₀ near v = 0.
        let eps = self.scalar(match self.dtype {
            Dtype::F32 => f32::EPSILON as f64,
            Dtype::F64 => f64::EPSILON,
        });
        let tiny = self.compare("LT", &n, &eps);
        let restore = self.and(&tiny, &large);
        let value_k = self.exp(&k);
        let restored = self.sub(&slope, &value_k);
        let slope = self.select(&restore, &restored, &slope);
        let dk = self.bessel_tail_log_impl(&n, x, 0, false, true);
        let peak = self.max(&k, &dk);
        let (sin, cos) = self.special_sincospi(v);
        let s = self.div(&sin, &pi);
        let kd = self.sub(&dk, &peak);
        let kd = self.exp(&kd);
        let kd = self.mul(&s, &kd);
        let kv = self.sub(&k, &peak);
        let kv = self.exp(&kv);
        let kv = self.mul(&cos, &kv);
        let correction = self.sub(&kd, &kv);
        let correction = self.mul(&two, &correction);
        let magnitude = self.abs(&correction);
        let magnitude = self.log(&magnitude);
        let magnitude = self.add(&peak, &magnitude);
        let magnitude = self.exp(&magnitude);
        let negative = self.compare("LT", &correction, &zero);
        let minus = self.neg(&magnitude);
        let correction = self.select(&negative, &minus, &magnitude);
        let reflected = self.sub(&correction, &slope);
        let negative = self.compare("LT", v, &zero);
        let slope = self.select(&negative, &reflected, &slope);
        let at_zero = self.compare("EQ", v, &zero);
        let minus = self.neg(&value_k);
        self.select(&at_zero, &minus, &slope)
    }
}
