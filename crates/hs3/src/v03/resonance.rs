//! Two-body line shape with physical-sheet continuation of every channel.
use super::{array, generic_distribution, invalid, name, operand};
use crate::distribution::field_node;
use crate::{Error, Result};
use flatppl_convert::Builder;
use flatppl_core::id::NodeId;
use serde_json::Value;

fn square(b: &mut Builder, x: NodeId) -> NodeId {
    b.call("mul", &[x, x])
}

/// χ_l(u) = P_l(z)P_l(-z), u=z². For descending powers u^(l-j),
/// c_j=(l+j)!/(l-j)! * binom(2j,j)/4^j. Generate their ratios so no
/// factorial intermediate overflows before the coefficient itself.
fn barrier(b: &mut Builder, u: NodeId, l: u64) -> Result<(NodeId, NodeId)> {
    let mut coefficient = 1.0;
    let mut coefficients = vec![b.lit_real(coefficient)];
    for j in 1..=l {
        let jf = j as f64;
        coefficient *= (l - j + 1) as f64 * (l as f64 + jf) * ((2.0 * jf - 1.0) / (2.0 * jf));
        if !coefficient.is_finite() {
            return Err(Error::Unimplemented(format!(
                "l={l}: barrier polynomial coefficients exceed binary64 range"
            )));
        }
        coefficients.push(b.lit_real(coefficient));
    }
    coefficients.reverse();
    let coefficients = b.array(&coefficients);
    let denominator = b.call("polynomial", &[coefficients, u]);
    let exponent = b.lit_int(l as i64);
    let numerator = b.call("pow", &[u, exponent]);
    Ok((numerator, denominator))
}

pub(super) fn distribution(
    b: &mut Builder,
    obj: &Value,
    bounds: Option<(f64, f64)>,
) -> Result<NodeId> {
    let axis = name(obj, "mass")?;
    let mass = b.self_ref(axis);
    let resonance = operand(b, obj, "resonance")?;
    if obj["resonance"].as_f64().is_some_and(|v| v <= 0.0) {
        return Err(invalid(obj, "nonpositive resonance mass"));
    }
    let channels = array(obj, "channels")?;
    if channels.is_empty() {
        return Err(invalid(obj, "requires at least one channel"));
    }
    let zero = b.lit_real(0.0);
    let one = b.lit_real(1.0);
    let two = b.lit_real(2.0);
    // Closed observed masses receive zero weight. Keep the intermediate
    // evaluation finite at m=0 even under eager conditional evaluation.
    let positive = b.call("gt", &[mass, zero]);
    let m = b.call("ifelse", &[positive, mass, one]);
    let m2 = square(b, m);
    let mut observed = None;
    let mut real_width = zero;
    let mut imag_width = zero;
    let mut common = one;
    for (i, c) in channels.iter().enumerate() {
        let gamma = operand(b, c, "Gamma")?;
        if c["Gamma"]
            .as_f64()
            .is_some_and(|v| v < 0.0 || (i == 0 && v == 0.0))
        {
            return Err(invalid(
                obj,
                "negative width or zero observed-channel width",
            ));
        }
        if ["m1", "m2"]
            .iter()
            .any(|k| c[k].as_f64().is_some_and(|v| v < 0.0))
            || c["R"].as_f64().is_some_and(|v| v <= 0.0)
        {
            return Err(invalid(
                obj,
                "negative daughter mass or nonpositive barrier radius",
            ));
        }
        let l = match c.get("l") {
            Some(l) => l.as_u64().ok_or_else(|| {
                invalid(
                    obj,
                    "orbital angular momentum must be a nonnegative integer",
                )
            })?,
            None => 0,
        };
        let mut optional = |key: &str, default: f64| match c.get(key) {
            Some(v) => field_node(b, v),
            None => Ok(b.lit_real(default)),
        };
        let ma = optional("m1", 0.0)?;
        let mb = optional("m2", 0.0)?;
        let radius = optional("R", 3.0)?;
        let threshold = b.call("add", &[ma, mb]);
        let open = b.call("gt", &[mass, threshold]);
        // The massless S wave has exactly constant width for every m>0.
        let massless = ["m1", "m2"]
            .iter()
            .all(|k| c.get(k).is_none_or(|v| v.as_f64() == Some(0.0)));
        let (re, im, barrier_den) = if massless && l == 0 {
            (gamma, zero, one)
        } else {
            let pseudothreshold = b.call("sub", &[ma, mb]);
            let sum2 = square(b, threshold);
            let diff2 = square(b, pseudothreshold);
            let a = b.call("sub", &[m2, sum2]);
            let d = b.call("sub", &[m2, diff2]);
            let ad = b.call("mul", &[a, d]);
            let abs_ad = b.call("abs", &[ad]);
            let root = b.call("sqrt", &[abs_ad]);
            let twice_m = b.call("mul", &[two, m]);
            let q_abs = b.call("divide", &[root, twice_m]);
            let rho_abs = b.call("divide", &[root, m2]);
            let below_threshold = b.call("lt", &[mass, threshold]);
            let abs_diff = b.call("abs", &[pseudothreshold]);
            let below_pseudo = b.call("lt", &[mass, abs_diff]);
            let above_pseudo = b.call("ge", &[mass, abs_diff]);
            let imaginary = b.call("land", &[below_threshold, above_pseudo]);
            let mut width = b.call("mul", &[gamma, rho_abs]);
            let den = if l != 0 {
                let qr = b.call("mul", &[q_abs, radius]);
                let u_abs = square(b, qr);
                let minus_u = b.call("neg", &[u_abs]);
                let u = b.call("ifelse", &[imaginary, minus_u, u_abs]);
                let (num, den) = barrier(b, u, l)?;
                width = b.call("mul", &[width, num]);
                // A zero-width channel contributes no poles.
                let nonzero = b.call("gt", &[gamma, zero]);
                b.call("ifelse", &[nonzero, den, one])
            } else {
                one
            };
            let neg = b.call("neg", &[width]);
            let signed = b.call("ifelse", &[below_pseudo, neg, width]);
            let re = b.call("ifelse", &[imaginary, zero, signed]);
            let im = b.call("ifelse", &[imaginary, width, zero]);
            (re, im, den)
        };
        // Add the rational widths over one common denominator. At a pole
        // of a closed-channel barrier, the inverse propagator vanishes
        // continuously; no intermediate division by that barrier is needed.
        if i == 0 {
            observed = Some((open, re));
        } else if let Some((_, first)) = &mut observed {
            *first = b.call("mul", &[*first, barrier_den]);
        }
        let previous_re = b.call("mul", &[real_width, barrier_den]);
        let previous_im = b.call("mul", &[imag_width, barrier_den]);
        let re = b.call("mul", &[re, common]);
        let im = b.call("mul", &[im, common]);
        real_width = b.call("add", &[previous_re, re]);
        imag_width = b.call("add", &[previous_im, im]);
        common = b.call("mul", &[common, barrier_den]);
    }
    let (active, first_width) = observed.unwrap();
    let r2 = square(b, resonance);
    let dev = b.call("sub", &[r2, m2]);
    let imag_shift = b.call("mul", &[resonance, imag_width]);
    let dev = b.call("mul", &[dev, common]);
    let real_part = b.call("add", &[dev, imag_shift]);
    let imag_part = b.call("mul", &[resonance, real_width]);
    let re2 = square(b, real_part);
    let im2 = square(b, imag_part);
    let denom = b.call("add", &[re2, im2]);
    let denom = b.call("ifelse", &[active, denom, one]);
    let numerator = b.call("mul", &[m, first_width]);
    let numerator = b.call("mul", &[numerator, common]);
    let weight = b.call("divide", &[numerator, denom]);
    let body = b.call("ifelse", &[active, weight, zero]);
    generic_distribution(b, body, &[(axis, bounds)])
}
