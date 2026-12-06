//! Pointwise kernels for parameters that are functions of their own variate.
use super::{array, crystal_ball, distribution, invalid, name, operand};
use crate::Result;
use crate::distribution::field_node;
use flatppl_convert::Builder;
use flatppl_core::{BuiltinId, Node, NodeId};
use serde_json::Value;

/// HS3 places all scale and shape dependent normalizers in one integral over
/// the variate. Applying a normalized constructor at each point would insert
/// an extra point-dependent normalization factor.
pub(in super::super) fn log_kernel(
    b: &mut Builder,
    obj: &Value,
    point: NodeId,
    bounds: Option<(f64, f64)>,
) -> Result<NodeId> {
    let kind = name(obj, "type")?;
    let zero = b.lit_real(0.0);
    let one = b.lit_real(1.0);
    let minus_half = b.lit_real(-0.5);
    match kind {
        "normal_dist" | "gaussian_dist" | "lognormal_dist" => {
            let lognormal = kind == "lognormal_dist";
            let center = operand(b, obj, if lognormal { "mu" } else { "mean" })?;
            let sigma = operand(b, obj, "sigma")?;
            let coordinate = if lognormal {
                b.call("log", &[point])
            } else {
                point
            };
            let delta = b.call("sub", &[coordinate, center]);
            let z = b.call("divide", &[delta, sigma]);
            let z2 = b.call("mul", &[z, z]);
            let kernel = b.call("mul", &[minus_half, z2]);
            Ok(if lognormal {
                let positive = b.call("gt", &[point, zero]);
                let value = b.call("sub", &[kernel, coordinate]);
                let outside = b.lit_real(f64::NEG_INFINITY);
                b.call("ifelse", &[positive, value, outside])
            } else {
                kernel
            })
        }
        "generalized_normal_dist" => {
            let center = operand(b, obj, "mean")?;
            let scale = operand(b, obj, "alpha")?;
            let power = operand(b, obj, "beta")?;
            let delta = b.call("sub", &[point, center]);
            let magnitude = b.call("abs", &[delta]);
            let z = b.call("divide", &[magnitude, scale]);
            let exponent = b.call("pow", &[z, power]);
            Ok(b.call("neg", &[exponent]))
        }
        "landau_dist" => {
            let center = operand(b, obj, "mu")?;
            let sigma = operand(b, obj, "sigma")?;
            let delta = b.call("sub", &[point, center]);
            let z = b.call("divide", &[delta, sigma]);
            let standard = b.module_user_call("hepphys", "Landau", &[zero, one]);
            Ok(b.call("logdensityof", &[standard, z]))
        }
        "argus_dist" => {
            let endpoint = operand(b, obj, "resonance")?;
            let slope = operand(b, obj, "slope")?;
            let power = operand(b, obj, "power")?;
            let z = b.call("divide", &[point, endpoint]);
            let z2 = b.call("mul", &[z, z]);
            let excess = b.call("sub", &[one, z2]);
            let excess = b.call("max", &[excess, zero]);
            let powered = b.call("pow", &[excess, power]);
            let amplitude = b.call("mul", &[point, powered]);
            let log = b.call("log", &[amplitude]);
            let exponent = b.call("mul", &[slope, excess]);
            let value = b.call("add", &[log, exponent]);
            let above = b.call("ge", &[point, zero]);
            let below = b.call("le", &[point, endpoint]);
            let inside = b.call("land", &[above, below]);
            let outside = b.lit_real(f64::NEG_INFINITY);
            Ok(b.call("ifelse", &[inside, value, outside]))
        }
        "exponential_dist" => {
            let c = operand(b, obj, "c")?;
            let exponent = b.call("mul", &[point, c]);
            Ok(b.call("neg", &[exponent]))
        }
        "poisson_dist" | "poisson_continuous_dist" => {
            let rate = operand(b, obj, "mean")?;
            let law = b.module_user_call("hepphys", "ContinuedPoisson", &[rate]);
            Ok(b.call("logdensityof", &[law, point]))
        }
        "crystalball_dist" | "crystalball_doublesided_dist" => crystal_ball(b, obj, bounds, true),
        "relativistic_breit_wigner_dist" | "polynomial_dist" | "chebychev_dist" => {
            // Recover the existing unnormalized shape before substituting
            // function-valued coefficients into the outer density callback.
            let norm = distribution(b, obj, bounds)?;
            match b.m.node(norm) {
                Node::Call(call) if call.head.builtin() == Some(BuiltinId::Normalize) => {
                    let shape = call.args[0];
                    Ok(b.call("logdensityof", &[shape, point]))
                }
                _ => Err(invalid(obj, "expected a normalized kernel")),
            }
        }
        "multivariate_normal_dist" => {
            let rows = array(obj, "covariances")?
                .iter()
                .map(|row| {
                    let columns = row
                        .as_array()
                        .ok_or_else(|| invalid(obj, "expected a covariance row"))?;
                    let entries = columns
                        .iter()
                        .map(|v| field_node(b, v))
                        .collect::<Result<Vec<_>>>()?;
                    Ok(b.array(&entries))
                })
                .collect::<Result<Vec<_>>>()?;
            let rows = b.array(&rows);
            let cov = b.call("rowstack", &[rows]);
            let mean = array(obj, "mean")?
                .iter()
                .map(|v| field_node(b, v))
                .collect::<Result<Vec<_>>>()?;
            let mean = b.array(&mean);
            let delta = b.call("sub", &[point, mean]);
            let solution = b.call("linsolve", &[cov, delta]);
            let row = b.call("transpose", &[delta]);
            let squared = b.call("mul", &[row, solution]);
            Ok(b.call("mul", &[minus_half, squared]))
        }
        _ => Err(invalid(
            obj,
            "missing pointwise kernel for a variate-dependent parameter",
        )),
    }
}
