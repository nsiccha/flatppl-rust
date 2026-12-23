//! Evaluate independent constraints with one array operation per family.
use super::{Lower, Observation};
use crate::Result;
use crate::v03::{kind, primitives, string};
use flatppl_convert::Builder;
use flatppl_core::NodeId;
use serde_json::Value;

impl Lower<'_, '_> {
    pub(super) fn bounded_normal_observation(
        &mut self,
        obj: &Value,
        axes: &crate::v03::axes::Axes,
        point: NodeId,
    ) -> Result<Option<Observation>> {
        // A single-factor product has the same scalar density at a point.
        let mut obj = obj;
        while kind(obj)? == "product_dist"
            && let [Value::String(name)] = crate::v03::array(obj, "factors")?
        {
            obj = self.doc.dist(name)?;
        }
        if !matches!(kind(obj)?, "normal_dist" | "gaussian_dist") {
            return Ok(None);
        }
        let x = string(obj, "x")?;
        let Some((lo, hi)) = self.range(x, axes)? else {
            return Ok(None);
        };
        if !lo.is_finite() || !hi.is_finite() || lo >= hi {
            return Ok(None);
        }
        for name in primitives::references(obj)? {
            if self.doc.variables_of(&name)?.iter().any(|v| v == x) {
                return Ok(None);
            }
        }
        let mu = self.scalar(&obj["mean"])?;
        let sigma = self.scalar(&obj["sigma"])?;
        Ok(Some(Observation::LogPotential(bounded_normal(
            &mut self.b,
            lo,
            hi,
            point,
            mu,
            sigma,
        ))))
    }

    pub(super) fn constraint_array(&mut self, components: &[Value]) -> Result<Option<Observation>> {
        let [first, _, ..] = components else {
            return Ok(None);
        };
        let ty = kind(first)?;
        let normal = matches!(ty, "normal_dist" | "gaussian_dist");
        if !normal && !matches!(ty, "poisson_dist" | "poisson_continuous_dist") {
            return Ok(None);
        }
        let bounds = self.range(string(first, "x")?, &vec![])?;
        if let Some((lo, hi)) = bounds
            && (!normal || !lo.is_finite() || !hi.is_finite() || lo >= hi)
        {
            return Ok(None);
        }
        let mut fixed = true;
        for c in components {
            let x = string(c, "x")?;
            fixed &= self.ctx.fixed.contains_key(x);
            if self.range(x, &vec![])? != bounds {
                return Ok(None);
            }
            for name in primitives::references(c)? {
                if self.doc.variables_of(&name)?.iter().any(|v| v == x) {
                    return Ok(None);
                }
            }
        }
        let mut column = |key: &str| -> Result<NodeId> {
            let values = components
                .iter()
                .map(|c| self.scalar(&c[key]))
                .collect::<Result<Vec<_>>>()?;
            Ok(self.b.array(&values))
        };
        let point = column("x")?;
        let mu = column("mean")?;
        let measure = if normal {
            let sigma = column("sigma")?;
            if let Some((lo, hi)) = bounds {
                let x = self.b.self_ref("x");
                let m = self.b.self_ref("mu");
                let s = self.b.self_ref("sigma");
                let score = bounded_normal(&mut self.b, lo, hi, x, m, s);
                let score =
                    crate::expr::wrap_callback(&mut self.b, score, &["x", "mu", "sigma"], false)
                        .function;
                let terms = self.b.call("broadcast", &[score, point, mu, sigma]);
                return Ok(Some(Observation::LogPotential(
                    self.b.call("sum", &[terms]),
                )));
            }
            let normal = self.b.call_head("Normal");
            self.b.call("broadcast", &[normal, mu, sigma])
        } else {
            let poisson = if ty == "poisson_dist" {
                self.b.call_head("Poisson")
            } else {
                self.b.module_call("hepphys", "ContinuedPoisson")
            };
            self.b.call("broadcast", &[poisson, mu])
        };
        let term = Observation::Sample { measure, point };
        Ok(Some(if fixed {
            term
        } else {
            Observation::LogPotential(self.log_value(term))
        }))
    }
}

/// Log density of a Normal restricted to [lo, hi]. Reflect a right-tail
/// interval before subtracting CDFs so both endpoints cannot round to one.
fn bounded_normal(
    b: &mut Builder,
    lo: f64,
    hi: f64,
    x: NodeId,
    mu: NodeId,
    sigma: NodeId,
) -> NodeId {
    let center = b.lit_real(lo.midpoint(hi));
    let lo = b.lit_real(lo);
    let hi = b.lit_real(hi);
    let flip = b.call("lt", &[mu, center]);
    let mut log_phi = |left, right| {
        let u = b.call("sub", &[left, mu]);
        let v = b.call("sub", &[mu, right]);
        let z = b.call("ifelse", &[flip, v, u]);
        let z = b.call("divide", &[z, sigma]);
        b.module_user_call("specfun", "log_ndtr", &[z])
    };
    let a = log_phi(lo, hi);
    let z = log_phi(hi, lo);
    let ratio = b.call("sub", &[a, z]);
    let correction = b.call("log1mexp", &[ratio]);
    let log_mass = b.call("add", &[z, correction]);
    let normal = b.call_head("Normal");
    let args = b.call_fields("record", &[("mu", mu), ("sigma", sigma)]);
    let log_pdf = b.call("builtin_logdensityof", &[normal, args, x]);
    let score = b.call("sub", &[log_pdf, log_mass]);
    let lower = b.call("ge", &[x, lo]);
    let upper = b.call("le", &[x, hi]);
    let inside = b.call("land", &[lower, upper]);
    let inf = b.call_head("inf");
    let outside = b.call("neg", &[inf]);
    b.call("ifelse", &[inside, score, outside])
}
