//! HS3 0.3 HistFactory predictions and their explicit constraint requirements.
mod batch;
use super::{array, axes::bin_count};
use crate::{Error, Result};
pub(super) use batch::{Columns, bind_rates};
use flatppl_convert::Builder;
use flatppl_core::id::NodeId;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(super) struct References {
    /// Each parameter has exactly one constraint requirement, possibly absent.
    pub(super) parameters: BTreeMap<String, Option<String>>,
    pub(super) custom_functions: BTreeSet<String>,
}

pub(super) type Channels<'a> = BTreeMap<&'a str, Channel<'a>>;

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Combination {
    Add,
    Mult,
}

#[derive(Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Curve {
    Poly1,
    Poly2,
    Poly6,
    Exp,
}

#[derive(Clone, Copy)]
struct Interpolation {
    combination: Combination,
    inside: Curve,
    outside: Curve,
}

fn invalid(message: &str) -> Error {
    Error::Unsupported(format!("HistFactory: {message}"))
}

fn field<'a, T: Deserialize<'a>>(object: &'a Value, key: &str) -> Result<T> {
    let v = object
        .get(key)
        .ok_or_else(|| invalid(&format!("missing `{key}`")))?;
    T::deserialize(v).map_err(|e| invalid(&format!("`{key}`: {e}")))
}

fn numbers(object: &Value, key: &str, bins: usize) -> Result<Vec<f64>> {
    let values: Vec<f64> = field(object, key)?;
    if values.len() != bins {
        return Err(invalid(&format!("`{key}` must have {bins} entries")));
    }
    Ok(values)
}

fn unique_name<'a>(object: &'a Value, names: &mut BTreeSet<&'a str>) -> Result<()> {
    if object.get("name").is_some() {
        let name = field(object, "name")?;
        if !names.insert(name) {
            return Err(invalid(&format!("duplicate name `{name}`")));
        }
    }
    Ok(())
}

impl Interpolation {
    fn parse(value: &Value) -> Result<Self> {
        use Curve::*;
        let combination = field(value, "type")?;
        let inside = field(value, "in")?;
        let out: Option<Curve> = field(value, "out")?;
        let outside = out.unwrap_or(inside);
        if outside == Poly6
            || (inside == Poly6 && outside == Poly2)
            || (combination == Combination::Add
                && (inside == Exp || (inside == Poly6 && outside == Exp)))
        {
            return Err(invalid("undefined interpolation combination"));
        }
        Ok(Self {
            combination,
            inside,
            outside,
        })
    }

    /// The FlatPPL three-point functions take response anchors directly.
    fn standard_member(self) -> Option<&'static str> {
        use Curve::*;
        match (self.inside, self.outside) {
            (Poly1, Poly1 | Poly2) => Some("interp_pwlin"),
            (Exp, Exp) => Some("interp_pwexp"),
            (Poly2, Poly1) => Some("interp_poly2_lin"),
            (Poly6, Poly1) => Some("interp_poly6_lin"),
            (Poly6, Exp) => Some("interp_poly6_exp"),
            _ => None,
        }
    }

    fn center(self) -> f64 {
        match self.combination {
            Combination::Add => 0.0,
            Combination::Mult => 1.0,
        }
    }

    fn anchors(self, nominal: f64, low: f64, high: f64) -> Result<[f64; 2]> {
        let endpoints = [low, high].map(|v| match self.combination {
            Combination::Add => v - nominal,
            Combination::Mult => v / nominal,
        });
        if endpoints.iter().any(|v| !v.is_finite()) {
            return Err(invalid("undefined interpolation anchor"));
        }
        for x in endpoints {
            if (self.inside == Curve::Exp && x <= 0.0)
                || (self.inside == Curve::Poly6 && self.outside == Curve::Exp && x < 0.0)
                || (matches!(self.inside, Curve::Poly1 | Curve::Poly2)
                    && self.outside == Curve::Exp
                    && x == 0.0)
            {
                return Err(invalid(
                    "exponential interpolation has no unique solution at this anchor",
                ));
            }
        }
        Ok(endpoints)
    }
}

enum Modifier<'a> {
    Factor(&'a str),
    BinFactors(Vec<&'a str>),
    NormSystematic(&'a str, Interpolation, [f64; 2]),
    ShapeSystematic(&'a str, Interpolation, Vec<[f64; 2]>),
}

struct Sample<'a> {
    nominal: Vec<f64>,
    modifiers: Vec<Modifier<'a>>,
}

pub(super) struct Channel<'a> {
    bins: usize,
    samples: Vec<Sample<'a>>,
    pub(super) references: References,
}

impl<'a> Channel<'a> {
    pub(super) fn parse(object: &'a Value) -> Result<Self> {
        let bins = bin_count(object)?;
        if array(object, "axes")?
            .iter()
            .any(|a| a.get("categories").is_some())
        {
            return Err(invalid("HistFactory requires numeric binned axes"));
        }
        let default_interp = object
            .get("default_interpolation")
            .map(Interpolation::parse)
            .transpose()?;
        let mut references = References::default();
        let mut sample_names = BTreeSet::new();
        let mut stat_parameters = None;
        let mut samples = Vec::new();
        for sample in array(object, "samples")? {
            unique_name(sample, &mut sample_names)?;
            let data = &sample["data"];
            let nominal = numbers(data, "contents", bins)?;
            if data.get("errors").is_some()
                && numbers(data, "errors", bins)?.iter().any(|&v| v < 0.)
            {
                return Err(invalid("negative sample uncertainty"));
            }
            let mut modifiers = Vec::new();
            for modifier in array(sample, "modifiers")? {
                let kind: &str = field(modifier, "type")?;
                let interpolation = modifier.get("interpolation");
                if interpolation.is_some() && !matches!(kind, "histosys" | "normsys") {
                    return Err(invalid("only histosys and normsys allow interpolation"));
                }
                if modifier.get("constraint").is_some() {
                    return Err(invalid(
                        "0.3 modifier constraints must be distribution names in `constraints`",
                    ));
                }
                if kind == "custom" {
                    let name: &str = field(modifier, "name")?;
                    if ["parameters", "data", "constraints"]
                        .iter()
                        .any(|key| modifier.get(key).is_some())
                    {
                        return Err(invalid("custom modifiers use only their named function"));
                    }
                    references.custom_functions.insert(name.into());
                    modifiers.push(Modifier::Factor(name));
                    continue;
                }

                let expected = match kind {
                    "normfactor" | "normsys" | "histosys" => 1,
                    "staterror" | "shapefactor" | "shapesys" => bins,
                    other => return Err(Error::UnknownModifier(other.into())),
                };
                let params: Vec<&str> = field(modifier, "parameters")?;
                if params.len() != expected {
                    return Err(invalid(&format!(
                        "{kind} needs {expected} parameter entries"
                    )));
                }
                let constraints: Vec<Option<&str>> = if modifier.get("constraints").is_some() {
                    field(modifier, "constraints")?
                } else {
                    vec![None; expected]
                };
                if constraints.len() != expected {
                    return Err(invalid(
                        "constraints and parameters must have equal lengths",
                    ));
                }
                for (&name, constraint) in params.iter().zip(constraints) {
                    let constraint = constraint.map(str::to_owned);
                    if let Some(previous) = references
                        .parameters
                        .insert(name.into(), constraint.clone())
                        && previous != constraint
                    {
                        return Err(Error::IncompatibleConstraint {
                            parameter: name.into(),
                        });
                    }
                }
                if kind == "staterror" {
                    if stat_parameters.as_ref().is_some_and(|p| p != &params) {
                        return Err(invalid(
                            "staterror parameters must be shared across samples",
                        ));
                    }
                    stat_parameters.get_or_insert_with(|| params.clone());
                }
                let item = match kind {
                    "normsys" | "histosys" => {
                        let interp = interpolation
                            .map(Interpolation::parse)
                            .transpose()?
                            .or(default_interp)
                            .ok_or_else(|| invalid("missing modifier or default interpolation"))?;
                        let d = &modifier["data"];
                        if kind == "normsys" {
                            Modifier::NormSystematic(
                                params[0],
                                interp,
                                interp.anchors(1.0, field(d, "lo")?, field(d, "hi")?)?,
                            )
                        } else {
                            let lo = numbers(&d["lo"], "contents", bins)?;
                            let hi = numbers(&d["hi"], "contents", bins)?;
                            let anchors = nominal
                                .iter()
                                .zip(lo)
                                .zip(hi)
                                .map(|((&n, l), h)| interp.anchors(n, l, h))
                                .collect::<Result<_>>()?;
                            Modifier::ShapeSystematic(params[0], interp, anchors)
                        }
                    }
                    _ if modifier.get("data").is_some() => {
                        return Err(invalid(&format!("{kind} has no modifier data in 0.3")));
                    }
                    "normfactor" => Modifier::Factor(params[0]),
                    _ => Modifier::BinFactors(params),
                };
                modifiers.push(item);
            }
            samples.push(Sample { nominal, modifiers });
        }
        Ok(Self {
            bins,
            samples,
            references,
        })
    }
}

fn vector(b: &mut Builder<'_>, values: impl Iterator<Item = f64>) -> NodeId {
    let nodes: Vec<_> = values.map(|v| b.lit_real(v)).collect();
    b.array(&nodes)
}

fn broadcast(b: &mut Builder<'_>, op: &str, left: NodeId, right: NodeId) -> NodeId {
    let head = b.call_head(op);
    b.call("broadcast", &[head, left, right])
}

// ROOT sets PiecewiseInterpolation::positiveDefinite on the shape before
// multiplying by scale factors. A signal strength can itself be negative.
fn nonnegative_shape(b: &mut Builder, value: NodeId) -> NodeId {
    let zero = b.lit_real(0.0);
    broadcast(b, "max", value, zero)
}

pub(super) fn yields(
    b: &mut Builder<'_>,
    channel: &Channel<'_>,
    cols: &mut Columns,
    clip_shapes: bool,
) -> Result<NodeId> {
    let mut total = None;
    for (i, sample) in channel.samples.iter().enumerate() {
        let mut value = cols.reals(b, &format!("nominal_{i}"), &sample.nominal);
        let mut shifted = false;
        let mut factors = Vec::new();
        for (j, modifier) in sample.modifiers.iter().enumerate() {
            let factor = match modifier {
                Modifier::Factor(name) => b.self_ref(name),
                Modifier::BinFactors(names) => {
                    let nodes: Vec<_> = names.iter().map(|name| b.self_ref(name)).collect();
                    b.array(&nodes)
                }
                Modifier::NormSystematic(name, interp, anchors) => {
                    let alpha = b.self_ref(name);
                    let response = interp.scalar(b, alpha, *anchors);
                    if interp.combination == Combination::Add {
                        let one = b.lit_real(1.0);
                        b.call("add", &[one, response])
                    } else {
                        response
                    }
                }
                Modifier::ShapeSystematic(name, interp, anchors) => {
                    let alpha = b.self_ref(name);
                    let response = interp.bins(b, alpha, anchors, cols, &format!("shape_{i}_{j}"));
                    if interp.combination == Combination::Add {
                        value = broadcast(b, "add", value, response);
                        shifted = true;
                        continue;
                    }
                    response
                }
            };
            factors.push(factor);
        }
        if shifted && clip_shapes {
            value = nonnegative_shape(b, value);
        }
        for factor in factors {
            value = broadcast(b, "mul", value, factor);
        }
        total = Some(match total {
            None => value,
            Some(previous) => broadcast(b, "add", previous, value),
        });
    }
    if let Some(total) = total {
        Ok(total)
    } else {
        let zero = b.lit_real(0.0);
        let bins =
            i64::try_from(channel.bins).map_err(|_| invalid("bin count exceeds FlatPPL Int"))?;
        let count = b.lit_int(bins);
        Ok(b.call("fill", &[zero, count]))
    }
}

impl Interpolation {
    fn zero_exp_tail(self, anchors: [f64; 2]) -> bool {
        self.inside == Curve::Poly6 && self.outside == Curve::Exp && anchors.contains(&0.0)
    }

    fn bins(
        self,
        b: &mut Builder<'_>,
        alpha: NodeId,
        anchors: &[[f64; 2]],
        cols: &mut Columns,
        key: &str,
    ) -> NodeId {
        if let Some(member) = self.standard_member()
            && !anchors.iter().any(|&a| self.zero_exp_tail(a))
        {
            let head = b.module_call("hepphys", member);
            let low = cols.reals(
                b,
                &format!("{key}_lo"),
                &anchors.iter().map(|a| a[0]).collect::<Vec<_>>(),
            );
            let center = b.lit_real(self.center());
            let high = cols.reals(
                b,
                &format!("{key}_hi"),
                &anchors.iter().map(|a| a[1]).collect::<Vec<_>>(),
            );
            return b.call("broadcast", &[head, low, center, high, alpha]);
        }
        let nodes: Vec<_> = anchors.iter().map(|&a| self.scalar(b, alpha, a)).collect();
        b.array(&nodes)
    }

    fn scalar(self, b: &mut Builder<'_>, alpha: NodeId, anchors: [f64; 2]) -> NodeId {
        if self.zero_exp_tail(anchors) {
            return zero_tail_poly6(b, alpha, anchors);
        }
        let [lo, hi] = anchors;
        let center = self.center();
        if let Some(member) = self.standard_member() {
            let args = [b.lit_real(lo), b.lit_real(center), b.lit_real(hi), alpha];
            return b.module_user_call("hepphys", member, &args);
        }

        // All remaining interiors are fixed by their anchors. In the outward
        // coordinate |alpha| - 1, match as many derivatives of the interior
        // at the endpoint as there are free exterior coefficients.
        let zero = b.lit_real(0.0);
        let one = b.lit_real(1.0);
        let positive = b.call("ge", &[alpha, zero]);
        let linear = 0.5 * hi - 0.5 * lo;
        let quadratic = 0.5 * (hi - center) + 0.5 * (lo - center);
        let middle = match self.inside {
            Curve::Poly1 => {
                let slope = select(b, positive, center - lo, hi - center);
                let center = b.lit_real(center);
                affine(b, alpha, slope, center)
            }
            Curve::Poly2 => {
                let slope = b.lit_real(linear);
                let curvature = b.lit_real(quadratic);
                let coef = affine(b, alpha, curvature, slope);
                let center = b.lit_real(center);
                affine(b, alpha, coef, center)
            }
            Curve::Exp => {
                let slope = select(b, positive, -lo.ln(), hi.ln());
                // ifelse evaluates both branches. Keep the inactive interior
                // exponential within its bounded interpolation interval.
                let minus_one = b.lit_real(-1.0);
                let lower = b.call("max", &[alpha, minus_one]);
                let t = b.call("min", &[lower, one]);
                let exponent = b.call("mul", &[t, slope]);
                b.call("exp", &[exponent])
            }
            Curve::Poly6 => unreachable!("poly6 uses a three-point function"),
        };
        if self.inside == self.outside {
            return middle;
        }
        let endpoint = select(b, positive, lo, hi);
        let derivatives = match self.inside {
            Curve::Poly1 => [lo - center, hi - center],
            Curve::Poly2 => [2.0 * quadratic - linear, 2.0 * quadratic + linear],
            Curve::Exp => [lo * lo.ln(), hi * hi.ln()],
            Curve::Poly6 => unreachable!(),
        };
        let magnitude = b.call("abs", &[alpha]);
        let offset = b.call("sub", &[magnitude, one]);
        let t = b.call("max", &[zero, offset]);
        let tail = match self.outside {
            Curve::Poly1 => {
                let slope = select(b, positive, derivatives[0], derivatives[1]);
                affine(b, t, slope, endpoint)
            }
            Curve::Poly2 => {
                // A genuinely quadratic Taylor exterior remains only for exp.
                let coef = select(
                    b,
                    positive,
                    0.5 * derivatives[0] * lo.ln(),
                    0.5 * derivatives[1] * hi.ln(),
                );
                let slope = select(b, positive, derivatives[0], derivatives[1]);
                let slope = affine(b, t, coef, slope);
                affine(b, t, slope, endpoint)
            }
            Curve::Exp => {
                let rate = select(b, positive, derivatives[0] / lo, derivatives[1] / hi);
                let exponent = b.call("mul", &[t, rate]);
                let multiplier = b.call("exp", &[exponent]);
                b.call("mul", &[endpoint, multiplier])
            }
            Curve::Poly6 => unreachable!(),
        };
        let inside = b.call("le", &[magnitude, one]);
        b.call("ifelse", &[inside, middle, tail])
    }
}

/// HS3's poly6/exp worked formula gives zero value and zero first and second
/// derivatives at a zero endpoint. Compute the positive-anchor function with
/// that endpoint set to one, then remove its degree-six cardinal polynomial.
/// With t clamped to [-1,1], the correction also removes the constant unit tail.
fn zero_tail_poly6(b: &mut Builder<'_>, alpha: NodeId, [lo, hi]: [f64; 2]) -> NodeId {
    let one = b.lit_real(1.0);
    let minus_one = b.lit_real(-1.0);
    let lower = b.call("max", &[alpha, minus_one]);
    let t = b.call("min", &[lower, one]);
    let square = b.call("mul", &[t, t]);
    let gap = b.call("sub", &[one, square]);
    let three = b.lit_int(3);
    let gap3 = b.call("pow", &[gap, three]);
    if lo == 0.0 && hi == 0.0 {
        return gap3;
    }
    let low = b.lit_real(if lo == 0.0 { 1.0 } else { lo });
    let high = b.lit_real(if hi == 0.0 { 1.0 } else { hi });
    let base = b.module_user_call("hepphys", "interp_poly6_exp", &[low, one, high, alpha]);
    // Even part E = 1 - (1-t²)³, odd part O = t(15 - 10t² + 3t⁴)/8.
    // (E ± O)/2 vanishes at 0, takes 1 at the selected endpoint and 0
    // at the other, and has vanishing first and second endpoint derivatives.
    let even = b.call("sub", &[one, gap3]);
    let three = b.lit_real(3.0);
    let minus_ten = b.lit_real(-10.0);
    let fifteen = b.lit_real(15.0);
    let p = affine(b, square, three, minus_ten);
    let p = affine(b, square, p, fifteen);
    let p = b.call("mul", &[p, t]);
    let eighth = b.lit_real(0.125);
    let odd = b.call("mul", &[eighth, p]);
    let combined = b.call(if hi == 0.0 { "add" } else { "sub" }, &[even, odd]);
    let half = b.lit_real(0.5);
    let correction = b.call("mul", &[half, combined]);
    b.call("sub", &[base, correction])
}

fn affine(b: &mut Builder<'_>, x: NodeId, slope: NodeId, intercept: NodeId) -> NodeId {
    let term = b.call("mul", &[x, slope]);
    b.call("add", &[intercept, term])
}

fn select(b: &mut Builder<'_>, positive: NodeId, lo: f64, hi: f64) -> NodeId {
    let low = b.lit_real(lo);
    let high = b.lit_real(hi);
    b.call("ifelse", &[positive, high, low])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn staterror_uses_only_declared_constraints_and_shares_bin_parameters() {
        let mut channel = json!({"axes":[{"name":"x","nbins":2,"min":0,"max":1}],
            "samples":[{"data":{"contents":[1,2],"errors":[0,1]},"modifiers":[
                {"type":"staterror","parameters":["g1","g2"],"constraints":["constraint",null]}]},
                {"data":{"contents":[3,4]},"modifiers":[
                {"type":"staterror","parameters":["g1","g2"],"constraints":["constraint",null]},
                {"type":"custom","name":"correction"}]}]});
        let refs = Channel::parse(&channel).unwrap().references;
        assert_eq!(
            refs.parameters,
            BTreeMap::from([
                ("g1".into(), Some("constraint".into())),
                ("g2".into(), None)
            ])
        );
        assert_eq!(refs.custom_functions, BTreeSet::from(["correction".into()]));
        channel["samples"][1]["modifiers"][0]["constraints"][1] = json!("unshared");
        assert!(matches!(
            Channel::parse(&channel),
            Err(Error::IncompatibleConstraint { .. })
        ));
    }

    #[test]
    fn interpolation_requires_a_uniquely_defined_response() {
        let mut channel = json!({"axes":[{"name":"x","edges":[0,2]}],
        "samples":[{"data":{"contents":[5]}, "modifiers":[
            {"type":"histosys", "parameters":["a"], "data":{"lo":{"contents":[3]},"hi":{"contents":[8]}}}
        ]}]});
        assert!(Channel::parse(&channel).is_err());
        channel["default_interpolation"] = json!({"type":"add","in":"poly6","out":"poly1"});
        assert!(Channel::parse(&channel).is_ok());
        for interpolation in [
            json!({"type":"add","in":"exp","out":null}),
            json!({"type":"mult","in":"poly6","out":null}),
            json!({"type":"mult","in":"poly6","out":"poly2"}),
            json!({"type":"mult","in":"poly1","out":"poly6"}),
        ] {
            channel["samples"][0]["modifiers"][0]["interpolation"] = interpolation;
            assert!(Channel::parse(&channel).is_err());
        }
    }
}
