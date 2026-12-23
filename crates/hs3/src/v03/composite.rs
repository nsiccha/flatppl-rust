//! Assemble measures in their per-pairing normalization ranges.
use super::axes::{self, Axes, Axis, Usage};
use super::emit::Lower;
use super::{array, factors, invalid, kind, primitives, string, strings};
use crate::expr::{parse_v03, wrap_callback};
use crate::{Error, Result};
use flatppl_convert::Builder;
use flatppl_core::id::NodeId;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct Law {
    pub(super) shape: NodeId,
    pub(super) rate: Option<NodeId>,
    pub(super) variates: Vec<String>,
    pub(super) counts: bool,
    pub(super) record: bool,
    pub(super) coordinates: Option<Vec<Value>>,
    pub(super) bin_rates: Option<NodeId>,
    pub(super) count_dims: Vec<usize>,
}

#[derive(Default)]
struct Combined {
    seen: factors::FactorSet,
    fields: Vec<(String, NodeId)>,
    dependencies: Vec<(Vec<String>, Vec<String>)>,
}

impl Law {
    fn ordinary(shape: NodeId, variates: Vec<String>) -> Self {
        Self {
            shape,
            variates,
            rate: None,
            counts: false,
            record: false,
            coordinates: None,
            bin_rates: None,
            count_dims: Vec::new(),
        }
    }

    fn count_law(b: &mut Builder, variates: Vec<String>, rates: NodeId) -> Self {
        let poisson = b.call_head("Poisson");
        let shape = b.call("broadcast", &[poisson, rates]);
        Self {
            shape,
            variates,
            rate: None,
            counts: true,
            record: false,
            coordinates: None,
            bin_rates: Some(rates),
            count_dims: Vec::new(),
        }
    }

    /// Convert a vector to its named record, retaining the coordinate order
    /// declared by the PDF. A scalar becomes a one-field joint.
    fn as_record(&self, lower: &mut Lower, measure: NodeId) -> Result<NodeId> {
        if self.record {
            return Ok(measure);
        }
        match &self.coordinates {
            Some(slots) => {
                let names = slots
                    .iter()
                    .map(|slot| {
                        slot.as_str()
                            .map(|v| lower.b.str_lit(&lower.field(v)))
                            .ok_or_else(|| {
                                Error::Unimplemented(
                                "a record product cannot name a numeric multivariate coordinate"
                                    .into(),
                            )
                            })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let names = lower.b.array(&names);
                Ok(lower.b.call("relabel", &[measure, names]))
            }
            None if self.variates.len() == 1 => Ok(lower
                .b
                .call_fields("joint", &[(&lower.field(&self.variates[0]), measure)])),
            _ => Err(invalid(
                "expected named scalar or record variates in product",
            )),
        }
    }
}

impl Lower<'_, '_> {
    pub(super) fn named_law(&mut self, n: &str, observed: &Axes) -> Result<Law> {
        let obj = self
            .doc
            .distributions
            .get(n)
            .ok_or_else(|| Error::UnresolvedRef(n.to_owned()))?;
        self.law(obj, observed)
    }

    pub(super) fn law(&mut self, obj: &Value, observed: &Axes) -> Result<Law> {
        let ty = kind(obj)?;
        match ty {
            "generic_dist"
            | "density_function_dist"
            | "log_density_function_dist"
            | "rate_density_dist"
            | "bincounts_density_dist" => self.density_law(obj, observed),
            "histfactory_dist" => {
                let bins = axes::axes(obj, Usage::Bins)?;
                match_bins(&bins, observed)?;
                let rates = self.channel_rates(obj)?;
                Ok(Law::count_law(&mut self.b, Vec::new(), rates))
            }
            "product_dist" | "array_dist" => {
                let objects;
                let children: Vec<&Value> = if ty == "array_dist" {
                    objects = factors::array_components(obj)?;
                    objects.iter().collect()
                } else {
                    strings(obj, "factors")?
                        .iter()
                        .map(|n| self.doc.dist(n))
                        .collect::<Result<_>>()?
                };
                let mut laws = Vec::new();
                let mut dependencies = Vec::new();
                for child in children {
                    let law = self.law(child, observed)?;
                    dependencies.push((
                        law.variates.clone(),
                        self.parameter_leaves(child, &law.variates)?,
                    ));
                    laws.push(law);
                }
                check_independence(&dependencies)?;
                joint(self, laws)
            }
            "combined_dist" => {
                let shape = self.combined_public(obj, &BTreeMap::new())?;
                let vars = self.doc.variates(obj, &[])?;
                let mut law = Law::ordinary(shape, vars);
                law.record = true;
                Ok(law)
            }
            "mixture_dist" | "mixture_model" => self.mixture_law(obj, observed),
            "rate_extended_dist" | "bincounts_extended_dist" => {
                let base_name = string(obj, "dist")?;
                let mut law = self.named_law(base_name, observed)?;
                if law.rate.is_some() || law.counts {
                    return Err(invalid(
                        "the rate wrapper requires an ordinary event distribution",
                    ));
                }
                let rate = self.scalar(&obj["rate"])?;
                if obj["rate"].as_f64().is_some_and(|x| x < 0.0) {
                    return Err(invalid("negative Poisson event rate"));
                }
                if ty == "rate_extended_dist" {
                    law.rate = Some(rate);
                    return Ok(law);
                }
                let intensity = self.b.call("weighted", &[rate, law.shape]);
                self.bin_law(obj, observed, &law, intensity, Some(base_name))
            }
            "efficiency_product_pdf_dist" => {
                let mut law = self.named_law(string(obj, "pdf")?, observed)?;
                if law.rate.is_some() || law.counts {
                    return Err(invalid(
                        "efficiency weighting requires an ordinary event PDF",
                    ));
                }
                let body = self.function_over(string(obj, "eff")?, &law.variates)?;
                let names: Vec<_> = law.variates.iter().map(|v| self.field(v)).collect();
                let vars: Vec<_> = names.iter().map(String::as_str).collect();
                if law.coordinates.is_some() {
                    law.shape = law.as_record(self, law.shape)?;
                    law.coordinates = None;
                    law.record = true;
                }
                let callback = wrap_callback(&mut self.b, body, &vars, law.record);
                let weighted = callback.apply_weight(&mut self.b, "weighted", law.shape);
                law.shape = self.b.call("normalize", &[weighted]);
                Ok(law)
            }
            "decay_dist" => {
                let t = string(obj, "t")?;
                let bounds = self.range(t, observed)?;
                let body = self.decay_log(obj, string(obj, "resolutionModel")?, 0)?;
                let mapped = self.field(t);
                let shape = primitives::log_shape(&mut self.b, body, (&mapped, bounds))?;
                Ok(Law::ordinary(shape, vec![t.to_owned()]))
            }
            _ => self.primitive_law(obj, observed),
        }
    }

    /// Convolution is linear in the resolution model. Use normalized
    /// full-line components before truncating the aggregate decay law.
    fn decay_log(&mut self, obj: &Value, n: &str, depth: usize) -> Result<NodeId> {
        if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
            return Err(invalid("recursively nested resolution model"));
        }
        let t = string(obj, "t")?;
        let mapped = self.field(t);
        let mut decay = obj.clone();
        decay["t"] = Value::from(mapped.clone());
        if let Some(&res) = self.doc.functions.get(n) {
            let mut res = res.clone();
            res["x"] = Value::from(self.field(string(&res, "x")?));
            let log = primitives::decay_log_density(&mut self.b, &decay, &res)?;
            let mut refs = primitives::references(&res)?;
            refs.retain(|v| v != &mapped);
            if let Some(tau) = obj["tau"].as_str() {
                refs.push(tau.to_owned());
            }
            return self.expand(log, &refs);
        }
        let res = self.doc.dist(n)?;
        if kind(res)? == "mixture_model" {
            let components = strings(res, "summands")?;
            let (weights, rate) = self.mixture_weights(res, components.len())?;
            let mut terms = Vec::new();
            for (name, weight) in components.iter().zip(weights) {
                let child = self.decay_log(obj, name, depth + 1)?;
                let log_weight = self.b.call("log", &[weight]);
                terms.push(self.b.call("add", &[child, log_weight]));
            }
            let terms = self.b.array(&terms);
            let density = self.b.call("logsumexp", &[terms]);
            return Ok(if let Some(total) = rate {
                let normalizer = self.b.call("log", &[total]);
                self.b.call("sub", &[density, normalizer])
            } else {
                density
            });
        }
        // For an arbitrary model PDF in a resolution mixture, integrate
        // B(t-r) against R(dr). The offset is a genuine bound variable.
        let observed = vec![(
            t.to_owned(),
            Axis::Continuous {
                lo: None,
                hi: None,
                bins: None,
                edges: vec![],
            },
        )];
        let law = self.law(res, &observed)?;
        if law.rate.is_some()
            || law.counts
            || law.record
            || law.coordinates.is_some()
            || law.variates != [t]
        {
            return Err(invalid(
                "decay resolution must be an ordinary scalar law on the decay-time axis",
            ));
        }
        let truth = serde_json::json!({"type":"truth_model_function","x":mapped});
        let log = primitives::decay_log_density(&mut self.b, &decay, &truth)?;
        let log = if let Some(tau) = obj["tau"].as_str() {
            self.expand(log, &[tau.to_owned()])?
        } else {
            log
        };
        let axis = self.b.self_ref(&mapped);
        let offset_name = "hs3_resolution_offset";
        let offset = self.b.self_ref(offset_name);
        let shifted = self.b.call("sub", &[axis, offset]);
        let sym = self.b.sym(&mapped);
        let log = crate::expr::rewrite_self_ref(&mut self.b, log, sym, shifted);
        let callback = wrap_callback(&mut self.b, log, &[offset_name], false);
        let convolution = callback.apply_weight(&mut self.b, "logweighted", law.shape);
        let value = self.b.call("totalmass", &[convolution]);
        Ok(self.b.call("log", &[value]))
    }

    fn parameter_leaves(&self, obj: &Value, variates: &[String]) -> Result<Vec<String>> {
        let mut leaves = BTreeSet::new();
        for operand in self.doc.references(obj)? {
            leaves.extend(
                self.doc
                    .variables_of(&operand)?
                    .into_iter()
                    .filter(|n| !variates.contains(n)),
            );
        }
        Ok(leaves.into_iter().collect())
    }

    /// A combined model generates per component. Extended components keep
    /// their event count, while ordinary components expose their one-draw law
    /// for the caller's requested sample size. Selection labels are fixed.
    pub(super) fn combined_public(
        &mut self,
        obj: &Value,
        observations: &BTreeMap<String, Axes>,
    ) -> Result<NodeId> {
        let mut combined = Combined::default();
        self.collect_combined(obj, observations, &Vec::new(), &mut combined, 0)?;
        check_independence(&combined.dependencies)?;
        let fields = combined
            .fields
            .iter()
            .map(|(k, n)| (k.as_str(), *n))
            .collect::<Vec<_>>();
        Ok(self.b.call_fields("joint", &fields))
    }

    fn collect_combined(
        &mut self,
        obj: &Value,
        observations: &BTreeMap<String, Axes>,
        inherited: &Axes,
        combined: &mut Combined,
        depth: usize,
    ) -> Result<()> {
        if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
            return Err(invalid("recursively nested combined distribution"));
        }
        let axes = obj["name"]
            .as_str()
            .and_then(|n| observations.get(n))
            .unwrap_or(inherited);
        match kind(obj)? {
            "combined_dist" => {
                for (_, n) in factors::components(obj)? {
                    self.collect_combined(
                        self.doc.dist(&n)?,
                        observations,
                        axes,
                        combined,
                        depth + 1,
                    )?;
                }
            }
            "array_dist" => {
                for factor in factors::array_components(obj)? {
                    self.collect_combined(&factor, observations, axes, combined, depth + 1)?;
                }
            }
            _ => {
                let law = self.law(obj, axes)?;
                if !combined
                    .seen
                    .insert(self.doc.identity(obj)?, &law.variates, None)?
                {
                    return Ok(());
                }
                combined.dependencies.push((
                    law.variates.clone(),
                    self.parameter_leaves(obj, &law.variates)?,
                ));
                let n = obj["name"]
                    .as_str()
                    .or_else(|| obj["x"].as_str())
                    .ok_or_else(|| invalid("unnamed combined factor"))?;
                let base = self.field(n);
                let mut key = base.clone();
                let mut ordinal = 2;
                while combined.fields.iter().any(|(s, _)| s == &key) {
                    key = format!("{base}_{ordinal}");
                    ordinal += 1;
                }
                let shape = if let Some(rate) = law.rate {
                    let events = law.as_record(self, law.shape)?;
                    let intensity = self.b.call("weighted", &[rate, events]);
                    self.b.call("PoissonProcess", &[intensity])
                } else {
                    law.shape
                };
                combined.fields.push((key, shape));
            }
        }
        Ok(())
    }

    fn primitive_law(&mut self, obj: &Value, observed: &Axes) -> Result<Law> {
        let vars = primitives::variates(obj)?;
        let ty = kind(obj)?;
        let bounds = if vars.len() == 1 {
            self.range(&vars[0], observed)?
        } else {
            None
        };
        let mut mapped = obj.clone();
        for key in ["m", "mass", "x"] {
            if let Some(axis) = obj[key].as_str() {
                mapped[key] = Value::from(self.field(axis));
            }
        }
        let references = primitives::references(obj)?;
        for r in &references {
            if self.doc.variables_of(r)?.iter().any(|v| vars.contains(v)) {
                return self.variate_dependent_law(&mapped, &vars, &references, observed);
            }
        }
        // The standard module's Argus constructor requires a positive power.
        // HS3 also permits other powers when the shape is integrable.
        if ty == "argus_dist" && !obj["power"].as_f64().is_some_and(|p| p > 0.0) {
            return self.variate_dependent_law(&mapped, &vars, &references, observed);
        }
        let shape = primitives::distribution(&mut self.b, &mapped, bounds)?;
        let mut shape = self.expand(shape, &references)?;
        let coordinates = if ty == "multivariate_normal_dist" {
            Some(array(obj, "x")?.to_vec())
        } else {
            None
        };
        let ranges = match &coordinates {
            Some(slots) => slots
                .iter()
                .map(|x| match x.as_str() {
                    Some(n) => self.range(n, observed),
                    None => Ok(None),
                })
                .collect::<Result<Vec<_>>>()?,
            None => vec![bounds],
        };
        if !primitives::normalized_on_bounds(ty)
            && ranges
                .iter()
                .any(|r| r.is_some_and(|(lo, hi)| lo.is_finite() || hi.is_finite()))
        {
            let sets: Vec<_> = ranges
                .into_iter()
                .map(|r| primitives::support(&mut self.b, r))
                .collect();
            let set = if coordinates.is_some() {
                self.b.call("cartprod", &sets)
            } else {
                sets[0]
            };
            let cut = self.b.call("truncate", &[shape, set]);
            shape = self.b.call("normalize", &[cut]);
        }
        let mut law = Law::ordinary(shape, vars);
        law.coordinates = coordinates;
        Ok(law)
    }

    fn variate_dependent_law(
        &mut self,
        obj: &Value,
        vars: &[String],
        references: &[String],
        observed: &Axes,
    ) -> Result<Law> {
        let ty = kind(obj)?;
        let names = vars.iter().map(|v| self.field(v)).collect::<Vec<_>>();
        let mut ranges = vars
            .iter()
            .map(|v| self.range(v, observed))
            .collect::<Result<Vec<_>>>()?;
        let positive = matches!(
            ty,
            "lognormal_dist" | "poisson_dist" | "poisson_continuous_dist" | "argus_dist"
        );
        if positive || (ty == "exponential_dist" && ranges[0].is_none()) {
            let (lo, hi) = ranges[0].unwrap_or((0.0, f64::INFINITY));
            let upper = if ty == "argus_dist" {
                obj["resonance"].as_f64().map_or(hi, |r| r.min(hi))
            } else {
                hi
            };
            if upper < lo.max(0.0) {
                return Err(invalid(
                    "normalization interval does not intersect the natural support",
                ));
            }
            ranges[0] = Some((lo.max(0.0), upper));
        }
        let axes = names
            .iter()
            .zip(&ranges)
            .map(|(n, r)| (n.as_str(), *r))
            .collect::<Vec<_>>();
        let mut context = self.ctx.clone();
        for var in vars {
            context.fixed.remove(var);
        }
        let mut local = Lower::new(self.doc, &context, self.b.m, self.rate_inputs);
        let point = if ty == "multivariate_normal_dist" {
            let slots = array(obj, "x")?
                .iter()
                .map(|slot| {
                    if let Some(v) = slot.as_str() {
                        Ok(local.b.self_ref(&local.field(v)))
                    } else {
                        local.scalar(slot)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            local.b.array(&slots)
        } else {
            local.b.self_ref(&names[0])
        };
        let bound = ranges.first().copied().flatten();
        let body = primitives::log_kernel(&mut local.b, obj, point, bound)?;
        let body = local.expand(body, references)?;
        let shape = if matches!(ty, "poisson_dist" | "poisson_continuous_dist") {
            let (lo, hi) = bound.expect("Poisson has nonnegative support");
            if lo.ceil() > hi.floor() {
                return Err(invalid("Poisson normalization domain contains no integers"));
            }
            let set = primitives::support(&mut local.b, bound);
            let base = local.b.call("Counting", &[set]);
            let callback = wrap_callback(&mut local.b, body, &[&names[0]], false);
            let mass = callback.apply_weight(&mut local.b, "logweighted", base);
            if ty == "poisson_dist" {
                local.b.call("normalize", &[mass])
            } else {
                let mass = local.b.call("totalmass", &[mass]);
                let one = local.b.lit_real(1.0);
                let scale = local.b.call("divide", &[one, mass]);
                let continuous = primitives::weighted(&mut local.b, body, &axes, "logweighted")?;
                local.b.call("weighted", &[scale, continuous])
            }
        } else {
            let raw = primitives::weighted(&mut local.b, body, &axes, "logweighted")?;
            local.b.call("normalize", &[raw])
        };
        let mut law = Law::ordinary(shape, vars.to_vec());
        law.record = vars.len() > 1;
        Ok(law)
    }

    fn density_law(&mut self, obj: &Value, observed: &Axes) -> Result<Law> {
        let ty = kind(obj)?;
        let observed_names = observed.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
        let mut vars = if matches!(ty, "rate_density_dist" | "bincounts_density_dist") {
            vec![string(obj, "x")?.to_owned()]
        } else {
            self.doc.variates(obj, &observed_names)?
        };
        if vars.is_empty() && observed.is_empty() {
            let candidates: Vec<_> = self
                .doc
                .variables_of(string(obj, "name")?)?
                .into_iter()
                .filter(|n| !self.ctx.fixed.contains_key(n))
                .collect();
            if candidates.len() == 1 {
                vars = candidates;
            }
        }
        if vars.is_empty() {
            return Err(invalid(
                "density has ambiguous variates; pair it with data carrying named axes",
            ));
        }
        let body = if ty == "generic_dist" {
            let mut context = self.ctx.clone();
            for var in &vars {
                context.fixed.remove(var);
            }
            let mut local = Lower::new(self.doc, &context, self.b.m, self.rate_inputs);
            let body = parse_v03(&mut local.b, string(obj, "expression")?)?;
            local.expand(body, &primitives::references(obj)?)?
        } else {
            self.function_over(
                string(
                    obj,
                    if matches!(ty, "rate_density_dist" | "bincounts_density_dist") {
                        "density"
                    } else {
                        "function"
                    },
                )?,
                &vars,
            )?
        };
        let mapped: Vec<_> = vars.iter().map(|n| self.field(n)).collect();
        let ranges = vars
            .iter()
            .zip(&mapped)
            .map(|(n, k)| Ok((k.as_str(), self.range(n, observed)?)))
            .collect::<Result<Vec<_>>>()?;
        let operator = if ty == "log_density_function_dist" {
            "logweighted"
        } else {
            "weighted"
        };
        let intensity = primitives::weighted(&mut self.b, body, &ranges, operator)?;
        let shape = self.b.call("normalize", &[intensity]);
        let mut law = Law::ordinary(shape, vars);
        law.record = law.variates.len() > 1;
        if ty == "rate_density_dist" {
            law.rate = Some(self.b.call("totalmass", &[intensity]));
        }
        if ty == "bincounts_density_dist" {
            return self.bin_law(obj, observed, &law, intensity, None);
        }
        Ok(law)
    }

    fn mixture_law(&mut self, obj: &Value, observed: &Axes) -> Result<Law> {
        let mut laws = Vec::new();
        for n in strings(obj, "summands")? {
            let law = if kind(obj)? == "mixture_model"
                && let Some(f) = self.doc.functions.get(&n)
            {
                let x = string(f, "x")?;
                let bounds = self.range(x, observed)?;
                let shape = match kind(f)? {
                    "truth_model_function" => {
                        let zero = self.b.lit_real(0.0);
                        self.b.call("Dirac", &[zero])
                    }
                    "gauss_model_function" => {
                        let mu = self.scalar(&f["mean"])?;
                        let sigma = self.scalar(&f["sigma"])?;
                        let mut shape = self.b.call_kw("Normal", &[("mu", mu), ("sigma", sigma)]);
                        if let Some((lo, hi)) = bounds
                            && (lo.is_finite() || hi.is_finite())
                        {
                            let s = primitives::support(&mut self.b, bounds);
                            let cut = self.b.call("truncate", &[shape, s]);
                            shape = self.b.call("normalize", &[cut]);
                        }
                        shape
                    }
                    _ => {
                        return Err(invalid(
                            "mixture_model summands must be PDFs or resolution models",
                        ));
                    }
                };
                Law::ordinary(shape, vec![x.to_owned()])
            } else {
                self.named_law(&n, observed)?
            };
            laws.push(law);
        }
        let law = laws
            .first()
            .ok_or_else(|| invalid("mixture needs at least one summand"))?;
        let vars = law.variates.clone();
        let same_axes = |other: &Law| {
            other.variates.iter().collect::<BTreeSet<_>>() == vars.iter().collect::<BTreeSet<_>>()
        };
        if laws
            .iter()
            .any(|l| !same_axes(l) || l.counts || l.rate.is_some())
        {
            return Err(invalid(
                "mixture summands must be ordinary PDFs over the same variates",
            ));
        }
        if let Some(x) = obj.get("x")
            && (vars.len() != 1 || x.as_str() != Some(vars[0].as_str()))
        {
            return Err(invalid("mixture x disagrees with summand variates"));
        }
        let records = laws
            .iter()
            .any(|l| l.record != law.record || l.coordinates != law.coordinates);
        let (weights, rate) = self.mixture_weights(obj, laws.len())?;
        let mut terms = Vec::new();
        for (l, w) in laws.iter().zip(weights) {
            let d = if records {
                l.as_record(self, l.shape)?
            } else {
                l.shape
            };
            terms.push(self.b.call("weighted", &[w, d]));
        }
        let shape = if terms.len() == 1 {
            terms[0]
        } else {
            self.b.call("superpose", &terms)
        };
        let shape = self.b.call("normalize", &[shape]);
        let mut result = Law::ordinary(shape, vars);
        result.record = records || law.record;
        result.coordinates = if records {
            None
        } else {
            law.coordinates.clone()
        };
        result.rate = rate;
        Ok(result)
    }

    fn mixture_weights(
        &mut self,
        obj: &Value,
        count: usize,
    ) -> Result<(Vec<NodeId>, Option<NodeId>)> {
        let coeff = array(obj, "coefficients")?;
        if coeff.iter().any(|c| c.as_f64().is_some_and(|c| c < 0.0)) {
            return Err(invalid("negative mixture coefficient"));
        }
        let implicit = coeff.len() + 1 == count;
        let extended = match obj.get("extended") {
            Some(x) => x
                .as_bool()
                .ok_or_else(|| invalid("extended must be boolean"))?,
            None if implicit => false,
            _ => return Err(invalid("mixture requires extended")),
        };
        if coeff.len() != count && (!implicit || extended) {
            return Err(invalid(
                "mixture coefficient count disagrees with summands and extended flag",
            ));
        }
        let numeric: Option<Vec<_>> = coeff.iter().map(Value::as_f64).collect();
        if let Some(cs) = numeric {
            let sum = cs.iter().sum::<f64>();
            let tol = 8.0 * f64::EPSILON * (cs.len().max(1) as f64);
            if !sum.is_finite()
                || (implicit && sum > 1.0)
                || (!implicit && !extended && (sum - 1.0).abs() > tol)
            {
                return Err(invalid("invalid sum of mixture coefficients"));
            }
        }
        let mut weights = coeff
            .iter()
            .map(|s| self.scalar(s))
            .collect::<Result<Vec<_>>>()?;
        let total = weights
            .iter()
            .copied()
            .reduce(|a, b| self.b.call("add", &[a, b]))
            .unwrap_or_else(|| self.b.lit_real(0.0));
        if implicit {
            let one = self.b.lit_real(1.0);
            weights.push(self.b.call("sub", &[one, total]));
        }
        Ok((weights, extended.then_some(total)))
    }

    fn bin_law(
        &mut self,
        obj: &Value,
        observed: &Axes,
        law: &Law,
        intensity: NodeId,
        base: Option<&str>,
    ) -> Result<Law> {
        let bin_source = if obj.get("axes").is_some() {
            obj
        } else {
            base.and_then(|n| self.doc.distributions.get(n))
                .filter(|d| d.get("axes").is_some())
                .ok_or_else(|| invalid("bin-count distribution requires binned axes"))?
        };
        let bins = axes::axes(bin_source, Usage::Bins)?;
        match_bins(&bins, observed)?;
        let names: Vec<_> = bins.iter().map(|(n, _)| n.clone()).collect();
        if names.iter().collect::<BTreeSet<_>>() != law.variates.iter().collect::<BTreeSet<_>>() {
            return Err(invalid("binning axes disagree with event variates"));
        }
        if bins.iter().any(|(_, a)| matches!(a, Axis::Categories(_))) {
            return Err(invalid(
                "categorical bins require an event distribution on categorical labels",
            ));
        }
        let mut edges = Vec::new();
        let mut dims = Vec::new();
        for (var, axis) in &bins {
            let Axis::Continuous {
                bins: Some(n),
                edges: explicit,
                ..
            } = axis
            else {
                return Err(invalid("expected a numerical binned coordinate"));
            };
            let edge_vec = if explicit.is_empty() {
                let (lo, hi) = axis.range().unwrap();
                let lo = self.b.lit_real(lo);
                let hi = self.b.lit_real(hi);
                let count = n
                    .checked_add(1)
                    .and_then(|v| i64::try_from(v).ok())
                    .ok_or_else(|| invalid("too many bin boundaries"))?;
                let count = self.b.lit_int(count);
                self.b.call("linspace", &[lo, hi, count])
            } else {
                let values = explicit
                    .iter()
                    .map(|&v| self.b.lit_real(v))
                    .collect::<Vec<_>>();
                self.b.array(&values)
            };
            edges.push((self.field(var), edge_vec));
            dims.push(*n);
        }
        let edges: Vec<_> = edges.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        let (bins, intensity) = if law.record || law.coordinates.is_some() {
            let intensity = law.as_record(self, intensity)?;
            (self.b.call_fields("record", &edges), intensity)
        } else {
            (edges[0].1, intensity)
        };
        let shape = self.b.call("BinnedPoissonProcess", &[bins, intensity]);
        let mut result = Law::ordinary(shape, Vec::new());
        result.counts = true;
        if dims.len() > 1 {
            result.count_dims = dims;
        }
        Ok(result)
    }
}

fn match_bins(expected: &Axes, observed: &Axes) -> Result<()> {
    if !observed.is_empty()
        && (expected.len() != observed.len()
            || !expected
                .iter()
                .zip(observed)
                .all(|((an, a), (bn, b))| an == bn && a.same_binning(b)))
    {
        return Err(invalid(
            "count distribution and binned data must have the same axes and edges in the same order",
        ));
    }
    Ok(())
}

fn joint(lower: &mut Lower, laws: Vec<Law>) -> Result<Law> {
    if laws.is_empty() {
        return Err(invalid("distribution product needs at least one factor"));
    }
    let mut vars = Vec::new();
    let mut factors = Vec::new();
    for law in laws {
        if law.rate.is_some() || law.counts {
            return Err(invalid("product_dist needs independent per-event factors"));
        }
        if law.variates.iter().any(|x| vars.contains(x)) {
            return Err(invalid(
                "product_dist has overlapping variates with unspecified semantics",
            ));
        }
        factors.push(law.as_record(lower, law.shape)?);
        vars.extend(law.variates);
    }
    let shape = if factors.len() == 1 {
        factors[0]
    } else {
        lower.b.call("joint", &factors)
    };
    let mut law = Law::ordinary(shape, vars);
    law.record = true;
    Ok(law)
}

fn check_independence(factors: &[(Vec<String>, Vec<String>)]) -> Result<()> {
    let vars: BTreeSet<_> = factors.iter().flat_map(|(vars, _)| vars).collect();
    for (_, operands) in factors {
        if let Some(axis) = operands.iter().find(|n| vars.contains(n)) {
            return Err(invalid(format!(
                "independent factors required: a factor's parameter depends on another factor's variate `{axis}`"
            )));
        }
    }
    Ok(())
}
