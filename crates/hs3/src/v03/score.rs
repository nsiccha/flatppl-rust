//! Lower observed pairings to a log likelihood on the named parameters.
use super::composite::Law;
use super::data::Dataset;
use super::document;
use super::emit::Lower;
use super::factors::{self, FactorSet};
use super::{array, invalid, kind, strings};
use crate::{Error, Result};
use flatppl_core::id::NodeId;
use flatppl_core::{BuiltinId, CallHead, NamedKind, Node};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

enum Observation {
    Sample { measure: NodeId, point: NodeId },
    LogPotential(NodeId),
}

impl Lower<'_, '_> {
    pub(super) fn likelihood(&mut self, likelihood: &Value) -> Result<NodeId> {
        let doc = self.doc;
        let distributions = strings(likelihood, "distributions")?;
        let auxiliaries = if likelihood.get("aux_distributions").is_some() {
            strings(likelihood, "aux_distributions")?
        } else {
            Vec::new()
        };
        let mut terms = Vec::new();
        for name in auxiliaries {
            self.auxiliary(doc.dist(&name)?, None, 0, &mut terms)?;
        }
        if likelihood.get("data").is_some_and(Value::is_null) {
            let mut measures = Vec::new();
            for name in distributions {
                measures.push(self.public_law(doc.dist(&name)?, &Vec::new())?);
            }
            let measures = self.model_group(&measures);
            let auxiliary_scores: Vec<_> =
                terms.into_iter().map(|term| self.log_value(term)).collect();
            let auxiliary_scores = self.model_group(&auxiliary_scores);
            return Ok(self.b.call("tuple", &[measures, auxiliary_scores]));
        }

        let data = array(likelihood, "data")?;
        if data.len() != distributions.len() {
            return Err(invalid("likelihood needs one data entry per distribution"));
        }
        for (name, value) in distributions.iter().zip(data) {
            let obj = doc.dist(name)?;
            if let Some(dataset) = value.as_str() {
                let dataset = doc
                    .datasets
                    .get(dataset)
                    .ok_or_else(|| Error::UnresolvedRef(dataset.to_owned()))?;
                self.paired(obj, dataset, None, 0, &mut terms)?;
            } else if value.is_number() {
                let dataset = Dataset::Point {
                    axes: Vec::new(),
                    value: value.clone(),
                };
                self.paired(obj, &dataset, None, 0, &mut terms)?;
            } else {
                return Err(invalid(
                    "likelihood data entries must be dataset names or numbers",
                ));
            }
        }
        let parameters: Vec<_> = doc
            .parameters(likelihood)?
            .into_iter()
            .filter(|name| !self.ctx.fixed.contains_key(name))
            .collect();
        if terms.is_empty() {
            let point = self.b.lit_int(0);
            let measure = self.b.call("Dirac", &[point]);
            terms.push(Observation::Sample { measure, point });
        }
        let likelihoods: Vec<_> = terms
            .into_iter()
            .map(|term| self.bind_observation(term, &parameters))
            .collect();
        Ok(if likelihoods.len() == 1 {
            likelihoods[0]
        } else {
            self.b.call("joint_likelihood", &likelihoods)
        })
    }

    fn bind_observation(&mut self, term: Observation, parameters: &[String]) -> NodeId {
        let (measure, point) = match term {
            Observation::Sample { measure, point } => (measure, point),
            Observation::LogPotential(score) => {
                let point = self.b.lit_int(0);
                let atom = self.b.call("Dirac", &[point]);
                (self.b.call("logweighted", &[score, atom]), point)
            }
        };
        let kernel = self.parameter_function(measure, parameters);
        self.b.call("likelihoodof", &[kernel, point])
    }

    fn log_value(&mut self, term: Observation) -> NodeId {
        match term {
            Observation::Sample { measure, point } => {
                // A weighted observation needs its scalar log-density inside
                // a callback. For a primitive use the canonical kernel ABI so
                // the callback does not need to evaluate a nested query.
                if let Node::Call(call) = self.b.m.node(measure)
                    && let CallHead::Builtin(kernel @ BuiltinId::Dist(_)) = call.head
                    && call.args.is_empty()
                    && !call.named.is_empty()
                    && call.named.iter().all(|arg| arg.kind == NamedKind::Kwarg)
                {
                    let fields: Vec<_> = call
                        .named
                        .iter()
                        .map(|arg| (self.b.m.resolve(arg.name).to_owned(), arg.value))
                        .collect();
                    let fields: Vec<_> = fields
                        .iter()
                        .map(|(name, value)| (name.as_str(), *value))
                        .collect();
                    let input = self.b.call_fields("record", &fields);
                    let kernel = self.b.call_head(kernel.name());
                    self.b.call("builtin_logdensityof", &[kernel, input, point])
                } else {
                    self.b.call("logdensityof", &[measure, point])
                }
            }
            Observation::LogPotential(score) => score,
        }
    }

    fn paired(
        &mut self,
        obj: &Value,
        dataset: &Dataset,
        shared: Option<&mut FactorSet>,
        depth: usize,
        terms: &mut Vec<Observation>,
    ) -> Result<()> {
        let doc = self.doc;
        if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
            return Err(invalid("excessively deep combined likelihood"));
        }
        match (kind(obj)?, dataset) {
            (
                "combined_dist",
                Dataset::Combined {
                    columns,
                    components,
                },
            ) => {
                if strings(obj, "columns")? != *columns {
                    return Err(invalid(
                        "combined distribution and dataset need the same selection columns",
                    ));
                }
                let distributions = factors::components(obj)?;
                let mut local = FactorSet::default();
                let shared = shared.unwrap_or(&mut local);
                if components
                    .keys()
                    .any(|key| !distributions.contains_key(key))
                {
                    return Err(invalid("combined dataset key has no distribution"));
                }
                for (key, child) in distributions {
                    let child = doc.dist(&child)?;
                    if let Some(name) = components.get(&key) {
                        let data = doc
                            .datasets
                            .get(name)
                            .ok_or_else(|| Error::UnresolvedRef(name.clone()))?;
                        self.paired(child, data, Some(&mut *shared), depth + 1, terms)?;
                    } else {
                        self.register_absent(child, shared, depth + 1)?;
                    }
                }
                Ok(())
            }
            ("combined_dist", _) | (_, Dataset::Combined { .. }) => {
                Err(invalid("combined distributions require combined datasets"))
            }
            ("array_dist", Dataset::Point { axes, .. } | Dataset::Events { axes, .. }) => {
                let components = factors::array_components(obj)?;
                if axes.is_empty() && components.len() != 1 {
                    return Err(invalid("axis-free point data require one array variate"));
                }
                let mut local = FactorSet::default();
                let shared = shared.unwrap_or(&mut local);
                for component in &components {
                    self.observed(component, dataset, Some(&mut *shared), terms)?;
                }
                Ok(())
            }
            ("array_dist", Dataset::Bins { .. }) => {
                Err(invalid("array distributions require event data"))
            }
            _ => self.observed(obj, dataset, shared, terms),
        }
    }

    /// Validate structural identity even when a combined key has no
    /// observation. Only present data add score terms.
    fn register_absent(&self, obj: &Value, shared: &mut FactorSet, depth: usize) -> Result<()> {
        if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
            return Err(invalid("excessively deep combined likelihood"));
        }
        match kind(obj)? {
            "combined_dist" => {
                for child in factors::components(obj)?.into_values() {
                    self.register_absent(self.doc.dist(&child)?, shared, depth + 1)?;
                }
            }
            "array_dist" => {
                for child in factors::array_components(obj)? {
                    self.register_absent(&child, shared, depth + 1)?;
                }
            }
            _ => {
                let variates = self.doc.variates(obj, &[])?;
                shared.insert(obj, &variates, None)?;
            }
        }
        Ok(())
    }

    fn observed(
        &mut self,
        obj: &Value,
        dataset: &Dataset,
        shared: Option<&mut FactorSet>,
        terms: &mut Vec<Observation>,
    ) -> Result<()> {
        let axes = dataset.axes().to_vec();
        let law = self.law(obj, &axes)?;
        if let Some(shared) = shared {
            let observation = self.observation_key(obj, &law, dataset)?;
            if !shared.insert(obj, &law.variates, Some(observation))? {
                return Ok(());
            }
        }
        match dataset {
            Dataset::Point { axes, value } => {
                if law.rate.is_some() || law.counts || law.variates.len() != 1 {
                    return Err(invalid("point data require a single ordinary variate"));
                }
                let variate = law.variates[0].clone();
                if let Some((axis, _)) = axes.first()
                    && *axis != variate
                {
                    return Err(invalid(format!(
                        "point data axis `{axis}` does not match variate `{variate}`"
                    )));
                }
                let value = self.literal(value)?;
                terms.push(self.event(&law, &BTreeMap::from([(variate, value)]))?);
            }
            Dataset::Events {
                axes,
                entries,
                weights,
            } => {
                if law.counts {
                    return Err(invalid("bin-count distributions require binned data"));
                }
                if let Some(name) = law
                    .variates
                    .iter()
                    .find(|var| !axes.iter().any(|(axis, _)| axis == *var))
                {
                    return Err(invalid(format!("event data are missing variate `{name}`")));
                }
                if entries.len() > 1
                    && (law.record || law.variates.len() == 1)
                    && law.coordinates.is_none()
                    && weights
                        .as_ref()
                        .is_none_or(|weights| weights.iter().all(|&weight| weight == 1.0))
                {
                    terms.push(self.event_batch(obj, &law, axes, entries)?);
                } else {
                    let mut weighted_scores = Vec::new();
                    for (index, row) in entries.iter().enumerate() {
                        let weight = weights.as_ref().map_or(1.0, |w| w[index]);
                        if weight == 0.0 {
                            continue;
                        }
                        let coordinates = axes
                            .iter()
                            .zip(row)
                            .map(|((name, _), v)| Ok((name.clone(), self.literal(v)?)))
                            .collect::<Result<_>>()?;
                        let term = self.event(&law, &coordinates)?;
                        if weight == 1.0 {
                            terms.push(term);
                        } else {
                            let lp = self.log_value(term);
                            let weight = self.b.lit_real(weight);
                            weighted_scores.push(self.b.call("mul", &[weight, lp]));
                        }
                    }
                    if !weighted_scores.is_empty() {
                        terms.push(Observation::LogPotential(self.sum(&weighted_scores)));
                    }
                }
                if let Some(rate) = law.rate {
                    let count = weights
                        .as_ref()
                        .map_or(entries.len() as f64, |w| w.iter().sum());
                    if !count.is_finite() || count < 0.0 {
                        return Err(invalid(
                            "an extended likelihood requires a finite nonnegative sum of event weights",
                        ));
                    }
                    terms.push(self.extended_count(rate, count));
                }
            }
            Dataset::Bins { contents, .. } if law.counts => {
                terms.push(self.bin_observation(&law, contents)?)
            }
            Dataset::Bins { .. } => {
                return Err(invalid(
                    "binned data require a distribution over bin counts",
                ));
            }
            Dataset::Combined { .. } => unreachable!("handled by paired"),
        }
        Ok(())
    }

    /// Batch ordinary independent rows so the model size depends on the number of
    /// columns. A conditional shape broadcasts its kernel over the observed covariates.
    fn event_batch(
        &mut self,
        obj: &Value,
        law: &Law,
        axes: &super::axes::Axes,
        rows: &[Vec<Value>],
    ) -> Result<Observation> {
        let mut dependencies = BTreeSet::new();
        for reference in document::references(obj)? {
            dependencies.extend(self.doc.variables_of(&reference)?);
        }
        let mut referenced = std::collections::HashSet::new();
        self.b
            .m
            .collect_referenced_names(law.shape, &mut referenced);
        dependencies.retain(|n| {
            !law.variates.contains(n)
                && self
                    .b
                    .m
                    .symbol(&self.field(n))
                    .is_some_and(|s| referenced.contains(&s))
        });

        let mut columns = BTreeMap::new();
        for (index, (name, _)) in axes.iter().enumerate() {
            if law.variates.contains(name) || dependencies.contains(name) {
                let values = rows
                    .iter()
                    .map(|row| self.literal(&row[index]))
                    .collect::<Result<Vec<_>>>()?;
                columns.insert(name.clone(), self.b.array(&values));
            }
        }
        let point = if law.record {
            let fields: Vec<_> = law
                .variates
                .iter()
                .map(|n| (self.field(n), columns[n]))
                .collect();
            let fields: Vec<_> = fields.iter().map(|(n, v)| (n.as_str(), *v)).collect();
            self.b.call_fields("table", &fields)
        } else {
            columns[&law.variates[0]]
        };
        let measure = if dependencies.iter().any(|n| columns.contains_key(n)) {
            let params: Vec<_> = dependencies.into_iter().collect();
            let kernel = self.parameter_function(law.shape, &params);
            let mut args = Vec::with_capacity(params.len());
            for n in &params {
                let field = self.field(n);
                let value = columns
                    .get(n)
                    .copied()
                    .unwrap_or_else(|| self.b.self_ref(&field));
                args.push(flatppl_core::NamedArg {
                    kind: NamedKind::Kwarg,
                    name: self.b.sym(&field),
                    value,
                });
            }
            self.b.m.alloc(Node::Call(flatppl_core::node::Call {
                head: CallHead::Builtin(BuiltinId::Broadcast),
                args: Box::new([kernel]),
                named: args.into(),
                inputs: None,
            }))
        } else {
            let count = self.b.lit_int(rows.len() as i64);
            self.b.call("iid", &[law.shape, count])
        };
        Ok(Observation::Sample { measure, point })
    }

    fn event(&mut self, law: &Law, row: &BTreeMap<String, NodeId>) -> Result<Observation> {
        let point = self.event_point(law, row)?;
        // A shape can depend on additional observed covariates. Its own
        // variates remain bound inside the PDF's normalization kernels.
        let covariates: BTreeMap<_, _> = row
            .iter()
            .filter(|(name, _)| !law.variates.contains(name))
            .map(|(name, value)| (name.clone(), *value))
            .collect();
        let measure = if covariates.is_empty() {
            law.shape
        } else {
            self.replace(law.shape, &covariates)
        };
        Ok(Observation::Sample { measure, point })
    }

    fn event_point(&mut self, law: &Law, row: &BTreeMap<String, NodeId>) -> Result<NodeId> {
        let coordinate = |name: &str| {
            row.get(name)
                .copied()
                .ok_or_else(|| invalid(format!("missing observation for variate `{name}`")))
        };
        if let Some(slots) = &law.coordinates {
            let values = slots
                .iter()
                .map(|slot| match slot.as_str() {
                    Some(name) => coordinate(name),
                    None => self.literal(slot),
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(self.b.array(&values))
        } else if law.record {
            let fields = law
                .variates
                .iter()
                .map(|name| Ok((self.field(name), coordinate(name)?)))
                .collect::<Result<Vec<_>>>()?;
            let fields: Vec<_> = fields
                .iter()
                .map(|(name, value)| (name.as_str(), *value))
                .collect();
            Ok(self.b.call_fields("record", &fields))
        } else if let [name] = law.variates.as_slice() {
            coordinate(name)
        } else {
            Err(invalid("cannot determine an event variate"))
        }
    }

    fn extended_count(&mut self, rate: NodeId, count: f64) -> Observation {
        let point = self.b.lit_real(count);
        let measure = if count.fract() == 0.0 {
            self.b.call_kw("Poisson", &[("rate", rate)])
        } else {
            self.b
                .module_user_call("hepphys", "ContinuedPoisson", &[rate])
        };
        Observation::Sample { measure, point }
    }

    fn bin_observation(&mut self, law: &Law, contents: &[f64]) -> Result<Observation> {
        if contents.iter().any(|&count| count < 0.0) {
            return Err(invalid("Poisson bin counts must be nonnegative"));
        }
        let fractional = contents.iter().any(|count| count.fract() != 0.0);
        let shape = if fractional {
            let rates = law
                .bin_rates
                .ok_or_else(|| invalid("this bin-count distribution requires integer counts"))?;
            let poisson = self.b.module_call("hepphys", "ContinuedPoisson");
            self.b.call("broadcast", &[poisson, rates])
        } else {
            law.shape
        };
        let values = contents
            .iter()
            .map(|&count| {
                if fractional || count >= i64::MAX as f64 {
                    self.b.lit_real(count)
                } else {
                    self.b.lit_int(count as i64)
                }
            })
            .collect::<Vec<_>>();
        let mut observations = self.b.array(&values);
        if !law.count_dims.is_empty() {
            let dims = law
                .count_dims
                .iter()
                .map(|&n| self.b.lit_int(n as i64))
                .collect::<Vec<_>>();
            let order = (1..=dims.len())
                .map(|n| self.b.lit_int(n as i64))
                .collect::<Vec<_>>();
            let sizes = self.b.array(&dims);
            let order = self.b.array(&order);
            observations = self.b.call_kw(
                "array",
                &[("data", observations), ("size", sizes), ("dimorder", order)],
            );
        }
        Ok(Observation::Sample {
            measure: shape,
            point: observations,
        })
    }

    fn auxiliary(
        &mut self,
        obj: &Value,
        shared: Option<&mut FactorSet>,
        depth: usize,
        terms: &mut Vec<Observation>,
    ) -> Result<()> {
        if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
            return Err(invalid("excessively deep auxiliary distribution"));
        }
        let doc = self.doc;
        let mut local = FactorSet::default();
        match kind(obj)? {
            "array_dist" => {
                let shared = shared.unwrap_or(&mut local);
                for component in factors::array_components(obj)? {
                    self.auxiliary(&component, Some(&mut *shared), depth + 1, terms)?;
                }
                return Ok(());
            }
            "combined_dist" => {
                let shared = shared.unwrap_or(&mut local);
                for name in factors::components(obj)?.into_values() {
                    self.auxiliary(doc.dist(&name)?, Some(&mut *shared), depth + 1, terms)?;
                }
                return Ok(());
            }
            _ => {}
        }
        let axes = Vec::new();
        let law = self.law(obj, &axes)?;
        if law.rate.is_some() || law.counts {
            return Err(invalid(
                "auxiliary distributions without data require named variates",
            ));
        }
        if let Some(shared) = shared
            && !shared.insert(obj, &law.variates, None)?
        {
            return Ok(());
        }
        let coordinates = law
            .variates
            .iter()
            .map(|name| Ok((name.clone(), self.scalar(&Value::from(name.as_str()))?)))
            .collect::<Result<_>>()?;
        let point = self.event_point(&law, &coordinates)?;
        if law
            .variates
            .iter()
            .all(|name| self.ctx.fixed.contains_key(name))
        {
            terms.push(Observation::Sample {
                measure: law.shape,
                point,
            });
        } else {
            let score = self.log_value(Observation::Sample {
                measure: law.shape,
                point,
            });
            terms.push(Observation::LogPotential(score));
        }
        Ok(())
    }

    fn observation_key(&self, obj: &Value, law: &Law, dataset: &Dataset) -> Result<Value> {
        let mut used: BTreeSet<_> = law.variates.iter().cloned().collect();
        if matches!(dataset, Dataset::Events { .. }) {
            for reference in document::references(obj)? {
                used.extend(self.doc.variables_of(&reference)?);
            }
        }
        Ok(dataset.observation_key(&law.variates, &used))
    }

    fn sum(&mut self, terms: &[NodeId]) -> NodeId {
        match terms {
            [] => self.b.lit_real(0.0),
            [term] => *term,
            _ => {
                let terms = self.b.array(terms);
                self.b.call("sum", &[terms])
            }
        }
    }

    fn model_group(&mut self, terms: &[NodeId]) -> NodeId {
        match terms {
            [] => {
                let zero = self.b.lit_real(0.0);
                self.empty_vector(zero)
            }
            [term] => *term,
            _ => self.b.call("tuple", terms),
        }
    }
}
