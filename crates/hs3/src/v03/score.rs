//! Lower observed pairings to a log likelihood on the named parameters.
mod constraints;
use super::composite::Law;
use super::data::Dataset;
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
                let source = self.b.self_ref(&self.field(dataset));
                let dataset = doc
                    .datasets
                    .get(dataset)
                    .ok_or_else(|| Error::UnresolvedRef(dataset.to_owned()))?;
                self.paired(obj, dataset, Some(source), None, 0, &mut terms)?;
            } else if value.is_number() {
                let dataset = Dataset::Point {
                    axes: Vec::new(),
                    value: value.clone(),
                };
                self.paired(obj, &dataset, None, None, 0, &mut terms)?;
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
        // Tables cannot be fields of the record observed under a named joint.
        if terms.len() > 1
            && terms.iter().any(|term| {
                matches!(term, Observation::Sample { point, .. }
                if matches!(self.b.m.node(*point), Node::Call(call)
                    if matches!(call.head, CallHead::Builtin(head) if head.name() == "table")))
            })
        {
            let factors: Vec<_> = terms
                .into_iter()
                .map(|term| {
                    let (measure, point) = self.observation(term);
                    let kernel = self.parameter_function(measure, &parameters);
                    self.b.call("likelihoodof", &[kernel, point])
                })
                .collect();
            return Ok(self.b.call("joint_likelihood", &factors));
        }
        // A named joint retains each observation's shape. Reifying the product
        // once avoids repeating the entire parameter list for every factor.
        let (measure, point) = if terms.len() == 1 {
            self.observation(terms.pop().unwrap())
        } else {
            let names: Vec<_> = (1..=terms.len()).map(|i| format!("term_{i}")).collect();
            let (measures, points): (Vec<_>, Vec<_>) = names
                .iter()
                .zip(terms)
                .map(|(name, term)| {
                    let (measure, point) = self.observation(term);
                    ((name.as_str(), measure), (name.as_str(), point))
                })
                .unzip();
            (
                self.b.call_fields("joint", &measures),
                self.b.call_fields("record", &points),
            )
        };
        let kernel = self.parameter_function(measure, &parameters);
        Ok(self.b.call("likelihoodof", &[kernel, point]))
    }

    fn observation(&mut self, term: Observation) -> (NodeId, NodeId) {
        match term {
            Observation::Sample { measure, point } => (measure, point),
            Observation::LogPotential(score) => {
                let point = self.b.lit_int(0);
                let atom = self.b.call("Dirac", &[point]);
                (self.b.call("logweighted", &[score, atom]), point)
            }
        }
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
        source: Option<NodeId>,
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
                        let source = self.b.self_ref(&self.field(name));
                        self.paired(
                            child,
                            data,
                            Some(source),
                            Some(&mut *shared),
                            depth + 1,
                            terms,
                        )?;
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
                    self.observed(component, dataset, source, Some(&mut *shared), terms)?;
                }
                Ok(())
            }
            ("array_dist", Dataset::Bins { .. }) => {
                Err(invalid("array distributions require event data"))
            }
            _ => self.observed(obj, dataset, source, shared, terms),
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
                shared.insert(self.doc.identity(obj)?, &variates, None)?;
            }
        }
        Ok(())
    }

    fn observed(
        &mut self,
        obj: &Value,
        dataset: &Dataset,
        source: Option<NodeId>,
        shared: Option<&mut FactorSet>,
        terms: &mut Vec<Observation>,
    ) -> Result<()> {
        let axes = dataset.axes().to_vec();
        let reversed = self.doc.reversed_gaussian(obj, Some(dataset))?;
        let obj = reversed.as_ref().unwrap_or(obj);
        let law = self.law(obj, &axes)?;
        if let Some(shared) = shared {
            let observation = self.doc.observation_key(obj, &law.variates, dataset)?;
            if !shared.insert(self.doc.identity(obj)?, &law.variates, Some(observation))? {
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
                let value = match source {
                    Some(source) => source,
                    None => self.literal(value)?,
                };
                if let Some(term) = self.bounded_normal_observation(obj, axes, value)? {
                    terms.push(term);
                } else {
                    terms.push(self.event(&law, &BTreeMap::from([(variate, value)]))?);
                }
            }
            Dataset::Events {
                axes,
                entries,
                weights,
            } => {
                let table = source.expect("event data have a named source");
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
                let weight_column = weights
                    .as_ref()
                    .filter(|w| !w.is_empty())
                    .map(|_| self.column(table, &super::files::weight_name(axes)));
                let bounded = if let [v] = law.variates.as_slice()
                    && !entries.is_empty()
                {
                    let x = self.b.self_ref(&self.field(v));
                    self.bounded_normal_observation(obj, axes, x)?
                } else {
                    None
                };
                if weight_column.is_some() || bounded.is_some() {
                    terms.push(self.event_scores(&law, axes, table, weight_column, bounded)?);
                } else if entries.len() > 1
                    && (law.record || law.variates.len() == 1)
                    && law.coordinates.is_none()
                {
                    terms.push(self.event_batch(obj, &law, axes, table, entries.len())?);
                } else {
                    for index in 0..entries.len() {
                        let i = self.b.lit_int((index + 1) as i64);
                        let coordinates = axes
                            .iter()
                            .map(|(name, _)| {
                                let column = self.column(table, &self.field(name));
                                (name.clone(), self.b.call("get", &[column, i]))
                            })
                            .collect();
                        terms.push(self.event(&law, &coordinates)?);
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
                    terms.push(self.extended_count(rate, entries.len(), weight_column));
                }
            }
            Dataset::Bins { contents, .. } if law.counts => terms.push(self.bin_observation(
                &law,
                contents,
                source.expect("binned data have a named source"),
            )?),
            Dataset::Bins { .. } => {
                return Err(invalid(
                    "binned data require a distribution over bin counts",
                ));
            }
            Dataset::Combined { .. } => unreachable!("handled by paired"),
        }
        Ok(())
    }

    // The weights in the data file control both the event exponents and the
    // total count. A zero-weight event contributes zero even outside support.
    fn event_scores(
        &mut self,
        law: &Law,
        axes: &super::axes::Axes,
        table: NodeId,
        weights: Option<NodeId>,
        bounded: Option<Observation>,
    ) -> Result<Observation> {
        let mut row = BTreeMap::new();
        let mut columns = Vec::new();
        let mut names = Vec::new();
        for (i, (name, _)) in axes.iter().enumerate() {
            let input = format!("hs3_event_{i}");
            row.insert(name.clone(), self.b.self_ref(&input));
            names.push(input);
            columns.push(self.column(table, &self.field(name)));
        }
        let mut body = if let Some(term) = bounded {
            let score = self.log_value(term);
            self.replace(score, &row)
        } else {
            let term = self.event(law, &row)?;
            self.log_value(term)
        };
        if let Some(weights) = weights {
            names.push("hs3_weight".into());
            columns.push(weights);
            let w = self.b.self_ref("hs3_weight");
            let zero = self.b.lit_real(0.0);
            let abs = self.b.call("abs", &[w]);
            let nonzero = self.b.call("gt", &[abs, zero]);
            let scaled = self.b.call("mul", &[w, body]);
            body = self.b.call("ifelse", &[nonzero, scaled, zero]);
        }
        // Broadcast takes one scalar operand per parameter. A tuple of
        // parameters is valid for weighted, but cannot be broadcast.
        for symbol in crate::expr::value_references(&self.b, body) {
            let name = self.b.m.resolve(symbol).to_owned();
            if !names.contains(&name) {
                columns.push(self.b.self_ref(&name));
                names.push(name);
            }
        }
        let f = self.local_function(body, &names);
        columns.insert(0, f);
        let values = self.b.call("broadcast", &columns);
        Ok(Observation::LogPotential(self.b.call("sum", &[values])))
    }

    /// Batch ordinary independent rows so the model size depends on the number of
    /// columns. A conditional shape broadcasts its kernel over the observed covariates.
    fn event_batch(
        &mut self,
        obj: &Value,
        law: &Law,
        axes: &super::axes::Axes,
        table: NodeId,
        len: usize,
    ) -> Result<Observation> {
        let mut dependencies = BTreeSet::new();
        for reference in self.doc.references(obj)? {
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
        for (name, _) in axes {
            if law.variates.contains(name) || dependencies.contains(name) {
                columns.insert(name.clone(), self.column(table, &self.field(name)));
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
            let kernel = self.local_function(law.shape, &params);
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
            let count = self.b.lit_int(len as i64);
            self.b.call("iid", &[law.shape, count])
        };
        Ok(Observation::Sample { measure, point })
    }

    fn column(&mut self, table: NodeId, name: &str) -> NodeId {
        let name = self.b.str_lit(name);
        self.b.call("get", &[table, name])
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

    fn extended_count(
        &mut self,
        rate: NodeId,
        rows: usize,
        weights: Option<NodeId>,
    ) -> Observation {
        if let Some(weights) = weights {
            let point = self.b.call("sum", &[weights]);
            let measure = self
                .b
                .module_user_call("hepphys", "ContinuedPoisson", &[rate]);
            Observation::Sample { measure, point }
        } else {
            let point = self.b.lit_int(rows as i64);
            let measure = self.b.call_kw("Poisson", &[("rate", rate)]);
            Observation::Sample { measure, point }
        }
    }

    fn bin_observation(
        &mut self,
        law: &Law,
        contents: &[f64],
        mut observations: NodeId,
    ) -> Result<Observation> {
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
                let components = factors::array_components(obj)?;
                // A top-level array has distinct variates. A nested array can
                // share a constraint with another member of the same union.
                if shared.is_none()
                    && let Some(group) = self.constraint_array(&components)?
                {
                    terms.push(group);
                    return Ok(());
                }
                let shared = shared.unwrap_or(&mut local);
                for component in components {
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
            && !shared.insert(self.doc.identity(obj)?, &law.variates, None)?
        {
            return Ok(());
        }
        let coordinates = law
            .variates
            .iter()
            .map(|name| Ok((name.clone(), self.scalar(&Value::from(name.as_str()))?)))
            .collect::<Result<_>>()?;
        let point = self.event_point(&law, &coordinates)?;
        if !law.record
            && let Some(term) = self.bounded_normal_observation(obj, &axes, point)?
        {
            terms.push(term);
        } else if law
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
