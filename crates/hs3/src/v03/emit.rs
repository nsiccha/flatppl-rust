//! Lower HS3 objects within the selected analysis context.
use super::axes::{self, Axes, Axis, Usage};
use super::data::Dataset;
use super::document::{Context, Workspace};
use super::{factors, files, histfactory, invalid, kind, name, primitives, string, strings};
use crate::{Error, Result};
use flatppl_convert::Builder;
use flatppl_core::node::{Call, CallHead, Inputs, Node, Ref, RefNs};
use flatppl_core::{BuiltinId, Module, NodeId, StdModule};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub(super) struct Lower<'a, 'm> {
    pub(super) doc: &'a Workspace<'a>,
    pub(super) ctx: &'a Context,
    pub(super) b: Builder<'m>,
    functions: BTreeMap<String, NodeId>,
    pub(super) rate_inputs: &'a BTreeMap<String, Vec<String>>,
}

pub(super) fn flat_name(n: &str) -> String {
    if !n.starts_with("hs3_")
        && !matches!(n, "hepphys" | "poly" | "specfun" | "flatppl_compat")
        && flatppl_convert::check_binding_name(n, "HS3").is_ok()
    {
        return n.to_owned();
    }
    use std::fmt::Write;
    let mut output = String::from("hs3_");
    for byte in n.bytes() {
        write!(output, "{byte:02x}").expect("writing to a String");
    }
    output
}

fn bound(b: &mut Builder, v: f64) -> NodeId {
    if v.is_finite() {
        b.lit_real(v)
    } else {
        let inf = b.call_head("inf");
        if v.is_sign_negative() {
            b.call("neg", &[inf])
        } else {
            inf
        }
    }
}
fn domain_set(b: &mut Builder, axis: Option<&Axis>) -> NodeId {
    match axis {
        Some(Axis::Continuous { lo, hi, .. }) if lo.is_some() || hi.is_some() => {
            let lo = bound(b, lo.unwrap_or(f64::NEG_INFINITY));
            let hi = bound(b, hi.unwrap_or(f64::INFINITY));
            b.call("interval", &[lo, hi])
        }
        Some(Axis::Fixed(v)) => {
            let v = b.lit_real(*v);
            b.call("interval", &[v, v])
        }
        Some(Axis::Categories(_)) => b.call_head("anything"),
        _ => b.call_head("reals"),
    }
}

impl<'a, 'm> Lower<'a, 'm> {
    pub(super) fn new(
        doc: &'a Workspace<'a>,
        ctx: &'a Context,
        m: &'m mut Module,
        rate_inputs: &'a BTreeMap<String, Vec<String>>,
    ) -> Self {
        Self {
            doc,
            ctx,
            b: Builder::new(m),
            functions: BTreeMap::new(),
            rate_inputs,
        }
    }
    pub(super) fn field(&self, n: &str) -> String {
        flat_name(n)
    }
    pub(super) fn empty_vector(&mut self, seed: NodeId) -> NodeId {
        let never = self.b.lit_bool(false);
        let predicate = crate::expr::wrap_callback(&mut self.b, never, &["item"], false).function;
        let seed = self.b.array(&[seed]);
        self.b.call("filter", &[predicate, seed])
    }
    pub(super) fn literal(&mut self, v: &Value) -> Result<NodeId> {
        match v {
            Value::Number(_) => Ok(self.b.lit_real(super::number(v)?)),
            Value::String(s) => Ok(self.b.str_lit(s)),
            Value::Bool(v) => Ok(self.b.lit_bool(*v)),
            Value::Array(values) => {
                let v = values
                    .iter()
                    .map(|v| self.literal(v))
                    .collect::<Result<Vec<_>>>()?;
                Ok(self.b.array(&v))
            }
            _ => Err(invalid("expected a scalar or an array")),
        }
    }
    pub(super) fn scalar(&mut self, v: &Value) -> Result<NodeId> {
        if let Some(n) = v.as_str() {
            if self.doc.functions.contains_key(n) {
                self.function(n)
            } else if let Some(v) = self.ctx.fixed.get(n) {
                self.literal(v)
            } else {
                Ok(self.b.self_ref(&flat_name(n)))
            }
        } else {
            self.literal(v)
        }
    }
    pub(super) fn range(&self, n: &str, observed: &Axes) -> Result<Option<(f64, f64)>> {
        let axis = observed
            .iter()
            .find(|(k, _)| k == n)
            .map(|(_, a)| a)
            .or_else(|| self.ctx.axes.get(n));
        if matches!(axis, Some(Axis::Categories(_))) {
            return Err(invalid(format!(
                "a numerical distribution cannot have categorical variate `{n}`"
            )));
        }
        Ok(axis
            .and_then(Axis::range)
            .filter(|(lo, hi)| lo.is_finite() || hi.is_finite()))
    }
    pub(super) fn expand(&mut self, node: NodeId, refs: &[String]) -> Result<NodeId> {
        let mut values = BTreeMap::new();
        for r in refs {
            if !values.contains_key(r) {
                let v = self.scalar(&Value::from(r.clone()))?;
                values.insert(r.clone(), v);
            }
        }
        Ok(self.replace(node, &values))
    }
    pub(super) fn replace(&mut self, root: NodeId, values: &BTreeMap<String, NodeId>) -> NodeId {
        fn visit(
            m: &mut Module,
            n: NodeId,
            values: &HashMap<flatppl_core::id::Symbol, NodeId>,
            cache: &mut HashMap<NodeId, NodeId>,
        ) -> NodeId {
            if let Some(&v) = cache.get(&n) {
                return v;
            }
            let out = match m.node(n) {
                Node::Ref(r) if r.ns == RefNs::SelfMod => values.get(&r.name).copied().unwrap_or(n),
                Node::Call(_) => {
                    let children = m.node(n).children();
                    let new: Vec<_> = children
                        .iter()
                        .map(|&id| visit(m, id, values, cache))
                        .collect();
                    if children == new {
                        n
                    } else {
                        flatppl_core::graph::rebuild_with_children(m, n, &new)
                    }
                }
                _ => n,
            };
            cache.insert(n, out);
            out
        }
        let mut map = HashMap::new();
        for (k, &v) in values {
            map.insert(self.b.sym(k), v);
            map.insert(self.b.sym(&flat_name(k)), v);
        }
        visit(self.b.m, root, &map, &mut HashMap::new())
    }

    pub(super) fn function_over(&mut self, n: &str, variables: &[String]) -> Result<NodeId> {
        if variables.iter().all(|v| !self.ctx.fixed.contains_key(v)) {
            return self.function(n);
        }
        let mut ctx = self.ctx.clone();
        for v in variables {
            ctx.fixed.remove(v);
        }
        Lower::new(self.doc, &ctx, self.b.m, self.rate_inputs).function(n)
    }

    pub(super) fn function(&mut self, n: &str) -> Result<NodeId> {
        if let Some(&node) = self.functions.get(n) {
            return Ok(node);
        }
        let obj = self
            .doc
            .functions
            .get(n)
            .copied()
            .ok_or_else(|| Error::UnresolvedRef(n.to_owned()))?;
        let node = match kind(obj)? {
            "histfactory" => self.template_yields(
                obj,
                self.doc.channel(obj)?,
                &mut histfactory::Columns::new(0, false),
            )?,
            "derivative" | "integral" => {
                let derivative = kind(obj)? == "derivative";
                let body_name = string(obj, if derivative { "function" } else { "integrand" })?;
                // Keep the integration or differentiation variables symbolic, even
                // where a parameter point fixes their evaluation coordinates.
                let names = if derivative {
                    vec![string(obj, "x")?.to_owned()]
                } else {
                    strings(obj, "variables")?
                };
                let body = self.function_over(body_name, &names)?;
                if derivative {
                    let mut mapped = obj.clone();
                    mapped["x"] = Value::from(flat_name(&names[0]));
                    let body = primitives::derivative(&mut self.b, &mapped, body)?;
                    self.expand(body, &names)?
                } else {
                    let dom = if let Some(n) = obj["domain"].as_str() {
                        self.doc
                            .domains
                            .get(n)
                            .ok_or_else(|| Error::UnresolvedRef(n.to_owned()))?
                            .clone()
                    } else {
                        vec![]
                    };
                    let labels: Vec<_> = names.iter().map(|n| flat_name(n)).collect();
                    let ranges = names
                        .iter()
                        .zip(&labels)
                        .map(|(n, l)| Ok((l.as_str(), self.range(n, &dom)?)))
                        .collect::<Result<Vec<_>>>()?;
                    primitives::integral(&mut self.b, obj, body, &ranges)?
                }
            }
            _ => {
                let node = primitives::function(&mut self.b, obj)?;
                self.expand(node, &primitives::references(obj)?)?
            }
        };
        self.functions.insert(n.to_owned(), node);
        Ok(node)
    }

    pub(super) fn channel_rates(&mut self, obj: &Value) -> Result<NodeId> {
        let n = name(obj)?;
        let rates = format!("hs3_rates_{}", flat_name(n));
        let params = &self.rate_inputs[n];
        if params.is_empty() {
            return Ok(self.b.self_ref(&rates));
        }
        let args = params
            .iter()
            .map(|key| self.scalar(&Value::from(key.as_str())))
            .collect::<Result<Vec<_>>>()?;
        let callee = self.b.self_ref(&rates);
        Ok(self.b.m.alloc(Node::Call(Call {
            head: CallHead::User(callee),
            args: args.into(),
            named: Box::default(),
            inputs: None,
        })))
    }

    fn template_yields(
        &mut self,
        obj: &Value,
        channel: &histfactory::Channel<'_>,
        cols: &mut histfactory::Columns,
    ) -> Result<NodeId> {
        let refs = &channel.references;
        let node = histfactory::yields(&mut self.b, channel, cols, self.doc.clip_shapes)?;
        let node = self.expand(node, &refs.parameters.keys().cloned().collect::<Vec<_>>())?;
        let axes = axes::axes(obj, Usage::Bins)?;
        let mut custom = BTreeMap::new();
        for n in &refs.custom_functions {
            let scalar = self.function(n)?;
            let deps = self.doc.variables_of(n)?;
            let depends = axes.iter().any(|(axis, _)| deps.contains(axis));
            let value = if depends {
                let bins = axes::count(&axes)?;
                let mut vals = Vec::new();
                // HS3 stores the last axis contiguously. Evaluate the modifier
                // at each bin's coordinate before multiplying the template.
                for bin in 0..bins {
                    let mut idx = bin;
                    let mut coordinates = BTreeMap::new();
                    for (axis, range) in axes.iter().rev() {
                        let width = range.bins().ok_or_else(|| invalid("missing bin count"))?;
                        let i = idx % width;
                        idx /= width;
                        coordinates.insert(
                            axis.clone(),
                            self.b.lit_real(range.edge(i).midpoint(range.edge(i + 1))),
                        );
                    }
                    vals.push(self.replace(scalar, &coordinates));
                }
                self.b.array(&vals)
            } else {
                scalar
            };
            custom.insert(n.clone(), value);
        }
        Ok(self.replace(node, &custom))
    }

    pub(super) fn parameter_function(&mut self, body: NodeId, params: &[String]) -> NodeId {
        let inputs = params
            .iter()
            .map(|n| {
                let name = self.b.sym(&flat_name(n));
                (
                    name,
                    Ref {
                        ns: RefNs::SelfMod,
                        name,
                    },
                )
            })
            .collect::<Vec<_>>()
            .into();
        self.b.m.alloc(Node::Call(Call {
            head: CallHead::Builtin(BuiltinId::Functionof),
            args: Box::new([body]),
            named: Box::default(),
            inputs: Some(Inputs::Spec(inputs)),
        }))
    }

    // Inside a likelihood, a helper's arguments must be local. Reifying the
    // same input twice would make substitution across the boundaries ambiguous.
    pub(super) fn local_function(&mut self, body: NodeId, params: &[String]) -> NodeId {
        let mut values = BTreeMap::new();
        let mut inputs = Vec::new();
        for param in params {
            let name = flat_name(param);
            let local = Ref {
                ns: RefNs::Local,
                name: self.b.sym(&format!("_{name}_")),
            };
            values.insert(param.clone(), self.b.m.alloc(Node::Ref(local)));
            inputs.push((self.b.sym(&name), local));
        }
        let body = self.replace(body, &values);
        self.b.m.alloc(Node::Call(Call {
            head: CallHead::Builtin(BuiltinId::Functionof),
            args: Box::new([body]),
            named: Box::default(),
            inputs: Some(Inputs::Spec(inputs.into())),
        }))
    }

    pub(super) fn public_law(&mut self, obj: &Value, axes: &Axes) -> Result<NodeId> {
        let law = self.law(obj, axes)?;
        if law.counts {
            return Ok(law.shape);
        }
        let obs = if law.record {
            law.shape
        } else if law.coordinates.is_some() {
            if law
                .coordinates
                .as_ref()
                .is_some_and(|cs| cs.iter().any(Value::is_number))
            {
                // Keep all MvNormal slots for callers evaluating at mixed fixed
                // and named coordinates. Likelihood pairing projects by name.
                law.shape
            } else {
                let fields: Vec<_> = law
                    .variates
                    .iter()
                    .map(|n| self.b.str_lit(&flat_name(n)))
                    .collect();
                let fields = self.b.array(&fields);
                self.b.call("relabel", &[law.shape, fields])
            }
        } else if let [n] = law.variates.as_slice() {
            self.b.call_fields("joint", &[(&flat_name(n), law.shape)])
        } else {
            law.shape
        };
        if let Some(rate) = law.rate {
            let m = self.b.call("weighted", &[rate, obs]);
            Ok(self.b.call("PoissonProcess", &[m]))
        } else {
            Ok(obs)
        }
    }
}

fn data_binding(lower: &mut Lower, data: &Dataset) -> Result<NodeId> {
    match data {
        Dataset::Point { value, .. } => lower.literal(value),
        Dataset::Bins { contents, .. } => {
            let integer = files::integer_counts(contents);
            let ns = contents
                .iter()
                .map(|&n| {
                    if integer {
                        lower.b.lit_int(n as i64)
                    } else {
                        lower.b.lit_real(n)
                    }
                })
                .collect::<Vec<_>>();
            Ok(lower.b.array(&ns))
        }
        Dataset::Events {
            axes,
            entries,
            weights,
        } => {
            let mut fields = Vec::new();
            for (i, (axis, _)) in axes.iter().enumerate() {
                let column = entries
                    .iter()
                    .map(|row| lower.literal(&row[i]))
                    .collect::<Result<Vec<_>>>()?;
                let column = if column.is_empty() {
                    let seed = if matches!(axes[i].1, Axis::Categories(_)) {
                        lower.b.str_lit("")
                    } else {
                        lower.b.lit_real(0.0)
                    };
                    lower.empty_vector(seed)
                } else {
                    lower.b.array(&column)
                };
                fields.push((flat_name(axis), column));
            }
            if let Some(weights) = weights {
                let n = files::weight_name(axes);
                let vals = weights
                    .iter()
                    .map(|&w| lower.b.lit_real(w))
                    .collect::<Vec<_>>();
                let column = if vals.is_empty() {
                    let seed = lower.b.lit_real(0.0);
                    lower.empty_vector(seed)
                } else {
                    lower.b.array(&vals)
                };
                fields.push((n, column));
            }
            Ok(lower.b.call_fields(
                "table",
                &fields
                    .iter()
                    .map(|(k, v)| (k.as_str(), *v))
                    .collect::<Vec<_>>(),
            ))
        }
        Dataset::Combined {
            columns,
            components,
        } => {
            // A tuple preserves arbitrary selection labels and nested data shapes.
            let labels = columns
                .iter()
                .map(|s| lower.b.str_lit(s))
                .collect::<Vec<_>>();
            let names = if labels.is_empty() {
                let seed = lower.b.str_lit("");
                lower.empty_vector(seed)
            } else {
                lower.b.array(&labels)
            };
            let mut rows = vec![names];
            for (key, n) in components {
                let key = key.iter().map(|s| lower.b.str_lit(s)).collect::<Vec<_>>();
                let key = if key.is_empty() {
                    names
                } else {
                    lower.b.array(&key)
                };
                let data = lower.b.self_ref(&flat_name(n));
                rows.push(lower.b.call("tuple", &[key, data]));
            }
            if components.is_empty() {
                let seed = lower.b.lit_real(0.0);
                rows.push(lower.empty_vector(seed));
            }
            Ok(lower.b.call("tuple", &rows))
        }
    }
}

/// Prefer the paired axes when exposing a named distribution outside a likelihood.
fn uses(
    doc: &Workspace,
    obj: &Value,
    observed: Option<&Dataset>,
    out: &mut BTreeMap<String, Axes>,
    context: Option<usize>,
    owners: &mut BTreeMap<String, usize>,
    depth: usize,
) -> Result<()> {
    if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
        return Err(invalid("cyclic distribution dependency"));
    }
    // The public Gaussian retains its declared x, even if a reverse pairing sorts first.
    if doc.reversed_gaussian(obj, observed)?.is_some() {
        return Ok(());
    }
    let axes = observed.map(Dataset::axes).unwrap_or_default();
    let n = name(obj)?;
    if let Some(i) = context {
        owners.entry(n.to_owned()).or_insert(i);
    }
    if !axes.is_empty() {
        out.entry(n.to_owned()).or_insert_with(|| axes.to_vec());
    }
    if kind(obj)? == "combined_dist" {
        for (k, d) in factors::components(obj)? {
            let data = match observed {
                Some(Dataset::Combined { components, .. }) => {
                    components.get(&k).and_then(|n| doc.datasets.get(n))
                }
                _ => None,
            };
            uses(doc, doc.dist(&d)?, data, out, context, owners, depth + 1)?;
        }
    } else {
        for d in doc.references(obj)? {
            if let Some(sub) = doc.distributions.get(&d) {
                uses(doc, sub, observed, out, context, owners, depth + 1)?;
            }
        }
    }
    Ok(())
}

pub(super) fn module(
    doc: &Workspace,
    contexts: &[Context],
    mut observed: BTreeMap<String, Axes>,
    mut files: Option<&mut files::Files>,
) -> Result<Module> {
    let mut m = Module::new();
    let mut b = Builder::new(&mut m);
    b.stamp_compat();
    flatppl_pyhf::emit_standard_module(&mut b);
    flatppl_pyhf::bind_standard_module(&mut b, "specfun", StdModule::SpecialFunctions);
    flatppl_pyhf::bind_standard_module(&mut b, "poly", StdModule::Polynomials);
    let has_unselected = doc.likelihoods.keys().any(|n| {
        !doc.analyses
            .iter()
            .any(|a| a["likelihood"].as_str() == Some(n.as_str()))
    });
    let mut common_ctx = if has_unselected {
        Context::default()
    } else {
        contexts.first().cloned().unwrap_or_default()
    };
    common_ctx
        .axes
        .retain(|n, v| contexts.iter().all(|c| c.axes.get(n) == Some(v)));
    common_ctx
        .fixed
        .retain(|n, v| contexts.iter().all(|c| c.fixed.get(n) == Some(v)));
    let mut leaves = BTreeSet::new();
    for n in doc.functions.keys().chain(doc.distributions.keys()) {
        leaves.extend(doc.variables_of(n)?);
    }
    let mut occupied: BTreeSet<_> = doc
        .likelihoods
        .keys()
        .chain(doc.distributions.keys())
        .chain(doc.functions.keys())
        .chain(doc.datasets.keys())
        .chain(doc.domains.keys())
        .chain(doc.points.keys())
        .map(|n| flat_name(n))
        .collect();
    // Reify a channel only if analyses supply different constants. The
    // boundary must cover every remaining free input of that prediction.
    let varying: BTreeSet<_> = contexts
        .iter()
        .flat_map(|c| c.fixed.keys())
        .filter(|key| !common_ctx.fixed.contains_key(*key))
        .collect();
    let mut rate_inputs = BTreeMap::new();
    for (n, obj) in &doc.distributions {
        if kind(obj)? == "histfactory_dist" {
            let mut args = doc.variables_of(n)?;
            if args.iter().any(|v| varying.contains(v)) {
                args.retain(|v| !common_ctx.fixed.contains_key(v));
            } else {
                args.clear();
            }
            rate_inputs.insert(n.clone(), args);
        }
    }
    let mut lower = Lower::new(doc, &common_ctx, &mut m, &rate_inputs);
    for n in leaves {
        if !occupied.insert(flat_name(&n)) {
            continue;
        }
        let val = if let Some(v) = common_ctx.fixed.get(&n) {
            lower.literal(v)?
        } else {
            let set = domain_set(&mut lower.b, common_ctx.axes.get(&n));
            lower.b.call("elementof", &[set])
        };
        lower.b.bind(&flat_name(&n), val);
    }
    let mut owners = BTreeMap::new();
    for (n, l) in &doc.likelihoods {
        let context = doc
            .analyses
            .iter()
            .position(|a| a["likelihood"].as_str() == Some(n));
        for (i, d) in strings(l, "distributions")?.iter().enumerate() {
            let datum = l["data"]
                .get(i)
                .and_then(Value::as_str)
                .and_then(|n| doc.datasets.get(n));
            uses(
                doc,
                doc.dist(d)?,
                datum,
                &mut observed,
                context,
                &mut owners,
                0,
            )?;
        }
        for d in l["aux_distributions"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            uses(
                doc,
                doc.dist(d)?,
                None,
                &mut observed,
                context,
                &mut owners,
                0,
            )?;
        }
    }
    for (i, a) in doc.analyses.iter().enumerate() {
        if let Some(p) = a["prior"].as_str() {
            uses(
                doc,
                doc.dist(p)?,
                None,
                &mut observed,
                Some(i),
                &mut owners,
                0,
            )?;
        }
    }
    for (n, obj) in &doc.functions {
        // A truth resolution is a distributional kernel, not an ordinary density.
        let val = if kind(obj)? == "truth_model_function" {
            let zero = lower.b.lit_real(0.0);
            lower.b.call("Dirac", &[zero])
        } else {
            lower.function(n)?
        };
        lower.b.bind(&flat_name(n), val);
    }
    // One prediction serves the public distribution and every observation.
    for (id, (n, inputs)) in rate_inputs.iter().enumerate() {
        let obj = doc.dist(n)?;
        let channel = doc.channel(obj)?;
        let mut cols = histfactory::Columns::new(id, files.is_some());
        let local = !inputs.is_empty();
        let mut rates =
            match histfactory::bind_rates(&mut lower, obj, channel, id, &mut cols, local)? {
                Some(rates) => rates,
                None => lower.template_yields(obj, channel, &mut cols)?,
            };
        cols.bind(&mut lower.b, files.as_deref_mut())?;
        if local {
            rates = lower.local_function(rates, inputs);
        }
        lower.b.bind(&format!("hs3_rates_{}", flat_name(n)), rates);
    }
    for (n, obj) in &doc.distributions {
        let own = observed.get(n).cloned().unwrap_or_default();
        let chosen = owners
            .get(n)
            .and_then(|&i| contexts.get(i))
            .unwrap_or(&common_ctx);
        let mut view = Lower::new(doc, chosen, lower.b.m, &rate_inputs);
        let val = if kind(obj)? == "combined_dist" {
            view.combined_public(obj, &observed)?
        } else {
            view.public_law(obj, &own)?
        };
        lower.b.bind(&flat_name(n), val);
    }
    for (n, d) in &doc.datasets {
        let val = if let Some(files) = files.as_deref_mut()
            && let Some(data) = files::dataset(&mut lower.b, files, n, d)?
        {
            data
        } else {
            data_binding(&mut lower, d)?
        };
        lower.b.bind(&flat_name(n), val);
    }
    // ROOT typically emits the same parameter domain for every dataset.
    // Compare the ordered axes, since field order belongs to the public set.
    let mut domains: Vec<(&Axes, String)> = Vec::new();
    for (n, axes) in &doc.domains {
        if axes.is_empty() {
            continue;
        }
        if let Some((_, name)) = domains.iter().find(|(other, _)| *other == axes) {
            let alias = lower.b.self_ref(name);
            lower.b.bind(&flat_name(n), alias);
            continue;
        }
        domains.push((axes, flat_name(n)));
        let vals = axes
            .iter()
            .map(|(n, axis)| (flat_name(n), domain_set(&mut lower.b, Some(axis))))
            .collect::<Vec<_>>();
        let vals: Vec<_> = vals.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        let dom = lower.b.call_fields("cartprod", &vals);
        lower.b.bind(&flat_name(n), dom);
    }
    for (n, point) in &doc.points {
        if point.is_empty() {
            continue;
        }
        let mut vals = Vec::new();
        for (k, (v, c)) in point {
            let val = lower.literal(v)?;
            let val = if *c {
                lower.b.call("fixed", &[val])
            } else {
                val
            };
            vals.push((flat_name(k), val));
        }
        let vals: Vec<_> = vals.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        let p = lower.b.call_fields("record", &vals);
        lower.b.bind(&flat_name(n), p);
    }
    for (n, l) in &doc.likelihoods {
        let mut views = doc
            .analyses
            .iter()
            .zip(contexts)
            .filter(|(a, _)| a["likelihood"].as_str() == Some(n.as_str()));
        let mut first = true;
        for (a, ctx) in &mut views {
            for param in doc.parameters(l)? {
                if matches!(ctx.axes.get(&param), Some(Axis::Categories(_)))
                    && !ctx.fixed.contains_key(&param)
                {
                    return Err(Error::Unimplemented(format!(
                        "free categorical parameter `{param}` requires a finite set of string values"
                    )));
                }
            }
            let mut view = Lower::new(doc, ctx, &mut m, &rate_inputs);
            let scored = if first {
                let score = view.likelihood(l)?;
                view.b.bind(&flat_name(n), score);
                first = false;
                view.b.self_ref(&flat_name(n))
            } else {
                view.likelihood(l)?
            };
            let analysis = if let Some(prior) = a["prior"].as_str() {
                let free: Axes = doc
                    .parameters(l)?
                    .into_iter()
                    .filter(|n| !ctx.fixed.contains_key(n))
                    .map(|n| {
                        let axis = ctx.axes.get(&n).cloned().unwrap_or(Axis::Continuous {
                            lo: None,
                            hi: None,
                            bins: None,
                            edges: vec![],
                        });
                        (n, axis)
                    })
                    .collect();
                let p = view.public_law(doc.dist(prior)?, &free)?;
                if l["data"].is_null() {
                    view.b.call("tuple", &[scored, p])
                } else {
                    view.b.call("bayesupdate", &[scored, p])
                }
            } else {
                scored
            };
            let label = flat_name(name(a)?);
            if label != flat_name(n) || analysis != scored {
                let mut alias = label.clone();
                let mut i = 2;
                while !occupied.insert(alias.clone()) {
                    alias = format!("{label}_{i}");
                    i += 1;
                }
                view.b.bind(&alias, analysis);
            }
        }
        if first {
            let empty = Context::default();
            let mut bare = Lower::new(doc, &empty, &mut m, &rate_inputs);
            let v = bare.likelihood(l)?;
            bare.b.bind(&flat_name(n), v);
        }
    }
    let roots = m
        .bindings()
        .filter(|(_, b)| !matches!(m.resolve(b.name), "hepphys" | "specfun" | "poly"))
        .map(|(_, b)| b.name)
        .collect::<Vec<_>>();
    flatppl_core::graph::retain_reachable(&mut m, &roots);
    Ok(m)
}
