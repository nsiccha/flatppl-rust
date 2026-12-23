//! Named HS3 objects and the parameter domain selected by each analysis.
use super::axes::{self, Axes, Axis, Usage};
use super::data::Dataset;
use super::{
    Diagnostic, array, factors, histfactory, invalid, kind, name, primitives, string, strings,
};
use crate::{Error, Result};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

type Objects<'a> = BTreeMap<String, &'a Value>;
type Point = BTreeMap<String, (Value, bool)>;

#[derive(Default, Clone, PartialEq)]
pub(super) struct Context {
    pub(super) axes: BTreeMap<String, Axis>,
    pub(super) fixed: BTreeMap<String, Value>,
}

pub(super) struct Workspace<'a> {
    channels: histfactory::Channels<'a>,
    binned_ids: BTreeMap<&'a str, usize>,
    pub(super) root: bool,
    pub(super) clip_shapes: bool,
    leaves_cache: RefCell<BTreeMap<String, BTreeSet<String>>>,
    pub(super) distributions: Objects<'a>,
    pub(super) functions: Objects<'a>,
    pub(super) likelihoods: Objects<'a>,
    pub(super) analyses: &'a [Value],
    pub(super) datasets: BTreeMap<String, Dataset>,
    pub(super) domains: BTreeMap<String, Axes>,
    pub(super) points: BTreeMap<String, Point>,
}

fn entries<'a>(doc: &'a Value, block: &str) -> Result<&'a [Value]> {
    if doc.get(block).is_none() {
        Ok(&[])
    } else {
        array(doc, block)
    }
}
fn collect<'a, T>(
    doc: &'a Value,
    block: &str,
    f: impl Fn(&'a Value) -> Result<T>,
) -> Result<BTreeMap<String, T>> {
    entries(doc, block)?
        .iter()
        .map(|v| Ok((name(v)?.to_owned(), f(v)?)))
        .collect()
}
fn optional_names(v: &Value, key: &str) -> Result<Vec<String>> {
    if v.get(key).is_some() {
        strings(v, key)
    } else {
        Ok(Vec::new())
    }
}

impl<'a> Workspace<'a> {
    pub(super) fn parse(
        doc: &'a Value,
        mode: crate::Hs3Mode,
        channels: histfactory::Channels<'a>,
    ) -> Result<Self> {
        let objects = |k| collect(doc, k, Ok);
        let root = crate::reader::is_root(doc);
        Ok(Self {
            root,
            channels,
            binned_ids: factors::binned_ids(entries(doc, "distributions")?)?,
            clip_shapes: root && mode == crate::Hs3Mode::RootCompatible,
            leaves_cache: RefCell::default(),
            distributions: objects("distributions")?,
            functions: objects("functions")?,
            likelihoods: objects("likelihoods")?,
            analyses: entries(doc, "analyses")?,
            datasets: collect(doc, "data", Dataset::parse)?,
            domains: collect(doc, "domains", |v| axes::axes(v, Usage::Domain))?,
            points: collect(doc, "parameter_points", |p| {
                array(p, "parameters")?
                    .iter()
                    .map(|v| {
                        Ok((
                            name(v)?.to_owned(),
                            (v["value"].clone(), v["const"].as_bool().unwrap_or(false)),
                        ))
                    })
                    .collect()
            })?,
        })
    }

    pub(super) fn identity(&self, obj: &Value) -> Result<factors::Identity> {
        if let Some(n) = obj["name"].as_str()
            && let Some(&id) = self.binned_ids.get(n)
        {
            return Ok(factors::Identity::Binned(id));
        }
        factors::identity(obj)
    }

    pub(super) fn observation_key(
        &self,
        obj: &Value,
        variates: &[String],
        data: &Dataset,
    ) -> Result<Value> {
        let mut used = BTreeSet::new();
        // Only event data need a projection onto the columns used by this factor.
        if matches!(data, Dataset::Events { .. }) {
            used.extend(variates.iter().cloned());
            for n in self.references(obj)? {
                used.extend(self.variables_of(&n)?);
            }
        }
        Ok(data.observation_key(variates, &used))
    }

    pub(super) fn channel(&self, obj: &Value) -> Result<&histfactory::Channel<'a>> {
        let n = name(obj)?;
        self.channels
            .get(n)
            .ok_or_else(|| Error::UnresolvedRef(n.to_owned()))
    }

    pub(super) fn dist(&self, n: &str) -> Result<&'a Value> {
        self.distributions
            .get(n)
            .copied()
            .ok_or_else(|| Error::UnresolvedRef(n.to_owned()))
    }

    /// The scalar names on which this object depends, including its variates.
    pub(super) fn variables_of(&self, n: &str) -> Result<Vec<String>> {
        self.leaves(n, &mut BTreeSet::new())
            .map(|s| s.into_iter().collect())
    }

    fn leaves(&self, n: &str, path: &mut BTreeSet<String>) -> Result<BTreeSet<String>> {
        if let Some(cached) = self.leaves_cache.borrow().get(n) {
            return Ok(cached.clone());
        }
        let Some(obj) = self.functions.get(n).or_else(|| self.distributions.get(n)) else {
            return Ok(BTreeSet::from([n.to_owned()]));
        };
        if path.len() >= flatppl_core::DEFAULT_MAX_DEPTH || !path.insert(n.to_owned()) {
            return Err(invalid(format!(
                "cyclic or excessively deep reference at `{n}`"
            )));
        }
        let mut result: BTreeSet<_> = variate_labels(obj)?.into_iter().collect();
        for r in self.references(obj)? {
            result.extend(self.leaves(&r, path)?);
        }
        if kind(obj)? == "integral" {
            for v in strings(obj, "variables")? {
                result.remove(&v);
            }
        }
        path.remove(n);
        self.leaves_cache
            .borrow_mut()
            .insert(n.to_owned(), result.clone());
        Ok(result)
    }

    pub(super) fn variates(&self, obj: &Value, observed: &[String]) -> Result<Vec<String>> {
        self.variate_inner(obj, observed, 0)
    }
    fn variate_inner(&self, obj: &Value, observed: &[String], depth: usize) -> Result<Vec<String>> {
        if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
            return Err(invalid("cyclic distribution reference"));
        }
        let sub = |n: &str| self.variate_inner(self.dist(n)?, observed, depth + 1);
        let mut vars = match kind(obj)? {
            "histfactory_dist" | "bincounts_extended_dist" | "bincounts_density_dist" => Vec::new(),
            "rate_density_dist" => vec![string(obj, "x")?.to_owned()],
            "rate_extended_dist" => sub(string(obj, "dist")?)?,
            "efficiency_product_pdf_dist" => sub(string(obj, "pdf")?)?,
            "generic_dist" | "density_function_dist" | "log_density_function_dist" => {
                let deps = self.variables_of(name(obj)?)?;
                let vars: Vec<_> = observed
                    .iter()
                    .filter(|v| deps.contains(v))
                    .cloned()
                    .collect();
                if vars.is_empty() && observed.len() == 1 {
                    observed.to_vec()
                } else if vars.is_empty() && deps.len() == 1 {
                    deps
                } else {
                    vars
                }
            }
            "mixture_dist" | "mixture_model" => {
                if let Some(v) = array(obj, "summands")?.first() {
                    let n = v
                        .as_str()
                        .ok_or_else(|| invalid("invalid mixture summand"))?;
                    if let Some(f) = self.functions.get(n) {
                        vec![string(f, "x")?.to_owned()]
                    } else {
                        sub(n)?
                    }
                } else {
                    Vec::new()
                }
            }
            "array_dist" => factors::array_components(obj)?
                .iter()
                .map(|v| string(v, "x").map(str::to_owned))
                .collect::<Result<_>>()?,
            "product_dist" | "combined_dist" => {
                let subs: Vec<_> = if kind(obj)? == "product_dist" {
                    strings(obj, "factors")?
                } else {
                    factors::components(obj)?.into_values().collect()
                };
                let mut vars = Vec::new();
                for n in subs {
                    vars.extend(sub(&n)?);
                }
                vars
            }
            _ => primitives::variates(obj)?,
        };
        let mut seen = BTreeSet::new();
        vars.retain(|v| seen.insert(v.clone()));
        Ok(vars)
    }

    /// RooGaussian may observe its location instead of x. The Gaussian kernel
    /// is symmetric in these two arguments. Its normalization range belongs
    /// to the paired data, so never change the shared distribution.
    pub(super) fn reversed_gaussian(
        &self,
        obj: &Value,
        data: Option<&Dataset>,
    ) -> Result<Option<Value>> {
        let Some(data) = data else { return Ok(None) };
        if !self.root
            || !crate::reader::observes_mean(obj, |v| data.axes().iter().any(|(n, _)| n == v))
        {
            return Ok(None);
        }

        let mean = string(obj, "mean")?;
        if self.functions.contains_key(mean) || self.functions.contains_key(string(obj, "x")?) {
            return Err(invalid(
                "exchanging Gaussian x and mean requires two direct variables",
            ));
        }
        if let Some(sigma) = obj["sigma"].as_str()
            && self.variables_of(sigma)?.iter().any(|v| v == mean)
        {
            return Err(invalid("the Gaussian width depends on the observed mean"));
        }
        let mut reversed = obj.clone();
        reversed["x"] = obj["mean"].clone();
        reversed["mean"] = obj["x"].clone();
        Ok(Some(reversed))
    }

    pub(super) fn parameters(&self, l: &Value) -> Result<BTreeSet<String>> {
        let mut result = BTreeSet::new();
        let data = l["data"].as_array();
        for (i, d) in strings(l, "distributions")?.iter().enumerate() {
            if l["data"].is_null() {
                result.extend(self.variables_of(d)?);
                continue;
            }
            let datum = data
                .and_then(|a| a.get(i))
                .and_then(Value::as_str)
                .and_then(|n| self.datasets.get(n));
            self.pair_parameters(d, datum, 0, &mut result)?;
        }
        for d in optional_names(l, "aux_distributions")? {
            // ROOT can evaluate a constraint at a derived quantity. Its
            // dependencies are inputs. Paired variates remain data labels.
            for v in self.variables_of(&d)? {
                if self.root && self.functions.contains_key(&v) {
                    result.extend(self.variables_of(&v)?);
                } else {
                    result.insert(v);
                }
            }
        }
        Ok(result)
    }

    fn pair_parameters(
        &self,
        n: &str,
        datum: Option<&Dataset>,
        depth: usize,
        out: &mut BTreeSet<String>,
    ) -> Result<()> {
        if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
            return Err(invalid("cyclic combined distribution"));
        }
        let obj = self.dist(n)?;
        if kind(obj)? == "combined_dist" {
            let parts = match datum {
                Some(Dataset::Combined { components, .. }) => Some(components),
                _ => None,
            };
            for (key, child) in factors::components(obj)? {
                let d = parts
                    .and_then(|m| m.get(&key))
                    .and_then(|n| self.datasets.get(n));
                self.pair_parameters(&child, d, depth + 1, out)?;
            }
        } else {
            let observed: Vec<_> = datum
                .into_iter()
                .flat_map(Dataset::axes)
                .map(|(n, _)| n.clone())
                .collect();
            let reversed = self.reversed_gaussian(obj, datum)?;
            let vars = self.variates(reversed.as_ref().unwrap_or(obj), &observed)?;
            out.extend(
                self.variables_of(n)?
                    .into_iter()
                    .filter(|p| !vars.contains(p) && !observed.contains(p)),
            );
        }
        Ok(())
    }

    pub(super) fn root_event_axes(&self) -> Option<&Axes> {
        let Dataset::Events { axes, .. } = self.datasets.values().next()? else {
            return None;
        };
        let matches = |other: &Axes| {
            axes.iter()
                .all(|(name, axis)| other.iter().any(|(n, a)| n == name && a.same_range(axis)))
        };
        if !matches(self.domains.get("default_domain")?) {
            return None;
        }
        self.datasets.values().all(|data| matches!(data,
            Dataset::Events { axes: other, .. } if other.len() == axes.len() && matches(other)
        )).then_some(axes)
    }

    /// Evaluate only the fixed values in ROOT's unselected default objects. No free
    /// range or start value supplies a missing parameter.
    fn root_fixed(&self, n: &str) -> Result<Option<(Value, &'static str)>> {
        let axis = self
            .domains
            .get("default_domain")
            .and_then(|a| a.iter().find(|(k, _)| k == n));
        let axis = match axis {
            Some((_, Axis::Fixed(v))) => Some(Value::from(*v)),
            _ => None,
        };
        let point = self
            .points
            .get("default_values")
            .and_then(|p| p.get(n))
            .filter(|(_, fixed)| *fixed);
        if let (Some(a), Some((p, _))) = (&axis, point)
            && a != p
            && a.as_f64() != p.as_f64()
        {
            return Err(invalid(format!(
                "ROOT defaults conflict for parameter `{n}`"
            )));
        }
        Ok(axis
            .map(|v| (v, "default_domain"))
            .or_else(|| point.map(|(v, _)| (v.clone(), "default_values"))))
    }

    pub(super) fn context(
        &self,
        index: usize,
        a: &Value,
        diagnostics: &mut Vec<Diagnostic>,
    ) -> Result<Context> {
        let mut ctx = Context::default();
        for (i, n) in strings(a, "domains")?.iter().enumerate() {
            let dom = self
                .domains
                .get(n)
                .ok_or_else(|| Error::UnresolvedRef(n.clone()))?;
            for (p, axis) in dom {
                if ctx.axes.insert(p.clone(), axis.clone()).is_some() {
                    diagnostics.push(Diagnostic::error(
                        format!("/analyses/{index}/domains/{i}"),
                        format!("selected domains both define axis `{p}`"),
                    ));
                }
                if let Axis::Fixed(v) = axis {
                    ctx.fixed.insert(p.clone(), Value::from(*v));
                }
            }
        }
        if let Some(n) = a["init"].as_str() {
            let point = self
                .points
                .get(n)
                .ok_or_else(|| Error::UnresolvedRef(n.to_owned()))?;
            for (p, (v, fixed)) in point {
                if ctx.axes.get(p).is_some_and(|axis| !axis.accepts(v))
                    || (v.is_string() && !matches!(ctx.axes.get(p), Some(Axis::Categories(_))))
                {
                    diagnostics.push(Diagnostic::error(
                        format!("/analyses/{index}/init"),
                        format!("parameter `{p}` in `{n}` lies outside its selected axis"),
                    ));
                }
                if *fixed {
                    ctx.fixed.insert(p.clone(), v.clone());
                }
            }
        }
        let n = string(a, "likelihood")?;
        let likelihood = self
            .likelihoods
            .get(n)
            .ok_or_else(|| Error::UnresolvedRef(n.to_owned()))?;
        let params = self.parameters(likelihood)?;
        for (i, p) in optional_names(a, "parameters_of_interest")?
            .iter()
            .enumerate()
        {
            if !params.contains(p) {
                diagnostics.push(Diagnostic::error(
                    format!("/analyses/{index}/parameters_of_interest/{i}"),
                    format!("parameter of interest `{p}` is not a parameter of likelihood `{n}`"),
                ));
            }
        }
        for p in &params {
            if ctx.axes.contains_key(p) || ctx.fixed.contains_key(p) {
                continue;
            }
            let path = format!("/analyses/{index}/domains");
            if let Some((value, source)) = self.root_fixed(p)? {
                ctx.fixed.insert(p.clone(), value);
                diagnostics.push(Diagnostic::fallback(path,format!("analysis `{}` omits parameter `{p}`. ROOT compatibility uses its fixed value from `{source}`",name(a)?)));
            } else if self.root
                && let Some((value, false)) =
                    self.points.get("default_values").and_then(|v| v.get(p))
                && let Some((_, axis @ Axis::Continuous { .. })) = self
                    .domains
                    .get("default_domain")
                    .and_then(|axes| axes.iter().find(|(key, _)| key == p))
                && axis.accepts(value)
            {
                ctx.axes.insert(p.clone(), axis.clone());
                diagnostics.push(Diagnostic::fallback(path,format!("analysis `{}` omits parameter `{p}`. ROOT compatibility keeps it free over its range in `default_domain`",name(a)?)));
            } else {
                diagnostics.push(Diagnostic::error(path,format!("analysis `{}` must select a domain or a constant parameter point for `{p}`",name(a)?)));
            }
        }
        if let Some(n) = a["prior"].as_str() {
            let free: Vec<_> = params
                .into_iter()
                .filter(|p| !ctx.fixed.contains_key(p))
                .collect();
            let vars = self.variates(self.dist(n)?, &free)?;
            for p in free.iter().filter(|p| !vars.contains(p)) {
                diagnostics.push(Diagnostic::error(
                    format!("/analyses/{index}/prior"),
                    format!("prior `{n}` does not cover free parameter `{p}`"),
                ));
            }
        }
        if let Some(data) = likelihood["data"].as_array() {
            for dataset in data.iter().filter_map(Value::as_str) {
                self.check_ranges(dataset, &ctx, index, diagnostics, &mut BTreeSet::new())?;
            }
        }
        Ok(ctx)
    }

    fn check_ranges(
        &self,
        n: &str,
        ctx: &Context,
        index: usize,
        ds: &mut Vec<Diagnostic>,
        seen: &mut BTreeSet<String>,
    ) -> Result<()> {
        if !seen.insert(n.to_owned()) {
            return Ok(());
        }
        if seen.len() > flatppl_core::DEFAULT_MAX_DEPTH {
            return Err(invalid("excessively deep combined data"));
        }
        let data = self
            .datasets
            .get(n)
            .ok_or_else(|| Error::UnresolvedRef(n.to_owned()))?;
        for (p, axis) in data.axes() {
            if ctx
                .axes
                .get(p)
                .is_some_and(|domain| !domain.same_range(axis))
            {
                ds.push(Diagnostic::error(
                    format!("/analyses/{index}/domains"),
                    format!("selected domain range for `{p}` disagrees with data set `{n}`"),
                ));
            }
        }
        if let Dataset::Combined { components, .. } = data {
            for child in components.values() {
                self.check_ranges(child, ctx, index, ds, seen)?;
            }
        }
        seen.remove(n);
        Ok(())
    }
}

// An observable field is a label, even when a global object has the same name.
fn variate_labels(v: &Value) -> Result<Vec<String>> {
    match kind(v)? {
        "array_dist" => factors::array_components(v)?
            .iter()
            .map(|c| string(c, "x").map(str::to_owned))
            .collect(),
        "rate_density_dist" | "bincounts_density_dist" => Ok(vec![string(v, "x")?.to_owned()]),
        "product_dist"
        | "combined_dist"
        | "histfactory_dist"
        | "rate_extended_dist"
        | "bincounts_extended_dist"
        | "density_function_dist"
        | "log_density_function_dist"
        | "efficiency_product_pdf_dist"
        | "mixture_dist"
        | "mixture_model" => Ok(vec![]),
        k if k.ends_with("_dist") => primitives::variates(v),
        _ => Ok(vec![]),
    }
}

impl Workspace<'_> {
    pub(super) fn references(&self, v: &Value) -> Result<Vec<String>> {
        let k = kind(v)?;
        let fields: &[&str] = match k {
            "rate_extended_dist" | "bincounts_extended_dist" => &["rate", "dist"],
            "rate_density_dist" | "bincounts_density_dist" => &["density"],
            "density_function_dist" | "log_density_function_dist" => &["function"],
            "efficiency_product_pdf_dist" => &["eff", "pdf"],
            "mixture_dist" | "mixture_model" => &["summands", "coefficients"],
            "product_dist" => &["factors"],
            "combined_dist" => return Ok(factors::components(v)?.into_values().collect()),
            "array_dist" => {
                let mut vars = Vec::new();
                for c in factors::array_components(v)? {
                    vars.extend(self.references(&c)?);
                }
                return Ok(vars);
            }
            "histfactory" | "histfactory_dist" => {
                let r = &self.channel(v)?.references;
                return Ok(r
                    .parameters
                    .keys()
                    .chain(&r.custom_functions)
                    .cloned()
                    .collect());
            }
            _ => return primitives::references(v),
        };
        let mut result = Vec::new();
        for field in fields {
            match &v[*field] {
                Value::String(n) => result.push(n.clone()),
                Value::Number(_) => {}
                Value::Array(a) => {
                    result.extend(a.iter().filter_map(Value::as_str).map(str::to_owned))
                }
                _ => return Err(invalid(format!("invalid operand `{field}` for {k}"))),
            }
        }
        Ok(result)
    }
}
