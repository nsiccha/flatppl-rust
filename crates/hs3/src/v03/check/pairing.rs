//! Factor identity, observation matching, and explicit constraint terms.
use crate::Result;
use crate::v03::{Diagnostic, axes::Usage, data::Dataset, document::Workspace, factors};
use crate::v03::{axes, invalid, kind, primitives, strings};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Check union identities and the terms required by each listed prediction.
pub(in crate::v03) fn factor_semantics(
    raw: &Value,
    doc: &Workspace,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut shared = BTreeMap::new();
    for group in ["distributions", "functions"] {
        for (i, obj) in raw[group].as_array().into_iter().flatten().enumerate() {
            if let Err(e) = model_constraints(doc, obj, &mut shared) {
                diagnostics.push(Diagnostic::error(format!("/{group}/{i}"), e.to_string()));
            }
        }
    }
    let constrained = shared.values().any(Option::is_some);
    for (i, l) in raw["likelihoods"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let mut audit = constrained.then(ConstraintCounts::default);
        let before = diagnostics.len();
        for group in ["distributions", "aux_distributions"] {
            for (j, dist) in l[group].as_array().into_iter().flatten().enumerate() {
                let datum = if group == "distributions" {
                    l["data"].get(j)
                } else {
                    None
                };
                let result = check_term(doc, dist, datum, audit.as_mut());
                if group == "aux_distributions"
                    && doc.root
                    && let Some(name) = dist.as_str()
                    && let Ok(vars) = doc.variables_of(name)
                {
                    for v in vars.iter().filter(|v| doc.functions.contains_key(*v)) {
                        diagnostics.push(Diagnostic::fallback(
                            format!("/likelihoods/{i}/{group}/{j}"),
                            format!("auxiliary variate `{v}` names a function. ROOT compatibility evaluates the function at its inputs"),
                        ));
                    }
                }
                let field = if datum.is_some() { "data" } else { group };
                let path = || format!("/likelihoods/{i}/{field}/{j}");
                match result {
                    Ok(Some(message)) => diagnostics.push(Diagnostic::fallback(path(), message)),
                    Err(e) => diagnostics.push(Diagnostic::error(path(), e.to_string())),
                    Ok(None) => {}
                }
            }
        }
        if diagnostics[before..].iter().all(|d| d.root_compatible)
            && let Some(audit) = audit
            && let Err(e) = audit.verify(doc)
        {
            diagnostics.push(Diagnostic::error(
                format!("/likelihoods/{i}"),
                e.to_string(),
            ));
        }
    }
}

fn model_constraints(
    doc: &Workspace,
    obj: &Value,
    shared: &mut BTreeMap<String, Option<String>>,
) -> Result<()> {
    match kind(obj)? {
        "histfactory" | "histfactory_dist" => {
            for (p, c) in &doc.channel(obj)?.references.parameters {
                if shared
                    .insert(p.clone(), c.clone())
                    .is_some_and(|prev| &prev != c)
                {
                    return Err(invalid(format!(
                        "inconsistent constraints for shared parameter `{p}`"
                    )));
                }
            }
        }
        "product_dist" => {
            let variates = doc.variates(obj, &[])?;
            for name in strings(obj, "factors")? {
                let own = doc.variates(doc.dist(&name)?, &[])?;
                if !own.is_empty()
                    && let Some(v) = doc
                        .variables_of(&name)?
                        .into_iter()
                        .find(|v| variates.contains(v) && !own.contains(v))
                {
                    return Err(invalid(format!(
                        "product factor `{name}` depends on another factor's variate `{v}`"
                    )));
                }
            }
        }
        "combined_dist" => {
            let leaves = selected_leaves(doc, obj, None, 0)?;
            let vars = doc.variates(obj, &[])?;
            for f in &leaves {
                let own = doc.variates(f, &[])?;
                for n in doc.references(f)? {
                    if doc
                        .variables_of(&n)?
                        .iter()
                        .any(|v| vars.contains(v) && !own.contains(v))
                    {
                        return Err(invalid(format!(
                            "union factor depends on a different factor's variate through `{n}`"
                        )));
                    }
                }
            }
        }
        "array_dist" => {
            let vars = doc.variates(obj, &[])?;
            for c in factors::array_components(obj)? {
                for n in primitives::references(&c)? {
                    if doc.variables_of(&n)?.iter().any(|v| vars.contains(v)) {
                        return Err(invalid(format!(
                            "array_dist component parameter `{n}` depends on a component variate"
                        )));
                    }
                }
            }
        }
        _ => {}
    }

    Ok(())
}

#[derive(Default)]
struct ConstraintCounts {
    required: BTreeSet<String>,
    counted: HashMap<factors::Identity, u8>,
    visited: BTreeSet<String>,
}
impl ConstraintCounts {
    fn record(&mut self, doc: &Workspace, leaf: &Value) -> Result<()> {
        count_factor(doc, leaf, &mut self.counted, 0)?;
        let mut stack = match leaf["name"].as_str() {
            Some(n) => vec![n.to_owned()],
            None => doc.references(leaf)?,
        };
        while let Some(n) = stack.pop() {
            if !self.visited.insert(n.clone()) {
                continue;
            }
            if let Some(obj) = doc.functions.get(&n).or_else(|| doc.distributions.get(&n)) {
                if matches!(kind(obj)?, "histfactory" | "histfactory_dist") {
                    self.required.extend(
                        doc.channel(obj)?
                            .references
                            .parameters
                            .values()
                            .flatten()
                            .cloned(),
                    );
                }
                stack.extend(doc.references(obj)?);
            }
        }
        Ok(())
    }
    fn verify(self, doc: &Workspace) -> Result<()> {
        for n in self.required {
            for f in selected_leaves(doc, doc.dist(&n)?, None, 0)? {
                if self.counted.get(&doc.identity(&f)?) != Some(&1) {
                    return Err(invalid(format!(
                        "required constraint `{n}` must contribute exactly once"
                    )));
                }
            }
        }
        Ok(())
    }
}

fn check_term(
    doc: &Workspace,
    dist: &Value,
    datum: Option<&Value>,
    mut audit: Option<&mut ConstraintCounts>,
) -> Result<Option<&'static str>> {
    let n = dist
        .as_str()
        .ok_or_else(|| invalid("expected distribution name"))?;
    let inline;
    let data = match datum {
        Some(v) if v.is_number() => {
            inline = Dataset::Point {
                axes: vec![],
                value: v.clone(),
            };
            Some(&inline)
        }
        Some(Value::String(n)) => Some(
            doc.datasets
                .get(n)
                .ok_or_else(|| crate::Error::UnresolvedRef(n.clone()))?,
        ),
        _ => None,
    };
    let obj = doc.dist(n)?;
    let reversed = doc.reversed_gaussian(obj, data)?;
    for leaf in selected_leaves(doc, reversed.as_ref().unwrap_or(obj), data, 0)? {
        if let Some(a) = audit.as_deref_mut() {
            a.record(doc, &leaf)?;
        }
    }
    Ok(reversed.map(|_| "the data observe the Gaussian mean. ROOT compatibility exchanges x and mean for this term"))
}

fn count_factor(
    doc: &Workspace,
    obj: &Value,
    counts: &mut std::collections::HashMap<factors::Identity, u8>,
    depth: usize,
) -> Result<()> {
    if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
        return Err(invalid("excessively deep product"));
    }
    let entry = counts.entry(doc.identity(obj)?).or_default();
    if *entry >= 2 {
        return Ok(());
    }
    *entry += 1;
    // A product is opaque in its enclosing union. Once the enclosing union
    // has removed duplicates, its internal factors retain their multiplicity.
    if kind(obj)? == "product_dist" {
        for n in strings(obj, "factors")? {
            for leaf in selected_leaves(doc, doc.dist(&n)?, None, depth + 1)? {
                count_factor(doc, &leaf, counts, depth + 1)?;
            }
        }
    }
    Ok(())
}

fn selected_leaves<'a>(
    doc: &Workspace<'a>,
    obj: &'a Value,
    data: Option<&Dataset>,
    depth: usize,
) -> Result<Vec<Cow<'a, Value>>> {
    if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
        return Err(invalid("excessively deep union"));
    }
    if !matches!(kind(obj)?, "combined_dist" | "array_dist")
        && !matches!(data, Some(Dataset::Combined { .. }))
    {
        validate_pair(doc, obj, data)?;
        return Ok(vec![Cow::Borrowed(obj)]);
    }
    let mut out = Vec::new();
    let mut shared = factors::FactorSet::default();
    fn visit<'a>(
        doc: &Workspace<'a>,
        leaf: Cow<'a, Value>,
        data: Option<&Dataset>,
        depth: usize,
        shared: &mut factors::FactorSet,
        out: &mut Vec<Cow<'a, Value>>,
    ) -> Result<()> {
        if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
            return Err(invalid("excessively deep union"));
        }
        let obj = &*leaf;
        match (kind(obj)?, data) {
            (
                "combined_dist",
                Some(Dataset::Combined {
                    columns,
                    components,
                }),
            ) => {
                if strings(obj, "columns")? != *columns {
                    return Err(invalid(
                        "combined distribution and data use different selection columns",
                    ));
                }
                let distributions = factors::components(obj)?;
                for (k, data) in components {
                    let n = distributions
                        .get(k)
                        .ok_or_else(|| invalid("combined dataset key has no distribution"))?;
                    let d = doc
                        .datasets
                        .get(data)
                        .ok_or_else(|| crate::Error::UnresolvedRef(data.clone()))?;
                    visit(
                        doc,
                        Cow::Borrowed(doc.dist(n)?),
                        Some(d),
                        depth + 1,
                        shared,
                        out,
                    )?;
                }
            }
            ("combined_dist", None) => {
                for n in factors::components(obj)?.into_values() {
                    visit(
                        doc,
                        Cow::Borrowed(doc.dist(&n)?),
                        None,
                        depth + 1,
                        shared,
                        out,
                    )?;
                }
            }
            ("combined_dist", _) | (_, Some(Dataset::Combined { .. })) => {
                return Err(invalid(
                    "combined distributions must be paired with combined data",
                ));
            }
            ("array_dist", _) => {
                let parts = factors::array_components(obj)?;
                if let Some(d) = data {
                    if matches!(d, Dataset::Point { .. }) && parts.len() != 1 {
                        return Err(invalid("point data require a single array component"));
                    }
                    if matches!(d, Dataset::Bins { .. }) {
                        return Err(invalid("array distributions require event data"));
                    }
                }
                for c in parts {
                    visit(doc, Cow::Owned(c), data, depth + 1, shared, out)?;
                }
            }

            _ => {
                validate_pair(doc, obj, data)?;
                let axes: Vec<_> = data
                    .into_iter()
                    .flat_map(Dataset::axes)
                    .map(|(n, _)| n.clone())
                    .collect();
                let vars = doc.variates(obj, &axes)?;
                let key = data
                    .map(|d| doc.observation_key(obj, &vars, d))
                    .transpose()?;
                if shared.insert(doc.identity(obj)?, &vars, key)? {
                    out.push(leaf);
                }
            }
        }
        Ok(())
    }
    visit(doc, Cow::Borrowed(obj), data, depth, &mut shared, &mut out)?;
    Ok(out)
}

fn validate_pair(doc: &Workspace, obj: &Value, data: Option<&Dataset>) -> Result<()> {
    let Some(data) = data else { return Ok(()) };
    let bins = matches!(
        kind(obj)?,
        "histfactory_dist" | "bincounts_extended_dist" | "bincounts_density_dist"
    );
    match data {
        Dataset::Bins { axes, contents } if bins => {
            if contents.iter().any(|v| *v < 0.) {
                return Err(invalid("observed counts cannot be negative"));
            }
            // A bincounts_extended_dist may inherit the binning of its shape.
            // Cycles and missing non-binned sources were rejected by validate.
            let mut prediction = obj;
            while prediction.get("axes").is_none() {
                prediction = doc.dist(crate::v03::string(prediction, "dist")?)?;
            }
            let prediction = axes::axes(prediction, Usage::Bins)?;
            if prediction.len() != axes.len()
                || !prediction
                    .iter()
                    .zip(axes)
                    .all(|((n, a), (m, b))| n == m && a.same_binning(b))
            {
                return Err(invalid("predicted bin axes do not match observed bin axes"));
            }
        }
        Dataset::Bins { .. } => {
            return Err(invalid(
                "binned observations require a distribution over bin counts",
            ));
        }
        _ if bins => {
            return Err(invalid(
                "distribution over bin counts requires binned observations",
            ));
        }
        Dataset::Point { axes, .. } => {
            let names = axes.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
            let vars = doc.variates(obj, &names)?;
            if vars.len() != 1 || !names.is_empty() && vars != names {
                return Err(invalid(
                    "point observation must match the single variate of its distribution",
                ));
            }
        }
        Dataset::Events { axes, .. } => {
            let names = axes.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
            if let Some(missing) = doc
                .variates(obj, &names)?
                .into_iter()
                .find(|var| !names.contains(var))
            {
                return Err(invalid(format!(
                    "event data are missing variate `{missing}`"
                )));
            }
        }
        _ => {}
    }
    Ok(())
}
