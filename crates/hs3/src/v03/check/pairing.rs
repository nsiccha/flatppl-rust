//! Factor identity, observation matching, and explicit constraint terms.
use crate::Result;
use crate::v03::{
    Diagnostic,
    axes::Usage,
    data::Dataset,
    document::{Workspace, references},
    factors, histfactory,
};
use crate::v03::{axes, invalid, kind, primitives, strings};
use serde_json::Value;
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
                if let Err(e) = result {
                    let field = if datum.is_some() { "data" } else { group };
                    diagnostics.push(Diagnostic::error(
                        format!("/likelihoods/{i}/{field}/{j}"),
                        e.to_string(),
                    ));
                }
            }
        }
        if diagnostics.len() == before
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
            for (p, c) in histfactory::references(obj)?.parameters {
                if shared
                    .insert(p.clone(), c.clone())
                    .is_some_and(|prev| prev != c)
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
                for n in references(f)? {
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
    counted: HashMap<Value, u8>,
    visited: BTreeSet<String>,
}
impl ConstraintCounts {
    fn record(&mut self, doc: &Workspace, leaf: &Value) -> Result<()> {
        count_factor(doc, leaf, &mut self.counted, 0)?;
        let mut stack = match leaf["name"].as_str() {
            Some(n) => vec![n.to_owned()],
            None => references(leaf)?,
        };
        while let Some(n) = stack.pop() {
            if !self.visited.insert(n.clone()) {
                continue;
            }
            if let Some(obj) = doc.functions.get(&n).or_else(|| doc.distributions.get(&n)) {
                if matches!(kind(obj)?, "histfactory" | "histfactory_dist") {
                    self.required.extend(
                        histfactory::references(obj)?
                            .parameters
                            .into_values()
                            .flatten(),
                    );
                }
                stack.extend(references(obj)?);
            }
        }
        Ok(())
    }
    fn verify(self, doc: &Workspace) -> Result<()> {
        for n in self.required {
            for f in selected_leaves(doc, doc.dist(&n)?, None, 0)? {
                if self.counted.get(&factors::identity(&f)?) != Some(&1) {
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
) -> Result<()> {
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
    for leaf in selected_leaves(doc, doc.dist(n)?, data, 0)? {
        if let Some(a) = audit.as_deref_mut() {
            a.record(doc, &leaf)?;
        }
    }
    Ok(())
}

fn count_factor(
    doc: &Workspace,
    obj: &Value,
    counts: &mut std::collections::HashMap<Value, u8>,
    depth: usize,
) -> Result<()> {
    if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
        return Err(invalid("excessively deep product"));
    }
    let entry = counts.entry(factors::identity(obj)?).or_default();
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

fn selected_leaves(
    doc: &Workspace,
    obj: &Value,
    data: Option<&Dataset>,
    depth: usize,
) -> Result<Vec<Value>> {
    if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
        return Err(invalid("excessively deep union"));
    }
    if !matches!(kind(obj)?, "combined_dist" | "array_dist")
        && !matches!(data, Some(Dataset::Combined { .. }))
    {
        validate_pair(doc, obj, data)?;
        return Ok(vec![obj.clone()]);
    }
    let mut out = Vec::new();
    let mut shared = factors::FactorSet::default();
    fn visit(
        doc: &Workspace,
        obj: &Value,
        data: Option<&Dataset>,
        depth: usize,
        shared: &mut factors::FactorSet,
        out: &mut Vec<Value>,
    ) -> Result<()> {
        if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
            return Err(invalid("excessively deep union"));
        }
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
                    visit(doc, doc.dist(n)?, Some(d), depth + 1, shared, out)?;
                }
            }
            ("combined_dist", None) => {
                for n in factors::components(obj)?.into_values() {
                    visit(doc, doc.dist(&n)?, None, depth + 1, shared, out)?;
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
                    visit(doc, &c, data, depth + 1, shared, out)?;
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
                let key = if let Some(d) = data {
                    let mut used: BTreeSet<_> = vars.iter().cloned().collect();
                    for n in references(obj)? {
                        used.extend(doc.variables_of(&n)?);
                    }
                    Some(d.observation_key(&vars, &used))
                } else {
                    None
                };
                if shared.insert(obj, &vars, key)? {
                    out.push(obj.clone());
                }
            }
        }
        Ok(())
    }
    visit(doc, obj, data, depth, &mut shared, &mut out)?;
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
