//! HS3 0.3. Likelihoods are assembled from the selected analysis and observed data.
mod axes;
mod check;
mod composite;
mod data;
mod document;
mod emit;
mod factors;
mod files;
mod histfactory;
mod primitives;
pub(crate) use primitives::{derivative, integral};
mod score;

use crate::{Diagnostic, Hs3Mode};
use crate::{Error, Result};
use document::{Context, Workspace};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

struct Checked<'a> {
    workspace: Workspace<'a>,
    contexts: Vec<Context>,
    warnings: Vec<Diagnostic>,
}

fn prepare(value: &Value, mode: Hs3Mode) -> Result<Checked<'_>> {
    let (mut diagnostics, channels) = check::validate(value);
    let structural_errors = diagnostics.iter().any(|d| !d.root_compatible);
    let workspace = match Workspace::parse(value, mode, channels) {
        Ok(w) => w,
        Err(_) if structural_errors => return Err(Error::Validation(diagnostics)),
        Err(e) => return Err(e),
    };
    if !structural_errors {
        check::factor_semantics(value, &workspace, &mut diagnostics);
    }
    let mut contexts = Vec::new();
    for (i, a) in workspace.analyses.iter().enumerate() {
        match workspace.context(i, a, &mut diagnostics) {
            Ok(c) => contexts.push(c),
            Err(_) if structural_errors => {}
            Err(e) => diagnostics.push(Diagnostic::error(format!("/analyses/{i}"), e.to_string())),
        }
    }
    if diagnostics
        .iter()
        .any(|d| mode == Hs3Mode::Strict || !d.root_compatible)
    {
        return Err(Error::Validation(diagnostics));
    }
    Ok(Checked {
        workspace,
        contexts,
        warnings: diagnostics,
    })
}

pub(crate) fn check_document(value: &Value) -> Result<()> {
    prepare(value, Hs3Mode::Strict).map(|_| ())
}
pub(crate) fn convert(
    value: &Value,
    mode: Hs3Mode,
    files: Option<&mut files::Files>,
) -> Result<crate::Hs3Conversion> {
    let mut checked = prepare(value, mode)?;
    if let Some(data) = value["data"].as_array() {
        for observation in data {
            if let Some(err) = data::unsupported_observation(observation) {
                return Err(err);
            }
        }
    }
    let doc = &checked.workspace;
    let mut observed = BTreeMap::new();
    if mode == Hs3Mode::RootCompatible
        && doc.likelihoods.is_empty()
        && doc.root
        && let Some(axes) = doc.root_event_axes()
    {
        let columns = axes.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>();
        for (n, obj) in &doc.distributions {
            let deps = doc.variables_of(n)?;
            let vars = doc.variates(obj, &columns)?;
            let used: axes::Axes = axes
                .iter()
                .filter(|(k, _)| vars.contains(k) && deps.contains(k))
                .cloned()
                .collect();
            if !used.is_empty() {
                observed.insert(n.clone(), used);
            }
        }
        if !observed.is_empty() {
            let names = observed
                .values()
                .flatten()
                .map(|(k, _)| k.as_str())
                .collect::<BTreeSet<_>>();
            let names = names.into_iter().collect::<Vec<_>>().join(", ");
            checked.warnings.push(Diagnostic::fallback("/data", format!(
                "no likelihood pairs these data. ROOT compatibility uses the common event axes ({names}) matching `default_domain` for standalone distributions"
            )));
        }
    }
    let module = emit::module(doc, &checked.contexts, observed, files)?;
    Ok(crate::Hs3Conversion {
        module,
        warnings: checked.warnings,
        legacy_analyses: false,
    })
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Unsupported(message.into())
}

fn string<'a>(v: &'a Value, field: &str) -> Result<&'a str> {
    v.get(field).and_then(Value::as_str).ok_or_else(|| {
        invalid(format!(
            "expected string `{field}` in {}",
            v.get("name").unwrap_or(&Value::Null)
        ))
    })
}
fn name(v: &Value) -> Result<&str> {
    string(v, "name")
}
fn kind(v: &Value) -> Result<&str> {
    string(v, "type")
}
fn array<'a>(v: &'a Value, field: &str) -> Result<&'a [Value]> {
    v.get(field)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| {
            invalid(format!(
                "expected array `{field}` in {}",
                v.get("name").unwrap_or(&Value::Null)
            ))
        })
}
fn strings(v: &Value, field: &str) -> Result<Vec<String>> {
    array(v, field)?
        .iter()
        .map(|s| {
            s.as_str()
                .map(str::to_owned)
                .ok_or_else(|| invalid(format!("expected a name in `{field}`")))
        })
        .collect()
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| invalid("expected a finite number"))
}
