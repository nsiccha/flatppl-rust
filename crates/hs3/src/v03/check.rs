//! Document-level HS3 0.3 checks, independent of FlatPPL lowering support.
mod data;
mod models;
mod pairing;

use super::axes::Usage;
use super::{Diagnostic, histfactory::Channels};
pub(super) use pairing::factor_semantics;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

const GROUPS: [&str; 7] = [
    "distributions",
    "functions",
    "data",
    "likelihoods",
    "domains",
    "parameter_points",
    "analyses",
];

fn identifier(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
        && bytes.all(|c| c.is_ascii_alphanumeric() || c == b'_')
        && !matches!(
            name,
            "PI" | "EULER"
                | "TRUE"
                | "FALSE"
                | "ifelse"
                | "exp"
                | "log"
                | "sqrt"
                | "abs"
                | "floor"
                | "ceil"
                | "pow"
                | "min"
                | "max"
                | "sin"
                | "cos"
                | "tan"
                | "asin"
                | "acos"
                | "atan"
                | "erf"
        )
}

#[derive(Clone, Copy)]
enum Slot {
    Variable,
    Operand,
    Function,
    Distribution,
    Resolution,
    Models,
    Model,
    Requirement,
    Bool,
    Vars,
    Operands,
    Dists,
    Domain,
    Point,
    Likelihood,
    Data,
    Str,
    Number,
}

struct Check<'a> {
    names: BTreeMap<&'a str, &'static str>,
    channels: Channels<'a>,
    categories: BTreeMap<&'a str, Vec<&'a Value>>,
    models: BTreeMap<&'a str, &'a Value>,
    diagnostics: Vec<Diagnostic>,
    edges: BTreeMap<&'a str, Vec<(&'a str, String)>>,
    source: Option<&'a str>,
}

impl<'a> Check<'a> {
    fn error(&mut self, path: &str, message: impl Into<String>) {
        self.diagnostics
            .push(Diagnostic::error(path, message.into()));
    }

    fn result<T>(&mut self, path: &str, r: crate::Result<T>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                self.error(path, e.to_string());
                None
            }
        }
    }

    fn node(&mut self, path: &str, v: &'a Value, s: Slot) {
        use Slot::*;
        let reference = match s {
            Vars | Operands | Dists | Models => {
                if let Some(items) = v.as_array() {
                    let child = match s {
                        Vars => Variable,
                        Operands => Operand,
                        Models => Model,
                        _ => Distribution,
                    };
                    for (i, item) in items.iter().enumerate() {
                        self.node(&format!("{path}/{i}"), item, child);
                    }
                } else {
                    self.error(path, "expected an array");
                }
                return;
            }
            Bool => {
                if !v.is_boolean() {
                    self.error(path, "expected a boolean");
                }
                return;
            }
            Number => {
                if !v.is_number() {
                    self.error(path, "expected a number");
                }
                return;
            }
            Str => {
                if !v.is_string() {
                    self.error(path, "expected a string");
                }
                return;
            }
            Operand if v.is_number() => return,
            Variable => {
                if !v.as_str().is_some_and(identifier) {
                    self.error(path, "expected an HS3 identifier");
                }
                return;
            }
            Operand => "functions",
            Function => "functions",
            Distribution | Requirement => "distributions",
            Resolution | Model => "resolution model or distribution",
            Domain => "domains",
            Point => "parameter_points",
            Likelihood => "likelihoods",
            Data => "data",
        };
        let Some(n) = v.as_str() else {
            self.error(
                path,
                if matches!(s, Operand) {
                    "expected a number or name"
                } else {
                    "expected a reference name"
                },
            );
            return;
        };
        if matches!(s, Operand) && !identifier(n) {
            self.error(path, format!("invalid HS3 identifier `{n}`"));
            return;
        }
        if matches!(s, Operand) && !self.names.contains_key(n) {
            return;
        }
        let valid = match s {
            Resolution | Model => self.models.get(n).is_some_and(|obj| {
                matches!(
                    obj["type"].as_str(),
                    Some("gauss_model_function" | "truth_model_function" | "mixture_model")
                ) || matches!(s, Model) && self.names.get(n) == Some(&"distributions")
            }),
            _ => self.names.get(n) == Some(&reference),
        };
        if !valid {
            self.error(
                path,
                format!("`{n}` does not reference an entry of `{reference}`"),
            );
        } else if !matches!(s, Requirement)
            && let Some(source) = self.source
        {
            self.edges
                .entry(source)
                .or_default()
                .push((n, path.to_owned()));
        }
    }

    fn field(&mut self, p: &str, v: &'a Value, key: &str, s: Slot) {
        let path = format!("{p}/{key}");
        if let Some(val) = v.get(key) {
            self.node(&path, val, s)
        } else {
            self.error(&path, format!("missing `{key}`"))
        }
    }

    fn optional(&mut self, p: &str, v: &'a Value, key: &str, s: Slot) {
        if v.get(key).is_some() {
            self.field(p, v, key, s)
        }
    }

    fn known(&mut self, p: &str, obj: &Value, known: impl Fn(&str) -> bool) {
        if let Some(fields) = obj.as_object() {
            for key in fields.keys().filter(|k| !known(k)) {
                let escaped = key.replace('~', "~0").replace('/', "~1");
                self.error(
                    &format!("{p}/{escaped}"),
                    format!("unknown component `{key}`"),
                );
            }
        }
    }

    fn keys(&mut self, p: &str, obj: &Value, keys: &[&str]) {
        self.known(p, obj, |k| keys.contains(&k));
    }

    fn fields(&mut self, p: &str, v: &'a Value, fields: &[(&str, Slot)]) {
        for &(key, s) in fields {
            self.field(p, v, key, s);
        }
    }

    fn selections(&mut self, p: &str, v: &'a Value, key: &str, target: Slot) {
        let cols = v["columns"].as_array();
        if let Some(cols) = cols {
            for (i, c) in cols.iter().enumerate() {
                let Some(n) = c.as_str() else { continue };
                let declared = self
                    .categories
                    .get(n)
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                if let Some(first) = declared.first().and_then(|v| v.as_array()) {
                    if declared.iter().any(|a| {
                        a.as_array().is_none_or(|a| {
                            a.len() != first.len() || a.iter().any(|key| !first.contains(key))
                        })
                    }) {
                        self.error(
                            &format!("{p}/columns/{i}"),
                            format!("inconsistent categories for selection column `{n}`"),
                        );
                    }
                } else {
                    self.error(
                        &format!("{p}/columns/{i}"),
                        format!("selection column `{n}` has no categorical domain axis"),
                    );
                }
            }
        }
        if let Some(parts) = v["components"].as_array() {
            for (i, part) in parts.iter().enumerate() {
                let cp = format!("{p}/components/{i}");
                self.keys(&cp, part, &["key", key]);
                self.field(&cp, part, key, target);
                if let (Some(cols), Some(values)) = (cols, part["key"].as_array()) {
                    for (j, (c, k)) in cols.iter().zip(values).enumerate() {
                        if let Some(labels) = c
                            .as_str()
                            .and_then(|n| self.categories.get(n)?.first()?.as_array())
                            && !labels.contains(k)
                        {
                            self.error(
                                &format!("{cp}/key/{j}"),
                                "key label is outside its selection column",
                            );
                        }
                    }
                }
            }
        }
    }

    fn object(&mut self, group: &str, p: &str, v: &'a Value) {
        use Slot::*;
        let known: &[&str] = match group {
            "likelihoods" => &["name", "distributions", "data", "aux_distributions"],
            "parameter_points" => &["name", "parameters"],
            "domains" => &["name", "type", "axes"],
            "analyses" => &[
                "name",
                "likelihood",
                "prior",
                "init",
                "parameters_of_interest",
                "domains",
            ],
            _ => &[],
        };
        if !known.is_empty() {
            self.keys(p, v, known);
        }
        match group {
            "functions" | "distributions" => self.model(group, p, v),
            "domains" => {
                if v["type"] != "product_domain" {
                    self.error(&format!("{p}/type"), "expected product_domain");
                }
                self.axes(p, v, Usage::Domain);
            }
            "parameter_points" => {
                let Some(params) = v["parameters"].as_array() else {
                    self.error(&format!("{p}/parameters"), "expected an array");
                    return;
                };
                let mut seen = BTreeSet::new();
                for (i, param) in params.iter().enumerate() {
                    let pp = format!("{p}/parameters/{i}");
                    self.keys(&pp, param, &["name", "value", "const"]);
                    self.field(&pp, param, "name", Variable);
                    if let Some(n) = param["name"].as_str()
                        && let Some(group) = self.names.get(n)
                    {
                        self.error(
                            &format!("{pp}/name"),
                            format!("`{n}` names an object in `{group}`, not a model parameter"),
                        );
                    }
                    if let Some(n) = param["name"].as_str()
                        && !seen.insert(n)
                    {
                        self.error(&format!("{pp}/name"), "duplicate parameter point entry");
                    }
                    if !(param["value"].is_number() || param["value"].is_string()) {
                        self.error(
                            &format!("{pp}/value"),
                            "expected a number or category label",
                        );
                    }
                    self.optional(&pp, param, "const", Bool);
                }
            }
            "analyses" => {
                self.field(p, v, "likelihood", Likelihood);
                self.optional(p, v, "prior", Distribution);
                self.optional(p, v, "init", Point);
                self.optional(p, v, "parameters_of_interest", Vars);
                if let Some(domains) = v["domains"].as_array() {
                    for (i, d) in domains.iter().enumerate() {
                        self.node(&format!("{p}/domains/{i}"), d, Domain);
                    }
                } else {
                    self.error(&format!("{p}/domains"), "expected an array of domain names");
                }
            }
            "likelihoods" => {
                self.field(p, v, "distributions", Dists);
                self.optional(p, v, "aux_distributions", Dists);
                match v.get("data") {
                    Some(Value::Array(rows)) => {
                        if v["distributions"]
                            .as_array()
                            .is_some_and(|a| a.len() != rows.len())
                        {
                            self.error(
                                &format!("{p}/data"),
                                "one data entry is required for every distribution",
                            );
                        }
                        for (i, d) in rows.iter().enumerate() {
                            if !d.is_number() {
                                self.node(&format!("{p}/data/{i}"), d, Data);
                            }
                        }
                    }
                    Some(Value::Null) => {
                        if v["distributions"].as_array().is_some_and(Vec::is_empty) {
                            self.error(
                                &format!("{p}/distributions"),
                                "pure models need one or more distributions",
                            );
                        }
                    }
                    _ => self.error(
                        &format!("{p}/data"),
                        "expected an array of observations or null",
                    ),
                }
            }
            "data" => self.dataset(p, v),
            _ => unreachable!(),
        }
    }

    fn exclusive_distributions(&mut self) {
        let mut owners = BTreeMap::new();
        for (&n, &obj) in &self.models {
            if matches!(
                obj["type"].as_str(),
                Some("rate_extended_dist" | "bincounts_extended_dist")
            ) && let Some(shape) = obj["dist"].as_str()
            {
                owners.entry(shape).or_insert(n);
            }
        }
        for (&owner, edges) in &self.edges {
            for &(target, ref path) in edges {
                if let Some(first) = owners.get(target)
                    && *first != owner
                {
                    self.diagnostics.push(Diagnostic::error(path.clone(),format!("underlying distribution `{target}` is owned by `{first}` and cannot be referenced elsewhere")));
                }
            }
        }
    }

    fn cycles(&mut self) {
        // Keep arbitrarily long chains off the call stack.
        let mut finished = BTreeSet::new();
        let mut active = BTreeSet::new();
        for start in self.edges.keys().copied() {
            if finished.contains(start) {
                continue;
            }
            let mut stack = vec![(start, 0)];
            active.insert(start);
            while let Some((node, idx)) = stack.last_mut() {
                if let Some((next, path)) = self.edges.get(*node).and_then(|e| e.get(*idx)) {
                    *idx += 1;
                    if active.contains(next) {
                        self.diagnostics.push(Diagnostic::error(
                            path.clone(),
                            format!("cyclic reference to `{next}`"),
                        ));
                    } else if !finished.contains(next) {
                        active.insert(next);
                        stack.push((next, 0));
                    }
                } else {
                    finished.insert(*node);
                    active.remove(*node);
                    stack.pop();
                }
            }
        }
    }
}

pub(super) fn validate(v: &Value) -> (Vec<Diagnostic>, Channels<'_>) {
    let mut c = Check {
        channels: Channels::new(),
        names: BTreeMap::new(),
        categories: BTreeMap::new(),
        models: BTreeMap::new(),
        diagnostics: Vec::new(),
        edges: BTreeMap::new(),
        source: None,
    };
    if !v.is_object() {
        c.error("", "HS3 document must be an object");
        return (c.diagnostics, c.channels);
    }
    if v.pointer("/metadata/hs3_version").and_then(Value::as_str) != Some("0.3") {
        c.error("/metadata/hs3_version", "expected the string 0.3");
    }
    if v.get("misc").is_some_and(|m| !m.is_object()) {
        c.error("/misc", "expected an object");
    }
    for k in v.as_object().into_iter().flat_map(|o| o.keys()) {
        if !matches!(k.as_str(), "metadata" | "misc") && !GROUPS.contains(&k.as_str()) {
            let escaped = k.replace('~', "~0").replace('/', "~1");
            c.error(
                &format!("/{escaped}"),
                "unknown HS3 0.3 top-level component",
            );
        }
    }
    let metadata = &v["metadata"];
    c.keys(
        "/metadata",
        metadata,
        &[
            "hs3_version",
            "packages",
            "authors",
            "publications",
            "description",
        ],
    );
    c.optional("/metadata", metadata, "description", Slot::Str);
    for f in ["authors", "publications", "packages"] {
        if let Some(values) = metadata.get(f) {
            let path = format!("/metadata/{f}");
            if let Some(a) = values.as_array() {
                for (i, item) in a.iter().enumerate() {
                    let ip = format!("{path}/{i}");
                    if f == "packages" {
                        c.keys(&ip, item, &["name", "version"]);
                        c.fields(&ip, item, &[("name", Slot::Str), ("version", Slot::Str)]);
                    } else {
                        c.node(&ip, item, Slot::Str);
                    }
                }
            } else {
                c.error(&path, "expected an array");
            }
        }
    }
    let mut analyses = BTreeSet::new();
    for group in GROUPS {
        let Some(section) = v.get(group) else {
            continue;
        };
        let Some(list) = section.as_array() else {
            c.error(&format!("/{group}"), "expected an array");
            continue;
        };
        for (i, obj) in list.iter().enumerate() {
            let p = format!("/{group}/{i}");
            let Some(name) = obj["name"].as_str() else {
                c.error(&format!("{p}/name"), "expected an object name");
                continue;
            };
            let fresh = if group == "analyses" {
                analyses.insert(name)
            } else {
                c.names.insert(name, group).is_none()
            };
            if !fresh {
                c.error(&format!("{p}/name"), format!("duplicate name `{name}`"));
            }
            if matches!(group, "functions" | "distributions") && !identifier(name) {
                c.error(
                    &format!("{p}/name"),
                    format!("invalid or reserved HS3 identifier `{name}`"),
                );
            }
            if matches!(group, "distributions" | "functions") {
                c.models.insert(name, obj);
            }
            if group == "domains"
                && let Some(axes) = obj["axes"].as_array()
            {
                for axis in axes {
                    if let Some(name) = axis["name"].as_str() {
                        c.categories
                            .entry(name)
                            .or_default()
                            .push(&axis["categories"]);
                    }
                }
            }
        }
    }
    for group in GROUPS {
        if let Some(list) = v[group].as_array() {
            for (i, obj) in list.iter().enumerate() {
                c.source = if group == "analyses" {
                    None
                } else {
                    obj["name"].as_str()
                };
                c.object(group, &format!("/{group}/{i}"), obj);
            }
        }
    }
    c.exclusive_distributions();
    c.cycles();
    (c.diagnostics, c.channels)
}

#[cfg(test)]
mod tests;
