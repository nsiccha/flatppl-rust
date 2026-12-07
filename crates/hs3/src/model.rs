//! Serde structs mirroring HS3 v0.2.9 JSON. Fields are a superset-tolerant subset:
//! unknown keys are ignored; `parameter`/`name` and `entries`/`parameters` aliases
//! cover the spec-vs-paper-vs-ROOT naming differences.
use serde::Deserialize;
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// HS3 `functions` block
// ---------------------------------------------------------------------------

/// A single HS3 `functions` entry (product, sum, or generic_function).
#[derive(Debug, Deserialize)]
pub struct Function {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    /// All remaining fields (type-specific); e.g. `factors`, `summands`, `expression`.
    #[serde(flatten)]
    pub extra: std::collections::BTreeMap<String, serde_json::Value>,
}

/// A native HS3 document.
///
/// `deny_unknown_fields` is deliberate: the HS3 spec §"Top-level components"
/// lists a CLOSED set of nine components, so any other top-level key is not HS3.
/// Ignoring one turns a typo into structure deletion — `{"distrubutions": […]}`
/// used to convert to exit 0 and emit a model with no distribution at all.
/// Every field below is one of those nine.
#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Document {
    #[serde(default)]
    pub distributions: Vec<Distribution>,
    #[serde(default)]
    pub likelihoods: Vec<Likelihood>,
    #[serde(default)]
    pub domains: Vec<Domain>,
    #[serde(default)]
    pub parameter_points: Vec<ParameterPoint>,
    /// HS3 unbinned/binned data sets (paper § A.1/A.2).
    #[serde(default)]
    pub data: Vec<Datum>,
    /// HS3 `functions` block: deterministic derived quantities.
    #[serde(default)]
    pub functions: Vec<Function>,
    /// HS3 `analyses` block (paper § A.5): named analysis configurations binding
    /// a likelihood to a POI / domain. This is inference configuration, out of
    /// scope for a model-only importer — it is intentionally not lowered. Parsed
    /// for schema fidelity (and so its presence is not mistaken for an unknown key).
    #[allow(dead_code)]
    #[serde(default)]
    pub analyses: Vec<serde_json::Value>,
    /// HS3 `metadata` block (HS3 version, authors, references). Provenance, not
    /// model content — parsed so `deny_unknown_fields` accepts a conforming file.
    #[allow(dead_code)]
    #[serde(default)]
    pub metadata: Option<serde_json::Value>,
    /// HS3 `misc` block (optimizer settings, plotting colours). Tool state, not
    /// model content — parsed for the same reason as `metadata`.
    #[allow(dead_code)]
    #[serde(default)]
    pub misc: Option<serde_json::Value>,
}

/// An HS3 data set (unbinned or binned). `unbinned` data uses `entries`; the
/// `binned` histfactory observation uses `contents`. Other types are accepted
/// without error.
#[derive(Debug, Deserialize)]
pub struct Datum {
    pub name: String,
    #[serde(rename = "type", default)]
    pub kind: String,
    /// Unbinned entries: each inner vec is one event's coordinates.
    // NOTE: deserialized in full, allocating proportional to the input document
    // size with no entry-count cap. Fine for the current CLI-on-local-file threat
    // model; if untrusted HS3 documents are ever ingested non-interactively, add a
    // bound on the number of entries (e.g. a custom deserializer with a limit).
    #[serde(default)]
    pub entries: Vec<Vec<f64>>,
    /// Binned observation bin contents (histfactory channel observed counts).
    #[serde(default)]
    pub contents: Option<Vec<f64>>,
    /// Observable axes. Only each axis's `name` is read — it identifies an
    /// observable variable (used to infer the observable of a generic_dist /
    /// generic_function expression). `DomainAxis` parses `{name, min?, max?}`
    /// and ignores any extra keys (e.g. `nbins`).
    #[serde(default)]
    pub axes: Vec<DomainAxis>,
    /// Per-event weights (unbinned data). Parsed so presence fails loud — a
    /// weighted sample lowered without its weights is a silently wrong model.
    #[serde(default)]
    pub weights: Option<serde_json::Value>,
    /// Per-event coordinate uncertainties (unbinned data). Parsed to fail loud.
    #[serde(default)]
    pub entries_uncertainties: Option<serde_json::Value>,
    /// Uncertainty block (binned data / point data). Parsed to fail loud.
    #[serde(default)]
    pub uncertainty: Option<serde_json::Value>,
    /// A `point` datum's scalar observation value (HS3 §2.3): a bare scalar
    /// observation, bound as a literal and observed without an `iid` plate.
    #[serde(default)]
    pub value: Option<f64>,
}

#[derive(Debug, Deserialize)]
pub struct Distribution {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub struct ParameterPoint {
    pub name: String,
    #[serde(default, alias = "parameters")]
    pub entries: Vec<ParamValue>,
}

#[derive(Debug, Deserialize)]
pub struct ParamValue {
    pub name: String,
    pub value: f64,
    #[serde(default)]
    pub r#const: bool,
}

#[derive(Debug, Deserialize)]
pub struct Domain {
    pub name: String,
    #[serde(default)]
    pub axes: Vec<DomainAxis>,
}

#[derive(Debug, Deserialize)]
pub struct DomainAxis {
    pub name: String,
    /// Optional. The HS3 spec text lists `min`/`max` as required, but RooFit's
    /// HS3 export omits a bound for an unbounded parameter range (e.g. a global
    /// observable on `[0, ∞)`). We tolerate the omission (treated as ±∞).
    pub min: Option<f64>,
    pub max: Option<f64>,
}

#[derive(Debug, Deserialize)]
pub struct Likelihood {
    pub name: String,
    #[serde(default)]
    pub distributions: Vec<String>,
    #[serde(default)]
    pub data: Vec<serde_json::Value>,
    /// Auxiliary distributions (regularizer/penalty likelihood terms with
    /// implicit observations). Parsed so presence fails loud instead of
    /// silently dropping likelihood terms.
    #[serde(default)]
    pub aux_distributions: Vec<serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;
    const MINIMAL: &str = r#"{
      "distributions": [
        {"name": "mass", "type": "gaussian_dist",
         "mean": "mu_param", "sigma": "sigma_param", "x": "mass_obs"}
      ],
      "parameter_points": [
        {"name": "default", "entries": [
          {"name": "mu_param", "value": 5.28},
          {"name": "sigma_param", "value": 0.003}
        ]}
      ]
    }"#;
    #[test]
    fn parse_minimal_gaussian() {
        let doc: Document = serde_json::from_str(MINIMAL).unwrap();
        assert_eq!(doc.distributions.len(), 1);
        assert_eq!(doc.distributions[0].name, "mass");
        assert_eq!(doc.distributions[0].kind, "gaussian_dist");
        let pp = &doc.parameter_points[0];
        assert_eq!(pp.entries.len(), 2);
        assert_eq!(pp.entries[0].name, "mu_param");
        assert_eq!(pp.entries[0].value, 5.28);
    }
}
