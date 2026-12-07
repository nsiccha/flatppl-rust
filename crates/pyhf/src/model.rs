//! Serde structs mirroring the pyhf JSON schema and the HistFactory channel
//! body that HS3's native `histfactory_dist` shares with it. Unknown keys are
//! ignored except where a schema is closed (`deny_unknown_fields`).
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum SampleData {
    Struct {
        contents: Vec<f64>,
        #[serde(default)]
        errors: Vec<f64>,
    },
    Flat(Vec<f64>),
}

impl SampleData {
    /// Bin contents (nominal yields), regardless of variant.
    pub fn contents(&self) -> &[f64] {
        match self {
            SampleData::Struct { contents, .. } => contents,
            SampleData::Flat(v) => v,
        }
    }

    /// Per-bin errors (empty for the flat variant or when omitted).
    pub fn errors(&self) -> &[f64] {
        match self {
            SampleData::Struct { errors, .. } => errors,
            SampleData::Flat(_) => &[],
        }
    }
}

// ---- Native HS3 histfactory_dist ----

/// A native HS3 `histfactory_dist` distribution body (paper § A.3), deserialized
/// from the `Distribution.extra` map.
#[derive(Debug, Deserialize)]
pub struct HistFactory {
    // Parsed for schema fidelity only — the bin count is taken from sample
    // contents, never from the axes. `#[serde(default)]` because we never read it:
    // requiring a field we don't use would hard-fail a document for no reason if a
    // producer omits it. (ROOT writes `axes` unconditionally, so this is defensive
    // robustness against other HS3 producers, not a ROOT-omission workaround.)
    #[allow(dead_code)]
    #[serde(default)]
    pub axes: Vec<HfAxis>,
    pub samples: Vec<Sample>,
    /// The channel-level staterror block. ROOT reads the staterror constraint
    /// type and threshold here, never from a sample's modifier.
    #[serde(default)]
    pub staterror: Option<ChannelStaterror>,
}

/// ROOT's channel-level `staterror` settings (`distributions[].staterror`), a
/// RooFit extension. The set of keys is closed: a key this importer does not
/// read would otherwise change the model silently.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChannelStaterror {
    /// The constraint type, `constraint` in HS3 0.3 and `constraint_type` before.
    #[serde(default, alias = "constraint_type")]
    pub constraint: Option<String>,
    /// Bins whose relative staterror is below this hold their gamma at 1.
    #[serde(default, rename = "relThreshold")]
    pub rel_threshold: Option<f64>,
    /// Named constraint distributions, one per gamma.
    #[serde(default)]
    pub constraints: Option<serde_json::Value>,
    /// Samples without `errors` take Poisson errors.
    #[serde(default)]
    pub implied_poisson_errors: Option<bool>,
}

/// A binning axis. Parsed for schema fidelity; the converter derives bin count
/// from sample contents rather than the axis metadata.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct HfAxis {
    pub name: String,
    pub nbins: Option<usize>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub edges: Option<Vec<f64>>,
}

#[derive(Debug, Deserialize)]
pub struct Sample {
    pub name: String,
    pub data: SampleData,
    #[serde(default)]
    pub modifiers: Vec<Modifier>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct Modifier {
    #[serde(rename = "type")]
    pub kind: String,
    /// The controlling parameter (modern HS3 single-parameter modifiers:
    /// normfactor/normsys/histosys). Kept SEPARATE from `name` — modern HS3
    /// carries BOTH (`name` = modifier instance, `parameter` = nuisance), and
    /// aliasing them would reject such documents as a duplicate field.
    #[serde(default)]
    pub parameter: Option<String>,
    /// Modifier instance name. The pyhf / paper-appendix form names the
    /// controlling parameter HERE (no separate `parameter`); see
    /// [`Modifier::effective_param`].
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub data: Option<serde_json::Value>,
    /// Per-bin parameter names of a multi-bin modifier (modern HS3
    /// staterror/shapefactor). Collapsed to a single vector-binding name by
    /// [`Modifier::effective_param`].
    #[serde(default)]
    pub parameters: Vec<String>,
    /// Constraint *type* string (`Gauss`/`Gaussian`/`Poisson`/…). Consulted for
    /// staterror (ROOT default Poisson; `Gauss`/`Gaussian` ⇒ Normal);
    /// normsys/histosys constraints are fixed by their interpolation.
    ///
    /// `constraint_type` is the modern-HS3 / ROOT spelling of this same type
    /// string — ROOT's HS3 writer emits `constraint_type`, while the pyhf / paper
    /// dialect emits `constraint` — so we accept both via the alias. (Without this
    /// a ROOT-exported Gaussian-constrained staterror was silently mislowered to
    /// the Poisson default.) ROOT's *other* form, `constraint_name` — a reference
    /// to a named constraint pdf, used for custom constraints — is NOT resolved
    /// here: such a modifier falls back to the default (Poisson). Resolving named
    /// constraints needs a distributions-block lookup; deferred until a real file
    /// needs it.
    #[serde(default, alias = "constraint_type")]
    pub constraint: Option<String>,
    #[serde(default)]
    pub interpolation: Option<String>,
}

impl Modifier {
    /// The single FlatPPL binding name this modifier's free parameter(s) map
    /// to, resolved across the HS3 dialects: an explicit `parameter` (modern),
    /// else `name` (pyhf / paper appendix), else the collapsed `parameters`
    /// array (modern multi-bin staterror/shapefactor). `None` only when a
    /// modifier carries no parameter identity at all.
    pub fn effective_param(&self) -> Option<String> {
        if let Some(p) = &self.parameter {
            return Some(p.clone());
        }
        if let Some(n) = &self.name {
            return Some(n.clone());
        }
        if !self.parameters.is_empty() {
            return Some(derive_vector_param_name(&self.parameters));
        }
        None
    }
}

/// Collapse a modern-HS3 per-bin `parameters` array (e.g.
/// `["gamma_stat_0", "gamma_stat_1"]`) to a single FlatPPL vector-binding
/// name: the longest common prefix with trailing separators/digits trimmed
/// (`gamma_stat_0`/`gamma_stat_1` → `gamma_stat`), falling back to the first
/// entry. Identical arrays yield the same name, preserving correlation.
pub fn derive_vector_param_name(parameters: &[String]) -> String {
    let first = &parameters[0];
    let mut prefix_len = first.len();
    for p in &parameters[1..] {
        // On characters, not bytes: a byte count that lands inside a character
        // is not a valid `str` index, and slicing with it panicked on a
        // non-ASCII parameter name.
        prefix_len = prefix_len.min(flatppl_core::text::common_prefix_len(first, p));
    }
    let trimmed = first[..prefix_len].trim_end_matches(|c: char| c == '_' || c.is_ascii_digit());
    if trimmed.is_empty() {
        first.clone()
    } else {
        trimmed.to_string()
    }
}

// ---- pyhf top-level document ----

/// The pyhf model schema has no observations or measurement metadata. Keep it
/// distinct from a workspace so missing workspace data remains an error.
#[derive(Debug)]
pub enum PyhfDocument {
    Model(PyhfModel),
    Workspace(PyhfWorkspace),
}

impl PyhfDocument {
    pub fn from_value(value: serde_json::Value) -> serde_json::Result<Self> {
        // model.json permits only these two keys. Dispatch before deserializing
        // to retain serde's field-specific errors for malformed workspaces.
        let model_only = value.as_object().is_some_and(|obj| {
            obj.keys()
                .all(|key| matches!(key.as_str(), "channels" | "parameters"))
        });
        if model_only {
            serde_json::from_value(value).map(Self::Model)
        } else {
            serde_json::from_value(value).map(Self::Workspace)
        }
    }

    pub fn channels(&self) -> &[PyhfChannel] {
        match self {
            Self::Model(model) => &model.channels,
            Self::Workspace(workspace) => &workspace.channels,
        }
    }

    pub fn measurements(&self) -> impl Iterator<Item = &PyhfMeasurement> {
        let (measurements, toplvl) = match self {
            Self::Model(_) => (&[][..], None),
            Self::Workspace(workspace) => {
                (workspace.measurements.as_slice(), workspace.toplvl.as_ref())
            }
        };
        measurements
            .iter()
            .chain(toplvl.into_iter().flat_map(|t| &t.measurements))
    }

    /// The selected measurement's parameter configuration, or the model's own.
    pub fn parameters(&self) -> &[PyhfParam] {
        match self {
            Self::Model(model) => &model.parameters,
            Self::Workspace(workspace) => self
                .measurements()
                .nth(workspace.selected)
                .map_or(&[], |m| m.config.parameters.as_slice()),
        }
    }

    /// Select the measurement whose configuration the model uses. pyhf takes
    /// the first unless the caller names one.
    pub fn select_measurement(&mut self, name: &str) -> Result<(), String> {
        if matches!(self, Self::Model(_)) {
            return Err("a pyhf model has no measurements to select".into());
        }
        let index = self
            .measurements()
            .position(|m| m.name == name)
            .ok_or_else(|| format!("the workspace has no measurement named `{name}`"))?;
        if let Self::Workspace(workspace) = self {
            workspace.selected = index;
        }
        Ok(())
    }

    /// The index of the selected measurement within [`Self::measurements`].
    pub fn selected_measurement(&self) -> usize {
        match self {
            Self::Model(_) => 0,
            Self::Workspace(workspace) => workspace.selected,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PyhfModel {
    pub channels: Vec<PyhfChannel>,
    #[serde(default)]
    pub parameters: Vec<PyhfParam>,
}

/// Top-level pyhf workspace JSON document.
///
/// Supports two schemas:
/// - **New (workspace):** `observations: [{name, data:[...]}]` and top-level `measurements`.
/// - **Old (HistFactory dump):** `data: {"<channel>": [...]}` map and `toplvl.measurements`.
///
/// `deny_unknown_fields` mirrors pyhf's own `workspace.json` schema, which sets
/// `additionalProperties: false` and rejects a stray or misspelled top-level key
/// with `pyhf.exceptions.InvalidSpecification`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PyhfWorkspace {
    pub channels: Vec<PyhfChannel>,
    /// pyhf workspace schema version. Not lowered; parsed so
    /// `deny_unknown_fields` accepts a conforming workspace.
    #[allow(dead_code)]
    #[serde(default)]
    pub version: Option<String>,
    /// New-format per-channel observations (list of `{name, data}`).
    #[serde(default)]
    pub observations: Vec<PyhfObservation>,
    /// New-format top-level measurements.
    #[serde(default)]
    pub measurements: Vec<PyhfMeasurement>,
    /// Old-format observations: a map from channel name → data vector.
    #[serde(default)]
    pub data: Option<BTreeMap<String, Vec<f64>>>,
    /// Old-format measurements nested under `toplvl`.
    #[serde(default)]
    pub toplvl: Option<PyhfToplvl>,
    /// The measurement the model uses, an index into
    /// [`PyhfDocument::measurements`]. Not part of the JSON.
    #[serde(skip)]
    pub selected: usize,
}

/// Old-format `toplvl` wrapper holding measurements.
#[derive(Debug, Deserialize, Default)]
pub struct PyhfToplvl {
    #[serde(default)]
    pub measurements: Vec<PyhfMeasurement>,
}

#[derive(Debug, Deserialize)]
pub struct PyhfChannel {
    pub name: String,
    #[serde(default)]
    pub samples: Vec<PyhfSample>,
}

#[derive(Debug, Deserialize)]
pub struct PyhfSample {
    // used in iteration 2 (diagnostic/logging per sample)
    #[allow(dead_code)]
    pub name: String,
    pub data: Vec<f64>,
    #[serde(default)]
    pub modifiers: Vec<Modifier>,
}

#[derive(Debug, Deserialize)]
pub struct PyhfObservation {
    pub name: String,
    pub data: Vec<f64>,
}

/// A parameter entry in a measurement config (for lumi and other constrained params).
#[derive(Debug, Default, Deserialize)]
pub struct PyhfParam {
    pub name: String,
    // Lumi observed nominal: `auxdata.first()` is used (default 1.0 when absent).
    #[serde(default)]
    pub auxdata: Vec<f64>,
    #[serde(default)]
    pub sigmas: Vec<f64>,
    /// Poisson rate factors, for a `constrained_by_poisson` parameter (shapesys).
    #[serde(default)]
    pub factors: Vec<f64>,
    /// Suggested initial values, one per component.
    #[serde(default)]
    pub inits: Vec<f64>,
    /// Suggested bounds `[lo, hi]`, one pair per component.
    #[serde(default)]
    pub bounds: Vec<[f64; 2]>,
    /// Whether a fit holds every component of the parameter fixed.
    #[serde(default)]
    pub fixed: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct PyhfMeasurement {
    #[allow(dead_code)]
    pub name: String,
    #[serde(default)]
    pub config: PyhfMeasurementConfig,
}

#[derive(Debug, Deserialize, Default)]
pub struct PyhfMeasurementConfig {
    #[allow(dead_code)]
    #[serde(default)]
    pub poi: Option<String>,
    #[serde(default)]
    pub parameters: Vec<PyhfParam>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifier_accepts_root_constraint_type_alias() {
        // ROOT's native-HS3 writer emits the constraint *type* string under
        // `constraint_type`; the pyhf / paper dialect uses `constraint`. Both must
        // land in the same field, else a Gaussian-constrained staterror is
        // silently mislowered to the Poisson default.
        let root: Modifier = serde_json::from_str(
            r#"{"type":"staterror","parameter":"gamma","constraint_type":"Gaussian"}"#,
        )
        .unwrap();
        assert_eq!(root.constraint.as_deref(), Some("Gaussian"));

        let pyhf: Modifier = serde_json::from_str(
            r#"{"type":"staterror","parameter":"gamma","constraint":"Poisson"}"#,
        )
        .unwrap();
        assert_eq!(pyhf.constraint.as_deref(), Some("Poisson"));
    }

    #[test]
    fn sample_data_struct_variant() {
        let json = r#"{"contents":[1.0,2.0],"errors":[]}"#;
        let sd: SampleData = serde_json::from_str(json).unwrap();
        match sd {
            SampleData::Struct { contents, errors } => {
                assert_eq!(contents, vec![1.0, 2.0]);
                assert_eq!(errors, vec![] as Vec<f64>);
            }
            SampleData::Flat(_) => panic!("expected Struct variant"),
        }
    }

    #[test]
    fn sample_data_flat_variant() {
        let json = r#"[1.0,2.0]"#;
        let sd: SampleData = serde_json::from_str(json).unwrap();
        match sd {
            SampleData::Flat(v) => assert_eq!(v, vec![1.0, 2.0]),
            SampleData::Struct { .. } => panic!("expected Flat variant"),
        }
    }

    /// A per-bin `parameters` array may hold non-ASCII names. The common
    /// prefix is counted on characters, so the slice index is always valid;
    /// counted on bytes it landed inside a character and panicked with
    /// `end byte index 1 is not a char boundary`.
    #[test]
    fn a_non_ascii_common_prefix_is_a_valid_index() {
        // `é` is C3 A9 and `ê` is C3 AA: one shared byte, no shared character.
        assert_eq!(
            derive_vector_param_name(&["é0".to_string(), "ê1".to_string()]),
            "é0"
        );
        // A shared multi-byte prefix, trimmed of the separator and bin index.
        assert_eq!(
            derive_vector_param_name(&["γ_stat_0".to_string(), "γ_stat_1".to_string()]),
            "γ_stat"
        );
        // Trimming the whole prefix away falls back to the first entry.
        assert_eq!(
            derive_vector_param_name(&["μ_0".to_string(), "μ_1".to_string()]),
            "μ"
        );
        assert_eq!(derive_vector_param_name(&["μ".to_string()]), "μ");
    }

    /// The ASCII behaviour the correlation-preserving naming relies on.
    #[test]
    fn an_ascii_common_prefix_is_unchanged() {
        assert_eq!(
            derive_vector_param_name(&["gamma_stat_0".to_string(), "gamma_stat_1".to_string()]),
            "gamma_stat"
        );
        assert_eq!(
            derive_vector_param_name(&["alpha".to_string(), "beta".to_string()]),
            "alpha"
        );
    }
}
