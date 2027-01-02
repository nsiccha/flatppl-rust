//! HS3 (HEP Statistics Serialization Standard) → FlatPPL importer.
//!
//! Parses an HS3 JSON document and builds a `flatppl_core::Module`, following the
//! HS³/RooFit profile in `flatppl-design/docs/12-profiles.md`. Import only.
//!
//! Accepts two JSON formats:
//! - Native HS3: top-level `distributions`, `likelihoods`, etc.
//! - pyhf model or workspace: top-level `channels` triggers the pyhf lift path,
//!   which `flatppl-pyhf` owns.
mod error;
pub use error::{Error, Result};
mod convert;
pub(crate) mod data;
pub(crate) mod dist_spec;
pub(crate) mod distribution;
pub(crate) mod expr;
pub(crate) mod likelihood;
pub(crate) mod model;
pub(crate) mod presets;
mod reader;
mod v03;

use flatppl_core::Module;
use flatppl_syntax::{Syntax, parse, print_with};

/// Strict HS3 validation or the documented, reported ROOT compatibility rules.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum Hs3Mode {
    #[default]
    RootCompatible,
    Strict,
}

/// One HS3 specification violation with its JSON Pointer location.
#[derive(Clone, Debug)]
pub struct Diagnostic {
    pub path: String,
    pub message: String,
    root_compatible: bool,
}
impl Diagnostic {
    fn error(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            message: message.into(),
            root_compatible: false,
        }
    }
    fn fallback(path: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            root_compatible: true,
            ..Self::error(path, message)
        }
    }
}
impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path, self.message)
    }
}

/// Converted model and the ROOT compatibility warnings from conversion.
pub struct Hs3Conversion {
    pub module: Module,
    pub warnings: Vec<Diagnostic>,
    pub legacy_analyses: bool,
}

/// Check a native HS3 0.3 document without lowering it to FlatPPL.
pub fn check_hs3(source: &str) -> Result<()> {
    let value = reader::parse(source)?;
    match reader::version(&value)?{
        reader::Version::V03=>v03::check_document(&value),
        reader::Version::Legacy=>Err(Error::Unsupported("the HS3 specification check covers version 0.3; legacy documents can be converted without --check".into())),
    }
}

/// Convert native HS3 and surface any compatibility warnings to the caller.
pub fn read_hs3_with(source: &str, mode: Hs3Mode) -> Result<Hs3Conversion> {
    let mut result = native(reader::parse(source)?, mode)?;
    result.module = validate_round_trip(result.module)?;
    Ok(result)
}

/// Convert an HS3 0.3 workspace into a main module and its relative data files.
/// The caller can write these members to a directory or a FlatPPL ZIP.
pub fn read_hs3_workspace(
    source: &str,
    mode: Hs3Mode,
) -> Result<(Hs3Conversion, std::collections::BTreeMap<String, Vec<u8>>)> {
    let value = reader::parse(source)?;
    if matches!(reader::version(&value)?, reader::Version::Legacy) {
        return Err(Error::Unsupported(
            "workspace export requires HS3 0.3".into(),
        ));
    }
    let mut files = std::collections::BTreeMap::new();
    let mut result = v03::convert(&value, mode, Some(&mut files))?;
    result.module = validate_round_trip(result.module)?;
    Ok((result, files))
}

/// Validate that a freshly built module survives a print-then-reparse round
/// trip: the importer's output is printed in canonical (`Minimal`) surface text
/// and parsed back by `flatppl_syntax`. A parse failure means the importer
/// emitted syntactically-corrupt text, so the module is rejected with
/// [`Error::RoundTrip`] rather than returned silently. On success the original
/// module is returned unchanged (the reparse result is discarded — it only
/// serves as the validity check).
///
/// This runs in EVERY build profile. It used to be `#[cfg(debug_assertions)]`,
/// which made the shipped release binary skip it: a distribution named
/// `bad name` failed in debug and wrote `bad name = Normal(mu = mu, sigma = s)`
/// at exit 0 in release. Whether the importer's output is valid FlatPPL cannot
/// depend on how the importer was compiled. [`read_unchecked`] and its siblings
/// remain the documented opt-out for a caller that has its own gate.
///
/// The check is necessary, not sufficient: it proves the text parses, not that
/// it means what the document said. A construct that reparses as something else
/// (a bare `NaN` reads back as a name) has to be refused where it is read.
fn validate_round_trip(module: Module) -> Result<Module> {
    let text = print_with(&module, Syntax::Minimal);
    match parse(&text) {
        Ok(_) => Ok(module),
        Err(e) => Err(Error::RoundTrip(e.to_string())),
    }
}

/// Parse an HS3 or pyhf JSON document into a FlatPPL module.
///
/// Dispatch: if the top-level JSON object has a `"channels"` key, the pyhf
/// workspace lift path is taken; otherwise, the native HS3 path is used.
///
/// The output is print→reparse checked in every build profile. Use
/// [`read_unchecked`] to skip that check.
pub fn read(json: &str) -> Result<Module> {
    validate_round_trip(read_unchecked(json)?)
}

/// Like [`read`] but without the print→reparse self-check.
///
/// Caveat: output may be syntactically invalid FlatPPL for malformed or
/// adversarial input, because the well-formedness round-trip is skipped.
/// Callers must trust or separately validate the source before exposing the
/// result to untrusted JSON.
pub fn read_unchecked(json: &str) -> Result<Module> {
    let value = reader::parse(json)?;
    if value.get("channels").is_some() {
        Ok(flatppl_pyhf::read_pyhf_unchecked(json)?)
    } else {
        Ok(native(value, Hs3Mode::default())?.module)
    }
}

/// Whether the document contains a nonempty `analyses` block.
/// The legacy HS3 and pyhf importers use this to report skipped analyses.
pub fn document_has_analyses(json: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(json)
        .ok()
        .as_ref()
        .is_some_and(value_has_analyses)
}

pub(crate) fn value_has_analyses(value: &serde_json::Value) -> bool {
    value.get("analyses").is_some_and(|a| match a {
        serde_json::Value::Null => false,
        serde_json::Value::Array(items) => !items.is_empty(),
        other => !other.is_null(),
    })
}

/// Parse a native HS3 JSON document into a FlatPPL module.
///
/// If the document has a top-level `"channels"` key (which identifies a pyhf
/// workspace, not native HS3), returns [`Error::Unsupported`] with a hint to
/// use `--from pyhf`.
///
/// The output is print→reparse checked in every build profile. Use
/// [`read_hs3_unchecked`] to skip that check.
pub fn read_hs3(json: &str) -> Result<Module> {
    Ok(read_hs3_with(json, Hs3Mode::default())?.module)
}

/// Like [`read_hs3`] but without the print→reparse self-check. Lower latency
/// for callers (e.g. language bindings) that gate the output themselves.
///
/// Caveat: output may be syntactically invalid FlatPPL for malformed or
/// adversarial input, because the well-formedness round-trip is skipped.
/// Callers must trust or separately validate the source before exposing the
/// result to untrusted JSON.
pub fn read_hs3_unchecked(json: &str) -> Result<Module> {
    Ok(native(reader::parse(json)?, Hs3Mode::default())?.module)
}

fn native(mut value: serde_json::Value, mode: Hs3Mode) -> Result<Hs3Conversion> {
    if value.get("channels").is_some() {
        return Err(Error::Unsupported(
            "this looks like a pyhf workspace (top-level `channels` present); \
             use --from pyhf instead"
                .to_owned(),
        ));
    }
    match reader::version(&value)? {
        reader::Version::Legacy if reader::upgrade_root_response(&mut value) => {
            v03::convert(&value, mode, None)
        }
        reader::Version::Legacy => {
            let legacy_analyses = value_has_analyses(&value);
            let clip_shapes = mode == Hs3Mode::RootCompatible && reader::is_root(&value);
            let module = convert::document_to_module(&serde_json::from_value(value)?, clip_shapes)?;
            Ok(Hs3Conversion {
                module,
                warnings: vec![],
                legacy_analyses,
            })
        }
        reader::Version::V03 => v03::convert(&value, mode, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal pyhf workspace fixture (single channel, two bins, one sample).
    const PYHF_JSON: &str = r#"{
        "channels": [{"name": "ch", "samples": [{"name": "sig",
            "data": [10.0, 20.0],
            "modifiers": [{"name": "mu", "type": "normfactor", "data": null}]}]}],
        "measurements": [{"name": "meas", "config": {"poi": "mu", "parameters": []}}],
        "observations": [{"name": "ch", "data": [12.0, 18.0]}],
        "version": "1.0.0"
    }"#;

    // Minimal native HS3 fixture (single Gaussian distribution).
    const HS3_JSON: &str = r#"{
        "metadata":{"hs3_version":"0.2"},
        "distributions": [{"name": "obs", "type": "gaussian_dist",
            "mean": "mu", "sigma": "s", "x": "x_obs"}],
        "parameter_points": [{"name": "nom",
            "entries": [{"name": "mu", "value": 0.0}, {"name": "s", "value": 1.0}]}]
    }"#;

    #[test]
    fn read_hs3_on_native_doc_succeeds() {
        read_hs3(HS3_JSON).expect("read_hs3 should parse a native HS3 document");
    }

    #[test]
    fn read_hs3_on_pyhf_workspace_errors_with_hint() {
        let err = read_hs3(PYHF_JSON).expect_err("read_hs3 should reject pyhf workspace");
        assert!(
            matches!(err, Error::Unsupported(_)),
            "expected Unsupported, got: {err}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("pyhf") && msg.contains("channels"),
            "error should hint pyhf/channels: {msg}"
        );
    }
}
