//! pyhf / HistFactory → FlatPPL importer.
//!
//! Parses a pyhf model or workspace JSON document and builds a
//! `flatppl_core::Module`. Import only. The HistFactory channel lowering here is
//! shared with `flatppl-hs3`, whose native `histfactory_dist` uses it.
mod error;
pub use error::{Error, Result};
mod alphas;
mod auxiliary;
pub(crate) mod histfactory;
mod histosys;
pub(crate) mod model;
mod normsys;
pub(crate) mod pyhf;
mod pyhf_measurement;
mod pyhf_names;

pub use model::{ChannelStaterror, HfAxis, HistFactory, Modifier, Sample, SampleData};
pub use pyhf::{
    Auxiliary, LumiConfig, Observations, Observed, PyhfOptions, Terms, assemble_channel,
    bind_likelihood, bind_standard_module, emit_standard_module, register_staterror_layout,
    validate_observed_counts,
};

use flatppl_core::Module;
use flatppl_syntax::{Syntax, parse, print_with};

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
/// depend on how the importer was compiled. [`read_pyhf_unchecked`] and its siblings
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

/// Parse a pyhf model or workspace JSON document into a FlatPPL module.
///
/// Model-only documents expose each channel's observations as an external input.
/// Parameter names outside FlatPPL's binding grammar receive unique identifiers.
/// When names change, a `pyhf_parameter_names` record maps the emitted bindings
/// to their original strings. Its own name gains a suffix if already in use.
/// Requires the top-level `"channels"` key that identifies a pyhf document.
/// Returns [`Error::Unsupported`] if the document lacks `"channels"`, with a
/// hint to use the native HS3 path instead.
///
/// The output is print→reparse checked in every build profile. Use
/// [`read_pyhf_unchecked`] to skip that check.
pub fn read_pyhf(json: &str) -> Result<Module> {
    read_pyhf_with(json, &PyhfOptions::default())
}

/// Like [`read_pyhf`], with a chosen measurement and observation form.
pub fn read_pyhf_with(json: &str, options: &PyhfOptions) -> Result<Module> {
    validate_round_trip(read_pyhf_unchecked_with(json, options)?)
}

/// Like [`read_pyhf`] but without the print→reparse self-check.
///
/// Caveat: output may be syntactically invalid FlatPPL for malformed or
/// adversarial input, because the well-formedness round-trip is skipped.
/// Callers must trust or separately validate the source before exposing the
/// result to untrusted JSON.
pub fn read_pyhf_unchecked(json: &str) -> Result<Module> {
    read_pyhf_unchecked_with(json, &PyhfOptions::default())
}

/// Like [`read_pyhf_with`] but without the print→reparse self-check.
pub fn read_pyhf_unchecked_with(json: &str, options: &PyhfOptions) -> Result<Module> {
    let value: serde_json::Value = serde_json::from_str(json)?;
    if value.get("channels").is_none() {
        return Err(Error::Unsupported(
            "expected a pyhf model or workspace with top-level `channels`; \
             this looks like a native HS3 document — use --from hs3 instead"
                .to_owned(),
        ));
    }
    let doc = model::PyhfDocument::from_value(value)?;
    pyhf::pyhf_to_module_with(doc, options)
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
        "distributions": [{"name": "obs", "type": "gaussian_dist",
            "mean": "mu", "sigma": "s", "x": "x_obs"}],
        "parameter_points": [{"name": "nom",
            "entries": [{"name": "mu", "value": 0.0}, {"name": "s", "value": 1.0}]}]
    }"#;

    #[test]
    fn read_pyhf_on_pyhf_workspace_succeeds() {
        read_pyhf(PYHF_JSON).expect("read_pyhf should parse a pyhf workspace");
    }

    #[test]
    fn read_pyhf_on_native_hs3_errors() {
        let err = read_pyhf(HS3_JSON).expect_err("read_pyhf should reject native HS3");
        assert!(
            matches!(err, Error::Unsupported(_)),
            "expected Unsupported, got: {err}"
        );
        assert!(
            err.to_string().contains("channels"),
            "error should mention `channels`: {err}"
        );
    }
}
