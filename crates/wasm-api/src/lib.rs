//! `flatppl-wasm-api` — the WebAssembly / JavaScript binding surface for
//! FlatPPL.
//!
//! A thin `wasm-bindgen` wrapper over the pure library crates (the
//! `flatppl-hs3` and `flatppl-formula` importers + the `flatppl-syntax` printer, and the
//! `flatppl-mathdoc` math renderer), built to wasm and consumed in-browser by
//! the web gallery's "Convert to FlatPPL" command and by the viewer's Math
//! pane. The libraries handle conversion. This crate passes source text,
//! JSON and ZIP bytes across the JS boundary.
//!
//! It is the **browser member of the host-binding family** — the same
//! library crates also link into PyO3 / jlrs / cxx hosts (see the workspace
//! ARCHITECTURE). It is NOT part of the wasm32-linkable *library* set: it is
//! the crate that *produces* the wasm artifact, linking those libraries in.
//!
//! The `#[wasm_bindgen]` entry point compiles only for `wasm32`; on the host
//! just [`convert_str`] (and its tests) build, so `wasm-bindgen` never enters
//! a host build.

pub mod bundle;
mod identity;
pub use bundle::{ZipBundle, pack_bundle};
pub use identity::graph_hash_str;
mod derivatives;
pub use derivatives::expand_derivatives_str;
mod inference;
pub use inference::prepare_inference_target_str;
mod optimise;
pub use optimise::optimise_source_str;

/// Convert a model document to FlatPPL source text.
///
/// `from` selects the importer (`"pyhf"`, `"hs3"` or `"formula"`); `to` must be
/// `"flatppl"` (the only target for now). Returns the rendered FlatPPL text,
/// or an error message (the importer/printer diagnostic). This is the
/// plain-Rust core — host-testable, no wasm — that the wasm entry point wraps.
/// Formula source retains external data bindings. Use [`import_formula_str`]
/// to obtain the prepared data and reusable recipe alongside the source.
pub fn convert_str(input: &str, from: &str, to: &str) -> Result<String, String> {
    if to != "flatppl" {
        return Err(format!(
            "unsupported target '{to}' (only 'flatppl' for now)"
        ));
    }
    let module = match from {
        "pyhf" => flatppl_pyhf::read_pyhf(input).map_err(|e| format!("pyhf import: {e}"))?,
        "hs3" => flatppl_hs3::read_hs3(input).map_err(|e| format!("hs3 import: {e}"))?,
        "formula" => convert_formula(input, None)?.module,
        other => {
            return Err(format!(
                "unsupported source '{other}' (expected 'pyhf', 'hs3' or 'formula')"
            ));
        }
    };
    Ok(flatppl_syntax::print(&module))
}

/// Keep the same workspace layout as `flatppl convert --from hs3 model.json model.zip`.
#[cfg(any(test, target_arch = "wasm32"))]
fn hs3_archive(input: &str) -> Result<Vec<u8>, String> {
    let (converted, mut files) =
        flatppl_hs3::read_hs3_workspace(input, flatppl_hs3::Hs3Mode::RootCompatible)
            .map_err(|e| format!("hs3 import: {e}"))?;
    let source = flatppl_syntax::print(&converted.module);
    files.insert("main.flatppl".into(), source.into_bytes());
    flatppl_bundle::pack(files, flatppl_bundle::Compression::Deflated).map_err(|e| e.to_string())
}

/// Import a formula as an unbound source template, prepared training constants,
/// reusable recipe and model metadata. IPC bytes override inline typed data.
pub fn import_formula_str(input: &str, data_ipc: Option<&[u8]>) -> Result<String, String> {
    #[derive(serde::Serialize)]
    struct Imported {
        source: String,
        data: flatppl_formula::DataDocument,
        recipe: flatppl_formula::Recipe,
        info: flatppl_formula::ModelInfo,
    }
    let converted = convert_formula(input, data_ipc)?;
    serde_json::to_string(&Imported {
        source: flatppl_syntax::print(&converted.module),
        data: converted.data,
        recipe: converted.recipe,
        info: converted.info,
    })
    .map_err(|error| error.to_string())
}

/// Prepare new Arrow rows with a saved recipe. Prediction needs no response;
/// returned row indices refer to the input table before missing-row omission.
pub fn prepare_formula_str(recipe: &str, data_ipc: &[u8], mode: &str) -> Result<String, String> {
    let recipe =
        serde_json::from_str(recipe).map_err(|error| format!("formula recipe: {error}"))?;
    let table =
        flatppl_formula::Table::from_arrow_ipc(data_ipc).map_err(|error| error.to_string())?;
    let mode = match mode {
        "prediction" => flatppl_formula::DataMode::Prediction,
        "training" => flatppl_formula::DataMode::Training,
        _ => return Err("mode must be prediction or training".into()),
    };
    let data =
        flatppl_formula::prepare_data(&recipe, &table, mode).map_err(|error| error.to_string())?;
    serde_json::to_string(&data).map_err(|error| error.to_string())
}

/// Read a local table for preview and column overrides before formula import.
pub fn formula_table_str(format: &str, bytes: &[u8]) -> Result<String, String> {
    let table = match format {
        "arrow" => {
            flatppl_formula::Table::from_arrow_ipc(bytes).map_err(|error| error.to_string())?
        }
        "json" => flatppl_formula::read_json_table(
            std::str::from_utf8(bytes).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?,
        _ => return Err(format!("unknown table format '{format}'")),
    };
    serde_json::to_string(&table).map_err(|error| error.to_string())
}

/// Produce an editable, file-backed module using the same binding as the CLI.
pub fn formula_files_str(input: &str, source: &str) -> Result<String, String> {
    #[derive(serde::Serialize)]
    struct Files {
        source: String,
        data: serde_json::Value,
        recipe: flatppl_formula::Recipe,
        info: flatppl_formula::ModelInfo,
    }
    let converted = convert_formula(input, None)?;
    let (module, data) = converted
        .with_data_source(source)
        .map_err(|error| error.to_string())?;
    serde_json::to_string(&Files {
        source: flatppl_syntax::print(&module),
        data,
        recipe: converted.recipe,
        info: converted.info,
    })
    .map_err(|error| error.to_string())
}

fn convert_formula(
    input: &str,
    data_ipc: Option<&[u8]>,
) -> Result<flatppl_formula::Conversion, String> {
    let spec = flatppl_formula::read(input).map_err(|error| error.to_string())?;
    let table = data_ipc
        .map(flatppl_formula::Table::from_arrow_ipc)
        .transpose()
        .map_err(|error| error.to_string())?;
    let table = table
        .as_ref()
        .or(spec.data.as_ref())
        .ok_or("formula import needs data in the specification or Arrow IPC bytes")?;
    flatppl_formula::build(&spec, table).map_err(|error| error.to_string())
}

/// Render a model as per-binding mathematics (the viewer's Math pane).
///
/// `request` and the returned string are the JSON contract of
/// `flatppl-dev/math-view-design.md` §4, implemented by
/// [`flatppl_mathdoc::json::render_math`]: `{source, path, bundle, formats}`
/// in, `{order, bindings, diagnostics}` out. A malformed request or an
/// unparsable primary module is an error; inference failures are diagnostics
/// inside a response that still renders.
pub fn render_math_str(request: &str) -> Result<String, String> {
    flatppl_mathdoc::json::render_math(request)
}

/// Write a model as a whole mathematical document (HTML with MathML, GitHub
/// Markdown, LaTeX or Typst) — the viewer's "save math as…" tools and the
/// VS Code export commands.
///
/// `request` is `{source, path, bundle, document}`: the first three as for
/// [`render_math_str`], `document` the format by file extension (`html`,
/// `md`, `tex`, `typ`). Returns the document text, implemented by
/// [`flatppl_mathdoc::json::export_math`].
pub fn export_math_str(request: &str) -> Result<String, String> {
    flatppl_mathdoc::json::export_math(request)
}

/// The wasm/JS boundary. HS3 workspace imports return ZIP bytes. Other
/// operations return source or JSON. Errors become JavaScript exceptions.
#[cfg(target_arch = "wasm32")]
mod wasm {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub fn convert(input: &str, from: &str, to: &str) -> Result<String, JsError> {
        super::convert_str(input, from, to).map_err(|e| JsError::new(&e))
    }

    #[wasm_bindgen]
    pub fn import_hs3(input: &str) -> Result<Vec<u8>, JsError> {
        super::hs3_archive(input).map_err(|e| JsError::new(&e))
    }

    #[wasm_bindgen]
    pub fn expand_derivatives(request: &str) -> Result<String, JsError> {
        super::expand_derivatives_str(request).map_err(|error| JsError::new(&error))
    }

    #[wasm_bindgen]
    pub fn prepare_inference_target(request: &str) -> Result<String, JsError> {
        super::prepare_inference_target_str(request).map_err(|error| JsError::new(&error))
    }

    #[wasm_bindgen]
    pub fn optimise_source(request: &str) -> Result<String, JsError> {
        super::optimise_source_str(request).map_err(|error| JsError::new(&error))
    }

    #[wasm_bindgen]
    pub fn import_formula(input: &str, data_ipc: Option<Vec<u8>>) -> Result<String, JsError> {
        super::import_formula_str(input, data_ipc.as_deref()).map_err(|error| JsError::new(&error))
    }

    #[wasm_bindgen]
    pub fn formula_table(format: &str, bytes: &[u8]) -> Result<String, JsError> {
        super::formula_table_str(format, bytes).map_err(|error| JsError::new(&error))
    }

    #[wasm_bindgen]
    pub fn formula_files(input: &str, source: &str) -> Result<String, JsError> {
        super::formula_files_str(input, source).map_err(|error| JsError::new(&error))
    }

    #[wasm_bindgen]
    pub fn prepare_formula(recipe: &str, data_ipc: &[u8], mode: &str) -> Result<String, JsError> {
        super::prepare_formula_str(recipe, data_ipc, mode).map_err(|error| JsError::new(&error))
    }

    #[wasm_bindgen]
    pub fn export_math(request: &str) -> Result<String, JsError> {
        super::export_math_str(request).map_err(|e| JsError::new(&e))
    }

    #[wasm_bindgen]
    pub fn input_digest(bytes: &[u8]) -> String {
        flatppl_graph_hash::digest_bytes(bytes)
    }

    #[wasm_bindgen]
    pub fn graph_hash(request: &str) -> Result<String, JsError> {
        super::graph_hash_str(request).map_err(|error| JsError::new(&error))
    }

    #[wasm_bindgen]
    pub fn render_math(request: &str) -> Result<String, JsError> {
        super::render_math_str(request).map_err(|e| JsError::new(&e))
    }
}

#[cfg(test)]
mod tests {
    use super::{convert_str, export_math_str};

    // A real pyhf workspace, shared with the hs3 crate's own tests.
    const PYHF_2BIN: &str = include_str!("../../pyhf/tests/fixtures/2bin_1channel.json");

    #[test]
    fn hs3_converts_an_inline_zero_as_an_observation() {
        let source = r#"{"metadata":{"hs3_version":"0.3"},"distributions":[{"name":"g","type":"gaussian_dist","x":"x","mean":"mu","sigma":1}],"likelihoods":[{"name":"L","distributions":["g"],"data":[0]}]}"#;
        let out = convert_str(source, "hs3", "flatppl").unwrap();
        assert!(out.contains("L = likelihoodof("), "{out}");
    }

    #[test]
    fn hs3_archive_loads_the_observation_from_its_own_data_file() {
        let input = r#"{
          "metadata":{"hs3_version":"0.3"},
          "distributions":[{"name":"g","type":"gaussian_dist","x":"x","mean":"mu","sigma":1}],
          "data":[{"name":"obs","type":"point","value":2.5}],
          "likelihoods":[{"name":"L","distributions":["g"],"data":["obs"]}]
        }"#;
        let bytes = super::hs3_archive(input).unwrap();
        let archive = super::ZipBundle::open("example.zip", &bytes).unwrap();
        let source = String::from_utf8(archive.read("main.flatppl").unwrap()).unwrap();
        assert!(source.contains(r#"load_data("data/obs.json""#), "{source}");
        assert_eq!(archive.read("data/obs.json").unwrap(), b"2.5");
    }

    #[test]
    fn export_math_writes_a_document_in_the_requested_format() {
        let request = |document: &str| {
            format!(
                r#"{{"source": "mu ~ Normal(0, 5)\ny ~ Normal(mu, 1)", "path": "m.flatppl", "document": "{document}"}}"#
            )
        };
        let html = export_math_str(&request("html")).expect("html");
        assert!(html.contains("<math") && html.contains("data-flatppl-binding=\"y\""));
        let tex = export_math_str(&request("tex")).expect("tex");
        assert!(tex.contains("\\mathcal{N}"), "{tex}");
        let err = export_math_str(&request("docx")).unwrap_err();
        assert!(err.contains("docx"), "{err}");
    }

    #[test]
    fn pyhf_to_flatppl_preserves_the_model() {
        let out = convert_str(PYHF_2BIN, "pyhf", "flatppl").expect("pyhf → flatppl");
        // Expected quantities come from the fixture, not from another importer
        // run. Compare parsed expressions so whitespace and printer sugar are
        // irrelevant. shapesys has rate factor (nominal / uncertainty)^2.
        let expected = [
            ("singlechannel_observed", "[50.0, 60.0]"),
            ("singlechannel_signal_nominal", "[5.0, 10.0]"),
            ("singlechannel_background_nominal", "[50.0, 60.0]"),
            ("uncorr_bkguncrt_sigma", "[5.0, 12.0]"),
            (
                "uncorr_bkguncrt_tau",
                "(singlechannel_background_nominal ./ uncorr_bkguncrt_sigma) .^ 2",
            ),
            (
                "singlechannel_likelihood",
                "likelihoodof(singlechannel_model, singlechannel_observed)",
            ),
            (
                "likelihood",
                "joint_likelihood(singlechannel_likelihood, uncorr_bkguncrt_constraint_likelihood)",
            ),
        ];
        let mut source = out;
        for (name, expression) in expected {
            source.push_str(&format!("\n_expected_{name} = {expression}\n"));
        }
        let module = flatppl_syntax::parse(&source).expect("returned source must parse");
        let rhs = |name: &str| {
            module
                .bindings()
                .find(|(_, binding)| module.resolve(binding.name) == name)
                .unwrap_or_else(|| panic!("missing binding {name}"))
                .1
                .rhs
        };
        for (name, _) in expected {
            assert!(
                module.structural_eq(rhs(name), rhs(&format!("_expected_{name}"))),
                "converted expression changed for {name}"
            );
        }
    }

    #[test]
    fn render_math_answers_the_viewer_contract() {
        let out = super::render_math_str(
            r#"{"source": "mu ~ Normal(0, 5)\nx = 2 * mu", "path": "m.flatppl", "bundle": {}, "formats": ["mathml"]}"#,
        )
        .expect("renders");
        assert!(out.contains("\"order\":[\"mu\",\"x\"]"), "{out}");
        assert!(out.contains("data-flatppl-binding=\\\"mu\\\""), "{out}");
        assert!(super::render_math_str("{").is_err());
    }

    #[test]
    fn rejects_unknown_source_and_target() {
        assert!(convert_str("{}", "stan", "flatppl").is_err());
        assert!(convert_str("{}", "pyhf", "json").is_err());
    }
}
