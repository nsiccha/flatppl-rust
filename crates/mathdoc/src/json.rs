//! The string-in / string-out JSON contract (`flatppl-dev/math-view-design.md`
//! §4), used by `flatppl-wasm-api::render_math` and available to any host.
//!
//! Request:
//!
//! ```json
//! { "source": "<module text>", "path": "models/model.flatppl",
//!   "bundle": { "<resolved path>": "<text>" }, "formats": ["mathml"] }
//! ```
//!
//! Response:
//!
//! ```json
//! { "order": ["mu", "tau"],
//!   "doc": { "title": "Eight Schools", "html": "<p>…</p>" },
//!   "bindings": [ { "name": "mu", "names": ["mu"], "kind": "draw",
//!                   "mathml": "<math …>…</math>", "refs": [],
//!                   "loc": { "start": 12, "end": 30 }, "annotation": null,
//!                   "doc": { "html": "<p>the mean</p>", "block": false } } ],
//!   "diagnostics": [ { "binding": "", "message": "…" } ] }
//! ```
//!
//! `doc` is a doc-comment rendered to an HTML fragment by [`crate::document`]
//! (Markdown with `$…$` math as MathML, sanitised, headings shifted one level
//! down); `block` marks a multi-line `%%%` comment. The module-level `doc` is
//! the doc-comment on `flatppl_compat`, its leading heading split off as
//! `title`. Both are absent when there is no such comment. Math the converter
//! refused shows as `<span class="math-error">` and adds a diagnostic on the
//! binding (module-level for the module doc).
//!
//! `bundle` is keyed by each dependency's **resolved** path — the directive
//! joined to its importer's directory per spec §04 (`/` separator, `..`
//! allowed, an `http`/`https` URL as is) — exactly what the host resolved to
//! load the text; transitive directives resolve against their own importer.
//! It may also contain `load_data` payloads. Only `load_module` targets are
//! parsed as FlatPPL; data shapes come from their declared value sets.
//! Optional `resolutions[importer].modules[source]` edges select explicit
//! module identities, including archive entrypoints. The host may also send
//! `files` byte payloads and `resolutions[importer].data`; Math leaves both opaque.
//! `order` is the rows in **source order** (`NOTATION.md`: no topological
//! sort). `names` lists every binding a row binds: a decomposition `a, b ~ M`
//! is one row named `a` with `names: ["a", "b"]`, and `order` lists row names
//! only. `refs` lists the *other* rows a row refers to, in order of
//! appearance, its own names excluded. An empty `formats` means `["mathml"]`;
//! `tex` and `typst` give native math source without delimiters. Unknown
//! formats add a module-level diagnostic rather than failing. The notation
//! key uses the same requested formats as the binding rows; its `note` is an
//! HTML fragment (text escaped, parameter letters as inline MathML) and its
//! `name` the builtin explained, a key for hosts — the math view shows the
//! notation and the note, never a code spelling.
//! Set `document: true` to also receive `document: { html, css }`: the full
//! article and scoped stylesheet shared with the standalone HTML export.
//! Binding metadata remains available for host selection and source navigation.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::document;
use crate::export::DocumentFormat;
use crate::render::{self, Rendering};

#[derive(Deserialize)]
struct Request {
    source: String,
    #[serde(default = "default_path")]
    path: String,
    #[serde(default)]
    bundle: HashMap<String, String>,
    #[serde(default)]
    resolutions: HashMap<String, Resolutions>,
    #[serde(default = "default_formats")]
    formats: Vec<String>,
    #[serde(default)]
    document: bool,
    #[serde(default)]
    presentation: Option<crate::presentation::Presentation>,
}

#[derive(Deserialize)]
struct Resolutions {
    #[serde(default)]
    modules: HashMap<String, String>,
}

fn module_edges(resolutions: HashMap<String, Resolutions>) -> render::ImportResolutions {
    resolutions
        .into_iter()
        .map(|(path, edges)| (path, edges.modules))
        .collect()
}

fn default_path() -> String {
    "model.flatppl".to_string()
}

/// A request for a whole document ([`export_math`]): the primary module, its
/// path and dependency bundle as for [`render_math`], and the document format
/// by file extension.
#[derive(Deserialize)]
struct ExportRequest {
    source: String,
    #[serde(default = "default_path")]
    path: String,
    #[serde(default)]
    bundle: HashMap<String, String>,
    #[serde(default)]
    resolutions: HashMap<String, Resolutions>,
    document: String,
    #[serde(default)]
    presentation: Option<crate::presentation::Presentation>,
}

/// The fallback document title: the file stem of the module path.
fn title_of(path: &str) -> &str {
    let name = path.rsplit('/').next().unwrap_or(path);
    name.strip_suffix(".flatppl").unwrap_or(name)
}

fn default_formats() -> Vec<String> {
    vec!["mathml".to_string()]
}

#[derive(Serialize)]
struct Response {
    #[serde(skip_serializing_if = "Option::is_none")]
    document: Option<DocumentJson>,
    order: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    doc: Option<ModuleDocJson>,
    bindings: Vec<BindingJson>,
    diagnostics: Vec<DiagnosticJson>,
    notation: Vec<NotationJson>,
}

#[derive(Serialize)]
struct DocumentJson {
    html: String,
    css: &'static str,
}

#[derive(Serialize)]
struct NotationJson {
    #[serde(skip_serializing_if = "Option::is_none")]
    mathml: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    typst: Option<String>,
    /// The builtin the entry explains (`Normal`, `lawof`, `reals`), a key.
    name: String,
    note: String,
}

#[derive(Serialize)]
struct ModuleDocJson {
    title: Option<String>,
    html: String,
}

#[derive(Serialize)]
struct DocJson {
    html: String,
    block: bool,
}

#[derive(Serialize)]
struct BindingJson {
    name: String,
    names: Vec<String>,
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    mathml: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    typst: Option<String>,
    refs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    loc: Option<Loc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    annotation: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    range: Option<crate::render::IndexRange>,
    #[serde(skip_serializing_if = "Option::is_none")]
    doc: Option<DocJson>,
}

#[derive(Serialize)]
struct Loc {
    start: u32,
    end: u32,
}

#[derive(Serialize)]
struct DiagnosticJson {
    binding: String,
    message: String,
}

/// Render the request in `input` (JSON) to the response (JSON). A malformed
/// request or an unparsable primary module is an `Err` with the message.
pub fn render_math(input: &str) -> Result<String, String> {
    let req: Request = serde_json::from_str(input).map_err(|e| format!("request: {e}"))?;
    let (module, rendering) = render::render_presented(
        &req.source,
        &req.path,
        &req.bundle,
        &module_edges(req.resolutions),
        req.presentation
            .map(|p| p.with_comments(&req.source))
            .as_ref(),
    )?;
    let document = req.document.then(|| DocumentJson {
        html: document::fragment(&module, &rendering, title_of(&req.path)).html,
        css: document::CSS,
    });
    let want_mathml = req.formats.is_empty() || req.formats.iter().any(|f| f == "mathml");
    let mut response = to_response(rendering, want_mathml, &req.formats);
    response.document = document;
    serde_json::to_string(&response).map_err(|e| format!("response: {e}"))
}

/// Write the whole mathematical document for the request in `input` (JSON):
/// `{source, path, bundle, document}`, `document` one of `html`, `md`, `tex`,
/// `typ`. Returns the document text itself, not JSON — what
/// `flatppl convert model.flatppl model.<document>` writes, without the
/// CLI's generated-file banner. A malformed request, an unknown format or an
/// unparsable primary module is an `Err` with the message; inference failures
/// degrade the typed features and appear in the document's diagnostics.
pub fn export_math(input: &str) -> Result<String, String> {
    let req: ExportRequest = serde_json::from_str(input).map_err(|e| format!("request: {e}"))?;
    let format = DocumentFormat::from_extension(&req.document).ok_or_else(|| {
        format!(
            "document: unknown format `{}` (expected html, md, tex or typ)",
            req.document
        )
    })?;
    let (module, rendering) = render::render_presented(
        &req.source,
        &req.path,
        &req.bundle,
        &module_edges(req.resolutions),
        req.presentation
            .map(|p| p.with_comments(&req.source))
            .as_ref(),
    )?;
    Ok(format.render(&module, &rendering, title_of(&req.path)))
}

fn to_response(rendering: Rendering, want_mathml: bool, formats: &[String]) -> Response {
    let want_tex = formats.iter().any(|f| f == "tex");
    let want_typst = formats.iter().any(|f| f == "typst");
    let Rendering {
        order,
        bindings,
        diagnostics,
        module_doc,
        notation,
    } = rendering;
    let mut diagnostics: Vec<DiagnosticJson> = diagnostics
        .into_iter()
        .map(|d| DiagnosticJson {
            binding: d.binding,
            message: d.message,
        })
        .collect();
    let doc = module_doc.as_ref().map(|d| {
        let rendered = document::module_doc_html(d);
        diagnostics.extend(rendered.errors.into_iter().map(|message| DiagnosticJson {
            binding: String::new(),
            message,
        }));
        ModuleDocJson {
            title: rendered.title,
            html: rendered.html,
        }
    });
    for f in formats {
        if !matches!(f.as_str(), "mathml" | "tex" | "typst") {
            diagnostics.push(DiagnosticJson {
                binding: String::new(),
                message: format!("unsupported format `{f}`; use `mathml`, `tex`, or `typst`"),
            });
        }
    }
    let mut rows = Vec::with_capacity(bindings.len());
    for b in bindings {
        let doc = b.doc.as_ref().map(|d| {
            let rendered = document::doc_html(d);
            diagnostics.extend(rendered.errors.into_iter().map(|message| DiagnosticJson {
                binding: b.name.clone(),
                message,
            }));
            DocJson {
                html: rendered.html,
                block: rendered.block,
            }
        });
        rows.push(BindingJson {
            name: b.name,
            names: b.names,
            kind: b.kind.as_str(),
            mathml: want_mathml.then_some(b.mathml),
            tex: want_tex.then(|| crate::tex::statement(&b.statement)),
            typst: want_typst.then(|| crate::typst::statement(&b.statement)),
            refs: b.refs,
            loc: b.loc.map(|(start, end)| Loc { start, end }),
            annotation: b.annotation,
            range: b.range,
            doc,
        });
    }
    Response {
        document: None,
        notation: notation
            .into_iter()
            .map(|n| NotationJson {
                mathml: want_mathml.then(|| crate::mathml::expr(&n.form)),
                tex: want_tex.then(|| crate::tex::expr(&n.form)),
                typst: want_typst.then(|| crate::typst::expr(&n.form)),
                note: n.note_html(),
                name: n.name,
            })
            .collect(),
        order,
        doc,
        bindings: rows,
        diagnostics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_contract_round_trips() {
        let input = serde_json::json!({
            "source": "%%%\n# Title\n\nAbstract with $\\mu$.\n%%%\nflatppl_compat = \"0.1\"\n% the mean, $\\bad{x}$\nmu ~ Normal(0, 5)\nx = 2 * mu\na, b ~ MvNormal(mu = [0.0, 0.0], cov = eye(2))",
            "path": "m.flatppl",
            "bundle": {},
            "formats": ["mathml", "tex", "typst", "svg"]
        })
        .to_string();
        let out = render_math(&input).expect("renders");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["order"], serde_json::json!(["mu", "x", "a"]));
        assert_eq!(v["bindings"][0]["kind"], "draw");
        let tex = v["bindings"][0]["tex"].as_str().expect("plain TeX");
        assert!(tex.contains(r"\mathcal{N}\left(0, {5}^{2}\right)"), "{tex}");
        assert!(!tex.contains("htmlData"));
        assert!(
            v["bindings"][0]["typst"]
                .as_str()
                .unwrap()
                .contains("attach(5, tr: 2)")
        );
        assert!(
            v["bindings"][0]["mathml"]
                .as_str()
                .unwrap()
                .starts_with("<math ")
        );
        assert_eq!(v["bindings"][2]["names"], serde_json::json!(["a", "b"]));
        assert_eq!(v["bindings"][0]["refs"], serde_json::json!([]));
        assert_eq!(v["bindings"][1]["refs"], serde_json::json!(["mu"]));
        let normal = v["notation"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["name"] == "Normal")
            .unwrap();
        assert!(
            normal["mathml"]
                .as_str()
                .unwrap()
                .contains("<msup><mi>σ</mi><mn>2</mn></msup>")
        );
        assert!(normal["note"].as_str().unwrap().contains("variance"));
        assert!(v["bindings"][0]["loc"]["start"].is_number());
        assert_eq!(v["doc"]["title"], "Title");
        assert!(
            v["doc"]["html"]
                .as_str()
                .unwrap()
                .starts_with("<p>Abstract with <math>")
        );
        assert_eq!(v["bindings"][0]["doc"]["block"], false);
        assert!(
            v["bindings"][0]["doc"]["html"]
                .as_str()
                .unwrap()
                .contains("math-error")
        );
        assert!(v["bindings"][1].get("doc").is_none());
        assert!(
            v["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d["binding"] == "mu" && d["message"].as_str().unwrap().contains("bad"))
        );
        assert!(
            v["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d["message"].as_str().unwrap().contains("svg"))
        );
    }

    #[test]
    fn embedded_document_matches_the_standalone_article() {
        let source =
            "% $\\alpha$\nx ~ Normal(0, 2)\ndata = [1,2,3,4,5,6,7,8,9,10,11,12,13]\n_ = Normal(0)";
        let input = serde_json::json!({ "source": source, "document": true });
        let out: serde_json::Value =
            serde_json::from_str(&render_math(&input.to_string()).unwrap()).unwrap();
        let (module, rendering) = render::render_source_with_module(
            source,
            "model.flatppl",
            &HashMap::new(),
            &HashMap::new(),
        )
        .unwrap();
        let page = document::html(&module, &rendering, "model");
        let article = out["document"]["html"].as_str().unwrap();
        assert!(page.contains(article));
        assert!(page.contains(out["document"]["css"].as_str().unwrap()));
        assert!(article.contains("flatppl-data-grid"));
        assert!(article.contains("<mn>13</mn>"));
        assert!(article.contains("<h2>Notation</h2>"));
        assert!(article.contains("data-flatppl-binding=\"x\""));
        assert!(!article.contains("$\\alpha$"));
        assert!(article.contains(out["bindings"][0]["doc"]["html"].as_str().unwrap()));
        for diagnostic in out["diagnostics"].as_array().unwrap() {
            assert!(article.contains(&crate::mathml::escape(
                diagnostic["message"].as_str().unwrap()
            )));
        }
        let legacy: serde_json::Value = serde_json::from_str(
            &render_math(&serde_json::json!({ "source": source }).to_string()).unwrap(),
        )
        .unwrap();
        assert!(legacy.get("document").is_none());
        assert_eq!(out["bindings"], legacy["bindings"]);
    }

    #[test]
    fn export_math_writes_the_document_the_cli_writes() {
        let source = "% $\\alpha$\nx ~ Normal(0, 2)\ndata = [1,2,3,4,5,6,7,8,9,10,11,12,13]";
        let (module, rendering) = render::render_source_with_module(
            source,
            "dir/m.flatppl",
            &HashMap::new(),
            &HashMap::new(),
        )
        .unwrap();
        for (ext, format) in [
            ("html", DocumentFormat::Html),
            ("md", DocumentFormat::Markdown),
            ("tex", DocumentFormat::Latex),
            ("typ", DocumentFormat::Typst),
        ] {
            let input =
                serde_json::json!({ "source": source, "path": "dir/m.flatppl", "document": ext });
            let out = export_math(&input.to_string()).unwrap();
            // The title falls back to the file stem, `m`.
            assert_eq!(out, format.render(&module, &rendering, "m"), "{ext}");
            assert_eq!(format.extension(), ext);
        }
        let html =
            export_math(&serde_json::json!({ "source": source, "document": "html" }).to_string())
                .unwrap();
        assert!(html.contains("<math") && html.contains("<mn>13</mn>"));
        let err =
            export_math(&serde_json::json!({ "source": source, "document": "pdf" }).to_string())
                .unwrap_err();
        assert!(err.contains("`pdf`") && err.contains("typ"), "{err}");
        let err = export_math(&serde_json::json!({ "source": source }).to_string()).unwrap_err();
        assert!(err.starts_with("request:"), "{err}");
    }

    #[test]
    fn defaults_fill_in_and_bad_requests_error() {
        let out = render_math(r#"{"source": "x = 1"}"#).expect("renders");
        assert!(out.contains("\"mathml\":\"<math"));
        let out = render_math(r#"{"source": "x = 1", "formats": []}"#).expect("renders");
        assert!(out.contains("\"mathml\":\"<math"), "{out}");
        assert!(render_math("not json").is_err());
        assert!(render_math(r#"{"source": "x = ("}"#).is_err());
    }

    #[test]
    fn math_and_exports_accept_bundled_data() {
        let mut request = serde_json::json!({
            "source": "d = load_data(\"data.json\", cartprod(x = reals))\nx = d.x",
            "path": "models/main.flatppl",
            "bundle": { "models/data.json": "{\"x\":1}" },
            "document": true
        });
        let out: serde_json::Value =
            serde_json::from_str(&render_math(&request.to_string()).unwrap()).unwrap();
        assert_eq!(out["order"], serde_json::json!(["d", "x"]));
        assert_eq!(out["bindings"][1]["refs"], serde_json::json!(["d"]));
        assert_eq!(out["diagnostics"], serde_json::json!([]));
        for format in ["html", "md", "tex", "typ"] {
            request["document"] = format.into();
            assert!(!export_math(&request.to_string()).unwrap().is_empty());
        }
    }

    #[test]
    fn archive_edges_keep_modules_distinct_and_data_opaque() {
        let mut request = serde_json::json!({
            "source": "a = load_module(\"a.zip\")\nb = load_module(\"b.zip\")\nx = a.values .+ b.values",
            "path": "root.flatppl",
            "bundle": {
                "flatppl-zip:a.zip!/main.flatppl": "path = \"helper.flatppl\"\nh = load_module(path)\nvalues = h.values",
                "flatppl-zip:a.zip!/helper.flatppl": "values = [1.0, 2.0]",
                "flatppl-zip:b.zip!/main.flatppl": "values = [3.0, 4.0]"
            },
            "resolutions": {
                "root.flatppl": {"modules": {
                    "a.zip": "flatppl-zip:a.zip!/main.flatppl",
                    "b.zip": "flatppl-zip:b.zip!/main.flatppl"
                }},
                "flatppl-zip:a.zip!/main.flatppl": {"modules": {
                    "helper.flatppl": "flatppl-zip:a.zip!/helper.flatppl"
                }}
            },
            "files": {"binary.dat": [0, 255, 123, 125]},
            "formats": ["tex"]
        });
        let actual: serde_json::Value =
            serde_json::from_str(&render_math(&request.to_string()).unwrap()).unwrap();
        assert_eq!(actual["diagnostics"], serde_json::json!([]));
        assert_eq!(actual["order"], serde_json::json!(["a", "b", "x"]));
        request["document"] = "html".into();
        let html = export_math(&request.to_string()).unwrap();
        assert!(html.contains("data-flatppl-binding=\"x\""));

        // Type inference must reach the second archive rather than reuse the first main.
        request["bundle"]["flatppl-zip:b.zip!/main.flatppl"] = "other = [3.0, 4.0]".into();
        request["document"] = false.into();
        let changed: serde_json::Value =
            serde_json::from_str(&render_math(&request.to_string()).unwrap()).unwrap();
        assert!(!changed["diagnostics"].as_array().unwrap().is_empty());
    }
}
