use flatppl_wasm_api::optimise_source_str;
use serde_json::{Value, json};

fn optimise(request: Value) -> Value {
    serde_json::from_str(&optimise_source_str(&request.to_string()).unwrap()).unwrap()
}

#[test]
fn an_unchanged_source_has_no_replacement() {
    let response = optimise(json!({"source":"# Model\nx =  2.0  # formatting\n"}));
    assert!(response.is_null(), "{response}");
}

#[test]
fn a_rewrite_keeps_resolved_modules_and_load_time_inputs() {
    let source = "# Query\na = load_module(\"library.zip\", x = 2.0)\nb = load_module(\"library.zip\", x = 5.0)\noutputs = identity(a.y + b.y)\n";
    let import =
        "x = external(reals)\nd = load_data(\"d.json\", reals)\ny = identity(x + d)  # Sum\n";
    let response = optimise(json!({
        "source":source,
        "path":"/project/main.flatppl",
        "sources":{"opaque:library":import},
        "resolutions":{
            "/project/main.flatppl":{"modules":{"library.zip":"opaque:library"}},
            "opaque:library":{"data":{"d.json":"archive:data"}}
        }
    }));
    assert_eq!(
        response["source"],
        source.replace("identity(a.y + b.y)", "a.y + b.y")
    );
    assert_eq!(
        response["sources"],
        json!({
            "opaque:library": import.replace("identity(x + d)", "x + d")
        })
    );
}

#[test]
fn a_bad_source_reports_the_original_path_and_utf16_location() {
    let source = "# 😀\nx = 1.0\noutputs = unknown_value\n";
    let response = optimise(json!({"source":source, "path":"broken.flatppl"}));
    let start = source[..source.find("unknown_value").unwrap()]
        .encode_utf16()
        .count();
    assert_eq!(response["error"]["path"], "broken.flatppl");
    assert_eq!(
        response["error"]["loc"],
        json!({"start":start,"end":start+13})
    );
}

#[test]
fn a_regression_rewrite_declares_its_standard_module() {
    let source = "\
X = rowstack([[1.0, 0.5], [1.0, 1.5], [1.0, 2.5]])
alpha = elementof(reals)
beta = elementof(cartpow(reals, 2))
sigma = elementof(posreals)
law = Normal.(alpha .+ X * beta, sigma)  # regression law
inputs = (alpha, beta, sigma)
outputs = logdensityof(law, [1.0, 2.0, 3.0])
";
    let response = optimise(json!({"source":source}));
    let source = response["source"].as_str().unwrap();
    assert!(source.contains(".NormalGLM(X, alpha, beta, sigma)  # regression law"));
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(diagnostics.is_empty(), "{diagnostics:?}\n{source}");
}

#[test]
fn a_regression_draw_rewrite_keeps_its_shared_draw() {
    let source = "\
X = rowstack([[1.0, 0.5], [1.0, 1.5], [1.0, 2.5]])
alpha ~ Normal(0.0, 1.0)
beta ~ iid(Normal(0.0, 1.0), 2)
y ~ Normal.(alpha .+ X * beta, 1.0)
alias = y
pred = kernelof(record(y = y, alias = alias), alpha, beta)
";
    let response = optimise(json!({"source":source}));
    let source = response["source"].as_str().unwrap();
    assert!(source.contains("y ~ __regression_0.NormalGLM("), "{source}");
    assert!(source.contains("alias = y"), "{source}");
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(diagnostics.is_empty(), "{diagnostics:?}\n{source}");
}
