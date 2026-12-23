#![cfg(feature = "hs3")]

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn directory(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "flatppl-hs3-preflight-{label}-{}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(dir: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_flatppl"))
        .arg("convert")
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap()
}

const EXPORTED: &str = r#"{
  "metadata":{"hs3_version":"0.3"},
  "distributions":[{"name":"g","type":"gaussian_dist","x":"x","mean":"mu","sigma":"width"}],
  "domains":[{"name":"fit_parameters","type":"product_domain","axes":[{"name":"mu"}]},
             {"name":"default_domain","type":"product_domain","axes":[{"name":"width","value":2}]}],
  "likelihoods":[{"name":"L","distributions":["g"],"data":[0]}],
  "analyses":[{"name":"fit","likelihood":"L","domains":["fit_parameters"]}]
}"#;

#[test]
fn check_reports_root_fallbacks_and_preserves_output() {
    let dir = directory("root");
    fs::write(dir.join("model.hs3.json"), EXPORTED).unwrap();
    fs::write(dir.join("output.flatppl"), "existing file").unwrap();
    let check = run(&dir, &["--check", "model.hs3.json", "output.flatppl"]);
    let reason = String::from_utf8(check.stderr).unwrap();
    assert!(!check.status.success());
    assert!(
        reason.contains("/analyses/0/domains")
            && reason.contains("width")
            && reason.contains("default_domain"),
        "{reason}"
    );
    assert_eq!(
        fs::read_to_string(dir.join("output.flatppl")).unwrap(),
        "existing file"
    );
    let strict = run(&dir, &["--hs3-strict", "model.hs3.json", "output.flatppl"]);
    assert!(!strict.status.success());
    assert_eq!(
        fs::read_to_string(dir.join("output.flatppl")).unwrap(),
        "existing file"
    );
    let default = run(&dir, &["model.hs3.json", "output.flatppl"]);
    assert!(
        default.status.success(),
        "{}",
        String::from_utf8_lossy(&default.stderr)
    );
    assert!(
        String::from_utf8(default.stderr)
            .unwrap()
            .contains("flatppl: warning: /analyses/0/domains")
    );
    assert!(
        fs::read_to_string(dir.join("output.flatppl"))
            .unwrap()
            .contains("likelihoodof")
    );
    let selected = EXPORTED.replace(
        r#""domains":["fit_parameters"]"#,
        r#""domains":["fit_parameters","default_domain"]"#,
    );
    fs::write(dir.join("original.json"), selected).unwrap();
    let strict = run(&dir, &["--from", "hs3", "--check", "original.json"]);
    assert!(
        strict.status.success(),
        "{}",
        String::from_utf8_lossy(&strict.stderr)
    );
    assert!(
        !String::from_utf8(strict.stderr)
            .unwrap()
            .contains("warning")
    );
}

#[test]
fn independent_violations_block_default_conversion() {
    let dir = directory("invalid");
    let source = r#"{"metadata":{"hs3_version":"0.3"},"distributions":[{"name":"g","type":"gaussian_dist","x":"x","mean":{}}],"likelihoods":[{"name":"L","distributions":["absent"],"data":[null]}]}"#;
    fs::write(dir.join("invalid.json"), source).unwrap();
    for args in [
        vec!["--from", "hs3", "--check", "invalid.json"],
        vec!["--from", "hs3", "invalid.json", "never.flatppl"],
    ] {
        let r = run(&dir, &args);
        assert!(!r.status.success());
        let err = String::from_utf8(r.stderr).unwrap();
        for path in [
            "/distributions/0/mean",
            "/distributions/0/sigma",
            "/likelihoods/0/distributions/0",
            "/likelihoods/0/data/0",
        ] {
            assert!(err.contains(path), "{err}");
        }
    }
    assert!(!dir.join("never.flatppl").exists());
}

#[test]
fn checker_accepts_valid_provisional_data_without_converting_it() {
    let dir = directory("provisional");
    let source = r#"{"metadata":{"hs3_version":"0.3"},"data":[{"name":"mass","type":"point","value":1.8,"uncertainty":0.1}]}"#;
    fs::write(dir.join("model.hs3.json"), source).unwrap();
    let check = run(&dir, &["model.hs3.json", "--check"]);
    assert!(
        check.status.success(),
        "{}",
        String::from_utf8_lossy(&check.stderr)
    );
    let convert = run(&dir, &["model.hs3.json", "out.flatppl"]);
    assert!(!convert.status.success());
    assert!(
        String::from_utf8(convert.stderr)
            .unwrap()
            .contains("uncertainty")
    );
}

#[test]
fn checker_is_specific_to_hs3_input() {
    let dir = directory("formats");
    let check = run(&dir, &["--check", "--from", "pyhf", "anything.json"]);
    assert!(!check.status.success());
    assert!(
        String::from_utf8(check.stderr)
            .unwrap()
            .contains("HS3 input only")
    );
}

#[test]
fn zip_shares_predictions_but_keeps_observations_and_analysis_constants_separate() {
    let dir = directory("workspace");
    let source = r#"{
        "metadata":{"hs3_version":"0.3"},
        "distributions":[{"name":"channel","type":"histfactory_dist",
            "axes":[{"name":"x","min":0,"max":2,"nbins":2}],
            "samples":[
                {"data":{"contents":[1,2]},"modifiers":[{"type":"normfactor","parameters":["mu"]}]},
                {"data":{"contents":[4,3]},"modifiers":[{"type":"normfactor","parameters":["bkg"]}]}]}],
        "domains":[
            {"name":"full","type":"product_domain","axes":[{"name":"mu"},{"name":"bkg","value":1}]},
            {"name":"part","type":"product_domain","axes":[{"name":"mu"},{"name":"bkg","value":0.5}]}],
        "parameter_points":[{"name":"start","parameters":[{"name":"mu","value":1}]}],
        "data":[
            {"name":"obs","type":"binned","axes":[{"name":"x","min":0,"max":2,"nbins":2}],"contents":[5,5]},
            {"name":"expected","type":"binned","axes":[{"name":"x","min":0,"max":2,"nbins":2}],"contents":[3,3.5]}],
        "likelihoods":[{"name":"L","distributions":["channel"],"data":["obs"]},
                       {"name":"E","distributions":["channel"],"data":["expected"]}],
        "analyses":[{"name":"full_fit","likelihood":"L","domains":["full"]},
                    {"name":"part_fit","likelihood":"E","domains":["part"]}]
    }"#;
    fs::write(dir.join("model.hs3.json"), source).unwrap();
    let result = run(&dir, &["--hs3-strict", "model.hs3.json", "model.zip"]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let bytes = fs::read(dir.join("model.zip")).unwrap();
    let archive =
        flatppl_bundle::Bundle::open("model.zip", bytes.into(), Default::default()).unwrap();
    let member = |path| String::from_utf8(archive.read(path).unwrap().to_vec()).unwrap();
    assert_eq!(member("data/obs.json"), "[5,5]");
    assert_eq!(member("data/expected.json"), "[3.0,3.5]");
    let model = member("main.flatppl");
    assert_eq!(model.matches("scatter(").count(), 1, "{model}");
    for fragment in [
        "full_fit = L",
        "part_fit = E",
        "start = record(",
        "data/obs.json",
        "data/expected.json",
        "hs3_rates_channel(1.0, mu)",
        "hs3_rates_channel(0.5, mu)",
        "ContinuedPoisson",
    ] {
        assert!(model.contains(fragment), "{fragment}: {model}");
    }
    assert!(member("templates/hs3_templates_0.json").contains("\"nominal\":[1.0,2.0,4.0,3.0]"));
    #[cfg(feature = "stablehlo")]
    {
        fs::write(
            dir.join("query.flatppl"),
            r#"flatppl_compat = "0.1"
model = load_module("model.zip")
mu = elementof(reals)
point = (mu = mu)
inputs = mu
outputs = (full = logdensityof(model.full_fit, point),
           part = logdensityof(model.part_fit, point))
"#,
        )
        .unwrap();
        let query = Command::new(env!("CARGO_BIN_EXE_flatppl"))
            .args(["stablehlo", "query.flatppl", "-o", "query.mlir"])
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(
            query.status.success(),
            "{}",
            String::from_utf8_lossy(&query.stderr)
        );
    }
    fs::remove_dir_all(dir).unwrap();
}
