//! Printed models grow linearly with the model. The lowered graph shares each
//! repeated expression, and the printer must keep that sharing.
#![cfg(all(feature = "hs3", feature = "autodiff"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::json;

/// One channel of four bins. Every sample carries shapesys, normsys and
/// histosys modifiers, so each sample adds parameters and one yields row.
fn workspace(samples: usize) -> String {
    let samples: Vec<_> = (0..samples)
        .map(|s| {
            let nominal: Vec<f64> = (0..4).map(|b| (10 + s + b) as f64).collect();
            let mut modifiers = vec![
                json!({"name": format!("ss_{s}"), "type": "shapesys",
                       "data": [0.1, 0.11, 0.12, 0.13]}),
                json!({"name": format!("ns_{s}"), "type": "normsys",
                       "data": {"hi": 1.1, "lo": 0.9}}),
                json!({"name": format!("hs_{s}"), "type": "histosys",
                       "data": {"hi_data": [11.0, 12.0, 13.0, 14.0],
                                "lo_data": [9.0, 10.0, 11.0, 12.0]}}),
            ];
            if s == 0 {
                modifiers.insert(0, json!({"name": "mu", "type": "normfactor", "data": null}));
            }
            json!({"name": format!("s{s}"), "data": nominal, "modifiers": modifiers})
        })
        .collect();
    json!({
        "channels": [{"name": "c0", "samples": samples}],
        "observations": [{"name": "c0", "data": [12.0, 13.0, 14.0, 15.0]}],
        "measurements": [{"name": "m", "config": {"poi": "mu", "parameters": []}}],
        "version": "1.0.0",
    })
    .to_string()
}

fn flatppl(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_flatppl"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "flatppl {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// Convert the workspace and query the likelihood at its parameters.
fn query_model(dir: &common::Scratch, samples: usize) -> PathBuf {
    let json = dir.path(&format!("samples_{samples}.pyhf.json"));
    let converted = dir.path(&format!("samples_{samples}.flatppl"));
    std::fs::write(&json, workspace(samples)).unwrap();
    flatppl(&["convert", path(&json), path(&converted)]);
    let mut text = std::fs::read_to_string(&converted).unwrap();
    let parameters: Vec<_> = text
        .lines()
        .filter_map(|line| line.split_once(" = elementof("))
        .map(|(name, _)| name.to_owned())
        .collect();
    let point: Vec<_> = parameters.iter().map(|p| format!("{p} = {p}")).collect();
    text.push_str(&format!(
        "\ninputs = ({})\noutputs = logdensityof(likelihood, record({}))\n",
        parameters.join(", "),
        point.join(", ")
    ));
    let model = dir.path(&format!("samples_{samples}.query.flatppl"));
    std::fs::write(&model, text).unwrap();
    model
}

fn path(path: &Path) -> &str {
    path.to_str().unwrap()
}

#[test]
fn pyhf_text_grows_linearly_with_the_sample_count() {
    let dir = common::Scratch::new("printed-size");
    let small = query_model(&dir, 8);
    let large = query_model(&dir, 16);
    for verb in [&["determinize"][..], &["autodiff", "--wrt", "mu"]] {
        let size = |model: &Path| {
            let mut args = vec![verb[0], path(model)];
            args.extend_from_slice(&verb[1..]);
            let text = flatppl(&args);
            assert!(flatppl_syntax::parse(&text).is_ok(), "{text}");
            text.len()
        };
        let (small, large) = (size(&small), size(&large));
        let ratio = large as f64 / small as f64;
        assert!(
            ratio < 2.3,
            "{verb:?}: {small} bytes at 8 samples, {large} at 16 (ratio {ratio:.2})"
        );
    }
}
