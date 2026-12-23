//! A large linear model round-trips through FlatPIR. The reader bounds nesting
//! depth only, so a module of many forms reads back.
#![cfg(feature = "hs3")]

mod common;

use std::path::Path;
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

fn flatppl(args: &[&Path]) {
    let out = Command::new(env!("CARGO_BIN_EXE_flatppl"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "flatppl {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn count_forms(forms: &[flatppl_flatpir::sexpr::Sexpr]) -> usize {
    let mut pending: Vec<_> = forms.iter().collect();
    let mut count = 0;
    while let Some(form) = pending.pop() {
        count += 1;
        pending.extend(form.as_list().unwrap_or_default());
    }
    count
}

#[test]
fn a_256_sample_pyhf_model_round_trips_through_flatpir() {
    let dir = common::Scratch::new("flatpir-size");
    let json = dir.path("samples.pyhf.json");
    let model = dir.path("samples.flatppl");
    // About 550000 forms, twice the former reader cap of 262144.
    std::fs::write(&json, workspace(256)).unwrap();
    flatppl(&[Path::new("convert"), &json, &model]);
    let mut text = std::fs::read_to_string(&model).unwrap();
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
    std::fs::write(&model, text).unwrap();

    let direct = dir.path("direct.flatppl");
    let pir = dir.path("lowered.flatpir");
    let pir_json = dir.path("lowered.flatpir.json");
    let back = dir.path("back.flatppl");
    let back_json = dir.path("back_json.flatppl");
    let output = Path::new("-o");
    flatppl(&[Path::new("determinize"), &model, output, &direct]);
    let emit = Path::new("--emit");
    let flatpir = Path::new("flatpir");
    flatppl(&[
        Path::new("determinize"),
        &model,
        emit,
        flatpir,
        output,
        &pir,
    ]);
    flatppl(&[Path::new("convert"), &pir, &back]);
    flatppl(&[Path::new("convert"), &pir, &pir_json]);
    flatppl(&[Path::new("convert"), &pir_json, &back_json]);

    let pir_text = std::fs::read_to_string(&pir).unwrap();
    let forms = count_forms(&flatppl_flatpir::sexpr::parse_top(&pir_text).unwrap());
    assert!(
        forms > 262_144,
        "{forms} forms: the model must exceed the former cap"
    );
    // `convert` writes its header on every FlatPPL output, so compare like with like.
    let canonical = dir.path("canonical.flatppl");
    flatppl(&[Path::new("convert"), &direct, &canonical]);
    let direct = std::fs::read_to_string(&canonical).unwrap();
    assert_eq!(std::fs::read_to_string(&back).unwrap(), direct);
    assert_eq!(std::fs::read_to_string(&back_json).unwrap(), direct);
}
