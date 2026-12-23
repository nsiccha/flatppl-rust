//! Interpolation lanes select their parameters from one vector per modifier
//! family when that text is shorter than the per-lane vectors.

use serde_json::{Value, json};

const LUMI: &str = "luminosity_uncertainty_of_the_full_run";
const XSEC: &str = "background_cross_section_uncertainty";
const JES: &str = "jet_energy_scale_uncertainty_component";
const JER: &str = "jet_energy_resolution_uncertainty_part";
const XSEC_HI: [f64; 4] = [1.1, 1.11, 1.12, 1.13];

/// `samples` samples per channel. Each sample carries both normsys modifiers
/// and the `JES` histosys, and channel `c` also the `JER` histosys.
fn workspace(samples: usize) -> Value {
    let sample = |channel: &str, k: usize| {
        let mut modifiers = vec![
            json!({"name": LUMI, "type": "normsys", "data": {"hi": 1.02, "lo": 0.98}}),
            json!({"name": XSEC, "type": "normsys", "data": {"hi": XSEC_HI[k], "lo": 0.9}}),
            json!({"name": JES, "type": "histosys",
                   "data": {"hi_data": [11.0, 21.0], "lo_data": [9.0, 19.0]}}),
        ];
        if channel == "c" {
            modifiers.push(json!({"name": JER, "type": "histosys",
                                  "data": {"hi_data": [10.5, 20.5], "lo_data": [9.5, 19.5]}}));
        }
        if k == 0 {
            modifiers.push(json!({"name": "mu", "type": "normfactor", "data": null}));
        }
        json!({"name": format!("s{k}"), "data": [10.0, 20.0], "modifiers": modifiers})
    };
    let channel = |name: &str| json!({"name": name, "samples": (0..samples).map(|k| sample(name, k)).collect::<Vec<_>>()});
    json!({
        "channels": [channel("a"), channel("c")],
        "observations": [{"name": "a", "data": [52.0, 71.0]}, {"name": "c", "data": [50.0, 70.0]}],
        "measurements": [{"name": "m", "config": {"poi": "mu", "parameters": []}}],
        "version": "1.0.0"
    })
}

fn print(doc: &Value) -> String {
    let m = flatppl_pyhf::read_pyhf(&doc.to_string()).unwrap();
    flatppl_syntax::print_with(&m, flatppl_syntax::Syntax::Minimal)
}

#[test]
fn shared_parameters_are_named_once() {
    let text = print(&workspace(4));
    for line in [
        format!("normsys_alphas = [{LUMI}, {XSEC}]"),
        format!("histosys_alphas = [{JES}, {JER}]"),
        "get(normsys_alphas, [1, 2, 1, 2, 1, 2, 1, 2]))".to_owned(),
        "addaxes(get(histosys_alphas, [1, 1, 1, 1]), 0, 1))".to_owned(),
        "addaxes(get(histosys_alphas, [1, 2, 1, 2, 1, 2, 1, 2]), 0, 1))".to_owned(),
    ] {
        assert!(text.contains(&line), "missing `{line}` in:\n{text}");
    }
}

#[test]
fn a_shorter_per_lane_vector_stays() {
    let text = print(&workspace(1));
    assert!(!text.contains("_alphas"), "{text}");
    assert!(
        text.contains(&format!("addaxes([{JES}, {JER}], 0, 1)")),
        "{text}"
    );
}
