#![cfg(feature = "stan")]
//! Stan JSON completion reads the emitted target's data sources only.

use std::fs;
use std::process::Command;

mod common;
use common::Scratch;

fn emit_data(label: &str, extra: &str) {
    let dir = Scratch::new(label);
    fs::create_dir_all(dir.path("models")).unwrap();
    fs::create_dir_all(dir.path("modules")).unwrap();
    fs::write(dir.path("modules/helper.flatppl"), "shift(x) = x + 0.5\n").unwrap();
    fs::write(dir.path("models/observed.json"), "[1.0, 2.0]\n").unwrap();
    fs::write(
        dir.path("models/model.flatppl"),
        format!(
            "helper = load_module(\"../modules/helper.flatppl\")\n\
             observed = load_data(\"observed.json\", cartpow(reals, 2))\n\
             mu = elementof(reals)\n\
             y ~ iid(Normal(helper.shift(mu), 1), 2)\n\
             L = likelihoodof(kernelof(record(y = y), mu = mu), record(y = observed))\n\
             {extra}"
        ),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_flatppl"))
        .args(["stan", "--target", "L", "--data"])
        .arg(dir.path("data.json"))
        .arg(dir.path("models/model.flatppl"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let data: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.path("data.json")).unwrap()).unwrap();
    assert!(
        data.as_object()
            .unwrap()
            .values()
            .any(|v| v == &serde_json::json!([1.0, 2.0]))
    );
}

#[test]
fn stan_data_preserves_relative_sibling_imports() {
    emit_data("stan-data-import", "");
}

#[test]
fn stan_data_ignores_unrequired_loads() {
    emit_data(
        "stan-data-reached",
        "unrelated = load_data(\"absent.json\", reals)\n",
    );
}
