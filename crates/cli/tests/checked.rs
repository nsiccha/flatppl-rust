#![cfg(all(feature = "determinize", feature = "stablehlo"))]
//! `checked(value, condition)` on the command line (spec §07 "Checked values").

use std::fs;
use std::process::{Command, Output};

mod common;
use common::Scratch;

const COMMANDS: [&[&str]; 3] = [
    &["stablehlo", "--dtype", "f64"],
    &["determinize"],
    &["determinize", "--keep", "outputs"],
];

/// Run `args` on a query of the real input `x`, with `defs` before its `outputs`.
fn run(dir: &Scratch, args: &[&str], defs: &str, outputs: &str) -> Output {
    let input = dir.path("query.flatppl");
    fs::write(
        &input,
        format!("x = elementof(reals)\n{defs}inputs = x\noutputs = {outputs}\n"),
    )
    .unwrap();
    Command::new(env!("CARGO_BIN_EXE_flatppl"))
        .args(args)
        .arg(input)
        .output()
        .unwrap()
}

fn emit(dir: &Scratch, args: &[&str], defs: &str, outputs: &str) -> String {
    let output = run(dir, args, defs, outputs);
    assert!(
        output.status.success(),
        "{args:?} {defs}{outputs}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn assert_error(output: &Output, code: i32, message: &str, context: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(code), "{context}: {stderr}");
    assert!(stderr.contains(message), "{context}: {stderr}");
    assert!(output.stdout.is_empty(), "{context}");
}

#[test]
fn a_true_fixed_condition_returns_the_value() {
    let dir = Scratch::new("checked-true");
    for args in COMMANDS {
        let bare = emit(&dir, args, "", "x");
        for condition in [
            "true",
            "2 == 2",
            "lengthof([1, 2]) == 2",
            "lall([2, 2, 2] .== 2)",
            "land(true, true)",
        ] {
            for outputs in [
                format!("checked(x, {condition})"),
                format!("checked(condition = {condition}, value = x)"),
                format!("checked(checked(x, {condition}), true)"),
            ] {
                assert_eq!(emit(&dir, args, "", &outputs), bare, "{args:?} {outputs}");
            }
        }
    }
    // A checked size is the size, under its own name too.
    let args = COMMANDS[0];
    assert_eq!(
        emit(&dir, args, "ok = 2 == 2\n", "checked(x, ok)"),
        emit(&dir, args, "", "x")
    );
    assert_eq!(
        emit(
            &dir,
            args,
            "data = [1.0, 2.0, 3.0]\nn_raw = 3\n\
             n = checked(value = n_raw, condition = equal(n_raw, lengthof(data)))\n",
            "zeros(n) .+ x"
        ),
        emit(&dir, args, "", "zeros(3) .+ x")
    );
}

#[test]
fn a_false_or_unfixed_condition_is_an_error() {
    let dir = Scratch::new("checked-error");
    for args in COMMANDS {
        for condition in ["false", "2 == 3", "lall([1, 3, 2] .== 2)"] {
            let outputs = format!("checked(x, {condition})");
            let output = run(&dir, args, "", &outputs);
            assert_error(&output, 1, "`checked` assertion failed", &outputs);
        }
        let output = run(&dir, args, "", "checked(x, x > 0.0)");
        assert_error(
            &output,
            1,
            "`checked` requires a fixed Boolean condition",
            "x > 0.0",
        );
    }
}

#[test]
fn a_condition_reads_the_loaded_data() {
    let dir = Scratch::new("checked-data");
    let data = dir.path("data.json");
    let defs =
        "bound = load_data(\"data.json\", cartprod(n = cartpow(integers, 3), k = integers))\n";
    let outputs = "checked(x, lall(bound.n .== bound.k))";
    for args in [COMMANDS[0], COMMANDS[2]] {
        fs::write(&data, r#"{"n": [2, 2, 2], "k": 2}"#).unwrap();
        assert_eq!(emit(&dir, args, defs, outputs), emit(&dir, args, "", "x"));
        // §07: dropping the value must not drop the assertion.
        let dropped = "get([x, checked(x, lall(bound.n .== bound.k))], 1)";
        assert_eq!(emit(&dir, args, defs, dropped), emit(&dir, args, "", "x"));

        fs::write(&data, r#"{"n": [1, 3, 2], "k": 2}"#).unwrap();
        for outputs in [outputs, dropped] {
            let output = run(&dir, args, defs, outputs);
            assert_error(&output, 1, "`checked` assertion failed", outputs);
        }
        fs::remove_file(&data).unwrap();
        let output = run(&dir, args, defs, outputs);
        assert_error(&output, 3, "load_data: refuse", "missing data");
    }
}

#[test]
fn an_imported_assertion_is_validated() {
    let dir = Scratch::new("checked-import");
    fs::create_dir_all(dir.path("nested")).unwrap();
    fs::write(
        dir.path("nested/model.flatppl"),
        "v = load_data(\"data.json\", cartpow(integers, 3))\nk = checked(7, lall(v .== 7))\n",
    )
    .unwrap();
    let defs = "m = load_module(\"nested/model.flatppl\")\n";
    let args = COMMANDS[0];
    fs::write(dir.path("nested/data.json"), "[7, 7, 7]").unwrap();
    assert_eq!(
        emit(&dir, args, defs, "m.k * x"),
        emit(&dir, args, "", "7 * x")
    );
    fs::write(dir.path("nested/data.json"), "[7, 6, 8]").unwrap();
    let output = run(&dir, args, defs, "m.k * x");
    assert_error(&output, 1, "`checked` assertion failed", "import");
}

#[cfg(feature = "autodiff")]
#[test]
fn a_derivative_validates_the_assertion_first() {
    let dir = Scratch::new("checked-autodiff");
    for args in [
        &["autodiff", "--wrt", "x"][..],
        &["stablehlo", "--dtype", "f64", "--ad-wrt", "x"],
    ] {
        assert_eq!(
            emit(&dir, args, "", "checked(x, 2 == 2) * x"),
            emit(&dir, args, "", "x * x"),
            "{args:?}"
        );
        let output = run(&dir, args, "", "checked(x, x > 0.0)");
        assert_error(&output, 1, "`checked` requires a fixed Boolean", "gradient");
    }
}
