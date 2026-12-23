#![cfg(feature = "stablehlo")]

mod common;

use std::{fs, process::Command};

fn run(label: &str, verb: &str, source: &str) -> String {
    let scratch = common::Scratch::new(label);
    let file = scratch.path("query.flatppl");
    fs::write(&file, source).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_flatppl"));
    command.arg(verb).arg(file);
    if verb == "stablehlo" {
        command.args(["--dtype", "f64"]);
    }
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn assert_true(label: &str, source: &str) {
    let hlo = run(label, "stablehlo", source);
    assert!(hlo.contains("stablehlo.constant dense<true>"), "{hlo}");
    assert!(!hlo.contains("stablehlo.compare"), "{hlo}");
}

#[test]
fn intermediate_selections_cut_ancestors_in_either_request_order() {
    for (label, requests) in [
        (
            "graph-cuts-first",
            "cut = gradient(y, x, u, unused)\nfull = gradient(y, x)\n",
        ),
        (
            "graph-full-first",
            "full = gradient(y, x)\ncut = gradient(y, x, u, unused)\n",
        ),
    ] {
        let query = format!(
            "x = 3.0\nu = x * x\ny = u * x\nunused = 7.0\n{requests}\
             outputs = land(land(abs(cut.x - 9.0) < 1e-12, abs(cut.u - 3.0) < 1e-12),\
                            land(abs(full.x - 27.0) < 1e-12, abs(cut.unused) < 1e-12))\n"
        );
        assert_true(label, &query);
    }
}

#[test]
fn supplied_weights_and_directions_are_held_fixed() {
    let source = "\
x = 3.0
y = x * x
pull = untangent(vjp(y, x, x))
push = jvp(y, tangent((x = x)), x)
outputs = land(abs(pull.x - 18.0) < 1e-12, abs(push - 18.0) < 1e-12)
";
    assert_true("graph-fixed-seeds", source);
}

#[test]
fn matrix_free_metric_composes_products_without_differentiating_the_weight() {
    let source = "\
x = [0.5, -1.0]
y = [x[1] + 2.0 * x[2], 3.0 * x[1] + 4.0 * x[2]]
q = jvp(y, tangent((x = [1.0, -1.0])), x)
w = [2.0 * q[1], 3.0 * q[2]]
g = untangent(vjp(y, w, x)).x
outputs = land(abs(g[1] + 11.0) < 1e-12, abs(g[2] + 16.0) < 1e-12)
";
    assert_true("graph-matrix-free", source);
}

#[test]
fn broadcast_pullback_reduces_the_expanded_axes() {
    let source = "\
x = 2.0
a = [1.0, -2.0, 4.0]
y = sum(x .* a)
g = gradient(y, x, a)
outputs = land(land(abs(g.x - 3.0) < 1e-12, abs(g.a[1] - 2.0) < 1e-12),
               land(abs(g.a[2] - 2.0) < 1e-12, abs(g.a[3] - 2.0) < 1e-12))
";
    assert_true("graph-broadcast", source);
}

#[test]
fn callback_derivatives_keep_their_own_intermediate_boundaries() {
    let source = "\
x = [2.0, 3.0]
square(t) = t * t
s = sum(square.(x))
r = s * s
full = gradient(r, x)
cut = gradient(r, s)
outputs = land(land(abs(full.x[1] - 104.0) < 1e-12, abs(full.x[2] - 156.0) < 1e-12),
               abs(cut.s - 26.0) < 1e-12)
";
    assert_true("graph-callback-cuts", source);
}

#[test]
fn requested_outputs_drop_the_square_and_share_the_exponential() {
    let square = "x = elementof(reals)\ninputs = x\noutputs = gradient(x * x, x).x\n";
    let hlo = run("graph-square-output", "stablehlo", square);
    assert!(!hlo.contains("stablehlo.multiply %arg0, %arg0"), "{hlo}");

    let exponential = "\
x = elementof(reals)
y = exp(x)
inputs = x
outputs = (y, gradient(y, x).x)
";
    let hlo = run("graph-exp-output", "stablehlo", exponential);
    assert_eq!(hlo.matches("stablehlo.exponential").count(), 1, "{hlo}");
}

#[test]
fn determinize_prints_graph_products_as_reparsable_source() {
    let source = "\
x = 3.0
y = x * x
outputs = land(abs(y - 9.0) < 1e-12, abs(gradient(y, x).x - 6.0) < 1e-12)
";
    let printed = run("graph-source", "determinize", source);
    assert!(flatppl_syntax::parse(&printed).is_ok(), "{printed}");
    assert_true("graph-source-direct", source);
    assert_true("graph-source-roundtrip", &printed);
}

#[test]
fn generic_derivative_helpers_specialize_before_source_roundtrip() {
    let source = "f(a, b) = gradient(a * b, a).a\n\
                  outputs = abs(f(3.0, 3.0) - 3.0) < 1e-12\n";
    let printed = run("graph-generic-source", "determinize", source);
    assert!(flatppl_syntax::parse(&printed).is_ok(), "{printed}");
    assert_true("graph-generic-direct", source);
    assert_true("graph-generic-roundtrip", &printed);
}

#[test]
fn a_normal_mean_gradient_eliminates_unneeded_randomness() {
    let query = "mu = 1.25\nsigma = 2.5\ny ~ Normal(mu, sigma)\n\
                 outputs = abs(gradient(y, mu).mu - 1.0) < 1e-12\n";
    assert_true("graph-normal-mean", query);
}

#[test]
fn mixed_tuple_selections_keep_zero_positions_and_accumulate_projections() {
    assert_true(
        "graph-mixed-tuple",
        "\
p = (3.0, [2, 4], true, (v = 2.0, label = 1))
y = p[1] * p[4].v
g = gradient(y, p)
q = jvp(y, tangent((p = (2.0, [0.0, 0.0], 0.0, (v = 3.0)))), p)
outputs = land(land(abs(g.p[1] - 2.0) < 1e-12, abs(g.p[2][1]) < 1e-12), land(land(abs(g.p[2][2]) < 1e-12, abs(g.p[3]) < 1e-12), land(abs(g.p[4].v - 3.0) < 1e-12, abs(q - 13.0) < 1e-12)))
",
    );
}

#[test]
fn mixed_record_construction_and_table_columns_share_one_product_engine() {
    assert_true(
        "graph-mixed-record",
        "\
x = 3.0
y = (pair = (x * x, 4), meta = true, tab = table(v = [x, 2.0 * x], label = [1, 2]))
q = untangent(jvp(y, tangent((x = 2.0)), x))
w = cotangent((pair = (1.0, 0.0), tab = table(v = [3.0, 4.0])))
g = untangent(vjp(y, w, x))
outputs = land(land(abs(q.pair[1] - 12.0) < 1e-12, abs(q.pair[2]) < 1e-12), land(land(abs(q.tab.v[1] - 2.0) < 1e-12, abs(q.tab.v[2] - 4.0) < 1e-12), abs(g.x - 17.0) < 1e-12))
",
    );
}

#[test]
fn structured_tangent_addition_and_scaling_reach_real_leaves() {
    assert_true(
        "graph-tangent-arithmetic",
        "\
x = 3.0
a = tangent((pair = (x, 2.0), column = table(v = [x, 2.0 * x]), rows = [[x, 2.0 * x], [3.0 * x, 4.0 * x]]))
b = tangent((pair = (1.0, 3.0), column = table(v = [2.0, 4.0]), rows = [[1.0, 2.0], [3.0, 4.0]]))
z = untangent(2.0 * a + b - (-a) * 3.0)
outputs = land(land(abs(z.pair[1] - 16.0) < 1e-12, abs(z.pair[2] - 13.0) < 1e-12), land(land(abs(z.column.v[1] - 17.0) < 1e-12, abs(z.column.v[2] - 34.0) < 1e-12), land(abs(z.rows[2][1] - 48.0) < 1e-12, abs(z.rows[2][2] - 64.0) < 1e-12)))
",
    );
}

#[test]
fn mixed_table_rows_scatter_into_only_real_columns() {
    assert_true(
        "graph-mixed-table",
        "\
t = table(v = [1.0, 2.0], label = [1, 2], nested = table(z = [3.0, 4.0], keep = [true, false]))
y = t[2].v * t[1].nested.z + sum(t.v)
g = gradient(y, t)
q = jvp(y, tangent((t = table(v = [2.0, 3.0], nested = table(z = [4.0, 5.0])))), t)
outputs = land(land(abs(g.t.v[1] - 1.0) < 1e-12, abs(g.t.v[2] - 4.0) < 1e-12), land(land(abs(g.t.nested.z[1] - 2.0) < 1e-12, abs(g.t.nested.z[2]) < 1e-12), abs(q - 22.0) < 1e-12))
",
    );
}

#[test]
fn the_regression_draw_example_compiles_in_both_modes() {
    let source = "\
x = external(reals)
a = elementof(reals)
b = elementof(reals)
mu = a + b * x
y ~ Normal(mu, 1.0)
dy = jvp(y, tangent((mu = 1.0)), mu)
g = gradient(y, a, b)
inputs = (x, a, b)
outputs = (dy, g)
";
    let scratch = common::Scratch::new("graph-regression-draw");
    let file = scratch.path("query.flatppl");
    fs::write(&file, source).unwrap();
    for mode in ["logdensity", "sample"] {
        let output = Command::new(env!("CARGO_BIN_EXE_flatppl"))
            .args(["stablehlo", "--mode", mode])
            .arg(&file)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{mode}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let hlo = String::from_utf8(output.stdout).unwrap();
        assert!(!hlo.contains("rng_bit_generator"), "{hlo}");
        if mode == "sample" {
            assert!(hlo.contains("@sample(%key"), "{hlo}");
        }
    }
    // FlatPDL has no form for the draw itself, so retaining every binding refuses.
    let output = Command::new(env!("CARGO_BIN_EXE_flatppl"))
        .arg("determinize")
        .arg(&file)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(3));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("FlatPDL cannot hold a `draw`"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
