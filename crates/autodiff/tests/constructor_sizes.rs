//! A linear constructor's forward product grows linearly with its slot count.

use flatppl_autodiff::{determinize_query, jvp};
use flatppl_infer::{ModuleBundle, Severity};

fn jvp_bytes(source: &str, wrt: &str) -> usize {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}\n{source}"
    );
    let deterministic = determinize_query(&module, &ModuleBundle::new()).unwrap();
    let derivative = jvp(&deterministic, &[wrt]).unwrap();
    flatppl_syntax::print(&derivative).len()
}

fn list(n: usize, cell: impl Fn(usize) -> String) -> String {
    (1..=n).map(cell).collect::<Vec<_>>().join(", ")
}

/// Doubling the slots at most `bound` times the text: 2 is linear, 4 quadratic.
fn assert_growth(name: &str, bound: f64, model: impl Fn(usize) -> String, wrt: &str) {
    assert_growth_at(&[16, 32, 64], name, bound, model, wrt);
}

fn assert_growth_at(
    slots: &[usize],
    name: &str,
    bound: f64,
    model: impl Fn(usize) -> String,
    wrt: &str,
) {
    let sizes: Vec<_> = slots.iter().map(|&n| jvp_bytes(&model(n), wrt)).collect();
    for pair in sizes.windows(2) {
        let ratio = pair[1] as f64 / pair[0] as f64;
        assert!(ratio < bound, "{name}: sizes {sizes:?}");
    }
}

#[test]
fn vector_literal() {
    assert_growth(
        "vector",
        2.5,
        |n| {
            format!(
                "a = elementof(reals)\nv = [{}]\ninputs = a\noutputs = sum(v .* v)\n",
                list(n, |i| format!("a * {i}.0 + {i}.0"))
            )
        },
        "a",
    );
}

#[test]
fn vector_of_vectors() {
    assert_growth(
        "vector of vectors",
        2.5,
        |n| {
            format!(
                "a = elementof(reals)\nvv = [{}]\ninputs = a\n\
                 outputs = sum(rowstack(vv) .* rowstack(vv))\n",
                list(n, |i| format!("[a * {i}.0, a]"))
            )
        },
        "a",
    );
}

#[test]
fn vector_of_arrays() {
    assert_growth(
        "vector of arrays",
        2.5,
        |n| {
            format!(
                "a = elementof(reals)\nm = rowstack([[1.0, 2.0], [3.0, 4.0]])\n\
                 cells = [{}]\ninputs = a\noutputs = sum(cells[{n}])\n",
                list(n, |i| format!("m .* (a * {i}.0)"))
            )
        },
        "a",
    );
}

#[test]
fn matrix_literal() {
    // The input has n^2 cells, so linear text grows 4x per doubling.
    assert_growth(
        "matrix literal",
        5.0,
        |n| {
            let rows = list(n, |r| {
                format!("[{}]", list(n, |c| format!("a * {r}.0 + {c}.0")))
            });
            format!(
                "a = elementof(reals)\nA = rowstack([{rows}])\ninputs = a\noutputs = sum(A * A)\n"
            )
        },
        "a",
    );
}

#[test]
fn stacked_rows_and_columns() {
    for stack in ["rowstack", "colstack"] {
        assert_growth(
            stack,
            2.5,
            |n| {
                format!(
                    "x = elementof(cartpow(reals, 4))\nM = {stack}([{}])\ninputs = x\n\
                     outputs = sum(M .* M)\n",
                    list(n, |i| format!("x * {i}.0"))
                )
            },
            "x",
        );
    }
}

#[test]
fn concatenation() {
    assert_growth(
        "cat",
        2.5,
        |n| {
            format!(
                "x = elementof(cartpow(reals, 3))\nv = cat({})\ninputs = x\n\
                 outputs = sum(v .* v)\n",
                list(n, |i| format!("x * {i}.0"))
            )
        },
        "x",
    );
}

#[test]
fn packed_vector_cells() {
    // Above 32 columns the broadcast is no longer packed.
    assert_growth_at(
        &[8, 16, 32],
        "pack vector cells",
        2.5,
        |n| {
            let formals = list(n, |i| format!("c{i}"));
            format!(
                "x = elementof(cartpow(reals, 4))\npack = ({formals}) -> [{formals}]\n\
                 P = pack.({})\ninputs = x\noutputs = sum(rowstack(P) .* rowstack(P))\n",
                list(n, |i| format!("x * {i}.0"))
            )
        },
        "x",
    );
}

#[test]
fn the_tangent_is_one_constructor_of_the_cell_tangents() {
    // A sum of one-hot vectors would add +0.0 to each cell, which turns a -0.0
    // tangent cell into +0.0.
    let source = "x = elementof(reals)\nv = [-(x * x - 2.0 * x), x]\ninputs = x\noutputs = v\n";
    let mut module = flatppl_syntax::parse(source).unwrap();
    flatppl_infer::infer(&mut module);
    let deterministic = determinize_query(&module, &ModuleBundle::new()).unwrap();
    let text = flatppl_syntax::print(&jvp(&deterministic, &["x"]).unwrap());
    let constructors: Vec<_> = text.lines().filter(|line| line.contains('[')).collect();
    assert_eq!(constructors.len(), 2, "{text}");
    assert!(constructors[1].ends_with(", tangent_x]"), "{text}");
}
