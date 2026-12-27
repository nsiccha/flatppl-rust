//! §04 "Placeholder variables": the scope of a placeholder is the nearest enclosing
//! reification, and the same name may appear in different scopes without conflict.
//! Renaming the parameters of a helper called from a mapped or scanned callable
//! therefore changes nothing in the emitted program.

use flatppl_core::Module;

fn emit(source: &str) -> String {
    let mut model: Module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut model);
    assert!(diagnostics.is_empty(), "{source}\n{diagnostics:?}");
    let roots = [model.intern("inputs"), model.intern("outputs")];
    let model = flatppl_determinizer::determinize_with_roots(
        &model,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
    )
    .unwrap();
    flatppl_stablehlo::emit(
        &model,
        flatppl_stablehlo::Mode::LogDensity,
        &flatppl_stablehlo::EmitOptions::default(),
    )
    .unwrap_or_else(|error| panic!("{source}\n{}", error.msg))
}

/// `template` with the helper's parameters `$a` and `$b` spelled as given.
fn named(template: &str, a: &str, b: &str) -> String {
    template.replace("$a", a).replace("$b", b)
}

const NAMES: [(&str, &str); 4] = [("x", "y"), ("y", "x"), ("x", "b"), ("a", "y")];

#[test]
fn a_mapped_cell_calls_a_helper_with_its_own_parameter_names() {
    for body in [
        "ifelse($a <= $b, $a, 2.0 * $b)",
        "$a + 0.25",
        "$a * exp($b)",
        "exp($b) - $a",
        "$a - 3.0 * $b",
        "2.0 * $b",
    ] {
        let template = format!(
            "u = elementof(cartpow(reals, 4))\n\
             pick($a, $b) = {body}\n\
             cell(x, y) = sum(pick.(x, y))\n\
             inputs = u\n\
             outputs = sum(broadcast(cell, splitblocks(u, 2), splitblocks(0.5 .* u, 2)))"
        );
        let expected = emit(&named(&template, "a", "b"));
        for (a, b) in NAMES {
            assert_eq!(
                emit(&named(&template, a, b)),
                expected,
                "{body} as ({a}, {b})"
            );
        }
    }
}

#[test]
fn a_scan_step_calls_a_helper_with_its_own_parameter_names() {
    let template = "u = elementof(cartpow(reals, 4))\n\
                    pick($a, $b) = ifelse($a <= $b, $a, 2.0 * $b)\n\
                    step(x, y) = pick.(x, y)\n\
                    inputs = u\n\
                    outputs = sum(joinblocks(scan(step, [0.0, 1.0], splitblocks(u, 2))))";
    let expected = emit(&named(template, "a", "b"));
    for (a, b) in NAMES {
        assert_eq!(emit(&named(template, a, b)), expected, "({a}, {b})");
    }
}

#[test]
fn each_nested_callable_rebinds_the_name_for_its_own_body() {
    let template = "u = elementof(cartpow(cartpow(cartpow(reals, 2), 2), 2))\n\
                    leaf($a) = ifelse($a <= 0.5, $a, 2.0 * $a)\n\
                    row($b) = sum(leaf.($b))\n\
                    cell(x) = sum(row.(x))\n\
                    inputs = u\n\
                    outputs = sum(cell.(u))";
    let expected = emit(&named(template, "a", "b"));
    for (a, b) in [("x", "x"), ("a", "x"), ("x", "b"), ("b", "b")] {
        assert_eq!(emit(&named(template, a, b)), expected, "({a}, {b})");
    }
}

#[test]
fn a_nested_lambda_may_reuse_the_enclosing_argument_name() {
    let program = |inner: &str| {
        emit(&format!(
            "u = elementof(cartpow(reals, 4))\n\
             inputs = u\n\
             outputs = joinblocks(broadcast(v -> broadcast({inner} -> exp({inner}), v), splitblocks(u, 2)))"
        ))
    };
    assert_eq!(program("v"), program("w"));
}
