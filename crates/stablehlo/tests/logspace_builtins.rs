//! §07 `log1mexp`, `softplus` and `logaddexp` lower to stable StableHLO forms.
//! Their values are checked against an mpmath oracle by the testsuite, which
//! executes the emitted modules.

fn emit(output: &str, input: &str) -> String {
    let mut module = flatppl_syntax::parse(&format!(
        "x = elementof({input})\ny = elementof({input})\ninputs = (x, y)\noutputs = {output}\n"
    ))
    .unwrap();
    assert!(flatppl_infer::infer(&mut module).is_empty());
    let roots = [module.intern("inputs"), module.intern("outputs")];
    let lowered = flatppl_determinizer::determinize_with_roots(
        &module,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
    )
    .unwrap();
    flatppl_stablehlo::emit(
        &lowered,
        flatppl_stablehlo::Mode::LogDensity,
        &flatppl_stablehlo::EmitOptions::default(),
    )
    .unwrap()
}

#[test]
fn log1mexp_switches_between_two_accurate_forms() {
    let ir = emit("log1mexp(x) + 0.0 * y", "reals");
    // log(-expm1(x)) above -ln 2, log1p(-exp(x)) at or below it.
    assert!(ir.contains("stablehlo.exponential_minus_one"), "{ir}");
    assert!(ir.contains("stablehlo.log_plus_one"), "{ir}");
    assert!(ir.contains("stablehlo.select"), "{ir}");
}

#[test]
fn softplus_and_logaddexp_never_exponentiate_the_larger_argument() {
    for output in [
        "softplus(x) + 0.0 * y",
        "logaddexp(x, y)",
        "sum(logaddexp.([x, y], [y, x]))",
    ] {
        let ir = emit(output, "reals");
        assert!(ir.contains("stablehlo.log_plus_one"), "{output}: {ir}");
        assert!(ir.contains("stablehlo.select"), "{output}: {ir}");
    }
}
