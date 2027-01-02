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
fn log_of_exp_cancels_before_products_and_reductions() {
    use flatppl_stablehlo::{EmitOptions, Mode, RulePolicy, emit_with_rules};
    // At 800 the scalar square is 640000 and the equal pair gives 800 + log(2).
    // The shift itself still needs a logarithm. A promoted exp is an
    // independent input and must also retain its logarithm.
    for (input, expr, logs) in [
        ("x=elementof(reals)", "log(exp(x)) * log(exp(x))", 0),
        (
            "x=elementof(cartpow(reals,2))",
            "logsumexp(log.(exp.(x)))",
            1,
        ),
        ("x=elementof(reals)\nr=exp(-800.0)", "(r,log(r)+x)", 0),
        ("x=elementof(integers)", "log(exp(x))", 0),
        ("x=exp(2.0)", "log(x)", 1),
    ] {
        let mut m = flatppl_syntax::parse(&format!("{input}\ninputs=x\noutputs={expr}")).unwrap();
        assert!(flatppl_infer::infer(&mut m).is_empty());
        let ir = emit_with_rules(
            &m,
            Mode::LogDensity,
            &EmitOptions::default(),
            &RulePolicy::all_disabled(),
        )
        .unwrap();
        assert_eq!(ir.matches("stablehlo.log ").count(), logs, "{ir}");
        if input == "x=elementof(integers)" {
            assert!(ir.contains("stablehlo.convert"), "{ir}");
        }
    }
}

#[test]
fn log_of_complex_exp_keeps_the_principal_argument() {
    let ir = emit("imag(log(exp(complex(x,y))))", "reals");
    assert!(ir.contains("stablehlo.atan2"), "{ir}");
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
