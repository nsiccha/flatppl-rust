//! A source derivative is not differentiated by Enzyme, so refusals that exist only
//! for Enzyme's sake do not apply to it, while every lowering choice stays as
//! restricted.
use flatppl_stablehlo::{EmitOptions, Mode};

fn emit(source: &str, source_derivative: bool) -> Result<String, String> {
    let mut module = flatppl_syntax::parse(source).expect("parse");
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let roots: Vec<_> = ["inputs", "outputs"].map(|name| module.intern(name)).into();
    let lowered = flatppl_determinizer::determinize_with_roots(
        &module,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
    )
    .expect("determinize");
    let options = EmitOptions {
        source_derivative,
        ..EmitOptions::default()
    };
    flatppl_stablehlo::emit(&lowered, Mode::LogDensity, &options).map_err(|e| e.to_string())
}

const PROBIT: &str = "x = elementof(reals)\ninputs = x\noutputs = probit(x)\n";
const COMPLEX_CUMPROD: &str = "x = elementof(reals)\ny = elementof(cartpow(reals, 3))\n\
    inputs = (x, y)\noutputs = x * real(sum(cumprod(complex.(y, 0.5))))\n";

#[test]
fn probit_lowers_for_a_source_derivative_and_refuses_for_enzyme() {
    let ir = emit(PROBIT, true).expect("source derivative");
    // The rational quantile never forms 2p - 1, so it reads no inverse error function.
    assert!(!ir.contains("erf_inv"), "{ir}");
    let error = emit(PROBIT, false).expect_err("restricted for Enzyme");
    assert!(
        error.contains("probit has no qualified Enzyme derivative lowering"),
        "{error}"
    );
}

#[test]
fn complex_cumprod_lowers_for_a_source_derivative_and_refuses_for_enzyme() {
    emit(COMPLEX_CUMPROD, true).expect("source derivative");
    let error = emit(COMPLEX_CUMPROD, false).expect_err("restricted for Enzyme");
    assert!(
        error.contains("complex cumprod has no qualified Enzyme derivative lowering"),
        "{error}"
    );
}

#[test]
fn a_source_derivative_keeps_the_restricted_lowering_choices() {
    // Without probit or complex cumprod, the option changes no emitted byte.
    let source = "x = elementof(cartpow(reals, 3))\ninputs = x\noutputs = sum(cumsum(exp.(x)))\n";
    assert_eq!(emit(source, true), emit(source, false));
}
