//! Source derivatives can reuse score intermediates and need no Enzyme pass.
use flatppl_stablehlo::{EmitOptions, Mode};

fn emit(source: &str, source_derivative: bool) -> Result<String, String> {
    emit_with(
        source,
        EmitOptions {
            source_derivative,
            ..Default::default()
        },
    )
}

fn emit_with(source: &str, options: EmitOptions) -> Result<String, String> {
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
fn a_source_derivative_keeps_the_restricted_cumsum_lowering() {
    let source = "x = elementof(cartpow(reals, 3))\ninputs = x\noutputs = sum(cumsum(exp.(x)))\n";
    assert_eq!(emit(source, true), emit(source, false));
}

#[test]
fn shared_cpu_maps_count_consumers_instead_of_operand_slots() {
    use flatppl_stablehlo::Target::{Cpu, Gpu};

    let source = "x = elementof(cartpow(reals, 128))\ny = sin.(x)\ninputs = x\n";
    let shared = format!("{source}outputs = (y .* y, y .+ 1.0)");
    let options = |target| EmitOptions {
        target,
        restrict_enzyme_compatible: false,
        ..Default::default()
    };
    let barrier = "stablehlo.optimization_barrier";
    let ir = emit_with(&shared, options(Cpu)).unwrap();
    assert_eq!(ir.matches(barrier).count(), 1, "{ir}");
    for expression in [
        "(sum(y .* y), x)",
        "(sum(y .* y .+ y .* x), x)",
        "sum(y .* y) + sum(y .* x)",
    ] {
        let fused = format!("{source}outputs = {expression}");
        assert!(!emit_with(&fused, options(Cpu)).unwrap().contains(barrier));
    }
    assert!(!emit_with(&shared, options(Gpu)).unwrap().contains(barrier));
    assert!(!emit(&shared, false).unwrap().contains(barrier));
}

#[test]
fn logsumexp_guards_allow_independent_rows_to_pack() {
    let source = "x = elementof(cartpow(reals, [4, 16]))\ninputs = x\n\
                  outputs = [logsumexp(x[1, :]), logsumexp(x[2, :]),\n\
                             logsumexp(x[3, :]), logsumexp(x[4, :])]\n";
    let ir = emit_with(
        source,
        EmitOptions {
            source_derivative: true,
            restrict_enzyme_compatible: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(ir.matches("stablehlo.exponential ").count(), 1, "{ir}");
    assert!(ir.contains("applies stablehlo.and"), "{ir}");
}

#[test]
fn bounded_logsumexp_shares_unshifted_weights_with_the_source_pullback() {
    for outputs in ["(logsumexp(v), p)", "(p, logsumexp(v))"] {
        let source = format!(
            "x = elementof(cartpow(reals, 128))\nv = sin.(x)\n\
                  w = exp.(v .- maximum(v))\np = w ./ sum(w)\ninputs = x\noutputs = {outputs}"
        );
        let ir = emit_with(
            &source,
            EmitOptions {
                source_derivative: true,
                restrict_enzyme_compatible: false,
                dtype: flatppl_stablehlo::Dtype::F64,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ir.matches("stablehlo.exponential ").count(), 1, "{ir}");
        assert!(!ir.contains("stablehlo.maximum"), "{ir}");
        assert!(ir.contains("stablehlo.optimization_barrier"), "{ir}");
    }
}

#[test]
fn logsumexp_shares_its_weights_with_the_source_pullback() {
    let source = "x = elementof(cartpow(reals, 16))\n\
                  w = exp.(x .- maximum(x))\n\
                  inputs = x\noutputs = (logsumexp(x), w ./ sum(w))\n";
    let ir = emit(source, true).unwrap();
    assert_eq!(ir.matches("stablehlo.exponential ").count(), 1);
    assert_eq!(ir.matches("applies stablehlo.maximum").count(), 1);
    assert_eq!(ir.matches("applies stablehlo.add").count(), 1);
    assert!(emit(source, false).unwrap().contains("stablehlo.floor"));
}

#[test]
fn batched_logsumexp_reuses_column_exponentials() {
    let source = "x = elementof(cartpow(reals, 16))\n\
                  y = elementof(cartpow(reals, 16))\n\
                  z = elementof(cartpow(reals, 16))\n\
                  h = max.(max.(x,y),z)\n\
                  inputs = (x,y,z)\n\
                  outputs = (broadcast((a,b,c) -> logsumexp([a,b,c]), x,y,z),\n\
                             exp.(x .- h), exp.(y .- h), exp.(z .- h))\n";
    let ir = emit(source, true).unwrap();
    assert_eq!(ir.matches("stablehlo.exponential ").count(), 3, "{ir}");
}
