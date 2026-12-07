use flatppl_stablehlo::{Dtype, EmitOptions, Mode, Target};

fn emitted(head: &str, n: usize, k: usize, set: &str, target: Target) -> String {
    let source = format!(
        "v=elementof(cartpow({set},{n}))\nk=elementof(cartpow({set},{k}))\n\
         inputs=(v,k)\noutputs={head}(v,k)\n"
    );
    let mut module = flatppl_syntax::parse(&source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let roots = [module.intern("inputs"), module.intern("outputs")];
    let lowered = flatppl_determinizer::determinize_with_roots(
        &module,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
    )
    .unwrap();
    flatppl_stablehlo::emit(
        &lowered,
        Mode::LogDensity,
        &EmitOptions {
            dtype: Dtype::F64,
            target,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn small_real_cpu_convolutions_contract_the_valid_windows() {
    for (head, reversals) in [("conv", 1), ("crosscorr", 0)] {
        let ir = emitted(head, 7, 3, "reals", Target::Cpu);
        assert_eq!(ir.matches("stablehlo.dot_general").count(), 1, "{ir}");
        assert_eq!(ir.matches("stablehlo.reverse").count(), reversals, "{ir}");
        assert!(ir.contains("contracting_dims = [0] x [0]"), "{ir}");
        assert!(ir.contains("tensor<3x5xf64>"), "{ir}");
        assert!(ir.contains("-> tensor<5xf64>"), "{ir}");
    }
}

#[test]
fn real_cpu_windows_use_native_correlation() {
    for (head, reversals) in [("conv", 1), ("crosscorr", 0)] {
        let ir = emitted(head, 33, 10, "reals", Target::Cpu);
        assert_eq!(ir.matches("stablehlo.convolution(").count(), 1, "{ir}");
        assert_eq!(ir.matches("stablehlo.reverse").count(), reversals, "{ir}");
        assert!(ir.contains("-> tensor<1x1x24xf64>"), "{ir}");
    }
}

#[test]
fn other_convolutions_preserve_the_slice_lowering() {
    for (n, k, set, target) in [
        (33, 10, "reals", Target::Gpu),
        (128, 64, "reals", Target::Cpu),
        (33, 10, "integers", Target::Cpu),
        (33, 10, "complexes", Target::Cpu),
    ] {
        let ir = emitted("conv", n, k, set, target);
        assert!(!ir.contains("stablehlo.convolution("), "{ir}");
        assert!(!ir.contains("contracting_dims = [0] x [0]"), "{ir}");
    }
}
