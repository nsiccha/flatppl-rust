use flatppl_stablehlo::{Dtype, EmitOptions, Mode, Target};

fn emit(n: usize, k: usize, tail: &str, read: &str, target: Target) -> String {
    let body = if k == 1 {
        format!("[{tail}]")
    } else {
        format!("cat(s[1 .+ indicesof(zeros(lengthof(s)-1))],[{tail}])")
    };
    let source = format!(
        "seed=elementof(cartpow(reals,{k}))\n\
         x=elementof(cartpow(reals,{n}))\n\
         w=elementof(cartpow(reals,{k}))\n\
         width={k}\n\
         step(s,t,p)={body}\n\
         states=scan(step,seed,x,w)\n\
         last(s)=s[{read}]\n\
         inputs=(seed,x,w)\noutputs=last.(states)"
    );
    emit_source(&source, target, Dtype::F64)
}

fn emit_source(source: &str, target: Target, dtype: Dtype) -> String {
    emit_options(
        source,
        EmitOptions {
            target,
            dtype,
            ..Default::default()
        },
    )
}

fn emit_options(source: &str, options: EmitOptions) -> String {
    let mut m = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut m);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let roots = [m.intern("inputs"), m.intern("outputs")];
    let m = flatppl_determinizer::determinize_with_roots(
        &m,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
    )
    .unwrap();
    flatppl_stablehlo::emit(&m, Mode::LogDensity, &options).unwrap()
}

#[test]
fn gpu_last_register_history_uses_a_bounded_doubling_solve() {
    for (n, k) in [
        (8, 1),
        (8, 16),
        (16, 3),
        (64, 1),
        (65, 1),
        (67, 14),
        (128, 32),
    ] {
        for (tail, read) in [
            ("t*sum(s .* p)", k.to_string()),
            ("sum(p .* s)*t", "lengthof(s)".into()),
        ] {
            let ir = emit(n, k, tail, &read, Target::Gpu);
            assert!(!ir.contains("stablehlo.while"), "{ir}");
            assert!(ir.contains("contracting_dims = [1] x [0]"), "{ir}");
            assert!(ir.contains(&format!("tensor<{n}xf64>")), "{ir}");
            // Only square the strictly lower block powers. Applying those
            // powers to all incoming coefficients can overflow before the
            // runtime register is available.
            let block_products = ir
                .matches("batching_dims = [0] x [0], contracting_dims = [2] x [1]")
                .count();
            let squares = match n {
                0..=64 => 0,
                65..=127 => 3,
                _ => 4,
            };
            assert_eq!(block_products, squares, "{ir}");
            if n > 64 {
                assert!(!ir.contains(&format!("tensor<{n}x{n}xf64>")), "{ir}");
            }
        }
    }
}

#[test]
fn other_readouts_nonlinear_steps_and_large_histories_keep_the_scan() {
    for (n, k, tail, read, target) in [
        (3, 5, "t*sum(s .* p)", "5", Target::Gpu),
        (3, 1, "t*sum(s .* p)", "1", Target::Gpu),
        (16, 3, "t*sum(s .* p)", "3", Target::Cpu),
        (67, 14, "t*sum(s .* p)", "14", Target::Cpu),
        (16, 3, "t*sum(s .* p)", "1", Target::Gpu),
        (16, 3, "t*sum(s .* s)", "3", Target::Gpu),
        (129, 3, "t*sum(s .* p)", "3", Target::Gpu),
        (16, 33, "t*sum(s .* p)", "33", Target::Gpu),
    ] {
        let ir = emit(n, k, tail, read, target);
        assert!(ir.contains("stablehlo.while"), "{ir}");
    }
}

#[test]
fn gpu_readout_accepts_a_fixed_dimension_alias() {
    let ir = emit(16, 3, "t*sum(s .* p)", "width", Target::Gpu);
    assert!(!ir.contains("stablehlo.while"), "{ir}");
}

#[test]
fn a_different_state_shift_keeps_its_original_recurrence() {
    let ir = emit_source(
        "seed=elementof(cartpow(reals,3))\nx=elementof(cartpow(reals,16))\n\
         w=elementof(cartpow(reals,3))\n\
         step(s,t,p)=cat(s[[1,1]],[t*sum(s .* p)])\n\
         states=scan(step,seed,x,w)\nlast(s)=s[lengthof(s)]\n\
         inputs=(seed,x,w)\noutputs=last.(states)",
        Target::Gpu,
        Dtype::F64,
    );
    assert!(ir.contains("stablehlo.while"), "{ir}");
}

#[test]
fn a_companion_history_inside_an_unbatched_callable_uses_its_concrete_shapes() {
    let source = "seed=elementof(cartpow(reals,5))\nx=elementof(cartpow(reals,8))\n\
         w=elementof(cartpow(reals,5))\n\
         step(s,t,p)=cat(s[1 .+ indicesof(zeros(lengthof(s)-1))],[t*sum(s .* p)])\n\
         states=scan(step,seed,x,w)\nlast(s)=s[lengthof(s)]\n\
         trajectory=functionof((history=last.(states)),seed,x,w)\n\
         result=trajectory(seed,x,w)\ninputs=(seed,x,w)\noutputs=result.history";
    let ir = emit_source(source, Target::Gpu, Dtype::F64);
    assert!(!ir.contains("stablehlo.while"), "{ir}");
}

#[test]
fn float32_companion_indices_use_the_emitted_integer_width() {
    for n in [16, 67] {
        let source = format!(
            "seed=elementof(cartpow(reals,3))\nx=elementof(cartpow(reals,{n}))\n\
         w=elementof(cartpow(reals,3))\n\
         step(s,t,p)=cat(s[[2,3]],[t*sum(s .* p)])\n\
         states=scan(step,seed,x,w)\nlast(s)=s[3]\n\
         inputs=(seed,x,w)\noutputs=last.(states)"
        );
        let ir = emit_source(&source, Target::Gpu, Dtype::F32);
        assert!(!ir.contains("stablehlo.while"), "{ir}");
        assert!(ir.contains(": tensor<304xi32>"), "{ir}");
        assert!(!ir.contains(": tensor<304xi64>"), "{ir}");
        if n == 67 {
            let generic = emit_options(
                &source,
                EmitOptions {
                    target: Target::Gpu,
                    dtype: Dtype::F32,
                    restrict_enzyme_compatible: false,
                    ..Default::default()
                },
            );
            assert!(generic.contains("tensor<67x67xf32>"), "{generic}");
        }
    }
}

#[test]
fn a_transposed_coefficient_vector_keeps_its_outer_product() {
    let source = "seed=elementof(cartpow(reals,3))\nx=elementof(cartpow(reals,16))\n\
         w=elementof(cartpow(reals,3))\n\
         step(s,t,p)=cat(s[[2,3]],[t*sum(s*p)])\n\
         states=scan(step,seed,x,transpose(w))\nlast(s)=s[3]\n\
         inputs=(seed,x,w)\noutputs=last.(states)";
    let ir = emit_source(source, Target::Gpu, Dtype::F64);
    assert!(ir.contains("stablehlo.while"), "{ir}");
    assert!(ir.contains("tensor<3x3xf64>"), "{ir}");
}
