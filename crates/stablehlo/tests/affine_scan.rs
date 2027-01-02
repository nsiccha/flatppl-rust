use flatppl_stablehlo::{Dtype, EmitOptions, Mode, Target};

fn emit(source: &str, target: Target) -> String {
    emit_with_dtype(source, target, Dtype::F64)
}

fn emit_with_dtype(source: &str, target: Target, dtype: Dtype) -> String {
    emit_scan(source, target, dtype, true)
}

fn emit_scan(
    source: &str,
    target: Target,
    dtype: Dtype,
    restrict_enzyme_compatible: bool,
) -> String {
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
    flatppl_stablehlo::emit(
        &lowered,
        Mode::LogDensity,
        &EmitOptions {
            dtype,
            target,
            restrict_enzyme_compatible,
            ..Default::default()
        },
    )
    .expect("emit")
}

fn arma11(t: usize) -> String {
    format!(
        "y = elementof(cartpow(reals, {t}))\n\
         mu = elementof(reals)\n\
         phi = elementof(reals)\n\
         theta = elementof(reals)\n\
         sigma = elementof(posreals)\n\
         prediction(state, p) = p.mu + p.phi * state.previous + p.theta * state.error\n\
         step(state, observation, p) = record(\n    \
             previous = observation, error = observation - prediction(state, p))\n\
         states = scan(step, record(previous = mu, error = 0.0), y, \
         record(mu = mu, phi = phi, theta = theta))\n\
         state_error(state) = state.error\n\
         errors = state_error.(states)\n\
         inputs = (mu, phi, theta, sigma, y)\n\
         outputs = sum(-0.5 .* (errors ./ sigma) .^ 2) - {t} * log(sigma)\n"
    )
}

/// A scalar-carry scan over `y` with the given step body in `s` and `x`.
fn scalar_scan(step: &str) -> String {
    format!(
        "y = elementof(cartpow(reals, 6))\n\
         a = elementof(reals)\n\
         step(s, x, a) = {step}\n\
         states = scan(step, 0.5, y, a)\n\
         inputs = (a, y)\n\
         outputs = sum(states)\n"
    )
}

#[test]
fn gpu_arma11_residuals_use_a_doubling_scan() {
    let ir = emit(&arma11(200), Target::Gpu);
    assert!(!ir.contains("stablehlo.while"), "{ir}");
    // ceil(log2 200) = 8 levels, one shift of the residuals each, plus the
    // shifted observations that feed the moving-average term.
    assert_eq!(ir.matches("stablehlo.concatenate").count(), 9, "{ir}");
}

#[test]
fn cpu_arma11_keeps_the_loop() {
    let ir = emit(&arma11(200), Target::Cpu);
    assert_eq!(ir.matches("stablehlo.while").count(), 1, "{ir}");
    assert!(!ir.contains("stablehlo.concatenate"), "{ir}");
}

#[test]
fn gpu_affine_scalar_steps_use_a_doubling_scan() {
    for step in ["s + x", "a * s - x", "x - s / a", "-(s * a) + 2.0 * x"] {
        let ir = emit(&scalar_scan(step), Target::Gpu);
        assert!(!ir.contains("stablehlo.while"), "{step}: {ir}");
    }
}

#[test]
fn gpu_non_affine_steps_keep_the_loop() {
    for step in ["s * s + x", "x * exp(s)", "s * (a + s)", "x / s"] {
        let ir = emit(&scalar_scan(step), Target::Gpu);
        assert_eq!(ir.matches("stablehlo.while").count(), 1, "{step}: {ir}");
        assert!(!ir.contains("stablehlo.concatenate"), "{step}: {ir}");
    }
}

#[test]
fn gpu_coupled_record_fields_keep_the_loop() {
    // Each field is affine, but together they form a 2x2 linear map.
    let ir = emit(
        "y = elementof(cartpow(reals, 6))\n\
         step(s, x) = record(u = s.v + x, v = 0.5 * s.u)\n\
         states = scan(step, record(u = 0.0, v = 1.0), y)\n\
         field_u(s) = s.u\n\
         inputs = (y)\n\
         outputs = sum(field_u.(states))\n",
        Target::Gpu,
    );
    assert_eq!(ir.matches("stablehlo.while").count(), 1, "{ir}");
}

/// A running count over integer data, the shape dogs_hierarchical's shock
/// history takes inside a broadcast callable.
fn integer_count(step: &str) -> String {
    format!(
        "k = elementof(cartpow(nonnegintegers, [3, 24]))\n\
         rows = indicesof(zeros(3))\n\
         history(j, m) = scan((t, s) -> {step}, 0, m[j, indicesof(zeros(24))])\n\
         h = rowstack(history.(rows, [k]))\n\
         inputs = (k)\n\
         outputs = sum(h)\n"
    )
}

#[test]
fn gpu_integer_carries_use_a_doubling_scan() {
    for step in ["t + s", "2 * t - s", "t * s"] {
        let ir = emit(&integer_count(step), Target::Gpu);
        assert!(!ir.contains("stablehlo.while"), "{step}: {ir}");
        assert!(
            ir.contains("tensor<3x24xi64>"),
            "{step} stays integer: {ir}"
        );
    }
}

#[test]
fn cpu_integer_carries_keep_the_loop() {
    let ir = emit(&integer_count("t + s"), Target::Cpu);
    assert_eq!(ir.matches("stablehlo.while").count(), 1, "{ir}");
}

#[test]
fn gpu_non_affine_integer_steps_keep_the_loop() {
    for step in ["t * t + s", "max(t, s)"] {
        let ir = emit(&integer_count(step), Target::Gpu);
        assert_eq!(ir.matches("stablehlo.while").count(), 1, "{step}: {ir}");
    }
}

#[test]
fn small_nonlinear_gpu_scans_write_ordered_blocks_and_an_exact_tail() {
    for dtype in [Dtype::F32, Dtype::F64] {
        for n in [1, 9, 31, 32, 33, 34, 35] {
            let prefix = format!(
                "y = elementof(cartpow(reals,{n}))\n\
                 seed = elementof(reals)\n\
                 states = scan((s,x) -> tanh(s+x), seed, y)\n\
                 inputs = (seed,y)\n"
            );
            for result in ["sum(states)".to_owned(), format!("states[{n}]")] {
                let source = format!("{prefix}outputs = {result}");
                for target in [Target::Cpu, Target::Gpu] {
                    let ir = emit_with_dtype(&source, target, dtype);
                    if target == Target::Cpu && n <= 8 {
                        // A short CPU scan runs its steps straight-line.
                        assert!(!ir.contains("stablehlo.while"), "{ir}");
                        assert_eq!(ir.matches("stablehlo.tanh").count(), n, "{ir}");
                        continue;
                    }
                    let stepped = target == Target::Gpu && n >= 32;
                    let expected = if stepped { 4 + n % 4 } else { 1 };
                    assert_eq!(ir.matches("stablehlo.tanh").count(), expected, "{ir}");
                    let trips = if stepped { n / 4 } else { n };
                    let condition = ir
                        .split("cond {")
                        .nth(1)
                        .unwrap()
                        .split("} do {")
                        .next()
                        .unwrap();
                    assert!(
                        condition.contains(&format!("dense<{trips}>")),
                        "{condition}"
                    );
                }
            }
        }
    }
}

#[test]
fn long_elementary_scalar_gpu_scans_widen_and_keep_the_exact_tail() {
    let emit_step = |step: &str, target, length| {
        emit(
            &format!(
                "xs = elementof(cartpow(reals, {length}))\n\
                 seed = elementof(reals)\n\
                 inputs = (seed, xs)\n\
                 states = scan((s, x) -> {step}, seed, xs)\n\
                 outputs = sum(states)"
            ),
            target,
        )
    };
    let check = |ir: &str, trips, occurrences| {
        let condition = ir
            .split_once("cond {")
            .unwrap()
            .1
            .split_once("} do {")
            .unwrap()
            .0;
        assert!(
            condition.contains(&format!("dense<{trips}>")),
            "{condition}"
        );
        assert_eq!(ir.matches("stablehlo.sqrt").count(), occurrences, "{ir}");
    };
    let simple = "sqrt((s - x) ^ 2 + 0.5)";
    check(&emit_step(simple, Target::Gpu, 199), 24, 8 + 7);
    check(&emit_step(simple, Target::Gpu, 599), 37, 16 + 7);
    check(&emit_step(simple, Target::Cpu, 199), 199, 1);
    check(
        &emit_step(
            "sqrt(ifelse(x > 0.0, s - x, s + x) ^ 2 + 0.5)",
            Target::Gpu,
            199,
        ),
        49,
        4 + 3,
    );
}

#[test]
fn scalar_record_scans_limit_repeated_math_by_precision() {
    let source = "input = elementof(cartpow(reals, 82))
step(s, x) = record(latest = sin(s.latest + x), prior = cos(s.latest))
states = scan(step, record(latest = 0.3, prior = 1.0), input)
inputs = input
total(s) = s.latest + s.prior
outputs = sum(total.(states))";
    for (target, dtype, calls) in [
        (Target::Cpu, Dtype::F32, 1),
        (Target::Gpu, Dtype::F32, 8 + 2),
        (Target::Gpu, Dtype::F64, 4 + 2),
    ] {
        let ir = emit_with_dtype(source, target, dtype);
        assert_eq!(ir.matches("stablehlo.sine").count(), calls, "{ir}");
        assert_eq!(ir.matches("stablehlo.cosine").count(), calls, "{ir}");
    }
}

#[test]
fn terminal_carry_keeps_nested_vector_axes() {
    let source = "xs = elementof(cartpow(reals,11))\n\
                  seed = fill(fill(1.0,3),2)\n\
                  states = scan((s,x) -> s, seed, xs)\n\
                  inputs = xs\noutputs = sum(sum.(states[11]))";
    let ir = emit_scan(source, Target::Gpu, Dtype::F64, false);
    assert!(ir.contains("stablehlo.while"));
    assert!(!ir.contains("stablehlo.dynamic_update_slice"));
}

#[test]
fn tensor_products_batch_only_factors_independent_of_the_carry() {
    for (step, needs_loop) in [
        ("fill(x,3) .* s", false),
        ("s .* (s .+ x)", true),
        ("s .* fill(get([1.0,2.0],integer(floor(x))),3)", true),
    ] {
        let source = format!(
            "seed = elementof(cartpow(reals,3))\n\
             xs = elementof(cartpow(reals,11))\n\
             states = scan((s,x) -> {step}, seed, xs)\n\
             inputs = (seed,xs)\noutputs = sum(states[3])"
        );
        let ir = emit_scan(&source, Target::Gpu, Dtype::F64, false);
        assert_eq!(ir.contains("stablehlo.while"), needs_loop, "{step}");
        assert!(emit(&source, Target::Cpu).contains("stablehlo.while"));
        assert!(emit(&source, Target::Gpu).contains("stablehlo.while"));
    }
}

#[test]
fn compact_gpu_vector_scans_group_steps_for_history_and_terminal_state() {
    let prefix = "seed = elementof(cartpow(reals,11))\n\
                  xs = elementof(cartpow(reals,181))\n\
                  states = scan((s,x) -> tanh.(s .+ x), seed, xs)\n\
                  inputs = (seed,xs)\n";
    for (result, history) in [
        ("sum(states[181])", false),
        ("sum(states[23]) + sum(states[181])", true),
    ] {
        let source = format!("{prefix}outputs = {result}");
        for (target, steps) in [(Target::Cpu, 1), (Target::Gpu, 8 + 5)] {
            let ir = emit(&source, target);
            assert_eq!(ir.matches("stablehlo.tanh").count(), steps, "{ir}");
        }
        let ir = emit_scan(&source, Target::Gpu, Dtype::F64, false);
        assert_eq!(ir.contains("stablehlo.dynamic_update_slice"), history);
    }
}

#[test]
fn gpu_vector_scans_keep_one_copy_of_a_long_gather() {
    for n in [100, 200] {
        let source = format!(
            "days = indicesof(zeros({n}))\n\
             xs = elementof(cartpow(reals, {n}))\n\
             seed = elementof(cartpow(reals, 3))\n\
             step(s, i, data) = tanh.(s .+ sum(data[ifelse.(days .< i, i .- days, 1)]))\n\
             states = scan(step, seed, days, xs)\n\
             inputs = (seed, xs)\noutputs = sum(states[{n}])"
        );
        let ir = emit_scan(&source, Target::Gpu, Dtype::F64, false);
        assert_eq!(ir.matches("\"stablehlo.gather\"").count(), 1, "{ir}");
    }
}

#[test]
fn gpu_steps_keep_short_vectors_of_scalars_available_by_component() {
    let source = "init = elementof(cartpow(reals,2))
xs = elementof(cartpow(reals,128))
step(s,t) = s .+ t .* [s[2], -sin(s[1])]
states = scan(step,init,xs)
inputs = (init,xs)
outputs = sum(states[128])";
    for dtype in [Dtype::F32, Dtype::F64] {
        for (target, enzyme, split) in [
            (Target::Gpu, false, true),
            (Target::Gpu, true, false),
            (Target::Cpu, false, false),
        ] {
            let ir = emit_scan(source, target, dtype, enzyme);
            assert!(ir.contains("stablehlo.while"), "{ir}");
            let adds_vectors = ir
                .lines()
                .any(|line| line.contains(" = stablehlo.add ") && line.contains("tensor<2xf"));
            assert_eq!(adds_vectors, !split, "{ir}");
        }
    }
}

#[test]
fn gpu_steps_keep_fixed_point_updates_in_components() {
    let source = "init = elementof(cartpow(reals,3))
rows = elementof(cartpow(cartpow(reals,3),64))
step(s,i,p) = (s .+ p[i]) .+ (scatter(s[1],3,2) .+ scatter0(s[2],3,0))
states = scan(step,init,indicesof(rows),rows)
inputs = (init,rows)
outputs = sum(states[64])";
    for (target, enzyme, masks) in [
        (Target::Gpu, false, false),
        (Target::Gpu, true, true),
        (Target::Cpu, false, true),
    ] {
        let ir = emit_scan(source, target, Dtype::F64, enzyme);
        assert!(ir.contains("stablehlo.while"));
        assert_eq!(ir.contains("stablehlo.select"), masks, "{ir}");
        let vector_add = ir
            .lines()
            .any(|line| line.contains(" = stablehlo.add ") && line.contains("tensor<3xf64>"));
        assert_eq!(vector_add, masks);
    }
}

#[test]
fn empty_and_large_state_scans_keep_their_existing_lowering() {
    let empty = "seed = elementof(reals)\n\
                 xs = filter(x -> x > 10.0, [1.0,2.0])\n\
                 states = scan((s,x) -> tanh(s+x), seed, xs)\n\
                 inputs = seed\noutputs = sum(states)";
    let large = "seed = elementof(cartpow(reals,17))\n\
                 xs = elementof(cartpow(reals,35))\n\
                 states = scan((s,x) -> tanh.(s .+ x), seed, xs)\n\
                 inputs = (seed,xs)\noutputs = sum(states[35])";
    for dtype in [Dtype::F32, Dtype::F64] {
        let ir = emit_with_dtype(empty, Target::Gpu, dtype);
        assert!(!ir.contains("stablehlo.while"), "{ir}");
        assert!(!ir.contains("stablehlo.tanh"), "{ir}");
        let ir = emit_with_dtype(large, Target::Gpu, dtype);
        assert_eq!(ir.matches("stablehlo.tanh").count(), 1, "{ir}");
    }
}
