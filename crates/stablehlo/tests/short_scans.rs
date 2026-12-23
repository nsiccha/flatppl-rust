//! A short scan runs as straight-line steps on the CPU target and as a loop on the GPU
//! target. Either way, each history write fits its buffer.

use flatppl_stablehlo::{Dtype, EmitOptions, Mode, Target};

fn emit(source: &str, target: Target) -> String {
    let mut model = flatppl_syntax::parse(source).expect("parse");
    let diagnostics = flatppl_infer::infer(&mut model);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let roots = [model.intern("inputs"), model.intern("outputs")];
    let model = flatppl_determinizer::determinize_with_roots(
        &model,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
    )
    .expect("determinize");
    flatppl_stablehlo::emit(
        &model,
        Mode::LogDensity,
        &EmitOptions {
            dtype: Dtype::F64,
            target,
            ..Default::default()
        },
    )
    .expect("emit")
}

/// The dimensions of each `tensor<...>` in a type signature, in order.
fn tensor_dims(signature: &str) -> Vec<Vec<u64>> {
    signature
        .split("tensor<")
        .skip(1)
        .map(|rest| {
            let body = rest.split('>').next().unwrap();
            body.split('x').filter_map(|dim| dim.parse().ok()).collect()
        })
        .collect()
}

/// An unrolled scan reads its steps directly: no history buffer is written or read.
fn assert_straight_line(ir: &str) {
    assert!(!ir.contains("stablehlo.while"), "{ir}");
    assert!(!ir.contains("stablehlo.dynamic_slice"), "{ir}");
    assert!(!ir.contains("stablehlo.dynamic_update_slice"), "{ir}");
}

/// Every `dynamic_update_slice` writes an update no larger than its operand.
fn assert_updates_fit(ir: &str) {
    for line in ir
        .lines()
        .filter(|line| line.contains("stablehlo.dynamic_update_slice"))
    {
        let signature = line.rsplit_once(" : ").map_or(line, |(_, ty)| ty);
        let dims = tensor_dims(signature);
        let [operand, update, ..] = dims.as_slice() else {
            continue;
        };
        assert_eq!(operand.len(), update.len(), "{line}");
        assert!(
            operand.iter().zip(update).all(|(o, u)| u <= o),
            "update larger than its buffer: {line}\n{ir}"
        );
    }
}

fn model(steps: usize, output: &str) -> String {
    let items: Vec<_> = (1..=steps).map(|i| format!("{i}.0")).collect();
    format!(
        "a = elementof(reals)\nb = elementof(reals)\n\
         step(state, x, p) = p.a * state + x + p.b\n\
         states = scan(step, 0.0, [{}], (a = a, b = b))\n\
         inputs = (a, b)\noutputs = {output}\n",
        items.join(", ")
    )
}

#[test]
fn a_short_terminal_scan_is_straight_line_on_cpu() {
    let ir = emit(&model(3, "states[3]"), Target::Cpu);
    assert_straight_line(&ir);
}

#[test]
fn a_short_scan_history_is_straight_line_on_cpu() {
    let ir = emit(&model(3, "sum(states)"), Target::Cpu);
    assert_straight_line(&ir);
}

#[test]
fn a_short_reduce_is_straight_line_on_cpu() {
    let ir = emit(
        "p = elementof(reals)\ncombine(a, x, offset) = a + x + offset\n\
         inputs = p\noutputs = reduce(combine, [1.0, 2.0, 3.0], p)\n",
        Target::Cpu,
    );
    // The reduce reads its first element as main does; its steps write no history.
    assert!(!ir.contains("stablehlo.while"), "{ir}");
    assert!(!ir.contains("stablehlo.dynamic_update_slice"), "{ir}");
}

#[test]
fn a_long_scan_keeps_its_loop_on_cpu() {
    let ir = emit(&model(100, "states[100]"), Target::Cpu);
    assert!(ir.contains("stablehlo.while"), "{ir}");
    assert_updates_fit(&ir);
}

#[test]
fn a_short_scan_keeps_its_gpu_lowering() {
    for output in ["states[3]", "sum(states)"] {
        let ir = emit(&model(3, output), Target::Gpu);
        assert_updates_fit(&ir);
    }
}

#[test]
fn an_unrolled_scan_checks_unreturned_fields_on_every_step() {
    let ir = emit(
        "xs = external(cartpow(reals, 5))\nseed = external(reals)\n\
         step(state, x) = record(mean = state.mean + x, scored = logdensityof(Normal(0.0, x), 0.25))\n\
         history = scan(step, record(mean = seed, scored = 0.0), xs)\n\
         inputs = (xs, seed)\noutputs = history.mean\n",
        Target::Cpu,
    );
    assert_straight_line(&ir);
    assert!(ir.contains("flatppl.runtime_status"), "{ir}");
    assert!(ir.contains("-> (tensor<5xf64>, tensor<i64>)"), "{ir}");
    // One status update per step: the invalid-scale code selected five times.
    let code = ir
        .lines()
        .find_map(|line| {
            let (ssa, rhs) = line.trim().split_once(" = ")?;
            (rhs == "stablehlo.constant dense<9> : tensor<i64>").then_some(ssa)
        })
        .expect("status code");
    let updates = ir
        .lines()
        .filter(|line| line.contains("stablehlo.select") && line.contains(&format!(", {code}, ")))
        .count();
    assert_eq!(updates, 5, "{ir}");
}

const TERMINAL: &str = "xs = external(cartpow(reals, 5))\nseed = external(cartpow(reals, 2))\n\
    gain = 0.5\nstep(state, x, a) = tanh.(a .* state .+ x)\n\
    history = scan(step, seed, xs, gain)\nalias = history\n";

#[test]
fn an_unrolled_history_keeps_a_promoted_index_and_its_runtime_status() {
    let ir = emit(
        &format!(
            "{TERMINAL}index = 4\ninputs = (seed, xs, gain, index)\noutputs = get0(alias, index)\n"
        ),
        Target::Cpu,
    );
    assert_straight_line(&ir);
    assert!(ir.contains("flatppl.runtime_status"), "{ir}");
    assert!(ir.contains("-> (tensor<2xf64>, tensor<i64>)"), "{ir}");
}

#[test]
fn mixed_output_requests_share_one_unrolled_history() {
    for outputs in ["(alias[5], alias)", "(alias, get0(alias, 4))"] {
        let ir = emit(
            &format!("{TERMINAL}inputs = (seed, xs, gain)\noutputs = {outputs}\n"),
            Target::Cpu,
        );
        assert_straight_line(&ir);
        assert_eq!(ir.matches("stablehlo.tanh").count(), 5, "{outputs}: {ir}");
    }
}
