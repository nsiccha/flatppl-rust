use flatppl_stablehlo::{Dtype, EmitOptions, Mode, Target};

#[test]
fn callable_newton_with_nested_scans_emits_for_both_targets_and_precisions() {
    let src = include_str!("fixtures/callable_newton_scan.flatppl");
    let mut model = flatppl_syntax::parse(src).unwrap();
    let diagnostics = flatppl_infer::infer(&mut model);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let roots = [model.intern("inputs"), model.intern("outputs")];
    let lowered = flatppl_determinizer::determinize_with_options(
        &model,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
        &flatppl_stablehlo::LOWERING_OPTIONS,
    )
    .expect("determinize");
    for target in [Target::Cpu, Target::Gpu] {
        for dtype in [Dtype::F32, Dtype::F64] {
            let ir = flatppl_stablehlo::emit(
                &lowered,
                Mode::LogDensity,
                &EmitOptions {
                    target,
                    dtype,
                    ..Default::default()
                },
            )
            .expect("emit nested solve");
            assert!(ir.contains("stablehlo.while"));
        }
    }
}

fn lower_and_emit(src: &str) -> Result<String, String> {
    lower_and_emit_target(src, Target::Cpu)
}

fn lower_and_emit_target(src: &str, target: Target) -> Result<String, String> {
    let mut model = flatppl_syntax::parse(src).map_err(|e| format!("{e:?}"))?;
    let _ = flatppl_infer::infer(&mut model);
    let roots = [model.intern("inputs"), model.intern("outputs")];
    let lowered = flatppl_determinizer::determinize_with_options(
        &model,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
        &flatppl_stablehlo::LOWERING_OPTIONS,
    )
    .map_err(|e| e.reason)?;
    flatppl_stablehlo::emit(
        &lowered,
        Mode::LogDensity,
        &EmitOptions {
            target,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())
}

#[test]
fn gpu_freeze_guards_enclose_the_remaining_segments() {
    let source = "q=elementof(reals)\n\
        step(s,x,p)=ifelse(s.value < p, record(value=s.value+x, count=s.count+1.0), s)\n\
        history=scan(step,record(value=q,count=0.0),linspace(0.1,0.2,100),q*q)\n\
        inputs=q\noutputs=(history.value,history.count)";
    let depths = |target| {
        let ir = lower_and_emit_target(source, target).expect("emit freezing record scan");
        let mut depth = 0;
        let mut cases = Vec::new();
        for line in ir.lines() {
            if line.contains("\"stablehlo.case\"") {
                cases.push(depth);
            }
            depth += line.matches('{').count() as i32 - line.matches('}').count() as i32;
        }
        cases
    };
    let cpu = depths(Target::Cpu);
    let gpu = depths(Target::Gpu);
    assert!(cpu.len() >= 3, "{cpu:?}");
    assert!(cpu.iter().all(|depth| *depth == cpu[0]), "{cpu:?}");
    assert_eq!(cpu.len(), gpu.len());
    assert!(gpu.windows(2).all(|pair| pair[0] < pair[1]), "{gpu:?}");
}

#[test]
fn rowstack_of_callable_scan_selects_a_matrix_column() {
    let src = include_str!("fixtures/callable_newton_scan.flatppl")
        .replace("outputs = solve(", "trajectory = solve(")
        + "\noutputs = rowstack(trajectory)[:, 1]\n";
    // §07 rowstack turns the nested scan vectors into one 3-by-1 matrix;
    // selecting its only column must preserve all three trajectory entries.
    let ir = lower_and_emit(&src).expect("select the stacked scan column");
    assert!(ir.contains("[0:3, 0:1]"), "{ir}");
    assert!(ir.contains("-> tensor<3xf32>"), "{ir}");
}

#[test]
fn value_only_tuple_with_two_live_leaves_terminates() {
    let src = "x=elementof(cartpow(reals,2))\n\
        step(a,i,p)=a+i*p[1]+p[2]\n\
        inputs=x\noutputs=scan(step,0.0,[1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0],(x[1],x[2]))";
    let ir = lower_and_emit(src).expect("emit a value-only parameter tuple");
    assert!(ir.contains("stablehlo.while"), "{ir}");
}

#[test]
fn callback_cannot_change_state_shape() {
    let src = "x=elementof(reals)\n\
        f(t,y,p)=[p,p]\n\
        step(a,i,q)=q[1](i,a,q[2])\n\
        solve(f,y,p)=scan(step,y,[1.0,2.0],(f,p))\n\
        inputs=x\noutputs=solve(f,[x],x)";
    let err = lower_and_emit(src).expect_err("different state shapes must be refused");
    assert!(err.contains("scan: step changes the state type"), "{err}");
}

#[test]
fn guarded_scan_skips_segments_only_after_its_state_freezes() {
    for (update, frozen) in [
        ("ifelse(s < limit, s + x, s)", true),
        ("ifelse(s >= limit, s, s + x)", true),
        ("ifelse(x < limit, s + x, s)", false),
        ("ifelse(s < limit, s + x, s - 1.0)", false),
    ] {
        let source = format!(
            "q = elementof(reals)\nstep(s, x, limit) = {update}\n\
             history = scan(step, q, linspace(0.2, 0.8, 35), q * q)\n\
             inputs = q\noutputs = sum(history)"
        );
        for target in [Target::Cpu, Target::Gpu] {
            let ir = lower_and_emit_target(&source, target).expect("emit guarded scan");
            assert_eq!(ir.contains("\"stablehlo.case\""), frozen, "{update}\n{ir}");
            let fills_tail = ir
                .lines()
                .any(|line| line.contains("stablehlo.compare GE,") && line.contains("tensor<35xi"));
            assert_eq!(fills_tail, frozen, "{update}\n{ir}");
        }
    }
}

#[test]
fn checked_scan_keeps_the_ordinary_status_carry() {
    for update in [
        "ifelse(s<p.limit,s+p.values[p.index],s)",
        "ifelse(s<p.values[p.index],s+0.1,s)",
    ] {
        let source = format!(
            "q=elementof(integers)\n\
            step(s,x,p)={update}\n\
            p=record(limit=4.0,values=[0.1,0.2],index=q)\n\
            history=scan(step,0.0,linspace(0.1,0.2,100),p)\n\
            inputs=q\noutputs=sum(history)"
        );
        for target in [Target::Cpu, Target::Gpu] {
            let ir = lower_and_emit_target(&source, target).expect("emit checked scan");
            assert!(ir.contains("stablehlo.while"), "{ir}");
            assert!(!ir.contains("\"stablehlo.case\""), "{ir}");
            assert!(ir.contains("flatppl.runtime_status"), "{ir}");
        }
    }
}
