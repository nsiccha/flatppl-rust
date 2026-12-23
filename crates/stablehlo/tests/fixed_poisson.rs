use flatppl_infer::Severity;
use flatppl_stablehlo::{Dtype, EmitOptions, Mode, Target, emit};

fn query(extra_input: &str, extra_output: &str, last_count: i64) -> String {
    let sites = [vec![1; 45], vec![2; 45], vec![3; 6]].concat();
    let observed = [vec![0; 45], vec![2; 45], vec![last_count; 6]].concat();
    format!(
        "\
log_rate = external(cartpow(reals, 3))
sites = {sites:?}
obs = {observed:?}
inputs = (log_rate{extra_input})
rate = exp.(log_rate[sites])
cells = builtin_logdensityof.(Poisson, broadcast(record, rate = rate), obs)
outputs = (sum(cells){extra_output})
"
    )
}

fn lower(source: &str, opts: &EmitOptions) -> String {
    let mut m = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut m);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
    emit(&m, Mode::LogDensity, opts).unwrap()
}

#[test]
fn grouped_poisson_preserves_a_lazy_native_fallback() {
    let source = query("", "", 64);
    for dtype in [Dtype::F32, Dtype::F64] {
        let mlir = lower(
            &source,
            &EmitOptions {
                dtype,
                ..Default::default()
            },
        );
        let width = match dtype {
            Dtype::F32 => "f32",
            Dtype::F64 => "f64",
        };
        assert!(mlir.contains("stablehlo.case"));
        assert!(mlir.contains(&format!("tensor<96x{width}>")));
        assert!(mlir.contains(&format!("tensor<6x{width}>")));
        assert!(mlir.contains(&format!("tensor<2x{width}>")));
    }
}

#[test]
fn grouped_poisson_checks_only_used_sites_of_a_wide_source() {
    let source = query("", "", 64).replace("cartpow(reals, 3)", "cartpow(reals, 32768)");
    let mlir = lower(&source, &EmitOptions::default());
    assert!(mlir.contains("stablehlo.case"));
    let guard = mlir
        .lines()
        .find(|line| line.contains("stablehlo.abs"))
        .unwrap();
    assert!(guard.contains("tensor<3xf32>"), "{guard}");
    assert!(!guard.contains("%arg0"), "{guard}");
}

#[test]
fn grouped_poisson_excludes_runtime_rows_shared_cells_and_other_profiles() {
    for source in [
        query(", sites", "", 64),
        query("", ", cells", 64),
        query("", "", 256),
    ] {
        assert!(!lower(&source, &EmitOptions::default()).contains("stablehlo.case"));
    }
    let source = query("", "", 64);
    for opts in [
        EmitOptions {
            target: Target::Gpu,
            ..Default::default()
        },
        EmitOptions {
            sufficient_statistics: false,
            ..Default::default()
        },
    ] {
        assert!(!lower(&source, &opts).contains("stablehlo.case"));
    }
}

/// Where a log rate leaves the compact range, the grouped score falls back to
/// the original cells. They score from the log rate, so a rate that overflows
/// keeps the Poisson limit instead of `y * log(inf) - inf`.
#[test]
fn grouped_poisson_falls_back_to_the_log_rate_density() {
    let mut module = flatppl_syntax::parse(&query("", "", 64)).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
    let roots = [module.intern("inputs"), module.intern("outputs")];
    let optimised = flatppl_optimise::optimise_stablehlo(
        &module,
        Some(&roots),
        flatppl_optimise::Target::Cpu,
        flatppl_optimise::Dtype::F64,
        true,
    )
    .expect("the grouped score applies");
    let printed = flatppl_syntax::print(&optimised);
    let fallback = printed
        .split_once("ifelse(")
        .expect("the grouped score keeps its guard")
        .1;
    assert!(fallback.contains("%density_poisson_log"), "{printed}");
}

/// A module whose only law is a broadcast density with a link still runs the
/// StableHLO link rules: no other head of the module starts the optimiser.
#[test]
fn a_lone_broadcast_link_law_reaches_the_link_rules() {
    for law in ["exp.([eta, eta])", "exp.(etas)"] {
        let source = format!(
            "eta = elementof(reals)\netas = elementof(cartpow(reals, 2))\ninputs = (eta, etas)\n\
             outputs = sum(builtin_logdensityof.(Poisson, broadcast(record, rate = {law}), [2, 2]))\n"
        );
        let mut module = flatppl_syntax::parse(&source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut module);
        assert!(
            diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{diagnostics:?}"
        );
        let roots = [module.intern("inputs"), module.intern("outputs")];
        let optimised = flatppl_optimise::optimise_stablehlo(
            &module,
            Some(&roots),
            flatppl_optimise::Target::Cpu,
            flatppl_optimise::Dtype::F64,
            true,
        )
        .unwrap_or_else(|| panic!("{law}: the optimiser does not run"));
        let printed = flatppl_syntax::print(&optimised);
        assert!(printed.contains("%density_poisson_log"), "{printed}");
    }
}

/// A target may evaluate the arm the guard does not take. Every rate of the
/// grouped arm is the exp of a log rate selected by the guard, so no exp in
/// that arm sees a log rate outside the compact range, where an overflowed
/// exp would give a nan derivative through its zero cotangent.
#[test]
fn the_grouped_arm_reads_its_log_rates_through_the_guard() {
    let source = query("", "", 64);
    for dtype in [Dtype::F32, Dtype::F64] {
        let mlir = lower(
            &source,
            &EmitOptions {
                dtype,
                ..Default::default()
            },
        );
        let case = mlir
            .split_once("\"stablehlo.case\"")
            .expect("the grouped score keeps its case")
            .1;
        // The second region is the grouped arm.
        let grouped = case.split_once("}, {").expect("the case has two regions").1;
        let grouped = grouped.split_once("stablehlo.return").unwrap().0;
        let definition = |operand: &str| {
            grouped
                .lines()
                .find_map(|line| line.trim_start().strip_prefix(&format!("{operand} = ")))
        };
        // The guard is computed before the case, so a select on it reads a
        // predicate that the arm does not define. The score selects again, on
        // predicates of its own, from values the guard has already selected.
        let guarded = |operand: &str| {
            let mut operand = operand.to_owned();
            while let Some(select) =
                definition(&operand).and_then(|op| op.strip_prefix("stablehlo.select "))
            {
                let mut names = select
                    .split([',', ' '])
                    .filter(|name| name.starts_with('%'));
                let (test, yes, no) = (
                    names.next().unwrap(),
                    names.next().unwrap(),
                    names.next().unwrap(),
                );
                if definition(test).is_none() {
                    return true;
                }
                let constant = |name| {
                    definition(name).is_some_and(|op: &str| {
                        op.starts_with("stablehlo.constant")
                            || op.starts_with("stablehlo.broadcast_in_dim")
                    })
                };
                assert!(constant(yes) || constant(no), "{select}\n{grouped}");
                operand = if constant(yes) { no } else { yes }.to_owned();
            }
            false
        };
        let operands: Vec<&str> = grouped
            .lines()
            .filter_map(|line| {
                line.split_once("stablehlo.exponential ")
                    .map(|(_, rest)| rest)
            })
            .map(|rest| rest.split([' ', ':']).next().unwrap())
            .collect();
        assert_eq!(
            operands.len(),
            3,
            "one exp for the summaries, and the rate and the large-count rate of \
             the native rows:\n{grouped}"
        );
        for operand in operands {
            assert!(guarded(operand), "{operand} is not guarded:\n{grouped}");
        }
    }
}
