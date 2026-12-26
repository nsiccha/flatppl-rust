use flatppl_core::Module;
use flatppl_stablehlo::{Dtype, EmitOptions, Mode};

fn model(source: &str) -> Module {
    let mut module = flatppl_syntax::parse(source).unwrap();
    // A note (§09: ContinuedPoisson is not normalized) is not an error.
    let errors = flatppl_infer::infer(&mut module)
        .into_iter()
        .filter(|d| !matches!(d.severity, flatppl_infer::Severity::Note))
        .collect::<Vec<_>>();
    assert!(errors.is_empty(), "{errors:?}");
    let roots = [module.intern("inputs"), module.intern("outputs")];
    // Determinize as the StableHLO backend does: its emitter reads the laws.
    flatppl_determinizer::determinize_with_options(
        &module,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
        &EmitOptions::default().lowering_options(),
    )
    .unwrap()
}

fn emit(source: &str, dtype: Dtype) -> String {
    flatppl_stablehlo::emit(
        &model(source),
        Mode::LogDensity,
        &EmitOptions {
            dtype,
            ..Default::default()
        },
    )
    .unwrap()
}

fn evaluates_logit(line: &str) -> bool {
    line.contains("stablehlo.logistic ") || line.contains("stablehlo.exponential ")
}

#[test]
fn fixed_negative_binomial_counts_share_the_shape_normalizer() {
    let source = "k=[8,15]\na=elementof(cartpow(posreals,2))\nr=elementof(posreals)\n\
        inputs=(a,r)\noutputs=logdensityof(NegativeBinomial2.(a,r),k)";
    let guarded = |ir: &str| ir.contains("\"stablehlo.case\"");
    assert!(guarded(&emit(source, Dtype::F64)));
    for fallback in [
        source.replace("[8,15]", "[7,15]"),
        source.replace("NegativeBinomial2.(a,r)", "NegativeBinomial2.(a,9.0)"),
        source.replace("inputs=(a,r)", "inputs=(a,r,k)"),
        source.replace("r=elementof(posreals)", "r=elementof(cartpow(posreals,2))"),
    ] {
        assert!(!guarded(&emit(&fallback, Dtype::F64)));
    }
    assert!(!guarded(&emit(source, Dtype::F32)));
    let gpu = EmitOptions {
        dtype: Dtype::F64,
        target: flatppl_stablehlo::Target::Gpu,
        ..Default::default()
    };
    assert!(!guarded(
        &flatppl_stablehlo::emit(&model(source), Mode::LogDensity, &gpu).unwrap()
    ));
}

#[test]
fn repeated_fixed_designs_gather_only_occupied_bernoulli_logits() {
    let base = "b=elementof(reals)\nx=rowstack([[1,2,1],[2,1,2]])\n\
        y=rowstack([[1,0,1],[1,0,0]])\ninputs=b\n\
        outputs=logdensityof(Bernoulli.(invlogit.(b .* x)),y)";
    for dtype in [Dtype::F32, Dtype::F64] {
        let t = match dtype {
            Dtype::F32 => "f32",
            Dtype::F64 => "f64",
        };
        let extent = |ir: &str, dims: &str| {
            ir.lines()
                .any(|line| evaluates_logit(line) && line.ends_with(&format!("tensor<{dims}x{t}>")))
        };
        assert!(extent(&emit(base, dtype), "2"));
        for source in [
            base.replace("inputs=b", "inputs=(b,x)"),
            base.replace("inputs=b", "inputs=(b,y)"),
            base.replace("[[1,2,1],[2,1,2]]", "[[1,2,3],[4,5,6]]"),
            base.replace("[[1,0,1],[1,0,0]]", "[[1,0,1],[2,0,0]]"),
            base.replace(
                "inputs=b",
                "d=elementof(cartpow(reals,[2,3]))\ninputs=(b,d)",
            )
            .replace("b .* x", "b .* x .+ d"),
        ] {
            assert!(extent(&emit(&source, dtype), "2x3"), "{source}");
        }
        let module = model(base);
        for options in [
            EmitOptions {
                dtype,
                target: flatppl_stablehlo::Target::Gpu,
                ..Default::default()
            },
            EmitOptions {
                dtype,
                sufficient_statistics: false,
                ..Default::default()
            },
        ] {
            let ir = flatppl_stablehlo::emit(&module, Mode::LogDensity, &options).unwrap();
            assert!(extent(&ir, "2x3"));
        }
    }
}

#[test]
fn fixed_integer_scans_feed_counts_only_when_the_proof_succeeds() {
    // Twelve steps keep the fallback scans in a loop on the CPU target.
    let base = "b=elementof(reals)\nx=[1,0,1,0,-1,0,1,0,-1,0,1,0]\n\
        v=scan((a,t)->a+t,7,x)\ninputs=b\n\
        outputs=logdensityof(Bernoulli.(invlogit.(b .* v)),[1,0,1,1,0,0,1,0,1,1,0,0])";
    for dtype in [Dtype::F32, Dtype::F64] {
        let compact = emit(base, dtype);
        assert!(!compact.contains("stablehlo.while"));
        assert!(
            compact
                .lines()
                .any(|s| evaluates_logit(s) && s.contains("<2x"))
        );
        for source in [
            base.replace("inputs=b", "inputs=(b,x)"),
            base.replace("a+t", "a-t"),
            base.replace(
                "x=[1,0,1,0,-1,0,1,0,-1,0,1,0]",
                "x=[1,1,1,1,1,1,1,1,1,1,1,1]",
            ),
            base.replace(
                "outputs=logdensityof(Bernoulli.(invlogit.(b .* v)),[1,0,1,1,0,0,1,0,1,1,0,0])",
                "outputs=b+sum(v)",
            ),
        ] {
            assert!(emit(&source, dtype).contains("stablehlo.while"), "{source}");
        }
    }
    let overflow = base.replace(",7,x", ",2147483646,x");
    assert!(emit(&overflow, Dtype::F32).contains("stablehlo.while"));
    assert!(!emit(&overflow, Dtype::F64).contains("stablehlo.while"));
}

fn returned_constant(ir: &str, dtype: Dtype) -> f64 {
    let returned = ir
        .lines()
        .find_map(|line| line.trim().strip_prefix("return "))
        .unwrap();
    let mut name = returned
        .split_whitespace()
        .next()
        .unwrap()
        .trim_end_matches(',');
    let reduction_prefix = format!("{name} = stablehlo.reduce(");
    if let Some(input) = ir
        .lines()
        .find_map(|line| line.trim().strip_prefix(&reduction_prefix))
    {
        name = input.split_whitespace().next().unwrap();
    }
    let prefix = format!("{name} = stablehlo.constant dense<");
    let literal = ir
        .lines()
        .find_map(|line| line.trim().strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("fixed reduced density must fold to a returned scalar:\n{ir}"));
    let literal = literal.split('>').next().unwrap();
    if let Some(hex) = literal
        .strip_prefix("\"0x")
        .and_then(|x| x.strip_suffix('"'))
    {
        let bytes = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect::<Vec<_>>();
        return match dtype {
            Dtype::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x) as f64)
                .sum(),
            Dtype::F64 => bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|x| f64::from_le_bytes(*x))
                .sum(),
        };
    }
    if let Some(hex) = literal.strip_prefix("0x") {
        return match dtype {
            Dtype::F32 => f32::from_bits(u32::from_str_radix(hex, 16).unwrap()) as f64,
            Dtype::F64 => f64::from_bits(u64::from_str_radix(hex, 16).unwrap()),
        };
    }
    literal.parse().unwrap()
}

fn assert_fixed(distribution: &str, data: &str, count: usize, expected: f64) {
    let source = format!("outputs = logdensityof(iid({distribution}, {count}), {data})");
    for dtype in [Dtype::F32, Dtype::F64] {
        let ir = emit(&source, dtype);
        let actual = returned_constant(&ir, dtype);
        let tolerance = match dtype {
            Dtype::F32 => 2e-6,
            Dtype::F64 => 2e-14,
        };
        assert!(
            (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
            "{distribution}: {actual} != {expected}\n{ir}"
        );
    }
}

#[test]
fn binomial_reduction_keeps_each_batch_trial_count() {
    let source = "score(n,p) = logdensityof(iid(Binomial(n,p),3),[2,3,1])\n\
                  outputs=sum(score.([3,5,7],0.5))";
    // At p = 1/2, each group has 2^(3n) equiprobable outcomes.
    let expected = (9.0_f64 * 500.0 * 5145.0).ln() - 45.0 * std::f64::consts::LN_2;
    for (dtype, eps) in [
        (Dtype::F32, f32::EPSILON as f64),
        (Dtype::F64, f64::EPSILON),
    ] {
        let ir = emit(source, dtype);
        assert!(
            (returned_constant(&ir, dtype) - expected).abs() <= 8.0 * eps * expected.abs(),
            "{ir}"
        );
    }
}

#[test]
fn binomial_reduction_preserves_live_inputs_and_impossible_groups() {
    let source = "p=elementof(unitinterval)\nn=[2,3,5]\nk=[3,3,3]\n\
                  score(n,p)=logdensityof(iid(Binomial(n,p),3),k)\n\
                  inputs=p\noutputs=score.(n,p)";
    // The first group is impossible, but the other two still admit a summary.
    let ir = emit(source, Dtype::F64);
    assert!(!ir.contains("tensor<3x3xf64>"), "{ir}");
    for pair in ["(n,p)", "(k,p)"] {
        let ir = emit(
            &source.replace("inputs=p", &format!("inputs={pair}")),
            Dtype::F64,
        );
        assert!(
            ir.contains("applies stablehlo.add across dimensions = [1]"),
            "{ir}"
        );
    }
}

#[test]
fn binomial_cells_share_singleton_probability_logs() {
    let ir = emit(
        "p=elementof(unitinterval)\nn=[2,4,5]\ninputs=p\n\
         outputs=builtin_logdensityof.(Binomial,broadcast(record,n=n,p=[p]),1)",
        Dtype::F64,
    );
    for op in ["stablehlo.log ", "stablehlo.log_plus_one "] {
        let line = ir.lines().find(|line| line.contains(op)).unwrap();
        assert!(!line.contains("3xf64"), "{line}");
    }
}

#[test]
fn fixed_iid_scores_keep_the_full_normalizing_constants() {
    let log_two_pi = (2.0 * std::f64::consts::PI).ln();
    assert_fixed(
        "Normal(1, 2)",
        "[0.0, 1.0, 2.0]",
        3,
        -3.0 * (2.0_f64.ln() + log_two_pi / 2.0) - 0.25,
    );
    assert_fixed(
        "Gamma(2, 3)",
        "[1.0, 2.0]",
        2,
        4.0 * 3.0_f64.ln() + 2.0_f64.ln() - 9.0,
    );
    assert_fixed("Beta(2, 3)", "[0.25, 0.5]", 2, 2.53125_f64.ln());
    assert_fixed(
        "Exponential(2)",
        "[0.0, 1.0, 2.0]",
        3,
        3.0 * 2.0_f64.ln() - 6.0,
    );
    assert_fixed("Poisson(2)", "[0, 1, 2]", 3, 2.0 * 2.0_f64.ln() - 6.0);
    assert_fixed(
        "Binomial(4, 0.25)",
        "[0, 1, 4]",
        3,
        (4.0 * 0.25_f64.powi(5) * 0.75_f64.powi(7)).ln(),
    );
}

#[test]
fn dirichlet_boundary_keeps_unit_exponents_and_simplex_support() {
    assert_fixed(
        "Dirichlet([1.0,1.0,1.0])",
        "[[0.0,0.25,0.75],[0.5,0.5,0.0]]",
        2,
        2.0 * 2.0_f64.ln(),
    );
    for dtype in [Dtype::F32, Dtype::F64] {
        let source = "outputs=logdensityof(Dirichlet([2.0,3.0]),[0.2,0.2])";
        assert_eq!(
            returned_constant(&emit(source, dtype), dtype),
            f64::NEG_INFINITY
        );
    }
}

#[test]
fn multinomial_zero_counts_and_row_support_keep_counting_density() {
    for dtype in [Dtype::F32, Dtype::F64] {
        for (point, expected) in [
            ("[0,2]", 0.0),
            ("[0,1]", f64::NEG_INFINITY),
            ("[-1,3]", f64::NEG_INFINITY),
        ] {
            let source = format!("outputs=logdensityof(Multinomial(2,[0.0,1.0]),{point})");
            assert_eq!(returned_constant(&emit(&source, dtype), dtype), expected);
        }
    }
}

#[test]
fn unsafe_target_rounding_retains_original_cellwise_scoring() {
    for source in [
        "outputs=logdensityof(iid(Gamma(1,2),2),[1e-50,2e-50])",
        "outputs=logdensityof(iid(Beta(2,1),2),[0.99999999,0.99999998])",
    ] {
        let mut module = flatppl_syntax::parse(source).unwrap();
        flatppl_infer::infer(&mut module);
        let roots = [module.intern("inputs"), module.intern("outputs")];
        let direct = flatppl_determinizer::determinize_with_options(
            &module,
            &Default::default(),
            Some(&roots),
            &flatppl_determinizer::LoweringOptions {
                disable_sufficient_statistics: true,
                ..Default::default()
            },
        )
        .unwrap();
        let direct = flatppl_stablehlo::emit(
            &direct,
            Mode::LogDensity,
            &EmitOptions {
                dtype: Dtype::F32,
                sufficient_statistics: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(emit(source, Dtype::F32), direct);
    }
}

#[test]
fn normal_centered_moments_keep_large_locations() {
    let source = "outputs = logdensityof(iid(Normal(100000008, 4), 3), [100000000.0, 100000008.0, 100000016.0])";
    let expected = -3.0 * (4.0_f64.ln() + 0.5 * (2.0 * std::f64::consts::PI).ln()) - 4.0;
    for dtype in [Dtype::F32, Dtype::F64] {
        let actual = returned_constant(&emit(source, dtype), dtype);
        assert!((actual - expected).abs() < 3e-6);
    }
    let source = "outputs = logdensityof(iid(Normal(1000000000000.0, 2), 3), [1000000000000.25, 1000000000000.5, 1000000000001.0])";
    let expected = -3.0 * (2.0_f64.ln() + 0.5 * (2.0 * std::f64::consts::PI).ln()) - 1.3125 / 8.0;
    assert!((returned_constant(&emit(source, Dtype::F64), Dtype::F64) - expected).abs() < 1e-14);
    let source = "outputs = logdensityof(iid(Normal(100000016.0,10.0),4), [100000000.0,100000008.0,100000016.0,100000024.0])";
    let expected = -4.0 * (10.0_f64.ln() + 0.5 * (2.0 * std::f64::consts::PI).ln()) - 1.92;
    assert!((returned_constant(&emit(source, Dtype::F32), Dtype::F32) - expected).abs() < 2e-6);
    assert_fixed(
        "Normal(0.7,1.3)",
        "[0.17,0.31,1.19,2.73]",
        4,
        -4.0 * (1.3_f64.ln() + 0.5 * (2.0 * std::f64::consts::PI).ln())
            - (0.53_f64.powi(2) + 0.39_f64.powi(2) + 0.49_f64.powi(2) + 2.03_f64.powi(2))
                / (2.0 * 1.3_f64.powi(2)),
    );
}

#[test]
fn integer_normal_observations_keep_subtraction_before_float_conversion() {
    let source = "outputs = logdensityof(iid(Normal(100000001,1),2), [100000000,100000002])";
    let ir = emit(source, Dtype::F32);
    let expected = -(2.0 * std::f64::consts::PI).ln() - 1.0;
    assert!(
        (returned_constant(&ir, Dtype::F32) - expected).abs() < 3e-7,
        "{ir}"
    );
}

#[test]
fn live_data_and_varying_parameters_retain_observation_scoring() {
    let source = "mu = external(reals)\ny = [1.0, 2.0, 3.0]\ninputs = (mu, y)\noutputs = logdensityof(iid(Normal(mu, 1), 3), y)";
    let ir = emit(source, Dtype::F64);
    assert!(
        ir.contains("%arg1: tensor<3xf64>") && ir.contains("stablehlo.reduce"),
        "{ir}"
    );
    let ir = emit(
        "mu = external(reals)\ninputs = mu\noutputs = logdensityof(Normal.([mu, mu + 1, mu + 2], 1), [1.0, 2.0, 3.0])",
        Dtype::F64,
    );
    assert!(
        ir.contains("stablehlo.reduce") && ir.contains("tensor<3xf64>"),
        "{ir}"
    );
}

#[test]
fn reductions_preserve_valid_discrete_endpoints() {
    assert_fixed("Poisson(0)", "[0, 0, 0]", 3, 0.0);
    assert_fixed("Binomial(4, 0)", "[0, 0, 0]", 3, 0.0);
    assert_fixed("Binomial(4, 1)", "[4, 4, 4]", 3, 0.0);
}

#[test]
fn unsupported_data_keeps_the_existing_numerical_and_support_paths() {
    for (distribution, data) in [
        ("Poisson(r)", "[64, 65]"),
        ("Gamma(2, r)", "[0.0, 1.0]"),
        ("Beta(2, r)", "[0.0, 1.0]"),
    ] {
        let ir = emit(
            &format!(
                "r = external(posreals)\ninputs = r\noutputs = logdensityof(iid({distribution}, 2), {data})"
            ),
            Dtype::F64,
        );
        assert!(ir.contains("stablehlo.reduce"), "{distribution}: {ir}");
    }
    let ir = emit(
        "n = external(posintegers)\np = external(unitinterval)\ninputs = (n, p)\noutputs = logdensityof(iid(Binomial(n,p), 2), [1,2])",
        Dtype::F64,
    );
    assert!(ir.contains("stablehlo.reduce"), "{ir}");
    let ir = emit(
        "outputs = logdensityof(iid(Normal(0.0,1e-200),2), [0.0,1e-200])",
        Dtype::F64,
    );
    let expected = -2.0 * 1e-200_f64.ln() - (2.0 * std::f64::consts::PI).ln() - 0.5;
    assert!(
        (returned_constant(&ir, Dtype::F64) - expected).abs() < 2e-12,
        "{ir}"
    );
}

#[test]
fn shared_runtime_parameters_reduce_to_scalar_arithmetic() {
    let source = "mu = external(reals)\nsigma = external(posreals)\ninputs = (mu,sigma)\noutputs = logdensityof(iid(Normal(mu,sigma),3), [0.0,1.0,2.0])";
    let ir = emit(source, Dtype::F64);
    assert!(
        !ir.contains("tensor<3xf64>") && !ir.contains("stablehlo.reduce"),
        "{ir}"
    );
    let ir = emit(
        "sigma = external(posreals)\ninputs = sigma\noutputs = logdensityof(Normal.([0.0,0.0,0.0],sigma), [0.0,1.0,2.0])",
        Dtype::F64,
    );
    assert!(
        !ir.contains("tensor<3xf64>") && !ir.contains("stablehlo.reduce"),
        "{ir}"
    );
    let source = "means = external(cartpow(reals, 2))\nscore(mu) = logdensityof(iid(Normal(mu,2),3), [0.0,1.0,2.0])\ninputs = means\noutputs = score.(means)";
    let ir = emit(source, Dtype::F64);
    assert!(ir.contains("-> tensor<2xf64>"), "{ir}");
    assert!(
        !ir.contains("tensor<2x3xf64>") && !ir.contains("stablehlo.reduce"),
        "{ir}"
    );
}

/// A converted one-bin HistFactory channel scores `hepphys.ContinuedPoisson` at a
/// fixed count. §09 gives it §08 Poisson's log density, so it takes the same
/// reduction: no per-cell reduce, and the fixed point folds to the closed form.
#[test]
fn continued_poisson_takes_the_poisson_reduction() {
    let prefix = "hepphys = standard_module(\"particle-physics\", \"0.1\")\n";
    let one_bin = format!(
        "{prefix}mu = elementof(reals)\nexpected = [20.0 * mu]\n\
         model = functionof(hepphys.ContinuedPoisson.(expected))\n\
         inputs = mu\noutputs = logdensityof(likelihoodof(model, [55.0]), record(mu = mu))\n"
    );
    for dtype in [Dtype::F32, Dtype::F64] {
        let ir = emit(&one_bin, dtype);
        assert!(!ir.contains("stablehlo.reduce"), "{ir}");
    }
    // Non-integer counts are in §09's domain, so they reduce too.
    let fixed = format!(
        "{prefix}outputs = logdensityof(iid(hepphys.ContinuedPoisson(2.0), 3), [0.0, 1.5, 2.0])\n"
    );
    let expected = [0.0_f64, 1.5, 2.0]
        .iter()
        .map(|x| x * 2.0_f64.ln() - 2.0 - libm::lgamma(x + 1.0))
        .sum::<f64>();
    let actual = returned_constant(&emit(&fixed, Dtype::F64), Dtype::F64);
    assert!((actual - expected).abs() < 1e-13, "{actual} vs {expected}");
    // The f32 cancellation bound of the Poisson reduction still applies.
    let large = format!(
        "{prefix}r = external(posreals)\ninputs = r\n\
         outputs = logdensityof(iid(hepphys.ContinuedPoisson(r), 2), [64.0, 65.5])\n"
    );
    assert!(emit(&large, Dtype::F64).contains("stablehlo.reduce"));
}

#[test]
fn binomial_design_preserves_each_trial_coefficient() {
    // At the first logit the two coefficients multiply to 2*6, not choose(6,3).
    let source = "b=elementof(reals)\nx=[1.0,1.0,2.0,2.0]\nn=[2,4,1,3]\ny=[1,2,0,0]\n\
        inputs=b\noutputs=logdensityof(Binomial.(n,invlogit.(b .* x)),y)";
    for dtype in [Dtype::F32, Dtype::F64] {
        let grouped = |src: &str| {
            emit(src, dtype)
                .lines()
                .any(|line| evaluates_logit(line) && line.contains("tensor<2xf"))
        };
        assert!(grouped(source), "{}", emit(source, dtype));
        assert!(!emit(source, dtype).contains("stablehlo.gather"));
        let bad = model(&source.replace("[2,4,1,3]", "[2,4,0,3]"));
        let error = flatppl_stablehlo::emit(
            &bad,
            Mode::LogDensity,
            &EmitOptions {
                dtype,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(error.msg.contains("posintegers"));
        for other in [
            source.replace("inputs=b", "inputs=(b,n)"),
            source.replace("inputs=b", "inputs=(b,y)"),
            source.replace("[1,2,0,0]", "[1,2,2,0]"),
            source.replace("[1.0,1.0,2.0,2.0]", "[1.0,2.0,3.0,4.0]"),
        ] {
            assert!(!grouped(&other), "{other}");
        }
    }
}
