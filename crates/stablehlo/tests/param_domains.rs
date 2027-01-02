//! Distribution parameters outside their declared value sets report status 9.
//! A parameter whose set is known at emit time needs no runtime check.

use flatppl_stablehlo::{Dtype, EmitOptions, Mode, Target};

fn emit_mode(source: &str, sample: bool) -> Result<String, String> {
    let mut module = flatppl_syntax::parse(source).expect("parse");
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let roots = [module.intern("inputs"), module.intern("outputs")];
    let lowered = flatppl_determinizer::determinize_with_options(
        &module,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
        &flatppl_stablehlo::LOWERING_OPTIONS,
    )
    .map_err(|error| format!("{error:?}"))?;
    flatppl_stablehlo::emit(
        &lowered,
        if sample {
            Mode::Sample
        } else {
            Mode::LogDensity
        },
        &EmitOptions {
            restrict_enzyme_compatible: false,
            target: Target::Cpu,
            dtype: Dtype::F32,
            ..Default::default()
        },
    )
    .map_err(|error| error.to_string())
}

fn emit(source: &str) -> String {
    emit_mode(source, false).expect("emit")
}

fn checked(ir: &str) -> bool {
    ir.contains("flatppl.runtime_status") && ir.contains("dense<9>")
}

fn density(params: &str, measure: &str, variate: &str) -> String {
    format!(
        "{params}\nx = elementof({variate})\ninputs = ({inputs}x)\noutputs = logdensityof({measure}, x)\n",
        inputs = params
            .lines()
            .filter_map(|line| line
                .split_once(" = elementof")
                .map(|(name, _)| format!("{name}, ")))
            .collect::<String>()
    )
}

#[test]
fn runtime_scale_reports_status_9() {
    let ir = emit(&density(
        "mu = elementof(reals)\nsigma = elementof(reals)",
        "Normal(mu, sigma)",
        "reals",
    ));
    assert!(checked(&ir), "{ir}");
    assert!(ir.contains("stablehlo.compare LE, %arg1"), "{ir}");
    // NaN propagates, so `mu` over `reals` has no test. The other compare is
    // the density's guard for an infinite variate (§03 "Note on infinities").
    assert_eq!(ir.matches("stablehlo.compare").count(), 2, "{ir}");
    assert_eq!(ir.matches("stablehlo.compare EQ,").count(), 1, "{ir}");
}

#[test]
fn ordered_mass_checks_the_parameters_of_the_integrated_law() {
    for law in ["Normal(0.0, t)", "Exponential(t)"] {
        let ir = emit(&format!(
            "t = elementof(reals)\ninputs = t\noutputs = totalmass(truncate(iid({law}, 3), ordered(3)))"
        ));
        assert!(checked(&ir), "{law}: {ir}");
    }
}

#[test]
fn normalization_checks_for_positive_finite_mass() {
    for law in [
        "truncate(Dirac(1.0), interval(1.5, 2.0))",
        "truncate(Dirac(x), interval(1.5, 2.0))",
        "superpose(weighted(x, Normal(0.0, 1.0)), weighted(x, Normal(1.0, 1.0)))",
        "ksuperpose(Normal, [x, x], [0.0, 1.0], 1.0)",
    ] {
        let ir = emit(&density("", &format!("normalize({law})"), "reals"));
        assert!(checked(&ir), "{law}: {ir}");
    }
    let ir = emit(&density(
        "",
        "normalize(truncate(Categorical([0.0, 0.0, 1.0]), interval(1, 2)))",
        "posintegers",
    ));
    assert!(checked(&ir), "{ir}");
}

#[test]
fn total_mass_checks_weights_even_without_normalization() {
    // At w = -0.5 the sum would still be positive. At w = 0 the law is valid.
    for law in [
        "weighted(w, Normal(0.0, 1.0))",
        "superpose(weighted(w, Normal(0.0, 1.0)), weighted(1.0, Normal(1.0, 1.0)))",
        "superpose(Normal(0.0, 1.0), weighted(w, Normal(1.0, 1.0)))",
    ] {
        let ir = emit(&format!(
            "w = elementof(reals)\ninputs = w\noutputs = totalmass({law})"
        ));
        assert!(checked(&ir), "{law}: {ir}");
        assert!(ir.contains("stablehlo.compare GE, %arg0,"), "{law}: {ir}");
    }
}

#[test]
fn a_positive_total_cannot_hide_a_negative_mixture_weight() {
    // At w = -0.5 the total is still 0.5. Check w itself, allowing zero.
    for (a, b) in [("w", "1.0"), ("1.0", "w")] {
        let law = format!(
            "normalize(superpose(weighted({a}, Normal(0.0, 1.0)), weighted({b}, Normal(1.0, 1.0))))"
        );
        let ir = emit(&density("w = elementof(reals)", &law, "reals"));
        assert!(checked(&ir), "{law}: {ir}");
        assert!(ir.contains("stablehlo.compare GE, %arg0,"), "{law}: {ir}");
    }
}

#[test]
fn unit_mass_of_a_normalized_law_requires_a_nonempty_cut() {
    let ir = emit(
        "x = elementof(reals)\ninputs = x\noutputs = totalmass(normalize(truncate(Dirac(x), interval(1.5, 2.0))))",
    );
    assert!(checked(&ir), "{ir}");
}

#[test]
fn disjoint_supports_cannot_normalize() {
    for law in [
        "truncate(Uniform(interval(0.0, 1.0)), interval(2.0, 3.0))",
        "truncate(Exponential(2.0), interval(-1.0, 0.0))",
        "truncate(Normal(0.0, 1.0), interval(1.0, 1.0))",
    ] {
        let query = density("", &format!("normalize({law})"), "reals");
        let refusal = emit_mode(&query, false).unwrap_err();
        assert!(refusal.contains("nonzero total mass"), "{law}: {refusal}");
    }
}

#[test]
fn positive_constant_masses_need_no_runtime_check() {
    for law in [
        "weighted(2.0, Normal(0.0, 1.0))",
        "truncate(Uniform(interval(0.0, 1.0)), interval(0.0, 0.5))",
        "superpose(weighted(2.0, Normal(0.0, 1.0)), weighted(3.0, Normal(1.0, 1.0)))",
        "ksuperpose(Normal, [2.0, 3.0], [0.0, 1.0], 1.0)",
    ] {
        let ir = emit(&density("", &format!("normalize({law})"), "reals"));
        assert!(!ir.contains("flatppl.runtime_status"), "{law}: {ir}");
    }
}

#[test]
fn zero_mass_and_authored_nan_are_not_parameter_errors() {
    for expr in [
        "totalmass(truncate(Dirac(x), interval(1.5, 2.0)))",
        "ifelse(isfinite(x), x, 0.0 / 0.0)",
    ] {
        let ir = emit(&format!(
            "x = elementof(reals)\ninputs = x\noutputs = {expr}"
        ));
        assert!(!checked(&ir), "{expr}: {ir}");
    }
}

#[test]
fn a_declared_input_set_is_still_checked() {
    let ir = emit(&density(
        "sigma = elementof(posreals)",
        "Normal(0.0, sigma)",
        "reals",
    ));
    assert!(checked(&ir), "{ir}");
}

#[test]
fn constants_inside_their_sets_need_no_check() {
    let ir = emit(&density("", "Normal(0.0, 2.0)", "reals"));
    assert!(!ir.contains("flatppl.runtime_status"), "{ir}");
    let ir = emit(&density("", "Dirichlet([1.0, 2.0, 3.0])", "stdsimplex(3)"));
    assert!(!ir.contains("flatppl.runtime_status"), "{ir}");
    let ir = emit(&density(
        "",
        "MvNormal([0.0, 0.0], rowstack([[2.0, 1.0], [1.0, 2.0]]))",
        "cartpow(reals, 2)",
    ));
    assert!(!ir.contains("flatppl.runtime_status"), "{ir}");
}

#[test]
fn constants_outside_their_sets_refuse() {
    let source = density("", "Dirichlet([1.0, -1.0])", "stdsimplex(2)");
    let error = emit_mode(&source, false).unwrap_err();
    assert!(error.contains("`Dirichlet`'s `alpha`"), "{error}");
    let source = density("", "Categorical([0.5, 0.6])", "posintegers");
    let error = emit_mode(&source, false).unwrap_err();
    assert!(error.contains("stdsimplex(n)"), "{error}");
    let source = density(
        "",
        "MvNormal([0.0, 0.0], rowstack([[1.0, 2.0], [2.0, 1.0]]))",
        "cartpow(reals, 2)",
    );
    let error = emit_mode(&source, false).unwrap_err();
    assert!(error.contains("positive definite"), "{error}");
}

#[test]
fn transforms_that_guarantee_the_set_elide_the_check() {
    let cases = [
        ("a = elementof(reals)", "Exponential(exp(a))", "reals"),
        ("a = elementof(reals)", "Bernoulli(invlogit(a))", "integers"),
        (
            "a = elementof(reals)",
            "Gamma(abs(a) + 1.0, exp(a))",
            "reals",
        ),
        (
            "v = elementof(cartpow(reals, 3))",
            "Categorical(softmax(v))",
            "posintegers",
        ),
        (
            "v = elementof(cartpow(reals, 3))",
            "Dirichlet(exp.(v))",
            "stdsimplex(3)",
        ),
    ];
    for (params, measure, variate) in cases {
        let ir = emit(&density(params, measure, variate));
        // `abs(a) + 1.0` has no §07 result set, so only the shape keeps a test.
        if measure.starts_with("Gamma") {
            assert_eq!(
                ir.matches("stablehlo.compare LE").count(),
                1,
                "{measure}: {ir}"
            );
            continue;
        }
        assert!(!ir.contains("flatppl.runtime_status"), "{measure}: {ir}");
    }
}

#[test]
fn every_scalar_set_has_a_runtime_test() {
    let cases = [
        (
            "p = elementof(reals)",
            "Bernoulli(p)",
            "integers",
            ["LT", "GT"].as_slice(),
        ),
        (
            "r = elementof(reals)",
            "Poisson(r)",
            "integers",
            ["LT"].as_slice(),
        ),
        (
            "n = elementof(integers)\np = elementof(reals)",
            "Binomial(n, p)",
            "integers",
            ["LT", "GT"].as_slice(),
        ),
    ];
    for (params, measure, variate, directions) in cases {
        let ir = emit(&density(params, measure, variate));
        assert!(checked(&ir), "{measure}: {ir}");
        for direction in directions {
            assert!(
                ir.contains(&format!("stablehlo.compare {direction}")),
                "{measure} lacks {direction}: {ir}"
            );
        }
    }
}

#[test]
fn a_vector_parameter_is_checked_per_element() {
    let ir = emit(&density(
        "alpha = elementof(cartpow(reals, 3))",
        "Dirichlet(alpha)",
        "stdsimplex(3)",
    ));
    assert!(checked(&ir), "{ir}");
    // The vector reduces to its minimum, which stays in the surrounding fusion.
    assert!(
        ir.contains("stablehlo.reduce(%arg0 init: %0) applies stablehlo.minimum"),
        "{ir}"
    );
    assert!(!ir.contains("applies stablehlo.or"), "{ir}");
}

#[test]
fn promoted_probabilities_replace_the_softmax_including_singleton_batches() {
    for (p, score) in [
        ("softmax(q)", "logdensityof(Categorical(p), 2)"),
        ("[softmax(q)]", "logdensityof(Categorical0.(p), [1])"),
        ("softmax(q)", "logdensityof(Multinomial(1, p), [0, 1, 0])"),
    ] {
        let ir = emit(&format!(
            "q = [0.0, -120.0, -2.0]\np = {p}\ninputs = (q, p)\noutputs = {score}\n"
        ));
        assert!(checked(&ir), "{ir}");
        assert!(!ir.contains("stablehlo.exponential"), "{ir}");
    }
}

#[test]
fn a_runtime_simplex_checks_cells_and_total() {
    let ir = emit(&density(
        "p = elementof(cartpow(reals, 3))",
        "Categorical(p)",
        "posintegers",
    ));
    assert!(checked(&ir), "{ir}");
    // The total and the negative cells come from one reduction of `[p, p - |p|]`.
    assert!(
        ir.contains("(tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>"),
        "{ir}"
    );
    assert!(!ir.contains("applies stablehlo.minimum"), "{ir}");
    // The f32 allowance for three cells, 8 * 3 * 2^-23.
    assert!(ir.contains("dense<0.00000286102294921875>"), "{ir}");
    // One status merge covers the cells and the total.
    assert_eq!(ir.matches("dense<9>").count(), 1, "{ir}");
}

#[test]
fn gathered_categorical_rows_check_and_score_the_source_rows() {
    for index in ["idx", "[3, 1, 2, 3, 1]"] {
        let ir = emit(&format!(
            "rows = elementof(cartpow(cartpow(reals, 3), 4))\n\
             idx = elementof(cartpow(integers, 5))\n\
             w = elementof(cartpow(integers, 5))\n\
             inputs = (rows, idx, w)\n\
             outputs = logdensityof(Categorical.(rows[{index}]), w)\n"
        ));
        assert!(checked(&ir), "{index}: {ir}");
        // Each observation gathers one cell and two row statistics, never a whole row.
        assert!(!ir.contains("tensor<5x3x"), "{index}: {ir}");
        assert!(
            ir.contains("(tensor<4x3xf32>, tensor<f32>) -> tensor<4xf32>"),
            "{index}: {ir}"
        );
        assert!(ir.contains("tensor<12xf32>"), "{index}: {ir}");
        assert_eq!(ir.matches("dense<9>").count(), 1, "{index}: {ir}");
    }
}

#[test]
fn a_runtime_covariance_reuses_its_cholesky_factor() {
    let ir = emit(&density(
        "cov = elementof(cartpow(reals, [2, 2]))",
        "MvNormal([0.0, 0.0], cov)",
        "cartpow(reals, 2)",
    ));
    assert!(checked(&ir), "{ir}");
    assert_eq!(ir.matches("stablehlo.cholesky").count(), 1, "{ir}");
}

#[test]
fn wishart_checks_degrees_of_freedom_and_scale_across_lanes() {
    for ctor in ["Wishart", "InverseWishart"] {
        let sample = |law: &str| {
            emit_mode(
                &format!("s=external(integers)\ninputs=s\noutputs=rand({law},rnginit(s))"),
                true,
            )
        };
        let ir = sample(&format!("{ctor}(2.0,rowstack([[1.,0.],[0.,1.]]))")).unwrap();
        // The f32 RNG also emits unsigned vector constants with value 9.
        assert!(!ir.contains("dense<9> : tensor<i32>"));
        let bad = sample(&format!("{ctor}(1.5,eye(2))")).unwrap_err();
        assert!(bad.contains("nu >= 2"), "{bad}");
        for scale in ["rowstack([[1.,2.],[2.,1.]])", "rowstack([[1.,5.],[0.,1.]])"] {
            let bad = sample(&format!("{ctor}(3.0,{scale})")).unwrap_err();
            assert!(bad.contains("positive definite"), "{bad}");
        }
        for nu in ["[3.0,1.5]", "[1.5,3.0]"] {
            let ir = sample(&format!("{ctor}.({nu},[eye(2),eye(2)])")).unwrap();
            assert!(ir.contains("dense<9> : tensor<i32>"));
            assert!(ir.contains("compare GE") && ir.contains("tensor<2xi1>"));
        }
    }
}

#[test]
fn a_sampler_checks_its_parameters() {
    let source = "sigma = external(reals)\nvalue, state = rand(Normal(0.0, sigma), rnginit(23))\n\
        inputs = sigma\noutputs = (value, state)\n";
    let ir = emit_mode(source, true).expect("emit");
    assert!(checked(&ir), "{ir}");
}

#[test]
fn sampled_ksuperpose_weights_keep_status_7() {
    // The user wrote weights, not the Categorical `p` they normalize into, so a
    // negative weight must report status 7. The first recorded error wins, so
    // the status-7 check must come before the status-9 check of `p`.
    let source = "w = external(cartpow(reals, 2))\ninputs = w\noutputs = \
        rand(normalize(ksuperpose(Normal, w, mu = [-3.0, 3.0], sigma = 1.0)), rnginit(0))\n";
    let ir = emit_mode(source, true).expect("emit");
    let seven = ir
        .find("constant dense<7> : tensor<i32>")
        .expect("status 7");
    let nine = ir
        .find("constant dense<9> : tensor<i32>")
        .expect("status 9");
    assert!(seven < nine, "{ir}");
}

#[test]
fn fixed_data_summaries_check_their_parameters() {
    let source = "sigma = external(reals)\n\
        inputs = sigma\noutputs = logdensityof(iid(Normal(0.0, sigma), 3), [1.0, 2.0, 4.0])";
    let ir = emit(source);
    assert!(checked(&ir), "{ir}");
}

#[test]
fn unchecked_emission_keeps_the_static_checks_only() {
    let source = density("sigma = elementof(reals)", "Normal(0.0, sigma)", "reals");
    let mut module = flatppl_syntax::parse(&source).expect("parse");
    assert!(flatppl_infer::infer(&mut module).is_empty());
    let roots = [module.intern("inputs"), module.intern("outputs")];
    let lowered = flatppl_determinizer::determinize_with_options(
        &module,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
        &flatppl_stablehlo::LOWERING_OPTIONS,
    )
    .expect("determinize");
    let options = EmitOptions {
        restrict_enzyme_compatible: false,
        check_parameters: false,
        ..Default::default()
    };
    let ir = flatppl_stablehlo::emit(&lowered, Mode::LogDensity, &options).expect("emit");
    assert!(!ir.contains("flatppl.runtime_status"), "{ir}");
    let source = density("", "Dirichlet([1.0, -1.0])", "stdsimplex(2)");
    let mut module = flatppl_syntax::parse(&source).expect("parse");
    assert!(flatppl_infer::infer(&mut module).is_empty());
    let roots = [module.intern("inputs"), module.intern("outputs")];
    let lowered = flatppl_determinizer::determinize_with_options(
        &module,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
        &flatppl_stablehlo::LOWERING_OPTIONS,
    )
    .expect("determinize");
    assert!(flatppl_stablehlo::emit(&lowered, Mode::LogDensity, &options).is_err());
}
