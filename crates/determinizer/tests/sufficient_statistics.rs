use flatppl_core::{Module, Node, RefNs};
use flatppl_determinizer::{LoweringOptions, determinize_with_options, prepare_likelihood};

fn prepare_unpacked(module: &Module, data: &[String]) -> flatppl_determinizer::PreparedLikelihood {
    flatppl_determinizer::prepare_likelihood_with_options(
        module,
        data,
        &flatppl_determinizer::PreparationOptions {
            pack_summaries: false,
        },
        None,
    )
    .unwrap()
}

/// Determinize with the reductions on, or off for a later preparation. The
/// lowered stage stays off: these tests compare the reductions alone, and
/// `tests/lowered_stage.rs` covers the stage.
fn lower(source: &str, enabled: bool) -> Module {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let errors = flatppl_infer::infer(&mut module);
    assert!(
        !errors
            .iter()
            .any(|d| d.severity == flatppl_infer::Severity::Error),
        "{errors:?}"
    );
    let roots = [module.intern("inputs"), module.intern("outputs")];
    determinize_with_options(
        &module,
        &Default::default(),
        Some(&roots),
        &LoweringOptions {
            disable_sufficient_statistics: !enabled,
            disable_lowered_stage: true,
            ..Default::default()
        },
    )
    .unwrap()
}

fn summary_count(module: &Module) -> usize {
    module
        .bindings()
        .filter(|(_, b)| module.resolve(b.name).starts_with("__likelihood_summary_"))
        .count()
}

fn inputs(module: &Module) -> Vec<String> {
    let binding = module
        .bindings()
        .find(|(_, b)| module.resolve(b.name) == "inputs")
        .unwrap()
        .1;
    let values = match module.node(binding.rhs) {
        Node::Call(c) => c.args.to_vec(),
        _ => vec![binding.rhs],
    };
    values
        .iter()
        .map(|id| match module.node(*id) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => module.resolve(r.name).to_string(),
            node => panic!("{node:?}"),
        })
        .collect()
}

#[test]
fn preparation_preserves_the_failing_node_and_reason() {
    let query = lower("x=elementof(reals)\ninputs=x\noutputs=x", false);
    let report = &mut flatppl_determinizer::ReductionReport::default();
    let shared = flatppl_model_analysis::prepare_likelihood(&query, &[]).unwrap_err();
    let legacy =
        flatppl_determinizer::prepare_likelihood_with_report(&query, &[], report).unwrap_err();
    assert_eq!(legacy.node, shared.node);
    assert_eq!(legacy.construct, "prepare_likelihood");
    assert_eq!(
        legacy.reason,
        "no supported sufficient-statistic likelihood factor"
    );
    assert_eq!(legacy.reason, shared.reason);
}

#[test]
fn family_reductions_are_portable_and_the_switch_preserves_the_query_abi() {
    // Each distinct family rule must produce ordinary, serializable FlatPDL.
    // Values and gradients have independent execution oracles outside this crate.
    for (law, data) in [
        ("Normal(a,b)", "[-0.5,0.2,1.25]"),
        ("LogNormal(a,b)", "[0.1,1.0,2.0]"),
        ("Gamma(a,b)", "[0.1,1.0,2.0]"),
        ("InverseGamma(a,b)", "[0.1,1.0,2.0]"),
        ("ChiSquared(a)", "[0.1,1.0,2.0]"),
        ("Pareto(a,b)", "[0.1,1.0,2.0]"),
        ("Weibull(2.0,b)", "[0.1,1.0,2.0]"),
        ("NegativeBinomial(2.0,b)", "[0,1,3]"),
        ("NegativeBinomial2(a,2.0)", "[0,1,3]"),
        ("NegativeBinomial(1e8,b)", "[0,1,3]"),
        ("NegativeBinomial2(a,1e8)", "[0,1,3]"),
        ("Beta(a,b)", "[0.1,0.4,0.8]"),
        ("Exponential(a)", "[0.0,0.2,3.0]"),
        ("Poisson(a)", "[0,2,3]"),
        ("Binomial(6,a)", "[0,2,6]"),
        ("Bernoulli(a)", "[true,false,true]"),
        ("Bernoulli(a)", "[0.0,0.5,1.0]"),
        ("Categorical([a,1.0-a])", "[1,1,2]"),
        ("Categorical0([a,1.0-a])", "[0.0,0.5,1.0]"),
        ("Geometric(a)", "[0,1,3]"),
        ("Uniform(interval(a,b))", "[0.1,0.2,0.3]"),
    ] {
        let source = format!(
            "a=elementof(reals)\nb=elementof(reals)\ny={data}\ninputs=(a,b)\noutputs=logdensityof(iid({law},3),y)"
        );
        let mut reduced = lower(&source, true);
        assert!(
            summary_count(&reduced) > 0,
            "{law}: {}",
            flatppl_syntax::print(&reduced)
        );
        assert_eq!(inputs(&reduced), ["a", "b"]);
        let output = reduced
            .bindings()
            .find(|(_, b)| reduced.resolve(b.name) == "outputs")
            .unwrap()
            .1
            .rhs;
        assert_eq!(
            reduced.type_of(output),
            Some(&flatppl_core::Type::Scalar(flatppl_core::ScalarType::Real)),
            "{law}"
        );
        assert_eq!(summary_count(&lower(&source, false)), 0);
        assert_eq!(flatppl_determinizer::sufficient_statistics(&mut reduced), 0);
        let serialized = flatppl_flatpir::try_write(&reduced).unwrap();
        let mut roundtrip = flatppl_flatpir::read(&serialized).unwrap();
        flatppl_infer::infer(&mut roundtrip);
        assert!(
            flatppl_determinizer::is_flatpdl(&roundtrip).is_ok(),
            "{law}"
        );
        let mut surface = flatppl_syntax::parse(&flatppl_syntax::print(&reduced)).unwrap();
        flatppl_infer::infer(&mut surface);
        assert!(flatppl_determinizer::is_flatpdl(&surface).is_ok(), "{law}");
    }
}

#[test]
fn repeated_pointwise_scores_count_whole_rows() {
    let rows = "x=[0.0,1.0,1.0,0.0,1.0,0.0,1.0,1.0,0.0,0.0,0.0,0.0]\n\
                y=[3.0,2.0,2.0,3.0,2.0,3.0,2.0,2.0,2.0,2.0,2.0,2.0]\n\
                a=elementof(reals)\ninputs=a";
    for (expr, counts) in [
        ("exp.((-exp(a)) .* x)", "[7.0, 5.0]"),
        ("abs.(tanh.(a .* x .- y)) .^ 2", "[3.0, 5.0, 4.0]"),
    ] {
        let source = format!("{rows}\nv={expr}\ns=sum(v)\noutputs=1.0 - s");
        let mut m = lower(&source, false);
        assert_eq!(
            flatppl_determinizer::sufficient_statistics(&mut m),
            1,
            "{source}"
        );
        let text = flatppl_syntax::print(&m);
        assert!(text.contains(counts), "{text}");
        assert_eq!(flatppl_determinizer::sufficient_statistics(&mut m), 0);
    }
}

#[test]
fn repeated_matrix_rows_keep_the_whole_predictor_together() {
    let rows = ["[1.0,2.0]", "[1.0,3.0]", "[1.0,2.0]"].repeat(4);
    let flat = rows.join(",").replace(['[', ']'], "");
    let first = ["1.0"; 12].join(",");
    let second = ["2.0", "3.0", "2.0"].repeat(4).join(",");
    let offset = ["1.0", "1.0", "2.0"].repeat(4).join(",");
    for matrix in [
        format!("rowstack([{}])", rows.join(",")),
        format!("colstack([[{first}],[{second}]])"),
        format!("array([{flat}],[12,2],[1,2])"),
        format!("array([{first},{second}],[12,2],[2,1])"),
    ] {
        let source =
            format!("X={matrix}\nb=elementof(cartpow(reals,2))\na=[{offset}]\ninputs=b\noutputs=");
        for (expr, counts) in [
            ("sum(exp.(X*b))", "[8.0, 4.0]"),
            ("sum(invlogit.(X*b .+ a))", "[4.0, 4.0, 4.0]"),
            ("sum(softplus.(X*b + a))", "[4.0, 4.0, 4.0]"),
        ] {
            let query = format!("{source}{expr}");
            let mut m = lower(&query, false);
            assert_eq!(
                flatppl_determinizer::sufficient_statistics(&mut m),
                1,
                "{query}"
            );
            let text = flatppl_syntax::print(&m);
            assert!(text.contains(counts), "{text}");
            assert_eq!(flatppl_determinizer::sufficient_statistics(&mut m), 0);
            let mut live = lower(&query.replace("inputs=b", "inputs=(b,X)"), false);
            assert_eq!(flatppl_determinizer::sufficient_statistics(&mut live), 0);
        }
    }
    // Distinct double-precision rows can round to the same f32 values.
    let rows = ["[1.0,2.0]", "[1.0,2.00000001]"].repeat(4).join(",");
    let query = format!(
        "data=record(X=rowstack([{rows}]))\nb=elementof(cartpow(reals,2))\ninputs=b\noutputs=sum(exp.(data.X*b))"
    );
    let text = flatppl_syntax::print(&lower(&query, true));
    assert!(text.contains("[4.0, 4.0]"), "{text}");
    for ordinary in [
        query.replace("inputs=b", "inputs=(b,data)"),
        query.replace("2.00000001", "1e38"),
    ] {
        let mut m = lower(&ordinary, false);
        assert_eq!(flatppl_determinizer::sufficient_statistics(&mut m), 0);
    }
}

#[test]
fn repeated_scores_respect_other_readers_and_live_columns() {
    let source = "x=[0.0,1.0,1.0,0.0,1.0,0.0,1.0,1.0]\n\
                  a=elementof(reals)\nv=exp.(a .* x)\ns=sum(v)";
    for (inputs, outputs) in [
        ("(a,x)", "s"),
        ("a", "(v,s)"),
        ("a", "s + v[1]"),
        ("a", "s > 1.0"),
        ("a", "s - abs(s)"),
        ("a", "sum(tanh.(a .* x))"),
        (
            "a",
            "sum(exp.(a .* [1e38,-1e38,1e38,-1e38,1e38,-1e38,1e38,-1e38]))",
        ),
    ] {
        let query = format!("{source}\ninputs={inputs}\noutputs={outputs}");
        let mut m = lower(&query, false);
        assert_eq!(
            flatppl_determinizer::sufficient_statistics(&mut m),
            0,
            "{query}"
        );
    }
}

#[test]
fn promoted_group_indices_and_circular_points_never_become_static_guards() {
    for source in [
        "mu=elementof(cartpow(reals,2))\ng=[1,2,1,2]\ny=[1.0,2.0,3.0,4.0]\ninputs=(mu,g)\noutputs=logdensityof(Normal.(mu[g],1.0),y)",
        "mu=0.3\nk=2.0\ny=[0.1,0.2,0.4]\ninputs=(mu,k)\noutputs=logdensityof(iid(VonMises(mu,k),3),y)",
        "p=elementof(cartpow(reals,3))\ng=external(cartpow(integers,5))\ny=external(cartpow(booleans,5))\ninputs=(p,g,y)\noutputs=logdensityof(Bernoulli.(p[g]),y)",
    ] {
        assert_eq!(
            flatppl_flatpir::write(&lower(source, true)),
            flatppl_flatpir::write(&lower(source, false))
        );
    }
}

#[test]
fn runtime_predictor_guards_keep_unsafe_adjoints_and_nonpointwise_values_ordinary() {
    for (set, expression, extra_inputs) in [
        ("interval(-87,-86)", "invlogit.(a[g])", ""),
        ("interval(-100,-99)", "invlogit.(a[g])", ""),
        ("interval(-1,1)", "invlogit.(a[g] .+ a[h])", ""),
        ("interval(-1,1)", "invlogit.(a[g] .+ get0(a,g))", ""),
        ("interval(-1,1)", "softmax(a[g])", ""),
        ("interval(-1,1)", "q", ",q"),
    ] {
        let source = format!(
            "a=elementof(cartpow({set},3))\ng=external(cartpow(integers,8))\nh=external(cartpow(integers,8))\ny=external(cartpow(booleans,8))\nq=invlogit.(a[g])\ninputs=(a,g,h,y{extra_inputs})\noutputs=logdensityof(Bernoulli.({expression}),y)"
        );
        let raw = lower(&source, false);
        assert!(prepare_likelihood(&raw, &["g".into(), "h".into(), "y".into()]).is_err());
        assert_eq!(
            flatppl_flatpir::write(&raw),
            flatppl_flatpir::write(&lower(&source, true))
        );
    }
    for expression in ["1e38 .* exp.(a[g])", "1e38 .* invlogit.(a[g])"] {
        let source = format!(
            "a=elementof(cartpow(interval(-100,-99),3))\ng=external(cartpow(integers,8))\ny=external(cartpow(integers,8))\ninputs=(a,g,y)\noutputs=logdensityof(Poisson.({expression}),y)"
        );
        assert!(prepare_likelihood(&lower(&source, false), &["g".into(), "y".into()]).is_err());
    }
    let quotient = "a=elementof(cartpow(interval(1e37,1e37),2))\nb=elementof(interval(1e10,1e10))\ng=external(cartpow(integers,64))\ny=external(cartpow(interval(1,1),64))\ninputs=(a,b,g,y)\noutputs=logdensityof(Exponential.(a[g] ./ b),y)";
    assert!(prepare_likelihood(&lower(quotient, false), &["g".into(), "y".into()]).is_err());
    let mut deep = "a=elementof(cartpow(interval(-1,1),3))\ng=external(cartpow(integers,8))\ny=external(cartpow(booleans,8))\nt0=a[g]\n".to_owned();
    for index in 1..=80 {
        deep.push_str(&format!("t{index}=invlogit.(t{})\n", index - 1));
    }
    deep.push_str("inputs=(a,g,y)\noutputs=logdensityof(Bernoulli.(t80),y)");
    assert!(prepare_likelihood(&lower(&deep, false), &["g".into(), "y".into()]).is_err());
}

#[test]
fn runtime_predictors_reuse_family_buffers_and_keep_scoring_parameters_live() {
    for (law, event, buffers) in [
        ("Bernoulli.(invlogit.(a[g] .+ b))", "booleans", 1),
        ("Binomial.(6,invlogit.(a[g] .+ b))", "integers", 1),
        ("Poisson.(exp.(a[g] .+ b))", "integers", 4),
        ("Geometric.(invlogit.(a[g] .+ b))", "integers", 3),
        ("Exponential.(exp.(a[g] .+ b))", "interval(.1,10)", 2),
        ("Gamma.(exp.(a[g]),exp.(a[g] .+ b))", "interval(.1,10)", 2),
        ("Beta.(exp.(a[g]),exp.(a[g] .+ b))", "interval(.1,.9)", 2),
        ("Normal.(exp.(a[g] .+ b),1.0)", "interval(-10,10)", 3),
    ] {
        let source = format!(
            "a=elementof(cartpow(interval(-1,1),3))\nb=elementof(interval(-1,1))\ng=external(cartpow(integers,8))\ny=external(cartpow({event},8))\ninputs=(a,b,g,y)\noutputs=logdensityof({law},y)"
        );
        let prepared = prepare_unpacked(&lower(&source, false), &["g".into(), "y".into()]);
        assert_eq!(prepared.summaries.len(), buffers, "{law}");
        assert_eq!(&inputs(&prepared.score)[..2], ["a", "b"]);
        assert!(
            !inputs(&prepared.score)
                .iter()
                .any(|name| name == "g" || name == "y")
        );
        for module in [&prepared.preparation, &prepared.score] {
            let mut surface = flatppl_syntax::parse(&flatppl_syntax::print(module)).unwrap();
            let errors = flatppl_infer::infer(&mut surface);
            assert!(
                !errors
                    .iter()
                    .any(|d| d.severity == flatppl_infer::Severity::Error),
                "{law}: {errors:?}"
            );
            assert!(flatppl_determinizer::is_flatpdl(&surface).is_ok());
        }
    }
}

#[test]
fn runtime_positive_families_prepare_portable_empty_group_statistics() {
    for (law, event) in [
        ("Exponential.(a[g])", "interval(0,10)"),
        ("Gamma.(a[g],b[g])", "interval(.01,10)"),
        ("Beta.(a[g],b[g])", "interval(.01,.99)"),
    ] {
        let source = format!(
            "a=elementof(cartpow(interval(.1,8),6))\nb=elementof(cartpow(interval(.1,8),6))\ng=external(cartpow(integers,4))\ny=external(cartpow({event},4))\ninputs=(a,b,g,y)\noutputs=logdensityof({law},y)"
        );
        let raw = lower(&source, false);
        let prepared = prepare_unpacked(&raw, &["g".into(), "y".into()]);
        assert!(
            !inputs(&prepared.score)
                .iter()
                .any(|name| name == "y" || name == "g")
        );
        for module in [&prepared.preparation, &prepared.score] {
            let mut printed = flatppl_syntax::parse(&flatppl_syntax::print(module)).unwrap();
            let errors = flatppl_infer::infer(&mut printed);
            assert!(
                !errors
                    .iter()
                    .any(|d| d.severity == flatppl_infer::Severity::Error),
                "{law}: {errors:?}"
            );
            assert!(flatppl_determinizer::is_flatpdl(&printed).is_ok());
            assert!(flatppl_flatpir::read(&flatppl_flatpir::try_write(module).unwrap()).is_ok());
        }
        assert_eq!(
            flatppl_flatpir::write(&raw),
            flatppl_flatpir::write(&lower(&source, true))
        );
    }
}

#[test]
fn runtime_positive_ranges_and_partition_identity_preserve_ordinary_fallbacks() {
    for (family, parameter, event, second, groups, count) in [
        ("Gamma", "interval(.1,65)", "interval(.01,10)", "g", 3, 4),
        ("Beta", "interval(.1,65)", "interval(.01,.99)", "g", 3, 4),
        ("Gamma", "interval(.1,8)", "interval(0,10)", "g", 3, 4),
        ("Beta", "interval(.1,8)", "unitinterval", "g", 3, 4),
        ("Gamma", "interval(.1,8)", "interval(.01,10)", "h", 3, 4),
        ("Gamma", "reals", "interval(.01,10)", "g", 3, 4),
        ("Gamma", "interval(.1,8)", "interval(.01,10)", "g", 65, 4),
        (
            "Gamma",
            "interval(.1,8)",
            "interval(.01,10)",
            "g",
            64,
            2097153,
        ),
    ] {
        let source = format!(
            "a=elementof(cartpow({parameter},{groups}))\nb=elementof(cartpow(interval(.1,8),{groups}))\ng=external(cartpow(integers,{count}))\nh=external(cartpow(integers,{count}))\ny=external(cartpow({event},{count}))\ninputs=(a,b,g,h,y)\noutputs=logdensityof({family}.(a[g],b[{second}]),y)"
        );
        let raw = lower(&source, false);
        assert!(prepare_likelihood(&raw, &["g".into(), "h".into(), "y".into()]).is_err());
        assert_eq!(
            flatppl_flatpir::write(&raw),
            flatppl_flatpir::write(&lower(&source, true))
        );
    }
}

#[test]
fn runtime_count_moments_keep_integer_centers_and_boundary_fallbacks() {
    for (family, parameter) in [
        ("Poisson", "interval(.1,1e20)"),
        ("Geometric", "interval(.01,.99)"),
    ] {
        let source = format!(
            "p=elementof(cartpow({parameter},6))\ng=external(cartpow(integers,4))\ny=external(cartpow(integers,4))\ninputs=(p,g,y)\noutputs=logdensityof({family}.(p[g]),y)"
        );
        let prepared = prepare_unpacked(&lower(&source, false), &["g".into(), "y".into()]);
        assert!(
            !inputs(&prepared.score)
                .iter()
                .any(|name| name == "g" || name == "y")
        );
        for module in [&prepared.preparation, &prepared.score] {
            let mut printed = flatppl_syntax::parse(&flatppl_syntax::print(module)).unwrap();
            let errors = flatppl_infer::infer(&mut printed);
            assert!(
                !errors
                    .iter()
                    .any(|d| d.severity == flatppl_infer::Severity::Error),
                "{family}: {errors:?}"
            );
            assert!(flatppl_determinizer::is_flatpdl(&printed).is_ok());
        }
    }
    for (family, parameter) in [("Poisson", "interval(0,10)"), ("Geometric", "unitinterval")] {
        let source = format!(
            "p=elementof(cartpow({parameter},3))\ng=external(cartpow(integers,4))\ny=external(cartpow(integers,4))\ninputs=(p,g,y)\noutputs=logdensityof({family}.(p[g]),y)"
        );
        assert!(prepare_likelihood(&lower(&source, false), &["g".into(), "y".into()]).is_err());
    }
}

#[test]
fn runtime_binomial_histograms_keep_endpoints_and_invalid_outcomes_native() {
    let source = "p=elementof(cartpow(unitinterval,3))\ng=external(cartpow(integers,4))\ny=external(cartpow(integers,4))\ninputs=(p,g,y)\noutputs=logdensityof(Binomial.(6,p[g]),y)";
    let prepared = prepare_unpacked(&lower(source, false), &["g".into(), "y".into()]);
    assert_eq!(prepared.summaries.len(), 1);
    assert_eq!(inputs(&prepared.score).len(), 2);
    for module in [&prepared.preparation, &prepared.score] {
        let mut printed = flatppl_syntax::parse(&flatppl_syntax::print(module)).unwrap();
        let errors = flatppl_infer::infer(&mut printed);
        assert!(
            !errors
                .iter()
                .any(|d| d.severity == flatppl_infer::Severity::Error),
            "{errors:?}"
        );
        assert!(flatppl_determinizer::is_flatpdl(&printed).is_ok());
    }
}

#[test]
fn runtime_group_count_cache_tracks_extents_and_index_origins() {
    for (groups, second, buffers) in [(3, "q[g]", 1), (2, "q[g]", 2), (3, "get0(q,g)", 2)] {
        let source = format!(
            "p=elementof(cartpow(reals,3))\nq=elementof(cartpow(reals,{groups}))\ng=external(cartpow(integers,5))\ny=external(cartpow(booleans,5))\ninputs=(p,q,g,y)\noutputs=(logdensityof(Bernoulli.(p[g]),y),logdensityof(Bernoulli.({second}),y),g,y)"
        );
        let prepared =
            prepare_likelihood(&lower(&source, false), &["g".into(), "y".into()]).unwrap();
        assert_eq!(prepared.summaries.len(), buffers);
        assert!(inputs(&prepared.score).iter().any(|name| name == "g"));
        assert!(inputs(&prepared.score).iter().any(|name| name == "y"));
        let serialized = flatppl_flatpir::try_write(&prepared.score).unwrap();
        let mut roundtrip = flatppl_flatpir::read(&serialized).unwrap();
        flatppl_infer::infer(&mut roundtrip);
        assert!(flatppl_determinizer::is_flatpdl(&roundtrip).is_ok());
    }
}

#[test]
fn runtime_grouping_keeps_small_or_unproved_partitions_live() {
    for (groups, count, data) in [
        (64, 2, vec!["g".into(), "y".into()]),
        (65, 128, vec!["g".into(), "y".into()]),
        (3, 5, vec!["y".into()]),
    ] {
        let source = format!(
            "p=elementof(cartpow(reals,{groups}))\ng=external(cartpow(integers,{count}))\ny=external(cartpow(booleans,{count}))\ninputs=(p,g,y)\noutputs=logdensityof(Bernoulli.(p[g]),y)"
        );
        assert!(prepare_likelihood(&lower(&source, false), &data).is_err());
    }
}

#[test]
fn runtime_gaussian_grouping_retains_unproved_or_overflowing_ranges() {
    for (mu, sigma, y, groups, count, second_index) in [
        ("reals", "interval(0.5,4)", "interval(-20,20)", 3, 8, "g"),
        (
            "interval(0,0)",
            "interval(1e10,2e10)",
            "interval(1e24,2e24)",
            3,
            8,
            "g",
        ),
        (
            "interval(0,0)",
            "interval(1e-30,2e-30)",
            "interval(0,0)",
            3,
            8,
            "g",
        ),
        (
            "interval(0,0)",
            "interval(1e20,2e20)",
            "interval(1e20,2e20)",
            3,
            8,
            "g",
        ),
        (
            "interval(-1,1)",
            "interval(1e38,3e38)",
            "interval(-3e38,3e38)",
            3,
            8,
            "g",
        ),
        (
            "interval(1e20,2e20)",
            "interval(1e-20,2e-20)",
            "interval(1,2)",
            3,
            8,
            "g",
        ),
        (
            "interval(-10,10)",
            "interval(0.5,4)",
            "interval(-20,20)",
            3,
            8,
            "h",
        ),
    ] {
        let source = format!(
            "mu=elementof(cartpow({mu},{groups}))\nsigma=elementof(cartpow({sigma},{groups}))\ng=external(cartpow(integers,{count}))\nh=external(cartpow(integers,{count}))\ny=external(cartpow({y},{count}))\ninputs=(mu,sigma,g,h,y)\noutputs=logdensityof(Normal.(mu[g],sigma[{second_index}]),y)"
        );
        let ordinary = lower(&source, false);
        assert!(prepare_likelihood(&ordinary, &["g".into(), "h".into(), "y".into()]).is_err());
        assert_eq!(
            flatppl_flatpir::write(&ordinary),
            flatppl_flatpir::write(&lower(&source, true))
        );
    }
}

#[test]
fn common_normal_scale_pools_the_within_group_energy_for_unbounded_data() {
    let source = "mu=elementof(cartpow(reals,10))
        sigma=elementof(posreals)
        g=external(cartpow(integers,500))
        y=external(cartpow(reals,500))
        inputs=(mu,sigma,g,y)
        outputs=logdensityof(Normal.(mu[g],sigma),y)";
    let query = lower(source, false);
    let q = prepare_unpacked(&query, &["g".into(), "y".into()]);
    assert!(flatppl_syntax::print(&q.preparation).contains("scatter("));
    assert!(inputs(&q.score).iter().all(|s| s != "g" && s != "y"));
    assert!(prepare_likelihood(&query, &["y".into()]).is_err());
}

#[test]
fn large_partitions_scatter_moments_without_a_group_by_row_mask() {
    let source = "mu=elementof(cartpow(interval(-10,10),64))
        sigma=elementof(cartpow(interval(.5,4),64))
        g=external(cartpow(integers,131072))
        y=external(cartpow(interval(-20,20),131072))
        inputs=(mu,sigma,g,y)
        outputs=logdensityof(Normal.(mu[g],sigma[g]),y)";
    let q = prepare_unpacked(&lower(source, false), &["g".into(), "y".into()]);
    assert!(flatppl_syntax::print(&q.preparation).contains("scatter("));
    assert!(inputs(&q.score).iter().all(|s| s != "g" && s != "y"));
}

#[test]
fn grouped_squares_reuse_fixed_rows_but_retain_live_indices() {
    for location in ["mu[g]", "get0(mu,g)"] {
        let query = lower(
            &format!(
                "mu=elementof(cartpow(reals,80))\ng=external(cartpow(integers,1024))\n\
             y=external(cartpow(interval(-20,20),1024))\ninputs=(mu,g,y)\n\
             outputs=sum((y .- {location}) .^ 2)"
            ),
            false,
        );
        let q = prepare_unpacked(&query, &["g".into(), "y".into()]);
        assert!(inputs(&q.score).iter().all(|s| s != "g" && s != "y"));
        assert!(prepare_likelihood(&query, &["y".into()]).is_err());
        for module in [q.preparation, q.score] {
            let mut printed = flatppl_syntax::parse(&flatppl_syntax::print(&module)).unwrap();
            let errors = flatppl_infer::infer(&mut printed);
            assert!(
                errors
                    .iter()
                    .all(|d| d.severity != flatppl_infer::Severity::Error),
                "{errors:?}"
            );
        }
    }
}

#[test]
fn runtime_gaussian_moment_cache_tracks_family_extent_and_origin() {
    for (family, groups, second, buffers) in [
        ("Normal", 3, "b[g]", 3),
        ("Normal", 2, "b[g]", 5),
        ("LogNormal", 3, "b[g]", 5),
        ("Normal", 3, "get0(b,g)", 5),
    ] {
        let second_scale = if second.starts_with("get0") {
            "get0(t,g)"
        } else {
            "t[g]"
        };
        let source = format!(
            "a=elementof(cartpow(interval(-10,10),3))\ns=elementof(cartpow(interval(.5,4),3))\nb=elementof(cartpow(interval(-10,10),{groups}))\nt=elementof(cartpow(interval(.5,4),{groups}))\ng=external(cartpow(integers,8))\ny=external(cartpow(interval(.01,100),8))\ninputs=(a,s,b,t,g,y)\noutputs=(logdensityof(Normal.(a[g],s[g]),y),logdensityof({family}.({second},{second_scale}),y))"
        );
        let prepared = prepare_unpacked(&lower(&source, false), &["g".into(), "y".into()]);
        assert_eq!(prepared.summaries.len(), buffers);
        let serialized = flatppl_flatpir::try_write(&prepared.score).unwrap();
        let mut roundtrip = flatppl_flatpir::read(&serialized).unwrap();
        flatppl_infer::infer(&mut roundtrip);
        assert!(flatppl_determinizer::is_flatpdl(&roundtrip).is_ok());
    }
}

#[test]
fn grouped_gathers_prepare_only_occupied_partitions() {
    for source in [
        "mu=elementof(cartpow(reals,4))\nsigma=elementof(posreals)\ng=[1,2,1,2,3]\ny=external(cartpow(reals,5))\ninputs=(mu,sigma,y)\noutputs=logdensityof(Normal.(mu[g],sigma),y)",
        "mu=elementof(cartpow(reals,4))\nsigma=elementof(cartpow(posreals,3))\ng=[1,2,1,2,3]\nh=[1,1,1,1,3]\ny=external(cartpow(reals,5))\ninputs=(mu,sigma,y)\noutputs=logdensityof(Normal.(get.([mu],g),sigma[h]),y)",
        "rate=elementof(cartpow(nonnegreals,4))\ng=[1,2,1,2,3]\ny=external(cartpow(nonnegintegers,5))\ninputs=(rate,y)\noutputs=logdensityof(Poisson.(rate[g]),y)",
    ] {
        let raw = lower(source, false);
        let prepared =
            prepare_likelihood(&raw, &["y".into()]).unwrap_or_else(|e| panic!("{source}: {e:?}"));
        assert_eq!(inputs(&prepared.preparation), ["y"]);
        assert!(!inputs(&prepared.score).iter().any(|s| s == "y"));
        assert!(flatppl_determinizer::is_flatpdl(&prepared.score).is_ok());
        let serialized = flatppl_flatpir::try_write(&prepared.score).unwrap();
        assert!(flatppl_flatpir::read(&serialized).is_ok());
    }
}

#[test]
fn fixed_groups_share_one_score_per_shape_in_ordinary_and_prepared_queries() {
    let source = "mu=elementof(cartpow(reals,6))\ns=elementof(posreals)\ng=[4,1,3,4,2,5,1,4,3]\ninputs=(mu,s)\noutputs=logdensityof(Normal.(mu[g],s),[1.0,-2.0,3.0,2.0,0.0,-1.0,1.5,4.0,5.0])";
    let ordinary = lower(source, true);
    let prepared = prepare_unpacked(&lower(source, false), &[]);
    assert_eq!(summary_count(&ordinary), prepared.summaries.len());
    for module in [ordinary, prepared.score] {
        let source = flatppl_syntax::print(&module);
        // Groups 4, 1 and 3 use moments. Groups 2 and 5 are primitive
        // singleton scores. Group 6 is unused.
        assert_eq!(
            source.matches("builtin_logdensityof").count(),
            2,
            "{source}"
        );
        let wire = flatppl_flatpir::try_write(&module).unwrap();
        let mut restored = flatppl_flatpir::read(&wire).unwrap();
        flatppl_infer::infer(&mut restored);
        assert!(flatppl_determinizer::is_flatpdl(&restored).is_ok());
    }
}

#[test]
fn a_shared_record_retains_its_scalar_group_scores() {
    // The two moment scores share the same parameter record. The other two
    // groups have separate parameters and can still batch their singleton scores.
    let source = "a=elementof(reals)\nb=elementof(reals)\nc=elementof(reals)\ns=elementof(posreals)\nt=elementof(posreals)\nu=elementof(posreals)\nloc=[a,a,b,c]\nscale=[s,s,t,u]\ng=[1,3,2,4,2,1,1]\ninputs=(a,b,c,s,t,u)\noutputs=logdensityof(Normal.(loc[g],scale[g]),[1.0,2.0,3.0,4.0,2.1,5.0,3.0])";
    let reduced = flatppl_syntax::print(&lower(source, true));
    assert_eq!(
        reduced.matches("builtin_logdensityof(").count(),
        2,
        "{reduced}"
    );
    assert_eq!(
        reduced.matches("builtin_logdensityof.(").count(),
        1,
        "{reduced}"
    );
}

#[test]
fn grouped_normal_pools_occupied_means_only_for_proven_fixed_rows() {
    use flatppl_determinizer::{
        ReductionOutcome, ReductionReport, sufficient_statistics_with_report,
    };

    for (observed, pooled) in [
        ("[1.0,2.0,3.0,4.0,5.0,6.0]", true),
        ("[1e-38,2e-38,3e-38,4e-38,5e-38,6e-38]", false),
        ("[1.0,2e+30,3.0,4.0,5.0,6.0]", false),
    ] {
        let source = format!(
            "mu=elementof(cartpow(reals,5))\ns=elementof(posreals)\ng=[4,1,4,2,1,4]\ninputs=(mu,s)\noutputs=logdensityof(Normal.(mu[g],s),{observed})"
        );
        let raw = lower(&source, false);
        let mut module = raw.clone();
        let mut report = ReductionReport::default();
        sufficient_statistics_with_report(&mut module, &mut report);
        assert_eq!(report.decisions.iter().any(|decision| matches!(&decision.outcome,
            ReductionOutcome::Reduced { rule: "grouped Normal with common scale", partition: Some(p) }
            if (p.observations, p.groups, p.singletons) == (6, 3, 1)
        )), pooled);
        if pooled {
            assert_eq!(prepare_unpacked(&raw, &[]).summaries.len(), 3);
        }
    }
}

#[test]
fn grouped_normal_reuses_summaries_for_the_same_record_fields() {
    let source = "a=elementof(cartpow(reals,3))\nb=elementof(cartpow(reals,3))\ns=elementof(posreals)\nd=(g=[3,1,2,1,3],y=[0.4,1.0,1.3,2.0,0.3])\ninputs=(a,b,s)\noutputs=logdensityof(Normal.(a[d.g],s),d.y)+logdensityof(Normal.(b[d.g],s),d.y)";
    assert_eq!(
        prepare_unpacked(&lower(source, false), &[]).summaries.len(),
        3
    );
}

#[test]
fn grouped_normal_limits_roundoff_depth_in_fixed_residual_energy() {
    let groups = ["1", "2"]
        .into_iter()
        .cycle()
        .take(257)
        .collect::<Vec<_>>()
        .join(",");
    let observed = ["1.0", "1.1", "1.2"]
        .into_iter()
        .cycle()
        .take(257)
        .collect::<Vec<_>>()
        .join(",");
    let source = format!(
        "a=elementof(cartpow(reals,2))\ns=elementof(posreals)\ng=[{groups}]\ninputs=(a,s)\noutputs=logdensityof(Normal.(a[g],s),[{observed}])"
    );
    let prepared = prepare_unpacked(&lower(&source, false), &[]);
    assert!(flatppl_syntax::print(&prepared.preparation).contains("splitblocks"));
    assert!(!flatppl_syntax::print(&prepared.score).contains("splitblocks"));
}

#[test]
fn grouped_scalar_families_reuse_their_ordinary_guards() {
    for (law, event) in [
        ("LogNormal.(a[g],b[g])", "interval(0.1,10)"),
        ("Gamma.(a[g],b[g])", "interval(0.1,10)"),
        ("Beta.(a[g],b[g])", "interval(0.1,0.9)"),
        ("Exponential.(a[g])", "interval(0,10)"),
        ("Bernoulli.(a[g])", "booleans"),
        ("Geometric.(a[g])", "nonnegintegers"),
        ("ChiSquared.(a[g])", "interval(0.1,10)"),
        ("InverseGamma.(a[g],b[g])", "interval(0.1,10)"),
        ("Pareto.(a[g],b[g])", "interval(0.1,10)"),
        ("Weibull.([2.0,3.0,4.0,5.0][g],b[g])", "interval(0.1,10)"),
        (
            "NegativeBinomial.([2.0,3.0,4.0,5.0][g],b[g])",
            "nonnegintegers",
        ),
        (
            "NegativeBinomial2.(a[g],[2.0,3.0,4.0,5.0][g])",
            "nonnegintegers",
        ),
    ] {
        let source = format!(
            "a=elementof(cartpow(posreals,4))\nb=elementof(cartpow(posreals,4))\ng=[1,2,1,2,3]\ny=external(cartpow({event},5))\ninputs=(a,b,y)\noutputs=logdensityof({law},y)"
        );
        let prepared = prepare_likelihood(&lower(&source, false), &["y".into()])
            .unwrap_or_else(|e| panic!("{law}: {e:?}"));
        assert!(
            !inputs(&prepared.score).iter().any(|name| name == "y"),
            "{law}"
        );
    }
    let fixed_binomial = "p=elementof(cartpow(interval(0.01,0.99),4))\ng=[1,2,1,2,3]\ninputs=p\noutputs=logdensityof(Binomial.(6,p[g]),[0,1,2,3,4])";
    assert!(summary_count(&lower(fixed_binomial, true)) > 0);
}

#[test]
fn grouped_indexed_lambdas_and_derived_points_prepare() {
    for expression in [
        "Normal.(mu[g],1.0)",
        "Normal.(get0.([mu],[0,1,0,1,2,0]),1.0)",
        "f.(g,[mu])",
        "h.([3,1,6,4,2,5],[mu])",
    ] {
        let source = format!(
            "mu=elementof(cartpow(reals,4))\ng=[1,2,1,2,3,1]\nf(i,m)=Normal(m[i],1.0)\nh(i,m)=Normal(m[g[i]],1.0)\ny=external(cartpow(reals,6))\nz=external(cartpow(reals,6))\nshift(v,w)=v+w\npoint=shift.(y,z)\ninputs=(mu,y,z)\noutputs=(logdensityof({expression},point),y)"
        );
        let prepared = prepare_likelihood(&lower(&source, false), &["y".into(), "z".into()])
            .unwrap_or_else(|e| panic!("{expression}: {e:?}"));
        assert_eq!(inputs(&prepared.preparation), ["y", "z"]);
        assert!(inputs(&prepared.score).iter().any(|name| name == "y"));
        assert!(!inputs(&prepared.score).iter().any(|name| name == "z"));
        let scoring = source
            .replace("shift(v,w)=v+w", "shift(v,w,p)=v+w+p")
            .replace("shift.(y,z)", "shift.(y,z,mu[1])");
        assert!(prepare_likelihood(&lower(&scoring, false), &["y".into(), "z".into()]).is_err());
    }
    let zero = "mu=elementof(cartpow(reals,4))\ny=external(cartpow(reals,6))\nf(i,m)=Normal(get0(m,i),1.0)\ninputs=(mu,y)\noutputs=logdensityof(f.([0,1,0,1,2,0],[mu]),y)";
    assert!(prepare_likelihood(&lower(zero, false), &["y".into()]).is_ok());
    let source = "mu=elementof(cartpow(reals,4))\ng=[1,2,1,2,3,1]\ny=external(cartpow(reals,6))\nz=external(cartpow(reals,6))\nscore(i,m,v,w)=logdensityof(Normal(m[i],1.0),v+w)\ninputs=(mu,y,z)\noutputs=sum(score.(g,[mu],y,z))";
    let prepared = prepare_likelihood(&lower(source, false), &["y".into(), "z".into()]).unwrap();
    assert_eq!(inputs(&prepared.preparation), ["y", "z"]);
    assert!(
        !inputs(&prepared.score)
            .iter()
            .any(|name| name == "y" || name == "z")
    );
    // A promoted literal selector and a data-only dynamic selector both stay live.
    let promoted = source.replace("inputs=(mu,y,z)", "inputs=(mu,y,z,g)");
    for data in [
        vec!["y".into(), "z".into()],
        vec!["y".into(), "z".into(), "g".into()],
    ] {
        assert!(prepare_likelihood(&lower(&promoted, false), &data).is_err());
    }
}

#[test]
fn reduction_reports_trace_committed_rules_without_changing_the_module() {
    use flatppl_determinizer::{
        ReductionOutcome, ReductionReport, prepare_likelihood_with_report,
        sufficient_statistics_with_report,
    };
    let source = "mu=elementof(cartpow(reals,4))\ng=[1,2,1,2,3]\ny=[1.0,2.0,3.0,4.0,5.0]\ninputs=mu\noutputs=logdensityof(Normal.(mu[g],1.0),y)";
    let raw = lower(source, false);
    let mut traced = raw.clone();
    let mut report = ReductionReport::default();
    assert_eq!(
        sufficient_statistics_with_report(&mut traced, &mut report),
        3
    );
    assert_eq!(report.decisions.len(), 1);
    assert!(
        matches!(&report.decisions[0].outcome, ReductionOutcome::Reduced { partition: Some(p), .. } if (p.observations,p.groups,p.singletons)==(5,3,1))
    );
    assert_eq!(
        flatppl_flatpir::write(&traced),
        flatppl_flatpir::write(&lower(source, true))
    );
    let unique = source
        .replace("g=[1,2,1,2,3]", "g=[1,2,3,4]")
        .replace("y=[1.0,2.0,3.0,4.0,5.0]", "y=[1.0,2.0,3.0,4.0]");
    let mut module = lower(&unique, false);
    let mut retained = ReductionReport::default();
    assert_eq!(
        sufficient_statistics_with_report(&mut module, &mut retained),
        0
    );
    assert!(
        retained.to_string().contains("occurs only once"),
        "{retained}"
    );
    assert_eq!(summary_count(&module), 0);
    let mut disabled = ReductionReport::default();
    disabled.record_disabled(&raw);
    assert!(matches!(
        disabled.decisions[0].outcome,
        ReductionOutcome::Disabled
    ));

    for (replacement, reason) in [
        ("g=[1,2,3,4,1]", ""),
        ("g=[1,2,1,2,9]", "in-range gather"),
        ("g=[1,2,3,4,5]", "in-range gather"),
    ] {
        let changed = source.replace("g=[1,2,1,2,3]", replacement);
        let mut module = lower(&changed, false);
        let mut report = ReductionReport::default();
        sufficient_statistics_with_report(&mut module, &mut report);
        if reason.is_empty() {
            assert!(matches!(
                report.decisions[0].outcome,
                ReductionOutcome::Reduced { .. }
            ));
        } else {
            assert!(report.to_string().contains(reason), "{report}");
        }
    }
    // A late bucket fails the NB range guard. No bucket or summary commits.
    let source = "b=elementof(cartpow(posreals,3))\ng=[1,2,1,2,3,3]\nk=[2.0,3.0,1e6]\ny=external(cartpow(nonnegintegers,6))\ninputs=(b,y)\noutputs=logdensityof(NegativeBinomial.(k[g],b[g]),y)";
    let raw = lower(source, false);
    let mut report = ReductionReport::default();
    assert!(prepare_likelihood_with_report(&raw, &["y".into()], &mut report).is_err());
    assert_eq!(report.decisions.len(), 1);
    assert!(
        report
            .to_string()
            .contains("dispersion <= 64 or fixed counts < 64"),
        "{report}"
    );
    let mut ordinary = raw.clone();
    sufficient_statistics_with_report(&mut ordinary, &mut ReductionReport::default());
    assert_eq!(summary_count(&ordinary), 0);
    assert_eq!(
        flatppl_flatpir::write(&ordinary),
        flatppl_flatpir::write(&raw)
    );
}

#[test]
fn bounded_circular_and_correlation_families_prepare() {
    for source in [
        "mu=elementof(interval(-3.14,3.14))\nkappa=elementof(interval(0.1,64))\ny=external(cartpow(interval(-4,4),3))\ninputs=(mu,kappa,y)\noutputs=logdensityof(iid(VonMises(mu,kappa),3),y)",
        "eta=elementof(posreals)\ny=external(cartpow(cartpow(reals,[3,3]),4))\ninputs=(eta,y)\noutputs=logdensityof(iid(LKJ(3,eta),4),y)",
        "eta=elementof(posreals)\ny=external(cartpow(cartpow(reals,[3,3]),4))\ninputs=(eta,y)\noutputs=logdensityof(iid(LKJCholesky(3,eta),4),y)",
    ] {
        let prepared = prepare_likelihood(&lower(source, false), &["y".into()]).unwrap();
        assert!(!inputs(&prepared.score).iter().any(|name| name == "y"));
        assert!(flatppl_determinizer::is_flatpdl(&prepared.score).is_ok());
    }
}

#[test]
fn large_dispersion_with_unbounded_counts_keeps_ordinary_scoring() {
    for law in ["NegativeBinomial(1e6,a)", "NegativeBinomial2(a,1e6)"] {
        let source = format!(
            "a=elementof(posreals)\ny=external(cartpow(nonnegintegers,3))\ninputs=(a,y)\noutputs=logdensityof(iid({law},3),y)"
        );
        assert_eq!(
            flatppl_syntax::print(&lower(&source, true)),
            flatppl_syntax::print(&lower(&source, false))
        );
        let raw = lower(&source, false);
        assert!(prepare_likelihood(&raw, &["y".into()]).is_err());
    }
}

#[test]
fn fixed_shape_preparation_tracks_each_shape_and_keeps_live_shape_data() {
    for (law, event) in [
        ("Weibull(k,s)", "interval(0.1,10)"),
        ("NegativeBinomial(k,s)", "nonnegintegers"),
        ("NegativeBinomial2(s,k)", "nonnegintegers"),
    ] {
        let source = format!(
            "k=elementof(interval(0.1,10))\ns=elementof(posreals)\ny=external(cartpow({event},4))\ninputs=(s,k,y)\noutputs=logdensityof(iid({law},4),y)"
        );
        let raw = lower(&source, false);
        let prepared = prepare_likelihood(&raw, &["k".into(), "y".into()]).unwrap();
        assert_eq!(inputs(&prepared.preparation), ["k", "y"]);
        assert!(!inputs(&prepared.score).iter().any(|name| name == "y"));
        let live = source.replace(
            "outputs=",
            "outputs=(logdensityof(iid(Normal(s,1.0),4),real.(y)),",
        );
        let live = format!("{live})");
        let live = prepare_likelihood(&lower(&live, false), &["y".into()]).unwrap();
        assert!(inputs(&live.score).iter().any(|name| name == "y"));
    }
    let source = "s=elementof(posreals)\ny=external(cartpow(interval(0.1,10),4))\ninputs=(s,y)\noutputs=(logdensityof(iid(Weibull(2.0,s),4),y),logdensityof(iid(Weibull(3.0,s),4),y))";
    let two = prepare_unpacked(&lower(source, false), &["y".into()]);
    assert_eq!(two.summaries.len(), 9);
}

#[test]
fn multivariate_guards_keep_unbounded_data_and_captured_scoring_inputs_live() {
    for (parameters, law, event) in [
        (
            "mu=elementof(cartpow(reals,2))\ncov=elementof(cartpow(reals,[2,2]))\ninputs=(mu,cov,y)",
            "MvNormal(mu,cov)",
            "cartpow(reals,2)",
        ),
        (
            "nu=elementof(posreals)\nscale=elementof(cartpow(reals,[2,2]))\ninputs=(nu,scale,y)",
            "Wishart(nu,scale)",
            "cartpow(reals,[2,2])",
        ),
    ] {
        let source = format!(
            "{parameters}\ny=external(cartpow({event},4))\noutputs=logdensityof(iid({law},4),y)"
        );
        assert_eq!(summary_count(&lower(&source, true)), 0, "{law}");
    }
    let source = "alpha=elementof(cartpow(posreals,2))\nshift=elementof(cartpow(reals,2))\ny=external(cartpow(cartpow(reals,2),4))\nf(v,s)=softmax(v+s)\nz=f.(y,[shift])\ninputs=(alpha,shift,y)\noutputs=logdensityof(iid(Dirichlet(alpha),4),z)";
    assert_eq!(summary_count(&lower(source, true)), 0);
    let pure = source.replace(
        "f(v,s)=softmax(v+s)\nz=f.(y,[shift])",
        "f(v)=softmax(v)\nz=f.(y)",
    );
    assert!(summary_count(&lower(&pure, true)) > 0);
}

#[test]
fn runtime_setup_requires_explicit_preparation() {
    for (source, data) in [
        (
            "beta=elementof(cartpow(reals,2))\nsigma=elementof(posreals)\nX=external(cartpow(interval(-100,100),[5,2]))\ny=external(cartpow(interval(-100,100),5))\ninputs=(beta,sigma,X,y)\noutputs=logdensityof(Normal.(X*beta,sigma),y)",
            vec!["X".into(), "y".into()],
        ),
        (
            "nu=elementof(posreals)\nscale=elementof(cartpow(reals,[2,2]))\ny=external(cartpow(cartpow(interval(-100,100),[2,2]),5))\ninputs=(nu,scale,y)\noutputs=logdensityof(iid(InverseWishart(nu,scale),5),y)",
            vec!["y".into()],
        ),
        (
            "a=elementof(posreals)\nb=elementof(posreals)\ny=external(cartpow(interval(0.1,10),5))\ninputs=(a,b,y)\noutputs=logdensityof(iid(InverseGamma(a,b),5),y)",
            vec!["y".into()],
        ),
        (
            "a=elementof(posreals)\nb=elementof(posreals)\ny=external(cartpow(interval(0.1,10),5))\ninputs=(a,b,y)\noutputs=logdensityof(iid(Pareto(a,b),5),y)",
            vec!["y".into()],
        ),
        (
            "a=elementof(posreals)\ny=external(cartpow(interval(0.1,10),5))\ninputs=(a,y)\noutputs=logdensityof(iid(Weibull(2.0,a),5),y)",
            vec!["y".into()],
        ),
        (
            "a=elementof(posreals)\ny=external(cartpow(nonnegintegers,5))\ninputs=(a,y)\noutputs=logdensityof(iid(NegativeBinomial(2.0,a),5),y)",
            vec!["y".into()],
        ),
        (
            "a=elementof(posreals)\ny=external(cartpow(nonnegintegers,5))\ninputs=(a,y)\noutputs=logdensityof(iid(NegativeBinomial2(a,2.0),5),y)",
            vec!["y".into()],
        ),
    ] {
        let ordinary = lower(source, true);
        assert_eq!(summary_count(&ordinary), 0);
        let prepared = prepare_likelihood(&ordinary, &data).unwrap();
        assert!(
            !inputs(&prepared.score)
                .iter()
                .any(|name| data.contains(name))
        );
    }
}

#[test]
fn nested_preparation_splits_an_existing_response_summary() {
    let query = lower(
        "X=elementof(cartpow(reals,[6,2]))\ny=external(cartpow(reals,6))\nb=elementof(reals)\n\
         inputs=(X,y,b)\noutputs=b*sum((transpose(qr(X).Q)*y).^2)",
        false,
    );
    let fit = prepare_likelihood(&query, &["X".into(), "y".into()]).unwrap();
    let design = prepare_likelihood(&fit.preparation, &["X".into()]).unwrap();
    assert_eq!(inputs(&design.preparation), ["X"]);
    assert_eq!(inputs(&design.score), ["y", &design.summaries[0]]);
    assert_eq!(inputs(&fit.score), ["b", &fit.summaries[0]]);
}

#[test]
fn distinct_regression_designs_keep_distinct_preparation() {
    let source = "a=elementof(reals)\nb=elementof(reals)\nx=external(cartpow(interval(-100,100),5))\nz=external(cartpow(interval(-100,100),5))\ny=external(cartpow(interval(-100,100),5))\ninputs=(a,b,x,z,y)\noutputs=(logdensityof(Normal.(a .* x,1.0),y),logdensityof(Normal.(b .* z,1.0),y))";
    let prepared =
        prepare_likelihood(&lower(source, true), &["x".into(), "z".into(), "y".into()]).unwrap();
    assert_eq!(prepared.summaries.len(), 6);
    assert_eq!(inputs(&prepared.score).len(), 8);
}

#[test]
fn integer_array_arithmetic_does_not_become_real_regression() {
    let source = "beta=elementof(integers)\nsigma=elementof(posreals)\nx=external(cartpow(integers,5))\ny=external(cartpow(interval(-100,100),5))\ninputs=(beta,sigma,x,y)\noutputs=logdensityof(Normal.(beta .* x .+ 0.0,sigma),y)";
    assert!(prepare_likelihood(&lower(source, true), &["x".into(), "y".into()]).is_err());
}

#[test]
fn weighted_regression_keeps_unproved_scale_products_and_ranges_unchanged() {
    for (sigma, scales, data) in [
        ("posreals", "interval(0.1,10)", "interval(-100,100)"),
        ("interval(0.1,10)", "interval(-1,10)", "interval(-100,100)"),
        (
            "interval(1e30,1e31)",
            "interval(1e10,1e11)",
            "interval(-100,100)",
        ),
        (
            "interval(1e-30,1e-29)",
            "interval(1e-20,1e-19)",
            "interval(-100,100)",
        ),
        (
            "interval(1e20,2e20)",
            "interval(1e-40,2e-40)",
            "interval(-100,100)",
        ),
        (
            "interval(1e29,1e30)",
            "interval(1e-30,2e-30)",
            "interval(-100,100)",
        ),
        (
            "interval(1e-20,2e-20)",
            "interval(1e20,2e20)",
            "interval(-100,100)",
        ),
        ("interval(0.5,2)", "interval(1,3)", "interval(-2e8,2e8)"),
        (
            "interval(0.1,10)",
            "interval(1e-20,1e20)",
            "interval(-100,100)",
        ),
        (
            "interval(0.1,10)",
            "interval(1e-20,1)",
            "interval(-1e30,1e30)",
        ),
    ] {
        let source = format!(
            "beta=elementof(cartpow(reals,2))\nsigma=elementof({sigma})\nX=external(cartpow({data},[5,2]))\ny=external(cartpow({data},5))\ns=external(cartpow({scales},5))\ninputs=(beta,sigma,X,y,s)\noutputs=logdensityof(Normal.(X*beta,sigma .* s),y)"
        );
        let ordinary = lower(&source, false);
        assert!(prepare_likelihood(&ordinary, &["X".into(), "y".into(), "s".into()]).is_err());
        assert_eq!(
            flatppl_flatpir::write(&lower(&source, true)),
            flatppl_flatpir::write(&ordinary)
        );
    }
}

#[test]
fn repeated_factors_share_preparation_and_parameter_dependent_observations_stay_live() {
    let prefix = "a=elementof(reals)\ny=external(cartpow(reals,3))\ninputs=(a,y)\n";
    let one = lower(
        &format!("{prefix}outputs=logdensityof(iid(Normal(a,1.0),3),y)"),
        false,
    );
    let two = lower(
        &format!(
            "{prefix}outputs=(logdensityof(iid(Normal(a,1.0),3),y),logdensityof(iid(Normal(2.0*a,2.0),3),y))"
        ),
        false,
    );
    let one = prepare_unpacked(&one, &["y".into()]);
    let two = prepare_unpacked(&two, &["y".into()]);
    assert_eq!(one.summaries.len(), two.summaries.len());
    assert_eq!(inputs(&two.preparation), ["y"]);
    assert_eq!(inputs(&two.score)[0], "a");
    assert!(!inputs(&two.score).iter().any(|name| name == "y"));
    let dependent = lower(
        &format!(
            "{prefix}outputs=(logdensityof(iid(Normal(a,1.0),3),y),logdensityof(iid(Normal(a,1.0),3),y .+ a))"
        ),
        false,
    );
    let dependent = prepare_likelihood(&dependent, &["y".into()]).unwrap();
    assert!(inputs(&dependent.score).iter().any(|name| name == "y"));
    assert!(!flatppl_syntax::print(&dependent.preparation).contains("a ="));
}

#[test]
fn a_promoted_fixed_value_never_becomes_a_baked_statistic() {
    let source = "a=elementof(reals)\ny=[0.1,0.2,0.3]\ninputs=(a,y)\noutputs=logdensityof(iid(Normal(a,1.0),3),y)";
    let lowered = lower(source, true);
    let prepared = prepare_likelihood(&lowered, &["y".into()]).unwrap();
    let text = flatppl_syntax::print(&prepared.preparation);
    assert!(text.contains("y"));
    assert_eq!(inputs(&prepared.preparation), ["y"]);
    assert!(!inputs(&prepared.score).iter().any(|name| name == "y"));
}

#[test]
fn a_normal_regression_law_on_a_fixed_design_takes_the_regression_statistics() {
    let model = |design: &str, alpha: &str| {
        format!(
            "reg = standard_module(\"regression\", \"0.1\")
x = {design}
alpha = elementof(reals)
beta = elementof(cartpow(reals, 2))
sigma = elementof(posreals)
inputs = (alpha, beta, sigma)
outputs = logdensityof(reg.NormalGLM(x, {alpha}, beta, sigma), [1.0, 2.0, 2.5, 4.0])
"
        )
    };
    let fixed = "rowstack([[1.0, 0.5], [1.0, 1.5], [1.0, 2.5], [1.0, 3.5]])";
    for alpha in ["alpha", "0.0"] {
        let law = lower(&model(fixed, alpha), true);
        assert!(summary_count(&law) > 0, "{alpha}");
        let written = model(fixed, alpha).replace(
            &format!("reg.NormalGLM(x, {alpha}, beta, sigma)"),
            &if alpha == "0.0" {
                "Normal.(x * beta, sigma)".to_owned()
            } else {
                format!("Normal.({alpha} .+ x * beta, sigma)")
            },
        );
        assert_eq!(
            summary_count(&law),
            summary_count(&lower(&written, true)),
            "{alpha}"
        );
        assert_eq!(summary_count(&lower(&model(fixed, alpha), false)), 0);
    }
    // A design that depends on a scoring input keeps the fused regression score.
    let live = model(&format!("sigma .* {fixed}"), "alpha");
    assert_eq!(summary_count(&lower(&live, true)), 0);
}

/// With an infinite rate and a positive count total, the reduced Poisson score
/// `S * log(rate) - n * rate` is `inf - inf`. The reduction takes `-n * rate`
/// there, the limit -inf, from the same node its finite lane adds.
#[test]
fn a_reduced_poisson_score_takes_its_limit_at_an_infinite_rate() {
    for (module, law, data) in [
        ("", "Poisson(a)", "[0,2,3]"),
        (
            "hep=standard_module(\"particle-physics\",\"0.1\")\n",
            "hep.ContinuedPoisson(a)",
            "[0.0,2.5,3.0]",
        ),
    ] {
        let source = format!(
            "{module}a=elementof(nonnegreals)\ny={data}\ninputs=a\noutputs=logdensityof(iid({law},3),y)"
        );
        let reduced = lower(&source, true);
        assert!(summary_count(&reduced) > 0, "{law}");
        let printed = flatppl_syntax::print(&reduced);
        assert!(printed.contains("inf <= "), "{law}:\n{printed}");
    }
}

#[test]
fn repeated_composite_events_keep_the_original_cell_function_and_order() {
    use flatppl_determinizer::{
        ReductionOutcome, ReductionReport, sufficient_statistics_with_report,
    };
    let source = "w=elementof(unitinterval)
p=elementof(cartpow(unitinterval,2))
event_law=normalize(superpose(weighted(w,Bernoulli.(p)),weighted(1-w,Dirac([false,false]))))
obs=[[0,1],[1,0],[0,1],[1,0],[0,1],[0,0]]
inputs=(w,p)
outputs=logdensityof(iid(event_law,6),obs)";
    let mut m = lower(source, false);
    let mut report = ReductionReport::default();
    sufficient_statistics_with_report(&mut m, &mut report);
    let grouped = report.decisions.iter().any(|d| {
        matches!(&d.outcome, ReductionOutcome::Reduced {
            rule: "repeated fixed events", partition: Some(p),
        } if (p.observations, p.groups, p.singletons) == (6,3,1))
    });
    assert!(grouped, "{report}");
    let out = flatppl_syntax::print(&m);
    assert!(out.contains("obs[[1, 2, 6]]"), "{out}");
    let mut promoted = lower(&source.replace("inputs=(w,p)", "inputs=(w,p,obs)"), false);
    let mut promoted_report = ReductionReport::default();
    sufficient_statistics_with_report(&mut promoted, &mut promoted_report);
    assert!(
        !promoted_report
            .to_string()
            .contains("repeated fixed events")
    );
}

#[test]
fn a_distinct_prefix_can_still_meet_the_event_reuse_threshold() {
    for (levels, expected) in [(512, 1), (513, 0), (1024, 0)] {
        let obs = (0..1024).map(|i| i % levels).collect::<Vec<_>>();
        let source = format!(
            "p=elementof(unitinterval)\n\
             m=normalize(superpose(weighted(p,Geometric(p)),weighted(1-p,Dirac(0))))\n\
             obs={obs:?}\ninputs=p\noutputs=logdensityof(iid(m,1024),obs)"
        );
        let mut m = lower(&source, false);
        assert_eq!(
            flatppl_determinizer::sufficient_statistics(&mut m),
            expected
        );
    }
}

#[test]
fn a_split_count_keeps_the_final_observation_in_order() {
    // All 31 counts occur three times. One occurrence of the last count can
    // fill the last score lane without adding an out-of-support dummy event.
    let values = (0..93).map(|i| (i % 31).to_string()).collect::<Vec<_>>();
    let source = format!(
        "p=elementof(unitinterval)\n\
         m=normalize(superpose(weighted(p,Binomial(30,p)),weighted(1-p,Dirac(0))))\n\
         obs=[{}]\ninputs=p\noutputs=logdensityof(iid(m,93),obs)",
        values.join(",")
    );
    let reduced = flatppl_syntax::print(&lower(&source, true));
    let indices = (1..=31)
        .chain([93])
        .map(|i| i.to_string())
        .collect::<Vec<_>>();
    assert!(
        reduced
            .split_whitespace()
            .collect::<String>()
            .contains(&format!("obs[[{}]]", indices.join(","))),
        "{reduced}"
    );
}

#[test]
fn explicit_squares_prepare_fixed_rows_and_keep_live_coefficients() {
    let source = "beta=elementof(cartpow(reals,2))
        a=elementof(reals)
        X=external(cartpow(interval(-100,100),[64,2]))
        y=external(cartpow(interval(-100,100),64))
        inputs=(a,beta,X,y)";
    for residual in [
        "sum((y - X*beta) .^ 2)",
        "sum((y .- exp(a) .- X*beta) .^ 2.0)",
        "sum(abs2.((a .+ X*beta) - y))",
    ] {
        let query = lower(&format!("{source}\noutputs={residual}"), true);
        assert_eq!(summary_count(&query), 0);
        let prepared = prepare_likelihood(&query, &["X".into(), "y".into()]).unwrap();
        assert_eq!(&inputs(&prepared.score)[..2], ["a", "beta"]);
        assert!(inputs(&prepared.score).iter().all(|s| s != "X" && s != "y"));
        assert!(flatppl_determinizer::is_flatpdl(&prepared.preparation).is_ok());
        assert!(flatppl_determinizer::is_flatpdl(&prepared.score).is_ok());
        assert!(prepare_likelihood(&query, &["y".into()]).is_err());
    }
}

#[test]
fn explicit_squares_center_scalar_locations() {
    let query = lower(
        "a=elementof(reals)
        y=external(cartpow(interval(-1e13,1e13),64))
        inputs=(a,y)
        r=y .- a
        outputs=sum(r .* r)",
        true,
    );
    let prepared = prepare_likelihood(&query, &["y".into()]).unwrap();
    assert_eq!(inputs(&prepared.score)[0], "a");
    assert!(inputs(&prepared.score).iter().all(|s| s != "y"));
    assert!(!flatppl_syntax::print(&prepared.preparation).contains("qr("));
}

#[test]
fn explicit_squares_respect_promoted_data_and_other_readers() {
    let source = "b=elementof(reals)
        x=[0.0,1.0,2.0,3.0,4.0,5.0]
        y=[1.0,0.0,3.0,4.0,1.0,2.0]
        inputs=b
        outputs=(sum((y - x*b) .^ 2),y)";
    let mut fixed = lower(source, true);
    assert!(summary_count(&fixed) > 0);
    assert_eq!(flatppl_determinizer::sufficient_statistics(&mut fixed), 0);
    let promoted = source.replace("inputs=b", "inputs=(b,y)");
    assert_eq!(summary_count(&lower(&promoted, true)), 0);
    let bounded = promoted.replace(
        "[1.0,0.0,3.0,4.0,1.0,2.0]",
        "external(cartpow(interval(-1,5),6))",
    );
    let prepared = prepare_likelihood(&lower(&bounded, true), &["y".into()]).unwrap();
    assert_eq!(&inputs(&prepared.score)[..2], ["b", "y"]);
}

#[test]
fn explicit_squares_keep_integer_arithmetic_and_unprofitable_designs() {
    // Folding the two fixed offsets together first would erase the final one.
    let shifted = "b=elementof(reals)\nx=ones(64)\ny=fill(1.0e20,64)\ninputs=b\n\
                   outputs=sum(((y .- x .* b) .+ x) .^ 2)";
    assert_eq!(summary_count(&lower(shifted, true)), 0);
    let source = "beta=elementof(integers)
        x=external(cartpow(integers,64))
        y=external(cartpow(interval(-1,1),64))
        inputs=(beta,x,y)
        outputs=sum((y .- beta .* x) .^ 2)";
    assert!(prepare_likelihood(&lower(source, true), &["x".into(), "y".into()]).is_err());
    for (n, p) in [(5, 4), (512, 128)] {
        let source = format!(
            "beta=elementof(cartpow(reals,{p}))
            X=external(cartpow(interval(-1,1),[{n},{p}]))
            y=external(cartpow(interval(-1,1),{n}))
            inputs=(beta,X,y)
            outputs=sum((y - X*beta) .^ 2)"
        );
        assert!(prepare_likelihood(&lower(&source, true), &["X".into(), "y".into()]).is_err());
    }
}

#[test]
fn explicit_squares_only_fold_proven_positive_fixed_weights() {
    let source = "a=elementof(reals)
        b=elementof(reals)
        w=external(cartpow(interval(0.1,10),64))
        x=external(cartpow(interval(-1,1),64))
        y=external(cartpow(interval(-1,1),64))
        inputs=(a,b,w,x,y)
        outputs=sum(w .* ((y .- a .- x .* exp(b)) .^ 2))";
    let data = ["w".into(), "x".into(), "y".into()];
    let query = lower(source, true);
    let prepared = prepare_likelihood(&query, &data).unwrap();
    assert!(inputs(&prepared.score).iter().all(|s| !data.contains(s)));
    assert!(flatppl_determinizer::is_flatpdl(&prepared.preparation).is_ok());
    assert!(prepare_likelihood(&query, &data[1..]).is_err());
    let unsafe_weights = source.replace("interval(0.1,10)", "interval(0,10)");
    assert!(prepare_likelihood(&lower(&unsafe_weights, true), &data).is_err());
}

#[test]
fn independent_axes_factor_but_a_shared_axis_still_pairs_cells() {
    let source = "x=elementof(cartpow(interval(1,2),16))\ny=external(cartpow(interval(1,2),16))\ninputs=(x,y)\noutputs=";
    for expr in [
        "aggregate(sum,[],x[.i]*y[.j])",
        "sum(aggregate(sum,[.i],x[.i]*y[.j]))",
        "sum(addaxes(x,0,1) .* addaxes(y,1,0))",
        "sum(x * transpose(y))",
        "sum(broadcast(v -> sum(v .* y),x))",
        "sum(broadcast((v,w) -> sum(w .* v),x,[y]))",
    ] {
        let reduced = lower(&format!("{source}{expr}"), true);
        let text = flatppl_syntax::print(&reduced);
        assert!(text.contains("sum(x) * sum(y)"), "{text}");
    }
    for expr in [
        "aggregate(sum,[],x[.i]*y[.i])",
        "sum(x .* y)",
        "sum(broadcast(v -> sum(v .* [v,v]),x))",
    ] {
        let mut query = lower(&format!("{source}{expr}"), false);
        assert_eq!(flatppl_determinizer::sufficient_statistics(&mut query), 0);
    }
    for domain in ["interval(1e-25,1e-24)", "interval(1e19,1e20)", "reals"] {
        let inputs = source.replace("interval(1,2)", domain);
        let mut query = lower(&format!("{inputs}sum(x * transpose(y))"), false);
        assert_eq!(flatppl_determinizer::sufficient_statistics(&mut query), 0);
    }
}

#[test]
fn repeated_scalar_sums_keep_the_result_type_and_the_live_value() {
    for (domain, expr, expected) in [
        ("integers", "sum([x])", "x"),
        ("reals", "sum(fill(x,512))", "512.0 * x"),
        ("integers", "sum(fill(x,512))", "512 * x"),
    ] {
        let query = lower(
            &format!("x=elementof({domain})\ninputs=x\noutputs={expr}"),
            true,
        );
        assert!(flatppl_syntax::print(&query).ends_with(&format!("outputs = {expected}")));
    }
}

#[test]
fn interchange_sums_only_the_prepared_matrix_axis() {
    let source = "a=external(cartpow(interval(1,3),[64,8]))\n\
        b=elementof(cartpow(interval(-1,1),8))\ninputs=(a,b)\noutputs=";
    for expr in [
        "sum(aggregate(sum,[.i],a[.i,.j]*b[.j]))",
        "aggregate(sum,[],b[.j]*a[.i,.j])",
        "sum(a .* addaxes(b,1,0))",
    ] {
        let query = lower(&format!("{source}{expr}"), false);
        let parts = prepare_unpacked(&query, &["a".into()]);
        let signature = inputs(&parts.score);
        assert_eq!(signature[0], "b");
        assert_eq!(signature.len(), 2);
        let text = flatppl_syntax::print(&parts.preparation);
        assert!(
            text.contains("aggregate(sum, [") || text.contains("] :="),
            "{text}"
        );
        assert!(prepare_likelihood(&query, &["b".into()]).is_err());
    }
}

#[test]
fn indicators_over_a_label_axis_scatter_only_independent_updates() {
    let source = "x=external(cartpow(reals,16))\ng=external(cartpow(integers,16))\na=elementof(cartpow(reals,4))\ninputs=(x,g,a)\noutputs=";
    for expr in [
        "broadcast(j -> sum(ifelse.(g .== j,x,0.0)),indicesof(a))",
        "broadcast(j -> sum(j .== g),indicesof0(a))",
        "broadcast((j,w) -> sum(ifelse.(g .== j,w,0.0)),indicesof(a),[x])",
    ] {
        let query = lower(&format!("{source}{expr}"), true);
        let text = flatppl_syntax::print(&query);
        assert!(
            text.contains("scatter") && text.contains("ifelse"),
            "{text}"
        );
        assert_eq!(inputs(&query), ["x", "g", "a"]);
    }
    for expr in [
        "broadcast(j -> sum(ifelse.(g .== j,x .+ j,0.0)),indicesof(a))",
        "broadcast(j -> sum(g .== j),g)",
    ] {
        let mut query = lower(&format!("{source}{expr}"), false);
        assert_eq!(flatppl_determinizer::sufficient_statistics(&mut query), 0);
    }
}

#[test]
fn a_unit_index_indicator_selects_at_most_one_cell() {
    for expr in [
        "sum(ifelse.(indicesof(x) .== j,x,0.0))",
        "sum(ifelse.(j .== indicesof0(x),x,0.0))",
        "sum(indicesof(x) .== j)",
    ] {
        let source = format!(
            "x=elementof(cartpow(reals,16))\nj=elementof(integers)\ninputs=(x,j)\noutputs={expr}"
        );
        let reduced = lower(&source, true);
        let text = flatppl_syntax::print(&reduced);
        assert!(!text.contains("sum(") && text.contains("ifelse("), "{text}");
        assert_eq!(inputs(&reduced), ["x", "j"]);
    }
}

#[test]
fn adjacent_differences_cancel_only_with_finite_interior_values() {
    let source = "x=elementof(cartpow(interval(-1,1),8))\ni=indicesof(zeros(7))\n\
        inputs=x\noutputs=sum(x[i .+ 1] .- x[i])";
    for form in [
        source.to_owned(),
        source.replace("x[i .+ 1] .- x[i]", "x[[2,3,4]] - x[[1,2,3]]"),
    ] {
        let reduced = flatppl_syntax::print(&lower(&form, true));
        assert!(
            !reduced.contains("sum(") && reduced.contains(" - x[1]"),
            "{reduced}"
        );
    }
    for unsafe_case in [
        source.replace("interval(-1,1)", "reals"),
        source.replace("inputs=x", "inputs=(x,i)"),
        source.replace("i .+ 1", "i .+ 2"),
    ] {
        let mut query = lower(&unsafe_case, false);
        assert_eq!(flatppl_determinizer::sufficient_statistics(&mut query), 0);
    }
}
