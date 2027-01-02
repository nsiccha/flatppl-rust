//! The lowered stage projects a determinized module and rebuilds it unchanged,
//! and its link rules replace a link law by its stable form.

use flatppl_determinizer::{LoweringOptions, RulePolicy, determinize_with_options};

fn lower(source: &str) -> flatppl_core::Module {
    lower_with(source, &LoweringOptions::default())
}

/// The determinized module as the lowered stage receives it.
fn lower_before_stage(source: &str) -> flatppl_core::Module {
    lower_with(
        source,
        &LoweringOptions {
            disable_lowered_stage: true,
            ..LoweringOptions::default()
        },
    )
}

fn lower_with(source: &str, options: &LoweringOptions) -> flatppl_core::Module {
    let mut module = flatppl_syntax::parse(source).unwrap_or_else(|e| panic!("{source}\n{e:?}"));
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        !diagnostics
            .iter()
            .any(|d| d.severity == flatppl_infer::Severity::Error),
        "{source}\n{diagnostics:?}"
    );
    determinize_with_options(&module, &flatppl_infer::ModuleBundle::new(), None, options)
        .unwrap_or_else(|e| panic!("{source}\n{e:?}"))
}

/// Rebuild every projected call and compare the printed modules.
fn round_trip(lowered: &flatppl_core::Module) -> usize {
    let (rebuilt, calls) =
        flatppl_optimise::lowered_roundtrip(lowered, None).expect("the lowered stage projects");
    assert_eq!(
        flatppl_syntax::print(&rebuilt),
        flatppl_syntax::print(lowered)
    );
    calls
}

const DESIGN: &str = "x = rowstack([[1.0, 0.5], [0.2, -0.3], [0.7, 1.1]])\n";

#[test]
fn lowered_laws_and_their_links_rebuild_unchanged() {
    let models = [
        // A link law in a broadcast: density, record and link heads.
        format!(
            "{DESIGN}b = elementof(cartpow(reals, 2))\ninputs = b\n\
             outputs = logdensityof(Bernoulli.(invlogit.(x * b)), [1, 0, 1])\n"
        ),
        format!(
            "{DESIGN}a = elementof(reals)\nb = elementof(cartpow(reals, 2))\ninputs = (a, b)\n\
             outputs = logdensityof(Binomial.(5, invlogit.(a .+ x * b)), [2, 0, 5])\n"
        ),
        format!(
            "{DESIGN}a = elementof(reals)\nb = elementof(cartpow(reals, 2))\ninputs = (a, b)\n\
             outputs = logdensityof(Poisson.(exp.(a .+ x * b)), [0, 2, 3])\n"
        ),
        // Scalar laws with a link and with a softmax.
        "eta = elementof(reals)\ninputs = eta\n\
         outputs = logdensityof(Bernoulli(invlogit(eta)), 1)\n"
            .to_owned(),
        "v = elementof(cartpow(reals, 3))\ninputs = v\n\
         outputs = logdensityof(Categorical(softmax(v)), 2)\n"
            .to_owned(),
        // A §09 law with four record fields.
        format!(
            "{DESIGN}reg = standard_module(\"regression\", \"0.1\")\n\
             a = elementof(reals)\nb = elementof(cartpow(reals, 2))\ns = elementof(posreals)\n\
             inputs = (a, b, s)\n\
             outputs = logdensityof(reg.NormalGLM(x, a, b, s), [0.5, 1.0, -0.2])\n"
        ),
        // A joint likelihood over a record of draws.
        "mu = elementof(reals)\ns = elementof(posreals)\ninputs = (mu, s)\n\
         outputs = logdensityof(lawof(record(a = draw(Normal(mu, s)), b = draw(Exponential(s)))), \
         record(a = 0.3, b = 1.2))\n"
            .to_owned(),
    ];
    let mut calls = 0;
    for source in &models {
        let lowered = lower_before_stage(source);
        let rebuilt = round_trip(&lowered);
        assert!(
            rebuilt > 0,
            "nothing projected:\n{}",
            flatppl_syntax::print(&lowered)
        );
        calls += rebuilt;
    }
    assert!(calls >= models.len() * 2, "{calls}");
}

#[test]
fn log_complements_stop_at_supplied_values() {
    let source = |input| {
        let module = lower(&format!(
            "x = elementof(reals)\np = invlogit(x)\nq = 1 - p\ninputs = {input}\noutputs = log(q)"
        ));
        flatppl_syntax::print(&module)
    };
    assert!(source("x").contains("outputs = -softplus(x)"));
    for input in ["p", "q"] {
        assert!(!source(input).contains("softplus"));
    }
}

#[test]
fn vector_links_stop_at_supplied_values() {
    let score = |inputs: &str, values: &str| {
        let m = lower_before_stage(&format!(
            "q=elementof(reals)\np=invlogit(q)\nps={values}\ninputs={inputs}\noutputs=(p,ps,logdensityof(Bernoulli.(ps),[1,0]))"
        ));
        flatppl_optimise::optimise_lowered(&m, None, &RulePolicy::default())
    };
    assert!(score("q", "[p,invlogit(-q)]").is_some());
    assert!(score("p", "[p,p]").is_none());
    assert!(score("ps", "[p,p]").is_none());
    assert!(score("q", "[p,0.5]").is_none());
}

#[test]
fn fixed_counts_use_one_probability_and_omit_empty_terms() {
    let score = |trials: &str, counts: &str| {
        let module = lower_before_stage(&format!(
            "p=elementof(unitinterval)\ninputs=p\noutputs=logdensityof(Binomial.({trials},p),{counts})"
        ));
        let reduced = flatppl_optimise::optimise_lowered(&module, None, &RulePolicy::default())
            .unwrap_or_else(|| panic!("{}", flatppl_syntax::print(&module)));
        flatppl_syntax::print(&reduced)
    };
    let mixed = score("[10,20,30,40,50,60]", "[1,2,3,4,5,6]");
    assert_eq!(mixed.matches("Bernoulli").count(), 2, "{mixed}");
    for data in ["[0,0,0]", "[10,20,30]"] {
        let single = score("[10,20,30]", data);
        assert_eq!(single.matches("Bernoulli").count(), 1, "{single}");
    }
}

#[test]
fn fixed_counts_honor_the_rule_and_reduction_switches() {
    let source =
        "p=elementof(unitinterval)\ninputs=p\noutputs=logdensityof(iid(Binomial(100,p),3),[1,2,3])";
    let module = lower_before_stage(source);
    let rules = RulePolicy::new(&[], &["fixed-counts"]).unwrap();
    assert!(flatppl_optimise::optimise_lowered(&module, None, &rules).is_none());
    let options = LoweringOptions {
        disable_sufficient_statistics: true,
        ..Default::default()
    };
    assert!(flatppl_syntax::print(&lower_with(source, &options)).contains("Binomial"));
}

#[test]
fn fixed_counts_respect_input_boundaries_and_support() {
    for source in [
        "inputs = (p,k)\noutputs = logdensityof(iid(Binomial(100,p),3),k)",
        "inputs = (p,n)\noutputs = logdensityof(Binomial.(n,p),k)",
        "inputs = p\noutputs = logdensityof(Binomial.(n,[p,0.2,p]),k)",
        "inputs = p\noutputs = logdensityof(Binomial.(n,p),[11,0,0])",
    ] {
        let lowered = lower_before_stage(&format!(
            "p=elementof(unitinterval)\nk=[1,2,3]\nn=[10,20,30]\n{source}"
        ));
        assert!(
            flatppl_optimise::optimise_lowered(&lowered, None, &RulePolicy::default()).is_none(),
            "{source}"
        );
    }
}

#[test]
fn shared_shape_keeps_the_zero_count_law_and_tail_multiplicities() {
    for law in ["NegativeBinomial2.(x,r)", "NegativeBinomial.(r,x)"] {
        let m = lower_before_stage(&format!(
            "x=elementof(cartpow(posreals,8))\nr=elementof(posreals)\ninputs=(x,r)\noutputs=logdensityof({law},[0,2,1,3,2,0,1,2])"
        ));
        let reduced = flatppl_optimise::optimise_fixed_counts(&m).expect("compact counts");
        let text = flatppl_syntax::print(&reduced);
        assert!(
            text.contains("6.0 * log(r)") && text.contains("[4.0, 1.0]"),
            "{text}"
        );
        assert!(
            text.contains("builtin_logdensityof.(NegativeBinomial") && text.contains(", 0)"),
            "{text}"
        );
    }
}

#[test]
fn count_tails_leave_other_scores_for_their_native_derivatives() {
    let m = lower_before_stage(
        "x=elementof(cartpow(posreals,4))\nr=elementof(posreals)\np=elementof(unitinterval)\n\
         inputs=(x,r,p)\noutputs=logdensityof(NegativeBinomial2.(x,r),[0,1,1,2]) + \
         logdensityof(Binomial.([10,20,30],p),[1,2,3]) + logdensityof(Poisson(exp(r)),1)",
    );
    let reduced = flatppl_optimise::optimise_count_tails(&m, &RulePolicy::default()).unwrap();
    let text = flatppl_syntax::print(&reduced);
    assert!(text.contains("3.0 * log(r)"), "{text}");
    assert!(text.contains("builtin_logdensityof.(Binomial"), "{text}");
    assert!(text.contains("builtin_logdensityof(Poisson"), "{text}");
    let disabled = RulePolicy::new(&["fixed-counts.negative-binomial"], &[]).unwrap();
    assert!(flatppl_optimise::optimise_count_tails(&m, &disabled).is_none());
}

#[test]
fn count_tails_keep_only_occupied_terms_on_stablehlo() {
    use flatppl_optimise::{Dtype, Target, optimise_stablehlo};
    for (counts, positive) in [("[0,0,0,0]", false), ("[1,0,1,1]", true)] {
        let m = lower_before_stage(&format!(
            "x=elementof(cartpow(posreals,4))\nr=elementof(posreals)\ninputs=(x,r)\noutputs=logdensityof(NegativeBinomial2.(x,r),{counts})"
        ));
        let optimise = |enabled| optimise_stablehlo(&m, None, Target::Cpu, Dtype::F64, enabled);
        assert!(optimise(false).is_none());
        assert!(optimise_stablehlo(&m, None, Target::Gpu, Dtype::F64, true).is_none());
        let text = flatppl_syntax::print(&optimise(true).expect("compact counts"));
        assert_eq!(text.contains("3.0 * log(r)"), positive, "{text}");
        assert!(!text.contains("r - 1.0"), "{text}");
    }
}

#[test]
fn count_tails_require_fixed_small_counts_and_one_shape() {
    for (inputs, law, y) in [
        ("(x,r,y)", "NegativeBinomial2.(x,r)", "y"),
        ("(x,r)", "NegativeBinomial2.(x,x)", "y"),
        ("(x,r)", "NegativeBinomial2.(x,r)", "[0,2,1,7,2,0,1,2]"),
        ("(x,r)", "NegativeBinomial2.(x,r)", "[0,2,1,-1,2,0,1,2]"),
        (
            "(x,r)",
            "NegativeBinomial.(r,x)",
            "[0,2,1,1000000000,2,0,1,2]",
        ),
    ] {
        let m = lower_before_stage(&format!(
            "x=elementof(cartpow(posreals,8))\nr=elementof(posreals)\ny=[0,2,1,3,2,0,1,2]\ninputs={inputs}\noutputs=logdensityof({law},{y})"
        ));
        assert!(flatppl_optimise::optimise_fixed_counts(&m).is_none());
    }
}

#[test]
fn the_lowered_stage_does_not_run_without_a_ruleset_to_match() {
    let lowered = lower_before_stage(&format!(
        "{DESIGN}b = elementof(cartpow(reals, 2))\ninputs = b\n\
         outputs = logdensityof(Normal.(x * b, 1.5), [1.0, 0.0, 1.0])\n"
    ));
    assert!(flatppl_optimise::optimise_lowered(&lowered, None, &RulePolicy::default()).is_none());
    // Forced, the run finds no cheaper form and keeps the module.
    assert!(
        flatppl_optimise::optimise_lowered_forced(&lowered, None, &RulePolicy::default())
            .is_none_or(|out| flatppl_syntax::print(&out) == flatppl_syntax::print(&lowered))
    );
}

/// A predictor without a design, so the §09 regression laws do not claim it.
const VECTOR: &str = "v = elementof(cartpow(reals, 3))\ninputs = v\n";

#[test]
fn mapped_logit_scores_respect_the_probability_boundary() {
    let source = "x = elementof(cartpow(reals,4))\n\
                  p = invlogit.(array(x,[2,2],[1,2]))\n\
                  inputs = p\n\
                  outputs = logdensityof(Bernoulli.(p),array([false,1,true,0],[2,2],[1,2]))";
    let after = flatppl_syntax::print(&lower(source));
    assert!(after.contains("Bernoulli"), "{after}");
    let live = source.replace("inputs = p", "inputs = x");
    let before = lower_before_stage(&live);
    round_trip(&before);
    let after = flatppl_syntax::print(&lower(&live));
    assert!(
        !after.contains("Bernoulli") && after.contains("log1p"),
        "{after}"
    );
}

#[test]
fn bernoulli_logit_scores_survive_a_discrete_pushforward() {
    // The inverse of exp maps the atom at 1.0 back to a real-valued zero.
    // The inline and named scores must all stay finite at x = 800.
    let source = "x = elementof(reals)\np = invlogit(x)\ninputs = x\n\
                  outputs = (p,logdensityof(pushfwd(exp,Bernoulli(invlogit(x))),1.0),\
                             logdensityof(Bernoulli(p),false),logdensityof(Bernoulli(p),0))";
    let after = flatppl_syntax::print(&lower(source));
    assert!(
        !after.contains("Bernoulli") && after.contains("log1p"),
        "{after}"
    );
}

#[test]
fn log_links_preserve_the_integer_support_of_discrete_laws() {
    for (family, law) in [
        ("Poisson", "Poisson(exp(a))"),
        ("Binomial", "Binomial(5,invlogit(a))"),
    ] {
        let score = format!("a = elementof(reals)\ninputs = a\noutputs = logdensityof({law}, 0.5)");
        let after = flatppl_syntax::print(&lower(&score));
        assert!(after.contains(family), "{after}");
    }
}

#[test]
fn binomial_logit_recognizes_shared_trials_and_named_probabilities() {
    let source = "x = elementof(cartpow(reals,[2,2]))\np = invlogit.(x)\nq = p\ninputs = x\n\
                  outputs = (p,logdensityof(Binomial.(2,q),array([0,1,1,0],[2,2],[1,2])),\
                             logdensityof(Binomial.(2,invlogit.(x)),array([0,1,1,0],[2,2],[1,2])))";
    let after = flatppl_syntax::print(&lower(source));
    assert!(
        !after.contains("Binomial") && after.contains("logbeta"),
        "{after}"
    );
    let external = source.replace("inputs = x", "inputs = (x,q)");
    let after = flatppl_syntax::print(&lower(&external));
    assert!(
        after.contains("Binomial") && after.contains("logbeta"),
        "{after}"
    );
}

#[test]
fn binomial_logit_recognizes_positive_trial_vectors() {
    for data in [
        "n = [2,3,5]",
        "years = table(load_data(\"data.json\",cartprod(N=cartpow(posintegers,3))))\nn=years.N",
    ] {
        let source = format!(
            "{data}\n{VECTOR}p = invlogit.(v)\n\
             outputs = (logdensityof(Binomial.(n,p),[2,0,4]),\
                        logdensityof(Binomial.(n,invlogit.(v)),[1,1,1]))"
        );
        let after = flatppl_syntax::print(&lower(&source));
        assert!(
            after.contains("log1p") && !after.contains("Binomial"),
            "{after}"
        );
        let supplied = source.replace("inputs = v", "inputs = (n,v)");
        let after = flatppl_syntax::print(&lower(&supplied));
        assert!(
            after.contains("Binomial") && !after.contains("log1p"),
            "{after}"
        );
        let supplied = source.replace("inputs = v", "inputs = (p,v)");
        let after = flatppl_syntax::print(&lower(&supplied));
        assert!(
            after.contains("Binomial") && after.contains("log1p"),
            "{after}"
        );
    }
    for (n, y) in [("[0,3,5]", "[0,2,4]"), ("[2,3,5]", "[0.5,2.0,4.0]")] {
        let source = format!("{VECTOR}outputs = logdensityof(Binomial.({n},invlogit.(v)),{y})");
        let after = flatppl_syntax::print(&lower(&source));
        assert!(after.contains("Binomial"), "{after}");
    }
}

#[test]
fn binomial_logit_keeps_large_trial_coefficients_for_runtime_counts() {
    // At k = 1 the coefficient is log(n), even when f32 rounds n + 1 to n.
    let source = "n = [1000, 16777216, 2147483647]\n\
                  v = elementof(cartpow(reals, 3))\ny = external(cartpow(integers, 3))\n\
                  inputs = (v, y)\noutputs = logdensityof(Binomial.(n, invlogit.(v)), y)";
    let lowered = lower(source);
    flatppl_determinizer::is_flatpdl(&lowered).unwrap();
    let text = flatppl_syntax::print(&lowered);
    assert!(
        text.contains(".logbeta.") && !text.contains("loggamma"),
        "{text}"
    );
}

#[test]
fn link_laws_lower_to_their_stable_forms() {
    // (model, names the stable form keeps, names it removes)
    let cases = [
        (
            "x = elementof(reals)\ninputs = x\noutputs = log(invlogit(x))\n".to_owned(),
            &["softplus"][..],
            &["invlogit"][..],
        ),
        (
            format!("{VECTOR}outputs = log.(invlogit.(v))\n"),
            &["softplus"][..],
            &["invlogit"][..],
        ),
        (
            "x = elementof(reals)\ninputs = x\noutputs = log(1.0 - invlogit(x))\n".to_owned(),
            &["softplus"][..],
            &["invlogit"][..],
        ),
        (
            format!("{VECTOR}outputs = log.(1 .- invlogit.(v))\n"),
            &["softplus"][..],
            &["invlogit"][..],
        ),
        (
            format!("{VECTOR}outputs = logdensityof(Bernoulli.(invlogit.(v)), [1, 0, 1])\n"),
            &["log1p", "abs"][..],
            &["Bernoulli", "invlogit"][..],
        ),
        (
            format!("{VECTOR}outputs = logdensityof(Binomial.(5, invlogit.(v)), [2, 0, 5])\n"),
            &["log1p", "abs"][..],
            &["Binomial", "invlogit"][..],
        ),
        (
            format!("{VECTOR}outputs = logdensityof(Poisson.(exp.(v)), [0, 2, 3])\n"),
            &["exp", "ifelse"][..],
            &["Poisson"][..],
        ),
        (
            "hep = standard_module(\"particle-physics\", \"0.1\")\n\
             eta = elementof(reals)\ninputs = eta\n\
             outputs = logdensityof(hep.ContinuedPoisson(exp(eta)), 2.5)\n"
                .to_owned(),
            &["exp", "ifelse"][..],
            &["ContinuedPoisson"][..],
        ),
        (
            "eta = elementof(reals)\ninputs = eta\n\
             outputs = logdensityof(Bernoulli(invlogit(eta)), 1)\n"
                .to_owned(),
            &["log1p", "abs"][..],
            &["Bernoulli", "invlogit"][..],
        ),
        (
            "v = elementof(cartpow(reals, 3))\ninputs = v\n\
             outputs = logdensityof(Categorical(softmax(v)), 2)\n"
                .to_owned(),
            &["logsoftmax"][..],
            &["Categorical"][..],
        ),
        (
            "v = elementof(cartpow(reals, 3))\ninputs = v\n\
             outputs = logdensityof(Categorical0(softmax(v)), 0)\n"
                .to_owned(),
            &["logsoftmax", "get0"][..],
            &["Categorical0"][..],
        ),
    ];
    for (source, kept, removed) in &cases {
        let before = flatppl_syntax::print(&lower_before_stage(source));
        let after = flatppl_syntax::print(&lower(source));
        for name in *removed {
            assert!(before.contains(name), "{name} before the stage:\n{before}");
            assert!(!after.contains(name), "{name} after the stage:\n{after}");
        }
        for name in *kept {
            assert!(after.contains(name), "{name}:\n{after}");
        }
    }
}

/// Laws that share one link parameter all take their stable form, whichever is
/// written first.
#[test]
fn laws_that_share_a_link_parameter_all_lower_to_their_stable_forms() {
    let eta = "eta = elementof(reals)\ninputs = eta\n";
    let cases = [
        (
            format!(
                "{eta}outputs = logdensityof(Bernoulli(invlogit(eta)), 1) + \
                 logdensityof(Bernoulli(invlogit(eta)), 0)\n"
            ),
            "Bernoulli",
        ),
        (
            format!(
                "{eta}outputs = (logdensityof(Poisson(exp(eta)), 1), \
                 logdensityof(Poisson(exp(eta)), 3))\n"
            ),
            "Poisson",
        ),
        (
            format!(
                "{VECTOR}outputs = logdensityof(iid(Categorical(softmax(v)), 6), \
                 [1, 1, 2, 2, 3, 3])\n"
            ),
            "Categorical",
        ),
        (
            format!(
                "{VECTOR}outputs = logdensityof(Bernoulli.(invlogit.(v)), [1, 0, 1]) + \
                 logdensityof(Bernoulli.(invlogit.(v)), [0, 0, 1])\n"
            ),
            "Bernoulli",
        ),
    ];
    for (source, law) in &cases {
        let before = flatppl_syntax::print(&lower_before_stage(source));
        let after = flatppl_syntax::print(&lower(source));
        assert!(before.contains(law), "{law} before the stage:\n{before}");
        assert!(!after.contains(law), "{law} after the stage:\n{after}");
    }
}

/// Without the reductions the stage still runs. A caller that prepares the
/// likelihood later skips it while determinizing and runs it after preparing.
#[test]
fn the_stage_follows_the_reductions_wherever_they_run() {
    let source = format!("{VECTOR}outputs = logdensityof(Bernoulli.(invlogit.(v)), [1, 0, 1])\n");
    let without_reductions = flatppl_syntax::print(&lower_with(
        &source,
        &LoweringOptions {
            disable_sufficient_statistics: true,
            ..LoweringOptions::default()
        },
    ));
    assert!(
        !without_reductions.contains("Bernoulli"),
        "{without_reductions}"
    );
    // A grouped Poisson factor that preparation reduces beside a link law
    // that it leaves to the stage.
    let source = "a = elementof(cartpow(interval(-1, 1), 3))\nb = elementof(interval(-1, 1))\n\
                  g = external(cartpow(integers, 8))\ny = external(cartpow(integers, 8))\n\
                  inputs = (a, b, g, y)\n\
                  outputs = logdensityof(Poisson.(exp.(a[g] .+ b)), y) + \
                  logdensityof(Bernoulli(invlogit(b)), 1)\n";
    let deferred = LoweringOptions {
        disable_sufficient_statistics: true,
        disable_lowered_stage: true,
        ..LoweringOptions::default()
    };
    let module = lower_with(source, &deferred);
    assert!(flatppl_syntax::print(&module).contains("Bernoulli"));
    let prepared =
        flatppl_determinizer::prepare_likelihood(&module, &["g".into(), "y".into()]).unwrap();
    assert!(!prepared.summaries.is_empty());
    let staged = flatppl_determinizer::lowered_stage(
        &prepared.score,
        &LoweringOptions::default(),
        &RulePolicy::default(),
    )
    .expect("the stage rewrites the prepared score");
    let staged = flatppl_syntax::print(&staged);
    assert!(
        !staged.contains("Bernoulli") && staged.contains("log1p"),
        "{staged}"
    );
}

/// The sufficient-statistics reducers keep a link under their own guard and
/// write the log of a rate. The stage reads through both.
#[test]
fn reduced_iid_laws_reach_the_link_rules() {
    let bernoulli = flatppl_syntax::print(&lower(
        "eta = elementof(reals)\ninputs = eta\n\
         outputs = logdensityof(iid(Bernoulli(invlogit(eta)), 4), [0, 1, 1, 0])\n",
    ));
    assert!(!bernoulli.contains("Bernoulli"), "{bernoulli}");
    assert!(bernoulli.contains("log1p"), "{bernoulli}");
    let poisson = flatppl_syntax::print(&lower(
        "eta = elementof(reals)\ninputs = eta\n\
         outputs = logdensityof(iid(Poisson(exp(eta)), 4), [0, 1, 2, 3])\n",
    ));
    assert!(!poisson.contains("log("), "{poisson}");
}

/// A Binomial trial count the rules cannot prove a whole number keeps its law.
#[test]
fn a_binomial_count_without_a_proof_keeps_its_law() {
    let source = "n = elementof(cartpow(nonnegintegers, 3))\nv = elementof(cartpow(reals, 3))\n\
                  inputs = (n, v)\n\
                  outputs = logdensityof(Binomial.(n, invlogit.(v)), [2, 0, 5])\n";
    let after = flatppl_syntax::print(&lower(source));
    assert!(after.contains("Binomial"), "{after}");
}

/// Round trip and forced-run time over printed lowered modules, one `.flatppl`
/// or `.out` file each. `FLATPPL_LOWERED_CORPUS` lists their directories,
/// separated by `:`. `FLATPPL_LOWERED_DISABLE` lists `--disable-egglog`
/// selectors for the forced run, separated by `,`.
#[test]
#[ignore = "reads a corpus of lowered texts named by FLATPPL_LOWERED_CORPUS"]
fn a_corpus_of_lowered_modules_rebuilds_unchanged() {
    let dirs = std::env::var("FLATPPL_LOWERED_CORPUS")
        .expect("FLATPPL_LOWERED_CORPUS names the corpus directories");
    let mut files = 0;
    let mut projected = 0;
    let mut mismatches = vec![];
    let mut unreadable = vec![];
    let mut times = vec![];
    let mut triggered = std::time::Duration::ZERO;
    let mut triggered_times = vec![];
    let mut rewritten = 0;
    let policy = RulePolicy::from_selectors(
        std::env::var("FLATPPL_LOWERED_DISABLE")
            .unwrap_or_default()
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap_or_else(|e| panic!("{s}: {e:?}"))),
    );
    for dir in dirs.split(':').filter(|d| !d.is_empty()) {
        let mut entries: Vec<_> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("{dir}: {e}"))
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|ext| ext == "flatppl" || ext == "out")
            })
            .collect();
        entries.sort();
        for path in entries {
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            let Ok(mut module) = flatppl_syntax::parse(&text) else {
                unreadable.push(path.display().to_string());
                continue;
            };
            let _ = flatppl_infer::infer(&mut module);
            files += 1;
            match flatppl_optimise::lowered_roundtrip(&module, None) {
                Some((rebuilt, calls)) => {
                    if flatppl_syntax::print(&rebuilt) != flatppl_syntax::print(&module) {
                        mismatches.push(path.display().to_string());
                    }
                    if calls > 0 {
                        projected += 1;
                    }
                }
                None => unreadable.push(format!("{} (no projection)", path.display())),
            }
            let start = std::time::Instant::now();
            let _ = flatppl_optimise::optimise_lowered_forced(&module, None, &policy);
            times.push((start.elapsed(), path.display().to_string()));
            // The stage as the determinizer runs it, behind its trigger.
            let start = std::time::Instant::now();
            let changed = flatppl_optimise::optimise_lowered(&module, None, &policy).is_some();
            let elapsed = start.elapsed();
            rewritten += usize::from(changed);
            triggered += elapsed;
            triggered_times.push((elapsed, changed, path.display().to_string()));
        }
    }
    times.sort();
    let total: std::time::Duration = times.iter().map(|(t, _)| *t).sum();
    eprintln!(
        "lowered corpus: {files} modules, {projected} with projected calls, {} mismatches, \
         {} unreadable or not projected",
        mismatches.len(),
        unreadable.len()
    );
    eprintln!(
        "forced lowered stage: total {total:?}; behind the trigger: total {triggered:?}, \
         {rewritten} modules rewritten"
    );
    for (time, path) in times.iter().rev().take(5) {
        eprintln!("  {time:?} {path}");
    }
    triggered_times.sort();
    eprintln!("behind the trigger, longest:");
    for (time, changed, path) in triggered_times.iter().rev().take(12) {
        eprintln!("  {time:?} rewritten {changed} {path}");
    }
    for path in &unreadable {
        eprintln!("  not projected: {path}");
    }
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}
