//! `disintegrate` of a `jointchain` splits along its last kernel, and of a
//! `joint` along any whole components (spec §06 "Structural disintegration"). Oracle values are closed-form log densities
//! computed independently with scipy.stats, and the gradients symbolically.

use flatppl_wasm_api::prepare_inference_target_str;
use serde_json::{Value, json};

/// Whether `predicate` folds to `true` once the module is determinized.
fn holds(model: &str, predicate: &str) -> Result<(), String> {
    let source = format!("{model}\noutputs = {predicate}\n");
    let mut module = flatppl_syntax::parse(&source).map_err(|error| error.message)?;
    let _ = flatppl_infer::infer(&mut module);
    let output = module.symbol("outputs").unwrap();
    let module = flatppl_determinizer::determinize_with_options(
        &module,
        &flatppl_infer::ModuleBundle::new(),
        Some(&[output]),
        &Default::default(),
    )
    .map_err(|error| error.reason)?;
    let text = flatppl_stablehlo::emit(
        &module,
        flatppl_stablehlo::Mode::LogDensity,
        &flatppl_stablehlo::EmitOptions {
            dtype: flatppl_stablehlo::Dtype::F64,
            ..Default::default()
        },
    )
    .map_err(|error| error.to_string())?;
    if text.contains("stablehlo.constant dense<true>") {
        Ok(())
    } else {
        Err(format!("predicate does not hold: {predicate}\n{text}"))
    }
}

fn near(expression: &str, oracle: f64) -> String {
    format!("abs(({expression}) - ({oracle:?})) < 1e-9")
}

/// The positional record-family chain of the playground's feature test.
const RECORD_CHAIN: &str = "\
theta1 ~ Normal(mu = 0, sigma = 1)
theta2 = draw(Exponential(rate = 1))
f_a = par -> 2.5 * par
f_b = fn(abs(_) * _)
beta1 = 2 * theta2
a = f_a(par = beta1)
b = f_b(theta1, theta2)
obs_dist = joint(obs = iid(Normal(mu = a, sigma = b), 10))
prior = lawof(record(theta1 = theta1, theta2 = theta2))
forward_kernel = functionof(obs_dist, theta1 = theta1, theta2 = theta2)
joint_model = jointchain(prior, forward_kernel)
forward_kernel2, prior2 = disintegrate([\"obs\"], joint_model)
observed_data = [1.2, 3.4, 5.1, 2.8, 4.0, 3.7, 5.5, 2.1, 4.3, 3.9]
L = likelihoodof(forward_kernel2, record(obs = observed_data))
posterior = bayesupdate(L, prior2)";

#[test]
fn a_record_chain_splits_into_its_kernel_and_base() {
    // log N(t1; 0, 1) + log Exp(t2; 1) + Σ log N(x_i; 5 t2, |t1| t2).
    for (t1, t2, oracle) in [
        (1.3, 0.8, -19.95803099678421),
        (-0.5, 2.0, -224.68332386525145),
    ] {
        let expression = format!(
            "logdensityof(forward_kernel2(theta1 = {t1:?}, theta2 = {t2:?}), \
             record(obs = observed_data)) + logdensityof(prior2, record(theta1 = {t1:?}, \
             theta2 = {t2:?}))"
        );
        holds(RECORD_CHAIN, &near(&expression, oracle)).unwrap();
    }
}

#[test]
fn a_keyword_chain_splits_by_label() {
    let model = "\
step(r) = Normal(r.mu, 2.0)
chain = jointchain(mu = Normal(0.0, 1.0), y = step)
k, marg = disintegrate([\"y\"], chain)
kb, marg2 = disintegrate(\"y\", chain)";
    // log N(0.3; 0, 1) and log N(1.1; 0.3, 2).
    holds(
        model,
        &near(
            "logdensityof(k(mu = 0.3), record(y = 1.1)) + logdensityof(marg, record(mu = 0.3))",
            -2.6560242469692907,
        ),
    )
    .unwrap();
    holds(
        model,
        &near("logdensityof(kb(mu = 0.3), 1.1)", -1.6920857137646181),
    )
    .unwrap();
}

#[test]
fn a_positional_chain_takes_its_complement_as_one_vector() {
    let model = "\
chain = jointchain(Exponential(1.0), fn(Normal(1.0, _)))
k, marg = disintegrate([2], chain)
kb, marg2 = disintegrate(2, chain)";
    // log N(0.2; 1, 0.7) and log Exp(0.7; 1).
    holds(
        model,
        &near(
            "logdensityof(k(complement = [0.7]), [0.2]) + logdensityof(marg, [0.7])",
            -1.2153248137557364 - 0.7,
        ),
    )
    .unwrap();
    holds(
        model,
        &near(
            "logdensityof(kb(complement = [0.7]), 0.2)",
            -1.2153248137557364,
        ),
    )
    .unwrap();
}

#[test]
fn a_longer_positional_chain_keeps_its_prefix_as_the_marginal() {
    let model = "\
chain = jointchain(Normal(0.0, 1.0), fn(Normal(_, 1.0)), fn(Normal(sum(_), 1.0)))
k, marg = disintegrate([3], chain)";
    // c | (a, b) ~ N(a + b, 1); (a, b) ~ N(0, 1) ⊗ N(a, 1); at a = 0.4, b = -0.3, c = 1.5.
    holds(
        model,
        &near(
            "logdensityof(k(complement = [0.4, -0.3]), [1.5]) + logdensityof(marg, [0.4, -0.3])",
            -1.8989385332046727 + -2.1628770664093455,
        ),
    )
    .unwrap();
}

#[test]
fn restrict_of_a_chain_scores_the_conditioned_joint() {
    // The spec's own posterior construction (§06 "Measure restriction").
    let model = "\
prior = joint(mu = Normal(0, 1), sigma = Exponential(1))
model_kernel = (mu, sigma) -> joint(obs = iid(Normal(mu, sigma), 5))
obs = [0.9, 0.7, -1.2, 0.3, -0.5]
joint_model = jointchain(prior, model_kernel)
posterior = restrict(joint_model, (obs = obs))";
    // log N(0.2; 0, 1) + log Exp(1.5; 1) + Σ log N(o_i; 0.2, 1.5).
    holds(
        model,
        &near(
            "logdensityof(posterior, record(mu = 0.2, sigma = 1.5))",
            -9.772067850879969,
        ),
    )
    .unwrap();
}

#[test]
fn a_selection_off_the_last_kernel_refuses() {
    let cases = [
        (
            RECORD_CHAIN.replace("[\"obs\"]", "[\"theta1\"]"),
            "splits only along the variates of its last kernel",
        ),
        (
            RECORD_CHAIN.replace("[\"obs\"]", "\"obs\""),
            "bare-name selector",
        ),
        (
            "chain = jointchain(Exponential(1.0), fn(Normal(1.0, _)))\n\
             k, marg = disintegrate([1], chain)\n\
             posterior = bayesupdate(likelihoodof(k, [0.2]), marg)"
                .to_string(),
            "splits only along the variates of its last kernel",
        ),
        (
            "chain = kchain(Exponential(1.0), fn(joint(a = Normal(1.0, _), b = Normal(0.0, _))))\n\
             k, marg = disintegrate([\"b\"], chain)\n\
             posterior = bayesupdate(likelihoodof(k, record(b = 0.2)), marg)"
                .to_string(),
            "has no factor boundary",
        ),
        (
            "chain = jointchain(Normal(0.0, 1.0), fn(Normal(_, 1.0)), fn(Normal(sum(_), 1.0)))\n\
             k, marg = disintegrate([2, 3], chain)\n\
             posterior = bayesupdate(likelihoodof(k, [0.2, 0.3]), marg)"
                .to_string(),
            "write one kernel that draws all the selected variates",
        ),
        (
            "prod = joint(joint(a = Normal(0.0, 1.0)), joint(b = Exponential(2.0), c = Normal(1.0, 0.5)))\n\
             k, marg = disintegrate([\"b\"], prod)\n\
             posterior = bayesupdate(likelihoodof(k, record(b = 0.2)), marg)"
                .to_string(),
            "splits only along whole components",
        ),
        (
            "step(r) = Normal(r, 1.0)\n\
             chain = jointchain(Normal(0.0, 1.0), b = step)\n\
             k, marg = disintegrate([2], chain)\n\
             posterior = bayesupdate(likelihoodof(k, [0.2]), marg)"
                .to_string(),
            "both positional and keyword components",
        ),
        (
            "chain = jointchain(Exponential(1.0), undefined_kernel)\n\
             k, marg = disintegrate([2], chain)\n\
             posterior = bayesupdate(likelihoodof(k, [0.2]), marg)"
                .to_string(),
            "the `jointchain` variate type is unresolved",
        ),
        (
            "chain = jointchain(Exponential(1.0), Exponential)\n\
             k, marg = disintegrate([2], chain)\n\
             posterior = bayesupdate(likelihoodof(k, [0.2]), marg)"
                .to_string(),
            "the kernel is not a reified callable",
        ),
    ];
    for (model, reason) in cases {
        let error = holds(
            &model,
            "logdensityof(posterior, record(theta1 = 1.0, theta2 = 1.0))",
        )
        .or_else(|_| holds(&model, "logdensityof(posterior, [1.0])"))
        .expect_err("the split must refuse");
        assert!(error.contains(reason), "{error}");
    }
}

const KEYWORD_PRODUCT: &str = "\
prod = joint(a = Normal(0.0, 1.0), b = Exponential(2.0), c = Normal(1.0, 0.5))
k, marg = disintegrate([\"c\", \"a\"], prod)
kb, margb = disintegrate(\"b\", prod)";

#[test]
fn a_keyword_product_splits_along_any_components() {
    // log N(0.3; 0, 1) + log N(1.2; 1, 0.5) and log Exp(0.7; rate 2).
    holds(
        KEYWORD_PRODUCT,
        &near(
            "logdensityof(k(b = 0.7), record(a = 0.3, c = 1.2)) + logdensityof(marg, record(b = 0.7))",
            -1.9765827052894545,
        ),
    )
    .unwrap();
    holds(
        KEYWORD_PRODUCT,
        &near(
            "logdensityof(kb(a = 0.3, c = 1.2), 0.7) + logdensityof(margb, record(a = 0.3, c = 1.2))",
            -1.9765827052894545,
        ),
    )
    .unwrap();
    // The kernel ignores its input.
    holds(
        KEYWORD_PRODUCT,
        &near(
            "logdensityof(kb(a = -2.0, c = 5.0), 0.7)",
            -0.7068528194400546,
        ),
    )
    .unwrap();
}

#[test]
fn a_positional_product_splits_along_any_components() {
    let model = "\
prod = joint(Normal(0.0, 1.0), Exponential(2.0), Normal(1.0, 0.5))
k, marg = disintegrate([1, 3], prod)
kb, margb = disintegrate(2, prod)
recs = joint(joint(a = Normal(0.0, 1.0)), joint(b = Exponential(2.0), c = Normal(1.0, 0.5)))
kr, margr = disintegrate([\"b\", \"c\"], recs)";
    for expression in [
        "logdensityof(k(complement = [0.7]), [0.3, 1.2]) + logdensityof(marg, [0.7])",
        "logdensityof(kb(complement = [0.3, 1.2]), 0.7) + logdensityof(margb, [0.3, 1.2])",
        "logdensityof(kr(a = 0.3), record(b = 0.7, c = 1.2)) + logdensityof(margr, record(a = 0.3))",
    ] {
        holds(model, &near(expression, -1.9765827052894545)).unwrap();
    }
}

#[test]
fn the_spec_examples_of_structural_disintegration_score() {
    // §06 "Structural disintegration": log N(0.5; 0, 2) + log N(2.1; 0.5, 1).
    let split = "\
sigma = 1.0
a ~ Normal(mu = 0.0, sigma = 2.0)
b ~ Normal(mu = a, sigma = sigma)
joint_model = lawof(record(a = a, b = b))
forward_kernel, prior = disintegrate([\"b\"], joint_model)
obs = record(b = 2.1)
L = likelihoodof(forward_kernel, obs)
posterior = bayesupdate(L, prior)";
    holds(
        split,
        &near(
            "logdensityof(posterior, record(a = 0.5))",
            -3.842274246969291,
        ),
    )
    .unwrap();
    // §06 "Measure restriction", prior parameter pinning: log N(0.2; 0, 1) + log Exp(0.8; 1).
    let pinning = "\
prior = joint(mu = Normal(0, 1), sigma = Exponential(1))
restricted_prior = restrict(prior, (sigma = 0.8))";
    holds(
        pinning,
        &near(
            "logdensityof(restricted_prior, record(mu = 0.2))",
            -1.7389385332046727,
        ),
    )
    .unwrap();
}

fn prepare(source: &str, target: &str) -> Value {
    let request = json!({"source":source,"target":target});
    let response: Value =
        serde_json::from_str(&prepare_inference_target_str(&request.to_string()).unwrap()).unwrap();
    assert!(response.get("error").is_none(), "{response}");
    response
}

/// Whether `predicate` holds for the prepared target at the free coordinate `q`.
fn target_holds(target: &Value, q: &str, predicate: &str) {
    let source = format!("m=load_module(\"target\",q={q})\noutputs={predicate}\n");
    let mut module = flatppl_syntax::parse(&source).unwrap();
    let sources = serde_json::from_value(json!({"target":target["source"]})).unwrap();
    let bundle = flatppl_mathdoc::render::resolve_bundle(
        &module,
        "test.flatppl",
        &sources,
        &Default::default(),
    )
    .unwrap();
    let _ = flatppl_infer::infer_module(&mut module, &bundle, flatppl_infer::Level::Shape);
    let output = module.symbol("outputs").unwrap();
    let module = flatppl_determinizer::determinize_with_options(
        &module,
        &bundle,
        Some(&[output]),
        &Default::default(),
    )
    .unwrap();
    let text = flatppl_stablehlo::emit(
        &module,
        flatppl_stablehlo::Mode::LogDensity,
        &flatppl_stablehlo::EmitOptions {
            dtype: flatppl_stablehlo::Dtype::F64,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        text.contains("stablehlo.constant dense<true>"),
        "{predicate}\n{text}"
    );
}

#[test]
fn the_record_chain_posterior_prepares_a_gradient_target() {
    let target = prepare(RECORD_CHAIN, "posterior");
    assert_eq!(target["dimension"], 2);
    // q = (theta1, log theta2). The value adds the chart's log-Jacobian q2.
    for (q, value, d1, d2) in [
        (
            "[1.3, log(0.8)]",
            -20.181174548098422,
            3.026923076923077,
            -8.967899408284024,
        ),
        ("[-0.5, log(2.0)]", -223.99017668469145, -829.3, -226.1),
    ] {
        target_holds(
            &target,
            q,
            &format!(
                "land(abs(m.outputs.value - ({value:?})) < 1e-9, \
                 land(abs(m.outputs.grad[1] - ({d1:?})) < 1e-8, \
                 abs(m.outputs.grad[2] - ({d2:?})) < 1e-8))"
            ),
        );
    }
}
