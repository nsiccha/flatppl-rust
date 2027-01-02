//! Closed-form values of language derivative products, read from the folded StableHLO.

use flatppl_core::{Node, Scalar};
use flatppl_host::{Context, Dtype, EmitOptions, Target};

fn options(target: Target) -> EmitOptions {
    EmitOptions {
        dtype: Dtype::F64,
        target,
        restrict_enzyme_compatible: false,
        ..EmitOptions::default()
    }
}

/// The cells of the single constant the folded query returns.
fn folded(source: &str) -> Vec<f64> {
    let query = Context::default()
        .parse(source, None, None)
        .unwrap_or_else(|error| panic!("{source}: {error}"));
    let mut cells = None;
    for target in [Target::Cpu, Target::Gpu] {
        let text = query
            .compile(&options(target))
            .unwrap_or_else(|error| panic!("{source}: {error}"))
            .stablehlo;
        let found = constant(&text).unwrap_or_else(|| panic!("{source}: not folded\n{text}"));
        if let Some(previous) = &cells {
            assert_eq!(previous, &found, "{source}: targets differ");
        }
        cells = Some(found);
    }
    cells.unwrap()
}

fn constant(text: &str) -> Option<Vec<f64>> {
    let returned = text
        .lines()
        .find_map(|line| line.trim().strip_prefix("return "))?
        .split([' ', ':', ','])
        .next()?
        .to_string();
    let definition = text
        .lines()
        .find_map(|line| line.trim().strip_prefix(&format!("{returned} = ")))?;
    let value = definition
        .strip_prefix("stablehlo.constant dense<")?
        .rsplit_once("> :")?
        .0;
    if let Some(hex) = value.strip_prefix("\"0x") {
        let bytes: Vec<u8> = (0..hex.len() - 1)
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        return Some(
            bytes
                .chunks(8)
                .map(|cell| f64::from_le_bytes(cell.try_into().unwrap()))
                .collect(),
        );
    }
    Some(
        value
            .trim_matches(['[', ']'])
            .split(',')
            .map(|cell| cell.trim().parse().unwrap())
            .collect(),
    )
}

fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{what}: {got:?} vs {want:?}"
        );
    }
}

#[test]
fn integer_values_have_no_derivative_coordinate() {
    for (source, want) in [
        (
            "x = 2.25\noutputs = gradient(floor(x) + x, x).x\n",
            vec![1.0],
        ),
        (
            "x = 2.25\noutputs = gradient(ceil(x) + x, x).x\n",
            vec![1.0],
        ),
        (
            "x = 2.25\noutputs = gradient(ifelse(floor(x) > 1, x * x, x), x).x\n",
            vec![4.5],
        ),
        (
            "x = 2.25\noutputs = gradient(x ^ floor(x), x).x\n",
            vec![4.5],
        ),
        (
            "x = [1.5, 2.5]\nn = floor.(x)\noutputs = gradient(sum(n .* x), x).x\n",
            vec![1.0, 2.0],
        ),
        (
            "x = [1.5, 2.5]\nn = floor.(x)\noutputs = jvp(n .* x, tangent((x = [1.0, 1.0])), x)\n",
            vec![1.0, 2.0],
        ),
    ] {
        close(&folded(source), &want, source);
    }
}

#[test]
fn a_single_categorical_observation_differentiates_the_selected_log_probability() {
    // d log(p[2]) / dp[2] = 1 / 0.5. The other entries do not enter the score.
    for law in ["Categorical.([p])", "iid(Categorical(p), 1)"] {
        let source = format!(
            "p = [0.25, 0.5, 0.25]\nscore = logdensityof({law}, [2])\noutputs = gradient(score, p).p\n"
        );
        close(&folded(&source), &[0.0, 2.0, 0.0], law);
    }
}

#[test]
fn logit_derivatives_do_not_divide_by_rounded_tail_probabilities() {
    // Both observations have category two. Its probability rounds to zero
    // in f64, but the score gradient is still counts - 2 * softmax(x).
    for (law, y) in [
        ("iid(Categorical0(softmax(x)), 2)", "[1, 1]"),
        ("Categorical.([softmax(x), softmax(x)])", "[2, 2]"),
        ("Multinomial(2, softmax(x))", "[0, 2, 0]"),
    ] {
        let score = format!("x = [0.0, -1000.0, 0.0]\nscore = logdensityof({law}, {y})\n");
        let reverse = format!("{score}outputs = gradient(score, x).x\n");
        let forward = format!("{score}outputs = jvp(score, tangent((x = [1.0, 2.0, -1.0])), x)\n");
        close(&folded(&reverse), &[-1.0, 2.0, -1.0], law);
        close(&folded(&forward), &[4.0], law);
    }
}

#[test]
fn vector_rates_keep_the_log_link_until_the_derivative_boundary() {
    let score = "x = -1000.0\np = exp(x)\nscore = logdensityof(Poisson.([p,p,p]),[1,2,0])\n";
    close(
        &folded(&format!("{score}outputs = gradient(score,x).x")),
        &[3.0],
        "log rate",
    );
    let rate = "x = 0.0\np = exp(x)\nscore = logdensityof(Poisson.([p,p,p]),[1,3,0])\n";
    close(
        &folded(&format!("{rate}outputs = gradient(score,p).p")),
        &[1.0],
        "rate",
    );
    close(
        &folded(&format!(
            "{rate}alias = p\noutputs = gradient(score,alias).alias"
        )),
        &[1.0],
        "rate alias",
    );
}

#[test]
fn off_support_multinomial_counts_have_zero_derivatives() {
    for (p, counts) in [
        ("softmax(x)", "[0, 0]"),
        ("x", "[2, -1]"),
        ("softmax(x)", "[0.5, 0.5]"),
    ] {
        let score =
            format!("x = [0.0, 1.0]\nscore = logdensityof(Multinomial(1, {p}), {counts})\n");
        let reverse = format!("{score}outputs = sum(abs2.(gradient(score, x).x))\n");
        let forward = format!("{score}outputs = jvp(score, tangent((x = [1.0, 3.0])), x)\n");
        close(&folded(&reverse), &[0.0], counts);
        close(&folded(&forward), &[0.0], counts);
    }
}

#[test]
fn off_support_categories_have_zero_derivatives() {
    // At equal logits each valid observation of class two contributes
    // [-1/2, 1/2]. With direct probabilities the contribution is [0, 2].
    for (law, y, gradient, jvp) in [
        ("Categorical(softmax(x))", "0", [0.0, 0.0], 0.0),
        (
            "iid(Categorical0(softmax(x)), 3)",
            "[-1, 1, 2]",
            [-0.5, 0.5],
            1.0,
        ),
        (
            "Categorical.(softmax.([x, x]))",
            "[1.5, 2.0]",
            [-0.5, 0.5],
            1.0,
        ),
        ("Categorical0(x)", "0.5", [0.0, 0.0], 0.0),
        ("iid(Categorical(x), 2)", "[0, 2]", [0.0, 2.0], 6.0),
        ("Categorical0.([x, x])", "[0.5, 1.0]", [0.0, 2.0], 6.0),
    ] {
        let score = format!("x = [0.5, 0.5]\nscore = logdensityof({law}, {y})\n");
        let reverse = format!("{score}outputs = gradient(score, x).x\n");
        let forward = format!("{score}outputs = jvp(score, tangent((x = [1.0, 3.0])), x)\n");
        close(&folded(&reverse), &gradient, law);
        close(&folded(&forward), &[jvp], law);
    }
}

#[test]
fn binomial_callback_masks_only_the_impossible_observation() {
    // At p = 1/2, successes and failures contribute +2 and -2.
    // Excluding k = 2 for n = 1 leaves seven successes and thirteen failures.
    let score = "x = 0.5\nscore(n,p) = logdensityof(iid(Binomial(n,p),3),[0,2,1])\n\
                 s = sum(score.([1,2,4],x))\n";
    let reverse = format!("{score}outputs = gradient(s,x).x");
    let forward = format!("{score}outputs = jvp(s,tangent((x=1.0)),x)");
    close(&folded(&reverse), &[-12.0], score);
    close(&folded(&forward), &[-12.0], score);
}

#[test]
fn binomial_scores_differentiate_only_supported_counts() {
    for (law, y, want) in [
        ("iid(Binomial(2, x), 4)", "[-1.0, 0.5, 3.0, 0.0]", -4.0),
        ("Binomial(2, invlogit(x))", "3", 0.0),
        ("iid(Binomial(2, invlogit(x)), 2)", "[-1.0, 0.5]", 0.0),
        ("iid(Bernoulli(x), 2)", "[2, 1]", 2.0),
        ("Bernoulli(x)", "0.25", 0.0),
        ("Bernoulli(invlogit(x))", "2", 0.0),
        ("Bernoulli(x)", "false", -2.0),
    ] {
        let score = format!("x = 0.5\nscore = logdensityof({law}, {y})\n");
        let reverse = format!("{score}outputs = gradient(score, x).x\n");
        let forward = format!("{score}outputs = jvp(score, tangent((x = 1.0)), x)\n");
        close(&folded(&reverse), &[want], &score);
        close(&folded(&forward), &[want], &score);
    }
}

#[test]
fn continued_poisson_differentiates_nonnegative_real_counts() {
    // At log rate -1000 the rate rounds to zero but the log-rate slope is still y.
    for (score, want) in [
        ("logdensityof(hep.ContinuedPoisson(-x), -1)", 0.0),
        ("logdensityof(hep.ContinuedPoisson(exp(x)), 0.5)", 0.5),
        (
            "logdensityof(iid(hep.ContinuedPoisson(exp(x)), 3), [-1.0, 0.5, 1.5])",
            2.0,
        ),
        ("logdensityof(hep.ContinuedPoisson(exp(-1000.0)), x)", 0.0),
        (
            "sum(builtin_logdensityof.(ContinuedPoisson, record.(rate = exp.([x, x])), [-1.0]))",
            0.0,
        ),
    ] {
        let score = format!(
            "hep = standard_module(\"particle-physics\", \"0.1\")\nx = -1000.0\nscore = {score}\n"
        );
        let reverse = format!("{score}outputs = gradient(score, x).x\n");
        let forward = format!("{score}outputs = jvp(score, tangent((x = 1.0)), x)\n");
        close(&folded(&reverse), &[want], &score);
        close(&folded(&forward), &[want], &score);
    }
}

#[test]
fn poisson_exposure_preserves_a_small_count_residual() {
    let score = "x = 1.0\nscore = logdensityof(Poisson(1000000000.0 * x), 1000000001)\n";
    for expr in ["gradient(score, x).x", "jvp(score, tangent((x = 1.0)), x)"] {
        close(&folded(&format!("{score}outputs = {expr}")), &[1.0], expr);
    }
}

#[test]
fn off_support_poisson_counts_have_zero_derivatives() {
    for y in ["-1", "0.5"] {
        let score = format!("x = 1000.0\nscore = logdensityof(Poisson(exp(x)), {y})\n");
        let reverse = format!("{score}outputs = gradient(score, x).x\n");
        let forward = format!("{score}outputs = jvp(score, tangent((x = 1.0)), x)\n");
        close(&folded(&reverse), &[0.0], y);
        close(&folded(&forward), &[0.0], y);
    }
}

#[test]
fn masked_score_ignores_invalid_categories() {
    let source = "
        x = [0.0, 1.0]
        scores = builtin_logdensityof.(Categorical, record.(p = [x]), [0, 2])
        score = sum(ifelse.([false, true], scores, 0.0))
        outputs = gradient(score, x).x
    ";
    close(&folded(source), &[0.0, 1.0], source);
}

#[test]
fn poisson_batch_sums_only_supported_count_derivatives() {
    for (law, x, grad) in [("Poisson(x)", "2.0", -0.5), ("Poisson(exp(x))", "0.0", 1.0)] {
        let source = format!(
            "x = {x}\nscore = logdensityof(iid({law}, 4), [-1.0, 0.5, 0.0, 3.0])\noutputs = gradient(score, x).x\n"
        );
        close(&folded(&source), &[grad], &source);
    }
}

#[test]
fn nested_products_give_the_derivatives_of_a_cube() {
    // y = x^3 at x = 2: y' = 12, y'' = 12, y''' = 6.
    let cube = "x = 2.0\ny = x * x * x\n";
    for (query, want) in [
        ("d = jvp(y, tangent((x = 1.0)), x)\noutputs = d\n", 12.0),
        (
            "d = jvp(y, tangent((x = 1.0)), x)\noutputs = jvp(d, tangent((x = 1.0)), x)\n",
            12.0,
        ),
        (
            "d = jvp(y, tangent((x = 1.0)), x)\noutputs = untangent(vjp(d, 1.0, x)).x\n",
            12.0,
        ),
        (
            "g = vjp(y, 1.0, x)\noutputs = jvp(untangent(g).x, tangent((x = 1.0)), x)\n",
            12.0,
        ),
        ("outputs = gradient(gradient(y, x).x, x).x\n", 12.0),
        (
            "outputs = gradient(gradient(gradient(y, x).x, x).x, x).x\n",
            6.0,
        ),
    ] {
        let source = format!("{cube}{query}");
        close(&folded(&source), &[want], &source);
    }
    // A direction which is itself a variable: d = v cos(x), so dd/dv = cos(x).
    let compile = |source: &str| {
        Context::default()
            .parse(source, None, None)
            .unwrap()
            .compile(&options(Target::Cpu))
            .unwrap_or_else(|error| panic!("{source}: {error}"))
            .stablehlo
    };
    assert_eq!(
        compile(
            "x = 0.7\nv = 1.3\nd = jvp(sin(x), tangent((x = v)), x)\noutputs = jvp(d, tangent((v = 1.0)), v)\n"
        ),
        compile("x = 0.7\noutputs = cos(x)\n")
    );
}

#[test]
fn hessian_vector_product_of_a_cubic_monomial() {
    // y = x1^2 x2 has Hessian [[2 x2, 2 x1], [2 x1, 0]].
    let source = "x = [3.0, 5.0]\ny = x[1] * x[1] * x[2]\noutputs = jvp(gradient(y, x).x, tangent((x = [1.0, 0.0])), x)\n";
    close(&folded(source), &[10.0, 6.0], source);
    let source = "x = [3.0, 5.0]\ny = x[1] * x[1] * x[2]\noutputs = jvp(gradient(y, x).x, tangent((x = [0.0, 1.0])), x)\n";
    close(&folded(source), &[6.0, 0.0], source);
}

#[test]
fn a_callable_holding_a_gradient_differentiates_at_its_call() {
    // h(t, s) = 2 t s with s held fixed, so h(x, x) = 2 x^2 has slope 4 x.
    let source = "h(t, s) = gradient(t * t * s, t).t\nx = 1.5\noutputs = gradient(h(x, x), x).x\n";
    close(&folded(source), &[6.0], source);
    let source = "h(t, s) = gradient(t * t * s, t).t\nx = 1.5\noutputs = h(x, x)\n";
    close(&folded(source), &[4.5], source);
}

/// Differentiate `y ~ law` and fold the derivative at a given realization of `y`.
fn slope(law: &str, variable: &str, realization: f64) -> f64 {
    let source = format!("{law}\ng = gradient(y, {variable})\n");
    let mut module = flatppl_syntax::parse(&source).unwrap();
    let (diagnostics, bundle) = flatppl_infer::infer_module_with_inputs(
        &mut module,
        flatppl_infer::ModuleBundle::new(),
        flatppl_infer::Level::Shape,
    );
    assert!(
        diagnostics
            .iter()
            .all(|d| d.severity != flatppl_infer::Severity::Error),
        "{law}: {diagnostics:?}"
    );
    let mut expanded = flatppl_autodiff::expand_graph_requests(&module, &bundle)
        .unwrap_or_else(|error| panic!("{law}: {error}"));
    let y = expanded
        .binding_by_name(expanded.symbol("y").unwrap())
        .unwrap();
    let value = expanded.alloc(Node::Lit(Scalar::Real(realization)));
    expanded.set_binding_rhs(y, value);
    let text = flatppl_syntax::print(&expanded);
    assert!(!text.contains("draw("), "{law}: {text}");
    folded(&format!("{text}\noutputs = g.{variable}\n"))[0]
}

#[test]
fn transports_have_their_closed_form_slopes() {
    let ln = f64::ln;
    let cases: &[(&str, &str, f64, f64)] = &[
        // x = lo + (hi - lo) u
        (
            "lo = 1.0\nhi = 4.0\ny ~ Uniform(interval(lo, hi))",
            "lo",
            2.2,
            0.6,
        ),
        (
            "lo = 1.0\nhi = 4.0\ny ~ Uniform(interval(lo, hi))",
            "hi",
            2.2,
            0.4,
        ),
        // x = m - b sign(u - 1/2) log(1 - 2|u - 1/2|)
        ("m = 0.5\nb = 2.0\ny ~ Laplace(m, b)", "m", 1.7, 1.0),
        ("m = 0.5\nb = 2.0\ny ~ Laplace(m, b)", "b", 1.7, 0.6),
        ("m = 0.5\nb = 2.0\ny ~ Laplace(m, b)", "b", -1.0, -0.75),
        // x = l (-log(1 - u))^(1/k)
        ("k = 2.0\nl = 3.0\ny ~ Weibull(k, l)", "l", 1.3, 1.3 / 3.0),
        (
            "k = 2.0\nl = 3.0\ny ~ Weibull(k, l)",
            "k",
            1.3,
            -(1.3 / 2.0) * ln(1.3 / 3.0),
        ),
        // x = s sqrt(-2 log(1 - u))
        ("s = 1.5\ny ~ Rayleigh(s)", "s", 2.0, 2.0 / 1.5),
        // x = m (1 - u)^(-1/a)
        ("a = 3.0\nm = 1.2\ny ~ Pareto(a, m)", "m", 2.0, 2.0 / 1.2),
        (
            "a = 3.0\nm = 1.2\ny ~ Pareto(a, m)",
            "a",
            2.0,
            -(2.0 / 3.0) * ln(2.0 / 1.2),
        ),
        // A scale or location parameter moves the quantile proportionally.
        ("a = 2.5\nr = 1.5\ny ~ Gamma(a, r)", "r", 1.2, -1.2 / 1.5),
        (
            "a = 3.0\nb = 2.0\ny ~ InverseGamma(a, b)",
            "b",
            0.8,
            0.8 / 2.0,
        ),
        (
            "m = 0.3\na = 1.5\nb = 2.5\ny ~ GeneralizedNormal(m, a, b)",
            "m",
            1.1,
            1.0,
        ),
        (
            "m = 0.3\na = 1.5\nb = 2.5\ny ~ GeneralizedNormal(m, a, b)",
            "a",
            1.1,
            0.8 / 1.5,
        ),
    ];
    for &(law, variable, realization, want) in cases {
        let got = slope(law, variable, realization);
        close(
            &[got],
            &[want],
            &format!("{law}: d/d{variable} at {realization}"),
        );
    }
}

#[test]
fn every_transported_law_compiles_for_both_targets() {
    // The backend samples `Uniform` only on a literal support, so its slopes are checked above.
    for (law, variables) in [
        ("Normal(a, b)", "a, b"),
        ("LogNormal(a, b)", "a, b"),
        ("Cauchy(a, b)", "a, b"),
        ("Logistic(a, b)", "a, b"),
        ("Exponential(a)", "a"),
        ("Laplace(a, b)", "a, b"),
        ("Weibull(a, b)", "a, b"),
        ("Rayleigh(a)", "a"),
        ("Pareto(a, b)", "a, b"),
        ("Gamma(a, b)", "a, b"),
        ("ChiSquared(a)", "a"),
        ("InverseGamma(a, b)", "a, b"),
        ("Beta(a, b)", "a, b"),
        ("StudentT(a)", "a"),
        ("GeneralizedNormal(a, b, c)", "a, b, c"),
    ] {
        for (draw, value) in [
            (format!("s = rand({law}, rnginit(7))"), "s[1]"),
            (format!("s = rand(iid({law}, 3), rnginit(7))"), "sum(s[1])"),
        ]
        .into_iter()
        // The closed-form transports of these laws refuse an iid variate before and after this change.
        .filter(|(draw, _)| {
            !draw.contains("iid(")
                || !["LogNormal", "Exponential", "Cauchy", "Logistic"]
                    .iter()
                    .any(|name| law.starts_with(name))
        }) {
            let source = format!(
                "a = elementof(posreals)\nb = elementof(posreals)\nc = elementof(posreals)\n\
                 {draw}\ninputs = (a, b, c)\noutputs = gradient({value}, {variables})\n"
            );
            let query = Context::default()
                .parse(&source, None, None)
                .unwrap_or_else(|error| panic!("{source}: {error}"));
            for target in [Target::Cpu, Target::Gpu] {
                query
                    .compile(&options(target))
                    .unwrap_or_else(|error| panic!("{source}: {error}"));
            }
        }
    }
    for law in [
        "Poisson(a)",
        "Bernoulli(0.5 * a / (1.0 + a))",
        "VonMises(0.0, a)",
    ] {
        let source = format!(
            "a = elementof(posreals)\ns = rand({law}, rnginit(7))\ninputs = a\noutputs = gradient(real(s[1]) * 1.0, a)\n"
        );
        let error = Context::default()
            .parse(&source, None, None)
            .and_then(|query| query.compile(&options(Target::Cpu)))
            .err();
        assert!(
            error.is_some_and(|e| e.to_string().contains("transport")),
            "{law}"
        );
    }
}
