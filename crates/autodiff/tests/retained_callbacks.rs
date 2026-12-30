use flatppl_autodiff::{determinize_query, determinize_query_with_options, gradient, jvp, vjp};
use flatppl_core::Module;
use flatppl_infer::{ModuleBundle, Severity};

fn infer(module: &mut Module) {
    let diagnostics = flatppl_infer::infer(module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
}

fn lower(source: &str) -> Module {
    let mut model = flatppl_syntax::parse(source).unwrap();
    infer(&mut model);
    determinize_query(&model, &ModuleBundle::new()).unwrap()
}

fn check_transforms(source: &str, inputs: &[&str]) {
    let module = lower(source);
    for transform in [gradient, jvp, vjp] {
        let transformed = transform(&module, inputs).unwrap();
        let mut reparsed = flatppl_syntax::parse(&flatppl_syntax::print(&transformed)).unwrap();
        infer(&mut reparsed);
        flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
    }
}

#[test]
fn differentiates_iid_truncated_normal_with_scalar_captures() {
    let source = "
mu = elementof(reals)
sigma = elementof(posreals)
observations = elementof(cartpow(reals, 65))
bounded = normalize(truncate(Normal(mu, sigma), interval(-2.0, 3.0)))
likelihood = likelihoodof(iid(bounded, lengthof(observations)), observations)
inputs = (mu, sigma, observations)
outputs = logdensityof(likelihood, record(mu = mu, sigma = sigma))
";
    check_transforms(source, &["mu", "sigma"]);

    // The native CPU profile retains a distinct compact CDF-difference
    // operation in the same otherwise unoptimised likelihood callback.
    let mut surface = flatppl_syntax::parse(source).unwrap();
    infer(&mut surface);
    let options = flatppl_determinizer::LoweringOptions {
        compact_log_cdf_difference: true,
        ..Default::default()
    };
    let module = determinize_query_with_options(&surface, &ModuleBundle::new(), &options).unwrap();
    assert!(gradient(&module, &["mu", "sigma"]).is_ok());
}

#[test]
fn differentiates_large_broadcasts_of_scalar_helpers() {
    for (setup, expression) in [
        ("", "loggamma(a)"),
        (
            r#"m = standard_module("special-functions", "0.1")"#,
            "m.erfc(a)",
        ),
        ("t = [1.0, 2.0]", "a * t[ifelse(a > 0.0, 1, 2)]"),
    ] {
        check_transforms(
            &format!(
                "{setup}\nx = elementof(cartpow(reals, 33))\nh(a) = {expression}\n\
                 inputs = x\noutputs = sum(h.(x))\n"
            ),
            &["x"],
        );
    }
}

#[test]
fn differentiates_large_callbacks_with_captured_inputs() {
    check_transforms(
        "
x = elementof(cartpow(reals, 33))
b = external(reals)
t = external(cartpow(reals, 2))
h(a) = loggamma(b * a) * t[ifelse(a > 1.0, 1, 2)]
inputs = (x, b, t)
outputs = sum(h.(x))
",
        &["x", "b", "t"],
    );
}

#[test]
fn differentiates_named_callback_arguments_in_signature_order() {
    check_transforms(
        "
x = elementof(cartpow(reals, 33))
b = elementof(reals)
h(a, k) = loggamma(a * k)
inputs = (x, b)
outputs = sum(h.(k = [b], a = x))
",
        &["x", "b"],
    );
}

#[test]
fn differentiates_a_broadcast_scan_without_copying_the_body_per_entry() {
    let model = |weights: &str, inputs: &str| {
        format!(
            "
x = elementof(cartpow(reals, 3))
weights = {weights}
step(acc, i, d) = acc + d.m[i] * d.k
fold(ids, m, k) = scan(step, 0.0, ids, record(m = m, k = k))[lengthof(ids)]
inputs = {inputs}
outputs = sum(broadcast(fold, [[1, 2, 3]], [x], weights))
"
        )
    };
    // Both passive integer data and a differentiable argument can set the frame.
    check_transforms(&model("fill(2, 33)", "x"), &["x"]);
    let active = |n| model(&format!("elementof(cartpow(reals, {n}))"), "(x, weights)");
    check_transforms(&active(33), &["x", "weights"]);
    let size = |n| gradient(&lower(&active(n)), &["x"]).unwrap().node_count();
    assert_eq!(size(33), size(1024));
}

#[test]
fn differentiates_broadcast_polynomial_with_captured_coefficients() {
    check_transforms(
        "
a = elementof(reals)
b = elementof(reals)
points = elementof(cartpow(reals, 64))
evaluate(x, a, b) = polynomial([1.0, a, b], x)
inputs = (a, b, points)
outputs = sum(evaluate.(points, [a], [b]))
",
        &["a", "b", "points"],
    );
}

#[test]
fn differentiates_retained_broadcast_over_scalar_operands() {
    let mut module = flatppl_syntax::parse(
        "
alpha = elementof(reals)
interpolate(lo, hi, x) = ifelse(x > 1.0, exp(x * log(hi)), 1.0 + x * (hi - lo))
inputs = alpha
outputs = broadcast(interpolate, 0.9, 1.15, alpha)
",
    )
    .unwrap();
    infer(&mut module);
    for transform in [gradient, jvp, vjp] {
        let derivative = transform(&module, &["alpha"]).unwrap();
        let mut reparsed = flatppl_syntax::parse(&flatppl_syntax::print(&derivative)).unwrap();
        infer(&mut reparsed);
    }
}

#[test]
fn differentiates_explicit_and_dotted_cumulative_maps() {
    check_transforms(
        "
x = elementof(cartpow(reals, [2, 3]))
rows = indicesof(zeros(2))
prefix(i, x) = cumsum(x[i, :])
sums = rowstack(prefix.(rows, [x]))
vectors = [x[1, :], x[2, :]]
peaks = rowstack(cummax.(vectors))
inputs = x
outputs = sum(sums .* sums) + sum(peaks .* peaks)
",
        &["x"],
    );
}

#[test]
fn differentiates_nested_fixed_event_callbacks() {
    check_transforms(
        "
means = elementof(cartpow(reals, 2))
points = elementof(cartpow(reals, 4))
quadratic(x, m) = -((x - m)^2)
mixture(x, m) = logsumexp(quadratic.(x, m))
inputs = (points, means)
outputs = sum(mixture.(points, [means]))
",
        &["points", "means"],
    );
}

const PROBABILITY_SCAN: &str = "
q = elementof(unitinterval)
high = elementof(unitinterval)
low = elementof(unitinterval)
items = elementof(cartpow(reals, 65))
step(state, r, p) = record(previous = state.next, next = p.low + (p.high - p.low) * invlogit(logit(state.next) + r))
project(state) = state.previous
weights = project.(scan(step, record(previous = q, next = q), items, record(high = high, low = low)))
inputs = (q, high, low, items)
outputs = sum(weights)
";
const SCAN_INPUTS: &[&str] = &["q", "high", "low", "items"];

#[test]
fn differentiates_a_long_projected_probability_scan() {
    check_transforms(PROBABILITY_SCAN, SCAN_INPUTS);
}

#[test]
fn a_two_lag_scan_differentiates_through_the_general_scan() {
    // The one-carry probability rule does not match; the general scan rule does.
    let source = PROBABILITY_SCAN.replace("logit(state.next)", "logit(state.previous)");
    let module = lower(&source);
    let text = flatppl_syntax::print(&gradient(&module, SCAN_INPUTS).unwrap());
    assert!(text.matches("scan(").count() >= 2, "{text}");
    assert!(!text.contains("_ad_state"), "{text}");
}

#[test]
fn differentiates_rectangular_row_maximum() {
    check_transforms(
        "
x = elementof(cartpow(reals, [2, 3]))
rowmax = aggregate(maximum, [.r], x[.r, .c])
inputs = x
outputs = sum(rowmax)
",
        &["x"],
    );
}

#[test]
fn differentiates_independent_normal_rows() {
    check_transforms(
        "
x = elementof(cartpow(cartpow(reals, 4), 3))
scale = elementof(posreals)
parameters = broadcast(record, mu = [[0.0]], sigma = [[scale]])
inputs = (x, scale)
outputs = sum(builtin_logdensityof.(Normal, parameters, x))
",
        &["x", "scale"],
    );
}
