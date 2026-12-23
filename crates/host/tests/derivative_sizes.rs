//! Emitted sizes of derivative queries, and a chain of scalar kernels.

use flatppl_autodiff::{determinize_query, gradient};
use flatppl_host::{Context, Dtype, EmitOptions, Target};
use flatppl_infer::{ModuleBundle, Severity};

fn options() -> EmitOptions {
    EmitOptions {
        dtype: Dtype::F64,
        target: Target::Cpu,
        restrict_enzyme_compatible: false,
        ..EmitOptions::default()
    }
}

fn stablehlo(source: &str) -> String {
    Context::default()
        .parse(source, None, None)
        .unwrap_or_else(|error| panic!("{source}: {error}"))
        .compile(&options())
        .unwrap_or_else(|error| panic!("{source}: {error}"))
        .stablehlo
}

fn gradient_stablehlo(source: &str, wrt: &str) -> String {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}\n{source}"
    );
    let deterministic = determinize_query(&module, &ModuleBundle::new()).unwrap();
    let derivative = gradient(&deterministic, &[wrt]).unwrap();
    stablehlo(&flatppl_syntax::print(&derivative))
}

fn chain(n: usize) -> String {
    // Spec §06: the first kernel receives the base variate itself, later kernels
    // the vector of all variates to their left.
    let steps: String = (1..n)
        .map(|k| match k {
            1 => "step1(prev) = Normal(prev, 1.0)\n".to_string(),
            _ => format!("step{k}(prev) = Normal(prev[{k}], 1.0)\n"),
        })
        .collect();
    let kernels: Vec<_> = (1..n).map(|k| format!("step{k}")).collect();
    format!(
        "mu = elementof(reals)\npt = elementof(cartpow(reals, {n}))\n{steps}\
         jc = jointchain(Normal(mu, 1.0), {})\ninputs = (mu, pt)\n\
         outputs = logdensityof(jc, pt)\n",
        kernels.join(", ")
    )
}

#[test]
fn a_chain_of_scalar_kernels_emits() {
    for n in [2, 3, 8] {
        let text = stablehlo(&chain(n));
        assert!(text.contains("func.func"), "{text}");
    }
}

#[test]
fn a_chain_gradient_grows_linearly() {
    let sizes: Vec<_> = [16, 32, 64]
        .iter()
        .map(|&n| gradient_stablehlo(&chain(n), "mu").len())
        .collect();
    for pair in sizes.windows(2) {
        assert!((pair[1] as f64) < 2.5 * pair[0] as f64, "sizes {sizes:?}");
    }
}

/// Each read's cotangent is one `scatter` of its index, not a mask over the whole vector.
#[test]
fn index_read_gradients_grow_linearly() {
    let model = |n: usize| {
        let terms: Vec<_> = (1..=n).map(|i| format!("x[{i}] * x[{i}]")).collect();
        format!(
            "x = elementof(cartpow(reals, {n}))\ninputs = x\noutputs = {}\n",
            terms.join(" + ")
        )
    };
    let sizes: Vec<_> = [16, 32, 64]
        .iter()
        .map(|&n| gradient_stablehlo(&model(n), "x").len())
        .collect();
    for pair in sizes.windows(2) {
        assert!(
            (pair[1] as f64) < 2.5 * pair[0] as f64,
            "quadratic index-read cotangents: sizes {sizes:?}"
        );
    }
}

#[test]
fn a_chain_scores_the_product_of_its_step_densities() {
    let n = 6;
    let point: Vec<f64> = (0..n).map(|i| 0.4 * i as f64 - 0.7).collect();
    let cells: Vec<_> = point.iter().map(|x| format!("{x:?}")).collect();
    let source = chain(n)
        .replace("mu = elementof(reals)", "mu = 0.3")
        .replace(
            &format!("pt = elementof(cartpow(reals, {n}))"),
            &format!("pt = [{}]", cells.join(", ")),
        )
        .replace("inputs = (mu, pt)\n", "");
    let value = folded_scalar(&stablehlo(&source));
    // Normal(mu, 1) at x_1, then Normal(x_{k-1}, 1) at x_k.
    let normal = |x: f64, m: f64| -0.5 * (x - m).powi(2) - 0.5 * (2.0 * std::f64::consts::PI).ln();
    let want = normal(point[0], 0.3) + (1..n).map(|k| normal(point[k], point[k - 1])).sum::<f64>();
    assert!(
        (value - want).abs() <= 1e-12 * want.abs(),
        "{value} vs {want}"
    );
}

/// The value of the single f64 constant the folded query returns.
fn folded_scalar(text: &str) -> f64 {
    let returned = text
        .lines()
        .find_map(|line| line.trim().strip_prefix("return "))
        .and_then(|rest| rest.split([' ', ':', ',']).next())
        .unwrap_or_else(|| panic!("no return\n{text}"));
    let value = text
        .lines()
        .find_map(|line| line.trim().strip_prefix(&format!("{returned} = ")))
        .and_then(|rhs| rhs.strip_prefix("stablehlo.constant dense<"))
        .and_then(|rhs| rhs.split_once('>'))
        .unwrap_or_else(|| panic!("not folded\n{text}"))
        .0;
    match value.strip_prefix("\"0x") {
        Some(hex) => f64::from_bits(
            u64::from_str_radix(hex.trim_end_matches('"'), 16)
                .unwrap()
                .swap_bytes(),
        ),
        None => value.parse().unwrap(),
    }
}
