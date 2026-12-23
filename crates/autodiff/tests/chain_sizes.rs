//! A chain's derivative passes each kernel one prefix of the point.

use flatppl_autodiff::{determinize_query, gradient, jvp};
use flatppl_infer::{ModuleBundle, Severity};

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
fn jointchain_derivatives_grow_linearly() {
    for differentiate in [gradient, jvp] {
        let sizes: Vec<_> = [16, 32, 64]
            .iter()
            .map(|&n| {
                let mut module = flatppl_syntax::parse(&chain(n)).unwrap();
                let diagnostics = flatppl_infer::infer(&mut module);
                assert!(diagnostics.iter().all(|d| d.severity != Severity::Error));
                let deterministic = determinize_query(&module, &ModuleBundle::new()).unwrap();
                let derivative = differentiate(&deterministic, &["mu"]).unwrap();
                flatppl_syntax::print(&derivative).len()
            })
            .collect();
        for pair in sizes.windows(2) {
            assert!((pair[1] as f64) < 2.5 * pair[0] as f64, "sizes {sizes:?}");
        }
    }
}
