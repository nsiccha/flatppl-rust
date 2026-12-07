//! The derivative transform keeps the member entry of each standard-module reference.

use flatppl_autodiff::{determinize_query, gradient, jvp, prepare_source, vjp};
use flatppl_core::Module;
use flatppl_core::graph::verify_members;
use flatppl_infer::{ModuleBundle, Severity};

fn inferred(src: &str) -> Module {
    let mut module = flatppl_syntax::parse(src).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
    module
}

#[track_caller]
fn verified(stage: &str, m: &Module) {
    if let Err(missing) = verify_members(m) {
        panic!(
            "{stage}: {} member references lack an entry\n{}",
            missing.len(),
            flatppl_syntax::print(m)
        );
    }
}

/// Models whose derivative reads or emits standard-module members.
const MODELS: &[(&str, &[&str])] = &[
    (
        r#"
sf = standard_module("special-functions", "0.1")
x = elementof(reals)
y = elementof(posreals)
value = sf.erf(x) + sf.log_ndtr(y) + sf.logbeta(y, 2.0)
inputs = (x, y)
outputs = value
"#,
        &["x", "y"],
    ),
    (
        r#"
mu = elementof(reals)
d = truncate(Normal(mu, 1.0), interval(0.0, inf))
inputs = mu
outputs = logdensityof(d, 0.5)
"#,
        &["mu"],
    ),
];

/// Factorizations with matrix outputs: the QR pullback emits
/// `ext-linear-algebra.solve_triangular`, and the LU one reads the member it differentiates.
const FACTORIZATIONS: &[&str] = &[
    "A = elementof(cartpow(reals, [3, 2]))\ninputs = A\noutputs = qr(A)",
    "e = standard_module(\"ext-linear-algebra\", \"0.1\")\nA = elementof(cartpow(reals, [2, 2]))\ninputs = A\noutputs = e.lu(A)",
];

type Transform = fn(&Module, &[&str]) -> Result<Module, flatppl_autodiff::Error>;

fn check(src: &str, wrt: &[&str], transforms: &[Transform]) {
    let module = inferred(src);
    let lowered = determinize_query(&module, &ModuleBundle::new()).unwrap();
    verified("determinize query", &lowered);
    for differentiate in transforms {
        let mut derivative = differentiate(&lowered, wrt).unwrap();
        verified("derivative", &derivative);
        prepare_source(&mut derivative);
        verified("prepared source", &derivative);
    }
}

#[test]
fn derivatives_keep_member_entries() {
    for (src, wrt) in MODELS {
        check(src, wrt, &[gradient, jvp, vjp]);
    }
    for src in FACTORIZATIONS {
        check(src, &["A"], &[jvp, vjp]);
    }
}
