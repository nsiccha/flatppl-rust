//! Every pass keeps the member entry of each standard-module reference it emits.

use flatppl_core::Module;
use flatppl_core::graph::verify_members;
use flatppl_infer::Severity;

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

/// Models whose lowering reads or emits standard-module members.
const MODELS: &[&str] = &[
    // Function members, read through an alias.
    r#"
sf = standard_module("special-functions", "0.1")
alias = sf
x = elementof(reals)
y = elementof(posreals)
value = sf.erf(x) + alias.log_ndtr(y) + sf.logbeta(y, 2.0)
inputs = (x, y)
outputs = value
"#,
    // A distribution member scored by its density.
    r#"
hep = standard_module("particle-physics", "0.1")
m0 = elementof(reals)
d = hep.CrystalBall(m0 = m0, sigma = 1.0, alpha = 1.5, n = 2.0)
inputs = m0
outputs = logdensityof(d, 0.5)
"#,
    // A truncated normal: the lowering emits `special-functions.log_ndtr` itself.
    r#"
mu = elementof(reals)
d = truncate(Normal(mu, 1.0), interval(0.0, inf))
inputs = mu
outputs = logdensityof(d, 0.5)
"#,
    // A broadcast distribution member over data.
    r#"
hep = standard_module("particle-physics", "0.1")
rates = elementof(cartpow(posreals, 3))
obs = [1.0, 2.0, 0.5]
L = likelihoodof(functionof(hep.ContinuedPoisson.(rates), rates = rates), obs)
inputs = rates
outputs = logdensityof(L, record(rates = rates))
"#,
];

#[test]
fn determinize_keeps_member_entries() {
    for src in MODELS {
        let module = inferred(src);
        verified("infer", &module);
        let mut lowered = flatppl_determinizer::determinize(&module).unwrap();
        verified("determinize", &lowered);
        flatppl_determinizer::sufficient_statistics(&mut lowered);
        verified("sufficient statistics", &lowered);
        flatppl_determinizer::prepare_serialization(&mut lowered, None);
        verified("serialization", &lowered);
    }
}

#[test]
fn optimise_keeps_member_entries() {
    for src in MODELS {
        let module = inferred(src);
        if let Some(optimised) =
            flatppl_optimise::optimise(&module, None, flatppl_optimise::Profile::Portable)
        {
            verified("optimise", &optimised);
        }
        let lowered = flatppl_determinizer::determinize(&module).unwrap();
        if let Some(optimised) =
            flatppl_optimise::optimise(&lowered, None, flatppl_optimise::Profile::Portable)
        {
            verified("optimise after determinize", &optimised);
        }
    }
}
