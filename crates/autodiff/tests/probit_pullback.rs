//! The probit slope past |x| = sqrt(2) reads erfcx and min(p, 1 - p), which keep
//! it accurate in both tails; the central form is unchanged.
use flatppl_autodiff::{determinize_query, gradient};
use flatppl_infer::{ModuleBundle, Severity};

#[test]
fn the_probit_slope_reads_the_tail_form() {
    let mut module =
        flatppl_syntax::parse("x = elementof(reals)\ninputs = x\noutputs = probit(x)\n").unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
    let deterministic = determinize_query(&module, &ModuleBundle::new()).unwrap();
    let text = flatppl_syntax::print(&gradient(&deterministic, &["x"]).unwrap());
    assert!(text.contains(".erfcx("), "{text}");
    assert!(text.contains("min(x, 1.0 - x)"), "{text}");
    let mut reparsed = flatppl_syntax::parse(&text).unwrap();
    let diagnostics = flatppl_infer::infer(&mut reparsed);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}\n{text}"
    );
}
