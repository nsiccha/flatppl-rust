use flatppl_autodiff::{determinize_query, gradient, jvp, prepare_source_with_options, vjp};
use flatppl_infer::{ModuleBundle, Severity};

fn check_roundtrip(source: &str, selected: &[&str]) {
    let mut module = flatppl_syntax::parse(source).unwrap();
    assert!(
        flatppl_infer::infer(&mut module)
            .iter()
            .all(|d| d.severity != Severity::Error)
    );
    let module = determinize_query(&module, &ModuleBundle::new()).unwrap();
    for transform in [gradient, jvp, vjp] {
        let mut result = transform(&module, selected).unwrap();
        prepare_source_with_options(&mut result, &Default::default()).unwrap();
        let source = flatppl_syntax::print(&result);
        let mut reparsed = flatppl_syntax::parse(&source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut reparsed);
        assert!(
            diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{diagnostics:?}"
        );
        determinize_query(&reparsed, &ModuleBundle::new()).unwrap();
    }
}

#[test]
fn split_crystal_ball_differentiates_both_widths_under_a_conditional() {
    check_roundtrip(
        r#"hep = standard_module("particle-physics", "0.1")
x = elementof(reals)
sl = elementof(posreals)
sr = elementof(posreals)
inputs = (x, sl, sr)
l = logdensityof(hep.DoubleSidedCrystalBall(0.4, sl, sr, 1.1, 1.6, 3.25, 4.2), x)
outputs = ifelse(x < 4.0, l, 0.25 * x * x)
"#,
        &["x", "sl", "sr"],
    );
}

#[test]
fn argus_normalizer_scores_replay_with_default_options() {
    check_roundtrip(
        r#"hep = standard_module("particle-physics", "0.1")
slope = elementof(reals)
power = elementof(posreals)
x = elementof(reals)
inputs = (slope, power, x)
outputs = logdensityof(hep.Argus(4.0, slope, power), x)
"#,
        &["slope", "power", "x"],
    );
}

#[test]
fn voigtian_width_and_resolution_scores_reparse_bounded_source() {
    check_roundtrip(
        r#"hep = standard_module("particle-physics", "0.1")
width = elementof(posreals)
sigma = elementof(posreals)
x = elementof(reals)
inputs = (width, sigma, x)
outputs = logdensityof(hep.Voigtian(0.3, width, sigma), x)
"#,
        &["width", "sigma", "x"],
    );
}
