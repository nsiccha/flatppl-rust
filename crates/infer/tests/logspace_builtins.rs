//! §07 `log1mexp`, `softplus` and `logaddexp`: real results and named parameters.

use flatppl_infer::Severity;

fn errors(source: &str) -> Vec<String> {
    let mut module = flatppl_syntax::parse(source).unwrap();
    flatppl_infer::infer(&mut module)
        .into_iter()
        .filter(|d| d.severity == Severity::Error)
        .map(|d| d.message)
        .collect()
}

#[test]
fn the_three_functions_type_as_reals() {
    for output in [
        "log1mexp(x - 1.0)",
        "softplus(x)",
        "logaddexp(x, 2.0)",
        "logaddexp(a = x, b = 1)",
        "sum(softplus.([x, 1.0]))",
        "sum(logaddexp.([x, 1.0], 3.0))",
    ] {
        let source = format!("x = elementof(reals)\ninputs = x\noutputs = {output}\n");
        assert!(
            errors(&source).is_empty(),
            "{output}: {:?}",
            errors(&source)
        );
    }
}

#[test]
fn log1mexp_takes_constants_as_log1p_does() {
    // Outside the domain the value is nan, as for log1p below -1.
    assert!(errors("outputs = log1mexp(0.5)\n").is_empty());
    assert!(errors("outputs = log1p(-2.0)\n").is_empty());
    assert!(errors("outputs = log1mexp(0.0)\n").is_empty());
}

#[test]
fn logaddexp_takes_two_arguments() {
    assert!(!errors("x = elementof(reals)\ninputs = x\noutputs = logaddexp(x)\n").is_empty());
}
