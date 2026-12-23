use flatppl_autodiff::{
    NUMERICAL_SOURCE_OPTIONS, determinize_query, gradient, gradient_with_options, jvp,
    prepare_source, vjp,
};
use flatppl_infer::{ModuleBundle, Severity};

#[test]
fn beta_shape_products_are_portable_for_both_tails_and_broadcasts() {
    for name in ["betainc", "betaincc", "log_betainc", "log_betaincc"] {
        for (domain, output) in [
            ("posreals", format!("sf.{name}(a, b, x)")),
            ("cartpow(posreals, 2)", format!("sum(sf.{name}.(a, b, x))")),
        ] {
            let source = format!(
                "sf = standard_module(\"special-functions\", \"0.1\")\n\
                 a = elementof({domain})\nb = elementof(posreals)\n\
                 x = elementof(unitinterval)\ninputs = (a,b,x)\noutputs = {output}\n"
            );
            let mut module = flatppl_syntax::parse(&source).unwrap();
            assert_inferred(&mut module);
            let module = determinize_query(&module, &ModuleBundle::new()).unwrap();
            for differentiate in [gradient, jvp, vjp] {
                let mut derivative = differentiate(&module, &["a", "b", "x"]).unwrap();
                prepare_source(&mut derivative);
                let printed = flatppl_syntax::print(&derivative);
                if !name.starts_with("log_") {
                    assert!(
                        printed.contains("betainc_grad_a") && printed.contains("betainc_grad_b")
                    );
                }
                assert!(printed.len() < 1_000_000, "expanded Beta callback source");
                let mut reparsed = flatppl_syntax::parse(&printed).unwrap();
                assert_inferred(&mut reparsed);
                determinize_query(&reparsed, &ModuleBundle::new()).unwrap();
            }
        }
    }
}

fn assert_inferred(module: &mut flatppl_core::Module) {
    let diagnostics = flatppl_infer::infer(module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
}

#[test]
fn explicit_numerical_beta_shape_products_still_round_trip() {
    use flatppl_autodiff::{
        determinize_query_with_options, jvp_with_options, prepare_source_with_options,
        vjp_with_options,
    };
    let mut module = flatppl_syntax::parse(
        "sf = standard_module(\"special-functions\", \"0.1\")\n\
         a = elementof(posreals)\nb = elementof(posreals)\nx = elementof(unitinterval)\n\
         inputs = (a,b,x)\noutputs = sf.log_betaincc(a,b,x)\n",
    )
    .unwrap();
    assert_inferred(&mut module);
    let module = determinize_query(&module, &ModuleBundle::new()).unwrap();
    for differentiate in [gradient_with_options, jvp_with_options, vjp_with_options] {
        let mut derivative =
            differentiate(&module, &["a", "b"], &NUMERICAL_SOURCE_OPTIONS).unwrap();
        prepare_source_with_options(&mut derivative, &NUMERICAL_SOURCE_OPTIONS).unwrap();
        let mut reparsed = flatppl_syntax::parse(&flatppl_syntax::print(&derivative)).unwrap();
        assert_inferred(&mut reparsed);
        determinize_query_with_options(&reparsed, &ModuleBundle::new(), &NUMERICAL_SOURCE_OPTIONS)
            .unwrap();
    }
}
