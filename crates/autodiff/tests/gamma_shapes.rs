use flatppl_autodiff::{determinize_query, gradient, jvp, vjp};
use flatppl_infer::{ModuleBundle, Severity};

#[test]
fn gamma_shape_products_compose_with_scale_and_reciprocal_callbacks() {
    for call in [
        "sf.gammainc(shape, scale * t)",
        "sf.gammaincc(shape, scale / t)",
    ] {
        let source = format!(
            "sf = standard_module(\"special-functions\", \"0.1\")\n\
             a = elementof(posreals)\n\
             rate = elementof(posreals)\n\
             x = elementof(cartpow(posreals, 3))\n\
             f(shape, scale, t) = {call}\n\
             inputs = (a, rate, x)\n\
             outputs = sum(f.([a], [rate], x))\n"
        );
        let mut module = flatppl_syntax::parse(&source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut module);
        assert!(
            diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{call}: {diagnostics:?}"
        );
        let module = determinize_query(&module, &ModuleBundle::new()).unwrap();
        for differentiate in [gradient, jvp, vjp] {
            let mut product = differentiate(&module, &["a", "rate", "x"]).unwrap();
            flatppl_autodiff::prepare_source(&mut product);
            let source = flatppl_syntax::print(&product);
            assert!(!source.contains("integral("));
            assert!(source.len() < 512_000, "{} bytes", source.len());
            let mut replay = flatppl_syntax::parse(&source).unwrap();
            let diagnostics = flatppl_infer::infer(&mut replay);
            assert!(
                diagnostics.iter().all(|d| d.severity != Severity::Error),
                "{call}: {diagnostics:?}\n{source}"
            );
            determinize_query(&replay, &ModuleBundle::new()).unwrap();
        }
    }
}
