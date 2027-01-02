use flatppl_autodiff::{determinize_query, gradient, jvp, prepare_source, vjp};
use flatppl_core::Module;
use flatppl_infer::{ModuleBundle, Severity};

fn lower(source: &str) -> Module {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
    determinize_query(&module, &ModuleBundle::new()).unwrap()
}

#[test]
fn array_rules_preserve_source_types_with_both_operands_active() {
    for (prefix, expression, selected) in [
        (
            "a = elementof(cartpow(reals, 5))\nb = elementof(cartpow(reals, 3))",
            "sum(conv(a,b))",
            &["a", "b"][..],
        ),
        (
            "a = elementof(cartpow(reals, 5))\nb = elementof(cartpow(reals, 1))",
            "sum(crosscorr(a,b))",
            &["a", "b"],
        ),
        (
            "a = elementof(cartpow(reals, [3, 2]))",
            "sum(diag(a,-1))",
            &["a"],
        ),
        (
            "a = elementof(cartpow(reals, 4))\nb = elementof(unitinterval)",
            "quantile(a,b)",
            &["a", "b"],
        ),
        (
            "a = elementof(cartpow(reals, 4))\nb = elementof(unitinterval)",
            "bernstein(a,b)",
            &["a", "b"],
        ),
        (
            "a = elementof(cartpow(reals, 4))",
            "sum(logsoftmax(l2unit(a)))",
            &["a"],
        ),
        (
            "a = elementof(cartpow(reals, [2, 2]))\nb = elementof(cartpow(reals, 2))",
            "quadform(a,b)",
            &["a", "b"],
        ),
    ] {
        let inputs = selected.join(", ");
        for differentiate in [gradient, jvp, vjp] {
            let model = lower(&format!(
                "{prefix}\ninputs = ({inputs})\noutputs = {expression}"
            ));
            let mut derivative =
                differentiate(&model, selected).unwrap_or_else(|err| panic!("{expression}: {err}"));
            prepare_source(&mut derivative);
            lower(&flatppl_syntax::print(&derivative));
        }
    }
}

#[test]
fn exponential_gradient_reuses_the_primal_without_a_unit_array_product() {
    for (set, output) in [("reals", "exp.(x)"), ("cartpow(reals, 8)", "sum(exp.(x))")] {
        let source =
            format!("x = elementof({set})\ninputs = x\noutputs = gradient({output}, x).x\n");
        let mut module = flatppl_syntax::parse(&source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut module);
        assert!(
            diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{diagnostics:?}"
        );
        let mut derivative = flatppl_autodiff::lower_graph_requests(&module).unwrap();
        prepare_source(&mut derivative);
        let text = flatppl_syntax::print(&derivative);
        assert!(!text.contains("fill(1.0") && !text.contains(".*"), "{text}");
        assert_eq!(text.matches("exp.(x)").count(), 1, "{text}");
        lower(&text);
    }
}

#[test]
fn standard_normal_prior_pullback_needs_only_negation() {
    let m = lower(
        "x = elementof(cartpow(reals, 7))\ninputs = x\noutputs = logdensityof(iid(Normal(0, 1), 7), x)\n",
    );
    let mut derivative = gradient(&m, &["x"]).unwrap();
    prepare_source(&mut derivative);
    let text = flatppl_syntax::print(&derivative);
    assert!(
        !text.contains("./") && !text.contains(".*") && !text.contains(".- [0]"),
        "{text}"
    );
    lower(&text);
}

#[test]
fn unit_products_keep_broadcast_expansion_and_promoted_values() {
    for (shape, inputs) in [("[2, 1]", "x"), ("[2, 3]", "(x, weights)")] {
        let source = format!(
            "x = elementof(cartpow(reals, [2, 3]))\nweights = fill(1.0, {shape})\ninputs = {inputs}\noutputs = gradient(sum(exp.(x) .* weights), x).x\n"
        );
        let mut module = flatppl_syntax::parse(&source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut module);
        assert!(
            diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{diagnostics:?}"
        );
        let mut derivative = flatppl_autodiff::lower_graph_requests(&module).unwrap();
        prepare_source(&mut derivative);
        let text = flatppl_syntax::print(&derivative);
        assert!(text.contains(".*"), "{text}");
        let reparsed = lower(&text);
        let output = reparsed
            .binding(
                reparsed
                    .binding_by_name(reparsed.symbol("outputs").unwrap())
                    .unwrap(),
            )
            .rhs;
        assert!(
            matches!(reparsed.type_of(output), Some(flatppl_core::Type::Array { shape, .. }) if shape.as_ref() == [flatppl_core::Dim::Static(2), flatppl_core::Dim::Static(3)]),
            "{text}"
        );
    }
}

#[test]
fn uniform_score_pullbacks_match_the_point_and_the_pushforward_matches_the_score() {
    use flatppl_core::{Dim, ScalarType, Type};

    for (query, reverse) in [
        ("gradient(lp,x).x", true),
        ("untangent(vjp(lp,1.0,x)).x", true),
        ("jvp(lp,tangent((x=[1.0,2.0,3.0])),x)", false),
    ] {
        let source = format!(
            "x=elementof(cartpow(reals,3))\nlp=logdensityof(Uniform(stdsimplex(3)),x)\ninputs=x\noutputs={query}"
        );
        let mut m = flatppl_syntax::parse(&source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut m);
        assert!(
            diagnostics.iter().all(|d| d.severity != Severity::Error),
            "{diagnostics:?}"
        );
        let prepared = flatppl_determinizer::prepare_graph_requests(
            &m,
            &ModuleBundle::new(),
            None,
            &Default::default(),
            &Default::default(),
        )
        .unwrap();
        let mut out = flatppl_autodiff::lower_graph_requests(&prepared).unwrap();
        prepare_source(&mut out);
        let text = flatppl_syntax::print(&out);
        let result = lower(&text);
        let output = result
            .binding(
                result
                    .binding_by_name(result.symbol("outputs").unwrap())
                    .unwrap(),
            )
            .rhs;
        let ty = result.type_of(output);
        if reverse {
            assert!(
                matches!(ty, Some(Type::Array {shape, ..}) if shape.as_ref() == [Dim::Static(3)]),
                "{text}"
            );
        } else {
            assert_eq!(ty, Some(&Type::Scalar(ScalarType::Real)), "{text}");
        }
    }
}
