use flatppl_infer::Severity;

fn lowered(source: &str) -> Result<String, String> {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{source}: {diagnostics:?}"
    );
    let mut lowered =
        flatppl_autodiff::lower_graph_requests(&module).map_err(|error| error.to_string())?;
    flatppl_autodiff::prepare_source(&mut lowered);
    let text = flatppl_syntax::print(&lowered);
    let mut replay = flatppl_syntax::parse(&text).unwrap();
    let diagnostics = flatppl_infer::infer(&mut replay);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}\n{text}"
    );
    Ok(text)
}

#[test]
fn integer_values_are_passive_by_type() {
    let text = lowered(
        "x = elementof(reals)\na = gradient(floor(x) + x, x)\nb = gradient(ceil(x) + x, x)\noutputs = (a, b)\ninputs = x\n",
    )
    .unwrap();
    assert!(text.contains("a = record(x = 1.0)"), "{text}");
    assert!(text.contains("b = record(x = 1.0)"), "{text}");
    let text = lowered(
        "x = elementof(cartpow(reals, 3))\nn = floor.(x)\ng = gradient(sum(n .* x), x)\ninputs = x\noutputs = g\n",
    )
    .unwrap();
    assert!(text.contains("g = record(x = fill(1.0, 3) .* n)"), "{text}");
}

#[test]
fn products_differentiate_products_in_both_modes() {
    for query in [
        "d = jvp(y, tangent((x = 1.0)), x)\nh = jvp(d, tangent((x = 1.0)), x)\noutputs = h",
        "d = jvp(y, tangent((x = 1.0)), x)\noutputs = vjp(d, 1.0, x)",
        "g = vjp(y, 1.0, x)\noutputs = jvp(untangent(g).x, tangent((x = 1.0)), x)",
        "outputs = gradient(gradient(gradient(y, x).x, x).x, x)",
    ] {
        let source = format!("x = elementof(reals)\ny = x * x * x\ninputs = x\n{query}\n");
        let text = lowered(&source).unwrap_or_else(|error| panic!("{query}: {error}"));
        assert!(!text.contains("jvp(") && !text.contains("vjp("), "{text}");
    }
}

#[test]
fn derivative_text_folds_literal_identities() {
    for (source, absent) in [
        (
            "f(t) = t * t * t\nx = elementof(cartpow(reals, 3))\nd = jvp(f.(x), tangent((x = [1.0, 0.0, 0.0])), x)\ninputs = x\noutputs = d\n",
            &["ifelse.(true", "fill(0.0, 3)"][..],
        ),
        (
            "x = elementof(cartpow(reals, 3))\ns = sum(x)\ny = x * s\na = jvp(y, tangent((x = [1.0, 0.0, 0.0])), x)\ninputs = x\noutputs = a\n",
            &["ifelse.(true"],
        ),
        (
            "x = elementof(reals)\ny = x * x * x\ng = gradient(gradient(y, x).x, x)\ninputs = x\noutputs = g\n",
            &["1.0 *", "* 1.0"],
        ),
        (
            "x = elementof(cartpow(reals, 2))\ny = x[1] * x[1] * x[2]\nh = jvp(gradient(y, x).x, tangent((x = [1.0, 0.0])), x)\ninputs = x\noutputs = h\n",
            &["0.0 *", "0.0 +", "1.0 *"],
        ),
        (
            "x = elementof(reals)\ny = x ^ 2 + 2.0 ^ x\ng = gradient(y, x)\ninputs = x\noutputs = g\n",
            &["iszero(2"],
        ),
        (
            "x = elementof(reals)\ny = -(-(x * x))\ng = gradient(y, x)\ninputs = x\noutputs = g\n",
            &["--", "-(-"],
        ),
    ] {
        let text = lowered(source).unwrap();
        // The derivative bindings follow the authored primal ones.
        let derivative = text
            .split_once("\ng = ")
            .map_or(text.as_str(), |(_, rest)| rest);
        for form in absent {
            assert!(!derivative.contains(form), "`{form}` in\n{text}");
        }
    }
    let text = lowered(
        "x = elementof(cartpow(reals, 3))\nm = mean(x)\nv = var(x)\ng = gradient(v, x)\ninputs = x\noutputs = g\n",
    )
    .unwrap();
    assert_eq!(text.matches("mean(x)").count(), 1, "{text}");
}

#[test]
fn a_value_without_an_inferred_type_reports_it() {
    let mut module = flatppl_syntax::parse(
        "x = elementof(cartpow(reals, 3))\ng = gradient(sum(sort(x)), x)\ninputs = x\noutputs = g\n",
    )
    .unwrap();
    let _ = flatppl_infer::infer(&mut module);
    let error = flatppl_autodiff::lower_graph_requests(&module).unwrap_err();
    assert!(error.to_string().contains("no inferred type"), "{error}");
}

#[test]
fn discrete_and_untransported_draws_refuse() {
    for law in ["Poisson(exp(a))", "VonMises(0.0, exp(a))"] {
        let source = format!("a = elementof(reals)\ny ~ {law}\ng = gradient(real(y) * 1.0, a)\n");
        let mut module = flatppl_syntax::parse(&source).unwrap();
        let _ = flatppl_infer::infer(&mut module);
        let error = flatppl_autodiff::lower_graph_requests(&module).unwrap_err();
        assert!(error.to_string().contains("transport"), "{law}: {error}");
    }
}
