use flatppl_autodiff::{determinize_query, gradient, jvp, vjp};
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
fn real_bessel_j_differentiates_each_argument_without_inferred_bounds() {
    let module = lower(
        r#"
sf = standard_module("special-functions", "0.1")
v = elementof(reals)
z = elementof(reals)
j = sf.bessel_j
value = j(z = z, v = v)
inputs = (v, z)
outputs = real(value)
"#,
    );
    for differentiate in [gradient, jvp, vjp] {
        let result = differentiate(&module, &["z"]).unwrap();
        let printed = flatppl_syntax::print(&result);
        lower(&printed);

        for selected in [&["v"][..], &["v", "z"][..]] {
            let result = differentiate(&module, selected).unwrap();
            let printed = flatppl_syntax::print(&result);
            assert!(printed.contains("bessel_j_grad_v"), "{printed}");
            lower(&printed);
        }
    }
}

#[test]
fn real_bessel_j_order_accepts_bounded_inputs() {
    let module = lower(
        r#"
sf = standard_module("special-functions", "0.1")
v = elementof(unitinterval)
x = elementof(interval(0.125, 4.0))
inputs = (v, x)
outputs = real(sf.bessel_j(v, x))
"#,
    );
    for differentiate in [gradient, jvp, vjp] {
        let derivative = differentiate(&module, &["v", "x"]).unwrap();
        let reparsed = lower(&flatppl_syntax::print(&derivative));
        flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
    }
}

#[test]
fn dotted_regression_replays_a_mixed_frame_with_array_cells() {
    let module = lower(
        r#"
reg = standard_module("regression", "0.1")
x = elementof(cartpow(cartpow(reals, [3, 2]), [2, 1]))
alpha = elementof(cartpow(reals, [1, 3]))
beta = elementof(cartpow(cartpow(reals, 2), [1, 1]))
sigma = elementof(posreals)
y = elementof(cartpow(cartpow(reals, 3), [2, 3]))
inputs = (x, alpha, beta, sigma, y)
outputs = logdensityof(reg.NormalGLM.(x, alpha, beta, sigma), y)
"#,
    );
    for differentiate in [gradient, jvp, vjp] {
        let derivative = differentiate(&module, &["x", "alpha", "beta", "sigma", "y"]).unwrap();
        let reparsed = lower(&flatppl_syntax::print(&derivative));
        flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
    }
}

#[test]
fn native_regression_pullbacks_share_the_row_slope() {
    let module = lower(
        r#"
reg = standard_module("regression", "0.1")
X = rowstack([[1.0, 0.5], [2.0, 1.0], [3.0, 1.5]])
alpha = elementof(reals)
beta = elementof(cartpow(reals, 2))
inputs = (alpha, beta)
outputs = logdensityof(reg.BernoulliLogitGLM(X, alpha, beta), [true, false, false])
"#,
    );
    let derivative = gradient(&module, &["alpha", "beta"]).unwrap();
    let outputs = derivative.symbol("outputs").unwrap();
    let lowered = flatppl_determinizer::determinize_with_roots(
        &derivative,
        &ModuleBundle::new(),
        Some(&[outputs]),
    )
    .unwrap();
    let printed = flatppl_syntax::print(&lowered);
    assert_eq!(printed.matches("invlogit.(").count(), 2, "{printed}");
    let reparsed = lower(&printed);
    flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
}

#[test]
fn bessel_projections_remain_differentiable_after_complex_arithmetic() {
    let module = lower(
        r#"
sf = standard_module("special-functions", "0.1")
v = elementof(interval(0.0, 16.0))
z = elementof(interval(-4.0, -0.125))
inputs = (v, z)
outputs = imag(complex(2.0, 1.0) * sf.bessel_i_scaled(v, z))
"#,
    );
    for differentiate in [gradient, jvp, vjp] {
        let result = differentiate(&module, &["v", "z"]).unwrap();
        lower(&flatppl_syntax::print(&result));
    }
}

#[test]
fn airy_slope_round_trips_and_preserves_broadcast_shape() {
    let module = lower(
        r#"
sf = standard_module("special-functions", "0.1")
x = elementof(cartpow(reals, 3))
inputs = x
outputs = sum(sf.airy.(x))
"#,
    );
    for differentiate in [gradient, jvp, vjp] {
        let result = differentiate(&module, &["x"]).unwrap();
        lower(&flatppl_syntax::print(&result));
    }
}

#[test]
fn large_argument_bessel_y_and_k_orders_use_default_source_ad() {
    for (member, argument) in [
        ("bessel_y", "x"),
        ("bessel_k", "x"),
        ("bessel_k_scaled", "20.0"),
        ("log_bessel_k", "64"),
    ] {
        let module = lower(&format!(
            r#"
sf = standard_module("special-functions", "0.1")
v = elementof(interval(-16.0, 16.0))
x = elementof(interval(20.0, 64.0))
inputs = (v, x)
outputs = sf.{member}(v, {argument})
"#
        ));
        for differentiate in [gradient, jvp, vjp] {
            let derivative = differentiate(&module, &["v"]).unwrap();
            lower(&flatppl_syntax::print(&derivative));
        }
    }
}

#[test]
fn order_derivatives_round_trip_without_numerical_integration() {
    for call in [
        "sf.bessel_y(a, x)",
        "sf.bessel_k(a, x)",
        "sf.log_bessel_k(a, x)",
        "sf.bessel_k_scaled(a,x)",
        "sf.log_bessel_i(a,x)",
        "imag(sf.bessel_i(a,-x))",
    ] {
        let module = lower(&format!(
            r#"
sf = standard_module("special-functions", "0.1")
a = elementof(interval(1.0, 3.0))
x = elementof(interval(0.125, 1.0))
inputs = (a, x)
outputs = {call}
"#
        ));
        for differentiate in [gradient, jvp, vjp] {
            let result = differentiate(&module, &["a"]).unwrap();
            let printed = flatppl_syntax::print(&result);
            assert!(printed.contains("_grad_v"), "{printed}");
            let reparsed = lower(&printed);
            flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
        }
    }
}

#[test]
fn scaled_bessel_i_only_masks_the_order_zero_cusp_at_the_origin() {
    let module = lower(
        r#"
sf = standard_module("special-functions", "0.1")
v = elementof(reals)
z = elementof(reals)
inputs = (v, z)
outputs = real(sf.bessel_i_scaled(v, z))
"#,
    );
    for transform in [gradient, jvp, vjp] {
        let result = transform(&module, &["z"]).unwrap();
        let printed = flatppl_syntax::print(&result);
        assert!(printed.contains("iszero(v) && iszero(z)"), "{printed}");
        lower(&printed);
    }
}

#[test]
fn complex_broadcasts_preserve_real_input_shapes_and_bounded_orders() {
    for output in [
        "sum(imag.(sf.bessel_i.(v, z)))",
        "real(sum(sf.bessel_j.(v, z)))",
        "sum(real.(sf.bessel_i_scaled.(v, z)))",
        "sum(sf.log_bessel_k.(v, z))",
        "real(mean(2.0 * complex.(v,z) + cis.(z)))",
    ] {
        let module = lower(&format!(
            r#"
sf = standard_module("special-functions", "0.1")
v = elementof(interval(0.125, 4.0))
z = elementof(cartpow(interval(0.125, 4.0), 2))
inputs = (v, z)
outputs = {output}
"#
        ));
        for differentiate in [gradient, jvp, vjp] {
            let result = differentiate(&module, &["v", "z"]).unwrap();
            lower(&flatppl_syntax::print(&result));
        }
    }
}
