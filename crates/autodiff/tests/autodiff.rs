use flatppl_autodiff::{determinize_query, gradient};
use flatppl_core::Module;
use flatppl_infer::{ModuleBundle, Severity};

fn lower(source: &str) -> Module {
    let mut module = flatppl_syntax::parse(source).unwrap();
    assert_inferred(&mut module);
    determinize_query(&module, &ModuleBundle::new()).unwrap()
}

fn assert_inferred(module: &mut Module) {
    let diagnostics = flatppl_infer::infer(module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
}

#[test]
fn differentiate_stable_log_sums_before_exp_can_overflow() {
    for (domain, expr) in [
        ("reals", "log(1 + exp(x))"),
        ("reals", "log(exp(x) + 1.0)"),
        ("reals", "log1p(exp(x))"),
        ("reals", "sin(log(1+exp(x)))"),
        ("reals", "log.(1 .+ exp(x))"),
        ("cartpow(reals, 3)", "sum(log.(1.0 .+ exp.(x)))"),
        ("cartpow(reals, 3)", "sum(log.(exp.(x) .+ 1))"),
    ] {
        let m = lower(&format!(
            "x = elementof({domain})\ninputs = x\noutputs = {expr}\n"
        ));
        let g = gradient(&m, &["x"]).unwrap();
        let text = flatppl_syntax::print(&g);
        assert!(
            text.contains("softplus") && text.contains("invlogit"),
            "{text}"
        );
    }
}

#[test]
fn log_of_exp_cancels_in_the_primal_read_by_downstream_rules() {
    // At p = 800 the first softmax factor is one. Evaluating exp(p)
    // before shifting the logits would instead produce infinity - infinity.
    for (domain, expr) in [
        ("reals", "[log(exp(p)) + 1.0, 2.0]"),
        ("cartpow(reals, 2)", "log.(exp.(p))"),
    ] {
        let m = lower(&format!(
            "p = elementof({domain})\ninputs = p\noutputs = logsumexp({expr})"
        ));
        for transform in [gradient, flatppl_autodiff::jvp, flatppl_autodiff::vjp] {
            let mut d = transform(&m, &["p"]).unwrap();
            flatppl_autodiff::prepare_source(&mut d);
            let text = flatppl_syntax::print(&d);
            assert!(!text.contains("log(") && !text.contains("log.("), "{text}");
        }
    }
    // An input supplies its own value even when its definition is exp(p).
    let m = lower("p = elementof(reals)\nr = exp(p)\ninputs = r\noutputs = log(r)");
    let mut d = gradient(&m, &["r"]).unwrap();
    flatppl_autodiff::prepare_source(&mut d);
    let text = flatppl_syntax::print(&d);
    assert!(text.contains("log(r)"), "{text}");
}

#[test]
fn spherical_volume_cancels_the_radial_and_angular_factors_before_ad() {
    // At (y,0,1/2), 0<y<1/2, the density is 4 atan(2y)/y.
    // Its log derivative is -8y/3 + O(y^3). Forming the two poles
    // separately used to give -4y in native f32 and f64.
    let model = "
spherical = bijection(
  p -> [p[1] * sin(p[2]) * cos(p[3]-0.5), p[1] * sin(p[2]) * sin(p[3]-0.5), p[1] * cos(p[2])],
  q -> [sqrt(q[1]^2 + q[2]^2 + q[3]^2), atan2(sqrt(q[1]^2 + q[2]^2), q[3]), 0.5 + atan2(q[2], q[1])],
  p -> logabsdet(rowstack([
    [sin(p[2])*cos(p[3]-0.5), p[1]*cos(p[2])*cos(p[3]-0.5), -p[1]*sin(p[2])*sin(p[3]-0.5)],
    [sin(p[2])*sin(p[3]-0.5), p[1]*cos(p[2])*sin(p[3]-0.5), p[1]*sin(p[2])*cos(p[3]-0.5)],
    [cos(p[2]), -p[1]*sin(p[2]), 0.0]
  ]))
)
d = pushfwd(spherical, iid(Beta(2.0, 1.0), 3))
y = elementof(reals)
score = logdensityof(d, [y, 0.0, 0.5])
inputs = y
outputs = score
";
    let m = lower(model);
    let mut printable = m.clone();
    flatppl_autodiff::prepare_source(&mut printable);
    let source = flatppl_syntax::print(&printable);
    assert!(source.contains("logabsdet("), "{source}");
    assert!(
        source.contains("abs(y)") && source.contains("log1p("),
        "{source}"
    );
    assert!(
        source.contains("< 0.125") && source.contains("< 1.0"),
        "{source}"
    );
    for derivative in [gradient, flatppl_autodiff::jvp, flatppl_autodiff::vjp] {
        let mut d = derivative(&m, &["y"]).unwrap();
        flatppl_autodiff::prepare_source(&mut d);
        let mut replay = flatppl_syntax::parse(&flatppl_syntax::print(&d)).unwrap();
        assert_inferred(&mut replay);
    }

    // On a ray the azimuth depends only on the sign of the common
    // scale. Keep zero and the opposite quadrant distinct.
    let mut ray = lower(&model.replace("[y, 0.0, 0.5]", "[y, 0.25 * y, 0.5]"));
    flatppl_autodiff::prepare_source(&mut ray);
    let source = flatppl_syntax::print(&ray);
    assert!(source.contains("ifelse(y < 0.0, -1.0, y)"), "{source}");
}

#[test]
fn takes_the_gradient_before_optimization() {
    let source = "
x = elementof(reals)
offset = 2.0 * 3.0
y = identity(x + offset)
inputs = x
outputs = y
";
    let module = lower(source);
    let differentiated = gradient(&module, &["x"]).unwrap();
    let text = flatppl_syntax::print(&differentiated);
    assert!(text.contains("offset = 2.0 * 3.0"), "{text}");
    assert!(text.contains("y = identity(x + offset)"), "{text}");
    assert!(text.contains("outputs = (y, d_x)"), "{text}");
    assert!(text.contains("d_x = 1.0"), "{text}");
    assert!(!flatppl_syntax::print(&module).contains("d_x"));
    let mut reparsed = flatppl_syntax::parse(&text).unwrap();
    assert_inferred(&mut reparsed);
    flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
}

#[test]
fn repeated_uses_contribute_once_per_operand() {
    let module = lower(
        "
x = elementof(reals)
square = x * x
score = square + square
inputs = x
outputs = score
",
    );
    let text = flatppl_syntax::print(&gradient(&module, &["x"]).unwrap());
    assert!(text.contains("_ad_bar = 1.0 + 1.0"), "{text}");
    assert!(text.contains("d_x = _ad_bar * x + _ad_bar * x"), "{text}");
}

#[test]
fn fixed_and_derived_inputs_cut_the_graph() {
    let module = lower(
        "
x = elementof(reals)
derived = x * x
alias = derived
score = alias + abs(-2.0)
inputs = (x, alias)
outputs = score
",
    );
    let text = flatppl_syntax::print(&gradient(&module, &["alias", "x"]).unwrap());
    assert!(text.contains("inputs = (x, alias)"), "{text}");
    assert!(text.contains("outputs = (score, d_alias, d_x)"), "{text}");
    assert!(text.contains("d_alias = 1.0"), "{text}");
    assert!(text.contains("d_x = 0.0"), "{text}");
}

#[test]
fn normal_parameters_are_matched_by_name() {
    let module = lower(
        "
mean = elementof(reals)
scale = elementof(posreals)
obs = external(reals)
score = logdensityof(Normal(sigma = scale, mu = mean), obs)
inputs = (mean, scale, obs)
outputs = score
",
    );
    let text = flatppl_syntax::print(&gradient(&module, &["obs", "scale", "mean"]).unwrap());
    assert!(
        text.contains("outputs = (score, d_obs, d_scale, d_mean)"),
        "{text}"
    );
    assert_eq!(text.matches("(obs - mean) / scale").count(), 4, "{text}");
    let mut reparsed = flatppl_syntax::parse(&text).unwrap();
    assert_inferred(&mut reparsed);
}

#[test]
fn an_integer_conversion_is_passive_by_type() {
    let module = lower(
        "
x = elementof(reals)
score = real(integer(x))
inputs = x
outputs = score
",
    );
    let text = flatppl_syntax::print(&gradient(&module, &["x"]).unwrap());
    assert!(text.contains("d_x = 0.0"), "{text}");
}

#[test]
fn rejects_duplicate_input_aliases_and_missing_selections() {
    let aliased = lower(
        "
x = elementof(reals)
y = x
inputs = (x, y)
outputs = x
",
    );
    assert!(
        gradient(&aliased, &["x"])
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
    let valid = lower("x = elementof(reals)\ninputs = x\noutputs = x\n");
    assert!(
        gradient(&valid, &["y"])
            .unwrap_err()
            .to_string()
            .contains("not a declared query input")
    );
}

#[test]
fn broadcast_gradients_match_input_shapes() {
    let module = lower(
        "
x = elementof(cartpow(reals, [2, 3]))
b = elementof(cartpow(reals, 3))
unused = elementof(cartpow(reals, [1, 3]))
z = x .+ addaxes(b, 1, 0)
inputs = (x, b, unused)
outputs = sum(z .* z)
",
    );
    let result = gradient(&module, &["b", "x", "unused"]).unwrap();
    let printed = flatppl_syntax::print(&result);
    assert!(
        printed.contains("d_unused = fill(0.0, [1, 3])"),
        "{printed}"
    );
    assert!(printed.contains("d_b = _ad_bar"), "{printed}");
    let mut reparsed = flatppl_syntax::parse(&printed).unwrap();
    assert_inferred(&mut reparsed);
    flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
}

/// The transpose of a gather is `scatter`, which sums repeated positions.
#[test]
fn repeated_indices_scatter_back() {
    let module = lower(
        "
x = elementof(cartpow(reals, 4))
v = x[[2, 2, 4]]
inputs = x
outputs = sum(v .* v)
",
    );
    let result = gradient(&module, &["x"]).unwrap();
    let printed = flatppl_syntax::print(&result);
    assert!(printed.contains("_ad_value = [2, 2, 4]"), "{printed}");
    assert!(
        printed.contains("d_x = scatter(_ad_bar, 4, _ad_value)"),
        "{printed}"
    );
    let mut reparsed = flatppl_syntax::parse(&printed).unwrap();
    assert_inferred(&mut reparsed);
}

#[test]
fn directional_rules_keep_both_primal_outputs() {
    let module = lower(
        "
x = elementof(cartpow(reals, 3))
b = elementof(reals)
y = x .* b
z = sum(x .* x)
inputs = (x, b)
outputs = (y, z)
",
    );
    let forward = flatppl_autodiff::jvp(&module, &["x", "b"]).unwrap();
    let text = flatppl_syntax::print(&forward);
    assert!(
        text.contains("inputs = (x, b, tangent_x, tangent_b)"),
        "{text}"
    );
    assert!(
        text.contains("outputs = (y, z, d_output_1, d_output_2)"),
        "{text}"
    );
    assert!(
        text.contains("tangent_x = elementof(cartpow(reals, 3))"),
        "{text}"
    );

    let reverse = flatppl_autodiff::vjp(&module, &["x", "b"]).unwrap();
    let text = flatppl_syntax::print(&reverse);
    assert!(
        text.contains("inputs = (x, b, cotangent_1, cotangent_2)"),
        "{text}"
    );
    assert!(text.contains("outputs = (y, z, d_x, d_b)"), "{text}");
    assert!(
        text.contains("cotangent_1 = elementof(cartpow(reals, 3))"),
        "{text}"
    );
}

#[test]
fn directional_rules_preserve_nested_tuple_outputs() {
    let module = lower(
        "
x = elementof(reals)
pair = (x * x, x .* [1.0, 2.0])
inputs = x
outputs = (pair, x)
",
    );
    let forward = flatppl_autodiff::jvp(&module, &["x"]).unwrap();
    let text = flatppl_syntax::print(&forward);
    assert!(
        text.contains("outputs = (pair, x, (d_output_1, d_output_2), d_output_3)"),
        "{text}"
    );
    let reverse = flatppl_autodiff::vjp(&module, &["x"]).unwrap();
    let text = flatppl_syntax::print(&reverse);
    assert!(
        text.contains("inputs = (x, cotangent_1, cotangent_2, cotangent_3)"),
        "{text}"
    );
    assert!(
        text.contains("cotangent_2 = elementof(cartpow(reals, 2))"),
        "{text}"
    );
    assert!(text.contains("outputs = (pair, x, d_x)"), "{text}");
}

#[test]
fn directional_rules_keep_a_promoted_tuple_as_one_named_input() {
    let module = lower(
        "
pair = (2.0, (3.0, [1.0, 2.0]))
inputs = pair
outputs = (pair[1] * pair[2][1], pair[2][2])
",
    );
    let forward = flatppl_autodiff::jvp(&module, &["pair"]).unwrap();
    let text = flatppl_syntax::print(&forward);
    assert!(text.contains("inputs = (pair, tangent_pair)"), "{text}");
    let mut reparsed = flatppl_syntax::parse(&text).unwrap();
    assert_inferred(&mut reparsed);

    let reverse = flatppl_autodiff::vjp(&module, &["pair"]).unwrap();
    let text = flatppl_syntax::print(&reverse);
    assert!(text.contains("d_pair = ("), "{text}");
    let mut reparsed = flatppl_syntax::parse(&text).unwrap();
    assert_inferred(&mut reparsed);
}

#[test]
fn mixed_tuple_inputs_keep_zero_slots_in_the_existing_query_abi() {
    use flatppl_core::{ScalarType, Type};

    let module = lower("p = (2.0, 4)\ninputs = p\noutputs = (2.0 * p[1], p[2])\n");
    let real = Type::Scalar(ScalarType::Real);
    let integer = Type::Scalar(ScalarType::Integer);
    let cases = [
        (
            flatppl_autodiff::jvp(&module, &["p"]).unwrap(),
            Type::Tuple(vec![real.clone(), integer.clone(), real.clone()].into()),
        ),
        (
            flatppl_autodiff::vjp(&module, &["p"]).unwrap(),
            Type::Tuple(
                vec![
                    real.clone(),
                    integer,
                    Type::Tuple(vec![real.clone(), real].into()),
                ]
                .into(),
            ),
        ),
    ];
    for (derivative, expected) in cases {
        let output = derivative
            .bindings()
            .find(|(_, binding)| derivative.resolve(binding.name) == "outputs")
            .unwrap()
            .1
            .rhs;
        assert_eq!(derivative.type_of(output), Some(&expected));
        lower(&flatppl_syntax::print(&derivative));
    }
}

#[test]
fn tuple_fields_receive_query_directions_and_weights() {
    let module = lower(
        "p = (pair = (2.0, 4), meta = true)\ninputs = p\noutputs = (square = p.pair[1] * p.pair[1], pair = p.pair)\n",
    );
    for product in [flatppl_autodiff::jvp, flatppl_autodiff::vjp] {
        let derivative = product(&module, &["p"]).unwrap();
        let reparsed = lower(&flatppl_syntax::print(&derivative));
        flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
    }
}

#[test]
fn conditional_gradient_is_the_plain_chain_rule() {
    let module = lower(
        "
x = elementof(reals)
lp = ifelse(x > 0.0, log(x), log(-x))
inputs = x
outputs = lp
",
    );
    let text = flatppl_syntax::print(&gradient(&module, &["x"]).unwrap());
    // As jax.grad: no cotangent test; the branch not taken may give 0 * inf.
    assert!(!text.contains("iszero("), "{text}");
    let mut reparsed = flatppl_syntax::parse(&text).unwrap();
    assert_inferred(&mut reparsed);
    flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
}

#[test]
fn log_density_pullback_reads_an_interior_variate_outside_the_support() {
    let module = lower(
        "
x = elementof(reals)
a = elementof(posreals)
lp = logdensityof(Gamma(shape = a, rate = 1.0), x)
inputs = (x, a)
outputs = lp
",
    );
    let text = flatppl_syntax::print(&gradient(&module, &["a"]).unwrap());
    // The log density evaluates log(x) only for positive observations.
    assert!(text.contains("x > 0.0"), "{text}");
    let mut reparsed = flatppl_syntax::parse(&text).unwrap();
    assert_inferred(&mut reparsed);
}

#[test]
fn shape_reads_do_not_make_values_active() {
    let module = lower(
        "
x = elementof(cartpow(reals, 3))
lp = sum(x) + real(lengthof(x))
inputs = x
outputs = lp
",
    );
    let text = flatppl_syntax::print(&gradient(&module, &["x"]).unwrap());
    assert!(text.contains("d_x = fill(1.0, 3)"), "{text}");
}

#[test]
fn power_and_logsumexp_round_trip() {
    let module = lower(
        "
x = elementof(cartpow(reals, 3))
lp = logsumexp(x .^ 2)
inputs = x
outputs = lp
",
    );
    for transform in [gradient, flatppl_autodiff::jvp, flatppl_autodiff::vjp] {
        let text = flatppl_syntax::print(&transform(&module, &["x"]).unwrap());
        let mut reparsed = flatppl_syntax::parse(&text).unwrap();
        assert_inferred(&mut reparsed);
        flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
    }
}

#[test]
fn weighted_logsumexp_cancels_the_weight_before_division() {
    use flatppl_core::{BuiltinId, ConstRef, Idx, Node, NodeId, graph};
    for model in [
        "p=elementof(unitinterval)\noutputs=logdensityof(normalize(superpose(weighted(p,Poisson(2.0)),weighted(1.0-p,Dirac(0)))),0)",
        "p=elementof(unitinterval)\nm=normalize(superpose(weighted(1.0-p,Dirac(0)),weighted(p,Binomial(3,0.4))))\noutputs=logdensityof(iid(m,3),[0,0,0])",
        "p=elementof(nonnegreals)\noutputs=logdensityof(normalize(superpose(weighted(p,Normal(0.0,1.0)),weighted(1.0,Normal(1.0,1.0)))),0.0)",
        "p=elementof(cartpow(nonnegreals,2))\noutputs=logdensityof(normalize(ksuperpose(Normal,p,[0.0,1.0],sigma=1.0)),0.0)",
        "p=elementof(nonnegreals)\nm=normalize(superpose(weighted(p,Normal(0.0,1.0)),Normal(1.0,1.0)))\noutputs=logdensityof(iid(m,3),[0.0,0.5,1.0])",
        "p=elementof(cartpow(reals,3))\nw=elementof(reals)\nm~normalize(superpose(weighted(w,Normal(0.0,1.0)),Normal(1.0,1.0)))\nK=kernelof(m,w=w)\noutputs=logdensityof(K.(p),[0.0,0.5,1.0])",
    ] {
        let module = lower(&format!("{model}\ninputs=p\n"));
        for transform in [gradient, flatppl_autodiff::jvp, flatppl_autodiff::vjp] {
            let d = transform(&module, &["p"]).unwrap();
            let text = flatppl_syntax::print(&d);
            let weight = d
                .binding(d.binding_by_name(d.symbol("p").unwrap()).unwrap())
                .rhs;
            // At zero, the log numerator's partial is N0(x)/N1(x).
            for i in 0..d.node_count() {
                let Node::Call(call) = d.node(NodeId::from_usize(i)) else {
                    continue;
                };
                let denominator = match (call.head.builtin(), call.args.as_ref()) {
                    (Some(BuiltinId::Divide), [_, den]) => *den,
                    (Some(BuiltinId::Broadcast), [f, _, den])
                        if d.const_ref(*f) == Some(ConstRef::Builtin(BuiltinId::Divide)) =>
                    {
                        *den
                    }
                    _ => continue,
                };
                assert_ne!(graph::resolve_ref(&d, denominator).0, weight, "{text}");
            }
            let mut reparsed = flatppl_syntax::parse(&text).unwrap();
            assert_inferred(&mut reparsed);
            flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
        }
    }
}

#[test]
fn shared_weights_reduce_together_across_observations() {
    use flatppl_core::{BuiltinId, graph};
    let m = lower(
        r#"
p = elementof(cartpow(nonnegreals, 3))
m = normalize(superpose(weighted(p[1], Normal(0.0, 1.0)), Normal(3.0, 1.0),
    weighted(p[2], Normal(1.0, 1.0)), weighted(p[3], Normal(2.0, 1.0))))
inputs = p
outputs = logdensityof(iid(m, 2), [0.0, 1.0])
"#,
    );
    let d = gradient(&m, &["p"]).unwrap();
    let text = flatppl_syntax::print(&d);
    let sums = d
        .bindings()
        .filter(|(_, b)| graph::expect_call(&d, b.rhs, BuiltinId::Aggregate).is_some());
    assert_eq!(sums.count(), 1, "{text}");
    assert_inferred(&mut flatppl_syntax::parse(&text).unwrap());
}

#[test]
fn beta_shape_gradients_broadcast_special_functions() {
    let module = lower(
        r#"
alpha = elementof(posreals)
beta = elementof(cartpow(posreals, 2))
x = elementof(cartpow(reals, 2))
score = logdensityof(Beta.(alpha, beta), x)
inputs = (alpha, beta, x)
outputs = score
"#,
    );
    let result = gradient(&module, &["alpha", "beta", "x"]).unwrap();
    let text = flatppl_syntax::print(&result);
    assert!(text.contains(".digamma."), "{text}");
    let mut reparsed = flatppl_syntax::parse(&text).unwrap();
    assert_inferred(&mut reparsed);
    flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
}

#[test]
fn multivariate_density_rules_preserve_directional_shapes() {
    let module = lower(
        r#"
alpha = elementof(cartpow(posreals, 2))
simplex = elementof(stdsimplex(2))
mu = elementof(cartpow(reals, 2))
cov = elementof(cartpow(reals, [2, 2]))
x = elementof(cartpow(reals, 2))
score = logdensityof(Dirichlet(alpha), simplex) + logdensityof(MvNormal(mu, cov), x)
inputs = (alpha, simplex, mu, cov, x)
outputs = score
"#,
    );
    let wrt = ["alpha", "simplex", "mu", "cov", "x"];
    for result in [
        gradient(&module, &wrt).unwrap(),
        flatppl_autodiff::vjp(&module, &wrt).unwrap(),
        flatppl_autodiff::jvp(&module, &wrt).unwrap(),
    ] {
        let text = flatppl_syntax::print(&result);
        let mut reparsed = flatppl_syntax::parse(&text).unwrap();
        assert_inferred(&mut reparsed);
        flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
    }
}

#[test]
fn empty_selections_follow_the_primal_and_tangent_abis() {
    let input = lower("primal = 2.0\noutputs = primal\n");
    let gradient = flatppl_syntax::print(&gradient(&input, &[]).unwrap());
    assert!(gradient.contains("outputs = primal"), "{gradient}");
    assert!(!gradient.contains("inputs"), "{gradient}");

    let tangent = flatppl_syntax::print(&flatppl_autodiff::jvp(&input, &[]).unwrap());
    assert!(
        tangent.contains("outputs = (primal, d_output_1)"),
        "{tangent}"
    );
    assert!(tangent.contains("d_output_1 = 0.0"), "{tangent}");
    assert!(!tangent.contains("inputs"), "{tangent}");

    let cotangent = flatppl_syntax::print(&flatppl_autodiff::vjp(&input, &[]).unwrap());
    assert!(cotangent.contains("inputs = cotangent_1"), "{cotangent}");
    assert!(cotangent.contains("outputs = primal"), "{cotangent}");
}

#[test]
fn poisson_observation_is_discrete_even_with_a_real_abi() {
    let module = lower(
        "
rate = elementof(posreals)
observed = elementof(reals)
score = logdensityof(Poisson(rate), observed)
inputs = (rate, observed)
outputs = score
",
    );
    let error = gradient(&module, &["observed"]).unwrap_err();
    assert!(
        error.to_string().contains("discrete observation"),
        "{error}"
    );
    assert!(gradient(&module, &["rate"]).is_ok());
}

#[test]
fn bernoulli_ad_accepts_a_broadcast_boolean_conversion() {
    let module = lower(
        "
p = elementof(unitinterval)
present = elementof(cartpow(booleans, 2))
probabilities = addaxes(ifelse.(boolean.(present), p, 0.0), 0, 1) .+ zeros([2, 2])
observed = rowstack([[1, 0], [0, 0]])
score = logdensityof(Bernoulli.(probabilities), observed)
inputs = (p, present)
outputs = score
",
    );
    let derivative = gradient(&module, &["p"]).unwrap();
    let printed = flatppl_syntax::print(&derivative);
    let mut reparsed = flatppl_syntax::parse(&printed).unwrap();
    assert_inferred(&mut reparsed);
    flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
}

#[test]
fn array_and_fill_derivatives_round_trip_with_permuted_axes() {
    let module = lower(
        "
data = elementof(cartpow(reals, 12))
offset = elementof(reals)
last = 1 + 1
order = [3, 1, last]
weights = array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0], [2, 3, 2], [1, 2, 3])
picked = array(data .+ fill(offset, 12), [2, 3, 2], order)
inputs = (data, offset)
outputs = sum(picked .* weights)
",
    );
    for differentiate in [gradient, flatppl_autodiff::jvp, flatppl_autodiff::vjp] {
        let derived = differentiate(&module, &["data", "offset"]).unwrap();
        let mut parsed = flatppl_syntax::parse(&flatppl_syntax::print(&derived)).unwrap();
        assert_inferred(&mut parsed);
        flatppl_determinizer::is_flatpdl(&parsed).unwrap();
    }
}

#[test]
fn stacking_all_unstacked_rows_again_reads_the_matrix() {
    let module = lower(
        "
P = elementof(cartpow(reals, [3, 2]))
rows = ((row, matrix) -> matrix[row, :]).(indicesof(zeros(3)), [P])
picked = rows[[1, 3, 3]]
lp = sum(rowstack(picked) * [1.0, 2.0])
inputs = P
outputs = lp
",
    );
    let text = flatppl_syntax::print(&gradient(&module, &["P"]).unwrap());
    // The cotangent of `picked` is a matrix. Its pullback through `rows[...]` gives the rows
    // of that matrix, and the pullback of the row map stacks them again: the matrix itself.
    assert!(!text.contains("rowstack(_ad_"), "{text}");
    // The vector of rows that the fold made redundant is not left behind unread.
    let tokens: Vec<_> = text
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .collect();
    for line in text.lines() {
        if let Some((name, _)) = line.split_once(" = ")
            && name.starts_with("_ad_bar")
        {
            let uses = tokens.iter().filter(|&&token| token == name).count();
            assert!(uses > 1, "{name} is unread:\n{text}");
        }
    }
    let mut reparsed = flatppl_syntax::parse(&text).unwrap();
    assert_inferred(&mut reparsed);
}
