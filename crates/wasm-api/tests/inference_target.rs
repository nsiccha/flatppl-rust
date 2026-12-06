use flatppl_wasm_api::prepare_inference_target_str;
use serde_json::{Value, json};

fn prepare(source: &str, target: &str) -> Value {
    prepare_request(json!({"source":source,"target":target}))
}

fn prepare_request(request: Value) -> Value {
    let response: Value =
        serde_json::from_str(&prepare_inference_target_str(&request.to_string()).unwrap()).unwrap();
    assert!(response.get("error").is_none(), "{response}");
    response
}

fn assert_true(target: &Value, point: &str, predicate: &str) {
    let source = format!(
        "m=load_module(\"target\",q={point})\nu=load_module(\"inverse\",point=m.outputs.point)\noutputs={predicate}\n"
    );
    let mut module = flatppl_syntax::parse(&source).unwrap();
    let sources = serde_json::from_value(
        json!({"target":target["source"],"inverse":target["inverse"]["source"]}),
    )
    .unwrap();
    let bundle = flatppl_mathdoc::render::resolve_bundle(
        &module,
        "test.flatppl",
        &sources,
        &Default::default(),
    )
    .unwrap();
    let _ = flatppl_infer::infer_module(&mut module, &bundle, flatppl_infer::Level::Shape);
    let output = module.symbol("outputs").unwrap();
    let module = flatppl_determinizer::determinize_with_options(
        &module,
        &bundle,
        Some(&[output]),
        &Default::default(),
    )
    .unwrap();
    let text = flatppl_stablehlo::emit(
        &module,
        flatppl_stablehlo::Mode::LogDensity,
        &flatppl_stablehlo::EmitOptions {
            dtype: flatppl_stablehlo::Dtype::F64,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        text.contains("stablehlo.constant dense<true>"),
        "{text}\n{target}"
    );
}

#[test]
fn normal_target_has_one_vector_input_and_an_inverse() {
    let target = prepare("posterior=Normal(0.0,1.0)", "posterior");
    assert_eq!(target["dimension"], 1);
    assert_true(
        &target,
        "[0.4]",
        "land(abs(m.outputs.grad[1]+0.4)<1e-12,land(abs(m.outputs.point-0.4)<1e-12,abs(u.outputs[1]-0.4)<1e-12))",
    );
}

#[test]
fn positive_target_includes_the_forward_chart_volume() {
    let target = prepare("posterior=truncate(Normal(0.0,1.0),posreals)", "posterior");
    assert_true(
        &target,
        "[0.4]",
        "land(abs(m.outputs.grad[1]-(1.0-exp(0.8)))<1e-12,land(abs(m.outputs.point-exp(0.4))<1e-12,abs(u.outputs[1]-0.4)<1e-12))",
    );
}

#[test]
fn coupled_record_charts_flatten_and_roundtrip_in_domain_order() {
    let target = prepare(
        "posterior=Lebesgue(cartprod(cuts=ordered(2),effects=zerosum(3),weights=stdsimplex(3),scale=posreals))",
        "posterior",
    );
    assert_eq!(target["dimension"], 7);
    let point = "[1.0,log(2.0),1.0,2.0,0.0,0.0,0.0]";
    assert_true(
        &target,
        point,
        &format!(
            "land(abs(m.outputs.value-(log(2.0)-3.0*log(3.0)))<1e-11,land(abs(m.outputs.grad[2]-1.0)<1e-12,land(abs(m.outputs.grad[7]-1.0)<1e-12,sum(abs.(u.outputs .- {point}))<1e-11)))"
        ),
    );
    let matrix = prepare("posterior=Lebesgue(cartpow(reals,[2,2]))", "posterior");
    assert_true(
        &matrix,
        "[1.0,2.0,3.0,4.0]",
        "land(abs(m.outputs.point[2,1]-3.0)<1e-12,sum(abs.(u.outputs .- [1.0,2.0,3.0,4.0]))<1e-12)",
    );
}

#[test]
fn powers_of_coupled_domains_keep_nested_variate_structure() {
    let target = prepare("posterior=Lebesgue(cartpow(stdsimplex(3),2))", "posterior");
    assert_eq!(target["dimension"], 4);
    assert_eq!(
        target["domain"],
        json!({"set":"cartpow","of":{"set":"stdsimplex","n":3},"shape":[2]})
    );
}

#[test]
fn conditioned_targets_use_the_marginal_support() {
    let source = r#"
s ~ Exponential(1.0)
y ~ Normal(0.0, s)
joint_model = lawof(record(s = s, y = y))
K, prior = disintegrate(["y"], joint_model)
updated = bayesupdate(likelihoodof(K, record(y = 1.0)), prior)
conditioned = restrict(joint_model, record(y = 1.0))
"#;
    for name in ["updated", "conditioned"] {
        let target = prepare(source, name);
        assert_eq!(
            target["domain"]["fields"],
            json!([{"name":"s","set":{"set":"nonnegreals"}}])
        );
        // For q = log(s), the likelihood's 1/s cancels the Jacobian.
        // log p(q, y=1) = -s - 1/(2s²) - log(2π)/2.
        assert_true(
            &target,
            "[-log(2.0)]",
            "land(abs(m.outputs.value+2.5+log(2.0*pi)/2.0)<1e-12,land(abs(m.outputs.grad[1]-3.5)<1e-12,abs(u.outputs[1]+log(2.0))<1e-12))",
        );
    }
}

#[test]
fn an_improper_prior_can_supply_a_proper_posterior_target() {
    let target = prepare(
        "a=elementof(reals)\ny~Normal(a,2.0)\nK=kernelof(y,a)\nposterior=bayesupdate(likelihoodof(K,3.0),Lebesgue(cartprod(a=reals)))",
        "posterior",
    );
    assert_true(&target, "[1.0]", "abs(m.outputs.grad[1]-0.5)<1e-12");
}

#[test]
fn score_and_gradient_share_the_mixture_component_densities() {
    let target = prepare(
        "p ~ Uniform(unitinterval)
counts(n, p) = iid(Binomial(n, p), 2)
y ~ normalize(ksuperpose(counts, ones(3), indicesof(zeros(3)), p))
posterior = bayesupdate(likelihoodof(kernelof(y, p), [1, 2]), lawof(record(p = p)))",
        "posterior",
    );
    // Each observed count needs one density broadcast over the three possible sizes.
    let source = target["source"].as_str().unwrap();
    assert!(source.matches("Binomial").count() <= 2, "{source}");
}

#[test]
fn a_fixed_rng_state_supports_pathwise_inference() {
    let target = prepare(
        "x ~ Normal(0.0, 1.0)
a = rand(Normal(x, 1.0), rnginit(1))[1]
y ~ Normal(a, 1.0)
posterior = bayesupdate(likelihoodof(kernelof(y, x), 0.42), lawof(record(x = x)))",
        "posterior",
    );
    let source = target["source"].as_str().unwrap();
    assert_eq!(source.matches("rnginit(").count(), 1, "{source}");
}

#[test]
fn ordinary_regression_and_eight_schools_use_the_selected_posterior() {
    let regression = prepare(
        include_str!("../../mathdoc/tests/fixtures/linear-regression.flatppl"),
        "posterior",
    );
    assert_eq!(regression["dimension"], 3);
    assert_true(
        &regression,
        "[0.55,2.34,0.0]",
        "land(abs(m.outputs.grad[1]+0.0631111111111109)<1e-10,land(abs(m.outputs.grad[2]+0.26239999999999986)<1e-10,abs(m.outputs.grad[3]+5.308272888888888)<1e-10))",
    );
    let schools = prepare(
        include_str!("../../../fixtures/flatppl/eight-schools.flatppl"),
        "posterior",
    );
    assert_eq!(schools["dimension"], 10);
}

#[test]
fn an_outer_posterior_normalization_omits_only_constant_evidence() {
    let target = prepare_request(json!({
        "source":"m=load_module(\"model\")\nalias=m.posterior\nwrapped=normalize(alias)",
        "target":"wrapped","sources":{"model":include_str!("../../mathdoc/tests/fixtures/linear-regression.flatppl")}
    }));
    assert_true(
        &target,
        "[0.55,2.34,0.0]",
        "land(abs(m.outputs.grad[1]+0.0631111111111109)<1e-10,abs(m.outputs.grad[3]+5.308272888888888)<1e-10)",
    );
    let conditional = prepare(
        "mu~Normal(0.0,1.0)\ny~normalize(truncate(Normal(mu,1.0),interval(0,inf)))\nposterior=lawof((mu=mu,y=y))",
        "posterior",
    );
    assert_true(
        &conditional,
        "[0.0,0.0]",
        "land(abs(m.outputs.grad[1]-(1.0-sqrt(2.0/pi)))<1e-10,abs(m.outputs.grad[2])<1e-10)",
    );
}

#[test]
fn imported_data_remains_fixed_and_uses_the_host_identity() {
    let library = "d=load_data(\"d.json\",cartpow(reals,2))\nposterior=Normal(d[1],d[2])";
    let offset = library[..library.find("load_data").unwrap()]
        .encode_utf16()
        .count()
        .to_string();
    let target = prepare_request(json!({
        "source":"m=load_module(\"library\")\nposterior=m.posterior",
        "target":"posterior","path":"main.flatppl",
        "sources":{"opaque:library":library},
        "fixedCalls":{"opaque:library":{(offset):[2.0,3.0]}},
        "resolutions":{"main.flatppl":{"modules":{"library":"opaque:library"}},"opaque:library":{"data":{"d.json":"archive:data"}}}
    }));
    assert_eq!(target["dimension"], 1);
    let edges = target["resolutions"][target["path"].as_str().unwrap()]["data"]
        .as_object()
        .unwrap();
    assert!(
        edges.values().any(|value| value == "archive:data"),
        "{target}"
    );
    assert!(
        target["source"].as_str().unwrap().contains("load_data("),
        "{target}"
    );
}

#[test]
fn host_fixed_values_resolve_data_dependent_coordinate_bounds_and_sizes() {
    let source = "settings=load_data(\"settings.json\",cartprod(limits=cartpow(reals,2)))\nn=load_data(\"n.json\",posintegers)\nrows=load_data(\"rows.csv\",cartpow(cartprod(v=reals),n))\nposterior=joint(v=Uniform(interval(settings.limits[1],settings.limits[2])),z=Normal(sum(rows.v),1.0))";
    let fixed: serde_json::Map<String, Value> = source
        .match_indices("load_data")
        .zip([
            json!({"limits":[1.0,4.0]}),
            json!(2),
            json!({"v":[2.0,3.0]}),
        ])
        .map(|((offset, _), value)| (source[..offset].encode_utf16().count().to_string(), value))
        .collect();
    let target = prepare_request(json!({
        "source":source,
        "path":"main.flatppl","target":"posterior",
        "fixedCalls":{"main.flatppl":fixed}
    }));
    assert_eq!(target["dimension"], 2);
    assert_eq!(
        target["domain"]["fields"][0]["set"],
        json!({"set":"interval","lo":1.0,"hi":4.0})
    );
}

#[test]
fn named_and_hydrated_bounds_choose_the_same_bounded_chart() {
    for (source, midpoint) in [
        (
            "posterior=Uniform(interval(0.0,pi))",
            std::f64::consts::FRAC_PI_2,
        ),
        ("hi=2.0*2.0\nposterior=Uniform(interval(0.0,hi))", 2.0),
        (
            "# 😀\nhi=load_data(\"hi.json\",reals)\nposterior=Uniform(interval(0.0,hi))",
            2.0,
        ),
        (
            "# 😀\nh=2.0*load_data(\"hi.json\",posreals)\nposterior=Uniform(interval(0.0,h))",
            4.0,
        ),
        (
            "# 😀\nposterior=Uniform(interval(0.0,load_data(\"hi.json\",posreals)))",
            2.0,
        ),
    ] {
        let mut request = json!({"source":source,"target":"posterior"});
        if let Some(offset) = source.find("load_data") {
            let offset = source[..offset].encode_utf16().count().to_string();
            request["fixedCalls"] = json!({"model.flatppl":{(offset):4.0}});
        }
        let target = prepare_request(request);
        assert_eq!(
            target["domain"],
            json!({"set":"interval","lo":0.0,"hi":2.0*midpoint})
        );
    }
    let response: Value = serde_json::from_str(&prepare_inference_target_str(&json!({"source":"posterior=Uniform(interval(0.0,load_data(\"hi.json\",posreals)))","target":"posterior"}).to_string()).unwrap()).unwrap();
    assert!(
        response["error"]["message"]
            .as_str()
            .unwrap()
            .contains("fixed interval bound"),
        "{response}"
    );
}

#[test]
fn data_shape_derived_grid_prepares_a_numeric_gradient() {
    let target = prepare(
        "data=[1.0,2.0,3.0]\nn=lengthof(data)\n\
         a=elementof(reals)\nx=linspace(-1.0,1.0,n-1)\nz=a.*x\ny~Normal(z[1],1.0)\n\
         K=kernelof(y,a)\nposterior=bayesupdate(likelihoodof(K,0.0),joint(a=Normal(0.0,1.0)))",
        "posterior",
    );
    assert_eq!(target["dimension"], 1);
    assert_true(&target, "[0.4]", "abs(m.outputs.grad[1]+0.8)<1e-12");
}
