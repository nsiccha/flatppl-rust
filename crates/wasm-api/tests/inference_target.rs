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
    let mut source = format!(
        "m=load_module(\"target\",q={point})\nu=load_module(\"inverse\",point=m.outputs.point)\n"
    );
    let mut sources = json!({"target":target["source"],"inverse":target["inverse"]["source"]});
    if let Some(projection) = target.get("poissonFisher") {
        sources["projection"] = projection["source"].clone();
        source.push_str(&format!("f=load_module(\"projection\",q={point})\n"));
    }
    if let Some(metric) = target.get("fisher") {
        if let Some(coordinates) = metric.get("coordinates") {
            sources["metric_coordinates"] = coordinates["source"].clone();
            source.push_str(&format!(
                "c=load_module(\"metric_coordinates\",q={point})\n"
            ));
        }
        for key in ["inverse", "weights", "jvp", "vjp"] {
            sources[format!("metric_{key}")] = metric[key]["source"].clone();
        }
        source.push_str(&format!(
            "z=load_module(\"metric_inverse\",q=u.outputs)\nw=load_module(\"metric_weights\",q={point})\n"
        ));
        for (key, direction) in [
            ("jvp", "[2.0]"),
            ("vjp", "fill(3.0,lengthof(jvp_product.outputs))"),
        ] {
            let name = metric[key]["direction"].as_str().unwrap();
            source.push_str(&format!(
                "{key}_product=load_module(\"metric_{key}\",q={point},{name}={direction})\n"
            ));
        }
    }
    source.push_str(&format!("outputs={predicate}\n"));
    let mut module = flatppl_syntax::parse(&source).unwrap();
    let sources = serde_json::from_value(sources).unwrap();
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
fn fit_mle_keeps_joint_observations_and_map_keeps_the_prior() {
    let source = "x~Exponential(3.0)
y~Normal(x,1.0)
z~Normal(2.0*x,0.5)
L=joint_likelihood(likelihoodof(kernelof(y,x),1.0),likelihoodof(kernelof(z,x),3.0))
weight(p)=-p.x^2
P=normalize(bayesupdate(L,logweighted(weight,lawof((x=x)))))";
    let fit = |mode: &str| prepare_request(json!({"source":source,"target":"P","fit":mode}));
    let mle = fit("mle");
    assert_eq!(mle["domain"]["fields"][0]["set"]["set"], "nonnegreals");
    assert_true(
        &mle,
        "[1.0]",
        "abs(m.outputs.value+log(pi)+2.0)+abs(m.outputs.grad[1]-8.0)<1e-12",
    );
    assert_true(
        &fit("map"),
        "[1.0]",
        "abs(m.outputs.grad[1]-3.0)+abs(u.outputs[1]-1.0)<1e-12",
    );
}

#[test]
fn fit_mle_fisher_products_use_model_coordinates() {
    let source = "x~Normal(1.0,2.0)\ny~Normal(x,0.5)\nP=bayesupdate(likelihoodof(kernelof(y,x),1.0),lawof((x=x)))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"mle","fisher":true}));
    assert_true(
        &target,
        "[1.5]",
        "sum(abs.([m.outputs.point.x-1.5,z.outputs[1]-1.5,m.outputs.grad[1]+2.0,w.outputs[1]-2.0,jvp_product.outputs[1]-2.0,vjp_product.outputs[1]-3.0]))<1e-10",
    );
}

#[test]
fn fit_map_identifies_conditional_gaussian_coordinates() {
    let source = "a~Normal(1.0,2.0)\nx~Normal(a,3.0)\ny~Normal(x+a,1.0)\nP=bayesupdate(likelihoodof(kernelof(y,a,x),4.0),lawof((a=a,x=x)))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"map"}));
    assert_eq!(target["gaussianBlocks"], json!([1]));
    assert_true(&target, "[1.0,2.0]", "abs(m.outputs.grad[2]-8.0/9.0)<1e-12");
}

#[test]
fn fit_zero_sum_field_keeps_the_scale_in_model_coordinates() {
    let source = "n = sum([1, 2])\n\
                  scale ~ Exponential(1.0)\n\
                  b ~ tilt(iid(Normal(0.0, scale), n), Lebesgue(zerosum(n)))\n\
                  obs ~ Normal.(b, 1.0)\n\
                  L = likelihoodof(kernelof(obs, b, scale), [1.0, -1.0, 0.0])\n\
                  P = bayesupdate(L, lawof((b = b, scale = scale)))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"map"}));
    assert_eq!(target["dimension"], 3);
    assert_eq!(target["gaussianBlocks"], json!([0, 1]));
    assert!(target.get("charted").is_none());
    assert_true(
        &target,
        "[0.5,-0.25,2.0]",
        "abs(m.outputs.point.b[3]+0.25)+abs(m.outputs.point.scale-2.0)\
        +sum(abs.(u.outputs .- [0.5,-0.25,2.0]))\
        +sum(abs.(m.outputs.grad .- [0.0625,-1.0,-1.953125]))<1e-12",
    );
}

#[test]
fn fit_zero_sum_normals_exclude_their_mean_parameter() {
    let source = "a ~ Normal(0.0, 1.0)\n\
                  b ~ tilt(Normal.([a, 0.0], [1.0, 2.0]), Lebesgue(zerosum(2)))\n\
                  y ~ Normal.(b, 1.0)\n\
                  L = likelihoodof(kernelof(y, a, b), [1.0, -1.0])\n\
                  P = bayesupdate(L, lawof((a = a, b = b)))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"map"}));
    assert_eq!(target["gaussianBlocks"], json!([1]));
}

#[test]
fn fit_raw_nested_coordinates_include_interval_endpoints() {
    let source = "P=Lebesgue(cartprod(params=cartprod(s=posreals,f=cartpow(interval(-1,1),[2,2])),p=unitinterval))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"map"}));
    assert!(target.get("charted").is_none());
    let q = "[2.0,-1.0,-0.5,0.5,1.0,0.0]";
    assert_true(
        &target,
        q,
        &format!(
            "abs(m.outputs.point.params.s-2.0)+abs(m.outputs.point.params.f[2,1]-0.5)+abs(m.outputs.point.p)+sum(abs.(u.outputs .- {q}))<1e-12"
        ),
    );
}

#[test]
fn fit_structured_coordinates_omit_chart_volume() {
    let source = "P=Lebesgue(cartprod(w=stdsimplex(3),s=posreals))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"map"}));
    assert_eq!(target["charted"], true);
    let q = "[0.0,0.0,log(2.0)]";
    assert_true(
        &target,
        q,
        &format!(
            "abs(m.outputs.point.s-2.0)+abs(m.outputs.point.w[3]-1.0/3.0)+abs(m.outputs.value)+sum(abs.(m.outputs.grad))+sum(abs.(u.outputs .- {q}))<1e-12"
        ),
    );
}

#[test]
fn fit_mle_accepts_an_explicit_likelihood_domain() {
    let source = "x=elementof(reals)\ny~Normal(x,1.0)\nL=likelihoodof(kernelof(y,x),3.0)\nL_domain=cartprod(x=interval(0.0,2.0))";
    let target = prepare_request(json!({"source":source,"target":"L","fit":"mle"}));
    assert_eq!(target["domain"]["fields"][0]["set"]["hi"], 2.0);
    assert_true(&target, "[2.0]", "abs(m.outputs.grad[1]-1.0)<1e-12");
}

#[test]
fn fit_conditions_on_observations_with_or_without_normalization() {
    let source =
        "x~Normal(0.0,1.0)\ny~Normal(x,1.0)\nM=lawof((x=x,y=y))\nP=normalize(restrict(M,(y=2.0)))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"mle"}));
    assert_true(&target, "[2.0]", "abs(m.outputs.grad[1])<1e-12");
}

#[test]
fn mle_cannot_drop_unresolved_parameter_bounds() {
    for prior in [
        "Uniform(interval(0.0,a))",
        "locscale(Exponential(1.0),2.0,1.0)",
    ] {
        let source = format!(
            "a~Uniform(interval(1.0,2.0))\nx~{prior}\ny~Normal(x,1.0)\nz~Normal(a,1.0)\nP=bayesupdate(likelihoodof(kernelof((y=y,z=z),a,x),(y=4.0,z=1.5)),lawof((a=a,x=x)))"
        );
        let text = prepare_inference_target_str(
            &json!({"source":source,"target":"P","fit":"mle"}).to_string(),
        )
        .unwrap();
        assert!(text.contains("bounds"), "{text}");
    }
}

#[test]
fn mle_does_not_evaluate_the_prior_normalizer() {
    let source = "x~normalize(truncate(Normal(0.0,1.0),posreals))\ny~Normal(x,1.0)\nP=bayesupdate(likelihoodof(kernelof(y,x),2.0),lawof((x=x)))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"mle","fisher":true}));
    assert_true(&target, "[2.0]", "abs(m.outputs.grad[1])<1e-12");
}

#[test]
fn fit_mle_never_guesses_a_likelihood_from_a_log_weight() {
    let source = "w(x)=logdensityof(Poisson(exp(x)),3)\nP=logweighted(w,Normal(0.0,1.0))";
    let response = prepare_inference_target_str(
        &json!({"source":source,"target":"P","fit":"mle"}).to_string(),
    )
    .unwrap();
    let response: Value = serde_json::from_str(&response).unwrap();
    assert!(
        response["error"]["message"]
            .as_str()
            .is_some_and(|s| s.contains("likelihood")),
        "{response}"
    );
}

#[test]
fn fisher_uses_standard_prior_coordinates_for_both_products() {
    let source = "x~Normal(1.0,2.0)\ny~Normal(x,0.5)\nP=bayesupdate(likelihoodof(kernelof(y,x),1.0),lawof((x=x)))";
    let target = prepare_request(json!({"source":source,"target":"P","fisher":true}));
    // At z=1/4, x=1+2z=1.5. The prior gradient is -z, the likelihood adds -4.
    assert_true(
        &target,
        "[0.25]",
        "sum(abs.([m.outputs.point.x-1.5,z.outputs[1]-0.25,m.outputs.grad[1]+4.25,w.outputs[1]-2.0,jvp_product.outputs[1]-4.0,vjp_product.outputs[1]-6.0]))<1e-10",
    );
}

#[test]
fn poisson_geometry_returns_finite_displacements_and_matching_products() {
    let source = "x~Normal(0.0,1.0)\ny~Poisson(exp(x))\nP=bayesupdate(likelihoodof(kernelof(y,x),1),lawof((x=x)))";
    let target =
        prepare_request(json!({"source":source,"target":"P","fisher":true,"geometric":true}));
    // At x=0, 2 sqrt(exp x) = 2 and its derivative is 1.
    assert_true(
        &target,
        "[0.0]",
        "sum(abs.([c.outputs[1]-2.0,w.outputs[1]-1.0,jvp_product.outputs[1]-2.0,vjp_product.outputs[1]-3.0]))<1e-10",
    );
}

#[test]
fn geometric_coordinates_keep_the_local_fisher_weights() {
    // At x=0 both the mean and the scale or shape equal one.
    for (law, predicate) in [
        (
            "Normal(exp(x),exp(x))",
            "abs(c.outputs[1])+abs(c.outputs[2]-1.0)+abs(jvp_product.outputs[1]-2.0*sqrt(2.0))+abs(vjp_product.outputs[1]-3.0*(1.0+sqrt(2.0)))<1e-10",
        ),
        (
            "NegativeBinomial2(exp(x),exp(x))",
            "abs(c.outputs[1]-log(2.0))+abs(w.outputs[1]-sqrt(2.0))+abs(jvp_product.outputs[1]-1.0)+abs(vjp_product.outputs[1]-4.5)<1e-10",
        ),
    ] {
        let source = format!(
            "x~Normal(0.0,1.0)\ny~{law}\nP=bayesupdate(likelihoodof(kernelof(y,x),3),lawof((x=x)))"
        );
        let target =
            prepare_request(json!({"source":source,"target":"P","fisher":true,"geometric":true}));
        assert_true(&target, "[0.0]", predicate);
    }
}

#[test]
fn fisher_refuses_to_discard_a_conditional_truncation_mass() {
    // When the location is inferred, the missing mass varies with the parent.
    let source = "a=elementof(reals)
b=elementof(reals)
x=elementof(posreals)
y~Normal(x+a+b,1.0)
parents=joint(a=Normal(0.0,1.0),b=Normal(0.0,1.0))
child=functionof(joint(x=truncate(Normal(a+b,1.0),posreals)),a,b)
P=bayesupdate(likelihoodof(kernelof(y,a,b,x),1.0),jointchain(parents,child))
P_domain=cartprod(a=reals,b=reals,x=posreals)";
    let response: Value = serde_json::from_str(
        &prepare_inference_target_str(
            &json!({"source":source,"target":"P","fisher":true}).to_string(),
        )
        .unwrap(),
    )
    .unwrap();
    assert!(
        response["error"]["message"]
            .as_str()
            .is_some_and(|s| s.contains("Cannot separate this prior")),
        "{response}"
    );
}

#[test]
fn fisher_preserves_scalar_coordinates_under_power_and_truncation() {
    for model in [
        "v~InverseGamma(2,1)\nx=sqrt(v)",
        "x~normalize(truncate(Cauchy(0,2),interval(0,inf)))",
        "x~Laplace(0.0,1.0)",
        "x~locscale(StudentT(inf),2,3)",
        "x~normalize(truncate(locscale(StudentT(3),0,2),interval(0,inf)))",
    ] {
        let source = format!(
            "{model}\ny~Normal(x,1.0)\nP=bayesupdate(likelihoodof(kernelof(y,x),1.0),lawof((x=x)))"
        );
        let target = prepare_request(json!({"source":source,"target":"P","fisher":true}));
        assert_eq!(target["dimension"], 1);
    }
}

#[test]
fn fisher_accepts_categorical_probabilities_built_inside_a_broadcast() {
    let source = "x~iid(Beta(2.0,3.0),2)
class(p)=Categorical([p,1.0-p])
y~class.(x)
P=bayesupdate(likelihoodof(kernelof(y,x),[1,2]),lawof((x=x)))";
    let target = prepare_request(json!({"source":source,"target":"P","fisher":true}));
    assert_eq!(target["dimension"], 2);
}

#[test]
fn fisher_accepts_normalized_mixtures_with_a_common_weight_scale() {
    let source = "x ~ Normal(0,1)
p = invlogit(x)
M = normalize(superpose(weighted(2*p,Binomial(1,0.5)),weighted(2*(1-p),Dirac(0))))
y ~ iid(M,3)
P = bayesupdate(likelihoodof(kernelof(y,x),[0,1,1]),lawof((x=x)))";
    let target = prepare_request(json!({"source":source,"target":"P","fisher":true}));
    assert_eq!(target["dimension"], 1);
}

#[test]
fn fisher_sums_the_atom_and_count_probability_after_logit_lowering() {
    for weight in ["invlogit(x)", "0.5"] {
        let source = format!(
            "x~Normal(0,1)
p={weight}
M=normalize(superpose(weighted(p,Binomial(2,invlogit(x))),weighted(1-p,Dirac(0))))
y~iid(M,3)
P=bayesupdate(likelihoodof(kernelof(y,x),[0,1,1]),lawof((x=x)))"
        );
        let target = prepare_request(json!({"source":source,"target":"P","fisher":true}));
        assert_eq!(target["dimension"], 1);
    }
}

#[test]
fn fisher_accepts_exponential_mixture_weights() {
    for components in [
        "weighted(exp(x),Binomial(1,0.5)),weighted(1.0,Dirac(0))",
        "weighted(1.0,Binomial(1,0.5)),weighted(exp(x),Dirac(0))",
        "weighted(exp(x),Binomial(1,0.5)),weighted(exp(-x),Dirac(0))",
        "weighted(exp(x),Binomial(2,0.4)),weighted(1.5,Dirac(0)),weighted(0.5,Binomial(1,0.2))",
    ] {
        let source = format!(
            "x~Normal(0,1)
M=normalize(superpose({components}))
y~iid(M,3)
P=bayesupdate(likelihoodof(kernelof(y,x),[0,1,1]),lawof((x=x)))"
        );
        let target = prepare_request(json!({"source":source,"target":"P","fisher":true}));
        assert!(target["fisher"].is_object());
    }
}

#[test]
fn fisher_resolves_weights_computed_inside_an_iid_mixture() {
    let source = "x~Normal(0,1)
p=invlogit(x)
M=normalize(ksuperpose(Normal,[p,1-p],table(mu=[-1.0,1.0],sigma=[1.0,1.0])))
y~iid(M,2)
P=bayesupdate(likelihoodof(kernelof(y,x),[-2.0,1.0]),lawof((x=x)))";
    let target = prepare_request(json!({"source":source,"target":"P","fisher":true}));
    assert!(target["fisher"].is_object());
}

#[test]
fn fisher_names_unsupported_iid_mixtures() {
    for (first, second, data) in [
        ("Poisson(1.0)", "Poisson(3.0)", "[0,1,1]"),
        ("Poisson(1.0)", "Dirac(0)", "[0,1,1]"),
        ("Normal(0,1)", "Normal(3,1)", "[0.0,1.0,1.0]"),
    ] {
        let source = format!(
            "x~Normal(0,1)
p=invlogit(x)
M=normalize(superpose(weighted(p,{first}),weighted(1-p,{second})))
y~iid(M,3)
P=bayesupdate(likelihoodof(kernelof(y,x),{data}),lawof((x=x)))"
        );
        assert_eq!(prepare(&source, "P")["dimension"], 1);
        let response = prepare_inference_target_str(
            &json!({"source":source,"target":"P","fisher":true}).to_string(),
        )
        .unwrap();
        let response: Value = serde_json::from_str(&response).unwrap();
        assert_eq!(
            response["error"]["message"],
            "Fisher information is unavailable for this mixture likelihood."
        );
    }
}

#[test]
fn fisher_counts_a_shared_dispersion_once_per_observation() {
    for (shape, count) in [("x", 3), ("2.0", 0)] {
        let source = format!(
            "bounds=interval(0.0,2.0)
x~normalize(truncate(Exponential(1.0),bounds))
y~NegativeBinomial2.(x .* [1.0,2.0,3.0],{shape})
P=bayesupdate(likelihoodof(kernelof(y,x),[0,1,2]),lawof((x=x)))"
        );
        let target = prepare_request(json!({"source":source,"target":"P","fisher":true}));
        assert_eq!(target["fisher"]["nb2Dispersions"], count);
    }
}

#[test]
fn fisher_refuses_to_drop_a_non_likelihood_weight_or_an_unsupported_observation() {
    for source in [
        "w(x)=logdensityof(Poisson(exp(x)),3)\nP=logweighted(w,Normal(0.0,1.0))",
        "x~Normal(1.0,2.0)\ny~Cauchy(x,1.0)\nP=bayesupdate(likelihoodof(kernelof(y,x),1.0),lawof((x=x)))",
        "x~Normal(0.0,1.0)\ny~Normal(x,1.0)\nw(p)=-p.x^2\nP=bayesupdate(likelihoodof(kernelof(y,x),1.0),logweighted(w,lawof((x=x))))",
    ] {
        let response = prepare_inference_target_str(
            &json!({"source":source,"target":"P","fisher":true}).to_string(),
        )
        .unwrap();
        let response: Value = serde_json::from_str(&response).unwrap();
        assert!(
            response["error"]["message"]
                .as_str()
                .is_some_and(|s| s.contains("Fisher")),
            "{response}"
        );
    }
}

#[test]
fn poisson_projection_keeps_the_chart_volume_and_original_score() {
    let source = "x~Exponential(2.0)\ny~Poisson(x)\nP=normalize(bayesupdate(likelihoodof(kernelof(y,x),0),lawof(record(x=x))))";
    let ordinary = prepare(source, "P");
    let target = prepare_request(json!({"source":source,"target":"P","poissonFisher":true}));
    assert!(ordinary.get("poissonFisher").is_none());
    assert_eq!(ordinary["source"], target["source"]);
    assert_true(
        &target,
        "[log(2.0)]",
        "land(abs(f.outputs.rates[1]-2.0)<1e-12,land(abs(f.outputs.residual-log(4.0)+4.0)<1e-12,land(abs(f.outputs.residualGradient[1]+3.0)<1e-12,abs(m.outputs.grad[1]+5.0)<1e-12)))",
    );
    let map =
        prepare_request(json!({"source":source,"target":"P","poissonFisher":true,"fit":"map"}));
    assert_true(
        &map,
        "[2.0]",
        "sum(abs.([f.outputs.rates[1]-2.0,f.outputs.residual-log(2.0)+4.0,f.outputs.residualGradient[1]+2.0,m.outputs.grad[1]+3.0]))<1e-12",
    );
}

#[test]
fn poisson_projection_preserves_factor_order_and_other_observations() {
    let source = r#"
x~Normal(0.0,1.0)
y~Poisson(x*x)
ys~Poisson.([2.0*x*x,3.0*x*x])
zs~iid(Poisson(4.0*x*x),2)
z~Normal(x,1.0)
weight(p)=logdensityof(Poisson(2.0*p.x*p.x),3)
L=joint_likelihood(likelihoodof(kernelof(y,x),0),likelihoodof(kernelof(ys,x),[0,2]),
                   likelihoodof(kernelof(z,x),4.0),likelihoodof(kernelof(zs,x),[5,3]))
P=bayesupdate(L,logweighted(weight,lawof(record(x=x))))"#;
    let target = prepare_request(json!({"source":source,"target":"P","poissonFisher":true}));
    assert_true(
        &target,
        "[1.0]",
        "land(sum(abs.(f.outputs.rates .- [1.0,2.0,3.0,4.0,4.0]))<1e-12,abs(f.outputs.residualGradient[1]-4.0)<1e-12)",
    );
}

#[test]
fn projected_rate_arrays_follow_the_coordinate_order() {
    let source = r#"
x~Normal(0.0,1.0)
y~Poisson.(array([x*x,2.0*x*x,3.0*x*x,4.0*x*x],[2,2],[2,1]))
P=restrict(lawof((x=x,y=y)),(y=array([1,2,3,4],[2,2],[1,2])))"#;
    let target = prepare_request(json!({"source":source,"target":"P","poissonFisher":true}));
    assert_true(
        &target,
        "[1.0]",
        "sum(abs.(f.outputs.rates .- [1.0,3.0,2.0,4.0]))<1e-12",
    );
}

#[test]
fn a_poisson_log_weight_is_not_an_observation() {
    let source = "w(x)=logdensityof(Poisson(exp(x)),3)\nP=logweighted(w,Normal(0.0,1.0))";
    let target = prepare_request(json!({"source":source,"target":"P","poissonFisher":true}));
    assert!(target.get("poissonFisher").is_none());
    assert_true(&target, "[0.0]", "abs(m.outputs.grad[1]-2.0)<1e-12");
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
fn flat_vector_coordinates_need_no_gather_or_scatter() {
    let target = prepare("posterior=iid(Normal(0,1),3)", "posterior");
    let source = target["source"].as_str().unwrap();
    assert!(
        !source.contains("scatter(") && !source.contains("q["),
        "{source}"
    );
    assert_true(
        &target,
        "[1.0,-2.0,3.0]",
        "abs(m.outputs.grad[2]-2.0)<1e-12",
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
fn fixed_trial_counts_reduce_before_the_score_and_pullback() {
    let source = "p ~ Uniform(unitinterval)
y ~ iid(Binomial(100,p),3)
P = bayesupdate(likelihoodof(kernelof(y,p),[1,2,3]), lawof((p=p)))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"mle"}));
    let score = target["source"].as_str().unwrap();
    assert!(!score.contains("Binomial"), "{score}");
    // At p=1/2 the combinatorial factor is C(100,1) C(100,2) C(100,3).
    assert_true(
        &target,
        "[0.5]",
        "abs(m.outputs.value-log(100.0*4950.0*161700.0)+300.0*log(2.0)) + abs(m.outputs.grad[1]-(6.0-294.0)/0.5)<1e-10",
    );
}

#[test]
fn binomial_logit_vectors_keep_the_coefficient_in_both_tails() {
    let source = "x ~ Normal(0, 100)
y ~ Binomial.([2,3,5],invlogit.(x .+ [0.0,0.0,0.0]))
P = bayesupdate(likelihoodof(kernelof(y,x),[2,0,4]), lawof((x=x)))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"mle"}));
    let score = target["source"].as_str().unwrap();
    assert!(!score.contains("Binomial"), "{score}");
    // Six successes, four failures, and C(5,4) ways to get the last count.
    for (point, loss) in [("[-800.0]", 4800), ("[800.0]", 3200)] {
        assert_true(
            &target,
            point,
            &format!("abs(m.outputs.value-log(5.0)+{loss})<1e-10"),
        );
    }
}

#[test]
fn fixed_bernoulli_trials_and_geometric_waits_keep_their_scores() {
    // Both data sets give three successes. The waiting times count failures.
    for (law, data, failures) in [
        ("Bernoulli", "[true,true,true]", 0),
        ("Geometric", "[0,2,3]", 5),
    ] {
        let source = format!(
            "p ~ Uniform(unitinterval)
y ~ iid({law}(p),3)
P = bayesupdate(likelihoodof(kernelof(y,p),{data}), lawof((p=p)))"
        );
        let target = prepare_request(json!({"source":source,"target":"P","fit":"mle"}));
        assert_true(
            &target,
            "[0.25]",
            &format!(
                "abs(m.outputs.value-3*log(0.25)-{failures}*log(0.75)) \
                 + abs(m.outputs.grad[1]-(3/0.25-{failures}/0.75))<1e-10"
            ),
        );
    }
}

#[test]
fn matrix_logit_scores_keep_finite_tails() {
    let source = "x ~ iid(Normal(0, 100), 4)
z = array(x, [2, 2], [1, 2])
y ~ Bernoulli.(invlogit.(z))
P = bayesupdate(likelihoodof(kernelof(y,x), array([1,0,1,0],[2,2],[1,2])), lawof((x=x)))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"mle"}));
    let score = target["source"].as_str().unwrap();
    assert!(!score.contains("Bernoulli"), "{score}");
    assert_true(
        &target,
        "[-800.0,0.0,log(3.0),800.0]",
        "abs(m.outputs.value+1600.0-log(3.0/8.0))<1e-10",
    );
}

#[test]
fn matrix_poisson_scores_keep_finite_log_rates() {
    let source = "x ~ iid(Normal(0, 100), 4)
z = array(x, [2, 2], [1, 2])
y ~ Poisson.(exp.(z))
P = bayesupdate(likelihoodof(kernelof(y,x), array([1,0,1,0],[2,2],[1,2])), lawof((x=x)))";
    let target = prepare_request(json!({"source":source,"target":"P","fit":"mle"}));
    assert_true(
        &target,
        "[-800.0,0.0,log(3.0),log(2.0)]",
        "abs(m.outputs.value+806.0-log(3.0)) + sum(abs.(m.outputs.grad .- [1.0,-1.0,-2.0,-2.0]))<1e-10",
    );
}

#[test]
fn opposite_binary_outcomes_share_the_logistic_tail() {
    for (law, data) in [
        ("Bernoulli.(invlogit.(x))", "[1,0,1]"),
        ("Binomial.(5,invlogit.(x))", "[1,2,4]"),
    ] {
        let target = prepare(
            &format!(
                "x ~ iid(Normal(0.0,1.0),3)
y ~ {law}
P = bayesupdate(likelihoodof(kernelof(y,x),{data}), lawof((x=x)))"
            ),
            "P",
        );
        let source = target["source"].as_str().unwrap();
        // The Binomial coefficient has a separate log1p(n).
        assert_eq!(source.matches("log1p.(exp.").count(), 1, "{source}");
    }
}

#[test]
fn binary_mixture_score_reuses_the_shifted_sum_from_the_gradient() {
    let target = prepare(
        "p ~ Uniform(unitinterval)
m = normalize(superpose(weighted(p, Normal(0.0, 1.0)), weighted(1.0-p, Normal(1.0, 1.0))))
y ~ iid(m, 3)
posterior = bayesupdate(likelihoodof(kernelof(y, p), [0.0, 0.5, 1.0]), lawof(record(p = p)))",
        "posterior",
    );
    let source = target["source"].as_str().unwrap();
    // A second logsumexp in the value would traverse every observation again.
    assert!(!source.contains("logsumexp("), "{source}");
    assert_eq!(source.matches("log1p.(").count(), 1, "{source}");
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
fn imported_kernel_keeps_its_observation_draw_inside_the_law() {
    let target = prepare_request(json!({
        "sources": {"sensor": "mu~Normal(0,1)\ny~Normal(mu,1)\nK=kernelof(record(y=y),mu)"},
        "source": "sensor=load_module(\"sensor\")
x~Normal(0,1)
model=sensor.K(mu=2*x)
L=likelihoodof(functionof(model,x),record(y=3.0))
P=bayesupdate(L,lawof(record(x=x)))",
        "target": "P"
    }));
    // At x=1 both standardised residuals are one. The score derivative is 2 - 1.
    assert_true(
        &target,
        "[1.0]",
        "abs(m.outputs.value+log(2*pi)+1.0)+abs(m.outputs.grad[1]-1.0)<1e-12",
    );
}

#[test]
fn nested_likelihoods_use_the_supplied_point_instead_of_the_inner_draw() {
    for sensor in [
        "mu~Normal(0,1)\ny~Normal(mu,1)\nK=kernelof(y,mu)\nL=likelihoodof(K,3.0)",
        "mu~Normal(0,1)\nK=functionof(Normal(mu,1),mu)\nL=likelihoodof(K,3.0)",
    ] {
        let target = prepare_request(json!({
            "sources":{"sensor":sensor},
            "source":"sensor=load_module(\"sensor\")
x~Normal(0,1)
s=logdensityof(sensor.L,record(mu=2*x))
term=logweighted(s,Dirac(0))
L=likelihoodof(functionof(term,x),0)
P=bayesupdate(L,lawof(record(x=x)))",
            "target":"P"
        }));
        assert_true(
            &target,
            "[1.0]",
            "abs(m.outputs.value+log(2*pi)+1.0)+abs(m.outputs.grad[1]-1.0)<1e-12",
        );
    }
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
fn a_bayesian_update_retains_a_file_dependent_prior_bound() {
    let source = "hi=load_data(\"hi.json\",posreals)\nx~Uniform(interval(0.0,hi))\n\
        y~Normal(x,1.0)\nK=kernelof(y,x)\n\
        posterior=bayesupdate(likelihoodof(K,1.0),lawof(record(x=x)))";
    let offset = source.find("load_data").unwrap().to_string();
    let target = prepare_request(json!({
        "source":source, "target":"posterior", "fixedCalls":{"model.flatppl":{(offset):4.0}}
    }));
    assert_eq!(
        target["domain"]["fields"][0]["set"],
        json!({"set":"interval","lo":0.0,"hi":4.0})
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

#[test]
fn guarded_fixed_design_is_optional_and_retains_live_rows() {
    let source = r#"
d=load_data("rows.csv",cartpow(cartprod(x=reals,z=reals,y=reals),12))
a ~ Normal(0.0,1.0)
b ~ Normal(0.0,1.0)
y ~ Normal.(d.x .* a .+ d.z .* b, 1.0)
K=kernelof(record(y=y),a=a,b=b)
P=bayesupdate(likelihoodof(K,record(y=d.y)),lawof(record(a=a,b=b)))"#;
    let checked = |source: &str| {
        prepare_request(json!({"source":source,"target":"P","checkFixedDesign":true}))
    };
    let target = checked(source);
    let guard = target["fixedDesignCheck"].as_str().unwrap();
    assert!(guard.contains("qr(") && guard.contains("load_data("));
    assert!(!guard.contains("elementof("));
    assert!(target["source"].as_str().unwrap().contains("qr("));
    for original in [
        prepare(source, "P"),
        checked(&source.replace("d.x .* a", "(d.x .+ b) .* a")),
    ] {
        assert!(original.get("fixedDesignCheck").is_none());
        assert!(!original["source"].as_str().unwrap().contains("qr("));
    }
}

#[test]
fn scaled_half_student_prior_retains_its_bound() {
    for (location, scale, check) in [
        ("0.0", "2.5", "m.outputs.point.sigma>0.0"),
        ("3.0", "-2.5", "m.outputs.point.sigma<3.0"),
    ] {
        let source = format!(
            "sigma~locscale(normalize(truncate(StudentT(3),interval(0.0,inf))),{location},{scale})\ny~Normal(sigma,1.0)\nP=bayesupdate(likelihoodof(kernelof(y,sigma),1.0),lawof((sigma=sigma)))"
        );
        let target = prepare(&source, "P");
        assert_true(&target, "[-2.0]", check);
        assert_true(&target, "[4.0]", check);
    }
}

#[test]
fn inspection_preserves_correlated_observations_as_one_term() {
    let source = r#"theta ~ Normal(0.0, 2.0)
twice = 2.0 * theta
y ~ MvNormal(mu = [theta, theta], cov = rowstack([[1.0, 0.3], [0.3, 1.0]]))
K = kernelof(y, theta)
obs = [1.0, 3.0]
L = likelihoodof(K, obs)
P = lawof(record(theta = theta))
post = bayesupdate(L, P)"#;
    let prepared = prepare_request(json!({"source":source,"target":"post","inspect":true}));
    assert_eq!(
        prepared["terms"],
        json!([["prior", "theta"], ["likelihood", "obs"]])
    );
    let query = prepared["source"].as_str().unwrap();
    assert!(
        query.contains("MvNormal") && !query.contains("term2"),
        "{query}"
    );
}
