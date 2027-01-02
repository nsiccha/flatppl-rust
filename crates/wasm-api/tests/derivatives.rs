use flatppl_core::{BuiltinId, Idx, Module, Node, NodeId};
use flatppl_wasm_api::expand_derivatives_str;
use serde_json::{Value, json};

fn expand(request: Value) -> Value {
    let response: Value =
        serde_json::from_str(&expand_derivatives_str(&request.to_string()).unwrap()).unwrap();
    assert!(response.get("error").is_none(), "{response}");
    response
}

fn rhs(module: &Module, name: &str) -> NodeId {
    module
        .binding(
            module
                .binding_by_name(module.symbol(name).unwrap())
                .unwrap(),
        )
        .rhs
}

#[test]
fn expansion_preserves_public_measures_and_original_draws() {
    let source = "mu=elementof(reals)\nsigma=elementof(posreals)\ny~Normal(mu,sigma)\nz~Normal(mu,sigma)\nK=kernelof(y,mu)\nL=likelihoodof(K,1.0)\nprior=Normal(0.0,5.0)\nposterior=bayesupdate(L,prior)\nunrelated=Gamma(2.0,3.0)\ng=gradient(y,mu,sigma)\nh=gradient(z,sigma)\n";
    let response = expand(json!({"source":source}));
    let text = response["source"].as_str().unwrap();
    let original = flatppl_syntax::parse(source).unwrap();
    let module = flatppl_syntax::parse(text).unwrap();
    let names = |m: &Module| {
        m.public_bindings()
            .map(|(_, b)| m.resolve(b.name).to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(names(&original), names(&module));
    let expected = format!(
        "{text}\n_expected_y=draw(Normal(mu,sigma))\n_expected_z=draw(Normal(mu,sigma))\n_expected_p=bayesupdate(L,prior)\n_expected_u=Gamma(2.0,3.0)\n"
    );
    let checked = flatppl_syntax::parse(&expected).unwrap();
    for (name, want) in [
        ("y", "_expected_y"),
        ("z", "_expected_z"),
        ("posterior", "_expected_p"),
        ("unrelated", "_expected_u"),
    ] {
        assert!(
            checked.structural_eq(rhs(&checked, name), rhs(&checked, want)),
            "{text}"
        );
    }
    let draws = (0..module.node_count()).filter(|&i|matches!(module.node(NodeId::from_usize(i)),Node::Call(call) if call.head.builtin()==Some(BuiltinId::Draw))).count();
    assert_eq!(draws, 2, "{text}");
    assert!(text.contains("y - mu") && text.contains("z - mu"), "{text}");
}

#[test]
fn imported_functions_keep_separate_substitutions() {
    let response = expand(json!({
        "source":"a=load_module(\"functions\",offset=2.0)\nb=load_module(\"functions\",offset=5.0)\nx=elementof(reals)\ny=a.f(x)+b.f(x)\ng=gradient(y,x)\noutputs=iszero(g.x-7.0)\n",
        "path":"/models/main.flatppl",
        "sources":{"opaque:library":"offset=elementof(reals)\nf(t)=offset*t\n"},
        "resolutions":{"/models/main.flatppl":{"modules":{"functions":"opaque:library"}}}
    }));
    assert_eq!(response["sources"], json!({}));
    assert_true(
        &response,
        "/models/main.flatppl",
        json!({"opaque:library":"offset=elementof(reals)\nf(t)=offset*t\n"}),
        json!({"/models/main.flatppl":{"functions":"opaque:library"}}),
    );
}

#[test]
fn generic_imports_expand_only_at_concrete_calls() {
    let library = "f(v)=gradient(sum(v.*v),v).v\n";
    let sources = json!({"/models/library.flatppl":library});
    let response = expand(json!({
        "source":"m=load_module(\"library.flatppl\")\na=m.f([2.0,3.0])\nb=m.f([1.0,4.0,5.0])\noutputs=land(iszero(a[2]-6.0),iszero(b[3]-10.0))\n",
        "path":"/models/main.flatppl","sources":sources,
    }));
    assert_eq!(response["sources"], json!({}));
    assert_true(&response, "/models/main.flatppl", sources, json!({}));
    let unused = expand(json!({"source":"f(v)=gradient(sum(v.*v),v).v\nprior=Normal(0.0,1.0)\n"}));
    assert_eq!(
        unused["source"],
        "f(v)=gradient(sum(v.*v),v).v\nprior=Normal(0.0,1.0)\n"
    );
}

#[test]
fn imported_data_uses_the_host_identity_without_transferring_values() {
    let response = expand(json!({
        "source":"m=load_module(\"lib\")\nx=elementof(reals)\ng=gradient(m.f(x),x)\nobservation=external(reals)\n",
        "path":"/main.flatppl",
        "sources":{"archive:module":"p=\"weights.csv\"\nscale=load_data(source=p,valueset=cartpow(reals,1))\nf(x)=logdensityof(Normal(x,1.0),scale[1])\n"},
        "resolutions":{
            "/main.flatppl":{"modules":{"lib":"archive:module"}},
            "archive:module":{"data":{"weights.csv":"archive:weights"}}
        }
    }));
    let edges = response["resolutions"]["/main.flatppl"]["data"]
        .as_object()
        .unwrap();
    let key = edges
        .iter()
        .find(|(_, identity)| *identity == "archive:weights")
        .unwrap()
        .0;
    assert!(
        response["source"].as_str().unwrap().contains(key),
        "{response}"
    );
    assert_eq!(
        response["resolutions"]["/main.flatppl"]["modules"]["lib"],
        "archive:module"
    );
}

#[test]
fn diagnostics_point_to_the_responsible_original_call() {
    let source = "# 😀\nx=elementof(reals)\ngood=gradient(x*x,x)\nbad=gradient(mod(x,2.0),x)\n";
    let response: Value = serde_json::from_str(
        &expand_derivatives_str(&json!({"source":source,"path":"main.flatppl"}).to_string())
            .unwrap(),
    )
    .unwrap();
    assert_eq!(response["error"]["path"], "main.flatppl", "{response}");
    let start = response["error"]["loc"]["start"].as_u64().unwrap() as usize;
    assert!(
        start
            >= source[..source.find("bad=").unwrap()]
                .encode_utf16()
                .count(),
        "{response}"
    );
}

#[test]
fn specialized_import_errors_retain_the_original_call_location() {
    for padding in [
        "",
        "a=1.5\na0=2.0\na1=2.0\na2=2.0\nfine=gradient(a*a,a).a\n",
    ] {
        let source =
            format!("m=load_module(\"library\")\n{padding}good=m.good(3.0)\nbad=m.bad(3.0)\n");
        let request = json!({
            "source":source,"path":"main.flatppl",
            "sources":{"library":"good(x)=gradient(x*x,x).x\nbad(x)=gradient(mod(x,2.0),x).x\n"}
        });
        let response: Value =
            serde_json::from_str(&expand_derivatives_str(&request.to_string()).unwrap()).unwrap();
        assert_eq!(response["error"]["path"], "main.flatppl", "{response}");
        let start = response["error"]["loc"]["start"].as_u64().unwrap() as usize;
        assert!(start >= source.find("bad=").unwrap(), "{response}");
    }
}

fn assert_true(response: &Value, path: &str, sources: Value, edges: Value) {
    let source = response["source"].as_str().unwrap();
    let sources = serde_json::from_value(sources).unwrap();
    let edges = serde_json::from_value(edges).unwrap();
    let mut module = flatppl_syntax::parse(source).unwrap();
    let bundle = flatppl_mathdoc::render::resolve_bundle(&module, path, &sources, &edges).unwrap();
    let _ = flatppl_infer::infer_module(&mut module, &bundle, flatppl_infer::Level::Shape);
    let output = module.symbol("outputs").unwrap();
    let lowered = flatppl_determinizer::determinize_with_options(
        &module,
        &bundle,
        Some(&[output]),
        &Default::default(),
    )
    .unwrap();
    let output = flatppl_stablehlo::emit(
        &lowered,
        flatppl_stablehlo::Mode::LogDensity,
        &flatppl_stablehlo::EmitOptions {
            dtype: flatppl_stablehlo::Dtype::F64,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        output.contains("stablehlo.constant dense<true>"),
        "{output}"
    );
    assert!(!output.contains("stablehlo.compare"), "{output}");
}

#[test]
fn weighted_scores_keep_the_selected_probability() {
    let response = expand(json!({"source": concat!(
        "x = elementof(reals)\ninputs = x\np = invlogit(x)\n",
        "y = logdensityof(weighted(p, Poisson(0.8)), 1)\n",
        "outputs = gradient(y, p).p\n",
    )}));
    let source = response["source"].as_str().unwrap();
    assert!(source.contains("outputs = 1.0 / p"), "{source}");
}

#[test]
fn inline_product_projection_avoids_a_record_materialization() {
    let response = expand(
        json!({"source":"x=elementof(reals)\ny=x*x\noutputs=gradient(y,x).x\ng=gradient(y,x)\nfield=g.x\n"}),
    );
    let module = flatppl_syntax::parse(response["source"].as_str().unwrap()).unwrap();
    assert!(
        !matches!(module.node(rhs(&module,"outputs")),Node::Call(call) if call.head.builtin()==Some(BuiltinId::Get))
    );
    assert!(
        matches!(module.node(rhs(&module,"field")),Node::Call(call) if call.head.builtin()==Some(BuiltinId::Get))
    );
}

#[test]
fn a_density_product_does_not_condition_another_draw_product() {
    let response = expand(
        json!({"source":"mu=3.0\nsigma=2.0\ny~Normal(mu,sigma)\na=gradient(y,mu)\nb=gradient(logdensityof(lawof(y),5.0),mu)\noutputs=land(iszero(a.mu-1.0),iszero(b.mu-0.5))\n"}),
    );
    assert_true(&response, "model.flatppl", json!({}), json!({}));
}

#[test]
fn a_hierarchical_posterior_uses_ordinary_density_lowering() {
    let response = expand(json!({"source":concat!(
        "sigma_sq~InverseGamma(5,5)\nsigma=sqrt(sigma_sq)\n",
        "alpha~Normal(0,sigma*3)\nbeta~Normal(0,sigma*3)\n",
        "prior=lawof((alpha=alpha,beta=beta,sigma=sigma))\n",
        "x=[1.1,1.5,1.3,1.4]\ndata=[3.2,4.1,3.4,3.9]\n",
        "y~Normal.(alpha .+ beta .* x,sigma)\n",
        "K=kernelof((y=y),alpha,beta,sigma)\n",
        "posterior=bayesupdate(likelihoodof(K,(y=data)),prior)\n",
        "q=[0.55,2.34,0.0]\npoint=(alpha=q[1],beta=q[2],sigma=exp(q[3]))\n",
        "lp=logdensityof(posterior,point)+q[3]\ng=gradient(lp,q).q\n",
        "residual=data .- 0.55 .- 2.34 .* x\n",
        "outputs=land(abs(g[1]-(sum(residual)-0.55/9))<1e-10,",
        "land(abs(g[2]-(sum(residual.*x)-2.34/9))<1e-10,",
        "abs(g[3]-(-6+sum(residual.*residual)+(0.55^2+2.34^2)/9))<1e-10))\n"
    )}));
    assert_true(&response, "model.flatppl", json!({}), json!({}));
}
