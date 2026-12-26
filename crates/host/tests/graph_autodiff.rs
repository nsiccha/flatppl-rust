use flatppl_host::{Context, DerivativeMode, EmitOptions, Target};

#[test]
fn expression_derivatives_compile_through_the_host_query_abi() {
    for source in [
        "x=elementof(reals)\nu=x*x\ny=u*x\ninputs=x\noutputs=gradient(y,x,u)\n",
        "x=elementof(reals)\ny=x*x\ninputs=x\noutputs=untangent(jvp(y,tangent((x=2.0)),x))\n",
        "mu=elementof(reals)\ny~Normal(mu,2.0)\ninputs=mu\noutputs=gradient(y,mu)\n",
        "mu=elementof(reals)\ny~iid(Normal(mu,2.0),3)\ninputs=mu\noutputs=gradient(sum(y),mu)\n",
    ] {
        let query = Context::default().parse(source, None, None).unwrap();
        for target in [Target::Cpu, Target::Gpu] {
            let export = query
                .compile(&EmitOptions {
                    target,
                    ..EmitOptions::default()
                })
                .unwrap_or_else(|error| panic!("{source}: {error}"));
            let inputs = serde_json::to_value(&export.inputs).unwrap();
            assert_eq!(inputs.as_array().unwrap().len(), 1, "{inputs}");
            assert!(!export.stablehlo.contains("rng_bit_generator"));
        }
    }
}

#[test]
fn callable_derivatives_use_independent_formals_before_application() {
    for (source, expected) in [
        (
            "f(a,b)=gradient(a*b,a).a\noutputs=f(3.0,3.0)\n",
            "outputs=3.0\n",
        ),
        (
            "f(a,b)=gradient(a*b,a).a\ng(t)=f(t,t)\noutputs=g(3.0)\n",
            "outputs=3.0\n",
        ),
        (
            "f(v)=gradient(sum(v.*v),v).v\nu=f([2.0,3.0])\nv=f([1.0,4.0,5.0])\noutputs=land(land(iszero(u[1]-4.0),iszero(u[2]-6.0)),land(land(iszero(v[1]-2.0),iszero(v[2]-8.0)),iszero(v[3]-10.0)))\n",
            "outputs=true\n",
        ),
        (
            "a=elementof(reals)\nb=a*a\nf=functionof(gradient(a*b,a).a,a,b)\noutputs=f(3.0,3.0)\n",
            "outputs=3.0\n",
        ),
        (
            "a=elementof(reals)\nb=elementof(reals)\nK=kernelof(draw(Normal(gradient(a*b,a).a,1.0)),a,b)\noutputs=rand(K(3.0,3.0),rnginit(17))\n",
            "outputs=rand(Normal(3.0,1.0),rnginit(17))\n",
        ),
    ] {
        let compile = |source| {
            Context::default()
                .parse(source, None, None)
                .unwrap()
                .compile(&EmitOptions {
                    restrict_enzyme_compatible: false,
                    ..EmitOptions::default()
                })
                .unwrap_or_else(|error| panic!("{source}: {error}"))
                .stablehlo
        };
        let actual = compile(source);
        if expected == "outputs=true\n" {
            assert!(
                actual.contains("stablehlo.constant dense<true>"),
                "{actual}"
            );
            assert_eq!(actual.matches("stablehlo.constant").count(), 1, "{actual}");
        } else {
            assert_eq!(actual, compile(expected), "{source}");
        }
    }
}

#[test]
fn source_gradient_keeps_query_inputs_and_appends_derivatives_in_request_order() {
    let source = "x=elementof(cartpow(reals,2))\ns=elementof(posreals)\ng=[1,2,1,2]\ninputs=(x,s)\noutputs=logdensityof(Normal.(x[g],s),[0.4,1.0,1.3,2.0])";
    let query = Context::default().parse(source, None, None).unwrap();
    for target in [Target::Cpu, Target::Gpu] {
        let options = EmitOptions {
            target,
            ..Default::default()
        };
        let value = query.compile_source(&options, None, true, &[]).unwrap();
        let grad = query
            .compile_source(
                &options,
                None,
                true,
                &[(DerivativeMode::Gradient, vec!["s".into(), "x".into()])],
            )
            .unwrap();
        assert_eq!(
            grad.preparation.unwrap().stablehlo,
            value.preparation.unwrap().stablehlo
        );
        assert!(grad.multiple_outputs);
        assert_eq!(grad.inputs.len(), 2);
        let output = serde_json::to_value(&grad.output).unwrap();
        assert_eq!(output["items"][1]["shape"], serde_json::json!([]));
        assert_eq!(output["items"][2]["shape"], serde_json::json!([2]));
    }
}

#[test]
fn derivative_counts_fixed_pairs_but_keeps_live_selectors() {
    let source = format!(
        "p=elementof(cartpow(stdsimplex(3),2))\nrows={:?}\ny={:?}\ninputs=p\noutputs=logdensityof(Categorical.(p[rows]),y)",
        [1; 64], [2; 64]
    );
    let emit = |s: &str| {
        let q = Context::default().parse(s, None, None).unwrap();
        q.compile_source(
            &EmitOptions::default(),
            None,
            true,
            &[(DerivativeMode::Gradient, vec!["p".into()])],
        )
        .unwrap()
        .stablehlo
    };
    let written = emit(&source);
    assert!(!written.contains("tensor<64x3xf"));
    // Both selectors and observations use packed storage after load_data.
    let path = std::env::temp_dir().join(format!("flatppl-pairs-{}.json", std::process::id()));
    std::fs::write(
        &path,
        format!(r#"{{"rows":{:?},"y":{:?}}}"#, [1; 64], [2; 64]),
    )
    .unwrap();
    let loaded = emit(&format!(
        "p=elementof(cartpow(stdsimplex(3),2))\n\
         data=load_data({path:?},cartprod(rows=cartpow(integers,64),y=cartpow(integers,64)))\n\
         inputs=p\noutputs=logdensityof(Categorical.(p[data.rows]),data.y)"
    ));
    std::fs::remove_file(path).unwrap();
    assert!(!loaded.contains("tensor<64x3xf"), "{loaded}");
    for input in ["rows", "y"] {
        assert!(
            emit(&source.replace("inputs=p", &format!("inputs=(p,{input})")))
                .contains("tensor<64xi")
        );
    }
}

#[test]
fn reverse_scan_shares_the_recurrence_and_keeps_only_live_history() {
    for target in [Target::Cpu, Target::Gpu] {
        let emit = |source: &str, inputs: &[&str]| {
            let inputs = inputs.iter().map(|name| name.to_string()).collect();
            Context::default()
                .parse(source, None, None)
                .unwrap()
                .compile_source(
                    &EmitOptions {
                        target,
                        ..Default::default()
                    },
                    None,
                    true,
                    &[(DerivativeMode::Gradient, inputs)],
                )
                .unwrap()
                .stablehlo
        };
        let affine = emit(
            "q=elementof(reals)\na=elementof(reals)\nx=elementof(cartpow(reals,128))\nf(s,t,p)=p*s+t\ninputs=(q,a,x)\noutputs=sum(scan(f,q,x,a))",
            &["q", "a", "x"],
        );
        // The GPU can lower the affine scan as a parallel prefix.
        assert!(affine.matches("stablehlo.while").count() <= 2);
        let gathered = emit(
            "x=elementof(cartpow(reals,128))\nf(s,i,p)=0.9*s+p[i]\ny=scan(f,0.0,indicesof(zeros(128)),x)\ninputs=x\noutputs=sum(y)",
            &["x"],
        );
        assert!(!gathered.contains("tensor<128x128xf"));
    }
}
