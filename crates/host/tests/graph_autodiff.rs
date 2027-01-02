use flatppl_host::{BatchSpec, Context, DerivativeMode, Dtype, EmitOptions, Target};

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
fn bernoulli_logit_derivatives_share_one_sigmoid_for_both_outcomes() {
    let score = "x = elementof(reals)\ny = elementof(integers)\ninputs = (x, y)\n\
                 s = logdensityof(Bernoulli(invlogit(x)), y)\n";
    for expr in ["gradient(s, x).x", "jvp(s, tangent((x = 1.0)), x)"] {
        let query = Context::default()
            .parse(&format!("{score}outputs = {expr}\n"), None, None)
            .unwrap();
        let ir = query.compile(&EmitOptions::default()).unwrap().stablehlo;
        assert_eq!(ir.matches("stablehlo.logistic").count(), 1, "{ir}");
    }
}

#[test]
fn joint_bernoulli_score_reuses_its_exponential() {
    let score = "x = elementof(cartpow(reals, 4))\ninputs = x\ny = [1, 0, 0, 1]\n";
    for (x, y, target, dtype) in [
        ("x", "y", Target::Cpu, Dtype::F64),
        ("x", "y", Target::Gpu, Dtype::F64),
        (
            "array(x,[2,2],[1,2])",
            "array(y,[2,2],[1,2])",
            Target::Cpu,
            Dtype::F32,
        ),
    ] {
        let source = format!("{score}outputs = logdensityof(Bernoulli.(invlogit.({x})), {y})");
        let query = Context::default().parse(&source, None, None).unwrap();
        let opts = EmitOptions {
            dtype,
            target,
            ..Default::default()
        };
        let ir = query
            .compile_source(
                &opts,
                None,
                true,
                &[(DerivativeMode::Gradient, vec!["x".into()])],
            )
            .unwrap()
            .stablehlo;
        let exp = ir.matches("stablehlo.exponential").count();
        let sigmoid = ir.matches("stablehlo.logistic").count();
        assert_eq!(exp + sigmoid, 1, "{ir}");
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
fn small_gpu_normal_gradients_use_forward_and_backward_substitution() {
    let query = Context::default()
        .parse(
            "c = elementof(cartpow(reals, [3,3]))\ninputs = c\n\
         outputs = logdensityof(MvNormal([0.0,0.0,0.0], c), [1.0,2.0,3.0])",
            None,
            None,
        )
        .unwrap();
    let opts = EmitOptions {
        target: Target::Gpu,
        restrict_enzyme_compatible: false,
        ..Default::default()
    };
    let grad = query
        .compile_source(
            &opts,
            None,
            true,
            &[(DerivativeMode::Gradient, vec!["c".into()])],
        )
        .unwrap();
    for op in [
        "stablehlo.cholesky",
        "stablehlo.triangular_solve",
        "stablehlo.while",
    ] {
        assert!(!grad.stablehlo.contains(op), "{op}");
    }
}

#[test]
fn gpu_product_gradients_keep_the_retained_axes_parallel() {
    let query = Context::default()
        .parse(
            "x = elementof(cartpow(reals, [5, 48]))\n\
             p = aggregate(prod, [.i], x[.i, .j])\n\
             inputs = x\noutputs = sum(p)",
            None,
            None,
        )
        .unwrap();
    let opts = EmitOptions {
        target: Target::Gpu,
        restrict_enzyme_compatible: false,
        ..Default::default()
    };
    let batch = BatchSpec {
        shape: vec![2, 4],
        input_axes: vec![vec![Some(0), Some(1)]],
    };
    for spec in [None, Some(&batch)] {
        let grad = query
            .compile_source(
                &opts,
                spec,
                true,
                &[(DerivativeMode::Gradient, vec!["x".into()])],
            )
            .unwrap();
        assert!(!grad.stablehlo.contains("stablehlo.while"));
        assert!(!grad.stablehlo.contains("stablehlo.divide"));
    }
}

#[test]
fn normal_score_and_gradient_share_one_covariance_factor() {
    let query = Context::default()
        .parse(
            "mu = elementof(cartpow(reals, 16))\n\
         cov = elementof(cartpow(reals, [16,16]))\n\
         x = elementof(cartpow(reals, 16))\n\
         inputs = (mu, cov, x)\n\
         outputs = logdensityof(MvNormal(mu, cov), x)",
            None,
            None,
        )
        .unwrap();
    for target in [Target::Cpu, Target::Gpu] {
        let opts = EmitOptions {
            target,
            restrict_enzyme_compatible: false,
            ..Default::default()
        };
        for (input, solves) in [("mu", 2), ("cov", 3)] {
            let grad = query
                .compile_source(
                    &opts,
                    None,
                    true,
                    &[(DerivativeMode::Gradient, vec![input.into()])],
                )
                .unwrap();
            let ir = grad.stablehlo;
            assert_eq!(ir.matches("stablehlo.cholesky").count(), 1, "{ir}");
            assert_eq!(
                ir.matches("stablehlo.triangular_solve").count(),
                solves,
                "{ir}"
            );
            assert!(!ir.contains("stablehlo.while"), "{ir}");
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
fn source_shape_gradients_avoid_row_digammas_only_for_compact_cpu_counts() {
    for law in ["NegativeBinomial2.(x,r)", "NegativeBinomial.(r,x)"] {
        let source = format!(
            "x=elementof(cartpow(posreals,8))\nr=elementof(posreals)\ninputs=(x,r)\n\
             outputs=logdensityof({law},[0,2,1,3,2,0,1,2]) + logdensityof(Exponential(0.5),r)"
        );
        let query = Context::default().parse(&source, None, None).unwrap();
        for (target, sufficient_statistics) in [
            (Target::Cpu, true),
            (Target::Cpu, false),
            (Target::Gpu, true),
        ] {
            let options = EmitOptions {
                target,
                sufficient_statistics,
                ..Default::default()
            };
            let grad = query
                .compile_source(
                    &options,
                    None,
                    true,
                    &[(DerivativeMode::Gradient, vec!["x".into(), "r".into()])],
                )
                .unwrap();
            let row_digamma = grad
                .stablehlo
                .lines()
                .any(|line| line.contains("chlo.digamma") && line.contains("tensor<8xf32>"));
            assert_eq!(row_digamma, target == Target::Gpu || !sufficient_statistics);
        }
    }
}

#[test]
fn singleton_density_gradients_keep_the_parameter_shape() {
    for (domain, score, shape) in [
        (
            "cartpow(stdsimplex(3),1)",
            "logdensityof(Categorical.(p),[2])",
            &[1, 3][..],
        ),
        (
            "stdsimplex(3)",
            "logdensityof(iid(Categorical(p),1),[2])",
            &[3],
        ),
        (
            "cartpow(cartpow(reals,3),1)",
            "logdensityof(MvNormal.(p,[eye(3)]),[[0.0,1.0,2.0]])",
            &[1, 3],
        ),
    ] {
        let source = format!("p=elementof({domain})\ninputs=p\noutputs={score}");
        let grad = Context::default()
            .parse(&source, None, None)
            .unwrap()
            .compile_source(
                &EmitOptions::default(),
                None,
                true,
                &[(DerivativeMode::Gradient, vec!["p".into()])],
            )
            .unwrap_or_else(|error| panic!("{source}: {error}"));
        let output = serde_json::to_value(&grad.output).unwrap();
        assert_eq!(
            output["items"][1]["shape"],
            serde_json::json!(shape),
            "{source}"
        );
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

#[test]
fn binomial_score_difference_keeps_parameter_checks_with_its_gradient() {
    let source = "n=elementof(cartpow(posintegers,16))\nk=elementof(cartpow(integers,16))\n\
        p=elementof(unitinterval)\nq=elementof(unitinterval)\ninputs=(n,k,p,q)\n\
        outputs=logdensityof(Binomial.(n,p),k) - logdensityof(Binomial.(n,q),k)";
    let query = Context::default().parse(source, None, None).unwrap();
    let steps = [(DerivativeMode::Gradient, vec!["p".into(), "q".into()])];
    for sufficient_statistics in [true, false] {
        let options = EmitOptions {
            sufficient_statistics,
            ..Default::default()
        };
        let grad = query.compile_source(&options, None, true, &steps).unwrap();
        assert_eq!(grad.runtime_status.unwrap().codes, [9]);
        assert_eq!(
            grad.stablehlo.contains("chlo.lgamma"),
            !sufficient_statistics
        );
    }
}

#[test]
fn poisson_score_difference_omits_only_the_relative_log_factorial() {
    let source = "k=elementof(cartpow(integers,16))\na=elementof(posreals)\n\
        b=elementof(posreals)\ninputs=(k,a,b)\n\
        lhs=logdensityof(iid(Poisson(a),16),k)\nrhs=logdensityof(iid(Poisson(b),16),k)\n\
        outputs=lhs-rhs";
    let query = Context::default().parse(source, None, None).unwrap();
    let steps = [(DerivativeMode::Gradient, vec!["a".into(), "b".into()])];
    let grad = query
        .compile_source(&EmitOptions::default(), None, true, &steps)
        .unwrap();
    assert_eq!(grad.runtime_status.unwrap().codes, [9]);
    assert!(!grad.stablehlo.contains("chlo.lgamma"));
    let absolute = Context::default()
        .parse(
            &source.replace("outputs=lhs-rhs", "outputs=(lhs-rhs,lhs)"),
            None,
            None,
        )
        .unwrap();
    let both = absolute.compile(&EmitOptions::default()).unwrap();
    assert!(both.stablehlo.contains("chlo.lgamma"));
}

#[test]
fn poisson_log_link_shares_the_masked_rate_only_with_a_live_score() {
    let source = "x=elementof(cartpow(reals,17))\ny=external(cartpow(integers,17))\n\
                  inputs=(x,y)\ns=logdensityof(Poisson.(exp.(x)),y)\n";
    let query = Context::default()
        .parse(&format!("{source}outputs=s"), None, None)
        .unwrap();
    for (target, mode) in [
        (Target::Cpu, DerivativeMode::Gradient),
        (Target::Gpu, DerivativeMode::Jvp),
    ] {
        let options = EmitOptions {
            target,
            ..Default::default()
        };
        let value = query.compile(&options).unwrap().stablehlo;
        let joint = query
            .compile_source(&options, None, true, &[(mode, vec!["x".into()])])
            .unwrap()
            .stablehlo;
        let exponentials = |ir: &str| ir.matches("stablehlo.exponential ").count();
        assert_eq!(exponentials(&joint), exponentials(&value), "{joint}");
    }
    let slope = Context::default()
        .parse(&format!("{source}outputs=gradient(s,x).x"), None, None)
        .unwrap();
    let ir = slope.compile(&EmitOptions::default()).unwrap().stablehlo;
    assert!(ir.contains("stablehlo.exponential %arg0 "), "{ir}");
}

#[test]
fn log_softmax_products_reuse_normalized_weights() {
    let source = "x=elementof(cartpow(reals,17))\ninputs=x\noutputs=sum(logsoftmax(x))\n";
    let query = Context::default().parse(source, None, None).unwrap();
    for mode in [DerivativeMode::Vjp, DerivativeMode::Jvp] {
        let ir = query
            .compile_source(
                &EmitOptions::default(),
                None,
                true,
                &[(mode, vec!["x".into()])],
            )
            .unwrap()
            .stablehlo;
        assert_eq!(ir.matches("stablehlo.exponential ").count(), 1, "{ir}");
        assert_eq!(ir.matches("applies stablehlo.maximum").count(), 1, "{ir}");
    }
}

#[test]
fn poisson_glm_masks_unsupported_response_rows() {
    for set in ["integers", "reals"] {
        let src = format!(
            "reg=standard_module(\"regression\",\"0.1\")
X=external(cartpow(reals,[4,1]))
a=elementof(reals)
y=external(cartpow({set},4))
s=logdensityof(reg.PoissonLogGLM(X,a,[1.0]),y)
inputs=(X,a,y)
outputs=gradient(s,a).a"
        );
        let m = Context::default().parse(&src, None, None).unwrap();
        let ir = m.compile(&EmitOptions::default()).unwrap().stablehlo;
        assert!(ir.contains("stablehlo.select"), "{ir}");
        if set == "reals" {
            assert!(ir.contains("stablehlo.floor"), "{ir}")
        }
    }
}
