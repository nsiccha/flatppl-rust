use flatppl_host::{Context, EmitOptions, Export, Schema};

#[test]
fn weighted_scalar_constructor_broadcasts_compile_before_and_after_preparation()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query = context.parse(
        "a=elementof(interval(0.1,4.0))\nt=elementof(interval(-2.0,2.0))\n\
         y=external(cartpow(interval(0.01,0.99),128))\nw=external(cartpow(interval(0.0,4.0),128))\n\
         inputs=(y,w,a,t)\noutputs=sum(logdensityof.(Beta.(a,exp(t)),y) .* w)",
        None,
        None,
    )?;
    let plan = context.prepare_likelihood(&query, &["y".into(), "w".into()])?;
    let deriv = [(
        flatppl_host::DerivativeMode::Gradient,
        vec!["a".into(), "t".into()],
    )];
    for score in [&query, &plan.score] {
        score.compile_source(&EmitOptions::default(), None, true, &deriv)?;
    }
    Ok(())
}

#[test]
fn iid_poisson_observations_keep_the_shared_log_rate() -> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "t=elementof(reals)\ny=external(cartpow(integers,4))\ninputs=(y,t)\n\
         outputs=logdensityof(iid(Poisson(exp(t)),4),y)",
        None,
        None,
    )?;
    let ir = query.compile(&EmitOptions::default())?.stablehlo;
    // Computing log([exp(t)]) loses t when exp underflows.
    assert!(
        !ir.lines()
            .any(|s| s.contains("stablehlo.log ") && s.contains("tensor<1xf32>"))
    );
    Ok(())
}

#[test]
fn broadcast_scores_with_a_fixed_parameter_prepare_like_iid()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    for law in [
        "Normal(a,1.0)",
        "Normal.(a,1.0)",
        "Gamma(2.0,a)",
        "Gamma.(2.0,a)",
        "Beta(a,1.0)",
        "Beta.(a,1.0)",
        "LogNormal(a,1.0)",
        "LogNormal.(a,1.0)",
    ] {
        let query = context.parse(&format!(
            "a=elementof(posreals)\ny=external(cartpow(interval(0.01,0.99),16))\ninputs=(a,y)\noutputs=sum(logdensityof.({law},y))"
        ), None, None)?;
        let prepared = context.prepare_likelihood(&query, &["y".into()])?;
        let options = EmitOptions::default();
        let prep = prepared.preparation.compile(&options)?;
        let score = prepared.score.compile(&options)?;
        check_summary_schemas(&prep, &score, &prepared.summaries)?;
        assert_eq!(prep.inputs.len(), 1);
        assert_eq!(prep.inputs[0].name, "y");
        assert_eq!(score.inputs[0].name, "a");
        assert!(!score.inputs.iter().any(|field| field.name == "y"));
    }
    Ok(())
}

#[test]
fn sum_of_products_factors_only_the_declared_positive_columns()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let source = "a=elementof(unitinterval)\nb=elementof(unitinterval)\n\
                  x=external(cartpow(interval(1,4),128))\ny=external(cartpow(interval(1,4),128))\n\
                  inputs=(x,y,a,b)\noutputs=sum((x .* a .+ y .* b) .* (x .* b .+ y .* a))";
    let query = context.parse(source, None, None)?;
    let data = ["x".into(), "y".into()];
    assert!(context.prepare_likelihood(&query, &data[..1]).is_err());
    let parts = context.prepare_likelihood(&query, &data)?;
    let options = EmitOptions::default();
    let prep = parts.preparation.compile(&options)?;
    let score = parts.score.compile(&options)?;
    check_summary_schemas(&prep, &score, &parts.summaries)?;
    assert_eq!(prep.inputs.len(), 2);
    // Both cross terms use the same sum of x .* y.
    assert!(matches!(&prep.output, Schema::Tensor { shape, .. } if shape == &[3]));
    assert!(!score.stablehlo.contains("tensor<128x"));
    for domain in ["interval(-4,4)", "interval(1e-25,1e-23)"] {
        let unsafe_product = context.parse(&source.replace("interval(1,4)", domain), None, None)?;
        assert!(context.prepare_likelihood(&unsafe_product, &data).is_err());
    }
    let unbounded = context.parse(
        &source.replace("unitinterval", "reals").replace(
            "sum((x .* a .+ y .* b) .* (x .* b .+ y .* a))",
            "sum((x .* a) .* y)",
        ),
        None,
        None,
    )?;
    assert!(context.prepare_likelihood(&unbounded, &data).is_err());
    Ok(())
}

#[test]
fn sum_of_products_does_not_infer_bounds_from_a_promoted_default() {
    let mut context = Context::default();
    let query = context
        .parse(
            "x=[1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0]\na=elementof(reals)\n\
         inputs=(x,a)\noutputs=sum(x .* a)",
            None,
            None,
        )
        .unwrap();
    assert!(context.prepare_likelihood(&query, &["x".into()]).is_err());
}

#[test]
fn weighted_residuals_compile_without_live_rows() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query = context.parse(
        "X=external(cartpow(interval(-1,1),[64,2]))\ny=external(cartpow(interval(-1,1),64))\n\
         w=external(cartpow(interval(0.1,10),64))\nb=elementof(cartpow(reals,2))\n\
         inputs=(X,y,w,b)\noutputs=sum(w .* ((y-X*b) .^ 2))",
        None,
        None,
    )?;
    let data = ["X".into(), "y".into(), "w".into()];
    let parts = context.prepare_likelihood(&query, &data)?;
    let options = EmitOptions::default();
    let prep = parts.preparation.compile(&options)?;
    let score = parts.score.compile(&options)?;
    check_summary_schemas(&prep, &score, &parts.summaries)?;
    assert_eq!(score.inputs[0].name, "b");
    assert!(!score.stablehlo.contains("tensor<64x"));
    Ok(())
}

#[test]
fn fixed_reductions_and_support_share_the_declared_data_boundary()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let options = EmitOptions::default();
    let query = context.parse(
        "x=external(cartpow(reals,128))\nj=external(cartpow(integers,64))\n\
         a=elementof(reals)\nz=logsumexp(x[j])\n\
         inputs=(x,j,a)\noutputs=(a+z,a*z,ifelse(lall(x .> 0.0),a,-inf))",
        None,
        None,
    )?;
    let parts = context.prepare_likelihood(&query, &["x".into(), "j".into()])?;
    let setup = parts.preparation.compile(&options)?;
    let score = parts.score.compile(&options)?;
    check_summary_schemas(&setup, &score, &parts.summaries)?;
    assert_eq!(parts.summaries.len(), 2);
    assert_eq!(setup.inputs.len(), 2);
    assert_eq!(setup.runtime_status.unwrap().codes, [1]);
    assert!(score.runtime_status.is_none());
    assert_eq!(score.inputs.len(), 3);
    assert_eq!(score.inputs[0].name, "a");
    assert!(!score.stablehlo.contains("tensor<128x"));
    Ok(())
}

#[test]
fn prepared_data_aliases_share_summaries_and_keep_requested_raw_values() {
    for output in ["lp", "(lp,y)"] {
        let mut context = Context::default();
        let source = format!(
            "mu=elementof(reals)\ny=external(cartpow(reals,3))\nalias=y\ninputs=(mu,alias)\nlp=logdensityof(iid(Normal(mu,1.0),3),y)+logdensityof(iid(Normal(mu,1.0),3),alias)\noutputs={output}"
        );
        let module = context.parse(&source, None, None).unwrap();
        let prepared = context
            .prepare_likelihood(&module, &["alias".into()])
            .unwrap();
        let prep = prepared
            .preparation
            .compile(&EmitOptions::default())
            .unwrap();
        let single = context
            .parse(
                &source.replace("+logdensityof(iid(Normal(mu,1.0),3),alias)", ""),
                None,
                None,
            )
            .unwrap();
        let single = context
            .prepare_likelihood(&single, &["alias".into()])
            .unwrap();
        assert_eq!(
            prep.stablehlo,
            single
                .preparation
                .compile(&EmitOptions::default())
                .unwrap()
                .stablehlo
        );
        assert_eq!(
            prep.inputs
                .iter()
                .map(|field| field.name.as_str())
                .collect::<Vec<_>>(),
            ["alias"]
        );
        let score = prepared.score.compile(&EmitOptions::default()).unwrap();
        assert_eq!(
            score.inputs.iter().any(|field| field.name == "alias"),
            output != "lp"
        );
    }
}

#[test]
fn runtime_gaussian_groups_remove_data_and_compile_the_summary_boundary()
-> Result<(), Box<dyn std::error::Error>> {
    for (family, support) in [
        ("Normal", "interval(-20,20)"),
        ("LogNormal", "interval(0.01,100)"),
    ] {
        let mut context = Context::default();
        let query = context.parse(&format!(
            "mu=elementof(cartpow(interval(-10,10),3))\nsigma=elementof(cartpow(interval(0.5,4),3))\ng=external(cartpow(integers,8))\ny=external(cartpow({support},8))\ninputs=(mu,sigma,g,y)\noutputs=logdensityof({family}.(mu[g],sigma[g]),y)"
        ),None,None)?;
        let prepared = context.prepare_likelihood(&query, &["g".into(), "y".into()])?;
        assert_eq!(prepared.summaries.len(), 3);
        for dtype in [flatppl_host::Dtype::F32, flatppl_host::Dtype::F64] {
            let options = EmitOptions {
                dtype,
                ..Default::default()
            };
            let preparation = prepared.preparation.compile(&options)?;
            let score = prepared.score.compile(&options)?;
            check_summary_schemas(&preparation, &score, &prepared.summaries)?;
            assert_eq!(score.inputs.len(), 5);
            assert!(
                !score
                    .inputs
                    .iter()
                    .any(|field| field.name == "g" || field.name == "y")
            );
        }
    }
    Ok(())
}

#[test]
fn runtime_bernoulli_groups_prepare_one_integer_buffer() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query = context.parse(
        "p=elementof(cartpow(reals,3))\ng=external(cartpow(integers,5))\ny=external(cartpow(booleans,5))\ninputs=(p,g,y)\noutputs=logdensityof(Bernoulli.(p[g]),y)",
        None,
        None,
    )?;
    let prepared = context.prepare_likelihood(&query, &["g".into(), "y".into()])?;
    assert_eq!(prepared.summaries.len(), 1);
    for dtype in [flatppl_host::Dtype::F32, flatppl_host::Dtype::F64] {
        let options = EmitOptions {
            dtype,
            ..Default::default()
        };
        let preparation = prepared.preparation.compile(&options)?;
        let score = prepared.score.compile(&options)?;
        check_summary_schemas(&preparation, &score, &prepared.summaries)?;
        assert_eq!(
            score
                .inputs
                .iter()
                .map(|field| field.name.as_str())
                .collect::<Vec<_>>(),
            ["p", prepared.summaries[0].as_str()]
        );
        assert!(
            matches!(&preparation.output, Schema::Tensor { shape, dtype: "int32" | "int64", .. } if shape == &[6])
        );
    }
    Ok(())
}

#[test]
fn reduced_imported_posterior_keeps_its_scalar_score_type() -> Result<(), Box<dyn std::error::Error>>
{
    let mut context = Context::default();
    let model = context.parse(
        "lam ~ Gamma(2.0, 1.0)\ny ~ iid(Poisson(lam), 3)\nL = likelihoodof(kernelof(record(y = y), lam = lam), record(y = [3, 1, 4]))\nposterior = bayesupdate(L, lawof(record(lam = lam)))",
        None,
        None,
    )?;
    context.register("model.flatppl", &model)?;
    let query = context.parse(
        "model = load_module(\"model.flatppl\")\npoint = elementof(cartprod(lam = nonnegreals))\ninputs = point\noutputs = logdensityof(model.posterior, point)",
        None,
        None,
    )?;
    for sufficient_statistics in [false, true] {
        let options = EmitOptions {
            sufficient_statistics,
            ..Default::default()
        };
        query.compile(&options)?;
        context
            .transform(&query, true)?
            .unconstrained
            .compile(&options)?;
    }
    Ok(())
}

fn check_summary_schemas(
    prep: &Export,
    score: &Export,
    summaries: &[String],
) -> Result<(), serde_json::Error> {
    let outputs = match &prep.output {
        Schema::Tuple { items } => items.as_slice(),
        output => std::slice::from_ref(output),
    };
    assert_eq!(outputs.len(), summaries.len());
    for (output, name) in outputs.iter().zip(summaries) {
        let input = score
            .inputs
            .iter()
            .find(|field| field.name == *name)
            .unwrap();
        let mut output = serde_json::to_value(output)?;
        let mut input = serde_json::to_value(&input.value)?;
        output.as_object_mut().unwrap().remove("index");
        input.as_object_mut().unwrap().remove("index");
        assert_eq!(output, input, "preparation result and score input {name}");
    }
    Ok(())
}

#[test]
fn scalar_summary_buffers_preserve_types_and_the_prepared_boundary()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query=context.parse("a=elementof(cartpow(posreals,2))\ny=external(cartpow(nonnegintegers,4))\n__likelihood_summary_pack_0=elementof(reals)\ng=[1,2,1,2]\ninputs=(a,y,__likelihood_summary_pack_0)\noutputs=(logdensityof(NegativeBinomial.(2.0,a[g]),y),__likelihood_summary_pack_0,y)",None,None)?;
    let packed = context.prepare_likelihood(&query, &["y".into()])?;
    let unpacked = context.prepare_likelihood_with_options(
        &query,
        &["y".into()],
        &flatppl_host::PreparationOptions {
            pack_summaries: false,
        },
    )?;
    assert_eq!(packed.summaries.len(), 3);
    assert!(unpacked.summaries.len() > packed.summaries.len());
    assert!(
        !packed
            .summaries
            .iter()
            .any(|name| name == "__likelihood_summary_pack_0")
    );
    for dtype in [flatppl_host::Dtype::F32, flatppl_host::Dtype::F64] {
        let options = EmitOptions {
            dtype,
            ..Default::default()
        };
        let preparation = packed.preparation.compile(&options)?;
        let score = packed.score.compile(&options)?;
        check_summary_schemas(&preparation, &score, &packed.summaries)?;
        assert_eq!(
            score
                .inputs
                .iter()
                .take(3)
                .map(|field| field.name.as_str())
                .collect::<Vec<_>>(),
            ["a", "y", "__likelihood_summary_pack_0"]
        );
        let Schema::Tuple { items } = &preparation.output else {
            panic!("three typed buffers")
        };
        let mut fields = items
            .iter()
            .map(|item| match item {
                Schema::Tensor { dtype, shape, .. } => (*dtype, shape.clone()),
                _ => panic!("tensor summary"),
            })
            .collect::<Vec<_>>();
        fields.sort();
        assert_eq!(
            fields,
            if matches!(dtype, flatppl_host::Dtype::F32) {
                vec![("bool", vec![2]), ("float32", vec![6]), ("int32", vec![2])]
            } else {
                vec![("bool", vec![2]), ("float64", vec![6]), ("int64", vec![2])]
            }
        );
    }
    Ok(())
}

#[test]
fn one_scalar_pack_is_one_vector_result() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query=context.parse("a=elementof(cartpow(posreals,2))\nb=elementof(posreals)\ny=external(cartpow(interval(0.1,10),4))\ng=[1,2,1,2]\ninputs=(a,b,y)\noutputs=logdensityof(Gamma.(a[g],b),y)",None,None)?;
    let prepared = context.prepare_likelihood(&query, &["y".into()])?;
    let prep = prepared.preparation.compile(&EmitOptions::default())?;
    let score = prepared.score.compile(&EmitOptions::default())?;
    assert_eq!(prepared.summaries.len(), 1);
    assert!(!prep.multiple_outputs);
    assert!(matches!(prep.output,Schema::Tensor{ref shape,..} if shape==&[6]));
    check_summary_schemas(&prep, &score, &prepared.summaries)?;
    Ok(())
}

#[test]
fn prepared_queries_keep_their_imports_and_compilable_summary_boundary()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let dir = std::env::temp_dir().join(format!("flatppl-prepared-data-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("scale.json"), "2.0")?;
    let model = context.parse(
        "scale = load_data(\"scale.json\", posreals)",
        None,
        dir.join("model.flatppl").to_str(),
    )?;
    context.register("model.flatppl", &model)?;
    let query = context.parse(
        "m = load_module(\"model.flatppl\")\nmu = elementof(reals)\ny = external(cartpow(reals, 3))\nz = external(cartpow(reals, 3))\ninputs = (mu, y, z)\noutputs = (logdensityof(iid(Normal(mu, 2.0), 3), y), logdensityof(iid(Normal(mu, 1.0), 3), z), m.scale)",
        None,
        None,
    )?;
    let options = EmitOptions::default();
    let original = query.compile(&options)?;
    let prepared = context.prepare_likelihood(&query, &["y".into()])?;
    std::fs::remove_dir_all(dir)?;
    assert_eq!(
        original
            .inputs
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["mu", "y", "z"],
    );
    let prep = prepared.preparation.compile(&options)?;
    assert_eq!(prep.inputs.len(), 1);
    assert_eq!(prep.inputs[0].name, "y");
    let score = prepared.score.compile(&options)?;
    check_summary_schemas(&prep, &score, &prepared.summaries)?;
    let expected: Vec<_> = ["mu", "z"]
        .into_iter()
        .chain(prepared.summaries.iter().map(String::as_str))
        .collect();
    assert_eq!(
        score
            .inputs
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        expected,
    );
    assert!(!prepared.summaries.is_empty());
    assert_eq!(
        serde_json::to_value(&score.output)?,
        serde_json::to_value(&original.output)?,
    );
    let output = prepared
        .score
        .bindings()
        .into_iter()
        .find(|b| b.name == "outputs")
        .unwrap();
    let line = prepared
        .score
        .source()
        .lines()
        .nth(output.line.unwrap() as usize - 1)
        .unwrap();
    assert!(line.starts_with("outputs = "), "{line}");
    drop(context);
    assert_eq!(prepared.score.compile(&options)?.stablehlo, score.stablehlo);
    Ok(())
}

#[test]
fn preparing_preserves_raw_data_reached_by_another_output() -> Result<(), Box<dyn std::error::Error>>
{
    let mut context = Context::default();
    let query = context.parse(
        "rate = elementof(posreals)\ny = load_data(\"missing.json\", cartpow(reals, 3))\ninputs = (rate, y)\noutputs = (logdensityof(iid(Exponential(rate), 3), y), y)",
        None,
        None,
    )?;
    let prepared = context.prepare_likelihood(&query, &["y".into()])?;
    let score = prepared.score.compile(&EmitOptions::default())?;
    assert!(score.inputs.iter().any(|field| field.name == "y"));
    assert!(score.multiple_outputs);
    assert_eq!(score.output_names.len(), 2);
    let prep = prepared.preparation.compile(&EmitOptions::default())?;
    check_summary_schemas(&prep, &score, &prepared.summaries)?;
    Ok(())
}

#[test]
fn prepared_boolean_counts_keep_their_integer_tensor_abi() -> Result<(), Box<dyn std::error::Error>>
{
    let mut context = Context::default();
    let query = context.parse(
        "p = elementof(unitinterval)\ny = external(cartpow(booleans, 3))\ninputs = (p, y)\noutputs = logdensityof(iid(Bernoulli(p), 3), y)",
        None,
        None,
    )?;
    let prepared = context.prepare_likelihood(&query, &["y".into()])?;
    let options = EmitOptions::default();
    let prep = prepared.preparation.compile(&options)?;
    let score = prepared.score.compile(&options)?;
    check_summary_schemas(&prep, &score, &prepared.summaries)?;
    Ok(())
}

#[test]
fn multivariate_preparation_replaces_observations_with_typed_event_summaries()
-> Result<(), Box<dyn std::error::Error>> {
    for (parameters, law, event) in [
        (
            "mu=elementof(cartpow(reals,2))\ncov=elementof(cartpow(reals,[2,2]))\ninputs=(mu,cov,y)",
            "MvNormal(mu,cov)",
            "cartpow(interval(-100,100),2)",
        ),
        (
            "alpha=elementof(cartpow(posreals,3))\ninputs=(alpha,y)",
            "Dirichlet(alpha)",
            "stdsimplex(3)",
        ),
        (
            "nu=elementof(posreals)\nscale=elementof(cartpow(reals,[2,2]))\ninputs=(nu,scale,y)",
            "Wishart(nu,scale)",
            "cartpow(interval(-100,100),[2,2])",
        ),
    ] {
        let mut context = Context::default();
        let query = context.parse(
            &format!(
                "{parameters}\ny=external(cartpow({event},4))\noutputs=logdensityof(iid({law},4),y)"
            ),
            None,
            None,
        )?;
        let prepared = context.prepare_likelihood(&query, &["y".into()])?;
        for dtype in [flatppl_host::Dtype::F32, flatppl_host::Dtype::F64] {
            let options = EmitOptions {
                dtype,
                ..Default::default()
            };
            let original = query.compile(&options)?;
            let prep = prepared.preparation.compile(&options)?;
            let score = prepared.score.compile(&options)?;
            check_summary_schemas(&prep, &score, &prepared.summaries)?;
            assert_eq!(prep.inputs.len(), 1);
            assert!(!score.inputs.iter().any(|field| field.name == "y"));
            assert_eq!(
                serde_json::to_value(original.output)?,
                serde_json::to_value(score.output)?
            );
            // Summary dimensions depend on the event, never the observation count.
            assert!(!score.stablehlo.contains("tensor<4x"), "{law}");
        }
    }
    Ok(())
}

#[test]
fn gaussian_preparation_pads_partial_blocks_and_underdetermined_scatter()
-> Result<(), Box<dyn std::error::Error>> {
    for (dimension, count) in [(2, 3), (3, 2)] {
        let mut context = Context::default();
        let source = format!(
            "mu=elementof(cartpow(reals,{dimension}))\ncov=elementof(cartpow(reals,[{dimension},{dimension}]))\ny=external(cartpow(cartpow(interval(-100,100),{dimension}),{count}))\ninputs=(mu,cov,y)\noutputs=logdensityof(iid(MvNormal(mu,cov),{count}),y)"
        );
        let query = context.parse(&source, None, None)?;
        let prepared = context.prepare_likelihood(&query, &["y".into()])?;
        let prep = prepared.preparation.compile(&EmitOptions::default())?;
        let score = prepared.score.compile(&EmitOptions::default())?;
        check_summary_schemas(&prep, &score, &prepared.summaries)?;
        assert!(!score.inputs.iter().any(|field| field.name == "y"));
    }
    Ok(())
}

#[test]
fn gaussian_preparation_keeps_shared_centers_outside_row_maps()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query = context.parse(
        "mu=elementof(cartpow(reals,2))\ncov=elementof(cartpow(reals,[2,2]))\ny=external(cartpow(cartpow(interval(-100,100),2),128))\ninputs=(mu,cov,y)\noutputs=logdensityof(iid(MvNormal(mu,cov),128),y)",
        None,
        None,
    )?;
    let prepared = context.prepare_likelihood(&query, &["y".into()])?;
    let prep = prepared.preparation.compile(&EmitOptions::default())?;
    // Recomputing a captured center in each mapped row creates an N-by-N tensor.
    assert!(!prep.stablehlo.contains("tensor<128x128x"));
    assert!(!prep.stablehlo.contains("tensor<128x128>"));
    // The QR workspace depends on the event dimension, not the row count.
    assert!(!prep.stablehlo.contains("tensor<128x2x2x"));
    Ok(())
}

#[test]
fn count_and_inverse_matrix_preparation_keep_the_scoring_abi()
-> Result<(), Box<dyn std::error::Error>> {
    for source in [
        "p=elementof(stdsimplex(3))\ny=external(cartpow(cartpow(integers,3),17))\ninputs=(p,y)\noutputs=logdensityof(iid(Multinomial(10,p),17),y)",
        "nu=elementof(posreals)\nscale=elementof(cartpow(reals,[2,2]))\ny=external(cartpow(cartpow(interval(-100,100),[2,2]),17))\ninputs=(nu,scale,y)\noutputs=logdensityof(iid(InverseWishart(nu,scale),17),y)",
        "a=elementof(posreals)\nb=elementof(posreals)\ny=external(cartpow(interval(0.1,10),17))\ninputs=(a,b,y)\noutputs=logdensityof(iid(InverseGamma(a,b),17),y)",
        "a=elementof(posreals)\nb=elementof(posreals)\ny=external(cartpow(interval(0.1,10),17))\ninputs=(a,b,y)\noutputs=logdensityof(iid(Pareto(a,b),17),y)",
        "a=elementof(posreals)\ny=external(cartpow(interval(0.1,10),17))\ninputs=(a,y)\noutputs=logdensityof(iid(Weibull(2.0,a),17),y)",
        "a=elementof(posreals)\ny=external(cartpow(nonnegintegers,17))\ninputs=(a,y)\noutputs=logdensityof(iid(NegativeBinomial(2.0,a),17),y)",
        "a=elementof(posreals)\ny=external(cartpow(nonnegintegers,17))\ninputs=(a,y)\noutputs=logdensityof(iid(NegativeBinomial2(a,2.0),17),y)",
        "a=elementof(posreals)\ny=external(cartpow(interval(0.1,100),17))\ninputs=(a,y)\noutputs=logdensityof(iid(ChiSquared(a),17),y)",
        "mu=elementof(interval(-3.14,3.14))\nk=elementof(interval(0.1,64))\ny=external(cartpow(interval(-4,4),17))\ninputs=(mu,k,y)\noutputs=logdensityof(iid(VonMises(mu,k),17),y)",
        "eta=elementof(posreals)\ny=external(cartpow(cartpow(reals,[3,3]),17))\ninputs=(eta,y)\noutputs=logdensityof(iid(LKJ(3,eta),17),y)",
        "eta=elementof(posreals)\ny=external(cartpow(cartpow(reals,[3,3]),17))\ninputs=(eta,y)\noutputs=logdensityof(iid(LKJCholesky(3,eta),17),y)",
        "mu=elementof(cartpow(reals,3))\nsigma=elementof(posreals)\ng=[1,2,3,1,2,3,1,2,3,1,2,3,1,2,3,1,2]\ny=external(cartpow(reals,17))\ninputs=(mu,sigma,y)\noutputs=logdensityof(Normal.(mu[g],sigma),y)",
        "rate=elementof(cartpow(nonnegreals,3))\ng=[1,2,3,1,2,3,1,2,3,1,2,3,1,2,3,1,2]\ny=external(cartpow(integers,17))\ninputs=(rate,y)\noutputs=logdensityof(Poisson.(rate[g]),y)",
    ] {
        let mut context = Context::default();
        let query = context.parse(source, None, None)?;
        let prepared = context.prepare_likelihood(&query, &["y".into()])?;
        for dtype in [flatppl_host::Dtype::F32, flatppl_host::Dtype::F64] {
            let options = EmitOptions {
                dtype,
                ..Default::default()
            };
            let prep = prepared.preparation.compile(&options)?;
            let score = prepared.score.compile(&options)?;
            check_summary_schemas(&prep, &score, &prepared.summaries)?;
            assert!(!score.inputs.iter().any(|field| field.name == "y"));
            assert!(!score.stablehlo.contains("tensor<17x"));
        }
    }
    Ok(())
}

#[test]
fn regression_preparation_keeps_matrix_and_affine_designs_outside_scoring()
-> Result<(), Box<dyn std::error::Error>> {
    for (dimension, count) in [(2, 17), (3, 2)] {
        let mut context = Context::default();
        let source = format!(
            "beta=elementof(cartpow(reals,{dimension}))\nsigma=elementof(posreals)\nX=external(cartpow(interval(-100,100),[{count},{dimension}]))\ny=external(cartpow(interval(-100,100),{count}))\ninputs=(beta,sigma,X,y)\noutputs=logdensityof(Normal.(X*beta,sigma),y)"
        );
        let query = context.parse(&source, None, None)?;
        let prepared = context.prepare_likelihood(&query, &["X".into(), "y".into()])?;
        let prep = prepared.preparation.compile(&EmitOptions::default())?;
        let score = prepared.score.compile(&EmitOptions::default())?;
        check_summary_schemas(&prep, &score, &prepared.summaries)?;
        assert_eq!(prepared.summaries.len(), 3);
        assert!(
            !score
                .inputs
                .iter()
                .any(|field| matches!(field.name.as_str(), "X" | "y"))
        );
        assert!(!prep.stablehlo.contains(&format!("tensor<{count}x{count}x")));
        // A design that remains a scoring input must retain ordinary scoring.
        assert!(context.prepare_likelihood(&query, &["y".into()]).is_err());
    }
    let mut context = Context::default();
    let query = context.parse("a=elementof(reals)\nb=elementof(reals)\nsigma=elementof(posreals)\nx=external(cartpow(interval(-100,100),6))\noffset=external(cartpow(interval(-100,100),6))\ny=external(cartpow(interval(-100,100),6))\ninputs=(a,b,sigma,x,offset,y)\noutputs=logdensityof(Normal.(offset .+ a .+ b .* x,sigma),y)", None, None)?;
    let prepared =
        context.prepare_likelihood(&query, &["x".into(), "offset".into(), "y".into()])?;
    let score = prepared.score.compile(&EmitOptions::default())?;
    assert!(
        !score
            .inputs
            .iter()
            .any(|field| matches!(field.name.as_str(), "x" | "offset" | "y"))
    );
    let constructed = context.parse("beta=elementof(cartpow(reals,2))\nsigma=elementof(posreals)\nx=external(cartpow(interval(-100,100),5))\ny=external(cartpow(interval(-100,100),5))\nX=colstack([fill(1.0,5),x])\ninputs=(beta,sigma,x,y)\noutputs=logdensityof(Normal.(X*beta,sigma),y)", None, None)?;
    let prepared = context.prepare_likelihood(&constructed, &["x".into(), "y".into()])?;
    prepared.preparation.compile(&EmitOptions::default())?;
    let score = prepared.score.compile(&EmitOptions::default())?;
    assert!(
        !score
            .inputs
            .iter()
            .any(|field| matches!(field.name.as_str(), "x" | "y"))
    );
    Ok(())
}

#[test]
fn indexed_regression_contracts_the_coefficient_axis() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    for product in ["X[.i,.j]*b[.j]", "b[.j]*X[.i,.j]"] {
        let query = context.parse(&format!(
            "X=external(cartpow(interval(-10,10),[64,3]))\ny=external(cartpow(interval(-10,10),64))\n\
             b=elementof(cartpow(reals,3))\na=elementof(reals)\ns=elementof(posreals)\n\
             inputs=(X,y,b,a,s)\nmu=a .+ aggregate(sum,[.i],{product})\noutputs=logdensityof(Normal.(mu,s),y)"
        ), None, None)?;
        let parts = context.prepare_likelihood(&query, &["X".into(), "y".into()])?;
        let prep = parts.preparation.compile(&EmitOptions::default())?;
        let score = parts.score.compile(&EmitOptions::default())?;
        check_summary_schemas(&prep, &score, &parts.summaries)?;
        assert!(
            !score
                .inputs
                .iter()
                .any(|f| matches!(f.name.as_str(), "X" | "y"))
        );
    }
    Ok(())
}

#[test]
fn weighted_regression_prepares_row_scales_and_keeps_live_scales()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let prefix = "beta=elementof(cartpow(reals,2))\nsigma=elementof(interval(0.5,2))\nX=external(cartpow(interval(-100,100),[7,2]))\ny=external(cartpow(interval(-100,100),7))\ns=external(cartpow(interval(0.1,10),7))\ninputs=(beta,sigma,X,y,s)\n";
    for scale in ["s", "sigma .* s", "s .* sigma"] {
        let query = context.parse(
            &format!("{prefix}outputs=logdensityof(Normal.(X*beta,{scale}),y)"),
            None,
            None,
        )?;
        let prepared = context.prepare_likelihood(&query, &["X".into(), "y".into(), "s".into()])?;
        let prep = prepared.preparation.compile(&EmitOptions::default())?;
        let score = prepared.score.compile(&EmitOptions::default())?;
        check_summary_schemas(&prep, &score, &prepared.summaries)?;
        assert!(
            !score
                .inputs
                .iter()
                .any(|f| matches!(f.name.as_str(), "X" | "y" | "s"))
        );
        assert!(
            context
                .prepare_likelihood(&query, &["X".into(), "y".into()])
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn weighted_and_ordinary_regressions_keep_distinct_summary_shapes()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let prefix = "a=elementof(reals)\nb=elementof(reals)\nsigma=elementof(interval(0.5,2))\nx=external(cartpow(interval(-10,10),5))\ny=external(cartpow(interval(-10,10),5))\ns=external(cartpow(interval(0.5,4),5))\ninputs=(a,b,sigma,x,y,s)\n";
    let weighted = "logdensityof(Normal.(a .* x,sigma .* s),y)";
    let ordinary = "logdensityof(Normal.(a .* x .+ b .* s,sigma),y)";
    for (first, second) in [(weighted, ordinary), (ordinary, weighted)] {
        let query = context.parse(&format!("{prefix}outputs=({first},{second})"), None, None)?;
        let prepared = context.prepare_likelihood(&query, &["x".into(), "y".into(), "s".into()])?;
        let preparation = prepared.preparation.compile(&EmitOptions::default())?;
        let score = prepared.score.compile(&EmitOptions::default())?;
        check_summary_schemas(&preparation, &score, &prepared.summaries)?;
        assert!(
            !score
                .inputs
                .iter()
                .any(|f| matches!(f.name.as_str(), "x" | "y" | "s"))
        );
    }
    Ok(())
}

#[test]
fn conjugate_evidence_prepares_bounded_data_for_each_family()
-> Result<(), Box<dyn std::error::Error>> {
    for (prior, kernel, cell, latent) in [
        ("Beta(h,3)", "Bernoulli(t)", "integers", "unitinterval"),
        ("Beta(h,3)", "Binomial(5,t)", "integers", "unitinterval"),
        ("Gamma(h,3)", "Poisson(t)", "integers", "posreals"),
        ("Normal(0,h)", "Normal(t,h)", "reals", "reals"),
        (
            "InverseGamma(h,3)",
            "Normal(h,sqrt(t))",
            "reals",
            "posreals",
        ),
        (
            "Dirichlet([h,3.])",
            "Categorical(t)",
            "integers",
            "stdsimplex(2)",
        ),
        (
            "Dirichlet([h,3.])",
            "Categorical0(t)",
            "integers",
            "stdsimplex(2)",
        ),
        (
            "Dirichlet([h,3.])",
            "Multinomial(h,t)",
            "cartpow(integers,2)",
            "stdsimplex(2)",
        ),
    ] {
        let mut context = Context::default();
        let source = format!(
            "h=external(posintegers)\nt=elementof({latent})\ny=external(cartpow({cell},31))\nL=likelihoodof(functionof(iid({kernel},31),t=t),y)\nP=bayesupdate(L,joint(t={prior}))\ninputs=(h,y)\noutputs=log(totalmass(P))"
        );
        let query = context.parse(&source, None, None)?;
        let prepared = context.prepare_likelihood(&query, &["y".into()])?;
        let prep = prepared.preparation.compile(&EmitOptions::default())?;
        let score = prepared.score.compile(&EmitOptions::default())?;
        assert_eq!(prep.inputs.len(), 1);
        assert_eq!(prep.inputs[0].name, "y");
        assert_eq!(score.inputs.len(), 1 + prepared.summaries.len());
        assert_eq!(score.inputs[0].name, "h");
        check_summary_schemas(&prep, &score, &prepared.summaries)?;
        assert!(!score.stablehlo.contains("tensor<31x"), "{kernel}");
    }
    Ok(())
}

#[test]
fn conjugate_queries_share_prepared_counts_and_keep_each_data_source()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let source = "h=external(posreals)
seed=external(nonnegintegers)
t=elementof(posreals)
y=external(cartpow(integers,17))
z=external(cartpow(integers,17))
K=functionof(iid(Poisson(t),17),t=t)
P=bayesupdate(likelihoodof(K,y),joint(t=Gamma(h,2)))
Q=bayesupdate(likelihoodof(K,z),joint(t=Gamma(h,2)))
inputs=(h,seed,y,z)
";
    let mut count = |outputs: &str| -> Result<usize, Box<dyn std::error::Error>> {
        let query = context.parse(&format!("{source}outputs={outputs}"), None, None)?;
        let prepared = context.prepare_likelihood_with_options(
            &query,
            &["y".into(), "z".into()],
            &flatppl_host::PreparationOptions {
                pack_summaries: false,
            },
        )?;
        let online = prepared.score.compile(&EmitOptions {
            restrict_enzyme_compatible: false,
            ..EmitOptions::default()
        })?;
        assert!(!online.stablehlo.contains("tensor<17x"));
        Ok(prepared.summaries.len())
    };
    let score = "logdensityof(normalize(P),record(t=h))";
    let density = "densityof(normalize(P),record(t=h))";
    let other = "densityof(normalize(Q),record(t=h))";
    let mass = "log(totalmass(P))";
    let draw = "rand(normalize(P),rnginit(seed))";
    let one = count(score)?;
    assert_eq!(count(&format!("({score},{density},{draw})"))?, one);
    assert_eq!(count(&format!("({mass},{score},{draw})"))?, count(mass)?);
    assert_eq!(count(&format!("({score},{other})"))?, 2 * one);
    Ok(())
}

#[test]
fn qr_design_can_be_reused_across_responses() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query = context.parse(
        "X=external(cartpow(reals,[6,2]))\ny=elementof(cartpow(reals,6))\n\
         a=qr(X)\nv=transpose(a.Q)*y\nr=sum((y-a.Q*v).^2)\nb=elementof(cartpow(reals,2))\n\
         inputs=(X,y,b)\noutputs=r+sum((v-a.R*b).^2)",
        None,
        None,
    )?;
    assert!(context.prepare_likelihood(&query, &["y".into()]).is_err());
    let fit = context.prepare_likelihood(&query, &["X".into(), "y".into()])?;
    let design = context.prepare_likelihood(&fit.preparation, &["X".into()])?;
    let options = EmitOptions::default();
    let qr = design.preparation.compile(&options)?;
    let response = design.score.compile(&options)?;
    let score = fit.score.compile(&options)?;
    check_summary_schemas(&qr, &response, &design.summaries)?;
    check_summary_schemas(&response, &score, &fit.summaries)?;
    assert_eq!(qr.inputs.len(), 1);
    assert_eq!(qr.inputs[0].name, "X");
    assert_eq!(design.summaries.len(), 2);
    assert_eq!(response.inputs.len(), 3);
    assert_eq!(response.inputs[0].name, "y");
    assert_eq!(score.inputs.len(), 4);
    assert_eq!(score.inputs[0].name, "b");
    assert!(!score.stablehlo.contains("tensor<6x"));
    Ok(())
}

#[test]
fn signed_products_and_contractions_keep_only_the_coefficients_live()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    for (expr, data) in [
        ("sum(x .* a .- y .* b .+ a)", &["x", "y"][..]),
        ("sum((x .* a) .^ 3 ./ y)", &["x", "y"]),
        ("sum(X .* b .- X .* a)", &["X"]),
        ("sum(y .* log.(y .* b))", &["y"]),
        ("sum(log.(y ./ b))", &["y"]),
        ("sum(x .* t)", &["x"]),
        ("sum(X*h)", &["X"]),
        ("sum(x .- t)", &["x"]),
        ("sum(x .+ t)", &["x"]),
        ("sum(X*u)", &["X"]),
        ("sum(x .* (X*u) .- a)", &["X", "x"]),
        ("sum((X*u) .* (Z*v))", &["X", "Z"]),
        ("sum(x .* (X*u) .* (Z*v))", &["x", "X", "Z"]),
    ] {
        let query = context.parse(
            &format!(
                "x=external(cartpow(interval(-2,3),128))
             y=external(cartpow(interval(1,4),128))
             X=external(cartpow(interval(-2,3),[128,3]))
             Z=external(cartpow(interval(-2,3),[128,2]))
             a=elementof(interval(-2,2))
             b=elementof(interval(0.1,3))
             u=elementof(cartpow(interval(-2,2),3))
             v=elementof(cartpow(interval(-2,2),2))
             t=elementof(reals)
             h=elementof(cartpow(reals,3))
             inputs=(x,y,X,Z,a,b,u,v,t,h)
             outputs={expr}"
            ),
            None,
            None,
        )?;
        let data = data.iter().map(|name| name.to_string()).collect::<Vec<_>>();
        let parts = context.prepare_likelihood(&query, &data)?;
        let options = EmitOptions::default();
        let prep = parts.preparation.compile(&options)?;
        let score = parts.score.compile(&options)?;
        check_summary_schemas(&prep, &score, &parts.summaries)?;
        if matches!(expr, "sum(x .- t)" | "sum(x .+ t)") {
            // Both signs need the reference cell and the shifted sum.
            assert!(matches!(&prep.output, Schema::Tensor { shape, .. } if shape == &[2]));
        }
        assert!(
            score.inputs.iter().all(|arg| !data.contains(&arg.name)),
            "{expr}"
        );
    }
    Ok(())
}

#[test]
fn signed_summaries_do_not_expand_ill_conditioned_or_undefined_terms() {
    let mut context = Context::default();
    for expr in [
        "(x .- a) .^ 4",
        "log.(x .* a)",
        "x ./ a",
        "(X*u) .^ 2",
        "(x .* s) .* x",
    ] {
        let q = context
            .parse(
                &format!(
                    "x=external(cartpow(interval(-1,1),128))
             X=external(cartpow(interval(-1,1),[128,3]))
             a=elementof(interval(-1,1))
             u=elementof(cartpow(interval(-1,1),3))
             s=elementof(interval(-1e32,1e32))
             inputs=(x,X,a,u,s)
             outputs=sum({expr})"
                ),
                None,
                None,
            )
            .unwrap();
        assert!(
            context
                .prepare_likelihood(&q, &["x".into(), "X".into()])
                .is_err(),
            "{expr}"
        );
    }
}

#[test]
fn implicit_regressions_reuse_the_design_qr() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    for output in [
        "logdensityof(Normal.(X*b,s),y)",
        "logdensityof(Normal.(a .+ X*b,s .* w),y)",
        "sum((y-X*b).^2)",
        "sum(w .* (y-X*b).^2)",
    ] {
        let query = context.parse(&format!(
            "X=external(cartpow(interval(-10,10),[67,2]))\ny=external(cartpow(interval(-10,10),67))\n\
             w=external(cartpow(interval(0.5,2),67))\nb=elementof(cartpow(reals,2))\n\
             a=elementof(reals)\ns=elementof(interval(0.5,2))\ninputs=(X,y,w,a,b,s)\noutputs={output}"),
            None, None)?;
        let fit = context.prepare_likelihood(&query, &["X".into(), "w".into(), "y".into()])?;
        let design = context.prepare_likelihood(&fit.preparation, &["X".into(), "w".into()])?;
        let options = EmitOptions::default();
        let qr = design.preparation.compile(&options)?;
        let response = design.score.compile(&options)?;
        let score = fit.score.compile(&options)?;
        check_summary_schemas(&qr, &response, &design.summaries)?;
        check_summary_schemas(&response, &score, &fit.summaries)?;
        assert!(!qr.inputs.iter().any(|field| field.name == "y"));
        assert_eq!(response.inputs.len(), design.summaries.len() + 1);
        assert_eq!(response.inputs[0].name, "y");
        assert!(!design.score.source().contains("qr("));
        assert!(!score.stablehlo.contains("tensor<67x"));
    }
    Ok(())
}

#[test]
fn shared_design_serves_two_distinct_responses() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query = context.parse(
        "X=external(cartpow(interval(-10,10),[67,2]))\ny=external(cartpow(interval(-10,10),67))\n\
         z=external(cartpow(interval(-10,10),67))\nb=elementof(cartpow(reals,2))\n\
         inputs=(X,y,z,b)\noutputs=(sum((y-X*b).^2),sum((z-X*b).^2))",
        None,
        None,
    )?;
    let fit = context.prepare_likelihood(&query, &["X".into(), "y".into(), "z".into()])?;
    let design = context.prepare_likelihood(&fit.preparation, &["X".into()])?;
    assert_eq!(design.preparation.source().matches("qr(").count(), 1);
    let response = design.score.compile(&EmitOptions::default())?;
    assert_eq!(response.inputs.len(), design.summaries.len() + 2);
    assert_eq!(response.inputs[0].name, "y");
    assert_eq!(response.inputs[1].name, "z");
    Ok(())
}

#[test]
fn scalar_affine_fits_use_centred_covariances() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    for objective in [
        "sum((y .- a .- b .* x) .^ 2)",
        "sum((x .* b .+ a .- y) .^ 2)",
        "logdensityof(Normal.(a .+ x .* b,1.0),y)",
    ] {
        let q = context.parse(&format!("a=elementof(reals)\nb=elementof(reals)\nx=external(cartpow(interval(-1e8,1e8),64))\ny=external(cartpow(interval(-1e8,1e8),64))\ninputs=(a,b,x,y)\noutputs={objective}"),None,None)?;
        let fit = context.prepare_likelihood(&q, &["x".into(), "y".into()])?;
        assert!(!fit.preparation.source().contains("qr("), "{objective}");
        let design = context.prepare_likelihood(&fit.preparation, &["x".into()])?;
        let response = design.score.compile(&EmitOptions::default())?;
        assert!(response.inputs.iter().all(|v| v.name != "x"));
        for q in [&design.preparation, &fit.score] {
            q.compile(&EmitOptions::default())?;
        }
        let score = fit.score.compile(&EmitOptions::default())?;
        assert!(!score.stablehlo.contains("tensor<64x"));
    }
    Ok(())
}

#[test]
fn gamma_moves_observation_support_checks_to_preparation() -> Result<(), Box<dyn std::error::Error>>
{
    let mut context = Context::default();
    for data in ["reals", "posreals", "interval(0,100)"] {
        let q = context.parse(&format!("a=elementof(posreals)\nb=elementof(posreals)\ny=external(cartpow({data},600))\ninputs=(a,b,y)\noutputs=logdensityof(iid(Gamma(a,b),600),y)"),None,None)?;
        let fit = context.prepare_likelihood(&q, &["y".into()])?;
        let prep = fit.preparation.compile(&EmitOptions::default())?;
        let score = fit.score.compile(&EmitOptions::default())?;
        check_summary_schemas(&prep, &score, &fit.summaries)?;
        assert!(!score.stablehlo.contains("tensor<600x"));
        assert!(prep.stablehlo.contains("stablehlo.and"));
        assert!(score.stablehlo.contains("chlo.lgamma"));
    }
    Ok(())
}

#[test]
fn runtime_groups_prepare_without_row_by_group_tensors() -> Result<(), Box<dyn std::error::Error>> {
    for (law, support) in [
        ("Gamma.(a[g],2.0)", "interval(.01,10)"),
        ("Exponential.(a[g])", "interval(0,10)"),
        ("Beta.(get0(a,g),2.0)", "interval(.01,.99)"),
        ("Poisson.(get0(a,g))", "integers"),
        ("Geometric.(a[g])", "integers"),
        ("Bernoulli.(a[g])", "booleans"),
        ("Binomial.(6,a[g])", "integers"),
    ] {
        let mut context = Context::default();
        let query = context.parse(&format!(
            "a=elementof(cartpow(interval(.1,.9),97))\ng=external(cartpow(integers,65536))\ny=external(cartpow({support},65536))\ninputs=(a,g,y)\noutputs=logdensityof({law},y)"
        ),None,None)?;
        let prepared = context.prepare_likelihood(&query, &["g".into(), "y".into()])?;
        for dtype in [flatppl_host::Dtype::F32, flatppl_host::Dtype::F64] {
            let options = EmitOptions {
                dtype,
                ..Default::default()
            };
            let prep = prepared.preparation.compile(&options)?;
            let score = prepared.score.compile(&options)?;
            check_summary_schemas(&prep, &score, &prepared.summaries)?;
            assert!(prep.runtime_status.unwrap().codes.contains(&1), "{law}");
            assert!(prep.stablehlo.contains("stablehlo.scatter"), "{law}");
            assert!(!prep.stablehlo.contains("97x65536x"), "{law}");
            assert!(!prep.stablehlo.contains("65536x97x"), "{law}");
            assert!(!score.stablehlo.contains("65536x"), "{law}");
            assert!(!score.stablehlo.contains("97x97x"), "{law}");
            let gradient = prepared
                .score
                .compile_source(
                    &options,
                    None,
                    false,
                    &[(flatppl_host::DerivativeMode::Gradient, vec!["a".into()])],
                )
                .unwrap_or_else(|e| panic!("{law}: {e}"));
            assert!(!gradient.stablehlo.contains("65536x"), "{law}");
            assert!(!gradient.stablehlo.contains("97x97x"), "{law}");
        }
    }
    Ok(())
}

#[test]
fn grouped_indicator_prepares_only_with_its_weights() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query = context.parse("x=external(cartpow(reals,128))\ng=external(cartpow(integers,128))\na=elementof(cartpow(reals,4))\ninputs=(x,g,a)\noutputs=sum(a .* broadcast(j -> sum(ifelse.(g .== j,x,0.0)),indicesof(a)))",None,None)?;
    assert!(context.prepare_likelihood(&query, &["g".into()]).is_err());
    let parts = context.prepare_likelihood(&query, &["x".into(), "g".into()])?;
    let prep = parts.preparation.compile(&EmitOptions::default())?;
    let score = parts.score.compile(&EmitOptions::default())?;
    assert!(prep.stablehlo.contains("stablehlo.scatter"));
    assert!(!score.stablehlo.contains("128x"));
    Ok(())
}

#[test]
fn exponential_families_keep_only_scalar_statistics() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let data = ["y".into(), "w".into()];
    for expr in [
        "sum((a-1.0) .* log.(y) .- exp(t) .* y .+ (a*t-loggamma(a)))",
        "sum(log.(y) .* (a-1.0) .+ log1p.(.-y) .* (exp(t)-1.0))",
        "sum(y .* t .- exp(t) .- loggamma.(y .+ 1.0))",
        "sum(w .* logdensityof.(Gamma(a,exp(t)),y))",
        "sum(logdensityof.(Beta.(a,exp(t)),y) .* w)",
        "sum(w .* logdensityof.(Exponential(softplus(t)),y))",
        "logdensityof(iid(Rayleigh(exp(t)),128),y)",
        "sum(w .* logdensityof.(Rayleigh(a),y))",
        "sum(logdensityof.(Beta(a,invlogit(t)),y))",
    ] {
        let q = context.parse(
            &format!(
                "a=elementof(interval(0.1,4.0))
            t=elementof(interval(-2.0,2.0))
            y=external(cartpow(interval(0.01,0.99),128))
            w=external(cartpow(interval(0.0,4.0),128))
            inputs=(a,t,y,w)
            outputs={expr}"
            ),
            None,
            None,
        )?;
        let parts = context
            .prepare_likelihood(&q, &data)
            .unwrap_or_else(|e| panic!("{expr}: {e}"));
        let options = EmitOptions::default();
        let prep = parts.preparation.compile(&options)?;
        let score = parts.score.compile(&options)?;
        check_summary_schemas(&prep, &score, &parts.summaries)?;
        assert!(!score.stablehlo.contains("tensor<128x"), "{expr}");
    }
    Ok(())
}

#[test]
fn poisson_log_glm_can_prepare_a_fixed_linear_predictor() -> Result<(), Box<dyn std::error::Error>>
{
    let mut context = Context::default();
    let q = context.parse(
        "reg=standard_module(\"regression\",\"0.1\")
        X=external(cartpow(interval(-1.0,1.0),[128,2]))
        a=elementof(reals)
        b=elementof(cartpow(interval(-1.0,1.0),2))
        y=external(cartpow(integers,128))
        inputs=(X,a,b,y)
        outputs=logdensityof(reg.PoissonLogGLM(X,a,b),y)",
        None,
        None,
    )?;
    let data = ["X".into(), "y".into(), "b".into()];
    assert!(context.prepare_likelihood(&q, &data[..2]).is_err());
    let parts = context.prepare_likelihood(&q, &data)?;
    let options = EmitOptions::default();
    let prep = parts.preparation.compile(&options)?;
    let score = parts.score.compile(&options)?;
    check_summary_schemas(&prep, &score, &parts.summaries)?;
    assert!(!score.stablehlo.contains("tensor<128x"));
    Ok(())
}

#[test]
fn transformed_statistics_require_fixed_rows_and_safe_domains()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let source = "y=external(cartpow(interval(0.1,0.9),[16,8]))
        w=external(cartpow(unitinterval,[16,8]))
        a=elementof(interval(-2.0,2.0))
        inputs=(y,w,a)
        outputs=sum(w .* logdensityof.(Beta(2.0,exp(a)),y))";
    let query = context.parse(source, None, None)?;
    let data = ["y".into(), "w".into()];
    let parts = context.prepare_likelihood(&query, &data)?;
    let options = EmitOptions::default();
    parts.preparation.compile(&options)?;
    assert!(
        !parts
            .score
            .compile(&options)?
            .stablehlo
            .contains("tensor<16x8x")
    );
    assert!(context.prepare_likelihood(&query, &data[..1]).is_err());
    for candidate in [
        source.replace("0.9", "0.999999999"),
        source.replace("interval(-2.0,2.0)", "reals"),
        source.replace("unitinterval", "interval(-1,1)"),
        source.replace("[16,8]", "[8,8]").replace("w .*", "w *"),
        source
            .replace("0.1,0.9", "0.0,0.9")
            .replace("w .* logdensityof.(Beta(2.0,exp(a)),y)", "a .* log.(y)"),
    ] {
        let q = context.parse(&candidate, None, None)?;
        assert!(
            context.prepare_likelihood(&q, &data).is_err(),
            "{candidate}"
        );
    }
    Ok(())
}

#[test]
fn a_handwritten_count_score_keeps_the_log_factorials() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let source = "k=external(cartpow(nonnegintegers,64))
        t=elementof(reals)
        inputs=(k,t)
        y=real.(k)
        outputs=sum(y .* t .- exp(t) .- loggamma.(y .+ 1.0))";
    let query = context.parse(source, None, None)?;
    let data = ["k".into()];
    let parts = context.prepare_likelihood(&query, &data)?;
    let options = EmitOptions::default();
    let prep = parts.preparation.compile(&options)?;
    let score = parts.score.compile(&options)?;
    assert!(prep.stablehlo.contains("chlo.lgamma"));
    assert!(!score.stablehlo.contains("tensor<64x"));

    // A promoted default gives no proof that replacement counts are nonnegative.
    let promoted = source.replace(
        "external(cartpow(nonnegintegers,64))",
        "[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]",
    );
    let query = context.parse(&promoted, None, None)?;
    assert!(context.prepare_likelihood(&query, &data).is_err());
    Ok(())
}

#[test]
fn signed_columns_cancel_before_rounding_the_totals() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let options = EmitOptions {
        dtype: flatppl_host::Dtype::F32,
        ..Default::default()
    };
    for (domain, expr, summaries) in [
        // At k=q=10^6 except q[64]+=1, both raw f32 totals round to
        // 64e6. Prepare the contrast and its infinite-coefficient sign.
        ("nonnegintegers", "real.(k) .* t .- real.(q) .* t", 2),
        // Independent slopes need a reference, shifted total and sign each.
        ("interval(-1e7,1e7)", "k .* t .- q .* u", 6),
        // At r=2 a point near log(2)/2 needs its centred residual.
        (
            "interval(0.0,2.0)",
            "q .* logdensityof.(Exponential(r),k)",
            3,
        ),
    ] {
        let query = context.parse(
            &format!(
                "k=external(cartpow({domain},64))
            q=external(cartpow({domain},64))
            t=elementof(reals)
            u=elementof(reals)
            r=elementof(interval(0.5,2.0))
            inputs=(k,q,t,u,r)
            outputs=sum({expr})"
            ),
            None,
            None,
        )?;
        let parts = context.prepare_likelihood(&query, &["k".into(), "q".into()])?;
        let prep = parts.preparation.compile(&options)?;
        let score = parts.score.compile(&options)?;
        assert!(
            matches!(prep.output,Schema::Tensor{shape,..} if shape == [summaries]),
            "{expr}"
        );
        assert!(!score.stablehlo.contains("tensor<64x"), "{expr}");
    }
    Ok(())
}
