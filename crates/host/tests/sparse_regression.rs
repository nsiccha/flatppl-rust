use flatppl_host::{Context, DerivativeMode, Dtype, EmitOptions, ReductionOutcome};

#[test]
fn crossed_effects_use_only_occupied_cells() -> Result<(), Box<dyn std::error::Error>> {
    let source = "a=elementof(cartpow(reals,101))\nb=elementof(cartpow(reals,100))\n\
        g=[101,1,1,1,1,101,1,1,101,1,1,1]\nh=[0,0,0,0,0,99,0,0,0,0,0,0]\n\
        y=[1.0,2.0,4.0,5.0,3.0,6.0,2.0,1.0,0.5,2.0,0.0,3.0]\n\
        inputs=(a,b)\noutputs=logdensityof(Normal.(a[g] .+ get0(b,h),1.0),y)";
    let mut context = Context::default();
    let query = context.parse(source, None, None)?;
    let report = context.analyze_query(&query, &[], true, true)?;
    let cells = report
        .reductions
        .decisions
        .iter()
        .find_map(|d| match &d.outcome {
            ReductionOutcome::Reduced {
                partition: Some(p),
                rule: "sparse grouped Gaussian regression",
            } => Some((p.observations, p.groups, p.singletons)),
            _ => None,
        });
    assert_eq!(cells, Some((12, 3, 1)));
    let export = query.compile_source(
        &EmitOptions::default(),
        None,
        true,
        &[(DerivativeMode::Gradient, vec!["a".into(), "b".into()])],
    )?;
    assert!(!export.stablehlo.contains("tensor<12x"));
    Ok(())
}

#[test]
fn runtime_groups_prepare_multiple_slopes_and_validate_each_selector()
-> Result<(), Box<dyn std::error::Error>> {
    let source = "a=elementof(cartpow(reals,3))\nb=elementof(cartpow(reals,2))\n\
        c=elementof(cartpow(reals,3))\nd=elementof(reals)\ns=elementof(posreals)\n\
        g=external(cartpow(integers,512))\nh=external(cartpow(integers,512))\n\
        x=external(cartpow(reals,512))\nz=external(cartpow(reals,512))\ny=external(cartpow(reals,512))\n\
        inputs=(a,b,c,d,s,g,h,x,z,y)\n\
        outputs=logdensityof(Normal.(a[g] .+ get0(b,h) .+ c[g] .* x .+ d .* z,s),y)";
    let mut context = Context::default();
    let query = context.parse(source, None, None)?;
    let data = ["g", "h", "x", "z", "y"].map(String::from);
    assert!(context.prepare_likelihood(&query, &data[1..]).is_err());
    // Selecting the first component must not validate the unused group's indices.
    for (open, close) in [("(d,", ")[1]"), ("(live=d, unused=", ").live")] {
        let projected = source.replace("outputs=", &format!("outputs={open}")) + close;
        let projected = context.parse(&projected, None, None)?;
        assert!(context.prepare_likelihood(&projected, &data).is_err());
    }
    let mixed =
        source.replace("outputs=", "outputs=(logdensityof(iid(Normal(d,s),512),y),") + ")[1]";
    let mixed = context.parse(&mixed, None, None)?;
    let live = context.prepare_likelihood(&mixed, &data)?;
    assert!(
        live.preparation
            .compile(&EmitOptions::default())?
            .runtime_status
            .is_none()
    );
    live.score.compile(&EmitOptions::default())?;
    let prepared = context.prepare_likelihood(&query, &data)?;
    for dtype in [Dtype::F32, Dtype::F64] {
        let options = EmitOptions {
            dtype,
            ..Default::default()
        };
        let prep = prepared.preparation.compile(&options)?;
        assert_eq!(prep.runtime_status.unwrap().codes, [1]);
        let score = prepared.score.compile_source(
            &options,
            None,
            false,
            &[(
                DerivativeMode::Gradient,
                ["a", "b", "c", "d", "s"].map(String::from).to_vec(),
            )],
        )?;
        assert_eq!(score.runtime_status.unwrap().codes, [9]);
        assert!(!score.stablehlo.contains("tensor<512x"));
        assert!(!score.inputs.iter().any(|f| data.contains(&f.name)));
    }
    Ok(())
}

#[test]
fn shared_matrix_and_varying_slopes_leave_no_live_rows() -> Result<(), Box<dyn std::error::Error>> {
    let source = "a=elementof(cartpow(reals,5))\nb=elementof(cartpow(reals,5))\n\
        d=elementof(cartpow(reals,2))\ng=external(cartpow(integers,256))\n\
        X=external(cartpow(reals,[256,2]))\nx=external(cartpow(reals,256))\ny=external(cartpow(reals,256))\n\
        inputs=(a,b,d,g,X,x,y)\n\
        outputs=logdensityof(Normal.(X*d .+ a[g] .* x .- b[g] .* X[all,2],1.0),y)";
    let mut context = Context::default();
    let data = ["g", "X", "x", "y"].map(String::from);
    let query = context.parse(source, None, None)?;
    let parts = context.prepare_likelihood(&query, &data)?;
    let options = EmitOptions::default();
    let prep = parts.preparation.compile(&options)?;
    assert!(!prep.stablehlo.contains("tensor<256x5x"));
    let score = parts.score.compile_source(
        &options,
        None,
        false,
        &[(
            DerivativeMode::Gradient,
            ["a", "b", "d"].map(String::from).to_vec(),
        )],
    )?;
    assert!(!score.stablehlo.contains("tensor<256x"));
    let wide = context.parse(&source.replace("reals,5", "reals,256"), None, None)?;
    assert!(context.prepare_likelihood(&wide, &data).is_err());
    Ok(())
}
