use flatppl_host::{Context, DerivativeMode, Dtype, EmitOptions};

#[test]
fn poisson_exposure_uses_a_scalar_score_and_source_derivative()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    for rate in [
        "t .* x",
        "x .* t",
        "t .* exp(x)",
        "exp.(log.(t) .+ x)",
        "exp.(x .+ log.(t))",
    ] {
        let source = format!(
            "x=elementof(nonnegreals)\nt=external(cartpow(interval(0.5,4),300))\n\
            y=external(cartpow(integers,300))\ninputs=(x,t,y)\noutputs=logdensityof(Poisson.({rate}),y)"
        );
        let query = context.parse(&source, None, None)?;
        let data = ["t".into(), "y".into()];
        assert!(context.prepare_likelihood(&query, &data[1..]).is_err());
        let parts = context.prepare_likelihood(&query, &data)?;
        for dtype in [Dtype::F32, Dtype::F64] {
            let options = EmitOptions {
                dtype,
                ..Default::default()
            };
            let prep = parts.preparation.compile(&options)?;
            assert_eq!(prep.inputs.len(), 2);
            let score = parts.score.compile_source(
                &options,
                None,
                true,
                &[(DerivativeMode::Gradient, vec!["x".into()])],
            )?;
            assert_eq!(score.inputs[0].name, "x");
            assert!(!score.stablehlo.contains("tensor<300x"), "{rate}");
        }
    }
    Ok(())
}

#[test]
fn poisson_exposure_requires_safe_exposure_totals_and_an_invariant_rate() {
    let mut context = Context::default();
    for (x, t) in [
        ("nonnegreals", "interval(-1,4)"),
        ("nonnegreals", "interval(1,1e38)"),
        ("cartpow(nonnegreals,16)", "interval(1,4)"),
    ] {
        let source = format!(
            "x=elementof({x})\nt=external(cartpow({t},16))\ny=external(cartpow(integers,16))\ninputs=(x,t,y)\noutputs=logdensityof(Poisson.(x .* t),y)"
        );
        let query = context.parse(&source, None, None).unwrap();
        assert!(
            context
                .prepare_likelihood(&query, &["t".into(), "y".into()])
                .is_err()
        );
    }
}

#[test]
fn fixed_poisson_exposures_need_no_live_rows() -> Result<(), Box<dyn std::error::Error>> {
    let source = "x=elementof(nonnegreals)\nt=[0.0,0.5,2.0,1.0,2.0,0.5,1.0]\n\
                  y=[0,0,1,1,1,0,0]\ninputs=x\noutputs=logdensityof(Poisson.(t .* x),y)";
    let mut context = Context::default();
    for data in [
        source.to_owned(),
        source.replace("0.0,0.5,2.0,1.0,2.0,0.5,1.0", "0,1,2,3,4,5,6"),
    ] {
        let query = context.parse(&data, None, None)?;
        let score = query.compile_source(
            &EmitOptions::default(),
            None,
            true,
            &[(DerivativeMode::Gradient, vec!["x".into()])],
        )?;
        assert!(score.preparation.is_some());
        assert!(!score.stablehlo.contains("tensor<7x"));
        assert!(!score.stablehlo.contains("stablehlo.reduce("));
    }
    let live = context.parse(&source.replace("inputs=x", "inputs=(x,t)"), None, None)?;
    assert!(context.prepare_likelihood(&live, &[]).is_err());
    Ok(())
}
