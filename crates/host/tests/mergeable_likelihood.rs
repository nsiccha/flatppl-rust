use flatppl_host::{Context, DerivativeMode, EmitOptions, Schema};

#[test]
fn partition_sizes_share_one_combiner_and_score() -> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let options = EmitOptions::default();
    for (law, domain) in [
        ("Normal(a,b)", "reals"),
        ("LogNormal(a,b)", "reals"),
        ("Poisson(b)", "integers"),
        ("Gamma(a,b)", "reals"),
        ("Beta(a,b)", "interval(0.01,0.99)"),
        ("Exponential(b)", "reals"),
        ("Uniform(interval(a,b))", "reals"),
        ("Bernoulli(a)", "booleans"),
        ("Bernoulli(a)", "integers"),
        ("Binomial(5,a)", "integers"),
        ("Geometric(a)", "nonnegintegers"),
    ] {
        let mut baseline = None;
        for n in [1, 7] {
            let source = format!(
                "a=elementof(unitinterval)\nb=elementof(posreals)\n\
                 y=external(cartpow({domain},{n}))\ninputs=(a,b,y)\n\
                 outputs=logdensityof(iid({law},{n}),y)+logdensityof(Normal(0.0,2.0),a)"
            );
            let query = context.parse(&source, None, None)?;
            let plan = context.prepare_mergeable_likelihood(&query, &["y".into()])?;
            let prep = plan.preparation.compile(&options)?;
            let combine = plan.combine.compile(&options)?;
            let score = plan.score.compile_source(
                &options,
                None,
                false,
                &[(DerivativeMode::Gradient, vec!["a".into(), "b".into()])],
            )?;
            assert_eq!(prep.inputs.len(), 1);
            assert!(matches!(&prep.inputs[0].value, Schema::Tensor { shape, .. } if shape == &[n]));
            assert_eq!(combine.inputs.len(), 2 * plan.summaries.len());
            assert_eq!(
                serde_json::to_value(&prep.output)?,
                serde_json::to_value(&combine.output)?
            );
            assert_eq!(score.inputs.len(), 2 + plan.summaries.len());
            let programs = (combine.stablehlo, score.stablehlo);
            if let Some(first) = &baseline {
                assert_eq!(first, &programs, "{law}");
            }
            baseline = Some(programs);
        }
    }
    Ok(())
}

#[test]
fn selected_rows_cannot_escape_or_depend_on_partition_boundaries() {
    let mut context = Context::default();
    for output in [
        "(lp,y)",
        "lp + sum(y)",
        "lp + logdensityof(iid(Normal(a,1.0),7),y .- mean(y))",
    ] {
        let source = format!(
            "a=elementof(reals)\ny=external(cartpow(reals,7))\ninputs=(a,y)\n\
             lp=logdensityof(iid(Normal(a,1.0),7),y)\noutputs={output}"
        );
        let query = context.parse(&source, None, None).unwrap();
        assert!(
            context
                .prepare_mergeable_likelihood(&query, &["y".into()])
                .is_err()
        );
    }
}

#[test]
fn an_extra_broadcast_axis_cannot_change_the_chunk_size() {
    let mut context = Context::default();
    let src = "y=external(cartpow(reals,1))
a=1.0
inputs=y
outputs=sum(broadcast((v,z) -> builtin_logdensityof(Normal,record(mu=a,sigma=1.0),v),y,[1,2,3]))";
    let query = context.parse(src, None, None).unwrap();
    assert!(
        context
            .prepare_mergeable_likelihood(&query, &["y".into()])
            .is_err()
    );
}
