use flatppl_host::{BatchSpec, Context, Dtype, EmitOptions};

#[test]
fn repeated_predictors_prepare_without_runtime_observations()
-> Result<(), Box<dyn std::error::Error>> {
    for (family, link, support, features) in [
        (
            "Bernoulli",
            "invlogit",
            "booleans",
            "[-1.0,-1.0,0.0,0.0,1.0,1.0]",
        ),
        ("Poisson", "exp", "nonnegintegers", "[-1,-1,0,0,1,1]"),
        (
            "Bernoulli",
            "invlogit",
            "booleans",
            "[2.0,2.0,2.0,2.0,2.0,2.0]",
        ),
    ] {
        let mut context = Context::default();
        let query=context.parse(&format!("a=elementof(reals)\nb=elementof(reals)\nx={features}\ny=external(cartpow({support},6))\ninputs=(a,b,y)\noutputs=logdensityof({family}.({link}.(a .+ b .* x)),y)"),None,None)?;
        let prepared = context.prepare_likelihood(&query, &["y".into()])?;
        assert!(!prepared.summaries.is_empty());
        for dtype in [Dtype::F32, Dtype::F64] {
            let options = EmitOptions {
                dtype,
                ..Default::default()
            };
            prepared.preparation.compile(&options)?;
            let score = prepared.score.compile(&options)?;
            assert!(!score.inputs.iter().any(|field| field.name == "y"));
        }
    }
    Ok(())
}

#[test]
fn promoted_predictor_columns_keep_their_runtime_values() -> Result<(), Box<dyn std::error::Error>>
{
    let mut context = Context::default();
    let query=context.parse("a=elementof(reals)\nb=elementof(reals)\nx=[-1.0,-1.0,0.0,0.0,1.0,1.0]\ny=external(cartpow(booleans,6))\ninputs=(a,b,x,y)\noutputs=logdensityof(Bernoulli.(invlogit.(a .+ b .* x)),y)",None,None)?;
    assert!(
        context
            .prepare_likelihood(&query, &["x".into(), "y".into()])
            .is_err()
    );
    assert_eq!(
        query.compile(&EmitOptions::default())?.stablehlo,
        query
            .compile(&EmitOptions {
                sufficient_statistics: false,
                ..Default::default()
            })?
            .stablehlo
    );
    Ok(())
}

#[test]
fn prepared_binary_groups_keep_logits_across_host_batches() -> Result<(), Box<dyn std::error::Error>>
{
    let mut context = Context::default();
    for (group, support) in [
        ("Bernoulli.(p)", "booleans"),
        ("Binomial.([5,5,5,5,5,5],p)", "nonnegintegers"),
    ] {
        let source = format!(
            "a=elementof(reals)\nx=[-1.0,-1.0,0.0,0.0,1.0,1.0]\n\
            p=invlogit.(a .+ x)\ny=external(cartpow({support},6))\n\
            inputs=(a,y)\noutputs=logdensityof({group},y)"
        );
        let query = context.parse(&source, None, None)?;
        let prepared = context.prepare_likelihood(&query, &["y".into()])?;
        assert!(!prepared.summaries.is_empty());
        let options = EmitOptions::default();
        let scalar = prepared.score.compile(&options)?;
        let axes = scalar
            .inputs
            .iter()
            .map(|f| vec![(f.name == "a").then_some(0)])
            .collect();
        let batch = prepared.score.compile_batched(
            &options,
            &BatchSpec {
                shape: vec![4],
                input_axes: axes,
            },
        )?;
        for export in [scalar, batch] {
            assert!(
                !export.stablehlo.contains("stablehlo.log "),
                "{}",
                export.stablehlo
            );
        }
    }
    Ok(())
}

#[test]
fn fixed_group_predictors_prepare_with_both_index_origins() -> Result<(), Box<dyn std::error::Error>>
{
    for predictor in [
        "a[[1,1,2,2,3,3]]",
        "get0(a,[0,0,1,1,2,2])",
        "get.([a],[1,1,2,2,3,3])",
    ] {
        let mut context = Context::default();
        let query=context.parse(&format!("a=elementof(cartpow(reals,3))\nb=elementof(reals)\nx=[-1,-1,0,0,1,1]\ny=external(cartpow(booleans,6))\ninputs=(a,b,y)\noutputs=logdensityof(Bernoulli.(invlogit.({predictor} .+ b .* x)),y)"),None,None)?;
        let prepared = context.prepare_likelihood(&query, &["y".into()])?;
        assert!(!prepared.summaries.is_empty());
        prepared.score.compile(&EmitOptions::default())?;
    }
    Ok(())
}

#[test]
fn unsupported_predictors_leave_the_original_score_unchanged()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query=context.parse("a=elementof(reals)\nb=elementof(reals)\nx=[1.0,1.0,2.0,2.0,3.0,3.0]\ny=[0.1,0.1,1.0,2.0,3.0,4.0]\ninputs=(a,b)\noutputs=logdensityof(StudentT.(a .+ b .* x),y)",None,None)?;
    assert_eq!(
        query.compile(&EmitOptions::default())?.stablehlo,
        query
            .compile(&EmitOptions {
                sufficient_statistics: false,
                ..Default::default()
            })?
            .stablehlo
    );
    Ok(())
}

#[test]
fn fixed_normal_design_groups_repeated_instrument_calibrations()
-> Result<(), Box<dyn std::error::Error>> {
    use flatppl_host::ReductionOutcome;

    let calibrations = |repeats: usize, last_label: usize, inputs: &str| {
        let labels = (0..65 * repeats)
            .map(|row| {
                if row % 13 == 12 {
                    last_label
                } else {
                    row % 13 + 1
                }
                .to_string()
            })
            .collect::<Vec<_>>()
            .join(",");
        let settings = (0..65 * repeats)
            .map(|row| ["-1.5", "-0.5", "0.0", "0.5", "1.5"][row / 13 % 5])
            .collect::<Vec<_>>()
            .join(",");
        let readings = (0..65 * repeats)
            .map(|row| format!("{}.25", row % 7))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "a=elementof(cartpow(reals,13))\nb=elementof(reals)\ns=elementof(posreals)\n\
                 calibration=record(instrument=[{labels}],setting=[{settings}])\n\
                 readings=[{readings}]\ninputs=({inputs})\n\
                 mean=a[calibration.instrument] .+ b .* calibration.setting\n\
                 outputs=logdensityof(Normal.(mean,s),readings)"
        )
    };
    let mut context = Context::default();
    for (repeats, last, inputs, expected) in [
        (4, 13, "a,b,s", true),
        (2, 13, "a,b,s", false),
        (4, 14, "a,b,s", false),
        (4, 13, "a,b,s,calibration", false),
    ] {
        let query = context.parse(&calibrations(repeats, last, inputs), None, None)?;
        let report = context.analyze_query(&query, &[], false, true)?;
        let partition =
            report
                .reductions
                .decisions
                .iter()
                .find_map(|decision| match &decision.outcome {
                    ReductionOutcome::Reduced {
                        rule: "repeated predictor rows",
                        partition,
                    } => partition.as_ref(),
                    _ => None,
                });
        assert_eq!(
            partition.map(|p| (p.observations, p.groups, p.singletons)),
            expected.then_some((260, 65, 0))
        );
    }
    let query = context.parse(&calibrations(4, 13, "a,b,s,readings"), None, None)?;
    let report = context.analyze_query(&query, &["readings".into()], true, true)?;
    assert!(report.preparation_refusal.is_some());
    Ok(())
}

#[test]
fn affine_fixed_record_uses_regression_statistics() -> Result<(), Box<dyn std::error::Error>> {
    let path =
        std::env::temp_dir().join(format!("flatppl-repeated-qr-{}.json", std::process::id()));
    std::fs::write(&path, r#"{"x":[0,1,0,1,0,1],"y":[1,2,1.5,2.5,0.5,3]}"#)?;
    let data = format!("load_data({path:?},cartprod(x=cartpow(reals,6),y=cartpow(reals,6)))");
    let mut context = Context::default();
    let query = context.parse(
        &format!(
            "a=elementof(reals)\nb=elementof(reals)\ns=elementof(posreals)\ndata={data}\n\
         inputs=(a,b,s)\noutputs=logdensityof(Normal.(a .+ b .* data.x,s),data.y)"
        ),
        None,
        None,
    )?;
    let report = context.analyze_query(&query, &[], true, true)?;
    assert!(report.reductions.decisions.iter().any(|decision| matches!(
        decision.outcome,
        flatppl_host::ReductionOutcome::Reduced {
            rule: "regression statistics",
            ..
        }
    )));
    let score = query.compile_prepared(&EmitOptions {
        dtype: Dtype::F32,
        ..Default::default()
    })?;
    let preparation = score.preparation.expect("fixed two-column QR preparation");
    assert!(
        matches!(preparation.output, flatppl_host::Schema::Tuple { items }
        if items.iter().any(|item| matches!(item, flatppl_host::Schema::Tensor { shape, .. }
            if shape == &[3, 3])))
    );
    for (mean, preparing) in [
        ("a .+ b .* x", true),
        ("exp.(a .+ b .* data.x)", false),
        ("(a .+ b .* data.x) .* (b .+ a .* data.x)", false),
    ] {
        let source = format!(
            "a=elementof(reals)\nb=elementof(reals)\ns=elementof(posreals)\n\
             x=[0.0,1.0,0.0,1.0,0.0,1.0]\ndata={data}\ny=[1.0,2.0,1.5,2.5,0.5,3.0]\n\
             inputs=(a,b,s)\noutputs=logdensityof(Normal.({mean},s),y)"
        );
        let query = context.parse(&source, None, None)?;
        let report = context.analyze_query(&query, &[], preparing, true)?;
        assert!(report.reductions.decisions.iter().any(|decision| matches!(
            decision.outcome,
            flatppl_host::ReductionOutcome::Reduced {
                rule: "repeated predictor rows",
                ..
            }
        )));
    }
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
fn nonlinear_gaussian_groups_must_compress_the_observations()
-> Result<(), Box<dyn std::error::Error>> {
    for (x, expected) in [
        ("[1.0,1.0,2.0,2.0,3.0,3.0]", true),
        ("[1.0,1.0,2.0,2.0,3.0,4.0]", false),
    ] {
        let query = Context::default().parse(
            &format!(
                "b=elementof(reals)\ns=elementof(posreals)\n\
            obs=table(x={x},y=[1.0,2.0,1.0,2.0,1.0,2.0])\n\
            inputs=(b,s)\noutputs=logdensityof(Normal.(exp.(b .* obs.x),s),obs.y)"
            ),
            None,
            None,
        )?;
        assert_eq!(
            query
                .compile_prepared(&EmitOptions::default())?
                .preparation
                .is_some(),
            expected
        );
    }
    Ok(())
}
