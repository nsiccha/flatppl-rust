use flatppl_host::{BatchSpec, Context, Dtype, EmitOptions, Export, Schema, Target};

#[test]
fn fixed_count_vectors_keep_their_constant_density_terms() -> Result<(), Box<dyn std::error::Error>>
{
    let query = Context::default().parse(
        "p=elementof(cartpow(posreals,2))\ninputs=p\n\
         y=[sum([1,2,3]),sum([4,5,6])]\noutputs=logdensityof(Poisson.(p),y)",
        None,
        None,
    )?;
    let score = query.compile_prepared(&EmitOptions::default())?;
    assert!(score.preparation.is_none());
    assert!(!score.stablehlo.contains("chlo.lgamma"));
    Ok(())
}

#[test]
fn grouped_normal_scale_follows_the_scoring_target_in_inline_and_prepared_queries()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query = context.parse(
        "a=elementof(cartpow(reals,2))\ns=elementof(posreals)\ng=[1,2,1,2]\ninputs=(a,s)\noutputs=logdensityof(Normal.(a[g],s),[0.4,1.0,1.3,2.0])", None, None)?;
    let explicit = context.prepare_likelihood(&query, &[])?;
    for target in [Target::Cpu, Target::Gpu] {
        for dtype in [Dtype::F32, Dtype::F64] {
            let options = EmitOptions {
                dtype,
                target,
                ..Default::default()
            };
            for export in [
                query.compile(&options)?,
                query.compile_prepared(&options)?,
                explicit.score.compile(&options)?,
                explicit.score.compile_prepared(&options)?,
            ] {
                assert_eq!(
                    export.stablehlo.contains("stablehlo.compare GE,"),
                    matches!((dtype, target), (Dtype::F32, Target::Gpu))
                );
            }
        }
    }
    Ok(())
}

fn summary_count(preparation: &Export) -> usize {
    match &preparation.output {
        Schema::Tuple { items } => items.len(),
        Schema::Tensor { .. } => 1,
        _ => panic!("summaries must be tensors"),
    }
}

fn main_arguments(source: &str) -> usize {
    let entry = source
        .lines()
        .find(|line| line.contains("func.func @main("))
        .unwrap();
    entry.split_once(" -> ").unwrap().0.matches("%arg").count()
}

#[test]
fn authored_qr_prepares_only_the_projections_used_by_the_score()
-> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "t=[0.0,1.0,2.0,3.0,4.0,5.0]\nX=colstack([ones(6),t])\ny=[2.0,2.1,3.0,4.5,4.1,5.0]\n\
         a=qr(X)\nv=transpose(a.Q)*y\nr=sum((y-a.Q*v).^2)\nb=elementof(cartpow(reals,2))\n\
         inputs=b\noutputs=r+sum((v-a.R*b).^2)",
        None,
        None,
    )?;
    for dtype in [Dtype::F32, Dtype::F64] {
        let options = EmitOptions {
            dtype,
            ..Default::default()
        };
        let plain = query.compile(&options)?;
        let score = query.compile_prepared(&options)?;
        let setup = score.preparation.as_deref().expect("fixed QR preparation");
        assert!(plain.stablehlo.contains("tensor<6x2x"));
        assert!(setup.stablehlo.contains("tensor<6x2x"));
        assert_eq!(main_arguments(&setup.stablehlo), 0);
        assert_eq!(summary_count(setup), 3);
        assert_eq!(main_arguments(&score.stablehlo), 4);
        assert!(!score.stablehlo.contains("tensor<6x"));
    }
    Ok(())
}

#[test]
fn only_unconditional_fixed_reductions_cross_the_score_boundary()
-> Result<(), Box<dyn std::error::Error>> {
    let options = EmitOptions::default();
    for (signature, fixed) in [
        ("inputs=a\noutputs=a+maximum(x)", true),
        ("inputs=(a,x)\noutputs=a+maximum(x)", false),
        ("inputs=a\noutputs=ifelse(a>0.0,sum(log.(x)),a)", false),
        ("inputs=a\noutputs=(a,sum(log.(x)))[1]", false),
    ] {
        let query = Context::default().parse(
            &format!("x=[-1.0,2.0,3.0]\na=elementof(reals)\n{signature}"),
            None,
            None,
        )?;
        let score = query.compile_prepared(&options)?;
        assert_eq!(score.preparation.is_some(), fixed, "{signature}");
    }
    Ok(())
}

#[test]
fn fixed_qr_respects_promoted_inputs_and_conditional_execution()
-> Result<(), Box<dyn std::error::Error>> {
    let options = EmitOptions::default();
    for signature in [
        "inputs=(X,b)\noutputs=sum(qr(X).R*b)",
        "inputs=b\noutputs=ifelse(b[1]>0.0,sum(qr(X).R*b),0.0)",
    ] {
        let query = Context::default().parse(
            &format!("X=colstack([ones(4),[0.0,1.0,2.0,3.0]])\nb=elementof(cartpow(reals,2))\n{signature}"),
            None, None,
        )?;
        assert!(query.compile_prepared(&options)?.preparation.is_none());
    }
    Ok(())
}

#[test]
fn tuple_projections_and_static_shapes_do_not_prepare_unused_solves()
-> Result<(), Box<dyn std::error::Error>> {
    let options = EmitOptions::default();
    for output in [
        "(b, sum(R))[1]",
        "sizeof(B + R)",
        "lengthof(B*b + R*[1.0,2.0])",
    ] {
        let query = Context::default().parse(
            &format!(
                "A=rowstack([[1.0,1.0],[1.0,1.0]])\n\
                 R=qr(colstack([linsolve(A,[2.0,1.0]),[1.0,2.0]])).R\n\
                 b=elementof(cartpow(reals,2))\nB=elementof(cartpow(reals,[2,2]))\n\
                 inputs=(B,b)\noutputs={output}"
            ),
            None,
            None,
        )?;
        assert!(
            query.compile_prepared(&options)?.preparation.is_none(),
            "{output}"
        );
    }
    Ok(())
}

#[test]
fn fixed_regression_uses_fewer_qr_levels_in_double_precision()
-> Result<(), Box<dyn std::error::Error>> {
    let values = (0..257)
        .map(|i| format!("{}.0", i % 31))
        .collect::<Vec<_>>()
        .join(",");
    let source = format!(
        "x=[{values}]\ndata=record(x=x,y=x)\nX=colstack([ones(257),data.x])\n\
         beta=elementof(cartpow(reals,2))\nsigma=elementof(posreals)\n\
         inputs=(beta,sigma)\noutputs=logdensityof(Normal.(X*beta,sigma),data.y)"
    );
    let query = Context::default().parse(&source, None, None)?;
    let mut loops = Vec::new();
    for dtype in [Dtype::F32, Dtype::F64] {
        let options = EmitOptions {
            dtype,
            ..Default::default()
        };
        let setup = query.compile_prepared(&options)?.preparation.unwrap();
        loops.push(setup.stablehlo.matches("stablehlo.while").count());
    }
    assert!(loops[1] > 0 && loops[1] < loops[0]);
    Ok(())
}

#[test]
fn fixed_regression_runs_qr_and_checks_the_solve_in_preparation()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("flatppl-fixed-regression-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    std::fs::write(
        dir.join("X.json"),
        "[[1,0],[1,1],[1,-1],[1,2],[1,3],[1,-2]]",
    )?;
    std::fs::write(dir.join("y.json"), "[0.5,1.4,-0.1,2.8,3.1,-2.0]")?;
    let mut context = Context::default();
    let query = context.parse(
        "X=load_data(\"X.json\",cartpow(interval(-10,10),[6,2]))\n\
         y=load_data(\"y.json\",cartpow(interval(-10,10),6))\n\
         beta=elementof(cartpow(reals,2))\nsigma=elementof(posreals)\n\
         inputs=(beta,sigma)\nscore=logdensityof(Normal.(X*beta,sigma),y)\noutputs=score",
        None,
        dir.join("query.flatppl").to_str(),
    )?;
    for dtype in [Dtype::F32, Dtype::F64] {
        let options = EmitOptions {
            dtype,
            check_parameters: true,
            ..Default::default()
        };
        let ordinary = query.compile(&options)?;
        let score = query.compile_prepared(&options)?;
        let setup = score.preparation.as_deref().unwrap();
        assert!(ordinary.stablehlo.contains("stablehlo.while"));
        assert!(setup.stablehlo.contains("stablehlo.while"));
        assert!(!score.stablehlo.contains("stablehlo.while"));
        assert!(setup.inputs.is_empty());
        assert_eq!(main_arguments(&setup.stablehlo), 0);
        assert_eq!(main_arguments(&score.stablehlo), 2 + summary_count(setup));
        assert_eq!(
            serde_json::to_value(&score.inputs)?,
            serde_json::to_value(&ordinary.inputs)?
        );
        assert_eq!(score.output_names, ordinary.output_names);
        let solve = setup.runtime_status.as_ref().unwrap();
        assert!(solve.codes.contains(&4));
        assert_eq!(solve.index, summary_count(setup));
        assert_eq!(score.runtime_status.as_ref().unwrap().codes, [9]);
    }
    let disabled = EmitOptions {
        sufficient_statistics: false,
        ..Default::default()
    };
    assert_eq!(
        serde_json::to_value(query.compile_prepared(&disabled)?)?,
        serde_json::to_value(query.compile(&disabled)?)?,
    );
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn grouped_summaries_are_shared_while_a_promoted_input_remains_live()
-> Result<(), Box<dyn std::error::Error>> {
    let mut context = Context::default();
    let query = context.parse(
        "p=elementof(cartpow(reals,3))\ng=[2,1,2,3,2,1]\ny=[true,false,true,false,false,true]\n\
         prior_data=load_data(\"missing-fixed-data.json\",cartpow(interval(-10,10),6))\n\
         z=logdensityof(iid(Normal(0.0,1.0),6),prior_data)\nraw=z\ninputs=(p,raw)\n\
         lp=logdensityof(Bernoulli.(p[g]),y)+logdensityof(Normal(p[1],1.0),z)\noutputs=(lp,z)",
        None,
        Some("/model/query.flatppl"),
    )?;
    let options = EmitOptions::default();
    let scalar = query.compile_prepared(&options)?;
    let setup = scalar.preparation.as_deref().unwrap();
    let count = summary_count(setup);
    let mut batch = BatchSpec {
        shape: vec![4],
        input_axes: vec![vec![Some(0)], vec![None]],
    };
    batch
        .input_axes
        .extend(std::iter::repeat_n(vec![None], count));
    let score = query.compile_batched_prepared(&options, &batch)?;
    assert_eq!(
        score.preparation.as_ref().unwrap().stablehlo,
        setup.stablehlo
    );
    assert_eq!(main_arguments(&score.stablehlo), 2 + count);
    assert_eq!(
        score
            .inputs
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["p", "raw"]
    );
    assert_eq!(score.output_names, [Some("lp".into()), Some("z".into())]);
    batch.input_axes[2][0] = Some(0);
    assert!(query.compile_batched_prepared(&options, &batch).is_err());
    Ok(())
}

#[test]
fn promoted_observations_without_fixed_summaries_use_the_ordinary_export()
-> Result<(), Box<dyn std::error::Error>> {
    let query = Context::default().parse(
        "mu=elementof(reals)\ny=[1.0,2.0,4.0]\nalias=y\ninputs=(mu,alias)\n\
         outputs=logdensityof(iid(Normal(mu,1.0),3),y)",
        None,
        None,
    )?;
    let options = EmitOptions::default();
    let ordinary = serde_json::to_value(query.compile(&options)?)?;
    assert!(ordinary.get("preparation").is_none());
    assert_eq!(
        serde_json::to_value(query.compile_prepared(&options)?)?,
        ordinary
    );
    Ok(())
}

#[test]
fn a_missing_output_keeps_the_ordinary_compiler_diagnostic() {
    let query = Context::default()
        .parse("x=elementof(reals)\ninputs=x", None, None)
        .unwrap();
    let options = EmitOptions::default();
    let ordinary = query.compile(&options).err().unwrap();
    let prepared = query.compile_prepared(&options).err().unwrap();
    assert_eq!(
        serde_json::to_value(prepared).unwrap(),
        serde_json::to_value(ordinary).unwrap()
    );
}

#[test]
fn fixed_lags_and_centred_table_columns_use_prepared_regression()
-> Result<(), Box<dyn std::error::Error>> {
    let source = "x=[1.0,4.0,2.0,3.0,8.0,3.0,10.0,2.0,7.0]\n\
        data=table(record(values=x))\n\
        t=indicesof(zeros(7)) .+ 2\n\
        t0=indicesof0(zeros(7))\n\
        X=colstack([data.values[t .- 1],get0(data.values,t0)])\n\
        means=aggregate(mean,[.k],X[.i,.k])\n\
        centred=aggregate(sum,[.i,.k],X[.i,.k]-means[.k])\n\
        b=elementof(cartpow(reals,2))\ns=elementof(posreals)\n\
        inputs=(b,s)\noutputs=logdensityof(Normal.(centred*b,s),data.values[t])";
    for (inputs, fixed) in [("(b,s)", true), ("(b,s,x)", false), ("(b,s,t)", false)] {
        let q = Context::default().parse(&source.replace("(b,s)", inputs), None, None)?;
        let score = q.compile_prepared(&EmitOptions::default())?;
        assert_eq!(score.preparation.is_some(), fixed, "{inputs}");
        if let Some(setup) = score.preparation {
            assert!(setup.inputs.is_empty());
            assert_eq!(summary_count(&setup), 3);
        }
    }
    Ok(())
}

#[test]
fn centred_lines_require_aligned_intercept_and_slope_selectors()
-> Result<(), Box<dyn std::error::Error>> {
    let source = "a=elementof(cartpow(reals,5))\nb=elementof(cartpow(reals,5))\n\
        s=elementof(posreals)\ng=[5,2,2,2,2,2,2,2]\nh=[4,1,1,1,1,1,1,1]\n\
        x=[0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0]\n\
        y=[1.0,2.0,4.0,5.0,3.0,6.0,2.0,1.0]\n\
        inputs=(a,b,s)\noutputs=logdensityof(Normal.(a[g] .+ get0(b,h) .* x,s),y)";
    for (query, expected) in [
        (source.to_owned(), true),
        (source.replace("[4,1", "[1,4"), false),
        (source.replace("(a,b,s)", "(a,b,s,g)"), false),
    ] {
        let q = Context::default().parse(&query, None, None)?;
        let score = q.compile_prepared(&EmitOptions::default())?;
        assert_eq!(score.preparation.is_some(), expected, "{query}");
    }
    Ok(())
}
