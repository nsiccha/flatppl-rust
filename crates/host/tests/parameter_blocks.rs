use flatppl_host::{Context, EmitOptions};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn shared_covariance_stays_in_the_slow_block() -> Result {
    let mut context = Context::default();
    let query = context.parse(
        "K=external(cartpow(reals,[13,13]))
noise=elementof(posreals)
u=elementof(cartpow(reals,13))
v=elementof(cartpow(reals,13))
y=external(cartpow(reals,13))
C=K + noise * eye(13)
inputs=(K,noise,y,u,v)
outputs=logdensityof(MvNormal(u,C),y)+logdensityof(MvNormal(v,C),y)",
        None,
        None,
    )?;
    let names = ["K".into(), "noise".into()];
    assert!(context.prepare_likelihood(&query, &names[..1]).is_err());
    let parts = context.prepare_likelihood(&query, &names)?;
    let options = EmitOptions::default();
    let prep = parts.preparation.compile(&options)?;
    let score = parts.score.compile(&options)?;
    assert_eq!(
        prep.stablehlo.matches("stablehlo.cholesky").count(),
        1,
        "{}",
        prep.stablehlo
    );
    assert_eq!(parts.summaries.len(), 2, "{}", parts.preparation.source());
    assert!(!score.stablehlo.contains("stablehlo.cholesky"));
    assert_eq!(
        parts.score.source().matches("solve_triangular").count(),
        2,
        "{}",
        parts.score.source()
    );
    assert!(
        !score
            .inputs
            .iter()
            .any(|f| f.name == "K" || f.name == "noise")
    );
    Ok(())
}

#[test]
fn explicit_cholesky_uses_only_the_named_parameters() -> Result {
    let mut context = Context::default();
    let query = context.parse(
        "K=external(cartpow(reals,[13,13]))
s=elementof(posreals)
x=elementof(cartpow(reals,13))
L=lower_cholesky(K + s * eye(13))
inputs=(K,s,x)
outputs=sum(L*x)",
        None,
        None,
    )?;
    let names = ["K".into(), "s".into()];
    assert!(context.prepare_likelihood(&query, &names[..1]).is_err());
    let parts = context.prepare_likelihood(&query, &names)?;
    let options = EmitOptions::default();
    assert!(
        parts
            .preparation
            .compile(&options)?
            .stablehlo
            .contains("stablehlo.cholesky")
    );
    assert!(
        !parts
            .score
            .compile(&options)?
            .stablehlo
            .contains("stablehlo.cholesky")
    );
    Ok(())
}

#[test]
fn guarded_factorizations_stay_in_the_score() -> Result {
    let mut context = Context::default();
    let m = context.parse(
        "K=external(cartpow(reals,[13,13]))
x=elementof(cartpow(reals,13))
y=external(cartpow(reals,13))
inputs=(K,x,y)
outputs=ifelse(x[1]>0.0,logdensityof(MvNormal(x,K),y),0.0)",
        None,
        None,
    )?;
    assert!(context.prepare_likelihood(&m, &["K".into()]).is_err());
    Ok(())
}

#[test]
fn shared_matrix_work_feeds_a_live_likelihood() -> Result {
    let mut context = Context::default();
    for rhs in ["K * K", "la.solve_triangular(K, K, true, false)"] {
        let q = context.parse(
            &format!(
                "la=standard_module(\"ext-linear-algebra\",\"0.1\")
K=external(cartpow(reals,[13,13]))
x=elementof(cartpow(reals,13))
y=external(cartpow(reals,13))
inputs=(K,x,y)
outputs=sum(({rhs})*x)+sum(y)"
            ),
            None,
            None,
        )?;
        let split = context.prepare_likelihood(&q, &["K".into()])?;
        split.preparation.compile(&EmitOptions::default())?;
        let score = split.score.compile(&EmitOptions::default())?;
        assert!(!score.inputs.iter().any(|f| f.name == "K"), "{rhs}");
    }
    Ok(())
}

#[test]
fn identical_transforms_share_a_summary_across_different_terms() -> Result {
    let mut context = Context::default();
    for (second, expected) in [("x", 1), ("y", 2)] {
        let q = context.parse(
            &format!(
                "x=external(cartpow(reals,40))
y=external(cartpow(reals,40))
a=elementof(reals)
b=elementof(reals)
inputs=(x,y,a,b)
outputs=a * logsumexp(abs.(x)) + b * logsumexp(abs.({second}))"
            ),
            None,
            None,
        )?;
        let split = context.prepare_likelihood_with_options(
            &q,
            &["x".into(), "y".into()],
            &flatppl_host::PreparationOptions {
                pack_summaries: false,
            },
        )?;
        assert_eq!(
            split.summaries.len(),
            expected,
            "{}",
            split.preparation.source()
        );
        split.preparation.compile(&EmitOptions::default())?;
        split.score.compile(&EmitOptions::default())?;
    }
    Ok(())
}

#[test]
fn separate_covariance_expressions_share_their_checked_factor() -> Result {
    let mut context = Context::default();
    let q = context.parse(
        "K=external(cartpow(reals,[13,13]))
s=elementof(posreals)
u=elementof(cartpow(reals,13))
v=elementof(cartpow(reals,13))
y=external(cartpow(reals,13))
inputs=(K,s,y,u,v)
outputs=logdensityof(MvNormal(u,K + s * eye(13)), y) + logdensityof(MvNormal(v,K + s * eye(13)),y)",
        None,
        None,
    )?;
    let split = context.prepare_likelihood(&q, &["K".into(), "s".into()])?;
    assert_eq!(split.summaries.len(), 2, "{}", split.preparation.source());
    Ok(())
}
