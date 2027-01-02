use flatppl_host::{Context, DerivativeMode, EmitOptions};

/// The host lists every status code a program can report, so an adapter can
/// handle a parameter outside its value set (status 9) apart from other checks.
#[test]
fn a_program_lists_the_codes_its_status_can_report() -> Result<(), Box<dyn std::error::Error>> {
    let source = "sigma = elementof(reals)\nk = elementof(integers)\nw = elementof(cartpow(reals, 3))\n\
                  inputs = (sigma, k, w)\noutputs = logdensityof(Normal(0.0, sigma), get(w, k))\n";
    let query = Context::default().parse(source, None, None)?;
    let status = query
        .compile(&EmitOptions::default())?
        .runtime_status
        .expect("runtime status");
    assert_eq!(status.codes, [1, 9]);
    let source = "sigma = elementof(reals)\nx = elementof(reals)\n\
                  inputs = (sigma, x)\noutputs = logdensityof(Normal(0.0, sigma), x)\n";
    let query = Context::default().parse(source, None, None)?;
    let status = query
        .compile(&EmitOptions::default())?
        .runtime_status
        .expect("runtime status");
    assert_eq!(status.codes, [9]);
    Ok(())
}

#[test]
fn mapped_measure_gradients_keep_the_mass_check() {
    for (law, output) in [
        (
            "w = elementof(reals)\n\
             m ~ normalize(superpose(weighted(w, Normal(0.0, 1.0)), weighted(1.0, Normal(1.0, 1.0))))\n\
             K = kernelof(m, w = w)",
            "logdensityof(K.(p), [0.7, 0.2, -0.4])",
        ),
        (
            "w = elementof(reals)\n\
             m ~ normalize(superpose(weighted(w, Normal(0.0, 1.0)), Normal(1.0, 1.0)))\n\
             K = kernelof(m, w = w)",
            "logdensityof(K.(p), [0.7, 0.2, -0.4])",
        ),
        (
            "f = w -> totalmass(truncate(iid(Normal(0.0, w), 2), ordered(2)))",
            "sum(f.(p))",
        ),
    ] {
        let source =
            format!("{law}\np = elementof(cartpow(reals, 3))\ninputs = p\noutputs = {output}\n");
        let query = Context::default().parse(&source, None, None).unwrap();
        for steps in [vec![], vec![(DerivativeMode::Gradient, vec!["p".into()])]] {
            let score = query
                .compile_source(&EmitOptions::default(), None, true, &steps)
                .unwrap();
            assert_eq!(
                score.runtime_status.map(|s| s.codes),
                Some(vec![9]),
                "{output}: {steps:?}"
            );
        }
    }
}

#[test]
fn mapped_categorical_derivative_checks_the_whole_simplex() {
    let source = "
        x = elementof(cartpow(reals, 2))
        y = elementof(cartpow(reals, 2))
        law(a, b) = Categorical([a, b])
        inputs = (x, y)
        outputs = logdensityof(law.(x, y), [1, 1])
    ";
    let query = Context::default().parse(source, None, None).unwrap();
    let options = EmitOptions::default();
    for steps in [vec![], vec![(DerivativeMode::Gradient, vec!["x".into()])]] {
        let score = query.compile_source(&options, None, true, &steps).unwrap();
        assert_eq!(score.runtime_status.unwrap().codes, [9]);
    }
}
