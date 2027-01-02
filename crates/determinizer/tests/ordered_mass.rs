mod common;
use common::{call_arg, determinize, pir_binding, pir_head, renumber_points, strip_meta};

fn lower(source: &str) -> String {
    let mut m = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut m);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let out = determinize(&m).unwrap_or_else(|e| panic!("{e:?}\n{}", flatppl_flatpir::write(&m)));
    flatppl_determinizer::is_flatpdl(&out).unwrap();
    strip_meta(&flatppl_flatpir::write(&out))
}

#[test]
fn ordered_mass_and_score_use_reciprocal_permutation_factors() {
    for n in [1, 3, 7] {
        let pir = lower(&format!(
            "k = {n}\nlaw = Exponential(1.0)\ns = ordered(k)\nsource_law = iid(law, k)\n\
             q = truncate(source_law, s)\nx = external(cartpow(reals, k))\n\
             raw = logdensityof(q, x)\nlp = logdensityof(normalize(q), x)\nz = totalmass(q)"
        ));
        let rhs = |name| call_arg(&pir_binding(&pir, name), "%bind", 1);
        let raw = rhs("raw");
        assert_eq!(
            call_arg(&raw, "ifelse", 0),
            "(in (%ref self x) (%ref self s))"
        );
        assert_eq!(call_arg(&raw, "ifelse", 2), "(neg inf)");
        let inside = call_arg(&raw, "ifelse", 1);
        assert_eq!(pir_head(&inside), "sum");
        assert!(
            inside.contains("(builtin_logdensityof Exponential "),
            "{inside}"
        );
        let rate: f64 = call_arg(&inside, "%field rate", 0).parse().unwrap();
        let score = rhs("lp");
        assert_eq!(pir_head(&score), "add");
        assert_eq!(
            renumber_points(&call_arg(&score, "add", 0)),
            renumber_points(&raw)
        );
        let correction = call_arg(&score, "add", 1);
        assert_eq!(rhs("z"), format!("(exp (neg {correction}))"));

        // Evaluate the emitted loggamma at its integer argument by recurrence.
        assert_eq!(pir_head(&correction), "loggamma");
        let arg: f64 = call_arg(&correction, "loggamma", 0).parse().unwrap();
        assert_eq!(arg.fract(), 0.0);
        let log_factor: f64 = (1..arg as u32).map(|k| f64::from(k).ln()).sum();
        let mass = (-log_factor).exp();
        let factorial: u32 = (1..=n).product();
        let expected = 1.0 / f64::from(factorial);
        let relative_error = 2.0 * arg * f64::EPSILON;
        assert!((mass - expected).abs() <= relative_error * expected);

        // At x_i = i/10 the gate admits every point. The iid rate-one
        // density has log equal to minus the triangular number divided by ten.
        let raw_score: f64 = (1..=n)
            .map(|i| rate.ln() - rate * (f64::from(i) / 10.0))
            .sum();
        let raw_expected = -f64::from(n * (n + 1)) / 20.0;
        let normalized_expected = raw_expected + f64::from(factorial).ln();
        assert!((raw_score - raw_expected).abs() <= relative_error * raw_expected.abs());
        assert!(
            (raw_score + log_factor - normalized_expected).abs()
                <= relative_error * normalized_expected.abs()
        );
    }
}

#[test]
fn ordered_mass_accepts_invertible_location_scale_maps() {
    for (set, scale) in [
        ("posreals", "-2.0"),
        ("posreals", "exp(-1000.0)"),
        ("posreals", "sc"),
        ("interval(0.5, 2.0)", "sc"),
        ("interval(-2.0,-0.5)", "sc"),
        ("reals", "softplus(sc)"),
        ("posreals", "sc^2"),
    ] {
        let pir = lower(&format!(
            "sc = elementof({set})\nd = locscale(Normal(0.0, 1.0), 2.0, {scale})\n\
             z = totalmass(truncate(iid(d, 3), ordered(3)))"
        ));
        assert!(pir.contains("(loggamma 4.0)"), "{pir}");
    }
}

#[test]
fn collapsed_laws_have_zero_mass_in_strict_order() {
    let point = lower("z = totalmass(truncate(iid(Dirac(1.0),3),ordered(3)))");
    assert_eq!(call_arg(&pir_binding(&point, "z"), "%bind", 1), "0.0");
    for scale in ["0.0", "sin(0.0)"] {
        let law = format!("iid(locscale(Normal(0.0, 1.0), 2.0, {scale}), 3)");
        let pir = lower(&format!("z = totalmass(truncate({law}, ordered(3)))"));
        let z = call_arg(&pir_binding(&pir, "z"), "%bind", 1);
        let correction = call_arg(&call_arg(&z, "exp", 0), "neg", 0);
        let valid = if pir_head(&correction) == "ifelse" {
            call_arg(&correction, "ifelse", 1)
        } else {
            correction
        };
        assert_eq!(valid, "inf", "{pir}");
        for query in [
            "normalize(truncate(source_law, ordered(3)))",
            "tilt(source_law, Lebesgue(ordered(3)))",
        ] {
            let src = format!("source_law = {law}\ns = logdensityof({query}, [0.1, 0.2, 0.3])");
            let mut m = flatppl_syntax::parse(&src).unwrap();
            let _ = flatppl_infer::infer(&mut m);
            assert!(determinize(&m).is_err(), "{src}");
        }
    }
}

#[test]
fn ordered_factorial_requires_an_atomless_probability_law() {
    for law in [
        "normalize(truncate(m, ordered(3)))",
        "tilt(m, Lebesgue(ordered(3)))",
    ] {
        let source = format!("m = iid(Dirac(1.0), 3)\ns = logdensityof({law},[0.1,0.2,0.3])");
        let mut m = flatppl_syntax::parse(&source).unwrap();
        let _ = flatppl_infer::infer(&mut m);
        assert!(determinize(&m).is_err(), "{source}");
    }
    for law in [
        "Normal(0.0, 0.0)",
        "Exponential(-1.0)",
        "weighted(2.0, Normal(0.0, 1.0))",
        "normalize(weighted(0.0, Normal(0.0, 1.0)))",
        "normalize(logweighted(-inf, Normal(0.0, 1.0)))",
        "normalize(superpose(weighted(0.0, Normal(0.0, 1.0)), weighted(0.0, Normal(1.0, 1.0))))",
        "normalize(superpose(Dirac(1.0), Normal(0.0, 1.0)))",
        "pushfwd(fn(0.0 * _), Normal(0.0, 1.0))",
        "Normal(0.0, sin(0.0))",
        "Normal(0.0, sum([1.0, -1.0]))",
        "Normal(0.0, [0.0, 1.0][1])",
        "Normal(0.0, cos(0.0) - 1.0)",
        "Normal(0.0, abs(-0.0))",
        "Normal(0.0, prod([0.0, 2.0]))",
        "Normal(0.0, mean([1.0, -1.0]))",
        "Normal(0.0, minimum([1.0, 0.0]))",
        "Normal(0.0, round(0.2))",
        "Normal(0.0, std([1.0, 1.0]))",
        "Normal(0.0, l2norm([0.0, 0.0]))",
        "Normal(0.0, (r -> r - 1.0)(1.0))",
        "Normal(0.0, record(s = 0.0, t = 1.5).s)",
        "Normal(0.0, -exp(1.0))",
        "Normal(0.0, log(0.5))",
        "Normal(0.0, cos(3.0))",
        "Normal(sum([inf, 1.0]), 1.0)",
        "Exponential(log(0.5))",
        "Gamma(log(0.5), 1.0)",
        "Uniform(interval(exp(1.0), 1.0))",
        "Uniform(interval(0.0, log(0.5)))",
        "Uniform(interval(0.2, 0.1 + 0.1))",
        "Uniform(interval(1.0, 0.25 + 0.25))",
        "Beta(1.0, tan(0.0))",
    ] {
        for query in [
            "totalmass(truncate(source_law, s))",
            "logdensityof(normalize(truncate(source_law, s)), x)",
            "logdensityof(tilt(source_law, Lebesgue(s)), x)",
        ] {
            let source = format!(
                "sc = elementof(nonnegreals)\nsource_law = iid({law}, 3)\ns = ordered(3)\n\
                 x = [0.1, 0.2, 0.3]\ny = {query}"
            );
            let mut m = flatppl_syntax::parse(&source).unwrap();
            let _ = flatppl_infer::infer(&mut m);
            assert!(determinize(&m).is_err(), "{source}");
        }
    }
}

#[test]
fn ordered_score_checks_unresolved_scales_before_the_permutation_factor() {
    for law in [
        "pushfwd(fn(exp(_)), locscale(Normal(0.0, 1.0), 0.0, sc))",
        "locscale(Normal(0.0, 1.0), 2.0, sc)",
        "locscale(locscale(Normal(0.0, 1.0), 2.0, sc), 1.0, -2.0)",
    ] {
        let source = format!(
            "sc = elementof(nonnegreals)\nsource_law = iid({law}, 3)\ns = ordered(3)\nx = [0.1, 0.2, 0.3]\n"
        );
        for query in [
            "totalmass(truncate(source_law, s))",
            "logdensityof(normalize(truncate(source_law, s)), x)",
        ] {
            let pir = lower(&format!("{source}y = {query}"));
            let score = pir_binding(&pir, "y");
            assert!(
                score.contains("isfinite") && score.contains("iszero"),
                "{score}"
            );
        }
        let pir = lower(&format!(
            "{source}y = logdensityof(tilt(source_law, Lebesgue(s)), x)"
        ));
        let score = call_arg(&pir_binding(&pir, "y"), "%bind", 1);
        let valid = call_arg(&score, "ifelse", 0);
        assert!(
            valid.contains("(isfinite ") && valid.contains("(iszero "),
            "{score}"
        );
        assert!(call_arg(&score, "ifelse", 1).contains("(loggamma 4.0)"));
        assert!(!call_arg(&score, "ifelse", 2).contains("loggamma"));
    }
}

#[test]
fn ordered_compositions_keep_the_iid_score_and_permutation_mass() {
    for law in [
        "pushfwd(fn(exp(_)), Normal(0.0, 1.0))",
        "pushfwd(fn(2.0 * _ + 1.0), Normal(0.0, 1.0))",
        "pushfwd(fn(log(_)), Gamma(2.0, 1.0))",
        "normalize(truncate(Normal(0.0, 1.0), interval(0.0, inf)))",
        "normalize(truncate(Normal(0.0, 1.0), interval(-1.0, 1.0)))",
        "superpose(weighted(0.5, Normal(0.0, 1.0)), weighted(0.5, Normal(1.0, 1.0)))",
        "normalize(superpose(Normal(0.0, 1.0), Normal(1.0, 1.0)))",
        "normalize(logweighted(0.0, Normal(0.0, 1.0)))",
        "Uniform(interval(0.0, exp(1.0)))",
        "Uniform(interval(0.0, hi))",
        "locscale(Normal(0.0, 1.0), 0.0, 2.0 * 3.0)",
        "locscale(Normal(0.0, 1.0), 0.0, 1.0 / 3.0)",
        "locscale(Normal(0.0, 1.0), 0.0, sqrt(2.0))",
        "locscale(Normal(0.0, 1.0), 0.0, -exp(0.5))",
        "locscale(pushfwd(fn(exp(_)), Normal(0.0, 1.0)), 0.0, 2.0)",
        "(r -> Exponential(r))(1.0)",
        "K(1.0)",
        "F(1.0)",
        "lawof(w)",
        "lawof(v)",
    ] {
        let pir = lower(&format!(
            "hi = elementof(interval(0.5, 2.0))\nK = r -> Exponential(r)\nF = fn(Normal(0.0, _))\n\
             w ~ Normal(0.0, 1.0)\nv ~ Normal(w, 1.0)\nsource_law = iid({law}, 3)\n\
             x = [0.1, 0.2, 0.3]\ns = ordered(3)\nq = truncate(source_law, s)\n\
             lp = logdensityof(tilt(source_law, Lebesgue(s)), x)\n\
             normalized = logdensityof(normalize(q), x)\nz = totalmass(q)"
        ));
        let rhs = |name| call_arg(&pir_binding(&pir, name), "%bind", 1);
        let inside = call_arg(&rhs("lp"), "ifelse", 1);
        let correction = call_arg(&inside, "add", 1);
        assert_eq!(call_arg(&rhs("normalized"), "add", 1), correction, "{law}");
        assert_eq!(rhs("z"), format!("(exp (neg {correction}))"), "{law}");
        let arg: f64 = call_arg(&correction, "loggamma", 0).parse().unwrap();
        let log_factor: f64 = (1..arg as u32).map(|i| f64::from(i).ln()).sum();
        // Integrate the ordered unit cube by conditioning on the middle
        // order statistic. Given u, the other two contribute u * (1 - u).
        let volume: f64 = 0.5 - 1.0 / 3.0;
        assert!(
            ((-log_factor).exp() - volume).abs() <= 4.0 * f64::EPSILON * volume,
            "{law}"
        );
    }
}

#[test]
fn ordered_map_preserves_the_latent_scale() {
    let pir = lower(
        "th ~ Exponential(1.0)\n\
         c ~ tilt(iid(pushfwd(fn(exp(_)), Normal(0.0, th)), 3), Lebesgue(ordered(3)))\n\
         lp = logdensityof(lawof(record(th = th, c = c)), record(th = 1.0, c = [0.1, 0.2, 0.3]))",
    );
    assert!(
        pir.contains("(loggamma 4.0)") && pir.contains("builtin_logdensityof Exponential"),
        "{pir}"
    );
}

#[test]
fn ordered_posterior_keeps_the_element_normalizer_at_a_runtime_point() {
    for (prior, law) in [
        ("Exponential(1.0)", "weighted(th, Normal(0.0,1.0))"),
        ("Normal(0.0,1.0)", "logweighted(th, Normal(0.0,1.0))"),
        (
            "Uniform(interval(0.4,2.0))",
            "truncate(Normal(0.0,1.0), interval(0.0,th))",
        ),
    ] {
        let pir = lower(&format!(
            "th ~ {prior}\nc ~ normalize(truncate(iid(normalize({law}),3),ordered(3)))\n\
             L = likelihoodof(kernelof(c, th=th), [0.1,0.2,0.3])\n\
             P = bayesupdate(L, lawof(record(th=th)))\n\
             r = external(reals)\nlp = logdensityof(P, record(th=r))"
        ));
        let lp = pir_binding(&pir, "lp");
        assert!(
            lp.contains("(loggamma 4.0)") && lp.contains("(%ref self r)"),
            "{lp}"
        );
    }
}

#[test]
fn ordered_mass_needs_a_defined_element_normalizer() {
    for law in [
        "normalize(truncate(Uniform(unitinterval), interval(2.0, 3.0)))",
        "normalize(truncate(Exponential(1.0), interval(-1.0, 0.0)))",
        "normalize(truncate(Normal(0.0, 1.0), interval(1.0, 1.0)))",
    ] {
        let source = format!("z = totalmass(truncate(iid({law}, 3), ordered(3)))");
        let mut m = flatppl_syntax::parse(&source).unwrap();
        let _ = flatppl_infer::infer(&mut m);
        assert!(determinize(&m).is_err(), "{source}");
    }
}
