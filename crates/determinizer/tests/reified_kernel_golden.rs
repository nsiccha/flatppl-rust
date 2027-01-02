//! Determiniser lowering of reified-kernel *applications* — `k(input)` where
//! `k = kernelof(...)`. The measure is a `%call(User(k), [input])` node; the
//! reduction substitutes `input`'s fields into the kernel body, yielding the
//! underlying law the existing density rules already lower.
use flatppl_determinizer::determinize;

fn parse_infer(src: &str) -> flatppl_core::Module {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let _ = flatppl_infer::infer(&mut m);
    m
}

#[test]
fn kernel_application_over_fixed_input_lowers_to_builtin_logdensityof() {
    // A kernel whose ONLY stochastic ancestor is the boundary input `mu`.
    // Applying it at `mu = 1.5` fully pins the law → a plain `Normal(1.5, 2.0)`
    // that `build_density_term` turns into one `builtin_logdensityof`.
    let src = "\
mu = elementof(reals)
y = draw(Normal(mu = mu, sigma = 2.0))
k = kernelof(y, mu = mu)
dist = k(mu = 1.5)
lp = logdensityof(dist, 0.7)";
    let pir = flatppl_flatpir::write(&determinize(&parse_infer(src)).expect("must lower"));
    assert!(pir.contains("builtin_logdensityof"), "got:\n{pir}");
    assert!(
        pir.contains("(record (%field mu 1.5) (%field sigma 2.0))")
            || pir.contains("(%field sigma 2.0)"),
        "kernel body's Normal(mu=1.5, sigma=2.0) must survive reduction; got:\n{pir}"
    );
}

#[test]
fn non_kernel_user_call_does_not_reduce() {
    // `f` is a plain function, not a kernel → application must NOT be treated
    // as a measure; the query refuses (a function is not a measure).
    let src = "\
f = x -> x + 1.0
z = f(2.0)
lp = logdensityof(z, 0.5)";
    let err = determinize(&parse_infer(src)).expect_err("a function value is not a measure");
    assert!(
        format!("{err:?}").contains("primitive measure"),
        "got: {err:?}"
    );
}

#[test]
fn kernel_marginalizing_internal_stochastic_refuses() {
    // `k = kernelof(y, mu = mu)` bounds ONLY `mu`; `sigma` traces to a stochastic
    // `s ~ Exponential`, an internal latent the kernel would have to marginalize.
    // Applying `k` at `mu = 1.5` reduces the body to `Normal(mu = 1.5, sigma = s)`,
    // whose density still depends on the unpinned latent `s` — a kchain-style
    // marginal over an internal stochastic latent → intractable per §06 "Density
    // of composed measures". The determiniser must REFUSE, never emit a
    // `builtin_logdensityof(Normal, record(mu = 1.5, sigma = (%ref self s)), v)`
    // that silently treats the latent as a fixed kwarg.
    //
    // CHARACTERIZATION TEST (not RED→GREEN): the invariant already holds without
    // any dedicated guard. `reduce_kernel_application` does substitute only `mu`,
    // so the reduced measure carries `(%ref self s)`, and `build_density_term`
    // does build a `builtin_logdensityof` referencing it — but that emitted
    // density KEEPS the `s = draw(Exponential(1.0))` binding live, so the driver's
    // next `find_measure_node` scan hits the residual `draw` (a `MEASURE_VOCAB`
    // op) and refuses in `apply_rule`'s "no determinization rule for this
    // measure-layer construct" fallthrough — `determinize` returns `Err`, never an
    // `Ok(module)` carrying the mislowered density. This test pins that so a
    // future change to the sweep / dispatch cannot let the marginal escape.
    let src = "\
mu = elementof(reals)
s = draw(Exponential(1.0))
y = draw(Normal(mu = mu, sigma = s))
k = kernelof(y, mu = mu)
dist = k(mu = 1.5)
lp = logdensityof(dist, 0.7)";
    let err =
        determinize(&parse_infer(src)).expect_err("marginal over an internal latent must refuse");
    let msg = format!("{err:?}");
    // Accept the current refuse wording (names the residual stochastic `draw` /
    // measure-layer construct) OR a future sharpened guard message that names the
    // intractable-marginal / stochastic cause directly.
    assert!(
        msg.contains("draw")
            || msg.contains("marginal")
            || msg.contains("stochastic")
            || msg.contains("kchain"),
        "refuse reason must name the intractable-marginal / residual-draw cause; got: {msg}"
    );
}

#[test]
fn functionof_measure_application_lowers() {
    // `functionof(Normal(mu = _m_, sigma = 1.0), arg1 = _arg1_)` reifies a measure
    // to a kernel (spec §04 "Reification to functions and kernels"); applying it
    // at a POSITIONAL argument `0.0` binds that argument to the sole boundary
    // input by position (unlike the kernelof case, where the argument is a
    // `record(...)` bound by field name).
    let src = "\
mk = fn(Normal(mu = _, sigma = 1.0))
dist = mk(0.0)
lp = logdensityof(dist, 0.3)";
    let pir = flatppl_flatpir::write(&determinize(&parse_infer(src)).expect("must lower"));
    assert!(pir.contains("builtin_logdensityof"), "got:\n{pir}");
}

fn lowered(src: &str) -> String {
    let out = determinize(&parse_infer(src)).unwrap_or_else(|e| panic!("{src}\n{e:?}"));
    flatppl_syntax::print(&out)
}

#[test]
fn countable_kernel_outputs_are_points_at_the_input() {
    for (model, value, input, location, other) in [
        ("z ~ Poisson(3.0)", "z", "2", "2", "4"),
        ("z ~ Poisson(3.0)", "z + 1", "2", "2 + 1", "4"),
        ("z ~ Poisson(3.0)\nx ~ lawof(2 * z)", "x", "2", "2 * 2", "5"),
        (
            "z ~ Bernoulli(0.25)\nx ~ lawof(z)",
            "x",
            "true",
            "true",
            "false",
        ),
        (
            "z ~ iid(Poisson(3.0), 2)\nx ~ lawof(z)",
            "x",
            "[1, 2]",
            "[1, 2]",
            "[2, 1]",
        ),
    ] {
        for point in [location, other] {
            let actual = format!(
                "{model}\nK = kernelof({value}, z = z)\nlp = logdensityof(K({input}), {point})"
            );
            let expected = format!("lp = logdensityof(Dirac({location}), {point})");
            assert_eq!(lowered(&actual), lowered(&expected), "{actual}");
        }
    }
    for set in ["integers", "nonnegintegers", "posintegers"] {
        for law in ["lawof(z)", "Dirac(z)"] {
            let src = format!(
                "z = elementof({set})\nK = functionof({law}, z = z)\nlp = logdensityof(K(2), 2)"
            );
            let expected = format!("z = elementof({set})\nlp = logdensityof(Dirac(2), 2)");
            assert_eq!(lowered(&src), lowered(&expected), "{src}");
        }
    }
}

#[test]
fn conditional_record_and_likelihood_omit_the_input_prior() {
    let model = "z ~ Poisson(3.0)\nx ~ lawof(z)\ny ~ Normal(1.0 * z, 1.0)";
    let record = lowered(&format!(
        "{model}\nK = kernelof(record(z = z, y = y), z = z)\n\
         lp = logdensityof(K(2), record(z = 2, y = 0.5))"
    ));
    assert!(
        record.contains("Dirac") && record.contains("Normal"),
        "{record}"
    );
    assert!(!record.contains("Poisson"), "{record}");
    let query = format!(
        "{model}\nL = likelihoodof(kernelof(x, z = z), 2)\nlp = logdensityof(L, record(z = 3))"
    );
    assert_eq!(lowered(&query), lowered("lp = logdensityof(Dirac(3), 2)"));
}

#[test]
fn a_real_point_family_has_no_kernel_density_even_after_a_prior_query() {
    let model = "m ~ Normal(0.0, 1.0)\nz ~ Normal(m, 1.0)\nx ~ lawof(z)";
    for query in [
        "K = kernelof(z, z = z)\nlp = logdensityof(K(0.5), 0.5)",
        "K = kernelof(x, x = x)\nlp = logdensityof(K(0.5), 0.5)",
        "K = kernelof(x + 1.0, z = z)\nlp = logdensityof(K(0.5), 1.5)",
        "L = likelihoodof(kernelof(x, z = z), 0.5)\n\
         P = bayesupdate(L, lawof(record(z = z)))\nlp = logdensityof(P, record(z = 0.5))",
        "v ~ iid(Normal(0.0, 1.0), 2)\nK = kernelof(v, v = v)\n\
         lp = logdensityof(K([0.5, 0.6]), [0.5, 0.6])",
    ] {
        let err = determinize(&parse_infer(&format!("{model}\n{query}"))).unwrap_err();
        assert!(
            format!("{err:?}").contains("uncountably"),
            "{query}\n{err:?}"
        );
    }
}

#[test]
fn conditional_sampling_keeps_only_the_remaining_draws() {
    let model = "m ~ Normal(0.0, 1.0)\nz ~ Normal(m, 1.0)\nx ~ lawof(z)\ny ~ Normal(x, 1.0)";
    for (kernel, expected) in [
        ("kernelof(x, x = x)", "Dirac(0.5)"),
        ("kernelof(z, z = z)", "Dirac(0.5)"),
        ("kernelof(x + 1.0, z = z)", "Dirac(0.5 + 1.0)"),
        ("kernelof(x, m = m)", "Normal(0.5, 1.0)"),
        ("kernelof(y, z = z)", "Normal(0.5, 1.0)"),
    ] {
        let draw = format!("{model}\nK = {kernel}\nd = rand(K(0.5), rnginit(0))");
        let direct = format!("d = rand({expected}, rnginit(0))");
        assert_eq!(lowered(&draw), lowered(&direct), "{kernel}");
    }
    let score = format!("{model}\nK = kernelof(y, z = z)\nlp = logdensityof(K(0.5), 0.7)");
    assert_eq!(
        lowered(&score),
        lowered("lp = logdensityof(Normal(0.5, 1.0), 0.7)")
    );
}

// Compare only the requested score. A named draw can also leave its
// binding pinned to the observation, unlike a bare constructor.
fn lowered_score(src: &str) -> String {
    let mut m = parse_infer(src);
    let lp = m.intern("lp");
    let out = flatppl_determinizer::determinize_with_roots(
        &m,
        &flatppl_infer::ModuleBundle::new(),
        Some(&[lp]),
    )
    .unwrap_or_else(|e| panic!("{src}\n{e:?}"));
    flatppl_syntax::print(&out)
}

#[test]
fn marginalizing_a_point_transition_scores_the_input_law() {
    for (prior, point) in [("Normal(0.0, 2.0)", "0.5"), ("Poisson(1.0)", "2")] {
        let model = format!("z ~ {prior}\nx ~ lawof(z)\nK = kernelof(x, z = z)");
        let direct = format!("lp = logdensityof({prior}, {point})");
        for query in [
            format!("v ~ {prior}\nu ~ K(v)\nlp = logdensityof(lawof(u), {point})"),
            format!("lp = logdensityof(kchain({prior}, K), {point})"),
        ] {
            assert_eq!(
                lowered_score(&format!("{model}\n{query}")),
                lowered_score(&direct)
            );
        }
        let draw = lowered(&format!(
            "{model}\nv ~ {prior}\nu ~ K(v)\nd = rand(lawof(u), rnginit(0))"
        ));
        let ctor = prior.split('(').next().unwrap();
        assert_eq!(draw.matches(ctor).count(), 1, "{draw}");
    }

    let model = "z ~ Normal(0.0, 1.0)\nx ~ lawof(z)\nK = kernelof(x * 2.0, z = z)\n\
                 v ~ Normal(0.0, 2.0)\nu ~ K(v)\nlp = logdensityof(lawof(u), 0.5)";
    let direct = "v ~ Normal(0.0, 2.0)\nlp = logdensityof(lawof(v * 2.0), 0.5)";
    assert_eq!(lowered_score(model), lowered_score(direct));
}

#[test]
fn retained_draws_are_shared_in_records_and_integrated_in_marginals() {
    let model = "m ~ Normal(0.0, 1.0)\nz ~ Normal(m, 1.0)\nx ~ lawof(z)\n\
                 y ~ Normal(x, 1.0)\nw ~ Normal(y, 1.0)";
    for kernel in ["kernelof(w, z = z)", "kernelof(y, m = m)"] {
        let actual = format!("{model}\nK = {kernel}\nlp = logdensityof(K(0.5), 0.1)");
        let direct = "a ~ Normal(0.5, 1.0)\nb ~ Normal(a, 1.0)\nlp = logdensityof(lawof(b), 0.1)";
        assert_eq!(lowered_score(&actual), lowered_score(direct), "{actual}");
    }
    let joint = lowered(&format!(
        "{model}\nK = kernelof(record(y = y, w = w), z = z)\n\
         lp = logdensityof(K(0.5), record(y = 0.7, w = 0.1))"
    ));
    assert_eq!(joint.matches("Normal").count(), 2, "{joint}");
    assert!(joint.contains("0.5") && joint.contains("0.7"), "{joint}");
    let draw = lowered(&format!(
        "{model}\nK = kernelof(y, m = m)\nd = rand(K(0.5), rnginit(0))"
    ));
    assert_eq!(draw.matches("Normal").count(), 2, "{draw}");
}

#[test]
fn countable_fields_score_against_the_conditional_point() {
    let model = "z ~ Poisson(3.0)\nx ~ lawof(z)\nK = kernelof(x, z = z)";
    for query in [
        "lp = logdensityof(jointchain(Poisson(1.0), K), [2, 2])",
        "v ~ Poisson(1.0)\nlp = logdensityof(lawof(record(v = v, u = v + 1)), record(v = 2, u = 3))",
    ] {
        let score = lowered(&format!("{model}\n{query}"));
        assert_eq!(score.matches("Poisson").count(), 1, "{score}");
        assert!(score.contains("Dirac"), "{score}");
    }
    let vector = lowered(
        "z ~ Poisson(3.0)\ny ~ Normal(1.0 * z, 1.0)\nK = kernelof([1.0 * z, y], z = z)\n\
         lp = logdensityof(K(2), [2.0, 0.5])",
    );
    assert!(
        vector.contains("Dirac") && vector.contains("Normal"),
        "{vector}"
    );
    assert!(!vector.contains("Poisson"), "{vector}");
    let rounded =
        "z ~ Exponential(1.0)\nK = kernelof(round(z), z = z)\nlp = logdensityof(K(1.6), 2.0)";
    assert_eq!(
        lowered(rounded),
        lowered("lp = logdensityof(Dirac(round(1.6)), 2.0)")
    );
    for input in [2, 5] {
        let cut = format!("{model}\ns = totalmass(truncate(K({input}), interval(0, 3)))");
        let direct = format!("s = totalmass(truncate(Dirac({input}), interval(0, 3)))");
        assert_eq!(lowered(&cut), lowered(&direct));
    }
}

#[test]
fn broadcast_points_return_the_input_without_advancing_the_key() {
    let model = "z ~ Normal(0.0, 1.0)\nx ~ lawof(z)\nK = kernelof(x, z = z)\n\
                 t = elementof(cartpow(reals, 2))\nrng = elementof(rngstates)";
    for kernel in ["Dirac", "K"] {
        let actual = lowered(&format!(
            "{model}\nc, r = rand(broadcast({kernel}, t), rng)\noutputs = (c, r)"
        ));
        assert!(actual.contains("Dirac"), "{actual}");
        assert!(actual.contains("rng") && actual.contains("t"), "{actual}");
    }
}

#[test]
fn nested_point_samples_repeat_the_whole_event() {
    let repeated = "t = elementof(reals)\nd = rand(iid(iid(Dirac(t), 2), 3), rnginit(0))";
    let direct = "t = elementof(reals)\nd = rand(Dirac(fill(fill(t, 2), 3)), rnginit(0))";
    assert_eq!(lowered(repeated), lowered(direct));
}

#[test]
fn a_kernel_returning_its_random_input_keeps_the_joint_law() {
    let model = "z ~ Normal(0.0, 1.0)\ny ~ Normal(z, 1.0)\n\
                 K = kernelof(record(z = z, y = y), z = z)\n\
                 v ~ Normal(0.0, 2.0)\nu ~ K(v)";
    let direct = "v ~ Normal(0.0, 2.0)\ny ~ Normal(v, 1.0)\nu = record(z = v, y = y)";
    let query = "lp = logdensityof(lawof(u), record(z = 0.5, y = 0.2))";
    assert_eq!(
        lowered_score(&format!("{model}\n{query}")),
        lowered_score(&format!("{direct}\n{query}"))
    );
}

#[test]
fn conditional_points_use_the_range_of_the_observed_parent() {
    for atom in ["a", "2.0 * a", "exp(a)"] {
        let src = format!(
            "v ~ Normal(0.0, 2.0)\na = v\nd ~ Dirac({atom})\n\
             lp = logdensityof(lawof(record(d = d, v = v)), record(d = 0.5, v = 0.5))"
        );
        let err = determinize(&parse_infer(&src)).unwrap_err();
        assert!(err.reason.contains("uncountably"), "{src}\n{err:?}");
    }
    let fixed = lowered_score(
        "v ~ Dirac(0.5)\nd ~ Dirac(v)\nlp = logdensityof(lawof(record(v = v, d = d)), record(v = 0.5, d = 0.5))",
    );
    assert_eq!(fixed.matches("Dirac").count(), 2, "{fixed}");
    for atom in ["floor(v)", "v - v", "1.0"] {
        let src = format!(
            "v ~ Normal(0.0, 2.0)\nd ~ Dirac({atom})\n\
             lp = logdensityof(lawof(record(v = v, d = d)), record(v = 0.5, d = 0.0))"
        );
        let score = lowered_score(&src);
        assert!(
            score.contains("Dirac") && score.contains("Normal"),
            "{score}"
        );
    }
}

#[test]
fn conditional_copies_share_the_input_in_maps_and_observation_means() {
    let model = "z ~ Normal(0.0, 1.0)\nx ~ lawof(z)\nK = kernelof(x, z = z)\n\
                 v ~ Normal(0.0, 2.0)\nu ~ K(v)\nt ~ K(v)";
    let score = |expression| {
        lowered_score(&format!(
            "{model}\nlp = logdensityof(lawof({expression}), 0.5)"
        ))
    };
    assert_eq!(score("u + t"), score("2 * v"));
    let marginal = lowered_score(&format!(
        "{model}\ny ~ Normal(u + v, 1.0)\nlp = logdensityof(lawof(y), 0.5)"
    ));
    assert_eq!(marginal.matches("Normal").count(), 1, "{marginal}");
    let square = lowered_score(&format!(
        "{model}\nd ~ Dirac(v * v)\nlp = logdensityof(lawof(d), 0.5)"
    ));
    assert_eq!(square.matches("Normal").count(), 2, "{square}");
    assert!(square.contains("logsumexp"), "{square}");
}

#[test]
fn countable_coordinates_condition_on_one_preimage() {
    for (fields, point) in [
        ("v, b = v", "2, b = 2"),
        ("v, b = v", "2, b = 3"),
        ("2 * v, b = 3 * v", "4, b = 6"),
    ] {
        let score = lowered_score(&format!(
            "v ~ Poisson(1.0)\nlp = logdensityof(lawof(record(a = {fields})), record(a = {point}))"
        ));
        assert_eq!(score.matches("Poisson").count(), 1, "{score}");
        assert!(score.contains("Dirac"), "{score}");
    }
    let score = lowered_score(
        "v ~ Poisson(1.0)\nq ~ Poisson(2.0)\n\
         lp = logdensityof(lawof(record(b = v + q, a = v)), record(a = 2, b = 5))",
    );
    assert_eq!(score.matches("Poisson").count(), 2, "{score}");
}

#[test]
fn carried_coordinates_condition_the_other_kernel_outputs() {
    let model = "z ~ Normal(0.0, 1.0)\ny ~ Normal(z, 1.0)\n\
                 K = kernelof(record(z = 2.0 * z, y = y), z = z)";
    let query = "record(z = 1.0, y = 0.7)";
    let actual = lowered_score(&format!(
        "{model}\nv ~ Normal(0.0, 2.0)\nu ~ K(v)\nlp = logdensityof(lawof(u), {query})"
    ));
    let composed = lowered_score(&format!(
        "{model}\nlp = logdensityof(kchain(Normal(0.0, 2.0), K), {query})"
    ));
    assert_eq!(actual, composed);
    assert_eq!(actual.matches("Normal").count(), 2, "{actual}");
}

#[test]
fn the_zero_scale_slice_carries_the_atom_of_a_scale_family() {
    for (prior, scale) in [("Poisson(3.0)", "2"), ("Normal(0.0, 1.0)", "2.0")] {
        let model = format!("t ~ {prior}\nz ~ Normal(0.0, 1.0)\nK = kernelof(t * z, t = t)");
        let score = lowered_score(&format!("{model}\nlp = logdensityof(K({scale}), 0.5)"));
        assert!(score.contains("Normal"), "{score}");
        for point in ["0.0", "0.5"] {
            lowered_score(&format!("{model}\nlp = logdensityof(K(0), {point})"));
        }
    }
}

#[test]
fn observing_a_point_exposes_the_hidden_parent_to_its_other_children() {
    let model = "z ~ Poisson(3.0)\nx ~ lawof(z)\nK = kernelof(x, z = z)\n\
                 v ~ Poisson(1.0)\nu ~ K(v)\ny ~ Normal(v, 1.0)";
    let score = |first| {
        lowered_score(&format!(
            "{model}\nlp = logdensityof(lawof(record(u = {first}, y = y)), record(u = 2, y = 0.5))"
        ))
    };
    assert_eq!(score("u"), score("v"));
}

#[test]
fn a_kernel_with_a_private_parent_can_be_sampled_in_an_iid_product() {
    let src = "m ~ Normal(0.0, 1.0)\nz ~ Normal(m, 1.0)\ny ~ Normal(z, 1.0)\n\
               K = kernelof(y, m = m)\nd = rand(iid(K(3.0), 5), rnginit(0))";
    let out = lowered(src);
    assert!(out.contains("Normal") && out.contains("5"), "{out}");
}
