//! Determiniser synthesis of (f_inv, logvol) for known/invertible forward
//! functions in pushfwd density lowering (§06 case 1 + 3-bounded). Structural
//! only: assert the emitted change-of-variables FlatPIR, cross-checked against
//! the explicit-bijection form.
mod common;
use common::determinize;
/// A program the tests feed the determinizer infers clean: it is what a user
/// reaches.
fn parse_infer(src: &str) -> flatppl_core::Module {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let errors: Vec<_> = flatppl_infer::infer(&mut m)
        .into_iter()
        .filter(|d| d.severity == flatppl_infer::Severity::Error)
        .collect();
    assert!(errors.is_empty(), "inference errors in:\n{src}\n{errors:?}");
    m
}

/// An ill-formed program, for a test that the determinizer still refuses it
/// when inference has already reported the error.
fn parse_infer_ill_formed(src: &str) -> flatppl_core::Module {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let _ = flatppl_infer::infer(&mut m);
    m
}
fn pir(src: &str) -> String {
    flatppl_flatpir::write(&determinize(&parse_infer(src)).expect("must lower"))
}

#[test]
fn implied_volume_matches_terms_across_a_sum_and_keeps_the_inverse() {
    // Neither the reciprocal nor the determinant is in this source.
    let src = "
x = elementof(reals)
J = rowstack([[1.0, -2.0 * sin(x)], [1.0, sin(x)]])
d = locscale(iid(Normal(0.0, 1.0), 2), [0.0, 0.0], J)
lp = logdensityof(d, [0.1, 0.2]) + log(x)
inputs = x
outputs = lp
";
    let p = flatppl_syntax::print(&determinize(&parse_infer(src)).unwrap());
    assert!(p.contains("linsolve(J,") && p.contains("logabsdet("), "{p}");
    assert!(p.contains("x < 0.125") && p.contains("x > 0.0"), "{p}");
    // One cell lacks the factor, a distinct coordinate supplies it, or
    // the caller can replace the matrix. None proves a common factor.
    for control in [
        src.replace("-2.0 * sin(x)", "2.0"),
        src.replace("log(x)", "log(x + 1.0)"),
        src.replace("inputs = x", "inputs = (x,J)"),
        src.replace("log(x)", "ifelse(x > 0.5, log(x), 0.0)"),
    ] {
        let p = pir(&control);
        assert!(!p.contains("0.125"), "{p}");
    }
}

#[test]
fn weighted_law_matches_the_forward_volume_at_the_inverse() {
    // d(1 - cos(t))/dt = sin(t). There is no reciprocal in the model.
    let src = "
angle = bijection(
    t -> 2.0 * sin(t / 2.0)^2,
    y -> 2.0 * asin(sqrt(y / 2.0)),
    t -> log(sin(t))
)
d = pushfwd(angle, weighted(t -> t, Uniform(interval(0.0,1.0))))
y = elementof(reals)
lp = logdensityof(d,y)
inputs = y
outputs = lp
";
    let p = pir(src);
    assert!(
        p.contains("0.125") && p.contains("asin") && p.contains("Uniform"),
        "{p}"
    );
    let other = pir(&src.replace("t -> t,", "t -> t + 0.1,"));
    assert!(!other.contains("0.125"), "{other}");
}

#[test]
fn synthesized_power_keeps_the_image_and_does_not_freeze_a_shape_input() {
    let src = "
y = elementof(reals)
alpha = 2.0
d = pushfwd(t -> t^2.0, Beta(alpha,1.0))
lp = logdensityof(d,y)
inputs = y
outputs = lp
";
    // The change of variables cancels on the open interval only.
    let p = flatppl_syntax::print(&determinize(&parse_infer(src)).unwrap());
    assert!(
        p.contains("in interval(0.0, 1.0)") && p.contains("-inf"),
        "{p}"
    );
    assert!(p.contains("log1p(") && p.contains("> 0.0"), "{p}");
    let dynamic = pir(&src.replace("inputs = y", "inputs = (alpha,y)"));
    assert!(!dynamic.contains("log1p"), "{dynamic}");
}

#[test]
fn ordinary_subtractions_and_counting_densities_have_no_volume_to_cancel() {
    let src = "
x = elementof(reals)
lp = log(x) - log(sin(x))
inputs = x
outputs = lp
";
    assert!(!pir(src).contains("0.125"));
    let discrete = src.replace(
        "log(x) - log(sin(x))",
        "log(x) + logdensityof(locscale(Poisson(2.0),0.0,sin(x)),0.0)",
    );
    assert!(!pir(&discrete).contains("0.125"));
}

#[test]
fn pushfwd_bare_exp_lowers_like_explicit_bijection() {
    // Canonical LogNormal (§06 line 382). Must equal the explicit exp_bijection form.
    let synth = pir("ln = pushfwd(exp, Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(ln, 0.5)");
    // Inline `bijection(...)` rather than a named `b = bijection(...)` binding:
    // the latter survives determinization as a dead `b = 0.0` binding, which
    // would break byte-equality for a reason unrelated to the change-of-variables.
    // The inline form is semantically identical and keeps binding structure equal,
    // so `assert_eq!` verifies the *whole* synthesized change-of-variables (incl.
    // the forward log-volume convention: exp ⇒ f_inv = log, logvol = identity).
    let explicit = pir(
        "ln = pushfwd(bijection(exp, log, x -> x), Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(ln, 0.5)",
    );
    assert!(synth.contains("builtin_logdensityof"), "got:\n{synth}");
    assert_eq!(
        synth, explicit,
        "synthesized exp must match explicit bijection(exp, log, id)"
    );
}
#[test]
fn pushfwd_eta_lambda_exp_lowers() {
    let p =
        pir("ln = pushfwd(x -> exp(x), Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(ln, 0.5)");
    assert!(
        p.contains("builtin_logdensityof") && p.contains("log"),
        "got:\n{p}"
    );
}

#[test]
fn pushfwd_affine_lambda_lowers() {
    // x -> 2*x + 1 : f_inv(y) = (y-1)/2, logvol = log(2) (constant).
    let p = pir(
        "d = pushfwd(x -> 2.0 * x + 1.0, Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(d, 0.5)",
    );
    assert!(p.contains("builtin_logdensityof"), "got:\n{p}");
    // f_inv = (y-1)/2, applied at the literal query point y = 0.5, is now
    // beta-reduced AND const-folded to -0.25 (Pass 2 inlines the
    // residual `%call` that used to carry `divide(sub(_x_, 1.0), 2.0)`
    // unapplied; const-fold then reduces the folded arithmetic to one term).
    // §11 "Literal values" forbids a signed atom, so the negative fold result
    // is the canonical `(neg 0.25)` call, not a bare `-0.25` literal.
    assert!(
        p.contains("(builtin_logdensityof Normal") && p.contains("(neg 0.25)"),
        "f_inv(0.5) = (0.5 - 1)/2 = -0.25, inlined + folded to (neg 0.25):\n{p}"
    );
    // logvol is the constant log|2| = log(abs(2)) — unaffected by inlining:
    assert!(p.contains("(abs 2.0)"), "logvol log(2) present:\n{p}");
}

#[test]
fn pushfwd_composition_exp_affine_lowers() {
    // x -> exp(2*x) : chain. f_inv(y) = log(y)/2 ; logvol = log(y) + log(2).
    // f'(x) = 2e^{2x}, and at x = f_inv(y) that is 2y, so log|f'| = log y + log 2 —
    // the chain rule with each term taken at its own op's OUTPUT.
    let p = pir(
        "d = pushfwd(x -> exp(2.0 * x), Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(d, 0.5)",
    );
    assert!(
        p.contains("builtin_logdensityof") && p.contains("log"),
        "got:\n{p}"
    );
    // Composed inverse log(y)/2 at the query point y = 0.5 beta-reduces to
    // divide(log(y'), 2.0), where `y'` is the image gate's sanitised point — so the
    // leaf under `log` is the sanitising `ifelse`, not the bare literal.
    assert!(
        p.contains("(divide") && p.contains("(log ") && p.contains("(ifelse"),
        "inverse log(y)/2 present:\n{p}"
    );
    // Chain-rule logvol: `exp`'s term sits at `exp`'s own output, which IS the
    // query point, so it is `log(y')` and not the partial-forward `2x` reached
    // through `f_inv`; the affine term contributes log|2| = log(abs(2)).
    assert!(
        !p.contains("(mul 2.0 (%meta ((%scalar real) %fixed reals) (divide")
            && p.contains("(abs 2.0)"),
        "chain-rule logvol (log y + log 2) present, with no 2·f_inv(y) term:\n{p}"
    );
    // No round trip: `exp` is applied only to the literal inside the gate's witness
    // (once per `ifelse`, since this emitter has no CSE), never to `f_inv(y)`.
    assert!(
        !p.contains("(exp (%meta"),
        "the forward `exp` must not be re-applied to the inverse:\n{p}"
    );
}

#[test]
fn pushfwd_noninvertible_lambda_refuses() {
    // x -> x*x is NOT injective on reals → refuse (recognized op, non-invertible here).
    let e = determinize(&parse_infer(
        "d = pushfwd(x -> x * x, Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(d, 0.5)",
    ))
    .expect_err("non-injective must refuse");
    assert!(e.reason.contains("nonzero coefficient"), "got: {e:?}");
}

#[test]
fn pushfwd_zero_scale_affine_refuses() {
    // x -> 0.0*x + 1.0 collapses to the constant 1.0 — not injective, so the
    // literal-zero "scale" must refuse rather than synthesize a degenerate
    // f_inv = divide(acc, 0.0) / logvol = log(abs(0.0)) = -inf.
    let e = determinize(&parse_infer(
        "d = pushfwd(x -> 0.0 * x + 1.0, Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(d, 0.5)",
    ))
    .expect_err("literal-zero mul scale must refuse");
    assert!(e.reason.contains("nonzero coefficient"), "got: {e:?}");
}

#[test]
fn pushfwd_zero_divisor_affine_refuses() {
    // x -> x / 0.0 is undefined everywhere — the literal-zero divisor must
    // refuse rather than synthesize f_inv = mul(acc, 0.0) / logvol = -inf.
    let e = determinize(&parse_infer(
        "d = pushfwd(x -> x / 0.0, Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(d, 0.5)",
    ))
    .expect_err("literal-zero divide denominator must refuse");
    assert!(e.reason.contains("nonzero denominator"), "got: {e:?}");
}

#[test]
fn symbolic_affine_coefficients_keep_unproved_inversion_refusals() {
    for (domain, body, reason) in [
        ("reals", "p*x", "provably nonzero coefficient"),
        ("posreals", "exp(p*x)", "nonlinear compositions"),
    ] {
        let source = format!(
            "p = external({domain})\nM = pushfwd((x,p) -> {body}, Normal(0,1), p)\nscore = logdensityof(M,1.0)"
        );
        let error = determinize(&parse_infer(&source)).expect_err("inverse needs a proof");
        assert!(error.reason.contains(reason), "{error:?}");
    }
}

#[test]
fn pushfwd_log_over_unrestricted_domain_refuses() {
    // `ln x` is undefined for x <= 0; Normal(mu=0, sigma=1)'s support is all of
    // ℝ, not positive. Lowering `pushfwd(log, Normal)` would synthesize a
    // well-formed-looking `(f_inv=exp, logvol=neg(log(x)))` change-of-variables
    // that is only valid on the positive half of the base support — silently a
    // SUB-probability measure (integrates to ~0.5, not 1). Refuse rather than
    // mislower (the registry entry's `Domain::PosReals` guard; §06 puts `log` on
    // `posreals`).
    let e = determinize(&parse_infer(
        "d = pushfwd(log, Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(d, 0.5)",
    ))
    .expect_err("pushfwd(log, Normal) over a non-positive-support base must refuse");
    assert!(e.reason.contains("log's domain"), "got: {e:?}");
}

#[test]
fn pushfwd_log_chain_over_unrestricted_domain_refuses() {
    // Same silent-sub-probability danger as the bare-log case, but with `log`
    // appearing inside a scalar-chain forward body (`2.0*log(x)`) rather than as
    // the bare builtin. Here `log` is INNERMOST — its input is the base variate
    // itself — so the base support decides, exactly as for the bare spelling, and
    // a `Normal` base fails it. (A domain-restricted op that is NOT innermost
    // refuses for a different reason; see
    // domain_restricted_registry_op_inside_a_composition_refuses.)
    let e = determinize(&parse_infer(
        "d = pushfwd(x -> 2.0 * log(x), Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(d, 0.5)",
    ))
    .expect_err("a chain containing log over a non-positive-support base must refuse");
    let msg = format!("{e:?}");
    assert!(
        msg.contains("support"),
        "expected the base-support branch, not the composition branch: {e:?}"
    );
}

#[test]
fn pushfwd_pow_in_composition_refuses() {
    // pow nested inside a composition (not the single top-level op) has an
    // unverifiable input domain — the chain walk unconditionally refuses it.
    let e = determinize(&parse_infer(
        "d = pushfwd(x -> exp(pow(x, 2.0)), Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(d, 0.5)",
    ))
    .expect_err("pow inside a composition must refuse");
    assert!(format!("{e:?}").contains("refuse"), "got: {e:?}");
}

#[test]
fn pushfwd_divide_chain_lowers() {
    // x -> x/2 : f_inv(y) = mul(y, 2.0) ; logvol = neg(log(abs(2.0))) = -log 2.
    let p =
        pir("d = pushfwd(x -> x / 2.0, Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(d, 0.5)");
    assert!(p.contains("builtin_logdensityof"), "got:\n{p}");
    // Inverse mul(y, 2.0), applied at the literal query point y = 0.5, is now
    // beta-reduced AND const-folded to the literal 1.0 (Pass 2
    // inlines the residual `%call` that used to carry `mul(_x_, 2.0)` unapplied;
    // both operands are then literal reals, so const-fold reduces it further):
    assert!(
        p.contains("(builtin_logdensityof Normal") && p.contains(") 1.0)"),
        "f_inv(0.5) = 0.5 * 2 = 1.0, inlined + folded:\n{p}"
    );
    // logvol is neg(log(abs(2.0))) — the DivByLit sign (negative contribution),
    // a constant unaffected by inlining; leaf substrings (the printer wedges
    // `%meta` type annotations between ops):
    assert!(
        p.contains("(neg") && p.contains("(abs 2.0)"),
        "logvol -log(2) present:\n{p}"
    );
}

#[test]
fn pushfwd_matrix_affine_lowers() {
    // MvNormal construction (§06 case 1, §08 MvNormal `mu + lower_cholesky(cov) * _`):
    // the forward map `mu + L * x` over a 2-vector standard normal
    // `iid(Normal(0,1), 2)` is a matrix-vector affine bijection.
    //   f_inv(y) = linsolve(L, y - mu)   (solve L x = y - mu)
    //   logvol   = logabsdet(L)          (CONSTANT: a linear map's Jacobian is L)
    // Cross-check (Σ = L Lᵀ): logdensityof(iid N(0,1), f_inv(v)) - logabsdet(L)
    // = -n/2·log 2π - ½‖L⁻¹(v-mu)‖² - log|det L|
    // = -n/2·log 2π - ½(v-mu)ᵀΣ⁻¹(v-mu) - ½·log|det Σ|  ≡  log N(v; mu, Σ).
    let p = pir("mu = [0.0, 0.0]\n\
         L = rowstack([[1.0, 0.0], [0.0, 1.0]])\n\
         d = pushfwd(x -> mu + L * x, iid(Normal(0.0, 1.0), 2))\n\
         lp = logdensityof(d, [0.5, 0.5])");
    assert!(p.contains("builtin_logdensityof"), "got:\n{p}");
    // f_inv(y) = linsolve(L, y - mu): the preimage solve (with its y - mu RHS).
    assert!(
        p.contains("(linsolve") && p.contains("(sub"),
        "f_inv = linsolve(L, y - mu) present:\n{p}"
    );
    // logvol = logabsdet(L): the CONSTANT forward log-volume.
    assert!(
        p.contains("(logabsdet"),
        "logvol = logabsdet(L) present:\n{p}"
    );
}

#[test]
fn pushfwd_matrix_affine_nonidentity_logdet() {
    // pushfwd_matrix_affine_lowers uses an IDENTITY L, so log|det L| = 0 — that
    // can't distinguish a correct log-det from a wrong one (added instead of
    // subtracted, or L vs L^-1 would ALSO give 0). A non-identity L with a
    // nonzero mu pins a numerically-meaningful log-det. Byte-equal against the
    // explicit bijection(f, f_inv, logvol) form (cleaner than substring-matching
    // through the printer's wedged `%meta` annotations, and pins the WHOLE
    // synthesized change-of-variables, not just that `logabsdet` appears
    // somewhere).
    let synth = pir("mu = [1.0, 2.0]\n\
         L = rowstack([[2.0, 0.0], [0.0, 3.0]])\n\
         d = pushfwd(x -> mu + L * x, iid(Normal(0.0, 1.0), 2))\n\
         lp = logdensityof(d, [0.5, 0.5])");
    let explicit = pir("mu = [1.0, 2.0]\n\
         L = rowstack([[2.0, 0.0], [0.0, 3.0]])\n\
         d = pushfwd(bijection(x -> mu + L * x, x -> linsolve(L, x - mu), x -> logabsdet(L)), iid(Normal(0.0, 1.0), 2))\n\
         lp = logdensityof(d, [0.5, 0.5])");
    assert!(synth.contains("builtin_logdensityof"), "got:\n{synth}");
    assert_eq!(
        synth, explicit,
        "synthesized non-identity matrix-affine bijection must match the explicit \
         bijection(f, x -> linsolve(L, x - mu), x -> logabsdet(L)) form"
    );
}

#[test]
fn pushfwd_matrix_affine_broadcast_add_lowers() {
    // pushfwd_matrix_affine_lowers exercises the plain `add` outer form
    // (`mu + L * x`); this pins the OTHER pinned outer form, the dotted/
    // broadcast `mu .+ L * x` (`broadcast(Const("add"), mu, mul(L, x))`),
    // recognised by affine_add_operands's `broadcast` arm. Byte-equal against
    // the plain-`add` version with identical mu/L: both outer forms must
    // synthesize the exact same change-of-variables.
    let broadcast = pir("mu = [0.0, 0.0]\n\
         L = rowstack([[1.0, 0.0], [0.0, 1.0]])\n\
         d = pushfwd(x -> mu .+ L * x, iid(Normal(0.0, 1.0), 2))\n\
         lp = logdensityof(d, [0.5, 0.5])");
    let plain = pir("mu = [0.0, 0.0]\n\
         L = rowstack([[1.0, 0.0], [0.0, 1.0]])\n\
         d = pushfwd(x -> mu + L * x, iid(Normal(0.0, 1.0), 2))\n\
         lp = logdensityof(d, [0.5, 0.5])");
    assert!(
        broadcast.contains("builtin_logdensityof"),
        "got:\n{broadcast}"
    );
    assert_eq!(
        broadcast, plain,
        "broadcast (.+) and plain (+) matrix-affine outer forms must lower identically"
    );
}

#[test]
fn pushfwd_scalar_scale_over_vector_counts_every_cell() {
    // A SCALAR affine map (2.0 * x, no matrix) over a VECTOR variate: its true
    // log-volume is n*log|2| (summed over all n axes), not the scalar chain's
    // single log|2| — the module doc calls this exact danger out (§ vector-
    // variate guard).
    let p = pir(
        "d = pushfwd(x -> 2.0 * x, iid(Normal(mu = 0.0, sigma = 1.0), 3))\n\
         lp = logdensityof(d, [0.1, 0.2, 0.3])",
    );
    assert!(
        p.contains("(mul 3.0 "),
        "the log-volume counts all 3 cells:\n{p}"
    );
}

#[test]
fn pushfwd_coupled_nonlinear_multivariate_refuses() {
    // x -> exp(x) + L * x is a COUPLED NONLINEAR multivariate map: the additive
    // term exp(x) depends on the input, so the forward Jacobian is not the
    // constant L and logabsdet(L) would be the wrong log-volume. Refuse rather
    // than mislower (the shift `mu` must not reference the input placeholder).
    let e = determinize(&parse_infer_ill_formed(
        "L = rowstack([[1.0, 0.0], [0.0, 1.0]])\n\
         d = pushfwd(x -> exp(x) + L * x, iid(Normal(0.0, 1.0), 2))\n\
         lp = logdensityof(d, [0.5, 0.5])",
    ))
    .expect_err("coupled nonlinear multivariate map must refuse");
    assert!(format!("{e:?}").contains("refuse"), "got: {e:?}");
}

#[test]
fn pushfwd_three_op_interior_exp_lowers() {
    // x -> 2*exp(x) + 1 : f = 2e^x+1, f' = 2e^x, log|f'| = log 2 + x. The exp op
    // is INTERIOR (not outermost) — locks that its local logvol is evaluated at
    // its own partial-forward point (x), not a shallow/wrong depth.
    let p = pir(
        "d = pushfwd(x -> 2.0 * exp(x) + 1.0, Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(d, 0.5)",
    );
    assert!(
        p.contains("builtin_logdensityof") && p.contains("log"),
        "got:\n{p}"
    );
    // Chain-rule logvol: exp's partial-forward point is the bare placeholder x
    // (no other ops sit between exp and the input here), contributing the term
    // `x`; the mul-by-2 contributes log|2| = log(abs(2)):
    assert!(p.contains("(abs 2.0)"), "logvol log(2) term present:\n{p}");
}

#[test]
fn pushfwd_elementwise_exp_lowers() {
    // broadcast(exp, _) over a 3-vector → elementwise LogNormal, DIAGONAL Jacobian.
    // (The `_` hole is only legal inside `fn(…)`, so the forward is spelled
    // `fn(broadcast(exp, _))` — a one-input lambda `arg1 -> broadcast(exp, arg1)`.)
    // f_inv(y) = broadcast(log, y); logvol(x) = sum(broadcast(<id>, x)) = Σ xᵢ, so
    // the pushfwd emits  logdensityof(iid N(0,1), broadcast(log, v))
    //   − sum(broadcast(<id>, broadcast(log, v)))  = Σᵢ [logN(0,1)(log vᵢ) − log vᵢ]
    // — n independent LogNormals (per-cell change-of-variables, log-det summed).
    let src = "d = pushfwd(fn(broadcast(exp, _)), iid(Normal(mu = 0.0, sigma = 1.0), 3))\nlp = logdensityof(d, [0.5, 0.6, 0.7])";
    let out = determinize(&parse_infer(src)).expect("must lower");
    let p = flatppl_flatpir::write(&out);
    // This is the capture-fix golden: the nested identity map's own `_x_`
    // (asserted below) only survives un-substituted if `is_flatpdl` — one of
    // the pass's four hard invariants — actually holds on the result.
    assert!(
        flatppl_determinizer::is_flatpdl(&out).is_ok(),
        "is_flatpdl:\n{p}"
    );
    // Before Pass 2, the f_inv- and logvol-applying `%call`s were
    // left un-reduced, so `sum`'s argument type inferred `%deferred` (a
    // residual user-call, not yet a concrete array shape). Pass 2 inlines
    // both calls, so `sum`'s argument (the per-cell `broadcast`) now infers
    // concretely as the 3-array `cartpow reals 3` it actually is.
    assert!(
        p.contains("builtin_logdensityof")
            && p.contains(
                "(sum (%meta ((%array 1 (3) (%scalar real)) %fixed (cartpow reals 3)) (broadcast"
            ),
        "got:\n{p}"
    );
    // The per-cell inverse is broadcast(log, y): the inner iid density is scored at
    // it, so `broadcast log` must appear.
    assert!(
        p.contains("(broadcast log"),
        "f_inv = broadcast(log, y) present:\n{p}"
    );
    // The per-cell logvol map `y -> log(y)` is a NESTED reification (boundary name
    // `_x_`) sitting INSIDE the body of the OUTER logvol reification (also boundary
    // name `_x_`, per the synthesizer's uniform placeholder naming — see
    // `kernel::shadows_name`). Pass 2 must inline the outer call WITHOUT capturing
    // the inner one's own `_x_`: the inner body must survive referencing the bare
    // placeholder, not get rewritten to the outer's substituted value.
    assert!(
        p.contains(
            "(functionof (%meta ((%scalar real) %parametric reals) (log (%ref %local _x_))) \
             %specinputs ((x (%ref %local _x_))))"
        ),
        "nested per-cell map must keep its OWN _x_ unsubstituted (no capture):\n{p}"
    );
    // `exp`'s per-cell volume term is `log(yᵢ)` at the cell's own output, so the SUM
    // reduces the query vector directly. Reached through the preimage it would read
    // `broadcast(log, …)` twice — once for `f_inv`, once under `sum`.
    assert_eq!(
        p.matches("(broadcast log").count(),
        1,
        "the sole `broadcast log` is f_inv; the volume reads the query point:\n{p}"
    );
}

#[test]
fn pushfwd_elementwise_both_spellings_byte_equal() {
    // pushfwd_elementwise_exp_lowers only substring-matches (`(sum ...`,
    // `(broadcast log`); the matrix arm added a non-degenerate byte-equal test
    // (pushfwd_matrix_affine_nonidentity_logdet) specifically because substring
    // matches can miss a sign/shape bug that a full structural pin catches. The
    // non-degenerate pin here is §06's OWN invariant — the two spellings of the
    // same elementwise map must lower identically, `fn(g.(_))` and
    // `fn(broadcast(g, _))`, since [`wrap_elementwise`] is their single emission
    // site:
    //   f_inv(y)  = broadcast(log, y)                 (per-cell scalar inverse)
    //   logvol(y) = sum(broadcast(y -> log(y), y))    (diagonal log-det, per-cell
    //                                                  `log|g'(g⁻¹(yᵢ))| = log yᵢ`,
    //                                                  summed)
    //
    // This pin USED to be against an explicit `bijection(f, x -> broadcast(log,
    // x), x -> sum(broadcast(x -> x, x)))`. No explicit annotation can match any
    // more: the synthesised logvol is a function of the QUERY point while an
    // annotation's is a function of the forward input applied at the preimage
    // (§06 → "Engine contract for `pushfwd` density evaluation"), so reproducing
    // `sum(broadcast(log, v))` from `broadcast(log, v)` would need the forward back —
    // the round trip the query-point spelling exists to remove.
    let bare = pir(
        "d = pushfwd(fn(exp.(_)), iid(Normal(mu = 0.0, sigma = 1.0), 3))\n\
         lp = logdensityof(d, [0.5, 0.6, 0.7])",
    );
    let lambda = pir(
        "d = pushfwd(fn(broadcast(exp, _)), iid(Normal(mu = 0.0, sigma = 1.0), 3))\n\
         lp = logdensityof(d, [0.5, 0.6, 0.7])",
    );
    assert!(bare.contains("builtin_logdensityof"), "got:\n{bare}");
    assert_eq!(
        bare, lambda,
        "the dotted and broadcast spellings of the same elementwise map must lower identically"
    );
}

#[test]
fn pushfwd_elementwise_coupled_refuses() {
    // A COUPLED broadcast mixing TWO variate slots — `broadcast(add, x, x)` (= x .+ x)
    // — is a single-input lambda whose Jacobian is NOT diagonal in the single-variate
    // sense (the input feeds two operand slots). Refuse rather than mislower with a
    // per-cell diagonal log-det.
    let e = determinize(&parse_infer(
        "d = pushfwd(x -> broadcast(add, x, x), iid(Normal(mu = 0.0, sigma = 1.0), 3))\n\
         lp = logdensityof(d, [0.5, 0.6, 0.7])",
    ))
    .expect_err("coupled 2-slot broadcast must refuse");
    let msg = format!("{e:?}");
    assert!(msg.contains("refuse"), "got: {e:?}");
    assert!(
        msg.contains("coupled"),
        "expected the specific coupled-broadcast branch reason, got: {e:?}"
    );
}

#[test]
fn pushfwd_matrix_affine_non_square_refuses() {
    // A 2x3 bracket-literal L infers to the NESTED vec-of-vec matrix shape
    // (Array{shape:[2], elem: Array{shape:[3], elem: Real}}) — not the flat
    // rank-2 shape rowstack/colstack/lower_cholesky produce. linsolve/logabsdet
    // need a square matrix; the non-square guard must recognise this nested
    // form too, or a genuine non-square L silently lowers instead of refusing.
    let e = determinize(&parse_infer_ill_formed(
        "mu = [0.0, 0.0]\n\
         L = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n\
         d = pushfwd(x -> mu .+ L * x, iid(Normal(mu = 0.0, sigma = 1.0), 3))\n\
         lp = logdensityof(d, [0.5, 0.5])",
    ))
    .expect_err("non-square bracket-literal L must refuse");
    assert!(format!("{e:?}").contains("refuse"), "got: {e:?}");
}

// ---------------------------------------------------------------------------
// Structural projection (§06 case 2): pushfwd(fn(get(_, [fields])), M) is a
// MARGINALIZATION. For an explicit field-keyed product (keyword `joint` /
// record-of-draws), the marginal density is closed-form: the sum of just the
// SELECTED components' densities at the projected point (the unselected
// components integrate to 1 and drop). Non-product M, or iid/jointchain/relabel
// (index-remapping, out of scope), refuse.
// ---------------------------------------------------------------------------

#[test]
fn projection_over_keyword_joint_marginalizes() {
    // pushfwd(fn(get(_, ["a"])), joint(a = Normal, b = Exponential)) projects to
    // the {a} marginal: the Normal component only. b (Exponential) is
    // marginalized out — it must NOT contribute a density term.
    // Closed form: logdensityof(marginal, record(a = 0.5)) = logdensityof(Normal(0,1), 0.5).
    let p = pir(
        "j = joint(a = Normal(mu = 0.0, sigma = 1.0), b = Exponential(rate = 1.0))\n\
         pr = pushfwd(fn(get(_, [\"a\"])), j)\n\
         lp = logdensityof(pr, record(a = 0.5))",
    );
    // Exactly ONE scored component (the Normal), not two.
    assert_eq!(
        p.matches("builtin_logdensityof").count(),
        1,
        "marginal keeps only the selected Normal component:\n{p}"
    );
    // The kept Normal component is present; the marginalized-out Exponential is
    // gone entirely (its dead measure binding is swept to 0.0).
    assert!(
        p.contains("Normal"),
        "Normal (kept) component present:\n{p}"
    );
    assert!(
        !p.contains("Exponential"),
        "Exponential (marginalized-out) component absent:\n{p}"
    );
    // The projected point's field value (0.5) is scored — the marginal is the
    // Normal density at a = 0.5.
    assert!(p.contains("0.5"), "projected point 0.5 scored:\n{p}");
}

#[test]
fn projection_over_keyword_joint_two_fields_marginalizes_middle() {
    // Select {a, c} from a 3-field joint — the middle field b is marginalized
    // out. Two kept components (Normal + Gamma), the dropped one (Exponential)
    // absent.
    let p = pir("j = joint(a = Normal(mu = 0.0, sigma = 1.0), \
                           b = Exponential(rate = 1.0), \
                           c = Gamma(shape = 2.0, rate = 1.0))\n\
         pr = pushfwd(fn(get(_, [\"a\", \"c\"])), j)\n\
         lp = logdensityof(pr, record(a = 0.5, c = 0.7))");
    assert_eq!(
        p.matches("builtin_logdensityof").count(),
        2,
        "marginal keeps the two selected components (a, c):\n{p}"
    );
    assert!(
        !p.contains("Exponential"),
        "middle field b (Exponential) marginalized out:\n{p}"
    );
}

#[test]
fn projection_over_nonproduct_refuses() {
    // A projection over a NON-product measure (a bare Normal) has no explicit
    // product structure, so the marginal is not closed-form here — refuse
    // (§06 case 2 permits "numerically or static error"; we refuse).
    let e = determinize(&parse_infer(
        "pr = pushfwd(fn(get(_, [\"a\"])), Normal(mu = 0.0, sigma = 1.0))\n\
         lp = logdensityof(pr, record(a = 0.5))",
    ))
    .expect_err("projection over a non-product measure must refuse");
    assert!(e.reason.contains("field-keyed product"), "got: {e:?}");
}

#[test]
fn projection_over_iid_refuses() {
    // A projection over `iid` (positional / index-keyed product) needs index
    // remapping — out of scope for the field-keyed marginal here. Refuse with a
    // clear reason rather than mislower (noted follow-up).
    let e = determinize(&parse_infer(
        "m = iid(Normal(mu = 0.0, sigma = 1.0), 3)\n\
         pr = pushfwd(fn(get(_, [\"a\"])), m)\n\
         lp = logdensityof(pr, record(a = 0.5))",
    ))
    .expect_err("projection over iid must refuse (scoped to field-keyed products)");
    assert!(e.reason.contains("field-keyed product"), "got: {e:?}");
}

#[test]
fn projection_drops_unnormalized_component_refuses() {
    // §06 case 2's closed-form marginal ("unselected components integrate to 1
    // and drop") holds ONLY when each DROPPED component is a NORMALIZED
    // probability measure. Here the dropped field `b` is
    // `weighted(2.0, Exponential(rate=1.0))`, whose total mass is 2 (Mass::Finite,
    // not Mass::Normalized) — the true {a} marginal is
    // `logdensityof(Normal, a) + log(2.0)`, but dropping `b` unchecked would
    // silently omit the `+log(2.0)` factor. Refuse rather than mislower.
    let e = determinize(&parse_infer(
        "j = joint(a = Normal(mu = 0.0, sigma = 1.0), \
                   b = weighted(2.0, Exponential(rate = 1.0)))\n\
         pr = pushfwd(fn(get(_, [\"a\"])), j)\n\
         lp = logdensityof(pr, record(a = 0.5))",
    ))
    .expect_err(
        "projection dropping a non-normalized component must refuse, not silently \
         drop the log-mass",
    );
    assert!(format!("{e:?}").contains("refuse"), "got: {e:?}");
}

#[test]
fn projection_duplicate_field_refuses() {
    // `get(_, ["a", "a"])` selects the SAME field twice: building a sub-joint
    // with two `%field a` entries would double-count `a`'s density term
    // (`lower_keyword_joint` sums one term per named entry). Refuse rather than
    // silently double-count.
    let e = determinize(&parse_infer(
        "j = joint(a = Normal(mu = 0.0, sigma = 1.0), b = Exponential(rate = 1.0))\n\
         pr = pushfwd(fn(get(_, [\"a\", \"a\"])), j)\n\
         lp = logdensityof(pr, record(a = 0.5))",
    ))
    .expect_err("duplicate selected field must refuse, not double-count");
    assert!(format!("{e:?}").contains("refuse"), "got: {e:?}");
}

// §06 case 1's registry is a property of the FUNCTION, not of how it is spelled:
// `bijection`'s entry describes the annotated result as "a function that is
// semantically `f`". But a lambda body routes through `derive_chain`, whose per-op
// table carried only exp/log/neg/mul/divide/add/sub, so `x -> sqrt(x)` refused
// while the bare `sqrt` lowered — the same map, opposite outcomes. Note §06 calls
// sqrt a case of "`pow` with literal exponent", and `x -> pow(x, 0.5)` already
// lowered, which makes the asymmetry indefensible on the spec's own terms.
//
// Covers EVERY entry of the shared registry, not only the twelve that used to
// refuse: `exp`/`log`/`neg` were already in both paths, and pinning them here
// means a future entry reachable from only one path fails this test.
#[test]
fn lambda_and_bare_spellings_agree_across_the_registry() {
    // (forward, base whose support lies in the forward's §06 domain, query point).
    let cases = [
        ("exp", "Normal(mu = 0.0, sigma = 1.0)", "0.5"),
        ("log", "Gamma(shape = 2.0, rate = 1.0)", "0.5"),
        ("neg", "Normal(mu = 0.0, sigma = 1.0)", "0.5"),
        ("sqrt", "Gamma(shape = 2.0, rate = 1.0)", "1.5"),
        ("tanh", "Normal(mu = 0.0, sigma = 1.0)", "0.5"),
        ("atan", "Normal(mu = 0.0, sigma = 1.0)", "0.5"),
        ("sinh", "Normal(mu = 0.0, sigma = 1.0)", "0.5"),
        ("asinh", "Normal(mu = 0.0, sigma = 1.0)", "0.5"),
        ("expm1", "Normal(mu = 0.0, sigma = 1.0)", "0.5"),
        ("invlogit", "Normal(mu = 0.0, sigma = 1.0)", "0.5"),
        ("invprobit", "Normal(mu = 0.0, sigma = 1.0)", "0.5"),
        ("log10", "Gamma(shape = 2.0, rate = 1.0)", "0.2"),
        ("log1p", "Gamma(shape = 2.0, rate = 1.0)", "0.5"),
        ("logit", "Beta(alpha = 2.0, beta = 2.0)", "0.3"),
        ("probit", "Beta(alpha = 2.0, beta = 2.0)", "0.3"),
    ];
    let lower = |src: &str| determinize(&parse_infer(src)).map(|out| flatppl_flatpir::write(&out));
    for (op, base, point) in cases {
        let bare = lower(&format!(
            "b = pushfwd({op}, {base})\nlp = logdensityof(b, {point})"
        ));
        let lambda = lower(&format!(
            "b = pushfwd(x -> {op}(x), {base})\nlp = logdensityof(b, {point})"
        ));
        let bare = bare.unwrap_or_else(|e| panic!("bare `{op}` must lower: {e:?}"));
        let lambda = lambda.unwrap_or_else(|e| panic!("lambda `{op}` must lower: {e:?}"));
        assert_eq!(
            bare, lambda,
            "`{op}`: the two spellings are the same map per §06 and must lower identically\n\
             bare:\n{bare}\nlambda:\n{lambda}"
        );
    }
}

// GUARDRAIL: §06 case 1's domain restriction must survive the widening. A
// domain-restricted forward "additionally requires the base measure's support to
// lie within that domain; where it does not, density evaluation is refused rather
// than yielding a silently sub-probability measure." `log10` over a Normal base
// (support R, not posreals) must therefore refuse in BOTH spellings.
#[test]
fn domain_restricted_forward_over_wrong_support_still_refuses_both_spellings() {
    for form in ["log10", "x -> log10(x)"] {
        let src = format!(
            "b = pushfwd({form}, Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(b, 0.2)"
        );
        determinize(&parse_infer(&src)).expect_err(&format!(
            "`{form}` over a Normal base violates §06's domain restriction — must refuse"
        ));
    }
}

#[test]
fn registry_op_inside_a_composition_lowers_with_the_chain_rule() {
    // The registry share must hold at CHAIN DEPTH, not just for the one-op
    // spelling. `derive_chain` sums each op's LOCAL log-derivative at its OWN
    // OUTPUT, so for `f = tanh ∘ (2·)`:
    //   f_inv(y)  = atanh(y) / 2
    //   logvol(y) = log1p(−y²) + log|2|
    // which is the closed form: `f'(x) = 2·(1 − tanh²(2x))`, and at
    // `x = atanh(y)/2` the inner `tanh(2x)` IS `y`, so `log|f'| = log(1 − y²) +
    // log 2`. The `tanh` term therefore sits at the chain's OUTPUT (the query
    // point), and the affine one contributes a constant.
    //
    // A byte-equal pin against an explicit `bijection(f, f_inv, logvol)` is no
    // longer possible — an annotation's logvol is a function of the forward input,
    // applied at the preimage (§06 → "Engine contract for `pushfwd` density
    // evaluation"), so it could only reach `y` by re-applying `tanh`, the round trip
    // this spelling removes. The three
    // assertions below pin the same three things that pin caught: WHICH point each
    // term is taken at, that neither term is dropped, and that no term round-trips.
    let p = pir(
        "d = pushfwd(x -> tanh(2.0 * x), Normal(mu = 0.0, sigma = 1.0))\n\
         lp = logdensityof(d, 0.5)",
    );
    assert!(p.contains("builtin_logdensityof"), "got:\n{p}");
    // The base is scored at the preimage `atanh(y')/2`, `y'` the sanitised point.
    assert!(
        p.contains("(divide (%meta ((%scalar real) %fixed reals) (atanh (%meta"),
        "f_inv = atanh(y)/2 present:\n{p}"
    );
    // `tanh`'s term is `log1p(−y'²)` — the `pow` reads the gate's `ifelse` on the
    // QUERY point directly, not the preimage — and the affine term is log|2|.
    assert!(
        p.contains("(log1p (%meta ((%scalar real) %fixed reals) (neg (%meta ((%scalar real) %fixed reals) (pow (%meta ((%scalar real) %fixed reals) (ifelse")
            && p.contains("(log (%meta ((%scalar real) %fixed nonnegreals) (abs 2.0)))"),
        "chain-rule logvol log1p(−y²) + log|2| present, both terms:\n{p}"
    );
    // No round trip: `tanh` is applied only to the literal `2.0` inside the gate's
    // witness, never to a computed expression such as the preimage.
    assert!(
        !p.contains("(tanh (%meta"),
        "the forward `tanh` must not be re-applied to the inverse:\n{p}"
    );
}

// REGRESSION for a silent wrong density that lowered on main at 9ac4ae7. §06 case
// 1's domain restriction is about the forward's INPUT, but the guard used to test
// only the BASE support — so a composition whose base support satisfied `log`'s
// domain while the intervening op pushed the input OUT of it lowered, emitting a
// density for a map that is undefined there. Each case below scored a value
// through flatppl-js on main: `log(x - 5.0)` gave a clean finite -4.254296724642763
// with no error, when the pushforward of the full Gamma under a map undefined on
// x <= 5 carries total mass 0.0404 — a sub-probability measure whose properly
// normalised density is -1.046, so main was wrong by 3.21 nats. `log(log(x))` gave
// -1.402883223389705 the same way; the other two gave -Infinity.
//
// These four must refuse over a base whose support DOES satisfy the op's domain,
// and refuse for a reason naming that op and its domain — a bare "refuses" would
// also pass on an unrelated refusal (an unrecognised head, say), which would hide
// the defect coming back. The op-and-domain core is asserted rather than the exact
// branch wording because these same four must still refuse once interval
// propagation lands (the propagated input fails containment in `log`'s domain), and
// the wording will improve then.
#[test]
fn domain_restricted_forward_undefined_on_the_base_support_refuses() {
    for body in [
        "log(neg(x))",  // negates a positive base: log undefined on all of it
        "log(x - 5.0)", // undefined on x <= 5, ~96% of the Gamma(2,1) mass
        "log(log(x))",  // inner log is negative for x < 1
        "log(0.0 - x)", // reflected-sub spelling of the first case
    ] {
        let src = format!(
            "d = pushfwd(x -> {body}, Gamma(shape = 2.0, rate = 1.0))\n\
             lp = logdensityof(d, 0.5)"
        );
        let e = determinize(&parse_infer(&src)).expect_err(&format!(
            "`x -> {body}` over a positive base must refuse, not emit a density"
        ));
        let msg = format!("{e:?}");
        assert!(
            msg.contains("log") && msg.contains("the positive reals"),
            "`x -> {body}` must refuse for `log`'s domain, not some unrelated cause: {e:?}"
        );
    }
}

#[test]
fn domain_restricted_registry_op_inside_a_composition_refuses() {
    // §06 case 1's domain restriction is about the forward's INPUT. The base
    // measure's support bounds only the innermost op's input; an interior
    // domain-restricted op receives an intermediate value this pass does not
    // bound. `x -> log(neg(x))` over a POSITIVE base is the sharp case: the base
    // support satisfies `log`'s domain, yet `neg(x)` is negative on all of it, so
    // `log` is undefined everywhere and the emitted density would be pure
    // fiction. Refuse — with the composition (not the support) named as the
    // reason, so the two failure modes stay distinguishable.
    let e = determinize(&parse_infer(
        "d = pushfwd(x -> log(neg(x)), Gamma(shape = 2.0, rate = 1.0))\n\
         lp = logdensityof(d, 0.5)",
    ))
    .expect_err("a domain-restricted op inside a composition must refuse");
    let msg = format!("{e:?}");
    assert!(
        msg.contains("inside a composition"),
        "expected the composition branch, not the support branch: {e:?}"
    );
}

#[test]
fn scalar_logvolume_lowers_like_a_constant_function() {
    // §06 `bijection`: logvolume "may be a function or a scalar value".
    for (scalar, function) in [
        ("0.6931471805599453", "x -> 0.6931471805599453"),
        ("log(2.0)", "x -> log(2.0)"),
    ] {
        let model = |logvolume: &str| {
            format!(
                "y = elementof(reals)\ninputs = y\noutputs = logdensityof(pushfwd(\
                 bijection(x -> 2.0 * x, z -> z / 2.0, {logvolume}), Normal(1.0, 2.0)), y)"
            )
        };
        assert_eq!(pir(&model(scalar)), pir(&model(function)), "{scalar}");
    }
    let named = flatppl_syntax::print(
        &determinize(&parse_infer(
            "y = elementof(reals)\nlv = log(2.0)\n\
             double = bijection(x -> 2.0 * x, z -> z / 2.0, lv)\n\
             inputs = y\noutputs = logdensityof(pushfwd(double, Normal(2.0, 4.0)), y)",
        ))
        .expect("a named scalar logvolume must lower"),
    );
    assert!(named.contains("- lv"), "{named}");
}
