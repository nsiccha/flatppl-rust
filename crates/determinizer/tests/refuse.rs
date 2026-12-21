use flatppl_determinizer::determinize;

fn parse_infer(src: &str) -> flatppl_core::Module {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let _ = flatppl_infer::infer(&mut m);
    m
}

#[test]
fn tilt_without_a_mass_rule_refuses() {
    let model = parse_infer(
        "q = tilt(iid(Laplace(0, 1), 3), Lebesgue(zerosum(3)))\nlp = logdensityof(q, [-1, 0, 1])",
    );
    let error = determinize(&model).expect_err("tilt must not drop an unknown normalizer");
    assert!(error.reason.contains("sum law for Laplace"), "{error:?}");
}

#[test]
fn tilt_refuses_nonexchangeable_ordering_and_unknown_sum_laws() {
    for (source, set, reason) in [
        ("Normal.([1, 2, 3], 1)", "ordered", "requires iid"),
        ("iid(Dirac(1.0), 3)", "ordered", "continuous scalar law"),
        ("iid(StudentT(4), 3)", "zerosum", "sum law for StudentT"),
    ] {
        for query in ["logdensityof(q, [-1, 0, 1])", "rand(q, rnginit(0))"] {
            let model = parse_infer(&format!(
                "q = tilt({source}, Lebesgue({set}(3)))\nresult = {query}"
            ));
            let error = determinize(&model).expect_err("unsupported tilt must refuse");
            assert!(error.reason.contains(reason), "{error:?}");
        }
    }
}

/// Mass `1/n!` needs exchangeable draws without ties on a cone of their own
/// length. Every other restriction keeps the refusal.
#[test]
fn normalized_ordered_restriction_without_equal_orderings_refuses() {
    for (source, set) in [
        ("Normal.([1, 2, 3], 1)", "ordered(3)"),
        ("iid(Dirac(1.0), 3)", "ordered(3)"),
        ("iid(Poisson(2.0), 3)", "ordered(3)"),
        ("iid(Normal(0, 1), 3)", "ordered(4)"),
        (
            "iid(truncate(Normal(0, 1), interval(0, 1)), 3)",
            "ordered(3)",
        ),
        ("iid(Normal(0, 1), 3)", "zerosum(3)"),
        ("MvNormal([0.0, 0.0, 0.0], eye(3))", "ordered(3)"),
    ] {
        for query in ["logdensityof(q, [-1, 0, 1])", "rand(q, rnginit(0))"] {
            let model = parse_infer(&format!(
                "q = normalize(truncate({source}, {set}))\nresult = {query}"
            ));
            determinize(&model).expect_err(&format!("{source} on {set}: {query}"));
        }
    }
}

// Note: `rand` no longer refuses unconditionally — a single-draw
// `rand(lawof(record(x = draw(M))), rng)` now lowers to `builtin_sample`
// (`tests/sample_golden.rs::single_draw_samples_via_builtin_sample`). The
// construct-specific sample-side refuse tests (the intractable/deferred
// measure set, malformed `rand`/`draw` arity, etc.) live in the "sample path"
// section at the end of this file.

// Note: a variate-dependent (function) `weighted`/`logweighted` weight is NO
// LONGER refused — per §06 "Density of composed measures" the weight may be a function
// of the variate, so it
// is APPLIED at the variate (`log w(v)` / `ℓ(v)`). The structural apply-path tests
// live in `tests/numeric.rs` (`weighted_function_weight_oracle`,
// `logweighted_function_weight_oracle`).

// Note: keyword `joint(name = M, …)` (named components, record variate) is NO
// LONGER refused — it now lowers to `Σᵢ logdensityof(Mᵢ, v.nameᵢ)`, matching
// the positional form's independent-product rule but scored through the
// value record's fields rather than a `get0`-sliced `cat` vector (§04
// example, §06 "joint and iid"). The lowering-path tests live in
// `tests/density_golden.rs` (`keyword_joint_lowers_to_sum_of_field_densities`,
// `keyword_joint_missing_value_field_refuses`,
// `mixed_positional_keyword_joint_refuses`).

// A positional `joint` whose component is NON-SCALAR (here `iid(Normal, 2)`,
// measure domain array[2]) cannot use the `get0(v, i)` one-slot-per-component
// destructuring: it needs `cat`-slice routing, which is not built. The
// determiniser must REFUSE up front — the OLD code silently mislowered
// (destructured positionally as if scalar, dropping the extra slots), because
// the downstream `build_density_term` domain check compares against
// `get0(v, i)` (which infers to `%deferred`/`%unknown`) and so is skipped. The
// gate here reads each component's OWN measure domain kind, which IS known
// (refuse up front on a non-scalar joint component's measure domain).
#[test]
fn joint_nonscalar_component_refuses() {
    let src = "\
d = joint(iid(Normal(mu = 0.0, sigma = 1.0), 2), Normal(mu = 0.0, sigma = 1.0))
lp = logdensityof(d, [0.5, -0.3, 1.2])";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err("non-scalar joint component must refuse, not mislower");
    assert!(
        err.reason.contains("non-scalar"),
        "refusal explains the non-scalar component: {err:?}"
    );
    assert!(
        err.reason.contains("unsupported positional joint"),
        "refusal points at the unsupported positional joint: {err:?}"
    );
}

// A positional `joint` component whose measure-domain kind is UNKNOWN /
// `%deferred` — not confirmed non-scalar, just never resolved — must ALSO
// refuse (fail-closed), not lower via `get0(v, i)` on the strength of "no
// confirmed mismatch". `flatppl_infer::infer` is best-effort: an unrecognized
// builtin distribution name is left `%deferred` (a diagnostic is emitted, but
// inference does not hard-error), so `b`'s inferred type here is
// `Type::Deferred`, and `component_kind` in `lower_joint` is `None` for it.
// Before this fail-closed tightening, only a CONFIRMED non-scalar domain
// refused; an unresolved domain fell through unchecked and was lowered via
// `get0(v, i)` regardless of `b`'s true (unknown) arity — a mislowering hazard
// if `b` ever turned out to be non-scalar. Per refuse-don't-mislower, "unknown"
// must refuse exactly like "confirmed non-scalar".
#[test]
fn joint_deferred_domain_component_refuses() {
    let src = "\
b = SomeUndefinedDist(mu = 0.0, sigma = 1.0)
d = joint(b, Normal(mu = 0.0, sigma = 1.0))
lp = logdensityof(d, [0.5, -0.3])";
    let m = parse_infer(src);
    let err = determinize(&m)
        .expect_err("a joint component with an unresolved/deferred domain must refuse");
    assert!(
        err.reason
            .contains("cannot split the point into the required component shapes"),
        "refusal explains the missing component shapes: {err:?}"
    );
    assert!(
        err.reason.contains("unknown") || err.reason.contains("deferred"),
        "refusal names the unknown/deferred case, distinct from a confirmed-non-scalar one: {err:?}"
    );
}

// `normalize(truncate(<discrete base>, interval(lo, hi)))` sums the pmf over the
// atoms in the interval. `builtin_touniform` is the CDF only for a univariate
// continuous kernel (§07 "measure-eval-prims"), so a discrete base never takes the
// CDF-Z path. A sum longer than the enumeration cap refuses instead of emitting a
// thousand-term logsumexp, and names the cap rather than the continuous restriction.
#[test]
fn normalize_truncate_discrete_base_beyond_the_atom_cap_refuses() {
    let src = "\
d = normalize(truncate(Poisson(rate = 3.0), interval(0, 1000)))
lp = logdensityof(d, 5)";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err(
        "a 1001-atom normalizer must refuse, not emit an undefined builtin_touniform transport",
    );
    assert!(
        err.construct.contains("normalize"),
        "refusal names normalize: {err:?}"
    );
    assert!(
        err.reason.contains("at most 256 atoms"),
        "refusal names the atom cap: {err:?}"
    );
    assert!(
        !err.reason.contains("unnormalized"),
        "discrete base is normalized — refusal must NOT claim it is unnormalized: {err:?}"
    );
}

// `normalize(truncate(Normal, posreals))` — the truncation set is a NAMED set
// (`posreals`), not a literal `interval(lo, hi)` call. The CDF-Z path can only
// read off `lo`/`hi` from a literal `interval(...)` node, so this shape falls
// out of `truncate_shape` with `non_interval_truncation_set = true`. Before this
// fix that fell through to the generic "normalize of an unnormalized measure"
// refuse, which is misleading here — the base (`Normal`) IS normalized; the
// actual gap is that closed-form Z is only wired up for a literal interval
// bound. This pins the DISTINCT message naming the interval restriction.
#[test]
fn normalize_truncate_non_interval_set_refuses_with_distinct_message() {
    let src = "\
d = normalize(truncate(Normal(mu = 0.0, sigma = 1.0), posreals))
lp = logdensityof(d, 0.5)";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err(
        "normalize(truncate(<normalized base>, <named set>)) must refuse — closed-form Z is only \
         wired up for a literal interval(lo, hi) bound",
    );
    assert!(
        err.construct.contains("normalize"),
        "refusal names normalize: {err:?}"
    );
    assert!(
        err.reason.contains("interval(lo, hi)"),
        "refusal names the interval-only restriction: {err:?}"
    );
    assert!(
        !err.reason.contains("unnormalized"),
        "base is normalized — refusal must NOT claim it is unnormalized: {err:?}"
    );
}

// A DYNAMIC trajectory length has no static step count, and the mapped step
// pairs need a static extent — so the lowering refuses rather than pick a length.
// `n` here comes from a `load_data` table whose row count is declared but whose
// contents are not, so `lengthof` does not fold to a literal.
#[test]
fn kscan_dynamic_length_refuses() {
    let src = "\
xs = elementof(cartpow(reals, 4))
f = (s, x) -> Normal(s + x, 1.0)
t = draw(kscan(f, 0.0, xs))
lp = logdensityof(lawof(t), [0.1, 0.2, 0.3, 0.4])";
    let m = parse_infer(src);
    // `cartpow(reals, 4)` IS static, so this must LOWER — the guard below is the
    // real dynamic case; keep both so the static/dynamic split is pinned here.
    assert!(
        determinize(&m).is_ok(),
        "a statically-sized kscan over an exogenous input vector lowers"
    );

    let dynamic = "\
n_rows = elementof(posintegers)
xs = elementof(cartpow(reals, n_rows))
f = (s, x) -> Normal(s + x, 1.0)
t = draw(kscan(f, 0.0, xs))
lp = logdensityof(lawof(t), [0.1, 0.2, 0.3, 0.4])";
    let dm = parse_infer(dynamic);
    let err = determinize(&dm).expect_err("a dynamic-length kscan must refuse");
    assert!(
        err.construct.contains("kscan"),
        "refusal names kscan: {err:?}"
    );
    assert!(
        err.reason.contains("statically-resolved") && err.reason.contains("static-length"),
        "refusal names the static-length limit: {err:?}"
    );
}

// A GENUINELY dynamic iid size must still refuse (refuse-don't-mislower). The
// determiniser now resolves an iid's repeat count from its const-evaluated
// static domain shape (so a `lengthof(fixed_array)` size lowers), but an
// `external(posintegers)` count is runtime-determined — const-eval yields a
// `%dynamic` dim, not a static one — so the O(N) static unroll has no `N` and
// must refuse rather than guess a size.
#[test]
fn iid_dynamic_size_refuses() {
    let src = "\
n = external(posintegers)
d = iid(Normal(mu = 0.0, sigma = 1.0), n)
lp = logdensityof(d, [0.5, -0.3, 1.2])";
    let m = parse_infer(src);
    determinize(&m).expect_err("iid with a genuinely dynamic (external) size must refuse");
}

// Composed truncation base: `normalize(truncate(pushfwd(bij, Normal), S))`
// — a truncated log-normal-shaped base. The CDF-Z path emits
// `builtin_touniform(<head>, …)` for ANY builtin head, but `touniform` is the CDF
// only for a LEAF built-in distribution kernel (`Normal`, …), NOT a measure
// combinator (`pushfwd`, …): `builtin_touniform(pushfwd, …)` is an UNDEFINED
// transport (a static error, §07 "Measure kernel evaluation primitives"). The
// determiniser must REFUSE. (With current inference the composed base surfaces
// as `domain = %any`, so this shape happens to refuse via the
// discrete/multivariate arm; the leaf-constructor HEAD gate — which does not rely
// on downstream re-inference — is unit-tested directly in
// `density.rs::tests::normalize_truncate_composed_head_refuses_leaf_constructor_message`.
// This black-box test pins that a composed/pushfwd base is refused, not lowered.)
#[test]
fn normalize_truncate_pushfwd_base_refuses() {
    let src = "\
b = bijection(x -> add(x, 1.0), y -> sub(y, 1.0), z -> 0.0)
comp_base = pushfwd(b, Normal(mu = 0.0, sigma = 1.0))
d = normalize(truncate(comp_base, interval(1.0, 3.0)))
lp = logdensityof(d, 2.0)";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err(
        "normalize(truncate(<composed/pushfwd base>, …)) must refuse — touniform is undefined \
         for a measure-combinator head, not just discrete/multivariate leaf kernels",
    );
    assert!(
        err.construct.contains("normalize"),
        "refusal names normalize: {err:?}"
    );
}

// `logdensityof(M)` with the wrong arity. §06's density query is binary —
// `logdensityof(measure, variate)` — so a call with any argument count other than
// 2 (here a single-argument call, no variate) is not a well-formed density query.
// `flatppl_infer::infer` is best-effort and does not reject the arity, so the
// determiniser's own 2-arg guard at the `logdensityof` entry must REFUSE (naming
// `logdensityof`) rather than index a missing `args[1]`.
#[test]
fn logdensityof_wrong_arity_refuses() {
    let src = "\
a = draw(Normal(mu = 0.0, sigma = 1.0))
lp = logdensityof(lawof(record(a = a)))";
    let m = parse_infer(src);
    let err = determinize(&m)
        .expect_err("a non-binary logdensityof is not a well-formed density query — refuse");
    assert!(
        err.construct.contains("logdensityof"),
        "refusal names logdensityof: {err:?}"
    );
    assert!(
        err.reason.contains("2 args"),
        "refusal explains the binary-query arity: {err:?}"
    );
}

// `likelihoodof(K)` with the wrong arity. §06 constructs a likelihood as
// `likelihoodof(kernel, obs)` — binary. A call with any other arg count (here a
// single argument, no observation) is malformed. When such a likelihood reaches
// the likelihood-query entry (`logdensityof(L, θ)`), the determiniser's 2-arg
// guard inside `lower_likelihood_query` must REFUSE naming `likelihoodof`, rather
// than index a missing `obs` arg.
#[test]
fn likelihoodof_wrong_arity_refuses() {
    let src = "\
mu = elementof(reals)
k = kernelof(record(y = draw(Normal(mu = mu, sigma = 1.0))), mu = mu)
L = likelihoodof(k)
lp = logdensityof(L, record(mu = 2.0))";
    let m = parse_infer(src);
    let err = determinize(&m)
        .expect_err("a non-binary likelihoodof is not a well-formed likelihood — refuse");
    assert!(
        err.construct.contains("likelihoodof"),
        "refusal names likelihoodof: {err:?}"
    );
    assert!(
        err.reason.contains("2 args"),
        "refusal explains the (kernel, obs) arity: {err:?}"
    );
}

// Named kernel interfaces require the corresponding fields in a likelihood point.
#[test]
fn likelihoodof_named_interface_requires_its_parameter_fields() {
    for point in ["record(nonexistent = 2.0)", "2.0"] {
        let source = format!(
            "mu=elementof(reals)\nk=functionof(joint(y=Normal(mu,1)))\nL=likelihoodof(k,record(y=0.5))\nlp=logdensityof(L,{point})"
        );
        let error = determinize(&parse_infer(&source)).expect_err("the point must supply mu");
        assert!(error.reason.contains("missing a kernel input"), "{error:?}");
    }
}

// A MEASURE-side `record` built with POSITIONAL args instead of `%field name =`
// entries. The independent-product density rule pairs each measure component with
// the matching field of the value record by NAME (§06 "Density of composed
// measures"). A positional `record(draw(..))` carries no field names, so there is
// no key to pair against the value record — it is not a field-keyed product. The
// determiniser must REFUSE rather than mis-pair positionally.
#[test]
fn measure_record_with_positional_args_refuses() {
    let src = "\
a = draw(Normal(mu = 0.0, sigma = 1.0))
lp = logdensityof(lawof(record(a)), record(a = 0.5))";
    let m = parse_infer(src);
    let err = determinize(&m)
        .expect_err("a positional measure record is not a field-keyed product — refuse");
    assert!(
        err.reason.contains("field-keyed product"),
        "refusal explains the record is not field-keyed: {err:?}"
    );
}

// A VALUE-side `record` built with POSITIONAL args. The variate of an independent
// product is matched to the measure components BY FIELD NAME, so a positional
// value record (here `record(0.5)`, no field names) cannot be looked up per
// component. This is distinct from the measure-side positional refuse above — it
// fires on the value record after the measure record has already matched. The
// determiniser must REFUSE.
#[test]
fn value_record_with_positional_args_refuses() {
    let src = "\
a = draw(Normal(mu = 0.0, sigma = 1.0))
lp = logdensityof(lawof(record(a = a)), record(0.5))";
    let m = parse_infer(src);
    let err = determinize(&m)
        .expect_err("a positional value record has no field keys to match against — refuse");
    assert!(
        err.reason.contains("positional args"),
        "refusal explains the value record carries positional args: {err:?}"
    );
}

// `joint_likelihood` combines a POSITIONAL list of likelihoods (§06 "Combining
// likelihoods": `log L(θ) = Σᵢ log Lᵢ(θ)`). A KEYWORD form (`joint_likelihood(a
// = L1, b = L2)`, named components) has no §06 meaning of its own — unlike a
// keyword `joint(name = M, …)`, which DOES lower (§04/§06 record-variate
// form) — so it must refuse, not silently drop the named components or guess
// a combination order.
#[test]
fn joint_likelihood_keyword_form_refuses() {
    let src = "\
mu = elementof(reals)
g1 = Normal(mu = mu, sigma = 1.0)
g2 = Normal(mu = mu, sigma = 1.0)
L1 = likelihoodof(iid(g1, 1), [1.0])
L2 = likelihoodof(iid(g2, 1), [2.0])
L = joint_likelihood(a = L1, b = L2)
lp = logdensityof(L, record(mu = 0.0))";
    let m = parse_infer(src);
    let err = determinize(&m)
        .expect_err("keyword joint_likelihood (named components) has no §06 form — refuse");
    assert!(
        err.construct.contains("joint_likelihood"),
        "refusal names joint_likelihood: {err:?}"
    );
    assert!(
        err.reason.contains("keyword joint_likelihood") && err.reason.contains("§06 form"),
        "refusal explains the keyword form is not a §06 form: {err:?}"
    );
}

// Every `joint_likelihood` component must itself be a likelihood (typically
// `likelihoodof(K, obs)`, a name bound to one, or a nested `joint_likelihood`).
// A component that resolves to a BARE measure (`Normal(…)`, not wrapped in
// `likelihoodof`) cannot be scored as a per-component density at the shared θ,
// so the recursion through the per-likelihood lowering must refuse
// (refuse-don't-mislower) rather than treat the measure as a likelihood.
#[test]
fn joint_likelihood_non_likelihood_component_refuses() {
    let src = "\
mu = elementof(reals)
g1 = Normal(mu = mu, sigma = 1.0)
L1 = likelihoodof(iid(g1, 1), [1.0])
bare = Normal(mu = mu, sigma = 1.0)
L = joint_likelihood(L1, bare)
lp = logdensityof(L, record(mu = 0.0))";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err(
        "a joint_likelihood component that is a bare measure, not a likelihood, must refuse",
    );
    assert!(
        err.reason.contains("expected likelihoodof"),
        "refusal explains the component is not a likelihood: {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Sample path: the intractable / deferred split (§07 "rand"'s exclusion clause)
// ---------------------------------------------------------------------------
//
// `sample.rs`'s `lower_measure_sample` dispatcher used to fall through every
// unhandled measure-algebra op to one generic "unsupported measure construct"
// message. These tests pin EXPLICIT, distinct refusals instead, so a refusal
// tells the author WHY (spec-excluded as intractable vs. simply not built
// yet), not just THAT. §07 "rand" states a CRITERION, not a whitelist — it
// "does not support measures for which [efficient IID generation] is an
// intractable problem, especially measures involving non-constant weighting
// … or multivariate truncation" — and §13 "Refused constructs" names those
// same two shapes explicitly. Everything else this file pins as refused is
// deferred: not spec-excluded, simply unbuilt in this vertical.
//
// `weighted`/`logweighted`/`bayesupdate`, `truncate`, and the deferred
// combinators (`kchain`/`superpose`/`pushfwd`) all reach their
// refuse arm via `draw(<op>(...))` — the common surface shape — rather than
// via `lower_measure_sample`'s own dispatch match (which only sees these ops
// when they are NOT wrapped in `draw`: `lawof`'s direct argument, or an
// un-drawn measure sitting in a record field). `sample.rs::lower_draw`
// classifies its inner measure the same way for exactly this reason — see its
// doc comment.

// `d = draw(weighted(w, Normal(...)))`: a reweighted measure has no direct
// sampling recipe (realizing its law needs a change-of-measure algorithm —
// rejection/importance sampling, MCMC — out of scope for this MVP's exact
// sample lowering). `logweighted`/`bayesupdate` share the same arm/message
// (not separately tested — the match arm covers all three identically).
#[test]
fn sample_weighted_refuses() {
    let src = "\
s = rnginit(0)
w = functionof(mul(2.0, _x_), x = _x_)
m = weighted(w, Normal(mu = 0.0, sigma = 1.0))
d = draw(m)
draws = rand(lawof(record(d = d)), s)";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err("sampling a weighted measure is intractable — refuse");
    assert!(
        err.reason.contains("weighted") || err.reason.contains("intractable"),
        "refusal explains weighted's non-constant weighting is intractable to sample: {err:?}"
    );
}

// `lawof(c)` where `c` is a plain constant, not a draw: `lawof`'s OWN phase is
// deterministic (spec §04 "Phase of the reified law" — it absorbs the
// argument's stochasticity rather than propagating it), so the phase that must
// be checked is the ARGUMENT's. `c`'s phase is `Fixed`, not `Stochastic`: there
// is no generative `draw` subgraph for `rand` to re-run, so `rand` must refuse
// rather than echo the constant back out as a "sample".
#[test]
fn sample_lawof_of_nonstochastic_refuses() {
    let src = "\
s = rnginit(0)
c = 3.0
draws = rand(lawof(c), s)";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err("lawof of a non-stochastic value must refuse");
    assert!(
        err.reason.contains("stochastic"),
        "refusal names the non-stochastic arg: {err:?}"
    );
}

// `d = draw(truncate(MvNormal(...), S))`: the base is CONFIRMED multivariate
// (`truncate(base, S)` infers `base`'s own domain — an `array` here, from
// MvNormal's `VectorFromParam` domain). There is no general sampling recipe
// for an arbitrary multivariate truncated region (rejection sampling is not
// exact/closed-form in general), so this is intractable — a DIFFERENT
// classification from the univariate case (pinned separately below), which is
// plausible future work, just not yet built.
#[test]
fn sample_truncate_multivariate_refuses() {
    let src = "\
s = rnginit(0)
d = draw(truncate(MvNormal(mu = [0.0, 0.0], cov = eye(2)), interval(-1.0, 1.0)))
draws = rand(lawof(record(d = d)), s)";
    let m = parse_infer(src);
    let err = determinize(&m)
        .expect_err("sampling a multivariate truncated measure is intractable — refuse");
    assert!(
        err.reason.contains("multivariate") && err.reason.contains("intractable"),
        "refusal explains the multivariate truncation is intractable to sample: {err:?}"
    );
}

// `d = draw(truncate(Normal(...), S))`: the base is confirmed UNIVARIATE
// (`domain = Scalar(Real)`), so this is NOT the intractable multivariate case
// above — it falls into the deferred-combinator bucket (a closed-form or
// rejection-sampling recipe is plausible future work, simply not built in this
// vertical). Pins the OTHER branch of the truncate split, distinct from the
// multivariate one.
#[test]
fn sample_truncate_univariate_deferred_refuses() {
    let src = "\
s = rnginit(0)
d = draw(truncate(Normal(mu = 0.0, sigma = 1.0), interval(-1.0, 1.0)))
draws = rand(lawof(record(d = d)), s)";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err("univariate truncate sampling is not yet built — refuse");
    assert!(
        err.reason.contains("deferred"),
        "refusal explains the univariate truncate is deferred, not intractable: {err:?}"
    );
    assert!(
        !err.reason.contains("multivariate"),
        "univariate truncate must not be classified multivariate: {err:?}"
    );
}

// `d = draw(superpose(Normal(...), Normal(...)))`: `superpose` (measure
// addition) is not conceptually intractable — a later vertical could thread
// the rng through it — it is simply not built in this one (direct draws +
// record-of-draws + shared ancestors). `kchain` shares the
// identical match arm and message (not separately tested). `pushfwd` no longer
// shares that arm — a pushforward IS sampled in measure position (sample the
// base, apply the map: `sample_golden.rs::
// rand_of_pushfwd_samples_base_then_applies_map`), and `draw(pushfwd(...))` has
// its own fresh-draw refusal (`draw_of_pushfwd_over_existing_draws_refuses`).
#[test]
fn sample_deferred_combinator_refuses() {
    let src = "\
s = rnginit(0)
d = draw(superpose(Normal(mu = 0.0, sigma = 1.0), Normal(mu = 1.0, sigma = 1.0)))
draws = rand(lawof(record(d = d)), s)";
    let m = parse_infer(src);
    let err =
        determinize(&m).expect_err("sample lowering for superpose is deferred — refuse, not lower");
    assert!(
        err.reason.contains("deferred"),
        "refusal explains the combinator's sample lowering is deferred: {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Sample path: malformed-shape guards in `lower_rand`/`lower_draw` (Task 1)
// ---------------------------------------------------------------------------
//
// These guards shipped with Task 1 (`sample.rs::lower_rand`/`lower_draw`) but
// had no dedicated test — added here per the same TDD discipline as the rest
// of this file.

// `rand` takes exactly 2 args (measure, rng); a 1-arg call is malformed.
#[test]
fn sample_rand_wrong_arity_refuses() {
    let src = "\
s = rnginit(0)
draws = rand(s)";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err("rand with the wrong arity must refuse");
    assert!(
        err.reason.contains("rand expects 2 args"),
        "refusal explains the (measure, rng) arity: {err:?}"
    );
}

// A `rand` whose measure is a bare closed measure (`rand(Normal(...), s)`) is
// NOT refused — §07 types the second argument as "a closed measure `m`" and §06
// makes a primitive constructor call a nullary kernel, i.e. closed. That golden
// lives in `sample_golden.rs::rand_of_a_bare_closed_measure_samples`; the
// refusal that used to sit here pinned the missing-`lawof` gate as a
// requirement, which §07 contradicts. What DOES still refuse in that vicinity
// is an un-drawn measure in a record FIELD — see
// `undrawn_measure_in_a_record_field_still_refuses` below.

// `draw` takes exactly 1 arg (the measure); a 2-arg call is malformed.
//
// INFERENCE now owns this refusal: §04 "Calling conventions" gives `draw` "One
// distinguished input", and `infer::ops::special_arity_check` reports that with a
// source location, so the binding is `%failed` before the determiniser sees it.
// The old assertion read the determiniser's own "draw expects 1 arg" message,
// which is no longer reached — the sample leaf is not visited at all. The
// determiniser's refusal is still asserted below, because a `%failed` node must
// never lower; only the WHICH-pass-caught-it changed, and it moved earlier.
#[test]
fn sample_draw_wrong_arity_refuses() {
    let src = "\
s = rnginit(0)
x = draw(Normal(mu = 0.0, sigma = 1.0), Normal(mu = 1.0, sigma = 1.0))
draws = rand(lawof(record(x = x)), s)";
    let mut m = flatppl_syntax::parse(src).unwrap();
    let diags = flatppl_infer::infer(&mut m);
    assert!(
        diags
            .iter()
            .any(|d| d.message.contains("`draw` takes 1 input")),
        "inference reports the 1-arg draw shape with a location: {diags:?}"
    );
    determinize(&m).expect_err("draw with the wrong arity must refuse");
}

// `draw(M)` where `M` is a constructor call with MORE positional args than the
// constructor has parameters (`Normal(0.0, 1.0, 2.0)` — 3 args, 2 params) cannot
// bind by position, so `split_kernel_constructor` returns `None` and the sample
// leaf refuses rather than dropping the extra arg. (A well-formed positional
// constructor DOES lower — see
// `sample_golden::sample_draw_positional_constructor_lowers_same_as_keyword`.)
#[test]
fn sample_draw_over_arity_positional_constructor_refuses() {
    let src = "\
s = rnginit(0)
x = draw(Normal(0.0, 1.0, 2.0))
draws = rand(lawof(record(x = x)), s)";
    let m = parse_infer(src);
    let err = determinize(&m)
        .expect_err("more positional args than parameters is not a valid sample leaf — refuse");
    assert!(
        err.reason.contains("built-in kernel constructor"),
        "refusal explains the constructor-shape requirement: {err:?}"
    );
}

// `draw(M)` where `M` binds a parameter BOTH positionally and by keyword
// (`Normal(0.0, mu = 1.0)` — `mu` bound twice) is a §04 double-bind (static
// error); `split_kernel_constructor` refuses rather than emit a record with
// duplicate `mu` fields.
#[test]
fn sample_draw_double_bound_constructor_refuses() {
    let src = "\
s = rnginit(0)
x = draw(Normal(0.0, mu = 1.0))
draws = rand(lawof(record(x = x)), s)";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err(
        "a parameter bound positionally and by keyword is not a valid sample leaf — refuse",
    );
    assert!(
        err.reason.contains("built-in kernel constructor"),
        "refusal explains the constructor-shape requirement: {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Sample path: an inline-hierarchical shared latent (untested boundary, T3 M6)
// ---------------------------------------------------------------------------
//
// `record(c = draw(Normal(mu = mu, sigma = 1.0)))` where `mu = draw(Normal(0,
// 10))` is a SEPARATE latent binding, referenced only from INSIDE the record
// field's INLINE draw (not via a `(%ref self mu)` field of its own, and not
// via a named binding consuming `mu` — c's own draw is written inline). Task
// 3's shared-latent detection (`field_draw_binding`/
// `requires_shared_binding_rewrite`) only recognizes a field whose OWN value
// is `(%ref self <draw-binding>)`; an inline `draw(...)` field value returns
// `None` from `field_draw_binding`, so this shape is NOT detected as
// hierarchical and takes the independent-draws fold instead. That fold DOES
// correctly sample `c`'s inline draw (its kernel input keeps its
// `(%ref self mu)`, unresolved) — but `mu`'s OWN `draw`-binding is never
// visited (nothing in the record's own field-list references `mu` directly),
// so it survives the `rand` lowering as a bare, un-sampled, Stochastic-phase
// `draw(...)` binding. The determiniser's own residual-measure-layer sweep
// (`driver.rs`'s next scan iteration) then finds it and refuses with the
// generic "no determinization rule" message — SAFE (no silent mislowering:
// `mu` is never smuggled through as a `%deferred`/un-sampled ref), but
// previously untested. This pins that the boundary refuses cleanly rather than
// silently drops `mu`'s stochasticity.
#[test]
fn sample_inline_hierarchical_shared_latent_refuses() {
    let src = "\
s = rnginit(0)
mu = draw(Normal(mu = 0.0, sigma = 10.0))
draws = rand(lawof(record(c = draw(Normal(mu = mu, sigma = 1.0)))), s)";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err(
        "an inline-hierarchical shared latent (mu referenced only from inside c's inline draw) \
         must refuse cleanly, not silently drop mu's stochasticity",
    );
    assert!(
        err.construct.contains("draw"),
        "refusal names the un-sampled mu draw binding: {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Sample path: destructured / rng-threaded `rand` lowers to a tuple
// ---------------------------------------------------------------------------
//
// `lower_rand` used to implement ONLY the value-terminal convention, refusing
// a destructured result rather than risk a silent mislowering (see git
// history for the prior `destructured_rand_refuses`/
// `get0_tuple_projection_of_rand_refuses` shape of this guard). It now builds
// the full spec §07 `tuple(value, new_rstate)` when the result is
// destructured (`rand_result_is_destructured`, `crates/determinizer/src/
// sample.rs`), so the parser's `v, s2 = rand(...)` multi-LHS sugar
// (`lower_decomposition`, `crates/syntax/src/parser.rs` — desugars to `__0x1 =
// rand(...); v = get(__0x1, 1); s2 = get(__0x1, 2)`, 1-based integer-literal
// `get` projections off the synthetic tmp binding) resolves against a real
// tuple instead of indexing an erased one. These goldens (the direct
// decomposition, the realistic "thread the rng across two draws" shape the
// spec's own §07 example uses, and the 0-based `get0` spelling) are pinned
// here since they are the exact shapes the former refusal guarded; full
// tuple-lowering coverage lives in `tests/sample_golden.rs`.
#[test]
fn destructured_rand_in_refuse_suite_lowers_to_tuple() {
    let src = "\
s = rnginit(0)
x = draw(Normal(mu = 0.0, sigma = 1.0))
v, s2 = rand(lawof(record(x = x)), s)";
    let m = parse_infer(src);
    let out = determinize(&m).expect("a destructured rand must lower to a tuple");
    let pir = flatppl_flatpir::write(&out);
    assert!(
        pir.contains("(tuple "),
        "expected tuple(value, advanced_rng):\n{pir}"
    );
    assert!(
        pir.contains("builtin_sample"),
        "expected a builtin_sample under the tuple:\n{pir}"
    );
    assert!(
        flatppl_determinizer::is_flatpdl(&out).is_ok(),
        "must be FlatPDL:\n{pir}"
    );
}

// The realistic "thread the rng across two draws" shape the spec's own §07
// example uses: `s2` (the first `rand`'s advanced rngstate) is destructured
// out and threaded into a second `rand`. Neither draw trips §07 "rand"'s
// exclusion clause, and both are shapes this vertical builds (single-draw
// records); now the destructuring of the first `rand`'s result lowers too, so
// the whole chain lowers.
#[test]
fn destructured_rand_rng_threaded_into_second_rand_lowers() {
    let src = "\
s = rnginit(0)
x = draw(Normal(mu = 0.0, sigma = 1.0))
v, s2 = rand(lawof(record(x = x)), s)
y = draw(Normal(mu = 1.0, sigma = 1.0))
w = rand(lawof(record(y = y)), s2)";
    let m = parse_infer(src);
    let out = determinize(&m)
        .expect("threading a destructured rand's rngstate into a second rand must lower");
    let pir = flatppl_flatpir::write(&out);
    assert_eq!(
        pir.matches("builtin_sample").count(),
        3,
        "two logical samples; the first's shared (value, rng) tuple is re-expanded once more \
         where its rng feeds the second sample (no CSE in the writer):\n{pir}"
    );
    assert!(
        flatppl_determinizer::is_flatpdl(&out).is_ok(),
        "must be FlatPDL:\n{pir}"
    );
}

// `get0(draws, 0)` / `get0(draws, 1)` — the 0-based spelling of the same
// tuple-projection shape a user could write directly (without the `v, s2 =`
// decomposition sugar, which always emits 1-based `get`). Same dispatch,
// same tuple.
#[test]
fn get0_tuple_projection_of_rand_lowers() {
    let src = "\
s = rnginit(0)
x = draw(Normal(mu = 0.0, sigma = 1.0))
draws = rand(lawof(record(x = x)), s)
v = get0(draws, 0)";
    let m = parse_infer(src);
    let out = determinize(&m)
        .expect("get0(draws, 0) is a tuple-slot projection and must lower against a real tuple");
    let pir = flatppl_flatpir::write(&out);
    assert!(
        pir.contains("(tuple "),
        "expected tuple(value, advanced_rng):\n{pir}"
    );
    assert!(
        pir.contains("builtin_sample"),
        "expected a builtin_sample under the tuple:\n{pir}"
    );
    assert!(
        flatppl_determinizer::is_flatpdl(&out).is_ok(),
        "must be FlatPDL:\n{pir}"
    );
}

// A record-field STRING selector on a value-terminal rand's result
// (`get(draws, "mu")` / `draws.mu`) is NOT a tuple projection — `get_type`
// keys record-field access on `Node::Lit(Scalar::Str(_))`, never
// `Scalar::Int` — so it must NOT trip the destructuring guard. This is the
// "record fields accessed by string selector" shape the fix must not
// over-refuse (the value-terminal convention must keep lowering).
#[test]
fn value_terminal_rand_field_access_by_string_still_lowers() {
    let src = "\
s = rnginit(0)
mu = draw(Normal(mu = 0.0, sigma = 1.0))
draws = rand(lawof(record(mu = mu)), s)
out = draws.mu";
    let m = parse_infer(src);
    let out = determinize(&m)
        .expect("a string-selector field access on a value-terminal rand must still lower");
    let pir = flatppl_flatpir::write(&out);
    assert!(
        pir.contains("builtin_sample"),
        "the single draw still lowers to builtin_sample:\n{pir}"
    );
    assert!(
        !pir.contains("(draw ") && !pir.contains("(lawof ") && !pir.contains("(rand "),
        "measure/sample-surface layer eliminated:\n{pir}"
    );
    assert!(
        flatppl_determinizer::is_flatpdl(&out).is_ok(),
        "must be FlatPDL:\n{pir}"
    );
}

// A record law whose fields are functions of FEWER distinct draws than there are
// fields has NO density, and the determiniser must say so rather than invent a
// number. `record(a = y, b = y)` is the pushforward of a 1-D absolutely continuous
// measure under t -> (t, t): its law is carried by the diagonal of R^2, a
// lambda_2-null set, so it is not absolutely continuous w.r.t. lambda_2 and by
// Radon-Nikodym no density exists. Before this guard the determiniser emitted
// `add(builtin_logdensityof(...), builtin_logdensityof(...))` and exited 0 —
// byte-identical to the output for two INDEPENDENT draws (see
// `density_golden.rs::distinct_draws_still_lower_to_sum`).
#[test]
fn duplicate_draw_across_fields_refuses() {
    let src = "\
y = draw(Normal(mu = 0.0, sigma = 1.0))
lp = logdensityof(lawof(record(a = y, b = y)), record(a = 0.5, b = 0.5))";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err("k > n record law has no density — must refuse");
    assert!(
        err.reason.contains("distinct draw"),
        "refusal explains fewer distinct draws than fields: {err:?}"
    );
}

// Same defect reached through a transformed field: `record(a = y, b = exp(y))` is
// carried by the curve {(t, e^t)} in R^2, also lambda_2-null. The transform makes
// no difference — what matters is that both fields resolve to the SAME draw.
#[test]
fn duplicate_draw_via_transformed_field_refuses() {
    let src = "\
y = draw(Normal(mu = 0.0, sigma = 1.0))
s = exp(y)
lp = logdensityof(lawof(record(a = y, b = s)), record(a = 0.5, b = 1.6487212707001282))";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err("transformed duplicate is still k > n — must refuse");
    assert!(
        err.reason.contains("distinct draw"),
        "refusal explains fewer distinct draws than fields: {err:?}"
    );
}

// GUARDRAIL, must stay green for the life of this branch. A derived field over two
// draws is k=3 > n=2, rank-deficient, and §06 "Engine contract for pushfwd density
// evaluation" case 3 independently mandates a static error for a map that is
// neither in the known-bijection registry nor a structural projection. Task 3
// widens the field-shape test; this test is what proves the widening did not
// legitimise a singular joint.
#[test]
fn derived_field_over_two_draws_still_refuses() {
    let src = "\
y1 = draw(Normal(mu = 0.0, sigma = 1.0))
y2 = draw(Normal(mu = 0.0, sigma = 1.0))
d = y1 - y2
lp = logdensityof(lawof(record(a = y1, b = y2, d = d)), record(a = 0.5, b = 0.25, d = 0.25))";
    let m = parse_infer(src);
    determinize(&m).expect_err("k=3 > n=2 has no density — must refuse");
}

// A field reaching TWO draws breaks the diagonality that makes the distinct-draw check
// equivalent to a rank check, so it refuses until the guard computes a real rank. Both
// spellings below are k = n = 2 with rank J_Φ < 2 over `s = y1 + y2`, so neither has a
// density:
//
// * `record(a = s, b = y1)` — a per-field reading that resolved `a` to one site would see
//   two DISTINCT sites and admit a singular joint;
// * `record(a = s, b = s)` — rank 1 against n = 2.
#[test]
fn field_over_two_draws_refuses() {
    for query in [
        "lp = logdensityof(lawof(record(a = s, b = y1)), record(a = 0.5, b = 0.25))",
        "lp = logdensityof(lawof(record(a = s, b = s)), record(a = 0.5, b = 0.25))",
    ] {
        let src = format!(
            "\
y1 = draw(Normal(mu = 0.0, sigma = 1.0))
y2 = draw(Normal(mu = 0.0, sigma = 1.0))
s = y1 + y2
{query}"
        );
        let m = parse_infer(&src);
        let err = determinize(&m).expect_err(&format!(
            "a field over two draws needs a rank test — must refuse: {query}"
        ));
        assert!(
            err.reason.contains("rank") || err.reason.contains("more than one draw"),
            "refusal explains the multi-draw field, not invertibility ({query}): {err:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Sample path: what admitting a composed measure must NOT admit
// ---------------------------------------------------------------------------

// The guardrail for admitting a bare closed measure in MEASURE position: a record FIELD
// holding an un-drawn measure must still refuse, or this would sample a variate the model
// never declared. `lower_measure_sample` keeps refusing; only the measure-position entry
// point gained the leaf case.
//
// The record MUST also contain a real draw (`y`). Without one it is not
// Stochastic-phase, so the `lawof` arm's phase check refuses BEFORE the per-field fold
// runs and the guardrail goes vacuous — green even if the constructor leaf moved into
// `lower_measure_sample`. Hence also the assertion on `construct`/`reason` rather than on
// a non-empty refusal.
#[test]
fn undrawn_measure_in_a_record_field_still_refuses() {
    let src = "\
s = rnginit([42, 0, 0, 0])
y = draw(Normal(mu = 0.0, sigma = 1.0))
draws = rand(lawof(record(y = y, a = Normal(mu = 0.0, sigma = 1.0))), s)";
    let m = parse_infer(src);
    let err = determinize(&m)
        .expect_err("an un-drawn measure in a record field is not a variate — must refuse");
    assert!(
        err.construct.contains("Normal"),
        "refusal names the un-drawn constructor sitting in the field, not the record \
         or the lawof: {err:?}"
    );
    assert!(
        err.reason.contains("unsupported measure construct"),
        "the refusal comes from the per-field dispatcher, not the lawof phase check — \
         a 'not stochastic-phase' reason here would mean the fold was never reached and \
         this guardrail is vacuous: {err:?}"
    );
    assert!(
        !err.reason.contains("stochastic-phase"),
        "the record IS stochastic-phase (field y is a draw), so the phase check must \
         not be what refuses: {err:?}"
    );
}

// `draw(pushfwd(...))` is NOT a spelling of "a deterministic function of the
// existing draws": per §04 `draw` introduces a FRESH stochastic node, so `d` here
// would be independent of y1/y2, not equal to their difference. Lowering it by
// reusing the existing samples would emit a silently wrong joint, so it stays
// refused — and the message must explain the fresh-draw semantics rather than
// implying the construct is unsupported.
#[test]
fn draw_of_pushfwd_over_existing_draws_refuses() {
    let src = "\
s = rnginit([42, 0, 0, 0])
y1 = draw(Normal(mu = 0.0, sigma = 1.0))
y2 = draw(Normal(mu = 0.0, sigma = 1.0))
d = draw(pushfwd(r -> get(r, \"y1\") - get(r, \"y2\"), lawof(record(y1 = y1, y2 = y2))))
draws = rand(lawof(record(y1 = y1, y2 = y2, d = d)), s)";
    let m = parse_infer(src);
    let err = determinize(&m).expect_err("draw of a pushfwd is a FRESH draw — must refuse");
    assert!(
        err.reason.contains("fresh"),
        "refusal explains the fresh-draw semantics: {err:?}"
    );
}

// A scalar builtin cannot consume a whole record variate. The structural
// FlatPDL gate alone would admit exp(record(...)), so sampling must refuse it.
#[test]
fn rand_of_pushfwd_bare_builtin_map_over_record_refuses() {
    let src = "\
s = rnginit([42, 0, 0, 0])
y1 = draw(Normal(mu = 0.0, sigma = 1.0))
draws = rand(pushfwd(exp, lawof(record(y = y1))), s)";
    let m = parse_infer(src);
    let err = determinize(&m)
        .expect_err("a bare builtin map over a record variate must refuse, not emit exp(record)");
    assert!(
        err.reason.contains("bare built-in"),
        "refusal names the unsupported builtin argument: {err:?}"
    );
}
