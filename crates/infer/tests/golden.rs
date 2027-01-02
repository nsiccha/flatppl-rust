//! Inference golden tests against the spec-§11 annotated FlatPIR fixtures.
//!
//! The bare and annotated fixture pairs are both spec-sourced (no engine
//! oracle): inference over the bare module must reproduce the annotated one.
//! Comparison is in canonical written form, so hand-formatting in the fixture
//! files cannot confound. `model.flatpir` needs cross-module inference for
//! its `L` binding (`load_module` is deferred until multi-file fixtures
//! exist), so it is checked binding-by-binding with the gap explicit.

use std::fs;
use std::path::PathBuf;

use flatppl_infer::{Severity, infer};

fn fixture(name: &str) -> String {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "../../fixtures/flatpir", name]
        .iter()
        .collect();
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()))
}

/// helpers.flatpir is single-module: inference must reproduce the annotated
/// golden exactly (canonical form).
#[test]
fn helpers_inference_matches_spec_golden() {
    let mut module = flatppl_flatpir::read(&fixture("helpers.flatpir")).unwrap();
    let diags = infer(&mut module);
    let errors: Vec<_> = diags
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");

    let annotated = flatppl_flatpir::read(&fixture("helpers-annotated.flatpir")).unwrap();
    assert_eq!(
        flatppl_flatpir::write(&module),
        flatppl_flatpir::write(&annotated),
        "inferred annotations diverge from the spec golden"
    );
}

/// model.flatpir: every single-module binding matches the golden. The `L`
/// binding references `helpers.obs_kernel` via a cross-module ref; when no
/// bundle is supplied (`infer` uses an empty one) the resolution fails with an
/// anchored error ("not found") and `L`'s type is `%failed`: a failed argument fails
/// the call that receives it.
#[test]
fn model_inference_single_module_part() {
    let mut module = flatppl_flatpir::read(&fixture("model.flatpir")).unwrap();
    let diags = infer(&mut module);
    let out = flatppl_flatpir::write(&module);

    for expected in [
        "(%meta (%module %fixed %unknown) (load_module",
        "(%meta ((%scalar real) %parametric reals) (elementof reals))",
        "(%meta ((%scalar real) %stochastic reals) (draw",
        "(%meta ((%measure (%domain (%scalar real)) (%mass %normalized)) %fixed reals) (Normal",
        "(%meta ((%scalar real) %stochastic reals) (add",
        "(%meta ((%failed \"cross-module resolution\") %fixed %unknown) (likelihoodof",
    ] {
        assert!(out.contains(expected), "missing `{expected}` in:\n{out}");
    }
    // With cross-module resolution active, a missing bundle entry is an error.
    assert!(
        diags
            .iter()
            .any(|d| d.severity == Severity::Error && d.message.contains("not found")),
        "expected a not-found error for the missing bundle dependency, got: {diags:?}"
    );
}

// ---- unit tests over surface snippets ----

fn infer_src(src: &str) -> (flatppl_core::Module, Vec<flatppl_infer::Diagnostic>) {
    let mut module = flatppl_syntax::parse(src).unwrap();
    let diags = infer(&mut module);
    (module, diags)
}

fn meta_of(src: &str, needle: &str) -> String {
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    let line = out
        .lines()
        .find(|l| l.contains(needle))
        .unwrap_or_else(|| panic!("no line containing `{needle}` in:\n{out}"));
    line.trim().to_string()
}

#[test]
fn arithmetic_promotion() {
    // int ⊔ int = int; real dominates; divide is real division.
    assert!(meta_of("x = 1 + 2", "add").contains("(%scalar integer)"));
    assert!(meta_of("x = 1 + 2.0", "add").contains("(%scalar real)"));
    assert!(meta_of("x = 1 / 2", "divide").contains("(%scalar real)"));
    assert!(meta_of("x = 1 < 2", "lt").contains("(%scalar boolean)"));
}

/// `divide(a, b)` is structural, not a constant real: it promotes its two
/// operands (spec §07 "scalars (real or complex)"). Real/real → real, but if
/// either operand is complex the quotient is complex. The legacy always-Real
/// rule (and the briefly-mistaken catalogue row) would type this as real.
#[test]
fn divide_promotes_complex_operands() {
    // real / real → real (the established case).
    assert!(meta_of("x = 1.0 / 2.0", "divide").contains("(%scalar real)"));
    // complex / complex → complex.
    let m = meta_of(
        "z = divide(complex(1.0, 2.0), complex(3.0, 4.0))",
        "(divide",
    );
    assert!(m.contains("(%scalar complex)"), "got: {m}");
    // mixed real / complex → complex (promotion across operands).
    let m = meta_of("z = divide(2.0, complex(3.0, 4.0))", "(divide");
    assert!(m.contains("(%scalar complex)"), "got: {m}");
}

/// `mean(xs)` is structural, not a constant real: it reduces to the array's
/// element type (spec §07 Reductions "real/complex arrays"). A real array
/// gives a real mean; a complex array gives a complex mean. The legacy
/// always-Real rule would type the complex case as real.
#[test]
fn mean_reduces_to_element_type() {
    // real array → real mean.
    let m = meta_of("x = mean([1.0, 2.0, 3.0])", "(mean");
    assert!(m.contains("(%scalar real)"), "got: {m}");
    // complex array → complex mean.
    let m = meta_of("x = mean([complex(1.0, 2.0), complex(3.0, 4.0)])", "(mean");
    assert!(m.contains("(%scalar complex)"), "got: {m}");
}

#[test]
fn phases_follow_the_ancestor_rule() {
    let src = "a = elementof(reals)\nb ~ Normal(0.0, 1.0)\nc = a + b\nd = 1 + 2";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(out.contains("(%meta ((%scalar real) %parametric reals) (elementof reals))"));
    assert!(out.contains("(%meta ((%scalar real) %stochastic reals) (draw"));
    // c joins parametric ⊔ stochastic = stochastic.
    assert!(
        out.contains(
            "(%meta ((%scalar real) %stochastic reals) (add (%ref self a) (%ref self b)))"
        ),
        "got:\n{out}"
    );
    assert!(out.contains("(%meta ((%scalar integer) %fixed integers) (add 1 2))"));
}

#[test]
fn containers_and_access() {
    assert!(meta_of("v = [1.0, 2.0, 3.0]", "vector").contains("(%array 1 (3) (%scalar real))"));
    let src = "r = record(mu = 0.0, n = 3)\nx = r.mu";
    assert!(meta_of(src, "(get ").contains("(%scalar real)"));
    let src = "t = (1.0, true)\nx = t[2]";
    assert!(meta_of(src, "(get ").contains("(%scalar boolean)"));
}

#[test]
fn iid_static_count_shapes_the_domain() {
    let needle = "(iid";
    let meta = meta_of("x ~ iid(Normal(0.0, 1.0), 3)", needle);
    assert!(
        meta.contains("(%measure (%domain (%array 1 (3) (%scalar real))) (%mass %normalized))"),
        "got: {meta}"
    );
}

#[test]
fn fixed_is_identity_for_type_and_valueset() {
    // `fixed(x)` ≡ `identity(x)` (spec §03, a tooling hint): type, phase, and
    // value set all ride through the wrapper — no `%deferred`, no lost value set.
    let m = meta_of("p = elementof(posreals)\nx = fixed(p)", "(fixed");
    assert!(
        m.contains("(%scalar real)"),
        "type must ride through, got: {m}"
    );
    assert!(
        m.contains("posreals"),
        "value set must ride through, got: {m}"
    );
    assert!(!m.contains("%deferred"), "fixed must not defer, got: {m}");
}

#[test]
fn joint_likelihood_unions_inputs_and_cats_obstype() {
    // joint_likelihood(L1, L2) ≡ likelihoodof(joint(models), cat(obs)) (spec §06):
    // its inputs are the union of the components', and its obstype is the §06
    // cat-composition of theirs — two scalar observations → a length-2 vector,
    // NOT a tuple.
    let src = "\
mu = elementof(reals)
nu = elementof(reals)
m1 = functionof(Normal(mu = mu, sigma = 1.0), mu = mu)
m2 = functionof(Normal(mu = nu, sigma = 0.5), nu = nu)
L1 = likelihoodof(m1, 1.5)
L2 = likelihoodof(m2, 3.2)
L = joint_likelihood(L1, L2)";
    let m = meta_of(src, "(joint_likelihood");
    assert!(
        m.contains("(%inputs mu nu)"),
        "inputs must be the union, got: {m}"
    );
    assert!(
        m.contains("(%obstype (%array 1 (2) (%scalar real)))"),
        "obstype must be cat(obs) = a length-2 real vector, got: {m}"
    );
}

#[test]
fn reference_cycle_is_an_error() {
    let (module, diags) = infer_src("x = y + 1\ny = x + 1");
    assert!(
        diags
            .iter()
            .any(|d| d.severity == Severity::Error && d.message.contains("reference cycle")),
        "got: {diags:?}"
    );
    let out = flatppl_flatpir::write(&module);
    assert!(out.contains("%failed"), "got:\n{out}");
}

/// An op with no type rule defers honestly rather than guessing.
///
/// The op must be a REAL built-in — `sort` is a keyword-list built-in with no type
/// rule. An invented name (this test used `frobnicate`) is an
/// unresolvable name under spec §04 "Name resolution" and errors instead of
/// deferring, which would make this a test of the wrong thing. See
/// `tests/unbound_name.rs` for the two behaviours side by side.
#[test]
fn unknown_op_is_an_honest_gap() {
    let (module, diags) = infer_src("x = sort([2, 1])");
    assert!(
        diags
            .iter()
            .any(|d| d.severity == Severity::Note && d.message.contains("no type rule for `sort`")),
        "got: {diags:?}"
    );
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%meta (%deferred %fixed %unknown) (sort "),
        "got:\n{out}"
    );
}

// ---- inference levels ----

#[test]
fn level_phase_annotates_no_types() {
    let mut module = flatppl_syntax::parse("a = elementof(reals)\nb ~ Normal(a, 1.0)").unwrap();
    flatppl_infer::infer_with(&mut module, flatppl_infer::Level::Phase);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%meta (%deferred %stochastic %deferred) (draw"),
        "got:\n{out}"
    );
    assert!(
        !out.contains("%scalar"),
        "types must not be annotated:\n{out}"
    );
}

#[test]
fn level_shape_resolves_fixed_dims() {
    let src = "J = 8\nx ~ iid(Normal(0.0, 1.0), J)";
    // Type level: the computed count stays dynamic.
    let mut m = flatppl_syntax::parse(src).unwrap();
    flatppl_infer::infer_with(&mut m, flatppl_infer::Level::Type);
    assert!(
        flatppl_flatpir::write(&m).contains("(%array 1 (%dynamic) (%scalar real))"),
        "got:\n{}",
        flatppl_flatpir::write(&m)
    );
    // Shape level: J resolves through the fixed-phase ref.
    let mut m = flatppl_syntax::parse(src).unwrap();
    flatppl_infer::infer_with(&mut m, flatppl_infer::Level::Shape);
    assert!(
        flatppl_flatpir::write(&m).contains("(%array 1 (8) (%scalar real))"),
        "got:\n{}",
        flatppl_flatpir::write(&m)
    );
}

// `relabel(M, labels)` relabels the variate (spec §04 "Interface adaptation": a
// scalar becomes a one-field record) and keeps the total mass, so the call infers to
// a measure over that record (not %deferred).
#[test]
fn relabel_preserves_measure_type_and_mass() {
    let mut module = flatppl_syntax::parse(
        "mu = elementof(reals)\ng = relabel(Normal(mu = mu, sigma = 1.0), [\"x\"])",
    )
    .unwrap();
    flatppl_infer::infer(&mut module);
    let out = flatppl_flatpir::write(&module);
    // relabel carries a measure over `record(x = real)` with the base's mass preserved.
    assert!(
        out.contains(
            "(%bind g (%meta ((%measure (%domain (%record (x (%scalar real)))) (%mass %normalized))"
        ),
        "relabel must preserve the measure type + normalized mass, got:\n{out}"
    );
    assert!(
        !out.contains("(%bind g (%meta (%deferred"),
        "relabel must no longer be deferred, got:\n{out}"
    );
}

#[test]
fn shape_resolver_arithmetic_and_length_observer() {
    // Arithmetic over fixed ints, and `lengthof` short-circuiting off the
    // inferred dim (never evaluating the array).
    let src = "J = 4\nx ~ iid(Normal(0.0, 1.0), J + J)";
    let (module, _) = infer_src(src);
    assert!(
        flatppl_flatpir::write(&module).contains("(%array 1 (8)"),
        "got:\n{}",
        flatppl_flatpir::write(&module)
    );

    let src = "v = [1.0, 2.0]\nn = lengthof(v)\nx ~ iid(Normal(0.0, 1.0), n)";
    let (module, _) = infer_src(src);
    assert!(
        flatppl_flatpir::write(&module).contains("(%array 1 (2)"),
        "got:\n{}",
        flatppl_flatpir::write(&module)
    );

    // A stochastic count is NOT resolvable — stays dynamic.
    let src = "n ~ Poisson(5.0)\nx ~ iid(Normal(0.0, 1.0), n)";
    let (module, _) = infer_src(src);
    assert!(
        flatppl_flatpir::write(&module).contains("(%array 1 (%dynamic)"),
        "got:\n{}",
        flatppl_flatpir::write(&module)
    );
}

#[test]
fn mvnormal_dim_from_mu_type() {
    let src = "m = MvNormal(mu = [0.0, 0.0], cov = eye(2))";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%measure (%domain (%array 1 (2) (%scalar real))) (%mass %normalized))"),
        "got:\n{out}"
    );
}

#[test]
fn broadcast_distribution_head_is_a_measure_over_the_array() {
    // §04 broadcasting: a distribution-constructor head yields a measure
    // over the array of per-cell variates; draw produces the array.
    let src = "mus = [0.0, 1.0, 2.0]\ny ~ broadcast(Normal, mus, 1.0)";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains(
            "(%meta ((%measure (%domain (%array 1 (3) (%scalar real))) (%mass %normalized)) %fixed (cartpow reals 3)) (broadcast"
        ),
        "got:\n{out}"
    );
    assert!(
        out.contains("(%meta ((%array 1 (3) (%scalar real)) %stochastic (cartpow reals 3)) (draw"),
        "got:\n{out}"
    );
}

#[test]
fn broadcast_user_kernel_head_with_keyword_data() {
    let src = "mu_g = [0.0, 1.0]\n\
               k = kernelof(_m_ + 0.0, m = _m_)\n\
               obs ~ broadcast(k, m = mu_g)";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains(
            "(%meta ((%measure (%domain (%array 1 (2) (%scalar real))) (%mass %normalized)) %fixed (cartpow reals 2)) (broadcast"
        ),
        "got:\n{out}"
    );
}

#[test]
fn weighted_types_from_its_base_measure() {
    // §06: weighted(weight, base) — the measure is the SECOND argument.
    let src = "f = fn(_ * 2.0)\nm = normalize(weighted(f, Lebesgue(reals)))";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%meta ((%measure (%domain (%scalar real)) (%mass %normalized)) %fixed reals) (normalize"),
        "got:\n{out}"
    );
}

// ---- value sets and total-mass classes ----

#[test]
fn mass_classes_compose() {
    let src = "lam = Lebesgue(reals)\n\
               lu = Lebesgue(unitinterval)\n\
               t = truncate(Normal(0.0, 1.0), interval(0, inf))\n\
               n = normalize(t)\n\
               post = bayesupdate(n, n)";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    // Unbounded reference measure: infinite but boundedly finite.
    assert!(
        out.contains("(%meta ((%measure (%domain (%scalar real)) (%mass %locallyfinite)) %fixed reals) (Lebesgue reals))"),
        "got:\n{out}"
    );
    // Bounded support: finite.
    assert!(
        out.contains("(%meta ((%measure (%domain (%scalar real)) (%mass %finite)) %fixed unitinterval) (Lebesgue unitinterval))"),
        "got:\n{out}"
    );
    // Truncation demotes %normalized to %finite (renormalization is not
    // optional); normalize restores %normalized; bayesupdate is %unknown.
    assert!(
        out.contains("(%bind t (%meta ((%measure (%domain (%scalar real)) (%mass %finite))"),
        "got:\n{out}"
    );
    assert!(
        out.contains("(%bind n (%meta ((%measure (%domain (%scalar real)) (%mass %normalized))"),
        "got:\n{out}"
    );
    assert!(
        out.contains("(%bind post (%meta ((%measure (%domain (%scalar real)) (%mass %unknown))"),
        "got:\n{out}"
    );
}

/// `PoissonProcess(intensity)` (spec §06) is a measure over point
/// CONFIGURATIONS: an array of the intensity's own point type, of
/// dynamic length (the event count is itself random), and `%normalized`
/// (the mass over all configurations is 1).
#[test]
fn poisson_process_is_a_measure_over_configurations() {
    let src = "s = elementof(posreals)\n\
               scalar_proc = PoissonProcess(weighted(s, Normal(0.0, 1.0)))\n\
               table_proc = PoissonProcess(weighted(s, joint(x = Normal(0.0, 1.0), y = Normal(0.0, 1.0))))";
    let (module, diags) = infer_src(src);
    // A typed head takes no gap note.
    assert!(
        !diags
            .iter()
            .any(|d| d.message.contains("no type rule for `PoissonProcess`")),
        "got: {diags:?}"
    );
    let out = flatppl_flatpir::write(&module);
    // A scalar point space gives an array variate of dynamic length.
    assert!(
        out.contains(
            "(%bind scalar_proc (%meta ((%measure (%domain (%array 1 (%dynamic) \
             (%scalar real))) (%mass %normalized))"
        ),
        "got:\n{out}"
    );
    // A record point space gives a TABLE variate instead (§06 "record-valued points").
    assert!(
        out.contains(
            "(%bind table_proc (%meta ((%measure (%domain (%table (%columns \
             (x (%scalar real)) (y (%scalar real))) (%nrows %dynamic))) (%mass %normalized))"
        ),
        "got:\n{out}"
    );
}

/// `BinnedPoissonProcess(bins, intensity)` (spec §06) is "the pushforward of a
/// `PoissonProcess` through `bincounts`": an integer count array with §07
/// `bincounts`'s shape, one axis of `n` bins per `n + 1` edges, and one axis per
/// field of a record of edge vectors. A kernel intensity has no closed measure.
#[test]
fn binned_poisson_process_is_a_measure_over_bin_counts() {
    let src = "s = elementof(posreals)\n\
               flat = BinnedPoissonProcess([0.0, 0.5, 1.0, 1.5, 2.0], weighted(s, Normal(1.0, 0.5)))\n\
               grid = BinnedPoissonProcess(record(a = [0.0, 1.0, 2.0], b = [0.0, 1.0]), \
                                           weighted(s, joint(a = Normal(0.0, 1.0), b = Normal(0.0, 1.0))))\n\
               K = mu -> Normal(mu = mu, sigma = 1.0)\n\
               family = BinnedPoissonProcess([0.0, 1.0], K)";
    let (module, diags) = infer_src(src);
    assert!(
        diags
            .iter()
            .all(|d| d.severity != Severity::Error && !d.message.contains("no type rule")),
        "got: {diags:?}"
    );
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains(
            "(%bind flat (%meta ((%measure (%domain (%array 1 (4) (%scalar integer))) \
             (%mass %normalized)) %parametric (cartpow nonnegintegers 4))"
        ),
        "got:\n{out}"
    );
    assert!(
        out.contains(
            "(%bind grid (%meta ((%measure (%domain (%array 2 (2 1) (%scalar integer))) \
             (%mass %normalized)) %parametric (cartpow (cartpow nonnegintegers 1) 2))"
        ),
        "got:\n{out}"
    );
    assert!(
        out.contains("(%bind family (%meta (%deferred "),
        "got:\n{out}"
    );
}

/// §06 gives `bins` §07 `bincounts`'s format and `intensity` "finite-mass measure or
/// kernel", and pairs edge vectors with scalar events and a record of edge vectors
/// with record events. Each violation is refused at its node: per-bin rates, an
/// infinite intensity, and either form mismatch.
#[test]
fn binned_poisson_process_refuses_arguments_outside_their_domains() {
    let (_, diags) = infer_src(
        "joint_events = weighted(2.0, joint(a = Normal(0.0, 1.0), b = Normal(0.0, 1.0)))\n\
         a = BinnedPoissonProcess(1.0, Normal(0.0, 1.0))\n\
         b = BinnedPoissonProcess([0.0, 1.0, 2.0], [3.0, 4.0])\n\
         c = BinnedPoissonProcess([0.0, 1.0, 3.0], Lebesgue(reals))\n\
         d = BinnedPoissonProcess([0.0, 1.0, 3.0], joint_events)\n\
         e = BinnedPoissonProcess(record(a = [0.0, 1.0]), Normal(0.0, 1.0))\n\
         f = BinnedPoissonProcess(record(a = [0.0, 1.0], c = [0.0, 1.0]), joint_events)",
    );
    let located = |needle: &str| {
        diags.iter().any(|d| {
            d.severity == Severity::Error && d.node.is_some() && d.message.contains(needle)
        })
    };
    assert!(located("`bins` must be bin edges"), "got: {diags:?}");
    assert!(located("`intensity` is an array"), "got: {diags:?}");
    assert!(
        located("`intensity` has infinite total mass"),
        "got: {diags:?}"
    );
    assert!(
        located("has non-scalar events, but `bins` is an edge vector"),
        "got: {diags:?}"
    );
    assert!(
        located("has non-record events, but `bins` is a record"),
        "got: {diags:?}"
    );
    assert!(located("has no event field `c`"), "got: {diags:?}");
}

/// §07 `linspace(from, to, n)` has `n` points and `extlinspace` two more, so a
/// literal `n` gives a static length, and §07's own edge forms bin statically.
#[test]
fn linspace_with_a_literal_count_has_a_static_length() {
    let (module, diags) = infer_src(
        "a = linspace(0.0, 2.0, 5)\n\
         b = extlinspace(0.0, 2.0, 3)\n\
         n = elementof(posintegers)\n\
         c = linspace(0.0, 2.0, n)\n\
         p = BinnedPoissonProcess(extlinspace(0.0, 2.0, 3), Normal(1.0, 0.5))",
    );
    assert!(
        diags.iter().all(|d| d.severity != Severity::Error),
        "got: {diags:?}"
    );
    let out = flatppl_flatpir::write(&module);
    for needle in [
        "(%bind a (%meta ((%array 1 (5) (%scalar real))",
        "(%bind b (%meta ((%array 1 (5) (%scalar real))",
        "(%bind c (%meta ((%array 1 (%dynamic) (%scalar real))",
        "(%bind p (%meta ((%measure (%domain (%array 1 (4) (%scalar integer)))",
    ] {
        assert!(out.contains(needle), "{needle} missing in:\n{out}");
    }
}

/// §07 `linspace`: "When `n = 1`, `from` and `to` must be equal." A single point
/// between written unequal ends is refused at the call, for `extlinspace` too.
#[test]
fn a_single_point_linspace_needs_equal_ends() {
    let (_, diags) = infer_src(
        "a = linspace(0.0, 2.0, 1)\n\
         b = extlinspace(0.0, 2.0, 1)\n\
         c = linspace(1.5, 1.5, 1)",
    );
    let refused: Vec<_> = diags
        .iter()
        .filter(|d| {
            d.severity == Severity::Error
                && d.node.is_some()
                && d.message.contains("`from` and `to` must be equal")
        })
        .collect();
    assert_eq!(refused.len(), 2, "a and b refuse, c types: {diags:?}");
}

#[test]
fn normalize_of_known_infinite_mass_is_a_static_error() {
    let (module, diags) = infer_src("m = normalize(Lebesgue(reals))");
    assert!(
        diags
            .iter()
            .any(|d| d.severity == Severity::Error && d.message.contains("infinite total mass")),
        "got: {diags:?}"
    );
    let out = flatppl_flatpir::write(&module);
    assert!(out.contains("%failed"), "got:\n{out}");
}

#[test]
fn valueset_producers_and_simplex_chain() {
    // The §08 support column: a Dirichlet draw lands on the simplex; softmax
    // lands on the simplex; the broadcast/categorical mass story rides it.
    let src = "x ~ Dirichlet([1.0, 1.0, 1.0])\nz = softmax([0.0, 1.0])\nc = Categorical(x)";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%meta ((%array 1 (3) (%scalar real)) %stochastic (stdsimplex 3)) (draw"),
        "got:\n{out}"
    );
    assert!(
        out.contains("(%meta ((%array 1 (2) (%scalar real)) %fixed (stdsimplex 2)) (softmax"),
        "got:\n{out}"
    );
    assert!(
        out.contains("(%meta ((%measure (%domain (%scalar integer)) (%mass %normalized)) %stochastic posintegers) (Categorical"),
        "got:\n{out}"
    );
}

#[test]
fn level_valueset_vs_normalization() {
    let src = "m = Normal(0.0, 1.0)";
    // Valueset level: support filled, mass still %deferred.
    let mut module = flatppl_syntax::parse(src).unwrap();
    flatppl_infer::infer_with(&mut module, flatppl_infer::Level::Valueset);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%measure (%domain (%scalar real)) (%mass %deferred)) %fixed reals)"),
        "got:\n{out}"
    );
    // Normalization level: mass filled.
    let mut module = flatppl_syntax::parse(src).unwrap();
    flatppl_infer::infer_with(&mut module, flatppl_infer::Level::Normalization);
    let out = flatppl_flatpir::write(&module);
    assert!(out.contains("(%mass %normalized)"), "got:\n{out}");
}

// ---- coverage hardening ----

/// Inference must be total over the whole surface fixture corpus: no panics,
/// no error diagnostics, and the ANNOTATED output must survive a strict
/// FlatPIR read → write round-trip (exercising the three-slot %meta and
/// %mass forms on arbitrary real models, not just the goldens).
#[test]
fn corpus_inference_smoke_and_annotated_roundtrip() {
    let dir: PathBuf = [env!("CARGO_MANIFEST_DIR"), "../../fixtures/flatppl"]
        .iter()
        .collect();
    for entry in fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("flatppl") {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let src = fs::read_to_string(&path).unwrap();
        // Fixtures that use load_module / standard_module need a populated
        // bundle to infer cleanly; bundle-less they raise (correct) errors that
        // would trip the no-error assertion below. Skip them here — the real
        // fixture is exercised by `modules_fixture_resolves_with_expected_gap`.
        if src.contains("load_module") || src.contains("standard_module") {
            continue;
        }
        let mut module = flatppl_syntax::parse(&src).unwrap();
        let diags = infer(&mut module);
        let errors: Vec<_> = diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        assert!(errors.is_empty(), "{name}: {errors:?}");

        let annotated = flatppl_flatpir::write(&module);
        let reread = flatppl_flatpir::read(&annotated)
            .unwrap_or_else(|e| panic!("{name}: annotated output unreadable: {e}\n{annotated}"));
        assert_eq!(
            flatppl_flatpir::write(&reread),
            annotated,
            "{name}: annotated FlatPIR is not a write fixpoint"
        );
    }
}

/// `modules.flatppl` uses `load_module(...)` and `standard_module(...)`; with no
/// bundle the cross-module refs resolve to not-found errors (the std-module
/// registry and dependency fixtures are later plans). Pins that the real
/// fixture flows through cross-module resolution without panicking and surfaces
/// the gap as an anchored error.
#[test]
fn modules_fixture_resolves_with_expected_gap() {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "../../fixtures/flatppl/modules.flatppl",
    ]
    .iter()
    .collect();
    let src = fs::read_to_string(&path).unwrap();
    let mut module = flatppl_syntax::parse(&src).unwrap();
    let diags = infer(&mut module); // empty bundle
    assert!(
        diags
            .iter()
            .any(|d| d.severity == Severity::Error && d.message.contains("not found")),
        "expected a not-found error for the unresolved module dep; got {diags:?}"
    );
}

#[test]
fn l1unit_simplex_guard() {
    // Literal nonnegative weights widen to a common named set, so the
    // simplex guard fires; a negative entry defeats it (natural fallback).
    let (module, _) = infer_src("w = l1unit([0.3, 0.7])");
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%meta ((%array 1 (2) (%scalar real)) %fixed (stdsimplex 2)) (l1unit"),
        "got:\n{out}"
    );

    let (module, _) = infer_src("w = l1unit([0.3, -0.7])");
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%meta ((%array 1 (2) (%scalar real)) %fixed (cartpow reals 2)) (l1unit"),
        "got:\n{out}"
    );
}

#[test]
fn weighted_fixed_scalar_mass_rules() {
    // A fixed scalar weight rescales: classes survive, %normalized demotes
    // to %finite (the constant is unknown); a function weight is %unknown.
    let src = "a = weighted(2.5, Lebesgue(reals))\n\
               b = weighted(2.5, Normal(0.0, 1.0))";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%bind a (%meta ((%measure (%domain (%scalar real)) (%mass %locallyfinite))"),
        "got:\n{out}"
    );
    assert!(
        out.contains("(%bind b (%meta ((%measure (%domain (%scalar real)) (%mass %finite))"),
        "got:\n{out}"
    );
}

#[test]
fn joint_mass_products() {
    let src = "j1 = joint(a = Normal(0.0, 1.0), b = Beta(1.0, 1.0))\n\
               j2 = joint(a = Normal(0.0, 1.0), b = Lebesgue(reals))";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    // normalized × normalized = normalized; normalized × locallyfinite =
    // locallyfinite (Normal ⊗ Lebesgue is infinite but boundedly finite).
    assert!(
        out.contains("(%bind j1 (%meta ((%measure (%domain (%record (a (%scalar real)) (b (%scalar real)))) (%mass %normalized))"),
        "got:\n{out}"
    );
    assert!(
        out.contains("(%bind j2 (%meta ((%measure (%domain (%record (a (%scalar real)) (b (%scalar real)))) (%mass %locallyfinite))"),
        "got:\n{out}"
    );
}

/// The positional and keyword spellings of `joint` are the same construct
/// (spec §06): they must fold their components' masses via the same product
/// rule. Bug: the positional arm fed `product_mass` an empty mass list (it
/// read `named` only), so `masses.iter().all(…)` was vacuously true and every
/// positional joint came out `%normalized` regardless of its components.
///
/// `p_norm`/`k_norm` (two `Lebesgue(reals)` components) stay exact at
/// `%locallyfinite`: neither component is reified (`lawof`/`kernelof`) or
/// built from a stochastic constructor parameter, so both are provably
/// trace-clean (`joint_component_is_trace_clean`) and per spec §04 "Identity
/// law" (`joint(m, m)` over a bare constructor `m` is the product of two
/// independent draws) cannot share a stochastic ancestor with anything — the
/// product rule is exact regardless of how many such components there are.
/// Contrast `joint_mass_two_nonnormalized_components_degrade_to_unknown` in
/// `spec_coverage_measures.rs`, where the non-normalized components ARE
/// reified and the same rule conservatively degrades to `%unknown`.
#[test]
fn positional_joint_mass_matches_keyword_joint_mass() {
    let src = "p_norm = joint(Lebesgue(reals), Lebesgue(reals))\n\
               k_norm = joint(a = Lebesgue(reals), b = Lebesgue(reals))\n\
               p_mixed = joint(Normal(0.0, 1.0), Lebesgue(reals))\n\
               k_mixed = joint(a = Normal(0.0, 1.0), b = Lebesgue(reals))";
    let (module, diags) = infer_src(src);
    let errors: Vec<_> = diags
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    let out = flatppl_flatpir::write(&module);

    let mass_of = |binding: &str| -> String {
        let bind = out
            .find(&format!("(%bind {binding} "))
            .unwrap_or_else(|| panic!("binding {binding} not found in:\n{out}"));
        out[bind..(bind + 200).min(out.len())].to_string()
    };

    // Two Lebesgue(reals) components: locally-finite, both spellings, NOT
    // normalized (the vacuous-product bug's symptom) and NOT conservatively
    // degraded (both are provably trace-clean bare constructors).
    assert!(
        mass_of("p_norm").contains("%locallyfinite"),
        "positional all-Lebesgue joint must be %locallyfinite, got:\n{out}"
    );
    assert!(
        mass_of("k_norm").contains("%locallyfinite"),
        "keyword all-Lebesgue joint must be %locallyfinite, got:\n{out}"
    );

    // Normal (normalized) x Lebesgue (locally-finite) component: locally
    // finite either way, and both spellings must agree.
    assert!(
        mass_of("p_mixed").contains("%locallyfinite"),
        "positional mixed joint must be %locallyfinite, got:\n{out}"
    );
    assert!(
        mass_of("k_mixed").contains("%locallyfinite"),
        "keyword mixed joint must be %locallyfinite, got:\n{out}"
    );
}

/// `Lebesgue`/`Counting` accept their `support` set either positionally or by
/// the documented `support =` keyword (spec §06 "Fundamental measures" table:
/// parameter name `support`; §11's worked mass-class example uses the
/// positional spelling `Lebesgue(reals)` / `Counting(integers)` for the same
/// measures). Bug: the `%mass` rule read `args.first()` only, so the keyword
/// spelling always degraded to `%unknown`.
#[test]
fn lebesgue_counting_keyword_support_mass_matches_positional() {
    let src = "p_reals = Lebesgue(reals)\n\
               k_reals = Lebesgue(support = reals)\n\
               p_unit = Lebesgue(interval(0.0, 1.0))\n\
               k_unit = Lebesgue(support = interval(0.0, 1.0))\n\
               k_counting = Counting(support = integers)";
    let (module, diags) = infer_src(src);
    let errors: Vec<_> = diags
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .collect();
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    let out = flatppl_flatpir::write(&module);

    let mass_of = |out: &str, binding: &str| -> String {
        let bind = out
            .find(&format!("(%bind {binding} "))
            .unwrap_or_else(|| panic!("binding {binding} not found in:\n{out}"));
        out[bind..(bind + 200).min(out.len())].to_string()
    };

    assert!(
        mass_of(&out, "p_reals").contains("%locallyfinite"),
        "Lebesgue(reals) must be %locallyfinite, got:\n{out}"
    );
    assert!(
        mass_of(&out, "k_reals").contains("%locallyfinite"),
        "Lebesgue(support = reals) must match the positional spelling (%locallyfinite), got:\n{out}"
    );
    assert!(
        !mass_of(&out, "k_reals").contains("%unknown"),
        "Lebesgue(support = reals) must not degrade to %unknown, got:\n{out}"
    );

    assert!(
        mass_of(&out, "p_unit").contains("%finite")
            && !mass_of(&out, "p_unit").contains("%locallyfinite"),
        "Lebesgue(interval(0.0, 1.0)) must be %finite, got:\n{out}"
    );
    assert!(
        mass_of(&out, "k_unit").contains("%finite")
            && !mass_of(&out, "k_unit").contains("%locallyfinite"),
        "Lebesgue(support = interval(0.0, 1.0)) must match the positional spelling (%finite), got:\n{out}"
    );

    assert!(
        mass_of(&out, "k_counting").contains("%locallyfinite"),
        "Counting(support = integers) must be %locallyfinite, got:\n{out}"
    );
    assert!(
        !mass_of(&out, "k_counting").contains("%unknown"),
        "Counting(support = integers) must not degrade to %unknown, got:\n{out}"
    );
}

/// Uniform's support is the set expression passed as its argument (spec §08
/// "Domain/Support: ambient value space of `support` / `support`").  It is
/// structural — resolved by `distribution_support` at inference time via
/// `set_expr_valueset` — NOT a static catalogue tag.  This test guards that
/// the live arg-dependent behavior is preserved even after Task 4 switches
/// distribution dispatch to the catalogue: when the catalogue row carries
/// `SupportTag::Structural`, dispatch MUST fall back to the code path.
#[test]
fn uniform_support_is_the_argument_set() {
    // interval(-2.0, 3.0) is a named FlatPPL set expression; inferred support
    // must be ValueSet::Interval(-2.0, 3.0), not Unknown.
    let src = "u = Uniform(interval(-2.0, 3.0))";
    let (module, diags) = infer_src(src);
    let errors: Vec<_> = diags
        .iter()
        .filter(|d| d.severity == flatppl_infer::Severity::Error)
        .collect();
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    let out = flatppl_flatpir::write(&module);
    // Support must be the interval, not %unknown.
    assert!(
        out.contains("(interval -2.0 3.0)"),
        "Uniform support must be the argument interval, got:\n{out}"
    );
    assert!(
        !out.contains("%unknown"),
        "Uniform support must not be Unknown when the arg set is known, got:\n{out}"
    );
    // Domain is always scalar real; mass is normalized.
    assert!(
        out.contains("(%scalar real)"),
        "Uniform domain must be scalar real, got:\n{out}"
    );
    assert!(
        out.contains("(%mass %normalized)"),
        "Uniform must be a normalized measure, got:\n{out}"
    );

    // Also check with a named set constant: Uniform(reals) should give support reals.
    let src2 = "u = Uniform(reals)";
    let (module2, _) = infer_src(src2);
    let out2 = flatppl_flatpir::write(&module2);
    assert!(
        out2.contains("(%meta ((%measure (%domain (%scalar real)) (%mass %normalized)) %fixed reals) (Uniform reals))"),
        "Uniform(reals) support must be reals, got:\n{out2}"
    );
}

/// Every §08 distribution row in the catalogue: constructs as a measure,
/// mass %normalized, and a support that is never weaker than the domain's
/// natural extent. Catches transcription slips in the table itself.
#[test]
fn distribution_catalogue_sweep() {
    // Each row is called at its own §08 parameter count — the arity rule now
    // enforces it, and a generic two-argument spelling is not a valid call of a
    // one- or three-parameter constructor.
    let scalar_dists = [
        ("Uniform", "interval(0.0, 1.0)"),
        ("Normal", "0.5, 0.5"),
        ("GeneralizedNormal", "0.5, 0.5, 0.5"),
        ("Cauchy", "0.5, 0.5"),
        ("StudentT", "0.5"),
        ("Logistic", "0.5, 0.5"),
        ("LogNormal", "0.5, 0.5"),
        ("Exponential", "0.5"),
        ("Gamma", "0.5, 0.5"),
        ("Weibull", "0.5, 0.5"),
        ("Rayleigh", "0.5"),
        ("Pareto", "0.5, 0.5"),
        ("InverseGamma", "0.5, 0.5"),
        ("Beta", "0.5, 0.5"),
        ("ChiSquared", "0.5"),
        ("VonMises", "0.5, 0.5"),
        ("Laplace", "0.5, 0.5"),
        ("Bernoulli", "0.5"),
        ("Categorical", "[0.5, 0.5]"),
        ("Categorical0", "[0.5, 0.5]"),
        ("Binomial", "2, 0.5"),
        ("Geometric", "0.5"),
        ("NegativeBinomial", "0.5, 0.5"),
        ("NegativeBinomial2", "0.5, 0.5"),
        ("Poisson", "0.5"),
    ];
    for (name, args) in scalar_dists {
        let src = format!("m = {name}({args})");
        let (module, _) = infer_src(&src);
        let out = flatppl_flatpir::write(&module);
        assert!(
            out.contains("(%mass %normalized)"),
            "{name}: not a normalized measure:\n{out}"
        );
        assert!(
            !out.contains("%fixed %unknown)"),
            "{name}: support missing:\n{out}"
        );
    }
    // Multivariate rows: dims ride the length parameter's type.
    let (module, _) = infer_src("m = Dirichlet([1.0, 1.0])");
    let out = flatppl_flatpir::write(&module);
    assert!(out.contains("(stdsimplex 2)"), "got:\n{out}");
    let (module, _) = infer_src("m = Multinomial(5, [0.5, 0.5])");
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%mass %normalized)") && out.contains("(cartpow nonnegintegers"),
        "got:\n{out}"
    );
}

#[test]
fn get_failure_paths() {
    // A missing record field and an out-of-range tuple index are %failed.
    let (module, _) = infer_src("r = record(a = 1.0)\nx = get(r, \"b\")");
    assert!(flatppl_flatpir::write(&module).contains("%failed"));
    let (module, _) = infer_src("t = (1.0, true)\nx = get(t, 3)");
    assert!(flatppl_flatpir::write(&module).contains("%failed"));
    // get0 is 0-based: index 1 of a pair is its second component.
    let (module, _) = infer_src("t = (1.0, true)\nx = get0(t, 1)");
    assert!(
        flatppl_flatpir::write(&module).contains("(%bind x (%meta ((%scalar boolean)"),
        "got:\n{}",
        flatppl_flatpir::write(&module)
    );
}

#[test]
fn set_expression_readers() {
    // Negative literal bounds arrive as `neg` calls; cartpow nests.
    let src = "a = elementof(interval(-1.0, 1.0))\nb = elementof(cartpow(integers, 3))";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%meta ((%scalar real) %parametric (interval -1.0 1.0)) (elementof"),
        "got:\n{out}"
    );
    assert!(
        out.contains(
            "(%meta ((%array 1 (3) (%scalar integer)) %parametric (cartpow integers 3)) (elementof"
        ),
        "got:\n{out}"
    );
}

#[test]
fn cartpow_multi_axis_shape() {
    // §03 "Cartesian power": `cartpow(S, size)` accepts a vector of positive
    // integers for a multi-axis power, so `cartpow(reals, [2, 3])` is the set
    // of 2×3 real matrices — a rank-2 array of shape (2 3), NOT a rank-1
    // dynamic array. `Y = X .^ 2` broadcasts elementwise and carries the same
    // rank-2 shape. The natural value-set for a rank-2 real array is the
    // right-nested `(cartpow (cartpow reals 3) 2)` (spec §03 "Cartesian power",
    // Task 1: multi-axis `cartpow_over` nesting).
    let src = "X = elementof(cartpow(reals, [2, 3]))\nY = X .^ 2";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains(
            "(%meta ((%array 2 (2 3) (%scalar real)) %parametric (cartpow (cartpow reals 3) 2)) (elementof"
        ),
        "X should infer rank-2 (2 3) real array, got:\n{out}"
    );
    assert!(
        out.contains(
            "(%meta ((%array 2 (2 3) (%scalar real)) %parametric (cartpow (cartpow reals 3) 2)) (broadcast pow"
        ),
        "Y = X .^ 2 should carry the rank-2 (2 3) shape, got:\n{out}"
    );
}

#[test]
fn cartpow_variadic_arity_is_rejected() {
    // The legacy variadic `cartpow(S, d1, d2, …)` is not in the spec (§03): a
    // multi-axis power must be written `cartpow(S, [d1, d2, …])`. The variadic
    // form must be flagged, not silently read as `cartpow(S, d1)`.
    let src = "X = elementof(cartpow(reals, 2, 3))";
    let (_module, diags) = infer_src(src);
    assert!(
        diags
            .iter()
            .any(|d| d.message.contains("cartpow") && d.message.contains("not valid")),
        "expected a cartpow-arity diagnostic, got: {diags:?}"
    );
}

#[test]
fn lawof_absorbs_stochasticity() {
    // §04 "Phase of the reified law": `lawof` absorbs the stochasticity of its
    // `draw` ancestors — the reified law is parametric (depends on a free
    // `elementof` leaf) or fixed, never stochastic.
    let src = "a = elementof(reals)\n\
               x ~ Normal(a, 1.0)\n\
               y ~ Normal(0.0, 1.0)\n\
               mu ~ Normal(0.0, 1.0)\n\
               z ~ Normal(mu, 1.0)\n\
               mx = lawof(x)\n\
               my = lawof(y)\n\
               mz = lawof(z)";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    // Law of x depends on the free parameter `a` → parametric.
    assert!(
        out.contains("%parametric reals) (lawof (%ref self x))"),
        "lawof(x) should be parametric, got:\n{out}"
    );
    // Law of y is fully specified → fixed.
    assert!(
        out.contains("%fixed reals) (lawof (%ref self y))"),
        "lawof(y) should be fixed, got:\n{out}"
    );
    // Hierarchical: z's measure operand is itself a draw (mu); absorption
    // recurses, and with no free parameter the law is fixed.
    assert!(
        out.contains("%fixed reals) (lawof (%ref self z))"),
        "lawof(z) should be fixed (recursive absorption), got:\n{out}"
    );
    // No lawof binding is ever stochastic.
    assert!(
        !out.contains("%stochastic reals) (lawof"),
        "lawof must never be stochastic, got:\n{out}"
    );
}

#[test]
fn get_peels_one_axis_off_a_multidim_array() {
    // §03 "Arrays" / indexing: a single integer index reduces an array's rank
    // by one. A 2×4 matrix indexed once is a length-4 row vector.
    let src = "A = elementof(cartpow(reals, [3, 4]))\nrow = get(A, 1)";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%meta ((%array 1 (4) (%scalar real)) %parametric (cartpow reals 4)) (get"),
        "get(A, 1) on a 3×4 matrix should peel to a length-4 real vector, got:\n{out}"
    );
}

#[test]
fn l1unit_simplex_guard_respects_input_sign() {
    // §07 norms + §03 value-set subset: `l1unit` lands on the simplex only when
    // the input is provably nonnegative. A nonneg-reals input → `(stdsimplex n)`;
    // a possibly-negative reals input → no simplex (stays `(cartpow reals n)`).
    let src = "wn = l1unit(elementof(cartpow(nonnegreals, 3)))\n\
               ws = l1unit(elementof(cartpow(reals, 3)))";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(stdsimplex 3)) (l1unit"),
        "l1unit of a nonneg vector should be on the simplex, got:\n{out}"
    );
    assert!(
        out.contains("(cartpow reals 3)) (l1unit"),
        "l1unit of a signed vector should NOT be on the simplex, got:\n{out}"
    );
}

#[test]
fn lebesgue_counting_boundedness_arms() {
    // §06 reference-measure mass: an unbounded support is locally finite; a
    // bounded support is finite. Covers the predefined-set boundedness arms
    // beyond `Lebesgue(reals)` / `Lebesgue(unitinterval)`.
    let src = "a = Lebesgue(posreals)\n\
               b = Lebesgue(booleans)\n\
               c = Counting(booleans)";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%mass %locallyfinite)) %fixed posreals) (Lebesgue"),
        "Lebesgue(posreals) is unbounded → locally finite, got:\n{out}"
    );
    assert!(
        out.contains("(%mass %finite)) %fixed booleans) (Lebesgue"),
        "Lebesgue(booleans) is bounded → finite, got:\n{out}"
    );
    assert!(
        out.contains("(%mass %finite)) %fixed booleans) (Counting"),
        "Counting(booleans) is a finite set → finite, got:\n{out}"
    );
}

#[test]
fn inference_follows_a_replacement_binding_across_detached_nodes() {
    use flatppl_core::{Node, Phase, Scalar, ScalarType, Type, ValueSet};

    let mut module = flatppl_syntax::parse("result = [1,2,3,4,5]").unwrap();
    let (binding, original) = module.bindings().next().unwrap();
    let old = original.rhs;
    let new = module.alloc(Node::Lit(Scalar::Int(7)));
    module.set_binding_rhs(binding, new);

    assert!(infer(&mut module).is_empty());
    assert_eq!(
        module.type_of(new),
        Some(&Type::Scalar(ScalarType::Integer))
    );
    assert_eq!(module.phase_of(new), Some(Phase::Fixed));
    assert_eq!(module.valueset_of(new), Some(&ValueSet::PosIntegers));
    assert_eq!(module.type_of(old), None);
}

#[test]
fn reference_cycle_writes_failed_into_the_type_slot() {
    // §11 "Type categories": a reference cycle yields `(%failed "<reason>")` in
    // the TYPE slot of the offending binding (not merely somewhere in the IR),
    // plus an error diagnostic — and never a spurious note on the same binding.
    let src = "x = y + 1\ny = x + 1";
    let (module, diags) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%bind x (%meta ((%failed"),
        "the failed marker must sit in x's type slot, got:\n{out}"
    );
    assert!(
        diags
            .iter()
            .any(|d| matches!(d.severity, flatppl_infer::Severity::Error)),
        "a reference cycle is an error, got: {diags:?}"
    );
    assert!(
        !diags
            .iter()
            .any(|d| matches!(d.severity, flatppl_infer::Severity::Note)),
        "no spurious note alongside the cycle error, got: {diags:?}"
    );
}

#[test]
fn reference_measure_mass_arms() {
    // iid of a locally finite measure stays locally finite; truncating one
    // to a bounded window is finite; Counting on integers is locally finite.
    let src = "a = iid(Lebesgue(reals), 3)\n\
               b = truncate(Lebesgue(reals), interval(0.0, 1.0))\n\
               c = Counting(integers)";
    let (module, _) = infer_src(src);
    let out = flatppl_flatpir::write(&module);
    assert!(
        out.contains("(%bind a (%meta ((%measure (%domain (%array 1 (3) (%scalar real))) (%mass %locallyfinite))"),
        "got:\n{out}"
    );
    assert!(
        out.contains("(%bind b (%meta ((%measure (%domain (%scalar real)) (%mass %finite))"),
        "got:\n{out}"
    );
    assert!(
        out.contains(
            "(%bind c (%meta ((%measure (%domain (%scalar integer)) (%mass %locallyfinite))"
        ),
        "got:\n{out}"
    );
}
