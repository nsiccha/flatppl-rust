//! `pushfwd` of a law on a lower-dimensional support (`stdsimplex(n)`, `zerosum(n)`,
//! `LKJ`, `LKJCholesky`) and of a point mass.
//!
//! * A uniform scale and shift `a .* x .+ b` (scalar `a`) of a `stdsimplex(n)` or
//!   `zerosum(n)` support scales each of the n − 1 free coordinates of §03's
//!   coordinate Lebesgue measure by `a`: volume `(n − 1)·log|a|`.
//! * A scalar map on each cell uses the free coordinate block. An iid
//!   product has one block per factor. A fixed atom contributes no volume.
//! * `pushfwd(f, Dirac(c))` is `Dirac(f(c))`: no volume term, the point gated on
//!   `f(c) = y`.
//!
//! flatppl-rust is not a density engine: the volume term is evaluated here from its
//! literal arithmetic and compared with mpmath 1.4.1; the base Dirichlet term is
//! scored by an engine in the testsuite.
use flatppl_determinizer::is_flatpdl;

mod common;
use common::{call_arg, determinize, pir_binding, pir_head};

/// 2·log 2, mpmath 1.4.1 at 50 digits: 1.3862943611198906188.
const TWO_LOG_2: f64 = 1.386_294_361_119_890_6;

fn lp(src: &str) -> String {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let errors: Vec<_> = flatppl_infer::infer(&mut m)
        .into_iter()
        .filter(|d| d.severity == flatppl_infer::Severity::Error)
        .collect();
    assert!(errors.is_empty(), "inference errors in:\n{src}\n{errors:?}");
    let out = determinize(&m).expect("must lower, not refuse");
    let pir = flatppl_flatpir::write(&out);
    assert!(is_flatpdl(&out).is_ok(), "is_flatpdl failed:\n{pir}");
    // The bound value, without its `(%bind lp …)` wrapper.
    call_arg(&pir_binding(&pir, "lp"), "%bind", 1)
}

fn refusal(src: &str) -> String {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let _ = flatppl_infer::infer(&mut m);
    determinize(&m).expect_err("must refuse, not lower").reason
}

/// The value of a FlatPIR expression of literals through `mul`, `log`, `abs`, `neg`.
fn eval(expr: &str) -> f64 {
    let e = expr.trim();
    let Some(body) = e.strip_prefix('(') else {
        return match e {
            "inf" => f64::INFINITY,
            _ => e.parse().unwrap_or_else(|_| panic!("not a literal: {e}")),
        };
    };
    let head = pir_head(e);
    if body.starts_with("%meta") {
        return eval(&call_arg(e, "%meta", 1));
    }
    let arg = |n| eval(&call_arg(e, &head, n));
    match head.as_str() {
        "mul" => arg(0) * arg(1),
        "log" => arg(0).ln(),
        "abs" => arg(0).abs(),
        "neg" => -arg(0),
        _ => panic!("no literal evaluation for `{head}` in {e}"),
    }
}

const LOWER_DIMENSIONAL: &str = "unsupported map on a lower-dimensional support";

#[test]
fn a_uniform_scale_of_a_dirichlet_takes_n_minus_one_cells() {
    // Dirichlet([2, 3, 4]) at x = [0.2, 0.3, 0.5] through 2x + 1: logDirichlet(x) −
    // 2·log 2 = 0.63657682907155101 (mpmath); main subtracted 3·log 2.
    for map in ["fn(2.0 .* _ .+ 1.0)", "fn(2.0 * _ + [1.0, 1.0, 1.0])"] {
        let out = lp(&format!(
            "d = pushfwd({map}, Dirichlet(alpha = [2.0, 3.0, 4.0]))\n\
             lp = logdensityof(d, [1.4, 1.6, 2.0])"
        ));
        assert_eq!(pir_head(&out), "sub", "`{map}`:\n{out}");
        assert_eq!(
            pir_head(&call_arg(&out, "sub", 0)),
            "builtin_logdensityof",
            "`{map}`:\n{out}"
        );
        let volume = eval(&call_arg(&out, "sub", 1));
        assert!(
            (volume - TWO_LOG_2).abs() <= 4.0 * f64::EPSILON,
            "`{map}`: {volume}"
        );
    }
}

#[test]
fn a_base_behind_a_binding_keeps_its_deficit() {
    let out = lp(
        "D = Dirichlet(alpha = [2.0, 3.0, 4.0])\nd = pushfwd(fn(2.0 .* _ .+ 1.0), D)\n\
         lp = logdensityof(d, [1.4, 1.6, 2.0])",
    );
    let volume = eval(&call_arg(&out, "sub", 1));
    assert!(
        (volume - TWO_LOG_2).abs() <= 4.0 * f64::EPSILON,
        "{volume}\n{out}"
    );
}

#[test]
fn a_product_uses_each_factors_free_coordinates() {
    for (base, point, d) in [
        (
            "iid(Dirichlet([2.0,3.0,4.0]),2)",
            "[[0.4,0.6,1.0],[0.4,0.6,1.0]]",
            4,
        ),
        ("iid(LKJ(2,1.0),2)", "[T,T]", 2),
        ("iid(LKJCholesky(2,1.0),2)", "[T,T]", 2),
        ("LKJ(2,1.0)", "T", 1),
        ("LKJCholesky(2,1.0)", "T", 1),
    ] {
        let out = lp(&format!(
            "T = 2.0 .* eye(2)
d=pushfwd(fn(2.0 .* _),{base})
lp=logdensityof(d,{point})"
        ));
        // Scaling each two-dimensional correlation factor gives 1/4 per factor and 1/16 for a pair.
        assert!(
            close(
                eval(&call_arg(&out, "sub", 1)),
                f64::from(d) * std::f64::consts::LN_2
            ),
            "{out}"
        );
    }
    let reason = refusal(
        "d=pushfwd(fn(broadcast(fn(exp.(_)), _)), iid(Dirichlet([2.0,3.0,4.0]),2))
lp=logdensityof(d,[[0.4,0.6,1.0],[0.4,0.6,1.0]])",
    );
    assert!(reason.contains(LOWER_DIMENSIONAL), "{reason}");
}

#[test]
fn a_uniform_scale_of_lebesgue_zerosum_takes_n_minus_one_cells() {
    // Lebesgue(zerosum(3)) through 2x: density 1 on the image's chart, so −2·log 2
    // there (mpmath −1.3862943611198906188); main gave −3·log 2.
    let out = lp("d = pushfwd(fn(2.0 .* _), Lebesgue(zerosum(3)))\n\
         lp = logdensityof(d, [0.2, 0.4, -0.6])");
    assert_eq!(call_arg(&out, "ifelse", 1), "0.0", "in the image:\n{out}");
    let volume = eval(&call_arg(&out, "sub", 1));
    assert!((volume - TWO_LOG_2).abs() <= 4.0 * f64::EPSILON, "{volume}");
}

#[test]
fn neg_of_a_dirichlet_keeps_a_zero_volume_term() {
    // The uniform scale −1.
    let out = lp("d = pushfwd(neg, Dirichlet(alpha = [2.0, 3.0, 4.0]))\n\
         lp = logdensityof(d, [-0.2, -0.3, -0.5])");
    assert!(out.contains("builtin_logdensityof Dirichlet"), "{out}");
}

#[test]
fn unsupported_maps_never_take_the_ambient_determinant() {
    for (pre, map) in [
        (
            "L = rowstack([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 1.0, 4.0]])
",
            "fn([1.0, 0.0, 0.0] + L * _)",
        ),
        ("", "reverse"),
    ] {
        let reason = refusal(&format!(
            "{pre}{D}d=pushfwd({map},D)
lp=logdensityof(d,[1.4,1.6,2.0])"
        ));
        assert!(reason.contains(LOWER_DIMENSIONAL), "{map}: {reason}");
    }
    let reason = refusal(
        "d=locscale(Lebesgue(zerosum(2)),[0.0,0.0],rowstack([[2.0,1.0],[1.0,2.0]]))
lp=logdensityof(d,[0.25,-0.25])",
    );
    assert!(reason.contains(LOWER_DIMENSIONAL), "{reason}");
    // `locscale` over a vector takes a matrix scale.
    let reason = refusal(
        "L = rowstack([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 1.0, 4.0]])\n\
         d = locscale(Dirichlet(alpha = [2.0, 3.0, 4.0]), [1.0, 0.0, 0.0], L)\n\
         lp = logdensityof(d, [1.4, 1.6, 2.0])",
    );
    assert!(reason.contains(LOWER_DIMENSIONAL), "{reason}");
}

#[test]
fn an_explicit_bijection_of_a_dirichlet_keeps_its_stated_volume() {
    // §06: implementations "are not required to verify" an annotation, so its
    // logvol stands as written.
    let out = lp(
        "d = pushfwd(bijection(fn(2.0 .* _), fn(_ ./ 2.0), 3.0 * log(2.0)), \
         Dirichlet(alpha = [2.0, 3.0, 4.0]))\n\
         lp = logdensityof(d, [0.4, 0.6, 1.0])",
    );
    let volume = eval(&call_arg(&out, "sub", 1));
    assert!(
        (volume - 1.5 * TWO_LOG_2).abs() <= 8.0 * f64::EPSILON,
        "{volume}"
    );
}

#[test]
fn a_point_mass_takes_no_volume_term_and_gates_on_its_image() {
    // `Dirac(f(c))`: the base is scored at its atom, and `iszero(y − f(c))` decides.
    for src in [
        "d = pushfwd(fn(2.0 * _ + 1.0), Dirac(0.5))\nlp = logdensityof(d, 2.0)",
        "d = locscale(Dirac(0.5), 1.0, 2.0)\nlp = logdensityof(d, 2.0)",
        "d = pushfwd(exp, Dirac(0.5))\nlp = logdensityof(d, 1.6487212707001282)",
        "d = pushfwd(fn(exp.(_)), Dirac([0.5, 1.0]))\n\
         lp = logdensityof(d, [1.6487212707001282, 2.718281828459045])",
    ] {
        let out = lp(src);
        assert_eq!(pir_head(&out), "ifelse", "{src}:\n{out}");
        assert!(
            call_arg(&out, "ifelse", 0).contains("(iszero "),
            "{src}: the forward round trip:\n{out}"
        );
        let arm = call_arg(&out, "ifelse", 1);
        assert_eq!(
            pir_head(&arm),
            "builtin_logdensityof",
            "{src}: no volume term:\n{out}"
        );
        assert!(!out.contains("(log "), "{src}: no log-volume:\n{out}");
    }
}

#[test]
fn a_counting_base_still_takes_no_volume_term() {
    let out = lp("d = pushfwd(fn(2.0 * _ + 1.0), Poisson(rate = 3.0))\nlp = logdensityof(d, 7.0)");
    assert_eq!(
        pir_head(&call_arg(&out, "ifelse", 1)),
        "builtin_logdensityof",
        "{out}"
    );
}

/// 2·log 3, mpmath 1.4.1 at 50 digits: 2.1972245773362193828.
const TWO_LOG_3: f64 = 2.197_224_577_336_219_4;

const D: &str = "D = Dirichlet(alpha = [2.0, 3.0, 4.0])\n";

/// The volume terms of nested `sub`s, outermost first.
fn volumes(mut out: String, depth: usize) -> Vec<f64> {
    let mut v = Vec::new();
    for _ in 0..depth {
        v.push(eval(&call_arg(&out, "sub", 1)));
        out = call_arg(&out, "sub", 0);
    }
    v
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 8.0 * f64::EPSILON * b.abs().max(1.0)
}

#[test]
fn a_map_of_a_mapped_simplex_law_keeps_the_free_dimension() {
    // A bijection keeps the dimension of its support, so the outer map sees the
    // simplex's n − 1 free coordinates too: 2·log 2 + 2·log 3 for 3x of 2x
    // (mpmath 3.5835189384561100016), where a full-dimensional reading takes 3·log 3.
    let out = lp(&format!(
        "{D}d = pushfwd(fn(3.0 .* _), pushfwd(fn(2.0 .* _), D))\n\
         lp = logdensityof(d, [1.2, 1.8, 3.0])"
    ));
    let v = volumes(out, 2);
    assert!(close(v[0], TWO_LOG_3) && close(v[1], TWO_LOG_2), "{v:?}");
    assert!(close(v[0] + v[1], 3.583_518_938_456_11), "{v:?}");
    // A scale over a shift: 2·log 2 outside, nothing inside.
    let out = lp(&format!(
        "{D}d = pushfwd(fn(2.0 .* _), pushfwd(fn(_ .+ 1.0), D))\n\
         lp = logdensityof(d, [2.4, 2.6, 3.0])"
    ));
    let v = volumes(out, 2);
    assert!(close(v[0], TWO_LOG_2) && v[1] == 0.0, "{v:?}");
    // Three levels deep.
    let out = lp(&format!(
        "{D}d = pushfwd(fn(2.0 .* _), pushfwd(fn(_ .+ 1.0), pushfwd(fn(3.0 .* _), D)))\n\
         lp = logdensityof(d, [3.2, 3.8, 5.0])"
    ));
    let v = volumes(out, 3);
    assert!(
        close(v[0], TWO_LOG_2) && v[1] == 0.0 && close(v[2], TWO_LOG_3),
        "{v:?}"
    );
}

#[test]
fn a_uniform_scale_over_an_explicit_bijection_counts_the_free_cells() {
    // The outer term takes cells − deficit; the inner one keeps its author's value.
    let out = lp(&format!(
        "{D}b = bijection(fn(2.0 .* _), fn(_ ./ 2.0), 3.0 * log(2.0))\n\
         d = pushfwd(fn(3.0 .* _), pushfwd(b, D))\n\
         lp = logdensityof(d, [1.2, 1.8, 3.0])"
    ));
    let v = volumes(out, 2);
    assert!(
        close(v[0], TWO_LOG_3) && close(v[1], 1.5 * TWO_LOG_2),
        "{v:?}"
    );
}

#[test]
fn every_composed_uniform_affine_map_lowers() {
    // The one set the Stan emitter reads too: `./` and composed steps included.
    for (map, want) in [
        ("fn(_ ./ 2.0)", -TWO_LOG_2),
        ("fn((_ .+ 1.0) .* 2.0)", TWO_LOG_2),
        ("fn(2.0 .- _)", 0.0),
    ] {
        let out = lp(&format!(
            "{D}d = pushfwd({map}, D)\nlp = logdensityof(d, [0.1, 0.15, 0.25])"
        ));
        let v = eval(&call_arg(&out, "sub", 1));
        assert!(close(v, want), "`{map}`: {v}\n{out}");
    }
}

#[test]
fn a_cellwise_jacobian_omits_the_dependent_entry() {
    let point = "[1.2, 1.8, 3.0]";
    for m in [
        "pushfwd(fn(exp.(_)), pushfwd(fn(2.0 .* _), D))",
        "pushfwd(fn(exp.(_)), pushfwd(neg, D))",
        "pushfwd(fn(exp.(_)), pushfwd(fn(_ .+ 1.0), Lebesgue(zerosum(3))))",
        "pushfwd(fn([2.0,3.0,4.0] .* _),D)",
        "pushfwd(fn(broadcast(exp, _)),D)",
    ] {
        let out = lp(&format!(
            "{D}d={m}
lp=logdensityof(d,{point})"
        ));
        // The inverse uses all three entries. The volume uses entries 1 and 2.
        assert!(
            common::strip_meta(&out).contains("(indicesof (zeros 2))"),
            "{out}"
        );
    }
}

#[test]
fn mapped_atoms_use_the_forward_image() {
    // At the image of the atom the volume is zero even if rounding
    // would move the inverse off its location.
    let continuous =
        "normalize(superpose(weighted(0.5, Dirac(1.0)), weighted(0.5, Normal(0.0, 1.0))))";
    for (src, point) in [
        (format!("pushfwd(fn(2.0 * _), {continuous})"), "2.0"),
        (format!("locscale({continuous}, 0.1, 0.3)"), "0.4"),
    ] {
        let out = lp(&format!(
            "d = {src}
lp = logdensityof(d, {point})"
        ));
        assert!(
            out.contains("ifelse") && out.contains("iszero") && out.contains("Dirac"),
            "{out}"
        );
    }
    // A superposition holding the law of a `Dirac` draw.
    let out = lp(
        "x ~ Dirac(1.0)\nd = pushfwd(fn(2.0 * _), normalize(superpose(weighted(0.5, lawof(x)), \
         weighted(0.5, Normal(0.0, 1.0)))))\nlp = logdensityof(d, 2.0)",
    );
    assert!(out.contains("Dirac") && out.contains("ifelse"), "{out}");
    // A point mass not written as `Dirac(c)`: a tilt onto a `Dirac`, an applied
    // kernel whose body is a `Dirac`, the law of a `Dirac` draw. None takes a
    // volume term.
    for (pre, src) in [
        (
            "",
            "pushfwd(fn(2.0 * _), tilt(Normal(0.0, 1.0), Dirac(0.5)))",
        ),
        (
            "c = elementof(reals)\nK = functionof(Dirac(c), c = c)\n",
            "pushfwd(fn(2.0 * _), K(0.3))",
        ),
        ("x ~ Dirac(0.5)\nL = lawof(x)\n", "pushfwd(fn(2.0 * _), L)"),
        (
            "x ~ Dirac(0.5)\nz ~ Normal(x, 1.0)\n",
            "pushfwd(fn(2.0 * _), lawof(x))",
        ),
    ] {
        let reason = refusal(&format!("{pre}d = {src}\nlp = logdensityof(d, 0.6)"));
        assert!(
            reason.contains("point mass that is not written as `Dirac(c)`"),
            "`{src}`: {reason}"
        );
    }
    // Marginalizing the random location gives a Normal. Its image has
    // the same preimage score and volume correction as the direct map.
    let marginal = lp(
        "mu ~ Normal(0.0, 1.0)\nx ~ Dirac(mu)\nd = pushfwd(fn(2.0 * _), lawof(x))\n\
         lp = logdensityof(d, 1.0)",
    );
    let direct = lp("d = pushfwd(fn(2.0 * _), Normal(0.0, 1.0))\nlp = logdensityof(d, 1.0)");
    assert_eq!(marginal, direct);
    assert!(marginal.contains("Normal"), "{marginal}");
    assert_eq!(eval(&call_arg(&marginal, "builtin_logdensityof", 2)), 0.5);
    assert_eq!(eval(&call_arg(&marginal, "sub", 1)), 2.0_f64.ln());
    // The joint law of such a draw and its ancestor is a point mass in the draw
    // given the ancestor, beside a continuous part.
    let reason = refusal(
        "y = elementof(cartpow(reals, 2))\nmu ~ Normal(0.0, 1.0)\nx ~ Dirac(mu)\n\
         d = pushfwd(fn(2.0 .* _), lawof([x, mu]))\nlp = logdensityof(d, y)",
    );
    assert!(
        reason.contains("holds a point mass beside other components"),
        "{reason}"
    );
    // The law of a continuous draw keeps main's change of variables.
    let out =
        lp("x ~ Normal(0.0, 1.0)\nd = pushfwd(fn(2.0 * _), lawof(x))\nlp = logdensityof(d, 1.0)");
    assert!(out.contains("builtin_logdensityof Normal"), "{out}");
    assert!(
        out.contains("(abs 2.0)"),
        "the volume term log|2| stays:\n{out}"
    );
    // A Dirichlet behind a kernel keeps its free dimension.
    let out = lp(
        "a = elementof(cartpow(posreals, 3))\nK = functionof(Dirichlet(a), a = a)\n\
         d = pushfwd(fn(2.0 .* _), K([2.0, 3.0, 4.0]))\nlp = logdensityof(d, [0.4, 0.6, 1.0])",
    );
    let v = eval(&call_arg(&out, "sub", 1));
    assert!(close(v, TWO_LOG_2), "{v}\n{out}");
    // The unmapped mixture keeps its density.
    let out = lp(&format!("d = {continuous}\nlp = logdensityof(d, 1.0)"));
    assert!(out.contains("builtin_logdensityof Normal"), "{out}");
    // Over a discrete variate the counting path snaps the preimage, so the map
    // of a count mixture still lowers.
    let count = "superpose(weighted(0.3, Dirac(0)), weighted(0.7, Poisson(2.0)))";
    let out = lp(&format!(
        "d = pushfwd(fn(2 * _), {count})\nlp = logdensityof(d, 4)"
    ));
    assert!(out.contains("builtin_logdensityof Poisson"), "{out}");
}

#[test]
fn a_named_field_keeps_its_reference_dimension() {
    for (line, square) in [
        (
            "Lebesgue(cartprod(a=stdsimplex(2)))",
            "Lebesgue(cartprod(a=cartpow(unitinterval,2)))",
        ),
        (
            "joint(a=Dirichlet([1.0,1.0]))",
            "joint(a=iid(Uniform(unitinterval),2))",
        ),
    ] {
        let src = format!(
            "d = superpose({line}, weighted(4.0, {square}))\n\
             lp = logdensityof(d, record(a=[0.25,0.75]))"
        );
        let reason = refusal(&src);
        assert!(
            reason.contains("no common reference: the references disagree on the overlap"),
            "{reason}"
        );
    }
}

#[test]
fn a_superposition_of_different_dimensions_refuses() {
    let mixed = "superpose(weighted(0.5, iid(Normal(0.0, 1.0), 2)), \
                 weighted(0.5, Dirichlet(alpha = [1.0, 1.0])))";
    for m in [
        mixed.to_string(),
        "superpose(Uniform(support=stdsimplex(2)), Uniform(cartpow(unitinterval,2)))".to_string(),
        format!("pushfwd(fn(2.0 .* _ .+ 3.0), {mixed})"),
    ] {
        let reason = refusal(&format!("d = {m}\nlp = logdensityof(d, [0.25, 0.75])"));
        assert!(
            reason.contains("no common reference: the references disagree on the overlap"),
            "`{m}`: {reason}"
        );
    }
    // Two simplex laws of one length share a reference measure and still lower.
    let same = "superpose(weighted(0.5, Dirichlet(alpha = [1.0, 2.0])), \
                weighted(0.5, Dirichlet(alpha = [2.0, 1.0])))";
    let out = lp(&format!("d = {same}\nlp = logdensityof(d, [0.25, 0.75])"));
    assert!(out.contains("builtin_logdensityof Dirichlet"), "{out}");
}

const SIMPLEX: &str = "D=Dirichlet([1.0,1.0])\n";
const POINT: &str = "[0.25,0.75]";

#[test]
fn a_projection_keeps_exactly_the_selected_factors() {
    // Each retained Dirichlet has density Γ(2)/Γ(1)² = 1. Each sum has density 2.
    for src in [
        "f=fn(get(_,[1]))\nP=pushfwd(f,iid(D,2))",
        "P=pushfwd(fn(get(_,[1])),normalize(iid(D,2)))",
        "P=pushfwd(fn(get(_,[1])),pushfwd(fn(get(_,[1,2])),iid(D,3)))",
    ] {
        for (m, terms) in [("P", 1), ("superpose(P,iid(D,1))", 2)] {
            let out = lp(&format!("{SIMPLEX}{src}\nlp=logdensityof({m},[{POINT}])"));
            assert_eq!(
                out.matches("builtin_logdensityof Dirichlet").count(),
                terms,
                "{out}"
            );
            assert_eq!(out.contains("logsumexp"), terms == 2, "{out}");
        }
    }
    let out = lp(&format!(
        "{SIMPLEX}P=pushfwd(fn(get(_,[\"b\"])),joint(a=Dirac(0.0),b=D))\nlp=logdensityof(superpose(P,joint(b=D)),record(b={POINT}))"
    ));
    assert!(!out.contains("Dirac") && out.contains("logsumexp"), "{out}");
    assert_eq!(
        out.matches("builtin_logdensityof Dirichlet").count(),
        2,
        "{out}"
    );
}

#[test]
fn overlapping_references_must_agree_at_each_factor() {
    for (a, b, point) in [
        (
            "joint(a=pushfwd(fn(get(_,[1])),iid(D,2)))",
            "joint(a=iid(Lebesgue(cartpow(unitinterval,2)),1))",
            "record(a=[[0.25,0.75]])",
        ),
        (
            "iid(pushfwd(neg,D),1)",
            "iid(Lebesgue(cartpow(interval(-1.0,0.0),2)),1)",
            "[[-0.25,-0.75]]",
        ),
        (
            "iid(pushfwd(neg,D),1)",
            "iid(iid(Uniform(interval(-1.0,0.0)),2),1)",
            "[[-0.25,-0.75]]",
        ),
        (
            "pushfwd(fn(get(_,[\"a\"])),joint(a=D,b=iid(Normal(0.0,1.0),2)))",
            "joint(a=iid(Uniform(unitinterval),2))",
            "record(a=[0.25,0.75])",
        ),
        (
            "LKJ(2,1.0)",
            "Lebesgue(cartpow(interval(-1.0,1.0),[2,2]))",
            "eye(2)",
        ),
        (
            "iid(LKJ(2,1.0),2)",
            "iid(Lebesgue(cartpow(interval(-1.0,1.0),[2,2])),2)",
            "[eye(2),eye(2)]",
        ),
        (
            "Uniform(stdsimplex(2))",
            "Uniform(cartpow(unitinterval,2))",
            POINT,
        ),
    ] {
        let reason = refusal(&format!(
            "{SIMPLEX}lp=logdensityof(superpose({a},{b}),{point})"
        ));
        assert!(
            reason.contains("no common reference: the references disagree on the overlap"),
            "{reason}"
        );
    }
    // LKJ(2,1) is uniform on the interval (-1,1). Two copies sum to 1.
    let out = lp("lp=logdensityof(superpose(LKJ(2,1.0),LKJ(2,1.0)),eye(2))");
    assert_eq!(out.matches("builtin_logdensityof LKJ").count(), 2, "{out}");
    assert!(out.contains("logsumexp"));
}

#[test]
fn a_reordering_preserves_mass_but_duplication_and_coupling_do_not_drop() {
    let point = format!("[{POINT},{POINT}]");
    let out = lp(&format!(
        "{SIMPLEX}P=pushfwd(fn(get(_,[2,1])),iid(D,2))\nlp=logdensityof(superpose(P,iid(D,2)),{point})"
    ));
    assert!(
        out.contains("logsumexp") && out.contains("Dirichlet"),
        "{out}"
    );
    let duplicate = refusal(&format!(
        "{SIMPLEX}lp=logdensityof(pushfwd(fn(get(_,[1,1])),iid(D,2)),{point})"
    ));
    assert!(duplicate.contains("selects index 1 twice"), "{duplicate}");
    // E[exp(a[1] b)] = exp(1/32), not 1. Integration is unsupported.
    let coupled = refusal(&format!(
        "{SIMPLEX}M=weighted(r -> exp(r.a[1]*r.b),joint(a=D,b=Normal(0.0,1.0)))\nlp=logdensityof(pushfwd(fn(get(_,[\"a\"])),M),record(a={POINT}))"
    ));
    assert!(
        coupled.contains("structural projection") && coupled.contains("got \x60weighted\x60"),
        "{coupled}"
    );
}

#[test]
fn the_posterior_uses_the_prior_reference() {
    let model = "p ~ Dirichlet([1.0,1.0])\ny ~ Normal(p[1],1.0)\nprior=lawof(record(p=p))\nK=kernelof(record(y=y),p=p)\nL=likelihoodof(K,record(y=0.5))\npost=bayesupdate(L,prior)\n";
    let mismatch = refusal(&format!(
        "{model}u ~ Uniform(cartpow(unitinterval,2))\nF=weighted(4.0,lawof(record(p=u)))\nlp=logdensityof(superpose(post,F),record(p={POINT}))"
    ));
    assert!(
        mismatch.contains("no common reference: the references disagree on the overlap"),
        "{mismatch}"
    );
    // φ(1/4) exp(-1/4) = exp(-9/32)/sqrt(2π). Only p[1] is free.
    let out = common::strip_meta(&lp(&format!(
        "{model}lp=logdensityof(pushfwd(r -> record(p=exp.(r.p)),post),record(p=exp.({POINT})))"
    )));
    assert!(
        out.contains("Normal")
            && out.contains("Dirichlet")
            && out.contains("(indicesof (zeros 1))"),
        "{out}"
    );
    // The Gaussian score is unchanged at 1/4 and 3/4. The uniform term
    // contributes zero at 1/4 and one at 3/4.
    for x in ["0.25", "0.75"] {
        let out = common::strip_meta(&lp(&format!(
            "U=Uniform(unitinterval)\nS=superpose(Dirac(0.25),U)\nmu=elementof(reals)\nL=likelihoodof(functionof(Normal(mu,1.0),mu),0.5)\nP=joint(mu=S)\npost=bayesupdate(L,P)\nlp=logdensityof(superpose(post,joint(mu=U)),record(mu={x}))"
        )));
        assert!(
            out.contains("Normal") && out.contains("Dirac") && out.matches("iszero").count() >= 2,
            "{out}"
        );
    }
}

const MIX: &str = "A=Dirac(0.25)\nU=Uniform(unitinterval)\nS=superpose(A,U)\n";

#[test]
fn mixed_products_gate_only_the_strata_missing_from_a_summand() {
    // At 1/4 the uniform summand gives zero. Away from the atom it adds one.
    for (m, x) in [
        ("superpose(joint(mu=S),joint(mu=U))", "record(mu=0.25)"),
        (
            "superpose(relabel(joint(S),[\"mu\"]),relabel(joint(U),[\"mu\"]))",
            "record(mu=0.75)",
        ),
        ("superpose(iid(S,2),iid(U,2))", "[0.25,0.75]"),
        (
            "superpose(joint(a=S,b=N),joint(a=U,b=N))",
            "record(a=0.25,b=0.0)",
        ),
    ] {
        let out = lp(&format!("{MIX}N=Normal(0.0,1.0)\nlp=logdensityof({m},{x})"));
        assert!(
            out.matches("iszero").count() >= 2 && out.contains("logsumexp"),
            "{out}"
        );
    }
    // A missing coordinate excludes a whole correlated term. The Gaussian
    // remains intact and gives 1/(2π sqrt(1 - 0.6²)) = 5/(8π) at the origin.
    let out = lp(&format!(
        "{MIX}V=rowstack([[1.0,0.6],[0.6,1.0]])\nG=relabel(MvNormal([0.0,0.0],V),[\"a\",\"b\"])\nlp=logdensityof(superpose(joint(a=A,b=U),G),record(a=0.25,b=0.5))"
    ));
    assert!(
        out.contains("MvNormal") && out.contains("iszero") && out.contains("ifelse"),
        "{out}"
    );
    let out = lp(&format!(
        "{MIX}lp=logdensityof(superpose(joint(A,Dirac(0.75)),Uniform(stdsimplex(2))),{POINT})"
    ));
    assert_eq!(out.matches("iszero").count(), 2, "{out}");
    // The box has area four and misses the entire simplex.
    let out = lp(
        "lp=logdensityof(superpose(Uniform(stdsimplex(2)),Uniform(cartpow(interval(2.0,4.0),2))),[3.0,3.0])",
    );
    assert_eq!(
        out.matches("builtin_logdensityof Uniform").count(),
        2,
        "{out}"
    );
}

#[test]
fn flatten_before_combining_at_the_crossing() {
    let source = "P=joint(a=A,b=U)\nQ=joint(a=U,b=A)\nH=relabel(pushfwd(x -> 5.0 .* x,Uniform(stdsimplex(2))),[\"a\",\"b\"])\n";
    for parts in [
        "P,Q",
        "superpose(P,Q),H",
        "superpose(P,H),Q",
        "superpose(Q,H),P",
        "P,Q,H",
    ] {
        let out = lp(&format!(
            "{MIX}{source}lp=logdensityof(superpose({parts}),record(a=0.25,b=0.25))"
        ));
        // Both atom lines have density zero at the crossing.
        assert_eq!(out.matches("logsumexp").count(), 1, "{out}");
        assert!(out.matches("iszero").count() >= 2, "{out}");
    }
}

#[test]
fn keep_the_kernel_locations_after_application() {
    let src = "z=elementof(booleans)\nK=functionof(superpose(Dirac(ifelse(z,0.25,0.75)),Uniform(unitinterval)),z)\n";
    for argument in ["true", "false"] {
        let out = lp(&format!("{src}lp=logdensityof(K({argument}),0.75)"));
        // The uniform part is absent at both possible locations.
        assert!(out.matches("iszero").count() >= 2, "{out}");
    }
    let out = lp("n=elementof(integers)\nK=functionof(Dirac(n),n)\nlp=logdensityof(K(2),2)");
    assert!(out.contains("Dirac") && !out.contains("iszero"), "{out}");
    let why = refusal(
        "mu=elementof(reals)\nL=likelihoodof(functionof(superpose(Dirac(mu),Uniform(unitinterval)),mu),0.25)\nlp=logdensityof(L,record(mu=0.5))",
    );
    assert!(why.contains("no density exists"), "{why}");
}

#[test]
fn scaled_mixed_laws_apply_volume_on_each_continuous_factor() {
    for x in ["0.5", "1.5"] {
        // A scales to a point of mass one. U scales to density 1/2.
        let out = lp(&format!("{MIX}lp=logdensityof(pushfwd(x -> 2.0*x,S),{x})"));
        assert!(
            out.contains("ifelse") && out.contains("log") && out.contains("Dirac"),
            "{out}"
        );
        // The second uniform contributes a further 1/2 in both cases.
        let out = lp(&format!(
            "{MIX}lp=logdensityof(locscale(joint(S,U),[0.0,0.0],2.0 .* eye(2)),[{x},1.0])"
        ));
        assert!(
            out.contains("Dirac")
                && !out.contains("logabsdet")
                && out.matches("builtin_logdensityof Uniform").count() == 2,
            "{out}"
        );
    }
}

#[test]
fn the_bernoulli_success_likelihood_uses_only_the_first_coordinate() {
    // L(p) = exp(-p[1]), hence P(p[1]<1/2) = (1-exp(-1/2))/(1-exp(-1)).
    let model = "p ~ Uniform(stdsimplex(2))
y ~ Bernoulli(densityof(pushfwd(x -> exp.(x), Uniform(stdsimplex(2))), exp.(p)))
prior=lawof(record(p=p))
K=kernelof(record(y=y),p=p)
L=likelihoodof(K,record(y=true))
post=bayesupdate(L,prior)";
    let out = common::strip_meta(&lp(&format!(
        "{model}\nlp=logdensityof(post,record(p={POINT}))"
    )));
    assert!(
        out.contains("Bernoulli") && out.contains("(indicesof (zeros 1))"),
        "{out}"
    );
}

#[test]
fn weighting_truncation_and_normalization_keep_the_point_in_the_reference() {
    let model = "mu=elementof(reals)\nL=likelihoodof(functionof(Normal(mu,1.0),mu),0.5)";
    for m in [
        "superpose(weighted(0.0,A),U)",
        "truncate(S,interval(0.5,1.0))",
        "normalize(S)",
    ] {
        // At the point the second summand contributes zero in both paths.
        // The first contributes 0, 0, 1/2, times φ(1/4) after updating.
        let prior = lp(&format!("{MIX}lp=logdensityof(superpose({m},U),0.25)"));
        let posterior = lp(&format!(
            "{MIX}{model}\nP=joint(mu={m})\npost=bayesupdate(L,P)\nlp=logdensityof(superpose(post,joint(mu=U)),record(mu=0.25))"
        ));
        for out in [prior, posterior] {
            assert!(
                out.contains("iszero") && out.contains("ifelse") && out.contains("Dirac"),
                "{out}"
            );
        }
    }
}

#[test]
fn incompatible_and_unresolved_references_have_distinct_reasons() {
    // At [0.5,1.5] only the simplex contributes, with density 1/2.
    let why = refusal(&format!(
        "{SIMPLEX}lp=logdensityof(pushfwd(fn(2.0 .* _),superpose(D,Uniform(cartpow(interval(2.0,4.0),2)))),[0.5,1.5])"
    ));
    assert!(why.contains("unsupported image"), "{why}");
    let mismatch = "no common reference: the references disagree on the overlap";
    // Three copies of this lower bound add to 1 - 2^-54.
    let thin =
        "superpose(Uniform(stdsimplex(3)),Uniform(cartpow(interval(0.3333333333333333,1.0),3)))";
    let why = refusal(&format!("lp=logdensityof({thin},[0.2,0.3,0.5])"));
    assert!(why.contains(mismatch), "{why}");
    for point in ["[0.25,0.75]", "[2.0,2.0]"] {
        let why = refusal(&format!(
            "{SIMPLEX}lp=logdensityof(superpose(Dirac({point}),D,Uniform(cartpow(unitinterval,2))),[0.3,0.7])"
        ));
        assert!(why.contains(mismatch), "{why}");
    }
    let box_law = "Lebesgue(cartpow(interval(-1.0,1.0),[2,2]))";
    for dist in ["LKJ", "LKJCholesky"] {
        let corr = format!("{dist}(1+1,1.0)");
        for (lhs, rhs) in [
            (
                format!("a=Dirac(0.0),b={corr}"),
                format!("a=Dirac(0.0),b={box_law}"),
            ),
            (
                format!("b={corr},a=Dirac(0.0)"),
                format!("b={box_law},a=Dirac(0.0)"),
            ),
            (format!("a=S,b={corr}"), format!("a=U,b={box_law}")),
        ] {
            let why = refusal(&format!(
                "{MIX}lp=logdensityof(superpose(joint({lhs}),joint({rhs})),record(a=0.0,b=eye(2)))"
            ));
            assert!(why.contains(mismatch), "{why}");
        }
    }
    let why = refusal(&format!(
        "{SIMPLEX}lp=logdensityof(superpose(pushfwd(fn(get(_,[\"a\"])),relabel(iid(D,2),[\"a\",\"b\"])),joint(a=iid(Uniform(unitinterval),2))),record(a={POINT}))"
    ));
    assert!(why.contains(mismatch), "{why}");
    for src in [
        "superpose(iid(S,[2,2]),iid(U,[2,2])),rowstack([[0.25,0.75],[0.75,0.75]])",
        "superpose(joint(a=A,b=U),Uniform(cartprod(a=unitinterval,b=unitinterval))),record(a=0.25,b=0.5)",
        "superpose(Dirac(eye(2)),LKJ(2,1.0)),eye(2)",
    ] {
        let why = refusal(&format!("{MIX}lp=logdensityof({src})"));
        assert!(why.contains("unsupported reference"), "{why}");
    }
    let why = refusal(
        "n=elementof(integers)\nK=functionof(superpose(Dirac(0.5*n),Uniform(unitinterval)),n)\nlp=logdensityof(K(2),0.5)",
    );
    assert!(
        why.contains("unsupported reference") && why.contains("locations"),
        "{why}"
    );
    for location in ["n", "1.0-2.0*n"] {
        let why = refusal(&format!(
            "n=elementof(reals)\nK=functionof(superpose(Dirac({location}),Uniform(unitinterval)),n)\nlp=logdensityof(K(0.2),0.5)",
        ));
        assert!(
            why.contains("no density exists") && why.contains("uncountably"),
            "{why}"
        );
    }
    let why = refusal(&format!(
        "{MIX}lp=logdensityof(locscale(joint(S,U),1.0,2.0),[1.5,1.5])"
    ));
    assert!(why.contains("shift of the same shape"), "{why}");
}

#[test]
fn a_permutation_needs_the_reference_of_its_input() {
    // At (.5,.5) the new first coordinate is 2(1-p), with density 1/2.
    // For the exponential map the corresponding density is exp(-.75).
    for (map, x) in [
        ("[1.0,2.0] .* _", "[1.0,0.5]"),
        ("exp.(_)", "exp.([0.75,0.25])"),
    ] {
        let m = format!("locscale(pushfwd(fn({map}),D),[0.0,0.0],rowstack([[0.0,1.0],[1.0,0.0]]))");
        for base in [
            m.clone(),
            format!("superpose({m},pushfwd(fn([2.0,1.0] .* _),D))"),
        ] {
            let why = refusal(&format!("{SIMPLEX}lp=logdensityof({base},{x})"));
            assert!(
                why.contains("unsupported map on a lower-dimensional support"),
                "{why}"
            );
        }
    }
}

#[test]
fn a_line_inside_a_whole_box_has_length_and_zero_area() {
    let square = "Uniform(cartpow(unitinterval,2))";
    for law in [
        format!("joint(Dirac(0.5),U),{square}"),
        format!("locscale({square},[0.0,0.0],1.0),joint(Dirac(0.5),U)"),
        format!("joint(A,U),{square}"),
        format!("Dirac([0.25,0.75]),joint(A,U),{square}"),
        "joint(U,A),Uniform(cartprod(unitinterval,unitinterval))".to_string(),
    ] {
        let why = refusal(&format!("{MIX}lp=logdensityof(superpose({law}),[0.5,0.5])"));
        assert!(
            why.contains("references disagree on the overlap"),
            "{law} {why}"
        );
    }
}

#[test]
fn combine_diffuse_factors_before_testing_the_simplex() {
    for parts in ["iid(S,2)", "joint(S,U)"] {
        for args in [format!("{parts},D"), format!("D,{parts}")] {
            let why = refusal(&format!(
                "{MIX}{SIMPLEX}lp=logdensityof(superpose({args}),[0.25,0.75])"
            ));
            assert!(
                why.contains("no common reference: the references disagree on the overlap"),
                "{args} {why}"
            );
        }
    }
    // The combined factors supply area on the square, so the simplex
    // has positive length and zero area on the overlap.
    for parts in [
        "joint(A,U),joint(U,Dirac(0.5))",
        "joint(U,A),joint(A,U)",
        "joint(Dirac(0.5),U),joint(U,Dirac(0.5))",
    ] {
        for args in [
            format!("{parts},D"),
            format!("D,{parts}"),
            format!("{parts},locscale(D,[0.25,-0.25],1.0)"),
        ] {
            for x in ["[0.25,0.75]", "[0.5,0.5]", "[0.5,0.25]"] {
                let why = refusal(&format!(
                    "{MIX}{SIMPLEX}lp=logdensityof(superpose({args}),{x})"
                ));
                assert!(
                    why.contains("references disagree on the overlap"),
                    "{args} {why}"
                );
            }
        }
    }
    for query in [
        "joint(Dirac([0.25,0.75]),iid(U,1)),joint(D,iid(U,1))",
        "joint(D,iid(U,1)),joint(iid(U,2),iid(Uniform(interval(2.0,3.0)),1))",
    ] {
        let why = refusal(&format!(
            "{MIX}{SIMPLEX}lp=logdensityof(superpose({query}),[0.25,0.75,0.5])"
        ));
        assert!(why.contains("unsupported"), "{query} {why}");
    }
    for rhs in [
        "iid(U,2),Uniform(cartpow(interval(2.0,4.0),2))",
        "Uniform(cartpow(interval(2.0,4.0),2)),iid(U,2)",
    ] {
        let why = refusal(&format!(
            "{MIX}{SIMPLEX}lp=logdensityof(superpose(joint(D,D),joint({rhs})),[0.25,0.75,0.25,0.75])"
        ));
        assert!(why.contains("unsupported"), "{rhs} {why}");
    }
    for loc in ["0.25*n+m", "n+m", "m+n", "n*m"] {
        let why = refusal(&format!(
            "n=elementof(integers)
m=elementof(reals)
K=functionof(Dirac({loc}),n,m)
lp=logdensityof(K(1,0.25),0.5)"
        ));
        assert!(
            why.contains("no density exists") && why.contains("uncountably"),
            "{loc} {why}"
        );
    }
}

#[test]
fn normalization_requires_positive_total_mass_across_all_levels() {
    for law in [
        "weighted(0.0,Normal(0.0,1.0))",
        "weighted(0.5,weighted(0.0,Normal(0.0,1.0)))",
        "weighted(3.0,superpose(weighted(0.0,Normal(0.0,1.0)),weighted(0.0,Normal(1.0,1.0))))",
        "weighted(1.0-1.0,Normal(0.0,1.0))",
        "weighted(1.0/2.0-0.5,Normal(0.0,1.0))",
        "superpose(weighted(0.0,Normal(0.0,1.0)),weighted(0.5,superpose(weighted(0.0,Normal(1.0,1.0)),weighted(0.0,Normal(2.0,1.0)))))",
    ] {
        let why = refusal(&format!("s=densityof(normalize({law}),0.0)"));
        assert!(
            why.contains("normalize requires nonzero total mass"),
            "{why}"
        );
    }
}

#[test]
fn normalization_rejects_products_that_cannot_give_positive_mass() {
    for w in ["0.0*x+0.0", "0.0*x+x*0.0", "x*0.0"] {
        let term = format!("weighted({w},Normal(0.0,1.0))");
        for law in [
            term.clone(),
            format!("superpose({term},weighted(0.0,Normal(1.0,1.0)))"),
        ] {
            let why = refusal(&format!(
                "x=elementof(reals)\ns=densityof(normalize({law}),0.0)"
            ));
            assert!(
                why.contains("normalize requires nonzero total mass"),
                "{why}"
            );
        }
    }
}

#[test]
fn invalid_weights_are_not_empty_summands() {
    for w in ["0.0*inf", "inf*0.0", "x*0.0", "inf-inf", "0.0/0.0"] {
        let atom = format!("weighted({w},Dirac(0.0))");
        let sum = format!("superpose({atom},Exponential(1.0))");
        let nested = format!("weighted(0.0,weighted({w},Normal(0.0,1.0)))");
        for law in [
            atom.clone(),
            sum.clone(),
            format!("pushfwd(fn(log(_)),{sum})"),
            format!("normalize({atom})"),
            format!("superpose({nested},Exponential(1.0))"),
            format!("normalize(superpose({nested},Exponential(1.0)))"),
            format!("pushfwd(fn(log(_)),superpose(weighted(0.0,{atom}),Exponential(1.0)))"),
        ] {
            let why = refusal(&format!("x=inf\ns=densityof({law},0.5)"));
            assert!(why.contains("weight cannot be NaN"), "{law} {why}");
        }
    }
}

#[test]
fn a_zero_outer_weight_preserves_inner_validity_checks() {
    for (inner, reason) in [
        (
            "weighted(-1.0,Normal(0.0,1.0))",
            "weight cannot be negative",
        ),
        (
            "normalize(weighted(0.0,Normal(0.0,1.0)))",
            "normalize requires nonzero total mass",
        ),
        (
            "normalize(weighted(0.0,Dirac(0.0)))",
            "normalize requires nonzero total mass",
        ),
    ] {
        let sum = format!("superpose(weighted(0.0,{inner}),Exponential(1.0))");
        for law in [sum.clone(), format!("pushfwd(fn(log(_)),{sum})")] {
            let why = refusal(&format!("s=densityof({law},0.5)"));
            assert!(why.contains(reason), "{law} {why}");
        }
    }
    let out = lp(
        "x=elementof(reals)\nM=normalize(weighted(x,Normal(0.0,1.0)))\nlp=logdensityof(superpose(weighted(0.0,M),Exponential(1.0)),0.5)",
    );
    assert!(out.contains("isfinite") && out.contains("ifelse"), "{out}");
}

#[test]
fn an_empty_summand_checks_the_law_before_scaling() {
    for (op, base) in [
        ("log", "Normal(0.0,1.0)"),
        ("sqrt", "Normal(0.0,1.0)"),
        ("log", "Uniform(interval(-1.0,1.0))"),
    ] {
        let term = format!("weighted(0.0,pushfwd(fn({op}(_)),{base}))");
        for rest in [
            "Exponential(1.0)",
            "weighted(0.0,Exponential(1.0)),Exponential(1.0)",
        ] {
            for x in ["0.5", "-0.5"] {
                let why = refusal(&format!("s=densityof(superpose({term},{rest}),{x})"));
                assert!(why.contains(&format!("forward map through {op}")), "{why}");
            }
        }
    }
    for rest in ["Exponential(1.0)", "Uniform(interval(0.0,2.0))"] {
        let expr = lp(&format!(
            "lp=logdensityof(superpose(weighted(0.0,Uniform(interval(1.0,0.0))),{rest}),0.5)"
        ));
        assert!(expr.contains("interval"), "{expr}");
    }
}

#[test]
fn a_null_boundary_of_one_summand_can_carry_an_atom() {
    for law in [
        "superpose(weighted(0.0,Dirac(0.0)),Dirac(0.0),Exponential(1.0))",
        "superpose(Dirac(0.0),Exponential(1.0))",
        "superpose(Exponential(1.0),Dirac(0.0))",
    ] {
        for (map, point) in [("log(_)", "log(0.5)"), ("1.0/_", "2.0")] {
            let why = refusal(&format!(
                "lp=logdensityof(pushfwd(fn({map}),{law}),{point})"
            ));
            assert!(why.contains("outside the supported domain"), "{why}");
        }
    }
}

#[test]
fn mixed_dimensions_survive_products_and_restrictions() {
    let base = "M=superpose(Uniform(cartpow(interval(2.0,4.0),2)),Uniform(stdsimplex(2)))\nB=Uniform(cartpow(unitinterval,2))";
    for (a, b, point) in [
        ("iid(M,2)", "iid(B,2)", "[[0.25,0.75],[0.5,0.5]]"),
        (
            "joint(a=M,b=Uniform(unitinterval))",
            "joint(a=B,b=Uniform(unitinterval))",
            "record(a=[0.25,0.75],b=0.5)",
        ),
        ("truncate(M,cartpow(interval(0.0,4.5),2))", "B", "[0.5,0.5]"),
    ] {
        for (x, y) in [(a, b), (b, a)] {
            let why = refusal(&format!(
                "{base}\nlp=logdensityof(superpose({x},{y}),{point})"
            ));
            assert!(why.contains("no common reference"), "{why}");
        }
    }
}

#[test]
fn applications_and_images_require_a_proven_reference() {
    for location in [
        "mu",
        "1.0-2.0*mu",
        "mu*mu",
        "exp(mu)",
        "mu*mu+mu",
        "sin(mu)",
        "0.25+mu-0.5*mu",
        "cos(mu)*cos(mu)-cos(mu)",
    ] {
        let why = refusal(&format!(
            "mu=elementof(reals)
K=functionof(Dirac({location}),mu)
lp=logdensityof(K(0.25),0.25)"
        ));
        assert!(
            why.contains("no density exists") && why.contains("uncountably"),
            "{why}"
        );
    }
    let why = refusal(
        "m ~ Normal(0.0,1.0)\nK=functionof(superpose(Dirac(m),Uniform(interval(0.0,4.0))),m)\ns=densityof(K(0.75),0.75)",
    );
    assert!(
        why.contains("no density exists") && why.contains("uncountably"),
        "{why}"
    );
    let why = refusal(
        "m ~ Normal(0.0,1.0)\nz ~ Normal(m,1.0)\nx ~ lawof(z)\nK=kernelof(x,z=z)\ns=logdensityof(K(0.5),0.5)",
    );
    assert!(why.contains("uncountably"), "{why}");
    for location in ["sin(mu)^2+cos(mu)^2", "ifelse(mu>0.0,mu,0.0)"] {
        let why = refusal(&format!(
            "mu=elementof(reals)\nK=functionof(Dirac({location}),mu)\nlp=logdensityof(K(0.5),0.75)"
        ));
        assert!(
            why.contains("unsupported reference") && why.contains("locations"),
            "{why}"
        );
    }
    for (n, scale, shift, lo, point) in [
        (2, "9.1", "0.64", "3.9099999999999997", "[0.27,7.55]"),
        (
            5,
            "14.38",
            "1.6",
            "1.276",
            "[1.276,1.276,1.276,1.276,1.276]",
        ),
    ] {
        let why = refusal(&format!(
            "lp=logdensityof(superpose(pushfwd(x -> {scale} .* x .- {shift},Uniform(stdsimplex({n}))),Uniform(cartpow(interval({lo},20.0),{n}))),{point})"
        ));
        assert!(why.contains("disagree on the overlap"), "{why}");
    }
    let why = refusal(
        "lp=logdensityof(locscale(iid(Normal(0.0,1.0),2),[0.0,0.0],rowstack([[1.0,2.0],[2.0,4.0]])),[1.0,2.0])",
    );
    assert!(why.contains("singular matrix"), "{why}");
    let why = refusal(
        "lp=logdensityof(superpose(Uniform(stdsimplex(2)),Uniform(cartpow(interval(1.0+1.0,4.0),2))),[3.0,3.0])",
    );
    assert!(why.contains("unsupported reference"), "{why}");
}

#[test]
fn emitted_densities_match_coordinate_volumes_and_point_masses() {
    use std::{
        f64::consts::PI,
        io::Write,
        process::{Command, Stdio},
    };
    // The parity suite supplies this checkout under Node 22.
    let Some(root) = std::env::var_os("FLATPPL_JS_DIR") else {
        eprintln!("Set FLATPPL_JS_DIR to score emitted densities");
        return;
    };
    let phi = |x: f64| (-x * x / 2.).exp() / (2. * PI).sqrt();
    let mut cases = Vec::new();
    let mut add = |src: String, want: f64| {
        let mut m = flatppl_syntax::parse(&src).unwrap();
        for d in flatppl_infer::infer(&mut m) {
            assert!(d.severity != flatppl_infer::Severity::Error, "{src}\n{d:?}");
        }
        let roots = [m.symbol("s").unwrap()];
        let out =
            common::determinize_with_roots(&m, &flatppl_infer::ModuleBundle::new(), Some(&roots))
                .unwrap_or_else(|e| panic!("{src}\n{e:?}"));
        assert!(is_flatpdl(&out).is_ok(), "{src}");
        cases.push((src, flatppl_syntax::print(&out), want));
    };
    let mut score = |query: &str, value| add(format!("{SIMPLEX}{MIX}s=densityof({query})"), value);
    let atomic = "superpose(weighted(0.5, pushfwd(x -> x + 0.0, Bernoulli(0.3))), \
                  weighted(0.5, Dirac(1.2)))";
    for (point, mass) in [("0.4", 0.15), ("0.1 + 0.3 * 1.2", 0.5), ("0.46", 0.)] {
        score(&format!("locscale({atomic},0.1,0.3),{point}"), mass);
    }
    score("superpose(logweighted(log(0.0),Beta(0.5,0.5)),U),0.0", 1.);
    score(
        "superpose(weighted(exp(0.5)-exp(0.5),Beta(0.5,0.5)),U),0.0",
        1.,
    );
    for w in [
        "log(1.0)",
        "log(2.0)-log(2.0)",
        "exp(-inf)",
        "0.0*exp(0.5)",
        "exp(0.5)*0.0",
    ] {
        let empty = format!("weighted({w},Beta(0.5,0.5))");
        score(&format!("superpose({empty},U),0.0"), 1.);
        score(&format!("normalize(superpose({empty},U)),0.0"), 1.);
        for pair in [format!("iid({empty},2)"), format!("joint({empty},U)")] {
            score(&format!("superpose({pair},iid(U,2)),[0.0,0.5]"), 1.);
        }
    }
    // A pole at the output is irrelevant to a zero law on the input.
    for query in [
        "pushfwd(fn(2.0*_),superpose(weighted(0.0,Beta(0.5,0.5)),Uniform(unitinterval))),1.0",
        "superpose(pushfwd(fn(2.0*_),weighted(0.0,Beta(0.5,0.5))),Uniform(interval(0.0,2.0))),1.0",
        "superpose(weighted(0.0,Beta(0.5,0.5)),Uniform(interval(0.0,2.0))),1.0",
        "superpose(logweighted(-inf,Beta(0.5,0.5)),Uniform(interval(0.0,2.0))),1.0",
    ] {
        score(query, 0.5);
    }
    for query in [
        "pushfwd(fn(log(_)),superpose(weighted(0.0,Gamma(0.5,1.0)),Exponential(1.0))),0.0",
        "superpose(pushfwd(fn(log(_)),weighted(0.0,Gamma(0.5,1.0))),pushfwd(fn(log(_)),Exponential(1.0))),0.0",
    ] {
        score(query, (-1.0f64).exp());
    }
    // A projection changes the input shape. The retained exponential has unit rate.
    for query in [
        "pushfwd(fn(get(_,[1])),superpose(weighted(0.0,iid(Normal(0.0,1.0),2)),iid(Exponential(1.0),2))),[0.5]",
        "superpose(pushfwd(fn(get(_,[1])),weighted(0.0,iid(Normal(0.0,1.0),2))),iid(Exponential(1.0),1)),[0.5]",
        r#"pushfwd(fn(get(_,["a"])),superpose(weighted(0.0,joint(a=Normal(0.0,1.0),b=Normal(0.0,1.0))),joint(a=Exponential(1.0),b=Normal(0.0,1.0)))),record(a=0.5)"#,
    ] {
        score(query, (-0.5f64).exp());
    }
    // The box cut either removes the simplex or leaves it disjoint
    // from the far box. Exactly one unit density remains at each point.
    let mix = "superpose(Uniform(stdsimplex(2)),Uniform(cartpow(interval(2.0,4.0),2)))";
    let unit = "Uniform(cartpow(unitinterval,2))";
    for (empty, other, point, value) in [
        (
            "joint(a=weighted(0.0,Uniform(stdsimplex(2))),b=Normal(0.0,1.0))",
            "joint(a=Uniform(cartpow(unitinterval,2)),b=Normal(0.0,1.0))",
            "record(a=[0.25,0.75],b=0.5)",
            phi(0.5),
        ),
        (
            "iid(weighted(0.0,U),2)",
            "Uniform(stdsimplex(2))",
            "[0.25,0.75]",
            1.,
        ),
        (
            "joint(U,weighted(0.0,U))",
            "Uniform(stdsimplex(2))",
            "[0.25,0.75]",
            1.,
        ),
        (
            "pushfwd(fn(2.0*_),weighted(0.0,Uniform(stdsimplex(2))))",
            "Uniform(cartpow(interval(0.0,2.0),2))",
            "[0.5,1.5]",
            0.25,
        ),
        (
            "weighted(0.0,normalize(weighted(2.0,U)))",
            "Exponential(1.0)",
            "0.5",
            (-0.5_f64).exp(),
        ),
    ] {
        for args in [format!("{empty},{other}"), format!("{other},{empty}")] {
            score(&format!("superpose({args}),{point}"), value);
        }
    }
    score(
        "superpose(weighted(0.0,logweighted(log(-1.0),Normal(0.0,1.0))),Exponential(1.0)),0.5",
        f64::NAN,
    );
    for w in [
        "weighted(0.0, D)",
        "logweighted(-inf, D)",
        "weighted(1.0-1.0, D)",
    ] {
        for args in [format!("{w},{unit}"), format!("{unit},{w}")] {
            score(&format!("superpose({args}),[0.25,0.75]"), 1.);
        }
    }
    for (map, base, point, want) in [
        ("sqrt(_)", "Uniform(unitinterval)", "0.5", 1.),
        (
            "log1p(_)",
            "Exponential(1.0)",
            "log1p(0.5)",
            1.5 * (-0.5_f64).exp(),
        ),
        (
            "log(_)",
            "Exponential(1.0)",
            "log(0.5)",
            0.5 * (-0.5_f64).exp(),
        ),
        ("1.0/_", "Uniform(interval(1.0,2.0))", "1.0/1.5", 2.25),
        ("-2.0/_", "Uniform(interval(1.0,2.0))", "-2.0/1.5", 1.125),
    ] {
        score(
            &format!(
                "pushfwd(fn({map}),superpose(weighted(0.0,Dirac(-1.0)),weighted(0.0,Dirac(0.0)),{base})),{point}"
            ),
            want,
        );
    }
    // The shifted atom at k = 1 keeps its mass through another bijection (§06).
    let mass = 2. * (-2_f64).exp();
    let shifted = "truncate(pushfwd(fn(_ - 0.5),Poisson(2.0)),interval(0.0,3.0))";
    score(&format!("pushfwd(fn(1.0/_),{shifted}),2.0"), mass);
    score(&format!("pushfwd(fn(1.0/_),{shifted}),1.0"), 0.);
    score(&format!("pushfwd(fn(log(_)),{shifted}),log(0.5)"), mass);
    score(&format!("locscale({shifted},1.0,2.0),2.0"), mass);
    score(
        "pushfwd(fn(1.0/_),truncate(pushfwd(fn(_ - 0.5),superpose(Poisson(2.0),weighted(0.5,Poisson(1.0)))),interval(0.0,3.0))),2.0",
        mass + 0.5 * (-1_f64).exp(),
    );
    for scale in ["0.3", "0.5"] {
        let grid = format!("truncate(pushfwd(fn({scale}*_ - 0.6),Poisson(2.0)),interval(0.1,2.0))");
        score(
            &format!("pushfwd(fn(1.0/_),{grid}),1.0/({scale}*3.0 - 0.6)"),
            (4. / 3.) * (-2_f64).exp(),
        );
    }
    // One representable step away from the image has no mass.
    score(
        "pushfwd(fn(1.0/_),truncate(pushfwd(fn(0.5*_ - 0.6),Poisson(2.0)),interval(0.1,2.0))),1.1111111111111114",
        0.,
    );
    // At k = 2 a Poisson(2) atom has mass 2 exp(-2). Each map
    // transports that mass, including when a second grid is present.
    let grid = "locscale(Poisson(2.0),0.5,3.0)";
    for point in ["exp(6.5)", "exp(0.5 + 3.0*2.0)", "665.1416330443618"] {
        score(&format!("pushfwd(fn(exp(_)),{grid}),{point}"), mass);
    }
    score(&format!("pushfwd(fn(2.0*_),{grid}),13.0"), mass);
    score(
        &format!("pushfwd(fn(log(_)),truncate({grid},interval(0.1,100.0))),log(6.5)"),
        mass,
    );
    score(
        "pushfwd(fn(log(_)),pushfwd(fn(_ + 1.0),Poisson(2.0))),log(3.0)",
        mass,
    );
    let grids = "superpose(Poisson(2.0),pushfwd(fn(_ + 0.5),Poisson(1.0)))";
    for (map, point) in [("exp(_)", "exp(1.5)"), ("2.0*_", "3.0"), ("_ + 1.0", "2.5")] {
        score(
            &format!("pushfwd(fn({map}),{grids}),{point}"),
            (-1_f64).exp(),
        );
    }
    score(&format!("locscale({grids},0.0,2.0),3.0"), (-1_f64).exp());
    score(
        &format!("pushfwd(fn(2.0*_),{grids}),3.0000000000000004"),
        0.,
    );
    score(
        "pushfwd(fn(exp(_)),superpose(weighted(0.5,Poisson(2.0)),weighted(0.5,pushfwd(fn(_ + 0.5),Poisson(2.0))))),exp(2.5)",
        mass / 2.,
    );
    // A mapped lattice and a point use counting measure on the union of
    // their sites. The k = 0 site has mass exp(-2), even after a shift.
    let p0 = (-2_f64).exp();
    for grid in [
        "locscale(Poisson(2.0),0.5,1.0)",
        "pushfwd(fn(_ + 0.5),Poisson(2.0))",
    ] {
        let together = format!("superpose(Dirac(0.5),{grid})");
        let equal = format!("superpose(weighted(0.5,Dirac(0.5)),weighted(0.5,{grid}))");
        score(&format!("{together},0.5"), 1. + p0);
        score(&format!("superpose({grid},Dirac(0.5)),0.5"), 1. + p0);
        score(&format!("{equal},0.5"), (1. + p0) / 2.);
        for (map, point) in [("exp(_)", "exp(0.5)"), ("2.0*_", "1.0"), ("_ + 1.0", "1.5")] {
            score(&format!("pushfwd(fn({map}),{together}),{point}"), 1. + p0);
            score(
                &format!("pushfwd(fn({map}),{equal}),{point}"),
                (1. + p0) / 2.,
            );
        }
        score(&format!("pushfwd(fn(exp(_)),{equal}),exp(1.5)"), p0);
        score(
            &format!("pushfwd(fn(2.0*_),{together}),1.0000000000000002"),
            0.,
        );
        score(
            &format!("superpose(iid({grid},2),Dirac([0.5,0.5])),[0.5,0.5]"),
            1. + p0 * p0,
        );
        score(
            &format!("superpose(joint(Dirac(0.5),U),joint({grid},U)),[0.5,0.25]"),
            1. + p0,
        );
        for (factor, want) in [("A", 1. + p0), ("S", 1. + p0), ("U", 1.)] {
            score(
                &format!("superpose(joint({grid},{factor}),Dirac([0.5,0.25])),[0.5,0.25]"),
                want,
            );
        }
    }
    score(
        "superpose(Dirac(0.5),pushfwd(fn(exp(_)*0.5),Poisson(2.0))),0.5",
        1. + p0,
    );
    score(
        "superpose(Dirac(0.5),weighted(2.0,superpose(Dirac(0.7),locscale(Poisson(2.0),0.5,1.0)))),0.5",
        1. + 2. * p0,
    );
    let atoms = "superpose(Poisson(2.0),Dirac(0.5))";
    score(&format!("pushfwd(fn(2.0*_),{atoms}),1.0"), 1.);
    score(&format!("pushfwd(fn(exp(_)),{atoms}),exp(0.5)"), 1.);
    score(
        "pushfwd(fn(2.0*_),superpose(Poisson(2.0),Dirac(2.0))),4.0",
        mass + 1.,
    );
    let far = "Uniform(cartpow(interval(5.0,6.0),2))";
    for (cut, other, point) in [
        ("cartpow(interval(0.0,0.4),2)", unit, "[0.2,0.2]"),
        ("cartpow(interval(0.6,1.0),2)", unit, "[0.7,0.7]"),
        (
            "cartprod(interval(0.0,0.4),interval(0.0,0.4))",
            unit,
            "[0.2,0.2]",
        ),
        (
            "cartprod(interval(1.5,4.5),interval(0.0,4.5))",
            unit,
            "[0.5,0.5]",
        ),
        ("cartpow(interval(0.0,1.0),2)", far, "[0.25,0.75]"),
        ("cartpow(interval(0.3,0.7),2)", far, "[0.5,0.5]"),
    ] {
        let part = format!("truncate({mix},{cut})");
        for pair in [format!("{part},{other}"), format!("{other},{part}")] {
            score(&format!("superpose({pair}),{point}"), 1.);
        }
    }
    score(
        &format!(
            "superpose(truncate(truncate({mix},cartpow(interval(0.0,3.5),2)),cartpow(unitinterval,2)),{far}),[0.25,0.75]"
        ),
        1.,
    );
    let dir = mix.replace("Uniform(stdsimplex(2))", "Dirichlet([2.0,3.0])");
    score(
        &format!("superpose(truncate({dir},cartpow(interval(0.0,0.4),2)),{unit}),[0.2,0.2]"),
        1.,
    );
    for w in ["0.0", "1.0-1.0"] {
        score(
            &format!(
                "pushfwd(fn(log(_)),superpose(weighted({w},Dirac(0.0)),Exponential(1.0))),log(0.5)"
            ),
            0.5 * (-0.5_f64).exp(),
        );
    }
    for (m, x, v) in [
        ("pushfwd(fn(get(_,[1])),iid(D,2))", "[[0.25,0.75]]", 1.),
        (
            "pushfwd(fn(get(_,[1])),normalize(iid(D,2)))",
            "[[0.25,0.75]]",
            1.,
        ),
        (
            "superpose(pushfwd(fn(get(_,[1])),pushfwd(fn(get(_,[1,2])),iid(D,3))),iid(D,1))",
            "[[0.25,0.75]]",
            2.,
        ),
        (
            "superpose(pushfwd(fn(get(_,[\"b\"])),joint(a=A,b=D)),joint(b=D))",
            "record(b=[0.25,0.75])",
            2.,
        ),
        (
            "superpose(pushfwd(fn(get(_,[2,1])),iid(D,2)),iid(D,2))",
            "[[0.25,0.75],[0.25,0.75]]",
            2.,
        ),
        ("superpose(LKJ(2,1.0),LKJ(2,1.0))", "eye(2)", 1.),
        (
            "superpose(joint(A,Normal(0.0,1.0)),MvNormal([0.0,0.0],eye(2)))",
            "[0.25,0.5]",
            phi(0.5),
        ),
        ("superpose(iid(U,2),joint(U,Dirac(0.75)))", "[0.5,0.75]", 1.),
        ("superpose(joint(U,A),iid(U,2))", "[0.5,0.75]", 1.),
        ("superpose(Dirac([0.25,0.75]),joint(A,U))", POINT, 1.),
        ("superpose(joint(A,Dirac(0.75)),D)", POINT, 1.),
        (
            "superpose(Dirac([0.0,1.0]),Dirichlet([0.5,2.0]))",
            "[0.0,1.0]",
            1.,
        ),
        ("superpose(Dirac(2.0),U)", "2.0", 1.),
        (
            "superpose(Lebesgue(zerosum(2)),Uniform(cartpow(interval(2.0,4.0),2)))",
            "[3.0,3.0]",
            0.25,
        ),
        (
            "superpose(D,Uniform(cartpow(interval(0.5,1.0),2)))",
            POINT,
            1.,
        ),
        (
            "superpose(D,Uniform(cartpow(interval(2.0,4.0),2)),Uniform(cartpow(interval(2.0,4.0),2)))",
            "[3.0,3.0]",
            0.5,
        ),
        (
            "superpose(Uniform(stdsimplex(3)),Uniform(cartpow(interval(0.5,1.0),3)))",
            "[0.2,0.3,0.5]",
            2.,
        ),
        (
            "superpose(Dirac(ifelse(1.0 < 2.0,0.25,0.75)),U)",
            "0.75",
            1.,
        ),
        (
            "PoissonProcess(superpose(weighted(2.0,A),weighted(3.0,U)))",
            POINT,
            6. * (-5.0_f64).exp(),
        ),
        ("pushfwd(fn(2.0 .* _),joint(S,U))", "[0.5,1.0]", 0.5),
        ("pushfwd(fn(2.0 .* _),joint(S,U))", "[1.5,1.0]", 0.25),
        (
            "locscale(joint(S,U),[0.0,0.0],2.0 .* eye(2))",
            "[1.5,1.0]",
            0.25,
        ),
        ("locscale(D,[0.0,0.0],2.0)", "[0.5,1.5]", 0.5),
        ("locscale(D,[0.0,0.0],2.0 .* eye(2))", "[0.5,1.5]", 0.5),
        (
            "locscale(D,[0.0,0.0],rowstack([[0.0,1.0],[1.0,0.0]]))",
            POINT,
            1.,
        ),
        ("pushfwd(fn([2.0,1.0] .* _),D)", "[1.0,0.5]", 0.5),
        ("pushfwd(exp,S)", "exp(0.25)", 1.),
        ("pushfwd(exp,S)", "exp(0.5)", (-0.5_f64).exp()),
        ("pushfwd(fn(2.0*_),normalize(S))", "0.5", 0.5),
        ("pushfwd(fn(2.0*_),normalize(S))", "1.5", 0.25),
        (
            "pushfwd(fn(2.0*_),truncate(S,interval(0.5,1.0)))",
            "0.5",
            0.,
        ),
        ("superpose(pushfwd(fn(2.0*_),S),Dirac(0.5))", "0.5", 2.),
        (
            "pushfwd(fn(2.0 .* _ .+ 1.0),Uniform(stdsimplex(3)))",
            "[1.4,1.6,2.0]",
            2. / 4.,
        ),
        (
            "pushfwd(fn(exp.(_)),Dirichlet([1.0,1.0,1.0]))",
            "exp.([0.2,0.3,0.5])",
            2. * (-0.5_f64).exp(),
        ),
        (
            "pushfwd(fn(2.0 .* _),Lebesgue(zerosum(3)))",
            "[0.5,-1.0,0.5]",
            0.25,
        ),
        (
            "pushfwd(r -> record(a=2.0 .* r.a,b=r.b),joint(a=D,b=Normal(0.0,1.0)))",
            "record(a=[0.5,1.5],b=0.3)",
            phi(0.3) / 2.,
        ),
        (
            "pushfwd(r -> record(a=2.0*r.a,b=r.b),relabel(MvNormal([0.0,0.0],rowstack([[1.0,0.6],[0.6,1.0]])),[\"a\",\"b\"]))",
            "record(a=0.6,b=0.3)",
            (-0.09_f64 / 1.6).exp() / (3.2 * PI),
        ),
        (
            "locscale(joint(Normal(0.0,1.0),Normal(0.0,1.0)),[0.0,0.0],rowstack([[1.0,2.0],[3.0,4.0]]))",
            "[1.0,2.0]",
            phi(0.) * phi(0.5) / 2.,
        ),
    ] {
        score(&format!("{m},{x}"), v);
    }
    score(
        "pushfwd(fn(2.0 .* _),joint(Dirac(0.5),Normal(0.0,1.0))),[1.0,0.4]",
        phi(0.2) / 2.,
    );
    for law in ["Wishart", "InverseWishart"] {
        for map in ["fn(2.0 .* _)", "fn(2.0 * _)"] {
            score(
                &format!("pushfwd({map},{law}(3.0,eye(2))),2.0 .* eye(2)"),
                (-1.0_f64).exp() / (32. * PI),
            );
        }
    }
    for law in ["LKJ", "LKJCholesky"] {
        score(
            &format!("pushfwd(fn(2.0 .* _),{law}(3,1.0)),2.0 .* eye(3)"),
            1. / (4. * PI * PI),
        );
        score(
            &format!("pushfwd(fn(2.0 .* _),iid({law}(2,1.0),2)),[2.0 .* eye(2),2.0 .* eye(2)]"),
            1. / 16.,
        );
        score(&format!("pushfwd(fn(2.0 .* _),{law}(2,1.0)),eye(2)"), 0.);
    }
    for c in [3, 7] {
        score(
            &format!(
                "pushfwd(fn([1.0,2.0,{c}.0] .* _ .+ 1.0),Dirichlet([2.0,3.0,4.0])),[1.2,1.6,{}]",
                1. + 0.5 * f64::from(c)
            ),
            40320. / (2. * 6.) * 0.2 * 0.3_f64.powi(2) * 0.5_f64.powi(3) / 2.,
        );
    }
    for (x, n) in [("0.25", 1.), ("0.75", 2.)] {
        score(
            &format!("superpose(joint(mu=S),joint(mu=U)),record(mu={x})"),
            n,
        );
        score(
            &format!(
                "superpose(relabel(joint(S),[\"mu\"]),relabel(joint(U),[\"mu\"])),record(mu={x})"
            ),
            n,
        );
        score(
            &format!(
                "superpose(joint(a=S,b=Normal(0.0,1.0)),joint(a=U,b=Normal(0.0,1.0))),record(a={x},b=0.0)"
            ),
            n * phi(0.),
        );
        score(&format!("superpose(iid(S,2),iid(U,2)),[{x},0.75]"), n);
        for (y, k) in [("0.25", 0.), ("0.75", 1.)] {
            score(
                &format!("superpose(joint(a=S,b=U),joint(a=U,b=S)),record(a={x},b={y})"),
                n - 1. + k,
            );
        }
    }
    for term in [
        "weighted(0.0,pushfwd(fn(log(_)),Uniform(interval(1.0,2.0))))",
        "pushfwd(fn(log(_)),weighted(0.0,Normal(0.0,1.0)))",
        "weighted(0.0,truncate(Normal(0.0,1.0),interval(1.0,0.0)))",
    ] {
        score(
            &format!("superpose({term},Exponential(1.0)),0.5"),
            (-0.5_f64).exp(),
        );
    }
    // A crossing takes the common limit. With unequal limits only
    // points away from the intersection have a specified value.
    for terms in ["D,joint(A,U)", "joint(A,U),joint(Dirac(0.5),U),D"] {
        score(&format!("superpose({terms}),[0.25,0.75]"), 1.);
    }
    let p = "joint(a=D,b=iid(U,2))";
    let q = "joint(a=iid(U,2),b=D)";
    for b in ["[0.25,0.75]", "[0.25,0.5]"] {
        score(
            &format!("superpose({p},{q}),record(a=[0.25,0.75],b={b})"),
            1.,
        );
    }
    let adjacent = "joint(a=D,b=iid(Uniform(interval(1.0,2.0)),2))";
    score(
        &format!("superpose({p},{adjacent}),record(a=[0.25,0.75],b=[1.0,1.0])"),
        2.,
    );
    score(
        &format!("superpose({p},{adjacent},{q}),record(a=[0.25,0.75],b=[1.0,1.0])"),
        1.,
    );
    score(
        "superpose(U,Uniform(interval(1.0,2.0)),Uniform(interval(0.0,2.0))),1.0",
        1.5,
    );
    score("superpose(D,D,weighted(2.0,joint(A,U))),[0.25,0.75]", 2.);
    score("superpose(LKJ(2,1.0),LKJCholesky(2,1.0)),eye(2)", 0.5);
    // Both chart densities are 3(1-r²)/4 at the identity (r = 0).
    score("superpose(LKJCholesky(2,2.0),LKJ(2,2.0)),eye(2)", 0.75);
    // The plane has density 2 on its two free axes. The simplex
    // has coordinate area 1/2, so the common limit is also 2.
    score(
        "superpose(weighted(2.0,joint(U,Dirac(0.5),U)),Uniform(stdsimplex(3))),[0.25,0.5,0.25]",
        2.,
    );
    score("superpose(U,Uniform(interval(1.0,2.0))),1.0", 1.);
    // The projected intervals touch at an endpoint. The two
    // one-sided densities are both one, including 1/y at y = 1.
    for query in [
        "superpose(U,pushfwd(fn(exp(_)),U)),1.0",
        "superpose(D,locscale(D,[1.0,-1.0],1.0)),[1.0,0.0]",
        "superpose(D,locscale(D,[2.0,0.0],-1.0)),[1.0,0.0]",
        "superpose(Uniform(cartpow(unitinterval,2)),locscale(Uniform(cartpow(unitinterval,2)),[1.0,0.0],1.0)),[1.0,0.5]",
    ] {
        score(query, 1.);
    }
    // Translations preserve coordinate length. Each segment has
    // unit density and the line meets it at just one point.
    for query in [
        "superpose(locscale(D,[0.5,-0.5],1.0),joint(Dirac(1.0),U)),[1.0,0.0]",
        "superpose(pushfwd(fn(_ .+ [0.5,-0.5]),D),joint(Dirac(1.0),U)),[1.0,0.0]",
        "superpose(locscale(D,[0.0,0.0],1.0),joint(Dirac(0.5),U)),[0.5,0.5]",
        "superpose(D,locscale(D,[1.0,-1.0],1.0),joint(Dirac(1.0),U)),[1.0,0.0]",
    ] {
        score(query, 1.);
    }
    score(
        "superpose(locscale(Uniform(stdsimplex(3)),[0.0,0.0,0.0],1.0),weighted(2.0,joint(U,Dirac(0.5),U))),[0.25,0.5,0.25]",
        2.,
    );
    // All four coordinate intervals overlap, but the lower bounds
    // already exhaust the total. The only shared point has density 3!.
    let tetra = "Uniform(stdsimplex(4))";
    for (a, b, x, want) in [
        (
            "[0.0,0.0,0.0,0.0]",
            "[0.5,0.5,-0.5,-0.5]",
            "[0.5,0.5,0.0,0.0]",
            6.,
        ),
        (
            "[0.0,0.0,0.25,0.25]",
            "[0.5,0.5,-0.25,-0.25]",
            "[0.5,0.5,0.25,0.25]",
            6.,
        ),
        (
            "[0.0,0.0,0.0,0.0]",
            "[0.25,0.25,-0.25,-0.25]",
            "[0.375,0.375,0.125,0.125]",
            12.,
        ),
    ] {
        score(
            &format!("superpose(locscale({tetra},{a},1.0),locscale({tetra},{b},1.0)),{x}"),
            want,
        );
    }
    // A translated simplex in the same plane can also overlap
    // in a segment of positive length. The two densities add.
    score("superpose(D,locscale(D,[0.25,-0.25],1.0)),[0.5,0.5]", 2.);
    // Closed cuts retain both endpoint densities against the base
    // reference, including both copies of the Gaussian ordinate.
    for (base, want) in [
        ("Normal(0.0,1.0)", 2. * phi(1.)),
        ("Uniform(interval(0.0,2.0))", 1.),
        ("Exponential(1.0)", 2. * (-1_f64).exp()),
    ] {
        score(
            &format!(
                "superpose(truncate({base},interval(0.0,1.0)),truncate({base},interval(1.0,2.0))),1.0"
            ),
            want,
        );
    }
    score(
        "superpose(truncate(Normal(0.0,1.0),interval(-inf,0.0)),truncate(Normal(0.0,1.0),interval(0.0,inf))),0.0",
        2. * phi(0.),
    );
    let left = "truncate(Uniform(interval(0.0,2.0)),interval(0.0,1.0))";
    let right = "Uniform(interval(1.0,2.0))";
    score(&format!("superpose({left},{right}),1.0"), 1.5);
    score(&format!("superpose({left},weighted(0.5,{right})),1.0"), 1.);
    let square = "Uniform(cartpow(interval(0.0,2.0),2))";
    score(
        &format!(
            "superpose(truncate({square},cartprod(unitinterval,interval(0.0,2.0))),truncate({square},cartprod(interval(1.0,2.0),interval(0.0,2.0)))),[1.0,0.5]"
        ),
        0.5,
    );
    // Beta(1,1) has density one on its support against Lebesgue(reals).
    for other in [
        "pushfwd(fn(_ + 1.0),Beta(1.0,1.0))",
        "locscale(Beta(1.0,1.0),1.0,1.0)",
        right,
    ] {
        score(&format!("superpose(Beta(1.0,1.0),{other}),1.0"), 2.);
    }
    // Product factors add at the endpoint. Two whole unit squares
    // meeting along an edge have the common limit 1 instead.
    score(
        "superpose(iid(U,1),iid(Uniform(interval(1.0,2.0)),1)),[1.0]",
        2.,
    );
    score(
        "superpose(Uniform(cartpow(unitinterval,2)),Uniform(cartprod(interval(1.0,2.0),unitinterval))),[1.0,0.5]",
        1.,
    );
    // The line stops before the box starts. Its fixed first coordinate
    // cannot remove the square's density along the rest of that axis.
    score(
        "superpose(joint(A,Uniform(interval(-2.0,-1.0))),Uniform(cartpow(unitinterval,2))),[0.25,0.5]",
        1.,
    );
    score("superpose(D,joint(A,U)),[0.25,0.5]", 1.);
    score("superpose(D,joint(A,U)),[0.5,0.5]", 1.);
    score(
        "superpose(joint(Uniform(interval(-1.0,1.0)),Dirac(0.0)),D),[0.5,0.0]",
        0.5,
    );
    score(
        "superpose(joint(Normal(0.0,1.0),Dirac(0.0)),Lebesgue(zerosum(2))),[1.0,0.0]",
        phi(1.),
    );
    score(
        "superpose(joint(U,Dirac(0.5),U),Uniform(stdsimplex(3))),[0.25,0.25,0.5]",
        2.,
    );
    for (law, x) in [("Uniform(stdsimplex(1))", 1), ("Lebesgue(zerosum(1))", 0)] {
        score(&format!("superpose({law},Dirac([{x}.0])),[{x}.0]"), 2.);
        score(&format!("superpose(Dirac([{x}.0]),{law}),[{x}.0]"), 2.);
    }
    score(
        "superpose(D,truncate(superpose(Uniform(cartpow(interval(2.0,4.0),2)),Uniform(cartpow(interval(-3.0,-2.0),2))),cartpow(interval(-4.0,5.0),2))),[3.0,3.0]",
        0.25,
    );
    // The same Gaussian product beside a product of point masses.
    for law in [
        "joint(Normal(0.0,1.0),Normal(0.0,1.0))",
        "iid(Normal(0.0,1.0),2)",
        "Normal.([0.0,0.0],1.0)",
        "Normal.([0.0,0.0],[1.0,1.0])",
        "MvNormal([0.0,0.0],eye(2))",
    ] {
        let sum = format!("superpose(iid(A,2),{law})");
        score(&format!("{sum},[0.25,0.25]"), 1.);
        score(&format!("{sum},[0.25,0.5]"), 0.);
        score(&format!("{sum},[0.0,0.5]"), phi(0.) * phi(0.5));
    }
    score(
        "superpose(Uniform(stdsimplex(2)),Uniform(cartpow(interval(2.0,4.0),2))),[3.0,3.0]",
        0.25,
    );
    for (last, value) in [("-1.5", 0.), ("-0.25", 1. / 6.)] {
        score(
            &format!(
                "pushfwd(x -> [2.0,3.0,5.0] .* x .+ 1.0,Lebesgue(zerosum(3))),[2.0,0.25,{last}]"
            ),
            value,
        );
    }
    // Product references combine marginally. A whole set only loses
    // density at the full point. Its density at [0.25,0.5] stays one.
    for (law, off) in [
        ("joint(U,U)", 1.),
        ("iid(U,2)", 1.),
        ("MvNormal([0.0,0.0],eye(2))", phi(0.25) * phi(0.5)),
    ] {
        for p in ["joint(A,Dirac(0.75))", "Dirac.([0.25,0.75])"] {
            score(&format!("superpose({p},{law}),[0.25,0.5]"), 0.);
            score(&format!("superpose({law},{p}),[0.25,0.75]"), 1.);
        }
        score(
            &format!("superpose(Dirac([0.25,0.75]),{law}),[0.25,0.5]"),
            off,
        );
    }
    for law in [
        "Uniform(cartpow(unitinterval,2))",
        "Lebesgue(cartpow(unitinterval,2))",
    ] {
        for p in [
            "joint(A,Dirac(0.75))",
            "Dirac.([0.25,0.75])",
            "Dirac([0.25,0.75])",
        ] {
            score(&format!("superpose({p},{law}),[0.25,0.5]"), 1.);
            score(&format!("superpose({law},{p}),[0.25,0.75]"), 1.);
        }
    }
    for p in [
        "joint(a=A,b=Dirac(0.75))",
        "relabel(joint(A,Dirac(0.75)),[\"a\",\"b\"])",
    ] {
        score(
            &format!("superpose({p},joint(a=U,b=U)),record(b=0.5,a=0.25)"),
            0.,
        );
    }
    score(
        "superpose(Dirac([0.9,0.9]),joint(A,Normal(0.0,1.0)),MvNormal([0.0,0.0],eye(2))),[0.25,0.5]",
        phi(0.5),
    );
    score(
        "superpose(Dirac([0.25,0.75]),joint(S,Dirac(0.75)),iid(U,2)),[0.25,0.75]",
        2.,
    );
    score(
        "superpose(D,truncate(Uniform(cartpow(unitinterval,2)),cartpow(interval(0.6,1.0),2))),[0.25,0.75]",
        1.,
    );
    score(
        "superpose(pushfwd(x -> 3.0 .* x,Uniform(stdsimplex(3))),Uniform(cartpow(interval(1.0,2.0),3))),[0.5,1.0,1.5]",
        2. / 9.,
    );
    score("superpose(joint(Dirac(0.25),Dirac(0.5)),D),[0.25,0.75]", 1.);
    score("superpose(Dirac(integer(1.0)),U),1.0", 1.);
    score(
        "locscale(locscale(D,[0.0,0.0],2.0),[0.0,0.0],rowstack([[0.0,1.0],[1.0,0.0]])),[0.5,1.5]",
        0.5,
    );
    score("pushfwd(fn(log.(_)),D),log.([0.25,0.75])", 0.25);
    score("pushfwd(fn(sqrt.(_)),D),sqrt.([0.25,0.75])", 1.);
    score(
        "pushfwd(fn(sqrt.(_)),Dirichlet([1.0,1.0,1.0])),sqrt.([0.2,0.3,0.5])",
        8. * 0.06_f64.sqrt(),
    );
    let mix = "superpose(weighted(0.5,Normal(0.0,1.0)),weighted(0.5,Dirac(1.2)))";
    for base in [
        mix.into(),
        format!("weighted(1.0,{mix})"),
        format!("normalize({mix})"),
    ] {
        for (y, w) in [("0.1+0.3*1.2", 0.5), ("0.46", phi(1.2) / 0.6)] {
            score(&format!("locscale({base},0.1,0.3),{y}"), w);
        }
    }
    // A whole zero history is already charged by the counting product.
    let zero = 0.6 * 0.75_f64.powi(4) + 0.4;
    for (law, point, want) in [
        (
            "iid(Bernoulli(0.4),3)",
            "[0,0,0]",
            0.7 + 0.3 * 0.6_f64.powi(3),
        ),
        ("iid(Bernoulli(0.4),3)", "[0,1,0]", 0.3 * 0.6 * 0.4 * 0.6),
        (
            "markovchain(step,0,3,(p=0.4,c=0.2))",
            "[0,0,0]",
            0.7 + 0.3 * 0.6_f64.powi(3),
        ),
        (
            "markovchain(step,0,3,(p=0.4,c=0.2))",
            "[0,1,1]",
            0.3 * 0.6 * 0.4 * 0.2,
        ),
        ("iid(site,2)", "[0,0]", 0.7 + 0.3 * zero * zero),
        (
            "iid(site,2)",
            "[0,2]",
            0.3 * zero * 0.6 * 6. * 0.25 * 0.25 * 0.75 * 0.75,
        ),
        ("iid(Poisson(1.5),2)", "[0,0]", 0.7 + 0.3 * (-3_f64).exp()),
        (
            "joint(Poisson(1.5),Poisson(1.5))",
            "[0,1]",
            0.3 * 1.5 * (-3_f64).exp(),
        ),
    ] {
        let n = point.matches(',').count() + 1;
        for atom in [
            format!("fill(0,{n})"),
            format!("[{}]", vec!["0"; n].join(",")),
        ] {
            add(
                format!(
                    "step(previous,q)=Bernoulli(ifelse(previous==1,q.c,q.p))
site=superpose(weighted(0.6,Binomial(4,0.25)),weighted(0.4,Dirac(0)))
s=densityof(superpose(weighted(0.3,{law}),weighted(0.7,Dirac({atom}))),{point})"
                ),
                want,
            );
        }
    }
    let p00 = (-3_f64).exp();
    for (points, x, pmf, mass) in [
        ("superpose(Dirac([0,0]),Dirac([1,1]))", "[0,0]", p00, 1.),
        (
            "superpose(Dirac([0,0]),Dirac([1,1]))",
            "[1,1]",
            2.25 * p00,
            1.,
        ),
        (
            "superpose(Dirac([0,0]),Dirac([1,1]))",
            "[2,0]",
            1.125 * p00,
            0.,
        ),
        ("iid(Dirac(0),2)", "[0,0]", p00, 1.),
        ("joint(Dirac(0),Dirac(1))", "[0,1]", 1.5 * p00, 1.),
        ("Dirac.([0,0])", "[0,0]", p00, 1.),
        ("Dirac(fill(0,2))", "[0,0]", p00, 1.),
        ("Dirac([0.0,0.0])", "[0,0]", p00, 1.),
    ] {
        for law in ["iid(Poisson(1.5),2)", "joint(Poisson(1.5),Poisson(1.5))"] {
            let a = format!("weighted(0.3,{law})");
            let b = format!("weighted(0.7,{points})");
            for terms in [format!("{a},{b}"), format!("{b},{a}")] {
                add(
                    format!("s=densityof(superpose({terms}),{x})"),
                    0.3 * pmf + 0.7 * mass,
                );
            }
        }
    }
    for law in [
        "joint(Poisson(1.5),Poisson(1.5))",
        "iid(Poisson(1.5),2)",
        "Poisson.([1.5,1.5])",
        "Poisson.(fill(1.5,2))",
    ] {
        let a = format!("weighted(0.3,{law})");
        let b = "weighted(0.7,joint(Dirac(0.5),Dirac(0)))";
        for terms in [format!("{a},{b}"), format!("{b},{a}")] {
            for (point, mass) in [("[0.5,0.0]", 0.7), ("[0,0]", 0.3 * p00), ("[0.5,1.0]", 0.)] {
                add(format!("s=densityof(superpose({terms}),{point})"), mass);
            }
        }
    }
    add("x=exp(0.5)\ns=densityof(pushfwd(fn(log(_)),superpose(weighted(0.0*x,Dirac(0.0)),Exponential(1.0))),log(0.5))".into(), 0.5 * (-0.5f64).exp());
    add("s=densityof(normalize(superpose(weighted(0.5,Normal(0.0,1.0)),weighted(0.5,superpose(weighted(0.0,Normal(1.0,1.0)),weighted(0.0,Normal(2.0,1.0)))))),0.0)".into(),phi(0.));
    add("s=densityof(normalize(superpose(weighted(0.3,iid(Poisson(1.5),2)),weighted(0.7,superpose(Dirac([0,0]),Dirac([1,1]))))),[0,0])".into(),
        (0.3*p00+0.7)/1.7);
    add("s=densityof(superpose(weighted(0.3,joint(a=Poisson(1.5),b=Bernoulli(0.4))),weighted(0.7,Dirac(record(a=0,b=1)))),record(a=0,b=1))".into(),
        0.3*(-1.5_f64).exp()*0.4+0.7);
    for point in ["[0,0]", "fill(0,2)"] {
        add(
            format!("s=densityof(superpose(Dirac({point}),iid(Normal(0.0,1.0),2)),[0.0,0.0])"),
            1.,
        );
    }
    for location in [
        "0.25+mu+(-mu)",
        "mu-(mu-0.25)",
        "0.25+mu*1.0-mu",
        "0.25+2.0*mu-mu-mu",
        "0.25+0.5*mu+0.5*mu-mu",
        "0.25+exp(mu)-exp(mu)",
        "0.25+(mu-mu)*mu",
        "0.25+mu/2.0-0.5*mu",
    ] {
        add(
            format!(
                "mu=elementof(reals)
K=functionof(Dirac({location}),mu)
s=densityof(K(0.4),0.25)"
            ),
            1.,
        );
    }
    for parts in [
        "superpose(P,Q),H",
        "superpose(P,H),Q",
        "superpose(Q,H),P",
        "P,Q,H",
    ] {
        add(
            format!(
                "{MIX}P=joint(a=A,b=U)\nQ=joint(a=U,b=A)\nH=relabel(pushfwd(x -> 5.0 .* x,Uniform(stdsimplex(2))),[\"a\",\"b\"])\ns=densityof(superpose({parts}),record(a=0.25,b=0.25))"
            ),
            0.,
        );
    }
    for (location, x, w) in [
        ("n+1", "1.0", 0.),
        ("2*n", "1.0", 1.),
        ("1-2*n", "1.0", 0.),
        ("2*n", "0.0", 0.),
        ("2*n", "4.0", 1.),
    ] {
        add(
            format!(
                "{MIX}n=elementof(integers)\nK=functionof(superpose(Dirac({location}),U),n)\ns=densityof(K(2),{x})"
            ),
            w,
        );
    }
    for location in ["0.0*mu", "mu-mu", "ifelse(mu>0.0,0.0,1.0)"] {
        add(
            format!(
                "mu=elementof(reals)\nK=functionof(Dirac({location}),mu)\ns=densityof(K(0.5),0.0)"
            ),
            1.,
        );
    }
    for (x, w) in [("0.5", 1.), ("1.0", 0.), ("2.0", 1.)] {
        add(
            format!(
                "{MIX}n=elementof(integers)
K=functionof(superpose(Dirac(n),U),n)
s=densityof(K(2),{x})"
            ),
            w,
        );
    }
    for (flag, x) in [("true", "0.75"), ("false", "0.25")] {
        add(
            format!(
                "{MIX}flag={flag}\nalias=flag\ns=densityof(superpose(Dirac(ifelse(alias,0.25,0.75)),U),{x})"
            ),
            1.,
        );
        add(
            format!(
                "{MIX}z=elementof(booleans)\nK=functionof(superpose(Dirac(ifelse(z,0.25,0.75)),U),z)\ns=densityof(K({flag}),{x})"
            ),
            0.,
        );
    }
    for (x, w) in [(0.25, 0.), (0.75, 1.)] {
        add(
            format!(
                "{MIX}mu=elementof(reals)\nL=likelihoodof(functionof(Normal(mu,1.0),mu),0.5)\npost=bayesupdate(L,joint(mu=S))\ns=densityof(superpose(post,joint(mu=U)),record(mu={x}))"
            ),
            phi(0.25) + w,
        );
    }
    let prior = "p ~ Dirichlet([1.0,1.0])\ny ~ Normal(p[1],1.0)\nprior=lawof(record(p=p))\nK=kernelof(record(y=y),p=p)\nL=likelihoodof(K,record(y=0.5))\npost=bayesupdate(L,prior)";
    add(
        format!(
            "{prior}\ns=densityof(pushfwd(r -> record(p=exp.(r.p)),post),record(p=exp.({POINT})))"
        ),
        phi(0.25) * (-0.25_f64).exp(),
    );

    // At x=1.5 the promoted input u=x*x is 2.25. Both callbacks
    // capture the same y, so the two terms sum to 0.1 - 0.4 + 2y.
    let z = (0.7_f64 - 2.25) / 3.;
    let native = -0.5 * (z * z + (2. * PI).ln()) - 3_f64.ln() + 1.1;
    for boundary in ["", "inputs=(y,u,r,z,x)\n"] {
        add(
            format!(
                "x=1.5\nu=x*x\ny=0.7\nz=elementof(reals)\nr=[0.1,-0.4]\nf=functionof(z+y,t=z)\n{boundary}s=logdensityof(Normal(u,3.0),y)+sum(f.(r))"
            ),
            native,
        );
    }

    for zero in [
        "(1.0e-200 * 1.0e-200) - (1.0e-200 * 1.0e-200)",
        "(1.0e-200 / 1.0e200) - (1.0e-200 / 1.0e200)",
        "1.0e-200 ^ 2 - 1.0e-200 ^ 2",
        "abs2(1.0e-200) - abs2(1.0e-200)",
        "0.0 * (1.0e-200 * 1.0e-200)",
        "(1.0e-200 * 1.0e-200) * 0.0",
        "log(2.0) * 3.0 - log(2.0) * 3.0",
        "prod([0.0, exp(1.0)])",
        "sum([log(2.0), -log(2.0)])",
        "(q -> q - q)(log(3.0))",
        "l1norm([0.0, 0.0])",
        "cumsum([1.0, -1.0])[2]",
        "maximum([0.0, -1.0])",
        "minimum([0.0, 1.0])",
        "round(0.5)",
        "std([1.0, 1.0])",
        "l2norm([0.0, 0.0])",
        "prod([0.0, 2.0])",
        "mean([1.0, -1.0])",
        "(log(2.0) + 1.0) - (log(2.0) + 1.0)",
        "log(cos(0.0))",
        "tan(0.0)",
        "tanh(0.0)",
        "sum([1.0, -1.0])",
        "log(log(2.0)) - log(log(2.0))",
        "softplus(0.0) - softplus(0.0)",
    ] {
        add(
            format!(
                "s=densityof(superpose(weighted({zero}, Beta(0.5, 0.5)), Uniform(unitinterval)), 0.0)"
            ),
            1.0,
        );
    }
    add(
        "a=2.0\nb=log(a)\nc=log(a)\ns=densityof(superpose(weighted(b-c,Beta(0.5,0.5)),Uniform(unitinterval)),0.0)".into(),
        1.,
    );
    for zero in ["a-a", "a-b", "r.a"] {
        add(
            format!(
                "a=1.0e-200 * 1.0e-200\nb=1.0e-200 * 1.0e-200\nr=record(a=0.0)\ns=densityof(superpose(weighted({zero},Beta(0.5,0.5)),Uniform(unitinterval)),0.0)"
            ),
            1.,
        );
    }
    // A common positive factor cancels even when the factor and the
    // normalizer would both round to zero in linear space.
    for factor in [
        "exp(-1000.0)",
        "abs2(1.0e-200)",
        "1.0e-200 / 1.0e200",
        "x*x",
    ] {
        for ratio in [1.0, 3.0] {
            add(
                format!(
                    "x=1.0e-200\nw={factor}\ns=logdensityof(normalize(superpose(weighted(w,Normal(0.0,1.0)),weighted({ratio} * w,Normal(1.0,1.0)))),0.0)"
                ),
                ((phi(0.) + ratio * phi(1.)) / (1. + ratio)).ln(),
            );
        }
    }
    add(
        "s=logdensityof(normalize(weighted(2.0,weighted(1.0e-200 * 1.0e-200,Normal(0.0,1.0)))),0.0)".into(),
        phi(0.).ln(),
    );
    add(
        "s=logdensityof(normalize(truncate(weighted(1.0e-200 * 1.0e-200,Normal(0.0,1.0)),interval(0.0,inf))),0.5)".into(),
        (2. * phi(0.5)).ln(),
    );
    add(
        "s=logdensityof(weighted(1.0e200 * 1.0e200,Normal(0.0,1.0)),0.0)".into(),
        2. * 1.0e200_f64.ln() + phi(0.).ln(),
    );
    // The beta density diverges at zero. Every strictly positive weight
    // preserves this pole, even below the smallest floating-point number.
    for (weight, log_mass) in [
        ("1.0e-200 * 1.0e-200", 2. * 1.0e-200_f64.ln()),
        ("prod([1.0e-200, 1.0e-200])", 2. * 1.0e-200_f64.ln()),
        ("abs2(-1.0e-200)", 2. * 1.0e-200_f64.ln()),
        ("1.0e-200 / 1.0e200", 2. * 1.0e-200_f64.ln()),
        ("1.0e-200 ^ 2", 2. * 1.0e-200_f64.ln()),
        ("2.0 * exp(-1000.0)", 2_f64.ln() - 1000.),
        ("exp(-1000.0) + exp(-1000.0)", 2_f64.ln() - 1000.),
        (
            "exp(-1000.0) - exp(-1001.0)",
            (-(-1_f64).exp()).ln_1p() - 1000.,
        ),
        ("exp(-1000.0) / 2.0", -1000. - 2_f64.ln()),
        ("sqrt(exp(-2000.0))", -1000.),
        ("exp(-500.0) * exp(-500.0)", -1000.),
        ("exp(-1000.0) ^ 2", -2000.),
        ("invlogit(-1000.0)", -1000.),
        ("1.0 - tanh(100.0)", 2_f64.ln() - 200.),
        ("1.0e-200 * 1.0e-200 * 1.0e300 * 1.0e300", 1.0e200_f64.ln()),
        (
            "mean([1.0e-200 * 1.0e-200, 0.0])",
            2. * 1.0e-200_f64.ln() - 2_f64.ln(),
        ),
        ("mean([1.0, 1.0e-20, -1.0])", (1.0e-20_f64 / 3.).ln()),
        ("max(exp(-1000.0), 0.0)", -1000.),
        ("ifelse(true, exp(-1000.0), 1.0)", -1000.),
        ("exp(-1000.0)", -1000.),
        ("softplus(-1000.0)", -1000.),
        ("sum([1.0e16, 1.0, -1.0e16])", 0.),
        ("sum([1.0, 1.0e-30, -1.0])", 1.0e-30_f64.ln()),
    ] {
        add(
            format!(
                "w={weight}\ns=densityof(superpose(weighted(w,Beta(0.5,0.5)),Uniform(unitinterval)),0.0)"
            ),
            f64::INFINITY,
        );
        add(
            format!("s=logdensityof(weighted({weight},Uniform(unitinterval)),0.5)"),
            log_mass,
        );
        add(
            format!("s=densityof(normalize(weighted({weight},Uniform(unitinterval))),0.5)"),
            1.,
        );
    }
    assert!(
        refusal("lp=densityof(weighted(log(0.0)-log(0.0),Uniform(unitinterval)),0.5)")
            .contains("weight cannot be NaN")
    );
    for invalid in [
        "(exp(709.0) + exp(709.7)) - (exp(709.0) + exp(709.7))",
        "exp(1000.0) - exp(1000.0)",
        "prod([0.0, inf])",
        "sum([inf, -inf])",
        "log(exp(-1000.0)) - log(exp(-1000.0))",
    ] {
        add(
            format!(
                "s=densityof(superpose(weighted({invalid},Beta(0.5,0.5)),Uniform(unitinterval)),0.0)"
            ),
            f64::NAN,
        );
    }
    add("a=-1.0 / sin(-0.0)\ns=ifelse(a > 0.0, 1.0, 0.0)".into(), 1.);
    add("s=1.0 / log1p(-0.0)".into(), f64::NEG_INFINITY);
    add("s=atan2(sin(-0.0), -1.0)".into(), -PI);
    add("s=atan2(0.0 * -2.0, -1.0)".into(), -PI);
    add(
        "f(t) = logdensityof(Normal.(exp.(t .* t), 1.0), 0.5)\ns = f(1.0)".into(),
        phi(0.5 - 1_f64.exp()).ln(),
    );
    add("pp=elementof(posreals)\nK=functionof(normalize(truncate(iid(locscale(Normal(0.0,1.0),0.0,pp+1.0),3),ordered(3))),pp=pp)\ns=logdensityof(K(0.5),[0.1,0.2,0.3])".into(),
        6_f64.ln() + [0.1,0.2,0.3].into_iter().map(|x| (phi(x/1.5)/1.5).ln()).sum::<f64>());
    add("g(mu) = logdensityof(tilt(iid(locscale(Normal(0.0,1.0),mu,1.5),3),Lebesgue(ordered(3))), [0.1,0.2,0.3])\ns=g(inf)".into(), f64::NAN);

    add(
        "f(t,x) = logdensityof(Normal.(t,1.0),x)\ns = f(1.0,0.5)".into(),
        phi(0.5).ln(),
    );
    add(
        "f(t) = logdensityof(broadcast((m, s) -> Normal(m, s), t, 1.0), 0.5)\ns = f(1.0)".into(),
        phi(0.5).ln(),
    );
    let single = phi(0.5).ln();
    // An unresolved call gets its axes from the arguments. Integrate the
    // terms of a product by multiplication and those of a sum by addition.
    let pair = single + phi(1.3).ln();
    for (body, expected) in [
        ("logdensityof(g(t),x)", pair),
        ("1.0 + logdensityof(g(t),x)", 1.0 + pair),
        ("densityof(g(t),x)", pair.exp()),
        ("logdensityof(weighted(2.0,g(t)),x)", pair + 2.0f64.ln()),
        ("logdensityof(normalize(weighted(2.0,g(t))),x)", pair),
    ] {
        add(
            format!("g(t) = Normal.(t,1.0)\nf(t,x) = {body}\ns = f([1.0,2.0],[0.5,0.7])"),
            expected,
        );
    }
    for (measure, expected) in [
        ("K.([1.0,3.0])", 3.0),
        ("joint(K(2.0),K(3.0))", 6.0),
        ("iid(K(3.0),2)", 9.0),
    ] {
        add(
            format!("K(m) = weighted(m,Normal(0.0,1.0))\ns = totalmass({measure})"),
            expected,
        );
    }
    let mixture = phi(0.0) + phi(1.0);
    add("T = 1.0e-200 * 1.0e-200\ns = logdensityof(normalize(superpose(weighted(T,truncate(Normal(0.0,1.0),interval(0.0,inf))),weighted(T,Normal(1.0,1.0)))),0.0)".into(),(mixture / 1.5).ln());
    add("s = logdensityof(normalize(superpose(logweighted(-1000.0,Normal(0.0,1.0)),weighted(exp(-1000.0),Normal(1.0,1.0)))),0.0)".into(), (mixture/2.0).ln());
    add(
        "s = logdensityof(normalize(truncate(Dirac(1.0), interval(1.0,2.0))),1.0)".into(),
        0.0,
    );
    add(
        "s = totalmass(truncate(weighted(2.0,Dirac(0.5)),interval(0.0,1.0)))".into(),
        2.0,
    );
    add(
        "s = totalmass(truncate(superpose(Dirac(0.5),Dirac(1.5)),interval(0.0,1.0)))".into(),
        1.0,
    );
    for (n, mass) in [(1, 1.0), (3, 0.0)] {
        add(
            format!(
                "K = r -> locscale(Normal(0.0,1.0),0.2,r)\ns = totalmass(truncate(iid(K(0.0),{n}),ordered({n})))"
            ),
            mass,
        );
    }
    for scale in ["0.0", "sin(0.0)"] {
        add(
            format!(
                "s = totalmass(truncate(iid(locscale(Normal(0.0,1.0),2.0,{scale}),3),ordered(3)))"
            ),
            0.0,
        );
    }
    for (body, expected) in [
        ("1.0 + logdensityof(Normal.(t,1.0),x)", 1.0 + single),
        ("-logdensityof(Normal.(t,1.0),x)", -single),
        (
            "logdensityof(weighted(2.0,Normal.(t,1.0)),x)",
            single + 2.0_f64.ln(),
        ),
        ("record(a=logdensityof(Normal.(t,1.0),x)).a", single),
    ] {
        add(format!("f(t,x) = {body}\ns = f(1.0,0.5)"), expected);
    }
    add(
        "f(t,x) = logdensityof(Normal.(t,1.0),x)\ns = sum(broadcast(f,[1.0,2.0],[0.5,0.6]))".into(),
        single + phi(1.4).ln(),
    );
    add(
        "s = totalmass(broadcast(x -> weighted(2.0,Normal(x,1.0)),1.0))".into(),
        2.0,
    );
    add("a = elementof(reals)\nK = functionof(truncate(iid(locscale(Normal(0.0,1.0),0.0,a),3),ordered(3)),a=a)\ns = totalmass(K(1.5))".into(), 1.0/6.0);
    for law in [
        "Normal(0.0,exp(-1000.0))",
        "locscale(Normal(0.0,1.0),0.0,-(1.0e-200*1.0e-200))",
        "Uniform(interval(1.0,1.0+1.0e-200*1.0e-200))",
        "Uniform(interval(0.0,1.0e-200*1.0e-150))",
        "locscale(Normal(0.0,1.0),0.0,true)",
    ] {
        add(
            format!("s = totalmass(truncate(iid({law},3),ordered(3)))"),
            1.0 / 6.0,
        );
    }
    // The application fixes the length of U .* t. One draw needs no
    // ordering correction, while three ordered draws gain log(3!).
    let product = "iid(Normal(sum(U .* t),1.0),lengthof(U .* t))";
    for (arg, obs, iid, ordered) in [
        ("[1.0]", "[0.7]", phi(0.).ln(), phi(0.).ln()),
        (
            "[1.0,2.0,3.0]",
            "[4.2,4.3,4.4]",
            3. * phi(0.).ln() - 0.025,
            3. * phi(0.).ln() - 0.025 + 6_f64.ln(),
        ),
    ] {
        for (law, expected) in [
            (product.to_string(), iid),
            (
                format!("tilt({product},Lebesgue(ordered(lengthof(U .* t))))"),
                ordered,
            ),
        ] {
            add(
                format!("U=[0.7]\nf(t)=logdensityof({law},{obs})\ns=f({arg})"),
                expected,
            );
            add(
                format!(
                    "U=[0.7]\nt=elementof(anything)\nK=functionof({law},t=t)\ns=logdensityof(K({arg}),{obs})"
                ),
                expected,
            );
        }
    }

    // The second scale fixes the width, even before t has a concrete type.
    for (argument, call, sigma) in [
        ("sqrt.([1.0, 2.0] .* (t .* t))", "1.0", 2f64.sqrt()),
        ("t", "[1.0, 2.0]", 2.0),
    ] {
        add(
            format!("f(t) = logdensityof(Normal.([0.0], {argument}), [0.5, 1.5])\ns = f({call})"),
            -(2.0 * PI).ln() - sigma.ln() - 0.5 * (0.25 + (1.5 / sigma).powi(2)),
        );
    }

    // At an ordered point the iid score gains log(3!) exactly when the
    // affine map preserves atomlessness.
    for (shift, scale, arg, mu, sigma) in [
        ("t", "1.0", "0.3", 0.3, 1.0),
        ("0.0", "1.0 + 0.5", "1.0", 0.0, 1.5),
        ("0.0", "softplus(t)", "0.0", 0.0, 2f64.ln()),
        ("0.0", "exp(t)", "1.0", 0.0, 1f64.exp()),
        ("0.0", "t", "0.0", 0.0, 0.0),
    ] {
        let scalar = [0.1, 0.2, 0.3]
            .into_iter()
            .map(|x| (phi((x - mu) / sigma) / sigma).ln())
            .sum::<f64>();
        add(
            format!(
                "g(t) = logdensityof(tilt(iid(locscale(Normal(0.0,1.0), {shift}, {scale}),3), Lebesgue(ordered(3))), [0.1,0.2,0.3])\ns = g({arg})"
            ),
            if sigma == 0.0 {
                f64::NAN
            } else {
                scalar + 6f64.ln()
            },
        );
    }

    // Sum coefficients of the same Gaussian noise before squaring.
    for (model, value, variance) in [
        ("y ~ Normal(z,1.0)", "z + y", 5.0_f64),
        ("y ~ Normal(0.0,1.0)", "z - y", 2.0),
        ("y ~ Normal(z,1.0)\nt ~ Normal(z,1.0)", "y - t", 2.0),
        ("y ~ Normal(z,1.0)\nt ~ Normal(z,1.0)", "2.0 * y + t", 14.0),
    ] {
        let sigma = variance.sqrt();
        add(
            format!("z ~ Normal(0.0,1.0)\n{model}\ns = logdensityof(lawof({value}),0.2)"),
            (phi(0.2 / sigma) / sigma).ln(),
        );
    }
    let model = "m ~ Normal(0.0,1.0)\nz ~ Normal(m,1.0)\nx ~ lawof(z)";
    for (draw, variance) in [("t ~ lawof(z)", 3.0_f64), ("t = x", 5.0)] {
        let sigma = variance.sqrt();
        add(
            format!(
                "{model}\n{draw}\ny ~ Normal(x+t,1.0)\nK = kernelof(y,m=m)\ns = logdensityof(K(0.5),0.1)"
            ),
            (phi(-0.9 / sigma) / sigma).ln(),
        );
    }
    // The nested x field carries v. The y and t errors are independent given v.
    add(
        format!(
            "{model}\ny ~ Normal(z,1.0)\nK = kernelof(record(x=x,y=y),z=z)\n\
                 v ~ Normal(0.0,2.0)\nu ~ K(v)\nt ~ Normal(v,1.0)\n\
                 s = logdensityof(lawof(record(u=u,t=t)),record(u=record(x=0.5,y=0.7),t=0.2))"
        ),
        (phi(0.25) / 2.0).ln() + phi(0.2).ln() + phi(-0.3).ln(),
    );

    // Only the emitted expression crosses this boundary. The oracles above
    // use the base laws and the number of independent coordinates.
    let mut child = Command::new("node")
        .current_dir(std::path::Path::new(&root).join("packages/engine"))
        .args([
            "-e",
            r#"
const { makeMatCtx } = require('./test/_materialise-helpers.ts');
(async () => {
  for (const source of require('fs').readFileSync(0,'utf8').split('\0').filter(Boolean)) {
    const { ctx } = makeMatCtx(source, {sampleCount: 2});
    const result = ctx.fixedValues.get('s') ?? await ctx.getMeasure('s');
    console.log(result.value?.data?.[0] ?? result.data?.[0] ?? result.samples?.[0] ?? result);
  }
})().catch(err => { console.error(err); process.exitCode = 1; });
"#,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    for (_, src, _) in &cases {
        write!(stdin, "{src}\0").unwrap();
    }
    drop(stdin);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let readings = String::from_utf8(out.stdout).unwrap();
    assert_eq!(readings.lines().count(), cases.len());
    for ((src, _, want), text) in cases.iter().zip(readings.lines()) {
        let value: f64 = text.parse().unwrap();
        if want.is_nan() {
            assert!(value.is_nan(), "{src}\n{value}");
        } else if want.is_infinite() {
            assert_eq!(value, *want, "{src}");
        } else {
            assert!((value - want).abs() < 2e-12, "{src}\n{value} vs {want}");
        }
    }
}

#[test]
fn applied_mass_keeps_the_constructor_diagnostic() {
    let why = refusal("K(m) = Normal(0.0,m)\ns = totalmass(K(-1.0))");
    assert!(why.contains("sigma") && why.contains("outside"), "{why}");
}

#[test]
fn negative_weights_do_not_define_total_mass() {
    for law in [
        "K(-3.0)",
        "K.(-3.0)",
        "superpose(K(-3.0), Normal(0.0,1.0))",
        "weighted(-3.0,Normal(0.0,1.0))",
    ] {
        let why = refusal(&format!(
            "K(m) = weighted(m,Normal(0.0,1.0))\ns = totalmass({law})"
        ));
        assert!(why.contains("weight cannot be negative"), "{law}: {why}");
    }
    for kernel in [
        "K(m) = weighted(-m, Normal(0.0,1.0))",
        "K(m) = superpose(weighted(-m, Normal(0.0,1.0)), Normal(1.0,1.0))",
        "m = elementof(reals)\nK = functionof(weighted(-m, Normal(0.0,1.0)), m=m)",
    ] {
        let why = refusal(&format!("{kernel}\ns = totalmass(K(3.0))"));
        assert!(why.contains("weight cannot be negative"), "{kernel}: {why}");
    }
}
