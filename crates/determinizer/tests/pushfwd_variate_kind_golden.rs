//! A pushforward scored at a variate of the WRONG KIND refuses. A scalar law
//! scored at a record emitted ill-typed FlatPDL that `is_flatpdl` (phase/type-based)
//! passes: `pushfwd(exp, Normal(0,1))` at `record(a = 1.0)` lowered to
//! `sub(builtin_logdensityof(Normal, …, log(record(a = 1.0))), log(record(a = 1.0)))`
//! — `log` fed a record.
//!
//! Unlike a query outside the forward's image (§06 fixes that value at −∞), there is
//! no correct value to emit here: every forward map reaching the change of variables
//! preserves the variate's kind (§06 case 2's projection, the one kind-changing form,
//! is dispatched earlier), so the query is ill-formed. Refuse.
//!
//! Two guards, at different reaches: the query point's kind against the base's
//! variate kind, checked on the ORIGINAL typed `v`; and, where a type is unknown so
//! that check cannot fire, a bare built-in operator applied to a record — §04
//! auto-splatting whose correspondence the determiniser cannot verify (the
//! sample-side rule in `sample::lower_pushfwd_sample`).
use flatppl_determinizer::determinize;

mod common;
use common::pir_binding;

fn parse_infer(src: &str) -> flatppl_core::Module {
    let mut m = flatppl_syntax::parse(src).unwrap();
    let _ = flatppl_infer::infer(&mut m);
    m
}

fn refusal(src: &str) -> String {
    let e = determinize(&parse_infer(src)).expect_err("must refuse, not lower");
    e.reason
}

/// The lowered `lp` binding's FlatPIR text.
fn lp(src: &str) -> String {
    let out = determinize(&parse_infer(src)).expect("must lower, not refuse");
    pir_binding(&flatppl_flatpir::write(&out), "lp")
}

#[test]
fn scalar_law_scored_at_a_record_refuses() {
    // The live case: byte-identical output on both spellings before this guard.
    for map in ["exp", "x -> exp(x)", "bijection(exp, log, x -> x)"] {
        let reason = refusal(&format!(
            "b = pushfwd({map}, Normal(mu = 0.0, sigma = 1.0))\n\
             lp = logdensityof(b, record(a = 1.0))"
        ));
        assert!(
            reason.contains("query point") || reason.contains("record"),
            "`{map}` at a record must refuse on the variate mismatch, got: {reason}"
        );
    }
}

#[test]
fn scalar_law_scored_at_a_vector_refuses() {
    // Same defect, other kind: a scalar-domain base scored at a vector would emit
    // `log([…])` and subtract a vector from a scalar.
    let reason = refusal(
        "b = pushfwd(exp, Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(b, [1.0, 2.0])",
    );
    assert!(
        reason.contains("query point"),
        "a vector query point must refuse on the variate mismatch, got: {reason}"
    );
}

#[test]
fn vector_law_scored_at_a_scalar_refuses() {
    // And the mismatch in the other direction.
    let reason = refusal(
        "b = pushfwd(fn(broadcast(exp, _)), iid(Normal(mu = 0.0, sigma = 1.0), 3))\n\
         lp = logdensityof(b, 0.5)",
    );
    assert!(
        reason.contains("query point"),
        "a scalar query point against a vector base must refuse, got: {reason}"
    );
}

#[test]
fn vector_to_scalar_map_refuses_on_the_unsupported_map() {
    let reason =
        refusal("x = draw(iid(Normal(0.0, 1.0), 2))\nlp = logdensityof(lawof(x[1] + x[2]), 0.3)");
    assert!(reason.contains("unsupported forward map"), "{reason}");
}

#[test]
fn matching_variate_kinds_still_lower() {
    // The regression half: the guard fires on a DEFINITE kind mismatch only.
    for (src, expect) in [
        (
            "b = pushfwd(exp, Normal(mu = 0.0, sigma = 1.0))\nlp = logdensityof(b, 0.5)",
            "builtin_logdensityof Normal",
        ),
        (
            "b = pushfwd(fn(broadcast(exp, _)), iid(Normal(mu = 0.0, sigma = 1.0), 3))\n\
             lp = logdensityof(b, [0.5, 0.6, 0.7])",
            "builtin_logdensityof Normal",
        ),
        (
            "j = joint(a = Normal(mu = 0.0, sigma = 1.0), b = Normal(mu = 0.0, sigma = 1.0))\n\
             b = pushfwd(fn(get(_, [\"a\"])), j)\n\
             lp = logdensityof(b, record(a = 0.5))",
            "builtin_logdensityof Normal",
        ),
    ] {
        let out = lp(src);
        assert!(out.contains(expect), "expected `{expect}` in:\n{out}");
    }
}

#[test]
fn an_explicit_bijection_between_kinds_still_lowers() {
    // The kind check is confined to a SYNTHESISED forward. §06 sanctions a
    // kind-changing annotation: `logvolume` "generalizes the log-absolute-determinant
    // of the Jacobian to mappings between spaces of different dimension", and the user
    // asserts `f_inv` — "FlatPPL implementations are not required to verify this". Here
    // `f_inv` is a `functionof` that DOES bind the record's field, so the reducer
    // accepts it and the change of variables is the correct one.
    let src = "finv = r -> r.a\n\
               b = pushfwd(bijection(fn(record(a = _)), finv, fn(0.0 * _)), \
                 Normal(mu = 0.0, sigma = 1.0))\n\
               lp = logdensityof(b, record(a = 1.0))";
    let out = lp(src);
    assert!(
        out.contains("(sub ")
            && out.contains("builtin_logdensityof Normal")
            && out.contains(" 1.0)"),
        "expected the change of variables at the bound field:\n{out}"
    );
}

#[test]
fn bare_operators_at_a_record_refuse_on_the_variate_kind() {
    // Inference types each built-in map's codomain (`neg`, then `exp`, of an
    // integer variate: a real), so the kind check proves the record point does
    // not match the variate and refuses on that, before any inverse is applied.
    let reason = refusal(
        "b = pushfwd(exp, pushfwd(neg, Poisson(rate = 3.0)))\n\
         lp = logdensityof(b, record(a = 1.0))",
    );
    assert!(
        reason.contains("the query point's kind does not match the pushforward base variate"),
        "expected the variate-kind refusal, got: {reason}"
    );
}
