//! Standard-module reference bodies hold no identity operation on a real value.
//! Adding zero and multiplying or dividing by one return the operand.

fn determinize(source: &str) -> String {
    let mut m = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut m);
    assert!(diagnostics.is_empty(), "{diagnostics:?}");
    let roots = [m.intern("inputs"), m.intern("outputs")];
    let mut out = flatppl_determinizer::determinize_with_roots(
        &m,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
    )
    .unwrap();
    flatppl_determinizer::prepare_serialization(&mut out, Some(&roots));
    let text = flatppl_syntax::print(&out);
    let mut reparsed = flatppl_syntax::parse(&text).unwrap();
    let diagnostics = flatppl_infer::infer(&mut reparsed);
    assert!(diagnostics.is_empty(), "{diagnostics:?}\n{text}");
    text
}

/// Whether `text` holds `identity` with its literal standing alone, so that
/// `-10.0 + x` does not count as `0.0 + x`.
fn holds(text: &str, identity: &str) -> bool {
    text.match_indices(identity).any(|(at, _)| {
        let before = text[..at].chars().next_back();
        let after = text[at + identity.len()..].chars().next();
        let literal_first = identity.starts_with(|c: char| c.is_ascii_digit());
        if literal_first {
            !before.is_some_and(|c| c.is_ascii_digit() || c == '.')
        } else {
            !after.is_some_and(|c| c.is_ascii_digit() || c == '.')
        }
    })
}

#[test]
fn pyhf_interpolation_bodies_hold_no_identity_operation() {
    for call in [
        "pyhf.normsys_factor(0.9, 1.1, a)",
        "pyhf.histosys_shift(9.0, 10.0, 11.5, a)",
    ] {
        let text = determinize(&format!(
            "pyhf = standard_module(\"pyhf-helpers\", \"0.1\")\n\
             a = elementof(reals)\ninputs = a\noutputs = {call}\n"
        ));
        for identity in ["/ 1.0", "1.0 *", "* 1.0", "0.0 +", "+ 0.0", "- 0.0"] {
            assert!(!holds(&text, identity), "{call}: `{identity}` in\n{text}");
        }
    }
}

/// Dividing an integer by `1.0` makes it real, so the operation stays.
#[test]
fn an_integer_operand_keeps_its_promotion() {
    let text = determinize(
        "hep = standard_module(\"particle-physics\", \"0.1\")\n\
         a = elementof(reals)\nk = elementof(posintegers)\ninputs = (a, k)\n\
         outputs = hep.interp_poly6_exp(k, 1.0, 3.0, a)\n",
    );
    assert!(text.contains("k / 1.0"), "{text}");
}

/// `normsys_factor` sums its anchors. Integer anchors near the integer limit
/// wrap unless each one becomes real first. The integer call must not share
/// the folded body of the real call.
#[test]
fn integer_pyhf_anchors_keep_their_promotion_beside_real_anchors() {
    let text = determinize(
        "pyhf = standard_module(\"pyhf-helpers\", \"0.1\")\n\
         lo = elementof(integers)\nhi = elementof(integers)\na = elementof(reals)\n\
         inputs = (lo, hi, a)\n\
         outputs = (pyhf.normsys_factor(0.9, 1.1, a), pyhf.normsys_factor(lo, hi, a))\n",
    );
    assert!(holds(&text, "/ 1.0"), "{text}");
}
