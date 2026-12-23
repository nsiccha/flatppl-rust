use flatppl_syntax::{Syntax, parse, print_with};

const FIXTURE_2BIN: &str = include_str!("fixtures/2bin_1channel.json");
const FIXTURE_MULTICHAN_OLD: &str = include_str!("fixtures/multichan_old.json");

/// The canonical pyhf 2-bin 1-channel workspace (new format) must convert fully.
#[test]
fn two_bin_one_channel_converts() {
    let m =
        flatppl_pyhf::read_pyhf(FIXTURE_2BIN).expect("2bin_1channel.json must parse and convert");
    let text = print_with(&m, Syntax::Minimal);
    assert!(
        text.contains("broadcast(hepphys.ContinuedPoisson"),
        "missing the continued-Poisson obs model, got:\n{text}"
    );
    assert!(
        text.contains("ContinuedPoisson"),
        "missing shapesys aux term, got:\n{text}"
    );
    assert!(
        text.contains("joint_likelihood"),
        "missing joint_likelihood, got:\n{text}"
    );
    // observed data [50.0, 60.0] must appear as the exact in-order vector, bound
    // as the channel's observed counts and fed to its observation term (pinned
    // bracketed form catches a reordered observation).
    assert!(
        text.contains("singlechannel_observed = [50.0, 60.0]")
            && text.contains(
                "singlechannel_likelihood = \
                 likelihoodof(singlechannel_model, singlechannel_observed)"
            ),
        "observed data [50.0, 60.0] not on main term, got:\n{text}"
    );
    // no lambda/fn — must be point-free
    assert!(!text.contains("fn("), "must be point-free, got:\n{text}");
}

/// The old-format multi-channel workspace with normsys, lumi, staterror must
/// convert end-to-end (no Err).
#[test]
fn multichan_old_converts() {
    let m = flatppl_pyhf::read_pyhf(FIXTURE_MULTICHAN_OLD)
        .expect("multichan_old.json must convert end-to-end");
    let text = print_with(&m, Syntax::Minimal);

    // Must have the joint_likelihood binding
    assert!(
        text.contains("joint_likelihood"),
        "missing joint_likelihood, got:\n{text}"
    );

    // Normal appears for normsys aux and lumi aux and staterror aux
    assert!(
        text.contains("Normal"),
        "missing Normal (normsys/lumi/staterror aux), got:\n{text}"
    );

    // Qualified helper from normsys.
    assert!(
        text.contains("pyhf_helpers.normsys_factor"),
        "missing normsys helper, got:\n{text}"
    );

    // The observation model.
    assert!(
        text.contains("broadcast(hepphys.ContinuedPoisson"),
        "missing the continued-Poisson obs model, got:\n{text}"
    );

    // point-free: no lambda/fn
    assert!(!text.contains("fn("), "must be point-free, got:\n{text}");

    // staterror aux: a pyhf staterror paramset is always
    // `constrained_by_normal`, and pyhf's workspace schema forbids a
    // `constraint` field on the modifier, so a pyhf staterror is always
    // Gaussian. sigma is the per-bin relative error against the summed nominal:
    // sqrt(5^2 + 0^2)/100 = 0.05 and sqrt(0^2 + 10^2)/100 = 0.1, which is what
    // pyhf reports for this workspace's `staterror_channel1` paramset.
    assert!(
        text.contains("staterror_channel1_delta = [0.05, 0.1]")
            && text.contains(
                "broadcast(Normal, cat([syst1], [syst2], [syst3], [lumi], staterror_channel1), \
                 cat([1.0], [1.0], [1.0], [0.1], staterror_channel1_delta))"
            ),
        "expected a Gaussian staterror constraint with sigma [0.05, 0.1], got:\n{text}"
    );
    assert!(
        !text.contains("staterror_channel1_tau"),
        "a pyhf staterror must not take the ROOT Poisson form, got:\n{text}"
    );

    // `call(hepphys...)` must never appear — that used a non-existent builtin
    assert!(
        !text.contains("call(hepphys"),
        "must NOT emit `call(hepphys...)` (invalid FlatPPL builtin), got:\n{text}"
    );

    // Call or broadcast the module member, not a non-existent `call` builtin.
    assert!(
        text.contains("pyhf_helpers.normsys_factor(")
            || text.contains("broadcast(pyhf_helpers.normsys_factor,"),
        "must call or broadcast `pyhf_helpers.normsys_factor`, got:\n{text}"
    );

    // Round-trip: emitted FlatPPL must re-parse without error
    let parsed = parse(&text);
    assert!(
        parsed.is_ok(),
        "emitted FlatPPL must re-parse cleanly: {:?}\n\nEmitted text:\n{text}",
        parsed.err()
    );
}
