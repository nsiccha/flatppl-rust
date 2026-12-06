//! ROOT reads a channel's staterror constraint type from the channel-level
//! `staterror` block (`distributions[].staterror`), a RooFit extension. The HS3
//! standard puts the type on the staterror modifier. A modifier's own type wins,
//! and a modifier without one takes the channel's. Before, the importer ignored
//! the block, so a document that set the family there was lowered with the
//! Poisson default.
//!
//! The block's other settings are not lowered, so they are refused:
//! `relThreshold > 0` holds the gammas of low-error bins constant, `constraints`
//! names a constraint distribution per gamma, and `implied_poisson_errors` gives
//! samples without `errors` Poisson errors. Any other key is refused too.

fn document(modifier_constraint: &str, channel_block: &str) -> String {
    format!(
        r#"{{
  "metadata": {{"hs3_version":"0.2"}},
  "distributions": [
    {{ "name": "ch_model", "type": "histfactory_dist",
      "axes": [{{ "name": "obs", "edges": [0.0, 1.0, 2.0] }}],
      {channel_block}
      "samples": [
        {{ "name": "sig", "data": {{ "contents": [12.0, 11.0] }},
          "modifiers": [{{ "parameter": "mu", "type": "normfactor" }}] }},
        {{ "name": "bkg", "data": {{ "contents": [100.0, 100.0] }},
          "modifiers": [{{ "parameter": "gamma_stat", "type": "staterror",
                          {modifier_constraint} "data": [5.0, 5.0] }}] }}
      ] }}
  ],
  "data": [ {{ "name": "obs_data", "type": "binned", "contents": [110.0, 109.0] }} ],
  "likelihoods": [ {{ "name": "lk", "distributions": ["ch_model"], "data": ["obs_data"] }} ]
}}"#
    )
}

fn converted(modifier_constraint: &str, channel_block: &str) -> String {
    let m = flatppl_hs3::read_hs3(&document(modifier_constraint, channel_block))
        .expect("the document converts");
    flatppl_syntax::print_with(&m, flatppl_syntax::Syntax::Minimal)
}

fn refused(channel_block: &str) -> String {
    flatppl_hs3::read_hs3(&document("", channel_block))
        .expect_err("the document is refused")
        .to_string()
}

/// The Poisson auxiliary term carries a `tau` binding, the Gaussian one does not.
fn is_poisson(text: &str) -> bool {
    text.contains("gamma_stat_tau")
}

#[test]
fn a_channel_type_reaches_a_modifier_without_one() {
    for block in [
        r#""staterror": { "constraint_type": "Gauss" },"#,
        r#""staterror": { "constraint": "Gaussian" },"#,
    ] {
        let text = converted("", block);
        assert!(
            !is_poisson(&text),
            "{block}: Gaussian expected, got:\n{text}"
        );
    }
}

#[test]
fn a_modifier_type_wins_over_the_channel_type() {
    let text = converted(
        r#""constraint": "Poisson","#,
        r#""staterror": { "constraint_type": "Gauss" },"#,
    );
    assert!(is_poisson(&text), "Poisson expected, got:\n{text}");
    let text = converted(
        r#""constraint": "Gauss","#,
        r#""staterror": { "constraint_type": "Poisson" },"#,
    );
    assert!(!is_poisson(&text), "Gaussian expected, got:\n{text}");
}

#[test]
fn a_block_without_a_type_keeps_the_poisson_default() {
    for block in ["", r#""staterror": { "relThreshold": 0.0 },"#] {
        let text = converted("", block);
        assert!(is_poisson(&text), "{block}: Poisson expected, got:\n{text}");
    }
}

#[test]
fn settings_the_importer_does_not_lower_are_refused() {
    for (block, says) in [
        (r#""staterror": { "relThreshold": 0.05 },"#, "relThreshold"),
        (
            r#""staterror": { "constraints": ["c0", "c1"] },"#,
            "constraints",
        ),
        (
            r#""staterror": { "implied_poisson_errors": true },"#,
            "implied_poisson_errors",
        ),
        (r#""staterror": { "constraint": "Poison" },"#, "Poison"),
        (r#""staterror": { "threshold": 0.05 },"#, "threshold"),
    ] {
        let message = refused(block);
        assert!(message.contains(says), "{block}: {message}");
    }
}
