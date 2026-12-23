//! A law whose parameter is a link of a predictor scores from the predictor in
//! every form it can be written in: one draw, `iid`, a dotted constructor, a
//! function broadcast, and several laws that share one parameter.

use flatppl_stablehlo::{Dtype, EmitOptions, Mode, emit};

fn lower(outputs: &str) -> String {
    let source = format!("x = elementof(reals)\ninputs = x\noutputs = {outputs}\n");
    let mut model = flatppl_syntax::parse(&source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut model);
    assert!(diagnostics.is_empty(), "{source}\n{diagnostics:?}");
    let roots = [model.intern("inputs"), model.intern("outputs")];
    let model = flatppl_determinizer::determinize_with_roots(
        &model,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
    )
    .unwrap();
    emit(
        &model,
        Mode::LogDensity,
        &EmitOptions {
            dtype: Dtype::F64,
            ..Default::default()
        },
    )
    .unwrap()
}

/// The log of a softmax is `shifted - log(sum)`, and the sum is at least one. So
/// a program that takes the log of nothing but such sums never takes the log of
/// a probability that has rounded to zero.
fn assert_logs_read_only_sums(law: &str, ir: &str) {
    let lines: Vec<&str> = ir.lines().map(str::trim).collect();
    let mut logs = 0;
    for (at, line) in lines.iter().enumerate() {
        let Some((_, rest)) = line.split_once("= stablehlo.log ") else {
            continue;
        };
        logs += 1;
        let operand = rest.split(' ').next().unwrap();
        let definition = lines[..at]
            .iter()
            .rfind(|line| line.starts_with(&format!("{operand} = ")))
            .unwrap_or_else(|| panic!("{law}: {operand} has no definition\n{ir}"));
        assert!(
            definition.contains("stablehlo.reduce") && definition.contains("stablehlo.add"),
            "{law}: the log reads {definition}\n{ir}"
        );
    }
    assert!(logs > 0, "{law}: no log\n{ir}");
}

#[test]
fn every_softmax_law_scores_from_the_log_probabilities() {
    for law in [
        "Categorical(softmax([0.0, x])), 2",
        "Categorical0(softmax([0.0, x])), 1",
        "iid(Categorical(softmax([0.0, x])), 1), [2]",
        "iid(Categorical(softmax([0.0, x])), 2), [1, 2]",
        "iid(Categorical(softmax([0.0, x])), 2), [2, 2]",
        "iid(Categorical(softmax([0.0, x])), 4), [2, 1, 1, 2]",
        "iid(Categorical(softmax([0.0, x])), 4), [1, 2, 2, 1]",
        "iid(Categorical0(softmax([0.0, x])), 2), [0, 1]",
        "broadcast(t -> Categorical(softmax([0.0, t])), [x]), [2]",
        "broadcast(t -> Categorical(softmax([0.0, t])), [x, 2.0 * x]), [1, 2]",
        "broadcast(t -> Categorical0(softmax([0.0, t])), [x, 2.0 * x]), [0, 1]",
        "Categorical.([softmax([0.0, x]), softmax([x, 0.0])]), [1, 2]",
        "Categorical.(softmax.([[0.0, x], [x, 0.0]])), [1, 2]",
    ] {
        let ir = lower(&format!("logdensityof({law})"));
        assert_logs_read_only_sums(law, &ir);
    }
}

/// The score may also be taken inside the callback, with the category as one of
/// its arguments, and the logits may be joined from parts.
#[test]
fn a_softmax_law_scored_inside_a_callback_reads_the_log_probabilities() {
    for logits in ["[0.0, t, -t]", "cat([0.0], [t, -t])"] {
        let term = format!("logdensityof(Categorical(softmax({logits})), y)");
        let ir = lower(&format!(
            "sum(broadcast((y, t) -> {term}, [1, 3], [x, 2.0 * x]))"
        ));
        assert_logs_read_only_sums(&term, &ir);
    }
}

/// Rows of a softmax selected per observation keep the row route: one gathered
/// log probability per observation.
#[test]
fn selected_softmax_rows_score_from_the_log_probabilities() {
    let ir = lower(
        "logdensityof(Categorical.(get(softmax.([[0.0, x], [x, 0.0], [x, x]]), [3, 1, 1, 2])), \
         [1, 2, 1, 2])",
    );
    assert_logs_read_only_sums("selected rows", &ir);
}

/// A probability vector that is not a softmax keeps its own log.
#[test]
fn a_plain_probability_vector_keeps_its_log() {
    let ir = lower("logdensityof(Categorical([invlogit(x), 1.0 - invlogit(x)]), 2)");
    assert!(ir.contains("stablehlo.log "), "{ir}");
}

/// The rate of a Poisson law with a small count is only exponentiated. The log
/// that remains is the large-count branch, which never reads the rate.
#[test]
fn every_exp_rate_law_scores_from_the_log_rate() {
    let score = |law: &str| lower(&format!("logdensityof({law})"));
    let logs = |ir: &str| ir.matches("stablehlo.log ").count();
    let direct = logs(&score("Poisson(exp(x)), 1"));
    for law in [
        "broadcast(t -> Poisson(exp(t)), [x]), [1]",
        "broadcast(t -> Poisson(exp(t)), [x, 2.0 * x]), [1, 3]",
    ] {
        let ir = score(law);
        assert_eq!(logs(&ir), direct, "{law}\n{ir}");
    }
    let two = lower("logdensityof(Poisson(exp(x)), 1) + logdensityof(Poisson(exp(x)), 3)");
    assert_eq!(logs(&two), direct, "{two}");
}
