use flatppl_autodiff::{determinize_query, jvp, vjp};
use flatppl_core::Module;
use flatppl_infer::{ModuleBundle, Severity};

fn model(steps: usize, offset: usize, terminal: &str) -> Module {
    let rows = steps + 1;
    let source = format!(
        "
initial = elementof(cartpow(reals, 3))
matrix = elementof(cartpow(reals, [3, 3]))
emissions = elementof(cartpow(reals, [{rows}, 3]))
steps = {rows} - 1
update(alpha, t, p) = maximum(alpha) .+ log.(p.matrix * exp.(alpha .- maximum(alpha))) .+ p.emissions[t, :]
inputs = (initial, matrix, emissions)
outputs = scan(update, initial, indicesof(zeros(steps)) .+ {offset},
    record(matrix = matrix, emissions = emissions))[{terminal}]
"
    );
    let mut source = flatppl_syntax::parse(&source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut source);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
    determinize_query(&source, &ModuleBundle::new()).unwrap()
}

const INPUTS: &[&str] = &["initial", "matrix", "emissions"];

#[test]
fn long_terminal_markov_scan_vjp_graph_has_constant_size() {
    let short = vjp(&model(499, 1, "steps"), INPUTS).unwrap();
    let long = vjp(&model(2_000, 1, "steps"), INPUTS).unwrap();
    assert_eq!(short.node_count(), long.node_count());
}

#[test]
fn a_markov_scan_off_its_itinerary_differentiates_through_the_general_scan() {
    // The terminal rule needs its observation itinerary. Off it, the general scan rule
    // differentiates the same recurrence, and its size does not grow with the steps.
    for (offset, terminal) in [(0, "steps"), (1, "steps - 1")] {
        let short = vjp(&model(499, offset, terminal), INPUTS).unwrap();
        let long = vjp(&model(2_000, offset, terminal), INPUTS).unwrap();
        assert_eq!(short.node_count(), long.node_count());
    }
}

fn weighted_shift_model(width: usize, steps: usize, update: &str) -> Module {
    let source = format!(
        "
initial = elementof(cartpow(reals, {width}))
items = elementof(cartpow(reals, {steps}))
weights = elementof(cartpow(reals, {width}))
step(s, u, w) = {update}
states = scan(step, initial, items, weights)
inputs = (initial, items, weights)
outputs = rowstack(states)
"
    );
    let mut m = flatppl_syntax::parse(&source).unwrap();
    assert!(
        flatppl_infer::infer(&mut m)
            .iter()
            .all(|d| d.severity != Severity::Error)
    );
    determinize_query(&m, &ModuleBundle::new()).unwrap()
}

const SHIFT_INPUTS: &[&str] = &["initial", "items", "weights"];

#[test]
fn weighted_shift_products_keep_the_scan_with_active_inputs() {
    for (width, steps, update) in [
        (
            3,
            161,
            "cat(s[1 .+ indicesof(zeros(2))], [u * sum(s .* w)])",
        ),
        (4, 1, "cat(s[[2,3,4]], [sum(w .* s) * u])"),
        (1, 7, "[u * sum(s .* w)]"),
    ] {
        let m = weighted_shift_model(width, steps, update);
        for product in [jvp, vjp] {
            let derived = product(&m, SHIFT_INPUTS).unwrap();
            let text = flatppl_syntax::print(&derived);
            assert!(text.matches("scan(").count() >= 2, "{text}");
            let mut reparsed = flatppl_syntax::parse(&text).unwrap();
            let diagnostics = flatppl_infer::infer(&mut reparsed);
            assert!(
                diagnostics.iter().all(|d| d.severity != Severity::Error),
                "{diagnostics:?}\n{text}"
            );
        }
    }
}

#[test]
fn weighted_shift_preserves_other_updates() {
    // Both changes leave the weighted-shift rule; the general scan rule takes them.
    for update in [
        "cat(s[[1,1]], [u * sum(s .* w)])",
        "cat(s[[2,3]], [u * sum(s .* w) + 1.0])",
    ] {
        let m = weighted_shift_model(3, 3, update);
        let text = flatppl_syntax::print(&vjp(&m, SHIFT_INPUTS).unwrap());
        assert!(text.matches("scan(").count() >= 2, "{text}");
        assert!(!text.contains("_ad_state"), "{text}");
    }
}
