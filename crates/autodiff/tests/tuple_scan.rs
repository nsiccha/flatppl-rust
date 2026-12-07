//! A tuple accumulator (§04 "Folds and scans") differentiates through the same
//! loop-preserving reverse and forward scans as a record accumulator.
use flatppl_autodiff::{determinize_query, gradient, jvp, vjp};
use flatppl_core::{Idx, Inputs, Node, NodeId, RefNs};
use flatppl_infer::{ModuleBundle, Severity};

fn derivatives(source: &str) -> Vec<String> {
    let mut module = flatppl_syntax::parse(source).unwrap();
    let diagnostics = flatppl_infer::infer(&mut module);
    assert!(
        diagnostics.iter().all(|d| d.severity != Severity::Error),
        "{diagnostics:?}"
    );
    let deterministic = determinize_query(&module, &ModuleBundle::new()).unwrap();
    [gradient, jvp, vjp]
        .into_iter()
        .map(|differentiate| {
            let derivative = differentiate(&deterministic, &["a"]).unwrap();
            let text = flatppl_syntax::print(&derivative);
            let mut reparsed = flatppl_syntax::parse(&text).unwrap();
            for i in 0..reparsed.node_count() {
                if let Node::Call(call) = reparsed.node(NodeId::from_usize(i))
                    && let Some(Inputs::Spec(entries)) = &call.inputs
                {
                    for (label, reference) in entries {
                        if reference.ns == RefNs::Local {
                            assert_ne!(
                                *label, reference.name,
                                "placeholder used as an argument label"
                            );
                        }
                    }
                }
            }
            let diagnostics = flatppl_infer::infer(&mut reparsed);
            assert!(
                diagnostics.iter().all(|d| d.severity != Severity::Error),
                "{diagnostics:?}\n{text}"
            );
            flatppl_determinizer::is_flatpdl(&reparsed).unwrap();
            text
        })
        .collect()
}

#[test]
fn a_tuple_state_differentiates_through_the_fixed_scan() {
    let texts = derivatives(
        "
x = elementof(cartpow(reals, 3))
a = elementof(reals)
s = scan((acc, item, ctx) -> (get(acc, 1) + item * get(ctx, 1), get(acc, 2) * get(ctx, 2)), (0.0, 1.0), x, (a, 2.0))
inputs = (x, a)
outputs = sum(get(s, 1)) + sum(get(s, 2))
",
    );
    for text in &texts {
        // The derivative scans carry the items as one record; the tape reads the
        // tuple of sequences item by item.
        assert!(
            text.contains("item1 = s[1], item2 = s[2]") || text.contains("ad_scan_forward"),
            "{text}"
        );
    }
}

#[test]
fn a_record_state_keeps_its_fields() {
    let texts = derivatives(
        "
x = elementof(cartpow(reals, 3))
a = elementof(reals)
s = scan((acc, item, ctx) -> record(u = acc.u + item * get(ctx, 1), v = acc.v * get(ctx, 2)), record(u = 0.0, v = 1.0), x, (a, 2.0))
inputs = (x, a)
outputs = sum(s.u) + sum(s.v)
",
    );
    for text in &texts {
        assert!(!text.contains("item1"), "{text}");
    }
}

#[test]
fn a_tuple_state_of_a_scalar_and_a_static_vector_differentiates() {
    let texts = derivatives(
        "
x = elementof(cartpow(reals, 3))
a = elementof(reals)
s = scan((acc, item, p) -> (get(acc, 1) + item * p, get(acc, 2) .* p .+ item), (0.0, [1.0, 2.0]), x, a)
inputs = (x, a)
outputs = sum(get(s, 1)) + sum(sum.(get(s, 2)))
",
    );
    assert!(texts[0].contains("item2"), "{}", texts[0]);
}
