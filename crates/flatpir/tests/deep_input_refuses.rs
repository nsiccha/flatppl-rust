//! Pathologically deep FlatPIR refuses instead of aborting the process.
//!
//! Both readers are covered. The s-expression reader had NO guard and aborted
//! above about 8000 levels; the JSON reader had a local `MAX_DEPTH = 128` that
//! happened to equal the shared default and now uses it, so the two agree on
//! the depth and derive the number in one place.

use flatppl_core::DEFAULT_MAX_DEPTH;

#[test]
fn deep_annotated_graph_writes_on_a_small_stack() {
    use flatppl_core::{Call, CallHead, Node, Phase};

    let mut module = flatppl_flatpir::read("(%module (%public x) (%bind x 1))").unwrap();
    let (binding, mut rhs) = module.bindings().map(|(id, b)| (id, b.rhs)).next().unwrap();
    let neg = flatppl_core::BuiltinId::Neg;
    let depth = 4000;
    for _ in 0..depth {
        rhs = module.alloc(Node::Call(Call {
            head: CallHead::Builtin(neg),
            args: Box::new([rhs]),
            named: Box::new([]),
            inputs: None,
        }));
        module.set_phase(rhs, Phase::Fixed);
    }
    module.set_binding_rhs(binding, rhs);
    let rendered = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || flatppl_flatpir::write(&module))
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(
        rendered,
        format!(
            "(%module\n  (%public x)\n\n  (%bind x {}1{}))",
            "(%meta (%deferred %fixed %deferred) (neg ".repeat(depth),
            "))".repeat(depth)
        )
    );
}

fn nested_sexpr(depth: usize) -> String {
    format!(
        "(%module (%bind x {}1.0{}))\n",
        "(neg ".repeat(depth),
        ")".repeat(depth)
    )
}

#[test]
fn deep_sexpr_refuses_rather_than_overflowing() {
    let err = flatppl_flatpir::read(&nested_sexpr(60_000))
        .expect_err("deep nesting must refuse, not overflow the stack");
    let msg = format!("{err:?}");
    assert!(
        msg.contains("nesting is deeper") && msg.contains(&DEFAULT_MAX_DEPTH.to_string()),
        "the refusal must name the limit: {msg}"
    );
}

#[test]
fn a_sexpr_within_the_limit_still_reads() {
    assert!(
        flatppl_flatpir::read(&nested_sexpr(100)).is_ok(),
        "a depth of 100 is inside the limit and must read"
    );
}

#[test]
fn breadth_is_not_charged_as_depth() {
    // A wide flat module exceeds the former 262144-form cap without deep
    // nesting. Its allocation is bounded by the input bytes.
    let binds: String = (0..100_000)
        .map(|i| format!("(%bind x{i} {i}.0)"))
        .collect();
    let module = flatppl_flatpir::read(&format!("(%module {binds})"))
        .expect("a wide flat module is not deep and must read");
    assert_eq!(module.bindings().count(), 100_000);
}

#[test]
fn deep_json_refuses_cleanly_at_some_layer() {
    // Built iteratively; a recursive builder would hit the test's own stack.
    let mut expr = String::from("1.0");
    for _ in 0..1000 {
        expr = format!("[\"neg\", {expr}]");
    }
    let doc = format!("{{\"%module\": [{{\"%bind\": [\"x\", {expr}]}}]}}");
    // `serde_json` enforces its OWN recursion limit while parsing the text, so
    // it refuses before this crate's reader is reached. That is a real guard
    // and the reason the JSON path never crashed; the reader's own `MAX_DEPTH`
    // (now the shared constant) is the second line of defence for a `Value`
    // built programmatically rather than parsed. What matters either way is
    // that a deep document produces an error rather than an abort.
    let parsed = serde_json::from_str::<serde_json::Value>(&doc);
    match parsed {
        Err(e) => assert!(
            e.to_string().contains("recursion limit"),
            "serde_json should be the layer that refuses here: {e}"
        ),
        Ok(v) => {
            let err = flatppl_flatpir::from_json(&v)
                .expect_err("if serde_json admits it, the reader must refuse it");
            assert!(format!("{err:?}").contains("nesting is deeper"));
        }
    }
}

#[test]
fn json_within_the_limit_still_reads() {
    // Round-trip a real module rather than hand-building the encoding, so the
    // shape is whatever `to_json` actually emits. Built with this crate's own
    // s-expression reader, so the test adds no dependency.
    let m = flatppl_flatpir::read(&nested_sexpr(20)).expect("depth 20 reads");
    let v = flatppl_flatpir::to_json(&m);
    assert!(
        flatppl_flatpir::from_json(&v).is_ok(),
        "a depth of 20 is inside every limit and must read back"
    );
}

/// The JSON encoding nests up to two levels per FlatPIR list. A module the
/// s-expression reader accepts must also read back from its own JSON.
#[test]
fn json_depth_is_counted_in_flatpir_levels() {
    let levels = 60;
    let src = format!(
        "(%module (%public x) (%bind x {}1.0{}))",
        "(%meta (%deferred %fixed %deferred) (neg ".repeat(levels),
        "))".repeat(levels)
    );
    let module = flatppl_flatpir::read(&src).expect("the s-expression form is within the limit");
    let text = flatppl_flatpir::to_json(&module).to_string();
    assert!(
        serde_json::from_str::<serde_json::Value>(&text).is_err(),
        "the JSON form must nest past the parser's own limit for this test to bite"
    );
    let back = flatppl_flatpir::read_json(&text).expect("its JSON form must read back");
    assert_eq!(
        flatppl_flatpir::write(&back),
        flatppl_flatpir::write(&module)
    );
}

#[test]
fn deep_json_text_refuses_with_the_limit() {
    let text = format!("{}1{}", "[".repeat(1000), "]".repeat(1000));
    let err = flatppl_flatpir::read_json(&text).expect_err("deep JSON must refuse");
    assert!(
        format!("{err:?}").contains("JSON nesting is deeper"),
        "the refusal must name the limit: {err:?}"
    );
}
