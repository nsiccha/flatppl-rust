//! Every bare value name in a well-formed module has an identity: `const_ref` is
//! total over the in-repo model corpus, before and after determinization.

use std::path::{Path, PathBuf};

use flatppl_core::{Idx, Module, Node, NodeId};
use flatppl_infer::Severity;

fn models(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            models(&path, out);
        } else if path.extension().is_some_and(|e| e == "flatppl") {
            out.push(path);
        }
    }
}

/// Every `Node::Const` reachable from a binding whose name resolves to nothing.
fn unresolved(m: &Module) -> Vec<String> {
    let mut seen = vec![false; m.node_count()];
    let mut stack: Vec<NodeId> = m.bindings().map(|(_, b)| b.rhs).collect();
    let mut out = Vec::new();
    while let Some(id) = stack.pop() {
        if std::mem::replace(&mut seen[id.index()], true) {
            continue;
        }
        if let Node::Const(name) = m.node(id)
            && m.const_ref(id).is_none()
        {
            out.push(m.resolve(*name).to_string());
        }
        m.for_each_child(id, |child| stack.push(child));
    }
    out
}

#[test]
fn const_ref_is_total_over_the_model_corpus() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut paths = Vec::new();
    for dir in [
        "fixtures",
        "crates/stan/tests/golden",
        "crates/mathdoc/tests/fixtures",
    ] {
        models(&root.join(dir), &mut paths);
    }
    let (mut checked, mut lowered) = (0, 0);
    let mut failures = Vec::new();
    for path in &paths {
        let Ok(source) = std::fs::read_to_string(path) else {
            continue;
        };
        let Ok(mut module) = flatppl_syntax::parse(&source) else {
            continue;
        };
        let diagnostics = flatppl_infer::infer(&mut module);
        if diagnostics.iter().any(|d| d.severity == Severity::Error) {
            continue;
        }
        checked += 1;
        for name in unresolved(&module) {
            failures.push(format!("{}: `{name}`", path.display()));
        }
        if let Ok(output) = flatppl_determinizer::determinize(&module) {
            lowered += 1;
            for name in unresolved(&output) {
                failures.push(format!("{} (determinized): `{name}`", path.display()));
            }
        }
    }
    assert!(
        checked > 100 && lowered > 10,
        "checked {checked}, lowered {lowered}"
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
