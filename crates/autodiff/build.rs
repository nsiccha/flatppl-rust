//! Compile derivative templates once instead of running egglog on the first query.
#[path = "src/rule_program.rs"]
mod rule_program;

use std::collections::BTreeSet;
use std::fmt::Write;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=src/rule_program.rs");
    let catalog = rule_program::catalog().expect("derivative rule catalogue");
    let mut keys = BTreeSet::new();
    for rule in &catalog {
        let Some(op) = rule.op.as_deref() else {
            continue;
        };
        // A variadic projection depends on its slot only at instantiation.
        // Arity zero is the shared template for all its operand counts.
        if rule.arity.is_none() && rule.slot.is_none() {
            keys.insert((rule.catalog, op, 0, 0));
            continue;
        }
        // Fixed-slot operations such as get vary only in index rank.
        for arity in rule.arity.unwrap_or(1)..=rule.arity.unwrap_or(4) {
            for slot in rule.slot.unwrap_or(0)..rule.slot.map_or(arity, |s| s + 1) {
                keys.insert((rule.catalog, op, arity, slot));
            }
        }
    }
    let templates = rule_program::compile(&keys).expect("derivative templates");
    let mut table = String::from("&[\n");
    for (key, template) in keys.into_iter().zip(templates) {
        let body = template.dag.to_string(template.root);
        writeln!(table, "({key:?}, {body:?}),").unwrap();
    }
    table.push(']');
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::write(out.join("pullbacks.rs"), table).unwrap();
}
