//! The build and the dynamic fallback use the same egglog program and schedule.

use egglog::ast::Literal;
use egglog::{CommandOutput, EGraph, TermDag, TermId};
use std::collections::{BTreeSet, HashMap};

/// One derivative rule key: the catalog (`Pullback` or `Pushforward`), the
/// operation, its operand count and the operand slot, counted from 0.
///
/// `None` marks a rule variable that matches any value.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct RuleKey {
    pub catalog: &'static str,
    pub op: Option<String>,
    pub arity: Option<usize>,
    pub slot: Option<usize>,
}

pub(super) type Key<'a> = (&'static str, &'a str, usize, usize);

pub(super) struct Template {
    pub(super) dag: TermDag,
    pub(super) root: TermId,
}

const PROGRAM: &str = concat!(
    include_str!("pullbacks.egg"),
    "\n",
    include_str!("transforms.egg"),
    "\n",
    include_str!("math.egg"),
    "\n",
    include_str!("array_math.egg"),
    "\n",
    include_str!("complex.egg"),
    "\n",
    include_str!("glm.egg"),
    "\n",
    include_str!("vector_scan.egg"),
    "\n",
    include_str!("spectral.egg")
);

/// Every key that a rewrite in the rule program defines, sorted.
///
/// A guard `:when ((R op arity))` over left-hand variables expands to one key
/// per ground fact of `R` in the program. Any other variable stays `None`.
pub(super) fn catalog() -> Result<Vec<RuleKey>, String> {
    use egglog::ast::{GenericAction, GenericCommand, GenericExpr, GenericFact, Parser};

    let commands = Parser::default()
        .get_program_from_string(Some("pullbacks.egg".into()), PROGRAM)
        .map_err(|e| format!("egglog pullbacks: {e}"))?;
    let mut facts: HashMap<&str, Vec<&[GenericExpr<String, String>]>> = HashMap::new();
    for command in &commands {
        if let GenericCommand::Action(GenericAction::Expr(_, GenericExpr::Call(_, head, args))) =
            command
        {
            facts.entry(head.as_str()).or_default().push(args);
        }
    }
    let literal = |expr: &GenericExpr<String, String>| match expr {
        GenericExpr::Lit(_, Literal::String(value)) => Some(value.clone()),
        GenericExpr::Lit(_, Literal::Int(value)) => Some(value.to_string()),
        _ => None,
    };
    let mut keys = BTreeSet::new();
    for command in &commands {
        let GenericCommand::Rewrite(_, rewrite, _) = command else {
            continue;
        };
        let GenericExpr::Call(_, head, args) = &rewrite.lhs else {
            continue;
        };
        if matches!(&rewrite.rhs, GenericExpr::Call(_, rhs, _) if rhs == "Missing") {
            continue;
        }
        let (catalog, [op, arity, slot]) = (head.as_str(), args.as_slice()) else {
            continue;
        };
        let catalog = match catalog {
            "Pullback" => "Pullback",
            "Pushforward" => "Pushforward",
            _ => continue,
        };
        // Bind each guarded variable to the literals of one matching fact.
        let mut bindings = vec![HashMap::new()];
        for condition in &rewrite.conditions {
            let GenericFact::Fact(GenericExpr::Call(_, relation, pattern)) = condition else {
                continue;
            };
            let ground = facts.get(relation.as_str()).map_or(&[][..], Vec::as_slice);
            bindings = bindings
                .iter()
                .flat_map(|binding: &HashMap<&str, String>| {
                    ground.iter().filter_map(move |fact| {
                        let mut binding = binding.clone();
                        for (pattern, value) in pattern.iter().zip(fact.iter()) {
                            let value = literal(value)?;
                            match pattern {
                                GenericExpr::Var(_, name) => {
                                    if binding.get(name.as_str()).is_some_and(|v| *v != value) {
                                        return None;
                                    }
                                    binding.insert(name.as_str(), value);
                                }
                                _ if literal(pattern) == Some(value) => {}
                                _ => return None,
                            }
                        }
                        Some(binding)
                    })
                })
                .collect();
        }
        let resolve = |binding: &HashMap<&str, String>, expr| {
            literal(expr).or_else(|| match expr {
                GenericExpr::Var(_, name) => binding.get(name.as_str()).cloned(),
                _ => None,
            })
        };
        for binding in &bindings {
            let number = |expr| resolve(binding, expr).and_then(|value| value.parse().ok());
            keys.insert(RuleKey {
                catalog,
                op: resolve(binding, op),
                arity: number(arity),
                slot: number(slot),
            });
        }
    }
    Ok(keys.into_iter().collect())
}

pub(super) fn compile(keys: &BTreeSet<Key<'_>>) -> Result<Vec<Template>, String> {
    let mut program = PROGRAM.to_owned();
    for (catalog, op, arity, slot) in keys {
        program.push_str(&format!("({catalog} {op:?} {arity} {slot})\n"));
    }
    if keys.iter().any(|(_, op, _, _)| {
        op.ends_with(" GLM log density")
            || op.starts_with("rowwise Categorical")
            || matches!(*op, "LKJ log density" | "LKJCholesky log density")
    }) {
        program.push_str("(run-schedule (saturate (run pullbacks)))\n");
    } else {
        program.push_str("(run pullbacks 4)\n");
    }
    for (catalog, op, arity, slot) in keys {
        program.push_str(&format!("(extract ({catalog} {op:?} {arity} {slot}))\n"));
    }
    let outputs = EGraph::default()
        .parse_and_run_program(Some("pullbacks.egg".into()), &program)
        .map_err(|e| format!("egglog pullbacks: {e}"))?;
    let templates: Vec<_> = outputs
        .into_iter()
        .filter_map(|output| match output {
            CommandOutput::ExtractBest(dag, _, root) => Some(Template { dag, root }),
            _ => None,
        })
        .collect();
    if templates.len() != keys.len() {
        return Err("egglog returned an incomplete pullback table".into());
    }
    Ok(templates)
}
