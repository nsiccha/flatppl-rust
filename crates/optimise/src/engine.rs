//! Equality saturation over the projected query, followed by shared-DAG extraction.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use egglog::sort::S;
use egglog::{Core, EGraph, Error, FullState, RawValues, Read, Value, Write};

use crate::boundary::Choice;
use crate::policy::load_program;
use crate::stages::Bounds;
use crate::{Dtype, Profile, RulePolicy, Stage, Target};

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) enum Term {
    Leaf(usize),
    Boolean(bool),
    Integer(i64),
    Real(i64),
    Call(String, Vec<usize>),
}

pub(super) struct Fact {
    pub name: &'static str,
    pub args: Vec<FactArg>,
}

pub(super) enum FactArg {
    Expr(usize),
    Int(i64),
    Bool(bool),
    Str(&'static str),
    Call(&'static str, Vec<FactArg>),
}

/// The extracted root terms. A written term of the same e-class stands for
/// each new term, so the rebuilt node keeps the span of the text it replaces.
pub(super) struct Extraction {
    pub(super) roots: Vec<usize>,
    pub(super) sources: HashMap<usize, usize>,
}

const CONSTRUCTORS: [&str; 8] = ["Leaf", "Boolean", "Integer", "Real", "U", "B", "T", "Q"];
/// Facts declared by the portable lowered catalogue.
const LOWERED_FACTS: [&str; 13] = [
    "log-offset",
    "log-exp-sum",
    "discrete-counts",
    "fixed-trials",
    "fixed-tails",
    "type-id",
    "bool-value",
    "int-value",
    "real-value",
    "real-vector",
    "real-matrix",
    "erasable",
    "data-boundary",
];
const MAX_INPUT_ROWS: usize = 32_768;
const MAX_NEW_ROWS: usize = 16_384;
const MAX_MATCHES: usize = 131_072;
const MAX_ROUNDS: usize = 24;
const MAX_TRIAL_VISITS: usize = 1_000_000;

#[derive(Clone, Copy)]
struct Catalogue {
    profile: Profile,
    /// The portable rules of the lowered stage, on a determinized module.
    lowered: bool,
    glm_only: bool,
    measures: bool,
    predicates_and_reductions: bool,
    fixed_counts: bool,
}

impl Catalogue {
    fn for_query(profile: Profile, stage: Stage, terms: &[Term], facts: &[Fact]) -> Option<Self> {
        let lowered = profile == Profile::Portable && stage == Stage::Lowered;
        let mut glm_only = false;
        if lowered {
            if !facts.iter().any(|f| {
                matches!(
                    f.name,
                    "fixed-trials" | "fixed-tails" | "log-offset" | "log-exp-sum"
                )
            }) && !terms
                .iter()
                .any(|t| crate::lowered::link_candidate(terms, t))
            {
                return None;
            }
        } else if !has_non_glm_candidates(terms, facts, profile) {
            // A GLM starts with a matrix product. A single law rewritten to
            // a fresh regression head cannot identify two written terms and
            // thereby enable a second rewrite in the portable catalogue.
            if !matches!(profile, Profile::Portable | Profile::Stan)
                || !facts.iter().any(|f| f.name == "real-matrix")
                || !terms
                    .iter()
                    .any(|t| matches!(t, Term::Call(op, _) if op == "mul"))
            {
                return None;
            }
            let mut laws = terms.iter().filter(|t| {
                matches!(t, Term::Call(op, _) if matches!(op.as_str(),
                    "broadcast.Normal" | "broadcast.Bernoulli" | "broadcast.Poisson"))
            });
            laws.next()?;
            glm_only = profile == Profile::Portable
                && laws.next().is_none()
                && !terms
                    .iter()
                    .any(|t| matches!(t, Term::Call(op, _) if op.starts_with("regression.")));
        }
        // Measure rules require original constructor fields or scoped scoring
        // witnesses. The predicate/reduction rules introduce no new heads
        // reachable from the remaining catalogues.
        let measures = !lowered
            && facts.iter().any(|fact| {
                (fact.name.starts_with("gaussian-") && !native_site(fact))
                    || fact.name.starts_with("conjugate-")
                    || fact.name.starts_with("measure-")
            });
        let predicates_and_reductions = matches!(profile, Profile::StableHlo { .. })
            && terms.iter().any(|term| {
                matches!(term, Term::Call(name, _) if matches!(name.as_str(),
                    "land" | "lor" | "lxor" | "lnot" | "equal" | "unequal" | "ifelse"
                    | "logsumexp" | "logsumexp.pair" | "special-functions.log_ndtr"))
            });
        Some(Self {
            profile,
            lowered,
            glm_only: glm_only && !measures,
            measures,
            predicates_and_reductions,
            fixed_counts: facts
                .iter()
                .any(|fact| matches!(fact.name, "fixed-poisson-partition" | "fixed-tails")),
        })
    }

    /// The ruleset a query of this catalogue runs. The CPU schedule of
    /// StableHLO holds every rule of its GPU schedule.
    fn schedule(self) -> &'static str {
        if self.glm_only {
            return "glm";
        }
        if self.lowered {
            return "query-portable-lowered";
        }
        match self.profile {
            Profile::Portable => "query-portable",
            Profile::Stan => "query-stan",
            Profile::StableHlo { .. } => "query-cpu",
        }
    }

    fn index(self) -> usize {
        if self.glm_only {
            return 17;
        }
        if self.lowered {
            return 16;
        }
        let first = match self.profile {
            Profile::Portable => 0,
            Profile::Stan => 2,
            Profile::StableHlo { .. } => 4,
        };
        first
            + usize::from(self.measures)
            + 2 * usize::from(self.predicates_and_reductions)
            + 8 * usize::from(self.fixed_counts)
    }
}

thread_local! {
    // Egglog snapshots share their intern pools, so retire the template after
    // a bounded amount of input and derived data have passed through it.
    static CATALOGUES: RefCell<[Option<(EGraph, usize)>; 18]> = const {
        RefCell::new([const { None }; 18])
    };
}

fn catalogue(config: Catalogue, rows: usize, rules: &RulePolicy) -> EGraph {
    if !rules.is_default() {
        return build_catalogue(config, rules);
    }
    CATALOGUES.with_borrow_mut(|catalogues| {
        let cached = &mut catalogues[config.index()];
        if cached
            .as_ref()
            .is_none_or(|(_, used)| used + rows > 4 * MAX_INPUT_ROWS)
        {
            let mut template = build_catalogue(config, rules);
            // Egglog plans each rule's query on its first run and keeps the
            // plan in the graph. Plan them once here, on the empty template,
            // so that no clone plans every rule again.
            let _ = template.step_rules(config.schedule());
            *cached = Some((template, 0));
        }
        let (template, used) = cached.as_mut().expect("initialized rule catalogue");
        *used += rows;
        template.clone()
    })
}

fn build_catalogue(config: Catalogue, rules: &RulePolicy) -> EGraph {
    let mut graph = EGraph::default().with_num_threads(1);
    let mut load = |name: &str, program: &str| {
        load_program(&mut graph, format!("{name}.egg"), program, rules)
            .unwrap_or_else(|error| panic!("invalid embedded egglog catalogue {name}: {error}"));
    };
    load("schema", include_str!("rules/schema.egg"));
    if config.lowered {
        // The lowered stage reads lowered heads only. Source-stage rules
        // would match them too, so they stay out of its catalogue.
        load("links", include_str!("rules/links.egg"));
        load("stable_logs", include_str!("rules/stable_logs.egg"));
        load("fixed_counts", include_str!("rules/fixed_counts.egg"));
        load(
            "lowered-schedule",
            "(unstable-combined-ruleset query-portable-lowered analysis links stable-logs fixed-counts)",
        );
        return graph;
    }
    if config.glm_only {
        load("glm", include_str!("rules/glm.egg"));
        return graph;
    }
    load("portable", include_str!("rules/portable.egg"));
    load("concat", include_str!("rules/concat.egg"));
    load("glm", include_str!("rules/glm.egg"));
    let mut portable =
        String::from("(unstable-combined-ruleset query-portable analysis portable concat glm");
    if config.measures {
        load("gaussian", include_str!("rules/gaussian.egg"));
        load("conjugacy", include_str!("rules/conjugacy.egg"));
        load("measure_algebra", include_str!("rules/measure_algebra.egg"));
        portable.push_str(" gaussian conjugacy measure-algebra");
    }
    portable.push(')');
    load("portable-schedule", &portable);
    match config.profile {
        Profile::Portable => {}
        Profile::Stan => {
            load("stan", include_str!("rules/stan.egg"));
            load(
                "stan-schedule",
                "(unstable-combined-ruleset query-stan query-portable stan)",
            );
        }
        Profile::StableHlo { .. } => {
            load("mathematical", include_str!("rules/mathematical.egg"));
            load("sharing", include_str!("rules/sharing.egg"));
            load("hoisting", include_str!("rules/hoisting.egg"));
            load("stablehlo_links", include_str!("rules/stablehlo_links.egg"));
            load("stable_logs", include_str!("rules/stable_logs.egg"));
            let mut schedule = String::from(
                "(unstable-combined-ruleset query-gpu query-portable mathematical selector-facts sharing stablehlo-links stable-logs",
            );
            if config.predicates_and_reductions {
                load("statistical", include_str!("rules/statistical.egg"));
                load("simplification", include_str!("rules/simplification.egg"));
                schedule.push_str(" statistical simplification");
            }
            if config.fixed_counts {
                load("fixed_counts", include_str!("rules/fixed_counts.egg"));
                schedule.push_str(" fixed-counts");
            }
            schedule.push_str(")\n(unstable-combined-ruleset query-cpu query-gpu hoisting");
            if config.fixed_counts {
                load("fixed_poisson", include_str!("rules/fixed_poisson.egg"));
                schedule.push_str(" fixed-poisson");
            }
            schedule.push(')');
            load("stablehlo-schedule", &schedule);
        }
    }
    graph
}

pub(super) fn optimise(
    terms: &mut Vec<Term>,
    roots: &[usize],
    facts: &[Fact],
    profile: Profile,
    stage: Stage,
    rules: &RulePolicy,
) -> Option<Extraction> {
    if rules.is_all_disabled() || roots.is_empty() || terms.len() + facts.len() > MAX_INPUT_ROWS {
        return None;
    }
    let config = Catalogue::for_query(profile, stage, terms, facts)?;
    optimise_query(terms, roots, facts, config, rules)
        .ok()
        .flatten()
}

/// Run an emitter catalogue over bounded integer facts supplied by the
/// lowering. The caller owns the interpretation of the result relation.
pub(super) fn integer_plan_rows(
    filename: &str,
    program: &str,
    ruleset: &str,
    facts: &[(&str, &[i64])],
    result: &str,
    rules: &RulePolicy,
) -> Option<Vec<Vec<i64>>> {
    if !rules.enables_ruleset(ruleset) || facts.len() > MAX_INPUT_ROWS {
        return None;
    }
    let mut graph = EGraph::default().with_num_threads(1);
    load_program(&mut graph, filename.to_owned(), program, rules)
        .unwrap_or_else(|error| panic!("invalid embedded emitter catalogue {filename}: {error}"));
    graph
        .update(|mut state| {
            for &(relation, values) in facts {
                let key = values
                    .iter()
                    .map(|&value| state.base_to_value(value))
                    .collect();
                state.add(relation, RawValues(key))?;
            }
            Ok(())
        })
        .ok()?;
    let mut matches = 0;
    if !saturate(&mut graph, ruleset, &mut matches).ok()? {
        return None;
    }
    graph
        .read(|state| {
            let mut rows = vec![];
            state.constructor_enodes(result, |row| {
                rows.push(
                    row.children
                        .iter()
                        .map(|&value| state.value_to_base::<i64>(value))
                        .collect(),
                );
            })?;
            Ok::<_, Error>(rows)
        })
        .ok()
}

fn saturate(graph: &mut EGraph, rules: &str, matches: &mut usize) -> Result<bool, Error> {
    let initial_rows = graph.num_tuples();
    if initial_rows > MAX_INPUT_ROWS {
        return Ok(false);
    }
    for _ in 0..MAX_ROUNDS {
        let report = graph.step_rules(rules)?;
        for &count in report.num_matches_per_rule.values() {
            *matches = matches.saturating_add(count);
        }
        if graph.num_tuples() > initial_rows + MAX_NEW_ROWS || *matches > MAX_MATCHES {
            return Ok(false);
        }
        if report.can_stop {
            return Ok(true);
        }
    }
    Ok(false)
}

// A native site has no effect without a separate folding or transport witness.
fn native_site(fact: &Fact) -> bool {
    matches!(
        fact.name,
        "gaussian-native-normal" | "gaussian-native-mvnormal"
    )
}

fn optimise_query(
    terms: &mut Vec<Term>,
    roots: &[usize],
    facts: &[Fact],
    config: Catalogue,
    policy: &RulePolicy,
) -> Result<Option<Extraction>, Error> {
    let mut graph = catalogue(config, terms.len() + facts.len(), policy);
    graph.update(|mut state| {
        let mut values = Vec::with_capacity(terms.len());
        for term in terms.iter() {
            let (name, args) = encode_term(&state, term, &values);
            values.push(state.add(name, RawValues(args))?);
        }
        for fact in facts {
            if config.lowered && !LOWERED_FACTS.contains(&fact.name)
                || !config.measures && native_site(fact)
                || config.glm_only
                    && !matches!(
                        fact.name,
                        "real-matrix" | "shape-real" | "shape-real-vector"
                    )
            {
                continue;
            }
            let args = encode_args(&mut state, &fact.args, &values)?;
            state.add(fact.name, RawValues(args))?;
        }
        Ok(())
    })?;

    // The emitter's GPU fusion can make a full negation and gather cheaper
    // than an independently materialized narrow map. Keep that schedule on GPU.
    let rules = match config.profile {
        Profile::StableHlo {
            target: Target::Gpu,
            ..
        } => "query-gpu",
        _ => config.schedule(),
    };
    let mut matches = 0usize;
    let saturated = saturate(&mut graph, rules, &mut matches);
    if policy.is_default() {
        CATALOGUES.with_borrow_mut(|catalogues| {
            if let Some((_, used)) = &mut catalogues[config.index()] {
                *used = used.saturating_add(matches.min(MAX_MATCHES));
            }
        });
    }
    if !saturated? {
        return Ok(None);
    }
    let choices =
        graph.read(|state| ExecutionDag::read(&state, terms, facts, config, policy.workload))?;
    Ok(choices.and_then(|dag| dag.improve(terms, roots, MAX_TRIAL_VISITS)))
}

fn has_non_glm_candidates(terms: &[Term], facts: &[Fact], profile: Profile) -> bool {
    use FactArg::{Call, Expr, Int};

    let hlo = matches!(profile, Profile::StableHlo { .. });
    let cpu = matches!(
        profile,
        Profile::StableHlo {
            target: Target::Cpu,
            ..
        }
    );
    let stan = matches!(profile, Profile::Stan);
    // A law with a link: the emitter scores it from the link's operand.
    if hlo
        && terms.iter().any(|term| {
            crate::lowered::linked_law(terms, term)
                || crate::lowered::reduced_log_rate_term(terms, term)
        })
    {
        return true;
    }
    let mut singleton_vectors = HashSet::new();
    let mut singleton_matrices = HashSet::new();
    let mut empty_vectors = HashSet::new();
    let mut unit_counts = HashSet::new();
    let mut discardable = HashSet::new();
    for fact in facts {
        match (fact.name, fact.args.as_slice()) {
            (name, _) if name.starts_with("conjugate-") => return true,
            (_, _) if crate::gaussian::has_candidate(fact, terms) => return true,
            (
                "portable-exclusive-transposed-cell"
                | "concat-read"
                | "fixed-singleton-stack"
                | "restacked-matrix",
                _,
            ) => {
                return true;
            }
            ("measure-alias", _) => return true,
            ("gaussian-fixed-cdf", [_, Int(mu), _, Int(x)])
                if x == mu || f64::from_bits(*x as u64).is_infinite() =>
            {
                return true;
            }
            ("exclusive-gather-source" | "composed-selector", _) if hlo => return true,
            ("baked-lookup" | "log-offset" | "log-exp-sum", _) if hlo => return true,
            ("commutable-negation", _) if cpu => return true,
            ("fixed-poisson-partition", _) if cpu => return true,
            ("fixed-tails", _) if hlo => return true,
            ("real-vector", [Expr(id), Int(0)]) => {
                singleton_vectors.insert(*id);
                empty_vectors.insert(*id);
            }
            ("real-vector", [Expr(id), Int(1)]) => {
                singleton_vectors.insert(*id);
            }
            ("real-matrix", [Expr(id), Int(1), Int(1)]) => {
                singleton_matrices.insert(*id);
            }
            ("math-block-shape", [Expr(id), Call("MathDim", dims), _])
                if matches!(dims.as_slice(), [Int(1), Call("MathNil", _)]) =>
            {
                singleton_vectors.insert(*id);
            }
            ("math-int-list", [Expr(id), dims]) if unit_dimensions(dims) => {
                unit_counts.insert(*id);
            }
            ("portable-discardable", [Expr(id)]) => {
                discardable.insert(*id);
            }
            _ => {}
        }
    }
    let op = |id: usize| match &terms[id] {
        Term::Call(name, _) => name.as_str(),
        _ => "",
    };
    let endpoint = |id: usize| match &terms[id] {
        Term::Real(bits) => f64::from_bits(*bits as u64).is_infinite(),
        Term::Call(name, _) => matches!(name.as_str(), "neg" | "ifelse"),
        _ => false,
    };
    let transpose = |name: &str| matches!(name, "transpose" | "adjoint");
    let is_transposed = |id: usize, source: usize| matches!(&terms[id], Term::Call(name, args) if transpose(name) && args == &[source]);
    let boolean = |id: usize| matches!(terms[id], Term::Boolean(_));
    let integer = |id: usize| matches!(terms[id], Term::Integer(_));
    terms.iter().any(|term| {
        let Term::Call(name, args) = term else {
            return false;
        };
        match (name.as_str(), args.as_slice()) {
            ("identity", [_]) => true,
            ("abs" | "broadcast.abs", [x]) => matches!(op(*x), "abs" | "mul" | "pow" | "broadcast.abs" | "broadcast.mul" | "broadcast.pow"),
            ("mul" | "broadcast.mul", [x,y]) if *x == *y && matches!(op(*x), "abs" | "broadcast.abs") => true,
            ("pow" | "broadcast.pow", [x,k]) => (matches!(op(*x), "abs" | "broadcast.abs") && matches!(terms[*k], Term::Integer(2)))
                || (hlo && (op(*k) == "sub" || matches!(terms[*k], Term::Integer(1))
                    || matches!(terms[*k], Term::Real(bits) if bits == 1.0f64.to_bits() as i64))),
            ("broadcast.mul", [x, y]) if hlo => op(*x) == "fill" || op(*y) == "fill",
            ("lengthof", [x]) => op(*x) == "vector" || discardable.contains(x),
            ("logdensityof" | "densityof" | "totalmass", [m, ..]) => {
                op(*m) == "normalize" || matches!(&terms[*m], Term::Call(head, args)
                    if head == "truncate" && args.first().is_some_and(|&base| op(base) == "truncate"))
            }
            ("add" | "broadcast.add", [x, y]) if hlo && matches!(op(*x), "scatter" | "scatter0") => {
                op(*x) == op(*y) && children(&terms[*x]).get(1..) == children(&terms[*y]).get(1..)
            }
            ("reverse", [x]) => op(*x) == "reverse" || singleton_vectors.contains(x),
            ("lnot", [x]) => op(*x) == "lnot" || boolean(*x),
            ("transpose" | "adjoint", [x]) => {
                transpose(op(*x))
                    || (hlo && (matches!(op(*x), "rowstack" | "colstack" | "addaxes" | "diagmat")
                        || singleton_matrices.contains(x)))
            }
            ("get" | "get0", [x, k]) => {
                integer(*k) && (matches!(op(*x), "reverse" | "vector") || (hlo && op(*x) == "fill"))
            }
            ("land" | "lor" | "lxor" | "equal" | "unequal", [x, y]) => {
                boolean(*x) || boolean(*y)
                    || (hlo && (*x == *y || related_predicates(terms, *x, *y)))
                    || (matches!(name.as_str(), "land" | "lor") && (
                        matches!(&terms[*x], Term::Call(op, args) if op == "lnot" && args == &[*y])
                        || matches!(&terms[*y], Term::Call(op, args) if op == "lnot" && args == &[*x])
                        || (comparison(op(*x)) && comparison(op(*y)) && related_predicates(terms, *x, *y))
                    ))
            }
            ("ifelse", [c, a, b]) => a == b || boolean(*c) || (boolean(*a) && boolean(*b)),
            ("mul", [x, y]) if hlo || stan => is_transposed(*x, *y) || is_transposed(*y, *x),
            _ if !hlo => false,
            ("tile", [_, counts]) => matches!(terms[*counts], Term::Integer(1)) || unit_counts.contains(counts),
            ("addaxes", [x, left, right]) => {
                op(*x) == "addaxes" || (matches!(terms[*left], Term::Integer(0)) && matches!(terms[*right], Term::Integer(0)))
            }
            ("joinblocks", [x]) => op(*x) == "splitblocks",
            ("splitblocks", [x, _]) => op(*x) == "joinblocks",
            ("row_gram" | "col_gram", [x]) => transpose(op(*x)),
            ("sum", [x]) => op(*x) == "diag",
            ("special-functions.log_ndtr", [x]) => endpoint(*x),
            ("logsumexp" | "logsumexp.pair", [x]) => match &terms[*x] {
                Term::Call(head, items) if head == "vector" => items.iter().any(|&id| endpoint(id)),
                _ => empty_vectors.contains(x),
            },
            _ => false,
        }
    })
}

fn unit_dimensions(mut dims: &FactArg) -> bool {
    loop {
        match dims {
            FactArg::Call("MathNil", _) => return true,
            FactArg::Call("MathDim", args) => match args.as_slice() {
                [FactArg::Int(1), tail] => dims = tail,
                _ => return false,
            },
            _ => return false,
        }
    }
}

fn ordered(op: &str) -> bool {
    matches!(op, "lt" | "le" | "gt" | "ge")
}

fn comparison(op: &str) -> bool {
    ordered(op) || matches!(op, "equal" | "unequal")
}

fn related_predicates(terms: &[Term], x: usize, y: usize) -> bool {
    let (Term::Call(left, a), Term::Call(right, b)) = (&terms[x], &terms[y]) else {
        return [&terms[x], &terms[y]].iter().any(|term| {
            matches!(term, Term::Call(op, _) if matches!(op.as_str(), "lnot" | "land" | "lor"))
        });
    };
    let compound = |op: &str| matches!(op, "lnot" | "land" | "lor");
    if compound(left) || compound(right) {
        return true;
    }
    let finiteness = |op: &str| matches!(op, "isfinite" | "isinf" | "isnan");
    let bound = |x: usize| matches!(terms[x], Term::Integer(_));
    match (a.as_slice(), b.as_slice()) {
        ([p], [q]) => p == q && finiteness(left) && finiteness(right),
        ([a, b], [c, d]) if comparison(left) && comparison(right) => {
            (a == c && b == d)
                || (a == d && b == c)
                || ((ordered(left) || ordered(right))
                    && ((a == c && bound(*b) && bound(*d))
                        || (a == d && bound(*b) && bound(*c))
                        || (b == c && bound(*a) && bound(*d))
                        || (b == d && bound(*a) && bound(*c))))
        }
        _ => false,
    }
}

fn encode_term<'a, 'db: 'a>(
    state: &impl Core<'a, 'db>,
    term: &Term,
    values: &[Value],
) -> (&'static str, Vec<Value>) {
    match term {
        Term::Leaf(id) => ("Leaf", vec![state.base_to_value(*id as i64)]),
        Term::Boolean(value) => ("Boolean", vec![state.base_to_value(*value)]),
        Term::Integer(value) => ("Integer", vec![state.base_to_value(*value)]),
        Term::Real(bits) => ("Real", vec![state.base_to_value(*bits)]),
        Term::Call(name, args) => {
            let mut key = Vec::with_capacity(args.len() + 1);
            key.push(state.base_to_value(S::new(name.clone())));
            key.extend(args.iter().map(|&arg| values[arg]));
            (CONSTRUCTORS[3 + args.len()], key)
        }
    }
}

fn encode_args(
    state: &mut FullState<'_, '_>,
    args: &[FactArg],
    values: &[Value],
) -> Result<Vec<Value>, Error> {
    args.iter()
        .map(|arg| match arg {
            FactArg::Expr(id) => Ok(values[*id]),
            FactArg::Int(value) => Ok(state.base_to_value(*value)),
            FactArg::Bool(value) => Ok(state.base_to_value(*value)),
            FactArg::Str(value) => Ok(state.base_to_value(S::new((*value).into()))),
            FactArg::Call(name, args) => {
                let args = encode_args(state, args, values)?;
                state.add(name, RawValues(args))
            }
        })
        .collect()
}

fn decode_term<'a, 'db: 'a>(
    state: &impl Read<'a, 'db>,
    constructor: usize,
    args: &[Value],
    classes: &HashMap<Value, usize>,
) -> Option<Term> {
    let term = match constructor {
        0 => Term::Leaf(state.value_to_base::<i64>(args[0]) as usize),
        1 => Term::Boolean(state.value_to_base(args[0])),
        2 => Term::Integer(state.value_to_base(args[0])),
        3 => Term::Real(state.value_to_base(args[0])),
        _ => Term::Call(
            state.value_to_base::<S>(args[0]).into_inner(),
            args[1..]
                .iter()
                .map(|x| classes.get(x).copied())
                .collect::<Option<_>>()?,
        ),
    };
    Some(term)
}

/// Model repeated evaluation independently of the memory available to
/// hold precomputed values. Use the minimum reuse of a repeated query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Workload {
    setup_weight: u64,
    pub(super) evaluations: u64,
    pub(super) storage_bytes: u64,
}

impl Workload {
    fn cost(self, work: u64, fixed: bool) -> u128 {
        let count = if fixed {
            self.setup_weight
        } else {
            self.evaluations
        };
        u128::from(work) * u128::from(count)
    }
}

pub(super) const REPEATED_QUERY: Workload = Workload {
    setup_weight: 1,
    evaluations: 2,
    storage_bytes: 256 * 1024 * 1024,
};

struct Stages {
    workload: Workload,
    /// One actual enode per fixed class. An absent witness means live.
    witness: Vec<usize>,
    /// Only newly tabulated values consume the extra storage budget.
    table_bytes: Vec<u64>,
}

/// Each e-class owns its alternatives. For projected originals, `original`
/// records the exact alternative for each term, including shared structure.
struct ExecutionDag {
    choices: Vec<Vec<Term>>,
    costs: Vec<Vec<u64>>,
    stages: Option<Stages>,
    original: Vec<(usize, usize)>,
}

impl ExecutionDag {
    fn read<'a, 'db: 'a>(
        state: &impl Read<'a, 'db>,
        terms: &[Term],
        facts: &[Fact],
        config: Catalogue,
        workload: Workload,
    ) -> Result<Option<Self>, Error> {
        let mut original_values = Vec::with_capacity(terms.len());
        for term in terms {
            let (name, key) = encode_term(state, term, &original_values);
            let Some(value) = state.eclass_of(name, RawValues(key))? else {
                return Ok(None);
            };
            original_values.push(value);
        }
        let mut rows = Vec::new();
        for (constructor, name) in CONSTRUCTORS.iter().enumerate() {
            state.constructor_enodes(name, |row| {
                if !row.subsumed {
                    rows.push((row.eclass, constructor, row.children.to_vec()));
                }
            })?;
        }
        // Keep original classes in projection order. Give newly created
        // classes IDs in structural order, independent of egglog's interned
        // values and of which other models previously used the template.
        let mut classes = HashMap::new();
        for &value in &original_values {
            let next = classes.len();
            classes.entry(value).or_insert(next);
        }
        let mut pending: Vec<_> = rows
            .iter()
            .filter(|(id, _, _)| !classes.contains_key(id))
            .collect();
        while !pending.is_empty() {
            let mut ready = Vec::new();
            for &&(id, constructor, ref args) in &pending {
                if let Some(term) = decode_term(state, constructor, args, &classes) {
                    ready.push((term, id));
                }
            }
            if ready.is_empty() {
                return Ok(None);
            }
            ready.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
            for (_, id) in ready {
                let next = classes.len();
                classes.entry(id).or_insert(next);
            }
            pending.retain(|(id, _, _)| !classes.contains_key(id));
        }
        let mut choices = vec![Vec::new(); classes.len()];
        for (class, constructor, args) in rows {
            let Some(term) = decode_term(state, constructor, &args, &classes) else {
                return Ok(None);
            };
            choices[classes[&class]].push(term);
        }
        if choices.iter().all(|row| row.len() < 2) {
            return Ok(None);
        }
        for row in &mut choices {
            row.sort_unstable();
            row.dedup();
        }
        let mut original: Vec<(usize, usize)> = Vec::with_capacity(terms.len());
        for (term, value) in terms.iter().zip(original_values) {
            let class = classes[&value];
            let projected = match term {
                Term::Call(name, args) => Term::Call(
                    name.clone(),
                    args.iter().map(|&arg| original[arg].0).collect(),
                ),
                _ => term.clone(),
            };
            let Ok(choice) = choices[class].binary_search(&projected) else {
                return Ok(None);
            };
            original.push((class, choice));
        }
        let costs = CostModel::read(state, &classes, config)?;
        let unstable: HashSet<_> = facts
            .iter()
            .filter_map(|fact| match (fact.name, fact.args.as_slice()) {
                ("log-offset" | "log-exp-sum", [FactArg::Expr(id), ..]) => Some(original[*id]),
                _ => None,
            })
            .collect();
        let mut lookups = HashSet::new();
        let mut literals = HashMap::new();
        if matches!(config.profile, Profile::StableHlo { .. }) {
            for fact in facts {
                use FactArg::{Expr, Int};
                match (fact.name, fact.args.as_slice()) {
                    ("baked-lookup", [Expr(read), _]) => {
                        lookups.insert(original[*read]);
                    }
                    ("table-range", [Expr(id), Int(a), Int(b)]) => {
                        literals.insert(
                            original[*id],
                            Bounds(f64::from_bits(*a as u64), f64::from_bits(*b as u64)),
                        );
                    }
                    _ => {}
                }
            }
        }
        let mut written = vec![Vec::new(); choices.len()];
        for &(class, choice) in &original {
            written[class].push(choice);
        }
        let prices = choices
            .iter()
            .enumerate()
            .map(|(class, row)| {
                row.iter()
                    .enumerate()
                    .map(|(choice, term)| {
                        let extra = config.profile.extra_cost(Choice {
                            head: match term {
                                Term::Call(head, _) => Some(head.as_str()),
                                _ => None,
                            },
                            data_boundary: costs.data_boundary[class],
                            written: written[class].contains(&choice),
                            linked_law: costs.linked[class]
                                && (unstable.contains(&(class, choice))
                                    || matches!(term, Term::Call(head, _)
                                    if crate::lowered::unstable_head(head))),
                        });
                        let work = if !lookups.is_empty()
                            && (lookups.contains(&(class, choice))
                                || matches!(term,Term::Call(op,_) if op.starts_with("table.")))
                        {
                            costs.elements[class]
                        } else {
                            costs.cost(class, term)
                        };
                        work.saturating_add(extra)
                    })
                    .collect()
            })
            .collect();
        let mut dag = Self {
            choices,
            costs: prices,
            stages: None,
            original,
        };
        // Outside tabulation, a rewrite may reveal a literal or vector
        // alternative in an otherwise live class (e.g. a select arm).
        if let Profile::StableHlo { dtype, .. } = config.profile
            && (!lookups.is_empty()
                || dag.choices.iter().any(|row| {
                    row.len() > 1
                        && row.iter().any(|t| {
                            matches!(t, Term::Real(_))
                                || matches!(t,Term::Call(head,_) if head=="vector")
                        })
                }))
        {
            dag.analyse(dtype, &costs.elements, &literals, workload);
        }
        Ok(Some(dag))
    }

    /// The same child-first queue used for runtime extraction computes
    /// fixed alternatives. Neither a cyclic equality nor a live input can
    /// supply its own proof. Retain the winning choices for reconstruction.
    fn analyse(
        &mut self,
        dtype: Dtype,
        elements: &[u64],
        literals: &HashMap<(usize, usize), Bounds>,
        workload: Workload,
    ) {
        let mut bounds = vec![None; self.choices.len()];
        let witness = self.tree_choices(self.costs.clone(), |class, choice| {
            let term = &self.choices[class][choice];
            let value = match term {
                Term::Leaf(_) => literals.get(&(class, choice)).copied(),
                _ => Bounds::of(term, &bounds, elements, elements[class], dtype),
            };
            bounds[class] = value;
            value.is_some()
        });
        let bytes = if dtype == Dtype::F32 { 4 } else { 8 };
        let table_bytes = self
            .choices
            .iter()
            .enumerate()
            .map(|(class, row)| {
                if row
                    .iter()
                    .any(|term| matches!(term,Term::Call(op,_) if op.starts_with("table.")))
                {
                    elements[class].saturating_mul(bytes)
                } else {
                    0
                }
            })
            .collect();
        self.stages = Some(Stages {
            workload,
            witness,
            table_bytes,
        });
    }

    fn improve(
        &self,
        terms: &mut Vec<Term>,
        roots: &[usize],
        mut budget: usize,
    ) -> Option<Extraction> {
        let original_cost = self.original_cost(terms, roots);
        let roots: Vec<_> = roots.iter().map(|&id| self.original[id].0).collect();
        let cheapest = self.cheapest_tree_choices();

        // A size-biased tree extraction can duplicate valuable shared work.
        // Start both from that plan and from the first original term in each
        // class, and try alternative representatives against the whole DAG.
        let mut original = cheapest.clone();
        let mut has_original = vec![false; original.len()];
        for &(class, choice) in &self.original {
            if !has_original[class] {
                original[class] = choice;
                has_original[class] = true;
            }
        }
        let mut best = original_cost;
        let mut result = None;
        let same_seed = original == cheapest;
        for mut selected in [cheapest, original] {
            let Some((mut cost, mut order)) = self.plan(&selected, &roots) else {
                continue;
            };
            let mut has_alternative = false;
            // Visit only live classes. The next pass explores alternatives in
            // classes made live by a previous change.
            'search: loop {
                let mut improved = false;
                for class in order.clone() {
                    let initial = selected[class];
                    for (next, term) in self.choices[class].iter().enumerate() {
                        // Costs are nonnegative. Keep equality possible here
                        // so the original seed can still win a whole-plan tie.
                        if next == initial
                            || u128::from(self.costs[class][next]) > cost
                            || children(term).contains(&class)
                        {
                            continue;
                        }
                        has_alternative = true;
                        // Keep the last finite plan and still consider the other seed.
                        let Some(remaining) = budget.checked_sub(self.choices.len()) else {
                            break 'search;
                        };
                        budget = remaining;
                        let previous = std::mem::replace(&mut selected[class], next);
                        if let Some((trial_cost, trial_order)) = self.plan(&selected, &roots)
                            && trial_cost < cost
                        {
                            cost = trial_cost;
                            order = trial_order;
                            improved = true;
                        } else {
                            selected[class] = previous;
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
            // Prefer the original seed on ties, but require a strict saving.
            if cost < original_cost && cost <= best {
                best = cost;
                result = Some((selected, order));
            }
            // A different DAG of equal or lower cost must differ at a live class.
            if same_seed || !has_alternative {
                break;
            }
        }
        let (selected, order) = result?;
        // Projection interns terms child first. Reuse an existing ID exactly
        // when both the choice and its original operands survive.
        let mut written = vec![None; self.choices.len()];
        let mut ids = vec![usize::MAX; self.choices.len()];
        for (id, &(class, choice)) in self.original.iter().enumerate() {
            written[class].get_or_insert(id);
            if selected[class] == choice
                && children(&terms[id])
                    .iter()
                    .all(|&arg| ids[self.original[arg].0] == arg)
            {
                ids[class] = id;
            }
        }
        let mut sources = HashMap::new();
        for class in order {
            if ids[class] != usize::MAX {
                continue;
            }
            let term = match &self.choices[class][selected[class]] {
                Term::Call(name, args) => {
                    // A joint call exposes a computation internal to its lowering
                    // as its last child. Price that child once across roots, but
                    // only rebuild it when another consumer actually reads it.
                    let (name, args) = match name.strip_prefix("joint.") {
                        Some(head) => (head, args.split_last()?.1),
                        None => (name.as_str(), args.as_slice()),
                    };
                    Term::Call(name.into(), args.iter().map(|&arg| ids[arg]).collect())
                }
                term => term.clone(),
            };
            ids[class] = terms.len();
            terms.push(term);
            if let Some(source) = written[class] {
                sources.insert(ids[class], source);
            }
        }
        Some(Extraction {
            roots: roots.into_iter().map(|class| ids[class]).collect(),
            sources,
        })
    }

    fn original_cost(&self, terms: &[Term], roots: &[usize]) -> u128 {
        let mut seen = vec![0; terms.len()];
        let mut pending = roots.to_vec();
        let mut cost = 0u128;
        while let Some(id) = pending.pop() {
            if std::mem::replace(&mut seen[id], 1) != 0 {
                continue;
            }
            if self.stages.is_none() {
                let (class, choice) = self.original[id];
                cost += u128::from(self.costs[class][choice]);
            }
            pending.extend(children(&terms[id]));
        }
        let Some(stages) = &self.stages else {
            return cost;
        };
        // Written terms are numbered child first.
        for (id, &(class, choice)) in self.original.iter().enumerate() {
            if seen[id] == 0 {
                continue;
            }
            if stages.witness[class] == choice && children(&terms[id]).iter().all(|&x| seen[x] == 2)
            {
                seen[id] = 2;
            }
            let work = stages
                .workload
                .cost(self.costs[class][choice], seen[id] == 2);
            cost = cost.saturating_add(work);
        }
        cost
    }

    /// Choose an acyclic seed plan by additive tree cost, finalizing a choice
    /// only once all its child classes have been finalized. Real sharing is
    /// measured later and can change which choices survive.
    fn cheapest_tree_choices(&self) -> Vec<usize> {
        let mut costs = self.costs.clone();
        if let Some(stages) = &self.stages {
            // Explore sharing even if no individual read pays for setup.
            for (class, &bytes) in stages.table_bytes.iter().enumerate() {
                if bytes > 0 && stages.witness[class] != usize::MAX {
                    costs[class][stages.witness[class]] = 0;
                }
            }
        }
        let mut seed = self.tree_choices(costs, |class, choice| {
            self.stages.as_ref().is_none_or(|s| {
                s.table_bytes[class] == 0
                    || (s.table_bytes[class] <= s.workload.storage_bytes
                        && s.witness[class] == choice)
            })
        });
        if let Some(stages) = &self.stages {
            for (selected, &witness) in seed.iter_mut().zip(&stages.witness) {
                if witness != usize::MAX {
                    *selected = witness;
                }
            }
        }
        seed
    }

    fn tree_choices(
        &self,
        mut costs: Vec<Vec<u64>>,
        mut accept: impl FnMut(usize, usize) -> bool,
    ) -> Vec<usize> {
        let mut parents = vec![Vec::new(); self.choices.len()];
        let mut remaining = vec![Vec::new(); self.choices.len()];
        let mut ready = BinaryHeap::new();
        for (class, row) in self.choices.iter().enumerate() {
            for (choice, term) in row.iter().enumerate() {
                let args = children(term);
                remaining[class].push(args.len());
                if args.is_empty() {
                    ready.push(Reverse((costs[class][choice], class, choice)));
                }
                for &arg in args {
                    parents[arg].push((class, choice));
                }
            }
        }
        let mut selected = vec![usize::MAX; self.choices.len()];
        while let Some(Reverse((cost, class, choice))) = ready.pop() {
            if selected[class] != usize::MAX || !accept(class, choice) {
                continue;
            }
            selected[class] = choice;
            for &(parent, alternative) in &parents[class] {
                let remaining = &mut remaining[parent][alternative];
                *remaining -= 1;
                let total = &mut costs[parent][alternative];
                *total = total.saturating_add(cost);
                if *remaining == 0 && selected[parent] == usize::MAX {
                    ready.push(Reverse((*total, parent, alternative)));
                }
            }
        }
        selected
    }

    /// Return the cost of the union of cones, and its child-first order.
    /// Terms such as `reverse(reverse(x))` can introduce cyclic e-classes,
    /// so a trial representative must first yield an acyclic query plan.
    fn plan(&self, selected: &[usize], roots: &[usize]) -> Option<(u128, Vec<usize>)> {
        #[derive(Clone, Copy, PartialEq)]
        enum Visit {
            Unseen,
            Visiting,
            Live,
            Fixed,
        }
        let mut seen = vec![Visit::Unseen; selected.len()];
        let mut stack: Vec<_> = roots.iter().map(|&root| (root, false)).collect();
        let mut order = Vec::new();
        let mut cost = 0u128;
        let mut storage = 0u64;
        while let Some((class, finish)) = stack.pop() {
            if finish {
                let choice = selected[class];
                let work = self.costs[class][choice];
                seen[class] = Visit::Live;
                if let Some(stages) = &self.stages {
                    let bytes = stages.table_bytes[class];
                    if stages.witness[class] == choice
                        && children(&self.choices[class][choice])
                            .iter()
                            .all(|&x| seen[x] == Visit::Fixed)
                    {
                        seen[class] = Visit::Fixed;
                        storage = storage.checked_add(bytes)?;
                        if storage > stages.workload.storage_bytes {
                            return None;
                        }
                    } else if bytes != 0 {
                        // Synthetic tables must actually use their witness.
                        return None;
                    }
                    cost = cost
                        .saturating_add(stages.workload.cost(work, seen[class] == Visit::Fixed));
                } else {
                    cost += u128::from(work);
                }
                order.push(class);
                continue;
            }
            match seen[class] {
                Visit::Live | Visit::Fixed => continue,
                Visit::Visiting => return None,
                Visit::Unseen => seen[class] = Visit::Visiting,
            }
            let row = selected[class];
            let term = self.choices[class].get(row)?;
            stack.push((class, true));
            stack.extend(children(term).iter().rev().map(|&arg| (arg, false)));
        }
        Some((cost, order))
    }
}

fn children(term: &Term) -> &[usize] {
    match term {
        Term::Call(_, args) => args,
        _ => &[],
    }
}

struct CostModel {
    /// A named broadcast moves every lane of its result.
    lanes: bool,
    /// The class holds a law whose link parameter a rule scored from its operand.
    linked: Vec<bool>,
    data_boundary: Vec<bool>,
    elements: Vec<u64>,
    selectors: Vec<u64>,
    measure_work: Vec<u64>,
    folded_native: Vec<bool>,
    removed_transports: HashSet<usize>,
    poisson_rows: Vec<u64>,
    element_bytes: u64,
}

impl CostModel {
    fn read<'a, 'db: 'a>(
        state: &impl Read<'a, 'db>,
        classes: &HashMap<Value, usize>,
        config: Catalogue,
    ) -> Result<Self, Error> {
        let mut elements = vec![1; classes.len()];
        let mut selectors = vec![0; classes.len()];
        let mut measure_work = vec![0; classes.len()];
        let mut folded_native = vec![false; classes.len()];
        let mut removed_transports = HashSet::new();
        let mut poisson_rows = vec![];
        let mut data_boundary = vec![false; classes.len()];
        state.constructor_enodes("data-boundary", |row| {
            if let Some(&class) = classes.get(&row.children[0]) {
                data_boundary[class] = true;
            }
        })?;
        let mut linked = vec![false; classes.len()];
        // Both link rule files declare the relation.
        if config.lowered || matches!(config.profile, Profile::StableHlo { .. }) {
            state.constructor_enodes("linked-law", |row| {
                if let Some(&class) = classes.get(&row.children[0]) {
                    linked[class] = true;
                }
            })?;
        }
        if config.measures {
            state.constructor_enodes("gaussian-folded-native", |row| {
                if let Some(&class) = classes.get(&row.children[0]) {
                    folded_native[class] = true;
                }
            })?;
            state.constructor_enodes("gaussian-removed-unit-transport", |row| {
                if let Ok(site) = usize::try_from(state.value_to_base::<i64>(row.children[1])) {
                    removed_transports.insert(site);
                }
            })?;
            for name in ["conjugate-original-measure", "measure-observation-work"] {
                state.constructor_enodes(name, |row| {
                    if let Some(&class) = classes.get(&row.children[0]) {
                        let work = state.value_to_base::<i64>(row.children[1]).max(0) as u64;
                        measure_work[class] = measure_work[class].max(work);
                    }
                })?;
            }
        }
        // The emitter uses the integer width corresponding to the real dtype
        // for selector constants and indexing. The lowered stage counts lanes.
        let element_bytes = match config.profile {
            Profile::StableHlo {
                dtype: Dtype::F32, ..
            } => 4,
            Profile::StableHlo {
                dtype: Dtype::F64, ..
            } => 8,
            Profile::Portable if config.lowered => 1,
            Profile::Portable | Profile::Stan => {
                return Ok(Self {
                    lanes: false,
                    linked,
                    data_boundary,
                    elements,
                    selectors,
                    measure_work,
                    folded_native,
                    removed_transports,
                    poisson_rows,
                    element_bytes: 0,
                });
            }
        };
        let shapes: &[&str] = if config.lowered {
            &["real-vector", "real-matrix"]
        } else {
            &["real-vector", "math-real-row", "real-matrix"]
        };
        for &name in shapes {
            state.constructor_enodes(name, |row| {
                if let Some(&class) = classes.get(&row.children[0]) {
                    let size = row.children[1..].iter().fold(1u64, |size, &dim| {
                        size.saturating_mul(state.value_to_base::<i64>(dim).max(0) as u64)
                    });
                    elements[class] = elements[class].max(size);
                }
            })?;
        }
        if config.lowered {
            return Ok(Self {
                lanes: true,
                linked,
                data_boundary,
                elements,
                selectors,
                measure_work,
                folded_native,
                removed_transports,
                poisson_rows,
                element_bytes,
            });
        }
        state.constructor_enodes("lookup-lanes", |row| {
            if let Some(&class) = classes.get(&row.children[0]) {
                let lanes = state.value_to_base::<i64>(row.children[1]).max(1) as u64;
                elements[class] = elements[class].saturating_mul(lanes);
            }
        })?;
        state.constructor_enodes("fixed-selector", |row| {
            if let Some(&class) = classes.get(&row.children[1]) {
                let width = state.value_to_base::<i64>(row.children[2]);
                selectors[class] = selectors[class].max(width.max(0) as u64);
            }
        })?;
        if config.fixed_counts {
            poisson_rows.resize(classes.len(), 0);
            state.constructor_enodes("fixed-poisson-partition", |row| {
                for (child, width) in [(0, 3), (2, 4)] {
                    if let Some(&class) = classes.get(&row.children[child]) {
                        let lanes = state.value_to_base::<i64>(row.children[width]).max(0) as u64;
                        poisson_rows[class] = poisson_rows[class].max(lanes);
                    }
                }
            })?;
        }
        Ok(Self {
            lanes: false,
            linked,
            data_boundary,
            elements,
            selectors,
            measure_work,
            folded_native,
            removed_transports,
            poisson_rows,
            element_bytes,
        })
    }

    fn cost(&self, class: usize, term: &Term) -> u64 {
        let selector_bytes = self.selectors[class].saturating_mul(self.element_bytes);
        let moving = |lanes: u64, streams: u64| lanes.saturating_mul(streams * self.element_bytes);
        let work = match term {
            Term::Call(op, args) => match (op.as_str(), args.as_slice()) {
                ("get" | "get0", [_, selector]) if self.selectors[*selector] > 0 => {
                    // Read values and selectors, write selected values.
                    moving(self.selectors[*selector], 3)
                }
                ("get" | "get0", _) => moving(self.elements[class], 2),
                ("neg" | "reverse" | "transpose" | "adjoint" | "colstack", _) => {
                    moving(self.elements[class], 2)
                }
                ("logsumexp" | "logsumexp.pair", [x]) => moving(self.elements[*x], 2),
                ("sum" | "poisson.grouped-score", [.., plan]) if !self.poisson_rows.is_empty() => {
                    // Account for both the opaque native lanes and the hidden
                    // compact plan, including constants and reverse gathers.
                    moving(self.poisson_rows[*plan], 6)
                }
                // A named measure can be shared while each observation still
                // evaluates its marginal likelihood or restriction predicates.
                ("logdensityof" | "densityof" | "totalmass", [measure, ..]) => {
                    self.measure_work[*measure]
                }
                (op, _) if self.lanes && op.starts_with("broadcast.") => {
                    moving(self.elements[class], 1)
                }
                _ => 0,
            }
            .saturating_add(1),
            Term::Leaf(site) if self.removed_transports.contains(site) => 2,
            Term::Leaf(_) if self.folded_native[class] => 1,
            _ => 0,
        };
        work.saturating_add(selector_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_glm_can_make_two_written_branches_equal() {
        use crate::types::fact;
        use FactArg::Int;

        let mut terms = vec![
            Term::Leaf(0),
            Term::Leaf(1),
            Term::Leaf(2),
            Term::Call("mul".into(), vec![0, 1]),
            Term::Call("broadcast.Normal".into(), vec![3, 2]),
            Term::Real(0),
            Term::Call("regression.NormalGLM".into(), vec![0, 5, 1, 2]),
            Term::Leaf(7),
            Term::Call("ifelse".into(), vec![7, 4, 6]),
        ];
        let facts = [
            fact("real-matrix", 0, [Int(3), Int(2)]),
            fact("shape-real-vector", 1, [Int(2)]),
            fact("shape-real", 2, []),
            fact("shape-real-vector", 3, [Int(3)]),
            fact("type-id", 4, [Int(1)]),
            fact("bool-value", 7, []),
            fact("portable-discardable", 7, []),
            fact("type-id", 8, [Int(1)]),
        ];
        let result = optimise(
            &mut terms,
            &[8],
            &facts,
            Profile::Portable,
            Stage::Source,
            &RulePolicy::default(),
        )
        .expect("the GLM exposes identical branches");
        assert_eq!(result.roots, [6]);
    }

    #[test]
    fn a_four_operand_term_survives_extraction() {
        let mut terms = vec![
            Term::Leaf(0),
            Term::Leaf(1),
            Term::Leaf(2),
            Term::Leaf(3),
            Term::Call("four".into(), vec![0, 1, 2, 3]),
            Term::Call("identity".into(), vec![4]),
            Term::Call("outer".into(), vec![5]),
        ];
        let ty = |id| Fact {
            name: "type-id",
            args: vec![FactArg::Expr(id), FactArg::Int(1)],
        };
        let rules = RulePolicy::default();
        let extraction = optimise(
            &mut terms,
            &[5, 6],
            &[ty(4), ty(5)],
            Profile::Portable,
            Stage::Source,
            &rules,
        )
        .expect("identity removed");
        assert_eq!(extraction.roots[0], 4);
        assert_eq!(terms[4], Term::Call("four".into(), vec![0, 1, 2, 3]));
        assert_eq!(
            terms[extraction.roots[1]],
            Term::Call("outer".into(), vec![4])
        );
    }

    #[test]
    fn invalid_query_facts_retain_the_original() {
        let original = vec![Term::Leaf(0), Term::Call("identity".into(), vec![0])];
        let mut terms = original.clone();
        let invalid = Fact {
            name: "type-id",
            args: vec![FactArg::Expr(0)],
        };
        let rules = RulePolicy::default();
        assert!(
            optimise(
                &mut terms,
                &[1],
                &[invalid],
                Profile::Portable,
                Stage::Source,
                &rules
            )
            .is_none()
        );
        assert_eq!(terms, original);
    }

    #[test]
    fn setup_and_runtime_have_independent_work_and_storage_limits() {
        let mut terms = vec![
            Term::Leaf(0),
            Term::Leaf(1),
            Term::Call("get".into(), vec![0, 1]),
            Term::Call("broadcast.log".into(), vec![2]),
            Term::Call("table.log".into(), vec![0]),
        ];
        let mut dag = ExecutionDag {
            choices: terms.iter().cloned().map(|term| vec![term]).collect(),
            costs: vec![vec![0], vec![0], vec![1], vec![3, 1], vec![4]],
            stages: None,
            original: (0..terms.len()).map(|i| (i, 0)).collect(),
        };
        dag.choices[3].push(Term::Call("get".into(), vec![4, 1]));
        let literals = HashMap::from([((0, 0), Bounds(0.5, 1.0))]);
        for (setup_weight, evaluations, storage_bytes, dtype, wins) in [
            (1, 1, 16, Dtype::F32, false),
            (2, 2, 16, Dtype::F32, false),
            (1, 2, 16, Dtype::F32, true),
            (1, 2, 15, Dtype::F32, false),
            (1, 2, 16, Dtype::F64, false),
            (1, 2, 32, Dtype::F64, true),
        ] {
            dag.analyse(
                dtype,
                &[4, 3, 3, 3, 4],
                &literals,
                Workload {
                    setup_weight,
                    evaluations,
                    storage_bytes,
                },
            );
            assert_eq!(
                dag.improve(&mut terms.clone(), &[3], MAX_TRIAL_VISITS)
                    .is_some(),
                wins
            );
        }
        // The second root shares the table and must fit the exact budget.
        assert_eq!(dag.plan(&[0, 0, 0, 1, 0], &[3, 4]).unwrap().0, 6);
        // A live alternative of the certified table, or a cycle without
        // a fixed seed, cannot justify precomputation.
        dag.choices[0].push(Term::Leaf(2));
        dag.costs[0].push(0);
        assert!(dag.plan(&[1, 0, 0, 1, 0], &[3]).is_none());
        dag.choices[0].push(Term::Call("neg".into(), vec![0]));
        dag.costs[0].push(0);
        dag.analyse(
            Dtype::F32,
            &[4, 3, 3, 3, 4],
            &HashMap::new(),
            REPEATED_QUERY,
        );
        assert!(dag.improve(&mut terms, &[3], MAX_TRIAL_VISITS).is_none());
    }

    #[test]
    fn equal_cost_retains_the_original() {
        let mut terms = vec![Term::Leaf(0)];
        let dag = ExecutionDag {
            choices: vec![vec![Term::Leaf(0), Term::Integer(0)]],
            costs: vec![vec![0, 0]],
            stages: None,
            original: vec![(0, 0)],
        };
        assert!(dag.improve(&mut terms, &[0], MAX_TRIAL_VISITS).is_none());
        assert_eq!(terms, [Term::Leaf(0)]);
    }

    #[test]
    fn sharing_tied_roots_prefers_the_first_written_term() {
        let x = Term::Leaf(0);
        let z = Term::Call("z".into(), vec![0]);
        let a = Term::Call("a".into(), vec![0]);
        let mut terms = vec![x.clone(), z.clone(), a.clone()];
        let dag = ExecutionDag {
            choices: vec![vec![x], vec![a, z]],
            costs: vec![vec![0], vec![1, 1]],
            stages: None,
            original: vec![(0, 0), (1, 1), (1, 0)],
        };
        let result = dag.improve(&mut terms, &[1, 2], MAX_TRIAL_VISITS).unwrap();
        assert_eq!(result.roots, [1, 1]);
    }

    #[test]
    fn a_second_output_keeps_shared_work_live() {
        let input = Term::Leaf(0);
        let full = Term::Call("full".into(), vec![0]);
        let late = Term::Call("late".into(), vec![1]);
        let early = Term::Call("early".into(), vec![0]);
        let original = vec![input.clone(), full.clone(), late.clone()];
        let mut dag = ExecutionDag {
            choices: vec![vec![input], vec![full], vec![late, early.clone()]],
            costs: vec![vec![0], vec![10], vec![2, 5]],
            stages: None,
            original: vec![(0, 0), (1, 0), (2, 0)],
        };
        let mut single = original.clone();
        let winner = dag
            .improve(&mut single, &[2], MAX_TRIAL_VISITS)
            .unwrap()
            .roots;
        assert_eq!(single[winner[0]], early);

        let mut shared = original.clone();
        assert!(
            dag.improve(&mut shared, &[2, 1], MAX_TRIAL_VISITS)
                .is_none()
        );
        assert_eq!(shared, original);

        dag.costs[2][1] = 1;
        let winners = dag
            .improve(&mut shared, &[2, 1], MAX_TRIAL_VISITS)
            .unwrap()
            .roots;
        assert_eq!(shared[winners[0]], early);
        assert_eq!(winners[1], 1);

        // The tree chooses early, but reusing the second output costs less.
        let reuse = Term::Call("reuse".into(), vec![1]);
        dag.choices[2].push(reuse.clone());
        dag.costs[2] = vec![2, 5, 1];
        let mut shared = original;
        let winners = dag
            .improve(&mut shared, &[2, 1], 2 * dag.choices.len())
            .unwrap()
            .roots;
        assert_eq!(shared[winners[0]], reuse);
        assert_eq!(winners[1], 1);
    }

    #[test]
    fn a_cycle_and_an_exhausted_budget_preserve_a_finite_plan() {
        let input = Term::Leaf(0);
        let costly = Term::Call("costly".into(), vec![0]);
        let cycle = Term::Call("cycle".into(), vec![2]);
        let back = Term::Call("back".into(), vec![1]);
        let original = vec![input.clone(), costly.clone()];
        let mut dag = ExecutionDag {
            choices: vec![vec![input], vec![costly, cycle], vec![back]],
            costs: vec![vec![0], vec![2, 0], vec![0]],
            stages: None,
            original: vec![(0, 0), (1, 0)],
        };
        let mut terms = original.clone();
        assert!(dag.improve(&mut terms, &[1], MAX_TRIAL_VISITS).is_none());
        assert_eq!(terms, original);

        dag.choices[1].push(Term::Integer(1));
        dag.costs[1].push(1);
        let winner = dag.improve(&mut terms, &[1], 0).unwrap().roots;
        assert_eq!(terms[winner[0]], Term::Integer(1));
    }
}
