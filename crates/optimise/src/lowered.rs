//! Heads of a lowered (determinized) module that the lowered stage projects.
//!
//! Lowering writes a likelihood as `builtin_logdensityof(F, record(k = v, …), y)`,
//! one cell of it as the same call under `broadcast`, and a law parameter as a
//! `broadcast` of a link such as `invlogit`. The source stage keeps these calls
//! opaque. On the lowered stage each projects to a named head, so rules can
//! match the family, the fields and the link, and each head rebuilds the call
//! it came from.

use flatppl_core::graph::build_call;
use flatppl_core::{
    BuiltinId, Call, CallHead, Idx, Module, NamedArg, NamedKind, Node, NodeId, RefNs, Scalar,
};

use crate::RulePolicy;

/// Element-wise operations whose broadcast the lowered stage names.
const LINKS: &[&str] = &["invlogit", "exp", "softmax"];

/// Rulesets of the lowered stage and the density families each one reads.
/// A run starts only when a loaded ruleset has a term to match.
const RULESETS: &[(&str, &[&str])] = &[(
    "links",
    &[
        "Bernoulli",
        "Binomial",
        "Poisson",
        "ContinuedPoisson",
        "Categorical",
        "Categorical0",
    ],
)];

/// Operations of the guards and log rates the link rules read around a link.
fn guard_op(op: &str, arity: usize) -> bool {
    matches!(
        (op, arity),
        ("log" | "iszero", 1) | ("le" | "land" | "lor" | "sub", 2) | ("ifelse", 3)
    )
}

fn builtin<'a>(m: &'a Module, c: &Call) -> Option<&'a str> {
    match c.head {
        CallHead::Builtin(s) => Some(m.resolve(s)),
        _ => None,
    }
}

fn constant(m: &Module, id: NodeId) -> Option<&str> {
    match m.node(id) {
        Node::Const(s) => Some(m.resolve(*s)),
        _ => None,
    }
}

/// `record.<kind><name>…` for 1 to 4 named entries and no positional ones.
fn record_head(m: &Module, c: &Call, prefix: &str) -> Option<(String, Vec<NodeId>)> {
    if !(1..=4).contains(&c.named.len()) {
        return None;
    }
    let mut head = String::from(prefix);
    for field in c.named.iter() {
        let kind = match field.kind {
            NamedKind::Field => 'f',
            NamedKind::Kwarg => 'k',
            NamedKind::Assign => return None,
        };
        head.push('.');
        head.push(kind);
        head.push_str(m.resolve(field.name));
    }
    Some((head, c.named.iter().map(|field| field.value).collect()))
}

// On multiple axes a scalar density builds its record inside the map. Only
// project the direct parameter and observation order. Retain the function
// operand so extraction can always reproduce the original call.
fn mapped_family<'a>(m: &'a Module, c: &Call) -> Option<&'a str> {
    let cells = flatppl_core::graph::mapped_density(m, c)?;
    let family = constant(m, cells.tag)?;
    let names: &[&str] = match family {
        "Bernoulli" => &["p"],
        "Binomial" => &["n", "p"],
        "Poisson" | "ContinuedPoisson" => &["rate"],
        _ => return None,
    };
    if !cells
        .fields
        .iter()
        .map(|(field, _)| m.resolve(*field))
        .eq(names.iter().copied())
    {
        return None;
    }
    let operands = cells
        .fields
        .iter()
        .map(|(_, arg)| *arg)
        .chain([cells.observation]);
    operands.eq(c.args[1..].iter().copied()).then_some(family)
}

/// The lowered head of a call and its operands, in rebuild order.
pub(super) fn head(m: &Module, c: &Call) -> Option<(String, Vec<NodeId>)> {
    if c.inputs.is_some() {
        return None;
    }
    match (builtin(m, c)?, c.args.as_ref()) {
        ("record", []) => record_head(m, c, "record"),
        (link, &[x]) if LINKS.contains(&link) && c.named.is_empty() => {
            Some((link.to_owned(), vec![x]))
        }
        (op, args) if c.named.is_empty() && guard_op(op, args.len()) => {
            Some((op.to_owned(), args.to_vec()))
        }
        ("builtin_logdensityof", &[family, params, observed]) if c.named.is_empty() => Some((
            format!("density.{}", constant(m, family)?),
            vec![params, observed],
        )),
        ("broadcast", [op, ..]) if matches!(m.node(*op), Node::Call(_)) => {
            let family = mapped_family(m, c)?;
            Some((format!("broadcast.mapped.{family}"), c.args.to_vec()))
        }
        ("broadcast", [op, rest @ ..]) => match (constant(m, *op)?, rest) {
            ("record", []) => record_head(m, c, "broadcast.record"),
            ("builtin_logdensityof", &[family, params, observed]) if c.named.is_empty() => Some((
                format!("broadcast.density.{}", constant(m, family)?),
                vec![params, observed],
            )),
            (link, args) if LINKS.contains(&link) && c.named.is_empty() && args.len() == 1 => {
                Some((format!("broadcast.{link}"), args.to_vec()))
            }
            (op, args) if c.named.is_empty() && guard_op(op, args.len()) => {
                Some((format!("broadcast.{op}"), args.to_vec()))
            }
            _ => None,
        },
        _ => None,
    }
}

fn record_call(m: &mut Module, names: &str, values: &[NodeId], op: Option<NodeId>) -> NodeId {
    let named: Vec<NamedArg> = names
        .split('.')
        .zip(values)
        .map(|(entry, &value)| {
            let (kind, name) = entry.split_at(1);
            NamedArg {
                kind: if kind == "f" {
                    NamedKind::Field
                } else {
                    NamedKind::Kwarg
                },
                name: m.intern(name),
                value,
            }
        })
        .collect();
    let (head, args) = match op {
        Some(op) => (BuiltinId::Broadcast, vec![op]),
        None => (BuiltinId::Record, vec![]),
    };
    m.alloc(Node::Call(Call {
        head: CallHead::Builtin(head),
        args: args.into(),
        named: named.into(),
        inputs: None,
    }))
}

fn constant_node(m: &mut Module, name: &str) -> NodeId {
    let name = m.intern(name);
    m.alloc(Node::Const(name))
}

/// The call a lowered head came from, or `None` for any other head.
pub(super) fn rebuild(m: &mut Module, head: &str, args: &[NodeId]) -> Option<NodeId> {
    if let ("log-choose", &[n, k]) = (head, args) {
        return Some(crate::fixed_counts::log_choose(m, n, k));
    }
    if head.starts_with("broadcast.mapped.") {
        return Some(build_call(m, "broadcast", args));
    }
    if let Some(names) = head.strip_prefix("broadcast.record.") {
        let op = constant_node(m, "record");
        return Some(record_call(m, names, args, Some(op)));
    }
    if let Some(names) = head.strip_prefix("record.") {
        return Some(record_call(m, names, args, None));
    }
    if let Some(family) = head.strip_prefix("broadcast.density.") {
        let op = constant_node(m, "builtin_logdensityof");
        let family = constant_node(m, family);
        return Some(build_call(m, "broadcast", &[op, family, args[0], args[1]]));
    }
    if let Some(family) = head.strip_prefix("density.") {
        let family = constant_node(m, family);
        return Some(build_call(
            m,
            "builtin_logdensityof",
            &[family, args[0], args[1]],
        ));
    }
    None
}

/// A projected law of a family the link rules read whose record has a link
/// field: the shape the StableHLO link rules match.
pub(super) fn linked_law(terms: &[crate::engine::Term], term: &crate::engine::Term) -> bool {
    use crate::engine::Term;
    let Term::Call(head, children) = term else {
        return false;
    };
    if head.starts_with("broadcast.mapped.") {
        return matches!(children.as_slice(), [.., p, _] if link_term(terms, *p).is_some());
    }
    let [params, _] = children.as_slice() else {
        return false;
    };
    link_law_head(head)
        && matches!(&terms[*params], Term::Call(record, fields)
            if record.strip_prefix("broadcast.").unwrap_or(record).starts_with("record.")
                && fields.iter().any(|&field| link_term(terms, field).is_some()))
}

/// The module trigger sees dead nodes and can follow references across a
/// projection boundary. Check the surviving terms before loading the rules.
pub(super) fn link_candidate(terms: &[crate::engine::Term], term: &crate::engine::Term) -> bool {
    use crate::engine::Term;
    if linked_law(terms, term) || reduced_log_rate_term(terms, term) {
        return true;
    }
    let Term::Call(head, children) = term else {
        return false;
    };
    // The guard and gather rules can also fire outside a density.
    match (
        head.strip_prefix("broadcast.").unwrap_or(head),
        children.as_slice(),
    ) {
        ("ifelse", &[_, _, x]) | ("get" | "get0", &[x, _]) => link_term(terms, x).is_some(),
        ("log", &[x]) => {
            matches!(&terms[x], Term::Call(op, _) if op == "ifelse" || op == "broadcast.ifelse")
        }
        _ => false,
    }
}

/// The link of a projected term, through a reducer's guard with a literal.
fn link_term(terms: &[crate::engine::Term], mut id: usize) -> Option<&'static str> {
    use crate::engine::Term;
    loop {
        let Term::Call(head, children) = &terms[id] else {
            return None;
        };
        let op = head.strip_prefix("broadcast.").unwrap_or(head);
        match (op, children.as_slice()) {
            (link, [_]) if LINKS.contains(&link) => {
                return LINKS.iter().find(|l| **l == link).copied();
            }
            ("ifelse", &[_, k, v]) if matches!(terms[k], Term::Real(_) | Term::Integer(_)) => {
                id = v;
            }
            ("get" | "get0", &[x, _]) => id = x,
            ("sub", &[one, p])
                if matches!(terms[one], Term::Integer(1))
                    || matches!(terms[one], Term::Real(bits) if bits == 1.0f64.to_bits() as i64) =>
            {
                id = p;
            }
            _ => return None,
        }
    }
}

/// A projected `log` of an `exp` or `softmax` link, or `iszero` of an `exp`: a
/// reduced log rate or log probability.
pub(super) fn reduced_log_rate_term(
    terms: &[crate::engine::Term],
    term: &crate::engine::Term,
) -> bool {
    use crate::engine::Term;
    let Term::Call(head, children) = term else {
        return false;
    };
    let &[x] = children.as_slice() else {
        return false;
    };
    matches!(
        (
            head.strip_prefix("broadcast.").unwrap_or(head),
            link_term(terms, x),
        ),
        ("log", Some("exp" | "softmax" | "invlogit")) | ("iszero", Some("exp"))
    )
}

/// A head the link rules replace by a stable form in the same class: a law of
/// a link family, a log probability, or `iszero` of an `exp` that underflows.
pub(super) fn unstable_head(head: &str) -> bool {
    link_law_head(head)
        || head.starts_with("broadcast.mapped.")
        || matches!(
            head,
            "iszero" | "broadcast.iszero" | "log" | "broadcast.log"
        )
}

/// The head of a link or of a parameter record: what a link rule matches below
/// its law.
pub(super) fn link_parameter_head(head: &str) -> bool {
    let head = head.strip_prefix("broadcast.").unwrap_or(head);
    head.starts_with("record.") || LINKS.contains(&head)
}

/// A lowered density head of a family the link rules read.
pub(super) fn link_law_head(head: &str) -> bool {
    let head = head.strip_prefix("broadcast.").unwrap_or(head);
    head.strip_prefix("density.").is_some_and(|family| {
        RULESETS
            .iter()
            .any(|(_, families)| families.contains(&family))
    })
}

/// The calls from `id` to its link call, `invlogit(x)` or `broadcast(invlogit, x)`,
/// through bindings: the guards and gathers, then the link. A reducer's guard
/// `ifelse(c, k, v)` with a literal `k` reads as `v`, and a gather `get(v, i)` as
/// `v`: the link rules move each of them inside the link.
fn link_path(m: &Module, mut id: NodeId) -> Option<(Vec<NodeId>, &'static str)> {
    let mut path = vec![];
    for _ in 0..8 {
        match m.node(id) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => {
                id = m.binding(m.binding_by_name(r.name)?).rhs
            }
            Node::Call(c) => {
                let (link, args) = match (builtin(m, c)?, c.args.as_ref()) {
                    ("broadcast", [op, args @ ..]) => (constant(m, *op)?, args),
                    (head, args) => (head, args),
                };
                path.push(id);
                match (link, args) {
                    (link, [_]) if LINKS.contains(&link) => {
                        return LINKS.iter().find(|l| **l == link).map(|&l| (path, l));
                    }
                    ("ifelse", &[_, k, v]) if matches!(m.node(k), Node::Lit(_)) => id = v,
                    // A gather of a link's cells: the link rules move the link outside.
                    ("get" | "get0", &[x, _]) => id = x,
                    ("sub", &[one, p])
                        if matches!(m.node(one), Node::Lit(Scalar::Int(1) | Scalar::Real(1.0))) =>
                    {
                        id = p
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
    None
}

/// The calls from each link field of a record, or of its broadcast, to its link.
fn link_fields(m: &Module, id: NodeId) -> Vec<NodeId> {
    let Node::Call(c) = m.node(id) else {
        return vec![];
    };
    let record = match (builtin(m, c), c.args.as_ref()) {
        (Some("record"), []) => true,
        (Some("broadcast"), [op]) => constant(m, *op) == Some("record"),
        _ => false,
    };
    if !record {
        return vec![];
    }
    c.named
        .iter()
        .filter_map(|field| link_path(m, field.value).map(|(path, _)| path))
        .flatten()
        .collect()
}

/// `log(x)` or `iszero(x)`, or their broadcast, with `x` an `exp` link, or `log`
/// of a `softmax`: the forms the sufficient-statistics reducers leave of a log
/// rate or a log probability.
fn reduced_log_rate(m: &Module, id: NodeId) -> bool {
    reduced_log_rate_path(m, id).is_some()
}

/// The calls from a reduced log rate to its `exp` link.
fn reduced_log_rate_path(m: &Module, id: NodeId) -> Option<Vec<NodeId>> {
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    let (op, args) = match (builtin(m, c), c.args.as_ref()) {
        (Some("broadcast"), [op, args @ ..]) => (constant(m, *op), args),
        (head, args) => (head, args),
    };
    let (Some(op @ ("log" | "iszero")), &[x]) = (op, args) else {
        return None;
    };
    let (path, link) = link_path(m, x)?;
    (link == "exp" || (op == "log" && matches!(link, "softmax" | "invlogit")))
        .then(|| std::iter::once(id).chain(path).collect())
}

fn has_link_field(m: &Module, id: NodeId) -> bool {
    !link_fields(m, id).is_empty()
}

/// Calls that StableHLO projects by their lowered heads. Keep negative binomial
/// cells, link laws with their records and guards, and reduced log rates
/// with their guards and exponentials.
pub(super) fn linked_nodes(m: &Module) -> std::collections::HashSet<NodeId> {
    let mut linked = std::collections::HashSet::new();
    for i in 0..m.node_count() {
        let law = NodeId::from_usize(i);
        if let Some(path) = reduced_log_rate_path(m, law) {
            linked.extend(path);
            continue;
        }
        let Node::Call(c) = m.node(law) else {
            continue;
        };
        let params = match (builtin(m, c), c.args.as_ref()) {
            (Some("broadcast"), [op, family, params, _])
                if constant(m, *op) == Some("builtin_logdensityof")
                    && matches!(
                        constant(m, *family),
                        Some("NegativeBinomial" | "NegativeBinomial2")
                    ) =>
            {
                linked.extend([law, *params]);
                continue;
            }
            (Some("builtin_logdensityof"), [family, params, _])
                if constant(m, *family).is_some_and(link_family) =>
            {
                *params
            }
            (Some("broadcast"), [op, family, params, _])
                if constant(m, *op) == Some("builtin_logdensityof")
                    && constant(m, *family).is_some_and(link_family) =>
            {
                *params
            }
            _ => continue,
        };
        let links = link_fields(m, params);
        if !links.is_empty() {
            linked.extend([law, params]);
            linked.extend(links);
        }
    }
    // A generic projection keeps a broadcast `ifelse` or `land` opaque, and
    // with it every link below. So the guards above a linked node project by
    // their lowered heads too.
    let mut grew = !linked.is_empty();
    while grew {
        grew = false;
        for i in 0..m.node_count() {
            let id = NodeId::from_usize(i);
            if linked.contains(&id) {
                continue;
            }
            let above = match m.node(id) {
                Node::Ref(r) if r.ns == RefNs::SelfMod => m
                    .binding_by_name(r.name)
                    .is_some_and(|b| linked.contains(&m.binding(b).rhs)),
                Node::Call(c) => {
                    head(m, c).is_some_and(|(head, operands)| {
                        guard_op(
                            head.strip_prefix("broadcast.").unwrap_or(&head),
                            operands.len(),
                        )
                    }) && c.args.iter().any(|a| linked.contains(a))
                }
                _ => false,
            };
            if above {
                linked.insert(id);
                grew = true;
            }
        }
    }
    linked
}

fn link_family(family: &str) -> bool {
    RULESETS
        .iter()
        .any(|(_, families)| families.contains(&family))
}

fn count_sum(m: &Module, call: &Call) -> bool {
    let [cells] = *call.args else {
        return false;
    };
    matches!(m.node(cells), Node::Call(call)
        if builtin(m, call) == Some("broadcast")
        && matches!(call.args.as_ref(), [op, law, _, _]
            if constant(m, *op) == Some("builtin_logdensityof")
            && matches!(constant(m, *law), Some("Binomial" | "Bernoulli" | "Geometric" | "NegativeBinomial" | "NegativeBinomial2"))))
}

pub(super) fn has_counts(m: &Module) -> bool {
    (0..m.node_count()).any(|i| {
        matches!(m.node(NodeId::from_usize(i)), Node::Call(c)
        if builtin(m, c) == Some("sum") && count_sum(m, c))
    })
}

/// Whether a loaded lowered ruleset can match a density in the module.
pub(super) fn trigger(m: &Module, rules: &RulePolicy, sufficient_statistics: bool) -> bool {
    let counts = sufficient_statistics && rules.enables_ruleset("fixed-counts");
    let families: Vec<&str> = RULESETS
        .iter()
        .filter(|(ruleset, _)| rules.enables_ruleset(ruleset))
        .flat_map(|(_, families)| families.iter().copied())
        .collect();
    let logs = rules.enables_ruleset("stable-logs");
    (counts || logs || !families.is_empty())
        && (0..m.node_count()).any(|i| {
            if logs && has_stable_log(m, NodeId::from_usize(i)) {
                return true;
            }
            if !families.is_empty() && reduced_log_rate(m, NodeId::from_usize(i)) {
                return true;
            }
            let Node::Call(c) = m.node(NodeId::from_usize(i)) else {
                return false;
            };
            match (builtin(m, c), c.args.as_ref()) {
                (Some("sum"), _) if counts => count_sum(m, c),
                (Some("broadcast"), [op, .., param, _]) if matches!(m.node(*op), Node::Call(_)) => {
                    link_path(m, *param).is_some()
                        && mapped_family(m, c).is_some_and(|f| families.contains(&f))
                }
                (Some("builtin_logdensityof"), [family, params, _]) => {
                    constant(m, *family).is_some_and(|f| families.contains(&f))
                        && has_link_field(m, *params)
                }
                (Some("broadcast"), [op, family, params, _]) => {
                    constant(m, *op) == Some("builtin_logdensityof")
                        && constant(m, *family).is_some_and(|f| families.contains(&f))
                        && has_link_field(m, *params)
                }
                _ => false,
            }
        })
}

pub(super) fn has_stable_log(m: &Module, id: NodeId) -> bool {
    stable_log(m, id, |x| Some(flatppl_core::graph::resolve_ref(m, x).0)).is_some()
}

pub(super) type StableLog = (&'static str, bool, NodeId, Option<NodeId>);

/// A log whose inner exponential would overflow or whose increment
/// would round away. Only cross plain calls with the same lane semantics.
pub(super) fn stable_log(
    m: &Module,
    id: NodeId,
    resolve: impl Fn(NodeId) -> Option<NodeId>,
) -> Option<StableLog> {
    let call = |node| {
        let Node::Call(c) = m.node(node) else {
            return None;
        };
        if c.inputs.is_some() || !c.named.is_empty() || m.is_measure_guard(node) {
            return None;
        }
        match (builtin(m, c)?, c.args.as_ref()) {
            ("broadcast", [op, args @ ..]) => Some((constant(m, *op)?, args, true)),
            (op, args) => Some((op, args, false)),
        }
    };
    let (outer @ ("log" | "log1p"), &[inner], mapped) = call(id)? else {
        return None;
    };
    let (op, args, inner_map) = call(resolve(inner)?)?;
    let scalar = |x| matches!(m.type_of(x), Some(flatppl_core::Type::Scalar(_)));
    if (mapped != inner_map && !scalar(inner) && op != "neg")
        || !m.type_of(id)?.has_real_components()
    {
        return None;
    }
    let exp = |node| match call(resolve(node)?)? {
        ("exp", &[x], map) if map == mapped || scalar(x) => Some(x),
        _ => None,
    };
    let one = |node| {
        resolve(node)
            .is_some_and(|x| matches!(m.node(x), Node::Lit(Scalar::Int(1) | Scalar::Real(1.0))))
    };
    match (outer, op, args) {
        ("log1p", "exp", &[x]) => {
            // A stable link already evaluates its tail at -abs(x) or
            // -k * abs(x). A second softplus would add another sign gate.
            let absolute = |id| matches!(resolve(id).and_then(call), Some(("abs", _, _)));
            let negative = |id| {
                resolve(id)
                    .and_then(|id| super::gaussian::literal(m, id))
                    .is_some_and(|x| x < 0.)
            };
            let tail = match resolve(x).and_then(call) {
                Some(("neg", &[a], _)) => absolute(a),
                Some(("mul", &[a, b], _)) => {
                    (negative(a) && absolute(b)) || (negative(b) && absolute(a))
                }
                _ => false,
            };
            (!tail).then_some(("exp", mapped, x, None))
        }
        ("log1p", "neg", &[x]) => Some(("minus-exp", mapped, exp(x)?, None)),
        ("log", "sub", &[a, b]) if one(a) => Some(("minus-exp", mapped, exp(b)?, None)),
        ("log", "add", &[a, b]) => {
            let x = if one(a) {
                b
            } else if one(b) {
                a
            } else {
                return Some(("exp-sum", mapped, exp(a)?, Some(exp(b)?)));
            };
            if let Some(u) = exp(x) {
                return Some(("exp", mapped, u, None));
            }
            // Integer addition may overflow before conversion to real.
            m.type_of(x)?
                .has_real_components()
                .then_some(("add", mapped, x, None))
        }
        _ => None,
    }
}
