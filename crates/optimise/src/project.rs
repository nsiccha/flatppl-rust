//! Project typed expressions, retaining the original arena identity of every boundary.

mod tabulate;

use crate::engine::{self, Fact, FactArg, Term};
use crate::fixed_counts::{self, Partition};
use crate::selectors::{self, Selectors};
use crate::types::{TypeFacts, dimensions, fact};
use crate::{Dtype, Profile, RulePolicy, Stage, Target, concat, conjugacy, gaussian};
use flatppl_core::graph::{build_call, resolve_ref_one};
use flatppl_core::query::{Component, component};
use flatppl_core::{
    Call, CallHead, DEFAULT_MAX_DEPTH, Dim, Idx, Inputs, Mass, Module, Node, NodeId, Phase, RefNs,
    Scalar, ScalarType, Symbol, Type,
};
use std::collections::{HashMap, HashSet};

fn builtin<'a>(m: &'a Module, c: &Call) -> Option<&'a str> {
    match c.head {
        CallHead::Builtin(s) => Some(m.resolve(s)),
        _ => None,
    }
}

/// Order the original interval endpoints only when both targets represent them exactly.
fn interval_bound(terms: &[Term], id: usize) -> Option<i64> {
    let (term, negative) = match &terms[id] {
        Term::Call(head, args) if head == "neg" && args.len() == 1 => (&terms[args[0]], true),
        term => (term, false),
    };
    let value = match *term {
        Term::Integer(n) => f64::from(i32::try_from(n).ok()?),
        Term::Real(bits) => f64::from_bits(bits as u64),
        _ => return None,
    };
    if !value.is_finite() || f64::from(value as f32) != value {
        return None;
    }
    let value = if negative { -value } else { value };
    if value == 0.0 {
        return Some(0);
    }
    let bits = value.to_bits() as i64;
    Some(if bits < 0 { bits ^ i64::MAX } else { bits })
}

fn trigger(m: &Module, profile: Profile) -> bool {
    // A broadcast law with a link reaches the StableHLO link rules, though no
    // head below names it.
    if matches!(profile, Profile::StableHlo { .. }) && !crate::lowered::linked_nodes(m).is_empty() {
        return true;
    }
    (0..m.node_count()).any(|i| {
        let Node::Call(c) = m.node(NodeId::from_usize(i)) else {
            return false;
        };
        if matches!(profile, Profile::StableHlo { .. })
            && crate::lowered::has_stable_log(m, NodeId::from_usize(i))
        {
            return true;
        }
        match builtin(m, c) {
            Some(
                "identity"
                | "abs"
                | "normalize"
                | "truncate"
                | "lengthof"
                | "transpose"
                | "adjoint"
                | "rowstack"
                | "colstack"
                | "reverse"
                | "ifelse"
                | "land"
                | "lor"
                | "lxor"
                | "lnot"
                | "equal"
                | "unequal"
                | "get"
                | "get0"
                | "kchain"
                | "builtin_touniform"
                | "builtin_tonormal"
                | "builtin_fromnormal"
                | "builtin_logdensityof"
                | "totalmass"
                | "iid"
                | "joint",
            ) => true,
            Some(
                "tile" | "addaxes" | "splitblocks" | "joinblocks" | "trace" | "diag" | "diagmat"
                | "logsumexp" | "fill" | "pow" | "scatter" | "scatter0",
            )
            | None => matches!(profile, Profile::StableHlo { .. }),
            Some("draw") => rewrites_source_laws(profile),
            // A law the GLM rules read, also outside a draw. Stan rewrites
            // the laws of its draws.
            Some("broadcast") => {
                c.args.first().is_some_and(|&op| {
                    matches!(m.node(op), Node::Const(s) if m.resolve(*s) == "abs" ||
                        (matches!(profile, Profile::StableHlo { .. }) && m.resolve(*s) == "pow") ||
                        (profile == Profile::Portable && matches!(m.resolve(*s), "Normal" | "Bernoulli" | "Poisson")))
                })
            }
            _ => false,
        }
    })
}

// Stan names a draw once. A real matrix reader can contract the same named
// draw with its transpose while the draw itself stays at its binding.
fn stan_matrix_reader(m: &Module, id: NodeId, profile: Profile) -> bool {
    profile == Profile::Stan
        && !m.is_sample_result(id)
        && m.sample_origin(id).is_none()
        && matches!(m.type_of(id), Some(Type::Array {shape,elem}) if shape.len()==2 &&
            **elem==Type::Scalar(flatppl_core::ScalarType::Real))
        && match m.node(id) {
            Node::Ref(r) => r.ns == RefNs::SelfMod,
            Node::Call(c) => matches!(builtin(m, c), Some("mul" | "adjoint" | "transpose")),
            _ => false,
        }
}

/// The profiles that rewrite a law before a target lowers it: Stan, and the
/// portable stage that determinize and StableHLO lower from.
fn rewrites_source_laws(profile: Profile) -> bool {
    matches!(profile, Profile::Stan | Profile::Portable)
}

// A draw keeps one node and its law is scored where it stands, also inside a
// kernel. The GLM rules read the law of such a draw and its linear
// predictor, whatever the phase of their parameters.
fn glm_node(m: &Module, id: NodeId, profile: Profile) -> bool {
    if !rewrites_source_laws(profile) {
        return false;
    }
    let Node::Call(c) = m.node(id) else {
        return false;
    };
    if !c.named.is_empty() || c.inputs.is_some() || m.is_sample_result(id) {
        return false;
    }
    let operation = |head: NodeId, names: &[&str]| matches!(m.node(head), Node::Const(op) if names.contains(&m.resolve(*op)));
    match (builtin(m, c), c.args.as_ref()) {
        (Some("draw"), [law]) => matches!(m.node(*law), Node::Call(l)
            if builtin(m, l) == Some("broadcast")
                && l.args.first().is_some_and(|&op| operation(op, &["Normal", "Bernoulli", "Poisson"]))),
        (Some("broadcast"), [op, ..]) => operation(
            *op,
            &["Normal", "Bernoulli", "Poisson", "invlogit", "exp", "add"],
        ),
        (Some("mul"), [x, b]) => {
            let rank = |id: NodeId| match m.type_of(id) {
                Some(Type::Array { shape, .. }) => shape.len(),
                _ => 0,
            };
            rank(*x) == 2 && rank(*b) == 1
        }
        _ => false,
    }
}

/// Reified arguments and promoted ABI values replace their original expressions.
/// A literal at one of these arena addresses is a runtime input.
pub(super) struct Cuts {
    names: HashSet<Symbol>,
    nodes: HashSet<NodeId>,
    scoped_nodes: HashSet<NodeId>,
    abi_names: HashSet<Symbol>,
    abi_nodes: HashSet<NodeId>,
}

impl Cuts {
    pub(super) fn new(m: &Module, profile: Profile) -> Self {
        let abi_names = flatppl_core::query::promoted_input_names(m);
        let abi_nodes = m
            .bindings()
            .filter(|(_, b)| abi_names.contains(&b.name))
            .map(|(_, b)| b.rhs)
            .collect();
        let mut names = abi_names.clone();
        for (binding, value) in m.bindings() {
            if m.query_pinned_rhs(binding).is_some() {
                names.extend(m.alias_chain(value.name));
            }
        }
        let mut scoped = Vec::new();
        let mut live: Vec<_> = m
            .bindings()
            .map(|(_, b)| b.rhs)
            .filter(|&n| matches!(m.node(n), Node::Call(_)))
            .collect();
        let mut seen = HashSet::new();
        while let Some(id) = live.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Node::Call(c) = m.node(id) else {
                continue;
            };
            m.for_each_child(id, |n| {
                if matches!(m.node(n), Node::Call(_)) {
                    live.push(n);
                }
            });
            let entries = match &c.inputs {
                Some(Inputs::Spec(args)) => Some(args.as_ref()),
                Some(Inputs::Auto) => m.auto_inputs_of(id),
                None => None,
            };
            if c.inputs.is_some() {
                scoped.extend_from_slice(&c.args);
            }
            for (_, r) in entries.into_iter().flatten() {
                if r.ns == RefNs::SelfMod {
                    names.extend(m.alias_chain(r.name));
                }
            }
        }
        let nodes: HashSet<_> = m
            .bindings()
            .filter(|(_, b)| names.contains(&b.name))
            .map(|(_, b)| b.rhs)
            .collect();
        // The same named expression may also run as a callback with leading
        // batch axes. Its top-level type does not prove the callback lowering.
        let mut visited = HashSet::new();
        let mut scoped_nodes = HashSet::new();
        while let Some(node) = scoped.pop() {
            if !nodes.contains(&node) && visited.insert(node) {
                if !stan_matrix_reader(m, node, profile) && !glm_node(m, node, profile) {
                    scoped_nodes.insert(node);
                }
                m.for_each_child(node, |child| scoped.push(child));
                let (rhs, binding) = resolve_ref_one(m, node);
                if binding.is_some() {
                    scoped.push(rhs);
                }
            }
        }
        Self {
            names,
            nodes,
            scoped_nodes,
            abi_names,
            abi_nodes,
        }
    }

    pub(super) fn blocked(&self, m: &Module, id: NodeId) -> bool {
        self.scoped_nodes.contains(&id) || self.replaced(m, id)
    }

    fn replaced(&self, m: &Module, id: NodeId) -> bool {
        self.nodes.contains(&id)
            || matches!(m.node(id), Node::Ref(r)
            if r.ns == RefNs::SelfMod && self.names.contains(&r.name))
    }

    pub(super) fn abi_input(&self, m: &Module, id: NodeId) -> bool {
        self.abi_nodes.contains(&id)
            || matches!(m.node(id),Node::Ref(r)
            if r.ns==RefNs::SelfMod && self.abi_names.contains(&r.name))
    }

    pub(super) fn resolve(&self, m: &Module, id: NodeId) -> Option<NodeId> {
        self.follow(m, id, true)
    }

    fn follow(&self, m: &Module, mut id: NodeId, respect_scope: bool) -> Option<NodeId> {
        for _ in 0..=m.binding_count() {
            if self.replaced(m, id) || (respect_scope && self.scoped_nodes.contains(&id)) {
                return None;
            }
            let (next, binding) = resolve_ref_one(m, id);
            if binding.is_none() {
                return Some(id);
            }
            id = next;
        }
        None
    }
}

/// The emitter also shares every spelling of a field of the same input.
/// Selecting a field reads that field, whereas passing the whole aggregate
/// to another consumer adds a read to every descendant.
fn storage(m: &Module, cuts: &Cuts, mut node: NodeId) -> Option<(NodeId, Vec<Component>)> {
    let mut path = Vec::new();
    for _ in 0..DEFAULT_MAX_DEPTH {
        let id = flatppl_core::graph::resolve_ref(m, node).0;
        if !cuts.replaced(m, node)
            && !cuts.replaced(m, id)
            && let Some((base, part)) = component(m, id)
        {
            path.push(part);
            node = base;
        } else {
            path.reverse();
            return Some((id, path));
        }
    }
    None
}

// Two separately authored computations may share one emitted SSA value.
// A query use count proves exclusive access only for identifiable storage.
fn input_storage(m: &Module, cuts: &Cuts, node: NodeId) -> bool {
    storage(m, cuts, node).is_some_and(|(source, _)| {
        cuts.abi_input(m, source)
            || matches!(m.node(source), Node::Call(call)
            if matches!(builtin(m, call), Some("external" | "elementof")))
    })
}

fn query_uses(
    m: &Module,
    cuts: &Cuts,
    roots: &[NodeId],
    origins: impl Iterator<Item = NodeId>,
) -> Option<Vec<usize>> {
    let mut uses = HashMap::new();
    let mut seen = HashSet::new();
    let mut work: Vec<_> = roots.iter().map(|&id| (id, true)).collect();
    while let Some((node, whole)) = work.pop() {
        let id = flatppl_core::graph::resolve_ref(m, node).0;
        if whole {
            *uses.entry(storage(m, cuts, node)?).or_insert(0usize) += 1;
        }
        if seen.insert(id) && !cuts.replaced(m, node) && !cuts.replaced(m, id) {
            let base = component(m, id).map(|(base, _)| base);
            m.for_each_child(id, |c| {
                // Selector proofs consume the use counts of vector producers.
                // A scalar literal in a long index vector cannot be one.
                if matches!(m.node(c), Node::Call(_) | Node::Ref(_)) {
                    work.push((c, Some(c) != base));
                }
            });
            if let Node::Call(call) = m.node(id) {
                let entries = match &call.inputs {
                    Some(Inputs::Spec(entries)) => Some(entries.as_ref()),
                    Some(Inputs::Auto) => m.auto_inputs_of(id),
                    None => None,
                };
                for (_, r) in entries.into_iter().flatten() {
                    if r.ns == RefNs::SelfMod
                        && let Some(b) = m.binding_by_name(r.name)
                    {
                        work.push((m.binding(b).rhs, true));
                    }
                }
            }
        }
    }
    origins
        .map(|node| {
            let mut key = storage(m, cuts, node)?;
            let mut count = 0;
            loop {
                count += uses.get(&key).copied().unwrap_or(0);
                if key.1.pop().is_none() {
                    break;
                }
            }
            Some(count)
        })
        .collect()
}

struct Project<'a> {
    m: &'a Module,
    cuts: Cuts,
    profile: Profile,
    stage: Stage,
    terms: Vec<Term>,
    indices: HashMap<Term, usize>,
    by_node: HashMap<NodeId, usize>,
    refs: HashMap<Symbol, usize>,
    origins: Vec<NodeId>,
    types: TypeFacts,
    facts: Vec<Fact>,
    selectors: Selectors,
    tables: tabulate::Tables,
    logs: HashMap<NodeId, Option<crate::lowered::StableLog>>,
    concats: Vec<(usize, concat::Witness, Vec<usize>)>,
    poisson: Vec<(usize, usize, Partition)>,
    fixed_poisson: bool,
    fixed_counts: bool,
    portable_links: bool,
    count_tails: HashMap<NodeId, Vec<i64>>,
    glm_operands: HashSet<NodeId>,
    glm_shaped: HashSet<usize>,
    /// Calls that the StableHLO link and count rules read by their lowered heads.
    linked: HashSet<NodeId>,
}

impl<'a> Project<'a> {
    fn new(
        m: &'a Module,
        profile: Profile,
        stage: Stage,
        sufficient_statistics: bool,
        stable_logs: bool,
    ) -> Self {
        let cpu = matches!(
            profile,
            Profile::StableHlo {
                target: Target::Cpu,
                ..
            }
        );
        let cuts = Cuts::new(m, profile);
        let mut glm_operands = HashSet::new();
        let mut logs = HashMap::new();
        // Calls follow their operands in the arena. Only open an opaque
        // wrapper if one of its children contains a stable log candidate.
        for id in (0..m.node_count()).map(NodeId::from_usize) {
            if glm_node(m, id, profile) {
                glm_operands.extend(m.node(id).children());
            }
            if stable_logs && let Node::Call(c) = m.node(id) {
                let stable = crate::lowered::stable_log(m, id, |x| cuts.resolve(m, x));
                if stable.is_some()
                    || (!logs.is_empty() && c.args.iter().any(|a| logs.contains_key(a)))
                {
                    logs.insert(id, stable);
                }
            }
        }
        Self {
            m,
            tables: tabulate::Tables::new(m, &cuts, profile),
            logs,
            cuts,
            profile,
            stage,
            terms: vec![],
            indices: HashMap::new(),
            by_node: HashMap::new(),
            refs: HashMap::new(),
            origins: vec![],
            types: TypeFacts::default(),
            facts: vec![],
            selectors: Selectors::default(),
            concats: vec![],
            poisson: vec![],
            // GPU gradients are faster with the native negative binomial law.
            fixed_counts: sufficient_statistics
                && stage == Stage::Lowered
                && (profile == Profile::Portable || cpu),
            count_tails: HashMap::new(),
            glm_shaped: HashSet::new(),
            linked: if matches!(profile, Profile::StableHlo { .. }) && stage == Stage::Lowered {
                crate::lowered::linked_nodes(m)
            } else {
                HashSet::new()
            },
            glm_operands,
            fixed_poisson: sufficient_statistics && cpu,
            portable_links: false,
        }
    }

    fn hlo(&self) -> bool {
        matches!(self.profile, Profile::StableHlo { .. })
    }

    /// Whether `id` projects by its lowered head: every call on the portable
    /// lowered stage, and on StableHLO the calls of a law with a link.
    fn lowered_head(&self, id: NodeId) -> bool {
        (self.profile == Profile::Portable && self.stage == Stage::Lowered)
            || self.linked.contains(&id)
    }

    /// A read of a named data value or of one of its record fields by name.
    /// Both are data in a target that reads named data.
    fn reads_data_boundary(&self, id: NodeId) -> bool {
        let m = self.m;
        let named = |id: NodeId| match m.node(id) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => m
                .binding_by_name(r.name)
                .is_some_and(|binding| crate::boundary::data_boundary(m, self.profile, binding)),
            _ => false,
        };
        match m.node(id) {
            Node::Call(c) if matches!(builtin(m, c), Some("get" | "get_field")) => {
                c.named.is_empty()
                    && c.inputs.is_none()
                    && matches!(*c.args, [record, key]
                        if named(record) && matches!(m.node(key), Node::Lit(Scalar::Str(_))))
            }
            _ => named(id),
        }
    }

    fn transposed_cells(&self) -> Vec<[usize; 3]> {
        let m = self.m;
        let mut sites = Vec::new();
        for (cell, term) in self.terms.iter().enumerate() {
            let Term::Call(head, args) = term else {
                continue;
            };
            let [transposed, _, _] = args.as_slice() else {
                continue;
            };
            let Term::Call(op, operands) = &self.terms[*transposed] else {
                continue;
            };
            let [matrix] = operands.as_slice() else {
                continue;
            };
            if !matches!(head.as_str(), "get" | "get0")
                || !matches!(op.as_str(), "transpose" | "adjoint")
            {
                continue;
            }
            let Node::Call(original) = m.node(self.origins[cell]) else {
                continue;
            };
            if !original.args[1..].iter().all(|&id| {
                !self.cuts.blocked(m, id)
                    && !m.is_sample_result(id)
                    && matches!(m.node(id), Node::Lit(Scalar::Int(_)))
            }) {
                continue;
            }
            if input_storage(m, &self.cuts, self.origins[*matrix]) {
                sites.push([cell, *transposed, *matrix]);
            }
        }
        sites
    }

    fn literal_rows(&self, id: NodeId) -> Option<Vec<i64>> {
        // A packed vector is the same vector of integer literals.
        if let Node::Packed(flatppl_core::Packed::Int(rows)) = self.m.node(id) {
            let typed = matches!(self.m.type_of(id), Some(Type::Array { shape, elem })
                if matches!(shape.as_ref(), [Dim::Static(n)] if *n as usize == rows.len())
                    && **elem == Type::Scalar(flatppl_core::ScalarType::Integer));
            return (typed
                && !self.cuts.blocked(self.m, id)
                && !self.m.is_sample_result(id)
                && self.m.sample_origin(id).is_none())
            .then(|| rows.to_vec());
        }
        let Node::Call(c) = self.m.node(id) else {
            return None;
        };
        if builtin(self.m, c) != Some("vector")
            || !c.named.is_empty()
            || c.inputs.is_some()
            || !matches!(self.m.type_of(id),Some(Type::Array {shape,elem})
                if matches!(shape.as_ref(),[Dim::Static(n)] if *n as usize==c.args.len()) &&
                    **elem==Type::Scalar(flatppl_core::ScalarType::Integer))
        {
            return None;
        }
        c.args
            .iter()
            .map(|&id| match self.m.node(id) {
                Node::Lit(Scalar::Int(v))
                    if !self.cuts.blocked(self.m, id)
                        && !self.m.is_sample_result(id)
                        && self.m.sample_origin(id).is_none() =>
                {
                    Some(*v)
                }
                _ => None,
            })
            .collect()
    }

    fn call_name(&self, c: &Call) -> Option<String> {
        if !c.named.is_empty() || c.inputs.is_some() {
            return None;
        }
        let m = self.m;
        // Keep the log-rate product visible through its support mask.
        let rates = !self.linked.is_empty() && m.symbol("Poisson").is_some();
        // Keep shared cotangents visible through both arms of a mapped
        // select, even when the select itself has no link to rewrite.
        if let [op, _, _, _] = *c.args
            && self.hlo()
            && builtin(m, c) == Some("broadcast")
            && matches!(m.node(op), Node::Const(s) if m.resolve(*s) == "ifelse")
        {
            return Some(
                if rates {
                    "broadcast.ifelse"
                } else {
                    "broadcast"
                }
                .into(),
            );
        }
        if !(1..=3).contains(&c.args.len()) {
            return None;
        }
        if let Some(name) = builtin(m, c) {
            match name {
                "divide" if self.hlo() => {}
                "exp" if rates => {}
                "tile" | "splitblocks" if self.hlo() => {
                    let [_, size] = *c.args else {
                        return None;
                    };
                    let positive = |a: NodeId| {
                        matches!(m.node(a),Node::Lit(Scalar::Int(n)) if *n>0)
                            && !self.cuts.blocked(m, a)
                    };
                    match m.node(size) {
                        Node::Call(v)
                            if builtin(m, v) == Some("vector")
                                && v.named.is_empty()
                                && !self.cuts.blocked(m, size)
                                && v.args.iter().all(|&a| positive(a)) => {}
                        _ if positive(size) => {}
                        _ => return None,
                    }
                }
                "addaxes" if self.hlo() => {
                    let [_, left, right] = *c.args else {
                        return None;
                    };
                    if ![left,right].into_iter().all(|n|!self.cuts.blocked(m,n) &&
                        matches!(m.node(resolve_ref_one(m,n).0),Node::Lit(Scalar::Int(v)) if *v>=0)) {
                        return None;
                    }
                }
                "logsumexp" if self.hlo() && c.args.len() == 1 => {
                    let arg = self.cuts.resolve(m, c.args[0]).unwrap_or(c.args[0]);
                    let (one, _) = resolve_ref_one(m, c.args[0]);
                    if let Some(Type::Array { shape, .. }) = m.type_of(arg)
                        && matches!(shape.as_ref(), [Dim::Static(2)])
                    {
                        if self.cuts.blocked(m, c.args[0]) || self.cuts.blocked(m, arg) {
                            return None;
                        }
                        let Node::Call(pair) = m.node(one) else {
                            return None;
                        };
                        return (arg == one
                            && builtin(m, pair) == Some("vector")
                            && pair.args.len() == 2
                            && pair.named.is_empty()
                            && pair
                                .args
                                .iter()
                                .all(|&n| matches!(m.type_of(n), Some(Type::Scalar(_)))))
                        .then(|| "logsumexp.pair".to_owned());
                    }
                }
                // A broadcast law or link carries its operation in the head,
                // so rules can match it.
                "broadcast"
                    if let Some(&op) = c.args.first()
                        && let Node::Const(op) = m.node(op)
                        && (matches!(m.resolve(*op), "abs" | "add" | "mul" | "pow")
                            || (rates && matches!(m.resolve(*op), "exp" | "ge" | "sub"))
                            || (rewrites_source_laws(self.profile)
                                && matches!(
                                    m.resolve(*op),
                                    "Normal" | "Bernoulli" | "Poisson" | "invlogit" | "exp"
                                ))) =>
                {
                    return Some(format!("broadcast.{}", m.resolve(*op)));
                }
                // Scoped calls and target callbacks have their own lane and status contracts.
                "broadcast"
                    if c.args.first().is_some_and(|&a| {
                        matches!(m.node(a), Node::Const(op)
                    if matches!(m.resolve(*op),"sub"|"div"|"neg") || (self.hlo() && m.resolve(*op) == "divide"))
                    }) => {}
                "identity" | "normalize" | "truncate" | "interval" | "cat" | "densityof"
                | "logdensityof" | "totalmass" | "lengthof" | "transpose" | "adjoint"
                | "reverse" | "get" | "get0" | "vector" | "row_gram" | "col_gram"
                | "self_outer" | "diagmat" | "diag" | "sum" | "trace" | "tile" | "splitblocks"
                | "joinblocks" | "addaxes" | "rowstack" | "colstack" | "neg" | "add" | "sub"
                | "abs" | "mul" | "div" | "pow" | "lnot" | "land" | "lor" | "lxor" | "equal"
                | "unequal" | "lt" | "le" | "gt" | "ge" | "ifelse" | "isfinite" | "isinf"
                | "isnan" | "iid" | "joint" | "cartprod" | "eye" | "zeros" | "fill" => {}
                _ => return None,
            }
            return Some(name.to_owned());
        }
        if self.hlo() && c.args.len() == 1 && self.fixed_infinity(c.args[0]) {
            let CallHead::User(fun) = c.head else {
                return None;
            };
            if matches!(
                m.node(fun),
                Node::Ref(flatppl_core::Ref {
                    ns: RefNs::Module(_),
                    ..
                })
            ) && flatppl_core::graph::callee_member(m, fun)
                == Some(flatppl_core::MemberId::SpecialFunctions(
                    flatppl_core::member::members::SpecialFunctions::LogNdtr,
                ))
            {
                return Some("special-functions.log_ndtr".to_owned());
            }
        }
        None
    }

    fn fixed_infinity(&self, mut id: NodeId) -> bool {
        for _ in 0..DEFAULT_MAX_DEPTH {
            if self.cuts.blocked(self.m, id) {
                return false;
            }
            match self.m.node(id) {
                Node::Const(s) => return self.m.resolve(*s) == "inf",
                Node::Lit(Scalar::Real(v)) => return v.is_infinite(),
                Node::Call(c)
                    if builtin(self.m, c) == Some("neg")
                        && c.args.len() == 1
                        && c.named.is_empty() =>
                {
                    id = c.args[0]
                }
                _ => return false,
            }
        }
        false
    }

    fn count_fact(&mut self, cells: usize) -> Option<Fact> {
        let Term::Call(law, args) = &self.terms[cells] else {
            return None;
        };
        let [params, y] = *args.as_slice() else {
            return None;
        };
        let family = law.strip_prefix("broadcast.density.")?;
        let Term::Call(record, fields) = &self.terms[params] else {
            return None;
        };
        let mut tail = |head, shape, x| {
            let observed = self.origins[y];
            let (rows, tails) = fixed_counts::tails::counts(
                self.m,
                observed,
                self.origins[shape],
                self.origins[x],
                |n| self.cuts.resolve(self.m, n),
            )?;
            self.count_tails.insert(observed, tails);
            Some(fact(
                "fixed-tails",
                cells,
                [
                    FactArg::Str(head),
                    FactArg::Expr(params),
                    FactArg::Expr(shape),
                    FactArg::Expr(x),
                    FactArg::Expr(y),
                    FactArg::Int(rows as i64),
                ],
            ))
        };
        let (n, p) = match (family, record.as_str(), fields.as_slice()) {
            (
                "NegativeBinomial",
                "broadcast.record.kalpha.kbeta" | "broadcast.record.falpha.fbeta",
                &[r, x],
            )
            | (
                "NegativeBinomial",
                "broadcast.record.kbeta.kalpha" | "broadcast.record.fbeta.falpha",
                &[x, r],
            ) => return tail("tails.NegativeBinomial", r, x),
            (
                "NegativeBinomial2",
                "broadcast.record.kmu.kpsi" | "broadcast.record.fmu.fpsi",
                &[x, r],
            )
            | (
                "NegativeBinomial2",
                "broadcast.record.kpsi.kmu" | "broadcast.record.fpsi.fmu",
                &[r, x],
            ) => return tail("tails.NegativeBinomial2", r, x),
            _ if self.hlo() => return None,
            ("Binomial", "broadcast.record.kn.kp" | "broadcast.record.fn.fp", &[n, p])
            | ("Binomial", "broadcast.record.kp.kn" | "broadcast.record.fp.fn", &[p, n]) => {
                (Some(self.origins[n]), p)
            }
            ("Bernoulli" | "Geometric", "broadcast.record.kp" | "broadcast.record.fp", &[p]) => {
                (None, p)
            }
            _ => return None,
        };
        let p = match &self.terms[p] {
            Term::Call(op, xs) if op == "vector" && xs.len() == 1 => xs[0],
            _ => p,
        };
        if self.m.type_of(self.origins[p])? != &Type::Scalar(ScalarType::Real) {
            return None;
        }
        let (yes, no, coefficient) =
            fixed_counts::totals(self.m, family, n, self.origins[y], |id| {
                self.cuts.resolve(self.m, id)
            })?;
        let (law, outcome) = if family == "Geometric" {
            ("density.Geometric", 0)
        } else {
            ("density.Bernoulli", 1)
        };
        Some(fact(
            "fixed-trials",
            cells,
            [
                FactArg::Expr(p),
                FactArg::Str(law),
                FactArg::Int(outcome),
                FactArg::Int((yes as f64).to_bits() as i64),
                FactArg::Int((no as f64).to_bits() as i64),
                FactArg::Int(coefficient.to_bits() as i64),
            ],
        ))
    }

    fn project(&mut self, id: NodeId, depth: usize) -> Option<usize> {
        let i = self.project_node(id, depth)?;
        if self.glm_operands.contains(&id) || glm_node(self.m, id, self.profile) {
            self.glm_shape(id, i);
        }
        Some(i)
    }

    /// Shapes of a GLM node and its operands in any phase. A shared term, a
    /// literal or a name read before, carries them too.
    fn glm_shape(&mut self, id: NodeId, i: usize) {
        if self.glm_shaped.contains(&i) {
            return;
        }
        let shaped = match self.m.type_of(id) {
            Some(Type::Scalar(ScalarType::Real)) => Some(fact("shape-real", i, [])),
            Some(Type::Array { shape, elem }) if **elem == Type::Scalar(ScalarType::Real) => {
                let dims: Option<Vec<i64>> = shape
                    .iter()
                    .map(|d| match d {
                        Dim::Static(n) => Some(i64::from(*n)),
                        Dim::Dynamic => None,
                    })
                    .collect();
                match dims.as_deref() {
                    Some(&[n]) => Some(fact("shape-real-vector", i, [FactArg::Int(n)])),
                    Some(&[r, c]) => {
                        Some(fact("real-matrix", i, [FactArg::Int(r), FactArg::Int(c)]))
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some(shaped) = shaped {
            self.facts.push(shaped);
            self.glm_shaped.insert(i);
        }
    }

    // The projected parameter record can instead be local to a scalar map.
    fn binomial_counts(&self, args: &[usize]) -> bool {
        let (n, y) = match *args {
            [_, n, _, y] => (n, y),
            [params, y] => {
                let Term::Call(_, fields) = &self.terms[params] else {
                    return false;
                };
                let [n, _] = fields[..] else { return false };
                (n, y)
            }
            _ => return false,
        };
        fixed_counts::binomial_counts(self.m, self.origins[n], self.origins[y], |id| {
            self.cuts.resolve(self.m, id)
        }) == Some(true)
    }

    // Expose a named inverse logit in the probability field without
    // changing the binding itself or looking through supplied inputs.
    fn resolve_probability(&self, head: &str, operands: &mut [NodeId]) {
        let p = match (head.strip_prefix("broadcast.").unwrap_or(head), operands) {
            ("log" | "record.fp" | "record.kp", [p]) | ("mapped.Bernoulli", [_, p, _]) => p,
            ("sub", [one, p])
                if matches!(
                    self.m.node(*one),
                    Node::Lit(Scalar::Int(1) | Scalar::Real(1.0))
                ) =>
            {
                p
            }
            ("record.fn.fp" | "record.kn.kp", [_, p]) | ("mapped.Binomial", [_, _, p, _]) => p,
            _ => return,
        };
        if let Some(rhs) = self.cuts.resolve(self.m, *p)
            && rhs != *p
            && let Node::Call(call) = self.m.node(rhs)
            && let Some((op, _)) = crate::lowered::head(self.m, call)
            && (matches!(op.as_str(), "invlogit" | "broadcast.invlogit")
                || (matches!(head, "log" | "broadcast.log")
                    && matches!(op.as_str(), "sub" | "broadcast.sub")))
        {
            *p = rhs;
        }
    }

    fn project_node(&mut self, id: NodeId, depth: usize) -> Option<usize> {
        if let Some(&i) = self.by_node.get(&id) {
            return Some(i);
        }
        if depth >= DEFAULT_MAX_DEPTH {
            return None;
        }
        let m = self.m;
        let boundary = self.cuts.blocked(m, id);
        let sampled = m.is_sample_result(id) || m.sample_origin(id).is_some();
        let stochastic = m.phase_of(id) == Some(Phase::Stochastic) || sampled;
        let stan_matrix = stan_matrix_reader(m, id, self.profile);
        let glm = glm_node(m, id, self.profile);
        if let Node::Ref(r) = m.node(id)
            && r.ns == RefNs::SelfMod
        {
            if let Some(&i) = self.refs.get(&r.name) {
                self.by_node.insert(id, i);
                return Some(i);
            }
            if self.hlo()
                && !boundary
                && !stochastic
                && let Some(rhs) = self.cuts.resolve(m, id)
                && rhs != id
            {
                let i = self.project(rhs, depth + 1)?;
                self.by_node.insert(id, i);
                self.refs.insert(r.name, i);
                return Some(i);
            }
        }
        // A measure guard also reports a failed predicate to the caller.
        // Rewriting it as an ordinary ifelse can discard that check.
        let allowed = !boundary && !m.is_measure_guard(id) && (!stochastic || stan_matrix || glm);
        let mut lookup = false;
        let term = match m.node(id) {
            Node::Lit(Scalar::Bool(b)) if allowed => Term::Boolean(*b),
            Node::Lit(Scalar::Real(x)) if allowed => Term::Real(x.to_bits() as i64),
            Node::Lit(Scalar::Int(x))
                if allowed
                    && (matches!(
                        self.profile,
                        Profile::StableHlo {
                            dtype: Dtype::F64,
                            ..
                        }
                    ) || i32::try_from(*x).is_ok()) =>
            {
                Term::Integer(*x)
            }
            Node::Const(s) if allowed && m.resolve(*s) == "inf" => {
                Term::Real(f64::INFINITY.to_bits() as i64)
            }
            Node::Call(c)
                if allowed
                    && self.hlo()
                    && let Some(head @ ("scatter" | "scatter0")) = builtin(m, c)
                    && c.named.is_empty()
                    && c.inputs.is_none()
                    && let [value, n, k] = *c.args
                    && matches!(m.type_of(value), Some(Type::Scalar(ScalarType::Real)))
                    && matches!(m.node(n), Node::Lit(Scalar::Int(_)))
                    && matches!(m.node(k), Node::Lit(Scalar::Int(_))) =>
            {
                // The sum rule needs the scalar and its type, not the graph
                // that produced it. Pullbacks can contain thousands of updates.
                let v = *self
                    .indices
                    .entry(Term::Leaf(value.index()))
                    .or_insert_with(|| {
                        let i = self.terms.len();
                        self.terms.push(Term::Leaf(value.index()));
                        self.origins.push(value);
                        self.facts.push(fact("real-value", i, []));
                        i
                    });
                Term::Call(
                    head.to_owned(),
                    vec![v, self.project(n, depth + 1)?, self.project(k, depth + 1)?],
                )
            }
            Node::Call(c)
                if allowed
                    && self.lowered_head(id)
                    && let Some((head, mut operands)) = crate::lowered::head(m, c) =>
            {
                if self.portable_links {
                    self.resolve_probability(&head, &mut operands);
                }
                let args = operands
                    .iter()
                    .map(|&a| self.project(a, depth + 1))
                    .collect::<Option<_>>()?;
                Term::Call(head, args)
            }
            Node::Call(c)
                if allowed
                    && let Some(head) = self
                        .table_map(c, depth)
                        .inspect(|_| lookup = true)
                        .or_else(|| self.call_name(c)) =>
            {
                let named_operation = usize::from(head.starts_with("broadcast."));
                let args = c.args[named_operation..]
                    .iter()
                    .map(|&a| self.project(a, depth + 1))
                    .collect::<Option<_>>()?;
                Term::Call(head, args)
            }
            // Preserve an opaque outer call verbatim, but allow a stable
            // inner log to reach differentiation through it.
            Node::Call(c)
                if allowed
                    && self.logs.contains_key(&id)
                    && c.inputs.is_none()
                    && c.named.is_empty()
                    && matches!(c.head, CallHead::Builtin(_))
                    && (1..=4).contains(&c.args.len()) =>
            {
                let args = c
                    .args
                    .iter()
                    .map(|&a| self.project(a, depth + 1))
                    .collect::<Option<_>>()?;
                Term::Call(format!("enclosing.{}", id.index()), args)
            }
            _ => Term::Leaf(id.index()),
        };
        // Distinct physical numeric operations may accumulate adjoints in different orders.
        // Keep a separate occurrence opaque, even when its operands are identical.
        // Zero tests and literal differences have no value adjoints. After
        // source AD the emitter interns exponentials by operand across roots.
        // Keep repeated links, records and scores visible to the portable
        // logit rewrites. Pre-AD projections have links disabled.
        let share = matches!(&term, Term::Call(head, _) if head == "iszero" || head == "broadcast.iszero")
            || matches!(&term, Term::Call(head, _) if self.hlo() && matches!(head.as_str(), "exp" | "broadcast.exp"))
            || matches!(&term, Term::Call(head, _) if self.lowered_head(id) && crate::lowered::link_parameter_head(head))
            || matches!(&term, Term::Call(head, _) if self.portable_links
                && matches!(head.strip_prefix("broadcast.").unwrap_or(head),
                    "invlogit" | "record.fp" | "record.kp" | "density.Bernoulli" | "mapped.Bernoulli"
                    | "record.fn.fp" | "record.kn.kp" | "density.Binomial" | "mapped.Binomial"))
            || matches!(&term, Term::Call(head, args) if self.hlo() && head == "sub"
                && args.iter().all(|&id| matches!(self.terms[id], Term::Integer(_) | Term::Real(_))));
        let term = if matches!(term, Term::Call(_, _)) && !share && self.indices.contains_key(&term)
        {
            Term::Leaf(id.index())
        } else {
            term
        };
        if let Some(&i) = self.indices.get(&term) {
            self.by_node.insert(id, i);
            return Some(i);
        }
        let i = self.terms.len();
        self.indices.insert(term.clone(), i);
        self.terms.push(term);
        self.origins.push(id);
        self.by_node.insert(id, i);
        if let Node::Ref(r) = m.node(id)
            && r.ns == RefNs::SelfMod
        {
            self.refs.insert(r.name, i);
        }
        if self.reads_data_boundary(id) {
            self.facts.push(fact("data-boundary", i, []));
        }
        if allowed && let Some(&Some((op, mapped, x, y))) = self.logs.get(&id) {
            use FactArg::{Bool, Expr, Str};
            let x = self.project(x, depth + 1)?;
            let candidate = if let Some(y) = y {
                let y = self.project(y, depth + 1)?;
                fact("log-exp-sum", i, [Bool(mapped), Expr(x), Expr(y)])
            } else {
                fact("log-offset", i, [Str(op), Bool(mapped), Expr(x)])
            };
            self.facts.push(candidate);
        }
        let term = &self.terms[i];
        if lookup && matches!(term, Term::Call(..)) {
            self.tables.maps.push(i);
        }
        let input = self.cuts.abi_input(m, id);
        let stored_integer = input
            || matches!(term, Term::Integer(_))
            || matches!(term, Term::Call(h,_) if h=="lengthof");
        let integer = !self.hlo() || stored_integer;
        if (!stochastic || stan_matrix)
            && let Some(ty) = m.type_of(id)
        {
            self.types
                .seed(&mut self.facts, ty, i, integer, self.profile);
            if stored_integer
                && !matches!(term, Term::Integer(_))
                && *ty == Type::Scalar(ScalarType::Integer)
            {
                self.facts.push(fact("portable-stored-integer", i, []));
            }
        }
        if !stochastic
            && self.hlo()
            && (input || matches!(term, Term::Integer(_)))
            && m.type_of(id).is_some_and(Type::is_concrete_value)
        {
            self.facts.push(fact("erasable", i, []));
        }
        if allowed && let Some(rows) = self.literal_rows(id) {
            if rows.iter().all(|&n| i32::try_from(n).is_ok()) {
                self.facts.push(fact("portable-discardable", i, []));
            }
            if self.hlo() {
                if rows.len() <= 16 {
                    self.facts
                        .push(fact("math-int-list", i, [dimensions(rows.iter().copied())]));
                }
                self.selectors.insert(i, rows);
            }
        }
        if allowed {
            if let Term::Call(head, args) = term {
                match (head.as_str(), args.as_slice()) {
                    (
                        "density.Binomial"
                        | "broadcast.density.Binomial"
                        | "broadcast.mapped.Binomial",
                        _,
                    ) if !self.hlo() && self.binomial_counts(args) => {
                        self.facts.push(fact("discrete-counts", i, []));
                    }
                    (
                        "density.Poisson"
                        | "broadcast.density.Poisson"
                        | "broadcast.mapped.Poisson",
                        &[.., y],
                    ) if fixed_counts::integer_counts(m, self.origins[y]) => {
                        self.facts.push(fact("discrete-counts", i, []));
                    }
                    ("interval", [low, high]) => {
                        for &bound in [low, high] {
                            if let Some(key) = interval_bound(&self.terms, bound) {
                                self.facts
                                    .push(fact("measure-bound", bound, [FactArg::Int(key)]));
                            }
                        }
                    }
                    ("truncate", [base, _])
                        if matches!(m.type_of(self.origins[*base]),
                        Some(Type::Measure { domain, mass }) if *mass != Mass::Deferred &&
                            matches!(domain.as_ref(), Type::Scalar(ScalarType::Integer | ScalarType::Real))) =>
                    {
                        self.facts.push(fact("measure-scalar", *base, []));
                    }
                    _ => {}
                }
            }
            if self.fixed_counts
                && let Term::Call(head, children) = term
                && head == "sum"
                && let [cells] = children.as_slice()
                && let Some(summary) = self.count_fact(*cells)
            {
                self.facts.push(summary);
            }
            if self.fixed_poisson
                && let Term::Call(head, children) = &self.terms[i]
                && head == "sum"
                && let [cells] = children.as_slice()
                && let Some(partition) = Partition::prove(m, id, &self.cuts)
            {
                let cells = *cells;
                let source = self.project(partition.source, depth + 1)?;
                self.poisson.push((cells, source, partition));
            }
            // The matcher reads the original fields of one certified kernel.
            // It can inspect its written scale, but never a replaced value.
            conjugacy::seed(m, id, i, |n| self.cuts.follow(m, n, false), &mut self.facts);
            // Portable output keeps authored bindings. Read their restrictions
            // as evidence for score queries without replacing the measure name.
            if !self.hlo()
                && matches!(m.node(id), Node::Ref(r) if r.ns == RefNs::SelfMod)
                && matches!(m.type_of(id), Some(Type::Measure { domain, .. })
                    if matches!(domain.as_ref(), Type::Scalar(ScalarType::Integer | ScalarType::Real)))
                && let Some(rhs) = self.cuts.resolve(m, id)
                && let Node::Call(call) = m.node(rhs)
                && matches!(builtin(m, call), Some("truncate" | "normalize"))
            {
                let value = self.project(rhs, depth + 1)?;
                self.facts
                    .push(fact("measure-alias", i, [FactArg::Expr(value)]));
            }
            if let Some(witness) = concat::witness(m, id, |n| self.cuts.resolve(m, n)) {
                let args = witness
                    .parts
                    .iter()
                    .map(|&n| self.project(n, depth + 1))
                    .collect::<Option<Vec<_>>>()?;
                self.concats.push((i, witness, args));
            }
            if let Some((head, vector)) =
                concat::fixed_stack_vector(m, id, |n| self.cuts.resolve(m, n))
            {
                let source = self.project(vector, depth + 1)?;
                self.facts.push(fact(
                    "fixed-singleton-stack",
                    i,
                    [FactArg::Str(head), FactArg::Expr(source)],
                ));
            }
            if let Some(matrix) = concat::restacked_matrix(m, id, |n| self.cuts.resolve(m, n)) {
                let matrix = self.project(matrix, depth + 1)?;
                self.facts
                    .push(fact("restacked-matrix", i, [FactArg::Expr(matrix)]));
            }
            if let Some(witness)=gaussian::witness(m,id) && let Node::Call(call)=m.node(id) &&
                // A promoted record or kernel replaces the structure from which
                // these fields were read. Individual fields still project as inputs.
                (!builtin(m,call).is_some_and(|h|h.starts_with("builtin_")) ||
                    call.args[..2].iter().all(|&n|!self.cuts.blocked(m,n)))
            {
                let args = witness
                    .nodes
                    .iter()
                    .map(|&n| self.project(n, depth + 1))
                    .collect::<Option<Vec<_>>>()?;
                gaussian::seed(&witness, i, &args, &mut self.facts, self.profile);
            }
        }
        Some(i)
    }

    /// Build only the selected DAG. Proofs may mention extra constructors
    /// and selectors that belong to a losing alternative.
    fn rebuild(
        &self,
        m: &mut Module,
        roots: &[usize],
        extraction: &engine::Extraction,
    ) -> Option<Vec<Option<NodeId>>> {
        let winners = &extraction.roots;
        let original = self.origins.len();
        let mut live = HashSet::new();
        let mut stack = winners.clone();
        while let Some(i) = stack.pop() {
            if i >= original
                && live.insert(i)
                && let Term::Call(_, args) = &self.terms[i]
            {
                stack.extend(args);
            }
        }
        let mut created = HashMap::new();
        let resolve = |i: usize, created: &HashMap<usize, NodeId>| {
            self.origins
                .get(i)
                .copied()
                .or_else(|| created.get(&i).copied())
        };
        for (i, term) in self.terms.iter().enumerate().skip(original) {
            if !live.contains(&i) {
                continue;
            }
            let id = match term {
                Term::Leaf(key) => {
                    if *key < self.m.node_count() + self.poisson.len() {
                        // The plan key is interpreted by its only consumer.
                        continue;
                    }
                    let rows = self.selectors.synthetic(*key)?;
                    let args: Vec<_> = rows
                        .iter()
                        .map(|&n| m.alloc(Node::Lit(Scalar::Int(n))))
                        .collect();
                    build_call(m, "vector", &args)
                }
                Term::Boolean(b) => m.alloc(Node::Lit(Scalar::Bool(*b))),
                Term::Integer(n) => m.alloc(Node::Lit(Scalar::Int(*n))),
                Term::Real(bits) => m.alloc(Node::Lit(Scalar::Real(f64::from_bits(*bits as u64)))),
                Term::Call(head, args) if head == "poisson.grouped-score" => {
                    let [source, plan] = *args.as_slice() else {
                        return None;
                    };
                    let source = resolve(source, &created)?;
                    let Term::Leaf(key) = self.terms[plan] else {
                        return None;
                    };
                    let (_, _, partition) =
                        self.poisson.get(key.checked_sub(self.m.node_count())?)?;
                    partition.rebuild(m, source)
                }
                Term::Call(head, args) => {
                    let args: Vec<_> = args
                        .iter()
                        .map(|&n| resolve(n, &created))
                        .collect::<Option<_>>()?;
                    if let Some(id) = crate::lowered::rebuild(m, head, &args) {
                        created.insert(i, id);
                        continue;
                    }
                    match head.as_str() {
                        head if head.starts_with("enclosing.") => {
                            let source = self.origins[*extraction.sources.get(&i)?];
                            flatppl_core::graph::rebuild_with_children(m, source, &args)
                        }
                        head if let Some(family) = head.strip_prefix("tails.") => {
                            let args: [NodeId; 4] = args.try_into().ok()?;
                            fixed_counts::tails::score(
                                m,
                                family,
                                args,
                                self.count_tails.get(&args[3])?,
                            )
                        }
                        "special-functions.log_ndtr" => {
                            let module = flatppl_core::graph::special_functions_alias(m);
                            let fun = flatppl_core::graph::member_ref(
                                m,
                                module,
                                flatppl_core::MemberId::SpecialFunctions(
                                    flatppl_core::member::members::SpecialFunctions::LogNdtr,
                                ),
                            );
                            m.alloc(Node::Call(Call {
                                head: CallHead::User(fun),
                                args: args.into(),
                                named: Box::new([]),
                                inputs: None,
                            }))
                        }
                        "logsumexp.pair" => build_call(m, "logsumexp", &args),
                        head if let Some(member) = head.strip_prefix("regression.") => {
                            let module = flatppl_core::graph::standard_module_alias(
                                m,
                                flatppl_core::StdModule::Regression,
                                "__regression",
                            );
                            let regression = flatppl_core::StdModule::Regression;
                            let member = flatppl_core::MemberId::from_names(
                                regression.name(),
                                regression.version(),
                                member,
                            )?;
                            let fun = flatppl_core::graph::member_ref(m, module, member);
                            m.alloc(Node::Call(Call {
                                head: CallHead::User(fun),
                                args: args.into(),
                                named: Box::new([]),
                                inputs: None,
                            }))
                        }
                        head if let Some(op) = head
                            .strip_prefix("broadcast.")
                            .or_else(|| head.strip_prefix("table.")) =>
                        {
                            let op = m.intern(op);
                            let op = m.alloc(Node::Const(op));
                            let mut operands = vec![op];
                            operands.extend(args);
                            build_call(m, "broadcast", &operands)
                        }
                        head => build_call(m, head, &args),
                    }
                }
            };
            created.insert(i, id);
        }
        // A refusal inside a rebuilt value still points at the written text.
        // A class with no written member takes the span of its consumer.
        let mut spans: Vec<_> = created.keys().copied().collect();
        spans.sort_unstable_by(|a, b| b.cmp(a));
        for i in spans {
            let id = created[&i];
            if let Some(&source) = extraction.sources.get(&i)
                && let Some(span) = self
                    .origins
                    .get(source)
                    .and_then(|&node| self.m.span_of(node))
            {
                m.set_span(id, span);
            }
            let (Some(span), Term::Call(_, args)) = (m.span_of(id), &self.terms[i]) else {
                continue;
            };
            for arg in args {
                if let Some(&child) = created.get(arg)
                    && m.span_of(child).is_none()
                {
                    m.set_span(child, span);
                }
            }
        }
        roots
            .iter()
            .zip(winners)
            .map(|(old, new)| {
                if old == new {
                    Some(None)
                } else {
                    Some(Some(resolve(*new, &created)?))
                }
            })
            .collect()
    }
}

/// The projection of the observable bindings of a module.
struct Prepared<'a> {
    project: Project<'a>,
    /// The bindings it covers, with their original right-hand sides.
    bindings: Vec<(flatppl_core::BindingId, NodeId)>,
    outputs: crate::outputs::Outputs,
    /// The projected root of each output slot.
    roots: Vec<usize>,
}

fn prepare<'a>(
    m: &'a Module,
    names: Option<&[Symbol]>,
    profile: Profile,
    stage: Stage,
    sufficient_statistics: bool,
    portable_links: bool,
    logs: bool,
) -> Option<Prepared<'a>> {
    let mut project = Project::new(m, profile, stage, sufficient_statistics, logs);
    project.portable_links = portable_links;
    let mut selected: HashSet<_> = names.into_iter().flatten().copied().collect();
    if names.is_some() && !project.hlo() {
        let mut work: Vec<_> = selected.iter().copied().collect();
        while let Some(name) = work.pop() {
            if let Some(bid) = m.binding_by_name(name) {
                let mut deps = HashSet::new();
                m.collect_referenced_names(m.binding(bid).rhs, &mut deps);
                work.extend(deps.into_iter().filter(|s| selected.insert(*s)));
            }
        }
    }
    let bindings: Vec<_> = m
        .bindings()
        .filter(|(bid, b)| {
            (names.is_none() || selected.contains(&b.name))
                && !project.cuts.names.contains(&b.name)
                && !project.cuts.blocked(m, b.rhs)
                && !flatppl_core::query::is_inputs_binding(m, *bid)
        })
        .map(|(bid, b)| (bid, b.rhs))
        .collect();
    let outputs = crate::outputs::Outputs::collect(
        m,
        &project.cuts,
        project.hlo(),
        rewrites_source_laws(profile),
        &bindings,
    )?;
    let roots: Vec<_> = outputs
        .slots
        .iter()
        .map(|&id| project.project(id, 0))
        .collect::<Option<_>>()?;
    for (bid, b) in m.bindings() {
        if crate::boundary::data_boundary(m, profile, bid)
            && let Some(&i) = project.by_node.get(&b.rhs)
        {
            project.facts.push(fact("data-boundary", i, []));
        }
    }
    Some(Prepared {
        project,
        bindings,
        outputs,
        roots,
    })
}

/// See [`crate::lowered_roundtrip`].
pub(super) fn roundtrip(m: &Module, names: Option<&[Symbol]>) -> Option<(Module, usize)> {
    let Prepared {
        project,
        outputs,
        roots,
        ..
    } = prepare(
        m,
        names,
        Profile::Portable,
        Stage::Lowered,
        false,
        false,
        false,
    )?;
    let mut out = m.clone();
    let mut created: HashMap<usize, NodeId> = HashMap::new();
    let mut rebuilt = 0;
    // Terms are numbered after their operands, so one pass in order sees
    // every operand rebuilt first.
    for (i, term) in project.terms.iter().enumerate() {
        let Term::Call(head, args) = term else {
            continue;
        };
        let args: Vec<_> = args
            .iter()
            .map(|&n| created.get(&n).copied().unwrap_or(project.origins[n]))
            .collect();
        let id = match crate::lowered::rebuild(&mut out, head, &args) {
            Some(id) => id,
            None => {
                let Node::Call(original) = m.node(project.origins[i]) else {
                    continue;
                };
                // Other heads keep their written call, with rebuilt operands.
                let mut call = original.clone();
                let skip = usize::from(head.starts_with("broadcast."));
                if call.args.len() != args.len() + skip || !call.named.is_empty() {
                    continue;
                }
                let mut written = call.args.to_vec();
                written[skip..].copy_from_slice(&args);
                call.args = written.into();
                out.alloc(Node::Call(call))
            }
        };
        if let Some(span) = m.span_of(project.origins[i]) {
            out.set_span(id, span);
        }
        created.insert(i, id);
        rebuilt += 1;
    }
    let chosen: Vec<_> = roots
        .iter()
        .map(|root| created.get(root).copied())
        .collect();
    outputs.write(&mut out, &chosen);
    Some((out, rebuilt))
}

pub(super) fn optimise(
    m: &Module,
    names: Option<&[Symbol]>,
    profile: Profile,
    stage: Stage,
    bundle: &flatppl_infer::ModuleBundle,
    sufficient_statistics: bool,
    rules: &RulePolicy,
) -> Option<Module> {
    // The caller of the lowered stage checks its own trigger.
    let lowered = profile == Profile::Portable && stage == Stage::Lowered;
    if rules.is_all_disabled() || !(lowered || trigger(m, profile)) {
        return None;
    }
    let Prepared {
        mut project,
        bindings,
        outputs,
        roots,
    } = prepare(
        m,
        names,
        profile,
        stage,
        sufficient_statistics,
        lowered && !rules.disables_ruleset("links"),
        (lowered || matches!(profile, Profile::StableHlo { .. }))
            && rules.enables_ruleset("stable-logs"),
    )?;
    if lowered
        && rules.disables_ruleset("links")
        && !project.facts.iter().any(|f| {
            matches!(
                f.name,
                "fixed-trials" | "fixed-tails" | "log-offset" | "log-exp-sum"
            )
        })
    {
        return None;
    }
    let transposed_cells = project.transposed_cells();
    let softplus = |fact: &Fact| {
        matches!(
            (fact.name, fact.args.as_slice()),
            ("log-offset", [FactArg::Expr(_), FactArg::Str("exp"), ..])
        )
    };
    let shared_exp = project.hlo() && project.facts.iter().any(softplus);
    let affine_transports = gaussian::partial_transports(&project.facts);
    let vector_selectors = match profile {
        Profile::StableHlo { dtype, .. }
            if !project.selectors.is_empty()
                && project.terms.iter().any(
                    |term| matches!(term,Term::Call(name,_) if name=="get" || name=="get0"),
                ) =>
        {
            Some(dtype)
        }
        _ => None,
    };
    if shared_exp
        || !transposed_cells.is_empty()
        || vector_selectors.is_some()
        || !project.poisson.is_empty()
        || !project.concats.is_empty()
        || !affine_transports.is_empty()
    {
        let readers = project
            .origins
            .iter()
            .copied()
            .chain(project.concats.iter().map(|(_, w, _)| w.cat))
            .chain(
                project
                    .poisson
                    .iter()
                    .flat_map(|(_, _, partition)| partition.readers),
            );
        let counts = query_uses(
            m,
            &project.cuts,
            &bindings.iter().map(|&(_, id)| id).collect::<Vec<_>>(),
            readers,
        )?;
        let (uses, other) = counts.split_at(project.origins.len());
        // After AD a second consumer can still need exp(x). Replacing
        // only its logarithm would introduce a second exponential.
        if shared_exp {
            project.facts.retain(|fact| {
                if softplus(fact)
                    && let FactArg::Expr(i) = fact.args[0]
                    && let Term::Call(_, args) = &project.terms[i]
                    && let Some(inner) = args.last()
                {
                    return uses[*inner] == 1;
                }
                true
            });
        }
        let (cat_uses, poisson_uses) = other.split_at(project.concats.len());
        for (site, point) in affine_transports {
            if uses[point] == 1 && project.cuts.abi_input(m, project.origins[point]) {
                gaussian::seed_exclusive_transport(&mut project.facts, site);
            }
        }
        for ((read, witness, parts), &cat) in project.concats.iter().zip(cat_uses) {
            let counts: Vec<_> = [uses[*read], cat]
                .into_iter()
                .chain(parts.iter().map(|&part| {
                    if input_storage(m, &project.cuts, project.origins[part]) {
                        uses[part]
                    } else {
                        0
                    }
                }))
                .collect();
            concat::seed(witness, *read, parts, &counts, &mut project.facts);
        }
        for [cell, transposed, matrix] in transposed_cells {
            if [cell, transposed, matrix]
                .into_iter()
                .all(|id| uses[id] == 1)
            {
                project.facts.push(fact(
                    "portable-exclusive-transposed-cell",
                    cell,
                    [FactArg::Expr(transposed), FactArg::Expr(matrix)],
                ));
            }
        }
        if let Some(dtype) = vector_selectors {
            selectors::seed(
                &mut project.selectors,
                &mut project.terms,
                &mut project.facts,
                uses,
                m.node_count() + project.poisson.len(),
                dtype,
            );
        }
        let (groups, _) = poisson_uses.as_chunks::<4>();
        for (key, ((cells, source, partition), uses)) in
            project.poisson.iter().zip(groups).enumerate()
        {
            if uses.iter().all(|&count| count == 1) {
                project
                    .facts
                    .push(partition.fact(*cells, *source, m.node_count() + key));
            }
        }
    }
    project.tabulate(rules);
    let winners = engine::optimise(
        &mut project.terms,
        &roots,
        &project.facts,
        profile,
        stage,
        rules,
    )?;
    let mut out = m.clone();
    let chosen = project.rebuild(&mut out, &roots, &winners)?;
    outputs.write(&mut out, &chosen);
    let errors = flatppl_infer::infer_module(&mut out, bundle, flatppl_infer::Level::Shape);
    if errors
        .iter()
        .any(|d| d.severity == flatppl_infer::Severity::Error)
    {
        return None;
    }
    for (bid, original) in bindings {
        let new = out.binding(bid).rhs;
        if m.type_of(original) != out.type_of(new)
            || ((!matches!(profile, Profile::StableHlo { .. })
                || m.phase_of(original) == Some(Phase::Stochastic))
                && m.phase_of(original) != out.phase_of(new))
        {
            return None;
        }
    }
    Some(out)
}
