//! Prove count summaries from fixed data without crossing query inputs.

pub(super) mod tails;

use flatppl_core::graph::{build_call, expect_builtin_call, member_ref, special_functions_alias};
use flatppl_core::member::members::SpecialFunctions;
use flatppl_core::{BuiltinId, ConstRef, DistId};
use flatppl_core::{
    Call, CallHead, Dim, Module, NamedArg, NamedKind, Node, NodeId, Phase, Scalar, ScalarType,
    Type, ValueSet,
};
use std::collections::HashMap;

use crate::engine::{Fact, FactArg};
use crate::project::Cuts;

// Match the native Poisson direct branch. Every row at a site with a larger
// count keeps its native score and its original within-site pullback.
const COUNT_CUTOFF: usize = 64;
const MAX_ROWS: usize = 8192;
const MAX_COUNT: i64 = 255;

#[derive(Default)]
struct Group {
    size: usize,
    total: usize,
    log_factorial: f64,
    native: bool,
}

pub(super) struct Partition {
    pub source: NodeId,
    pub readers: [NodeId; 4],
    original: NodeId,
    rows: usize,
    plan: Plan,
}

enum Plan {
    Grouped(Groups),
    Crossed(Grid),
}

struct Groups {
    guard_sites: Option<Vec<i64>>,
    summaries: Vec<(i64, Group)>,
    native: Vec<(i64, i64)>,
}

struct Grid {
    // The second source, like the first, is an immutable ABI cut in the
    // projected query. Its values stay live in both arms of the score.
    other: NodeId,
    rows: Vec<i64>,
    columns: Vec<i64>,
    repeats: usize,
    log_factorial: f64,
}

fn vector_width(m: &Module, id: NodeId, kind: ScalarType) -> Option<usize> {
    let Type::Array { shape, elem } = m.type_of(id)? else {
        return None;
    };
    let [Dim::Static(width)] = **shape else {
        return None;
    };
    (**elem == Type::Scalar(kind)).then_some(width as usize)
}

fn call<'a>(m: &'a Module, id: NodeId, head: &str) -> Option<&'a Call> {
    if m.is_sample_result(id) || m.sample_origin(id).is_some() {
        return None;
    }
    expect_builtin_call(m, id, head).filter(|call| call.inputs.is_none())
}

fn args<'a>(m: &'a Module, id: NodeId, head: &str) -> Option<&'a [NodeId]> {
    let call = call(m, id, head)?;
    call.named.is_empty().then_some(&call.args)
}

fn constant(m: &Module, id: NodeId, op: BuiltinId) -> bool {
    m.const_ref(id) == Some(ConstRef::Builtin(op))
}

fn fixed_vector(
    m: &Module,
    mut id: NodeId,
    limit: usize,
    resolve: &impl Fn(NodeId) -> Option<NodeId>,
) -> Option<Vec<i64>> {
    let width = vector_width(m, id, ScalarType::Integer)
        .or_else(|| vector_width(m, id, ScalarType::Boolean))?;
    if width > limit {
        return None;
    }
    for _ in 0..flatppl_core::DEFAULT_MAX_DEPTH {
        id = resolve(id)?;
        if m.phase_of(id) != Some(Phase::Fixed) {
            return None;
        }
        // A packed vector is the same fixed literal.
        if let Node::Packed(packed) = m.node(id) {
            let flatppl_core::Packed::Int(values) = packed else {
                return None;
            };
            if values.len() != width || m.is_sample_result(id) || m.sample_origin(id).is_some() {
                return None;
            }
            return values
                .iter()
                .map(|&value| i32::try_from(value).ok().map(i64::from))
                .collect();
        }
        if let Some(elements) = args(m, id, "vector") {
            if elements.len() != width {
                return None;
            }
            return elements
                .iter()
                .map(|&element| {
                    let element = resolve(element)?;
                    if m.is_sample_result(element) || m.sample_origin(element).is_some() {
                        return None;
                    }
                    match m.node(element) {
                        Node::Lit(Scalar::Bool(value)) => Some(i64::from(*value)),
                        Node::Lit(Scalar::Int(value)) => {
                            Some(i64::from(i32::try_from(*value).ok()?))
                        }
                        _ => None,
                    }
                })
                .collect();
        }
        let &[record, key] = args(m, id, "get")? else {
            return None;
        };
        let Node::Lit(Scalar::Str(field)) = m.node(resolve(key)?) else {
            return None;
        };
        let record = call(m, resolve(record)?, "record")?;
        if !record.args.is_empty() {
            return None;
        }
        id = record
            .named
            .iter()
            .find(|arg| arg.kind == NamedKind::Field && m.resolve(arg.name) == field.as_ref())?
            .value;
    }
    None
}

pub(super) fn integer_counts(m: &Module, id: NodeId) -> bool {
    let elem = match m.type_of(id) {
        Some(Type::Array { elem, .. }) => elem.as_ref(),
        Some(ty) => ty,
        None => return false,
    };
    *elem == Type::Scalar(ScalarType::Integer)
}

/// The portable logit form checks 0 <= y <= n. It also needs integral
/// observations and a proof that every trial count is positive (§08).
pub(super) fn binomial_counts(
    m: &Module,
    trials: NodeId,
    observed: NodeId,
    resolve: impl Fn(NodeId) -> Option<NodeId>,
) -> Option<bool> {
    if !integer_counts(m, trials) || !integer_counts(m, observed) {
        return None;
    }
    let trials = resolve(trials)?;
    if m.phase_of(trials) != Some(Phase::Fixed)
        || m.is_sample_result(trials)
        || m.sample_origin(trials).is_some()
    {
        return None;
    }
    if let Node::Lit(Scalar::Int(n)) = m.node(trials) {
        return Some(*n > 0 && i32::try_from(*n).is_ok());
    }
    if let Some(counts) = fixed_vector(m, trials, MAX_ROWS, &resolve) {
        return Some(counts.iter().all(|&n| n > 0));
    }
    // table(record) preserves each column but loses its value-set refinement.
    // Read the original load_data declaration through the same query cuts.
    let set = if let Some(&[record, key]) = args(m, trials, "get") {
        let Node::Lit(Scalar::Str(name)) = m.node(resolve(key)?) else {
            return None;
        };
        let record = resolve(record)?;
        let data = match args(m, record, "table") {
            Some(&[source]) => resolve(source)?,
            _ => record,
        };
        call(m, data, "load_data")?;
        let ValueSet::RecordSet(fields) = m.valueset_of(data)? else {
            return None;
        };
        &fields
            .iter()
            .find(|(k, _)| m.resolve(*k) == name.as_ref())?
            .1
    } else {
        call(m, trials, "load_data")?;
        m.valueset_of(trials)?
    };
    Some(matches!(set, ValueSet::CartPow(elem, _) if **elem == ValueSet::PosIntegers))
}

/// Compute log C(n,k) as -log1p(n) - log B(k+1,n-k+1). Subtracting
/// separately rounded log-gammas can lose the entire coefficient in f32.
pub(super) fn log_choose(m: &mut Module, n: NodeId, k: NodeId) -> NodeId {
    // Both endpoints have coefficient one. Keep logbeta's arguments positive
    // even outside the support, where the link rule returns negative infinity.
    let zero = m.alloc(Node::Lit(Scalar::Int(0)));
    let positive = map(m, "gt", &[k, zero]);
    let below = map(m, "lt", &[k, n]);
    let interior = map(m, "land", &[positive, below]);
    let k = map(m, "ifelse", &[interior, k, zero]);
    let remaining = map(m, "sub", &[n, k]);
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    let a = map(m, "add", &[k, one]);
    let b = map(m, "add", &[remaining, one]);
    let alias = special_functions_alias(m);
    let beta = member_ref(
        m,
        alias,
        flatppl_core::MemberId::SpecialFunctions(SpecialFunctions::Logbeta),
    );
    let log_beta = build_call(m, "broadcast", &[beta, a, b]);
    let scale = map(m, "log1p", &[n]);
    let scale = map(m, "neg", &[scale]);
    let coefficient = map(m, "sub", &[scale, log_beta]);
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    map(m, "ifelse", &[interior, coefficient, zero])
}

/// Bernoulli, binomial and geometric log scores are affine in log(p) and
/// log(1-p). Only the constant depends on the pairing of counts and trials.
pub(super) fn totals(
    m: &Module,
    family: &str,
    n: Option<NodeId>,
    observed: NodeId,
    resolve: impl Fn(NodeId) -> Option<NodeId>,
) -> Option<(i64, i64, f64)> {
    let values = |id| {
        let id = resolve(id)?;
        match m.node(id) {
            Node::Lit(Scalar::Int(n))
                if !m.is_sample_result(id) && m.sample_origin(id).is_none() =>
            {
                Some(vec![i64::from(i32::try_from(*n).ok()?)])
            }
            _ => fixed_vector(m, id, MAX_ROWS, &resolve),
        }
    };
    let counts = values(observed)?;
    let trials = match family {
        "Bernoulli" => vec![1],
        "Geometric" => {
            return counts
                .iter()
                .all(|&k| k >= 0)
                .then(|| (counts.len() as i64, counts.iter().sum(), 0.0));
        }
        "Binomial" => values(n?)?,
        _ => return None,
    };
    if trials.len() != 1 && counts.len() != 1 && trials.len() != counts.len() {
        return None;
    }

    let (mut yes, mut no, mut coefficient) = (0, 0, 0.0);
    let mut error = 0.0;
    // Sum log C(n,k) on the shorter side. Bound compile work even for
    // very large trials. Leave unsupported observations to the native law.
    let mut budget = MAX_ROWS as i64;
    let rows = counts.len().max(trials.len());
    for (&k, &n) in counts.iter().cycle().zip(trials.iter().cycle()).take(rows) {
        if n < 1 || !(0..=n).contains(&k) {
            return None;
        }
        yes += k;
        no += n - k;
        let r = k.min(n - k);
        budget -= r;
        if budget < 0 {
            return None;
        }
        for i in 1..=r {
            let term = ((n - r) as f64 / i as f64).ln_1p() - error;
            let next = coefficient + term;
            error = (next - coefficient) - term;
            coefficient = next;
        }
    }
    Some((yes, no, coefficient))
}

fn gather(
    m: &Module,
    selected: NodeId,
    cuts: &Cuts,
    limit: usize,
) -> Option<(NodeId, usize, Vec<i64>)> {
    let (selection, origin) = args(m, selected, "get")
        .map(|args| (args, 1))
        .or_else(|| args(m, selected, "get0").map(|args| (args, 0)))?;
    let &[source, selector] = selection else {
        return None;
    };
    let width = vector_width(m, source, ScalarType::Real)?;
    if width == 0 || width > i32::MAX as usize || !cuts.abi_input(m, source) {
        return None;
    }
    let mut indices = fixed_vector(m, selector, limit, &|id| cuts.resolve(m, id))?;
    for site in &mut indices {
        *site += 1 - origin;
        if !(1..=width as i64).contains(site) {
            return None;
        }
    }
    Some((source, width, indices))
}

impl Partition {
    pub(super) fn prove(m: &Module, sum: NodeId, cuts: &Cuts) -> Option<Self> {
        let resolve = |n| cuts.resolve(m, n);
        let &[lanes] = args(m, sum, "sum")? else {
            return None;
        };
        let lanes = resolve(lanes)?;
        let &[head, kernel, record, observed] = args(m, lanes, "broadcast")? else {
            return None;
        };
        if !constant(m, resolve(head)?, BuiltinId::BuiltinLogdensityof)
            || !constant(m, resolve(kernel)?, BuiltinId::Dist(DistId::Poisson))
        {
            return None;
        }
        let records = resolve(record)?;
        let record = call(m, records, "broadcast")?;
        let ([record_head], [rate]) = (record.args.as_ref(), record.named.as_ref()) else {
            return None;
        };
        if !constant(m, resolve(*record_head)?, BuiltinId::Record)
            || rate.kind != NamedKind::Kwarg
            || m.resolve(rate.name) != "rate"
        {
            return None;
        }
        let rate = resolve(rate.value)?;
        let &[exp, selected] = args(m, rate, "broadcast")? else {
            return None;
        };
        if !constant(m, resolve(exp)?, BuiltinId::Exp) {
            return None;
        }
        let selected = resolve(selected)?;
        let pair = if let Some(&[add, a, b]) = args(m, selected, "broadcast")
            && constant(m, resolve(add)?, BuiltinId::Add)
        {
            Some([a, b])
        } else {
            args(m, selected, "add").and_then(|v| v.try_into().ok())
        };
        let (source, width, indices) = if let Some([a, _]) = pair {
            gather(m, resolve(a)?, cuts, 1 << 24)?
        } else {
            gather(m, selected, cuts, MAX_ROWS)?
        };
        let rows = indices.len();
        let y = fixed_vector(m, observed, rows, &resolve)?;
        if rows < 64 || rows != y.len() || y.iter().any(|&count| !(0..=MAX_COUNT).contains(&count))
        {
            return None;
        }
        let mut log_factorial = [0.0; COUNT_CUTOFF];
        for n in 2..COUNT_CUTOFF {
            log_factorial[n] = log_factorial[n - 1] + (n as f64).ln();
        }
        let plan = if let Some([_, b]) = pair {
            let (other, q, h) = gather(m, resolve(b)?, cuts, rows)?;
            Plan::Crossed(Grid::new(
                other,
                (width, indices),
                (q, h),
                y,
                log_factorial,
            )?)
        } else {
            Plan::Grouped(Groups::new(width, indices, y, &log_factorial)?)
        };
        Some(Self {
            source,
            readers: [lanes, records, rate, selected],
            original: sum,
            rows,
            plan,
        })
    }
}

impl Groups {
    fn new(width: usize, indices: Vec<i64>, y: Vec<i64>, log_factorial: &[f64]) -> Option<Self> {
        let rows = y.len();
        let mut lookup = HashMap::new();
        let mut summaries = Vec::new();
        let mut remaining = rows / 4;
        let mut native_rows = 0;
        for (&site, &count) in indices.iter().zip(&y) {
            let at = *lookup.entry(site).or_insert(summaries.len());
            if at == summaries.len() {
                // Every site retains at least one row.
                remaining = remaining.checked_sub(1)?;
                summaries.push((site, Group::default()));
            }
            let group = &mut summaries[at].1;
            if group.native {
                remaining = remaining.checked_sub(1)?;
                native_rows += 1;
            } else if let Some(&log_factorial) = log_factorial.get(count as usize) {
                group.size += 1;
                group.total += count as usize;
                group.log_factorial += log_factorial;
            } else {
                // The first large count also restores this site's earlier rows.
                remaining = remaining.checked_sub(group.size)?;
                native_rows += group.size + 1;
                group.native = true;
            }
        }
        let mut native = Vec::with_capacity(native_rows);
        if native_rows != 0 {
            for (site, count) in indices.into_iter().zip(y) {
                if summaries[lookup[&site]].1.native {
                    native.push((site, count));
                }
            }
            summaries.retain(|(_, group)| !group.native);
        }
        let guard_sites = (lookup.len() != width).then(|| {
            let mut sites: Vec<_> = lookup.into_keys().collect();
            sites.sort_unstable();
            sites
        });
        Some(Self {
            guard_sites,
            summaries,
            native,
        })
    }
}

impl Partition {
    pub(super) fn fact(&self, cells: usize, source: usize, key: usize) -> Fact {
        use FactArg::{Call, Expr, Int};
        let retained = match &self.plan {
            Plan::Grouped(g) => g.summaries.len() + g.native.len(),
            Plan::Crossed(g) => g.rows.len() + g.columns.len(),
        };
        Fact {
            name: "fixed-poisson-partition",
            args: vec![
                Expr(cells),
                Expr(source),
                Call("Leaf", vec![Int(key as i64)]),
                Int(self.rows as i64),
                Int(retained as i64),
            ],
        }
    }

    pub(super) fn rebuild(&self, m: &mut Module, source: NodeId) -> NodeId {
        let (safe, compact) = match &self.plan {
            Plan::Grouped(g) => g.score(m, source),
            Plan::Crossed(g) => g.score(m, source),
        };
        let fallback = self.log_rate_original(m);
        let guard = build_call(m, "ifelse", &[safe, compact, fallback]);
        m.mark_guarded_likelihood(guard);
        guard
    }

    /// The original score with each cell scored from its log rate, as the
    /// StableHLO link rules write it, so the fallback keeps the Poisson limits
    /// where `exp` of a log rate overflows.
    fn log_rate_original(&self, m: &mut Module) -> NodeId {
        let [lanes, _, _, selected] = self.readers;
        let Node::Call(call) = m.node(lanes) else {
            return self.original;
        };
        let observed = call.args[3];
        let record = head(m, "record");
        let eta = m.intern("eta");
        let broadcast = flatppl_core::BuiltinId::Broadcast;
        let parameters = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(broadcast),
            args: Box::new([record]),
            named: Box::new([NamedArg {
                kind: NamedKind::Kwarg,
                name: eta,
                value: selected,
            }]),
            inputs: None,
        }));
        let law = head(m, flatppl_core::LinkDensity::PoissonLog.tag());
        let cells = map(m, "builtin_logdensityof", &[law, parameters, observed]);
        build_call(m, "sum", &[cells])
    }
}

impl Groups {
    fn score(&self, m: &mut Module, source: NodeId) -> (NodeId, NodeId) {
        // This interval keeps rates, their sums, and the log-rate pullback
        // for ≤8192 rows of ≤255 counts normal even at f32. Use the same
        // range at either precision so the rewritten module can be re-emitted.
        let bound = m.alloc(Node::Lit(Scalar::Real(60.0)));
        let used = if let Some(sites) = &self.guard_sites {
            let sites = vector(m, sites.iter().copied().map(Scalar::Int));
            build_call(m, "get", &[source, sites])
        } else {
            source
        };
        let magnitude = map(m, "abs", &[used]);
        let bounded = map(m, "lt", &[magnitude, bound]);
        let safe = build_call(m, "lall", &[bounded]);
        let compact = self.compact_score(m, source, safe);
        (safe, compact)
    }

    /// The grouped score. Its log rates read `ifelse(safe, eta, 0)`: a target
    /// may evaluate the branch the guard does not take, and there an
    /// overflowed `exp` gives a nan derivative through its zero cotangent.
    fn compact_score(&self, m: &mut Module, source: NodeId, safe: NodeId) -> NodeId {
        let sites = vector(m, self.summaries.iter().map(|(site, _)| Scalar::Int(*site)));
        let totals = vector(
            m,
            self.summaries
                .iter()
                .map(|(_, group)| Scalar::Real(group.total as f64)),
        );
        let counts = vector(
            m,
            self.summaries
                .iter()
                .map(|(_, group)| Scalar::Real(group.size as f64)),
        );
        let factorials = vector(
            m,
            self.summaries
                .iter()
                .map(|(_, group)| Scalar::Real(group.log_factorial)),
        );
        let rate = rates(m, source, sites, safe);
        let log_rate = map(m, "log", &[rate]);
        let linear = map(m, "mul", &[totals, log_rate]);
        let exposure = map(m, "mul", &[counts, rate]);
        let unnormalised = map(m, "sub", &[linear, exposure]);
        let scores = map(m, "sub", &[unnormalised, factorials]);
        let score = build_call(m, "sum", &[scores]);
        if self.native.is_empty() {
            return score;
        }
        let sites = vector(m, self.native.iter().map(|&(site, _)| Scalar::Int(site)));
        let observed = vector(m, self.native.iter().map(|&(_, count)| Scalar::Int(count)));
        let rate = rates(m, source, sites, safe);
        let record = head(m, "record");
        let rate_name = m.intern("rate");
        let broadcast = flatppl_core::BuiltinId::Broadcast;
        let parameters = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(broadcast),
            args: Box::new([record]),
            named: Box::new([NamedArg {
                kind: NamedKind::Kwarg,
                name: rate_name,
                value: rate,
            }]),
            inputs: None,
        }));
        let poisson = head(m, "Poisson");
        let native = map(m, "builtin_logdensityof", &[poisson, parameters, observed]);
        let native = build_call(m, "sum", &[native]);
        build_call(m, "add", &[score, native])
    }
}

impl Grid {
    fn new(
        other: NodeId,
        (p, g): (usize, Vec<i64>),
        (q, h): (usize, Vec<i64>),
        y: Vec<i64>,
        log_factorial: [f64; COUNT_CUTOFF],
    ) -> Option<Self> {
        let rows = y.len();
        // Below 128 rows the case and extra reductions can cost more
        // than the original gradient. Equal margins do not prove balance.
        let cells = p.checked_mul(q)?;
        if rows < 128
            || p < 2
            || q < 2
            || h.len() != rows
            || !rows.is_multiple_of(cells)
            || 4 * (p + q) > rows
        {
            return None;
        }
        // Only 64 distinct factorials. Count them exactly before summing.
        let mut histogram = [0usize; COUNT_CUTOFF];
        let mut replication = vec![0; cells];
        let mut grid = Self {
            other,
            rows: vec![0; p],
            columns: vec![0; q],
            repeats: rows / cells,
            log_factorial: 0.0,
        };
        for ((i, j), k) in g.into_iter().zip(h).zip(y) {
            let (i, j) = (i as usize - 1, j as usize - 1);
            replication[i * q + j] += 1;
            grid.rows[i] += k;
            grid.columns[j] += k;
            *histogram.get_mut(k as usize)? += 1;
        }
        // Repetition and both margins must be exact even at f32.
        if replication.iter().any(|&n| n != grid.repeats)
            || grid.rows.iter().chain(&grid.columns).any(|&n| n > 1 << 24)
        {
            return None;
        }
        grid.log_factorial = histogram
            .into_iter()
            .zip(log_factorial)
            .map(|(n, c)| n as f64 * c)
            .sum();
        Some(grid)
    }

    fn score(&self, m: &mut Module, a: NodeId) -> (NodeId, NodeId) {
        // Moving a common offset from a to b leaves every log rate intact.
        // Cancel large opposite shifts before summing the margins. Rounding
        // keeps the shift out of the pullback.
        let one = m.alloc(Node::Lit(Scalar::Int(1)));
        let first = build_call(m, "get", &[a, one]);
        let shift = build_call(m, "round", &[first]);
        let shift = build_call(m, "real", &[shift]);
        let a = map(m, "sub", &[a, shift]);
        let b = map(m, "add", &[self.other, shift]);
        // Bound both effects before splitting exp(a+b) so every rate stays
        // in exp(-60,60) and even a full grid sum fits in f32.
        let bound = m.alloc(Node::Lit(Scalar::Real(30.0)));
        let checks = [a, b].map(|x| {
            let abs = map(m, "abs", &[x]);
            let ok = map(m, "lt", &[abs, bound]);
            build_call(m, "lall", &[ok])
        });
        let safe = build_call(m, "land", &checks);
        let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
        let mut margin = |source, counts: &[i64]| {
            let x = map(m, "ifelse", &[safe, source, zero]);
            let totals = vector(m, counts.iter().map(|&n| Scalar::Real(n as f64)));
            let terms = map(m, "mul", &[totals, x]);
            let rates = map(m, "exp", &[x]);
            (
                build_call(m, "sum", &[terms]),
                build_call(m, "sum", &[rates]),
            )
        };
        // With r copies of every (i,j), the joint score is
        // u⋅a + v⋅b − r sum(exp(a)) sum(exp(b)) − sum(log(y!)).
        let (u, r) = margin(a, &self.rows);
        let (v, s) = margin(b, &self.columns);
        let linear = build_call(m, "add", &[u, v]);
        let repeats = m.alloc(Node::Lit(Scalar::Real(self.repeats as f64)));
        let exposure = build_call(m, "mul", &[r, s]);
        let exposure = build_call(m, "mul", &[repeats, exposure]);
        let score = build_call(m, "sub", &[linear, exposure]);
        let constant = m.alloc(Node::Lit(Scalar::Real(self.log_factorial)));
        (safe, build_call(m, "sub", &[score, constant]))
    }
}

fn head(m: &mut Module, name: &str) -> NodeId {
    let head = m.intern(name);
    m.alloc(Node::Const(head))
}

fn vector(m: &mut Module, values: impl Iterator<Item = Scalar>) -> NodeId {
    let values: Vec<_> = values.map(|value| m.alloc(Node::Lit(value))).collect();
    build_call(m, "vector", &values)
}

fn rates(m: &mut Module, source: NodeId, sites: NodeId, safe: NodeId) -> NodeId {
    let selected = build_call(m, "get", &[source, sites]);
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let guarded = map(m, "ifelse", &[safe, selected, zero]);
    map(m, "exp", &[guarded])
}

fn map(m: &mut Module, op: &str, values: &[NodeId]) -> NodeId {
    let op = head(m, op);
    let args: Vec<_> = std::iter::once(op).chain(values.iter().copied()).collect();
    build_call(m, "broadcast", &args)
}
