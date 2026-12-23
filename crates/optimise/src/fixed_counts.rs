//! Prove count summaries from fixed data without crossing query inputs.

use flatppl_core::graph::{build_call, expect_builtin_call};
use flatppl_core::{BuiltinId, ConstRef, DistId};
use flatppl_core::{
    Call, CallHead, Dim, Module, NamedArg, NamedKind, Node, NodeId, Phase, Scalar, ScalarType, Type,
};
use std::collections::HashMap;

use crate::engine::{Fact, FactArg};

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
    guard_sites: Option<Vec<i64>>,
    summaries: Vec<(i64, Group)>,
    native: Vec<(i64, i64)>,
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
    resolve: &impl Fn(NodeId) -> Option<NodeId>,
) -> Option<Vec<i64>> {
    let width = vector_width(m, id, ScalarType::Integer)
        .or_else(|| vector_width(m, id, ScalarType::Boolean))?;
    if width > MAX_ROWS {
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
            _ => fixed_vector(m, id, &resolve),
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

impl Partition {
    pub(super) fn prove(
        m: &Module,
        sum: NodeId,
        resolve: impl Fn(NodeId) -> Option<NodeId>,
    ) -> Option<Self> {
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
        let (selection, origin) = args(m, selected, "get")
            .map(|args| (args, 1))
            .or_else(|| args(m, selected, "get0").map(|args| (args, 0)))?;
        let &[source, selector] = selection else {
            return None;
        };
        let width = vector_width(m, source, ScalarType::Real)?;
        if width == 0 || width > i32::MAX as usize {
            return None;
        }
        let y = fixed_vector(m, observed, &resolve)?;
        let indices = fixed_vector(m, selector, &resolve)?;
        if y.len() < 64
            || y.len() != indices.len()
            || y.iter().any(|&count| !(0..=MAX_COUNT).contains(&count))
        {
            return None;
        }
        let rows = y.len();
        let mut lookup = HashMap::new();
        let mut summaries = Vec::new();
        let mut table = Vec::with_capacity(rows);
        let mut log_factorial = [0.0; COUNT_CUTOFF];
        for n in 2..COUNT_CUTOFF {
            log_factorial[n] = log_factorial[n - 1] + (n as f64).ln();
        }
        for (index, count) in indices.into_iter().zip(y) {
            let site = index.checked_add(1 - origin)?;
            if !(1..=width as i64).contains(&site) {
                return None;
            }
            let at = *lookup.entry(site).or_insert_with(|| {
                summaries.push((site, Group::default()));
                summaries.len() - 1
            });
            let group = &mut summaries[at].1;
            if let Some(&log_factorial) = log_factorial.get(count as usize) {
                group.size += 1;
                group.total += count as usize;
                group.log_factorial += log_factorial;
            } else {
                group.native = true;
            }
            table.push((site, count));
        }
        let native: Vec<_> = table
            .into_iter()
            .filter(|(site, _)| summaries[lookup[site]].1.native)
            .collect();
        summaries.retain(|(_, group)| !group.native);
        let retained = summaries.len() + native.len();
        if retained * 4 > rows {
            return None;
        }
        let guard_sites = (lookup.len() != width).then(|| {
            let mut sites: Vec<_> = lookup.into_keys().collect();
            sites.sort_unstable();
            sites
        });
        Some(Self {
            source,
            readers: [lanes, records, rate, selected],
            original: sum,
            rows,
            guard_sites,
            summaries,
            native,
        })
    }

    pub(super) fn fact(&self, cells: usize, source: usize, key: usize) -> Fact {
        use FactArg::{Call, Expr, Int};
        Fact {
            name: "fixed-poisson-partition",
            args: vec![
                Expr(cells),
                Expr(source),
                Call("Leaf", vec![Int(key as i64)]),
                Int(self.rows as i64),
                Int((self.summaries.len() + self.native.len()) as i64),
            ],
        }
    }

    pub(super) fn rebuild(&self, m: &mut Module, source: NodeId) -> NodeId {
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
