//! Combine scalar likelihood statistics without retaining the observations.

use std::collections::{BTreeMap, HashMap};

use super::{
    DataKey, Expr, PreparationError, PreparedLikelihood, Reducer, ReductionPolicy, binding,
    complement_relative_log, local_ref, materialize, num, op, per_cell_with_invariants, poisson,
    preparation_inputs, regression::setup, relative_log, score_references, set_signature,
    split_summaries, summary_set,
};
use crate::RealPrecision;
use flatppl_core::{
    Binding, Idx, Module, Node, NodeId,
    graph::{build_call, build_record},
};

impl Reducer {
    pub(super) fn enough_rows(&self, rows: u32) -> bool {
        rows >= 2 || (rows == 1 && self.policy == ReductionPolicy::Mergeable)
    }

    pub(super) fn observation_count(
        &mut self,
        m: &mut Module,
        observed: NodeId,
        rows: u32,
    ) -> Expr {
        let n = num(f64::from(rows));
        if self.policy == ReductionPolicy::Mergeable {
            self.summary(m, observed, "rows", n)
        } else {
            n
        }
    }
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<NodeId> {
    let factor = per_cell_with_invariants(m, id, &r.boundary)?;
    // Derived arrays (e.g. cumulative sums) can depend on chunk boundaries.
    let DataKey::Input(input) = r.data_key(m, factor.observed) else {
        return None;
    };
    if !r.allowed.contains(&input) {
        return None;
    }
    if m.resolve(factor.constructor) == "Poisson" {
        return poisson::reduce(r, m, &factor);
    }
    r.reduce_moment_factor(m, &factor)
}

/// Split a lowered iid query into preparation, score and a binary combiner.
/// The two inputs to the combiner are consecutive copies of the preparation
/// results. Use the same query and precision for each nonempty partition,
/// changing only the corresponding observation extents.
pub fn prepare_mergeable_likelihood(
    m: &Module,
    data_inputs: &[String],
) -> Result<(PreparedLikelihood, Module), PreparationError> {
    let output = binding(m, "outputs").ok_or_else(|| PreparationError {
        node: NodeId::from_usize(0),
        reason: "declare outputs before preparing a likelihood".into(),
    })?;
    let (mut score, allowed) = preparation_inputs(m, output, data_inputs)?;
    let reducer = super::reduce(
        &mut score,
        allowed.clone(),
        Some(RealPrecision::F32),
        None,
        ReductionPolicy::Mergeable,
    );
    let mut boundary = reducer.boundary;
    boundary.extend(&reducer.summaries);
    let reached = score_references(&score, binding(&score, "outputs").unwrap(), &boundary);
    let summaries: Vec<_> = reducer
        .summaries
        .into_iter()
        .filter(|s| reached.contains(s))
        .collect();
    let refuse = |reason: &str| PreparationError {
        node: output,
        reason: reason.into(),
    };
    if summaries.is_empty() || !allowed.is_disjoint(&reached) {
        return Err(refuse(
            "selected data must be consumed by mergeable iid factors",
        ));
    }

    // Keep the summary order from the reducer. Never infer a statistic from
    // its generated binding name or a position in the score graph.
    let mut combine = Module::new();
    let mut inputs = Vec::new();
    let mut slots = HashMap::new();
    for side in ["left", "right"] {
        for (i, &name) in summaries.iter().enumerate() {
            let rhs = score.binding(score.binding_by_name(name).unwrap()).rhs;
            let set = score
                .type_of(rhs)
                .and_then(|ty| summary_set(&mut combine, ty))
                .ok_or_else(|| refuse("unsupported mergeable statistic type"))?;
            let rhs = build_call(&mut combine, "external", &[set]);
            let arg = combine.intern(&format!("{side}_{i}"));
            combine.add_binding(Binding {
                name: arg,
                rhs,
                doc: None,
                public: true,
                synthetic: false,
            });
            inputs.push(local_ref(&mut combine, arg));
            slots.insert(name, i);
        }
    }
    let mut groups = BTreeMap::<Vec<DataKey>, Group>::new();
    for ((key, kind), id) in reducer.cache {
        let Node::Ref(r) = score.node(id) else {
            unreachable!()
        };
        if let Some(&i) = slots.get(&r.name) {
            groups
                .entry(key)
                .or_default()
                .insert(kind, [inputs[i], inputs[i + summaries.len()]]);
        }
    }
    let mut results = HashMap::new();
    for group in groups.values() {
        let merged = merge(&mut combine, group);
        for (&kind, &[left, right]) in group {
            let value = match kind {
                "minimum" => op("min", [Expr::Node(left), Expr::Node(right)]),
                "maximum" => op("max", [Expr::Node(left), Expr::Node(right)]),
                "all_finite"
                | "all_positive_finite"
                | "poisson_count_valid"
                | "bernoulli_valid" => op("land", [Expr::Node(left), Expr::Node(right)]),
                "rows"
                | "poisson_rows"
                | "safe_log_sum"
                | "sum"
                | "factorials"
                | "successes"
                | "bernoulli_ones"
                | "bernoulli_zeros"
                | "real_sum"
                | "binomial_successes"
                | "binomial_failures"
                | "binomial_coefficients" => op("add", [Expr::Node(left), Expr::Node(right)]),
                _ => merged
                    .get(kind)
                    .cloned()
                    .ok_or_else(|| refuse("unsupported mergeable statistic"))?,
            };
            results.insert(left, materialize(&mut combine, value));
        }
    }
    let outputs = inputs[..summaries.len()]
        .iter()
        .map(|id| results[id])
        .collect::<Vec<_>>();
    set_signature(&mut combine, "inputs", &inputs);
    set_signature(&mut combine, "outputs", &outputs);
    super::infer_summary_query(&mut combine, output)?;
    let prepared = split_summaries(score, allowed, summaries, vec![], HashMap::new())?;
    Ok((prepared, combine))
}

type Group = BTreeMap<&'static str, [NodeId; 2]>;

fn add(a: Expr, b: Expr) -> Expr {
    op("add", [a, b])
}
fn sub(a: Expr, b: Expr) -> Expr {
    op("sub", [a, b])
}
fn mul(a: Expr, b: Expr) -> Expr {
    op("mul", [a, b])
}
fn div(a: Expr, b: Expr) -> Expr {
    op("divide", [a, b])
}

fn merge(m: &mut Module, group: &Group) -> HashMap<&'static str, Expr> {
    let mut merged = HashMap::new();
    let get = |kind: &str, i: usize| Expr::Node(group[kind][i]);
    if let Some(rows) = group.get("poisson_rows") {
        let n = |i: usize| Expr::Node(rows[i]);
        let total = op("max", [add(n(0), n(1)), num(1.)]);
        let weight = |i| div(n(i), total.clone());
        let count = |i| get("poisson_count_center", i);
        let residual = |i| get("poisson_count_residual", i);
        let mean = |i| {
            add(
                mul(weight(i), op("real", [count(i)])),
                div(residual(i), total.clone()),
            )
        };
        let rate = setup(m, op("max", [num(1.), add(mean(0), mean(1))]));
        let distance = |i| {
            let d = op("abs", [sub(op("real", [count(i)]), rate.clone())]);
            op("ifelse", [op("iszero", [n(i)]), Expr::Constant("inf"), d])
        };
        let center = setup(
            m,
            op(
                "ifelse",
                [op("le", [distance(0), distance(1)]), count(0), count(1)],
            ),
        );
        let offset = |i| {
            add(
                residual(i),
                mul(
                    n(i),
                    sub(op("real", [count(i)]), op("real", [center.clone()])),
                ),
            )
        };
        merged.insert("poisson_count_residual", add(offset(0), offset(1)));
        // Change both reference rates before subtracting the new anchor.
        // Native mass evaluations avoid cancellation of large log factorials.
        let field = m.intern("rate");
        let rate_id = materialize(m, rate.clone());
        let record = build_record(m, &[(field, rate_id)]);
        let mass = |point| {
            op(
                "builtin_logdensityof",
                [Expr::Constant("Poisson"), Expr::Node(record), point],
            )
        };
        let anchor = setup(m, mass(center.clone()));
        let correction = |i| {
            add(
                add(
                    get("poisson_reference_residual", i),
                    mul(
                        residual(i),
                        relative_log(rate.clone(), get("poisson_reference_rate", i)),
                    ),
                ),
                mul(n(i), sub(mass(count(i)), anchor.clone())),
            )
        };
        merged.insert(
            "poisson_reference_residual",
            add(correction(0), correction(1)),
        );
        merged.insert("poisson_reference_rate", rate);
        merged.insert("poisson_count_center", center);
    }
    let Some(rows) = group.get("rows") else {
        return merged;
    };
    let n = |i: usize| Expr::Node(rows[i]);
    let total = add(n(0), n(1));
    let weight = |i| div(n(i), total.clone());
    let origin = |m: &mut Module, center| {
        let a = get(center, 0);
        let b = get(center, 1);
        // Keep the low bits of nearby locations. Opposite extrema can make
        // their difference infinite, in which case zero is a safe origin.
        let diff = setup(m, sub(b.clone(), a.clone()));
        let midpoint = op(
            "ifelse",
            [
                op("ge", [n(0), n(1)]),
                add(a, mul(weight(1), diff.clone())),
                sub(b, mul(weight(0), diff.clone())),
            ],
        );
        setup(
            m,
            op("ifelse", [op("isfinite", [diff]), midpoint, num(0.0)]),
        )
    };
    if group.contains_key("nonnegative_mean") {
        merged.insert("nonnegative_mean", origin(m, "nonnegative_mean"));
    }
    // Rebase log ratios (and, for Gamma, the linear residual) before
    // adding the corrections at the common anchor.
    for (center, logs) in [
        ("positive_center", "positive_relative_log_sum"),
        ("unit_center", "unit_relative_log_sum"),
    ] {
        if !group.contains_key(center) {
            continue;
        }
        let c = origin(m, center);
        let rebase = |key, shift: fn(Expr, Expr) -> Expr| {
            let term = |i| add(get(key, i), mul(n(i), shift(get(center, i), c.clone())));
            add(term(0), term(1))
        };
        merged.insert(logs, rebase(logs, relative_log));
        if center == "positive_center" {
            // Rebase each mean before weighting. Multiplying the centre shift
            // by the count first can overflow for valid finite observations.
            let key = "positive_residual_mean";
            let shifted = |i| mul(weight(i), add(get(key, i), sub(get(center, i), c.clone())));
            merged.insert(key, add(shifted(0), shifted(1)));
        } else {
            let key = "unit_complement_relative_log_sum";
            merged.insert(key, rebase(key, complement_relative_log));
        }
        merged.insert(center, c);
    }
    for (center, residual, scale, spread) in [
        ("center", "residual_sum", "residual_scale", "spread"),
        (
            "log_center",
            "log_residual_sum",
            "log_residual_scale",
            "log_spread",
        ),
    ] {
        if !group.contains_key(center) {
            continue;
        }
        let c = origin(m, center);
        let delta = [0, 1].map(|i| setup(m, sub(get(center, i), c.clone())));
        merged.insert(center, c);
        let shift = |i: usize| delta[i].clone();
        // The stored residual is a mean, not a sum. Retain its cross
        // term when translating each scaled sum of squares to the new center.
        let term = |i| mul(weight(i), add(shift(i), get(residual, i)));
        merged.insert(residual, add(term(0), term(1)));
        let radius = |i| op("max", [get(scale, i), op("abs", [shift(i)])]);
        let s = setup(m, op("max", [radius(0), radius(1)]));
        merged.insert(scale, s.clone());
        let safe = setup(m, op("ifelse", [op("iszero", [s.clone()]), num(1.0), s]));
        let squares = |i| {
            let norm = mul(div(get(scale, i), safe.clone()), get(spread, i));
            let d = div(shift(i), safe.clone());
            let r = div(get(residual, i), safe.clone());
            add(
                mul(norm.clone(), norm),
                mul(n(i), mul(d.clone(), add(d, mul(num(2.0), r)))),
            )
        };
        merged.insert(
            spread,
            op("sqrt", [op("max", [num(0.0), add(squares(0), squares(1))])]),
        );
    }
    merged
}
