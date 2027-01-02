//! Runtime count partitions retain native kernels and endpoint derivatives.

use super::grouped::factor;
use super::multivariate::{shared, vector};
use super::runtime_partition::{Partition, anchors, column};
use super::{Expr, Reducer, map, materialize, num, op, resolve};
use flatppl_core::{Module, Node, NodeId, Scalar, ScalarType};

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<NodeId> {
    if !r.preparing {
        return None;
    }
    let f = factor(m, id, r)?;
    reduce_factor(r, m, &f)
}

pub(super) fn reduce_factor(r: &mut Reducer, m: &mut Module, f: &super::Factor) -> Option<NodeId> {
    if !r.preparing {
        return None;
    }
    if !matches!(m.resolve(f.constructor), "Binomial" | "Geometric") {
        return None;
    }
    let partition = Partition::new(m, f, r, ScalarType::Integer)?;
    if m.resolve(f.constructor) == "Geometric" {
        return geometric(r, m, f, &partition);
    }
    let (counts, outcomes, trials) = binomial_counts(r, m, f, &partition)?;
    let cell = op("indicesof0", [counts.clone()]);
    let width = Expr::Integer(outcomes.into());
    let group = map("div", [cell.clone(), width.clone()]);
    let outcome = map("mod", [cell, width]);
    let empty = map("iszero", [counts.clone()]);
    let mut selected = Vec::new();
    for &(name, value, gathered) in &partition.parameters {
        let value = if gathered {
            let p = op("get0", [Expr::Node(value), group.clone()]);
            map("ifelse", [empty.clone(), num(0.5), p])
        } else {
            Expr::Node(value)
        };
        selected.push((name, value));
    }
    let point = map(
        "ifelse",
        [
            map("equal", [outcome.clone(), Expr::Integer(trials + 1)]),
            Expr::Integer(-1),
            outcome,
        ],
    );
    let point = map("ifelse", [empty, Expr::Integer(0), point]);
    let anchor = anchors(r, m, f, &selected, point);
    let terms = map("mul", [counts, anchor]);
    r.count += 1;
    r.rule = Some(("runtime grouped Binomial outcomes", None));
    Some(materialize(m, op("sum", [terms])))
}

pub(super) fn binomial_counts(
    r: &mut Reducer,
    m: &mut Module,
    f: &super::Factor,
    partition: &Partition,
) -> Option<(Expr, u32, i64)> {
    let trials = f
        .parameters
        .iter()
        .find(|(name, _)| m.resolve(*name) == "n")?;
    let trials = r.scalar(m, trials.1)?;
    if !r.data_only(m, trials) {
        return None;
    }
    let Node::Lit(Scalar::Int(trials)) = *m.node(resolve(m, trials, &r.boundary)) else {
        return None;
    };
    if !(1..=63).contains(&trials) {
        return None;
    }
    let outcomes = trials as u32 + 2;
    let bins = partition.labels.groups.checked_mul(outcomes)?;
    if bins > 256 && bins >= partition.count {
        return None;
    }
    // One extra outcome holds every off-support integer. Clamp before adding
    // the group code, so i64 extremes never overflow integer arithmetic.
    let y = Expr::Node(f.observed);
    let supported = map(
        "land",
        [
            map("ge", [y.clone(), Expr::Integer(0)]),
            map("le", [y.clone(), Expr::Integer(trials)]),
        ],
    );
    let outcome = map("ifelse", [supported, y, Expr::Integer(trials + 1)]);
    let mut keys = partition.keys(m, f.observed).to_vec();
    keys.push(materialize(m, Expr::Integer(trials)));
    let counts = r.summary_for(
        m,
        &keys,
        "runtime_binomial_outcomes",
        partition.outcomes(outcomes, outcome),
    );
    Some((counts, outcomes, trials))
}

fn geometric(
    r: &mut Reducer,
    m: &mut Module,
    f: &super::Factor,
    partition: &Partition,
) -> Option<NodeId> {
    let [(name, probability, _)] = *partition.parameters else {
        return None;
    };
    let (lo, hi) = super::regression::bounds(m, probability, r)?;
    // Native Geometric currently returns NaN at p=1,k=0. Keep that endpoint
    // on the original path, and prove all summed probability gradients finite.
    if lo <= 0.0
        || (lo as f32) < f32::MIN_POSITIVE
        || hi >= 1.0
        || (hi as f32) >= 1.0
        || f64::from(partition.count) * (1.0 / lo + i64::MAX as f64 / (1.0 - hi))
            > f64::from(f32::MAX) / 128.0
    {
        return None;
    }
    let keys = partition.keys(m, f.observed);
    let counts = partition.counts(r, m);
    let (all_valid, supported_counts, safe) = supported_rows(r, m, f, partition);
    let totals = partition.sum(map("real", [safe]));
    let statistics = r.summary_for(
        m,
        &keys,
        "runtime_geometric_statistics",
        op(
            "colstack",
            [vector([map("real", [supported_counts]), totals])],
        ),
    );
    let p = shared(
        m,
        map(
            "ifelse",
            [map("iszero", [counts]), num(0.5), Expr::Node(probability)],
        ),
    );
    let anchor = anchors(r, m, f, &[(name, p.clone())], Expr::Integer(0));
    let term = map(
        "add",
        [
            map("mul", [column(&statistics, 1), anchor]),
            map(
                "mul",
                [column(&statistics, 2), map("log1p", [map("neg", [p])])],
            ),
        ],
    );
    let result = op("sum", [term]);
    let penalty = op(
        "ifelse",
        [all_valid, num(0.0), op("neg", [Expr::Constant("inf")])],
    );
    r.count += 1;
    r.rule = Some(("runtime grouped Geometric statistics", None));
    Some(materialize(m, op("add", [result, penalty])))
}

pub(super) fn supported_rows(
    r: &mut Reducer,
    m: &mut Module,
    f: &super::Factor,
    partition: &Partition,
) -> (Expr, Expr, Expr) {
    let valid = shared(m, map("ge", [Expr::Node(f.observed), Expr::Integer(0)]));
    let all_valid = r.summary(
        m,
        f.observed,
        "count_nonnegative",
        op("lall", [valid.clone()]),
    );
    let supported = shared(m, partition.labels.sum(map("integer", [valid.clone()])));
    let safe = shared(
        m,
        map("ifelse", [valid, Expr::Node(f.observed), Expr::Integer(0)]),
    );
    (all_valid, supported, safe)
}
