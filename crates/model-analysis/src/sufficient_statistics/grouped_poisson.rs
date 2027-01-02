//! Runtime Poisson partitions use native data-centered primitive anchors.

use super::grouped::factor;
use super::multivariate::{shared, vector};
use super::regression::bounds;
use super::runtime_partition::{Partition, anchors, column};
use super::{Expr, Reducer, map, materialize, num, op, relative_log};
use flatppl_core::{Module, NodeId, ScalarType};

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
    if m.resolve(f.constructor) != "Poisson" {
        return None;
    }
    let partition = Partition::new(m, f, r, ScalarType::Integer)?;
    let [(name, rate, _)] = *partition.parameters else {
        return None;
    };
    let (lo, hi) = bounds(m, rate, r)?;
    // A positive lower bound excludes the primitive's distinct zero-rate
    // adjoint, and prevents overflowing opposite-signed centered derivatives.
    let maximum_total = f64::from(partition.count) * i64::MAX as f64;
    if lo <= 0.0
        || (lo as f32) < f32::MIN_POSITIVE
        || !hi.is_finite()
        || (maximum_total / lo).max(f64::from(partition.count) * hi) > f64::from(f32::MAX) / 128.0
    {
        return None;
    }
    let keys = partition.keys(m, f.observed);
    let groups = &partition.labels;
    let counts = partition.counts(r, m);
    let (all_valid, supported, safe) = super::grouped_counts::supported_rows(r, m, f, &partition);
    // Any integer anchor gives the same likelihood ratio. Round a refined
    // mean to keep the residual small even for tightly clustered large counts.
    let values = shared(m, map("real", [safe.clone()]));
    let (mean, _) = groups.mean(m, values.clone(), counts.clone(), partition.count);
    let reference = shared(m, map("max", [mean.clone(), num(1.)]));
    // real(maxint) rounds up to an out-of-range power of two in either
    // precision. Reuse the integer maximum before converting at this edge.
    let maximum = shared(m, op("maximum", [values.clone()]));
    let positions = map("real", [op("indicesof", [safe.clone()])]);
    let first = op(
        "minimum",
        [map(
            "ifelse",
            [
                map("ge", [values.clone(), maximum.clone()]),
                positions,
                num(partition.count.into()),
            ],
        )],
    );
    let largest = op("get", [safe.clone(), op("integer", [op("round", [first])])]);
    let rounded = shared(m, map("round", [map("max", [mean, num(0.)])]));
    let upper = shared(m, map("ge", [rounded.clone(), maximum]));
    let interior = map("ifelse", [upper.clone(), num(0.), rounded]);
    let centers = r.summary_for(
        m,
        &keys,
        "runtime_poisson_centers",
        map(
            "ifelse",
            [upper, largest, map("integer", [map("round", [interior])])],
        ),
    );
    let parameter = materialize(m, Expr::Held(0));
    let anchor = r.anchor(m, f, &[(name, parameter)], Expr::Local);
    let scores = |x, rate| Expr::Cells(Box::new(anchor.clone()), Box::new(x), vec![rate]);
    let rows = scores(safe, groups.rows(reference.clone()));
    let centered = groups.rows(scores(centers.clone(), reference.clone()));
    let valid = shared(m, map("ge", [Expr::Node(f.observed), Expr::Integer(0)]));
    let difference =
        |x, y| partition.sum(map("ifelse", [valid.clone(), map("sub", [x, y]), num(0.)]));
    let correction = difference(rows, centered);
    let residual = difference(values, groups.rows(map("real", [centers.clone()])));
    let statistics = r.summary_for(
        m,
        &keys,
        "runtime_poisson_statistics",
        op(
            "colstack",
            [vector([
                reference,
                map("real", [supported]),
                correction,
                residual,
            ])],
        ),
    );
    let parameter = shared(
        m,
        map(
            "ifelse",
            [map("iszero", [counts]), num(1.), Expr::Node(rate)],
        ),
    );
    let anchor = anchors(r, m, f, &[(name, parameter.clone())], centers);
    let anchor = shared(m, anchor);
    let finite = map("isfinite", [anchor.clone()]);
    let base = map("mul", [column(&statistics, 2), anchor]);
    let reference = column(&statistics, 1);
    let residual = column(&statistics, 4);
    let active = map(
        "land",
        [
            finite.clone(),
            map("lnot", [map("iszero", [residual.clone()])]),
        ],
    );
    let safe_rate = map("ifelse", [active, parameter, reference.clone()]);
    let adjustment = map("mul", [residual, relative_log(safe_rate, reference)]);
    let corrected = map(
        "add",
        [
            base.clone(),
            map("add", [column(&statistics, 3), adjustment]),
        ],
    );
    let result = op("sum", [map("ifelse", [finite, corrected, base])]);
    let penalty = op(
        "ifelse",
        [all_valid, num(0.0), op("neg", [Expr::Constant("inf")])],
    );
    r.count += 1;
    r.rule = Some(("runtime grouped Poisson anchors", None));
    Some(materialize(m, op("add", [result, penalty])))
}
