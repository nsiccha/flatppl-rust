//! Scattered sufficient statistics for runtime positive-family partitions.

use super::grouped::factor;
use super::multivariate::{shared, vector};
use super::regression::bounds;
use super::runtime_partition::{anchors, column};
use super::{Expr, Reducer, complement_relative_log, map, materialize, num, op, relative_log};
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
    let family = m.resolve(f.constructor).to_owned();
    if !matches!(family.as_str(), "Exponential" | "Gamma" | "Beta") {
        return None;
    }
    let partition = super::runtime_partition::Partition::new(m, f, r, ScalarType::Real)?;
    let n = partition.count;
    let parameters = &partition.parameters;
    let (lo, hi) = bounds(m, f.observed, r)?;
    // Bound both primal arithmetic and first derivatives in f32. The same
    // portable expression is also emitted in f64. Native anchors retain the
    // family's normalization instead of subtracting large log-gamma terms.
    let magnitude = lo.abs().max(hi.abs()).max(1.0);
    let mut work = magnitude;
    let mut minimum_parameter = f64::INFINITY;
    let mut maximum_parameter: f64 = 1.0;
    for &(name, value, _) in parameters {
        let (a, b) = bounds(m, value, r)?;
        if a <= 0.0 || (a as f32) < f32::MIN_POSITIVE {
            return None;
        }
        // At high concentration the native f32 log-gamma cancellation is
        // observation-dependent. Relocating its anchor needs a separate proof.
        if matches!(m.resolve(name), "shape" | "alpha" | "beta") && b > 64.0 {
            return None;
        }
        work = work.max(b * (1.0 + b.ln().abs() + magnitude)).max(1.0 / a);
        minimum_parameter = minimum_parameter.min(a);
        maximum_parameter = maximum_parameter.max(b);
    }
    if family != "Exponential" && (lo <= 0.0 || (lo as f32) < f32::MIN_POSITIVE) {
        return None;
    }
    if family == "Beta" && (hi >= 1.0 || (hi as f32) >= 1.0) {
        return None;
    }
    if family == "Exponential" && lo < 0.0 {
        return None;
    }
    work = work.max(maximum_parameter / minimum_parameter);
    if family != "Exponential" {
        work = work.max(maximum_parameter * (lo.ln().abs() + hi.ln().abs() + 1.0));
    }
    if family == "Beta" {
        work = work.max(maximum_parameter * (1.0 - hi).ln().abs());
    }
    if !work.is_finite() || f64::from(n) * work > f64::from(f32::MAX) / 128.0 {
        return None;
    }
    let keys = partition.keys(m, f.observed);
    let groups = &partition.labels;
    let counts = partition.counts(r, m);
    let values = Expr::Node(f.observed);
    let stats = if family == "Exponential" {
        let total = partition.sum(values);
        r.summary_for(m, &keys, "runtime_exponential_statistics", total)
    } else {
        // Clamp the refined mean to the proved interior interval, including
        // empty groups. Only actual observations enter either logarithm.
        let (mean, _) = groups.mean(m, values.clone(), counts.clone(), n);
        let centers = shared(m, map("max", [num(lo), map("min", [num(hi), mean])]));
        let center = shared(m, groups.rows(centers.clone()));
        let logs = |body| {
            Expr::Cells(
                Box::new(body),
                Box::new(values.clone()),
                vec![center.clone()],
            )
        };
        let first = partition.sum(logs(relative_log(Expr::Local, Expr::Held(0))));
        let (name, second) = if family == "Gamma" {
            (
                "runtime_gamma_statistics",
                partition.sum(map("sub", [values, center])),
            )
        } else {
            (
                "runtime_beta_statistics",
                partition.sum(logs(complement_relative_log(Expr::Local, Expr::Held(0)))),
            )
        };
        r.summary_for(
            m,
            &keys,
            name,
            op("colstack", [vector([centers, first, second])]),
        )
    };
    let empty = map("iszero", [counts.clone()]);
    let selected = parameters
        .iter()
        .map(|&(name, value, _)| {
            let safe = shared(
                m,
                map("ifelse", [empty.clone(), num(1.), Expr::Node(value)]),
            );
            (name, safe)
        })
        .collect::<Vec<_>>();
    let point = if family == "Exponential" {
        num(0.)
    } else {
        column(&stats, 1)
    };
    let anchor = anchors(r, m, f, &selected, point);
    let parameter = |name: &str| {
        selected
            .iter()
            .find(|(key, _)| m.resolve(*key) == name)
            .map(|(_, x)| x.clone())
    };
    let result = map("mul", [counts, anchor]);
    let result = match family.as_str() {
        "Gamma" => map(
            "sub",
            [
                map(
                    "add",
                    [
                        result,
                        map(
                            "mul",
                            [
                                map("sub", [parameter("shape")?, num(1.0)]),
                                column(&stats, 2),
                            ],
                        ),
                    ],
                ),
                map("mul", [parameter("rate")?, column(&stats, 3)]),
            ],
        ),
        "Beta" => map(
            "add",
            [
                result,
                map(
                    "add",
                    [
                        map(
                            "mul",
                            [
                                map("sub", [parameter("alpha")?, num(1.0)]),
                                column(&stats, 2),
                            ],
                        ),
                        map(
                            "mul",
                            [
                                map("sub", [parameter("beta")?, num(1.0)]),
                                column(&stats, 3),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        _ => map("sub", [result, map("mul", [parameter("rate")?, stats])]),
    };
    let result = op("sum", [result]);
    r.count += 1;
    r.rule = Some(("runtime grouped positive-family statistics", None));
    Some(materialize(m, result))
}
