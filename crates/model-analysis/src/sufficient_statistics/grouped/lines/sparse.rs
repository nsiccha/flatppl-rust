//! Gaussian regression on occupied tuples of indexed coefficients.
use super::super::{fixed_indices, gather_parts, partition};
use crate::sufficient_statistics::grouped_moments::{Groups, MAX_ROWS};
use crate::sufficient_statistics::multivariate::{shared, vector};
use crate::sufficient_statistics::regression::setup;
use crate::sufficient_statistics::runtime_partition::size;
use crate::sufficient_statistics::{
    Expr, Factor, GroupPartition, Reducer, map, materialize, num, op, operation, resolve,
};
use flatppl_core::{Dim, Module, NodeId, ScalarType, Type};

struct Term {
    column: usize,
    coefficient: NodeId,
    axis: Option<usize>,
    negative: bool,
}

#[derive(Default)]
struct Design {
    axes: Vec<Groups>,
    columns: Vec<NodeId>,
    terms: Vec<Term>,
}

// Stop at scalar subexpressions and coefficient arrays. Their parameterization
// stays in the live graph, including non-centred group effects.
fn design(m: &mut Module, r: &Reducer, mu: NodeId, n: u32) -> Option<Design> {
    let mut result = Design::default();
    let mut stack = vec![(mu, 0, false)];
    // Bound expansion of shared sums, as in ordinary regression.
    for _ in 0..128 {
        let Some((id, column, negative)) = stack.pop() else {
            return (!result.axes.is_empty()).then_some(result);
        };
        let id = resolve(m, id, &r.boundary);
        let (coefficient, axis) = if matches!(
            m.type_of(id),
            Some(Type::Scalar(ScalarType::Real | ScalarType::Integer))
        ) {
            (id, None)
        } else if let Some((array, indices, origin)) = gather_parts(m, id, r) {
            let groups = size(m, array, ScalarType::Real)?;
            if groups == 0
                || size(m, indices, ScalarType::Integer)? != n
                || !r.data_only(m, indices)
            {
                return None;
            }
            let axis = result
                .axes
                .iter()
                .position(|p| {
                    p.groups == groups
                        && p.origin == origin
                        && r.data_key(m, p.indices) == r.data_key(m, indices)
                })
                .unwrap_or_else(|| {
                    result.axes.push(Groups {
                        indices,
                        origin,
                        groups,
                    });
                    result.axes.len() - 1
                });
            (array, Some(axis))
        } else {
            if size(m, id, ScalarType::Real)? != n {
                return None;
            }
            match operation(m, id)? {
                (sign @ ("add" | "sub"), &[a, b]) => {
                    stack.push((b, column, negative ^ (sign == "sub")));
                    stack.push((a, column, negative));
                }
                ("neg", &[a]) => stack.push((a, column, !negative)),
                ("mul", &[a, b]) if column == 0 => {
                    if let Some(Type::Array { shape, elem }) = m.type_of(a)
                        && **elem == Type::Scalar(ScalarType::Real)
                        && let [Dim::Static(rows), Dim::Static(width)] = **shape
                        && rows == n
                        && (1..=8).contains(&width)
                        && size(m, b, ScalarType::Real) == Some(width)
                        && r.data_only(m, a)
                    {
                        for j in 1..=width {
                            let j = Expr::Integer(j.into());
                            let x = materialize(
                                m,
                                op("get", [Expr::Node(a), Expr::Constant("all"), j.clone()]),
                            );
                            let beta = materialize(m, op("get", [Expr::Node(b), j]));
                            result.columns.push(x);
                            result.terms.push(Term {
                                column: result.columns.len(),
                                coefficient: beta,
                                axis: None,
                                negative,
                            });
                        }
                        continue;
                    }
                    let (x, beta) = [(a, b), (b, a)].into_iter().find(|&(x, _)| {
                        r.data_only(m, x)
                            && (size(m, x, ScalarType::Real) == Some(n)
                                || size(m, x, ScalarType::Integer) == Some(n))
                    })?;
                    // Keep separate products separate. Adding coefficients
                    // before multiplying by a small column can overflow.
                    result.columns.push(x);
                    stack.push((beta, result.columns.len(), negative));
                }
                _ => return None,
            }
            continue;
        };
        result.terms.push(Term {
            column,
            coefficient,
            axis,
            negative,
        });
    }
    None
}

struct Cells {
    groups: Groups,
    selectors: Vec<Expr>,
    report: Option<GroupPartition>,
}

fn cells(m: &mut Module, r: &Reducer, axes: &[Groups], limit: usize, n: usize) -> Option<Cells> {
    // Literal selectors need space proportional to the occupied tuples,
    // even if the Cartesian product of the levels exceeds the index range.
    let mut columns = Vec::new();
    for p in axes {
        if let Some(mut labels) = fixed_indices(m, p.indices, r) {
            if labels.len() != n {
                return None;
            }
            for label in &mut labels {
                *label = label.checked_add(1 - p.origin)?;
                if !(1..=i64::from(p.groups)).contains(label) {
                    return None;
                }
            }
            columns.push(labels);
        }
    }
    if columns.len() == axes.len() {
        let labels = columns.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let buckets = partition(&labels, n);
        if buckets.len() > limit {
            return None;
        }
        let mut inverse = vec![0; n];
        for (i, (_, rows)) in buckets.iter().enumerate() {
            for &j in rows {
                inverse[j] = i as i64 + 1;
            }
        }
        let indices = materialize(m, vector(inverse.into_iter().map(Expr::Integer)));
        let selectors = (0..axes.len())
            .map(|i| {
                shared(
                    m,
                    vector(buckets.iter().map(|(key, _)| Expr::Integer(key[i]))),
                )
            })
            .collect();
        return Some(Cells {
            groups: Groups {
                indices,
                origin: 1,
                groups: buckets.len() as u32,
            },
            selectors,
            report: Some(GroupPartition {
                observations: n,
                groups: buckets.len(),
                singletons: buckets.iter().filter(|(_, rows)| rows.len() == 1).count(),
            }),
        });
    }

    // Runtime summary shapes are static. Only use a product of extents if
    // it still compresses the data. Validate each label *before* flattening,
    // since an out-of-range pair can encode a valid linear index.
    let groups = axes.iter().try_fold(1u32, |n, p| n.checked_mul(p.groups))?;
    if groups as usize > limit {
        return None;
    }
    if let [axis] = axes {
        return Some(Cells {
            groups: Groups { ..*axis },
            selectors: vec![],
            report: None,
        });
    }
    let mut stride = 1;
    let mut selectors = Vec::new();
    let mut index = Expr::Integer(1);
    for p in axes {
        let labels = op(
            "indicesof0",
            [op(
                "fill",
                [Expr::Integer(0), Expr::Integer(p.groups.into())],
            )],
        );
        let label = p.rows(labels);
        index = map(
            "add",
            [index, map("mul", [label, Expr::Integer(i64::from(stride))])],
        );
        selectors.push(shared(
            m,
            vector((0..groups).map(|i| Expr::Integer(i64::from(i / stride % p.groups + 1)))),
        ));
        stride *= p.groups;
    }
    Some(Cells {
        groups: Groups {
            indices: materialize(m, index),
            origin: 1,
            groups,
        },
        selectors,
        report: None,
    })
}

fn nonzero(x: Expr) -> Expr {
    map("ifelse", [map("iszero", [x.clone()]), num(1.), x])
}

// Use a power of two only when a scatter of absolute values could overflow.
fn center(m: &mut Module, g: &Groups, n: u32, counts: Expr, x: Expr) -> (Expr, Expr, Expr, Expr) {
    let shift = 8. * f64::from(n.next_power_of_two());
    let max = op("maximum", [map("abs", [x.clone()])]);
    let scale = setup(
        m,
        op(
            "ifelse",
            [
                op("gt", [max, num(f64::from(f32::MAX) / shift)]),
                num(shift),
                num(1.),
            ],
        ),
    );
    let (mean, low, values) = g.center(m, map("divide", [x, scale.clone()]), counts, n);
    (
        map("mul", [mean, scale.clone()]),
        map("mul", [low, scale.clone()]),
        setup(m, values),
        scale,
    )
}

fn direction(m: &mut Module, g: &Groups, x: Expr) -> (Expr, Expr) {
    // Scale by the L1 norm before squaring. A zero column stays zero.
    let scale = setup(m, g.sum(map("abs", [x.clone()])));
    let v = setup(m, map("divide", [x, g.rows(nonzero(scale.clone()))]));
    let norm = setup(m, map("sqrt", [g.sum(map("mul", [v.clone(), v.clone()]))]));
    (
        map("divide", [v, g.rows(nonzero(norm.clone()))]),
        map("mul", [scale, norm]),
    )
}

// A correction pass retains small residuals near a fit.
fn project(m: &mut Module, g: &Groups, q: Expr, col: &mut Expr) -> Expr {
    let mut step = || {
        let b = setup(m, g.sum(map("mul", [q.clone(), col.clone()])));
        *col = setup(
            m,
            map(
                "sub",
                [col.clone(), map("mul", [q.clone(), g.rows(b.clone())])],
            ),
        );
        b
    };
    map("add", [step(), step()])
}

// Apply modified Gram-Schmidt inside each cell. The score uses split
// centres and the upper triangle of R, normalized by sqrt(count).
fn factors(m: &mut Module, g: &Groups, n: u32, counts: Expr, mut data: Vec<Expr>) -> Expr {
    let y = data.pop().unwrap();
    let mut hi = Vec::new();
    let mut lo = Vec::new();
    let mut centered = Vec::new();
    let mut scales = Vec::new();
    for x in &data {
        let (mean, low, values, scale) = center(m, g, n, counts.clone(), x.clone());
        hi.push(mean);
        lo.push(low);
        centered.push(values);
        scales.push(scale);
    }
    let root = shared(m, map("sqrt", [nonzero(counts.clone())]));
    let rms = |x: Expr, scale: Expr| map("mul", [map("divide", [x, root.clone()]), scale]);
    let mut qs = Vec::new();
    let mut rows = Vec::new();
    for i in 0..centered.len() {
        let (q, length) = direction(m, g, centered[i].clone());
        let q = setup(m, q);
        let mut row = vec![setup(m, rms(length, scales[i].clone()))];
        for (j, col) in centered.iter_mut().enumerate().skip(i + 1) {
            let b = project(m, g, q.clone(), col);
            row.push(setup(m, rms(b, scales[j].clone())));
        }
        qs.push(q);
        rows.push(row);
    }

    // Subtract a fitted reference in observation space before compressing.
    // Avoid subtracting two rounded projections at an exact fit. Ill-scaled
    // pivots may discard a reference, never a direction of the model.
    let mut residual = y.clone();
    let mut reference = vec![num(0.); data.len()];
    if !data.is_empty() {
        let (mean, _, dy, unit) = center(m, g, n, counts.clone(), y.clone());
        // A reference many times larger than the response spread only
        // amplifies rounding. Similarly keep large intercepts intact.
        let bound = setup(m, map("mul", [num(8.), g.sum(map("abs", [dy.clone()]))]));
        let safe = map(
            "land",
            [
                map("isfinite", [bound.clone()]),
                map(
                    "le",
                    [
                        map("mul", [map("abs", [mean]), counts.clone()]),
                        bound.clone(),
                    ],
                ),
            ],
        );
        let limit = setup(m, map("ifelse", [safe, bound, num(0.)]));
        let magnitudes = data
            .iter()
            .map(|x| setup(m, g.sum(map("abs", [x.clone()]))))
            .collect::<Vec<_>>();
        let mut rhs_data = dy;
        let mut rhs_unit = unit;
        // Correct the triangular solve once using the actual row residuals.
        for pass in 0..2 {
            let mut delta = vec![num(0.); data.len()];
            residual = y.clone();
            for i in (0..data.len()).rev() {
                let mut rhs = rms(
                    g.sum(map("mul", [qs[i].clone(), rhs_data.clone()])),
                    rhs_unit.clone(),
                );
                for (b, t) in delta[i + 1..].iter().zip(&rows[i][1..]) {
                    rhs = map("sub", [rhs, map("mul", [t.clone(), b.clone()])]);
                }
                let pivot = rows[i][0].clone();
                let change = map("divide", [rhs, nonzero(pivot.clone())]);
                let b = setup(m, map("add", [reference[i].clone(), change]));
                let size = map("mul", [map("abs", [b.clone()]), magnitudes[i].clone()]);
                let valid = map(
                    "land",
                    [
                        map("gt", [pivot, num(0.)]),
                        map("le", [size, limit.clone()]),
                    ],
                );
                let b = setup(m, map("ifelse", [valid, b, reference[i].clone()]));
                delta[i] = map("sub", [b.clone(), reference[i].clone()]);
                residual = setup(
                    m,
                    map(
                        "sub",
                        [residual, map("mul", [data[i].clone(), g.rows(b.clone())])],
                    ),
                );
                reference[i] = b;
            }
            if pass == 0 {
                (_, _, rhs_data, rhs_unit) = center(m, g, n, counts.clone(), residual.clone());
            }
        }
    }
    let (mean, low, mut dy, unit) = center(m, g, n, counts, residual);
    hi.push(mean);
    lo.push(low);
    let mut stats = reference;
    stats.extend(hi);
    stats.extend(lo);
    for (row, q) in rows.into_iter().zip(qs) {
        stats.extend(row);
        stats.push(rms(project(m, g, q, &mut dy), unit.clone()));
    }
    stats.push(rms(direction(m, g, dy).1, unit));
    op("colstack", [vector(stats)])
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, f: &Factor) -> Option<NodeId> {
    let field = |key| {
        f.parameters
            .iter()
            .copied()
            .find(|&(name, _)| m.resolve(name) == key)
    };
    let (mu_name, mu) = field("mu")?;
    let (sigma_name, sigma) = field("sigma")?;
    let sigma = r.scalar(m, sigma)?;
    let n = size(m, f.observed, ScalarType::Real)?;
    if !(4..=MAX_ROWS).contains(&n) || !r.data_only(m, f.observed) {
        return None;
    }
    let design = design(m, r, mu, n)?;
    // A compact upper triangle, two centre vectors and a count per cell.
    // Avoid expanding wide models or nearly unique observations.
    let p = design.columns.len() + 1;
    if p > 9 || (p == 1 && design.terms.len() == 1) {
        return None;
    }
    let limit = n as usize / (p * (p + 1) / 2 + 3 * p);
    let cells = cells(m, r, &design.axes, limit, n as usize)?;
    let g = cells.groups;
    let counts = g.counts(m, r, n);
    let empty = shared(m, map("iszero", [counts.clone()]));
    let mut coefficients = vec![None; p];
    for term in design.terms {
        let i = term.column;
        let mut b = Expr::Node(term.coefficient);
        if let Some(axis) = term.axis {
            if !cells.selectors.is_empty() {
                b = op("get", [b, cells.selectors[axis].clone()]);
            }
            if cells.report.is_none() {
                b = map("ifelse", [empty.clone(), num(0.), b]);
            }
        }
        coefficients[i] = Some(match coefficients[i].take() {
            Some(prev) => map(if term.negative { "sub" } else { "add" }, [prev, b]),
            None if term.negative => map("neg", [b]),
            None => b,
        });
    }
    let mut coefficients = coefficients
        .into_iter()
        .map(|x| shared(m, x.unwrap_or_else(|| num(0.))));
    let intercept = coefficients.next()?;
    let slopes = coefficients.collect::<Vec<_>>();
    let y = Expr::Node(f.observed);
    let finite = map("isfinite", [y.clone()]);
    let valid = r.summary(m, f.observed, "all_finite", op("lall", [finite.clone()]));
    let minimum = r.summary(m, f.observed, "minimum", op("minimum", [y.clone()]));
    let mut data = design
        .columns
        .into_iter()
        .map(|x| {
            if size(m, x, ScalarType::Integer).is_some() {
                map("real", [Expr::Node(x)])
            } else {
                Expr::Node(x)
            }
        })
        .collect::<Vec<_>>();
    data.push(shared(m, map("ifelse", [finite, y, num(0.)])));
    let stats = factors(m, &g, n, counts.clone(), data);
    let stats = r.summary_for(m, &[mu, f.observed], "grouped_gaussian_factor", stats);
    let mut j = 0;
    let mut next = || {
        j += 1;
        op(
            "get",
            [stats.clone(), Expr::Constant("all"), Expr::Integer(j)],
        )
    };
    let slopes = slopes
        .into_iter()
        .map(|b| shared(m, map("sub", [b, next()])))
        .collect::<Vec<_>>();
    let mut residual = |m: &mut Module, start: Expr, i: usize, center: bool| {
        let row = slopes[i..]
            .iter()
            .map(|b| map("mul", [b.clone(), next()]))
            .collect::<Vec<_>>();
        let response = next();
        let mut v = shared(m, map("sub", [start.clone(), response.clone()]));
        // TwoDiff retains a small response while large intercept and slope
        // terms cancel, and a small intercept in the opposite arrangement.
        let correction = (center && !row.is_empty()).then(|| {
            let part = shared(m, map("sub", [start.clone(), v.clone()]));
            let a = map("sub", [start, map("add", [v.clone(), part.clone()])]);
            let b = map("sub", [part, response]);
            map("add", [a, b])
        });
        for value in row {
            v = map("add", [v, value])
        }
        if let Some(low) = correction {
            map("add", [v, low])
        } else {
            v
        }
    };
    // Halve before accumulation. The log-density can be representable
    // even when the unscaled sum of squares is not.
    let half_square = |m: &mut Module, x| {
        let z = shared(m, map("divide", [x, Expr::Node(sigma)]));
        map("mul", [map("mul", [num(0.5), z.clone()]), z])
    };
    let location = residual(m, intercept, 0, true);
    let location = residual(m, location, 0, false);
    // Mask a shared intercept before dividing. Its empty-cell quotient can
    // overflow even when every occupied cell is an exact fit.
    let mut loss = half_square(m, map("ifelse", [empty, num(0.), location]));
    for i in 0..p {
        let v = residual(m, num(0.), i, false);
        loss = map("add", [loss, half_square(m, v)]);
    }
    let total = op("sum", [map("mul", [counts, loss])]);
    let zero = materialize(m, num(0.));
    let anchor = r.anchor(m, f, &[(mu_name, zero), (sigma_name, sigma)], num(0.));
    let score = op("sub", [op("mul", [num(f64::from(n)), anchor]), total]);
    let score = op("ifelse", [valid, score, op("neg", [Expr::Constant("inf")])]);
    r.count += g.groups as usize;
    r.rule = Some(("sparse grouped Gaussian regression", cells.report));
    Some(materialize(
        m,
        op("ifelse", [op("isnan", [minimum.clone()]), minimum, score]),
    ))
}
