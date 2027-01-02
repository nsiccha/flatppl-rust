//! Separate a bounded sum of products into fixed scalar, vector or matrix
//! summaries and live coefficients. Never expand a residual square into
//! signed raw moments. Regression gets first choice of the centred form.

use super::multivariate::{dot, real_shape};
use super::{
    Expr, Module, NodeId, Reducer, call, map, materialize, num, op, operation, relative_log,
    resolve,
};
use flatppl_core::{Dim, Node, Scalar, ScalarType, Type, ValueSet};

#[derive(Clone, Copy)]
struct Factor {
    id: NodeId,
    divisor: bool,
}

#[derive(Clone, Default)]
struct Term {
    columns: Vec<Factor>,
    scalars: Vec<Factor>,
    designs: Vec<(NodeId, NodeId)>,
    negative: bool,
    distributed: bool,
    check_signs: bool,
}

fn product(left: &[Term], right: &[Term]) -> Option<Vec<Term>> {
    if left.len() * right.len() > 32 {
        return None;
    }
    let mut out = Vec::new();
    for x in left {
        for y in right {
            if x.designs.len() + y.designs.len() > 2
                || x.scalars.len() + y.scalars.len() > 4
                || x.columns.len() + y.columns.len() > 8
            {
                return None;
            }
            let mut term = x.clone();
            term.columns.extend(&y.columns);
            term.scalars.extend(&y.scalars);
            term.designs.extend(&y.designs);
            term.negative ^= y.negative;
            term.distributed |= y.distributed || (left.len() > 1 && right.len() > 1);
            out.push(term);
        }
    }
    Some(out)
}

// Bound visits as well as output size. A shared node can appear on both
// sides of a product or repeatedly under powers.
fn terms(
    r: &Reducer,
    m: &Module,
    id: NodeId,
    shape: &[Dim],
    budget: &mut usize,
) -> Option<Vec<Term>> {
    *budget = budget.checked_sub(1)?;
    let id = resolve(m, id, &r.boundary);
    let factor = Factor { id, divisor: false };
    match m.type_of(id)? {
        Type::Scalar(ScalarType::Real) => {
            return Some(vec![Term {
                scalars: vec![factor],
                ..Term::default()
            }]);
        }
        Type::Array { elem, shape: dims }
            if **elem == Type::Scalar(ScalarType::Real) && dims.as_ref() == shape => {}
        _ => return None,
    }
    if r.data_only(m, id) {
        return Some(vec![Term {
            columns: vec![factor],
            ..Term::default()
        }]);
    }
    let (name, args) = operation(m, id)?;
    match (name, args) {
        ("add" | "sub", [a, b]) => {
            let mut left = terms(r, m, *a, shape, budget)?;
            let mut right = terms(r, m, *b, shape, budget)?;
            if name == "sub" {
                for t in &mut right {
                    t.negative ^= true;
                }
            }
            left.extend(right);
            (left.len() <= 32).then_some(left)
        }
        ("neg", [x]) => {
            let mut v = terms(r, m, *x, shape, budget)?;
            for t in &mut v {
                t.negative ^= true;
            }
            Some(v)
        }
        ("mul", [x, b])
            if call(m, id, "mul").is_some()
                && matches!(m.type_of(*x)?, Type::Array { .. })
                && matches!(m.type_of(*b)?, Type::Array { .. }) =>
        {
            let [Dim::Static(n)] = shape else { return None };
            let dims = real_shape(m.type_of(*x)?)?;
            let &[rows, p] = dims.as_slice() else {
                return None;
            };
            if rows != *n as usize || real_shape(m.type_of(*b)?)? != [p] || !r.data_only(m, *x) {
                return None;
            }
            Some(vec![Term {
                designs: vec![(*x, *b)],
                ..Term::default()
            }])
        }
        ("mul" | "divide", [x, y]) => {
            let left = terms(r, m, *x, shape, budget)?;
            let mut right = terms(r, m, *y, shape, budget)?;
            if name == "divide" {
                let [t] = right.as_mut_slice() else {
                    return None;
                };
                if !t.designs.is_empty() || t.scalars.len() + t.columns.len() != 1 {
                    return None;
                }
                for f in t.columns.iter_mut().chain(&mut t.scalars) {
                    f.divisor = true;
                }
            }
            product(&left, &right)
        }
        ("pow", [x, _]) | ("abs2", [x]) => {
            let degree = if let [_, n] = args {
                match m.node(resolve(m, *n, &r.boundary)) {
                    Node::Lit(Scalar::Int(n @ 1..=4)) => *n,
                    Node::Lit(Scalar::Real(n)) if matches!(*n, 1. | 2. | 3. | 4.) => *n as i64,
                    _ => return None,
                }
            } else {
                2
            };
            let base = terms(r, m, *x, shape, budget)?;
            (1..degree).try_fold(base.clone(), |acc, _| product(&acc, &base))
        }
        _ => None,
    }
}

/// A promoted literal can be replaced by the caller. Trust declared
/// bounds or actual literal cells, never the default value of an input.
pub(super) fn range(r: &Reducer, m: &Module, id: NodeId) -> Option<(f64, f64)> {
    let id = resolve(m, id, &r.boundary);
    match m.node(id) {
        Node::Lit(Scalar::Real(x)) if x.is_finite() => return Some((*x, *x)),
        Node::Lit(Scalar::Int(n)) => return Some((*n as f64, *n as f64)),
        _ => {}
    }
    match operation(m, id) {
        Some(("neg", [x])) => return range(r, m, *x).map(|(lo, hi)| (-hi, -lo)),
        Some(("rowstack" | "colstack", [x])) => return range(r, m, *x),
        Some(("vector", xs)) => {
            return xs
                .iter()
                .try_fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &cell| {
                    let (a, b) = range(r, m, cell)?;
                    Some((lo.min(a), hi.max(b)))
                });
        }
        _ => {}
    }
    match declared_cell(r, m, id)? {
        ValueSet::UnitInterval => Some((0.0, 1.0)),
        ValueSet::Interval(lo, hi) if lo.is_finite() && hi.is_finite() => Some((*lo, *hi)),
        _ => None,
    }
}

pub(super) fn declared_cell<'a>(r: &Reducer, m: &'a Module, id: NodeId) -> Option<&'a ValueSet> {
    let source = match m.node(id) {
        Node::Ref(x) if r.boundary.contains(&x.name) => m.binding(m.binding_by_name(x.name)?).rhs,
        _ => id,
    };
    if !["external", "elementof", "load_data"]
        .iter()
        .any(|name| call(m, source, name).is_some())
    {
        return None;
    }
    let mut set = m.valueset_of(id);
    while let Some(ValueSet::CartPow(cell, _)) = set {
        set = Some(cell);
    }
    set
}

fn magnitude(f: Factor, r: &Reducer, m: &Module, positive: bool) -> Option<(f64, f64)> {
    let (lo, hi) = range(r, m, f.id)?;
    if positive && lo < 0.0 {
        return None;
    }
    let min = if lo > 0.0 {
        lo
    } else if hi < 0.0 {
        -hi
    } else {
        0.0
    };
    let max = lo.abs().max(hi.abs());
    if f.divisor {
        // The derivative of division squares its denominator.
        if min < f64::from(f32::MIN_POSITIVE.sqrt()) || max > f64::from(f32::MAX.sqrt()) {
            return None;
        }
        Some((max.recip(), min.recip()))
    } else {
        Some((min, max))
    }
}

fn cost_and_bound(r: &Reducer, m: &Module, t: &mut Term, n: usize) -> Option<(usize, f64)> {
    let mut width = 1usize;
    let mut bound = n as f64;
    let mut lower = 1.0;
    for &f in &t.columns {
        let (min, max) = magnitude(f, r, m, t.distributed).or_else(|| {
            // A transformed statistic is already a complete data column.
            // Do not move it across other products or into a denominator.
            if t.distributed || t.columns.len() != 1 || !t.designs.is_empty() || f.divisor {
                return None;
            }
            Some((0.0, super::exponential_family::statistic_bound(r, m, f.id)?))
        })?;
        bound *= max.max(1.0);
        lower *= min.min(1.0);
    }
    for &f in &t.scalars {
        if let Some((_, max)) = magnitude(f, r, m, t.distributed) {
            bound *= max.max(1.0);
            if f.divisor {
                bound *= max.max(1.0);
            }
        } else if !t.distributed
            && t.columns.len() <= 1
            && t.scalars.len() == 1
            && t.designs.is_empty()
            && !f.divisor
        {
            t.check_signs = !t.columns.is_empty() && lower < f64::from(f32::MIN_POSITIVE);
        } else {
            return None;
        }
    }
    for &(x, b) in &t.designs {
        let p = real_shape(m.type_of(b)?)?[0];
        width = width.checked_mul(p)?;
        let (min, max) = magnitude(
            Factor {
                id: x,
                divisor: false,
            },
            r,
            m,
            t.distributed,
        )?;
        lower *= min.min(1.0);
        bound *= max.max(1.0) * p as f64;
        if let Some((a, z)) = range(r, m, b) {
            if t.distributed && a < 0.0 {
                return None;
            }
            bound *= a.abs().max(z.abs()).max(1.0);
        } else if !t.distributed
            && t.designs.len() == 1
            && t.scalars.is_empty()
            && t.columns.len() <= 1
        {
            t.check_signs = true;
        } else {
            return None;
        }
    }
    // A large intervening coefficient can rescue tiny cells that would
    // underflow when multiplied together first, even on a signed interval.
    if t.columns.len() + t.designs.len() > 1
        && lower < f64::from(f32::MIN_POSITIVE)
        && (lower > 0.0 || t.distributed || bound > f64::from(f32::MAX.sqrt()))
    {
        return None;
    }
    if let [(x, b), (z, c)] = t.designs.as_slice()
        && r.data_key(m, *x) == r.data_key(m, *z)
        && r.data_key(m, *b) == r.data_key(m, *c)
    {
        // A Gram form would lose the norm in near-null directions.
        return None;
    }
    Some((width, bound))
}

// For an infinite coefficient, one zero or opposing signs anywhere in
// its column make the original sum NaN. Sign totals are exact up to 2^24.
fn signs(x: Expr) -> Expr {
    let positive = map("gt", [x.clone(), num(0.0)]);
    let negative = map("lt", [x, num(0.0)]);
    map(
        "ifelse",
        [
            positive,
            num(1.0),
            map("ifelse", [negative, num(-1.0), num(0.0)]),
        ],
    )
}

fn with_limits(total: Expr, direction: Expr, coefficient: NodeId, n: usize) -> Expr {
    let same = map("ge", [map("abs", [direction.clone()]), num(n as f64)]);
    let limit = map("ifelse", [same, direction, num(0.0)]);
    map(
        "ifelse",
        [map("isfinite", [Expr::Node(coefficient)]), total, limit],
    )
}

fn first(data: Expr, rank: usize) -> Expr {
    op(
        "get",
        std::iter::once(data).chain((0..rank).map(|_| Expr::Integer(1))),
    )
}

fn scaled(t: &Term, sum: Expr) -> Expr {
    let v = t.scalars.iter().fold(sum, |s, f| {
        op(
            if f.divisor { "divide" } else { "mul" },
            [s, Expr::Node(f.id)],
        )
    });
    if t.negative { op("neg", [v]) } else { v }
}

// Subtract columns sharing a coefficient before summing. Even shifted
// totals can lose a small row difference if the columns vary together.
fn common_slope(r: &mut Reducer, m: &mut Module, terms: &[Term], n: usize) -> Option<Expr> {
    let &[slope] = terms[0].scalars.as_slice() else {
        return None;
    };
    let key = r.data_key(m, slope.id);
    for t in terms {
        let ([x], [a]) = (t.columns.as_slice(), t.scalars.as_slice()) else {
            return None;
        };
        if x.divisor || a.divisor || r.data_key(m, a.id) != key {
            return None;
        }
    }
    let columns = terms.iter().map(|t| {
        let x = Expr::Node(t.columns[0].id);
        if t.negative { map("neg", [x]) } else { x }
    });
    let contrast = columns.clone().reduce(|a, b| map("add", [a, b]))?;
    let data = materialize(m, contrast);
    let mut total = r.summary(m, data, "product_sum", op("sum", [Expr::Node(data)]));
    if range(r, m, slope.id).is_none() {
        // For an infinite slope every original product must have the
        // same nonzero sign, including terms that cancelled in the sum.
        let direction = columns.map(signs).reduce(|a, b| {
            let agree = map("gt", [map("mul", [a, b.clone()]), num(0.0)]);
            map("ifelse", [agree, b, num(0.0)])
        })?;
        let direction = r.summary(m, data, "common_slope_signs", op("sum", [direction]));
        total = with_limits(total, direction, slope.id, n);
    }
    Some(op("mul", [total, Expr::Node(slope.id)]))
}

// X' w and X' diag(w) Z reduce one or two live matrix products without
// creating an n × p × q tensor. Keep the two coefficient vectors intact.
fn contract(
    r: &mut Reducer,
    m: &mut Module,
    t: &Term,
    mut key: Vec<NodeId>,
    weights: Option<Expr>,
    n: usize,
) -> Expr {
    let (x, b) = t.designs[0];
    key.push(x);
    let matrix = op("transpose", [Expr::Node(x)]);
    let v = if let [_, (z, c)] = t.designs.as_slice() {
        key.push(*z);
        let right = match weights {
            None => Expr::Node(*z),
            Some(w) => map(
                "mul",
                [
                    Expr::Node(*z),
                    op("addaxes", [w, Expr::Integer(0), Expr::Integer(1)]),
                ],
            ),
        };
        let cross = r.summary_for(m, &key, "cross_product", op("mul", [matrix, right]));
        op("mul", [cross, Expr::Node(*c)])
    } else {
        let w = weights.unwrap_or_else(|| op("fill", [num(1.0), Expr::Integer(n as i64)]));
        let total = r.summary_for(m, &key, "column_totals", op("mul", [matrix, w.clone()]));
        if t.check_signs {
            let s = op("transpose", [signs(Expr::Node(x))]);
            let direction = r.summary_for(m, &key, "column_signs", op("mul", [s, signs(w)]));
            with_limits(total, direction, b, n)
        } else {
            total
        }
    };
    dot(Expr::Node(b), v)
}

// Keep the small log close to the fitted product. Subtracting separate
// log(x) and -log(a) loses precision when x*a is close to one.
fn log_product(
    r: &mut Reducer,
    m: &mut Module,
    values: NodeId,
    shape: &[Dim],
    n: usize,
) -> Option<Expr> {
    let resolve = |id| resolve(m, id, &r.boundary);
    let read = |id| match operation(m, resolve(id))? {
        ("log", [x]) => Some(resolve(*x)),
        _ => None,
    };
    let (arg, weight) = if let Some(arg) = read(values) {
        (arg, None)
    } else {
        let ("mul", &[a, b]) = operation(m, resolve(values))? else {
            return None;
        };
        [(a, b), (b, a)]
            .into_iter()
            .find_map(|(x, w)| Some((read(x)?, Some(w))))?
    };
    let (name @ ("mul" | "divide"), &[a, b]) = operation(m, arg)? else {
        return None;
    };
    let matches_shape = |id| {
        r.data_only(m, id)
            && matches!(m.type_of(id), Some(Type::Array{shape:s,elem}) if s.as_ref()==shape && **elem==Type::Scalar(ScalarType::Real))
    };
    let (x, theta) = if matches_shape(a) {
        (a, b)
    } else if name == "mul" && matches_shape(b) {
        (b, a)
    } else {
        return None;
    };
    if !matches!(m.type_of(theta), Some(Type::Scalar(ScalarType::Real))) || r.data_only(m, theta) {
        return None;
    }
    let (lo, hi) = range(r, m, x)?;
    let (p, q) = range(r, m, theta)?;
    let (min, max) = if name == "mul" {
        (lo * p, hi * q)
    } else {
        (lo / q, hi / p)
    };
    let floor = f64::from(f32::MIN_POSITIVE.sqrt());
    if lo < floor
        || p < floor
        || hi > 1.0 / floor
        || q > 1.0 / floor
        || min < floor
        || max > 1.0 / floor
    {
        return None;
    }
    if let Some(w) = weight {
        if !matches_shape(w) {
            return None;
        }
        let (a, b) = range(r, m, w)?;
        if a.abs().max(b.abs()) * n as f64 > 1.0 / floor {
            return None;
        }
    }
    let operator = if name == "mul" { "mul" } else { "divide" };
    let base = r.summary(m, x, "log_product_base", first(Expr::Node(x), shape.len()));
    let relative = relative_log(Expr::Node(x), base.clone());
    let mut key = vec![x];
    let (sum, rows) = if let Some(w) = weight {
        key.push(w);
        (
            dot(relative, Expr::Node(w)),
            r.summary(m, w, "product_sum", op("sum", [Expr::Node(w)])),
        )
    } else {
        (op("sum", [relative]), num(n as f64))
    };
    let offset = r.summary_for(m, &key, "relative_log_sum", sum);
    let anchor = op("log", [op(operator, [base, Expr::Node(theta)])]);
    Some(op("add", [offset, op("mul", [rows, anchor])]))
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<Expr> {
    let [values] = *call(m, id, "sum")?.args else {
        return None;
    };
    let Type::Array { shape, elem } = m.type_of(values)? else {
        return None;
    };
    if **elem != Type::Scalar(ScalarType::Real) {
        return None;
    }
    let shape = shape.clone();
    let n = shape.iter().try_fold(1usize, |acc, d| match d {
        Dim::Static(n) => acc.checked_mul(*n as usize),
        _ => None,
    })?;
    if !(8..=1 << 24).contains(&n) || r.data_only(m, values) {
        return None;
    }
    if let Some(log) = log_product(r, m, values, &shape, n) {
        return Some(log);
    }
    let mut terms = terms(r, m, values, &shape, &mut 64)?;
    let mut width = 0usize;
    let mut upper = 0.0;
    for t in &mut terms {
        if t.distributed && t.negative {
            return None;
        }
        let (w, b) = cost_and_bound(r, m, t, n)?;
        width = width.checked_add(w)?;
        upper += b;
    }
    if width > n / 4 || upper > f64::from(f32::MAX) / 2.0 {
        return None;
    }

    // For signed affine sums combine the reference row first. This retains
    // small shifts even when reducing either uncentred column would erase them.
    let center = terms.len() > 1
        && terms.iter().any(|t| {
            t.negative
                || t.columns
                    .iter()
                    .chain(&t.scalars)
                    .any(|f| range(r, m, f.id).is_none_or(|(lo, _)| lo < 0.0))
        })
        && terms.iter().all(|t| t.designs.is_empty());
    if center && let Some(score) = common_slope(r, m, &terms, n) {
        return Some(score);
    }
    let mut refs = Vec::new();
    let mut totals = Vec::new();
    for term in &mut terms {
        term.columns
            .sort_by_key(|col| (col.divisor, r.data_key(m, col.id)));
        let key: Vec<_> = term
            .columns
            .iter()
            .map(|f| {
                if f.divisor {
                    materialize(m, map("divide", [num(1.0), Expr::Node(f.id)]))
                } else {
                    f.id
                }
            })
            .collect();
        let data = key
            .iter()
            .copied()
            .map(Expr::Node)
            .reduce(|a, b| map("mul", [a, b]));
        let total = if !term.designs.is_empty() {
            contract(r, m, term, key, data, n)
        } else if let Some(data) = data {
            let direction = term
                .check_signs
                .then(|| r.summary_for(m, &key, "product_signs", op("sum", [signs(data.clone())])));
            let limit = |v| match direction {
                Some(direction) => with_limits(v, direction, term.scalars[0].id, n),
                None => v,
            };
            if center {
                let base = r.summary_for(m, &key, "product_base", first(data.clone(), shape.len()));
                let shifted = r.summary_for(
                    m,
                    &key,
                    "shifted_product_sum",
                    op("sum", [map("sub", [data, base.clone()])]),
                );
                refs.push(scaled(term, limit(base)));
                // Only the original column determines the infinite limit.
                // A zero or opposite-signed shift must not change it.
                if let [s] = term.scalars.as_mut_slice()
                    && range(r, m, s.id).is_none()
                {
                    let c = Expr::Node(s.id);
                    s.id = materialize(m, op("ifelse", [op("isfinite", [c.clone()]), c, num(0.0)]));
                }
                shifted
            } else {
                limit(r.summary_for(m, &key, "product_sum", op("sum", [data])))
            }
        } else if center {
            refs.push(scaled(term, num(1.0)));
            continue;
        } else {
            num(n as f64)
        };
        totals.push(scaled(term, total));
    }
    if let Some(base) = refs.into_iter().reduce(|a, b| op("add", [a, b])) {
        totals.push(op("mul", [num(n as f64), base]));
    }
    totals.into_iter().reduce(|a, b| op("add", [a, b]))
}
