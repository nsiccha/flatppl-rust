//! Project one Gaussian line per occupied selector, without a dummy matrix.
mod crossed;
mod sparse;

use super::{Parameter, gather, partition};
use crate::RealPrecision;
use crate::sufficient_statistics::multivariate::{shared, vector};
use crate::sufficient_statistics::{
    Expr, Factor, GroupPartition, Reducer, ReductionPolicy, fixed_values, map, materialize, num,
    op, operation, resolve, resolve_record_field,
};
use flatppl_core::{Dim, Module, Node, NodeId, Scalar, ScalarType, Type};

fn round(x: f64, precision: RealPrecision) -> f64 {
    match precision {
        RealPrecision::F32 => f64::from(x as f32),
        RealPrecision::F64 => x,
    }
}

// Read only literal data. In particular a promoted input can change at
// each call, even if its default value happens to be a literal vector.
fn column(m: &Module, r: &Reducer, id: NodeId) -> Option<Vec<f64>> {
    let source = |x| resolve_record_field(m, x, &r.boundary);
    let id = source(id);
    let (values, offset) = match operation(m, id) {
        Some(("sub", [x, shift])) if matches!(m.type_of(id), Some(Type::Array { elem, .. }) if **elem == Type::Scalar(ScalarType::Real)) =>
        {
            let shift = match m.node(source(*shift)) {
                Node::Lit(Scalar::Real(x)) => *x,
                Node::Lit(Scalar::Int(x)) => *x as f64,
                _ => return None,
            };
            (source(*x), round(shift, r.precision))
        }
        _ => (id, 0.0),
    };
    let mut xs = fixed_values(m, values, &r.boundary)?;
    for x in &mut xs {
        *x = round(round(*x, r.precision) - offset, r.precision);
        // Keep the centred products and their sums in range across targets.
        if !x.is_finite()
            || x.abs() > 2.0_f64.powi(48)
            || (*x != 0.0 && x.abs() < 2.0_f64.powi(-40))
        {
            return None;
        }
    }
    Some(xs)
}

fn sum(xs: impl Iterator<Item = f64>) -> f64 {
    let (hi, lo) = super::common_normal::compensated_sum(xs);
    hi + lo
}

// A representable centre plus a small correction preserves offsets smaller
// than one ulp of the centre. Use the same split in the live residual.
fn center(xs: impl Fn(usize) -> f64, rows: &[usize], precision: RealPrecision) -> (f64, f64) {
    let mean = |base| sum(rows.iter().map(|&i| xs(i) - base)) / rows.len() as f64;
    let hi = round(mean(0.0), precision);
    (hi, mean(hi))
}

struct Line {
    x: (f64, f64),
    y: (f64, f64),
    slope: (f64, f64),
    spread: f64,
    energy: f64,
}

fn project(x: &[f64], y: &[f64], rows: &[usize], precision: RealPrecision) -> Option<Line> {
    let mx = center(|i| x[i], rows, precision);
    let my = center(|i| y[i], rows, precision);
    let dx = |i: usize| (x[i] - mx.0) - mx.1;
    let dy = |i: usize| (y[i] - my.0) - my.1;
    let xx = sum(rows.iter().map(|&i| dx(i) * dx(i)));
    let xy = sum(rows.iter().map(|&i| dx(i) * dy(i)));
    // A singleton or constant predictor has no slope component.
    let slope = if xx == 0.0 { 0.0 } else { xy / xx };
    let hi = round(slope, precision);
    // Centre y - b0*x directly. Rounding xbar and ybar independently
    // can otherwise give a nonzero loss even when y = b0*x exactly.
    let first = rows[0];
    let base = (-hi).mul_add(x[first], y[first]);
    let offset = |i: usize| (-hi).mul_add(x[i] - x[first], y[i] - y[first]);
    let mean = sum(rows.iter().map(|&i| offset(i))) / rows.len() as f64;
    let origin = round(base + mean, precision);
    let intercept = (origin, (base - origin) + mean);
    let dz = |i: usize| offset(i) - mean;
    let correction = if xx == 0.0 {
        0.0
    } else {
        sum(rows.iter().map(|&i| dx(i) * dz(i))) / xx
    };
    let spread = (xx / rows.len() as f64).sqrt();
    // Form the residual itself. Subtracting explained energy loses a near fit.
    let energy = sum(rows.iter().map(|&i| (dz(i) - correction * dx(i)).powi(2)));
    (hi.is_finite() && energy.is_finite()).then_some(Line {
        x: mx,
        y: intercept,
        slope: (hi, correction),
        spread,
        energy,
    })
}

fn coefficient(m: &Module, r: &Reducer, id: NodeId, n: usize) -> Option<Parameter> {
    if matches!(m.type_of(id), Some(Type::Scalar(ScalarType::Real))) {
        return Some(Parameter::Shared(id));
    }
    let param = gather(m, id, r, n)?;
    matches!(
        param,
        Parameter::Gather {
            elem: Type::Scalar(ScalarType::Real),
            ..
        }
    )
    .then_some(param)
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, f: &Factor) -> Option<NodeId> {
    if !r.preparing || m.resolve(f.constructor) != "Normal" {
        return None;
    }
    fixed(r, m, f).or_else(|| sparse::reduce(r, m, f))
}

fn fixed(r: &mut Reducer, m: &mut Module, f: &Factor) -> Option<NodeId> {
    // Only the fixed host split knows which precision the constants use.
    if r.policy != ReductionPolicy::Portable {
        return None;
    }
    let field = |key| {
        f.parameters
            .iter()
            .copied()
            .find(|&(name, _)| m.resolve(name) == key)
    };
    let (mu_name, mu) = field("mu")?;
    let (sigma_name, sigma) = field("sigma")?;
    let sigma = r.scalar(m, sigma)?;
    let Some(Type::Array { shape, elem }) = m.type_of(f.observed) else {
        return None;
    };
    let [Dim::Static(n)] = **shape else {
        return None;
    };
    if **elem != Type::Scalar(ScalarType::Real) || !(4..=1 << 24).contains(&n) {
        return None;
    }
    let n = n as usize;
    let ("add", &[a, b]) = operation(m, resolve(m, mu, &r.boundary))? else {
        return None;
    };
    let (loss, energy) = if matches!(r.precision, RealPrecision::F64)
        && let Some(projected) = crossed::reduce(m, r, [a, b, f.observed], sigma, n)
    {
        r.rule = Some(("balanced crossed Gaussian effects", None));
        r.count += 1;
        projected
    } else {
        lines(m, r, [a, b, f.observed], sigma, n)?
    };
    let rms = (energy / n as f64).sqrt();
    let pooled = r.summary_for(m, &[mu, f.observed], "grouped_line_rms", num(rms));
    let z = shared(m, op("divide", [pooled, Expr::Node(sigma)]));
    let zero = materialize(m, num(0.0));
    let anchor = r.anchor(m, f, &[(mu_name, zero), (sigma_name, sigma)], num(0.0));
    let base = op(
        "sub",
        [anchor, op("mul", [num(0.5), op("mul", [z.clone(), z])])],
    );
    Some(materialize(
        m,
        op(
            "sub",
            [
                op("mul", [num(n as f64), base]),
                op("mul", [num(0.5), loss]),
            ],
        ),
    ))
}

fn lines(
    m: &mut Module,
    r: &mut Reducer,
    ids: [NodeId; 3],
    sigma: NodeId,
    n: usize,
) -> Option<(Expr, f64)> {
    let [a, b, observed] = ids;
    let (a, b, x) = [(a, b), (b, a)]
        .into_iter()
        .find_map(|(intercept, product)| {
            let product = resolve(m, product, &r.boundary);
            let ("mul", &[u, v]) = operation(m, product)? else {
                return None;
            };
            let intercept = coefficient(m, r, intercept, n)?;
            let (slope, x) = [(u, v), (v, u)]
                .into_iter()
                .find_map(|(b, x)| Some((coefficient(m, r, b, n)?, column(m, r, x)?)))?;
            Some((intercept, slope, x))
        })?;
    let labels = match (&a, &b) {
        (Parameter::Gather { indices: i, .. }, Parameter::Gather { indices: j, .. }) if i != j => {
            return None;
        }
        (Parameter::Gather { indices, .. }, _) | (_, Parameter::Gather { indices, .. }) => indices,
        _ => return None,
    };
    let y = column(m, r, observed)?;
    if x.len() != n || y.len() != n {
        return None;
    }
    let mut groups = partition(&[labels], n);
    if groups.len() > n / 4 {
        return None;
    }
    groups.sort_unstable_by_key(|(key, _)| key[0]);
    let lines = groups
        .iter()
        .map(|(_, rows)| project(&x, &y, rows, r.precision))
        .collect::<Option<Vec<_>>>()?;
    let take = |p: &Parameter| match p {
        Parameter::Shared(id) => Expr::Node(*id),
        Parameter::Gather { array, .. } => {
            if matches!(m.type_of(*array), Some(Type::Array{shape,..}) if **shape==[Dim::Static(groups.len() as u32)])
            {
                Expr::Node(*array)
            } else {
                op(
                    "get",
                    [
                        Expr::Node(*array),
                        vector(groups.iter().map(|(key, _)| Expr::Integer(key[0]))),
                    ],
                )
            }
        }
    };
    let (a, b) = (take(&a), take(&b));
    let field = |get: fn(&Line) -> f64| vector(lines.iter().map(|line| num(get(line))));
    let delta = shared(m, map("sub", [b, field(|l| l.slope.0)]));
    let offset = map("sub", [a, field(|l| l.y.0)]);
    let mut location = map(
        "add",
        [offset, map("mul", [delta.clone(), field(|l| l.x.0)])],
    );
    if lines.iter().any(|l| l.x.1 != 0.0) {
        location = map(
            "add",
            [location, map("mul", [delta.clone(), field(|l| l.x.1)])],
        );
    }
    if lines.iter().any(|l| l.y.1 != 0.0) {
        location = map("sub", [location, field(|l| l.y.1)]);
    }
    let mut slope = delta;
    if lines.iter().any(|l| l.slope.1 != 0.0) {
        slope = map("sub", [slope, field(|l| l.slope.1)]);
    }
    let tilt = map("mul", [slope, field(|l| l.spread)]);
    let mut square = |v: Expr| {
        let z = shared(m, map("divide", [v, Expr::Node(sigma)]));
        map("mul", [z.clone(), z])
    };
    let errors = map("add", [square(location), square(tilt)]);
    let counts = vector(groups.iter().map(|(_, rows)| num(rows.len() as f64)));
    let loss = op("sum", [map("mul", [counts, errors])]);
    let energy = sum(lines.iter().map(|l| l.energy));
    r.count += groups.len();
    r.rule = Some((
        "centred grouped Gaussian lines",
        Some(GroupPartition {
            observations: n,
            groups: groups.len(),
            singletons: groups.iter().filter(|(_, rows)| rows.len() == 1).count(),
        }),
    ));
    Some((loss, energy))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_lines_keep_zero_loss_at_large_offsets() {
        let x = [1., 2., 3., 4., 6.].map(|v| v * 1048576.);
        let y = x.map(|v| 3. * v);
        let line = project(&x, &y, &[0, 1, 2, 3, 4], RealPrecision::F32).unwrap();
        assert_eq!(line.slope, (3., 0.));
        assert_eq!(line.y, (0., 0.));
        assert_eq!(line.energy, 0.);
    }

    #[test]
    fn projections_retain_small_residuals_and_constant_groups() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [1e12, 1e12 + 2.0, 1e12 + 4.0, 1e12 + 6.001];
        let rows = [0, 1, 2, 3];
        let line = project(&x, &y, &rows, RealPrecision::F64).unwrap();
        // The projection of [0, 0, 0, 1] off the line has squared length 3/10.
        let error = y[3] - (1e12 + 6.0);
        assert!((line.energy / (error * error) - 0.3).abs() < 1e-10);
        let constant = project(&[4.0; 4], &x, &rows, RealPrecision::F32).unwrap();
        assert_eq!(constant.spread, 0.0);
        assert_eq!(constant.energy, 5.0);
    }
}
