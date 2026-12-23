//! Prior factors whose support changes the coordinate map.
use super::{Expr, Factor, call, factor, map, materialize, num, op, parameter};
use flatppl_core::{BuiltinId, ConstRef, Module, Node, NodeId, Phase, Scalar, graph};

#[derive(Clone, Copy)]
pub(super) enum PriorMap {
    Direct,
    Truncated(NodeId),
    Power(f64),
}

// Recognize §06's positive power bijection, including its log volume.
// Matching just the preimage would discard other parameter-dependent weights.
fn power(m: &Module, term: NodeId) -> Option<(Factor, NodeId, PriorMap)> {
    let [base, volume] = *call(m, term, "sub")?.args else {
        return None;
    };
    let f = factor(m, base)?;
    if !matches!(
        m.resolve(f.constructor),
        "Gamma" | "InverseGamma" | "LogNormal" | "Exponential" | "Beta"
    ) {
        return None;
    }
    let [x, exponent] = *call(m, f.observed, "pow")?.args else {
        return None;
    };
    let [constant, log_term] = *call(m, volume, "add")?.args else {
        return None;
    };
    let abs = call(m, constant, "log")?.args[0];
    let k = match m.node(call(m, abs, "abs")?.args[0]) {
        Node::Lit(Scalar::Real(k)) => *k,
        Node::Lit(Scalar::Int(k)) => *k as f64,
        _ => return None,
    };
    let [coef, log_x] = *call(m, log_term, "mul")?.args else {
        return None;
    };
    if k == 0.
        || !k.is_finite()
        || m.node(exponent) != &Node::Lit(Scalar::Real(1. / k))
        || m.node(coef) != &Node::Lit(Scalar::Real((k - 1.) / k))
        || !m.structural_eq(call(m, log_x, "log")?.args[0], x)
    {
        return None;
    }
    Some((f, x, PriorMap::Power(k)))
}

// locscale lowers to a standardized observation and its log Jacobian.
pub(super) fn location_scale(m: &Module, term: NodeId) -> Option<(Factor, NodeId, NodeId)> {
    let [base, volume] = *call(m, term, "sub")?.args else {
        return None;
    };
    let mut f = factor(m, base)?;
    let [centered, scale] = *call(m, f.observed, "divide")?.args else {
        return None;
    };
    let [observed, location] = *call(m, centered, "sub")?.args else {
        return None;
    };
    if !m.structural_eq(
        scale,
        call(m, call(m, volume, "log")?.args[0], "abs")?.args[0],
    ) {
        return None;
    }
    f.observed = observed;
    Some((f, location, scale))
}

fn density(m: &mut Module, term: NodeId) -> Option<Factor> {
    if let Some(f) = factor(m, term) {
        return Some(f);
    }
    let (mut f, loc, scale) = location_scale(m, term)?;
    if m.resolve(f.constructor) != "StudentT" {
        return None;
    }
    f.parameters
        .extend([(m.intern("location"), loc), (m.intern("scale"), scale)]);
    Some(f)
}

/// Recognize the support guard emitted for truncate. A conditional truncation
/// can have a parameter-dependent mass, which must not disappear from the score.
pub(super) fn extract(m: &mut Module, term: NodeId) -> Option<(Factor, PriorMap)> {
    if let Some(f) = density(m, term) {
        return Some((f, PriorMap::Direct));
    }
    // iid of a normalized truncation retains the guard inside the broadcast.
    if call(m, term, "sum").is_some() {
        let row = super::Iid::new(m, term)?;
        let (mut f, support) = extract(m, row.body)?;
        if m.node(f.observed) != &Node::Ref(row.observed?) {
            return None;
        }
        for (_, v) in &mut f.parameters {
            *v = row.parameter(m, *v)?;
        }
        f.observed = row.operand?;
        return Some((f, support));
    }
    let [test, yes, no] = *call(m, term, "ifelse")?.args else {
        return None;
    };
    // normalize(truncate(...)) also checks and subtracts log mass.
    let [test, yes, no] = if let Some(check) = call(m, test, "isfinite") {
        let [base, mass] = *call(m, yes, "sub")?.args else {
            return None;
        };
        if m.phase_of(mass) != Some(Phase::Fixed)
            || !m.structural_eq(check.args[0], mass)
            || !matches!(m.node(no), Node::Lit(Scalar::Real(v)) if v.is_nan())
        {
            return None;
        }
        *call(m, base, "ifelse")?.args.first_chunk::<3>()?
    } else {
        [test, yes, no]
    };
    let [point, support] = *call(m, test, "in")?.args else {
        return None;
    };
    let support = graph::resolve_ref(m, support).0;
    let (mut f, guarded, transform) = if let Some(f) = density(m, yes) {
        let value = f.observed;
        (f, value, PriorMap::Truncated(support))
    } else if matches!(m.node(support), Node::Const(s) if m.resolve(*s) == "posreals") {
        power(m, yes)?
    } else {
        return None;
    };
    let [guard, value, _] = *call(m, guarded, "ifelse")?.args else {
        return None;
    };
    if m.const_ref(call(m, no, "neg")?.args[0]) != Some(ConstRef::Builtin(BuiltinId::Inf))
        || !m.structural_eq(test, guard)
        || !m.structural_eq(value, point)
        || m.phase_of(support) != Some(Phase::Fixed)
        || matches!(transform, PriorMap::Truncated(_))
            && f.parameters
                .iter()
                .any(|&(_, p)| m.phase_of(p) != Some(Phase::Fixed))
    {
        return None;
    }
    f.observed = point;
    Some((f, transform))
}

/// Interpolate between the endpoint probabilities of a fixed truncation.
fn bounds(m: &Module, support: NodeId) -> Option<(Expr, Expr)> {
    Some(match m.node(support) {
        Node::Const(k) if matches!(m.resolve(*k), "posreals" | "nonnegreals") => {
            (num(0.), num(f64::INFINITY))
        }
        Node::Const(k) if m.resolve(*k) == "unitinterval" => (num(0.), num(1.)),
        _ => {
            let [lo, hi] = *call(m, support, "interval")?.args else {
                return None;
            };
            (Expr::Node(lo), Expr::Node(hi))
        }
    })
}

pub(super) fn positive_infinity(m: &Module, id: NodeId) -> bool {
    let v = graph::resolve_ref(m, id).0;
    m.const_ref(v) == Some(ConstRef::Builtin(BuiltinId::Inf))
        || matches!(m.node(v),Node::Lit(Scalar::Real(n)) if *n==f64::INFINITY)
}

// For a positive half t, B = T²/(nu+T²) has law Beta(1/2,nu/2).
// The symmetric t quantile loses the lower tail when its argument rounds
// to 1/2. Work with B near zero and 1-B in the upper tail.
fn half_student(m: &mut Module, nu: NodeId, x: Expr, inverse: bool) -> Expr {
    let a = materialize(m, num(0.5));
    let b = materialize(m, op("mul", [num(0.5), Expr::Node(nu)]));
    let alpha = m.intern("alpha");
    let beta = m.intern("beta");
    let lower = Expr::Node(graph::build_record(m, &[(alpha, a), (beta, b)]));
    let upper = Expr::Node(graph::build_record(m, &[(alpha, b), (beta, a)]));
    let nu = Expr::Node(nu);
    let law = Expr::Constant("Beta");
    if inverse {
        // Values below the truncation point must not reflect into the support.
        let t = op("max", [x, num(0.)]);
        let t2 = op("mul", [t.clone(), t.clone()]);
        let total = op("add", [t2.clone(), nu.clone()]);
        let z = |args, v| {
            op(
                "probit",
                [op(
                    "builtin_touniform",
                    [law.clone(), args, op("divide", [v, total.clone()])],
                )],
            )
        };
        return op(
            "ifelse",
            [
                op("lt", [t, num(1.)]),
                z(lower, t2),
                op("neg", [z(upper, nu)]),
            ],
        );
    }
    let left = op("lt", [x.clone(), num(0.)]);
    let tail = op(
        "invprobit",
        [op("ifelse", [left.clone(), x.clone(), op("neg", [x])])],
    );
    let quantile = |args| op("builtin_fromuniform", [law.clone(), args, tail.clone()]);
    let p = Expr::Node(materialize(
        m,
        op("ifelse", [left.clone(), quantile(lower), quantile(upper)]),
    ));
    let q = op("sub", [num(1.), p.clone()]);
    let odds = op(
        "ifelse",
        [
            left,
            op("divide", [p.clone(), q.clone()]),
            op("divide", [q, p]),
        ],
    );
    op("sqrt", [op("mul", [nu, odds])])
}

// If B ~ Beta(nu/2,nu/2), (B-1/2) sqrt(nu/(B(1-B))) is standard Student t.
// Use the smaller tail of the symmetric law before the inverse Beta transform.
pub(super) fn student(
    m: &mut Module,
    f: &Factor,
    support: Option<NodeId>,
    x: Expr,
    inverse: bool,
) -> Option<Expr> {
    let mut nu = parameter(m, f, "nu")?;
    if let Some(v) = call(m, nu, "vector") {
        let [one] = *v.args else { return None };
        nu = one;
    }
    let loc = parameter(m, f, "location")
        .map(Expr::Node)
        .unwrap_or(num(0.));
    let scale = parameter(m, f, "scale").map(Expr::Node).unwrap_or(num(1.));
    let standard = |v| op("divide", [op("sub", [v, loc.clone()]), scale.clone()]);
    if positive_infinity(m, nu) {
        if let Some(s) = support {
            let mean = materialize(m, loc);
            let sd = materialize(m, op("abs", [scale]));
            let normal = Factor {
                constructor: m.intern("Normal"),
                parameters: vec![(m.intern("mu"), mean), (m.intern("sigma"), sd)],
                observed: f.observed,
            };
            return truncated(m, &normal, s, x, inverse);
        }
        return Some(if inverse {
            standard(x)
        } else {
            op("add", [loc, op("mul", [scale, x])])
        });
    }
    let t = Expr::Node(m.alloc(Node::Const(f.constructor)));
    let name = m.intern("nu");
    let params = Expr::Node(graph::build_record(m, &[(name, nu)]));
    let survival = |v| {
        op(
            "builtin_touniform",
            [t.clone(), params.clone(), op("neg", [standard(v)])],
        )
    };
    if inverse && support.is_none() {
        let z = standard(x);
        let sign = op(
            "ifelse",
            [op("lt", [z.clone(), num(0.)]), num(1.), num(-1.)],
        );
        let p = op(
            "builtin_touniform",
            [t, params, op("neg", [op("abs", [z])])],
        );
        return Some(op("mul", [sign, op("probit", [p])]));
    }
    let (end, width) = if let Some(s) = support {
        let (lo, hi) = bounds(m, s)?;
        let upper = materialize(m, hi.clone());
        if positive_infinity(m, upper) {
            let lower = materialize(m, lo.clone());
            let center = materialize(m, loc.clone());
            let zero = |id| {
                matches!(
                    m.node(graph::resolve_ref(m, id).0),
                    Node::Lit(Scalar::Int(0) | Scalar::Real(0.))
                )
            };
            if m.structural_eq(lower, center) || (zero(lower) && zero(center)) {
                let sd = op("abs", [scale]);
                return Some(if inverse {
                    half_student(m, nu, op("divide", [op("sub", [x, loc]), sd]), true)
                } else {
                    op("add", [loc, op("mul", [sd, half_student(m, nu, x, false)])])
                });
            }
        }
        let end = survival(hi);
        (end.clone(), op("sub", [survival(lo), end]))
    } else {
        (num(0.), num(1.))
    };
    if inverse {
        let p = op("divide", [op("sub", [survival(x), end]), width]);
        return Some(op("neg", [op("probit", [p])]));
    }
    let a = materialize(m, op("mul", [num(0.5), Expr::Node(nu)]));
    let args = [(m.intern("alpha"), a), (m.intern("beta"), a)];
    let record = Expr::Node(graph::build_record(m, &args));
    let (high, tail) = if support.is_none() {
        let left = op("lt", [x.clone(), num(0.)]);
        let t = op("ifelse", [left.clone(), x.clone(), op("neg", [x])]);
        (left, op("invprobit", [t]))
    } else {
        let p = op(
            "add",
            [end, op("mul", [width, op("invprobit", [op("neg", [x])])])],
        );
        let high = op("gt", [p.clone(), num(0.5)]);
        let tail = op("ifelse", [high.clone(), op("sub", [num(1.), p.clone()]), p]);
        (high, tail)
    };
    let b = Expr::Node(materialize(
        m,
        op(
            "builtin_fromuniform",
            [Expr::Constant("Beta"), record, tail],
        ),
    ));
    let variance = op("mul", [b.clone(), op("sub", [num(1.), b.clone()])]);
    let z = op(
        "mul",
        [
            op("sub", [num(0.5), b]),
            op("sqrt", [op("divide", [Expr::Node(nu), variance])]),
        ],
    );
    let z = op("ifelse", [high, op("neg", [z.clone()]), z]);
    Some(op("add", [loc, op("mul", [scale, z])]))
}

pub(super) fn truncated(
    m: &Module,
    f: &Factor,
    support: NodeId,
    x: Expr,
    inverse: bool,
) -> Option<Expr> {
    let law = m.resolve(f.constructor);
    let (lo, hi) = bounds(m, support)?;
    if law == "Cauchy" {
        // The angle atan2(scale, x - location) is pi times the survival
        // probability. Interpolate the angle to retain the upper tail.
        let location = Expr::Node(parameter(m, f, "location")?);
        let scale = Expr::Node(parameter(m, f, "scale")?);
        let angle = |v| op("atan2", [scale.clone(), op("sub", [v, location.clone()])]);
        let end = angle(hi);
        let width = op("sub", [angle(lo), end.clone()]);
        return Some(if inverse {
            let tail = op("divide", [op("sub", [angle(x), end]), width]);
            op("neg", [op("probit", [tail])])
        } else {
            let tail = op("invprobit", [op("neg", [x])]);
            let a = op("add", [end, op("mul", [width, tail])]);
            op("add", [location, op("divide", [scale, op("tan", [a])])])
        });
    }
    if law == "Exponential" {
        let rate = Expr::Node(parameter(m, f, "rate")?);
        let lo = op("max", [lo, num(0.)]);
        let cdf = |x| {
            op(
                "neg",
                [op(
                    "expm1",
                    [op("mul", [rate.clone(), op("sub", [lo.clone(), x])])],
                )],
            )
        };
        let mass = cdf(hi);
        return Some(if inverse {
            op("probit", [op("divide", [cdf(x), mass])])
        } else {
            let log_survival = op(
                "log1p",
                [op("neg", [op("mul", [op("invprobit", [x]), mass])])],
            );
            op("sub", [lo, op("divide", [log_survival, rate])])
        });
    }
    let log = match law {
        "Normal" => false,
        "LogNormal" => true,
        _ => return None,
    };
    let mu = Expr::Node(parameter(m, f, "mu")?);
    let sigma = Expr::Node(parameter(m, f, "sigma")?);
    let standard = |v| {
        let v = if log {
            op("log", [op("max", [v, num(0.)])])
        } else {
            v
        };
        op("divide", [op("sub", [v, mu.clone()]), sigma.clone()])
    };
    let lo = standard(lo);
    let hi = standard(hi);
    // Reflect right-tail intervals before taking differences of probabilities.
    let reflect = op("ge", [lo.clone(), num(0.)]);
    let sign = op("ifelse", [reflect.clone(), num(-1.), num(1.)]);
    let a = op(
        "invprobit",
        [op(
            "ifelse",
            [reflect.clone(), op("neg", [hi.clone()]), lo.clone()],
        )],
    );
    let b = op("invprobit", [op("ifelse", [reflect, op("neg", [lo]), hi])]);
    let width = op("sub", [b, a.clone()]);
    if inverse {
        let p = op("invprobit", [op("mul", [sign.clone(), standard(x)])]);
        let u = op("divide", [op("sub", [p, a]), width]);
        return Some(op("mul", [sign, op("probit", [u])]));
    }
    let u = op("invprobit", [op("mul", [sign.clone(), x])]);
    let p = op("add", [a, op("mul", [u, width])]);
    let z = op("mul", [sign, op("probit", [p])]);
    let y = op("add", [mu, op("mul", [sigma, z])]);
    Some(if log { op("exp", [y]) } else { y })
}

/// The fractions of remaining mass in a Dirichlet vector are independent
/// Beta(alpha[i], sum(alpha[i+1:end])) variables. The last mass is determined.
pub(super) fn simplex(m: &mut Module, f: &Factor, size: i64, inverse: bool) -> Option<Expr> {
    let alpha = Expr::Node(parameter(m, f, "alpha")?);
    let tail = op("reverse", [op("cumsum", [op("reverse", [alpha.clone()])])]);
    let tail = Expr::Node(materialize(m, tail));
    let coord = Expr::Node(f.observed);
    let get = |v, i| op("get", [v, Expr::Integer(i)]);
    let law = m.intern("Beta");
    let kernel = Expr::Node(m.alloc(Node::Const(law)));
    let mut splits = Vec::new();
    let mut remaining = num(1.);
    for i in 1..=size {
        let a = materialize(m, get(alpha.clone(), i));
        let b = materialize(m, get(tail.clone(), i + 1));
        let params = [(m.intern("alpha"), a), (m.intern("beta"), b)];
        let params = Expr::Node(graph::build_record(m, &params));
        let x = get(coord.clone(), i);
        let v = if inverse {
            let frac = op("divide", [x.clone(), remaining.clone()]);
            remaining = op("sub", [remaining, x]);
            op("builtin_tonormal", [kernel.clone(), params, frac])
        } else {
            op("builtin_fromnormal", [kernel.clone(), params, x])
        };
        splits.push(v);
    }
    let v = op("vector", splits);
    if inverse {
        return Some(v);
    }
    let v = Expr::Node(materialize(m, v));
    let one = op("vector", [num(1.)]);
    let rest = op(
        "cumprod",
        [op("cat", [one.clone(), map("sub", [num(1.), v.clone()])])],
    );
    Some(map("mul", [op("cat", [v, one]), rest]))
}
