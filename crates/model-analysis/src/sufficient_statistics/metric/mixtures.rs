use super::*;

pub(super) enum Components {
    Terms(NodeId),
    Atom { point: NodeId, count: NodeId },
}

// Recognize the mixture separately from the available ways to integrate it.
pub(super) fn components(m: &Module, term: NodeId) -> Option<(Iid, Components)> {
    let rows = Iid::new(m, term)?;
    // Inspect the valid arm to identify the components. The probability
    // expression below still evaluates the guarded broadcast at each outcome.
    let mut body = rows.body;
    while m.is_measure_guard(body) {
        body = call(m, body, "ifelse")?.args[1];
    }
    // A complementary point mass is scored as a separate case at its
    // atom. Everywhere else the score is the weighted count law alone.
    if let Some(choice) = call(m, body, "ifelse") {
        let [hit, _, single] = *choice.args else {
            return None;
        };
        let [delta] = *call(m, hit, "iszero")?.args else {
            return None;
        };
        let [y, point] = *call(m, delta, "sub")?.args else {
            return None;
        };
        if !rows.data(m, y) {
            return None;
        }
        let count = call(m, single, "add")?.args[1];
        return Some((rows, Components::Atom { point, count }));
    }
    let score = call(m, body, "sub").map_or(body, |c| c.args[0]);
    let [values] = *call(m, score, "logsumexp")?.args else {
        return None;
    };
    Some((rows, Components::Terms(values)))
}

// A mixture score belongs to the marginal outcome. Sum the component
// masses before differentiation, including coincident atoms.
pub(super) fn probabilities(m: &mut Module, term: NodeId) -> Option<(Expr, f64)> {
    let (rows, components) = components(m, term)?;
    let fixed = |id| {
        let Node::Lit(Scalar::Int(n)) = m.node(rows.value(m, id)?) else {
            return None;
        };
        (*n >= 0).then_some(*n)
    };
    let upper = |k| {
        let f = factor(m, k)?;
        if !rows.data(m, f.observed) {
            return None;
        }
        match m.resolve(f.constructor) {
            "Binomial" => fixed(parameter(m, &f, "n")?),
            "Dirac" => fixed(parameter(m, &f, "value")?),
            _ => None,
        }
    };
    let max = match components {
        Components::Atom { point, count } => fixed(point)?.max(upper(count)?),
        Components::Terms(values) => {
            let Some(entries) = call(m, values, "vector") else {
                return fixed_normals(m, &rows, values);
            };
            let mut max = 0;
            for &entry in entries.args.iter() {
                let [_, k] = *call(m, entry, "add")?.args else {
                    return None;
                };
                max = max.max(upper(k)?);
            }
            max
        }
    };
    let label = rows.observed?;
    let count = rows.count;
    let cells = call(
        m,
        graph::resolve_ref(m, call(m, term, "sum")?.args[0]).0,
        "broadcast",
    )?;
    let lambda = call(m, cells.args[0], "functionof")?;
    let Some(Inputs::Spec(inputs)) = &lambda.inputs else {
        return None;
    };
    let index = inputs.iter().position(|(_, r)| *r == label)?;
    let mut cells = cells.clone();
    let outcomes = op(
        "indicesof0",
        [op("zeros", [Expr::Integer(max.checked_add(1)?)])],
    );
    cells.args[index + 1] = materialize(m, outcomes);
    let p = op("softmax", [Expr::Node(m.alloc(Node::Call(cells)))]);
    Some((p, count))
}

// For known Normal kernels, integrate the information in the mixture weights
// on a common grid. The likelihood still uses the original observations.
fn fixed_normals(m: &mut Module, rows: &Iid, values: NodeId) -> Option<(Expr, f64)> {
    let cells = call(m, values, "broadcast")?;
    let (head, args) = cells.args.split_first()?;
    let lambda = call(m, *head, "functionof")?;
    let Some(Inputs::Spec(inputs)) = &lambda.inputs else {
        return None;
    };
    let operand = |id| {
        let Node::Ref(r) = m.node(id) else {
            return None;
        };
        let j = inputs.iter().position(|(_, input)| input == r)?;
        args.get(j).copied()
    };
    let [log_w, k] = *call(m, lambda.args[0], "add")?.args else {
        return None;
    };
    let weights = operand(call(m, log_w, "log")?.args[0])?;
    let f = factor(m, k)?;
    if m.resolve(f.constructor) != "Normal" {
        return None;
    }
    let [label] = *call(m, rows.value(m, operand(f.observed)?)?, "vector")?.args else {
        return None;
    };
    if !rows.data(m, label) {
        return None;
    }
    let column = |name| {
        let id = rows.value(m, operand(parameter(m, &f, name)?)?)?;
        call(m, graph::resolve_ref(m, id).0, "vector")?
            .args
            .iter()
            .map(|&v| {
                let (id, sign) = call(m, v, "neg").map_or((v, 1.), |c| (c.args[0], -1.));
                match m.node(id) {
                    Node::Lit(Scalar::Real(x)) => Some(sign * x),
                    Node::Lit(Scalar::Int(x)) => Some(sign * (*x as f64)),
                    _ => None,
                }
            })
            .collect::<Option<Vec<f64>>>()
    };
    let means = column("mu")?;
    let scales = column("sigma")?;
    // The iid broadcast can capture individual entries of the weight vector.
    let weights = rows.parameter(m, weights)?;
    if means.len() != scales.len() || !scales.iter().all(|s| *s > 0.) {
        return None;
    }
    let mut breaks = vec![];
    for (&mu, &s) in means.iter().zip(&scales) {
        for i in -10..=10 {
            breaks.push(mu + f64::from(i) * s);
        }
    }
    breaks.sort_by(f64::total_cmp);
    breaks.dedup();
    // Eight-point Gauss-Legendre panels, split at each component's
    // location and at intervals of one standard deviation out to ±10.
    let mut columns = vec![vec![]; means.len()];
    for panel in breaks.windows(2) {
        let half = (panel[1] - panel[0]) * 0.5;
        let mid = panel[0] + half;
        for (x, w) in [
            (0.1834346424956498, 0.362683783378362),
            (0.525532409916329, 0.3137066458778873),
            (0.7966664774136267, 0.2223810344533745),
            (0.9602898564975363, 0.1012285362903763),
        ] {
            for y in [mid - x * half, mid + x * half] {
                for ((col, mu), s) in columns.iter_mut().zip(&means).zip(&scales) {
                    let z = (y - mu) / s;
                    col.push(num(
                        w * half * (-0.5 * z * z).exp() / (s * std::f64::consts::TAU.sqrt())
                    ));
                }
            }
        }
    }
    let grid = op(
        "colstack",
        [op("vector", columns.into_iter().map(|c| op("vector", c)))],
    );
    let w = Expr::Node(weights);
    let fractions = map("divide", [w.clone(), op("sum", [w])]);
    Some((op("mul", [grid, fractions]), rows.count))
}
