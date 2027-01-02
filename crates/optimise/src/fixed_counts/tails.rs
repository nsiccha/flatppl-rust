//! Sum log C(k+r-1,k) by the number of times each factor occurs.
use super::{MAX_ROWS, fixed_vector, head, map, vector, vector_width};
use flatppl_core::graph::build_call;
use flatppl_core::{Module, Node, NodeId, Scalar, ScalarType, Type};

pub(crate) fn counts(
    m: &Module,
    y: NodeId,
    shape: NodeId,
    x: NodeId,
    resolve: impl Fn(NodeId) -> Option<NodeId>,
) -> Option<(usize, Vec<i64>)> {
    let rows = vector_width(m, y, ScalarType::Integer)?;
    if m.type_of(shape)? != &Type::Scalar(ScalarType::Real)
        || vector_width(m, x, ScalarType::Real)? != rows
    {
        return None;
    }
    let values = fixed_vector(m, y, MAX_ROWS, &resolve)?;
    let max = *values.iter().max()?;
    // Keep the native centered formula for concentrated counts. Only start
    // the rule engine when the coefficient needs at most half as many terms.
    if max >= 64 || max > (rows / 2) as i64 || values.iter().any(|&v| v < 0) {
        return None;
    }
    let mut tails = vec![0; max as usize];
    for k in values {
        if k > 0 {
            tails[k as usize - 1] += 1;
        }
    }
    for i in (1..tails.len()).rev() {
        tails[i - 1] += tails[i];
    }
    Some((rows, tails))
}

pub(crate) fn score(
    m: &mut Module,
    family: &str,
    [params, shape, x, y]: [NodeId; 4],
    tails: &[i64],
) -> NodeId {
    // At k=0 the native law supplies the shape term and all parameter checks.
    let zero = m.alloc(Node::Lit(Scalar::Int(0)));
    let law = head(m, family);
    let base = map(m, "builtin_logdensityof", &[law, params, zero]);
    let Some((&positive, rest)) = tails.split_first() else {
        return build_call(m, "sum", &[base]);
    };
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    // Keep an unused mean or rate out of the log and its pullback.
    let active = map(m, "gt", &[y, zero]);
    let x = map(m, "ifelse", &[active, x, one]);
    let log_shape = build_call(m, "log", &[shape]);
    let log_rate = if family == "NegativeBinomial2" {
        // Evaluate log1p(r / mu) with the smaller ratio. The odds
        // themselves may overflow even when the log score is finite.
        let small_mean = map(m, "lt", &[x, shape]);
        let small = map(m, "ifelse", &[small_mean, x, shape]);
        let large = map(m, "ifelse", &[small_mean, shape, x]);
        let ratio = map(m, "divide", &[small, large]);
        let tail = map(m, "log1p", &[ratio]);
        let log_mean = map(m, "log", &[x]);
        let log_odds = map(m, "sub", &[log_shape, log_mean]);
        let shift_zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
        let shift = map(m, "ifelse", &[small_mean, log_odds, shift_zero]);
        map(m, "add", &[tail, shift])
    } else {
        map(m, "log1p", &[x])
    };
    let term = map(m, "mul", &[y, log_rate]);
    let rows = map(m, "sub", &[base, term]);
    let rows = build_call(m, "sum", &[rows]);

    // Separate log(r) so rounding r-1 to -1 never loses a tiny shape.
    let n = m.alloc(Node::Lit(Scalar::Real(positive as f64)));
    let first = build_call(m, "mul", &[n, log_shape]);
    let coefficient = if rest.is_empty() {
        first
    } else {
        let weights = vector(m, rest.iter().map(|&h| Scalar::Real(h as f64)));
        let steps = vector(m, (2..=tails.len()).map(|j| Scalar::Real(j as f64)));
        let shift = build_call(m, "sub", &[shape, one]);
        let ratios = map(m, "divide", &[shift, steps]);
        let factors = map(m, "log1p", &[ratios]);
        let weighted = map(m, "mul", &[weights, factors]);
        let more = build_call(m, "sum", &[weighted]);
        build_call(m, "add", &[first, more])
    };
    build_call(m, "add", &[coefficient, rows])
}
