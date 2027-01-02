//! Reuse primitive predictor evaluations for repeated fixed pointwise rows.

use std::collections::{HashMap, HashSet};

use super::{
    Cells, Expr, Factor, Reducer, call, map, materialize, op, per_cell, resolve,
    resolve_record_field, select_packed,
};
use flatppl_core::{Dim, Module, Node, NodeId, Scalar, ScalarType, Type, ValueSet};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Atom {
    Integer(i64),
    Real(u64),
    Boolean(bool),
}

enum Plan {
    Scalar(NodeId),
    Column(usize),
    MatVec(std::ops::Range<usize>, NodeId),
    Apply(&'static str, Vec<usize>),
    Gather(&'static str, NodeId, usize),
}

struct Column {
    values: Cells,
    keys: Vec<Atom>,
    real: bool,
}

fn literal_atom(value: &Scalar) -> Option<Atom> {
    match value {
        Scalar::Int(value) => Some(Atom::Integer(*value)),
        Scalar::Real(value) if value.is_finite() => Some(Atom::Real(value.to_bits())),
        Scalar::Bool(value) => Some(Atom::Boolean(*value)),
        _ => None,
    }
}

impl Cells {
    pub(super) fn atom(&self, m: &Module, r: &Reducer, i: usize) -> Option<Atom> {
        match self {
            Self::Nodes(nodes) => atom(m, r, *nodes.get(i)?, 0),
            Self::Packed(values) => literal_atom(&values.get(i)?),
        }
    }

    pub(super) fn atoms(&self, m: &Module, r: &Reducer) -> Option<Vec<Atom>> {
        (0..self.len()).map(|i| self.atom(m, r, i)).collect()
    }
}

impl Column {
    fn new(m: &Module, r: &Reducer, values: Cells, real: bool) -> Option<Self> {
        let keys = values.atoms(m, r)?;
        Some(Self { values, keys, real })
    }

    fn select(&self, m: &mut Module, rows: &[usize]) -> Expr {
        match &self.values {
            Cells::Nodes(nodes) => op(
                "vector",
                rows.iter().map(|&i| match self.keys[i] {
                    Atom::Integer(value) if self.real => Expr::Number(value as f64),
                    Atom::Boolean(value) if self.real => Expr::Number(f64::from(value)),
                    _ => Expr::Node(nodes[i]),
                }),
            ),
            Cells::Packed(packed) => {
                Expr::Node(select_packed(m, packed, rows, self.real).expect("rows of the column"))
            }
        }
    }
}

pub(super) fn atom(m: &Module, r: &Reducer, id: NodeId, depth: usize) -> Option<Atom> {
    if depth > 64 {
        return None;
    }
    let id = resolve(m, id, &r.boundary);
    match m.node(id) {
        Node::Lit(value) => literal_atom(value),
        _ => {
            let c = call(m, id, "neg")?;
            let [value] = *c.args else { return None };
            match atom(m, r, value, depth + 1)? {
                Atom::Integer(value) => value.checked_neg().map(Atom::Integer),
                Atom::Real(value) => Some(Atom::Real((-f64::from_bits(value)).to_bits())),
                Atom::Boolean(_) => None,
            }
        }
    }
}

#[derive(Default)]
struct Predictor {
    plans: Vec<Plan>,
    columns: Vec<Column>,
    visited: HashMap<NodeId, usize>,
    prefer_regression: bool,
    has_gather_or_nonlinearity: bool,
}

fn pointwise(name: &str) -> Option<&'static str> {
    Some(match name {
        "add" => "add",
        "sub" => "sub",
        "mul" => "mul",
        "divide" => "divide",
        "neg" => "neg",
        "exp" => "exp",
        "invlogit" => "invlogit",
        "softplus" => "softplus",
        "tanh" => "tanh",
        "log" => "log",
        "log1p" => "log1p",
        "sqrt" => "sqrt",
        "abs" => "abs",
        "abs2" => "abs2",
        "pow" => "pow",
        _ => return None,
    })
}

impl Predictor {
    // Include every design column in the same key as the other predictors.
    // Keep literal nodes intact: a rounded finiteness proof cannot establish
    // row equality when the score may subsequently be compiled in f64.
    fn matrix_product(
        &mut self,
        m: &Module,
        r: &Reducer,
        args: &[NodeId],
        count: u32,
    ) -> Option<Plan> {
        let &[x, beta] = args else { return None };
        let Type::Array { shape, elem } = m.type_of(x)? else {
            return None;
        };
        let &[Dim::Static(n), Dim::Static(p)] = shape.as_ref() else {
            return None;
        };
        if n != count
            || super::multivariate::real_shape(m.type_of(beta)?)? != [p as usize]
            || !matches!(**elem, Type::Scalar(ScalarType::Integer | ScalarType::Real))
        {
            return None;
        }
        let x = resolve_record_field(m, x, &r.boundary);
        let read = |id| Some(&*call(m, resolve_record_field(m, id, &r.boundary), "vector")?.args);
        let columns = match super::operation(m, x)? {
            ("rowstack", &[rows]) => {
                let rows = read(rows)?
                    .iter()
                    .map(|&v| Cells::of(m, resolve_record_field(m, v, &r.boundary)))
                    .collect::<Option<Vec<_>>>()?;
                if rows.iter().any(|row| row.len() != p as usize) {
                    return None;
                }
                (0..p as usize)
                    .map(|j| match rows.first()? {
                        Cells::Nodes(_) => rows
                            .iter()
                            .map(|row| match row {
                                Cells::Nodes(v) => Some(v[j]),
                                _ => None,
                            })
                            .collect::<Option<_>>()
                            .map(Cells::Nodes),
                        Cells::Packed(_) => {
                            let values = rows
                                .iter()
                                .map(|row| match row {
                                    Cells::Packed(v) => v.get(j),
                                    _ => None,
                                })
                                .collect::<Option<Vec<_>>>()?;
                            flatppl_core::Packed::from_scalars(&values).map(Cells::Packed)
                        }
                    })
                    .collect::<Option<Vec<_>>>()?
            }
            ("colstack", &[cols]) => read(cols)?
                .iter()
                .map(|&col| Cells::of(m, resolve_record_field(m, col, &r.boundary)))
                .collect::<Option<Vec<_>>>()?,
            ("array", _) => super::events::fixed_matrix(m, r, x)?.columns()?,
            _ => return None,
        };
        if columns.len() != p as usize || columns.iter().any(|c| c.len() != count as usize) {
            return None;
        }
        let start = self.columns.len();
        let real = **elem == Type::Scalar(ScalarType::Real);
        for col in columns {
            self.columns.push(Column::new(m, r, col, real)?);
        }
        self.prefer_regression = true;
        Some(Plan::MatVec(start..self.columns.len(), beta))
    }

    fn partition(&self, count: usize, max_groups: usize) -> Option<(Vec<usize>, Vec<i64>)> {
        let mut indices = Vec::with_capacity(count);
        let rows = self.group(count, max_groups, |at| indices.push(at as i64 + 1))?;
        Some((rows, indices))
    }

    fn group(
        &self,
        count: usize,
        max_groups: usize,
        mut observe: impl FnMut(usize),
    ) -> Option<Vec<usize>> {
        let mut single = HashMap::new();
        let mut tuples = HashMap::new();
        let mut rows = Vec::new();
        let mut key = Vec::new();
        for i in 0..count {
            let at = if let [column] = self.columns.as_slice() {
                *single.entry(column.keys[i]).or_insert(rows.len())
            } else {
                key.clear();
                key.extend(self.columns.iter().map(|c| c.keys[i]));
                if let Some(&at) = tuples.get(&key) {
                    at
                } else {
                    tuples.insert(key.clone(), rows.len());
                    rows.len()
                }
            };
            if at == rows.len() {
                if at == max_groups {
                    return None;
                }
                rows.push(i);
            }
            observe(at);
        }
        Some(rows)
    }

    fn visit(
        &mut self,
        m: &Module,
        r: &Reducer,
        id: NodeId,
        count: u32,
        depth: usize,
    ) -> Option<usize> {
        let root = resolve(m, id, &r.boundary);
        let id = resolve_record_field(m, root, &r.boundary);
        self.prefer_regression |= root != id;
        if let Some(&plan) = self.visited.get(&id) {
            return Some(plan);
        }
        if depth > 64 {
            return None;
        }
        let plan = if let Some(scalar) = r
            .scalar(m, id)
            .filter(|&id| matches!(m.type_of(id), Some(Type::Scalar(_))))
        {
            Plan::Scalar(scalar)
        } else if let Some(values) = Cells::of(m, id) {
            let Type::Array { shape, elem } = m.type_of(id)? else {
                return None;
            };
            if shape.as_ref() != [Dim::Static(count)] || values.len() != count as usize {
                return None;
            }
            let column = self.columns.len();
            let real = **elem == Type::Scalar(ScalarType::Real);
            self.columns.push(Column::new(m, r, values, real)?);
            Plan::Column(column)
        } else if let Some(c) = call(m, id, "mul") {
            self.matrix_product(m, r, &c.args, count)?
        } else if let Some((array, indices, origin)) = super::grouped::gather_parts(m, id, r) {
            let Type::Array { shape, elem } = m.type_of(array)? else {
                return None;
            };
            let [Dim::Static(size)] = shape.as_ref() else {
                return None;
            };
            if !matches!(elem.as_ref(), Type::Scalar(_)) {
                return None;
            }
            let fixed = super::grouped::fixed_indices(m, indices, r)?;
            if fixed
                .iter()
                .any(|&index| index < origin || index - origin >= i64::from(*size))
            {
                return None;
            }
            let selector = self.visit(m, r, indices, count, depth + 1)?;
            self.has_gather_or_nonlinearity = true;
            Plan::Gather(if origin == 0 { "get0" } else { "get" }, array, selector)
        } else {
            let Node::Call(c) = m.node(id) else {
                return None;
            };
            if !c.named.is_empty() || c.inputs.is_some() {
                return None;
            }
            let (head, args) = super::operation(m, id)?;
            if !matches!(head, "add" | "sub" | "neg") && call(m, id, "broadcast").is_none() {
                return None;
            }
            let operation = pointwise(head)?;
            let scalar_product =
                operation == "mul" && args.iter().any(|&v| r.scalar(m, v).is_some());
            if !matches!(operation, "add" | "sub" | "neg") && !scalar_product && !r.data_only(m, id)
            {
                self.has_gather_or_nonlinearity = true;
            }
            let operands = args
                .iter()
                .map(|&value| self.visit(m, r, value, count, depth + 1))
                .collect::<Option<Vec<_>>>()?;
            Plan::Apply(operation, operands)
        };
        let at = self.plans.len();
        self.plans.push(plan);
        self.visited.insert(id, at);
        Some(at)
    }

    fn rebuild(
        &self,
        m: &mut Module,
        at: usize,
        rows: &[usize],
        cache: &mut [Option<NodeId>],
    ) -> NodeId {
        if let Some(node) = cache[at] {
            return node;
        }
        let value = match &self.plans[at] {
            Plan::Scalar(id) => *id,
            Plan::Column(column) => {
                let selected = self.columns[*column].select(m, rows);
                materialize(m, selected)
            }
            Plan::MatVec(columns, beta) => {
                let compact = self.columns[columns.clone()]
                    .iter()
                    .map(|c| c.select(m, rows));
                let design = op("colstack", [op("vector", compact)]);
                materialize(m, op("mul", [design, Expr::Node(*beta)]))
            }
            Plan::Apply(name, args) => {
                let args = args
                    .iter()
                    .map(|&i| Expr::Node(self.rebuild(m, i, rows, cache)))
                    .collect::<Vec<_>>();
                materialize(m, map(name, args))
            }
            Plan::Gather(name, array, indices) => {
                let indices = self.rebuild(m, *indices, rows, cache);
                materialize(m, op(name, [Expr::Node(*array), Expr::Node(indices)]))
            }
        };
        flatppl_infer::annotate_rebuilt(m, value);
        cache[at] = Some(value);
        value
    }
}

// Only change sums that feed the result additively. A comparison or an
// integer conversion could observe the different floating point order.
pub(super) fn score(r: &Reducer, m: &mut Module, root: NodeId) -> Option<NodeId> {
    let mut changes = HashMap::new();
    let result = additive(r, m, root, &mut changes)?;

    // Leave shared sums alone. Rewriting just one use in s - abs(s)
    // would evaluate the same sum in two different orders.
    if changes.len() == 1 {
        return Some(result);
    }
    let inputs: HashSet<_> = changes
        .iter()
        .filter_map(|(&id, change)| {
            change.as_ref()?;
            let sum = call(m, id, "sum")?;
            Some(resolve(m, sum.args[0], &r.boundary))
        })
        .collect();
    let mut seen = HashSet::new();
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        let id = resolve(m, node, &r.boundary);
        if let Node::Call(call) = m.node(id) {
            if seen.insert(id) {
                pending.extend(call.args.iter().copied());
                pending.extend(call.named.iter().map(|arg| arg.value));
            } else if inputs.contains(&id) || changes.get(&id).is_some_and(Option::is_some) {
                return None;
            }
        }
    }
    Some(result)
}

fn additive(
    r: &Reducer,
    m: &mut Module,
    node: NodeId,
    changes: &mut HashMap<NodeId, Option<NodeId>>,
) -> Option<NodeId> {
    let id = resolve(m, node, &r.boundary);
    if let Some(&result) = changes.get(&id) {
        return result;
    }
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    if c.inputs.is_some() || !c.named.is_empty() {
        return None;
    }
    let (name, args) = super::operation(m, id)?;
    let result = if matches!((name, args), ("add" | "sub", [_, _]) | ("neg", [_]))
        && call(m, id, "broadcast").is_none()
    {
        let args = args.to_vec();
        let terms = args
            .iter()
            .map(|&x| additive(r, m, x, changes).unwrap_or(x))
            .collect::<Vec<_>>();
        (terms != args).then(|| flatppl_core::graph::rebuild_with_children(m, id, &terms))
    } else if let Some(sum) = call(m, id, "sum")
        && let [values] = *sum.args
    {
        reduce_sum(r, m, values)
    } else {
        return None;
    };
    changes.insert(id, result);
    result
}

fn reduce_sum(r: &Reducer, m: &mut Module, values: NodeId) -> Option<NodeId> {
    let values = resolve(m, values, &r.boundary);
    let Type::Array { shape, elem } = m.type_of(values)? else {
        return None;
    };
    let [Dim::Static(n)] = **shape else {
        return None;
    };
    if n < 4 || **elem != Type::Scalar(ScalarType::Real) {
        return None;
    }
    // Sum nonnegative terms to avoid amplifying cancellation between groups.
    let (head, args) = super::operation(m, values)?;
    let square = matches!((head, args), ("pow", [_, exponent])
        if matches!(m.node(*exponent), Node::Lit(Scalar::Int(2) | Scalar::Real(2.0))));
    if !matches!(
        head,
        "exp" | "invlogit" | "softplus" | "abs" | "abs2" | "sqrt"
    ) && !square
    {
        return None;
    }
    let mut predictor = Predictor::default();
    let plan = predictor.visit(m, r, values, n, 0)?;
    if predictor.columns.is_empty() || !predictor.has_gather_or_nonlinearity {
        return None;
    }
    let mut counts = Vec::new();
    let rows = predictor.group(n as usize, (n as usize / 4).min(4096), |at| {
        if at == counts.len() {
            counts.push(0u32);
        }
        counts[at] += 1;
    })?;
    // A frequency also multiplies the derivative of each distinct term.
    // Avoid overflowing a fixed covariate before opposite signs can cancel.
    for (&i, &count) in rows.iter().zip(&counts) {
        if predictor.columns.iter().any(|column| {
            matches!(column.keys[i], Atom::Real(x)
                if !(f64::from_bits(x) as f32 * count as f32).is_finite())
        }) {
            return None;
        }
    }
    let compact = predictor.rebuild(m, plan, &rows, &mut vec![None; predictor.plans.len()]);
    let weights = op(
        "vector",
        counts.into_iter().map(|n| Expr::Number(f64::from(n))),
    );
    Some(materialize(
        m,
        op("sum", [map("mul", [weights, Expr::Node(compact)])]),
    ))
}

// Pool counts for repeated predictor rows before differentiating the link.
// A product of Binomial masses has a different coefficient from the pooled
// mass. Retain the difference, including when every observation is fixed.
pub(super) fn binomial(r: &Reducer, m: &mut Module, id: NodeId, f: &Factor) -> Option<Expr> {
    use crate::fixed_values::fixed_indices;
    use flatppl_core::{BuiltinId, ConstRef, graph};

    let [mapped] = *call(m, id, "sum")?.args else {
        return None;
    };
    let mapped = resolve(m, mapped, &r.boundary);
    let [head, kernel, record, _] = *call(m, mapped, "broadcast")?.args else {
        return None;
    };
    if m.const_ref(head) != Some(ConstRef::Builtin(BuiltinId::BuiltinLogdensityof)) {
        return None;
    }
    let record = resolve(m, record, &r.boundary);
    let [record_head] = *call(m, record, "broadcast")?.args else {
        return None;
    };
    let [(a, lhs), (b, rhs)] = *f.parameters else {
        return None;
    };
    let (n, p) = match (m.resolve(a), m.resolve(b)) {
        ("n", "p") => (lhs, rhs),
        ("p", "n") => (rhs, lhs),
        _ => return None,
    };
    let counts = |id| fixed_indices(m, resolve_record_field(m, id, &r.boundary), &r.boundary);
    let trials = counts(n)?;
    let hits = counts(f.observed)?;
    let count = hits.len();
    if !(2..=4096).contains(&count) || ![1, count].contains(&trials.len()) {
        return None;
    }
    let mut predictor = Predictor::default();
    let plan = predictor.visit(m, r, p, count as u32, 0)?;
    if predictor.columns.is_empty() || r.data_only(m, p) {
        return None;
    }
    let (rows, groups) = predictor.partition(count, count / 2)?;
    let mut totals = vec![(0, 0); rows.len()];
    let mut adjustment = 0.0;
    let mut work = 0;
    // Bound the work on fixed data and keep every total exactly representable in f32.
    let log_choose = |n: i64, y: i64| {
        let k = y.min(n - y);
        (1..=k)
            .map(|i| ((n - k + i) as f64 / i as f64).ln())
            .sum::<f64>()
    };
    for ((&n, &k), group) in trials.iter().cycle().zip(&hits).zip(groups) {
        if !(1..=4096).contains(&n) || !(0..=n).contains(&k) {
            return None;
        }
        work += n;
        if work > 65_536 {
            return None;
        }
        adjustment += log_choose(n, k);
        let (total, successes) = &mut totals[group as usize - 1];
        *total += n;
        *successes += k;
    }
    for &(n, k) in &totals {
        adjustment -= log_choose(n, k);
    }
    let n = materialize(
        m,
        op("vector", totals.iter().map(|&(n, _)| Expr::Integer(n))),
    );
    let k = materialize(
        m,
        op("vector", totals.iter().map(|&(_, k)| Expr::Integer(k))),
    );
    let p = predictor.rebuild(m, plan, &rows, &mut vec![None; predictor.plans.len()]);
    let fields = if m.resolve(a) == "n" {
        [record_head, n, p]
    } else {
        [record_head, p, n]
    };
    let params = graph::rebuild_with_children(m, record, &fields);
    let scores = graph::rebuild_with_children(m, mapped, &[head, kernel, params, k]);
    Some(op(
        "add",
        [op("sum", [Expr::Node(scores)]), super::num(adjustment)],
    ))
}

pub(super) fn reduce(r: &mut Reducer, m: &mut Module, id: NodeId) -> Option<NodeId> {
    let f = per_cell(m, id, &r.boundary)?;
    if !r.data_only(m, f.observed) || (!r.preparing && !r.fixed(m, f.observed)) {
        return None;
    }
    // Fixed predictors already fold in backends. Only compress live scoring
    // work, rather than introducing summaries for constant constructor arrays.
    if f.parameters.iter().all(|&(_, value)| r.data_only(m, value)) {
        return None;
    }
    let Type::Array { shape, .. } = m.type_of(f.observed)? else {
        return None;
    };
    let [Dim::Static(count)] = **shape else {
        return None;
    };
    if count < 2 {
        return None;
    }
    let mut predictor = Predictor::default();
    let parameters = f
        .parameters
        .iter()
        .map(|&(name, value)| Some((name, value, predictor.visit(m, r, value, count, 0)?)))
        .collect::<Option<Vec<_>>>()?;
    if predictor.columns.is_empty() {
        return None;
    }
    // Large fixed Normal partitions share a vectorized centered score. Require
    // four rows per representative on average and bound compile-time buckets.
    // Runtime observations can require a separate setup expression per group.
    let fixed_normal = m.resolve(f.constructor) == "Normal"
        && f.parameters
            .iter()
            .any(|&(name, value)| m.resolve(name) == "sigma" && r.scalar(m, value).is_some())
        && Cells::of(m, resolve_record_field(m, f.observed, &r.boundary)).is_some()
        && r.fixed(m, f.observed);
    let max_groups = if fixed_normal {
        (count as usize / 4).clamp(64, 4096)
    } else {
        64
    };
    let (rows, indices) = predictor.partition(count as usize, max_groups)?;
    // A grouped Normal reads both a count and a centre for each row.
    // Keep the original score when these exceed the response length.
    // A varying trial count can also make the joint partition almost
    // unique. The logit reduction can then count successes separately.
    let binomial = matches!(
        m.resolve(f.constructor),
        "Binomial" | "%density_binomial_logit"
    );
    if rows.len() == count as usize || (fixed_normal || binomial) && 2 * rows.len() > count as usize
    {
        return None;
    }
    // Ordinary lowering precedes fixed-data preparation. Leave new scalar
    // coefficient designs intact until preparation can try regression first.
    if m.resolve(f.constructor) == "Normal"
        && (predictor.prefer_regression || rows.len() > 64)
        && !predictor.has_gather_or_nonlinearity
    {
        if !r.preparing {
            return None;
        }
        if let Some(value) = r.reduce_regression(m, id) {
            return Some(value);
        }
    }
    let mut candidate = m.clone();
    let mut reducer = r.clone();
    let mut cache = vec![None; predictor.plans.len()];
    let selectors = materialize(
        &mut candidate,
        op("vector", indices.into_iter().map(Expr::Integer)),
    );
    let parameters = parameters
        .into_iter()
        .map(|(name, old, plan)| {
            let values = predictor.rebuild(&mut candidate, plan, &rows, &mut cache);
            if matches!(candidate.type_of(values), Some(Type::Scalar(_))) {
                return Some((name, values));
            }
            let old_type = m.type_of(old)?;
            let Type::Array { shape, elem } = old_type else {
                return None;
            };
            if **shape != [Dim::Static(count)]
                || !matches!(candidate.type_of(values), Some(Type::Array {shape, elem: rebuilt})
                    if **shape == [Dim::Static(rows.len() as u32)] && rebuilt == elem)
            {
                return None;
            }
            if let Some(ValueSet::CartPow(set, _)) = m.valueset_of(old) {
                candidate.set_valueset(
                    values,
                    ValueSet::CartPow(set.clone(), Dim::Static(rows.len() as u32)),
                );
            }
            let value = materialize(
                &mut candidate,
                op("get", [Expr::Node(values), Expr::Node(selectors)]),
            );
            candidate.set_type(value, old_type.clone());
            if let Some(set) = m.valueset_of(old) {
                candidate.set_valueset(value, set.clone());
            }
            Some((name, value))
        })
        .collect::<Option<Vec<_>>>()?;
    let factor = Factor {
        constructor: f.constructor,
        parameters,
        observed: f.observed,
    };
    let result = super::grouped::reduce_factor(&mut reducer, &mut candidate, &factor)?;
    let partition = reducer
        .rule
        .as_ref()
        .and_then(|(_, partition)| partition.clone());
    reducer.rule = Some(("repeated predictor rows", partition));
    *m = candidate;
    *r = reducer;
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_atoms_preserve_real_bits_and_scalar_types() {
        let keys = [
            Atom::Real(0.0_f64.to_bits()),
            Atom::Real((-0.0_f64).to_bits()),
            Atom::Integer(0),
            Atom::Boolean(false),
        ];
        assert_eq!(
            keys.into_iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            4
        );
    }
}
