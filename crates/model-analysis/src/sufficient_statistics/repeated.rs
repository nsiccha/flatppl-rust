//! Reuse primitive predictor evaluations for repeated fixed pointwise rows.

use std::collections::HashMap;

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
    Apply(&'static str, Vec<usize>),
    Gather(&'static str, NodeId, usize),
}

struct Column {
    values: Cells,
    keys: Vec<Atom>,
    real: bool,
}

pub(super) fn literal_atom(value: &Scalar) -> Option<Atom> {
    match value {
        Scalar::Int(value) => Some(Atom::Integer(*value)),
        Scalar::Real(value) if value.is_finite() => Some(Atom::Real(value.to_bits())),
        Scalar::Bool(value) => Some(Atom::Boolean(*value)),
        _ => None,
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
    projected_field: bool,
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
        "log" => "log",
        "log1p" => "log1p",
        "sqrt" => "sqrt",
        "abs" => "abs",
        "pow" => "pow",
        _ => return None,
    })
}

impl Predictor {
    fn partition(&self, count: usize, max_groups: usize) -> Option<(Vec<usize>, Vec<i64>)> {
        let mut lookup = HashMap::new();
        let mut rows = Vec::new();
        let mut indices = Vec::with_capacity(count);
        let mut key = Vec::with_capacity(self.columns.len());
        for i in 0..count {
            key.clear();
            key.extend(self.columns.iter().map(|c| c.keys[i]));
            let at = if let Some(&at) = lookup.get(&key) {
                at
            } else {
                let at = rows.len();
                lookup.insert(key.clone(), at);
                rows.push(i);
                at
            };
            if rows.len() > max_groups {
                return None;
            }
            indices.push(at as i64 + 1);
        }
        Some((rows, indices))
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
        self.projected_field |= root != id;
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
            let keys = match &values {
                Cells::Nodes(nodes) => nodes
                    .iter()
                    .map(|&value| atom(m, r, value, 0))
                    .collect::<Option<Vec<_>>>()?,
                Cells::Packed(p) => p
                    .iter()
                    .map(|value| literal_atom(&value))
                    .collect::<Option<Vec<_>>>()?,
            };
            let column = self.columns.len();
            self.columns.push(Column {
                values,
                keys,
                real: **elem == Type::Scalar(ScalarType::Real),
            });
            Plan::Column(column)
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
            let c = call(m, id, "broadcast")?;
            let (head, args) = c.args.split_first()?;
            let Node::Const(head) = m.node(*head) else {
                return None;
            };
            let operation = pointwise(m.resolve(*head))?;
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
                let column = &self.columns[*column];
                match &column.values {
                    Cells::Nodes(nodes) => {
                        let values = rows.iter().map(|&i| match column.keys[i] {
                            Atom::Integer(value) if column.real => Expr::Number(value as f64),
                            _ => Expr::Node(nodes[i]),
                        });
                        materialize(m, op("vector", values))
                    }
                    Cells::Packed(packed) => {
                        select_packed(m, packed, rows, column.real).expect("rows of the column")
                    }
                }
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
        && (predictor.projected_field || rows.len() > 64)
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
