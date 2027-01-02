//! Lift pointwise expressions over aligned reads. Keep every live
//! selector (and its indexing convention) on the final gather.

use super::*;
use crate::stages::Bounds;

#[derive(Default)]
pub(super) struct Tables {
    enabled: bool,
    literal: HashMap<NodeId, Option<Bounds>>,
    reads: HashMap<NodeId, bool>,
    pub maps: Vec<usize>,
}

fn selector(ty: &Type) -> bool {
    match ty {
        Type::Scalar(ScalarType::Integer) => true,
        Type::Array { shape, elem } => {
            matches!(shape.as_ref(), [Dim::Static(n)] if *n > 0)
                && **elem == Type::Scalar(ScalarType::Integer)
        }
        _ => false,
    }
}

impl Tables {
    pub(super) fn new(m: &Module, cuts: &Cuts, profile: Profile) -> Self {
        Self {
            enabled: matches!(profile, Profile::StableHlo { .. })
                && cuts
                    .abi_nodes
                    .iter()
                    .any(|&x| m.type_of(x).is_some_and(selector)),
            ..Self::default()
        }
    }
}

#[derive(Clone, PartialEq)]
struct Lookup {
    head: &'static str,
    indices: Vec<usize>,
    shape: Vec<i64>,
}

fn operation<'a>(m: &'a Module, c: &'a Call) -> Option<(&'a str, &'a [NodeId])> {
    if !c.named.is_empty() || c.inputs.is_some() {
        return None;
    }
    let (op, args) = match (builtin(m, c)?, c.args.as_ref()) {
        ("broadcast", [fun, args @ ..]) if let Node::Const(sym) = m.node(*fun) => {
            (m.resolve(*sym), args)
        }
        pair => pair,
    };
    match (op, args) {
        ("neg" | "abs" | "log" | "log1p" | "sqrt" | "exp" | "expm1" | "loggamma", [_])
        | ("min" | "max" | "add" | "sub" | "mul" | "divide", [_, _]) => {}
        _ => return None,
    }
    // Undotted vector multiplication is a contraction.
    (args.len() != c.args.len()
        || op == "neg"
        || args
            .iter()
            .all(|&x| m.type_of(x) == Some(&Type::Scalar(ScalarType::Real))))
    .then_some((op, args))
}

impl Project<'_> {
    // A wide literal vector is an opaque leaf in the fixed-arity e-graph.
    // Certify its cells once, following the same ABI cuts as projection.
    fn literal(&mut self, id: NodeId, dtype: Dtype, depth: usize) -> Option<Bounds> {
        let m = self.m;
        let id = self.cuts.resolve(m, id)?;
        if depth >= DEFAULT_MAX_DEPTH || m.is_sample_result(id) || m.sample_origin(id).is_some() {
            return None;
        }
        if let Node::Lit(Scalar::Real(x)) = m.node(id) {
            return Bounds::literal(*x, dtype);
        }
        if let Some(result) = self.tables.literal.get(&id) {
            return *result;
        }
        let Node::Call(c) = m.node(id) else {
            return None;
        };
        if !c.named.is_empty() || c.inputs.is_some() {
            return None;
        }
        let result = match (builtin(m, c)?, c.args.as_ref()) {
            ("vector", [first, rest @ ..]) => {
                self.literal(*first, dtype, depth + 1).and_then(|start| {
                    rest.iter().try_fold(start, |r, &x| {
                        Some(r.union(self.literal(x, dtype, depth + 1)?))
                    })
                })
            }
            ("neg", [x]) => self
                .literal(*x, dtype, depth + 1)
                .and_then(|x| x.unary("neg", dtype)),
            _ => return None,
        };
        self.tables.literal.insert(id, result);
        result
    }

    fn reads_table(&mut self, id: NodeId, depth: usize) -> bool {
        let m = self.m;
        let Some(id) = self.cuts.resolve(m, id) else {
            return false;
        };
        let Node::Call(c) = m.node(id) else {
            return false;
        };
        if depth >= DEFAULT_MAX_DEPTH {
            return false;
        }
        if let Some(&answer) = self.tables.reads.get(&id) {
            return answer;
        }
        let result = if matches!(builtin(m, c), Some("get" | "get0")) {
            matches!(c.args.as_ref(), [table, indices @ ..] if self.cuts.resolve(m,*table).is_some()
                && (1..=2).contains(&indices.len()) && indices.iter().all(|&i| self.cuts.abi_input(m,i)))
        } else {
            operation(m, c)
                .is_some_and(|(_, args)| args.iter().any(|&a| self.reads_table(a, depth + 1)))
        };
        self.tables.reads.insert(id, result);
        result
    }

    pub(super) fn table_map(&mut self, c: &Call, depth: usize) -> Option<String> {
        let Profile::StableHlo { dtype, .. } = self.profile else {
            return None;
        };
        if !self.tables.enabled {
            return None;
        }
        let m = self.m;
        let (op, args) = operation(m, c)?;
        if !args.iter().any(|&a| self.reads_table(a, depth + 1)) {
            return None;
        }
        // Do not expose a known invalid unary map as a competing reader.
        if let [read] = args
            && let Node::Call(access) = m.node(self.cuts.resolve(m, *read)?)
            && matches!(builtin(m, access), Some("get" | "get0"))
            && let Some(bounds) = self.literal(access.args[0], dtype, 0)
        {
            bounds.unary(op, dtype)?;
        }
        Some(if args.len() == c.args.len() {
            op.into()
        } else {
            format!("broadcast.{op}")
        })
    }

    fn read(&self, id: usize) -> Option<(usize, Lookup)> {
        let Term::Call(op, args) = &self.terms[id] else {
            return None;
        };
        let head = match op.as_str() {
            "get" => "get",
            "get0" => "get0",
            _ => return None,
        };
        let (&table, indices) = args.split_first()?;
        let Type::Array { shape, elem } = self.m.type_of(self.origins[table])? else {
            return None;
        };
        if **elem != Type::Scalar(ScalarType::Real)
            || indices.len() != shape.len()
            || !(1..=2).contains(&indices.len())
        {
            return None;
        }
        for &idx in indices {
            let node = self.origins[idx];
            if !self.cuts.abi_input(self.m, node) || !selector(self.m.type_of(node)?) {
                return None;
            }
        }
        let shape = crate::types::static_dims(shape)?;
        if shape.contains(&0) {
            return None;
        }
        Some((
            table,
            Lookup {
                head,
                indices: indices.to_vec(),
                shape,
            },
        ))
    }

    // At most two indices. Zip their common axes and cross independent axes.
    fn lookup_lanes(&self, lookup: &Lookup, batches: &HashMap<NodeId, &[u64]>) -> Option<i64> {
        let mut shapes = lookup.indices.iter().filter_map(|&i| {
            let node = flatppl_core::graph::resolve_ref(self.m, self.origins[i]).0;
            batches.get(&node).copied()
        });
        let first = shapes.next()?;
        let second = shapes.next().unwrap_or(first);
        first.iter().zip(second).try_fold(1i64, |n, (&x, &y)| {
            n.checked_mul(i64::try_from(x.max(y)).ok()?)
        })
    }

    pub(super) fn tabulate(&mut self, rules: &RulePolicy) {
        use FactArg::{Call, Expr, Int, Str};
        let Profile::StableHlo { dtype, .. } = self.profile else {
            return;
        };
        if self.tables.maps.is_empty() {
            return;
        }
        let batches: HashMap<_, _> = rules
            .input_batches
            .iter()
            .filter_map(|(name, shape)| {
                let binding = self.m.alias_target(self.m.symbol(name)?)?;
                Some((self.m.binding(binding).rhs, shape.as_slice()))
            })
            .collect();
        let mut mapped = HashMap::<usize, (usize, Lookup)>::new();
        let mut pending = Vec::new();
        'score: for &score in &self.tables.maps {
            let Term::Call(op, args) = &self.terms[score] else {
                continue;
            };
            let mut domain = None;
            let mut inputs = Vec::new();
            for &arg in args {
                if let Some((table, lookup)) = mapped.get(&arg).cloned().or_else(|| self.read(arg))
                {
                    if domain.as_ref().is_some_and(|d| *d != lookup) {
                        continue 'score;
                    }
                    domain = Some(lookup);
                    inputs.push(table);
                } else if self.m.type_of(self.origins[arg]) == Some(&Type::Scalar(ScalarType::Real))
                {
                    inputs.push(arg);
                } else {
                    continue 'score;
                }
            }
            let Some(domain) = domain else {
                continue;
            };
            // Charge the same lanes for the original reads and the new gather.
            if !batches.is_empty()
                && let Some(lanes) = self.lookup_lanes(&domain, &batches)
            {
                self.facts.push(fact("lookup-lanes", score, [Int(lanes)]));
                for &arg in args {
                    if matches!(&self.terms[arg], Term::Call(head, _) if head == "get" || head == "get0")
                    {
                        self.facts.push(fact("lookup-lanes", arg, [Int(lanes)]));
                    }
                }
            }
            let table = self.terms.len();
            let op = op.strip_prefix("broadcast.").unwrap_or(op);
            pending.extend_from_slice(&inputs);
            self.terms.push(Term::Call(format!("table.{op}"), inputs));
            let (shape, head) = if domain.shape.len() == 1 {
                ("real-vector", "B")
            } else {
                ("real-matrix", "T")
            };
            self.facts
                .push(fact(shape, table, domain.shape.iter().copied().map(Int)));
            let mut gather = vec![Str(domain.head), Expr(table)];
            gather.extend(domain.indices.iter().copied().map(Expr));
            self.facts
                .push(fact("baked-lookup", score, [Call(head, gather)]));
            mapped.insert(score, (table, domain));
        }
        let mut seen = HashSet::new();
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Term::Call(_, args) = &self.terms[id] {
                pending.extend_from_slice(args);
            } else if matches!(self.terms[id], Term::Leaf(_))
                && let Some(Bounds(lo, hi)) = self.literal(self.origins[id], dtype, 0)
            {
                self.facts.push(fact(
                    "table-range",
                    id,
                    [Int(lo.to_bits() as i64), Int(hi.to_bits() as i64)],
                ))
            }
        }
    }
}
