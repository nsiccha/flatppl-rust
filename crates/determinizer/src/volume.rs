//! Match a density factor against a forward volume *before* AD builds
//! separate 1/x and cot(x) terms. Only positive addends within one score
//! participate. In particular we never move a term through an image gate.
use std::collections::HashSet;

use flatppl_core::graph::{call, expect_call, rebuild_with_children};
use flatppl_core::{
    BuiltinId as B, ConstRef, DistId, Idx, Module, Node, NodeId, RefNs, Scalar, ScalarType, Symbol,
    Type,
};

use crate::density::builtin_op;

pub(crate) fn subtract(m: &mut Module, density: NodeId, volume: NodeId) -> NodeId {
    let score = call(m, B::Sub, &[density, volume]);
    m.mark_volume_subtraction(score);
    score
}

fn real(m: &mut Module, x: f64) -> NodeId {
    m.alloc(Node::Lit(Scalar::Real(x)))
}

fn literal(m: &Module, id: NodeId, x: f64) -> bool {
    match m.node(id) {
        Node::Lit(Scalar::Real(r)) => *r == x,
        Node::Lit(Scalar::Int(i)) => *i as f64 == x,
        _ => false,
    }
}

fn args<const N: usize>(m: &Module, id: NodeId, op: B) -> Option<[NodeId; N]> {
    expect_call(m, id, op)?.args.as_ref().try_into().ok()
}

enum Walk {
    Sum,
    Product,
}

// A path refers to a single use, even when several terms share a node.
struct Path(Vec<(NodeId, usize)>);

impl Path {
    fn replace(self, m: &mut Module, mut node: NodeId) -> NodeId {
        for (parent, index) in self.0.into_iter().rev() {
            let mut children = m.node(parent).children();
            children[index] = node;
            node = rebuild_with_children(m, parent, &children);
        }
        node
    }
}

pub(crate) struct Stabilize {
    inputs: HashSet<Symbol>,
    pending: HashSet<NodeId>,
}

impl Stabilize {
    pub(crate) fn new(m: &Module) -> Self {
        let mut inputs = crate::canon::promoted_input_names(m);
        // A reification or derivative may also cut the graph at a named
        // expression. Its supplied value need not equal the original RHS.
        for i in 0..m.node_count() {
            let id = NodeId::from_usize(i);
            if let Node::Call(c) = m.node(id)
                && let Some(boundary) = &c.inputs
                && let Some(entries) = flatppl_core::calling::reified_inputs(m, id, boundary)
            {
                inputs.extend(
                    entries
                        .iter()
                        .filter(|(_, r)| r.ns == RefNs::SelfMod)
                        .map(|(_, r)| r.name),
                );
            }
        }
        Self {
            inputs,
            pending: HashSet::new(),
        }
    }

    fn resolve(&self, m: &Module, mut id: NodeId) -> NodeId {
        for _ in 0..m.node_count() {
            id = crate::canon::authored_container(m, id, &self.inputs);
            let Some(value) = crate::query_analysis::projected_child(m, id, &self.inputs) else {
                break;
            };
            id = value;
        }
        id
    }

    fn has_volume(&self, m: &Module, id: NodeId) -> bool {
        let id = self.resolve(m, id);
        m.is_volume_subtraction(id) || self.pending.contains(&id)
    }

    pub(crate) fn rewrite(&mut self, m: &mut Module, id: NodeId) -> Option<NodeId> {
        if let Some([base, vol]) = args(m, id, B::Sub) {
            if m.is_volume_subtraction(id) {
                let (base, vol) = self.pair(m, base, vol)?;
                return Some(subtract(m, base, vol));
            }
            if self.has_volume(m, base) {
                self.pending.insert(id);
            }
            return None;
        }
        // A separate summand can supply the numerator, as in a prior
        // on the angle that scales a second, conditional law.
        let mut terms = args::<2>(m, id, B::Add)?;
        let mut changed = false;
        for i in 0..2 {
            if !self.has_volume(m, terms[i]) {
                continue;
            }
            self.pending.insert(id);
            while let Some((score, other)) = self.edit(m, terms[i], &mut |m, sub| {
                if !m.is_volume_subtraction(sub) {
                    return None;
                }
                let [base, vol] = args(m, sub, B::Sub)?;
                let (other, vol) = self.pair(m, terms[1 - i], vol)?;
                Some((subtract(m, base, vol), other))
            }) {
                terms[i] = score;
                terms[1 - i] = other;
                changed = true;
            }
        }
        changed.then(|| {
            let sum = call(m, B::Add, &terms);
            self.pending.insert(sum);
            sum
        })
    }

    // Rebuild only one occurrence. Reused subexpressions, other outputs
    // and the inverse (including linsolve with the same matrix) stay intact.
    fn edit<T>(
        &self,
        m: &mut Module,
        root: NodeId,
        f: &mut impl FnMut(&mut Module, NodeId) -> Option<(NodeId, T)>,
    ) -> Option<(NodeId, T)> {
        let (path, (new, value)) = self.find(m, root, Walk::Sum, |m, _, id| f(m, id))?;
        Some((path.replace(m, new), value))
    }

    fn find<T>(
        &self,
        m: &mut Module,
        root: NodeId,
        walk: Walk,
        mut visit: impl FnMut(&mut Module, NodeId, NodeId) -> Option<T>,
    ) -> Option<(Path, T)> {
        let mut stack = vec![(root, 0, None::<(NodeId, usize)>)];
        let mut path = Vec::new();
        let mut seen = HashSet::new();
        while let Some((id, depth, edge)) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            path.truncate(depth);
            path.extend(edge);
            let resolved = self.resolve(m, id);
            if let Some(value) = visit(m, id, resolved) {
                return Some((Path(path), value));
            }
            let count = match (&walk, builtin_op(m, resolved)) {
                (Walk::Sum, Some(B::Add)) | (Walk::Product, Some(B::Mul)) => 2,
                (Walk::Sum, Some(B::Sub)) | (Walk::Product, Some(B::Abs | B::Neg)) => 1,
                _ => continue,
            };
            let Node::Call(call) = m.node(resolved) else {
                continue;
            };
            for (i, &child) in call.args.iter().take(count).enumerate().rev() {
                stack.push((child, path.len(), Some((resolved, i))));
            }
        }
        None
    }

    // One map can contribute several independent factors (r and sin(theta),
    // for instance). Each edit consumes one unguarded numerator.
    fn pair(&self, m: &mut Module, base: NodeId, vol: NodeId) -> Option<(NodeId, NodeId)> {
        let mut pair = self.pair_one(m, base, vol)?;
        while let Some(next) = self.pair_one(m, pair.0, pair.1) {
            pair = next;
        }
        Some(pair)
    }

    fn pair_one(&self, m: &mut Module, base: NodeId, vol: NodeId) -> Option<(NodeId, NodeId)> {
        self.edit(m, base, &mut |m, term| {
            let law = self.factor(m, term)?;
            for (i, &x) in law.points.iter().enumerate() {
                if !matches!(m.type_of(x), Some(Type::Scalar(ScalarType::Real))) {
                    continue;
                }
                if let Some((volume, matched)) = self.edit(m, vol, &mut |m, part| {
                    self.remove(m, part, x, matches!(law.law, Law::Log { absolute: true }))
                }) {
                    let mut density = law.adjust(m, term, i, &matched);
                    let mut volume = volume;
                    if matched.sine
                        && let Some((old, new, plane)) = self.angle_radius(m, x)
                    {
                        let angles = self
                            .direction(m, plane)
                            .map(|[a, b]| [call(m, B::Atan2, &[a, b]), call(m, B::Atan2, &[b, a])]);
                        let mut replace = |m: &Module, id| {
                            if m.structural_eq(id, old) {
                                return Some(new);
                            }
                            let angles = angles?;
                            let [a, b] = args(m, id, B::Atan2)?;
                            let project =
                                |v| crate::canon::project(m, v, &self.inputs).unwrap_or(v);
                            (0..2)
                                .find(|&i| {
                                    m.structural_eq(project(a), plane[i])
                                        && m.structural_eq(project(b), plane[1 - i])
                                })
                                .map(|i| angles[i])
                        };
                        density = crate::driver::map_tree(m, density, &mut replace);
                        volume = crate::driver::map_tree(m, volume, &mut replace);
                    }
                    return Some((density, volume));
                }
            }
            None
        })
    }

    // An inverse angle often starts with atan2(sqrt(a² + b²), z).
    // The squares can underflow before we even reach the volume guard.
    // Scale only this radius, in both copies of the matched coordinate.
    fn angle_radius(&self, m: &mut Module, angle: NodeId) -> Option<(NodeId, NodeId, [NodeId; 2])> {
        let [radius, _] = args(m, self.resolve(m, angle), B::Atan2)?;
        let [sum] = args(m, radius, B::Sqrt)?;
        let [a, b] = args(m, sum, B::Add)?;
        let base = |v| {
            if literal(m, v, 0.) {
                return Some(v);
            }
            let x = if let Some([x, n]) = args(m, v, B::Pow) {
                literal(m, n, 2.).then_some(x)?
            } else {
                let [x, y] = args(m, v, B::Mul)?;
                m.structural_eq(x, y).then_some(x)?
            };
            let x = crate::canon::project(m, x, &self.inputs).unwrap_or(x);
            matches!(m.type_of(x), Some(Type::Scalar(ScalarType::Real))).then_some(x)
        };
        let (x, y) = (base(a)?, base(b)?);
        if literal(m, x, 0.) || literal(m, y, 0.) {
            let v = if literal(m, x, 0.) { y } else { x };
            return Some((radius, call(m, B::Abs, &[v]), [x, y]));
        }
        let ax = call(m, B::Abs, &[x]);
        let ay = call(m, B::Abs, &[y]);
        let scale = call(m, B::Max, &[ax, ay]);
        let zero = real(m, 0.);
        let nonzero = call(m, B::Gt, &[scale, zero]);
        let finite = call(m, B::Isfinite, &[scale]);
        let use_scale = call(m, B::Land, &[nonzero, finite]);
        let one = real(m, 1.);
        let scale = call(m, B::Ifelse, &[use_scale, scale, one]);
        let a = call(m, B::Divide, &[x, scale]);
        let b = call(m, B::Divide, &[y, scale]);
        let aa = call(m, B::Mul, &[a, a]);
        let bb = call(m, B::Mul, &[b, b]);
        let squares = call(m, B::Add, &[aa, bb]);
        let norm = call(m, B::Sqrt, &[squares]);
        Some((radius, call(m, B::Mul, &[scale, norm]), [x, y]))
    }

    // atan2(b*t, a*t) depends on the sign of t, never its magnitude.
    // Otherwise the two partials of order 1/t can swallow the radial
    // derivative. Preserve both quadrants and the original zero case.
    fn direction(&self, m: &mut Module, [x, y]: [NodeId; 2]) -> Option<[NodeId; 2]> {
        let factors = args::<2>(m, x, B::Mul).into_iter().flatten();
        for t in [x, y].into_iter().chain(factors) {
            if matches!(m.node(t), Node::Lit(_) | Node::Const(_))
                || !matches!(m.type_of(t), Some(Type::Scalar(ScalarType::Real)))
            {
                continue;
            }
            let Some((a, _)) = self.product(m, x, t, false) else {
                continue;
            };
            let Some((b, _)) = self.product(m, y, t, false) else {
                continue;
            };
            let zero = real(m, 0.);
            let one = real(m, 1.);
            let minus = real(m, -1.);
            let pos = call(m, B::Gt, &[t, zero]);
            let neg = call(m, B::Lt, &[t, zero]);
            let sign = call(m, B::Ifelse, &[neg, minus, t]);
            let sign = call(m, B::Ifelse, &[pos, one, sign]);
            return Some([a.replace(m, sign), b.replace(m, sign)]);
        }
        None
    }

    fn factor(&self, m: &Module, term: NodeId) -> Option<Factor> {
        if let Some([x]) = args(m, term, B::Log) {
            let point = args(m, x, B::Abs).map_or(x, |[v]| v);
            return Some(Factor {
                points: vec![point],
                law: Law::Log {
                    absolute: point != x,
                },
            });
        }
        // An iid law lowers to sum(broadcast(builtin_logdensityof, ...)).
        // Only a singleton parameter record broadcasts unchanged to each cell.
        let (dist, params, points, broadcast) = if let Some([cells]) = args(m, term, B::Sum) {
            let [op, dist, params, v] = args(m, cells, B::Broadcast)?;
            if m.const_ref(op) != Some(ConstRef::Builtin(B::BuiltinLogdensityof)) {
                return None;
            }
            let [record] = args(m, params, B::Broadcast)?;
            if m.const_ref(record) != Some(ConstRef::Builtin(B::Record)) {
                return None;
            }
            let points = expect_call(m, self.resolve(m, v), B::Vector)?.args.to_vec();
            (dist, params, points, true)
        } else {
            let [dist, params, x] = args(m, term, B::BuiltinLogdensityof)?;
            expect_call(m, params, B::Record)?;
            (dist, params, vec![x], false)
        };
        let Node::Call(c) = m.node(params) else {
            return None;
        };
        let field = |name| {
            let node = c.named.iter().find(|f| m.resolve(f.name) == name)?.value;
            if broadcast {
                Some(args::<1>(m, node, B::Vector)?[0])
            } else {
                Some(node)
            }
        };
        let law = match m.const_ref(dist)? {
            ConstRef::Builtin(B::Dist(DistId::Beta)) if literal(m, field("alpha")?, 2.) => {
                Law::Beta(field("beta")?)
            }
            ConstRef::Builtin(B::Dist(DistId::Gamma)) if literal(m, field("shape")?, 2.) => {
                Law::Gamma(field("rate")?)
            }
            _ => return None,
        };
        Some(Factor { points, law })
    }
    fn remove(
        &self,
        m: &mut Module,
        part: NodeId,
        x: NodeId,
        absolute: bool,
    ) -> Option<(NodeId, Matched)> {
        if let Some([mat]) = args(m, part, B::Logabsdet) {
            return self.determinant(m, mat, x, absolute);
        }
        // A synthesized power map expresses log(x) in output coordinates
        // as k * log(y), where the corresponding preimage is y^k.
        if let Some([k, logy]) = args(m, part, B::Mul)
            && let Some([y]) = args(m, logy, B::Log)
            && let Some([base, power]) = args(m, x, B::Pow)
            && m.structural_eq(y, base)
            && m.structural_eq(k, power)
            && matches!(m.node(k), Node::Lit(Scalar::Real(v)) if *v > 0.)
        {
            let mut matched = Matched::new(m, x, false, false);
            let zero = real(m, 0.);
            let in_domain = call(m, B::Gt, &[y, zero]);
            matched.active = call(m, B::Land, &[matched.active, in_domain]);
            let safe = matched.omit(m, y);
            let log = call(m, B::Log, &[safe]);
            return Some((call(m, B::Mul, &[k, log]), matched));
        }
        let [product] = args(m, part, B::Log)?;
        let signed = absolute && args::<1>(m, product, B::Abs).is_some();
        for sine in [true, false] {
            if let Some((path, factor)) = self.product(m, product, x, sine) {
                let found = Matched::new(m, x, sine, signed);
                let safe = found.omit(m, factor);
                let rest = path.replace(m, safe);
                return Some((call(m, B::Log, &[rest]), found));
            }
        }
        None
    }

    fn product(
        &self,
        m: &mut Module,
        root: NodeId,
        x: NodeId,
        sine: bool,
    ) -> Option<(Path, NodeId)> {
        self.find(m, root, Walk::Product, |m, id, term| {
            let t = if sine {
                args::<1>(m, term, B::Sin)?[0]
            } else {
                id
            };
            let project = |v| crate::canon::project(m, v, &self.inputs).unwrap_or(v);
            m.structural_eq(project(t), project(x)).then_some(id)
        })
    }

    // det(J) is linear in each column. Every nonzero cell in ONE column
    // must contain the same factor. A zero column proves nothing.
    fn determinant(
        &self,
        m: &mut Module,
        matrix: NodeId,
        x: NodeId,
        signed: bool,
    ) -> Option<(NodeId, Matched)> {
        let matrix = self.resolve(m, matrix);
        let [rows] = args(m, matrix, B::Rowstack)?;
        let rows = expect_call(m, self.resolve(m, rows), B::Vector)?
            .args
            .to_vec();
        let cells = rows
            .iter()
            .map(|&row| {
                let v = expect_call(m, self.resolve(m, row), B::Vector)?;
                (v.args.len() == rows.len()).then(|| v.args.to_vec())
            })
            .collect::<Option<Vec<_>>>()?;
        for sine in [true, false] {
            'column: for j in 0..rows.len() {
                let mut column = Vec::new();
                for (i, row) in cells.iter().enumerate() {
                    if literal(m, row[j], 0.) {
                        continue;
                    }
                    let Some((path, factor)) = self.product(m, row[j], x, sine) else {
                        continue 'column;
                    };
                    column.push((i, path, factor));
                }
                if !column.is_empty() {
                    let matched = Matched::new(m, x, sine, signed);
                    let mut new_rows = rows.clone();
                    for (i, path, factor) in column {
                        let mut new = cells[i].clone();
                        let safe = matched.omit(m, factor);
                        new[j] = path.replace(m, safe);
                        new_rows[i] = call(m, B::Vector, &new);
                    }
                    let rows = call(m, B::Vector, &new_rows);
                    let mat = call(m, B::Rowstack, &[rows]);
                    return Some((call(m, B::Logabsdet, &[mat]), matched));
                }
            }
        }
        None
    }
}

struct Matched {
    active: NodeId,
    sine: bool,
}

impl Matched {
    fn new(m: &mut Module, x: NodeId, sine: bool, signed: bool) -> Self {
        // Negative arguments require absolute values on both sides.
        let x = if signed { call(m, B::Abs, &[x]) } else { x };
        let zero = real(m, 0.);
        // Exact cancellation needs no series cutoff. Stay inside the
        // open unit interval shared by the supported positive laws.
        let cutoff = real(m, if sine { 0.125 } else { 1. });
        let positive = call(m, B::Gt, &[x, zero]);
        let near = call(m, B::Lt, &[x, cutoff]);
        Self {
            active: call(m, B::Land, &[positive, near]),
            sine,
        }
    }

    fn omit(&self, m: &mut Module, factor: NodeId) -> NodeId {
        let one = real(m, 1.);
        call(m, B::Ifelse, &[self.active, one, factor])
    }
}

// Integrate 1/x - cot(x) term by term. At |x| <= 1/8 the first omitted
// term of log(x/sin(x)) is below 5e-24. Evaluate the log series directly:
// lowering log1p to log(1 + delta) can lose the entire correction.
fn log_ratio(m: &mut Module, x: NodeId) -> NodeId {
    let u = call(m, B::Mul, &[x, x]);
    let mut p = real(m, 2.0 / 127_702_575.0);
    for coeff in [
        691.0 / 3_831_077_250.0,
        1.0 / 467_775.0,
        1.0 / 37_800.0,
        1.0 / 2_835.0,
        1.0 / 180.0,
        1.0 / 6.0,
    ] {
        let c = real(m, coeff);
        let term = call(m, B::Mul, &[u, p]);
        p = call(m, B::Add, &[c, term]);
    }
    call(m, B::Mul, &[u, p])
}

struct Factor {
    points: Vec<NodeId>,
    law: Law,
}

enum Law {
    Log { absolute: bool },
    Beta(NodeId),
    Gamma(NodeId),
}

impl Factor {
    fn adjust(&self, m: &mut Module, term: NodeId, i: usize, matched: &Matched) -> NodeId {
        let x = self.points[i];
        let zero = real(m, 0.);
        let a = call(m, B::Ifelse, &[matched.active, x, zero]);
        let ratio = if matched.sine { log_ratio(m, a) } else { zero };
        // Preserve the original density, including its endpoint convention,
        // outside the open interval. Mask the removed 1/x derivative inside.
        let half = real(m, 0.5);
        let raw = call(m, B::Ifelse, &[matched.active, half, x]);
        if let Law::Log { absolute } = self.law {
            let raw = if absolute {
                call(m, B::Abs, &[raw])
            } else {
                raw
            };
            let log = call(m, B::Log, &[raw]);
            return call(m, B::Ifelse, &[matched.active, ratio, log]);
        }
        let one = real(m, 1.);
        let rest = match self.law {
            // B(2,b) = 1/(b*(b+1)). Keep b and its derivative live.
            Law::Beta(b) => {
                let log = call(m, B::Log, &[b]);
                let next = call(m, B::Log1p, &[b]);
                let norm = call(m, B::Add, &[log, next]);
                let power = call(m, B::Sub, &[b, one]);
                let neg = call(m, B::Neg, &[a]);
                let tail = call(m, B::Log1p, &[neg]);
                let tail = call(m, B::Mul, &[power, tail]);
                call(m, B::Add, &[norm, tail])
            }
            Law::Gamma(rate) => {
                let log = call(m, B::Log, &[rate]);
                let norm = call(m, B::Add, &[log, log]);
                let decay = call(m, B::Mul, &[rate, a]);
                call(m, B::Sub, &[norm, decay])
            }
            Law::Log { .. } => unreachable!(),
        };
        let stable = call(m, B::Add, &[rest, ratio]);
        if let Some([cells]) = args(m, term, B::Sum) {
            let [op, dist, params, _] = args(m, cells, B::Broadcast).unwrap();
            let sum = |m: &mut Module, points: &[NodeId]| {
                let v = call(m, B::Vector, points);
                let terms = call(m, B::Broadcast, &[op, dist, params, v]);
                call(m, B::Sum, &[terms])
            };
            let original = sum(m, &[raw]);
            let selected = call(m, B::Ifelse, &[matched.active, stable, original]);
            let mut others = self.points.clone();
            others.remove(i);
            if others.is_empty() {
                return selected;
            }
            let rest = sum(m, &others);
            call(m, B::Add, &[rest, selected])
        } else {
            let [dist, params, _] = args(m, term, B::BuiltinLogdensityof).unwrap();
            let original = call(m, B::BuiltinLogdensityof, &[dist, params, raw]);
            call(m, B::Ifelse, &[matched.active, stable, original])
        }
    }
}
