//! Differentiate the mathematical integral, independently of the quadrature mesh.

use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::graph::{build_record, rebuild_with_children};
use flatppl_core::{CallHead, Dim, Scalar, Type};

use crate::{
    Boundary, Emitter, Error, HashMap, HashSet, Key, Mode, Module, Node, NodeId, Plan, Step,
};
use crate::{combine_contributions, forward_values, real, reverse_values, rules::Rules, tensor};

pub(super) struct Scope<'a> {
    pub(super) plan: Plan<'a>,
    root: Key,
    body: NodeId,
    axes: &'a [[NodeId; 3]],
    breakpoints: Breakpoints,
    active_cuts: Vec<usize>,
    logarithmic: bool,
}

#[derive(Default)]
struct Breakpoints {
    cuts: Vec<Cut>,
    intervals: Vec<(NodeId, NodeId, [NodeId; 2])>,
}

struct Cut {
    value: NodeId,
    comparisons: Vec<(NodeId, bool)>,
    intervals: Vec<(NodeId, NodeId, bool)>,
}

pub(super) fn visit<'a>(
    outer: &mut Plan<'a>,
    node: NodeId,
    integral: BuiltinId,
    args: &'a [NodeId],
    depth: usize,
) -> Result<bool, Error> {
    let [body, coordinates @ ..] = args else {
        return Err(Error::new(Some(node), "missing numerical integrand"));
    };
    let (axes, extra) = coordinates.as_chunks::<3>();
    if !extra.is_empty() || !matches!(axes.len(), 1 | 2) {
        return Err(Error::new(
            Some(node),
            "expected one or two integration axes",
        ));
    }
    let root = outer.query.key(outer.module, *body)?;
    let mut plan = Plan::new(outer.module, outer.query, outer.expansions);
    let interior_active = plan.visit(root, depth + 1)?;
    let breakpoints = find_cuts(outer.module, outer.query, *body, axes)?;
    let mut active_cuts = Vec::new();
    let mut args = Vec::new();
    let mut targets = Vec::new();
    let mut active = interior_active;
    for &[_, lo, hi] in axes {
        for bound in [lo, hi] {
            let key = outer.query.key(outer.module, bound)?;
            active |= outer.visit(key, depth + 1)?;
            targets.push(Some(key));
            args.push(bound);
        }
    }
    for (i, cut) in breakpoints.cuts.iter().enumerate() {
        let key = outer.query.key(outer.module, cut.value)?;
        if outer.visit(key, depth + 1)? {
            active = true;
            active_cuts.push(i);
            targets.push(Some(key));
            args.push(cut.value);
        }
    }
    for input in &outer.query.wrt {
        let key = input.key;
        if plan.activity.get(&key) == Some(&true) {
            outer.visit(key, depth + 1)?;
            targets.push(Some(key));
            args.push(input.reference);
        }
    }
    if active {
        outer.integrals.insert(
            node,
            Scope {
                plan,
                root,
                body: *body,
                axes,
                breakpoints,
                active_cuts,
                logarithmic: integral == BuiltinId::LogIntegral,
            },
        );
        outer.steps.push(Step {
            node,
            operator: Some(integral),
            law: None,
            op: integral.name(),
            args,
            targets,
            broadcast: false,
        });
    }
    Ok(active)
}

impl<'a> Scope<'a> {
    pub(super) fn integrand_adjoints(
        &self,
        emitter: &mut Emitter,
        rules: &Rules<'a>,
        mode: Mode,
    ) -> Result<HashMap<Key, NodeId>, Error> {
        if !self.plan.activity[&self.root] {
            return Ok(HashMap::new());
        }
        let one = real(&mut emitter.module, 1.0);
        let inline = std::mem::replace(&mut emitter.inline, true);
        let contributions = reverse_values(emitter, &self.plan, rules, &[self.root], &[one], mode);
        emitter.inline = inline;
        let mut contributions = contributions?;
        self.plan
            .query
            .wrt
            .iter()
            .filter_map(|input| {
                let key = input.key;
                let terms = contributions.remove(&key)?;
                Some(
                    combine_contributions(emitter, input.reference, terms)
                        .map(|value| (key, value)),
                )
            })
            .collect()
    }

    pub(super) fn pullback(
        &self,
        emitter: &mut Emitter,
        step: &Step<'_>,
        slot: usize,
        cotangent: NodeId,
        adjoints: &HashMap<Key, NodeId>,
    ) -> Result<NodeId, Error> {
        let scale =
            |module: &mut Module, factor| graph::call(module, BuiltinId::Mul, &[cotangent, factor]);
        let fixed = self.axes.len() * 2 + self.active_cuts.len();
        if slot < fixed {
            let factor = self.boundary(emitter, step.node, slot);
            return Ok(scale(&mut emitter.module, factor));
        }
        let key = step.targets[slot].unwrap();
        let &adjoint = adjoints
            .get(&key)
            .ok_or_else(|| Error::new(Some(step.node), "missing active integrand derivative"))?;
        let arg = step.args[slot];
        self.plan
            .module
            .type_of(arg)
            .and_then(|ty| self.capture_pullback(emitter, step.node, arg, ty, adjoint, &scale))
            .ok_or_else(|| {
                Error::new(
                    Some(arg),
                    "a numerical integral pullback needs a real scalar, fixed vector or matrix, or a record of these",
                )
            })
    }

    fn capture_pullback(
        &self,
        emitter: &mut Emitter,
        primal: NodeId,
        arg: NodeId,
        ty: &Type,
        adjoint: NodeId,
        scale: &impl Fn(&mut Module, NodeId) -> NodeId,
    ) -> Option<NodeId> {
        if let Type::Record(fields) = ty {
            let terms = fields
                .iter()
                .map(|(name, ty)| {
                    let field = crate::record::project(&mut emitter.module, arg, *name);
                    let adjoint = crate::record::project(&mut emitter.module, adjoint, *name);
                    Some((
                        *name,
                        self.capture_pullback(emitter, primal, field, ty, adjoint, scale)?,
                    ))
                })
                .collect::<Option<Vec<_>>>()?;
            return Some(build_record(&mut emitter.module, &terms));
        }
        let integrate = |emitter: &mut Emitter, indices: &[u32]| {
            let mut args = vec![adjoint];
            args.extend(
                indices
                    .iter()
                    .map(|&index| tensor::int(&mut emitter.module, i64::from(index))),
            );
            let component = graph::call(&mut emitter.module, BuiltinId::Get, &args);
            self.integrate(emitter, primal, component)
        };
        // Quadrature emits a scalar. Project each component of the shared
        // adjoint and restore the capture's shape outside the binder.
        let factor = match tensor::real_shape_of(ty)? {
            [] => self.integrate(emitter, primal, adjoint),
            shape if shape.contains(&Dim::Static(0)) => {
                let zero = real(&mut emitter.module, 0.0);
                tensor::fill_typed(emitter, zero, arg, ty)?
            }
            [Dim::Static(n)] => {
                let terms = (1..=*n)
                    .map(|i| integrate(emitter, &[i]))
                    .collect::<Vec<_>>();
                graph::call(&mut emitter.module, BuiltinId::Vector, &terms)
            }
            [Dim::Static(rows), Dim::Static(cols)] => {
                let mut vectors = Vec::new();
                for i in 1..=*rows {
                    let terms = (1..=*cols)
                        .map(|j| integrate(emitter, &[i, j]))
                        .collect::<Vec<_>>();
                    vectors.push(graph::call(&mut emitter.module, BuiltinId::Vector, &terms));
                }
                let vectors = graph::call(&mut emitter.module, BuiltinId::Vector, &vectors);
                graph::call(&mut emitter.module, BuiltinId::Rowstack, &[vectors])
            }
            _ => return None,
        };
        Some(scale(&mut emitter.module, factor))
    }

    pub(super) fn pushforward(
        &self,
        emitter: &mut Emitter,
        rules: &Rules<'a>,
        step: &Step<'_>,
        tangents: &HashMap<Key, NodeId>,
    ) -> Result<NodeId, Error> {
        let bounds = self.axes.len() * 2 + self.active_cuts.len();
        let mut terms = Vec::new();
        for (slot, key) in step.targets[..bounds].iter().enumerate() {
            if let Some(&tangent) = key.and_then(|key| tangents.get(&key)) {
                let factor = self.boundary(emitter, step.node, slot);
                let term = graph::call(&mut emitter.module, BuiltinId::Mul, &[tangent, factor]);
                terms.push(term);
            }
        }
        let captures = step.targets[bounds..]
            .iter()
            .flatten()
            .filter_map(|&key| tangents.get(&key).map(|&tangent| (key, tangent)))
            .collect::<HashMap<_, _>>();
        if !captures.is_empty()
            && let Some(term) = self.interior(emitter, rules, step.node, captures)?
        {
            terms.push(term);
        }
        Ok(emitter.named_adjoint("_ad_integral_tangent", step.node, &terms))
    }

    fn interior(
        &self,
        emitter: &mut Emitter,
        rules: &Rules<'a>,
        primal: NodeId,
        captures: HashMap<Key, NodeId>,
    ) -> Result<Option<NodeId>, Error> {
        // Keep expressions involving the integration coordinates inside the binder.
        let inline = std::mem::replace(&mut emitter.inline, true);
        let tangents = forward_values(emitter, &self.plan, rules, captures);
        emitter.inline = inline;
        let Some(&derivative) = tangents?.get(&self.root) else {
            return Ok(None);
        };
        Ok(Some(self.integrate(emitter, primal, derivative)))
    }

    fn integrate(&self, emitter: &mut Emitter, primal: NodeId, derivative: NodeId) -> NodeId {
        let (derivative, center) = if self.logarithmic && self.axes.len() == 1 {
            // Center the score before integration. A nearly constant score in a
            // tail interval would otherwise amplify rounding of the mass ratio.
            let mut points = HashMap::new();
            for &[point, lo, hi] in self.axes {
                points.insert(point, interior_point(&mut emitter.module, lo, hi));
            }
            let center = substitute(&mut emitter.module, derivative, &mut points);
            let center = emitter.primal(center);
            let finite = graph::call(&mut emitter.module, BuiltinId::Isfinite, &[center]);
            let zero = real(&mut emitter.module, 0.0);
            let center = graph::call(
                &mut emitter.module,
                BuiltinId::Ifelse,
                &[finite, center, zero],
            );
            let residual = graph::call(&mut emitter.module, BuiltinId::Sub, &[derivative, center]);
            (residual, Some(center))
        } else {
            (derivative, None)
        };
        let negative = graph::call(&mut emitter.module, BuiltinId::Neg, &[derivative]);
        let positive = self.integral_part(emitter, primal, derivative);
        let negative = self.integral_part(emitter, primal, negative);
        let signed = graph::call(&mut emitter.module, BuiltinId::Sub, &[positive, negative]);
        match center {
            Some(center) => graph::call(&mut emitter.module, BuiltinId::Add, &[signed, center]),
            None => signed,
        }
    }

    fn integral_part(&self, emitter: &mut Emitter, primal: NodeId, derivative: NodeId) -> NodeId {
        let module = &mut emitter.module;
        let zero = real(module, 0.0);
        let part = graph::call(module, BuiltinId::Max, &[derivative, zero]);
        if !self.logarithmic {
            return integral(emitter, BuiltinId::MassIntegral, part, self.axes.iter());
        }
        let (log_weight, log_mass) = self.normalization(emitter, primal);
        let module = &mut emitter.module;
        let part = graph::call(module, BuiltinId::Log, &[part]);
        let weighted = graph::call(module, BuiltinId::Add, &[log_weight, part]);
        let neg_inf = real(module, f64::NEG_INFINITY);
        let outside = graph::call(module, BuiltinId::Isinf, &[log_weight]);
        let weighted = graph::call(module, BuiltinId::Ifelse, &[outside, neg_inf, weighted]);
        normalized_log_integral(emitter, log_mass, weighted, self.axes.iter())
    }

    fn normalization(&self, emitter: &mut Emitter, primal: NodeId) -> (NodeId, NodeId) {
        if let Some(&normalization) = emitter.integral_log_weights.get(&primal) {
            return normalization;
        }
        let shift = emitter.primal(primal);
        let terms = self.log_weight_terms();
        let normalization = if self.axes.len() == 1 && terms.is_none() {
            (self.body, shift)
        } else {
            // Reuse the primal log mass as a shift. Reintegrating the shifted
            // weight recovers normalization even when the original log mass
            // rounded away a width or area factor.
            let weight = self.shifted_log_weight(&mut emitter.module, shift, terms);
            let mass = integral(emitter, BuiltinId::LogIntegral, weight, self.axes.iter());
            (weight, emitter.primal(mass))
        };
        emitter.integral_log_weights.insert(primal, normalization);
        normalization
    }

    fn shifted_log_weight(
        &self,
        module: &mut Module,
        shift: NodeId,
        terms: Option<(NodeId, NodeId)>,
    ) -> NodeId {
        let weight = graph::call(module, BuiltinId::Sub, &[self.body, shift]);
        let Some((offset, varying)) = terms else {
            return weight;
        };
        // Subtract the shift from the independent addend first so a large
        // common offset does not round away the variation along an edge.
        let offset = graph::call(module, BuiltinId::Sub, &[offset, shift]);
        let stable = graph::call(module, BuiltinId::Add, &[offset, varying]);
        let raw_finite = graph::call(module, BuiltinId::Isfinite, &[self.body]);
        let stable_finite = graph::call(module, BuiltinId::Isfinite, &[stable]);
        let safe = graph::call(module, BuiltinId::Land, &[raw_finite, stable_finite]);
        graph::call(module, BuiltinId::Ifelse, &[safe, stable, weight])
    }

    fn log_weight_terms(&self) -> Option<(NodeId, NodeId)> {
        let module = self.plan.module;
        let query = self.plan.query;
        let Key::Node(body) = query.key(module, self.body).ok()? else {
            return None;
        };
        let [a, b] = *graph::expect_call(module, body, BuiltinId::Add)?.args else {
            return None;
        };
        let points = self.axes.iter().map(|axis| axis[0]).collect::<HashSet<_>>();
        let a_varies = integrand_dependencies(module, query, &points, &[a]).ok()?.0;
        let b_varies = integrand_dependencies(module, query, &points, &[b]).ok()?.0;
        match (a_varies, b_varies) {
            (false, true) => Some((a, b)),
            (true, false) => Some((b, a)),
            _ => None,
        }
    }

    fn boundary(&self, emitter: &mut Emitter, primal: NodeId, slot: usize) -> NodeId {
        if slot >= self.axes.len() * 2 {
            let cut = &self.breakpoints.cuts[self.active_cuts[slot - self.axes.len() * 2]];
            return self.jump(emitter, primal, cut);
        }

        let axis = slot / 2;
        let sign = slot % 2;
        let point = self.axes[axis][0];
        let bound = self.axes[axis][sign + 1];
        let mut values = HashMap::from([(point, bound)]);
        for &(predicate, coordinate, [lo, hi]) in &self.breakpoints.intervals {
            if coordinate != point {
                continue;
            }
            let lower_op = if sign == 0 {
                BuiltinId::Le
            } else {
                BuiltinId::Lt
            };
            let upper_op = if sign == 0 {
                BuiltinId::Lt
            } else {
                BuiltinId::Le
            };
            let above = graph::call(&mut emitter.module, lower_op, &[lo, bound]);
            let below = graph::call(&mut emitter.module, upper_op, &[bound, hi]);
            values.insert(
                predicate,
                graph::call(&mut emitter.module, BuiltinId::Land, &[above, below]),
            );
        }
        for cut in &self.breakpoints.cuts {
            for &(predicate, true_on_left) in &cut.comparisons {
                let op = match (true_on_left, sign == 1) {
                    (true, true) => BuiltinId::Le,
                    (true, false) => BuiltinId::Lt,
                    (false, true) => BuiltinId::Gt,
                    (false, false) => BuiltinId::Ge,
                };
                let tied = graph::call(&mut emitter.module, op, &[bound, cut.value]);
                values.insert(predicate, tied);
            }
        }
        let (body, log_mass) = if self.logarithmic {
            self.normalization(emitter, primal)
        } else {
            (self.body, primal)
        };
        let body = substitute(&mut emitter.module, body, &mut values);
        let value = match (self.axes.len(), self.logarithmic) {
            (1, false) => body,
            (1, true) => log_ratio(emitter, log_mass, body),
            (_, false) => integral(
                emitter,
                BuiltinId::MassIntegral,
                body,
                [&self.axes[1 - axis]],
            ),
            (_, true) => normalized_log_integral(emitter, log_mass, body, [&self.axes[1 - axis]]),
        };
        if sign == 0 {
            graph::call(&mut emitter.module, BuiltinId::Neg, &[value])
        } else {
            value
        }
    }

    fn jump(&self, emitter: &mut Emitter, primal: NodeId, cut: &Cut) -> NodeId {
        let [point, lo, hi] = self.axes[0];
        let (body, log_mass) = if self.logarithmic {
            self.normalization(emitter, primal)
        } else {
            (self.body, primal)
        };
        let mut side = |left| {
            let mut values = HashMap::from([(point, cut.value)]);
            for &(predicate, true_on_left) in &cut.comparisons {
                let test = emitter
                    .module
                    .alloc(Node::Lit(Scalar::Bool(left == true_on_left)));
                values.insert(predicate, test);
            }
            for &(predicate, other, lower) in &cut.intervals {
                let test = if left == lower {
                    emitter.module.alloc(Node::Lit(Scalar::Bool(false)))
                } else {
                    let limits = if lower {
                        [cut.value, other]
                    } else {
                        [other, cut.value]
                    };
                    graph::call(&mut emitter.module, BuiltinId::Lt, &limits)
                };
                values.insert(predicate, test);
            }
            let body = substitute(&mut emitter.module, body, &mut values);
            if self.logarithmic {
                log_ratio(emitter, log_mass, body)
            } else {
                body
            }
        };
        let left = side(true);
        let right = side(false);
        let module = &mut emitter.module;
        let delta = graph::call(module, BuiltinId::Sub, &[left, right]);
        let inside = graph::call(module, BuiltinId::Lt, &[lo, cut.value]);
        let zero = real(module, 0.0);
        let delta = graph::call(module, BuiltinId::Ifelse, &[inside, delta, zero]);
        let inside = graph::call(module, BuiltinId::Lt, &[cut.value, hi]);
        graph::call(module, BuiltinId::Ifelse, &[inside, delta, zero])
    }
}

fn interior_point(module: &mut Module, lo: NodeId, hi: NodeId) -> NodeId {
    let lo_finite = graph::call(module, BuiltinId::Isfinite, &[lo]);
    let hi_finite = graph::call(module, BuiltinId::Isfinite, &[hi]);
    let half = real(module, 0.5);
    let lo_half = graph::call(module, BuiltinId::Mul, &[lo, half]);
    let hi_half = graph::call(module, BuiltinId::Mul, &[hi, half]);
    let middle = graph::call(module, BuiltinId::Add, &[lo_half, hi_half]);
    let one = real(module, 1.0);
    let above = graph::call(module, BuiltinId::Add, &[lo, one]);
    let below = graph::call(module, BuiltinId::Sub, &[hi, one]);
    let zero = real(module, 0.0);
    let from_lo = graph::call(module, BuiltinId::Ifelse, &[hi_finite, middle, above]);
    let from_hi = graph::call(module, BuiltinId::Ifelse, &[hi_finite, below, zero]);
    graph::call(module, BuiltinId::Ifelse, &[lo_finite, from_lo, from_hi])
}

fn integral<'a>(
    emitter: &mut Emitter,
    op: BuiltinId,
    body: NodeId,
    axes: impl IntoIterator<Item = &'a [NodeId; 3]>,
) -> NodeId {
    let module = &mut emitter.module;
    let mut args = vec![body];
    let mut coordinates = HashMap::new();
    for &[coordinate, lo, hi] in axes {
        // A named inner integral can reuse the primal's own coordinate.
        // Give this binder distinct IDs so quadrature rebinding keeps it fixed.
        let token = module.node_count() as i64;
        let token = tensor::int(module, token);
        let point = graph::call(module, BuiltinId::IntegrationPoint, &[token]);
        coordinates.insert(coordinate, point);
        args.extend([point, lo, hi]);
    }
    args[0] = substitute(module, body, &mut coordinates);
    let integral = graph::call(module, op, &args);
    // Primal conformance permits inner integrals only through closed
    // bindings. Keep derivative integrals at the same lexical boundary.
    if emitter.inline {
        emitter.define("_ad_integral", integral)
    } else {
        integral
    }
}

fn normalized_log_integral<'a>(
    emitter: &mut Emitter,
    log_mass: NodeId,
    body: NodeId,
    axes: impl IntoIterator<Item = &'a [NodeId; 3]>,
) -> NodeId {
    // Apply the normalization before quadrature. Otherwise a small primal
    // mass magnifies the numerator's absolute quadrature error.
    let body = graph::call(&mut emitter.module, BuiltinId::Sub, &[body, log_mass]);
    let value = integral(emitter, BuiltinId::LogIntegral, body, axes);
    graph::call(&mut emitter.module, BuiltinId::Exp, &[value])
}

fn log_ratio(emitter: &mut Emitter, log_mass: NodeId, numerator: NodeId) -> NodeId {
    let ratio = graph::call(&mut emitter.module, BuiltinId::Sub, &[numerator, log_mass]);
    graph::call(&mut emitter.module, BuiltinId::Exp, &[ratio])
}

fn substitute(module: &mut Module, id: NodeId, values: &mut HashMap<NodeId, NodeId>) -> NodeId {
    if let Some(&node) = values.get(&id) {
        return node;
    }
    // The verifier forbids a coordinate in a top-level binding.
    let children = module.node(id).children();
    let replaced = children
        .iter()
        .map(|&child| substitute(module, child, values))
        .collect::<Vec<_>>();
    let node = if children == replaced {
        id
    } else {
        rebuild_with_children(module, id, &replaced)
    };
    values.insert(id, node);
    node
}

fn find_cuts(
    module: &Module,
    query: &Boundary,
    body: NodeId,
    axes: &[[NodeId; 3]],
) -> Result<Breakpoints, Error> {
    let coordinates = axes.iter().map(|axis| axis[0]).collect::<HashSet<_>>();
    let mut seen = HashSet::new();
    let mut pending = vec![body];
    let mut indices = HashMap::new();
    let mut breakpoints = Breakpoints::default();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        let children = module.node(node).children();
        if let Node::Call(call) = module.node(node)
            && let CallHead::Builtin(op) = call.head
            && let [lhs, rhs] = call.args.as_ref()
            && matches!(
                op,
                BuiltinId::Lt | BuiltinId::Le | BuiltinId::Gt | BuiltinId::Ge | BuiltinId::In
            )
        {
            let lhs_is_point = coordinates.contains(lhs);
            let rhs_is_point = coordinates.contains(rhs);
            let (point, active) = integrand_dependencies(module, query, &coordinates, &children)?;
            if op == BuiltinId::In
                && lhs_is_point
                && let Key::Node(set) = query.key(module, *rhs)?
                && let Some(interval) = graph::expect_call(module, set, BuiltinId::Interval)
                && let &[lo, hi] = interval.args.as_ref()
                && !integrand_dependencies(module, query, &coordinates, &[lo, hi])?.0
                && let Some(&[_, bound_lo, bound_hi]) = axes.iter().find(|axis| axis[0] == *lhs)
            {
                let identical = query.key(module, lo)? == query.key(module, bound_lo)?
                    && query.key(module, hi)? == query.key(module, bound_hi)?;
                if identical || axes.len() == 1 {
                    breakpoints.intervals.push((node, *lhs, [lo, hi]));
                    if !identical {
                        for (value, other, lower) in [(lo, hi, true), (hi, lo, false)] {
                            let cut =
                                get_cut(module, query, &mut indices, &mut breakpoints, value)?;
                            cut.intervals.push((node, other, lower));
                        }
                    }
                    pending.extend(children);
                    continue;
                }
            }
            if point && axes.len() == 1 && op != BuiltinId::In && lhs_is_point != rhs_is_point {
                let value = if lhs_is_point { *rhs } else { *lhs };
                let (depends_on_point, _) =
                    integrand_dependencies(module, query, &coordinates, &[value])?;
                if !depends_on_point {
                    let true_on_left = matches!(op, BuiltinId::Lt | BuiltinId::Le) == lhs_is_point;
                    let cut = get_cut(module, query, &mut indices, &mut breakpoints, value)?;
                    cut.comparisons.push((node, true_on_left));
                    pending.extend(children);
                    continue;
                }
            }
            if point && active {
                return Err(Error::new(
                    Some(node),
                    "a moving cutoff needs a direct scalar coordinate comparison",
                ));
            }
        }
        pending.extend(children);
    }
    Ok(breakpoints)
}

fn get_cut<'a>(
    module: &Module,
    query: &Boundary,
    indices: &mut HashMap<Key, usize>,
    breakpoints: &'a mut Breakpoints,
    value: NodeId,
) -> Result<&'a mut Cut, Error> {
    let key = query.key(module, value)?;
    let i = *indices.entry(key).or_insert_with(|| {
        let i = breakpoints.cuts.len();
        breakpoints.cuts.push(Cut {
            value,
            comparisons: Vec::new(),
            intervals: Vec::new(),
        });
        i
    });
    Ok(&mut breakpoints.cuts[i])
}

fn integrand_dependencies(
    module: &Module,
    query: &Boundary,
    coordinates: &HashSet<NodeId>,
    terms: &[NodeId],
) -> Result<(bool, bool), Error> {
    let mut point = false;
    let mut active = false;
    let mut terms = terms.to_vec();
    let mut seen = HashSet::new();
    while let Some(term) = terms.pop() {
        if !seen.insert(term) {
            continue;
        }
        match query.key(module, term)? {
            key @ (Key::Input(_) | Key::Local(_)) => {
                active |= query.wrt.iter().any(|input| input.key == key);
            }
            Key::Node(node) => {
                point |= coordinates.contains(&node);
                module.for_each_child(node, |child| terms.push(child));
            }
        }
    }
    Ok((point, active))
}
