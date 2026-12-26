//! Lower derivative expressions to ordinary nodes in their enclosing graph.
use super::*;
use flatppl_core::{Idx, Inputs};

/// Whether the module can contain a language-level graph derivative or tangent constructor.
pub fn has_graph_requests(module: &Module) -> bool {
    module.has_graph_ad()
}

struct Request {
    site: NodeId,
    seed: NodeId,
    mode: Mode,
}

struct Group {
    boundary: Boundary,
    value: NodeId,
    layout: Layout,
    components: Vec<NodeId>,
    expansions: HashMap<NodeId, NodeId>,
    requests: Vec<Request>,
}

// The legacy query ABI flattens tuples. Language products preserve every tuple position.
enum Layout {
    Component,
    Zero(NodeId, Type),
    Tuple(Vec<Layout>),
}

impl Layout {
    fn read(
        module: &mut Module,
        node: NodeId,
        components: &mut Vec<NodeId>,
    ) -> Result<Self, Error> {
        let ty = module
            .type_of(node)
            .cloned()
            .ok_or_else(|| Error::new(Some(node), "missing derivative output type"))?;
        if let Type::Tuple(items) = &ty {
            let mut children = Vec::with_capacity(items.len());
            for index in 0..items.len() {
                let child = tuple::project(module, node, index);
                children.push(Self::read(module, child, components)?);
            }
            return Ok(Self::Tuple(children));
        }
        if ty.has_real_components() {
            components.push(node);
            Ok(Self::Component)
        } else if matches!(ty, Type::Any | Type::Deferred | Type::Var(_)) {
            Err(Error::new(
                Some(node),
                "the differentiated value has no inferred type",
            ))
        } else {
            let zero = ty.tuple_tangent_component().ok_or_else(|| {
                Error::new(Some(node), "unsupported discrete derivative component")
            })?;
            Ok(Self::Zero(node, zero))
        }
    }

    fn weights(&self, module: &mut Module, weight: NodeId, weights: &mut Vec<NodeId>) {
        match self {
            Self::Component => weights.push(weight),
            Self::Zero(..) => {}
            Self::Tuple(items) => {
                for (i, item) in items.iter().enumerate() {
                    let child = tuple::project(module, weight, i);
                    item.weights(module, child, weights);
                }
            }
        }
    }

    fn assemble(
        &self,
        emitter: &mut Emitter,
        values: &mut impl Iterator<Item = NodeId>,
    ) -> Result<NodeId, Error> {
        match self {
            Self::Component => Ok(values.next().expect("one product per active output")),
            Self::Zero(node, ty) => {
                let zero = real(&mut emitter.module, 0.0);
                tensor::fill_typed(emitter, zero, *node, ty).ok_or_else(|| {
                    Error::new(Some(*node), "cannot construct a discrete tangent zero")
                })
            }
            Self::Tuple(items) => {
                let items = items
                    .iter()
                    .map(|item| item.assemble(emitter, values))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(graph::call(&mut emitter.module, BuiltinId::Tuple, &items))
            }
        }
    }
}

fn promoted(module: &Module) -> HashSet<BindingId> {
    let Some(inputs) = module
        .symbol("inputs")
        .and_then(|name| module.binding_by_name(name))
    else {
        return HashSet::new();
    };
    abi_terms(module, inputs)
        .iter()
        .filter_map(|&node| {
            let Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) = module.node(node)
            else {
                return None;
            };
            module.alias_target(*name)
        })
        .collect()
}

fn visible_value(module: &Module, mut node: NodeId, promoted: &HashSet<BindingId>) -> NodeId {
    loop {
        match module.node(node) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => {
                let Some(binding) = module.alias_target(*name) else {
                    return node;
                };
                if promoted.contains(&binding) {
                    return node;
                }
                let rhs = module.binding(binding).rhs;
                if matches!(
                    module.node(rhs),
                    Node::Ref(Ref {
                        ns: RefNs::SelfMod,
                        ..
                    })
                ) {
                    return node;
                }
                node = rhs;
            }
            Node::Call(call)
                if matches!(
                    call.head.builtin(),
                    Some(BuiltinId::Tangent | BuiltinId::Cotangent | BuiltinId::Untangent)
                ) && call.args.len() == 1 =>
            {
                node = call.args[0]
            }
            _ => return node,
        }
    }
}

fn boundary(
    module: &mut Module,
    site: NodeId,
    entries: &[(Symbol, Ref)],
    scope: Option<NodeId>,
    promoted: &HashSet<BindingId>,
) -> Result<Boundary, Error> {
    let mut boundary = Boundary {
        inputs: promoted.clone(),
        graph: true,
        ..Boundary::default()
    };
    // A reified body's formal inputs are independent, even when a caller
    // later supplies the same expression for two of them.
    if let Some(scope) = scope
        && let Node::Call(call) = module.node(scope)
    {
        let formals = match &call.inputs {
            Some(Inputs::Spec(entries)) => entries,
            _ => module.auto_inputs_of(scope).unwrap_or_default(),
        };
        for (_, source) in formals {
            if source.ns == RefNs::SelfMod
                && let Some(binding) = module.alias_target(source.name)
            {
                boundary.inputs.insert(binding);
            }
        }
    }
    let independent = boundary.inputs.clone();
    let mut keys = HashSet::new();
    let mut labels = HashSet::new();
    let nodes = module.derivative_boundary_nodes(site).to_vec();
    for (&(label, source), &reference) in entries.iter().zip(&nodes) {
        let key = match source.ns {
            RefNs::SelfMod => {
                let binding = binding_target(module, site, source.name)?;
                let rhs = module.binding(binding).rhs;
                boundary.inputs.insert(binding);
                if !independent.contains(&binding)
                    && boundary.selected_nodes.insert(rhs, binding).is_some()
                {
                    return Err(Error::new(
                        Some(site),
                        "the derivative selects the same graph node twice",
                    ));
                }
                if let Some(ty) = module.type_of(rhs).cloned() {
                    module.set_type(reference, ty);
                }
                Key::Input(binding)
            }
            RefNs::Local => Key::Local(source.name),
            _ => {
                return Err(Error::new(
                    Some(site),
                    "resolve imported derivative variables before differentiating",
                ));
            }
        };
        if !labels.insert(label) || !keys.insert(key) {
            return Err(Error::new(
                Some(site),
                "derivative variables need distinct labels and nodes",
            ));
        }
        boundary.wrt.push(Input {
            name: label,
            key,
            reference,
        });
    }
    Ok(boundary)
}

fn sites(module: &Module) -> Vec<(NodeId, Option<NodeId>)> {
    let mut found = Vec::new();
    let mut seen = HashSet::new();
    let mut work: Vec<_> = module.bindings().map(|(_, b)| (b.rhs, None)).collect();
    work.reverse();
    while let Some((id, scope)) = work.pop() {
        if !seen.insert((id, scope)) {
            continue;
        }
        let Node::Call(call) = module.node(id) else {
            continue;
        };
        if matches!(
            call.head.builtin(),
            Some(
                BuiltinId::Jvp
                    | BuiltinId::Vjp
                    | BuiltinId::Tangent
                    | BuiltinId::Cotangent
                    | BuiltinId::Untangent
                    | BuiltinId::TangentSet
                    | BuiltinId::CotangentSet
            )
        ) || (matches!(
            call.head.builtin(),
            Some(BuiltinId::Add | BuiltinId::Sub | BuiltinId::Neg | BuiltinId::Mul)
        ) && matches!(
            module.type_of(id),
            Some(Type::Tangent(_) | Type::Cotangent(_))
        )) {
            found.push((id, scope));
        }
        let scope = if call.is_reification() {
            Some(id)
        } else {
            scope
        };
        work.extend(
            module
                .node(id)
                .children()
                .into_iter()
                .rev()
                .map(|child| (child, scope)),
        );
    }
    found
}

/// Replace the graph requests in an inferred module with ordinary FlatPPL expressions.
/// The module can contain arbitrary bindings; its query signature is preserved.
pub fn lower_graph_requests(module: &Module) -> Result<Module, Error> {
    lower_graph_requests_with(module, &LoweringOptions::default(), &Default::default())
}

/// Lower graph requests in a module prepared with these options and rules.
/// A nested product is prepared again with them after its inner products are lowered.
pub fn lower_graph_requests_with(
    module: &Module,
    options: &LoweringOptions<'_>,
    rules: &flatppl_determinizer::RulePolicy,
) -> Result<Module, Error> {
    lower_requests(module, false, options, rules)
}

pub(super) fn lower_requests(
    module: &Module,
    preserve_draws: bool,
    options: &LoweringOptions<'_>,
    rules: &flatppl_determinizer::RulePolicy,
) -> Result<Module, Error> {
    if !has_graph_requests(module) {
        return Ok(module.clone());
    }
    // Later rounds allocate new nodes. Report only nodes of the caller's module.
    let located = |node: Option<NodeId>| node.filter(|node| node.index() < module.node_count());
    let mut current = std::borrow::Cow::Borrowed(module);
    // A product on a differentiated path is ordinary FlatPPL once it is lowered.
    // Lower inner products first and differentiate their expressions.
    for _ in 0..DEFAULT_MAX_DEPTH {
        let occurrences = sites(&current);
        if occurrences.is_empty() {
            return Ok(current.into_owned());
        }
        let deferred = nested(&current, &occurrences);
        if deferred.is_empty() {
            return lower_round(&current, occurrences, preserve_draws).map_err(|mut error| {
                error.node = located(error.node);
                error
            });
        }
        let ready: Vec<_> = occurrences
            .into_iter()
            .filter(|(site, _)| !deferred.contains(site))
            .collect();
        let mut next = lower_round(&current, ready, preserve_draws).map_err(|mut error| {
            error.node = located(error.node);
            error
        })?;
        if let Some(diagnostic) = flatppl_infer::infer(&mut next)
            .into_iter()
            .find(|d| d.severity == flatppl_infer::Severity::Error)
        {
            return Err(Error::new(located(diagnostic.node), diagnostic.message));
        }
        // Lowered bodies and queries can now be applied and lowered like any other.
        let roots: Vec<_> = next.bindings().map(|(_, binding)| binding.name).collect();
        let next = flatppl_determinizer::prepare_graph_requests(
            &next,
            &flatppl_infer::ModuleBundle::new(),
            Some(&roots),
            options,
            rules,
        )
        .map_err(|error| Error::new(located(Some(error.node)), error.reason))?;
        current = std::borrow::Cow::Owned(next);
    }
    Err(Error::new(
        None,
        "nested derivatives exceed the expression depth limit",
    ))
}

fn is_product(module: &Module, node: NodeId) -> bool {
    graph::expect_call(module, node, BuiltinId::Jvp).is_some()
        || graph::expect_call(module, node, BuiltinId::Vjp).is_some()
}

// Every node a root reads, through bindings and callable bodies.
fn reachable(module: &Module, roots: &[NodeId]) -> HashSet<NodeId> {
    let mut seen = HashSet::new();
    let mut work = roots.to_vec();
    while let Some(node) = work.pop() {
        if !seen.insert(node) {
            continue;
        }
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = module.node(node)
            && let Some(binding) = module.alias_target(*name)
        {
            work.push(module.binding(binding).rhs);
        }
        module.for_each_child(node, |child| work.push(child));
    }
    seen
}

/// The sites to keep for a later round: each product whose value or direction
/// reads another product, and each wrapper an unlowered product still needs.
fn nested(module: &Module, occurrences: &[(NodeId, Option<NodeId>)]) -> HashSet<NodeId> {
    let products: HashSet<_> = occurrences
        .iter()
        .map(|&(site, _)| site)
        .filter(|&site| is_product(module, site))
        .collect();
    if products.len() < 2 {
        return HashSet::new();
    }
    let operands = |site: NodeId| {
        let Node::Call(call) = module.node(site) else {
            unreachable!()
        };
        call.args.to_vec()
    };
    let mut deferred: HashSet<_> = products
        .iter()
        .copied()
        .filter(|&site| {
            reachable(module, &operands(site))
                .iter()
                .any(|node| products.contains(node))
        })
        .collect();
    if deferred.is_empty() {
        return deferred;
    }
    // A later product needs its tangent-typed direction for re-inference.
    let directions: Vec<_> = deferred.iter().map(|&site| operands(site)[1]).collect();
    let directions = reachable(module, &directions);
    for &(site, _) in occurrences {
        if products.contains(&site) {
            continue;
        }
        if directions.contains(&site)
            || reachable(module, &operands(site))
                .iter()
                .any(|node| deferred.contains(node))
        {
            deferred.insert(site);
        }
    }
    deferred
}

fn lower_round(
    module: &Module,
    occurrences: Vec<(NodeId, Option<NodeId>)>,
    preserve_draws: bool,
) -> Result<Module, Error> {
    let promoted = promoted(module);
    let mut prepared = module.clone();
    let mut transforms = HashMap::new();
    let mut groups: Vec<Group> = Vec::new();
    let mut group_index = HashMap::new();
    let mut replacements = HashMap::new();

    let lowered: HashSet<_> = occurrences.iter().map(|&(site, _)| site).collect();
    for (site, scope) in occurrences {
        let Node::Call(call) = module.node(site) else {
            unreachable!()
        };
        let op = call.head.builtin().unwrap();
        if let Some(result) = tensor::lower_tangent_arithmetic(&mut prepared, site) {
            replacements.insert(site, result);
            continue;
        }
        if !matches!(op, BuiltinId::Jvp | BuiltinId::Vjp) {
            let [arg] = *call.args else {
                return Err(Error::new(Some(site), "expected one tangent argument"));
            };
            let replacement = if matches!(op, BuiltinId::TangentSet | BuiltinId::CotangentSet) {
                crate::tangent_sets::lower(&mut prepared, site, arg)?
            } else {
                arg
            };
            replacements.insert(site, replacement);
            continue;
        }
        let ([value, seed], Some(Inputs::Spec(entries))) = (call.args.as_ref(), &call.inputs)
        else {
            return Err(Error::new(
                Some(site),
                "a derivative needs an expression, a direction and explicit variables",
            ));
        };
        let boundary = boundary(&mut prepared, site, entries, scope, &promoted)?;
        let key = (
            scope,
            boundary.key(&prepared, *value)?,
            boundary
                .wrt
                .iter()
                .map(|v| (v.name, v.key))
                .collect::<Vec<_>>(),
        );
        let index = if let Some(&index) = group_index.get(&key) {
            index
        } else {
            let mut components = Vec::new();
            let layout = Layout::read(&mut prepared, *value, &mut components)?;
            let index = groups.len();
            groups.push(Group {
                value: *value,
                boundary,
                layout,
                components,
                expansions: HashMap::new(),
                requests: Vec::new(),
            });
            group_index.insert(key, index);
            index
        };
        groups[index].requests.push(Request {
            site,
            seed: *seed,
            mode: if op == BuiltinId::Jvp {
                Mode::Jvp
            } else {
                Mode::Vjp
            },
        });
    }
    let callbacks = !groups.is_empty() && callbacks::has_expansions(module);
    let draws = !groups.is_empty() && (0..module.node_count()).any(|i| matches!(module.node(NodeId::from_usize(i)),Node::Call(c) if matches!(c.head.builtin(),Some(BuiltinId::Draw | BuiltinId::BuiltinSample))));
    for group in &mut groups {
        if callbacks {
            group.expansions =
                callbacks::expand_graph(&mut prepared, group.value, &group.boundary.inputs);
        }
        if draws {
            let expansions = pathwise::prepare(
                &mut prepared,
                &group.components,
                &group.boundary,
                &group.expansions,
                &mut transforms,
            )?;
            for (&draw, &transport) in &expansions {
                flatppl_infer::annotate_rebuilt(&mut prepared, transport);
                let transport = &transforms[&draw];
                group.boundary.passive.insert(transport.reference);
                group
                    .boundary
                    .passive
                    .extend(transport.held.iter().copied());
            }
            group.expansions.extend(expansions);
        }
    }

    let mut requests = BTreeSet::new();
    let mut plans = Vec::with_capacity(groups.len());
    for group in &groups {
        let roots = group
            .components
            .iter()
            .map(|&node| group.boundary.key(&prepared, node))
            .collect::<Result<Vec<_>, _>>()?;
        let mut plan = Plan::new(&prepared, &group.boundary, Some(&group.expansions));
        for &root in &roots {
            plan.visit(root, 0)?;
        }
        for mode in [Mode::Jvp, Mode::Vjp] {
            if group.requests.iter().any(|r| r.mode == mode) {
                plan.collect_rules(mode, &mut requests);
            }
        }
        plans.push((plan, roots));
    }
    let rules = rules::Rules::load(requests)?;
    let output = prepared
        .symbol("outputs")
        .and_then(|n| prepared.binding_by_name(n));
    let mut emitter = Emitter::new(&prepared, &promoted, output);
    emitter.independent = (0..module.node_count())
        .map(NodeId::from_usize)
        .filter(|&node| is_product(module, node) && !lowered.contains(&node))
        .filter_map(|node| match module.node(node) {
            Node::Call(call) => match &call.inputs {
                Some(Inputs::Spec(entries)) => Some(entries.iter().map(|(_, source)| source.name)),
                _ => None,
            },
            _ => None,
        })
        .flatten()
        .collect();
    // Keep expressions with local operands inside their enclosing callable.
    emitter.inline = true;
    for (group, (plan, roots)) in groups.iter().zip(plans) {
        group.emit(&mut emitter, &plan, &roots, &rules, &mut replacements)?;
    }
    let mut realizations = HashMap::new();
    if preserve_draws {
        for (_, binding) in emitter.module.bindings() {
            realizations.entry(binding.rhs).or_insert(binding.name);
        }
    }
    for (
        draw,
        pathwise::Transport {
            value: transport,
            reference,
            source,
            ..
        },
    ) in transforms
    {
        if let Some(source) = source {
            // A retained draw is read through the binding that realizes it.
            let source = if preserve_draws {
                pathwise::realized_value(
                    &mut emitter.module,
                    draw,
                    realizations.get(&draw).copied(),
                )
            } else {
                source
            };
            replacements.insert(reference, source);
        } else if preserve_draws {
            let fixed = pathwise::source_reference(
                &mut emitter.module,
                draw,
                transport,
                realizations.get(&draw).copied(),
            )?;
            replacements.insert(reference, fixed);
            replacements.insert(transport, draw);
        } else {
            replacements.insert(draw, transport);
        }
    }
    graft(&mut emitter.module, &replacements)?;
    emitter.drop_unread_folds();
    Ok(emitter.module)
}

#[derive(Hash, Eq, PartialEq)]
enum Direction {
    Value(NodeId),
    Real(u64),
    Binding(BindingId),
}

fn direction(module: &Module, id: NodeId, promoted: &HashSet<BindingId>) -> Direction {
    let id = visible_value(module, id, promoted);
    match module.node(id) {
        Node::Lit(Scalar::Real(value)) => Direction::Real(value.to_bits()),
        Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) => module
            .alias_target(*name)
            .map(Direction::Binding)
            .unwrap_or(Direction::Value(id)),
        _ => Direction::Value(id),
    }
}

impl Group {
    fn self_adjoint(&self, plan: &Plan<'_>, roots: &[Key]) -> bool {
        let ([input], [root]) = (self.boundary.wrt.as_slice(), roots) else {
            return false;
        };
        if plan.module.type_of(self.value) != plan.module.type_of(input.reference) {
            return false;
        }
        if plan.module.type_of(self.value) == Some(&REAL) {
            return true;
        }
        if *root == input.key {
            return true;
        }
        plan.steps.iter().all(|step| {
            let pointwise = matches!(
                step.op,
                "add"
                    | "sub"
                    | "mul"
                    | "divide"
                    | "neg"
                    | "exp"
                    | "expm1"
                    | "log"
                    | "log1p"
                    | "sqrt"
                    | "pow"
                    | "sin"
                    | "cos"
                    | "tan"
                    | "sinh"
                    | "cosh"
                    | "tanh"
                    | "abs"
                    | "identity"
            ) && step.pointwise(plan.module);
            (pointwise || matches!(step.op, "softmax" | "l2unit") && plan.steps.len() == 1)
                && step
                    .targets
                    .iter()
                    .zip(&step.args)
                    .filter(|(k, _)| k.is_some_and(|k| plan.activity[&k]))
                    .all(|(_, arg)| plan.module.type_of(*arg) == plan.module.type_of(step.node))
        })
    }

    fn emit(
        &self,
        emitter: &mut Emitter,
        plan: &Plan<'_>,
        roots: &[Key],
        rules: &rules::Rules<'_>,
        replacements: &mut HashMap<NodeId, NodeId>,
    ) -> Result<(), Error> {
        emitter.numeric_terms = (self.requests.len() > 1).then(HashMap::new);
        let promoted = &self.boundary.inputs;
        let shared = self.self_adjoint(plan, roots);
        let mut cache = HashMap::new();
        for r in &self.requests {
            let operand = visible_value(&emitter.module, r.seed, promoted);
            let mut directions = Vec::new();
            if r.mode == Mode::Jvp {
                for input in &self.boundary.wrt {
                    directions.push(record::project(&mut emitter.module, operand, input.name));
                }
            } else {
                self.layout
                    .weights(&mut emitter.module, operand, &mut directions);
            }
            let key = (
                if shared { Mode::Jvp } else { r.mode },
                directions
                    .iter()
                    .map(|&v| direction(&emitter.module, v, promoted))
                    .collect::<Vec<_>>(),
            );
            let product = match cache.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    // A scan's reverse recurrence depends on this particular cotangent.
                    emitter.vector_scan_bars.clear();
                    e.insert(plan.product(
                        emitter,
                        rules,
                        roots,
                        &self.components,
                        &directions,
                        r.mode,
                    )?)
                }
            };
            let result = if r.mode == Mode::Jvp {
                self.layout
                    .assemble(emitter, &mut product.iter().copied())?
            } else {
                let fields = self
                    .boundary
                    .wrt
                    .iter()
                    .map(|v| v.name)
                    .zip(product.iter().copied())
                    .collect::<Vec<_>>();
                record::build_named(&mut emitter.module, BuiltinId::Record, &fields)
            };
            replacements.insert(r.site, result);
        }
        Ok(())
    }
}

/// Apply all substitutions once, including directions which are themselves products.
pub(super) fn graft(
    module: &mut Module,
    replacements: &HashMap<NodeId, NodeId>,
) -> Result<(), Error> {
    let bindings: Vec<_> = module.bindings().map(|(id, b)| (id, b.rhs)).collect();
    let mut rewritten = HashMap::new();
    let mut pending = HashSet::new();
    for (binding, root) in bindings {
        let mut work = vec![(root, false)];
        while let Some((node, finish)) = work.pop() {
            if rewritten.contains_key(&node) {
                continue;
            }
            if finish {
                let result = if let Some(to) = replacements.get(&node) {
                    rewritten[to]
                } else {
                    let children = module.node(node).children();
                    if children.iter().all(|c| rewritten[c] == *c) {
                        node
                    } else {
                        let children = children.iter().map(|c| rewritten[c]).collect::<Vec<_>>();
                        graph::rebuild_with_children(module, node, &children)
                    }
                };
                let result = if result != node
                    && let Node::Call(call) = module.node(result)
                    && matches!(call.head.builtin(),Some(BuiltinId::Get | BuiltinId::Get0))
                    && call.args.first().is_some_and(|&subject| matches!(module.node(subject),Node::Call(value) if matches!(value.head.builtin(),Some(BuiltinId::Record | BuiltinId::Tuple))))
                {
                    flatppl_determinizer::projected_child(module,result,&HashSet::new()).unwrap_or(result)
                } else {result};
                if let Some(ty) = module.type_of(node).cloned() {
                    module.set_type(result, ty.erase_tangent());
                }
                pending.remove(&node);
                rewritten.insert(node, result);
            } else {
                if !pending.insert(node) {
                    return Err(Error::new(Some(node), "cyclic derivative expression"));
                }
                work.push((node, true));
                if let Some(to) = replacements.get(&node) {
                    work.push((*to, false));
                } else {
                    module.for_each_child(node, |child| work.push((child, false)));
                }
            }
        }
        module.set_binding_rhs(binding, rewritten[&root]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn different_directions_share_the_cosine_coefficient() {
        let mut module = flatppl_syntax::parse(
            "x = elementof(reals)\ny = sin(x)\na = jvp(y, tangent((x = 2.0)), x)\nb = jvp(y, tangent((x = 3.0)), x)\ninputs = x\noutputs = (a, b)\n",
        )
        .unwrap();
        assert!(flatppl_infer::infer(&mut module).is_empty());
        let result = lower_graph_requests(&module).unwrap();
        let cosines = (0..result.node_count()).filter(|&i| {
            graph::expect_call(&result, NodeId::from_usize(i), BuiltinId::Cos).is_some()
        });
        assert_eq!(cosines.count(), 1);
    }
}
