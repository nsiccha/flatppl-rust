//! Derivative expansion for an execution model which retains its measure graph.

use super::*;
use flatppl_core::Idx;

/// Expand concrete language products while retaining every original binding
/// and draw. Uninstantiated generic callable definitions remain available.
pub fn expand_graph_requests(
    module: &Module,
    bundle: &flatppl_infer::ModuleBundle,
) -> Result<Module, Error> {
    if !module.has_graph_ad() && !bundle.modules().any(Module::has_graph_ad) {
        return Ok(module.clone());
    }
    let mut callees = HashMap::new();
    let calls: HashSet<_> = (0..module.node_count())
        .map(NodeId::from_usize)
        .filter(|&node| {
            let Node::Call(call) = module.node(node) else {
                return false;
            };
            let CallHead::User(callee) = call.head else {
                return false;
            };
            let callee = graph::resolve_ref(module, callee).0;
            *callees
                .entry(callee)
                .or_insert_with(|| imported_requests(module, bundle, callee))
        })
        .collect();
    let mut work = module.clone();
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();
    for (_, binding) in module.bindings() {
        collect(&work, binding.rhs, &[], &mut seen, &mut candidates, &calls);
    }
    if candidates.is_empty() {
        return Ok(module.clone());
    }
    let selections = bind_requests(&mut work, candidates, "selection", &HashMap::new());
    let mut selected_roots: Vec<_> = selections.iter().map(|(_, name, _)| *name).collect();
    if let Some(inputs) = module
        .symbol("inputs")
        .filter(|&name| module.binding_by_name(name).is_some())
    {
        selected_roots.push(inputs);
    }
    graph::retain_reachable(&mut work, &selected_roots);
    let grafted = flatppl_determinizer::graft_imports(&work, bundle)
        .map_err(|error| Error::new(Some(error.node), error.reason))?;
    work = grafted.module;
    let _ = flatppl_infer::infer(&mut work);
    flatppl_determinizer::specialize_graph_calls(&mut work);
    graph::retain_reachable(&mut work, &selected_roots);
    let selected: Vec<_> = selections
        .iter()
        .map(|&(node, name, scopes)| (node, unwrap(&work, name, scopes)))
        .collect();
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();
    let actuals = callable_actuals(&mut work);
    let called_scopes = actuals.keys().copied().collect();
    for (_, binding) in work.bindings() {
        collect(
            &work,
            binding.rhs,
            &[],
            &mut seen,
            &mut candidates,
            &called_scopes,
        );
    }
    let requests = bind_requests(&mut work, candidates, "request", &actuals);
    let mut roots: Vec<_> = requests.iter().map(|(_, name, _)| *name).collect();
    if let Some(inputs) = module
        .symbol("inputs")
        .filter(|&name| module.binding_by_name(name).is_some())
    {
        roots.push(inputs);
    }
    let empty_bundle = flatppl_infer::ModuleBundle::new();
    flatppl_determinizer::isolate_query_draws(&mut work, &roots);
    let prepared = flatppl_determinizer::prepare_graph_requests(
        &work,
        &empty_bundle,
        Some(&roots),
        &LoweringOptions::default(),
        &Default::default(),
    )
    .map_err(|error| Error::new(Some(error.node), error.reason))?;
    let mut expanded = expressions::lower_requests(
        &prepared,
        true,
        &LoweringOptions::default(),
        &Default::default(),
    )
    .map_err(|error| source_error(module, &work, &prepared, &requests, &selected, error))?;
    let mut point_names = HashMap::new();
    let retained: Vec<_> = expanded.bindings().map(|(id, b)| (id, b.clone())).collect();
    let mut points = Vec::new();
    for (id, mut binding) in retained {
        if let Some(original) = module.binding_by_name(binding.name)
            && expanded.query_pinned_rhs(id).is_some()
            && binding.rhs != module.binding(original).rhs
        {
            let name = fresh(&mut expanded, "point");
            let reference = expanded.alloc(Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }));
            point_names.insert(binding.name, reference);
            binding.name = name;
            binding.public = false;
            binding.synthetic = true;
            points.push(binding);
        }
    }
    for binding in points {
        expanded.add_binding(binding);
    }
    let point_replacements = reference_replacements(&expanded, &point_names);
    expressions::graft(&mut expanded, &point_replacements)?;
    let mut replacements: HashMap<_, _> = requests
        .iter()
        .map(|&(node, name, scopes)| (node, unwrap(&expanded, name, scopes)))
        .collect();
    for (node, value) in selected {
        if node != value {
            replacements.insert(node, value);
        }
    }
    // Imported realizations must still read their original module instance.
    let mut imported_names = HashMap::new();
    for (value, reader) in grafted.readers {
        if reader.index() >= module.node_count() || !matches!(module.node(reader), Node::Ref(_)) {
            continue;
        }
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = *work.node(value)
        {
            imported_names.insert(name, reader);
        } else {
            replacements.insert(value, reader);
        }
    }
    let mut generated: HashMap<_, _> = work
        .bindings()
        .chain(expanded.bindings())
        .filter(|(_, binding)| module.binding_by_name(binding.name).is_none())
        .map(|(_, binding)| (binding.name, binding.clone()))
        .collect();
    for (_, name, _) in requests.iter().chain(&selections) {
        generated.remove(name);
    }
    expanded.retain_bindings(&HashSet::new());
    let original_roots: Vec<_> = module.bindings().map(|(_, b)| b.name).collect();
    for (_, binding) in module.bindings() {
        expanded.add_binding(binding.clone());
    }
    let mut generated: Vec<_> = generated.into_values().collect();
    generated.sort_by_key(|binding| binding.name);
    for binding in generated {
        expanded.add_binding(binding);
    }
    replacements.extend(reference_replacements(&expanded, &imported_names));
    expressions::graft(&mut expanded, &replacements)?;
    graph::retain_reachable(&mut expanded, &original_roots);
    flatppl_determinizer::prepare_serialization(&mut expanded, None);
    source::factor_callables(&mut expanded);
    Ok(expanded)
}

fn reference_replacements(
    module: &Module,
    names: &HashMap<Symbol, NodeId>,
) -> HashMap<NodeId, NodeId> {
    if names.is_empty() {
        return HashMap::new();
    }
    (0..module.node_count())
        .map(NodeId::from_usize)
        .filter_map(|node| match module.node(node) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => names.get(name).map(|&value| (node, value)),
            _ => None,
        })
        .collect()
}

fn source_error(
    original: &Module,
    work: &Module,
    prepared: &Module,
    requests: &[(NodeId, Symbol, usize)],
    selected: &[(NodeId, NodeId)],
    mut error: Error,
) -> Error {
    let Some(node) = error.node else { return error };
    if original.span_of(node).is_some() {
        return error;
    }
    for &(request, name, _) in requests {
        let Some(binding) = prepared.binding_by_name(name) else {
            continue;
        };
        if !reaches(prepared, prepared.binding(binding).rhs, node) {
            continue;
        }
        if original.span_of(request).is_some() {
            error.node = Some(request);
            return error;
        }
        if let Some(&(source, _)) = selected.iter().find(|&&(source, value)| {
            original.span_of(source).is_some() && reaches(work, value, request)
        }) {
            error.node = Some(source);
            return error;
        }
    }
    error
}

fn reaches(module: &Module, root: NodeId, target: NodeId) -> bool {
    let mut pending = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if node == target {
            return true;
        }
        if !seen.insert(node) {
            continue;
        }
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = module.node(node)
            && let Some(binding) = module.binding_by_name(*name)
        {
            pending.push(module.binding(binding).rhs);
        }
        module.for_each_child(node, |child| pending.push(child));
    }
    false
}

fn bind_requests(
    module: &mut Module,
    candidates: Vec<(NodeId, Vec<NodeId>)>,
    kind: &str,
    actuals: &HashMap<NodeId, Vec<NodeId>>,
) -> Vec<(NodeId, Symbol, usize)> {
    let mut requests = Vec::new();
    for (node, scopes) in candidates {
        let mut value = node;
        for &scope in scopes.iter().rev() {
            let Node::Call(mut call) = module.node(scope).clone() else {
                unreachable!()
            };
            call.args[0] = value;
            value = module.alloc(Node::Call(call));
            if let Some(inputs) = module.auto_inputs_of(scope).map(<[_]>::to_vec) {
                module.set_auto_inputs(value, inputs.into());
            }
            if let Some(args) = actuals.get(&scope) {
                value = module.alloc(Node::Call(flatppl_core::Call {
                    head: CallHead::User(value),
                    args: args.clone().into(),
                    named: Box::new([]),
                    inputs: None,
                }));
            }
        }
        let name = fresh(module, kind);
        module.add_binding(Binding {
            name,
            rhs: value,
            doc: None,
            public: false,
            synthetic: true,
        });
        requests.push((node, name, scopes.len()));
    }
    requests
}

fn unwrap(module: &Module, name: Symbol, scopes: usize) -> NodeId {
    let mut value = module
        .binding(module.binding_by_name(name).expect("request root"))
        .rhs;
    for _ in 0..scopes {
        if let Node::Call(call) = module.node(value)
            && let CallHead::User(callee) = call.head
        {
            value = graph::resolve_ref(module, callee).0;
        }
        let Node::Call(call) = module.node(value) else {
            unreachable!()
        };
        value = call.args[0];
    }
    value
}

fn callable_actuals(module: &mut Module) -> HashMap<NodeId, Vec<NodeId>> {
    let mut actuals = HashMap::new();
    let count = module.node_count();
    for index in 0..count {
        let Node::Call(call) = module.node(NodeId::from_usize(index)).clone() else {
            continue;
        };
        let CallHead::User(callee) = call.head else {
            continue;
        };
        let callee = graph::resolve_ref(module, callee).0;
        let Node::Call(function) = module.node(callee) else {
            continue;
        };
        if !function.is_reification() {
            continue;
        }
        let Some(inputs) = function.inputs.as_ref() else {
            continue;
        };
        let Some(entries) = flatppl_core::calling::reified_inputs(module, callee, inputs) else {
            continue;
        };
        let names: Vec<_> = entries.iter().map(|(name, _)| *name).collect();
        let keyword = matches!(inputs, flatppl_core::Inputs::Auto);
        if let Some(values) =
            flatppl_core::calling::bind_call_args(module, &names, &call.args, &call.named, keyword)
            && values.iter().all(|&value| {
                module
                    .type_of(value)
                    .is_some_and(|ty| ty.is_concrete_value() || matches!(ty, Type::RngState))
            })
        {
            actuals.insert(callee, values);
        }
    }
    actuals
}

fn fresh(module: &mut Module, kind: &str) -> Symbol {
    let mut index = module.binding_count();
    loop {
        let name = module.intern(&format!("__ad_{kind}_{index}"));
        if module.binding_by_name(name).is_none() {
            return name;
        }
        index += 1;
    }
}

fn collect(
    module: &Module,
    node: NodeId,
    scopes: &[NodeId],
    seen: &mut HashSet<NodeId>,
    output: &mut Vec<(NodeId, Vec<NodeId>)>,
    calls: &HashSet<NodeId>,
) {
    if !seen.insert(node) {
        return;
    }
    let Node::Call(call) = module.node(node) else {
        return;
    };
    let product = matches!(call.head.builtin(), Some(BuiltinId::Jvp | BuiltinId::Vjp));
    let wrapper = matches!(
        call.head.builtin(),
        Some(
            BuiltinId::Tangent
                | BuiltinId::Cotangent
                | BuiltinId::Untangent
                | BuiltinId::TangentSet
                | BuiltinId::CotangentSet
        )
    );
    let concrete = module.type_of(node).is_some_and(Type::is_concrete_value);
    let instantiated = !scopes.is_empty() && scopes.iter().all(|scope| calls.contains(scope));
    let set = matches!(
        call.head.builtin(),
        Some(BuiltinId::TangentSet | BuiltinId::CotangentSet)
    );
    if (product && (concrete || scopes.is_empty() || instantiated))
        || (wrapper
            && (concrete || set || scopes.is_empty() || instantiated)
            && (!untyped(module, node) || scopes.is_empty() || instantiated))
    {
        output.push((node, scopes.to_vec()));
        return;
    }
    if let CallHead::User(_) = call.head
        && calls.contains(&node)
        && call
            .args
            .iter()
            .chain(call.named.iter().map(|n| &n.value))
            .all(|&arg| module.type_of(arg).is_some_and(Type::is_concrete_value))
    {
        output.push((node, scopes.to_vec()));
        return;
    }
    let mut nested = scopes.to_vec();
    if call.is_reification() {
        nested.push(node);
    }
    for child in module.node(node).children() {
        collect(module, child, &nested, seen, output, calls);
    }
}

fn imported_requests(module: &Module, bundle: &flatppl_infer::ModuleBundle, root: NodeId) -> bool {
    let mut pending = vec![(module, bundle.root(), root)];
    let mut seen = HashSet::new();
    while let Some((module, path, node)) = pending.pop() {
        if !seen.insert((path, node)) {
            continue;
        }
        match module.node(node) {
            Node::Call(call)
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
                ) =>
            {
                return true;
            }
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => {
                if let Some(binding) = module.binding_by_name(*name) {
                    pending.push((module, path, module.binding(binding).rhs));
                }
            }
            Node::Ref(Ref {
                ns: RefNs::Module(alias),
                name,
            }) => {
                let Some(binding) = module.alias_target(*alias) else {
                    continue;
                };
                let Node::Call(load) = module.node(module.binding(binding).rhs) else {
                    continue;
                };
                let Some(literal) = flatppl_infer::module_source(module, load) else {
                    continue;
                };
                let Some(identity) = bundle.identity_of(path, literal) else {
                    continue;
                };
                let Some(dependency) = bundle.get_by_id(identity) else {
                    continue;
                };
                let Some(member) = dependency
                    .symbol(module.resolve(*name))
                    .and_then(|name| dependency.binding_by_name(name))
                else {
                    continue;
                };
                pending.push((dependency, identity, dependency.binding(member).rhs));
            }
            _ => module.for_each_child(node, |child| pending.push((module, path, child))),
        }
    }
    false
}

fn untyped(module: &Module, root: NodeId) -> bool {
    visit(module, root, |node, call| {
        matches!(call.head.builtin(), Some(BuiltinId::Jvp | BuiltinId::Vjp))
            && !module.type_of(node).is_some_and(Type::is_concrete_value)
    })
}

fn visit(
    module: &Module,
    root: NodeId,
    matches: impl Fn(NodeId, &flatppl_core::Call) -> bool,
) -> bool {
    let mut pending = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        match module.node(node) {
            Node::Call(call) if matches(node, call) => return true,
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => {
                if let Some(binding) = module.binding_by_name(*name) {
                    pending.push(module.binding(binding).rhs);
                }
            }
            _ => module.for_each_child(node, |child| pending.push(child)),
        }
    }
    false
}
