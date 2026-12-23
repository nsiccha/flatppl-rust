use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use flatppl_core::graph;
use flatppl_core::{BuiltinId, Idx, Module, Node, NodeId, RefNs, Scalar};
use flatppl_fileaccess::Location;
use serde::{Deserialize, Serialize};

#[derive(Clone, Deserialize)]
pub(crate) struct Request {
    pub source: String,
    pub path: Option<String>,
    #[serde(default)]
    pub sources: HashMap<String, String>,
    #[serde(default)]
    pub resolutions: BTreeMap<String, Edges>,
}

impl Request {
    pub(crate) fn resolve_modules(
        &self,
        root: &Module,
        path: &str,
    ) -> Result<flatppl_infer::ModuleBundle, Failure> {
        let modules = self
            .resolutions
            .iter()
            .map(|(path, edges)| (path.clone(), edges.modules.clone()))
            .collect();
        flatppl_mathdoc::render::resolve_bundle(root, path, &self.sources, &modules)
            .map_err(|message| failure(path, &self.source, None, message))
    }
}

#[derive(Clone, Default, Deserialize, Serialize)]
pub(crate) struct Edges {
    #[serde(default)]
    pub modules: HashMap<String, String>,
    #[serde(default)]
    pub data: HashMap<String, String>,
}

#[derive(Serialize)]
pub(crate) struct Response {
    pub source: String,
    pub sources: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolutions: Option<BTreeMap<String, Edges>>,
}

#[derive(Serialize)]
pub(crate) struct Failure {
    message: String,
    path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    loc: Option<Loc>,
}

#[derive(Serialize)]
struct Loc {
    start: usize,
    end: usize,
}

/// Expand concrete derivative calls in a host-resolved source bundle. Success
/// returns `{source,sources,resolutions?}`; source errors return `{error:{message,
/// path,loc?}}`, with numeric UTF-16 offsets into the original source.
pub fn expand_derivatives_str(input: &str) -> Result<String, String> {
    let request: Request =
        serde_json::from_str(input).map_err(|error| format!("request: {error}"))?;
    let path = request.path.as_deref().unwrap_or("model.flatppl");
    match expand(&request, path) {
        Ok(response) => serde_json::to_string(&response).map_err(|error| error.to_string()),
        Err(error) => serde_json::to_string(&serde_json::json!({"error":error}))
            .map_err(|error| error.to_string()),
    }
}

pub(crate) struct Resolved {
    pub module: Module,
    pub bundle: flatppl_infer::ModuleBundle,
    pub data_keys: HashMap<String, String>,
}

pub(crate) fn resolve(request: &Request, path: &str) -> Result<Resolved, Failure> {
    let root = flatppl_syntax::parse(&request.source)
        .map_err(|error| failure(path, &request.source, error.span, error.message))?;
    let mut bundle = request.resolve_modules(&root, path)?;
    let dependencies: Vec<_> = bundle
        .module_entries()
        .map(|(path, module)| (path.to_string(), module.clone()))
        .collect();
    let mut data_keys = HashMap::new();
    let mut used: HashSet<String> = request
        .resolutions
        .values()
        .flat_map(|edges| edges.data.keys().cloned())
        .collect();
    for module in std::iter::once(&root).chain(dependencies.iter().map(|(_, module)| module)) {
        for index in 0..module.node_count() {
            if let Some((_, _, literal)) = data_source(module, NodeId::from_usize(index)) {
                used.insert(literal.to_string());
            }
        }
    }
    for (path, mut module) in dependencies {
        rebase_data(
            &mut module,
            &path,
            &request.resolutions,
            &mut data_keys,
            &mut used,
        );
        bundle.insert(path, Arc::new(module));
    }
    Ok(Resolved {
        module: root,
        bundle,
        data_keys,
    })
}

pub(crate) fn expand(request: &Request, path: &str) -> Result<Response, Failure> {
    let Resolved {
        module: mut root,
        mut bundle,
        data_keys,
    } = resolve(request, path)?;
    let mut changed = BTreeMap::new();
    let mut resolutions = request.resolutions.clone();
    let mut added = false;
    let mut paths: Vec<_> = bundle
        .module_entries()
        .map(|(path, _)| path.to_string())
        .collect();
    paths.sort();
    for dependency in paths {
        let mut module = bundle
            .get_by_id(&dependency)
            .expect("parsed dependency")
            .clone();
        let mut local = bundle.clone();
        local.set_root(dependency.clone());
        let source = &request.sources[&dependency];
        if let Some(expanded) = expand_module(&mut module, &local, &dependency, source)? {
            added |= register_data(&expanded, &dependency, &data_keys, &mut resolutions);
            changed.insert(dependency.clone(), flatppl_syntax::print(&expanded));
            bundle.insert(dependency, Arc::new(expanded));
        }
    }
    bundle.set_root(path);
    let source = if let Some(expanded) = expand_module(&mut root, &bundle, path, &request.source)? {
        added |= register_data(&expanded, path, &data_keys, &mut resolutions);
        flatppl_syntax::print(&expanded)
    } else {
        request.source.clone()
    };
    Ok(Response {
        source,
        sources: changed,
        resolutions: added.then_some(resolutions),
    })
}

pub(crate) fn register_data(
    module: &Module,
    path: &str,
    data_keys: &HashMap<String, String>,
    resolutions: &mut BTreeMap<String, Edges>,
) -> bool {
    if data_keys.is_empty() {
        return false;
    }
    let mut added = false;
    let identities: HashMap<_, _> = data_keys
        .iter()
        .map(|(identity, key)| (key.as_str(), identity.as_str()))
        .collect();
    let mut pending: Vec<_> = module.bindings().map(|(_, binding)| binding.rhs).collect();
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        if let Some((_, _, literal)) = data_source(module, node)
            && let Some(&identity) = identities.get(literal)
        {
            let edges = resolutions.entry(path.to_string()).or_default();
            if edges
                .data
                .get(literal)
                .is_none_or(|value| value != identity)
            {
                edges.data.insert(literal.to_string(), identity.to_string());
                added = true;
            }
        }
        module
            .node(node)
            .for_each_child(|child| pending.push(child));
    }
    added
}

fn expand_module(
    module: &mut Module,
    bundle: &flatppl_infer::ModuleBundle,
    path: &str,
    source: &str,
) -> Result<Option<Module>, Failure> {
    let diagnostics = flatppl_infer::infer_module(module, bundle, flatppl_infer::Level::Shape);
    for diagnostic in diagnostics {
        if diagnostic.severity == flatppl_infer::Severity::Error
            && let Some(node) = diagnostic.node
            && direct_request(module, node)
        {
            return Err(failure(
                path,
                source,
                module.span_of(node).map(|span| (span.start, span.end)),
                diagnostic.message,
            ));
        }
    }
    let expanded = flatppl_autodiff::expand_graph_requests(module, bundle).map_err(|error| {
        failure(
            path,
            source,
            error
                .node
                .and_then(|node| module.span_of(node))
                .map(|span| (span.start, span.end)),
            error.to_string(),
        )
    })?;
    let unchanged = module.bindings().count() == expanded.bindings().count()
        && module
            .bindings()
            .zip(expanded.bindings())
            .all(|((_, a), (_, b))| a.name == b.name && a.rhs == b.rhs);
    Ok((!unchanged).then_some(expanded))
}

fn direct_request(module: &Module, target: NodeId) -> bool {
    if !matches!(module.node(target),Node::Call(call) if matches!(call.head.builtin(),Some(BuiltinId::Jvp | BuiltinId::Vjp | BuiltinId::Tangent | BuiltinId::Cotangent | BuiltinId::TangentSet | BuiltinId::CotangentSet)))
    {
        return false;
    }
    let mut pending: Vec<_> = module.bindings().map(|(_, b)| b.rhs).collect();
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if node == target {
            return true;
        }
        if !seen.insert(node) {
            continue;
        }
        if matches!(module.node(node),Node::Call(call) if call.is_reification()) {
            continue;
        }
        module
            .node(node)
            .for_each_child(|child| pending.push(child));
    }
    false
}

fn data_source(module: &Module, id: NodeId) -> Option<(NodeId, NodeId, &str)> {
    let call = graph::expect_call(module, id, BuiltinId::LoadData)?;
    let argument = call.args.first().copied().or_else(|| {
        call.named
            .iter()
            .find(|arg| module.resolve(arg.name) == "source")
            .map(|arg| arg.value)
    })?;
    let mut value = argument;
    for _ in 0..=module.binding_count() {
        match module.node(value) {
            Node::Lit(Scalar::Str(text)) => return Some((argument, value, text)),
            Node::Ref(reference) if reference.ns == RefNs::SelfMod => {
                value = module.binding(module.binding_by_name(reference.name)?).rhs
            }
            _ => return None,
        }
    }
    None
}

fn rebase_data(
    module: &mut Module,
    path: &str,
    resolutions: &BTreeMap<String, Edges>,
    keys: &mut HashMap<String, String>,
    used: &mut HashSet<String>,
) {
    fn rewrite(
        module: &mut Module,
        id: NodeId,
        path: &str,
        resolutions: &BTreeMap<String, Edges>,
        memo: &mut HashMap<NodeId, NodeId>,
        keys: &mut HashMap<String, String>,
        used: &mut HashSet<String>,
    ) -> NodeId {
        if let Some(&value) = memo.get(&id) {
            return value;
        }
        let children = module.node(id).children();
        let mut values: Vec<_> = children
            .iter()
            .map(|&child| rewrite(module, child, path, resolutions, memo, keys, used))
            .collect();
        if let Some((argument, _, literal)) = data_source(module, id) {
            let resolved = resolutions
                .get(path)
                .and_then(|edges| edges.data.get(literal))
                .cloned()
                .unwrap_or_else(|| Location::parse(path).join(literal).normalized().display());
            let key = keys
                .entry(resolved.clone())
                .or_insert_with(|| {
                    let allowed = flatppl_core::text::uri_scheme(&resolved).is_none_or(|scheme| {
                        ["file", "http", "https"]
                            .iter()
                            .any(|allowed| scheme.eq_ignore_ascii_case(allowed))
                    });
                    if allowed && !used.contains(&resolved) {
                        used.insert(resolved.clone());
                        return resolved;
                    }
                    let suffix = literal
                        .rsplit('/')
                        .next()
                        .unwrap_or(literal)
                        .split(['?', '#'])
                        .next()
                        .and_then(|name| name.rsplit_once('.'))
                        .map(|(_, ext)| format!(".{ext}"))
                        .unwrap_or_default();
                    let mut index = used.len();
                    loop {
                        let key = format!("__ad_data_{index}{suffix}");
                        if used.insert(key.clone()) {
                            return key;
                        }
                        index += 1;
                    }
                })
                .clone();
            if key != literal {
                let value = module.alloc(Node::Lit(Scalar::Str(key.into())));
                for (child, replacement) in children.iter().zip(&mut values) {
                    if *child == argument {
                        *replacement = value;
                    }
                }
            }
        }
        let value = if children == values {
            id
        } else {
            graph::rebuild_with_children(module, id, &values)
        };
        if let Some(span) = module.span_of(id) {
            module.set_span(value, span);
        }
        memo.insert(id, value);
        value
    }
    let bindings: Vec<_> = module.bindings().map(|(id, b)| (id, b.rhs)).collect();
    let mut memo = HashMap::new();
    for (binding, root) in bindings {
        let value = rewrite(module, root, path, resolutions, &mut memo, keys, used);
        module.set_binding_rhs(binding, value);
    }
}

pub(crate) fn failure(
    path: &str,
    source: &str,
    span: Option<(u32, u32)>,
    message: String,
) -> Failure {
    Failure {
        message,
        path: path.to_string(),
        loc: span.and_then(|(start, end)| {
            Some(Loc {
                start: source.get(..start as usize)?.encode_utf16().count(),
                end: source.get(..end as usize)?.encode_utf16().count(),
            })
        }),
    }
}
