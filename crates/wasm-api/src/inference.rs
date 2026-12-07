//! Prepare one canonical free-coordinate target for a host evaluator.

mod fixed;

use std::collections::{BTreeMap, HashSet};

use flatppl_coordinates::Domain;
use flatppl_core::{
    Binding, BindingId, BuiltinId, Call, CallHead, ConstRef, Dim, Inputs, Module, NamedArg,
    NamedKind, Node, NodeId, Phase, Ref, RefNs, Scalar, ScalarType, Symbol, Type, graph,
};
use serde::{Deserialize, Serialize};

use crate::derivatives::{self, Failure, Request, failure};

#[derive(Deserialize)]
struct TargetRequest {
    #[serde(flatten)]
    model: Request,
    target: String,
    #[serde(default, rename = "fixedCalls")]
    fixed_calls: fixed::Fixed,
}

#[derive(Serialize)]
struct Target {
    source: String,
    path: String,
    sources: BTreeMap<String, String>,
    resolutions: BTreeMap<String, derivatives::Edges>,
    dimension: u32,
    input: &'static str,
    outputs: Outputs,
    inverse: Inverse,
    domain: Domain,
}

#[derive(Serialize)]
struct Outputs {
    value: &'static str,
    gradient: &'static str,
    point: &'static str,
}

#[derive(Serialize)]
struct Inverse {
    source: String,
    path: String,
    input: &'static str,
}

/// Prepare `target` from a host-resolved source bundle. The returned numeric
/// query consumes one flat real vector and returns its log density, gradient
/// and model-coordinate point. The inverse query maps an interior model point
/// to the same vector layout. Errors use the derivative API's source locations.
/// Optional `fixedCalls` maps original importer paths and UTF-16 `load_data`
/// call starts to host-decoded JSON values for support and shape inference.
pub fn prepare_inference_target_str(input: &str) -> Result<String, String> {
    let request: TargetRequest =
        serde_json::from_str(input).map_err(|error| format!("request: {error}"))?;
    match prepare(request) {
        Ok(target) => serde_json::to_string(&target).map_err(|error| error.to_string()),
        Err(error) => serde_json::to_string(&serde_json::json!({"error":error}))
            .map_err(|error| error.to_string()),
    }
}

fn prepare(request: TargetRequest) -> Result<Target, Failure> {
    let path = request.model.path.as_deref().unwrap_or("model.flatppl");
    let derivatives::Resolved {
        module: mut model,
        mut bundle,
        data_keys: metadata_keys,
    } = derivatives::resolve(&request.model, path)?;
    let target = model
        .symbol(&request.target)
        .and_then(|name| model.binding_by_name(name));
    let span = target
        .and_then(|id| model.span_of(model.binding(id).rhs))
        .map(|span| (span.start, span.end));
    let fail = |message| failure(path, &request.model.source, span, message);
    let target =
        target.ok_or_else(|| fail(format!("no target binding named `{}`", request.target)))?;
    let target_name = model.binding(target).name;
    graph::retain_reachable(&mut model, &[target_name]);
    let _ = flatppl_infer::infer_module(&mut model, &bundle, flatppl_infer::Level::Shape);
    let mut domain = coordinate_domain(&model, &bundle, target_name);
    let mut changed = BTreeMap::new();
    if !request.fixed_calls.is_empty() {
        let symbolic = model.clone();
        changed = fixed::hydrate(
            &mut model,
            &mut bundle,
            path,
            &request.model,
            &request.fixed_calls,
        )
        .map_err(fail)?;
        let hydrated = coordinate_domain(&model, &bundle, target_name);
        // Fixed data can refine an apparently real support to a bounded one.
        // When the coordinates are unchanged, keep large data symbolic in the
        // execution graph rather than serializing its values as literals.
        if domain.is_ok() && domain == hydrated {
            model = symbolic;
            changed.clear();
        }
        domain = hydrated;
    }
    let domain =
        domain.map_err(|message| fail(format!("target `{}`: {message}", request.target)))?;
    let chart = domain
        .chart("__free")
        .map_err(|message| fail(message.replace("__free", &request.target)))?;
    let mut free = flatppl_syntax::parse(&format!("coordinate = elementof({})", chart.free))
        .map_err(|error| fail(error.message))?;
    let _ = flatppl_infer::infer(&mut free);
    let free_ty = free
        .type_of(
            free.binding(
                free.binding_by_name(free.symbol("coordinate").unwrap())
                    .unwrap(),
            )
            .rhs,
        )
        .ok_or_else(|| fail("the free coordinate layout is unresolved".into()))?;
    let mut dimension = 0;
    let unpack = unpack(&free, free_ty, "q", &mut dimension).map_err(fail)?;
    let pack = pack(&free, free_ty, "__free").map_err(fail)?;

    let alias = fresh(&mut model, "flatpplInferenceTarget");
    let target_ref = model.alloc(Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name: model.binding(target).name,
    }));
    model.add_binding(Binding {
        name: alias,
        rhs: target_ref,
        doc: None,
        public: true,
        synthetic: true,
    });
    let alias = model.resolve(alias).to_string();
    let query_path = unique_path(&request.model, "__inference_target");
    let mut query = request.model.clone();
    for path in changed.keys() {
        if let Some(module) = bundle.get_by_id(path) {
            derivatives::register_data(module, path, &metadata_keys, &mut query.resolutions);
        }
    }
    query.sources.extend(changed);
    query
        .sources
        .insert(path.to_string(), flatppl_syntax::print(&model));
    query.path = Some(query_path.clone());
    query
        .resolutions
        .entry(query_path.clone())
        .or_default()
        .modules
        .insert("__model".into(), path.into());
    query.source = format!(
        "m=load_module(\"__model\")\n__selected=m.{alias}\nq=elementof(cartpow(reals,{dimension}))\n__free={unpack}\npoint={}\ninputs=q\noutputs=logdensityof(__selected,point)+({})\n",
        chart.constrain, chart.log_det
    );
    let expanded = derivatives::expand(&query, &query_path)?;
    query.source = expanded.source;
    query.sources.extend(expanded.sources);
    if let Some(resolutions) = expanded.resolutions {
        query.resolutions = resolutions;
    }
    let derivatives::Resolved {
        module: mut forward,
        bundle,
        data_keys,
    } = derivatives::resolve(&query, &query_path)?;
    let _ = flatppl_infer::infer_module(&mut forward, &bundle, flatppl_infer::Level::Shape);
    let mut forward = flatppl_determinizer::graft_imports(&forward, &bundle)
        .map_err(|error| fail(error.reason))?
        .module;
    omit_posterior_evidence(&mut forward);
    flatppl_determinizer::resolve_fixed_values(&mut forward);
    let _ = flatppl_infer::infer(&mut forward);
    let roots = [
        forward.symbol("inputs").unwrap(),
        forward.symbol("outputs").unwrap(),
        forward.symbol("point").unwrap(),
    ];
    let lowering = flatppl_determinizer::LoweringOptions {
        disable_optimizations: true,
        ..Default::default()
    };
    let forward = flatppl_determinizer::determinize_with_options(
        &forward,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots),
        &lowering,
    )
    .map_err(|error| fail(error.reason))?;
    let mut seen = HashSet::new();
    let mut has_sample = false;
    for (_, binding) in forward.bindings() {
        let mut pending = vec![binding.rhs];
        while let Some(node) = pending.pop() {
            if !seen.insert(node) {
                continue;
            }
            has_sample |= graph::expect_call(&forward, node, BuiltinId::BuiltinSample).is_some();
            if graph::expect_call(&forward, node, BuiltinId::External).is_some()
                || (graph::expect_call(&forward, node, BuiltinId::Elementof).is_some()
                    && forward.resolve(binding.name) != "q")
            {
                return Err(fail(format!(
                    "required value in `{}` must be bound before preparing `{}`",
                    forward.resolve(binding.name),
                    request.target
                )));
            }
            forward.for_each_child(node, |child| pending.push(child));
        }
    }
    let mut derived = if has_sample {
        // The graph VJP transports an explicit sample through its original RNG state.
        pathwise_gradient(forward)
    } else {
        // The joint transform exposes the same lifted callbacks to the score and its pullback.
        flatppl_autodiff::gradient(&forward, &["q"])
    }
    .map_err(|error| fail(error.to_string()))?;
    let output = derived
        .binding_by_name(derived.symbol("outputs").unwrap())
        .unwrap();
    let result =
        graph::expect_call(&derived, derived.binding(output).rhs, BuiltinId::Tuple).unwrap();
    let (value, gradient) = (result.args[0], result.args[1]);
    let point = derived.alloc(Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name: derived.symbol("point").unwrap(),
    }));
    let fields =
        [("value", value), ("grad", gradient), ("point", point)].map(|(name, value)| NamedArg {
            name: derived.intern(name),
            value,
            kind: NamedKind::Field,
        });
    let result = derived.alloc(Node::Call(Call {
        head: CallHead::Builtin(BuiltinId::Record),
        args: Box::new([]),
        named: fields.into(),
        inputs: None,
    }));
    derived.set_binding_rhs(output, result);
    let _ = flatppl_infer::infer(&mut derived);
    let mut derived = flatppl_determinizer::determinize_with_options(
        &derived,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots[..2]),
        &Default::default(),
    )
    .map_err(|error| fail(error.reason))?;
    derivatives::register_data(&derived, &query_path, &data_keys, &mut query.resolutions);
    flatppl_autodiff::prepare_source(&mut derived);
    sort_bindings(&mut derived);

    let inverse_chart = domain.chart("point").map_err(fail)?;
    let inverse_source = format!(
        "point=elementof({})\n__free={}\ninputs=point\noutputs={pack}\n",
        inverse_chart.domain, inverse_chart.unconstrain
    );
    let mut inverse =
        flatppl_syntax::parse(&inverse_source).map_err(|error| fail(error.message))?;
    let _ = flatppl_infer::infer(&mut inverse);
    let inverse_roots = [
        inverse.symbol("inputs").unwrap(),
        inverse.symbol("outputs").unwrap(),
    ];
    let mut inverse = flatppl_determinizer::determinize_with_options(
        &inverse,
        &flatppl_infer::ModuleBundle::new(),
        Some(&inverse_roots),
        &Default::default(),
    )
    .map_err(|error| fail(error.reason))?;
    flatppl_autodiff::prepare_source(&mut inverse);
    sort_bindings(&mut inverse);
    let inverse_path = unique_path(&query, "__inference_inverse");
    Ok(Target {
        source: flatppl_syntax::print(&derived),
        path: query_path,
        sources: BTreeMap::new(),
        resolutions: query.resolutions,
        dimension,
        input: "q",
        outputs: Outputs {
            value: "value",
            gradient: "grad",
            point: "point",
        },
        inverse: Inverse {
            source: flatppl_syntax::print(&inverse),
            path: inverse_path,
            input: "point",
        },
        domain,
    })
}

fn pathwise_gradient(mut module: Module) -> Result<Module, flatppl_autodiff::Error> {
    let output = module
        .binding_by_name(module.symbol("outputs").unwrap())
        .unwrap();
    let value = module.binding(output).rhs;
    let q = module.symbol("q").unwrap();
    let one = module.alloc(Node::Lit(Scalar::Real(1.0)));
    let vjp = module.alloc(Node::Call(Call {
        head: CallHead::Builtin(BuiltinId::Vjp),
        args: Box::new([value, one]),
        named: Box::new([]),
        inputs: Some(Inputs::Spec(Box::new([(
            q,
            Ref {
                ns: RefNs::SelfMod,
                name: q,
            },
        )]))),
    }));
    let tangent = graph::call(&mut module, BuiltinId::Untangent, &[vjp]);
    let field = module.alloc(Node::Lit(Scalar::Str("q".into())));
    let gradient = graph::call(&mut module, BuiltinId::Get, &[tangent, field]);
    let pair = graph::call(&mut module, BuiltinId::Tuple, &[value, gradient]);
    module.set_binding_rhs(output, pair);
    let _ = flatppl_infer::infer(&mut module);
    flatppl_autodiff::lower_graph_requests(&module)
}

fn coordinate_domain(
    model: &Module,
    bundle: &flatppl_infer::ModuleBundle,
    target: Symbol,
) -> Result<Domain, String> {
    let mut metadata = flatppl_determinizer::graft_imports(model, bundle)
        .map_err(|error| error.reason)?
        .module;
    graph::retain_reachable(&mut metadata, &[target]);
    let _ = flatppl_infer::infer(&mut metadata);
    if metadata.has_graph_ad() {
        metadata =
            flatppl_autodiff::expand_graph_requests(&metadata, &flatppl_infer::ModuleBundle::new())
                .map_err(|error| error.to_string())?;
    }
    flatppl_determinizer::resolve_fixed_values(&mut metadata);
    // Choose the chart from the marginal measure, whose draws retain their
    // supports after structural disintegration or restriction (§06).
    flatppl_determinizer::desugar_restrict_and_disintegrate(&mut metadata)
        .map_err(|error| error.reason)?;
    let diagnostics = flatppl_infer::infer(&mut metadata);
    if let Some(error) = diagnostics
        .into_iter()
        .find(|diagnostic| diagnostic.severity == flatppl_infer::Severity::Error)
    {
        return Err(error.message);
    }
    let rhs = metadata
        .binding(metadata.binding_by_name(target).unwrap())
        .rhs;
    require_fixed_support_bounds(&metadata, rhs)?;
    let Some(Type::Measure { domain, .. }) = metadata.type_of(rhs) else {
        return Err("the selected binding must be a measure".into());
    };
    let set = metadata
        .valueset_of(rhs)
        .ok_or("the target support is unresolved")?;
    Ok(Domain::of_value(&metadata, set, domain))
}

fn require_fixed_support_bounds(module: &Module, root: NodeId) -> Result<(), String> {
    let mut pending = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        let node = graph::resolve_ref(module, node).0;
        if !seen.insert(node) {
            continue;
        }
        let Node::Call(call) = module.node(node) else {
            continue;
        };
        let Some(op) = call.head.builtin() else {
            continue;
        };
        if op == BuiltinId::Interval {
            if matches!(
                module.valueset_of(node),
                Some(flatppl_core::ValueSet::Interval(..))
            ) {
                continue;
            }
            for &bound in &call.args {
                let literal = matches!(
                    module.node(bound),
                    Node::Lit(Scalar::Real(_) | Scalar::Int(_))
                ) || module.const_ref(bound)
                    == Some(ConstRef::Builtin(BuiltinId::Inf))
                    || graph::expect_call(module, bound, BuiltinId::Neg).is_some_and(|call| {
                        call.args.first().is_some_and(|&arg| {
                            module.const_ref(arg) == Some(ConstRef::Builtin(BuiltinId::Inf))
                        })
                    });
                if !literal && module.phase_of(bound) == Some(Phase::Fixed) {
                    return Err("a fixed interval bound is unresolved; supply its host-decoded load_data value before preparing inference".into());
                }
            }
            continue;
        }
        // Follow supports, rather than likelihood parameters or normalization
        // constants which do not determine the selected variate's chart.
        match op {
            BuiltinId::Bayesupdate
            | BuiltinId::Weighted
            | BuiltinId::Logweighted
            | BuiltinId::Tilt => pending.extend(call.args.get(1)),
            BuiltinId::Truncate => pending.extend(call.args.iter().take(2)),
            BuiltinId::Normalize
            | BuiltinId::Relabel
            | BuiltinId::Locscale
            | BuiltinId::Lawof
            | BuiltinId::Draw
            | BuiltinId::Elementof
            | BuiltinId::External
            | BuiltinId::Iid
            | BuiltinId::Cartpow
            | BuiltinId::Lebesgue
            | BuiltinId::Counting
            | BuiltinId::Dist(flatppl_core::DistId::Uniform) => pending.extend(call.args.first()),
            BuiltinId::Joint
            | BuiltinId::Record
            | BuiltinId::Table
            | BuiltinId::Vector
            | BuiltinId::Tuple
            | BuiltinId::Cartprod => {
                pending.extend(call.args.iter());
                pending.extend(call.named.iter().map(|field| field.value));
            }
            _ => {}
        }
    }
    Ok(())
}

fn omit_posterior_evidence(module: &mut Module) {
    let binding = module
        .binding_by_name(module.symbol("__selected").unwrap())
        .unwrap();
    let mut measure = graph::resolve_ref(module, module.binding(binding).rhs).0;
    let mut normalized = false;
    while let Some(call) = graph::expect_call(module, measure, BuiltinId::Normalize) {
        let Some(&inner) = call.args.first() else {
            return;
        };
        normalized = true;
        measure = graph::resolve_ref(module, inner).0;
    }
    // Only the selected posterior's evidence is constant in all sampled
    // coordinates. Conditional normalizers inside its prior remain in the graph.
    if normalized && graph::expect_call(module, measure, BuiltinId::Bayesupdate).is_some() {
        module.set_binding_rhs(binding, measure);
    }
}

fn unique_path(request: &Request, prefix: &str) -> String {
    (0..)
        .map(|index| format!("{prefix}_{index}.flatppl"))
        .find(|path| !request.sources.contains_key(path) && request.path.as_ref() != Some(path))
        .unwrap()
}

fn fresh(module: &mut Module, prefix: &str) -> Symbol {
    for index in 0.. {
        let name = module.intern(&format!("{prefix}{index}"));
        if module.binding_by_name(name).is_none() {
            return name;
        }
    }
    unreachable!()
}

fn shape(shape: &[Dim]) -> Result<Vec<u32>, String> {
    shape
        .iter()
        .map(|dim| match dim {
            Dim::Static(n) if *n > 0 => Ok(*n),
            _ => Err("bind positive coordinate sizes before preparing inference".into()),
        })
        .collect()
}

fn vector(values: impl IntoIterator<Item = String>) -> String {
    format!("[{}]", values.into_iter().collect::<Vec<_>>().join(","))
}

fn concatenate(values: Vec<String>) -> String {
    if values.len() == 1 {
        values.into_iter().next().unwrap()
    } else {
        format!("cat({})", values.join(","))
    }
}

fn unpack(module: &Module, ty: &Type, input: &str, offset: &mut u32) -> Result<String, String> {
    match ty {
        Type::Scalar(ScalarType::Real) => {
            *offset = offset.checked_add(1).ok_or("coordinate size overflows")?;
            Ok(format!("{input}[{offset}]"))
        }
        Type::Record(fields) => {
            let fields = fields
                .iter()
                .map(|(name, ty)| {
                    Ok(format!(
                        "{}={}",
                        module.resolve(*name),
                        unpack(module, ty, input, offset)?
                    ))
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok(format!("record({})", fields.join(",")))
        }
        Type::Array { elem, shape: dims } => {
            let dims = shape(dims)?;
            let size = dims
                .iter()
                .try_fold(1u32, |size, dim| size.checked_mul(*dim))
                .ok_or("coordinate size overflows")?;
            let data = if matches!(elem.as_ref(), Type::Scalar(ScalarType::Real)) {
                let end = offset
                    .checked_add(size)
                    .ok_or("coordinate size overflows")?;
                let data = format!(
                    "{input}[{}]",
                    vector((*offset + 1..=end).map(|index| index.to_string()))
                );
                *offset = end;
                data
            } else {
                vector(
                    (0..size)
                        .map(|_| unpack(module, elem, input, offset))
                        .collect::<Result<Vec<_>, _>>()?,
                )
            };
            if dims.len() == 1 {
                Ok(data)
            } else {
                Ok(format!(
                    "array({data},{},{})",
                    vector(dims.iter().map(u32::to_string)),
                    vector((1..=dims.len()).map(|index| index.to_string()))
                ))
            }
        }
        Type::Table { columns, nrows } => {
            let columns = columns
                .iter()
                .map(|(name, ty)| {
                    let array = Type::Array {
                        elem: Box::new(ty.clone()),
                        shape: Box::new([*nrows]),
                    };
                    Ok(format!(
                        "{}={}",
                        module.resolve(*name),
                        unpack(module, &array, input, offset)?
                    ))
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok(format!("table({})", columns.join(",")))
        }
        _ => Err(format!("no flat real coordinate layout for {ty:?}")),
    }
}

fn pack(module: &Module, ty: &Type, input: &str) -> Result<String, String> {
    match ty {
        Type::Scalar(ScalarType::Real) => Ok(format!("[{input}]")),
        Type::Record(fields) => Ok(concatenate(
            fields
                .iter()
                .map(|(name, ty)| pack(module, ty, &format!("({input}).{}", module.resolve(*name))))
                .collect::<Result<Vec<_>, _>>()?,
        )),
        Type::Array { elem, shape: dims } => {
            let dims = shape(dims)?;
            if dims.len() == 1 && matches!(elem.as_ref(), Type::Scalar(ScalarType::Real)) {
                return Ok(input.into());
            }
            let mut indices = vec![Vec::new()];
            for dim in dims {
                indices = indices
                    .into_iter()
                    .flat_map(|prefix| {
                        (1..=dim).map(move |index| {
                            let mut path = prefix.clone();
                            path.push(index.to_string());
                            path
                        })
                    })
                    .collect();
            }
            Ok(concatenate(
                indices
                    .into_iter()
                    .map(|indices| pack(module, elem, &format!("({input})[{}]", indices.join(","))))
                    .collect::<Result<Vec<_>, _>>()?,
            ))
        }
        Type::Table { columns, nrows } => Ok(concatenate(
            columns
                .iter()
                .map(|(name, ty)| {
                    pack(
                        module,
                        &Type::Array {
                            elem: Box::new(ty.clone()),
                            shape: Box::new([*nrows]),
                        },
                        &format!("({input}).{}", module.resolve(*name)),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?,
        )),
        _ => Err(format!("no flat real coordinate layout for {ty:?}")),
    }
}

fn sort_bindings(module: &mut Module) {
    fn visit(
        module: &Module,
        binding: BindingId,
        seen: &mut HashSet<BindingId>,
        order: &mut Vec<Binding>,
    ) {
        if !seen.insert(binding) {
            return;
        }
        let mut pending = vec![module.binding(binding).rhs];
        let mut nodes = HashSet::new();
        while let Some(node) = pending.pop() {
            if !nodes.insert(node) {
                continue;
            }
            if let Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) = module.node(node)
                && let Some(dependency) = module.binding_by_name(*name)
            {
                visit(module, dependency, seen, order);
            }
            module.for_each_child(node, |child| pending.push(child));
        }
        order.push(module.binding(binding).clone());
    }
    let mut order = Vec::new();
    let mut seen = HashSet::new();
    for (binding, _) in module.bindings() {
        visit(module, binding, &mut seen, &mut order);
    }
    module.retain_bindings(&HashSet::new());
    for binding in order {
        module.add_binding(binding);
    }
}
