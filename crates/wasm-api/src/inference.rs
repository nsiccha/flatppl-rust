//! Prepare a flat sampling or point-estimation target for a host evaluator.

mod fixed;

use std::collections::{BTreeMap, HashSet};

use flatppl_coordinates::Domain;
use flatppl_core::{
    Binding, BindingId, BuiltinId, Call, CallHead, ConstRef, Dim, Inputs, Module, Node, NodeId,
    Phase, Ref, RefNs, Scalar, ScalarType, Symbol, Type, graph,
};
use serde::{Deserialize, Serialize};

use crate::derivatives::{self, Failure, Request, failure};

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Fit {
    Map,
    Mle,
}

#[derive(Deserialize)]
struct TargetRequest {
    #[serde(flatten)]
    model: Request,
    target: String,
    #[serde(default)]
    inspect: bool,
    fit: Option<Fit>,
    #[serde(default, rename = "checkFixedDesign")]
    check_fixed_design: bool,
    #[serde(default, rename = "poissonFisher")]
    poisson_fisher: bool,
    #[serde(default)]
    fisher: bool,
    #[serde(default)]
    geometric: bool,
    #[serde(default, rename = "fixedCalls")]
    fixed_calls: fixed::Fixed,
}

#[derive(Serialize)]
struct Target {
    source: String,
    path: String,
    sources: BTreeMap<String, String>,
    resolutions: BTreeMap<String, derivatives::Edges>,
    #[serde(rename = "fixedDesignCheck", skip_serializing_if = "Option::is_none")]
    fixed_design_check: Option<String>,
    #[serde(rename = "poissonFisher", skip_serializing_if = "Option::is_none")]
    poisson_fisher: Option<PoissonFisher>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fisher: Option<Fisher>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    charted: bool,
    #[serde(rename = "gaussianBlocks", skip_serializing_if = "Vec::is_empty")]
    gaussian_blocks: Vec<u32>,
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

#[derive(Serialize)]
struct PoissonFisher {
    source: String,
    path: String,
}

#[derive(Serialize)]
struct Fisher {
    #[serde(skip_serializing_if = "Option::is_none")]
    coordinates: Option<Companion>,
    #[serde(rename = "localGeometry", skip_serializing_if = "std::ops::Not::not")]
    local_geometry: bool,
    #[serde(rename = "nb2Dispersions")]
    nb2_dispersions: usize,
    inverse: Companion,
    weights: Companion,
    jvp: Companion,
    vjp: Companion,
}

#[derive(Serialize)]
struct Companion {
    source: String,
    path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    direction: Option<String>,
}

/// Prepare `target` from a host-resolved source bundle. The returned numeric
/// query consumes one flat real vector and returns its log density, gradient
/// and model-coordinate point. The inverse query maps an interior model point
/// to the same vector layout. Errors use the derivative API's source locations.
/// Optional `fixedCalls` maps original importer paths and UTF-16 `load_data`
/// call starts to host-decoded JSON values for support and shape inference.
/// If the host requests `checkFixedDesign`, the result may include a
/// `fixedDesignCheck` query. Use that result only when the check evaluates
/// to true with the same fixed data. Otherwise prepare with the flag off.
/// With `poissonFisher`, a recognized Poisson likelihood adds a separate
/// query on `q` returning the flattened `rates`, the remaining log density
/// (`residual`), and its `residualGradient`. Sampling includes chart volume.
/// Rectangular MAP fits use model coordinates without that volume.
/// With `fisher`, use independent standard normal coordinates and return the
/// inverse prior map and likelihood metric products. Refuse incomplete maps.
/// With `fit`, evaluate the original density (`map`) or only the likelihood
/// (`mle`) without a chart Jacobian. The host enforces rectangular bounds on
/// the flat model point. Zero-sum fields use their first n-1 components.
/// Nonlinear joint charts return `charted: true` and use the
/// chart for the search. MLE Fisher products use these same search coordinates.
pub fn prepare_inference_target_str(input: &str) -> Result<String, String> {
    let request: TargetRequest =
        serde_json::from_str(input).map_err(|error| format!("request: {error}"))?;
    match prepare(request) {
        Ok(target) => serde_json::to_string(&target).map_err(|error| error.to_string()),
        Err(error) => serde_json::to_string(&serde_json::json!({"error":error}))
            .map_err(|error| error.to_string()),
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum Prepared {
    Target(Box<Target>),
    Inspection(serde_json::Value),
}

fn prepare(request: TargetRequest) -> Result<Prepared, Failure> {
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
    let mle = request.fit == Some(Fit::Mle);
    if request.fit.is_some() && (request.geometric || (request.fisher && !mle)) {
        return Err(fail(
            "Only MLE supports Fisher scoring for point fits.".into(),
        ));
    }
    if mle {
        // A standalone likelihood can supply the parameter set explicitly.
        // Use the ordinary update path to check the kernel's input interface.
        let _ = flatppl_infer::infer_module(&mut model, &bundle, flatppl_infer::Level::Shape);
        let rhs = model.binding(target).rhs;
        if matches!(model.type_of(rhs), Some(Type::Likelihood { .. })) {
            let name = format!("{}_domain", request.target);
            let domain = model
                .symbol(&name)
                .filter(|&s| model.binding_by_name(s).is_some())
                .ok_or_else(|| fail(format!("MLE of this likelihood requires `{name}`.")))?;
            let set = model.alloc(Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name: domain,
            }));
            let base = graph::call(&mut model, BuiltinId::Lebesgue, &[set]);
            let update = graph::call(&mut model, BuiltinId::Bayesupdate, &[rhs, base]);
            model.set_binding_rhs(target, update);
        }
    }
    graph::retain_reachable(&mut model, &[target_name]);
    let _ = flatppl_infer::infer_module(&mut model, &bundle, flatppl_infer::Level::Shape);
    let mut domain = coordinate_domain(&model, &bundle, target_name, mle);
    let mut changed = BTreeMap::new();
    if !request.fixed_calls.is_empty() {
        let needs_values = domain.is_err() || fixed::domain_uses_files(&model, target);
        let symbolic = needs_values.then(|| model.clone());
        changed = fixed::hydrate(
            &mut model,
            &mut bundle,
            path,
            &request.model,
            &request.fixed_calls,
            needs_values,
        )
        .map_err(fail)?;
        if let Some(symbolic) = symbolic {
            let hydrated = coordinate_domain(&model, &bundle, target_name, mle);
            // Fixed data can refine an apparently real support to a bounded one.
            if domain.is_ok() && domain == hydrated {
                model = symbolic;
                changed.clear();
            }
            domain = hydrated;
        }
    }
    let domain =
        domain.map_err(|message| fail(format!("target `{}`: {message}", request.target)))?;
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
    if request.inspect {
        let set = domain
            .chart("point")
            .map(|chart| chart.domain)
            .or_else(|e| {
                model
                    .valueset_of(model.binding(target).rhs)
                    .map(|s| model.display_valueset(s))
                    .ok_or(e)
            })
            .map_err(fail)?;
        query.source = format!(
            "m=load_module(\"__model\")\npoint=elementof({set})\ninputs=point\noutputs=logdensityof(m.{alias},point)\n"
        );
        let expanded = derivatives::expand(&query, &query_path)?;
        query.source = expanded.source;
        query.sources.extend(expanded.sources);
        if let Some(resolutions) = expanded.resolutions {
            query.resolutions = resolutions;
        }
        let derivatives::Resolved {
            mut module,
            bundle,
            data_keys,
        } = derivatives::resolve(&query, &query_path)?;
        let _ = flatppl_infer::infer_module(&mut module, &bundle, flatppl_infer::Level::Shape);
        let (mut score, terms) =
            flatppl_determinizer::inspection_query(&module, &bundle).map_err(fail)?;
        flatppl_determinizer::prepare_serialization(&mut score, None);
        sort_bindings(&mut score);
        derivatives::register_data(&score, &query_path, &data_keys, &mut query.resolutions);
        return Ok(Prepared::Inspection(serde_json::json!({
            "domain": domain, "path": query_path, "resolutions": query.resolutions,
            "source": flatppl_syntax::print(&score),
            "terms": terms.into_iter().map(|t| (t.part,t.binding)).collect::<Vec<_>>(),
        })));
    }
    let mut axes = request.fit.map(|_| domain.clone());
    let mut zero_sum = false;
    let charted = axes.as_mut().is_some_and(|d| !fit_axes(d, &mut zero_sum));
    let linear = axes.filter(|_| zero_sum && !charted);
    let raw = if request.fit.is_some() {
        !charted && linear.is_none()
    } else {
        request.fisher
    };
    let chart = linear
        .as_ref()
        .unwrap_or(&domain)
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
    // The sampler already supplies a flat vector. An identity gather would
    // also create a scatter and a literal index for every gradient coordinate.
    let (unpack, dimension) = match free_ty {
        Type::Array { elem, shape }
            if matches!(elem.as_ref(), Type::Scalar(ScalarType::Real))
                && let [Dim::Static(n)] = **shape
                && n > 0 =>
        {
            ("q".to_owned(), n)
        }
        _ => {
            let mut dimension = 0;
            let value = unpack(&free, free_ty, "q", &mut dimension).map_err(fail)?;
            (value, dimension)
        }
    };
    let pack = pack(&free, free_ty, "__free", raw.then_some(&domain)).map_err(fail)?;

    let volume = if mle {
        String::new()
    } else if request.fisher || request.fit.is_some() {
        "+(0.0)".to_owned()
    } else {
        format!("+({})", chart.log_det)
    };
    query.source = format!(
        "m=load_module(\"__model\")\n__selected=m.{alias}\nq=elementof(cartpow(reals,{dimension}))\n__free={unpack}\npoint={}\ninputs=q\noutputs=logdensityof(__selected,point){volume}\n",
        if raw { "__free" } else { &chart.constrain },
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
    if request.fit.is_some() {
        flatppl_determinizer::desugar_restrict_and_disintegrate(&mut forward)
            .map_err(|error| fail(error.reason))?;
    }
    let posterior = select_objective(&mut forward, mle);
    if mle && !posterior {
        return Err(fail(
            "MLE requires a likelihood, bayesupdate or restrict target.".into(),
        ));
    }
    flatppl_determinizer::resolve_fixed_values(&mut forward);
    let _ = flatppl_infer::infer(&mut forward);
    let roots = [
        forward.symbol("inputs").unwrap(),
        forward.symbol("outputs").unwrap(),
        forward.symbol("point").unwrap(),
    ];
    let mut forward = flatppl_determinizer::determinize_before_ad(&forward, &roots)
        .map_err(|error| fail(error.reason))?;
    let output = forward.binding_by_name(roots[1]).unwrap();
    let parts = posterior
        .then(|| split_posterior(&forward, forward.binding(output).rhs))
        .flatten();
    let gaussian_blocks = match (request.fit, charted, parts) {
        (Some(Fit::Map), false, Some((_, prior, _))) => {
            flatppl_determinizer::gaussian_blocks(&forward, prior)
        }
        _ => Vec::new(),
    };
    let fisher = if request.fisher {
        let err = || {
            fail("Fisher requires a Bayesian update with a factored likelihood and continuous priors.".to_string())
        };
        let mut projection = if mle {
            let likelihood = forward.binding(output).rhs;
            flatppl_determinizer::likelihood_projection(forward, roots, likelihood)
        } else {
            let (likelihood, prior, _) = parts.ok_or_else(err)?;
            let project = if request.geometric {
                flatppl_determinizer::geometric_projection
            } else {
                flatppl_determinizer::gaussian_projection
            };
            project(forward, roots, likelihood, prior, dimension)
        }
        .map_err(fail)?;
        forward = projection.target;
        for module in [&mut forward, &mut projection.response] {
            sort_bindings(module);
            let _ = flatppl_infer::infer(module);
        }
        let mut companion = |mut module: Module,
                             name: &str,
                             direction: Option<String>|
         -> Result<Companion, Failure> {
            let path = unique_path(&query, name);
            sort_bindings(&mut module);
            let _ = flatppl_infer::infer(&mut module);
            let mut module = flatppl_determinizer::determinize_with_options(
                &module,
                &flatppl_infer::ModuleBundle::new(),
                Some(&roots[..2]),
                &Default::default(),
            )
            .map_err(|e| fail(e.reason))?;
            flatppl_autodiff::prepare_source(&mut module);
            sort_bindings(&mut module);
            derivatives::register_data(&module, &path, &data_keys, &mut query.resolutions);
            Ok(Companion {
                source: flatppl_syntax::print(&module),
                path,
                direction,
            })
        };
        let mut product = |name: &str,
                           result: Result<Module, flatppl_autodiff::Error>|
         -> Result<Companion, Failure> {
            let mut module = result.map_err(|e| fail(format!("Fisher {name}: {e}")))?;
            let args = module
                .binding(module.binding_by_name(roots[0]).unwrap())
                .rhs;
            let direction = graph::expect_call(&module, args, BuiltinId::Tuple)
                .and_then(|c| c.args.get(1))
                .ok_or_else(err)?;
            let Node::Ref(r) = module.node(*direction) else {
                return Err(err());
            };
            let direction = module.resolve(r.name).to_string();
            let id = module.binding_by_name(roots[1]).unwrap();
            let pair = graph::expect_call(&module, module.binding(id).rhs, BuiltinId::Tuple)
                .ok_or_else(err)?;
            module.set_binding_rhs(id, pair.args[1]);
            companion(module, name, Some(direction))
        };
        Some(Fisher {
            nb2_dispersions: projection.nb2_dispersions,
            jvp: product(
                "__fisher_jvp",
                flatppl_autodiff::jvp(&projection.response, &["q"]),
            )?,
            vjp: product(
                "__fisher_vjp",
                flatppl_autodiff::vjp(&projection.response, &["q"]),
            )?,
            local_geometry: projection.local_geometry,
            coordinates: if request.geometric {
                Some(companion(
                    projection.response,
                    "__fisher_coordinates",
                    None,
                )?)
            } else {
                None
            },
            weights: companion(projection.weights, "__fisher_weights", None)?,
            inverse: companion(projection.inverse, "__fisher_inverse", None)?,
        })
    } else {
        None
    };
    let fixed_design_check = request
        .check_fixed_design
        .then(|| flatppl_determinizer::browser_gaussian_regression(&mut forward))
        .flatten()
        .map(|mut check| {
            derivatives::register_data(&check, &query_path, &data_keys, &mut query.resolutions);
            sort_bindings(&mut check);
            flatppl_syntax::print(&check)
        });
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
    let poisson_fisher =
        if request.poisson_fisher && posterior && !request.fisher && !mle && !charted {
            poisson_projection(&forward, roots, has_sample).map(|projection| {
                let path = unique_path(&query, "__inference_poisson_fisher");
                derivatives::register_data(&projection, &path, &data_keys, &mut query.resolutions);
                PoissonFisher {
                    source: flatppl_syntax::print(&projection),
                    path,
                }
            })
        } else {
            None
        };
    let derived =
        gradient_query(forward, has_sample, roots, ["value", "grad", "point"]).map_err(fail)?;
    derivatives::register_data(&derived, &query_path, &data_keys, &mut query.resolutions);

    let inverse_chart = domain.chart("point").map_err(fail)?;
    let to_free = if raw {
        "point".to_owned()
    } else if let Some(axes) = linear {
        axes.chart("point").map_err(fail)?.unconstrain
    } else {
        inverse_chart.unconstrain
    };
    let inverse_source = format!(
        "point=elementof({})\n__free={to_free}\ninputs=point\noutputs={pack}\n",
        inverse_chart.domain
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
    Ok(Prepared::Target(Box::new(Target {
        source: flatppl_syntax::print(&derived),
        path: query_path,
        sources: BTreeMap::new(),
        resolutions: query.resolutions,
        dimension,
        fixed_design_check,
        poisson_fisher,
        fisher,
        charted,
        gaussian_blocks,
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
    })))
}

// The host enforces interval bounds directly. Keep only the linear map
// that restores the last component of each zero-sum field.
fn fit_axes(domain: &mut Domain, zero_sum: &mut bool) -> bool {
    match domain {
        Domain::Reals
        | Domain::PosReals
        | Domain::NonNegReals
        | Domain::UnitInterval
        | Domain::Interval { .. } => *domain = Domain::Reals,
        Domain::ZeroSum { .. } => *zero_sum = true,
        Domain::CartPow { of, .. } => return fit_axes(of, zero_sum),
        Domain::CartProd { of } => return of.iter_mut().all(|d| fit_axes(d, zero_sum)),
        Domain::Record { fields } => {
            return fields
                .iter_mut()
                .all(|field| fit_axes(&mut field.set, zero_sum));
        }
        _ => return false,
    }
    true
}

fn split_posterior(forward: &Module, output: NodeId) -> Option<(NodeId, NodeId, NodeId)> {
    let [density, volume] = *graph::expect_call(forward, output, BuiltinId::Add)?.args else {
        return None;
    };
    let [likelihood, prior] = *graph::expect_call(forward, density, BuiltinId::Add)?.args else {
        return None;
    };
    Some((likelihood, prior, volume))
}

fn poisson_projection(
    forward: &Module,
    mut roots: [Symbol; 3],
    has_sample: bool,
) -> Option<Module> {
    // Avoid copying the graph for targets without a Poisson constructor.
    forward.symbol("Poisson")?;
    let output = forward.binding_by_name(roots[1])?;
    // The target appends chart volume to the density. A lowered Bayesian
    // update adds the likelihood to the prior, in that order. Only split
    // additions in the likelihood, never subexpressions of another factor.
    let (likelihood, prior, volume) = split_posterior(forward, forward.binding(output).rhs)?;
    let mut pending = vec![likelihood];
    let mut remaining = Vec::new();
    let mut rates = Vec::new();
    let mut m = forward.clone();
    while let Some(node) = pending.pop() {
        if let Some(add) = graph::expect_call(forward, node, BuiltinId::Add) {
            pending.extend(add.args.iter().rev());
        } else if let Some(rate) = flatppl_determinizer::browser_poisson_rates(&mut m, node) {
            rates.push(rate);
        } else {
            remaining.push(node);
        }
    }
    let rates = match rates.as_slice() {
        [] => return None,
        [only] => *only,
        _ => graph::call(&mut m, BuiltinId::Cat, &rates),
    };
    remaining.extend([prior, volume]);
    let residual = graph::fold_add(&mut m, &remaining);
    m.set_binding_rhs(output, residual);
    roots[2] = fresh(&mut m, "__poisson_rates");
    m.add_binding(Binding {
        name: roots[2],
        rhs: rates,
        public: false,
        synthetic: true,
        doc: None,
    });
    graph::retain_reachable(&mut m, &roots);
    let _ = flatppl_infer::infer(&mut m);
    // The full score can still be sampled when residual AD is unsupported.
    gradient_query(
        m,
        has_sample,
        roots,
        ["residual", "residualGradient", "rates"],
    )
    .ok()
}

fn gradient_query(
    forward: Module,
    has_sample: bool,
    roots: [Symbol; 3],
    names: [&str; 3],
) -> Result<Module, String> {
    // Fisher projections read the original likelihood above. Reduce only
    // the score, before the VJP builds a pullback per observation.
    let forward = flatppl_optimise::optimise_fixed_counts(&forward).unwrap_or(forward);
    let mut derived = if has_sample {
        // The graph VJP transports an explicit sample through its original RNG state.
        pathwise_gradient(forward)
    } else {
        // The joint transform exposes the same lifted callbacks to the score and its pullback.
        flatppl_autodiff::gradient(&forward, &["q"])
    }
    .map_err(|error| error.to_string())?;
    let output = derived.binding_by_name(roots[1]).unwrap();
    let result =
        graph::expect_call(&derived, derived.binding(output).rhs, BuiltinId::Tuple).unwrap();
    let (value, gradient) = (result.args[0], result.args[1]);
    let extra = derived.alloc(Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name: roots[2],
    }));
    let fields = names.map(|name| derived.intern(name));
    let result = graph::build_record(
        &mut derived,
        &[
            (fields[0], value),
            (fields[1], gradient),
            (fields[2], extra),
        ],
    );
    derived.set_binding_rhs(output, result);
    let _ = flatppl_infer::infer(&mut derived);
    let mut derived = flatppl_determinizer::determinize_with_options(
        &derived,
        &flatppl_infer::ModuleBundle::new(),
        Some(&roots[..2]),
        &Default::default(),
    )
    .map_err(|error| error.reason)?;
    flatppl_autodiff::prepare_source(&mut derived);
    sort_bindings(&mut derived);
    Ok(derived)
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
    mle: bool,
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
    require_fixed_support_bounds(&metadata, rhs, mle)?;
    let Some(Type::Measure { domain, .. }) = metadata.type_of(rhs) else {
        return Err("the selected binding must be a measure".into());
    };
    let set = metadata
        .valueset_of(rhs)
        .ok_or("the target support is unresolved")?;
    Ok(Domain::of_value(&metadata, set, domain))
}

fn require_fixed_support_bounds(module: &Module, root: NodeId, mle: bool) -> Result<(), String> {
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
                if mle && !literal && module.phase_of(bound) != Some(Phase::Fixed) {
                    return Err("MLE needs fixed parameter bounds. Select the likelihood with an explicit domain.".into());
                }
                if !literal && module.phase_of(bound) == Some(Phase::Fixed) {
                    return Err("a fixed interval bound is unresolved; supply its host-decoded load_data value before preparing inference".into());
                }
            }
            continue;
        }
        // Follow supports, rather than likelihood parameters or normalization
        // constants which do not determine the selected variate's chart.
        match op {
            BuiltinId::Locscale
                if mle
                    && !matches!(
                        module.valueset_of(call.args[0]),
                        Some(flatppl_core::ValueSet::Reals)
                    ) =>
            {
                return Err("MLE needs the transformed bounds. Select the likelihood with an explicit domain.".into());
            }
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

fn select_objective(module: &mut Module, mle: bool) -> bool {
    let binding = module
        .binding_by_name(module.symbol("__selected").unwrap())
        .unwrap();
    let mut measure = graph::resolve_ref(module, module.binding(binding).rhs).0;
    let mut normalized = false;
    while let Some(call) = graph::expect_call(module, measure, BuiltinId::Normalize) {
        let Some(&inner) = call.args.first() else {
            return false;
        };
        normalized = true;
        measure = graph::resolve_ref(module, inner).0;
    }
    // Only the selected posterior's evidence is constant in all sampled
    // coordinates. Conditional normalizers inside its prior remain in the graph.
    if let Some(update) = graph::expect_call(module, measure, BuiltinId::Bayesupdate) {
        // Select the kernel before lowering the density. A likelihood fit
        // does not need the prior density or its normalization.
        if mle {
            module.set_binding_rhs(binding, update.args[0]);
        } else if normalized {
            module.set_binding_rhs(binding, measure);
        }
        return true;
    }
    !mle && !normalized && graph::expect_call(module, measure, BuiltinId::Restrict).is_some()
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

fn pack(
    module: &Module,
    ty: &Type,
    input: &str,
    physical: Option<&Domain>,
) -> Result<String, String> {
    match ty {
        Type::Scalar(ScalarType::Real) => Ok(format!("[{input}]")),
        Type::Record(fields) => Ok(concatenate(
            fields
                .iter()
                .map(|(name, ty)| {
                    let name = module.resolve(*name);
                    let field = match physical {
                        Some(Domain::Record { fields }) => {
                            fields.iter().find(|f| f.name == name).map(|f| &f.set)
                        }
                        _ => None,
                    };
                    pack(module, ty, &format!("({input}).{name}"), field)
                })
                .collect::<Result<Vec<_>, _>>()?,
        )),
        Type::Array { elem, shape: dims } => {
            let dims = shape(dims)?;
            if dims.len() == 1 && matches!(elem.as_ref(), Type::Scalar(ScalarType::Real)) {
                // A raw simplex point has one more entry than its free coordinates.
                if matches!(physical, Some(Domain::StdSimplex { .. })) {
                    let indices = vector((1..=dims[0]).map(|i| i.to_string()));
                    return Ok(format!("({input})[{indices}]"));
                }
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
                    .map(|indices| {
                        pack(
                            module,
                            elem,
                            &format!("({input})[{}]", indices.join(",")),
                            None,
                        )
                    })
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
                        None,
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
