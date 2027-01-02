//! Forward and reverse differentiation on the typed FlatPPL graph.
//!
//! [`lower_graph_requests`] lowers language products within expressions.
//! [`gradient`], [`jvp`] and [`vjp`] apply the same rules to a deterministic query.

mod affine_scan;
mod aggregate;
mod array_math;
mod array_transforms;
mod batched_regression;
mod beta_shape;
mod callbacks;
mod companion_scan;
mod constructors;
mod contract;
mod cumulative;
mod expansion;
mod expressions;
mod gamma_shape;
mod integral;
mod linalg;
mod math;
mod metric;
mod particle;
mod pathwise;
mod probability_scan;
mod record;
mod recurrence;
mod rule_program;
mod rules;
mod scaled_rows;
mod scan;
mod source;
mod spectral;
mod table;
mod tangent_sets;
mod tensor;
mod transforms;
mod tuple;
mod vector_scan;
mod weighted_sum;

pub use expansion::expand_graph_requests;
pub use expressions::{has_graph_requests, lower_graph_requests, lower_graph_requests_with};

use flatppl_core::CatalogueId;
use flatppl_core::DistId;
use flatppl_core::graph;
use flatppl_core::member::members::ParticlePhysics;
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

use flatppl_core::{
    Binding, BindingId, CallHead, DEFAULT_MAX_DEPTH, Dim, MemberId, Module, Node, NodeId, Phase,
    Ref, RefNs, Scalar, ScalarType, Symbol, Type,
};
use flatppl_core::{BuiltinId, ConstRef};

use flatppl_determinizer::LoweringOptions;

const REAL: Type = Type::Scalar(ScalarType::Real);

/// A query or operation outside the differentiation contract.
#[derive(Debug)]
pub struct Error {
    /// A related node in the input module, when available.
    pub node: Option<NodeId>,
    message: String,
}

impl Error {
    fn new(node: Option<NodeId>, message: impl Into<String>) -> Self {
        Self {
            node,
            message: message.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// Lower an inferred model's query to FlatPDL before optimization.
///
/// Use the same dependency bundle supplied to inference. A host can load fixed
/// data into the lowered module before passing it to [`gradient`].
pub fn determinize_query(
    module: &Module,
    bundle: &flatppl_infer::ModuleBundle,
) -> Result<Module, flatppl_determinizer::RefuseError> {
    determinize_query_with_options(module, bundle, &LoweringOptions::default())
}

/// Lower an inferred query with the caller's deterministic extensions enabled.
///
/// The AD pass always receives the result before post-determinization optimization.
pub fn determinize_query_with_options(
    module: &Module,
    bundle: &flatppl_infer::ModuleBundle,
    options: &LoweringOptions<'_>,
) -> Result<Module, flatppl_determinizer::RefuseError> {
    let roots: Vec<_> = module
        .bindings()
        .filter(|(_, binding)| {
            matches!(
                module.resolve(binding.name),
                "inputs" | "outputs" | "flatppl_compat"
            )
        })
        .map(|(_, binding)| binding.name)
        .collect();
    let lowering = LoweringOptions {
        disable_optimizations: true,
        ..*options
    };
    flatppl_determinizer::determinize_with_options(module, bundle, Some(&roots), &lowering)
}

/// Prepare a derivative module for compact, reparsable FlatPPL source output.
///
/// This preserves shared expressions inside large callbacks as explicitly
/// bound helper calls. Re-determinize the printed source before execution.
pub fn prepare_source(module: &mut Module) {
    flatppl_determinizer::prepare_serialization(module, None);
    source::factor_callables(module);
}

/// Lower a source AD query with portable numerical integration enabled.
pub const NUMERICAL_SOURCE_OPTIONS: LoweringOptions<'static> = LoweringOptions {
    disable_optimizations: false,
    disable_sufficient_statistics: false,
    disable_lowered_stage: false,
    share_normal_scale: false,
    retain_standard_functions: &[MemberId::SpecialFunctions(
        flatppl_core::member::members::SpecialFunctions::LogNdtr,
    )],
    compact_log_cdf_difference: false,
    preserve_rand_tuple: false,
    numerical_integrals: true,
    vector_sort: false,
    restricted_sampling: false,
    supports_cdf: Some(|_| false),
};

/// Prepare a derivative module for compact, reparsable FlatPPL source output.
///
/// Pass the options used to differentiate the module. Numerical integration
/// is printed as a weighted Lebesgue mass, which requires the same numerical
/// opt-in when determinizing the printed source.
pub fn prepare_source_with_options(
    module: &mut Module,
    options: &LoweringOptions<'_>,
) -> Result<(), flatppl_determinizer::RefuseError> {
    flatppl_determinizer::prepare_serialization(module, None);
    if options.numerical_integrals {
        flatppl_determinizer::reify_numerical_integrals(module)?;
    }
    source::factor_callables(module);
    Ok(())
}

/// Append one derivative result per requested input, in request order.
///
/// The module must declare a single real scalar `outputs` value. A query with
/// no arguments may omit `inputs`. An empty selection returns just the primal.
/// Each requested name must occur in `inputs`. Supported values include real
/// scalars, fixed-shape real arrays, records, fixed-row tables, and promoted
/// fixed tuples of these. Discrete tuple positions have shape-matched zeros.
/// Record and table derivatives retain the names and shapes of the real fields.
/// All declared inputs are independent, including promoted fixed or derived
/// bindings. The returned module preserves the input signature and replaces
/// `outputs` with `(value, derivative, ...)`.
///
/// Derivatives are defined on the smooth, finite domain of supported operations.
/// Active unsupported operations return an error. Other inputs and inactive
/// expressions are held fixed.
pub fn gradient(module: &Module, wrt: &[&str]) -> Result<Module, Error> {
    gradient_with_options(module, wrt, &LoweringOptions::default())
}

/// Apply [`gradient`] to a module that uses the requested deterministic extensions.
///
/// Numerical integrals differentiate the integrand and its moving boundaries.
/// Reverse mode supports real scalar, fixed vector, and fixed matrix captures,
/// including records with these leaves.
pub fn gradient_with_options(
    module: &Module,
    wrt: &[&str],
    options: &LoweringOptions<'_>,
) -> Result<Module, Error> {
    transform(module, wrt, Mode::Gradient, options)
}

/// Append one vector–Jacobian product per selected input.
///
/// Append one cotangent input per differentiable output, recursively splitting tuple outputs.
/// Results contain the original outputs followed by the input cotangents in request order.
/// Selected inputs follow the rules for [`gradient`].
/// Outputs can also group these values in nested tuples.
/// An empty selection appends the output cotangents and returns just the primals.
pub fn vjp(module: &Module, wrt: &[&str]) -> Result<Module, Error> {
    vjp_with_options(module, wrt, &LoweringOptions::default())
}

/// Apply [`vjp`] to a module that uses the requested deterministic extensions.
///
/// Numerical integrals differentiate the integrand and its moving boundaries.
/// Reverse mode supports real scalar, fixed vector, and fixed matrix captures,
/// including records with these leaves.
pub fn vjp_with_options(
    module: &Module,
    wrt: &[&str],
    options: &LoweringOptions<'_>,
) -> Result<Module, Error> {
    transform(module, wrt, Mode::Vjp, options)
}

/// Append one Jacobian–vector product per original output.
///
/// Append one tangent input per selected input. Results contain the original
/// outputs followed by their tangents for differentiable components.
/// Selected inputs follow the rules for [`gradient`].
/// Outputs can also group these values in nested tuples.
/// An empty selection takes no tangents and returns zero tangents for the differentiable outputs.
pub fn jvp(module: &Module, wrt: &[&str]) -> Result<Module, Error> {
    jvp_with_options(module, wrt, &LoweringOptions::default())
}

/// Apply [`jvp`] to a module that uses the requested deterministic extensions.
///
/// Numerical integrals integrate the directional derivative of the integrand
/// and add terms for its moving boundaries.
pub fn jvp_with_options(
    module: &Module,
    wrt: &[&str],
    options: &LoweringOptions<'_>,
) -> Result<Module, Error> {
    transform(module, wrt, Mode::Jvp, options)
}

/// A derivative transform.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Mode {
    /// [`gradient`]
    Gradient,
    /// [`vjp`]
    Vjp,
    /// [`jvp`]
    Jvp,
}

pub use rule_program::RuleKey;

/// Tab-separated fields, with `*` for a rule variable.
impl fmt::Display for RuleKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn field(f: &mut fmt::Formatter<'_>, value: Option<impl fmt::Display>) -> fmt::Result {
            match value {
                Some(value) => write!(f, "\t{value}"),
                None => f.write_str("\t*"),
            }
        }
        f.write_str(self.catalog)?;
        field(f, self.op.as_deref())?;
        field(f, self.arity)?;
        field(f, self.slot)
    }
}

/// Every rule key the derivative rule program defines, sorted.
pub fn rule_catalog() -> Result<Vec<RuleKey>, Error> {
    rule_program::catalog().map_err(|e| Error::new(None, e))
}

/// The rule keys that a derivative of `module` with respect to `wrt` loads, sorted.
///
/// This plans the derivative as [`gradient`], [`vjp`] or [`jvp`] would and
/// stops before rule lookup, so a key without a rule is still listed.
pub fn requested_rules(
    module: &Module,
    wrt: &[&str],
    mode: Mode,
    options: &LoweringOptions<'_>,
) -> Result<Vec<RuleKey>, Error> {
    let mut keys = Vec::new();
    run(module, wrt, mode, options, Some(&mut keys))?;
    Ok(keys)
}

fn transform(
    module: &Module,
    wrt: &[&str],
    mode: Mode,
    options: &LoweringOptions<'_>,
) -> Result<Module, Error> {
    run(module, wrt, mode, options, None)?
        .ok_or_else(|| Error::new(None, "the derivative transform stopped before emission"))
}

/// With `report`, record the requested rule keys and stop before rule lookup.
fn run(
    module: &Module,
    wrt: &[&str],
    mode: Mode,
    options: &LoweringOptions<'_>,
    report: Option<&mut Vec<RuleKey>>,
) -> Result<Option<Module>, Error> {
    check_flatpdl(module, options)?;
    let specialized = flatppl_infer::specialize_empty_axes(module);
    let concrete_empty_axes = specialized.is_some();
    let mut module = specialized.map_or(Cow::Borrowed(module), Cow::Owned);
    if !options.disable_sufficient_statistics
        && (module.symbol("Categorical").is_some()
            || module.symbol("Categorical0").is_some()
            || module.symbol("Binomial").is_some())
    {
        flatppl_determinizer::compact_count_scores(module.to_mut());
    }
    // Stabilize the primal before differentiating it. Rewriting the score
    // afterwards would leave exp(x)/(1+exp(x)) in the pullback.
    if !wrt.is_empty() {
        static LOGS: std::sync::LazyLock<flatppl_optimise::RulePolicy> =
            std::sync::LazyLock::new(|| {
                flatppl_optimise::RulePolicy::new(&[], &["links", "fixed-counts"])
                    .expect("lowered rulesets")
            });
        if let Some(stable) =
            flatppl_optimise::optimise_lowered_with_statistics(&module, None, &LOGS, false)
        {
            module = Cow::Owned(stable);
        }
    }
    let mut query = Query::read(&mut module, wrt, mode)?;
    let legalized = if wrt.is_empty() {
        None
    } else {
        callbacks::legalize(&module, &query)
    };
    let mut expansions = HashMap::new();
    if let Some((legalized, lifted)) = legalized {
        expansions = lifted;
        module = Cow::Owned(legalized);
        query = Query::read(&mut module, wrt, mode)?;
    }
    let module = module.as_ref();
    let roots: Vec<_> = query
        .results
        .iter()
        .map(|&node| {
            if wrt.is_empty() {
                Ok(Key::Node(node))
            } else {
                query.boundary.key(module, node)
            }
        })
        .collect::<Result<_, _>>()?;
    let mut plan = Plan::new(module, &query.boundary, Some(&expansions));
    if !wrt.is_empty() {
        for &root in &roots {
            plan.visit(root, 0)?;
        }
    }
    let mut requests = BTreeSet::new();
    plan.collect_rules(mode, &mut requests);
    if let Some(report) = report {
        report.extend(requests.iter().map(|&(catalog, op, arity, slot)| RuleKey {
            catalog,
            op: Some(op.to_owned()),
            arity: Some(arity),
            slot: Some(slot),
        }));
        return Ok(None);
    }
    let rules = rules::Rules::load(requests)?;

    let mut emitter = Emitter::new(module, &query.boundary.inputs, Some(query.output));
    emitter.numerical_integrals = options.numerical_integrals;
    let seeds = match mode {
        Mode::Gradient => vec![real(&mut emitter.module, 1.0)],
        Mode::Vjp => query
            .results
            .iter()
            .enumerate()
            .map(|(i, &output)| tensor::seed(&mut emitter, &format!("cotangent_{}", i + 1), output))
            .collect::<Result<Vec<_>, _>>()?,
        Mode::Jvp => query
            .boundary
            .wrt
            .iter()
            .map(|input| {
                tensor::seed(
                    &mut emitter,
                    &format!("tangent_{}", module.resolve(input.name)),
                    input.reference,
                )
            })
            .collect::<Result<Vec<_>, _>>()?,
    };
    if mode != Mode::Gradient && !seeds.is_empty() {
        let mut inputs = query
            .input
            .map(|binding| abi_terms(module, binding).to_vec())
            .unwrap_or_default();
        inputs.extend_from_slice(&seeds);
        let signature = build_abi(&mut emitter.module, &inputs);
        if let Some(binding) = query.input {
            emitter.module.set_binding_rhs(binding, signature);
        } else {
            emitter.define("inputs", signature);
        }
    }
    let derived = plan.product(&mut emitter, &rules, &roots, &query.results, &seeds, mode)?;
    let mut values: Vec<_> = query
        .output_items
        .iter()
        .map(|&node| emitter.primal(node))
        .collect();
    let mut expected: Vec<_> = query
        .output_items
        .iter()
        .map(|&node| module.type_of(node).unwrap().clone())
        .collect();
    if mode == Mode::Jvp {
        let mut tangents = derived
            .into_iter()
            .enumerate()
            .map(|(index, value)| emitter.define(&format!("d_output_{}", index + 1), value))
            .collect::<Vec<_>>()
            .into_iter();
        for &node in &query.output_items {
            if let Some(ty) = module.type_of(node).and_then(query_output_tangent_type) {
                values.push(group_tangents(&mut emitter.module, &ty, &mut tangents));
                expected.push(ty);
            }
        }
    } else {
        for (input, value) in query.boundary.wrt.iter().zip(derived) {
            let name = format!("d_{}", module.resolve(input.name));
            let reference = input.reference;
            values.push(emitter.define(&name, value));
            expected.push(
                module
                    .type_of(reference)
                    .and_then(record::tangent_type)
                    .unwrap(),
            );
        }
    }
    let result = build_abi(&mut emitter.module, &values);
    emitter.module.set_binding_rhs(query.output, result);
    emitter.drop_unread_folds();
    if let Some(diagnostic) = flatppl_infer::infer(&mut emitter.module)
        .into_iter()
        .find(|d| d.severity == flatppl_infer::Severity::Error)
    {
        return Err(Error::new(None, diagnostic.message));
    }
    let expected = if expected.len() == 1 {
        expected.pop().unwrap()
    } else {
        Type::Tuple(expected.into())
    };
    let specialized_types = concrete_empty_axes
        .then(|| flatppl_infer::specialize_empty_axes(&emitter.module))
        .flatten();
    let actual = specialized_types
        .as_ref()
        .unwrap_or(&emitter.module)
        .type_of(result);
    if actual != Some(&expected) {
        return Err(Error::new(
            None,
            format!("expected derivative result type {expected:?}, got {actual:?}"),
        ));
    }
    check_flatpdl(&emitter.module, options)?;
    Ok(Some(emitter.module))
}

type Contributions = HashMap<Key, Vec<record::Cotangent>>;

fn reverse(
    emitter: &mut Emitter,
    plan: &Plan<'_>,
    rules: &rules::Rules<'_>,
    roots: &[Key],
    seeds: &[NodeId],
    mode: Mode,
) -> Result<Vec<NodeId>, Error> {
    let mut contributions = reverse_values(emitter, plan, rules, roots, seeds, mode)?;
    plan.query
        .wrt
        .iter()
        .map(|input| match contributions.remove(&input.key) {
            Some(terms) => combine_contributions(emitter, input.reference, terms),
            None => emitter.zero_like(input.reference),
        })
        .collect()
}

fn reverse_values(
    emitter: &mut Emitter,
    plan: &Plan<'_>,
    rules: &rules::Rules<'_>,
    roots: &[Key],
    seeds: &[NodeId],
    mode: Mode,
) -> Result<Contributions, Error> {
    let mut contributions = Contributions::new();
    for (&root, &seed) in roots.iter().zip(seeds) {
        contributions
            .entry(root)
            .or_default()
            .push(record::Cotangent::Whole(seed));
    }
    for step in plan.steps.iter().rev() {
        let terms = contributions.remove(&Key::Node(step.node)).ok_or_else(|| {
            Error::new(
                Some(step.node),
                "missing cotangent for an active expression",
            )
        })?;
        if let Some(path) = step.record_access(plan.module) {
            if let Some(target) = step.targets[0].filter(|key| plan.activity[key]) {
                let bar = record::sum(emitter, step.node, terms)?;
                let bar = match bar {
                    record::Cotangent::Whole(value) => {
                        record::Cotangent::Whole(emitter.name_adjoint("_ad_bar", value))
                    }
                    _ => bar,
                };
                contributions
                    .entry(target)
                    .or_default()
                    .push(bar.through(&path));
            }
            continue;
        }
        let bar = combine_contributions(emitter, step.node, terms)?;
        let bar = emitter.name_adjoint("_ad_bar", bar);
        if step.op == companion_scan::OP {
            let bars = companion_scan::pullback(emitter, step, bar)?;
            for (target, contribution) in step.targets.iter().zip(bars) {
                if let Some(target) = target.filter(|key| plan.activity[key]) {
                    contributions
                        .entry(target)
                        .or_default()
                        .push(record::Cotangent::Whole(contribution));
                }
            }
            continue;
        }
        if step.op == scan::OP {
            let scan = scan::Scan::read(plan.module, &plan.query.inputs, step.node)
                .ok_or_else(|| Error::new(Some(step.node), "missing scan"))?;
            let sequence_active = step.targets[1].is_some_and(|key| plan.activity[&key]);
            let terms = scan.pullback(emitter, bar, sequence_active)?;
            for (target, term) in step.targets.iter().zip(terms) {
                if let (Some(target), Some(term)) = (target.filter(|key| plan.activity[key]), term)
                {
                    contributions
                        .entry(target)
                        .or_default()
                        .push(record::Cotangent::Whole(term));
                }
            }
            continue;
        }
        let scope = plan.integrals.get(&step.node);
        let aggregate = plan.aggregates.get(&step.node);
        let weighted = plan
            .weighted_sums
            .get(&step.node)
            .map(|sum| sum.prepare(emitter));
        let batched_regression = plan.batched_regressions.contains(&step.node);
        if scope.is_none() && aggregate.is_none() && !batched_regression {
            step.check_types(plan.module)?;
        }
        if let Some(sum) = &weighted
            && sum.pullback_rows(emitter, plan, step, bar, &mut contributions)?
        {
            continue;
        }
        let integral = scope
            .map(|scope| Ok::<_, Error>((scope, scope.integrand_adjoints(emitter, rules, mode)?)))
            .transpose()?;
        // The GLM argument templates use the same predictor and row slopes.
        // Scope their memo to this step unless the request already shares one.
        let share_glm = emitter.numeric_terms.is_none()
            && step.op.ends_with(" GLM log density")
            && step
                .targets
                .iter()
                .filter(|target| target.is_some_and(|key| plan.activity[&key]))
                .take(2)
                .count()
                == 2;
        if share_glm {
            emitter.numeric_terms = Some(HashMap::new());
        }
        for (slot, target) in step.targets.iter().enumerate() {
            let Some(target) = target.filter(|key| plan.activity[key]) else {
                continue;
            };
            let mut contribution = if let Some((scope, adjoints)) = &integral {
                scope.pullback(emitter, step, slot, bar, adjoints)?
            } else if let Some(scope) = aggregate {
                scope.pullback(emitter, rules, slot, bar)?
            } else if batched_regression {
                batched_regression::pullback(emitter, rules, step, slot, bar)?
            } else if let Some(sum) = &weighted {
                sum.product(emitter, slot, bar, false)?
            } else if step.operator == Some(BuiltinId::Tuple) {
                tuple::project(&mut emitter.module, bar, slot)
            } else {
                let template = step.rule(rules, mode, slot)?;
                template.instantiate(emitter, step, slot, bar)?
            };
            if (math::complex_rule_name(step.op)
                || tensor::complex_axes(plan.module, step.node).is_some())
                && let Some(shape) = tensor::real_axes(plan.module, step.args[slot])
            {
                contribution = if step.pointwise(plan.module) || !shape.is_empty() {
                    tensor::broadcast(&mut emitter.module, BuiltinId::Real, &[contribution])
                } else {
                    graph::call(&mut emitter.module, BuiltinId::Real, &[contribution])
                };
            }
            let contribution = if step.pointwise(plan.module) {
                tensor::sum_to_shape(emitter, contribution, step.node, step.args[slot])?
            } else {
                contribution
            };
            contributions
                .entry(target)
                .or_default()
                .push(record::Cotangent::Whole(contribution));
        }
        if share_glm {
            emitter.numeric_terms = None;
        }
    }
    Ok(contributions)
}

fn combine_contributions(
    emitter: &mut Emitter,
    primal: NodeId,
    terms: Vec<record::Cotangent>,
) -> Result<NodeId, Error> {
    record::sum(emitter, primal, terms)?.materialize(emitter, primal)
}

fn forward(
    emitter: &mut Emitter,
    plan: &Plan<'_>,
    rules: &rules::Rules<'_>,
    roots: &[Key],
    results: &[NodeId],
    seeds: &[NodeId],
) -> Result<Vec<NodeId>, Error> {
    let tangents = plan
        .query
        .wrt
        .iter()
        .zip(seeds)
        .map(|(input, &seed)| (input.key, seed))
        .collect();
    let tangents = forward_values(emitter, plan, rules, tangents)?;
    roots
        .iter()
        .zip(results)
        .map(|(key, &node)| match tangents.get(key) {
            Some(&tangent) => Ok(tangent),
            None => emitter.zero_like(node),
        })
        .collect()
}

fn forward_values(
    emitter: &mut Emitter,
    plan: &Plan<'_>,
    rules: &rules::Rules<'_>,
    mut tangents: HashMap<Key, NodeId>,
) -> Result<HashMap<Key, NodeId>, Error> {
    for step in &plan.steps {
        if !step
            .targets
            .iter()
            .flatten()
            .any(|key| tangents.contains_key(key))
        {
            continue;
        }
        if let Some(scope) = plan.integrals.get(&step.node) {
            let tangent = scope.pushforward(emitter, rules, step, &tangents)?;
            tangents.insert(Key::Node(step.node), tangent);
            continue;
        }
        if step.op == scan::OP {
            let scan = scan::Scan::read(plan.module, &plan.query.inputs, step.node)
                .ok_or_else(|| Error::new(Some(step.node), "missing scan"))?;
            let tangent = scan.pushforward(emitter, step, &tangents)?;
            tangents.insert(Key::Node(step.node), tangent);
            continue;
        }
        if step.op == companion_scan::OP {
            let tangent = companion_scan::pushforward(emitter, step, &tangents)?;
            tangents.insert(Key::Node(step.node), tangent);
            continue;
        }
        if let Some(scope) = plan.aggregates.get(&step.node) {
            let tangent = scope.pushforward(emitter, rules, step, &tangents)?;
            tangents.insert(Key::Node(step.node), tangent);
            continue;
        }
        if plan.batched_regressions.contains(&step.node) {
            let tangent = batched_regression::pushforward(emitter, rules, step, &tangents)?;
            tangents.insert(Key::Node(step.node), tangent);
            continue;
        }
        step.check_types(plan.module)?;
        if step.op == "blockdiag literal" {
            let fields = step
                .targets
                .iter()
                .map(|target| target.and_then(|key| tangents.get(&key)).copied());
            let tangent = array_transforms::blockdiag_pushforward(emitter, step, fields)?;
            let tangent = emitter.name_adjoint("_ad_tangent", tangent);
            tangents.insert(Key::Node(step.node), tangent);
            continue;
        }
        if constructors::is_constructor(step) {
            let slots = step
                .targets
                .iter()
                .map(|target| target.and_then(|key| tangents.get(&key)).copied());
            let tangent = constructors::construct_tangent(emitter, step, slots)?;
            let tangent = emitter.name_adjoint("_ad_tangent", tangent);
            tangents.insert(Key::Node(step.node), tangent);
            continue;
        }
        if matches!(
            step.operator,
            Some(BuiltinId::Record | BuiltinId::Table | BuiltinId::Tuple)
        ) {
            let head = step.operator.ok_or_else(|| {
                Error::new(Some(step.node), "missing record or table constructor")
            })?;
            let fields = step
                .targets
                .iter()
                .map(|target| target.and_then(|key| tangents.get(&key)).copied());
            let tangent = if head == BuiltinId::Tuple {
                tuple::construct_tangent(emitter, step.node, &step.args, fields)?
            } else {
                record::construct_tangent(emitter, step.node, &step.args, fields, head)?
            };
            let tangent = emitter.name_adjoint("_ad_tangent", tangent);
            tangents.insert(Key::Node(step.node), tangent);
            continue;
        }
        let weighted = plan
            .weighted_sums
            .get(&step.node)
            .map(|sum| sum.prepare(emitter));
        let terms: Vec<_> = step
            .targets
            .iter()
            .enumerate()
            .filter_map(|(slot, target)| {
                target
                    .and_then(|key| tangents.get(&key))
                    .map(|&tangent| (slot, tangent))
            })
            .map(|(slot, tangent)| {
                if let Some(sum) = &weighted {
                    return sum.product(emitter, slot, tangent, true);
                }
                let template = step.rule(rules, Mode::Jvp, slot)?;
                let term = template.instantiate(emitter, step, slot, tangent)?;
                // A term of the output's shape already spans every output cell.
                if step.pointwise(plan.module)
                    && tensor::tangent_axes(plan.module, step.args[slot])
                        != tensor::tangent_axes(plan.module, step.node)
                    && (term == tangent || !spans_output(emitter, term, plan.module, step.node))
                {
                    tensor::expand_like(emitter, term, step.node)
                } else {
                    Ok(term)
                }
            })
            .collect::<Result<_, Error>>()?;
        let tangent = emitter.named_adjoint("_ad_tangent", step.node, &terms);
        tangents.insert(Key::Node(step.node), tangent);
    }
    Ok(tangents)
}

fn spans_output(emitter: &mut Emitter, term: NodeId, module: &Module, output: NodeId) -> bool {
    let (types, _) = flatppl_infer::infer_expression(&mut emitter.module, term, &[]);
    types
        .get(&term)
        .and_then(tensor::tangent_axes_of)
        .is_some_and(|shape| Some(shape) == tensor::tangent_axes(module, output))
}

fn check_flatpdl(module: &Module, options: &LoweringOptions<'_>) -> Result<(), Error> {
    flatppl_determinizer::is_flatpdl_with_options(module, options)
        .map_err(|issues| Error::new(Some(issues[0].node), issues[0].reason.clone()))
}

// A promoted binding is a separate runtime value. Its original RHS may also
// occur in the model as a different value, so its NodeId cannot identify it.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Key {
    Input(BindingId),
    Local(Symbol),
    Node(NodeId),
}

#[derive(Default)]
struct Boundary {
    inputs: HashSet<BindingId>,
    wrt: Vec<Input>,
    graph: bool,
    selected_nodes: HashMap<NodeId, BindingId>,
    passive: HashSet<NodeId>,
}

struct Query {
    boundary: Boundary,
    input: Option<BindingId>,
    output: BindingId,
    output_items: Vec<NodeId>,
    results: Vec<NodeId>,
}

struct Input {
    name: Symbol,
    key: Key,
    reference: NodeId,
}

impl Query {
    fn read(module: &mut Cow<'_, Module>, wrt: &[&str], mode: Mode) -> Result<Self, Error> {
        let abi = |name| {
            module
                .bindings()
                .find(|(_, b)| module.resolve(b.name) == name)
        };
        let input = abi("inputs").map(|(binding, _)| binding);
        if input.is_none() && !wrt.is_empty() {
            return Err(Error::new(
                None,
                "declare `inputs` for the derivative query",
            ));
        }
        let (output, output_rhs) = abi("outputs")
            .map(|(binding, result)| (binding, result.rhs))
            .ok_or_else(|| Error::new(None, "declare `outputs` for the derivative query"))?;
        let output_items = abi_terms(module, output).to_vec();
        if mode == Mode::Gradient
            && (output_items.len() != 1 || module.type_of(output_items[0]) != Some(&REAL))
        {
            return Err(Error::new(
                Some(output_rhs),
                "`outputs` must be one real scalar",
            ));
        }
        if output_items.is_empty() {
            return Err(Error::new(
                Some(output_rhs),
                "`outputs` must contribute at least one result",
            ));
        }
        let items = input.map_or(&[][..], |binding| abi_terms(module, binding));
        let mut names = HashMap::new();
        let mut targets = HashSet::new();
        for &item in items {
            let Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) = module.node(item)
            else {
                return Err(Error::new(
                    Some(item),
                    "each `inputs` element must name a binding",
                ));
            };
            let target = binding_target(module, item, *name)?;
            let rhs = module.binding(target).rhs;
            if matches!(module.type_of(item), Some(Type::Tuple(_)))
                && module.phase_of(rhs) != Some(Phase::Fixed)
            {
                return Err(Error::new(
                    Some(item),
                    "a tuple input must be a fixed binding",
                ));
            }
            if !targets.insert(target) {
                return Err(Error::new(Some(item), "duplicate binding in `inputs`"));
            }
            names.insert(module.resolve(*name), (*name, target, item));
        }
        let mut selected = HashSet::new();
        let mut requested = Vec::with_capacity(wrt.len());
        for &name in wrt {
            let &(label, target, item) = names.get(name).ok_or_else(|| {
                Error::new(None, format!("`{name}` is not a declared query input"))
            })?;
            if !selected.insert(target) {
                return Err(Error::new(
                    Some(item),
                    format!("`{name}` is selected more than once"),
                ));
            }
            if !module.type_of(item).is_some_and(record::is_differentiable) {
                return Err(Error::new(
                    Some(item),
                    format!(
                        "`{name}` must be a differentiable real scalar, array, record, fixed-row table, or fixed tuple"
                    ),
                ));
            }
            requested.push(Input {
                name: label,
                key: Key::Input(target),
                reference: item,
            });
        }
        let mut query = Self {
            boundary: Boundary {
                inputs: targets,
                wrt: requested,
                ..Boundary::default()
            },
            input,
            output,
            output_items,
            results: Vec::new(),
        };
        let mut results = Vec::new();
        for &node in &query.output_items {
            query.boundary.split_output(module, node, 0, &mut results)?;
        }
        if results.is_empty() {
            return Err(Error::new(
                Some(output_rhs),
                "`outputs` must contain a supported real derivative component",
            ));
        }
        query.results = results;
        Ok(query)
    }
}

impl Boundary {
    fn split_output(
        &self,
        module: &mut Cow<'_, Module>,
        node: NodeId,
        depth: usize,
        results: &mut Vec<NodeId>,
    ) -> Result<(), Error> {
        match module.type_of(node) {
            Some(Type::Tuple(items)) => {
                if items.is_empty() || depth >= DEFAULT_MAX_DEPTH {
                    return Err(Error::new(Some(node), "invalid tuple output structure"));
                }
                let count = items.len();
                let constructor = match self.key(module, node)? {
                    Key::Node(key) => graph::expect_call(module, key, BuiltinId::Tuple),
                    Key::Input(_) | Key::Local(_) => None,
                };
                let items = if let Some(call) = constructor {
                    call.args.clone()
                } else {
                    (0..count)
                        .map(|i| tuple::project(module.to_mut(), node, i))
                        .collect()
                };
                for item in items {
                    self.split_output(module, item, depth + 1, results)?;
                }
            }
            Some(ty) if record::is_differentiable(ty) => results.push(node),
            Some(ty) if record::is_passive(ty) => {}
            _ => {
                return Err(Error::new(
                    Some(node),
                    "`outputs` must contain differentiable real scalars, arrays, records, fixed-row tables, or tuples",
                ));
            }
        }
        Ok(())
    }

    fn key(&self, module: &Module, id: NodeId) -> Result<Key, Error> {
        self.key_at(module, id, 0)
    }

    fn key_at(&self, module: &Module, id: NodeId, depth: usize) -> Result<Key, Error> {
        if depth > DEFAULT_MAX_DEPTH {
            return Err(Error::new(
                Some(id),
                "projection exceeds the expression depth limit",
            ));
        }
        if let Node::Ref(Ref {
            ns: RefNs::Local,
            name,
        }) = module.node(id)
        {
            return Ok(Key::Local(*name));
        }
        let node = if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = module.node(id)
        {
            let target = binding_target(module, id, *name)?;
            if self.inputs.contains(&target) {
                return Ok(Key::Input(target));
            }
            module.binding(target).rhs
        } else {
            id
        };
        if let Some(&binding) = self.selected_nodes.get(&node) {
            return Ok(Key::Input(binding));
        }
        if let Some(child) = self.project_constructor(module, node, depth)? {
            self.key_at(module, child, depth + 1)
        } else {
            Ok(Key::Node(node))
        }
    }

    // A type-preserving structural projection exposes only the chosen child
    // to the derivative planner. Keep the primal graph and ABI intact.
    fn project_constructor(
        &self,
        module: &Module,
        node: NodeId,
        depth: usize,
    ) -> Result<Option<NodeId>, Error> {
        let (base, call) = if let Some(call) = graph::expect_call(module, node, BuiltinId::Get) {
            (1, call)
        } else if let Some(call) = graph::expect_call(module, node, BuiltinId::Get0) {
            (0, call)
        } else {
            return Ok(None);
        };
        let Some((&container, selectors)) = call.args.split_first() else {
            return Ok(None);
        };
        if selectors.is_empty() {
            return Ok(None);
        }
        if !matches!(
            module.type_of(container),
            Some(Type::Record(_) | Type::Table { .. } | Type::Tuple(_))
        ) {
            return Ok(None);
        }
        let mut child = container;
        for &selector in selectors {
            let Key::Node(container) = self.key_at(module, child, depth + 1)? else {
                return Ok(None);
            };
            let replacement = match module.node(selector) {
                Node::Lit(Scalar::Str(name)) => {
                    graph::expect_call(module, container, BuiltinId::Record)
                        .or_else(|| graph::expect_call(module, container, BuiltinId::Table))
                        .and_then(|record| {
                            record
                                .named
                                .iter()
                                .find(|field| module.resolve(field.name) == &**name)
                        })
                        .map(|field| field.value)
                }
                Node::Lit(Scalar::Int(index)) => index
                    .checked_sub(base)
                    .and_then(|index| usize::try_from(index).ok())
                    .and_then(|index| {
                        graph::expect_call(module, container, BuiltinId::Tuple)?
                            .args
                            .get(index)
                    })
                    .copied(),
                _ => None,
            };
            let Some(replacement) = replacement else {
                return Ok(None);
            };
            child = replacement;
        }
        Ok(module
            .type_of(node)
            .filter(|&ty| Some(ty) == module.type_of(child))
            .map(|_| child))
    }
}

fn build_abi(module: &mut Module, values: &[NodeId]) -> NodeId {
    match values {
        [value] => *value,
        _ => graph::call(module, BuiltinId::Tuple, values),
    }
}

// The existing host signature groups only the differentiable output positions.
fn query_output_tangent_type(ty: &Type) -> Option<Type> {
    if let Type::Tuple(items) = ty {
        let mut active: Vec<_> = items.iter().filter_map(query_output_tangent_type).collect();
        return match active.len() {
            0 => None,
            1 => active.pop(),
            _ => Some(Type::Tuple(active.into())),
        };
    }
    record::tangent_type(ty)
}

fn group_tangents(
    module: &mut Module,
    ty: &Type,
    tangents: &mut impl Iterator<Item = NodeId>,
) -> NodeId {
    if let Type::Tuple(items) = ty {
        let values: Vec<_> = items
            .iter()
            .map(|ty| group_tangents(module, ty, tangents))
            .collect();
        graph::call(module, BuiltinId::Tuple, &values)
    } else {
        tangents
            .next()
            .expect("one tangent per differentiable output component")
    }
}

fn abi_terms(module: &Module, binding: BindingId) -> &[NodeId] {
    let rhs = &module.binding(binding).rhs;
    graph::expect_call(module, *rhs, BuiltinId::Tuple)
        .map_or(std::slice::from_ref(rhs), |call| &call.args)
}

fn binding_target(module: &Module, id: NodeId, name: Symbol) -> Result<BindingId, Error> {
    let target = module.alias_target(name).ok_or_else(|| {
        Error::new(
            Some(id),
            format!("unbound reference `{}`", module.resolve(name)),
        )
    })?;
    if matches!(
        module.node(module.binding(target).rhs),
        Node::Ref(Ref {
            ns: RefNs::SelfMod,
            ..
        })
    ) {
        return Err(Error::new(Some(id), "cyclic binding reference"));
    }
    Ok(target)
}

struct Plan<'a> {
    module: &'a Module,
    query: &'a Boundary,
    expansions: Option<&'a HashMap<NodeId, NodeId>>,
    activity: HashMap<Key, bool>,
    steps: Vec<Step<'a>>,
    integrals: HashMap<NodeId, integral::Scope<'a>>,
    aggregates: HashMap<NodeId, aggregate::Scope<'a>>,
    batched_regressions: HashSet<NodeId>,
    weighted_sums: HashMap<NodeId, weighted_sum::WeightedSum>,
}

impl<'a> Plan<'a> {
    fn new(
        module: &'a Module,
        query: &'a Boundary,
        expansions: Option<&'a HashMap<NodeId, NodeId>>,
    ) -> Self {
        Self {
            module,
            query,
            expansions,
            activity: HashMap::new(),
            steps: Vec::new(),
            integrals: HashMap::new(),
            aggregates: HashMap::new(),
            batched_regressions: HashSet::new(),
            weighted_sums: HashMap::new(),
        }
    }

    fn product(
        &self,
        emitter: &mut Emitter,
        rules: &rules::Rules<'_>,
        roots: &[Key],
        values: &[NodeId],
        directions: &[NodeId],
        mode: Mode,
    ) -> Result<Vec<NodeId>, Error> {
        if mode == Mode::Jvp {
            forward(emitter, self, rules, roots, values, directions)
        } else {
            reverse(emitter, self, rules, roots, directions, mode)
        }
    }

    fn collect_rules(&self, mode: Mode, requests: &mut BTreeSet<rules::RuleKey<'a>>) {
        for step in &self.steps {
            if matches!(
                step.op,
                scan::OP | companion_scan::OP | batched_regression::CALLBACK
            ) || self.weighted_sums.contains_key(&step.node)
            {
                continue;
            }
            if let Some(scope) = self.integrals.get(&step.node) {
                scope.plan.collect_rules(mode, requests);
                continue;
            }
            if let Some(scope) = self.aggregates.get(&step.node) {
                scope.plan.collect_rules(Mode::Jvp, requests);
                continue;
            }
            if step.operator == Some(BuiltinId::Tuple)
                || (mode == Mode::Jvp
                    && (matches!(step.operator, Some(BuiltinId::Record | BuiltinId::Table))
                        || step.op == "blockdiag literal"
                        || constructors::is_constructor(step)))
                || (mode != Mode::Jvp && step.record_access(self.module).is_some())
            {
                continue;
            }
            requests.extend(
                step.targets
                    .iter()
                    .enumerate()
                    .filter(|(_, key)| key.is_some_and(|key| self.activity[&key]))
                    .map(|(slot, _)| step.rule_key(mode, slot)),
            );
        }
    }

    fn visit(&mut self, root: Key, depth: usize) -> Result<bool, Error> {
        if depth > DEFAULT_MAX_DEPTH {
            return Err(Error::new(
                None,
                "derivative scopes exceed the expression depth limit",
            ));
        }
        // Named states can form long dependency chains even though every
        // authored expression and callable body has a bounded depth.
        let mut pending = HashSet::new();
        let mut work = vec![Dependency::Enter(root)];
        while let Some(item) = work.pop() {
            match item {
                Dependency::Enter(key) => {
                    if self.activity.contains_key(&key) {
                        continue;
                    }
                    let prepared = match key {
                        Key::Input(_) | Key::Local(_) => {
                            Prepared::Known(self.query.wrt.iter().any(|input| input.key == key))
                        }
                        Key::Node(node) if self.query.passive.contains(&node) => {
                            Prepared::Known(false)
                        }
                        Key::Node(node) => {
                            if pending.contains(&key) {
                                return Err(Error::new(Some(node), "cyclic derivative dependency"));
                            }
                            self.prepare_node(node, depth)?
                        }
                    };
                    match prepared {
                        Prepared::Known(active) => {
                            self.activity.insert(key, active);
                        }
                        Prepared::Step(step) => {
                            pending.insert(key);
                            let continuation = work.len();
                            work.extend(
                                step.targets
                                    .iter()
                                    .rev()
                                    .flatten()
                                    .map(|&target| Dependency::Enter(target)),
                            );
                            // The postorder entry must run after all incoming operands.
                            work.insert(continuation, Dependency::Finish(step));
                        }
                    }
                }
                Dependency::Finish(step) => {
                    let key = Key::Node(step.node);
                    let active = step
                        .targets
                        .iter()
                        .flatten()
                        .any(|target| self.activity[target]);
                    if active {
                        self.steps.push(step);
                    }
                    pending.remove(&key);
                    self.activity.insert(key, active);
                }
            }
        }
        Ok(self.activity[&root])
    }

    fn vector_product(
        &self,
        args: &[NodeId],
    ) -> Result<Option<(&'static str, [NodeId; 2])>, Error> {
        let [left, right] = *args else {
            return Ok(None);
        };
        // The pullback of a matrix-vector product contains u * transpose(v).
        if let Some(Type::TVector { len, elem }) = self.module.type_of(right)
            && **elem == REAL
            && matches!(tensor::real_axes(self.module, left), Some([_]))
            && let Key::Node(row) = self.query.key(self.module, right)?
            && let Some(call) = graph::expect_call(self.module, row, BuiltinId::Transpose)
            && let [vector] = *call.args
            && tensor::real_axes(self.module, vector) == Some(&[*len])
        {
            return Ok(Some(("outer product", [left, vector])));
        }
        let Some(Type::TVector { len, .. }) = self.module.type_of(left) else {
            return Ok(None);
        };
        let Key::Node(row) = self.query.key(self.module, left)? else {
            return Ok(None);
        };
        let adjoint = graph::expect_call(self.module, row, BuiltinId::Adjoint);
        let Some(row) =
            adjoint.or_else(|| graph::expect_call(self.module, row, BuiltinId::Transpose))
        else {
            return Ok(None);
        };
        let [vector] = *row.args else {
            return Ok(None);
        };
        let operands = [vector, right];
        if !operands
            .iter()
            .all(|&id| tensor::tangent_axes(self.module, id) == Some(&[*len]))
        {
            return Ok(None);
        }
        let rule = if adjoint.is_some() && tensor::complex_axes(self.module, vector).is_some() {
            "complex adjoint product"
        } else if operands
            .iter()
            .any(|&v| tensor::complex_axes(self.module, v).is_some())
        {
            "complex inner product"
        } else {
            "inner product"
        };
        Ok(Some((rule, operands)))
    }

    fn prepare_node(&mut self, node: NodeId, depth: usize) -> Result<Prepared<'a>, Error> {
        // An integer or boolean value has no derivative coordinate.
        if self.module.type_of(node).is_some_and(record::is_passive) {
            return Ok(Prepared::Known(false));
        }
        // The primal retains the original call and its runtime domain checks.
        // Differentiate the equivalent tensor expression only on this edge.
        let expanded = self.expansions.and_then(|expansions| {
            expansions.get(&node).copied().or_else(|| {
                // In particular a sampled value is one projection of (value, RNG).
                // Differentiate that value without constructing an RNG cotangent.
                let Node::Call(call) = self.module.node(node) else {
                    return None;
                };
                let base = match call.head.builtin()? {
                    BuiltinId::Get0 => 0,
                    BuiltinId::Get => 1,
                    _ => return None,
                };
                let [value, index] = *call.args else {
                    return None;
                };
                let Key::Node(value) = self.query.key(self.module, value).ok()? else {
                    return None;
                };
                let tuple =
                    graph::expect_call(self.module, *expansions.get(&value)?, BuiltinId::Tuple)?;
                let Node::Lit(Scalar::Int(index)) = self.module.node(index) else {
                    return None;
                };
                tuple
                    .args
                    .get(usize::try_from(index.checked_sub(base)?).ok()?)
                    .copied()
            })
        });
        if let Some(expanded) = expanded {
            let target = self.query.key(self.module, expanded)?;
            return Ok(Prepared::Step(Step {
                node,
                operator: None,
                law: None,
                op: "identity",
                args: vec![expanded],
                targets: vec![Some(target)],
                broadcast: false,
            }));
        }

        let Node::Call(call) = self.module.node(node) else {
            return Ok(Prepared::Known(false));
        };
        let op = match call.head {
            CallHead::Builtin(_) | CallHead::Member(_) | CallHead::Unresolved(_) => {
                call.head.bare_name(self.module).unwrap_or_default()
            }
            CallHead::User(callee) => special_op(self.module, callee).unwrap_or("user call"),
        };
        let head = call.head.builtin();
        if matches!(head, Some(BuiltinId::Get | BuiltinId::Get0))
            && self.module.type_of(node).is_some_and(record::is_passive)
            && call.args.first().is_some_and(|&input| {
                matches!(
                    self.module.type_of(input),
                    Some(Type::Record(_) | Type::Table { .. })
                )
            })
        {
            return Ok(Prepared::Known(false));
        }
        if let Some(integral @ (BuiltinId::LogIntegral | BuiltinId::MassIntegral)) = head {
            return integral::visit(self, node, integral, &call.args, depth).map(Prepared::Known);
        }
        if head == Some(BuiltinId::Aggregate)
            && call.named.is_empty()
            && contract::SumProduct::read(self.module, &call.args).is_none()
            && let Some(active) = aggregate::visit(self, node, &call.args, depth)?
        {
            return Ok(Prepared::Known(active));
        }
        if matches!(
            head,
            Some(BuiltinId::Elementof | BuiltinId::External | BuiltinId::LoadData)
        ) {
            // A file-backed constant need not be materialized before differentiating.
            // Explicitly promoted data have already been recognized at the input boundary.
            if self.query.graph || head == Some(BuiltinId::LoadData) {
                return Ok(Prepared::Known(false));
            }
            return Err(Error::new(
                Some(node),
                "a runtime value must be declared in `inputs`",
            ));
        }
        // An empty real tensor has no differentiable cells. Keep its primal
        // computation for the normal evaluation and domain semantics.
        if tensor::real_shape(self.module, node)
            .is_some_and(|shape| shape.contains(&Dim::Static(0)))
        {
            return Ok(Prepared::Known(false));
        }
        // The content of a fixed-shape input has no influence on its shape.
        if head == Some(BuiltinId::Bincounts) {
            // Counts are locally constant while each observation stays in its bin.
            return Ok(Prepared::Known(false));
        }
        if matches!(
            head,
            Some(
                BuiltinId::Lengthof
                    | BuiltinId::Sizeof
                    | BuiltinId::Indicesof
                    | BuiltinId::Indicesof0
            )
        ) && let [input] = call.args.as_ref()
            && (tensor::numeric_shape(self.module, *input).is_some()
                || tensor::nested_vector(self.module, *input).is_some()
                || matches!(
                    self.module.type_of(*input),
                    Some(Type::Table {
                        nrows: flatppl_core::Dim::Static(_),
                        ..
                    })
                ))
        {
            return Ok(Prepared::Known(false));
        }
        let positional_broadcast = if head == Some(BuiltinId::Broadcast) && call.named.is_empty() {
            call.args.split_first().and_then(|(&head, args)| {
                let (op, id) = match self.module.node(head) {
                    Node::Const(name) => (
                        self.module.resolve(*name),
                        match self.module.const_ref(head) {
                            Some(ConstRef::Builtin(id)) => Some(id),
                            _ => None,
                        },
                    ),
                    _ => (special_op(self.module, head)?, None),
                };
                Some((op, id, args))
            })
        } else {
            None
        };
        let broadcast_operands = positional_broadcast.map(|(_, id, args)| (id, args));
        let head_op = op;
        let mut law = None;
        let (op, args, broadcast) = if head == Some(BuiltinId::Checked)
            && let [value, _] = call.args.as_ref()
        {
            ("identity", vec![*value], false)
        } else if head == Some(BuiltinId::Fixed)
            && let [value] = call.args.as_ref()
        {
            ("identity", vec![*value], false)
        } else if let Some((rule, args)) =
            batched_regression::operands(self.module, self.query, node)
        {
            self.batched_regressions.insert(node);
            (rule, args, false)
        } else if let Some((rule, args)) =
            linalg::eigen_projection(self.module, self.query, broadcast_operands)
                .or_else(|| linalg::matexp_projection(self.module, self.query, broadcast_operands))
        {
            (rule, args, false)
        } else if let Some((rule, args, density_law)) = density_args(self.module, self.query, node)
            .or_else(|| {
                transforms::args(self.module, self.query, call, head)
                    .map(|(rule, args)| (rule, args, None))
            })
        {
            law = density_law;
            (rule, args, head == Some(BuiltinId::Broadcast))
        } else if let Some((rule, args)) =
            array_transforms::operands(self.module, self.query, head, &call.args, node)
        {
            (rule, args, false)
        } else if matches!(head, Some(BuiltinId::Logsumexp | BuiltinId::Broadcast))
            && let Some(sum) = weighted_sum::WeightedSum::read(self.module, self.query, node)
        {
            let args = sum.args();
            self.weighted_sums.insert(node, sum);
            ("weighted logsumexp", args, false)
        } else if let Some((rule, arg)) = self.unary_chain(node, head, call, broadcast_operands)? {
            (rule, vec![arg], head == Some(BuiltinId::Broadcast))
        } else if head == Some(BuiltinId::Aggregate)
            && call.named.is_empty()
            && let Some(matrix) = aggregate::row_maximum(self.module, &call.args)
        {
            ("row maximum", vec![matrix], false)
        } else if head == Some(BuiltinId::Aggregate)
            && call.named.is_empty()
            && let Some(contraction) = contract::SumProduct::read(self.module, &call.args)
        {
            ("indexed sum product", contraction.args().to_vec(), false)
        } else if head == Some(BuiltinId::Get)
            && let Some(args) = vector_scan::operands(self.module, &self.query.inputs, node)
        {
            (vector_scan::OP, args.to_vec(), false)
        } else if head == Some(BuiltinId::Scan)
            && let Some(args) = companion_scan::operands(self.module, &self.query.inputs, node)
        {
            (companion_scan::OP, args.to_vec(), false)
        } else if head == Some(BuiltinId::Scan)
            && let Some(args) = probability_scan::args(self.module, &self.query.inputs, &call.args)
        {
            ("probability scan", args.to_vec(), false)
        } else if head == Some(BuiltinId::Scan)
            && let Some(args) = affine_scan::args(self.module, &self.query.inputs, &call.args)
        {
            ("affine scan", args.to_vec(), false)
        } else if head == Some(BuiltinId::Scan)
            && let Some(scan) = scan::Scan::read(self.module, &self.query.inputs, node)
        {
            // The general relation, after every family rule.
            (scan::OP, scan.args(), false)
        } else if let Some(matrix) = callbacks::packed_rows(self.module, node) {
            ("pack matrix rows", vec![matrix], false)
        } else if let Some(args) = callbacks::packed_vectors(self.module, node) {
            ("pack vector cells", args.to_vec(), false)
        } else if head == Some(BuiltinId::Broadcast)
            && let Some(shape) = tensor::real_shape(self.module, node)
            && !shape.is_empty()
            && call.named.is_empty()
            && let Some((&function, args)) = call.args.split_first()
            && let Some((body, formals)) =
                recurrence::callback(self.module, &self.query.inputs, function)
            && formals.len() == args.len()
            && recurrence::captured_inputs(self.module, &self.query.inputs, body).is_empty()
        {
            self.batched_regressions.insert(node);
            (batched_regression::CALLBACK, args.to_vec(), false)
        } else if let Some((head, args)) = positional_broadcast
            .filter(|(key, _, _)| !structural(key))
            .map(|(key, _, args)| (key, args))
        {
            (head, args.to_vec(), true)
        } else if let Some((head, args)) = positional_broadcast
            .filter(|(key, _, _)| linalg::structural(key))
            .map(|(key, _, args)| (key, args))
        {
            (head, args.to_vec(), true)
        } else if op == "solve_triangular" && call.args.len() == 4 {
            (op, call.args[..2].to_vec(), false)
        } else if matches!(call.head, CallHead::User(_)) && op != "user call" {
            (op, call.args.to_vec(), false)
        } else if matches!(head, Some(BuiltinId::Rowstack | BuiltinId::Colstack))
            && let [container] = call.args.as_ref()
            && let Key::Node(container) = self.query.key(self.module, *container)?
            && let Some(vector) = graph::expect_call(self.module, container, BuiltinId::Vector)
            && vector.named.is_empty()
        {
            let rule = if head == Some(BuiltinId::Rowstack) {
                "stack rows"
            } else {
                "stack columns"
            };
            (rule, vector.args.to_vec(), false)
        } else if head == Some(BuiltinId::Record) && !call.args.is_empty() && call.named.is_empty()
        {
            ("record from table", call.args.to_vec(), false)
        } else if head == Some(BuiltinId::Table) && !call.args.is_empty() && call.named.is_empty() {
            ("table from record", call.args.to_vec(), false)
        } else if head == Some(BuiltinId::Mul)
            && let Some((rule, args)) = self.vector_product(&call.args)?
        {
            (rule, args.to_vec(), false)
        } else if head == Some(BuiltinId::Mul) && tensor::matmul(self.module, &call.args) {
            ("matrix product", call.args.to_vec(), false)
        } else {
            (op, self.module.node(node).children(), false)
        };
        let operator = if broadcast {
            positional_broadcast.and_then(|(key, id, _)| if key == op { id } else { None })
        } else if op == head_op {
            head
        } else {
            None
        };
        let chosen = op;
        let op = match (op, args.as_slice()) {
            ("complex scaled Bessel I", [v, z])
                if bessel_range(self.module, *v, 0.0, 16.0)
                    && (bessel_range(self.module, *z, 0.125, 4.0)
                        || bessel_range(self.module, *z, -4.0, -0.125)) =>
            {
                "complex bounded scaled Bessel I"
            }
            ("log_bessel_i", [v, z])
                if bessel_range(self.module, *v, 0.0, 16.0)
                    && bessel_range(self.module, *z, 0.125, 4.0) =>
            {
                "bounded log Bessel I"
            }
            ("bessel_k_scaled" | "log_bessel_k", [v, z])
                if bessel_range(self.module, *v, -16.0, 16.0)
                    && bessel_range(self.module, *z, 0.125, 64.0) =>
            {
                match op {
                    "bessel_k_scaled" => "bounded scaled Bessel K",
                    _ => "bounded log Bessel K",
                }
            }
            _ => op,
        };
        let op = math::complex_rule(self.module, node, &args, op).unwrap_or(op);
        let operator = if op == chosen { operator } else { None };
        let mut targets = Vec::with_capacity(args.len());
        for (slot, &arg) in args.iter().enumerate() {
            if (operator == Some(BuiltinId::Ifelse) && slot == 0)
                || (linalg::is_eigen_projection(op) && slot == 1)
                || (linalg::is_matexp_projection(op) && slot == 2)
                || (matches!(
                    operator,
                    Some(BuiltinId::Record | BuiltinId::Table | BuiltinId::Tuple)
                ) && self.module.type_of(arg).is_some_and(record::is_passive))
            {
                targets.push(None);
                continue;
            }
            let target = self.query.key(self.module, arg)?;
            targets.push(Some(target));
        }
        Ok(Prepared::Step(Step {
            node,
            operator,
            law,
            op,
            args,
            targets,
            broadcast,
        }))
    }

    // Recognize a direct unary composition only across an unselected node.
    fn unary_chain(
        &self,
        node: NodeId,
        op: Option<BuiltinId>,
        call: &flatppl_core::Call,
        broadcast: Option<(Option<BuiltinId>, &[NodeId])>,
    ) -> Result<Option<(&'static str, NodeId)>, Error> {
        let (outer, value) = match (op, call.args.as_ref(), broadcast) {
            (Some(op), [value], _) if call.named.is_empty() => (op, *value),
            (_, _, Some((Some(op), [value]))) => (op, *value),
            _ => return Ok(None),
        };
        if !matches!(outer, BuiltinId::Real | BuiltinId::Log) {
            return Ok(None);
        }
        let Key::Node(value) = self.query.key(self.module, value)? else {
            return Ok(None);
        };
        let Some((op, args, _)) = pointwise_call(self.module, value) else {
            return Ok(None);
        };
        let (rule, arg) = match (outer, op, args) {
            (BuiltinId::Real, BuiltinId::Floor | BuiltinId::Ceil, &[x]) => {
                ("real floor or ceil", x)
            }
            (BuiltinId::Real, BuiltinId::Round, &[x]) => ("real round", x),
            (BuiltinId::Log, BuiltinId::Exp, &[x]) => ("identity", x),
            (BuiltinId::Log, BuiltinId::Invlogit, &[x]) => ("log invlogit", x),
            (BuiltinId::Log, BuiltinId::Sub, &[one, p])
                if matches!(
                    self.module.node(one),
                    Node::Lit(Scalar::Real(1.0) | Scalar::Int(1))
                ) && let Key::Node(p) = self.query.key(self.module, p)?
                    && let Some((BuiltinId::Invlogit, &[x], _)) =
                        pointwise_call(self.module, p) =>
            {
                ("log complement invlogit", x)
            }
            _ => return Ok(None),
        };
        let Some(shape) = tensor::real_shape(self.module, arg) else {
            return Ok(None);
        };
        Ok((tensor::real_shape(self.module, node) == Some(shape)).then_some((rule, arg)))
    }
}

enum Dependency<'a> {
    Enter(Key),
    Finish(Step<'a>),
}

enum Prepared<'a> {
    Known(bool),
    Step(Step<'a>),
}

fn special_op(module: &Module, callee: NodeId) -> Option<&'static str> {
    use flatppl_core::member::members::{ExtLinearAlgebra as La, SpecialFunctions as Sf};
    Some(match flatppl_core::graph::callee_member(module, callee)? {
        MemberId::ExtLinearAlgebra(member) => match member {
            La::Matexp => "matrix exponential",
            La::Kron => "kron",
            La::SolveTriangular => "solve_triangular",
            La::CholeskySolve => "cholesky_solve",
            La::LuSolve => "lu_solve",
            La::Lu => "lu",
            La::Eigh => "eigh",
            La::Eigvalsh => "eigvalsh",
            La::Eigmax => "eigmax",
            La::Eigmin => "eigmin",
            La::Svd => "real svd",
            La::Cond => "real condition number",
            La::Pinv => "real pseudoinverse",
            La::Lstsq => "real least squares",
            La::Eigen | La::Rank => return None,
        },
        MemberId::SpecialFunctions(member) => match member {
            Sf::BesselJ => "complex Bessel J",
            Sf::BesselI => "complex Bessel I",
            Sf::BesselIScaled => "complex scaled Bessel I",
            _ => member.name(),
        },
        _ => return None,
    })
}

fn bessel_range(module: &Module, node: NodeId, lower: f64, upper: f64) -> bool {
    use flatppl_core::ValueSet;
    match module.node(graph::resolve_ref(module, node).0) {
        Node::Lit(Scalar::Real(value)) => return (lower..=upper).contains(value),
        Node::Lit(Scalar::Int(value)) => return (lower..=upper).contains(&(*value as f64)),
        _ => {}
    }
    let mut set = module.valueset_of(node);
    while let Some(ValueSet::CartPow(elem, _)) = set {
        set = Some(elem.as_ref());
    }
    match set {
        Some(ValueSet::Interval(lo, hi)) => lower <= *lo && *lo <= *hi && *hi <= upper,
        Some(ValueSet::UnitInterval) => lower <= 0.0 && 1.0 <= upper,
        _ => false,
    }
}

fn density_args(
    module: &Module,
    query: &Boundary,
    node: NodeId,
) -> Option<(&'static str, Vec<NodeId>, Option<CatalogueId>)> {
    let named = |id, op: BuiltinId| module.const_ref(id) == Some(ConstRef::Builtin(op));
    let mapped = callbacks::density_operands(module, node);
    let (tag, params, observation, batched) = if let Some(operands) = mapped.as_ref() {
        (operands.tag, None, operands.observation, true)
    } else if let Some(call) = graph::expect_call(module, node, BuiltinId::BuiltinLogdensityof) {
        let &[tag, params, observation] = call.args.as_ref() else {
            return None;
        };
        (tag, Some(params), observation, false)
    } else {
        let call = graph::expect_call(module, node, BuiltinId::Broadcast)?;
        let &[head, tag, params, observation] = call.args.as_ref() else {
            return None;
        };
        if !call.named.is_empty() || !named(head, BuiltinId::BuiltinLogdensityof) {
            return None;
        }
        (tag, Some(params), observation, true)
    };
    let tag = CatalogueId::of_const(module.const_ref(tag)?)?;
    let (rule, fields): (&str, &[&str]) = match tag {
        CatalogueId::Base(BuiltinId::Dist(DistId::Normal)) => {
            ("Normal log density", &["mu", "sigma"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::GeneralizedNormal)) => {
            ("GeneralizedNormal log density", &["mean", "alpha", "beta"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::VonMises)) => {
            ("VonMises log density", &["mu", "kappa"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::ChiSquared)) => {
            ("ChiSquared log density", &["k"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Pareto)) => {
            ("Pareto log density", &["shape", "scale"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Rayleigh)) => {
            ("Rayleigh log density", &["scale"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Weibull)) => {
            ("Weibull log density", &["shape", "scale"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Geometric)) => ("Geometric log density", &["p"]),
        CatalogueId::Member(MemberId::ParticlePhysics(ParticlePhysics::Voigtian)) => {
            ("Voigtian log density", &["mean", "width", "sigma"])
        }
        CatalogueId::Member(MemberId::ParticlePhysics(ParticlePhysics::Landau)) => {
            ("Landau log density", &["loc", "scale"])
        }
        CatalogueId::Member(MemberId::ParticlePhysics(ParticlePhysics::Argus)) => {
            ("Argus log density", &["resonance", "slope", "power"])
        }
        CatalogueId::Member(MemberId::ParticlePhysics(ParticlePhysics::CrystalBall)) => {
            ("CrystalBall log density", &["m0", "sigma", "alpha", "n"])
        }
        CatalogueId::Member(MemberId::ParticlePhysics(ParticlePhysics::DoubleSidedCrystalBall)) => {
            (
                "DoubleSidedCrystalBall log density",
                &["m0", "sigmaL", "sigmaR", "alphaL", "alphaR", "nL", "nR"],
            )
        }
        CatalogueId::Member(MemberId::ParticlePhysics(
            ParticlePhysics::RelativisticBreitWigner,
        )) => ("RelativisticBreitWigner log density", &["mean", "width"]),
        CatalogueId::Member(MemberId::ParticlePhysics(ParticlePhysics::BifurcatedNormal)) => (
            "BifurcatedNormal log density",
            &["mean", "sigmaL", "sigmaR"],
        ),
        CatalogueId::Member(MemberId::ParticlePhysics(ParticlePhysics::ContinuedPoisson)) => {
            ("ContinuedPoisson log density", &["rate"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Categorical)) if batched => {
            ("iid Categorical log density", &["p"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Categorical0)) if batched => {
            ("iid Categorical0 log density", &["p"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Categorical)) => {
            ("Categorical log density", &["p"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Categorical0)) => {
            ("Categorical0 log density", &["p"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Cauchy)) => {
            ("Cauchy log density", &["location", "scale"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::LogNormal)) => {
            ("LogNormal log density", &["mu", "sigma"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Exponential)) => {
            ("Exponential log density", &["rate"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Beta)) => {
            ("Beta log density", &["alpha", "beta"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::StudentT)) => ("StudentT log density", &["nu"]),
        CatalogueId::Base(BuiltinId::Dist(DistId::Logistic)) => {
            ("Logistic log density", &["mu", "s"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Laplace)) => {
            ("Laplace log density", &["location", "scale"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Gamma)) => {
            ("Gamma log density", &["shape", "rate"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::InverseGamma)) => {
            ("InverseGamma log density", &["shape", "scale"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Bernoulli)) => ("Bernoulli log density", &["p"]),
        CatalogueId::Base(BuiltinId::Dist(DistId::Binomial)) => {
            ("Binomial log density", &["n", "p"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::NegativeBinomial)) => {
            ("NegativeBinomial log density", &["alpha", "beta"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::NegativeBinomial2)) => {
            ("NegativeBinomial2 log density", &["mu", "psi"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Poisson)) => ("Poisson log density", &["rate"]),
        CatalogueId::Base(BuiltinId::Dist(DistId::Dirichlet)) if batched => {
            ("iid Dirichlet log density", &["alpha"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Dirichlet)) => {
            ("Dirichlet log density", &["alpha"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::MvNormal)) if !batched => {
            ("MvNormal log density", &["mu", "cov"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Wishart)) if !batched => {
            ("Wishart log density", &["nu", "scale"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::LKJ)) if !batched => {
            ("LKJ log density", &["n", "eta"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::LKJCholesky)) if !batched => {
            ("LKJCholesky log density", &["n", "eta"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::InverseWishart)) if !batched => {
            ("InverseWishart log density", &["nu", "scale"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Multinomial)) if !batched => {
            ("Multinomial log density", &["n", "p"])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::Uniform)) => {
            ("Uniform log density", &["support"])
        }
        tag if !batched => batched_regression::rule(tag)?,
        _ => return None,
    };
    let with_law = |(found, args): (&'static str, Vec<NodeId>)| {
        // ContinuedPoisson keeps its real support in log-rate coordinates.
        let law = ((found == rule || found == "ContinuedPoisson log-rate log density")
            && !matches!(tag, CatalogueId::Member(MemberId::Regression(_))))
        .then_some(tag);
        (found, args, law)
    };
    if let Some(operands) = mapped {
        let mut args = fields
            .iter()
            .map(|&name| {
                operands
                    .fields
                    .iter()
                    .find_map(|&(label, value)| (module.resolve(label) == name).then_some(value))
            })
            .collect::<Option<Vec<_>>>()?;
        if let Some(stable) = linked_density_args(module, query, rule, &args, observation) {
            return Some(with_law(stable));
        }
        if rule == "iid Dirichlet log density" {
            return iid_dirichlet_args(module, query, node, args[0], observation).map(with_law);
        }
        args.push(observation);
        return Some(with_law((rule, args)));
    }
    let Key::Node(params) = query.key(module, params?).ok()? else {
        return None;
    };
    let record = if batched {
        let call = graph::expect_call(module, params, BuiltinId::Broadcast)?;
        let [head] = call.args.as_ref() else {
            return None;
        };
        if !named(*head, BuiltinId::Record) {
            return None;
        }
        call
    } else {
        graph::expect_call(module, params, BuiltinId::Record)?
    };
    let field = |name| {
        record
            .named
            .iter()
            .find(|arg| module.resolve(arg.name) == name)
            .map(|arg| arg.value)
    };
    let mut args = fields
        .iter()
        .map(|&name| field(name))
        .collect::<Option<Vec<_>>>()?;
    if let Some(stable) = linked_density_args(module, query, rule, &args, observation) {
        return Some(with_law(stable));
    }
    if rule == "iid Dirichlet log density" {
        return iid_dirichlet_args(module, query, node, args[0], observation).map(with_law);
    }
    if rule == "Uniform log density"
        && let Some([lo, hi]) = uniform_interval(module, query, args[0], batched)
    {
        return Some(with_law((
            "Uniform interval log density",
            vec![lo, hi, observation],
        )));
    }
    // A singleton wrapper around a probability vector shares it across all observations.
    // The inverse pass scatters the observation cotangents into that one vector.
    if matches!(
        rule,
        "iid Categorical log density" | "iid Categorical0 log density"
    ) {
        if !matches!(tensor::numeric_shape(module, observation), Some([_])) {
            return None;
        }
        if let Ok(Key::Node(wrapped)) = query.key(module, args[0])
            && let Some(call) = graph::expect_call(module, wrapped, BuiltinId::Vector)
            && let &[probabilities] = call.args.as_ref()
            && matches!(tensor::real_shape(module, probabilities), Some([_]))
        {
            args[0] = probabilities;
            if let Some(stable) = linked_density_args(module, query, rule, &args, observation) {
                return Some(with_law(stable));
            }
        } else if matches!(tensor::real_shape(module, args[0]), Some([_, _]))
            || tensor::nested_vector(module, args[0]).is_some()
        {
            let rule = if rule == "iid Categorical log density" {
                "rowwise Categorical log density"
            } else {
                "rowwise Categorical0 log density"
            };
            if let Some(stable) = linked_density_args(module, query, rule, &args, observation) {
                return Some(with_law(stable));
            }
            args.push(observation);
            return Some(with_law((rule, args)));
        } else {
            return None;
        }
    }
    args.push(observation);
    Some(with_law((rule, args)))
}

fn pointwise_call(module: &Module, id: NodeId) -> Option<(BuiltinId, &[NodeId], bool)> {
    let Node::Call(call) = module.node(id) else {
        return None;
    };
    if call.inputs.is_some() || !call.named.is_empty() {
        return None;
    }
    match (call.head, call.args.as_ref()) {
        (CallHead::Builtin(BuiltinId::Broadcast), [f, args @ ..]) => {
            let ConstRef::Builtin(op) = module.const_ref(*f)? else {
                return None;
            };
            Some((op, args, true))
        }
        (CallHead::Builtin(op), args) => Some((op, args, false)),
        _ => None,
    }
}

fn linked_density_args(
    module: &Module,
    query: &Boundary,
    rule: &str,
    args: &[NodeId],
    observation: NodeId,
) -> Option<(&'static str, Vec<NodeId>)> {
    let (rule, link) = match rule {
        "Bernoulli log density" => ("Bernoulli logit log density", BuiltinId::Invlogit),
        "Binomial log density" => ("Binomial logit log density", BuiltinId::Invlogit),
        "Poisson log density" => ("Poisson log-rate log density", BuiltinId::Exp),
        "ContinuedPoisson log density" => ("ContinuedPoisson log-rate log density", BuiltinId::Exp),
        "Categorical log density" => ("Categorical logit log density", BuiltinId::Softmax),
        "Categorical0 log density" => ("Categorical0 logit log density", BuiltinId::Softmax),
        "iid Categorical log density" => ("iid Categorical logit log density", BuiltinId::Softmax),
        "iid Categorical0 log density" => {
            ("iid Categorical0 logit log density", BuiltinId::Softmax)
        }
        "rowwise Categorical log density" => {
            ("rowwise Categorical logit log density", BuiltinId::Softmax)
        }
        "rowwise Categorical0 log density" => {
            ("rowwise Categorical0 logit log density", BuiltinId::Softmax)
        }
        "Multinomial log density" => ("Multinomial logit log density", BuiltinId::Softmax),
        _ => return None,
    };
    // A selected probability or rate remains an independent variable.
    let (&parameter, rest) = args.split_last()?;
    let resolve = |node| match query.key(module, node).ok()? {
        Key::Node(id) => Some(id),
        _ => None,
    };
    let mut parameter = resolve(parameter)?;
    // iid wraps a shared scalar parameter in a one-cell vector.
    if link != BuiltinId::Softmax
        && let Some((BuiltinId::Vector, &[cell], false)) = pointwise_call(module, parameter)
        && matches!(tensor::real_axes(module, cell), Some([]))
    {
        parameter = resolve(cell)?;
    }
    let (op, &[eta], mapped) = pointwise_call(module, parameter)? else {
        return None;
    };
    if op != link || (op == BuiltinId::Softmax && mapped != rule.starts_with("rowwise ")) {
        return None;
    }
    let mut operands = rest.to_vec();
    operands.extend([eta, observation]);
    Some((rule, operands))
}

fn iid_dirichlet_args(
    module: &Module,
    query: &Boundary,
    score: NodeId,
    boxed_alpha: NodeId,
    observation: NodeId,
) -> Option<(&'static str, Vec<NodeId>)> {
    let Key::Node(wrapper) = query.key(module, boxed_alpha).ok()? else {
        return None;
    };
    let wrapper = graph::expect_call(module, wrapper, BuiltinId::Vector)?;
    let &[alpha] = wrapper.args.as_ref() else {
        return None;
    };
    if !wrapper.named.is_empty() {
        return None;
    }
    let [Dim::Static(cols)] = *tensor::real_shape(module, alpha)? else {
        return None;
    };
    let (rows, event_cols) = match tensor::real_shape(module, observation) {
        Some([Dim::Static(rows), Dim::Static(event_cols)]) => (*rows, *event_cols),
        _ => tensor::nested_vector(module, observation)?,
    };
    (cols == event_cols && tensor::real_shape(module, score) == Some(&[Dim::Static(rows)]))
        .then_some(("iid Dirichlet log density", vec![alpha, observation]))
}

fn uniform_interval(
    module: &Module,
    query: &Boundary,
    set: NodeId,
    batched: bool,
) -> Option<[NodeId; 2]> {
    let Key::Node(set) = query.key(module, set).ok()? else {
        return None;
    };
    let set = if batched {
        let &[set] = graph::expect_call(module, set, BuiltinId::Vector)?
            .args
            .as_ref()
        else {
            return None;
        };
        let Key::Node(set) = query.key(module, set).ok()? else {
            return None;
        };
        set
    } else {
        set
    };
    graph::expect_call(module, set, BuiltinId::Interval)?
        .args
        .as_ref()
        .try_into()
        .ok()
}

struct Step<'a> {
    node: NodeId,
    op: &'a str,
    /// The built-in whose own rule `op` applies: the call's head, or the operator of
    /// a positional broadcast. `None` for a composite rule.
    operator: Option<BuiltinId>,
    /// The distribution whose own log density `op` is, if it is one.
    law: Option<CatalogueId>,
    args: Vec<NodeId>,
    targets: Vec<Option<Key>>,
    broadcast: bool,
}

fn multivariate_density(op: &str) -> bool {
    matches!(
        op,
        "Dirichlet log density"
            | "MvNormal log density"
            | "Wishart log density"
            | "LKJ log density"
            | "LKJCholesky log density"
            | "InverseWishart log density"
            | "Multinomial log density"
            | "Multinomial logit log density"
            | "Categorical log density"
            | "Categorical0 log density"
            | "Categorical logit log density"
            | "Categorical0 logit log density"
    ) || op.ends_with(" GLM log density")
}

fn structural(op: &str) -> bool {
    matches!(
        op,
        batched_regression::CALLBACK
            | "Uniform log density"
            | "sum"
            | "cumsum"
            | "cumprod"
            | "cummax"
            | "cummin"
            | "reverse"
            | "mean"
            | "logsumexp"
            | "vector"
            | "array"
            | "fill"
            | "cat"
            | "record"
            | "table"
            | "tuple"
            | "record from table"
            | "table from record"
            | "addaxes"
            | "tile"
            | "splitblocks"
            | "joinblocks"
            | "partition"
            | "bandedmat"
            | "blockdiagmat"
            | "blockdiag literal"
            | "selectbins"
            | "filter all"
            | "get"
            | "get0"
            | "scatter"
            | "scatter0"
            | "stack rows"
            | "stack columns"
            | "pack vector cells"
            | "pack matrix rows"
            | "rowstack"
            | "colstack"
            | "matrix product"
            | "scoped aggregate"
            | "affine scan"
            | "probability scan"
            | "row maximum"
            | vector_scan::OP
            | "transpose"
            | "iid Dirichlet log density"
            | "iid Categorical log density"
            | "iid Categorical0 log density"
            | "iid Categorical logit log density"
            | "iid Categorical0 logit log density"
            | "rowwise Categorical log density"
            | "rowwise Categorical0 log density"
            | "rowwise Categorical logit log density"
            | "rowwise Categorical0 logit log density"
    ) || math::structural(op)
        || linalg::structural(op)
        || spectral::structural(op)
        || multivariate_density(op)
}

impl<'a> Step<'a> {
    fn rule_key(&self, mode: Mode, slot: usize) -> rules::RuleKey<'a> {
        let catalog =
            if mode == Mode::Jvp && (structural(self.op) || math::complex_pushforward(self.op)) {
                "Pushforward"
            } else {
                "Pullback"
            };
        (catalog, self.op, self.args.len(), slot)
    }

    fn rule<'r>(
        &self,
        rules: &'r rules::Rules<'a>,
        mode: Mode,
        slot: usize,
    ) -> Result<&'r rules::Template, Error> {
        rules.get(self.rule_key(mode, slot)).ok_or_else(|| {
            if self.op == "complex scaled Bessel I"
                && slot == 0 {
                return Error::new(
                    Some(self.node),
                    "source AD differentiates scaled Bessel I projections with respect to order only with inferred order in [0, 16] and argument in [0.125, 4] or [-4, -0.125]",
                );
            }
            if slot == 0 && matches!(self.op, "bessel_k_scaled" | "log_bessel_k") {
                return Error::new(Some(self.node), "Bessel K order differentiation requires inferred order in [-16, 16] and argument in [0.125, 64]");
            }
            if slot == 0 && self.op == "log_bessel_i" {
                return Error::new(Some(self.node), "log Bessel I order differentiation requires inferred order in [0, 16] and argument in [0.125, 4]");
            }
            if self.op == "Poisson log density" && slot == 1 {
                return Error::new(
                    Some(self.node),
                    "Poisson log density has no real derivative with respect to its discrete observation",
                );
            }
            let name = if mode == Mode::Jvp {
                "JVP rule"
            } else {
                "pullback"
            };
            Error::new(
                Some(self.node),
                format!("no {name} for `{}` operand {}", self.op, slot + 1),
            )
        })
    }

    fn pointwise(&self, module: &Module) -> bool {
        !structural(self.op)
            && tensor::tangent_axes(module, self.node).is_some_and(|shape| !shape.is_empty())
    }

    fn record_access(&self, module: &Module) -> Option<Vec<Symbol>> {
        if matches!(self.operator, Some(BuiltinId::Get | BuiltinId::Get0)) {
            record::access_path(module, &self.args)
        } else {
            None
        }
    }

    fn check_types(&self, module: &Module) -> Result<(), Error> {
        if array_transforms::valid(module, self) {
            return Ok(());
        }
        // Only `values` is differentiable. Size and selectors are integers or keywords.
        if matches!(
            self.operator,
            Some(BuiltinId::Scatter | BuiltinId::Scatter0)
        ) {
            return if tensor::tangent_axes(module, self.node).is_some_and(tensor::fixed)
                && self.args.first().is_some_and(|&values| {
                    tensor::numeric_shape(module, values).is_some()
                        || tensor::complex_axes(module, values).is_some_and(tensor::fixed)
                }) {
                Ok(())
            } else {
                Err(Error::new(
                    Some(self.node),
                    "`scatter` pullback requires a fixed-shape real or complex result",
                ))
            };
        }

        if self.operator == Some(BuiltinId::Vector)
            && module
                .type_of(self.node)
                .is_some_and(|ty| tensor::vector_of_arrays(ty).is_some())
            && self
                .args
                .iter()
                .all(|&arg| tensor::real_shape(module, arg).is_some())
        {
            return Ok(());
        }

        if linalg::structural(self.op) {
            return linalg::check_types(module, self);
        }
        if spectral::structural(self.op) {
            return if spectral::valid_types(module, self) {
                Ok(())
            } else {
                Err(Error::new(
                    Some(self.node),
                    "spectral products require a nonempty fixed-shape real matrix",
                ))
            };
        }

        if matches!(
            self.op,
            "record" | "table" | "tuple" | "record from table" | "table from record"
        ) && !self.broadcast
            && module
                .type_of(self.node)
                .is_some_and(record::is_differentiable)
            && self.args.iter().all(|&arg| {
                module.type_of(arg).is_some_and(|ty| {
                    record::is_differentiable(ty)
                        || (matches!(
                            self.operator,
                            Some(BuiltinId::Record | BuiltinId::Table | BuiltinId::Tuple)
                        ) && record::is_passive(ty))
                })
            })
        {
            return Ok(());
        }
        if matches!(self.operator, Some(BuiltinId::Get | BuiltinId::Get0))
            && tensor::full_array_cell_access(module, &self.args)
        {
            return Ok(());
        }
        let nested_vector = |node| tensor::nested_vector(module, node).is_some();
        if matches!(self.operator, Some(BuiltinId::Get | BuiltinId::Get0))
            && let [input, selector] = *self.args.as_slice()
            && module
                .type_of(input)
                .is_some_and(|ty| tensor::vector_of_arrays(ty).is_some())
            && tensor::index_axes(module, selector).is_some_and(|rank| rank <= 1)
        {
            return Ok(());
        }
        let product_access = self.record_access(module).is_some()
            || (matches!(self.operator, Some(BuiltinId::Get | BuiltinId::Get0))
                && (record::is_access(module, &self.args)
                    || tuple::access(
                        module,
                        &self.args,
                        i64::from(self.operator == Some(BuiltinId::Get)),
                    )));
        if self.op == "complex det" && math::cofactor_shape(module, self.args[0])
            || self.op == "complex prod"
                && matches!(
                    tensor::complex_axes(module, self.args[0]),
                    Some([Dim::Static(_)])
                )
        {
            return Ok(());
        }
        // The planner has already checked the operand ranks for contractions.
        if matches!(
            self.op,
            "complex adjoint product" | "complex inner product" | "complex matrix product"
        ) || matches!(self.op, "adjoint" | "transpose")
            && matches!(tensor::complex_axes(module, self.node), Some([_, _]))
        {
            return Ok(());
        }
        if math::complex_rule_name(self.op) {
            // Undotted array multiplication contracts axes. Only scalar
            // scaling shares the pointwise rule with a dotted product.
            let elementwise = self.broadcast
                || matches!(
                    self.op,
                    "complex identity" | "complex add" | "complex sub" | "complex neg"
                )
                || (self.op == "complex mul"
                    && self
                        .args
                        .iter()
                        .any(|&a| math::scalar_arithmetic(module, a)))
                || (self.op == "complex divide" && math::scalar_arithmetic(module, self.args[1]));
            let arithmetic = |node| {
                if elementwise {
                    tensor::numeric_axes(module, node).is_some()
                        || tensor::complex_axes(module, node).is_some()
                } else {
                    math::scalar_arithmetic(module, node)
                }
            };
            if arithmetic(self.node) && self.args.iter().copied().all(arithmetic) {
                return Ok(());
            }
            return Err(Error::new(
                Some(self.node),
                "complex pullbacks require scalar or broadcast arithmetic",
            ));
        }
        if tensor::complex_axes(module, self.node).is_some_and(tensor::fixed)
            && matches!(
                self.op,
                "vector" | "stack rows" | "stack columns" | "ifelse" | "diag" | "diagmat"
            )
        {
            return Ok(());
        }
        if matches!(self.op, "sum" | "mean")
            && let [input] = *self.args
            && tensor::complex_axes(module, input).is_some_and(|axes| !axes.is_empty())
            && math::scalar_complex(module, self.node)
        {
            return Ok(());
        }
        // These rules preserve the primal axes or contract them at runtime.
        // Keep the fixed-shape gate for rules that build static selectors.
        let runtime_axes = self.pointwise(module) || matches!(self.op, "sum" | "matrix product");
        let output_shape = if runtime_axes {
            tensor::real_axes
        } else {
            tensor::real_shape
        };
        let input_shape = if runtime_axes {
            tensor::numeric_axes
        } else {
            tensor::numeric_shape
        };
        let complex_get = matches!(self.operator, Some(BuiltinId::Get | BuiltinId::Get0))
            && tensor::complex_axes(module, self.node).is_some_and(tensor::fixed);
        let have_shapes = (complex_get
            || output_shape(module, self.node).is_some()
            || matches!(
                self.op,
                "vector" | "cat" | "get" | "get0" | "pack vector cells" | "pack matrix rows"
            ) && nested_vector(self.node)
            || product_access
                && module
                    .type_of(self.node)
                    .is_some_and(record::is_differentiable))
            && self.args.iter().enumerate().all(|(slot, &arg)| {
                if product_access {
                    return true;
                }
                if self.operator == Some(BuiltinId::Ifelse) && slot == 0 {
                    tensor::boolean_shape(module, arg)
                } else if matches!(self.operator, Some(BuiltinId::Get | BuiltinId::Get0))
                    && slot > 0
                {
                    let axes = tensor::index_axes(module, arg);
                    if nested_vector(self.args[0]) {
                        self.args.len() == 2 && axes.is_some_and(|rank| rank <= 1)
                    } else {
                        axes.is_some()
                    }
                } else {
                    input_shape(module, arg).is_some()
                        || complex_get
                            && slot == 0
                            && tensor::complex_axes(module, arg).is_some_and(tensor::fixed)
                        || matches!(
                            self.op,
                            "rowstack"
                                | "colstack"
                                | "get"
                                | "get0"
                                | "rowwise Categorical log density"
                                | "rowwise Categorical0 log density"
                                | "rowwise Categorical logit log density"
                                | "rowwise Categorical0 logit log density"
                        ) && slot == 0
                            && nested_vector(arg)
                        || self.op == "iid Dirichlet log density" && slot == 1 && nested_vector(arg)
                        || self.operator == Some(BuiltinId::Cat) && nested_vector(arg)
                        || self.op == "Uniform log density" && slot == 0
                        || matches!(
                            (self.op, slot),
                            ("Bernoulli log density" | "Bernoulli logit log density", 1)
                                | ("Bernoulli GLM log density", 3)
                        ) && tensor::boolean_shape(module, arg)
                }
            });
        if !have_shapes {
            return Err(Error::new(
                Some(self.node),
                format!(
                    "`{}` pullback requires real scalars or fixed-shape arrays",
                    self.op
                ),
            ));
        }
        if matches!(self.op, "stack rows" | "stack columns")
            && (!matches!(tensor::real_shape(module, self.node), Some([_, _]))
                || self
                    .args
                    .iter()
                    .any(|&arg| !matches!(tensor::numeric_shape(module, arg), Some([_]))))
        {
            return Err(Error::new(
                Some(self.node),
                "stack pullback requires equal-length vectors",
            ));
        }
        if matches!(
            self.operator,
            Some(BuiltinId::Cumsum | BuiltinId::Cummax | BuiltinId::Cummin | BuiltinId::Reverse)
        ) && !matches!(tensor::real_shape(module, self.node), Some([_]))
        {
            return Err(Error::new(
                Some(self.node),
                "cumulative and reverse pullbacks require a fixed-length real vector",
            ));
        }
        if self.operator == Some(BuiltinId::Prod)
            && !matches!(tensor::real_shape(module, self.args[0]), Some([_]))
        {
            return Err(Error::new(
                Some(self.node),
                "product pullback requires a real vector",
            ));
        }
        if matches!(self.operator, Some(BuiltinId::Var | BuiltinId::Std))
            && math::sample_degrees(module, self.args[0]).is_none()
        {
            return Err(Error::new(
                Some(self.node),
                "sample moment pullback requires at least two real cells",
            ));
        }
        if self.op == "matrix exponential" && math::matrix_exp_size(module, self.args[0]).is_none()
        {
            return Err(Error::new(
                Some(self.node),
                "matrix exponential differentiation requires a fixed real square matrix with supported block dimensions",
            ));
        }
        if self.operator == Some(BuiltinId::Diag)
            && !matches!(tensor::real_shape(module, self.args[0]), Some([_, _]))
        {
            return Err(Error::new(
                Some(self.node),
                "diagonal pullback requires a real matrix",
            ));
        }
        if self.operator == Some(BuiltinId::Det) && !math::cofactor_shape(module, self.args[0]) {
            return Err(Error::new(
                Some(self.node),
                format!(
                    "determinant pullback requires a nonempty real square matrix of size at most {}",
                    math::MAX_COFACTOR_SIZE
                ),
            ));
        }
        if self.operator == Some(BuiltinId::Transpose)
            && !matches!(tensor::real_shape(module, self.node), Some([_, _]))
        {
            return Err(Error::new(
                Some(self.node),
                "transpose pullback requires a matrix",
            ));
        }
        if self.operator == Some(BuiltinId::Mul)
            && !self.broadcast
            && self
                .args
                .iter()
                .all(|&arg| tensor::numeric_shape(module, arg).is_some_and(|s| !s.is_empty()))
        {
            return Err(Error::new(
                Some(self.node),
                "matrix products need a contraction pullback",
            ));
        }
        Ok(())
    }
}

struct Emitter {
    module: Module,
    names: HashMap<NodeId, Symbol>,
    suffix: usize,
    inline: bool,
    numeric_terms: Option<HashMap<rules::NumericCall, NodeId>>,
    numerical_integrals: bool,
    integral_log_weights: HashMap<NodeId, (NodeId, NodeId)>,
    vector_scans: HashMap<NodeId, vector_scan::Prepared>,
    vector_scan_bars: HashMap<NodeId, NodeId>,
    // One reverse recurrence supplies all active arguments of a scan.
    scan_bars: HashMap<(NodeId, NodeId), NodeId>,
    /// Vectors of all rows (or columns) of a matrix that `tensor::unstack` built, so that
    /// stacking them again gives the matrix back (`tensor::restack`).
    unstacked: HashMap<NodeId, (NodeId, bool)>,
    /// Bindings of such vectors that `tensor::restack` folded. Unread ones are dropped.
    folded: HashSet<BindingId>,
    /// Bound primal calls by head and resolved operands, built on first use.
    bound: Option<HashMap<(BuiltinId, Vec<NodeId>), Symbol>>,
    /// Bindings a later product selects. Its derivative must not read them for their expression.
    independent: HashSet<Symbol>,
}

impl Emitter {
    fn new(module: &Module, inputs: &HashSet<BindingId>, output: Option<BindingId>) -> Self {
        let mut names = HashMap::new();
        for (id, binding) in module.bindings() {
            if Some(id) != output && !inputs.contains(&id) {
                names.entry(binding.rhs).or_insert(binding.name);
            }
        }
        Self {
            module: module.clone(),
            names,
            suffix: 0,
            inline: false,
            numeric_terms: None,
            numerical_integrals: false,
            integral_log_weights: HashMap::new(),
            vector_scans: HashMap::new(),
            vector_scan_bars: HashMap::new(),
            scan_bars: HashMap::new(),
            unstacked: HashMap::new(),
            folded: HashSet::new(),
            bound: None,
            independent: HashSet::new(),
        }
    }

    /// The binding of a primal call equal to `op(args)`, so a rule reads the
    /// model's own value instead of computing it again.
    fn bound_call(&mut self, op: BuiltinId, args: &[NodeId]) -> Option<NodeId> {
        let module = &self.module;
        let bound = self.bound.get_or_insert_with(|| {
            let selected = &self.independent;
            let mut bound = HashMap::new();
            for (&rhs, &name) in &self.names {
                if selected.contains(&name) {
                    continue;
                }
                let Node::Call(call) = module.node(rhs) else {
                    continue;
                };
                let Some(head) = call.head.builtin() else {
                    continue;
                };
                if !call.named.is_empty() || call.inputs.is_some() {
                    continue;
                }
                let operands = call
                    .args
                    .iter()
                    .map(|&arg| graph::resolve_ref(module, arg).0)
                    .collect();
                bound
                    .entry((head, operands))
                    .and_modify(|current: &mut Symbol| {
                        if module.resolve(name) < module.resolve(*current) {
                            *current = name;
                        }
                    })
                    .or_insert(name);
            }
            bound
        });
        let operands = args
            .iter()
            .map(|&arg| graph::resolve_ref(module, arg).0)
            .collect();
        let name = *bound.get(&(op, operands))?;
        Some(self.reference(name))
    }

    fn primal(&mut self, id: NodeId) -> NodeId {
        if !matches!(self.module.node(id), Node::Call(_)) {
            return id;
        }
        if let Some(&name) = self.names.get(&id) {
            return self.reference(name);
        }
        if self.inline || tensor::singleton_number(&self.module, id).is_some() {
            return id;
        }
        let id_ref = self.define("_ad_value", id);
        let Node::Ref(reference) = self.module.node(id_ref) else {
            unreachable!()
        };
        self.names.insert(id, reference.name);
        id_ref
    }

    fn scan_bar(
        &mut self,
        step: &Step<'_>,
        bar: NodeId,
        build: impl FnOnce(&mut Self) -> Option<NodeId>,
    ) -> Option<NodeId> {
        let key = (step.node, bar);
        if let Some(&scan) = self.scan_bars.get(&key) {
            return Some(scan);
        }
        let scan = build(self)?;
        let scan = self.name_adjoint("_ad_scan", scan);
        self.scan_bars.insert(key, scan);
        Some(scan)
    }

    fn named_adjoint(&mut self, name: &str, primal: NodeId, terms: &[NodeId]) -> NodeId {
        let sum = tensor::add_terms(self, primal, terms);
        self.name_adjoint(name, sum)
    }

    fn name_adjoint(&mut self, name: &str, value: NodeId) -> NodeId {
        if !self.inline
            && matches!(self.module.node(value), Node::Call(_))
            && !tensor::unit_vector(&self.module, value)
        {
            self.define(name, value)
        } else {
            value
        }
    }

    fn zero_like(&mut self, primal: NodeId) -> Result<NodeId, Error> {
        let zero = real(&mut self.module, 0.0);
        tensor::fill_like(self, zero, primal)
            .ok_or_else(|| Error::new(Some(primal), "cannot construct a shape-matched zero"))
    }

    fn drop_unread_folds(&mut self) {
        let folded = std::mem::take(&mut self.folded);
        if folded.is_empty() {
            return;
        }
        let mut read = HashSet::new();
        for (id, binding) in self.module.bindings() {
            if !folded.contains(&id) {
                self.module.collect_referenced_names(binding.rhs, &mut read);
            }
        }
        let keep = self
            .module
            .bindings()
            .filter_map(|(id, binding)| {
                (!folded.contains(&id) || read.contains(&binding.name)).then_some(id)
            })
            .collect();
        self.module.retain_bindings(&keep);
    }

    fn define(&mut self, base: &str, rhs: NodeId) -> NodeId {
        let mut name = self.module.intern(base);
        while self.module.binding_by_name(name).is_some() {
            self.suffix += 1;
            name = self.module.intern(&format!("{base}_{}", self.suffix));
        }
        self.module.add_binding(Binding {
            name,
            rhs,
            doc: None,
            public: !base.starts_with('_'),
            synthetic: false,
        });
        self.reference(name)
    }

    fn reference(&mut self, name: Symbol) -> NodeId {
        self.module.alloc(Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }))
    }
}

fn real(module: &mut Module, value: f64) -> NodeId {
    module.alloc(Node::Lit(Scalar::Real(value)))
}
