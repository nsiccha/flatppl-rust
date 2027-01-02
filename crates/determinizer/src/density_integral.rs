//! Positive integrals in the compiler's internal IR.
//! Exact rules run first. Ordinary FlatPDL conformance rejects this extension.

use super::*;
use crate::density::builtin_op;
use flatppl_core::BuiltinId;
use flatppl_core::CatalogueId;
use flatppl_core::DistId;
use flatppl_core::graph;
use flatppl_core::member::members;
use flatppl_core::{MemberId, StdModule};

pub(crate) fn stable_interval(m: &Module, measure: NodeId) -> Option<[NodeId; 3]> {
    let (measure, _) = resolve_ref(m, measure);
    let truncate = graph::expect_call(m, measure, BuiltinId::Truncate)?;
    let [base, set] = *truncate.args else {
        return None;
    };
    let (base, _) = resolve_ref(m, base);
    if !matches!(
        builtin_op(m, base),
        Some(
            BuiltinId::Dist(DistId::Normal | DistId::LogNormal | DistId::Logistic)
                | BuiltinId::Dist(DistId::Exponential)
                | BuiltinId::Dist(DistId::Weibull)
        )
    ) {
        return None;
    }
    let (set, _) = resolve_ref(m, set);
    let [lo, hi] = *graph::expect_call(m, set, BuiltinId::Interval)?.args else {
        return None;
    };
    Some([base, lo, hi])
}

pub(crate) fn log_stable_interval_query(m: &Module, node: NodeId) -> Option<[NodeId; 3]> {
    let [mass] = *graph::expect_call(m, node, BuiltinId::Log)?.args else {
        return None;
    };
    let [measure] = *graph::expect_call(m, mass, BuiltinId::Totalmass)?.args else {
        return None;
    };
    stable_interval(m, measure)
}

fn point(m: &mut Module) -> NodeId {
    let token = m.alloc(Node::Lit(Scalar::Int(m.node_count() as i64)));
    let point = graph::call(m, BuiltinId::IntegrationPoint, &[token]);
    m.set_type(point, Type::Scalar(ScalarType::Real));
    m.set_phase(point, flatppl_core::Phase::Fixed);
    point
}

/// Sum or integrate one named scalar latent shared by a conditional measure.
pub(super) fn marginal(
    m: &mut Module,
    measure: NodeId,
    value: NodeId,
) -> Option<Result<NodeId, RefuseError>> {
    let ancestors = measure_stochastic_ancestors(m, measure, &[]);
    marginal_with_ancestors(m, measure, value, &ancestors)
}

/// Score all fields conditionally before integrating their shared ancestor.
pub(super) fn record_marginal(
    m: &mut Module,
    record: NodeId,
    value: NodeId,
) -> Option<Result<NodeId, RefuseError>> {
    let fields = graph::expect_call(m, record, BuiltinId::Record)?
        .named
        .iter()
        .map(|field| resolve_component_draw(m, field.value))
        .collect::<Option<Vec<_>>>()?;
    let siblings = fields.iter().map(|field| field.3).collect::<Vec<_>>();
    let ancestors = fields
        .iter()
        .flat_map(|&(measure, _, transform, _)| {
            std::iter::once(measure)
                .chain(transform)
                .flat_map(|node| measure_stochastic_ancestors(m, node, &siblings))
        })
        .collect::<Vec<_>>();
    marginal_with_ancestors(m, record, value, &ancestors)
}

fn marginal_with_ancestors(
    m: &mut Module,
    measure: NodeId,
    value: NodeId,
    ancestors: &[StochasticAncestor],
) -> Option<Result<NodeId, RefuseError>> {
    let (name, prior) = sole_named_ancestor(ancestors)?;
    expectation(m, prior, &mut |m, coordinate| {
        let bound = [(
            Ref {
                ns: RefNs::SelfMod,
                name,
            },
            coordinate,
        )];
        refuse_boundary_named_query_point(m, value, &bound)?;
        m.push_conditioned_inputs(&[name]);
        let conditional = lower_measure_density(m, measure, value);
        m.pop_conditioned_inputs(1);
        Ok(crate::kernel::substitute_admitted(
            m,
            conditional?,
            &bound,
            crate::kernel::Substitute::All,
            true,
        ))
    })
}

/// The explicit single-step form uses the same scalar expectation as lawof.
pub(crate) fn kernel_marginal(
    m: &mut Module,
    prior: NodeId,
    kernel_node: NodeId,
    kernel: &crate::kernel::Kernel,
    value: NodeId,
) -> Option<Result<NodeId, RefuseError>> {
    expectation(m, prior, &mut |m, coordinate| {
        kernel_conditional(m, kernel_node, kernel, coordinate, value)
    })
}

/// Apply one latent value without changing query points or captured draws.
pub(crate) fn kernel_conditional(
    m: &mut Module,
    kernel_node: NodeId,
    kernel: &crate::kernel::Kernel,
    coordinate: NodeId,
    value: NodeId,
) -> Result<NodeId, RefuseError> {
    let absorbed = crate::kernel::resolve_kernel(m, kernel_node).is_some();
    let bound = [(kernel.inputs[0].1, coordinate)];
    refuse_boundary_named_query_point(m, value, &bound)?;
    let mut body = crate::kernel::substitute_admitted(
        m,
        kernel.body,
        &bound,
        crate::kernel::Substitute::LocalOnly,
        absorbed,
    );
    // kernelof includes lawof. functionof may capture an ambient draw instead.
    if absorbed {
        body = graph::call(m, BuiltinId::Lawof, &[body]);
    }
    let names: Vec<_> = bound
        .iter()
        .filter(|(r, _)| r.ns == RefNs::SelfMod)
        .map(|(r, _)| r.name)
        .collect();
    m.push_conditioned_inputs(&names);
    let conditional = lower_measure_density(m, body, value);
    m.pop_conditioned_inputs(names.len());
    Ok(crate::kernel::substitute_admitted(
        m,
        conditional?,
        &bound,
        crate::kernel::Substitute::All,
        absorbed,
    ))
}

fn expectation(
    m: &mut Module,
    prior: NodeId,
    conditional: &mut dyn FnMut(&mut Module, NodeId) -> Result<NodeId, RefuseError>,
) -> Option<Result<NodeId, RefuseError>> {
    if measure_reaches_draw(m, prior, &[]) {
        return None;
    }
    let (resolved, _) = resolve_ref_chain(m, prior);
    if let Some(call) = graph::expect_call(m, resolved, BuiltinId::Superpose) {
        let components = call.args.to_vec();
        let mut terms = Vec::with_capacity(components.len());
        for component in components {
            match expectation(m, component, conditional)? {
                Ok(term) => terms.push(term),
                Err(error) => return Some(Err(error)),
            }
        }
        let terms = graph::call(m, BuiltinId::Vector, &terms);
        return Some(Ok(graph::call(m, BuiltinId::Logsumexp, &[terms])));
    }
    if let Some(call) = graph::expect_call(m, resolved, BuiltinId::Normalize) {
        let base = *call.args.first()?;
        let normalizer = mass(m, base)?;
        return Some(normalizer.and_then(|log_z| {
            let score = expectation(m, base, conditional)
                .ok_or_else(|| refuse(prior, m, "unsupported normalized scalar prior"))??;
            Ok(normalized_logdensity(m, score, log_z))
        }));
    }
    if matches!(
        builtin_op(m, resolved),
        Some(BuiltinId::Weighted | BuiltinId::Logweighted)
    ) {
        let logarithmic = builtin_op(m, resolved) == Some(BuiltinId::Logweighted);
        let Node::Call(call) = m.node(resolved) else {
            return None;
        };
        if call.args.len() < 2 {
            return None;
        }
        let (weight, base) = (call.args[0], call.args[1]);
        let parameter = crate::extras::bind_extras(m, resolved, weight, 2, 1).ok()?;
        if parameter.is_empty() && !weight_is_variate_dependent(m, weight) {
            let score = expectation(m, base, conditional)?;
            return Some(score.map(|score| {
                let weight = if logarithmic {
                    weight
                } else {
                    graph::call(m, BuiltinId::Log, &[weight])
                };
                graph::call(m, BuiltinId::Add, &[weight, score])
            }));
        }
        return expectation(m, base, &mut |m, point| {
            let score = conditional(m, point)?;
            let weight = build_callback_call(m, weight, point, &parameter)?;
            let weight = crate::canon::inline_expression(m, weight);
            let weight = if logarithmic {
                weight
            } else {
                graph::call(m, BuiltinId::Log, &[weight])
            };
            Ok(graph::call(m, BuiltinId::Add, &[weight, score]))
        });
    }
    if let Some(expectation) = discrete_truncate_expectation(m, resolved, conditional) {
        return Some(expectation);
    }
    if builtin_op(m, resolved) == Some(BuiltinId::Dirac) {
        if !matches!(m.type_of(resolved), Some(Type::Measure { domain, .. })
            if matches!(domain.as_ref(), Type::Scalar(_)))
        {
            return None;
        }
        let (_, parameters) = split_kernel_constructor(m, resolved)?;
        let atom = find_kwarg(m, &parameters, "value")?;
        return Some(conditional(m, atom));
    }
    if let Some(atoms) = crate::marginal::classify_atoms(m, resolved) {
        return Some((|| {
            let mut terms = Vec::with_capacity(atoms.len());
            for atom in atoms {
                let point = m.alloc(Node::Lit(Scalar::Int(atom)));
                let score = conditional(m, point)?;
                let mass = lower_measure_density(m, prior, point)?;
                terms.push(graph::call(m, BuiltinId::Add, &[score, mass]));
            }
            let terms = graph::call(m, BuiltinId::Vector, &terms);
            Ok(graph::call(m, BuiltinId::Logsumexp, &[terms]))
        })());
    }
    let (lo, hi) = bounds(m, prior)?;
    let coordinate = point(m);
    Some(conditional(m, coordinate).and_then(|conditional| {
        // A constant unit integrand needs only the prior's known total mass.
        if matches!(m.node(conditional), Node::Lit(Scalar::Real(0.0)))
            && let Some(mass) = closed_form_totalmass(m, prior)
        {
            return Ok(graph::call(m, BuiltinId::Log, &[mass]));
        }
        let prior = lower_measure_density(m, prior, coordinate)?;
        let integrand = graph::call(m, BuiltinId::Add, &[conditional, prior]);
        Ok(graph::call(
            m,
            BuiltinId::LogIntegral,
            &[integrand, coordinate, lo, hi],
        ))
    }))
}

pub(super) fn mass(m: &mut Module, measure: NodeId) -> Option<Result<NodeId, RefuseError>> {
    if let Some(integral) = lebesgue_mass(m, measure, false) {
        return Some(integral.map(|(mass, logarithmic)| {
            if logarithmic {
                mass
            } else {
                log_nonnegative_mass(m, mass)
            }
        }));
    }
    expectation(m, measure, &mut |m, _| {
        Ok(m.alloc(Node::Lit(Scalar::Real(0.0))))
    })
}

/// A quadrature NaN is a numerical failure local to its lane. Use unit
/// mass for that term only in the parameter check. Other terms in the
/// same sum still need to report invalid weights.
pub(super) fn log_mass_for_check(m: &mut Module, start: usize, log_z: NodeId) -> NodeId {
    use flatppl_core::Idx;
    let mut replacements = std::collections::HashMap::new();
    for index in start..m.node_count() {
        let id = NodeId::from_usize(index);
        let unit = match builtin_op(m, id) {
            Some(BuiltinId::LogIntegral) => 0.0,
            Some(BuiltinId::MassIntegral) => 1.0,
            _ => continue,
        };
        let unit = m.alloc(Node::Lit(Scalar::Real(unit)));
        let failed = graph::call(m, BuiltinId::Isnan, &[id]);
        let checked = graph::call(m, BuiltinId::Ifelse, &[failed, unit, id]);
        replacements.insert(id, checked);
    }
    if replacements.is_empty() {
        return log_z;
    }
    crate::driver::map_tree(m, log_z, &mut |_, id| replacements.get(&id).copied())
}

pub(crate) fn lebesgue_totalmass(
    m: &mut Module,
    measure: NodeId,
    allow_scalar: bool,
) -> Option<Result<NodeId, RefuseError>> {
    Some(
        lebesgue_mass(m, measure, allow_scalar)?.map(|(mass, logarithmic)| {
            if logarithmic {
                graph::call(m, BuiltinId::Exp, &[mass])
            } else {
                mass
            }
        }),
    )
}

// Direct Lebesgue reweighting gives unit reference density on the support.
// Integrate the callback alone, preserving raw derivatives at zero.
fn lebesgue_mass(
    m: &mut Module,
    measure: NodeId,
    allow_scalar: bool,
) -> Option<Result<(NodeId, bool), RefuseError>> {
    let (node, _) = resolve_ref_chain(m, measure);
    let logarithmic = match builtin_op(m, node)? {
        BuiltinId::Weighted => false,
        BuiltinId::Logweighted => true,
        _ => return None,
    };
    let Node::Call(call) = m.node(node) else {
        return None;
    };
    let [weight, base, ..] = *call.args else {
        return None;
    };
    let rectangle = rectangular_bounds(m, base);
    let interval = if rectangle.is_none() && allow_scalar {
        let (base, _) = resolve_ref_chain(m, base);
        let lebesgue = graph::expect_call(m, base, BuiltinId::Lebesgue)?;
        let support = named_or_positional(m, lebesgue, "support")?;
        let (support, _) = resolve_ref_chain(m, support);
        let call = graph::expect_call(m, support, BuiltinId::Interval)?;
        let [lo, hi] = *call.args else {
            return None;
        };
        Some([lo, hi])
    } else {
        None
    };
    if (rectangle.is_none() && interval.is_none()) || measure_reaches_draw(m, measure, &[]) {
        return None;
    }
    Some((|| {
        let parameters = crate::extras::bind_extras(m, node, weight, 2, 1)?;
        let x = point(m);
        let mut axes = Vec::with_capacity(6);
        let coordinates = if let Some([lo, hi]) = interval {
            axes.extend([x, lo, hi]);
            x
        } else {
            let rectangle = rectangle.expect("a rectangle or interval was verified");
            let [xlo, xhi, ylo, yhi] = rectangle.bounds;
            let y = point(m);
            axes.extend([x, xlo, xhi, y, ylo, yhi]);
            rectangle.variate(m, [x, y])
        };
        let body = if !parameters.is_empty() || weight_is_variate_dependent(m, weight) {
            let body = build_callback_call(m, weight, coordinates, &parameters)?;
            crate::canon::inline_expression(m, body)
        } else {
            weight
        };
        let op = if logarithmic {
            BuiltinId::LogIntegral
        } else {
            BuiltinId::MassIntegral
        };
        let args: Vec<_> = std::iter::once(body).chain(axes).collect();
        let mass = graph::call(m, op, &args);
        m.set_type(mass, Type::Scalar(ScalarType::Real));
        Ok((mass, logarithmic))
    })())
}

pub(super) struct Rectangle {
    pub(super) bounds: [NodeId; 4],
    pub(super) fields: Option<[Symbol; 2]>,
}

impl Rectangle {
    pub(super) fn variate(&self, m: &mut Module, coordinates: [NodeId; 2]) -> NodeId {
        match self.fields {
            Some([x, y]) => build_record(m, &[(x, coordinates[0]), (y, coordinates[1])]),
            None => graph::call(m, BuiltinId::Vector, &coordinates),
        }
    }
}

/// Preserve live bounds so quadrature can differentiate through their limits.
pub(super) fn rectangular_bounds(m: &Module, measure: NodeId) -> Option<Rectangle> {
    let (measure, _) = resolve_ref_chain(m, measure);
    let base = graph::expect_call(m, measure, BuiltinId::Lebesgue)?;
    let support = named_or_positional(m, base, "support")?;
    rectangular_support_bounds(m, support)
}

pub(super) fn rectangular_support_bounds(m: &Module, support: NodeId) -> Option<Rectangle> {
    let (support, _) = resolve_ref_chain(m, support);
    let product = graph::expect_call(m, support, BuiltinId::Cartprod)?;
    let (x, y, fields) = match (product.args.as_ref(), product.named.as_ref()) {
        (&[x, y], []) => (x, y, None),
        ([], [x, y]) if x.name != y.name => (x.value, y.value, Some([x.name, y.name])),
        _ => return None,
    };
    let interval = |node| {
        let (node, _) = resolve_ref_chain(m, node);
        let bounds = graph::expect_call(m, node, BuiltinId::Interval)?;
        let (&[lo, hi], true) = (bounds.args.as_ref(), bounds.named.is_empty()) else {
            return None;
        };
        [lo, hi]
            .into_iter()
            .all(|bound| static_real(m, bound).is_none_or(f64::is_finite))
            .then_some([lo, hi])
    };
    let [xlo, xhi] = interval(x)?;
    let [ylo, yhi] = interval(y)?;
    Some(Rectangle {
        bounds: [xlo, xhi, ylo, yhi],
        fields,
    })
}

/// Integrate the raw callback of a weighted scalar reference. Unlike a log
/// normalizer this stays differentiable when a smooth nonnegative weight is zero.
pub(super) fn raw_weighted_mass(m: &mut Module, measure: NodeId) -> Option<NodeId> {
    if measure_reaches_draw(m, measure, &[]) {
        return None;
    }
    let (node, _) = resolve_ref_chain(m, measure);
    let call = graph::expect_call(m, node, BuiltinId::Weighted)?;
    let (&weight, &base) = (call.args.first()?, call.args.get(1)?);
    let parameters = crate::extras::bind_extras(m, node, weight, 2, 1).ok()?;
    let (lo, hi) = bounds(m, base)?;
    let coordinate = point(m);
    let body = build_callback_call(m, weight, coordinate, &parameters).ok()?;
    let body = crate::canon::inline_expression(m, body);
    let result = graph::call(m, BuiltinId::MassIntegral, &[body, coordinate, lo, hi]);
    m.set_type(result, Type::Scalar(ScalarType::Real));
    Some(result)
}

/// Restricting a nonnegative count law to [1, inf] retains mass 1 - P(0).
pub(super) fn positive_count_log_mass(
    m: &mut Module,
    base: NodeId,
    lo: NodeId,
    hi: NodeId,
) -> Option<NodeId> {
    if static_real(m, lo) != Some(1.0) || static_real(m, hi) != Some(f64::INFINITY) {
        return None;
    }
    let (base, _) = resolve_ref_chain(m, base);
    let (constructor, parameters) = split_kernel_constructor(m, base)?;
    let log_p0 = match constructor {
        CatalogueId::Base(BuiltinId::Dist(DistId::Poisson)) => {
            let rate = find_kwarg(m, &parameters, "rate")?;
            graph::call(m, BuiltinId::Neg, &[rate])
        }
        CatalogueId::Base(BuiltinId::Dist(DistId::NegativeBinomial)) => {
            let alpha = find_kwarg(m, &parameters, "alpha")?;
            let beta = find_kwarg(m, &parameters, "beta")?;
            let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
            let reciprocal = graph::call(m, BuiltinId::Divide, &[one, beta]);
            let log_ratio = graph::call(m, BuiltinId::Log1p, &[reciprocal]);
            let magnitude = graph::call(m, BuiltinId::Mul, &[alpha, log_ratio]);
            graph::call(m, BuiltinId::Neg, &[magnitude])
        }
        _ => return None,
    };
    // expm1 avoids cancellation when almost all probability is at zero.
    let difference = graph::call(m, BuiltinId::Expm1, &[log_p0]);
    let mass = graph::call(m, BuiltinId::Neg, &[difference]);
    let log_mass = graph::call(m, BuiltinId::Log, &[mass]);
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let mut valid = m.alloc(Node::Lit(Scalar::Bool(true)));
    for (_, parameter) in parameters {
        let positive = graph::call(m, BuiltinId::Gt, &[parameter, zero]);
        let finite = graph::call(m, BuiltinId::Isfinite, &[parameter]);
        let admissible = graph::call(m, BuiltinId::Land, &[positive, finite]);
        valid = graph::call(m, BuiltinId::Land, &[valid, admissible]);
    }
    Some(exponential_tilt::guard(m, log_mass, valid))
}

/// The atoms a discrete law keeps under `interval(lo, hi)`: the closed interval
/// holds both ends (§06 truncate, §03 interval).
enum KeptAtoms {
    /// These atoms, listed.
    Listed(Vec<i64>),
    /// Every atom of a count law from `.0` on: the set's upper end is unbounded.
    From(i64),
}

/// The atoms of a discrete `base` in the closed range [lo, hi], or None when a
/// listed set or the atoms below an unbounded end would exceed
/// [`crate::marginal::MAX_ATOMS`].
fn kept_atoms(m: &mut Module, base: NodeId, lo: f64, hi: f64) -> Option<KeptAtoms> {
    if lo.is_nan() || hi.is_nan() {
        return None;
    }
    let inside = |k: i64| lo <= k as f64 && k as f64 <= hi;
    if let Some(atoms) = crate::marginal::classify_atoms(m, base) {
        return Some(KeptAtoms::Listed(
            atoms.into_iter().filter(|&k| inside(k)).collect(),
        ));
    }
    let (constructor, _) = split_kernel_constructor(m, base)?;
    if !matches!(
        constructor,
        CatalogueId::Base(
            BuiltinId::Dist(DistId::Poisson)
                | BuiltinId::Dist(DistId::Geometric)
                | BuiltinId::Dist(DistId::NegativeBinomial)
                | BuiltinId::Dist(DistId::NegativeBinomial2)
        )
    ) {
        return None;
    }
    // Count laws live on the nonnegative integers.
    let first = lo.ceil().max(0.0);
    if hi == f64::INFINITY {
        return (first <= crate::marginal::MAX_ATOMS as f64)
            .then_some(KeptAtoms::From(first as i64));
    }
    let last = hi.floor();
    (first <= last && last - first < crate::marginal::MAX_ATOMS as f64)
        .then(|| KeptAtoms::Listed((first as i64..=last as i64).collect()))
}

/// The closed range of integer atoms a truncation set holds: a static
/// `interval(lo, hi)`, or a §03 named set. On integer atoms `posreals` (0, inf]
/// holds the same atoms as [1, inf].
fn integer_set_range(m: &Module, set: NodeId) -> Option<(f64, f64)> {
    let (set, _) = resolve_ref(m, set);
    if let Some(interval) =
        graph::expect_call(m, set, BuiltinId::Interval).filter(|c| c.args.len() == 2)
    {
        return Some((
            static_real(m, interval.args[0])?,
            static_real(m, interval.args[1])?,
        ));
    }
    let Node::Const(name) = m.node(set) else {
        return None;
    };
    match m.resolve(*name) {
        "reals" | "integers" => Some((f64::NEG_INFINITY, f64::INFINITY)),
        "posreals" | "posintegers" => Some((1.0, f64::INFINITY)),
        "nonnegreals" | "nonnegintegers" => Some((0.0, f64::INFINITY)),
        "unitinterval" => Some((0.0, 1.0)),
        _ => None,
    }
}

/// The base and the closed atom range of `truncate(<discrete law>, S)`.
pub(super) fn discrete_truncate(m: &Module, node: NodeId) -> Option<(NodeId, f64, f64)> {
    let call = graph::expect_call(m, node, BuiltinId::Truncate).filter(|c| c.args.len() == 2)?;
    let (base, set) = (call.args[0], call.args[1]);
    let (lo, hi) = integer_set_range(m, set)?;
    let (base, _) = resolve_ref_chain(m, base);
    matches!(m.type_of(base), Some(Type::Measure { domain, .. })
        if matches!(**domain, Type::Scalar(ScalarType::Integer)))
    .then_some((base, lo, hi))
}

/// log M([lo, hi]) for a discrete law M. An unbounded upper end keeps
/// 1 - P(X < lo), so only the atoms below lo are summed.
pub(super) fn discrete_log_mass(m: &mut Module, base: NodeId, lo: f64, hi: f64) -> Option<NodeId> {
    let (base, _) = resolve_ref_chain(m, base);
    match kept_atoms(m, base, lo, hi)? {
        KeptAtoms::Listed(atoms) => log_pmf_sum(m, base, atoms),
        KeptAtoms::From(0) => Some(m.alloc(Node::Lit(Scalar::Real(0.0)))),
        KeptAtoms::From(first) => {
            let excluded = log_pmf_sum(m, base, (0..first).collect())?;
            // expm1 keeps the mass when nearly all of it lies below lo.
            let difference = graph::call(m, BuiltinId::Expm1, &[excluded]);
            let mass = graph::call(m, BuiltinId::Neg, &[difference]);
            Some(graph::call(m, BuiltinId::Log, &[mass]))
        }
    }
}

/// log Σ_k pmf(k) over the given atoms; None when there are none.
fn log_pmf_sum(m: &mut Module, base: NodeId, atoms: Vec<i64>) -> Option<NodeId> {
    if atoms.is_empty() {
        return None;
    }
    let mut terms = Vec::with_capacity(atoms.len());
    for atom in atoms {
        let point = m.alloc(Node::Lit(Scalar::Int(atom)));
        terms.push(lower_measure_density(m, base, point).ok()?);
    }
    let terms = graph::call(m, BuiltinId::Vector, &terms);
    Some(graph::call(m, BuiltinId::Logsumexp, &[terms]))
}

/// The expectation over `truncate(<discrete law>, interval)`: a sum over the
/// kept atoms. An unbounded set is summable only for the unit integrand.
fn discrete_truncate_expectation(
    m: &mut Module,
    node: NodeId,
    conditional: &mut dyn FnMut(&mut Module, NodeId) -> Result<NodeId, RefuseError>,
) -> Option<Result<NodeId, RefuseError>> {
    let (base, lo, hi) = discrete_truncate(m, node)?;
    match kept_atoms(m, base, lo, hi)? {
        KeptAtoms::Listed(atoms) => Some((|| {
            let mut terms = Vec::with_capacity(atoms.len());
            for atom in atoms {
                let point = m.alloc(Node::Lit(Scalar::Int(atom)));
                let score = conditional(m, point)?;
                let mass = lower_measure_density(m, base, point)?;
                terms.push(graph::call(m, BuiltinId::Add, &[score, mass]));
            }
            if terms.is_empty() {
                return Err(refuse(
                    node,
                    m,
                    "the truncation set holds no atom of the law",
                ));
            }
            let terms = graph::call(m, BuiltinId::Vector, &terms);
            Ok(graph::call(m, BuiltinId::Logsumexp, &[terms]))
        })()),
        KeptAtoms::From(_) => {
            let coordinate = point(m);
            match conditional(m, coordinate) {
                Ok(unit) if matches!(m.node(unit), Node::Lit(Scalar::Real(0.0))) => {
                    discrete_log_mass(m, base, lo, hi).map(Ok)
                }
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            }
        }
    }
}

/// Keep one interval error budget when the target cannot emit the exact CDF.
pub(crate) fn lower_interval_mass(
    m: &mut Module,
    node: NodeId,
    options: &crate::LoweringOptions<'_>,
) -> Result<NodeId, RefuseError> {
    let call = graph::expect_call(m, node, BuiltinId::LogIntervalMass)
        .ok_or_else(|| refuse(node, m, "expected an interval mass"))?;
    let [base, lo, hi] = call.args.as_ref() else {
        return Err(refuse(
            node,
            m,
            "interval mass expects a constructor and two bounds",
        ));
    };
    let (base, lo, hi) = (*base, *lo, *hi);
    // lower_normalize admits only normalized scalar continuous bases here.
    if let Some((support_lo, support_hi)) = bounds(m, base)
        && let (Some(lo), Some(hi), Some(support_lo), Some(support_hi)) = (
            static_real(m, lo),
            static_real(m, hi),
            static_real(m, support_lo),
            static_real(m, support_hi),
        )
        && lo <= support_lo
        && hi >= support_hi
    {
        return Ok(m.alloc(Node::Lit(Scalar::Real(0.0))));
    }
    let (kernel, input) = kernel_and_input(m, base)?;
    let Node::Const(tag) = *m.node(kernel) else {
        unreachable!("kernel_and_input returns a constructor tag");
    };
    let ctor = m.const_ref(kernel).and_then(CatalogueId::of_const);
    if ctor == Some(CatalogueId::Base(BuiltinId::Dist(DistId::Uniform)))
        && let Some((a, b)) = bounds(m, base)
    {
        let (left, right) = intersect_bin_interval(m, lo, hi, a, b);
        let width = graph::call(m, BuiltinId::Sub, &[right, left]);
        let length = graph::call(m, BuiltinId::Sub, &[b, a]);
        let log_width = log_nonnegative_mass(m, width);
        let log_length = graph::call(m, BuiltinId::Log, &[length]);
        return Ok(graph::call(m, BuiltinId::Sub, &[log_width, log_length]));
    }
    if let Some(CatalogueId::Base(BuiltinId::Dist(
        law @ (DistId::Normal | DistId::LogNormal | DistId::Logistic),
    ))) = ctor
        && (law == DistId::Logistic
            || options.retains(MemberId::SpecialFunctions(
                members::SpecialFunctions::LogNdtr,
            )))
        && let Some(mu) = find_field(m, input, "mu")
        && let Some(scale) = find_field(
            m,
            input,
            if law == DistId::Logistic {
                "s"
            } else {
                "sigma"
            },
        )
    {
        // Preserve the constructor checks at an interior point. For a log
        // transform the location is in log coordinates, not in the support.
        let interior = if law == DistId::LogNormal {
            m.alloc(Node::Lit(Scalar::Real(1.0)))
        } else {
            mu
        };
        let witness = build_touniform(m, kernel, input, interior);
        let valid = graph::call(m, BuiltinId::Isfinite, &[witness]);
        let bounds = if law == DistId::LogNormal {
            [lo, hi].map(|x| log_support_bound(m, x))
        } else {
            [lo, hi]
        };
        return Ok(symmetric_log_mass(
            m,
            law,
            mu,
            scale,
            bounds,
            valid,
            options.compact_log_cdf_difference,
        ));
    }
    if let Some(log_mass) = survival_log_mass(m, ctor, input, lo, hi) {
        return Ok(log_mass);
    }
    if ctor == Some(CatalogueId::Base(BuiltinId::Dist(DistId::Gamma)))
        && static_real(m, hi) == Some(f64::INFINITY)
        && let Some(log_mass) = erlang_log_survival(m, input, lo)
    {
        return Ok(log_mass);
    }
    if ctor == Some(CatalogueId::Base(BuiltinId::Dist(DistId::StudentT)))
        && let Some(log_mass) = student_t_log_mass(m, input, lo, hi)
    {
        return Ok(log_mass);
    }
    if options.numerical_integrals
        && options
            .supports_cdf
            .is_some_and(|supports| !supports(m.resolve(tag)))
        && !(student_t_endpoint_cdf(m, kernel, input, lo).is_some()
            && student_t_endpoint_cdf(m, kernel, input, hi).is_some())
    {
        let (base_lo, base_hi) = bounds(m, base).ok_or_else(|| {
            refuse(
                node,
                m,
                "numerical interval mass needs a scalar continuous constructor",
            )
        })?;
        let lo = graph::call(m, BuiltinId::Max, &[lo, base_lo]);
        let hi = graph::call(m, BuiltinId::Min, &[hi, base_hi]);
        let hi = graph::call(m, BuiltinId::Max, &[lo, hi]);
        let coordinate = point(m);
        let integrand = lower_measure_density(m, base, coordinate)?;
        let log_z = graph::call(m, BuiltinId::LogIntegral, &[integrand, coordinate, lo, hi]);
        let inf = m.alloc(Node::Lit(Scalar::Real(f64::INFINITY)));
        let valid = graph::call(m, BuiltinId::Lt, &[log_z, inf]);
        let nan = m.alloc(Node::Lit(Scalar::Real(f64::NAN)));
        return Ok(graph::call(m, BuiltinId::Ifelse, &[valid, log_z, nan]));
    }
    // Keep an explicitly requested interval integration on its original ABI.
    // The incomplete gamma functions carry a separate convergence status.
    if ctor == Some(CatalogueId::Base(BuiltinId::Dist(DistId::Gamma)))
        && options.retains(MemberId::SpecialFunctions(
            members::SpecialFunctions::LogGammainc,
        ))
        && options.retains(MemberId::SpecialFunctions(
            members::SpecialFunctions::LogGammaincc,
        ))
        && let Some(log_mass) = gamma_log_mass(m, input, lo, hi, options.compact_log_cdf_difference)
    {
        return Ok(log_mass);
    }
    // Infinite endpoints have constant CDF values. Emitting their location/scale
    // arithmetic would introduce infinity * zero in otherwise finite gradients.
    // A select differentiates both branches, so an endpoint that may be
    // infinite at run time feeds the CDF a finite interior point instead.
    let mut interior = None;
    let mut cdf = |m: &mut Module, x| match static_real(m, x) {
        Some(x) if x.is_infinite() => {
            m.alloc(Node::Lit(Scalar::Real(if x < 0.0 { 0.0 } else { 1.0 })))
        }
        Some(_) => build_touniform(m, kernel, input, x),
        None => {
            let interior = *interior.get_or_insert_with(|| interior_point(m, base));
            let finite = graph::call(m, BuiltinId::Isfinite, &[x]);
            let safe = graph::call(m, BuiltinId::Ifelse, &[finite, x, interior]);
            let cdf = build_touniform(m, kernel, input, safe);
            let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
            let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
            let negative = graph::call(m, BuiltinId::Lt, &[x, zero]);
            let positive = graph::call(m, BuiltinId::Gt, &[x, zero]);
            // A NaN endpoint has neither sign. Propagate it.
            let limit = graph::call(m, BuiltinId::Ifelse, &[positive, one, x]);
            let limit = graph::call(m, BuiltinId::Ifelse, &[negative, zero, limit]);
            graph::call(m, BuiltinId::Ifelse, &[finite, cdf, limit])
        }
    };
    let cdf_hi = cdf(m, hi);
    let cdf_lo = cdf(m, lo);
    let z = match (static_real(m, cdf_hi), static_real(m, cdf_lo)) {
        (Some(hi), Some(lo)) => m.alloc(Node::Lit(Scalar::Real(hi - lo))),
        _ => graph::call(m, BuiltinId::Sub, &[cdf_hi, cdf_lo]),
    };
    // An empty intersection has exactly zero mass. Keep log's argument valid
    // before AD so its unused derivative cannot introduce 0/0 into a zero bin.
    Ok(log_nonnegative_mass(m, z))
}

/// For cumulative hazard H, the interval mass is exp(-H(lo)) times
/// 1 - exp(-(H(hi) - H(lo))). Compute both differences in log space.
fn survival_log_mass(
    m: &mut Module,
    ctor: Option<CatalogueId>,
    input: NodeId,
    lo: NodeId,
    hi: NodeId,
) -> Option<NodeId> {
    let (rate, weibull) = match ctor {
        Some(CatalogueId::Base(BuiltinId::Dist(DistId::Exponential))) => {
            (Some(find_field(m, input, "rate")?), None)
        }
        Some(CatalogueId::Base(BuiltinId::Dist(DistId::Weibull))) => (
            None,
            Some([
                find_field(m, input, "shape")?,
                find_field(m, input, "scale")?,
            ]),
        ),
        _ => return None,
    };
    let real = |m: &mut Module, value| m.alloc(Node::Lit(Scalar::Real(value)));
    let zero = real(m, 0.0);
    let half = real(m, 0.5);
    let one = real(m, 1.0);
    let mut valid = m.alloc(Node::Lit(Scalar::Bool(true)));
    let mut parameter = |m: &mut Module, x| {
        let positive = graph::call(m, BuiltinId::Gt, &[x, zero]);
        let finite = graph::call(m, BuiltinId::Isfinite, &[x]);
        let allowed = graph::call(m, BuiltinId::Land, &[positive, finite]);
        valid = graph::call(m, BuiltinId::Land, &[valid, allowed]);
        graph::call(m, BuiltinId::Ifelse, &[allowed, x, one])
    };
    let rate = rate.map(|rate| parameter(m, rate));
    let weibull = weibull.map(|params| params.map(|x| parameter(m, x)));
    let nan_lo = graph::call(m, BuiltinId::Isnan, &[lo]);
    let nan_hi = graph::call(m, BuiltinId::Isnan, &[hi]);
    let nan = graph::call(m, BuiltinId::Lor, &[nan_lo, nan_hi]);
    let bounds_valid = graph::call(m, BuiltinId::Lnot, &[nan]);
    let valid = graph::call(m, BuiltinId::Land, &[valid, bounds_valid]);
    let lower = graph::call(m, BuiltinId::Max, &[lo, zero]);
    let nonempty = graph::call(m, BuiltinId::Lt, &[lower, hi]);
    let upper_finite = graph::call(m, BuiltinId::Isfinite, &[hi]);
    let bounded = graph::call(m, BuiltinId::Land, &[nonempty, upper_finite]);
    // Safe placeholders keep inactive endpoints out of log and power arithmetic.
    let lower_positive = graph::call(m, BuiltinId::Gt, &[lower, zero]);
    let positive = graph::call(m, BuiltinId::Land, &[nonempty, lower_positive]);
    let hazard_at = graph::call(m, BuiltinId::Ifelse, &[positive, lower, one]);
    let l = graph::call(m, BuiltinId::Ifelse, &[bounded, lower, half]);
    let h = graph::call(m, BuiltinId::Ifelse, &[bounded, hi, one]);
    let width = graph::call(m, BuiltinId::Sub, &[h, l]);
    let (hazard, log_gap) = if let Some(rate) = rate {
        let hazard = graph::call(m, BuiltinId::Mul, &[rate, hazard_at]);
        let log_rate = graph::call(m, BuiltinId::Log, &[rate]);
        let log_width = graph::call(m, BuiltinId::Log, &[width]);
        (
            hazard,
            graph::call(m, BuiltinId::Add, &[log_rate, log_width]),
        )
    } else {
        let [shape, scale] = weibull?;
        let log_scale = graph::call(m, BuiltinId::Log, &[scale]);
        let log_hazard = |m: &mut Module, x| {
            let log_x = graph::call(m, BuiltinId::Log, &[x]);
            let log_standardized = graph::call(m, BuiltinId::Sub, &[log_x, log_scale]);
            graph::call(m, BuiltinId::Mul, &[shape, log_standardized])
        };
        let log_hazard_at = log_hazard(m, hazard_at);
        let hazard = graph::call(m, BuiltinId::Exp, &[log_hazard_at]);
        let log_h = log_hazard(m, h);
        // The close-endpoint path preserves a small relative width before log1p.
        let h_half = graph::call(m, BuiltinId::Mul, &[h, half]);
        let near = graph::call(m, BuiltinId::Gt, &[l, h_half]);
        let near_width = graph::call(m, BuiltinId::Ifelse, &[near, width, half]);
        let near_upper = graph::call(m, BuiltinId::Ifelse, &[near, h, one]);
        let relative = graph::call(m, BuiltinId::Divide, &[near_width, near_upper]);
        let negative = graph::call(m, BuiltinId::Neg, &[relative]);
        let near_ratio = graph::call(m, BuiltinId::Log1p, &[negative]);
        let l_positive = graph::call(m, BuiltinId::Gt, &[l, zero]);
        let not_near = graph::call(m, BuiltinId::Lnot, &[near]);
        let far = graph::call(m, BuiltinId::Land, &[l_positive, not_near]);
        let safe_l = graph::call(m, BuiltinId::Ifelse, &[far, l, half]);
        let safe_h = graph::call(m, BuiltinId::Ifelse, &[far, h, one]);
        let log_l = graph::call(m, BuiltinId::Log, &[safe_l]);
        let log_h_input = graph::call(m, BuiltinId::Log, &[safe_h]);
        let far_ratio = graph::call(m, BuiltinId::Sub, &[log_l, log_h_input]);
        let ratio = graph::call(m, BuiltinId::Ifelse, &[near, near_ratio, far_ratio]);
        let negative_ratio = graph::call(m, BuiltinId::Neg, &[ratio]);
        let log_ratio = graph::call(m, BuiltinId::Log, &[negative_ratio]);
        let log_shape = graph::call(m, BuiltinId::Log, &[shape]);
        let log_hazard_ratio = graph::call(m, BuiltinId::Add, &[log_shape, log_ratio]);
        let fraction = log_survival_gap(m, log_hazard_ratio);
        let fraction = graph::call(m, BuiltinId::Ifelse, &[l_positive, fraction, zero]);
        (hazard, graph::call(m, BuiltinId::Add, &[log_h, fraction]))
    };
    let hazard = graph::call(m, BuiltinId::Ifelse, &[positive, hazard, zero]);
    let gap = log_survival_gap(m, log_gap);
    let gap = graph::call(m, BuiltinId::Ifelse, &[upper_finite, gap, zero]);
    let log_mass = graph::call(m, BuiltinId::Sub, &[gap, hazard]);
    let neg_inf = real(m, f64::NEG_INFINITY);
    let log_mass = graph::call(m, BuiltinId::Ifelse, &[nonempty, log_mass, neg_inf]);
    Some(exponential_tilt::guard(m, log_mass, valid))
}

/// log(1 - exp(-exp(x))). Outside the cutoffs the limits are accurate to
/// floating-point precision and avoid underflow or an overflowing derivative.
fn log_survival_gap(m: &mut Module, x: NodeId) -> NodeId {
    let real = |m: &mut Module, value| m.alloc(Node::Lit(Scalar::Real(value)));
    let low = real(m, -36.0);
    let high = real(m, 7.0);
    let zero = real(m, 0.0);
    let small = graph::call(m, BuiltinId::Lt, &[x, low]);
    let large = graph::call(m, BuiltinId::Gt, &[x, high]);
    let outside = graph::call(m, BuiltinId::Lor, &[small, large]);
    let safe = graph::call(m, BuiltinId::Ifelse, &[outside, zero, x]);
    let magnitude = graph::call(m, BuiltinId::Exp, &[safe]);
    let negative = graph::call(m, BuiltinId::Neg, &[magnitude]);
    let log_mass = exponential_tilt::log1mexp(m, negative);
    let log_mass = graph::call(m, BuiltinId::Ifelse, &[small, x, log_mass]);
    graph::call(m, BuiltinId::Ifelse, &[large, zero, log_mass])
}

/// Gamma(shape, rate) has CDF P(shape, rate*x). In the right tail subtract
/// survival probabilities instead, before both CDFs round to one.
fn gamma_log_mass(
    m: &mut Module,
    input: NodeId,
    lo: NodeId,
    hi: NodeId,
    compact: bool,
) -> Option<NodeId> {
    let shape = find_field(m, input, "shape")?;
    let rate = find_field(m, input, "rate")?;
    let alias = graph::special_functions_alias(m);
    let zero = m.alloc(Node::Lit(Scalar::Real(0.)));
    let endpoint = |m: &mut Module, x| {
        let x = graph::call(m, BuiltinId::Max, &[x, zero]);
        let finite = graph::call(m, BuiltinId::Isfinite, &[x]);
        let safe = graph::call(m, BuiltinId::Ifelse, &[finite, x, zero]);
        let scaled = graph::call(m, BuiltinId::Mul, &[rate, safe]);
        graph::call(m, BuiltinId::Ifelse, &[finite, scaled, x])
    };
    let tail = |m: &mut Module, x, upper| {
        let member = if upper {
            members::SpecialFunctions::LogGammaincc
        } else {
            members::SpecialFunctions::LogGammainc
        };
        let callee = graph::member_ref(m, alias, MemberId::SpecialFunctions(member));
        m.alloc(Node::Call(Call {
            head: CallHead::User(callee),
            args: Box::new([shape, x]),
            named: Box::default(),
            inputs: None,
        }))
    };
    let a = endpoint(m, lo);
    let b = endpoint(m, hi);
    if static_real(m, lo).is_some_and(|x| x <= 0.) {
        return Some(tail(m, b, false));
    }
    if static_real(m, hi) == Some(f64::INFINITY) {
        return Some(tail(m, a, true));
    }
    let right = graph::call(m, BuiltinId::Ge, &[a, shape]);
    let p_lo = tail(m, a, false);
    let p_hi = tail(m, b, false);
    let q_lo = tail(m, a, true);
    let q_hi = tail(m, b, true);
    let larger = graph::call(m, BuiltinId::Ifelse, &[right, q_lo, p_hi]);
    let smaller = graph::call(m, BuiltinId::Ifelse, &[right, q_hi, p_lo]);
    Some(log_cdf_difference(m, larger, smaller, compact))
}

// A cut below the support maps to the open end of the log axis.
// Keep log's argument positive even in an inactive derivative branch.
fn log_support_bound(m: &mut Module, x: NodeId) -> NodeId {
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    let left = graph::call(m, BuiltinId::Le, &[x, zero]);
    let safe = graph::call(m, BuiltinId::Ifelse, &[left, one, x]);
    let log_x = graph::call(m, BuiltinId::Log, &[safe]);
    let inf = m.alloc(Node::Lit(Scalar::Real(f64::NEG_INFINITY)));
    graph::call(m, BuiltinId::Ifelse, &[left, inf, log_x])
}

fn symmetric_log_mass(
    m: &mut Module,
    law: DistId,
    mu: NodeId,
    sigma: NodeId,
    [lo, hi]: [NodeId; 2],
    valid: NodeId,
    compact_difference: bool,
) -> NodeId {
    let real = |m: &mut Module, value| m.alloc(Node::Lit(Scalar::Real(value)));
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let positive_scale = graph::call(m, BuiltinId::Gt, &[sigma, zero]);
    let finite_scale = graph::call(m, BuiltinId::Isfinite, &[sigma]);
    let positive_scale = graph::call(m, BuiltinId::Land, &[positive_scale, finite_scale]);
    let valid = graph::call(m, BuiltinId::Land, &[valid, positive_scale]);
    let mu = graph::call(m, BuiltinId::Ifelse, &[valid, mu, zero]);
    let sigma = graph::call(m, BuiltinId::Ifelse, &[valid, sigma, one]);
    let log_ndtr = (law != DistId::Logistic).then(|| normal_log_cdf_member(m));
    let apply = |m: &mut Module, x| {
        let nan = graph::call(m, BuiltinId::Isnan, &[x]);
        let safe = graph::call(m, BuiltinId::Ifelse, &[nan, zero, x]);
        let Some(log_ndtr) = log_ndtr else {
            let neg = graph::call(m, BuiltinId::Neg, &[safe]);
            let softplus = graph::call(m, BuiltinId::Softplus, &[neg]);
            return graph::call(m, BuiltinId::Neg, &[softplus]);
        };
        m.alloc(Node::Call(Call {
            head: CallHead::User(log_ndtr),
            args: Box::new([safe]),
            named: Box::default(),
            inputs: None,
        }))
    };
    let (bound_lo, bound_hi) = (lo, hi);
    let lo = standardized_bound(m, mu, sigma, lo);
    let hi = standardized_bound(m, mu, sigma, hi);
    let log_mass = if static_real(m, bound_lo) == Some(f64::NEG_INFINITY) {
        apply(m, hi)
    } else if static_real(m, bound_hi) == Some(f64::INFINITY) {
        let reflected = graph::call(m, BuiltinId::Neg, &[lo]);
        apply(m, reflected)
    } else {
        symmetric_log_mass_difference(m, lo, hi, bound_hi, compact_difference, apply)
    };
    let nan_lo = graph::call(m, BuiltinId::Isnan, &[bound_lo]);
    let nan_hi = graph::call(m, BuiltinId::Isnan, &[bound_hi]);
    let nan_bound = graph::call(m, BuiltinId::Lor, &[nan_lo, nan_hi]);
    let valid_bounds = graph::call(m, BuiltinId::Lnot, &[nan_bound]);
    let valid = graph::call(m, BuiltinId::Land, &[valid, valid_bounds]);
    let nan = real(m, f64::NAN);
    graph::call(m, BuiltinId::Ifelse, &[valid, log_mass, nan])
}

fn standardized_bound(m: &mut Module, mu: NodeId, sigma: NodeId, bound: NodeId) -> NodeId {
    if static_real(m, bound).is_some_and(f64::is_infinite) {
        return bound;
    }
    // Keep infinite endpoints out of location and scale arithmetic. A NaN
    // endpoint is masked here and restored by the caller after the CDF call.
    let finite = graph::call(m, BuiltinId::Isfinite, &[bound]);
    let safe = graph::call(m, BuiltinId::Ifelse, &[finite, bound, mu]);
    let difference = graph::call(m, BuiltinId::Sub, &[safe, mu]);
    let finite_z = graph::call(m, BuiltinId::Divide, &[difference, sigma]);
    let nan = graph::call(m, BuiltinId::Isnan, &[bound]);
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let endpoint = graph::call(m, BuiltinId::Ifelse, &[nan, zero, bound]);
    graph::call(m, BuiltinId::Ifelse, &[finite, finite_z, endpoint])
}

fn symmetric_log_mass_difference(
    m: &mut Module,
    lo: NodeId,
    hi: NodeId,
    bound_hi: NodeId,
    compact_difference: bool,
    log_cdf: impl Fn(&mut Module, NodeId) -> NodeId,
) -> NodeId {
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let reflected = graph::call(m, BuiltinId::Gt, &[lo, zero]);
    let neg_lo = graph::call(m, BuiltinId::Neg, &[lo]);
    let neg_hi = graph::call(m, BuiltinId::Neg, &[hi]);
    // Reflect positive intervals before subtraction to keep two small tails
    // instead of two probabilities rounded to one.
    let x = graph::call(m, BuiltinId::Ifelse, &[reflected, neg_lo, hi]);
    let y = graph::call(m, BuiltinId::Ifelse, &[reflected, neg_hi, lo]);
    // With an unbounded upper endpoint, the mass is a single reflected tail
    // regardless of the sign of the lower endpoint.
    let lower_inf = m.alloc(Node::Lit(Scalar::Real(f64::NEG_INFINITY)));
    let positive = graph::call(m, BuiltinId::Gt, &[bound_hi, zero]);
    let infinite = graph::call(m, BuiltinId::Isinf, &[bound_hi]);
    let no = m.alloc(Node::Lit(Scalar::Bool(false)));
    let right = graph::call(m, BuiltinId::Ifelse, &[infinite, positive, no]);
    let x = graph::call(m, BuiltinId::Ifelse, &[right, neg_lo, x]);
    let y = graph::call(m, BuiltinId::Ifelse, &[right, lower_inf, y]);
    let log_x = log_cdf(m, x);
    let log_y = log_cdf(m, y);
    log_cdf_difference(m, log_x, log_y, compact_difference)
}

fn log_cdf_difference(
    m: &mut Module,
    log_x: NodeId,
    log_y: NodeId,
    compact_difference: bool,
) -> NodeId {
    if compact_difference {
        return graph::call(m, BuiltinId::LogCdfDifference, &[log_x, log_y]);
    }
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let difference = graph::call(m, BuiltinId::Sub, &[log_y, log_x]);
    let nonempty = graph::call(m, BuiltinId::Lt, &[difference, zero]);
    let minus_one = m.alloc(Node::Lit(Scalar::Real(-1.0)));
    let safe = graph::call(m, BuiltinId::Ifelse, &[nonempty, difference, minus_one]);
    let log_ratio_complement = graph::call(m, BuiltinId::Log1mexp, &[safe]);
    let log_mass = graph::call(m, BuiltinId::Add, &[log_x, log_ratio_complement]);
    let neg_inf = m.alloc(Node::Lit(Scalar::Real(f64::NEG_INFINITY)));
    graph::call(m, BuiltinId::Ifelse, &[nonempty, log_mass, neg_inf])
}

fn normal_log_cdf_member(m: &mut Module) -> NodeId {
    let is_special_functions = |id| {
        graph::expect_call(m, id, BuiltinId::StandardModule)
            .and_then(|call| call.args.first())
            .is_some_and(|&arg| matches!(m.node(arg), Node::Lit(Scalar::Str(name)) if name.as_ref() == StdModule::SpecialFunctions.name()))
    };
    let alias = m
        .bindings()
        .find_map(|(_, binding)| is_special_functions(binding.rhs).then_some(binding.name));
    let alias = alias.unwrap_or_else(|| {
        let alias = (0..)
            .find_map(|index| {
                let name = m.intern(&format!("_normal_special_{index}"));
                m.binding_by_name(name).is_none().then_some(name)
            })
            .unwrap();
        let module = m.alloc(Node::Lit(Scalar::Str(
            StdModule::SpecialFunctions.name().into(),
        )));
        let version = m.alloc(Node::Lit(Scalar::Str(
            StdModule::SpecialFunctions.version().into(),
        )));
        let rhs = graph::call(m, BuiltinId::StandardModule, &[module, version]);
        m.add_binding(flatppl_core::Binding {
            name: alias,
            rhs,
            doc: None,
            public: false,
            synthetic: true,
        });
        alias
    });
    flatppl_core::graph::member_ref(
        m,
        alias,
        MemberId::SpecialFunctions(members::SpecialFunctions::LogNdtr),
    )
}

/// A finite point inside the support of `base`. A CDF's derivatives can be
/// infinite on a support boundary, so the placeholder avoids the boundary too.
fn interior_point(m: &mut Module, base: NodeId) -> NodeId {
    let Some((lo, hi)) = bounds(m, base) else {
        return m.alloc(Node::Lit(Scalar::Real(0.0)));
    };
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    match (static_real(m, lo), static_real(m, hi)) {
        (Some(lo), Some(hi)) => {
            let point = match (lo.is_finite(), hi.is_finite()) {
                (true, true) => 0.5 * (lo + hi),
                (true, false) => lo + 1.0,
                (false, true) => hi - 1.0,
                (false, false) => 0.0,
            };
            m.alloc(Node::Lit(Scalar::Real(point)))
        }
        (_, Some(hi)) if hi == f64::INFINITY => graph::call(m, BuiltinId::Add, &[lo, one]),
        (Some(lo), _) if lo == f64::NEG_INFINITY => graph::call(m, BuiltinId::Sub, &[hi, one]),
        _ => {
            let sum = graph::call(m, BuiltinId::Add, &[lo, hi]);
            let half = m.alloc(Node::Lit(Scalar::Real(0.5)));
            graph::call(m, BuiltinId::Mul, &[half, sum])
        }
    }
}

/// For nu=2m, the smaller Student-t tail is I_p(m,m), where
/// p=(1-|x|/sqrt(nu+x*x))/2. Integer beta tails are finite binomial sums.
fn student_t_log_mass(m: &mut Module, input: NodeId, lo: NodeId, hi: NodeId) -> Option<NodeId> {
    let nu = static_real(m, find_field(m, input, "nu")?)?;
    // Bound source-driven expansion, as for the integer Gamma rule below.
    if !(2.0..=128.0).contains(&nu) || nu % 2.0 != 0.0 {
        return None;
    }
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    // Reflect positive intervals so small masses do not subtract CDFs near one.
    let positive = graph::call(m, BuiltinId::Ge, &[lo, zero]);
    let neg_hi = graph::call(m, BuiltinId::Neg, &[hi]);
    let neg_lo = graph::call(m, BuiltinId::Neg, &[lo]);
    let left = graph::call(m, BuiltinId::Ifelse, &[positive, neg_hi, lo]);
    let right = graph::call(m, BuiltinId::Ifelse, &[positive, neg_lo, hi]);
    let left = even_student_t_cdf(m, nu as usize, left);
    let right = even_student_t_cdf(m, nu as usize, right);
    let mass = graph::call(m, BuiltinId::Sub, &[right, left]);
    Some(log_nonnegative_mass(m, mass))
}

fn even_student_t_cdf(m: &mut Module, nu: usize, x: NodeId) -> NodeId {
    if let Some(x) = static_real(m, x)
        && (x == 0.0 || x.is_infinite())
    {
        let cdf = if x < 0.0 {
            0.0
        } else if x > 0.0 {
            1.0
        } else {
            0.5
        };
        return m.alloc(Node::Lit(Scalar::Real(cdf)));
    }
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    let half = m.alloc(Node::Lit(Scalar::Real(0.5)));
    let root_nu = m.alloc(Node::Lit(Scalar::Real((nu as f64).sqrt())));
    let negative = graph::call(m, BuiltinId::Lt, &[x, zero]);
    let neg_x = graph::call(m, BuiltinId::Neg, &[x]);
    // Select a side at zero: abs'(0)=0 would erase the CDF's nonzero derivative.
    let magnitude = graph::call(m, BuiltinId::Ifelse, &[negative, neg_x, x]);
    let finite = graph::call(m, BuiltinId::Isfinite, &[x]);
    let magnitude = graph::call(m, BuiltinId::Ifelse, &[finite, magnitude, zero]);
    let scaled = graph::call(m, BuiltinId::Divide, &[magnitude, root_nu]);
    let squared = graph::call(m, BuiltinId::Mul, &[scaled, scaled]);
    let denominator = graph::call(m, BuiltinId::Add, &[one, squared]);
    let cosine_squared = graph::call(m, BuiltinId::Divide, &[one, denominator]);
    let cosine = graph::call(m, BuiltinId::Sqrt, &[cosine_squared]);
    let sine = graph::call(m, BuiltinId::Mul, &[scaled, cosine]);
    let denominator = graph::call(m, BuiltinId::Add, &[one, sine]);
    let numerator = graph::call(m, BuiltinId::Mul, &[half, cosine_squared]);
    // Equivalent to (1-sine)/2 without cancellation in the tail.
    let p = graph::call(m, BuiltinId::Divide, &[numerator, denominator]);
    let q = graph::call(m, BuiltinId::Sub, &[one, p]);
    let order = nu / 2;
    let mut term = one;
    for j in 1..=order {
        let coefficient = m.alloc(Node::Lit(Scalar::Real((order - 1 + j) as f64 / j as f64)));
        let factor = graph::call(m, BuiltinId::Mul, &[coefficient, p]);
        term = graph::call(m, BuiltinId::Mul, &[term, factor]);
    }
    for _ in 1..order {
        term = graph::call(m, BuiltinId::Mul, &[term, q]);
    }
    let mut tail = term;
    let ratio = graph::call(m, BuiltinId::Divide, &[p, q]);
    for j in order..nu - 1 {
        let coefficient = m.alloc(Node::Lit(Scalar::Real(
            (nu - 1 - j) as f64 / (j + 1) as f64,
        )));
        let factor = graph::call(m, BuiltinId::Mul, &[coefficient, ratio]);
        term = graph::call(m, BuiltinId::Mul, &[term, factor]);
        tail = graph::call(m, BuiltinId::Add, &[tail, term]);
    }
    let complement = graph::call(m, BuiltinId::Sub, &[one, tail]);
    let cdf = graph::call(m, BuiltinId::Ifelse, &[negative, tail, complement]);
    let positive = graph::call(m, BuiltinId::Gt, &[x, zero]);
    // A nonfinite input with neither sign is already NaN; propagate it.
    let nonfinite = graph::call(m, BuiltinId::Ifelse, &[positive, one, x]);
    let nonfinite = graph::call(m, BuiltinId::Ifelse, &[negative, zero, nonfinite]);
    graph::call(m, BuiltinId::Ifelse, &[finite, cdf, nonfinite])
}

/// Integer-shape Gamma survival: exp(-z) * sum(z^j/j!), z = rate*x.
/// DLMF 8.4.10–11. Keep the mass in log space, including far-tail truncation.
fn erlang_log_survival(m: &mut Module, input: NodeId, x: NodeId) -> Option<NodeId> {
    let shape = static_real(m, find_field(m, input, "shape")?)?;
    // Bound source-driven graph expansion. Other shapes retain the CDF path.
    if !(1.0..=128.0).contains(&shape) || shape.fract() != 0.0 {
        return None;
    }
    let rate = find_field(m, input, "rate")?;
    let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
    let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
    let positive = graph::call(m, BuiltinId::Gt, &[x, zero]);
    let finite = graph::call(m, BuiltinId::Isfinite, &[x]);
    let interior = graph::call(m, BuiltinId::Land, &[positive, finite]);
    let safe_x = graph::call(m, BuiltinId::Ifelse, &[interior, x, one]);
    let z = graph::call(m, BuiltinId::Mul, &[rate, safe_x]);
    let log_polynomial = if shape == 1.0 {
        zero
    } else if shape == 2.0 {
        graph::call(m, BuiltinId::Log1p, &[z])
    } else {
        let log_z = graph::call(m, BuiltinId::Log, &[z]);
        let mut terms = vec![zero];
        let mut log_factorial = 0.0;
        for j in 1..shape as usize {
            log_factorial += (j as f64).ln();
            let power = m.alloc(Node::Lit(Scalar::Real(j as f64)));
            let constant = m.alloc(Node::Lit(Scalar::Real(log_factorial)));
            let power = graph::call(m, BuiltinId::Mul, &[power, log_z]);
            terms.push(graph::call(m, BuiltinId::Sub, &[power, constant]));
        }
        let terms = graph::call(m, BuiltinId::Vector, &terms);
        graph::call(m, BuiltinId::Logsumexp, &[terms])
    };
    let log_mass = graph::call(m, BuiltinId::Sub, &[log_polynomial, z]);
    let neg_inf = m.alloc(Node::Lit(Scalar::Real(f64::NEG_INFINITY)));
    let positive_mass = graph::call(m, BuiltinId::Ifelse, &[finite, log_mass, neg_inf]);
    Some(graph::call(
        m,
        BuiltinId::Ifelse,
        &[positive, positive_mass, zero],
    ))
}

/// A conservative scalar support interval. Preserve dynamic interval endpoints.
fn bounds(m: &mut Module, measure: NodeId) -> Option<(NodeId, NodeId)> {
    let (node, _) = resolve_ref_chain(m, measure);
    if !continuous(m, node)
        || !matches!(m.type_of(node), Some(Type::Measure { domain, .. })
        if matches!(domain.as_ref(), Type::Scalar(ScalarType::Real)))
    {
        return None;
    }
    if let Node::Call(c) = m.node(node).clone()
        && let CallHead::Builtin(head) = c.head
    {
        match m.resolve(head) {
            "Pareto" => {
                let (_, parameters) = split_kernel_constructor(m, node)?;
                let lo = find_kwarg(m, &parameters, "scale")?;
                return Some((lo, m.alloc(Node::Lit(Scalar::Real(f64::INFINITY)))));
            }
            "VonMises" => {
                return Some((
                    m.alloc(Node::Lit(Scalar::Real(-std::f64::consts::PI))),
                    m.alloc(Node::Lit(Scalar::Real(std::f64::consts::PI))),
                ));
            }
            _ => (),
        }
        let support = match m.resolve(head) {
            "truncate" => c.args.get(1).copied(),
            "Lebesgue" | "Uniform" => named_or_positional(m, &c, "support"),
            "weighted" | "logweighted" if c.args.len() >= 2 => {
                return bounds(m, c.args[1]);
            }
            "normalize" if c.args.len() == 1 => return bounds(m, c.args[0]),
            _ => None,
        };
        if let Some(set) = support {
            let (set, _) = resolve_ref_chain(m, set);
            if let Some(interval) = graph::expect_call(m, set, BuiltinId::Interval)
                && interval.args.len() == 2
            {
                let (mut lo, mut hi) = (interval.args[0], interval.args[1]);
                if head == BuiltinId::Truncate {
                    let (base_lo, base_hi) = bounds(m, c.args[0])?;
                    lo = graph::call(m, BuiltinId::Max, &[lo, base_lo]);
                    hi = graph::call(m, BuiltinId::Min, &[hi, base_hi]);
                    hi = graph::call(m, BuiltinId::Max, &[lo, hi]);
                }
                return Some((lo, hi));
            }
        }
    }
    let (lo, hi) = match m.valueset_of(node)? {
        ValueSet::Reals => (f64::NEG_INFINITY, f64::INFINITY),
        ValueSet::PosReals | ValueSet::NonNegReals => (0.0, f64::INFINITY),
        ValueSet::UnitInterval => (0.0, 1.0),
        ValueSet::Interval(lo, hi) => (*lo, *hi),
        _ => return None,
    };
    Some((
        m.alloc(Node::Lit(Scalar::Real(lo))),
        m.alloc(Node::Lit(Scalar::Real(hi))),
    ))
}

/// A real support does not prove absolute continuity: Dirac and mixtures can
/// have atoms there. Admit only constructors with a scalar Lebesgue density.
fn continuous(m: &Module, measure: NodeId) -> bool {
    let (node, _) = resolve_ref_chain(m, measure);
    let Node::Call(c) = m.node(node) else {
        return false;
    };
    let CallHead::Builtin(head) = c.head else {
        return false;
    };
    match m.resolve(head) {
        "Lebesgue" | "Uniform" | "Normal" | "Exponential" | "Gamma" | "InverseGamma" | "Beta"
        | "StudentT" | "Cauchy" | "Laplace" | "Logistic" | "LogNormal" | "Weibull" | "Rayleigh"
        | "ChiSquared" | "GeneralizedNormal" | "Pareto" | "VonMises" => true,
        "weighted" | "logweighted" if c.args.len() >= 2 => continuous(m, c.args[1]),
        "truncate" | "normalize" => c.args.first().is_some_and(|&base| continuous(m, base)),
        _ => false,
    }
}
