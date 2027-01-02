//! Document -> Module orchestration.
//!
//! This is a model-only importer: it lowers an HS3 document's model blocks
//! (`distributions`, `functions`, `domains`, `parameter_points`, `data`,
//! `likelihoods`) to a FlatPPL module. An HS3 `analyses` / bayesupdate block
//! (inference configuration — POI, priors, calculator choice; §12:147) is
//! intentionally NOT imported: it is layered on top of the model rather than
//! part of it. Such a block is silently passed over rather than rejected, since
//! real HS3 files routinely bundle one alongside the model.
use crate::dist_spec;
use crate::distribution::{
    RefMeasure, VariateName, emit_distribution, emit_product, field_node, needs_hepphys,
    product_factors, product_shared_variate, reference_measure, variate_name,
};
use crate::error::check_binding_name;
use crate::error::{Error, Result};
use crate::expr;
use crate::model::{Datum, Distribution, Document, Function};
use crate::presets::{emit_domain, emit_parameter_point};
use flatppl_convert::Builder;
use flatppl_core::{Module, NodeId, StdModule};
use flatppl_pyhf::{HistFactory, Modifier};
use std::collections::{BTreeMap, BTreeSet};

#[path = "legacy_calculus.rs"]
mod calculus;

pub fn document_to_module(doc: &Document, clip_shapes: bool) -> Result<Module> {
    reject_unsupported(doc)?;

    let mut m = Module::new();
    // Stamp the targeted FlatPPL language version first, so `flatppl_compat`
    // leads the generated module (spec §11).
    Builder::new(&mut m).stamp_compat();
    let dist_names: BTreeSet<&str> = doc.distributions.iter().map(|d| d.name.as_str()).collect();
    // Names defined in the `functions` block — these are deterministic bindings, not free params.
    let fn_names: BTreeSet<&str> = doc.functions.iter().map(|f| f.name.as_str()).collect();

    // Names of native histfactory_dist distributions; these are assembled by the
    // pyhf-shared channel path, not emitted as ordinary distributions or wrapped
    // by the generic likelihood emitter.
    let histfactory_names: BTreeSet<&str> = doc
        .distributions
        .iter()
        .filter(|d| d.kind == "histfactory_dist")
        .map(|d| d.name.as_str())
        .collect();

    // 1.  Free-parameter declarations.
    declare_free_params(&mut m, doc, &dist_names, &fn_names)?;
    // 1b. Functions block → deterministic bindings.
    let function_parameters = emit_functions(&mut m, doc)?;
    // 2.  Distributions → bindings (relabel with the variate).
    emit_distributions(&mut m, doc, &function_parameters)?;
    // 2b. Native histfactory_dist distributions → channel assembly (pyhf-shared).
    emit_histfactory_channels(&mut m, doc, clip_shapes)?;
    // 3.  Presets (domains, parameter_points).
    emit_presets(&mut m, doc);
    // 3b. Embedded `data` → `<name> = table(...)` + `<name>_domain = cartprod(...)`.
    crate::data::emit_data(&mut m, doc)?;
    // 4.  Likelihoods (observe the embedded tables emitted in 3b).
    emit_likelihoods(&mut m, doc, &histfactory_names)?;

    Ok(m)
}

/// Reject documents carrying constructs outside this importer's supported
/// subset before any lowering begins.
///
/// Guards, in order: every source name that becomes a top-level binding is a
/// legal FlatPPL name; no two of them collide; and no name array has a
/// non-string entry.
///
/// The duplicate check covers EVERY block that becomes a top-level binding, not
/// just distributions and functions. They share one output namespace, so a
/// distribution and a parameter point both named `g` used to emit
/// `g = Normal(…)` followed by `g = record(…)` in one module.
///
/// NOTE: a document's HS3 `analyses` / bayesupdate block (§12:147) is
/// intentionally NOT imported and NOT an error. `analyses` is inference
/// configuration (POI, priors, calculator choice) layered on top of the model,
/// not part of the model itself; this is a model-only importer, so an
/// `analyses` block — which real HS3 files routinely bundle alongside the model
/// (see the paper §A.1–A.3 examples) — is silently passed over. The
/// `Document::analyses` field is still parsed so its presence is observable, but
/// the rest of the document lowers normally regardless of it.
fn reject_unsupported(doc: &Document) -> Result<()> {
    // (block label, name). `data` also emits `<name>_domain`, checked below.
    let named_blocks = doc
        .distributions
        .iter()
        .map(|d| ("distribution", d.name.as_str()))
        .chain(doc.functions.iter().map(|f| ("function", f.name.as_str())))
        .chain(doc.domains.iter().map(|d| ("domain", d.name.as_str())))
        .chain(
            doc.parameter_points
                .iter()
                .map(|p| ("parameter point", p.name.as_str())),
        )
        .chain(doc.data.iter().map(|d| ("dataset", d.name.as_str())))
        .chain(
            doc.likelihoods
                .iter()
                .map(|l| ("likelihood", l.name.as_str())),
        );

    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for (what, name) in named_blocks {
        check_binding_name(name, what)?;
        if !seen.insert(name) {
            return Err(Error::Unsupported(format!(
                "duplicate binding name `{name}`: two HS3 blocks emit a top-level `{name}`"
            )));
        }
    }
    // A dataset also emits `<name>_domain`, so that name is taken too.
    for d in &doc.data {
        let domain = format!("{}_domain", d.name);
        if seen.contains(domain.as_str()) {
            return Err(Error::Unsupported(format!(
                "duplicate binding name `{domain}`: dataset `{}` emits it alongside another \
                 block of the same name",
                d.name
            )));
        }
    }
    for d in &doc.distributions {
        crate::distribution::check_name_arrays(d)?;
    }
    Ok(())
}

/// Build a lookup from observed-variable name → `(min, max)` over the
/// document's `domains` block. Used to resolve a distribution variate's support
/// (e.g. for `uniform_dist`).
///
/// When a domain named `default_domain` is present it is the variate support;
/// all other `domains` entries are treated as RooFit named sub-ranges
/// (fit/integration/plot ranges) and are not consulted for support resolution.
///
/// Without `default_domain`, all domains are merged: the same observable may
/// appear in more than one `domains` entry as long as the bounds agree. Two
/// axes naming the same observable with *conflicting* `(min, max)` are
/// contradictory — silently keeping the last would pick an arbitrary support —
/// so this is rejected.
fn domain_bounds(doc: &Document) -> Result<BTreeMap<&str, (f64, f64)>> {
    let mut map: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
    if let Some(d) = doc.domains.iter().find(|d| d.name == "default_domain") {
        // A named default domain IS the variate support. Other `domains` entries
        // are RooFit named sub-ranges (fit/integration/plot), NOT redefinitions —
        // do not consult them here, so they never "conflict".
        for ax in &d.axes {
            let (Some(min), Some(max)) = (ax.min, ax.max) else {
                continue;
            };
            map.insert(ax.name.as_str(), (min, max));
        }
        return Ok(map);
    }
    // No default_domain: preserve the existing guard — merge all domains' axes and
    // reject the same observable bound to *different* bounds (not last-wins).
    for d in &doc.domains {
        for ax in &d.axes {
            // A `uniform_dist` support needs both bounds; an axis missing one
            // (RooFit omits a bound for an unbounded parameter) can't define a
            // proper support, so it is not recorded here — a `uniform_dist` over
            // it then fails with the clear "no declared domain" error. (The
            // `domains` preset still emits the axis, with ±∞ for the open side.)
            let (Some(min), Some(max)) = (ax.min, ax.max) else {
                continue;
            };
            let bounds = (min, max);
            match map.insert(ax.name.as_str(), bounds) {
                Some(prev) if prev != bounds => {
                    return Err(Error::Unsupported(format!(
                        "observable `{}` has conflicting domain bounds: {:?} vs {:?}",
                        ax.name, prev, bounds
                    )));
                }
                _ => {}
            }
        }
    }
    Ok(map)
}

/// Walk an array-valued distribution field for string-valued parameter
/// references and declare each previously-undeclared one as a free parameter
/// `name = elementof(<set_name>)`. Names that already denote a distribution, a
/// function, or an already-declared parameter are skipped. Non-string array
/// entries (numeric literals) are left alone.
fn declare_array_params(
    b: &mut Builder,
    arr: &[serde_json::Value],
    set_name: &str,
    dist_names: &BTreeSet<&str>,
    fn_names: &BTreeSet<&str>,
    declared: &mut BTreeSet<String>,
) -> Result<()> {
    for elem in arr {
        if let Some(name) = elem.as_str() {
            // A numeric literal written as a string (e.g. "1.0") is a constant
            // coefficient, not a parameter name — `field_node` lowers it to a
            // literal, so it must NOT be declared as a free `elementof` binding
            // (which would emit an invalid `1.0 = elementof(...)` statement).
            if name.parse::<f64>().is_ok() {
                continue;
            }
            if dist_names.contains(name) || fn_names.contains(name) || declared.contains(name) {
                continue;
            }
            check_binding_name(name, "free parameter")?;
            let set = b.call_head(set_name);
            b.bind_set(name, set);
            declared.insert(name.to_string());
        }
    }
    Ok(())
}

/// Step 1: declare free parameters — string-valued distribution fields (other
/// than the variate) that name neither another distribution nor a function.
/// Each becomes `name = elementof(<natural-domain set>)`.
/// The set of observable variable names in the document: every distribution's
/// variate plus every dataset axis name. Used to tell an observable apart from a
/// free parameter when inferring the variable a generic expression is a function
/// of — an observable can also appear in `parameter_points` (as its
/// reference-point value), so `parameter_points` membership is not a reliable
/// signal.
fn observable_names(doc: &Document) -> BTreeSet<String> {
    let mut obs: BTreeSet<String> = BTreeSet::new();
    for d in &doc.distributions {
        match variate_name(d) {
            Some(VariateName::Single(v)) => {
                obs.insert(v);
            }
            Some(VariateName::Multiple(ns)) => obs.extend(ns),
            None => {}
        }
    }
    for dt in &doc.data {
        for ax in &dt.axes {
            obs.insert(ax.name.clone());
        }
    }
    obs
}

/// The single observable an HS3 generic `expression` is a function of: the first
/// free identifier (in source order) that names an observable. `None` when the
/// expression references no observable (a function of parameters only — e.g.
/// `-tau`), which is emitted as a bare scalar binding rather than a lambda.
fn generic_observable(expression: &str, observables: &BTreeSet<String>) -> Option<String> {
    expr::free_identifiers(expression)
        .into_iter()
        .find(|id| observables.contains(id))
}

fn declare_free_params(
    m: &mut Module,
    doc: &Document,
    dist_names: &BTreeSet<&str>,
    fn_names: &BTreeSet<&str>,
) -> Result<()> {
    let mut declared: BTreeSet<String> = BTreeSet::new();
    {
        let mut b = Builder::new(m);
        for d in &doc.distributions {
            if d.kind == "histfactory_dist" {
                continue; // params declared by the channel assembler
            }
            // The variate field names an observed variable, not a free param.
            let variate_field = dist_spec::variate_field(&d.kind);
            for (field, v) in &d.extra {
                if field == variate_field {
                    continue;
                }
                // For multivariate_normal_dist, mean and covariances are arrays —
                // walk the array to find string-valued parameter references.
                if d.kind == "multivariate_normal_dist" {
                    if field == "mean" {
                        if let Some(arr) = v.as_array() {
                            let set = dist_spec::param_domain(&d.kind, "mean");
                            declare_array_params(
                                &mut b,
                                arr,
                                set,
                                dist_names,
                                fn_names,
                                &mut declared,
                            )?;
                        }
                        continue;
                    }
                    if field == "covariances" {
                        // 2-D array — skip; covariance entries are typically literals
                        continue;
                    }
                }
                // For mixture_dist, summands is an array of dist-names (not free params),
                // and coefficients is an array of weights — walk coefficients for symbolic names.
                if d.kind == "mixture_dist" {
                    if field == "summands" {
                        // summand names are distributions; skip (dist_names handles this)
                        continue;
                    }
                    if field == "coefficients" {
                        if let Some(arr) = v.as_array() {
                            // Mixture weights are in [0,1]; use reals as the default
                            // (HS3 domain declarations override).
                            declare_array_params(
                                &mut b,
                                arr,
                                "reals",
                                dist_names,
                                fn_names,
                                &mut declared,
                            )?;
                        }
                        continue;
                    }
                    if field == "extended" {
                        // boolean flag, not a parameter
                        continue;
                    }
                }
                // Skip expression-based distribution special fields.
                if matches!(
                    d.kind.as_str(),
                    "generic_dist" | "density_function_dist" | "log_density_function_dist"
                ) {
                    // `expression` is a formula string, not a param name.
                    // `function` is a reference to the functions block, not a free param.
                    if field == "expression" || field == "function" {
                        continue;
                    }
                }
                // Poisson-process distributions: skip structural/non-param fields and
                // handle array-valued `coefficients` / `expected` inline.
                if matches!(
                    d.kind.as_str(),
                    "rate_extended_dist"
                        | "rate_density_dist"
                        | "bincounts_extended_dist"
                        | "bincounts_density_dist"
                ) {
                    // `distribution` is a dist-name ref, `function` a function ref, `axes` structural.
                    if field == "distribution" || field == "function" || field == "axes" {
                        continue;
                    }
                }
                // polynomial_dist and chebychev_dist both carry a `coefficients`
                // array of (possibly symbolic) weights and an `x` variate field.
                if matches!(d.kind.as_str(), "polynomial_dist" | "chebychev_dist") {
                    if field == "coefficients" {
                        // Walk coefficient array for symbolic names.
                        if let Some(arr) = v.as_array() {
                            declare_array_params(
                                &mut b,
                                arr,
                                "reals",
                                dist_names,
                                fn_names,
                                &mut declared,
                            )?;
                        }
                        continue;
                    }
                    // `x` is the variate, skip.
                    if field == "x" {
                        continue;
                    }
                }
                if d.kind == "barlow_beeston_lite_poisson_constraint_dist" {
                    if field == "x" {
                        // x is an array of observed variable names, not free params.
                        continue;
                    }
                    if field == "expected" {
                        // Walk expected array for symbolic names.
                        if let Some(arr) = v.as_array() {
                            let set = dist_spec::param_domain(&d.kind, "expected");
                            declare_array_params(
                                &mut b,
                                arr,
                                set,
                                dist_names,
                                fn_names,
                                &mut declared,
                            )?;
                        }
                        continue;
                    }
                }
                // A string-valued field that is NOT a recognized parameter of
                // this kind is an unknown construct, not a free parameter — only
                // promote allowlisted fields (see dist_spec::is_known_field).
                if let Some(name) = v.as_str() {
                    if !dist_spec::is_known_field(&d.kind, field) {
                        return Err(Error::Unsupported(format!(
                            "distribution `{}` ({}) has unrecognized field `{field}`",
                            d.name, d.kind
                        )));
                    }
                    if dist_names.contains(name)
                        || fn_names.contains(name)
                        || declared.contains(name)
                    {
                        continue;
                    }
                    check_binding_name(name, "free parameter")?;
                    let set = b.call_head(dist_spec::param_domain(&d.kind, field)); // bare set constant
                    b.bind_set(name, set);
                    declared.insert(name.to_string());
                }
            }
        }
        // Free parameters referenced ONLY inside generic `expression` strings are
        // never seen by the field walk above (it explicitly skips the formula
        // fields). Identifiers in those expressions lower to `self_ref` nodes
        // resolved at module level, so each must have a module binding or the
        // emitted FlatPPL has an unresolved reference. Declare any such
        // identifier here.
        declare_generic_expr_params(&mut b, doc, dist_names, fn_names, &mut declared)?;
        // Free parameters named ONLY in a `functions` entry's operand arrays are
        // seen by neither walk above: the field walk covers `doc.distributions`
        // and the expression walk covers `expression` strings.
        declare_function_operand_params(&mut b, doc, dist_names, fn_names, &mut declared)?;
    }
    Ok(())
}

/// Declare free parameters named in a `functions` entry's operand arrays:
/// `coefficients` (polynomial), `summands` (sum), `factors` (product).
///
/// `declare_free_params` walks `doc.distributions`' string fields and
/// `declare_generic_expr_params` walks `expression` strings, so a name that
/// appears only here reached neither: rf301's
/// `{"type":"polynomial","coefficients":["a0","a1"],"x":"y"}` emitted
/// `fy = y -> polynomial([a0, a1], y)` over two unresolvable names.
/// `declare_array_params` does handle `coefficients`, but only for the
/// `polynomial_dist` / `chebychev_dist` / `mixture_dist` DISTRIBUTIONS.
///
/// The guards and the domain rule are [`declare_generic_expr_params`]'s, so the
/// two entry points cannot disagree about what counts as a parameter: an
/// operand is declared only when `parameter_points` lists it, and it is skipped
/// when it names a distribution, a function, or an observable. The observable
/// guard is load-bearing here in a way it is not for the coefficient arrays: a
/// `sum`'s operands legitimately include its bound variable (rf302's
/// `{"type":"sum","summands":["a0","y"]}`), and `y` is in `parameter_points`
/// too, as its reference-point value.
fn declare_function_operand_params(
    b: &mut Builder,
    doc: &Document,
    dist_names: &BTreeSet<&str>,
    fn_names: &BTreeSet<&str>,
    declared: &mut BTreeSet<String>,
) -> Result<()> {
    let bounds = domain_bounds(doc)?;
    let observables = observable_names(doc);
    let param_point_names: BTreeSet<&str> = doc
        .parameter_points
        .iter()
        .flat_map(|pp| pp.entries.iter().map(|e| e.name.as_str()))
        .collect();

    for f in &doc.functions {
        for key in ["coefficients", "summands", "factors"] {
            let Some(arr) = f.extra.get(key).and_then(|v| v.as_array()) else {
                continue;
            };
            for elem in arr {
                let Some(name) = elem.as_str() else { continue };
                // A numeric literal written as a string is a constant operand;
                // `field_node` lowers it to a literal, so declaring it would
                // emit an invalid `1.0 = elementof(...)`.
                if name.parse::<f64>().is_ok()
                    || dist_names.contains(name)
                    || fn_names.contains(name)
                    || observables.contains(name)
                    || declared.contains(name)
                    || !param_point_names.contains(name)
                {
                    continue;
                }
                check_binding_name(name, "free parameter")?;
                let set = match bounds.get(name) {
                    Some(&(lo, hi)) => {
                        let lo = b.lit_real(lo);
                        let hi = b.lit_real(hi);
                        b.call("interval", &[lo, hi])
                    }
                    None => b.call_head("reals"),
                };
                b.bind_set(name, set);
                declared.insert(name.to_string());
            }
        }
    }
    Ok(())
}

/// Declare free parameters that appear ONLY inside generic `expression` strings
/// (`generic_function`, `generic_dist`, and — defensively — the inline
/// `expression` of `density_function_dist`/`log_density_function_dist`).
///
/// An identifier is declared `name = elementof(<set>)` when it:
///   - is listed in some `parameter_points` entry (i.e. it is a real model
///     parameter, not a typo or an inlined math symbol),
///   - is not already declared,
///   - does not name a distribution, a function, or an observable/variate, and
///   - is not the generic lambda's bound variable (the observable name).
///
/// The set is `interval(lo, hi)` when the name has a `domains` axis, else
/// `reals`. Discovery is order-deterministic (distributions then functions, each
/// in document order; identifiers in first-occurrence order).
fn declare_generic_expr_params(
    b: &mut Builder,
    doc: &Document,
    dist_names: &BTreeSet<&str>,
    fn_names: &BTreeSet<&str>,
    declared: &mut BTreeSet<String>,
) -> Result<()> {
    let bounds = domain_bounds(doc)?;

    // Names that denote observables (a distribution variate or a data axis),
    // never free params — even if they also appear in parameter_points.
    let observables = observable_names(doc);

    // Names declared in some parameter_points entry — the authoritative list of
    // real model parameters. An expression identifier not in here is either an
    // observable (handled above) or out of scope to declare.
    let param_point_names: BTreeSet<&str> = doc
        .parameter_points
        .iter()
        .flat_map(|pp| pp.entries.iter().map(|e| e.name.as_str()))
        .collect();

    // (expression, bound-variable name) pairs to scan, in deterministic order.
    let mut sources: Vec<(&str, &str)> = Vec::new();
    // generic_dist / density_function_dist / log_density_function_dist inline
    // expressions (the latter two normally carry only a `function` ref, but an
    // inline `expression`, if present, is scanned too).
    for d in &doc.distributions {
        if matches!(
            d.kind.as_str(),
            "generic_dist" | "density_function_dist" | "log_density_function_dist"
        ) && let Some(expr) = d.extra.get("expression").and_then(|v| v.as_str())
        {
            // generic_dist lowers over the hardcoded observable `x`.
            sources.push((expr, "x"));
        }
    }
    // generic_function expressions, over their declared bound variable.
    for f in &doc.functions {
        if matches!(f.kind.as_str(), "generic_function" | "generic")
            && let Some(expr) = f.extra.get("expression").and_then(|v| v.as_str())
        {
            let obs_name = f
                .extra
                .get("variables")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
                .or_else(|| f.extra.get("x").and_then(|v| v.as_str()))
                .unwrap_or("x");
            sources.push((expr, obs_name));
        }
    }

    for (expr, bound_var) in sources {
        for name in expr::free_identifiers(expr) {
            if name == bound_var
                || dist_names.contains(name.as_str())
                || fn_names.contains(name.as_str())
                || observables.contains(&name)
                || declared.contains(&name)
            {
                continue;
            }
            // Only declare names the model actually lists as parameters.
            if !param_point_names.contains(name.as_str()) {
                continue;
            }
            check_binding_name(&name, "free parameter")?;
            let set = match bounds.get(name.as_str()) {
                Some(&(lo, hi)) => {
                    let lo = b.lit_real(lo);
                    let hi = b.lit_real(hi);
                    b.call("interval", &[lo, hi])
                }
                None => b.call_head("reals"),
            };
            b.bind_set(&name, set);
            declared.insert(name);
        }
    }
    Ok(())
}

/// Return true if `expr` contains an `erf` or `erfc` function call.
///
/// Uses a boundary-aware token check: the name must not be immediately preceded
/// by an ASCII identifier character (letter, digit, or `_`), so `xerf(` is not
/// a false positive while `erf(` and `erfc(` are. A plain substring match on
/// `"erf("` would also match inside a longer name — the boundary guard prevents
/// that at negligible cost.
fn expr_uses_specfun(expr: &str) -> bool {
    let bytes = expr.as_bytes();
    for name in &["erfc(", "erf("] {
        let needle = name.as_bytes();
        let nlen = needle.len();
        let mut i = 0;
        while i + nlen <= bytes.len() {
            if bytes[i..i + nlen] == *needle {
                // Guard: preceding byte must not be an identifier character.
                let ok = i == 0
                    || !{
                        let b = bytes[i - 1];
                        b.is_ascii_alphanumeric() || b == b'_'
                    };
                if ok {
                    return true;
                }
            }
            i += 1;
        }
    }
    false
}

/// Return true if any expression string in the document uses `erf` or `erfc`.
fn doc_uses_specfun(doc: &Document) -> bool {
    // Scan generic_function expressions.
    for f in &doc.functions {
        if matches!(f.kind.as_str(), "generic_function" | "generic")
            && let Some(expr) = f.extra.get("expression").and_then(|v| v.as_str())
            && expr_uses_specfun(expr)
        {
            return true;
        }
    }
    // Scan generic_dist / density_function_dist / log_density_function_dist inline expressions.
    for d in &doc.distributions {
        if matches!(
            d.kind.as_str(),
            "generic_dist" | "density_function_dist" | "log_density_function_dist"
        ) && let Some(expr) = d.extra.get("expression").and_then(|v| v.as_str())
            && expr_uses_specfun(expr)
        {
            return true;
        }
    }
    false
}

/// Step 1b: lower each `functions` block entry to a deterministic binding.
#[derive(Default)]
struct FunctionBindings {
    parameters: BTreeMap<String, NodeId>,
    calculus_axes: BTreeMap<String, String>,
}

fn emit_functions(m: &mut Module, doc: &Document) -> Result<FunctionBindings> {
    let observables = observable_names(doc);
    let mut bindings = FunctionBindings::default();
    let mut b = Builder::new(m);
    // Bind the special-functions standard module once if any expression uses erf/erfc.
    if doc_uses_specfun(doc)
        || doc.functions.iter().any(|f| {
            f.kind == "integral"
                || (f.kind == "derivative" && f.extra.contains_key("normalization"))
        })
    {
        flatppl_pyhf::bind_standard_module(&mut b, "specfun", StdModule::SpecialFunctions);
    }
    for f in &doc.functions {
        if matches!(f.kind.as_str(), "derivative" | "integral") {
            let axes = calculus::emit(&mut b, doc, f, &observables, &mut bindings.parameters)?;
            if let [axis] = axes.as_slice() {
                bindings.calculus_axes.insert(f.name.clone(), axis.clone());
            }
        } else {
            emit_function(&mut b, f, &observables, &mut bindings.parameters)?;
        }
    }
    Ok(bindings)
}

/// The observable record a conditional distribution over `obs` is normalized
/// against: every axis of the selected dataset, paired with its `(lo, hi)`
/// bounds from the document's `domains`, in dataset axis order. Axes without
/// declared bounds are dropped (no finite interval to integrate over).
///
/// A document may carry more than one dataset containing `obs` — e.g. a 2-D
/// conditional model scored on its own dataset AND folded (via `product_dist`)
/// into a wider dataset for a bigger joint model. Document order among such
/// datasets is arbitrary, so the dataset is chosen, in priority order:
///
/// 1. The dataset an HS3 `likelihoods` entry pairs with `dist_name` — the
///    document's own explicit pdf-to-data binding, when present.
/// 2. Among datasets containing `obs`, the one whose axis set exactly equals
///    `needed_axes` (`obs` plus every axis a conditioning parameter's function
///    depends on) — the dataset actually shaped for this conditional density,
///    not merely one that happens to include `obs` among extra axes meant for
///    a different (wider) distribution. Ties (two candidate datasets with the
///    same axis set) resolve to the first in document order via `.find` —
///    silently, same as tier 3. `needed_axes` itself can under-count: the
///    caller's `funcs_axis` records only the first observable identifier per
///    conditioning function (see its doc comment), so a function depending on
///    two distinct axes is seen as depending on one, and this tier can then
///    match a same-size wrong dataset or miss the true match entirely.
/// 3. The first dataset containing `obs`, in document order — the prior
///    behavior, safe as a last resort because it is only reached when no
///    dataset exactly matches, i.e. every fixture with a single dataset per
///    distribution (the common case) is unaffected.
///
/// Returns an empty vec when no dataset carries `obs`.
fn ordered_record_axes(
    doc: &Document,
    dist_name: &str,
    obs: &str,
    needed_axes: &BTreeSet<&str>,
    domains: &BTreeMap<&str, (f64, f64)>,
) -> Vec<(String, (f64, f64))> {
    let candidates: Vec<&Datum> = doc
        .data
        .iter()
        .filter(|ds| ds.axes.iter().any(|a| a.name == obs))
        .collect();

    let named = doc.likelihoods.iter().find_map(|lk| {
        let idx = lk.distributions.iter().position(|d| d == dist_name)?;
        let name = lk.data.get(idx)?.as_str()?;
        candidates.iter().copied().find(|ds| ds.name == name)
    });

    let dataset = named
        .or_else(|| {
            candidates.iter().copied().find(|ds| {
                ds.axes.len() == needed_axes.len()
                    && ds
                        .axes
                        .iter()
                        .all(|a| needed_axes.contains(a.name.as_str()))
            })
        })
        .or_else(|| candidates.first().copied());

    let Some(dataset) = dataset else {
        return Vec::new();
    };
    dataset
        .axes
        .iter()
        .filter_map(|a| {
            let bounds = *domains.get(a.name.as_str())?;
            Some((a.name.clone(), bounds))
        })
        .collect()
}

/// The observable a `functions` entry is a function OF, or `None` when it is a
/// function of parameters only.
///
/// ONE decision, deliberately shared by the two places that must agree: the
/// emission, which picks the lambda's bound variable, and `funcs_axis`, which
/// picks the argument a distribution field's application passes. If those
/// disagreed the emitted model would apply the function at the WRONG axis and
/// still type-check, so the rule lives here rather than being written twice.
///
/// Per kind, matching what `emit_function` emits:
/// - `generic_function`: an explicit `variables[0]`/`x` if the expression
///   actually references it, else the first free identifier naming an observable.
/// - `polynomial`: the `x` field (defaulting to `"x"`), which is the variable
///   `build_polynomial_fn` binds.
/// - `sum` / `product`: the first operand naming an observable, which is what
///   `fold_function` binds.
///
/// Only a name in `axis_set` is returned: a lambda over a non-observable is not
/// something a distribution field can be applied at.
fn function_observable<'a>(f: &'a Function, axis_set: &BTreeSet<&'a str>) -> Option<&'a str> {
    let in_axes = |name: &str| axis_set.get(name).copied();
    match f.kind.as_str() {
        "generic_function" | "generic" => {
            let expr = f.extra.get("expression").and_then(|v| v.as_str())?;
            let free = expr::free_identifiers(expr);
            let explicit = f
                .extra
                .get("variables")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
                .or_else(|| f.extra.get("x").and_then(|v| v.as_str()));
            match explicit {
                Some(v) if free.iter().any(|id| id == v) => in_axes(v),
                _ => free.into_iter().find_map(|id| in_axes(&id)),
            }
        }
        "polynomial" => in_axes(f.extra.get("x").and_then(|v| v.as_str()).unwrap_or("x")),
        "sum" | "product" => {
            let key = if f.kind == "sum" {
                "summands"
            } else {
                "factors"
            };
            f.extra
                .get(key)
                .and_then(|v| v.as_array())?
                .iter()
                .filter_map(|v| v.as_str())
                .find_map(in_axes)
        }
        _ => None,
    }
}

/// A mixture coefficient weights each component after normalization on the
/// observable range. A joint summand carries one such range per factor.
fn mixture_components<'a>(
    distributions: &BTreeMap<&'a str, &'a Distribution>,
) -> BTreeSet<&'a str> {
    let names = |d: &'a Distribution, field: &str| {
        d.extra
            .get(field)
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str())
    };
    let mut pending: Vec<_> = distributions
        .values()
        .filter(|d| d.kind == "mixture_dist")
        .flat_map(|d| names(d, "summands"))
        .collect();
    let mut components = BTreeSet::new();
    while let Some(name) = pending.pop() {
        if components.insert(name)
            && let Some(d) = distributions.get(name)
            && d.kind == "product_dist"
        {
            pending.extend(names(d, "factors"));
        }
    }
    components
}

/// Step 2: emit each non-histfactory distribution as a binding, wrapping with a
/// `relabel` over its variate. Binds the `hepphys` standard module once up front
/// if any distribution needs it and no histfactory channel path will bind it.
fn emit_distributions(m: &mut Module, doc: &Document, functions: &FunctionBindings) -> Result<()> {
    let function_parameters = &functions.parameters;
    let domains = domain_bounds(doc)?;
    let observables = observable_names(doc);
    // Conditional detection support. `axis_set` is every dataset observable axis;
    // `funcs_axis` maps each `generic_function` to the (first) observable axis its
    // expression depends on. A distribution whose parameter names such a function
    // of a DISTINCT (non-self) axis is conditional and lowers via emit_conditional.
    // "(first)" is a real gap, not just a parenthetical: a conditioning function of
    // TWO distinct axes is seen as depending on only one, so `ordered_record_axes`'s
    // `needed_axes` (built from this map) under-counts and its exact-match tier can
    // pick a same-size wrong dataset or miss the true match — see its doc comment.
    let axis_set: BTreeSet<&str> = observables.iter().map(String::as_str).collect();
    // EVERY function kind that lowers to a lambda over an observable, not just
    // `generic_function`. This map is what makes a distribution field naming a
    // function emit `fy(y)` rather than the bare `fy`, and what marks the
    // distribution conditional; a `polynomial`, `sum` or `product` entry used to
    // be invisible to both, so its name landed raw in a record field, which §04
    // forbids (rf301, rf302, rf303, rf305).
    let funcs_axis: BTreeMap<&str, &str> = doc
        .functions
        .iter()
        .filter_map(|f| {
            let axis = functions
                .calculus_axes
                .get(&f.name)
                .map(String::as_str)
                .or_else(|| function_observable(f, &axis_set))?;
            Some((f.name.as_str(), axis))
        })
        .collect();
    {
        let mut b = Builder::new(m);
        let needs_hp = doc
            .distributions
            .iter()
            .any(|d| d.kind != "histfactory_dist" && needs_hepphys(&d.kind));
        // Only bind hepphys here if no histfactory_dist is present (the histfactory path
        // binds it in step 2b).
        let has_histfactory = doc
            .distributions
            .iter()
            .any(|d| d.kind == "histfactory_dist");
        if needs_hp && !has_histfactory {
            flatppl_pyhf::emit_standard_module(&mut b);
        }
        // Bind the polynomials standard module once if any distribution uses chebychev_dist.
        let needs_poly = doc.distributions.iter().any(|d| d.kind == "chebychev_dist");
        if needs_poly {
            flatppl_pyhf::bind_standard_module(&mut b, "poly", StdModule::Polynomials);
        }
        // Resolve each distribution's variate once, so product_dist can classify
        // its factors (shared variate → density product, else independent joint).
        let dist_by_name: std::collections::BTreeMap<&str, &Distribution> = doc
            .distributions
            .iter()
            .map(|d| (d.name.as_str(), d))
            .collect();
        let mixture_parts = mixture_components(&dist_by_name);
        // Factors of a shared-variate product_dist are emitted as SCALAR measures
        // (no `relabel`): the pointwise density product is over the scalar
        // observable, and the §12 lowering scores it as `iid(prod, N)` over a bare
        // observation vector — a record-keyed (relabelled) factor cannot be
        // consumed by `iid` (which threads a flat value). The shared variate's
        // identity is still carried by the product's own classification.
        let shared_product_factors: std::collections::BTreeSet<&str> = doc
            .distributions
            .iter()
            .filter(|d| d.kind == "product_dist")
            .flat_map(|d| {
                let factors = product_factors(d);
                let fv: Vec<Option<VariateName>> = factors
                    .iter()
                    .map(|f| dist_by_name.get(f.as_str()).and_then(|fd| variate_name(fd)))
                    .collect();
                if product_shared_variate(&fv) {
                    factors
                } else {
                    Vec::new()
                }
            })
            .filter_map(|f| dist_by_name.get_key_value(f.as_str()).map(|(k, _)| *k))
            .collect();
        for d in &doc.distributions {
            if d.kind == "histfactory_dist" {
                continue;
            }
            // product_dist is composite: its form depends on the factors' variates.
            if d.kind == "product_dist" {
                // The factor list is immutable; build it once and reuse it for the
                // variate map, the measure map, and the emit (threaded below).
                let factors = product_factors(d);
                let factor_variates: Vec<Option<VariateName>> = factors
                    .iter()
                    .map(|f| dist_by_name.get(f.as_str()).and_then(|fd| variate_name(fd)))
                    .collect();
                let context = crate::distribution::CondCtx {
                    funcs: &funcs_axis,
                    parameters: function_parameters,
                };
                let mut axes = BTreeSet::new();
                let mut conditional = false;
                let mut children = Vec::new();
                for (n, variate) in factors.iter().zip(&factor_variates) {
                    if let Some(VariateName::Single(x)) = variate
                        && let Some(&child) = dist_by_name.get(n.as_str())
                    {
                        axes.insert(x.as_str());
                        for v in child.extra.values().filter_map(|v| v.as_str()) {
                            if let Some(&other) = funcs_axis.get(v)
                                && other != x
                            {
                                axes.insert(other);
                                conditional = true;
                            }
                        }
                        children.push((child, x));
                    }
                }
                if conditional {
                    if children.len() != factors.len()
                        || children
                            .iter()
                            .any(|(d, _)| reference_measure(&d.kind) != RefMeasure::Lebesgue)
                    {
                        return Err(Error::Unimplemented(format!(
                            "{}: conditional product requires scalar continuous component PDFs",
                            d.name
                        )));
                    }
                    let record = ordered_record_axes(doc, &d.name, children[0].1, &axes, &domains);
                    if axes
                        .iter()
                        .any(|n| !record.iter().any(|(axis, _)| axis == n))
                    {
                        return Err(Error::Unsupported(format!(
                            "{}: conditional product needs a declared range for each observable",
                            d.name
                        )));
                    }
                    let terms = children
                        .iter()
                        .map(|(child, x)| {
                            crate::distribution::conditional_log_density(
                                &mut b,
                                child,
                                x,
                                domains.get(x.as_str()).copied(),
                                &context,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let body = terms
                        .into_iter()
                        .reduce(|a, v| b.call("add", &[a, v]))
                        .expect("a conditional factor exists");
                    let law = crate::distribution::normalized_record(&mut b, body, &record);
                    b.bind_doc(&d.name,law,&["HS3 product_dist with shared observables → jointly normalized component densities"]);
                    continue;
                }
                let shared = product_shared_variate(&factor_variates);
                // A shared-observable product is a pointwise density product
                // (§12), well-defined only when all factors share one reference
                // measure. Reject mixed measures rather than emit a wrong one.
                if shared {
                    let measures: Vec<RefMeasure> = factors
                        .iter()
                        .map(|f| {
                            dist_by_name
                                .get(f.as_str())
                                .map_or(RefMeasure::Other, |fd| reference_measure(&fd.kind))
                        })
                        .collect();
                    let base = measures[0];
                    if base == RefMeasure::Other || measures.iter().any(|m| *m != base) {
                        return Err(Error::Unsupported(format!(
                            "product_dist `{}` multiplies factors over the same observable, but \
                             they do not share a known reference measure — a pointwise density \
                             product is undefined across mixed measures (§12)",
                            d.name
                        )));
                    }
                }
                let node = emit_product(&mut b, &factors, &factor_variates)?;
                let doc_line = if shared {
                    "HS3 product_dist (shared variate) → normalize(logweighted …): pointwise density product"
                } else {
                    "HS3 product_dist → joint over factor distributions"
                };
                b.bind_doc(&d.name, node, &[doc_line]);
                continue;
            }
            // Conditional: a scalar-valued parameter of `d` names a generic_function
            // of a DISTINCT co-observed axis (not `d`'s own variate). RooFit treats
            // such a pdf as conditional on that axis; FlatPPL has no conditional
            // primitive, so it lowers to the joint-normalized density over the whole
            // observable record (emit_conditional, §12). A parameter that is itself a
            // function of the OWN variate is just an ordinary functional parameter and
            // is handled by the normal emit path below.
            let own_obs = match variate_name(d) {
                Some(VariateName::Single(ref v)) => Some(v.clone()),
                _ => None,
            };
            let cond_axes: BTreeSet<&str> = d
                .extra
                .values()
                .filter_map(|v| v.as_str())
                .filter_map(|s| funcs_axis.get(s).copied())
                .filter(|ax| Some(*ax) != own_obs.as_deref())
                .collect();
            if let Some(obs) = own_obs.as_deref().filter(|_| !cond_axes.is_empty()) {
                let ctx = crate::distribution::CondCtx {
                    funcs: &funcs_axis,
                    parameters: function_parameters,
                };
                let mut needed_axes = cond_axes.clone();
                needed_axes.insert(obs);
                let record = ordered_record_axes(doc, &d.name, obs, &needed_axes, &domains);
                // The joint normalization region needs the observable record with
                // bounds. An empty record (no dataset provides `obs`, or no axis has a
                // declared domain) would emit a degenerate `cartprod()` — fail loud
                // instead of emitting unscoreable FlatPPL.
                if record.is_empty() {
                    return Err(Error::Unsupported(format!(
                        "conditional distribution `{}` is a function of another observable, \
                         but no dataset/domain provides the observable record for `{obs}` — \
                         cannot build the joint normalization region",
                        d.name
                    )));
                }
                let node = crate::distribution::emit_conditional(&mut b, d, obs, &record, &ctx)?;
                b.bind_doc(
                    &d.name,
                    node,
                    &["HS3 conditional dist → normalize(logweighted …): joint-normalized density over the observable record"],
                );
                continue;
            }
            // Resolve the variate's declared domain (needed for uniform_dist and the
            // generic kinds). For generic_dist the observable is INFERRED from the
            // inline expression (its first free identifier that names an observable),
            // not hardcoded to "x". density_function_dist / log_density_function_dist
            // reference a named function (whose own observable is bound at
            // emit_function time); they keep the "x" fallback for the domain lookup.
            let generic_obs: Option<String> = if d.kind == "generic_dist" {
                d.extra
                    .get("expression")
                    .and_then(|v| v.as_str())
                    .and_then(|e| generic_observable(e, &observables))
            } else {
                None
            };
            let domain = match variate_name(d) {
                Some(VariateName::Single(ref v)) => domains.get(v.as_str()).copied(),
                None if matches!(
                    d.kind.as_str(),
                    "generic_dist" | "density_function_dist" | "log_density_function_dist"
                ) =>
                {
                    domains.get(generic_obs.as_deref().unwrap_or("x")).copied()
                }
                _ => None,
            };
            let ctx = crate::distribution::CondCtx {
                funcs: &BTreeMap::new(),
                parameters: function_parameters,
            };
            let dist = match (d.kind.as_str(), own_obs.as_deref(), domain) {
                ("normal_dist" | "gaussian_dist" | "exponential_dist", Some(x), Some(bounds))
                    if mixture_parts.contains(d.name.as_str()) =>
                {
                    crate::distribution::emit_mixture_leaf(&mut b, d, bounds, x, &ctx)?
                }
                _ => emit_distribution(&mut b, d, domain, generic_obs.as_deref(), Some(&ctx))?,
            };
            // A shared-variate product factor stays scalar (see above).
            let bound = if shared_product_factors.contains(d.name.as_str()) {
                dist
            } else {
                match variate_name(d) {
                    // Univariate: emit the bare measure (no single-axis relabel);
                    // an anonymous scalar measure composes the same under
                    // iid / likelihoodof. The observable name is preserved in a
                    // doc comment below.
                    Some(VariateName::Single(_)) => dist,
                    Some(VariateName::Multiple(names)) => {
                        let label_nodes: Vec<_> = names.iter().map(|n| b.str_lit(n)).collect();
                        let labels = b.array(&label_nodes);
                        b.call("relabel", &[dist, labels])
                    }
                    None => dist,
                }
            };
            // Doc lines: the spec-provenance line for non-1:1 lowerings, plus —
            // for a bare univariate measure — the HS3 observable name, which is
            // otherwise unrecorded once the single-axis relabel is dropped.
            let mut doc_lines: Vec<String> = Vec::new();
            if let Some(line) = dist_spec::doc_line(&d.kind) {
                doc_lines.push(line.to_string());
            }
            if let Some(VariateName::Single(v)) = variate_name(d) {
                doc_lines.push(format!("observable: {v}"));
            }
            if doc_lines.is_empty() {
                b.bind(&d.name, bound);
            } else {
                let refs: Vec<&str> = doc_lines.iter().map(String::as_str).collect();
                b.bind_doc(&d.name, bound, &refs);
            }
        }
    }
    Ok(())
}

/// Step 2b: assemble each native `histfactory_dist` into a channel likelihood
/// via the pyhf-shared assembler. Binds `hepphys` once if any channel is present.
fn emit_histfactory_channels(m: &mut Module, doc: &Document, clip_shapes: bool) -> Result<()> {
    let mut b = Builder::new(m);
    let mut bound_hepphys = false;
    let mut terms = flatppl_pyhf::Terms::default();
    terms.clip_shapes = clip_shapes;

    // Every channel's staterror layout first: a name shared across channels is
    // ONE parameter over the union of their bins, and it is declared while the
    // first of them is assembled, so the total has to be known up front.
    for d in &doc.distributions {
        if d.kind != "histfactory_dist" {
            continue;
        }
        let hf: HistFactory = serde_json::from_value(serde_json::to_value(&d.extra)?)?;
        let n_bins = hf.samples.first().map_or(0, |s| s.data.contents().len());
        let params: Vec<String> = hf
            .samples
            .iter()
            .flat_map(|s| s.modifiers.iter())
            .filter(|mo| mo.kind == "staterror")
            .filter_map(|mo| mo.effective_param())
            .collect();
        flatppl_pyhf::register_staterror_layout(&mut terms, &d.name, n_bins, &params);
    }

    for d in &doc.distributions {
        if d.kind != "histfactory_dist" {
            continue;
        }
        // Deserialize the histfactory body from the flattened `extra` map.
        let hf: HistFactory = serde_json::from_value(serde_json::to_value(&d.extra)?)?;

        // Observed bin contents: pair this distribution with its binned datum
        // through the likelihood that references it.
        let obs_vals = find_histfactory_observed(doc, &d.name)
            .ok_or_else(|| Error::NoObservation(d.name.clone()))?;
        flatppl_pyhf::validate_observed_counts(&d.name, &obs_vals)?;

        // A `lumi` modifier needs a luminosity constraint (a Normal aux with a
        // sigma from the measurement's lumi-config). The native HS3 Document
        // carries no such config, so the only honest options are to fabricate a
        // constraint (silently wrong) or reject. Match the pyhf path and reject,
        // rather than passing `lumi: None` — which would emit `... .* lumi` with
        // NO constraint, a silently weaker model.
        if hf
            .samples
            .iter()
            .any(|s| s.modifiers.iter().any(|mo| mo.kind == "lumi"))
        {
            return Err(Error::Unimplemented(format!(
                "channel `{}`: native histfactory lumi modifier requires a measurement \
                 lumi-config (sigma); not supported on the native HS3 path",
                d.name
            )));
        }

        // Bind hepphys once (the channel assembler emits hepphys.* calls).
        if !bound_hepphys {
            flatppl_pyhf::emit_standard_module(&mut b);
            bound_hepphys = true;
        }

        // Build owned per-sample modifier vectors, injecting each sample's
        // `errors` into its staterror modifier's `data` so the shared assembler
        // (which reads staterror errors from `modifier.data`) sees them. HS3
        // carries errors on the sample, not the modifier.
        let channel_constraint = channel_staterror_constraint(&hf, &d.name)?;
        let sample_mods: Vec<Vec<Modifier>> = hf
            .samples
            .iter()
            .map(|s| {
                let errors = s.data.errors().to_vec();
                s.modifiers
                    .iter()
                    .map(|mo| {
                        let mut mo = mo.clone();
                        if mo.kind == "shapesys" {
                            // HS3 `shapesys` `vals` are RELATIVE per-bin
                            // uncertainties (RooFit / HS3 convention), unlike
                            // pyhf's absolute `data`. Scale by this sample's
                            // nominal to absolute σ so the shared channel
                            // assembler's τ = (nominal/σ)² yields RooFit's
                            // τ = 1/vals². (The pyhf path passes absolute vals
                            // straight through and is untouched.)
                            let nominal = s.data.contents();
                            let vals = mo
                                .data
                                .as_ref()
                                .map(|v| v.get("vals").unwrap_or(v))
                                .and_then(serde_json::Value::as_array);
                            if let Some(vals) = vals {
                                let abs: Vec<f64> = vals
                                    .iter()
                                    .zip(nominal)
                                    .filter_map(|(rel, nom)| rel.as_f64().map(|r| r * nom))
                                    .collect();
                                mo.data = Some(serde_json::json!(abs));
                            }
                        }
                        if mo.kind == "staterror" {
                            // Normalize the per-bin uncertainty array the channel
                            // assembler reads from `modifier.data` to a bare array,
                            // accepting any source: a bare array (pyhf), a
                            // `{"uncertainties": [...]}` object (modern HS3 / pyhs3),
                            // or the sample's `data.errors` (spec form, no modifier
                            // data).
                            let arr: Option<Vec<f64>> = match &mo.data {
                                Some(v) if v.is_array() => None,
                                Some(v) => {
                                    v.get("uncertainties").and_then(|u| u.as_array()).map(|a| {
                                        a.iter().filter_map(serde_json::Value::as_f64).collect()
                                    })
                                }
                                None => Some(errors.clone()),
                            };
                            if let Some(a) = arr {
                                mo.data = Some(serde_json::json!(a));
                            }
                            // A type on the modifier wins over the channel's, as
                            // in ROOT and in the HS3 standard.
                            if mo.constraint.is_none() {
                                mo.constraint = channel_constraint.map(str::to_string);
                            }
                        }
                        mo
                    })
                    .collect()
            })
            .collect();

        let samples: Vec<(&str, &[f64], &[Modifier])> = hf
            .samples
            .iter()
            .zip(sample_mods.iter())
            .map(|(s, mods)| (s.name.as_str(), s.data.contents(), mods.as_slice()))
            .collect();

        // Observed array node.
        let obs_elems: Vec<_> = obs_vals.iter().map(|v| b.lit_real(*v)).collect();
        let observed = flatppl_pyhf::Observed {
            node: b.array(&obs_elems),
            n_bins: obs_vals.len(),
        };

        flatppl_pyhf::assemble_channel(&mut b, &d.name, &samples, observed, None, &mut terms)?;
    }
    // Flat top-level `likelihood` over the histfactory channels (the
    // `histfactory_dist` internals can restructure; the generic-distribution HS3
    // path is separate and unaffected).
    flatppl_pyhf::bind_likelihood(&mut b, &terms);
    Ok(())
}

/// The staterror constraint type a channel's `staterror` block gives its
/// staterror modifiers, refusing the block's settings this importer does not
/// lower.
fn channel_staterror_constraint<'a>(hf: &'a HistFactory, channel: &str) -> Result<Option<&'a str>> {
    let Some(block) = &hf.staterror else {
        return Ok(None);
    };
    let refuse = |what: &str| {
        Err(Error::Unimplemented(format!(
            "channel `{channel}`: the channel-level staterror {what}"
        )))
    };
    if block.rel_threshold.is_some_and(|t| t > 0.0) {
        return refuse("`relThreshold`, which holds the gammas of low-error bins constant");
    }
    if block.constraints.is_some() {
        return refuse("`constraints`, named constraint distributions for the gammas");
    }
    if block.implied_poisson_errors == Some(true) {
        return refuse("`implied_poisson_errors`, Poisson errors for samples without `errors`");
    }
    Ok(block.constraint.as_deref())
}

/// Step 3: emit `domains` and `parameter_points` presets.
fn emit_presets(m: &mut Module, doc: &Document) {
    let mut b = Builder::new(m);
    for d in &doc.domains {
        emit_domain(&mut b, d);
    }
    for pp in &doc.parameter_points {
        emit_parameter_point(&mut b, pp);
    }
}

/// Step 4: emit likelihood bindings. Each likelihood observes the embedded data
/// tables emitted in step 3b: a single-axis dataset is observed against its
/// column vector under an `iid` plate, a multi-axis dataset against the table
/// itself (spec §03 multivariate event sample). Skips likelihoods whose
/// distributions are all native `histfactory_dist` (assembled in step 2b).
fn emit_likelihoods(
    m: &mut Module,
    doc: &Document,
    histfactory_names: &BTreeSet<&str>,
) -> Result<()> {
    let data_shapes = crate::data::data_shapes(doc)?;
    let mut b = Builder::new(m);
    for lk in &doc.likelihoods {
        // Skip likelihoods whose distributions are all native histfactory_dist;
        // those are assembled into `L_<channel>` by the channel path above.
        if !lk.distributions.is_empty()
            && lk
                .distributions
                .iter()
                .all(|n| histfactory_names.contains(n.as_str()))
        {
            continue;
        }
        crate::likelihood::emit_likelihood(&mut b, lk, &data_shapes)?;
    }
    Ok(())
}

/// Resolve the observed bin contents for a histfactory distribution `dist_name`
/// by following the likelihood that lists it (`distributions[i]` ↔ `data[i]`)
/// to a binned datum, then reading that datum's `contents`.
fn find_histfactory_observed(doc: &Document, dist_name: &str) -> Option<Vec<f64>> {
    for lk in &doc.likelihoods {
        if let Some(idx) = lk.distributions.iter().position(|n| n == dist_name)
            && let Some(serde_json::Value::String(data_name)) = lk.data.get(idx)
            && let Some(datum) = doc
                .data
                .iter()
                .find(|d| &d.name == data_name && d.kind == "binned")
            && let Some(contents) = &datum.contents
        {
            return Some(contents.clone());
        }
    }
    None
}

/// Emit a `functions` block entry as a deterministic FlatPPL binding.
///
/// - `product`: `name = mul(f1, mul(f2, ...))` (fold).
/// - `sum`:     `name = add(s1, add(s2, ...))` (fold).
/// - `generic_function`: a scalar expression when it depends only on parameters;
///   otherwise a fixed callback with explicit observable and parameter inputs.
fn emit_function(
    b: &mut Builder,
    f: &Function,
    observables: &BTreeSet<String>,
    parameters: &mut BTreeMap<String, NodeId>,
) -> Result<()> {
    match f.kind.as_str() {
        "product" => fold_function(
            b,
            f,
            "factors",
            "mul",
            "HS3 product function → fold of mul",
            observables,
            parameters,
        )?,
        "sum" => fold_function(
            b,
            f,
            "summands",
            "add",
            "HS3 sum function → fold of add",
            observables,
            parameters,
        )?,
        "generic_function" | "generic" => {
            let expression = f
                .extra
                .get("expression")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "generic_function `{}` missing `expression`",
                        f.name
                    ))
                })?;
            // The observable this function is of: prefer an explicit `variables`/`x`
            // field IF it's actually referenced, else infer it as the first free
            // identifier that names an observable (a distribution variate or data
            // axis). A function of parameters only (e.g. `-tau`, `sqrt(mean2)`) has
            // no observable → emit a bare scalar binding; wrapping it in a lambda
            // would make it a function-valued node where a real is expected.
            let explicit = f
                .extra
                .get("variables")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
                .or_else(|| f.extra.get("x").and_then(|v| v.as_str()));
            let free = expr::free_identifiers(expression);
            let obs_name: Option<String> = match explicit {
                Some(v) if free.iter().any(|id| id == v) => Some(v.to_string()),
                _ => generic_observable(expression, observables),
            };
            let node = match &obs_name {
                Some(obs) => {
                    let callback = expr::parse_expr_as_fn(b, expression, obs)?;
                    if let Some(p) = callback.parameters {
                        parameters.insert(f.name.clone(), p);
                    }
                    callback.function
                }
                None => expr::parse_expr_inline(b, expression)?,
            };
            b.bind_doc(
                &f.name,
                node,
                &["HS3 generic_function → lowered expression"],
            );
        }
        "polynomial" => {
            let coeff_arr = f
                .extra
                .get("coefficients")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "polynomial function `{}` missing `coefficients` field",
                        f.name
                    ))
                })?;
            let coeff_elems: Vec<NodeId> = coeff_arr
                .iter()
                .map(|v| crate::distribution::field_node(b, v))
                .collect::<Result<_>>()?;
            let coeff_vec = b.array(&coeff_elems);
            let obs_name = f.extra.get("x").and_then(|v| v.as_str()).unwrap_or("x");
            let callback = crate::distribution::build_polynomial_fn(b, coeff_vec, obs_name);
            if let Some(p) = callback.parameters {
                parameters.insert(f.name.clone(), p);
            }
            b.bind_doc(
                &f.name,
                callback.function,
                &["HS3 polynomial function → polynomial(coefficients, x)"],
            );
        }
        other => {
            return Err(Error::Unsupported(format!(
                "unknown function type `{other}` for function `{}`",
                f.name
            )));
        }
    }
    Ok(())
}

/// Lower a `product`/`sum` function entry to a left-fold of a binary scalar
/// builtin over its operands. `key` is the operand-array field (`factors` /
/// `summands`), `op` the fold builtin (`mul` / `add`), and `doc` the provenance
/// line. Errs if the operand array is missing or empty.
///
/// An operand naming an observable makes the entry a function OF that
/// observable, so the fold is wrapped in a lambda over it, exactly as
/// `generic_function` and `polynomial` already do. rf302's
/// `{"type":"sum","summands":["a0","y"]}` emitted the bare `fy_3 = a0 + y`,
/// leaving the observable `y` unresolvable at module level; it is now
/// a fixed callback receiving both `y` and `a0`. A fold over parameters only stays a bare scalar
/// binding, since wrapping it would make it function-valued where a real is
/// expected.
fn fold_function(
    b: &mut Builder,
    f: &Function,
    key: &str,
    op: &str,
    doc: &str,
    observables: &BTreeSet<String>,
    parameters: &mut BTreeMap<String, NodeId>,
) -> Result<()> {
    let operands = f.extra.get(key).and_then(|v| v.as_array()).ok_or_else(|| {
        Error::Unsupported(format!("{} function `{}` missing `{key}`", f.kind, f.name))
    })?;
    if operands.is_empty() {
        return Err(Error::Unsupported(format!(
            "{} function `{}` has no `{key}`",
            f.kind, f.name
        )));
    }
    // A left fold over N operands BUILDS a tree N deep, so a document of
    // nesting depth three can produce one deep enough to overflow the stack
    // while it is printed or walked. The depth is created here, so it is
    // checked here, against the same shared limit every reader uses. This
    // guards the construction; it does not change the fold's shape, and making
    // the fold not build the depth at all (an n-ary node, or a balanced tree)
    // is carded separately.
    if operands.len() > flatppl_core::DEFAULT_MAX_DEPTH {
        return Err(Error::Unsupported(
            flatppl_core::TooDeep {
                construct: format!(
                    "{} function `{}` folds {} `{key}` into a chain whose",
                    f.kind,
                    f.name,
                    operands.len()
                ),
                limit: flatppl_core::DEFAULT_MAX_DEPTH,
            }
            .to_string(),
        ));
    }
    // The observable this fold is a function of: the FIRST operand naming one,
    // in document order, mirroring `generic_observable`'s first-free-identifier
    // rule so the two paths agree on a multi-observable entry.
    let obs_name: Option<&str> = operands
        .iter()
        .filter_map(|v| v.as_str())
        .find(|s| observables.contains(*s));
    let nodes: Vec<_> = operands
        .iter()
        .map(|v| field_node(b, v))
        .collect::<Result<_>>()?;
    let folded = nodes
        .into_iter()
        .reduce(|acc, x| b.call(op, &[acc, x]))
        .expect("non-empty operands checked above");
    let node = match obs_name {
        Some(obs) => {
            let callback = expr::wrap_callback(b, folded, &[obs], false);
            if let Some(p) = callback.parameters {
                parameters.insert(f.name.clone(), p);
            }
            callback.function
        }
        None => folded,
    };
    b.bind_doc(&f.name, node, &[doc]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use flatppl_syntax::{Syntax, print_with};

    #[test]
    fn legacy_root_floors_the_combined_shape_before_scaling() {
        use crate::{Hs3Mode, read_hs3_with};
        use serde_json::json;

        let mut doc = json!({
            "metadata":{"hs3_version":"0.2","packages":[{"name":"ROOT"}]},
            "distributions":[{"name":"ch","type":"histfactory_dist","samples":[
                {"name":"signal","data":{"contents":[1]},"modifiers":[
                    {"type":"histosys","parameter":"a","data":{"lo":{"contents":[0]},"hi":{"contents":[2]}}},
                    {"type":"histosys","parameter":"b","data":{"lo":{"contents":[0]},"hi":{"contents":[3]}}},
                    {"type":"normfactor","parameter":"mu"}]},
                {"name":"other","data":{"contents":[5]},"modifiers":[]}]}],
            "data":[{"name":"obs","type":"binned","contents":[4]}],
            "likelihoods":[{"name":"L","distributions":["ch"],"data":["obs"]}]
        });
        let convert = |d: &serde_json::Value, mode| {
            let result = read_hs3_with(&d.to_string(), mode).unwrap();
            print_with(&result.module, Syntax::Minimal)
        };
        let text = convert(&doc, Hs3Mode::RootCompatible);
        assert_eq!(text.matches("broadcast(max,").count(), 1);
        assert!(
            text.contains("broadcast(mul, broadcast(max, broadcast(add,"),
            "{text}"
        );
        assert!(!convert(&doc, Hs3Mode::Strict).contains("broadcast(max,"));
        doc["metadata"] = json!({"hs3_version":"0.2"});
        assert!(!convert(&doc, Hs3Mode::RootCompatible).contains("broadcast(max,"));
    }

    const MINIMAL: &str = r#"{
      "metadata":{"hs3_version":"0.2"},
      "distributions": [
        {"name": "mass", "type": "gaussian_dist",
         "mean": "mu_param", "sigma": "sigma_param", "x": "mass_obs"}
      ],
      "parameter_points": [
        {"name": "nominal", "entries": [
          {"name": "mu_param", "value": 5.28},
          {"name": "sigma_param", "value": 0.003}
        ]}
      ]
    }"#;
    #[test]
    fn slice1_minimal_gaussian_matches_spec() {
        let m = crate::read(MINIMAL).unwrap();
        let text = print_with(&m, Syntax::Minimal);
        // Univariate gaussian → bare measure (no relabel); the observable name is
        // preserved in a doc comment on the binding.
        assert!(
            text.contains("% observable: mass_obs")
                && text.contains("mass = Normal(mu = mu_param, sigma = sigma_param)"),
            "got:\n{text}"
        );
        assert!(
            text.contains("mu_param") && text.contains("sigma_param"),
            "got:\n{text}"
        );
        assert!(
            text.contains("elementof(reals)"),
            "expected bare set constant, got:\n{text}"
        );
        assert!(
            text.contains("elementof(posreals)"),
            "expected bare posreals constant, got:\n{text}"
        );
        assert!(
            !text.contains("reals()"),
            "must not emit nullary call, got:\n{text}"
        );
        assert!(
            text.contains("record") && text.contains("5.28"),
            "got:\n{text}"
        );
    }

    // A native histfactory_dist sample carrying a `lumi` modifier must be
    // rejected — the native HS3 path has no lumi-config (sigma) to build the
    // constraint, so passing lumi:None would emit a silently weaker model.
    const NATIVE_LUMI_JSON: &str = r#"{
      "metadata":{"hs3_version":"0.2"},
      "distributions": [
        {"name": "ch", "type": "histfactory_dist",
         "axes": [{"name": "obs", "nbins": 1, "min": 0.0, "max": 1.0}],
         "samples": [
           {"name": "sig", "data": {"contents": [5.0]},
            "modifiers": [{"type": "lumi", "name": "Lumi"}]}
         ]}
      ],
      "likelihoods": [
        {"name": "L", "distributions": ["ch"], "data": ["obs_data"]}
      ],
      "data": [
        {"name": "obs_data", "type": "binned", "contents": [5.0]}
      ]
    }"#;

    #[test]
    fn native_histfactory_lumi_modifier_errors() {
        let err = crate::read(NATIVE_LUMI_JSON).expect_err("native lumi must be rejected");
        assert!(matches!(err, crate::Error::Unimplemented(_)), "got: {err}");
        let msg = err.to_string();
        assert!(
            msg.contains("lumi") && msg.contains("lumi-config"),
            "error should mention the missing lumi-config: {msg}"
        );
    }

    // Two domains entries naming the same observable with different bounds are
    // contradictory and must be rejected (not last-wins).
    const CONFLICTING_DOMAIN_JSON: &str = r#"{
      "metadata":{"hs3_version":"0.2"},
      "distributions": [
        {"name": "u", "type": "uniform_dist", "x": "x_obs"}
      ],
      "domains": [
        {"name": "d1", "axes": [{"name": "x_obs", "min": 0.0, "max": 1.0}]},
        {"name": "d2", "axes": [{"name": "x_obs", "min": 0.0, "max": 2.0}]}
      ]
    }"#;

    #[test]
    fn conflicting_domain_bounds_error() {
        let err =
            crate::read(CONFLICTING_DOMAIN_JSON).expect_err("conflicting domain bounds must error");
        assert!(matches!(err, crate::Error::Unsupported(_)), "got: {err}");
        assert!(
            err.to_string().contains("conflicting domain bounds"),
            "got: {err}"
        );
    }

    // Identical bounds repeated across domains entries are fine (not a conflict).
    const AGREEING_DOMAIN_JSON: &str = r#"{
      "metadata":{"hs3_version":"0.2"},
      "distributions": [
        {"name": "u", "type": "uniform_dist", "x": "x_obs"}
      ],
      "domains": [
        {"name": "d1", "axes": [{"name": "x_obs", "min": 0.0, "max": 1.0}]},
        {"name": "d2", "axes": [{"name": "x_obs", "min": 0.0, "max": 1.0}]}
      ]
    }"#;

    #[test]
    fn agreeing_duplicate_domain_bounds_ok() {
        let m = crate::read(AGREEING_DOMAIN_JSON).expect("agreeing duplicate bounds must convert");
        let text = print_with(&m, Syntax::Minimal);
        assert!(
            text.contains("Uniform") && text.contains("interval"),
            "got:\n{text}"
        );
    }

    // A generic_function whose expression references the observable variable must
    // be lowered as a lambda `obs_name -> <expr>`.
    const GENERIC_FN_LAMBDA_JSON: &str = r#"{
      "metadata":{"hs3_version":"0.2"},
      "functions": [
        {"name": "weight_fn", "type": "generic_function",
         "expression": "x * alpha",
         "variables": ["x"]}
      ],
      "distributions": [
        {"name": "d", "type": "gaussian_dist",
         "mean": "mu_p", "sigma": "sigma_p", "x": "obs"}
      ]
    }"#;

    #[test]
    fn generic_function_with_observable_ref_is_lambda() {
        let m = crate::read(GENERIC_FN_LAMBDA_JSON).expect("must convert");
        let text = print_with(&m, Syntax::Minimal);
        eprintln!("generic_fn_lambda output:\n{text}");
        // Must contain a lambda (either `->` or `functionof`) for the weight_fn binding.
        assert!(
            text.contains("->") || text.contains("functionof"),
            "expected lambda (`->` or `functionof`) in output, got:\n{text}"
        );
        assert!(
            text.contains("weight_fn"),
            "expected weight_fn binding, got:\n{text}"
        );
    }

    // A generic_function whose expression does NOT reference the observable
    // must be lowered as a scalar (deterministic), not a lambda.
    // Concrete rf103 case: `mean = sqrt(mean2)` where `mean2` is a parameter.
    const GENERIC_FN_SCALAR_JSON: &str = r#"{
      "metadata":{"hs3_version":"0.2"},
      "functions": [
        {"name": "mean", "type": "generic_function",
         "expression": "sqrt(mean2)",
         "variables": ["x"]}
      ],
      "distributions": [
        {"name": "g", "type": "gaussian_dist",
         "mean": "mean", "sigma": "sigma_p", "x": "obs"}
      ]
    }"#;

    #[test]
    fn generic_function_without_observable_ref_is_scalar() {
        let m = crate::read(GENERIC_FN_SCALAR_JSON).expect("must convert");
        let text = print_with(&m, Syntax::Minimal);
        eprintln!("generic_fn_scalar output:\n{text}");
        // Must NOT contain a lambda (either `->` or `functionof`) in the mean binding.
        assert!(
            !text.contains("->") && !text.contains("functionof"),
            "expected NO lambda (`->` or `functionof`) in output (should be scalar), got:\n{text}"
        );
        assert!(text.contains("mean"), "expected mean binding, got:\n{text}");
        assert!(text.contains("sqrt"), "expected sqrt call, got:\n{text}");
    }
}
