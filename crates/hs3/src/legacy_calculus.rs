//! RooFit exports of integrals and derivatives can take a PDF as the integrand.
//! getVal() without a normalization set evaluates a PDF's unnormalized kernel.
use super::{domain_bounds, field_node};
use crate::expr::{self, rewrite_self_ref, wrap_callback};
use crate::model::{Distribution, Document, Function};
use crate::{Error, Result};
use flatppl_convert::Builder;
use flatppl_core::{Module, Node, NodeId, RefNs};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

fn names<'a>(f: &'a Function, key: &str) -> Result<Vec<&'a str>> {
    let Some(value) = f.extra.get(key) else {
        return Ok(Vec::new());
    };
    value
        .as_array()
        .ok_or_else(|| Error::Unsupported(format!("{}: expected an array in {key}", f.name)))?
        .iter()
        .map(|v| {
            v.as_str()
                .ok_or_else(|| Error::Unsupported(format!("{}: expected a name in {key}", f.name)))
        })
        .collect()
}

fn axis_range(doc: &Document, domain: Option<&str>, axis: &str) -> Result<Option<(f64, f64)>> {
    if let Some(domain) = domain {
        let d = doc
            .domains
            .iter()
            .find(|d| d.name == domain)
            .ok_or_else(|| Error::UnresolvedRef(domain.into()))?;
        if let Some(a) = d.axes.iter().find(|a| a.name == axis) {
            return Ok(Some((
                a.min.unwrap_or(f64::NEG_INFINITY),
                a.max.unwrap_or(f64::INFINITY),
            )));
        }
    }
    Ok(domain_bounds(doc)?.get(axis).copied())
}

fn free_observables(
    m: &Module,
    n: NodeId,
    observables: &BTreeSet<String>,
    seen: &mut BTreeSet<String>,
) {
    match m.node(n) {
        Node::Ref(r) if r.ns == RefNs::SelfMod && observables.contains(m.resolve(r.name)) => {
            seen.insert(m.resolve(r.name).to_owned());
        }
        Node::Call(call) => {
            for &arg in call.args.iter().chain(call.named.iter().map(|a| &a.value)) {
                free_observables(m, arg, observables, seen)
            }
        }
        _ => {}
    }
}

fn gaussian_mass(b: &mut Builder, mu: NodeId, sigma: NodeId, range: Option<(f64, f64)>) -> NodeId {
    let full = b.lit_real((2.0 * std::f64::consts::PI).sqrt());
    let full = b.call("mul", &[sigma, full]);
    let Some((lo, hi)) = range else {
        return full;
    };
    let width = b.lit_real(std::f64::consts::SQRT_2);
    let width = b.call("mul", &[width, sigma]);
    let lo = b.lit_real(lo);
    let hi = b.lit_real(hi);
    let cutoff = |b: &mut Builder, t| {
        let delta = b.call("sub", &[t, mu]);
        b.call("divide", &[delta, width])
    };
    let low = cutoff(b, lo);
    let high = cutoff(b, hi);
    // erfc preserves the tails when both CDFs round to one.
    let right = b.call("ge", &[lo, mu]);
    let neg_hi = b.call("neg", &[high]);
    let neg_lo = b.call("neg", &[low]);
    let left_arg = b.call("ifelse", &[right, low, neg_hi]);
    let right_arg = b.call("ifelse", &[right, high, neg_lo]);
    let left = b.module_user_call("specfun", "erfc", &[left_arg]);
    let right = b.module_user_call("specfun", "erfc", &[right_arg]);
    let interval = b.call("sub", &[left, right]);
    let half = b.lit_real(0.5);
    let scale = b.call("mul", &[half, full]);
    b.call("mul", &[scale, interval])
}

fn operand(b: &mut Builder, doc: &Document, v: &Value, depth: usize) -> Result<NodeId> {
    let Some(f) = v
        .as_str()
        .and_then(|n| doc.functions.iter().find(|f| f.name == n))
    else {
        return field_node(b, v);
    };
    if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
        return Err(Error::Unsupported(
            "cyclic or deeply nested function operand".into(),
        ));
    }
    let depth = depth + 1;
    match f.kind.as_str() {
        "generic" | "generic_function" => {
            let src = f
                .extra
                .get("expression")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::Unsupported(format!("{}: expected expression", f.name)))?;
            let mut body = expr::parse_expr_inline(b, src)?;
            for id in expr::free_identifiers(src) {
                if doc.functions.iter().any(|func| func.name == id) {
                    let sub = operand(b, doc, &Value::from(id.clone()), depth)?;
                    let symbol = b.sym(&id);
                    body = rewrite_self_ref(b, body, symbol, sub);
                }
            }
            Ok(body)
        }
        "sum" | "product" | "polynomial" => {
            let (field, op, unit) = match f.kind.as_str() {
                "sum" => ("summands", "add", 0.0),
                "product" => ("factors", "mul", 1.0),
                _ => ("coefficients", "polynomial", 0.0),
            };
            let vs = f
                .extra
                .get(field)
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Unsupported(format!("{}: expected {field}", f.name)))?;
            let terms = vs
                .iter()
                .map(|v| operand(b, doc, v, depth))
                .collect::<Result<Vec<_>>>()?;
            if f.kind == "polynomial" && !terms.is_empty() {
                let x = f.extra.get("x").and_then(Value::as_str).unwrap_or("x");
                let x = b.self_ref(x);
                let coeff = b.array(&terms);
                return Ok(b.call(op, &[coeff, x]));
            }
            let mut terms = terms.into_iter();
            let first = terms.next().unwrap_or_else(|| b.lit_real(unit));
            Ok(terms.fold(first, |acc, v| b.call(op, &[acc, v])))
        }
        _ => Err(Error::Unimplemented(format!(
            "{} in a legacy calculus operand",
            f.kind
        ))),
    }
}

fn gaussian_factors<'a>(
    doc: &'a Document,
    n: &str,
    depth: usize,
    out: &mut Vec<&'a Distribution>,
) -> Result<()> {
    if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
        return Err(Error::Unsupported(
            "cyclic or deeply nested PDF operand".into(),
        ));
    }
    let d = doc
        .distributions
        .iter()
        .find(|d| d.name == n)
        .ok_or_else(|| Error::UnresolvedRef(n.to_owned()))?;
    match d.kind.as_str() {
        "gaussian_dist" | "normal_dist" => out.push(d),
        "product_dist" => {
            for v in d
                .extra
                .get("factors")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::Unsupported("expected product factors".into()))?
            {
                gaussian_factors(
                    doc,
                    v.as_str()
                        .ok_or_else(|| Error::Unsupported("expected a PDF name".into()))?,
                    depth + 1,
                    out,
                )?;
            }
        }
        _ => {
            return Err(Error::Unimplemented(format!(
                "legacy calculus of a {} PDF",
                d.kind
            )));
        }
    }
    Ok(())
}

pub(super) fn emit(
    b: &mut Builder,
    doc: &Document,
    f: &Function,
    observables: &BTreeSet<String>,
    parameters: &mut BTreeMap<String, NodeId>,
) -> Result<Vec<String>> {
    let derivative = f.kind == "derivative";
    let key = if derivative { "function" } else { "integrand" };
    let n = f
        .extra
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Unsupported(format!("{}: expected {key}", f.name)))?;
    let domain = f.extra.get("domain").and_then(Value::as_str);
    let vars = names(f, "variables")?;
    let norm = names(f, "normalization")?;
    let obj = Value::Object(f.extra.clone().into_iter().collect());
    let mut body = if doc.functions.iter().any(|func| func.name == n) {
        let body = operand(b, doc, &Value::from(n), 0)?;
        if derivative {
            body
        } else {
            let axes = vars
                .iter()
                .map(|&v| Ok((v, axis_range(doc, domain, v)?)))
                .collect::<Result<Vec<_>>>()?;
            crate::v03::integral(b, &obj, body, &axes)?
        }
    } else {
        let mut factors = Vec::new();
        gaussian_factors(doc, n, 0, &mut factors)?;
        let mut all_axes = BTreeSet::new();
        let mut terms = Vec::new();
        for d in factors {
            let axis =
                d.extra.get("x").and_then(Value::as_str).ok_or_else(|| {
                    Error::Unsupported(format!("{}: expected an x variate", d.name))
                })?;
            if !all_axes.insert(axis) {
                return Err(Error::Unimplemented(
                    "legacy calculus of a product with overlapping variates".into(),
                ));
            }
            let mu = operand(b, doc, d.extra.get("mean").unwrap_or(&Value::from(0.0)), 0)?;
            let sigma = operand(b, doc, d.extra.get("sigma").unwrap_or(&Value::from(1.0)), 0)?;
            let mut dependencies = BTreeSet::new();
            for node in [mu, sigma] {
                free_observables(b.m, node, observables, &mut dependencies);
            }
            if !dependencies.is_empty() {
                return Err(Error::Unimplemented(
                    "legacy Gaussian PDF calculus with observable-dependent parameters".into(),
                ));
            }
            let integrate = vars.contains(&axis);
            let mut term = if !norm.is_empty() && !norm.contains(&axis) {
                if integrate {
                    let (lo, hi) = axis_range(doc, domain, axis)?
                        .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
                    b.lit_real(hi - lo)
                } else {
                    b.lit_real(1.0)
                }
            } else {
                if integrate {
                    gaussian_mass(b, mu, sigma, axis_range(doc, domain, axis)?)
                } else {
                    let x = b.self_ref(axis);
                    let dev = b.call("sub", &[x, mu]);
                    let z = b.call("divide", &[dev, sigma]);
                    let sq = b.call("mul", &[z, z]);
                    let half = b.lit_real(-0.5);
                    let power = b.call("mul", &[half, sq]);
                    b.call("exp", &[power])
                }
            };
            if norm.contains(&axis) {
                let mass = gaussian_mass(b, mu, sigma, axis_range(doc, None, axis)?);
                term = b.call("divide", &[term, mass]);
            }
            terms.push(term);
        }
        if vars
            .iter()
            .chain(norm.iter())
            .any(|n| !all_axes.contains(n))
        {
            return Err(Error::Unsupported(format!(
                "{}: integration or normalization axis is absent from {n}",
                f.name
            )));
        }
        terms
            .into_iter()
            .reduce(|a, v| b.call("mul", &[a, v]))
            .unwrap_or_else(|| b.lit_real(1.0))
    };
    if derivative {
        body = crate::v03::derivative(b, &obj, body)?;
    }
    let mut axes = BTreeSet::new();
    free_observables(b.m, body, observables, &mut axes);
    let axes = axes.into_iter().collect::<Vec<_>>();
    if !axes.is_empty() {
        let names = axes.iter().map(String::as_str).collect::<Vec<_>>();
        let callback = wrap_callback(b, body, &names, names.len() > 1);
        if let Some(p) = callback.parameters {
            parameters.insert(f.name.clone(), p);
        }
        body = callback.function;
    }
    b.bind(&f.name, body);
    Ok(axes)
}
