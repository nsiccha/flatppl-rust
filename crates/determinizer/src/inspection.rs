//! Expose the score in the model's own coordinates. Keep the scalar output
//! and its original arithmetic, including weights, as the source of truth.
use flatppl_core::{BuiltinId, Module, Node, NodeId, Scalar, Symbol, graph};
use flatppl_infer::ModuleBundle;

/// The corresponding output is called `term0`, `term1`, ... in this order.
#[derive(Debug)]
pub struct InspectionTerm {
    pub part: &'static str,
    pub binding: String,
}

fn field(m: &Module, id: NodeId) -> Option<String> {
    let get = graph::expect_call(m, id, BuiltinId::Get)?;
    let Node::Lit(Scalar::Str(name)) = m.node(*get.args.get(1)?) else {
        return None;
    };
    Some(name.to_string())
}

fn name(m: &Module, id: NodeId) -> Option<String> {
    let mut pending = vec![id];
    let mut seen = std::collections::HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        if let Some(key) = field(m, node) {
            return Some(key);
        }
        if let Node::Ref(r) = m.node(node) {
            let text = m.resolve(r.name);
            if m.binding_by_name(r.name).is_some() && text != "point" && !text.starts_with("__") {
                return Some(text.to_owned());
            }
        }
        m.for_each_child(node, |child| pending.push(child));
    }
    None
}

// Literal folding can erase a table field. In that case prefer the named
// observation or its likelihood to an unrelated parameter in the score.
fn observation(m: &Module, id: NodeId) -> Option<String> {
    let (law, binding) = graph::resolve_ref(m, id);
    let fallback = binding.map(|bid| m.resolve(m.binding(bid).name).to_string());
    let Some(call) = graph::expect_call(m, law, BuiltinId::Likelihoodof) else {
        return fallback;
    };
    let Some(&obs) = call.args.get(1) else {
        return fallback;
    };
    if let Some(record) = graph::expect_call(m, obs, BuiltinId::Record)
        && let [item] = &*record.named
    {
        return Some(m.resolve(item.name).to_string());
    }
    name(m, obs).or(fallback)
}

/// Prepare a logdensityof query as an ordinary record-valued function.
/// Recognise a posterior at the measure boundary, never from addition alone.
pub fn inspection_query(
    module: &Module,
    bundle: &ModuleBundle,
) -> Result<(Module, Vec<InspectionTerm>), String> {
    let mut m = crate::graft_imports(module, bundle)
        .map_err(|e| e.reason)?
        .module;
    crate::resolve_fixed_values(&mut m);
    let _ = flatppl_infer::infer(&mut m);
    crate::desugar_restrict_and_disintegrate(&mut m).map_err(|e| e.reason)?;
    let inputs = m.symbol("inputs").ok_or("missing inputs")?;
    let outputs = m.symbol("outputs").ok_or("missing outputs")?;
    let out = m.binding_by_name(outputs).ok_or("missing outputs")?;
    let score = graph::resolve_ref(&m, m.binding(out).rhs).0;
    let call = graph::expect_call(&m, score, BuiltinId::Logdensityof)
        .ok_or("expected logdensityof(measure, point)")?;
    let [measure, point] = *call.args else {
        return Err("expected a measure and a point".into());
    };
    let mut measure = graph::resolve_ref(&m, measure).0;
    while let Some(normalized) = graph::expect_call(&m, measure, BuiltinId::Normalize) {
        measure = graph::resolve_ref(&m, normalized.args[0]).0;
    }
    let update = graph::expect_call(&m, measure, BuiltinId::Bayesupdate);
    let observed = update
        .and_then(|call| call.args.first())
        .and_then(|&id| observation(&m, id));
    let posterior = update.is_some();
    if posterior {
        let density = graph::call(&mut m, BuiltinId::Logdensityof, &[measure, point]);
        m.set_binding_rhs(out, density);
    }
    let _ = flatppl_infer::infer(&mut m);
    let mut m = crate::determinize_before_ad(&m, &[inputs, outputs]).map_err(|e| e.reason)?;
    let out = m.binding_by_name(outputs).ok_or("missing lowered score")?;
    let total = m.binding(out).rhs;
    let mut fields: Vec<(Symbol, NodeId)> = vec![(m.intern("total"), total)];
    let parts = if posterior
        && let Some(add) = graph::expect_call(&m, total, BuiltinId::Add)
        && let [likelihood, prior] = *add.args
    {
        vec![("prior", prior), ("likelihood", likelihood)]
    } else {
        vec![("joint", total)]
    };
    let mut terms = Vec::new();
    for (part, root) in parts {
        if part != "joint" {
            fields.push((m.intern(part), root));
        }
        let mut pending = vec![root];
        while let Some(term) = pending.pop() {
            let node = graph::resolve_ref(&m, term).0;
            if let Some(add) = graph::expect_call(&m, node, BuiltinId::Add) {
                pending.extend(add.args.iter().rev().copied());
                continue;
            }
            let rows = graph::expect_call(&m, node, BuiltinId::Sum)
                .filter(|sum| sum.args.len() == 1 && sum.named.is_empty())
                .map(|sum| sum.args[0]);
            let value = rows.unwrap_or(term);
            let label = if part == "likelihood" {
                let value = graph::resolve_ref(&m, value).0;
                let call = graph::expect_call(&m, value, BuiltinId::BuiltinLogdensityof)
                    .or_else(|| graph::expect_call(&m, value, BuiltinId::Broadcast));
                call.and_then(|c| c.args.last())
                    .and_then(|&v| name(&m, v))
                    .or_else(|| observed.clone())
            } else {
                name(&m, value)
            };
            let binding = label.unwrap_or_else(|| format!("{part} {}", terms.len() + 1));
            fields.push((m.intern(&format!("term{}", terms.len())), value));
            terms.push(InspectionTerm { part, binding });
        }
    }
    let result = graph::build_record(&mut m, &fields);
    m.set_binding_rhs(out, result);
    graph::retain_reachable(&mut m, &[inputs, outputs]);
    Ok((m, terms))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inspect_rows() {
        let mut model = flatppl_syntax::parse(
            r#"theta ~ Normal(0.0, 2.0)
twice = 2.0 * theta
y ~ iid(Normal(theta, 1.0), 2)
K = kernelof(y, theta)
obs = [1.0, 3.0]
L = likelihoodof(K, obs)
P = lawof(record(theta = theta))
post = bayesupdate(L, P)
point = elementof(cartprod(theta = reals))
inputs = point
outputs = logdensityof(post, point)
"#,
        )
        .unwrap();
        let _ = flatppl_infer::infer(&mut model);
        let (query, terms) = inspection_query(&model, &ModuleBundle::new()).unwrap();
        assert_eq!(terms.len(), 2);
        assert_eq!(
            (terms[0].part, terms[0].binding.as_str()),
            ("prior", "theta")
        );
        assert_eq!(
            (terms[1].part, terms[1].binding.as_str()),
            ("likelihood", "obs")
        );
        assert!(flatppl_syntax::print(&query).contains("term1 = builtin_logdensityof.("));
    }
}
