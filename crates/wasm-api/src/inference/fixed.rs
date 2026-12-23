//! Host-decoded data used only when it determines the coordinate domain.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use flatppl_core::{BindingId, BuiltinId, Module, Node, NodeId, ScalarType, Type, graph};
use flatppl_data::Constant;
use serde_json::Value;

pub(super) type Fixed = BTreeMap<String, BTreeMap<usize, Value>>;

/// A Bayesian update inherits its prior's coordinates. Inspect the prior and
/// its local dependencies, including reification boundaries. Imported priors
/// retain the full fixed-data path.
pub(super) fn domain_uses_files(model: &Module, target: BindingId) -> bool {
    let mut support = model.clone();
    let root = graph::resolve_ref(model, model.binding(target).rhs).0;
    if let Some(prior) =
        graph::expect_call(model, root, BuiltinId::Bayesupdate).and_then(|call| call.args.get(1))
    {
        support.set_binding_rhs(target, *prior);
    }
    graph::retain_reachable(&mut support, &[model.binding(target).name]);
    let mut pending: Vec<_> = support.bindings().map(|(_, binding)| binding.rhs).collect();
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        if let Node::Call(call) = support.node(node)
            && matches!(
                call.head.builtin(),
                Some(BuiltinId::LoadData | BuiltinId::LoadModule)
            )
        {
            return true;
        }
        support.for_each_child(node, |child| pending.push(child));
    }
    false
}

pub(super) fn hydrate(
    model: &mut Module,
    bundle: &mut flatppl_infer::ModuleBundle,
    path: &str,
    request: &crate::derivatives::Request,
    fixed: &Fixed,
    needs_values: bool,
) -> Result<BTreeMap<String, String>, String> {
    let mut changed = BTreeMap::new();
    for (dependency, values) in fixed {
        if dependency == path {
            continue;
        }
        let Some(mut module) = bundle.get_by_id(dependency).cloned() else {
            continue;
        };
        let mut local = bundle.clone();
        local.set_root(dependency);
        let _ = flatppl_infer::infer_module(&mut module, &local, flatppl_infer::Level::Shape);
        bind(
            &mut module,
            &request.sources[dependency],
            values,
            needs_values,
        )
        .map_err(|error| format!("{dependency}: {error}"))?;
        if needs_values {
            changed.insert(dependency.clone(), flatppl_syntax::print(&module));
            bundle.insert(dependency, Arc::new(module));
        }
    }
    let _ = flatppl_infer::infer_module(model, bundle, flatppl_infer::Level::Shape);
    if let Some(values) = fixed.get(path) {
        bind(model, &request.source, values, needs_values)?;
    }
    if needs_values {
        let _ = flatppl_infer::infer_module(model, bundle, flatppl_infer::Level::Shape);
    }
    Ok(changed)
}

fn bind(
    module: &mut Module,
    source: &str,
    values: &BTreeMap<usize, Value>,
    needs_values: bool,
) -> Result<(), String> {
    let mut pending: Vec<_> = module.bindings().map(|(_, binding)| binding.rhs).collect();
    let mut seen = HashSet::new();
    let mut replacements = HashMap::new();
    while let Some(rhs) = pending.pop() {
        if !seen.insert(rhs) {
            continue;
        }
        module.for_each_child(rhs, |child| pending.push(child));
        if graph::expect_call(module, rhs, BuiltinId::LoadData).is_none() {
            continue;
        }
        let Some(span) = module.span_of(rhs) else {
            continue;
        };
        let Some(prefix) = source.get(..span.start as usize) else {
            continue;
        };
        let Some(value) = values.get(&prefix.encode_utf16().count()) else {
            continue;
        };
        let ty = module.type_of(rhs).ok_or("unresolved declared data type")?;
        let value = from_json(module, ty, value)?.normalized(module, ty)?;
        if needs_values {
            replacements.insert(rhs, value.alloc(module)?);
        }
    }
    if replacements.is_empty() {
        return Ok(());
    }
    let mut memo = HashMap::new();
    let bindings: Vec<_> = module
        .bindings()
        .map(|(binding, value)| (binding, value.rhs))
        .collect();
    for (binding, rhs) in bindings {
        let value = rewrite(module, rhs, &replacements, &mut memo);
        module.set_binding_rhs(binding, value);
    }
    Ok(())
}

fn rewrite(
    module: &mut Module,
    node: NodeId,
    replacements: &HashMap<NodeId, NodeId>,
    memo: &mut HashMap<NodeId, NodeId>,
) -> NodeId {
    if let Some(&value) = replacements.get(&node).or_else(|| memo.get(&node)) {
        return value;
    }
    let children = module.node(node).children();
    let values: Vec<_> = children
        .iter()
        .map(|&child| rewrite(module, child, replacements, memo))
        .collect();
    let value = if children == values {
        node
    } else {
        graph::rebuild_with_children(module, node, &values)
    };
    memo.insert(node, value);
    value
}

fn from_json(module: &Module, ty: &Type, value: &Value) -> Result<Constant, String> {
    Ok(match ty {
        Type::Scalar(ScalarType::Real) => {
            Constant::Real(value.as_f64().ok_or("expected real fixed data")?)
        }
        Type::Scalar(ScalarType::Integer) => {
            Constant::Integer(value.as_i64().ok_or("expected integer fixed data")?)
        }
        Type::Scalar(ScalarType::Boolean) => {
            Constant::Bool(value.as_bool().ok_or("expected boolean fixed data")?)
        }
        Type::Scalar(ScalarType::Complex) => {
            if let Some(fields) = value.as_object() {
                Constant::Complex(
                    fields
                        .get("re")
                        .and_then(Value::as_f64)
                        .ok_or("expected a real complex-data component")?,
                    fields
                        .get("im")
                        .and_then(Value::as_f64)
                        .ok_or("expected an imaginary complex-data component")?,
                )
            } else {
                Constant::Complex(value.as_f64().ok_or("expected numeric fixed data")?, 0.0)
            }
        }
        Type::Array { elem, shape } => {
            let mut dims = Vec::new();
            let mut data = Vec::new();
            array(module, elem, shape.len(), value, &mut dims, &mut data)?;
            Constant::Array {
                shape: dims,
                data: data.into(),
            }
        }
        Type::Record(fields) => Constant::Record(
            fields
                .iter()
                .map(|(name, ty)| {
                    let name = module.resolve(*name);
                    Ok((
                        name.into(),
                        from_json(
                            module,
                            ty,
                            value
                                .get(name)
                                .ok_or_else(|| format!("missing fixed data field `{name}`"))?,
                        )?,
                    ))
                })
                .collect::<Result<_, String>>()?,
        ),
        Type::Table { columns, nrows } => Constant::Table(
            columns
                .iter()
                .map(|(name, ty)| {
                    let name = module.resolve(*name);
                    let column = Type::Array {
                        elem: Box::new(ty.clone()),
                        shape: Box::new([*nrows]),
                    };
                    Ok((
                        name.into(),
                        from_json(
                            module,
                            &column,
                            value
                                .get(name)
                                .ok_or_else(|| format!("missing fixed data column `{name}`"))?,
                        )?,
                    ))
                })
                .collect::<Result<_, String>>()?,
        ),
        _ => {
            return Err(format!(
                "fixed data has no declared JSON representation for {ty:?}"
            ));
        }
    })
}

fn array(
    module: &Module,
    elem: &Type,
    rank: usize,
    value: &Value,
    shape: &mut Vec<u32>,
    data: &mut Vec<Constant>,
) -> Result<(), String> {
    if rank == 0 {
        data.push(from_json(module, elem, value)?);
        return Ok(());
    }
    let values = value.as_array().ok_or("expected an array of fixed data")?;
    let width = u32::try_from(values.len()).map_err(|_| "fixed array size overflows")?;
    if shape.is_empty() {
        shape.push(width);
    } else if shape[0] != width {
        return Err("fixed data array is ragged".into());
    }
    let mut inner_shape = shape[1..].to_vec();
    for value in values {
        array(module, elem, rank - 1, value, &mut inner_shape, data)?;
    }
    shape.truncate(1);
    shape.extend(inner_shape);
    Ok(())
}
