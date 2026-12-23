//! Data members of a FlatPPL workspace. Combined data refer to their named parts.
use super::axes::Axis;
use super::data::Dataset;
use super::emit::flat_name;
use crate::Result;
use flatppl_convert::Builder;
use flatppl_core::NodeId;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(crate) type Files = BTreeMap<String, Vec<u8>>;

pub(super) fn load(
    b: &mut Builder,
    files: &mut Files,
    path: String,
    data: Vec<u8>,
    domain: NodeId,
) -> NodeId {
    let source = b.str_lit(&path);
    files.insert(path, data);
    b.call("load_data", &[source, domain])
}

pub(super) fn vector_set(b: &mut Builder, kind: &str, len: usize) -> NodeId {
    let scalar = b.call_head(kind);
    let size = b.lit_int(len as i64);
    b.call("cartpow", &[scalar, size])
}

pub(super) fn weight_name(axes: &super::axes::Axes) -> String {
    let mut name = "weight".to_string();
    while axes.iter().any(|(axis, _)| flat_name(axis) == name) {
        name.push('_');
    }
    name
}

pub(super) fn dataset(
    b: &mut Builder,
    files: &mut Files,
    name: &str,
    dataset: &Dataset,
) -> Result<Option<NodeId>> {
    let (data, domain) = match dataset {
        Dataset::Combined { .. } => return Ok(None),
        Dataset::Point { value, .. } => (value.clone(), b.call_head("reals")),
        Dataset::Bins { contents, .. } => {
            let integer = integer_counts(contents);
            let data = if integer {
                Value::Array(contents.iter().map(|&x| Value::from(x as i64)).collect())
            } else {
                json!(contents)
            };
            (
                data,
                vector_set(
                    b,
                    if integer { "integers" } else { "reals" },
                    contents.len(),
                ),
            )
        }
        Dataset::Events {
            axes,
            entries,
            weights,
        } => {
            // String columns and empty tables have no concrete numeric data type.
            if entries.is_empty() || axes.iter().any(|(_, a)| matches!(a, Axis::Categories(_))) {
                return Ok(None);
            }
            let mut columns = serde_json::Map::new();
            for (i, (axis, _)) in axes.iter().enumerate() {
                columns.insert(
                    flat_name(axis),
                    Value::Array(entries.iter().map(|r| r[i].clone()).collect()),
                );
            }
            if let Some(weights) = weights {
                columns.insert(weight_name(axes), json!(weights));
            }
            let reals = b.call_head("reals");
            let mut names: Vec<_> = axes.iter().map(|(n, _)| flat_name(n)).collect();
            if weights.is_some() {
                names.push(weight_name(axes));
            }
            let fields: Vec<_> = names.iter().map(|n| (n.as_str(), reals)).collect();
            let row = b.call_fields("cartprod", &fields);
            let len = b.lit_int(entries.len() as i64);
            (Value::Object(columns), b.call("cartpow", &[row, len]))
        }
    };
    Ok(Some(load(
        b,
        files,
        format!("data/{}.json", flat_name(name)),
        serde_json::to_vec(&data)?,
        domain,
    )))
}

pub(super) fn integer_counts(contents: &[f64]) -> bool {
    contents
        .iter()
        .all(|&x| x.fract() == 0.0 && x >= i64::MIN as f64 && x < i64::MAX as f64)
}
