//! Forward products of linear collection constructors.
//!
//! A constructor is linear in its slots, so its tangent is the same constructor of
//! the slot tangents, with a zero in each inactive slot. One term per slot would
//! repeat the whole collection once per slot.

use flatppl_core::{BuiltinId, NodeId, graph};

use crate::{Emitter, Error, Step, callbacks, tensor};

/// Whether `step` builds a collection whose tangent is the same constructor.
pub(super) fn is_constructor(step: &Step<'_>) -> bool {
    !step.broadcast
        && matches!(
            step.op,
            "vector" | "stack rows" | "stack columns" | "cat" | "pack vector cells"
        )
}

pub(super) fn construct_tangent(
    emitter: &mut Emitter,
    step: &Step<'_>,
    tangents: impl Iterator<Item = Option<NodeId>>,
) -> Result<NodeId, Error> {
    let refused = || {
        Error::new(
            Some(step.node),
            format!("cannot construct the `{}` tangent", step.op),
        )
    };
    let parts = step
        .args
        .iter()
        .zip(tangents)
        .map(|(&primal, tangent)| match tangent {
            Some(tangent) => Some(tangent),
            None => match step.op {
                "vector" => tensor::vector_cell_zero(emitter, step.node, primal),
                "cat" => tensor::cat_part_zero(emitter, primal),
                _ => emitter.zero_like(primal).ok(),
            },
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(refused)?;
    let m = &mut emitter.module;
    Ok(match step.op {
        "vector" => graph::call(m, BuiltinId::Vector, &parts),
        "cat" => graph::call(m, BuiltinId::Cat, &parts),
        "pack vector cells" => callbacks::pack_vectors(m, &parts),
        "stack rows" | "stack columns" => {
            let vectors = graph::call(m, BuiltinId::Vector, &parts);
            let op = if step.op == "stack rows" {
                BuiltinId::Rowstack
            } else {
                BuiltinId::Colstack
            };
            graph::call(m, op, &[vectors])
        }
        _ => return Err(refused()),
    })
}
