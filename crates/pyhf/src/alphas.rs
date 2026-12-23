//! Interpolation parameters as one vector per modifier family.
//!
//! A lane tensor holds one interpolation per modifier occurrence, so a vector
//! of per-lane parameter references repeats a shared parameter once per lane.
//! Each use can instead select its lanes from one vector that names every
//! parameter once: `(alphas[[i, …]])_j = alphas[i_j]` (§07 `get`), the
//! parameter of lane `j`.

use std::collections::HashMap;

use flatppl_core::{Node, NodeId, Ref, RefNs, Symbol};

use flatppl_convert::Builder;

const DOC: &str = "Interpolation parameters, each once. The lane tensors select from them.";

/// The per-lane parameter vector of each use, in the order of `uses`.
///
/// The uses select from one shared vector when that text, with its binding,
/// is shorter than the per-lane vectors. Otherwise each use keeps its
/// per-lane vector. Parameters take their first-use order, and a use that
/// names each parameter once, in that order, is the shared vector itself.
pub(crate) fn gathered(b: &mut Builder, family: &str, uses: &[Vec<Symbol>]) -> Vec<NodeId> {
    let plain: Vec<_> = uses.iter().map(|lanes| vector(b, lanes)).collect();
    let mut params = Vec::new();
    let mut positions = HashMap::new();
    let indices: Vec<Vec<usize>> = uses
        .iter()
        .map(|lanes| {
            lanes
                .iter()
                .map(|&param| {
                    *positions.entry(param).or_insert_with(|| {
                        params.push(param);
                        params.len() - 1
                    })
                })
                .collect()
        })
        .collect();
    if params.len() == uses.iter().map(Vec::len).sum::<usize>() {
        return plain;
    }
    let name = b.alloc_name(&format!("{family}_alphas"));
    let shared = vector(b, &params);
    let selected: Vec<_> = indices
        .iter()
        .map(|lanes| {
            let values = b.self_ref(&name);
            if lanes.iter().copied().eq(0..params.len()) {
                return values;
            }
            let lanes: Vec<_> = lanes.iter().map(|&i| b.lit_int(i as i64 + 1)).collect();
            let lanes = b.array(&lanes);
            b.call("get", &[values, lanes])
        })
        .collect();
    let binding = format!("% {DOC}\n{name} = ").len() + printed(b, shared);
    if binding + printed_all(b, &selected) >= printed_all(b, &plain) {
        return plain;
    }
    b.bind_doc(&name, shared, &[DOC]);
    selected
}

pub(crate) fn param_ref(b: &mut Builder, param: Symbol) -> NodeId {
    b.m.alloc(Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name: param,
    }))
}

fn vector(b: &mut Builder, params: &[Symbol]) -> NodeId {
    let refs: Vec<_> = params.iter().map(|&param| param_ref(b, param)).collect();
    b.array(&refs)
}

/// Bytes of `id` printed as a call argument.
fn printed(b: &Builder, id: NodeId) -> usize {
    flatppl_syntax::print_expression(b.m, id, 2).len()
}

fn printed_all(b: &Builder, ids: &[NodeId]) -> usize {
    ids.iter().map(|&id| printed(b, id)).sum()
}
