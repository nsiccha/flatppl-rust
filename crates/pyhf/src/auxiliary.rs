//! Preserve auxiliary density blocks across HistFactory conversion.

use std::collections::HashSet;

use flatppl_core::NodeId;

use flatppl_convert::Builder;

pub(crate) struct Constraint {
    pub likelihood: NodeId,
    pub normal: Option<Normal>,
}

pub(crate) struct Normal {
    /// Every density input and the observation is a vector, including scalars
    /// wrapped as one-element vectors. This makes concatenation shape-safe.
    pub mean: NodeId,
    pub sigma: NodeId,
    pub observed: NodeId,
    /// The per-parameter kernel and term bindings. Only a lone Normal term
    /// reads them, so a shared block drops them.
    pub bindings: [String; 2],
}

pub(crate) fn likelihoods(b: &mut Builder, constraints: &[Constraint]) -> Vec<NodeId> {
    let normal: Vec<_> = constraints
        .iter()
        .filter_map(|term| {
            term.normal
                .as_ref()
                .map(|density| (term.likelihood, density))
        })
        .collect();
    let mut result = Vec::new();
    if normal.len() < 2 {
        result.extend(normal.iter().map(|(likelihood, _)| *likelihood));
    } else {
        let head = b.call_head("Normal");
        let means = b.call(
            "cat",
            &normal.iter().map(|(_, n)| n.mean).collect::<Vec<_>>(),
        );
        let sigmas = b.call(
            "cat",
            &normal.iter().map(|(_, n)| n.sigma).collect::<Vec<_>>(),
        );
        let distribution = b.call("broadcast", &[head, means, sigmas]);
        let kernel = b.functionof(distribution);
        let observed = b.call(
            "cat",
            &normal.iter().map(|(_, n)| n.observed).collect::<Vec<_>>(),
        );
        let likelihood = b.call("likelihoodof", &[kernel, observed]);
        let name = b.bind_unique_doc(
            "normal_constraints_likelihood",
            likelihood,
            "Independent auxiliary measurements evaluated as one tensor block.",
        );
        result.push(b.self_ref(&name));
        let unread: HashSet<_> = normal
            .iter()
            .flat_map(|(_, n)| &n.bindings)
            .filter_map(|name| {
                let name = b.m.intern(name);
                b.m.binding_by_name(name)
            })
            .collect();
        let keep: HashSet<_> =
            b.m.bindings()
                .map(|(id, _)| id)
                .filter(|id| !unread.contains(id))
                .collect();
        b.m.retain_bindings(&keep);
    }
    // Poisson constraints already have vector blocks. Preserve those partitions
    // instead of forcing all auxiliary densities into one reduction.
    result.extend(
        constraints
            .iter()
            .filter(|term| term.normal.is_none())
            .map(|term| term.likelihood),
    );
    result
}
