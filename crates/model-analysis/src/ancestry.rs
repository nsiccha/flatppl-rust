//! Stochastic ancestors of measures in a typed FlatPPL graph.

use std::collections::HashSet;

use flatppl_core::graph::draw_argument;
use flatppl_core::{BindingId, CallHead, Module, Node, NodeId, Ref, RefNs, Symbol};

/// A draw reached while tracing the parameters of a measure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StochasticAncestor {
    /// The draw site in the original declaration. Identically parameterized draws can be distinct.
    pub draw: NodeId,
    /// The binding that declares this draw, if it has one.
    pub name: Option<Symbol>,
    pub prior: NodeId,
}

/// Trace measure operands to their first draws, in argument order.
/// Repeated references retain their multiplicity. An observed draw site or
/// conditioned input ends the walk. A reified law absorbs its internal draws.
/// Earlier query pins use the binding's original declaration.
pub fn measure_stochastic_ancestors(
    m: &Module,
    node: NodeId,
    observed: &[NodeId],
) -> Vec<StochasticAncestor> {
    // `via` is the binding symbol of the ref hop taken IMMEDIATELY above `node`, and
    // only that one: a draw reached through an intervening call (`mu = 2 * z`) is
    // attributed to its own ref hop, never to the outer binding.
    fn walk(
        m: &Module,
        node: NodeId,
        via: Option<Symbol>,
        observed: &[NodeId],
        path: &mut Vec<BindingId>,
        out: &mut Vec<StochasticAncestor>,
        empty: &mut HashSet<NodeId>,
    ) -> bool {
        if empty.contains(&node) {
            return true;
        }
        let before = out.len();
        let complete = match m.node(node) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => {
                // An input the enclosing reification declares is a GIVEN, not a
                // stochastic ancestor: §04 "Reification to measures" makes it the
                // callable's argument, and §06 `likelihoodof` fixes
                // `densityof(likelihoodof(K, obs), theta)` as `pdf(K(theta), obs)` —
                // conditional on θ. Marginalizing it would score the obs against the
                // model's prior predictive instead.
                if m.is_conditioned_input(*name) {
                    return true;
                }
                let Some(bid) = m.binding_by_name(*name) else {
                    return true;
                };
                if path.contains(&bid) {
                    return false;
                }
                path.push(bid);
                // `declared_binding_rhs`, so a latent an earlier query pinned walks as
                // the `draw(prior)` the pin overwrote. One arm for both, rather than a
                // pinned special case: the special case pushed its ancestor without
                // consulting `observed`, so a SIBLING field's latent counted as an
                // outside ancestor once pinned, and the record law refused.
                let complete = walk(
                    m,
                    m.declared_binding_rhs(bid),
                    Some(*name),
                    observed,
                    path,
                    out,
                    empty,
                );
                path.pop();
                complete
            }
            Node::Call(c) => {
                // A `draw` IS the stochastic ancestor; no need to look inside it.
                if let Some(prior) = draw_argument(m, node) {
                    if !observed.contains(&node) {
                        out.push(StochasticAncestor {
                            draw: node,
                            name: via,
                            prior,
                        });
                    }
                    return true;
                }
                if matches!(c.head, CallHead::Builtin(s) if m.resolve(s) == "lawof") {
                    return true;
                }
                let mut complete = true;
                for arg in c
                    .args
                    .iter()
                    .copied()
                    .chain(c.named.iter().map(|n| n.value))
                {
                    complete &= walk(m, arg, None, observed, path, out, empty);
                }
                complete
            }
            _ => true,
        };
        // Only a completed empty subtree is independent of the path taken.
        // Visit nonempty subtrees again to keep draw occurrence order and names.
        if complete && out.len() == before {
            empty.insert(node);
        }
        complete
    }
    let mut out = Vec::new();
    walk(
        m,
        node,
        None,
        observed,
        &mut Vec::new(),
        &mut out,
        &mut HashSet::new(),
    );
    out
}

/// Return the common binding and prior when every occurrence is the same named draw.
pub fn sole_named_ancestor(ancestors: &[StochasticAncestor]) -> Option<(Symbol, NodeId)> {
    let (first, rest) = ancestors.split_first()?;
    let name = first.name?;
    rest.iter()
        .all(|other| other == first)
        .then_some((name, first.prior))
}

#[cfg(test)]
mod tests {
    use super::*;
    use flatppl_core::{Binding, BuiltinId, DistId, Scalar, graph};

    #[test]
    fn shared_deterministic_paths_keep_draw_occurrences_and_attribution() {
        let mut m = Module::new();
        let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
        let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
        let prior = graph::call(&mut m, BuiltinId::Dist(DistId::Normal), &[zero, one]);
        let draw = graph::call(&mut m, BuiltinId::Draw, &[prior]);
        let name = m.intern("z");
        let binding = m.add_binding(Binding {
            name,
            rhs: draw,
            doc: None,
            public: false,
            synthetic: false,
        });
        let named = m.alloc(Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }));
        let mut fixed = one;
        for _ in 0..40 {
            fixed = graph::call(&mut m, BuiltinId::Add, &[fixed, fixed]);
        }
        let law = graph::call(&mut m, BuiltinId::Lawof, &[named]);
        let root = graph::call(&mut m, BuiltinId::Tuple, &[named, fixed, draw, law, named]);
        m.pin_binding_to_query_point(binding, zero);
        let named_draw = StochasticAncestor {
            draw,
            name: Some(name),
            prior,
        };
        let inline_draw = StochasticAncestor {
            name: None,
            ..named_draw
        };
        assert_eq!(
            measure_stochastic_ancestors(&m, root, &[]),
            [named_draw, inline_draw, named_draw]
        );
        assert!(measure_stochastic_ancestors(&m, root, &[draw]).is_empty());
        m.push_conditioned_inputs(&[name]);
        assert_eq!(measure_stochastic_ancestors(&m, root, &[]), [inline_draw]);
    }

    #[test]
    fn a_cycle_cut_does_not_hide_a_draw_from_another_path() {
        let mut m = Module::new();
        let a = m.intern("a");
        let b = m.intern("b");
        let [a_ref, b_ref] = [a, b].map(|name| {
            m.alloc(Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }))
        });
        let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
        let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
        let prior = graph::call(&mut m, BuiltinId::Dist(DistId::Normal), &[zero, one]);
        let draw = graph::call(&mut m, BuiltinId::Draw, &[prior]);
        let a_rhs = graph::call(&mut m, BuiltinId::Tuple, &[b_ref, draw]);
        for (name, rhs) in [(a, a_rhs), (b, a_ref)] {
            m.add_binding(Binding {
                name,
                rhs,
                doc: None,
                public: false,
                synthetic: false,
            });
        }
        let root = graph::call(&mut m, BuiltinId::Tuple, &[a_ref, b_ref]);
        let expected = StochasticAncestor {
            draw,
            name: None,
            prior,
        };
        assert_eq!(measure_stochastic_ancestors(&m, root, &[]), [expected; 2]);
    }
}
