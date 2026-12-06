//! Resolve primitive constructor names and bind their arguments by catalogue order.

use flatppl_core::calling::{bind_call_args, is_splattable};
use flatppl_core::{CatalogueId, Module, NamedKind, Node, NodeId, Symbol};

/// The value bound to a named constructor parameter.
pub fn find_parameter(m: &Module, args: &[(Symbol, NodeId)], name: &str) -> Option<NodeId> {
    args.iter()
        .find(|(symbol, _)| m.resolve(*symbol) == name)
        .map(|(_, value)| *value)
}

/// Bind positional arguments in catalogue order and keep named arguments in source order.
/// A sole record or table may supply the fields of a multi-parameter constructor.
/// Projecting an opaque argument can allocate field accesses in the module.
/// A keyword-only builtin needs no catalogue lookup. The caller selects its supported heads.
pub fn split_kernel_constructor(
    m: &mut Module,
    node: NodeId,
) -> Option<(CatalogueId, Vec<(Symbol, NodeId)>)> {
    let sym = flatppl_core::graph::constructor_id(m, node)?;
    let Node::Call(c) = m.node(node) else {
        return None;
    };
    // Snapshot positional args and keyword args (NodeId/Symbol are Copy) so the
    // `&Call` borrow ends before interning parameter names below needs `&mut`.
    let pos_args: Vec<NodeId> = c.args.to_vec();
    let mut kwargs = Vec::with_capacity(c.named.len());
    for n in c.named.iter() {
        if n.kind != NamedKind::Kwarg {
            return None;
        }
        kwargs.push((n.name, n.value));
    }

    // Keyword-only form (the common case): return the named args verbatim.
    if pos_args.is_empty() {
        return Some((sym, kwargs));
    }

    // Positional / mixed form: bind positional args to the constructor's ordered
    // parameter names. A head that is not a known distribution constructor, or
    // more positional args than it has parameters, is not a well-formed
    // positional constructor call → None.
    let param_names = crate::constructor_param_names_of(sym)?;

    // Constructor domains do not decide whether the argument is spread.
    if param_names.len() != 1
        && kwargs.is_empty()
        && pos_args.len() == 1
        && is_splattable(m, pos_args[0])
    {
        let names: Vec<_> = param_names.iter().map(|name| m.intern(name)).collect();
        let values = bind_call_args(m, &names, &pos_args, &[], false)?;
        return Some((sym, names.into_iter().zip(values).collect()));
    }

    if pos_args.len() > param_names.len() {
        return None;
    }
    let mut args: Vec<(Symbol, NodeId)> = Vec::with_capacity(pos_args.len() + kwargs.len());
    for (i, &arg) in pos_args.iter().enumerate() {
        args.push((m.intern(&param_names[i]), arg));
    }
    // A parameter bound BOTH positionally and by keyword is a §04 double-bind
    // (static error) — refuse rather than emit a record with duplicate fields.
    if kwargs
        .iter()
        .any(|(kw_name, _)| args.iter().any(|(pos_name, _)| pos_name == kw_name))
    {
        return None;
    }
    args.extend(kwargs);
    Some((sym, args))
}
