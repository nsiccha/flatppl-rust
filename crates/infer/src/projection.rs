//! Product selectors shared by chart inference and density lowering.
use flatppl_core::{
    BuiltinId, CallHead, ConstRef, Inputs, Module, Node, NodeId, Ref, RefNs, Scalar, Symbol, graph,
};

/// Which components a §06 case-2 projection selects.
pub enum Selector {
    /// Field names, in selection order — a FIELD-KEYED product's components.
    Names(Vec<Box<str>>),
    /// Component positions, in selection order, as WRITTEN — an INDEX-KEYED
    /// product's slots. `one_based` records which `get` spelling supplied them
    /// (`get` is 1-based, `get0` 0-based, §07 `get0`), so the lowering can refuse
    /// an out-of-range index by the user's own convention instead of wrapping it.
    Indices { raw: Vec<i64>, one_based: bool },
    /// A selector form this arm does not lower, carrying the name of the form for
    /// the refusal. Classified rather than left unrecognised so a projection is
    /// never reported as an unrecognised forward map — a reader would go looking
    /// for a `bijection` annotation, which no projection can have.
    Unsupported(&'static str),
}

/// A recognised **pure structural projection** forward function (§06 case 2).
pub struct GetProjection {
    pub sel: Selector,
    /// `true` for a SUBSET selector `get(_, [a, b])` — §06 case 2's pattern; the
    /// projected variate keeps the product's shape over the selected components.
    /// `false` for single-element access `get(_, a)`, whose projected variate is
    /// the component's own — recognised only so the lowering can refuse it by
    /// name rather than let it fall through to the bijection diagnostic.
    pub subset: bool,
}

/// Recognise a pure structural-projection forward function `fn(get(_, sel))` — a
/// one-input `functionof` lambda whose body is exactly `get(<the input
/// placeholder>, sel)` or `get0(<placeholder>, sel)` (§06 case 2).
///
/// The projection must be PURE: the `get`'s first argument is the bare input
/// placeholder (no wrapping transform). A `get` that also transforms is NOT this
/// pattern (`None`) — the caller then treats the forward as a bijection candidate.
///
/// A pure `get` on the placeholder is ALWAYS a projection, never a bijection, so
/// every selector form is recognised: one it cannot classify comes back as
/// [`Selector::Unsupported`] for the lowering to refuse BY NAME, rather than as
/// `None`, which would reach the bijection-synthesis diagnostic and send a reader
/// after an annotation a projection can never carry.
///
/// Field names are returned as owned strings (not interned `Symbol`s) so this
/// stays an immutable read; the caller matches them against the product's
/// component names by resolving each component symbol to its string.
pub fn recognize_get_projection(m: &Module, f: NodeId) -> Option<GetProjection> {
    let (f, _) = graph::resolve_ref(m, f);
    // f = functionof with exactly one %local placeholder input.
    let Node::Call(c) = m.node(f) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    if sym != BuiltinId::Functionof || c.args.len() != 1 {
        return None;
    }
    let Some(Inputs::Spec(entries)) = &c.inputs else {
        return None;
    };
    if entries.len() != 1 || entries[0].1.ns != RefNs::Local {
        return None;
    }
    let ph = entries[0].1.name;

    // body = get(<ph>, sel…) / get0(<ph>, sel…) — a pure selection.
    let (get, one_based) = match graph::expect_call(m, c.args[0], BuiltinId::Get) {
        Some(g) => (g, true),
        None => (graph::expect_call(m, c.args[0], BuiltinId::Get0)?, false),
    };
    if get.args.is_empty() {
        return None;
    }
    // First arg is EXACTLY the input placeholder (no transform).
    if !matches!(m.node(get.args[0]), Node::Ref(Ref { ns: RefNs::Local, name }) if *name == ph) {
        return None;
    }
    // A pure `get` on the placeholder: from here every exit is a projection.
    let unsupported = |what: &'static str| {
        Some(GetProjection {
            sel: Selector::Unsupported(what),
            subset: true,
        })
    };
    if !get.named.is_empty() {
        return unsupported("a keyword selector argument");
    }
    if get.args.len() > 2 {
        // §07 spells a multi-axis subset `get(A, [1, 3, 4], 2)`. A product measure's
        // components live on ONE axis, so a second selector axis has no component
        // meaning here.
        return unsupported("a multi-axis selector (more than one selector argument)");
    }
    if get.args.len() < 2 {
        return unsupported("no selector argument");
    }
    let sel = get.args[1];
    // Subset selector: a non-empty `vector` of string literals (fields) or of
    // integer literals (component slots).
    if let Some(names) = string_literal_vector(m, sel) {
        return Some(GetProjection {
            sel: Selector::Names(names),
            subset: true,
        });
    }
    if let Some(raw) = int_literal_vector(m, sel) {
        return Some(GetProjection {
            sel: Selector::Indices { raw, one_based },
            subset: true,
        });
    }
    // Single-element access: a bare string or integer literal.
    match m.node(sel) {
        Node::Lit(Scalar::Str(s)) => Some(GetProjection {
            sel: Selector::Names(vec![s.clone()]),
            subset: false,
        }),
        Node::Lit(Scalar::Int(i)) => Some(GetProjection {
            sel: Selector::Indices {
                raw: vec![*i],
                one_based,
            },
            subset: false,
        }),
        // The `all` / `only` axis keywords (§07 `get`) parse to a `%const`.
        Node::Const(_) => match m.const_ref(sel) {
            Some(ConstRef::Builtin(BuiltinId::All)) => unsupported("the `all` axis keyword"),
            Some(ConstRef::Builtin(BuiltinId::Only)) => unsupported("the `only` axis keyword"),
            _ => unsupported("a non-literal selector"),
        },
        // A `vector(...)` that is neither all-strings nor all-integers (mixed
        // int/string entries, or a computed entry).
        _ if graph::expect_call(m, sel, BuiltinId::Vector).is_some() => {
            unsupported("a selector vector that is not all field names or all integer indices")
        }
        _ => unsupported("a non-literal selector"),
    }
}

/// Read a `vector(1, 3, …)` node as owned INTEGER literals, in order, or `None` if
/// it is not a non-empty positional vector of integer literals. The index-keyed
/// counterpart of [`string_literal_vector`].
fn int_literal_vector(m: &Module, node: NodeId) -> Option<Vec<i64>> {
    if let Node::Packed(flatppl_core::Packed::Int(v)) = m.node(node) {
        return Some(v.to_vec());
    }
    let vec = graph::expect_call(m, node, BuiltinId::Vector)?;
    if !vec.named.is_empty() || vec.args.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(vec.args.len());
    for &a in vec.args.iter() {
        let Node::Lit(Scalar::Int(i)) = m.node(a) else {
            return None; // a non-integer entry is not an index list
        };
        out.push(*i);
    }
    Some(out)
}

/// Read a `vector("a", "b", …)` node as owned STRING-literal strings, in order,
/// or `None` if it is not a non-empty positional vector of string literals. Shared
/// by [`recognize_get_projection`] (the projected FIELD names) and the
/// `relabel(_, [labels])` arm of the projection lowering (the component
/// LABELS) — both read the identical `[ "a", "b", … ]` surface form.
pub fn string_literal_vector(m: &Module, node: NodeId) -> Option<Vec<Box<str>>> {
    let vec = graph::expect_call(m, node, BuiltinId::Vector)?;
    if !vec.named.is_empty() || vec.args.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(vec.args.len());
    for &a in vec.args.iter() {
        let Node::Lit(Scalar::Str(s)) = m.node(a) else {
            return None; // a non-string entry is not a field/label list
        };
        out.push(s.clone());
    }
    Some(out)
}

/// Retained factors in output order. This describes the reference only.
/// Dropping a factor when computing a marginal also needs a mass proof.
pub fn retained(
    m: &Module,
    base: NodeId,
    proj: &GetProjection,
) -> Option<Vec<(Option<Symbol>, NodeId)>> {
    if !proj.subset {
        return None;
    }
    let base = graph::resolve_ref(m, base).0;
    let Node::Call(call) = m.node(base) else {
        return None;
    };
    let CallHead::Builtin(op) = call.head else {
        return None;
    };
    let parts: Vec<_> = match op {
        BuiltinId::Normalize
        | BuiltinId::Weighted
        | BuiltinId::Logweighted
        | BuiltinId::Truncate => {
            return retained(
                m,
                *call.args.get(usize::from(matches!(
                    op,
                    BuiltinId::Weighted | BuiltinId::Logweighted
                )))?,
                proj,
            );
        }
        BuiltinId::Relabel => {
            let names = string_literal_vector(m, graph::resolve_ref(m, *call.args.get(1)?).0)?;
            let Selector::Names(fields) = &proj.sel else {
                return None;
            };
            let raw = fields
                .iter()
                .map(|key| {
                    let i = names.iter().position(|name| name == key)?;
                    i64::try_from(i).ok()
                })
                .collect::<Option<Vec<_>>>()?;
            let indices = GetProjection {
                sel: Selector::Indices {
                    raw,
                    one_based: false,
                },
                subset: true,
            };
            return retained(m, *call.args.first()?, &indices)?
                .into_iter()
                .zip(fields)
                .map(|((_, law), key)| Some((Some(m.symbol(key)?), law)))
                .collect();
        }
        BuiltinId::Iid => {
            let Selector::Indices { raw, .. } = &proj.sel else {
                return None;
            };
            return Some(vec![(None, *call.args.first()?); raw.len()]);
        }
        BuiltinId::Joint => call
            .args
            .iter()
            .map(|&v| (None, v))
            .chain(call.named.iter().map(|f| (Some(f.name), f.value)))
            .collect(),
        BuiltinId::Pushfwd => {
            let inner = recognize_get_projection(m, *call.args.first()?)?;
            retained(m, *call.args.get(1)?, &inner)?
        }
        _ => return None,
    };
    match &proj.sel {
        Selector::Names(fields) => fields
            .iter()
            .map(|key| {
                parts
                    .iter()
                    .find(|(k, _)| k.is_some_and(|s| m.resolve(s) == key.as_ref()))
                    .copied()
            })
            .collect(),
        Selector::Indices { raw, one_based } => raw
            .iter()
            .map(|i| {
                let index = usize::try_from(i.checked_sub(i64::from(*one_based))?).ok()?;
                parts.get(index).copied()
            })
            .collect(),
        Selector::Unsupported(_) => None,
    }
}
