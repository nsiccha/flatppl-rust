use super::{ArgInfo, NamedInfo, resolve_binding_refs, set_element_type, set_expr_valueset};
use crate::trace::Inferencer;
use flatppl_core::{BuiltinId, Call, CallHead, Dim, Inputs, NodeId, RefNs, ScalarType, Type};
use std::collections::HashSet;

fn fail(inf: &mut Inferencer<'_, '_>, id: NodeId, message: impl Into<String>) -> Type {
    let message = message.into();
    inf.diags
        .push(crate::Diagnostic::error_at(id, message.clone()));
    Type::Failed(message.into())
}

fn wrap(components: Type, cotangent: bool) -> Type {
    if matches!(
        components,
        Type::Scalar(_) | Type::Array { .. } | Type::TVector { .. }
    ) {
        components
    } else if cotangent {
        Type::Cotangent(Box::new(components))
    } else {
        Type::Tangent(Box::new(components))
    }
}

fn real_components(ty: &Type) -> bool {
    match ty {
        Type::Scalar(ScalarType::Real) => true,
        Type::Array { elem, .. } | Type::TVector { elem, .. } => real_components(elem),
        Type::Record(fields) => fields.iter().all(|(_, t)| real_components(t)),
        Type::Table { columns, .. } => columns.iter().all(|(_, t)| real_components(t)),
        Type::Tuple(parts) => parts.iter().all(real_components),
        _ => false,
    }
}

fn matches_shape(actual: &Type, expected: &Type) -> bool {
    let dim = |a: &Dim, b: &Dim| a == b || *a == Dim::Dynamic || *b == Dim::Dynamic;
    match (actual, expected) {
        (Type::Array { shape: a, elem: ae }, Type::Array { shape: b, elem: be }) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| dim(a, b)) && matches_shape(ae, be)
        }
        (Type::TVector { len: a, elem: ae }, Type::TVector { len: b, elem: be }) => {
            dim(a, b) && matches_shape(ae, be)
        }
        (Type::Record(a), Type::Record(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|((an, at), (bn, bt))| an == bn && matches_shape(at, bt))
        }
        (
            Type::Table {
                columns: a,
                nrows: ar,
            },
            Type::Table {
                columns: b,
                nrows: br,
            },
        ) => dim(ar, br) && matches_shape(&Type::Record(a.clone()), &Type::Record(b.clone())),
        (Type::Tuple(a), Type::Tuple(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| matches_shape(a, b))
        }
        (Type::Tangent(a), Type::Tangent(b)) | (Type::Cotangent(a), Type::Cotangent(b)) => {
            matches_shape(a, b)
        }
        _ => actual == expected,
    }
}

pub(super) fn call_type(
    inf: &mut Inferencer<'_, '_>,
    id: NodeId,
    call: &Call,
    args: &[ArgInfo],
    named: &[NamedInfo],
) -> Option<Type> {
    let CallHead::Builtin(op) = call.head else {
        return None;
    };
    let structured = |t: &Type| matches!(t, Type::Tangent(_) | Type::Cotangent(_));
    if matches!(
        op,
        BuiltinId::Add | BuiltinId::Sub | BuiltinId::Mul | BuiltinId::Neg
    ) && args.iter().any(|a| structured(&a.1))
    {
        let valid = match (op, args) {
            (BuiltinId::Neg, [(_, ty, _)]) => Some(ty),
            (BuiltinId::Add | BuiltinId::Sub, [(_, a, _), (_, b, _)]) if matches_shape(a, b) => {
                Some(a)
            }
            (BuiltinId::Mul, [(_, Type::Scalar(ScalarType::Real), _), (_, t, _)])
            | (BuiltinId::Mul, [(_, t, _), (_, Type::Scalar(ScalarType::Real), _)])
                if structured(t) =>
            {
                Some(t)
            }
            _ => None,
        };
        return Some(match valid {
            Some(ty) if named.is_empty() => ty.clone(),
            _ => fail(
                inf,
                id,
                "structured derivatives support componentwise addition and real scalar multiplication",
            ),
        });
    }
    if !matches!(
        op,
        BuiltinId::Jvp
            | BuiltinId::Vjp
            | BuiltinId::Tangent
            | BuiltinId::Cotangent
            | BuiltinId::Untangent
            | BuiltinId::TangentSet
            | BuiltinId::CotangentSet
    ) {
        return None;
    }
    let product = matches!(op, BuiltinId::Jvp | BuiltinId::Vjp);
    let normalized;
    let (args, named) = if !product && args.is_empty() && named.len() == 1 {
        let expected = match op {
            BuiltinId::Untangent => "t",
            BuiltinId::TangentSet | BuiltinId::CotangentSet => "s",
            _ => "x",
        };
        if inf.module.resolve(named[0].0) != expected {
            return Some(fail(
                inf,
                id,
                format!("`{}` expects parameter `{expected}`", op.name()),
            ));
        }
        normalized = [(named[0].1, named[0].2.clone(), named[0].3)];
        (normalized.as_slice(), &[][..])
    } else {
        (args, named)
    };
    if !named.is_empty() || args.len() != if product { 2 } else { 1 } {
        return Some(fail(
            inf,
            id,
            format!("`{}` has an invalid argument list", op.name()),
        ));
    }
    if matches!(op, BuiltinId::TangentSet | BuiltinId::CotangentSet) {
        let set = set_expr_valueset(inf, Some(args[0].0));
        return Some(if set.free_tangent_set().is_some() {
            Type::Any
        } else {
            fail(
                inf,
                id,
                "derivative sets require free real coordinates; use an explicit chart for dependent supports",
            )
        });
    }
    if matches!(
        op,
        BuiltinId::Tangent | BuiltinId::Cotangent | BuiltinId::Untangent
    ) {
        let ty = &args[0].1;
        if matches!(ty, Type::Any | Type::Deferred | Type::Var(_)) {
            return Some(Type::Deferred);
        }
        // The operand already reported its own error.
        if matches!(ty, Type::Failed(_)) {
            return Some(ty.clone());
        }
        return Some(if op == BuiltinId::Untangent {
            match ty {
                Type::Tangent(t) | Type::Cotangent(t) => (**t).clone(),
                _ if real_components(ty)
                    && matches!(
                        ty,
                        Type::Scalar(_) | Type::Array { .. } | Type::TVector { .. }
                    ) =>
                {
                    ty.clone()
                }
                _ => fail(inf, id, "`untangent` requires a tangent or cotangent"),
            }
        } else if real_components(ty) {
            wrap(ty.clone(), op == BuiltinId::Cotangent)
        } else {
            fail(inf, id, "tangent and cotangent components must be real")
        });
    }
    let Some(Inputs::Spec(entries)) = &call.inputs else {
        return Some(fail(
            inf,
            id,
            "derivative products require an explicit boundary",
        ));
    };
    if entries.is_empty() {
        return Some(fail(
            inf,
            id,
            "derivative products require selected variables",
        ));
    }
    let mut labels = HashSet::new();
    let mut nodes = HashSet::new();
    let mut fields = Vec::with_capacity(entries.len());
    let mut unresolved = false;
    for (index, (name, reference)) in entries.iter().enumerate() {
        if entries[..index].iter().any(|(_, r)| r == reference) {
            return Some(fail(inf, id, "derivative boundary nodes must be distinct"));
        }
        if !labels.insert(*name) {
            return Some(fail(inf, id, "derivative boundary labels must be distinct"));
        }
        let node = match reference.ns {
            RefNs::SelfMod => inf
                .module
                .binding_by_name(reference.name)
                .map(|b| inf.module.binding(b).rhs),
            RefNs::Local => inf.module.derivative_boundary_nodes(id).get(index).copied(),
            RefNs::Module(_) => {
                return Some(fail(
                    inf,
                    id,
                    "a derivative boundary must name nodes in the current graph",
                ));
            }
        };
        let Some(node) = node else {
            if reference.ns == RefNs::Local {
                return Some(Type::Deferred);
            }
            return Some(fail(inf, id, "unresolved derivative boundary"));
        };
        let identity = resolve_binding_refs(inf, node);
        if !nodes.insert(identity) {
            return Some(fail(inf, id, "derivative boundary nodes must be distinct"));
        }
        let Some(ty) = inf.lookup_type(node) else {
            unresolved = true;
            continue;
        };
        if matches!(ty, Type::Any | Type::Deferred | Type::Var(_)) {
            unresolved = true;
            continue;
        }
        if !ty.has_real_components() {
            return Some(fail(
                inf,
                id,
                "selected derivative variables must have real coordinates",
            ));
        }
        let Some(components) = ty.tangent_components() else {
            return Some(fail(inf, id, "unsupported derivative coordinates"));
        };
        fields.push((*name, components));
    }
    if unresolved {
        return Some(Type::Deferred);
    }
    if matches!(args[0].1, Type::Any | Type::Deferred | Type::Var(_)) {
        return Some(Type::Deferred);
    }
    let Some(output) = args[0].1.tangent_components() else {
        return Some(fail(
            inf,
            id,
            "the derivative output must have real coordinates",
        ));
    };
    let boundary = Type::Record(fields.into());
    let expected = if op == BuiltinId::Jvp {
        wrap(boundary.clone(), false)
    } else {
        wrap(output.clone(), true)
    };
    if matches!(args[1].1, Type::Any | Type::Deferred | Type::Var(_)) {
        return Some(Type::Deferred);
    }
    if !matches_shape(&args[1].1, &expected) {
        if gradient_form(inf, id, call) {
            return Some(fail(inf, id, "`gradient` requires a real scalar value"));
        }
        return Some(fail(
            inf,
            id,
            format!(
                "`{}` direction must have type {}",
                op.name(),
                inf.module.display_type(&expected)
            ),
        ));
    }
    Some(if op == BuiltinId::Jvp {
        wrap(output, false)
    } else {
        wrap(boundary, true)
    })
}

// The parser expands `gradient(value, ...)` to a `vjp` with a unit weight at the same span.
fn gradient_form(inf: &Inferencer<'_, '_>, id: NodeId, call: &Call) -> bool {
    let (Some(&weight), Some(span)) = (call.args.get(1), inf.module.span_of(id)) else {
        return false;
    };
    call.head == CallHead::Builtin(BuiltinId::Vjp)
        && matches!(inf.module.node(weight), flatppl_core::Node::Lit(flatppl_core::Scalar::Real(w)) if *w == 1.0)
        && inf.module.span_of(weight) == Some(span)
}

pub(super) fn set_member(inf: &mut Inferencer<'_, '_>, call: &Call) -> Type {
    let input = set_input(inf.module, call);
    let primal = set_element_type(inf, input);
    match primal.tangent_components() {
        Some(components) => wrap(
            components,
            call.head == CallHead::Builtin(BuiltinId::CotangentSet),
        ),
        None => Type::Deferred,
    }
}

pub(super) fn set_input(module: &flatppl_core::Module, call: &Call) -> Option<NodeId> {
    call.args.first().copied().or_else(|| {
        call.named
            .iter()
            .find(|arg| module.resolve(arg.name) == "s")
            .map(|arg| arg.value)
    })
}
