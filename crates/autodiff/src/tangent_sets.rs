use flatppl_core::{BuiltinId, Call, CallHead, Module, Node, NodeId, ValueSet, graph};

/// Erase a derivative set to the corresponding ordinary set of free real components.
pub(super) fn lower(module: &mut Module, op: NodeId, set: NodeId) -> Result<NodeId, crate::Error> {
    components(module, op, set)?
        .ok_or_else(|| crate::Error::new(Some(op), "derivative sets require real coordinates"))
}

fn argument(module: &Module, call: &Call, index: usize, name: &str) -> Option<NodeId> {
    call.args.get(index).copied().or_else(|| {
        call.named
            .iter()
            .find(|arg| module.resolve(arg.name) == name)
            .map(|arg| arg.value)
    })
}

fn components(
    module: &mut Module,
    op: NodeId,
    set: NodeId,
) -> Result<Option<NodeId>, crate::Error> {
    let (set, _) = graph::resolve_ref(module, set);
    let real = |module: &mut Module| {
        let name = module.intern("reals");
        module.alloc(Node::Const(name))
    };
    match module.node(set).clone() {
        Node::Const(name) => match module.resolve(name) {
            "reals" | "posreals" | "nonnegreals" | "unitinterval" => Ok(Some(real(module))),
            "integers" | "posintegers" | "nonnegintegers" | "booleans" => Ok(None),
            _ => Err(crate::Error::new(
                Some(op),
                "derivative sets require free real coordinates",
            )),
        },
        Node::Call(call) => match call.head {
            CallHead::Builtin(BuiltinId::Interval) => Ok(Some(real(module))),
            CallHead::Builtin(BuiltinId::Ordered) => {
                let count = argument(module, &call, 0, "n")
                    .ok_or_else(|| crate::Error::new(Some(set), "ordered needs a dimension"))?;
                let real = real(module);
                Ok(Some(graph::call(
                    module,
                    BuiltinId::Cartpow,
                    &[real, count],
                )))
            }
            CallHead::Builtin(BuiltinId::Cartpow) => {
                let inner = argument(module, &call, 0, "S")
                    .ok_or_else(|| crate::Error::new(Some(set), "cartpow needs an element set"))?;
                let size = argument(module, &call, 1, "size")
                    .ok_or_else(|| crate::Error::new(Some(set), "cartpow needs a shape"))?;
                let Some(inner) = components(module, op, inner)? else {
                    return Ok(None);
                };
                Ok(Some(graph::call(
                    module,
                    BuiltinId::Cartpow,
                    &[inner, size],
                )))
            }
            CallHead::Builtin(BuiltinId::Cartprod) if !call.named.is_empty() => {
                let mut fields = Vec::new();
                for mut field in call.named.into_vec() {
                    if let Some(value) = components(module, op, field.value)? {
                        field.value = value;
                        fields.push(field);
                    }
                }
                Ok(Some(module.alloc(Node::Call(Call {
                    head: CallHead::Builtin(BuiltinId::Cartprod),
                    args: Box::new([]),
                    named: fields.into(),
                    inputs: None,
                }))))
            }
            CallHead::Builtin(BuiltinId::Cartprod) => {
                let mut parts = Vec::new();
                for &part in &call.args {
                    parts.push(components(module, op, part)?.ok_or_else(|| {
                        crate::Error::new(
                            Some(op),
                            "positional product sets need real coordinates in every component",
                        )
                    })?);
                }
                Ok(Some(graph::call(module, BuiltinId::Cartprod, &parts)))
            }
            CallHead::Builtin(BuiltinId::TangentSet | BuiltinId::CotangentSet) => {
                let inner = argument(module, &call, 0, "s").ok_or_else(|| {
                    crate::Error::new(Some(set), "a derivative set needs a support")
                })?;
                components(module, op, inner)
            }
            _ => known_scalar_set(module, op, set),
        },
        _ => known_scalar_set(module, op, set),
    }
}

fn known_scalar_set(
    module: &mut Module,
    op: NodeId,
    set: NodeId,
) -> Result<Option<NodeId>, crate::Error> {
    match module.valueset_of(set) {
        Some(
            ValueSet::Reals
            | ValueSet::PosReals
            | ValueSet::NonNegReals
            | ValueSet::UnitInterval
            | ValueSet::Interval(..),
        ) => {
            let name = module.intern("reals");
            Ok(Some(module.alloc(Node::Const(name))))
        }
        _ => Err(crate::Error::new(
            Some(op),
            "dependent supports require explicit free coordinates before differentiation",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_table_sets_keep_the_shape_expression_and_real_column_order() {
        let mut module = flatppl_syntax::parse(
            "n = external(posintegers)\ns = cartpow(cartprod(z = cartpow(posreals, [2, 3]), count = integers, a = unitinterval), n)\nt = tangentset(s)\n",
        ).unwrap();
        let diagnostics = flatppl_infer::infer(&mut module);
        assert!(
            diagnostics
                .iter()
                .all(|d| d.severity != flatppl_infer::Severity::Error),
            "{diagnostics:?}"
        );
        let t = module
            .binding(module.binding_by_name(module.symbol("t").unwrap()).unwrap())
            .rhs;
        let Node::Call(call) = module.node(t) else {
            panic!()
        };
        let set = call.args[0];
        let (source, _) = graph::resolve_ref(&module, set);
        let Node::Call(power) = module.node(source) else {
            panic!()
        };
        let shape = power.args[1];
        let result = lower(&mut module, t, set).unwrap();
        let Node::Call(power) = module.node(result) else {
            panic!()
        };
        assert_eq!(power.head, CallHead::Builtin(BuiltinId::Cartpow));
        assert_eq!(power.args[1], shape);
        let Node::Call(columns) = module.node(power.args[0]) else {
            panic!()
        };
        assert_eq!(
            columns
                .named
                .iter()
                .map(|field| module.resolve(field.name))
                .collect::<Vec<_>>(),
            ["z", "a"]
        );
        let Node::Call(matrix_set) = module.node(columns.named[0].value) else {
            panic!()
        };
        assert_eq!(matrix_set.head, CallHead::Builtin(BuiltinId::Cartpow));
        assert!(
            matches!(module.node(matrix_set.args[0]), Node::Const(name) if module.resolve(*name) == "reals")
        );
        assert!(
            matches!(module.node(columns.named[1].value), Node::Const(name) if module.resolve(*name) == "reals")
        );
    }
}
