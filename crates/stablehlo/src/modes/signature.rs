//! Source names and dimension bindings paired with the tensors actually emitted.

use super::{Abi, fields_of, is_free_param};
use crate::{Dtype, ElemKind, EmitError, MlirTy, Value};
use flatppl_core::{BuiltinId, Call, CallHead, Module, Node, NodeId, Ref, RefNs, Type, graph};

/// Tensor ABI of a logdensity query. The runtime status is separate from the
/// authored outputs and, if present, follows them in the compiled function.
#[derive(Debug, Default)]
pub struct QuerySignature {
    pub entry: &'static str,
    pub inputs: Vec<TensorField>,
    pub outputs: Vec<TensorField>,
    pub runtime_status: Option<&'static str>,
    pub runtime_codes: Vec<i64>,
}

/// A single tensor, in argument or result order. Paths use one-based tuple
/// positions. Each axis can name a scalar input that fixes its extent.
#[derive(Debug)]
pub struct TensorField {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<Option<u64>>,
    pub extent_inputs: Vec<Option<String>>,
    pub parameter: bool,
}

impl QuerySignature {
    pub(super) fn describe(
        &mut self,
        m: &Module,
        abi: &Abi,
        dtype: Dtype,
        args: &[(String, MlirTy, ElemKind)],
        results: &[Value],
    ) -> Result<(), EmitError> {
        let mut inputs = args.iter().map(|(_, ty, elem)| (ty, *elem));
        for &sym in &abi.inputs {
            let rhs = m.binding(m.alias_target(sym).expect("bound ABI input")).rhs;
            let set = match m.node(rhs) {
                Node::Call(call) => match call.head {
                    CallHead::Builtin(BuiltinId::Elementof | BuiltinId::External) => {
                        argument(m, call, 0, "S")
                    }
                    CallHead::Builtin(BuiltinId::LoadData) => argument(m, call, 1, "valueset"),
                    _ => None,
                },
                _ => None,
            };
            let parameter = is_free_param(m, rhs);
            let name = m.resolve(sym);
            visit(m, name, m.type_of(rhs), set, &[], &mut |path, axes| {
                let mut field = tensor(path, dtype, inputs.next())?;
                field.parameter = parameter;
                for (slot, &axis) in field.extent_inputs.iter_mut().zip(axes) {
                    if let Node::Ref(Ref {
                        ns: RefNs::SelfMod,
                        name,
                    }) = m.node(axis)
                        && let Some(input) = abi
                            .inputs
                            .iter()
                            .find(|&&sym| m.alias_target(sym) == m.alias_target(*name))
                    {
                        *slot = Some(m.resolve(*input).to_owned());
                    }
                }
                self.inputs.push(field);
                Ok(())
            })?;
        }
        let mut outputs = results.iter().map(|v| (&v.ty, v.elem));
        for (i, &id) in abi.outputs.iter().enumerate() {
            let name = match m.node(id) {
                Node::Ref(r) => m.resolve(r.name).to_owned(),
                _ if abi.outputs.len() == 1
                    && matches!(m.type_of(id), Some(Type::Record(_) | Type::Table { .. })) =>
                {
                    String::new()
                }
                _ if abi.outputs.len() == 1 => "result".to_owned(),
                _ => format!("result_{}", i + 1),
            };
            visit(m, &name, m.type_of(id), None, &[], &mut |path, _| {
                self.outputs.push(tensor(path, dtype, outputs.next())?);
                Ok(())
            })?;
        }
        if inputs.next().is_some() || outputs.next().is_some() {
            return Err(EmitError::whole("extra tensor in emitted signature"));
        }
        Ok(())
    }
}

fn tensor(
    name: &str,
    dtype: Dtype,
    value: Option<(&MlirTy, ElemKind)>,
) -> Result<TensorField, EmitError> {
    let Some((ty, elem)) = value else {
        return Err(EmitError::whole(format!("no emitted tensor for {name}")));
    };
    let shape = match ty {
        MlirTy::Scalar => vec![],
        MlirTy::Ranked(shape) => shape.clone(),
        MlirTy::Key => vec![Some(2)],
        MlirTy::Tuple(_) => return Err(EmitError::whole("expected flattened tensor signature")),
    };
    Ok(TensorField {
        name: name.to_owned(),
        dtype: ty.element_type(dtype, elem),
        extent_inputs: vec![None; shape.len()],
        shape,
        parameter: false,
    })
}

fn argument(m: &Module, call: &Call, index: usize, name: &str) -> Option<NodeId> {
    call.args.get(index).copied().or_else(|| {
        call.named
            .iter()
            .find(|arg| m.resolve(arg.name) == name)
            .map(|arg| arg.value)
    })
}

fn visit(
    m: &Module,
    name: &str,
    ty: Option<&Type>,
    mut set: Option<NodeId>,
    outer: &[NodeId],
    leaf: &mut impl FnMut(&str, &[NodeId]) -> Result<(), EmitError>,
) -> Result<(), EmitError> {
    let mut axes = outer.to_vec();
    let call = |set, op| graph::expect_call(m, graph::resolve_ref(m, set).0, op);
    while let Some(power) = set.and_then(|s| call(s, BuiltinId::Cartpow)) {
        let Some(size) = argument(m, power, 1, "size") else {
            break;
        };
        if let Some(vector) = call(size, BuiltinId::Vector) {
            axes.extend_from_slice(&vector.args);
        } else {
            axes.push(size);
        }
        set = argument(m, power, 0, "S");
    }
    let product = set.and_then(|s| call(s, BuiltinId::Cartprod));
    if let Some(Type::Tuple(items)) = ty {
        for (index, item) in items.iter().enumerate() {
            let domain = product.and_then(|p| p.args.get(index)).copied();
            visit(
                m,
                &format!("{name}.{}", index + 1),
                Some(item),
                domain,
                &axes,
                leaf,
            )?;
        }
    } else if let Some(fields) = ty.and_then(|t| fields_of(m, t)) {
        for (field, t) in fields {
            let domain = product
                .and_then(|p| p.named.iter().find(|f| m.resolve(f.name) == field))
                .map(|f| f.value);
            let path = if name.is_empty() {
                field
            } else {
                format!("{name}.{field}")
            };
            visit(m, &path, Some(&t), domain, &axes, leaf)?;
        }
    } else {
        leaf(name, &axes)?;
    }
    Ok(())
}
