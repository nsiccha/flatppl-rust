//! Numeric multi-axis subset selection for §07 `get` / `get0`.
//!
//! The ordinary one-selector vector paths remain in `ops`: their established
//! slice/gather IR is a compatibility surface. This module owns the stricter
//! tensor contract: omitted trailing axes retain all entries, literal and
//! singleton axes collapse, and each shared integer-vector selector replaces
//! its own axis. Callable batch prefixes are carried but never selected.

use flatppl_core::{BuiltinId, ConstRef};
use flatppl_core::{Node, NodeId, Scalar};

use crate::emitter::Emitter;
use crate::mlir::{ElemKind, MlirTy, Value};
use crate::refuse::EmitError;

enum TensorSelector {
    Scalar(u64),
    DynamicScalar(Value),
    All,
    Vector(Value),
}

pub(crate) fn lower_multi_axis(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    base: i64,
) -> Result<Value, EmitError> {
    let Some((&container, selector_nodes)) = args.split_first() else {
        return Err(EmitError::at(
            id,
            "get/get0: expected a container and selectors",
        ));
    };
    if selector_nodes.is_empty() {
        return Err(EmitError::at(
            id,
            "get/get0: expected at least one selector",
        ));
    }

    let operand = e.lower_node(container)?;
    let operand = e.with_typed_axes(container, operand);
    let axes = e.axes_of(&operand);
    let (cell_dims, inner_dims) = match e.cell_ty(&operand) {
        MlirTy::Ranked(dims) if !axes.layers.is_empty() => {
            let (outer, inner) = dims.split_at(axes.layers[0]);
            (outer.to_vec(), inner.to_vec())
        }
        other => {
            return Err(EmitError::at(
                id,
                format!("get/get0: multi-axis selection requires a numeric array, got {other:?}"),
            ));
        }
    };
    if operand.elem == ElemKind::Bool {
        return Err(EmitError::at(
            id,
            "get/get0: multi-axis selection from a Boolean array is not implemented in the \
             StableHLO emitter (§07 `get` allows it); index a 0/1 real or integer array instead",
        ));
    }
    if selector_nodes.len() > cell_dims.len() {
        return Err(EmitError::at(
            id,
            format!(
                "get/get0: too many selectors ({}) for a rank-{} tensor cell",
                selector_nodes.len(),
                cell_dims.len()
            ),
        ));
    }

    let mut selectors = lower_selectors(e, id, selector_nodes, &cell_dims, base)?;
    selectors.resize_with(cell_dims.len(), || TensorSelector::All);
    // Mapped point selectors choose one scalar per batch. Flatten the shared
    // tensor only if the flat index fits the target integer width. Otherwise
    // gather one axis at a time using the original coordinates.
    if e.batch_rank(&operand) == 0
        && inner_dims.is_empty()
        && selectors.iter().all(|selector| {
            matches!(selector,
            TensorSelector::DynamicScalar(index) if e.batch_rank(index) > 0)
        })
        && let Some(size) = cell_dims
            .iter()
            .try_fold(1u64, |n, &dim| n.checked_mul(dim?))
        && match e.dtype() {
            crate::Dtype::F32 => i32::try_from(size).is_ok(),
            crate::Dtype::F64 => i64::try_from(size).is_ok(),
        }
    {
        let mut linear = e.int_value_const(0);
        let origin = e.int_value_const(base);
        for (selector, &dim) in selectors.iter().zip(&cell_dims) {
            let TensorSelector::DynamicScalar(index) = selector else {
                unreachable!()
            };
            let dim = dim.expect("dynamic scalar selectors require static axes");
            let extent = e.int_value_const(dim as i64);
            linear = e.mul(&linear, &extent);
            let zero = e.sub(index, &origin);
            linear = e.add(&linear, &zero);
        }
        let flattened = e.reshape(&operand, MlirTy::Ranked(vec![Some(size)]));
        let mut axes = e.axes_of(&operand);
        axes.layers = vec![1];
        let flattened = e.axes_view(&flattened, axes);
        let selected = e.gather_cells(&flattened, &linear, 0);
        return Ok(e.with_typed_axes(id, selected));
    }
    let batch = e.batch_rank(&operand);
    let physical_dims = match &operand.ty {
        MlirTy::Ranked(dims) if dims.iter().all(Option::is_some) => dims,
        _ => {
            return Err(EmitError::at(
                id,
                "get/get0: multi-axis selection needs a static tensor shape",
            ));
        }
    };
    let mut starts = vec![0; physical_dims.len()];
    let mut limits = physical_dims
        .iter()
        .map(|d| d.expect("static shape checked"))
        .collect::<Vec<_>>();
    let mut collapses = false;
    for (axis, selector) in selectors.iter().enumerate() {
        if let TensorSelector::Scalar(index) = selector {
            starts[batch + axis] = *index;
            limits[batch + axis] = index + 1;
            collapses = true;
        }
    }
    let sliced = if collapses {
        e.slice(&operand, &starts, &limits, &vec![1; physical_dims.len()])
    } else {
        operand
    };

    let mut kept_dims = limits[..batch]
        .iter()
        .copied()
        .map(Some)
        .collect::<Vec<_>>();
    kept_dims.extend(
        selectors
            .iter()
            .zip(&cell_dims)
            .filter_map(|(selector, &dim)| {
                (!matches!(selector, TensorSelector::Scalar(_))).then_some(dim)
            }),
    );
    // Select only the outer array axes. Each selected element retains its
    // complete vector/matrix payload, including nested array boundaries.
    kept_dims.extend(inner_dims);
    let kept_ty = if kept_dims.is_empty() {
        MlirTy::Scalar
    } else {
        MlirTy::Ranked(kept_dims)
    };
    let mut selected = if sliced.ty == kept_ty {
        sliced
    } else {
        e.reshape(&sliced, kept_ty)
    };

    let mut cell_axis = 0;
    for selector in &selectors {
        if matches!(
            selector,
            TensorSelector::Vector(_) | TensorSelector::DynamicScalar(_)
        ) && let MlirTy::Ranked(dims) = &selected.ty
            && dims.iter().any(Option::is_none)
        {
            return Err(EmitError::at(
                id,
                "get/get0: sequential gathers require static intermediate shapes",
            ));
        }
        match selector {
            TensorSelector::Scalar(_) => {}
            TensorSelector::All => cell_axis += 1,
            TensorSelector::Vector(index) => {
                selected = e.gather_axis(&selected, index, base, cell_axis);
                cell_axis += 1;
            }
            TensorSelector::DynamicScalar(index) => {
                let batch = e.batch_rank(&selected);
                let rank = match e.cell_ty(&selected) {
                    MlirTy::Ranked(dims) => dims.len(),
                    _ => unreachable!(),
                };
                let mut permutation: Vec<_> = (0..batch as u64).collect();
                permutation.push((batch + cell_axis) as u64);
                permutation.extend(
                    (batch..batch + rank)
                        .filter(|&i| i != batch + cell_axis)
                        .map(|i| i as u64),
                );
                let moved = e.transpose(&selected, &permutation);
                let mut axes = e.axes_of(&selected);
                axes.layers = if rank == 1 {
                    vec![1]
                } else {
                    vec![1, rank - 1]
                };
                let moved = e.axes_view(&moved, axes);
                selected = e.gather_cells(&moved, index, base);
            }
        }
    }
    Ok(e.with_typed_axes(id, selected))
}

fn lower_selectors(
    e: &mut Emitter,
    id: NodeId,
    nodes: &[NodeId],
    cell_dims: &[Option<u64>],
    base: i64,
) -> Result<Vec<TensorSelector>, EmitError> {
    let mut selectors = Vec::with_capacity(nodes.len());
    for (&node, &extent) in nodes.iter().zip(cell_dims) {
        let selector = match e.node(node) {
            Node::Lit(Scalar::Int(i)) => {
                let Some(zero) = i.checked_sub(base).filter(|zero| *zero >= 0) else {
                    return Err(crate::ops::index_out_of_range(id, *i, base, extent));
                };
                if extent.is_some_and(|n| zero as u64 >= n) {
                    return Err(crate::ops::index_out_of_range(id, *i, base, extent));
                }
                TensorSelector::Scalar(zero as u64)
            }
            Node::Const(_) if e.const_ref(node) == Some(ConstRef::Builtin(BuiltinId::All)) => {
                TensorSelector::All
            }
            Node::Const(_) if e.const_ref(node) == Some(ConstRef::Builtin(BuiltinId::Only)) => {
                if extent != Some(1) {
                    return Err(EmitError::at(
                        id,
                        "get/get0: `only` requires an axis of length one",
                    ));
                }
                TensorSelector::Scalar(0)
            }
            _ => {
                let index = crate::ops::lower_selector(e, node)?;
                if index.elem == ElemKind::Int && e.cell_ty(&index) == MlirTy::Scalar {
                    let size = extent
                        .ok_or_else(|| EmitError::at(id, "get/get0 requires a static axis"))?;
                    let index = e.checked_index(id, &index, size, base)?;
                    selectors.push(TensorSelector::DynamicScalar(index));
                    continue;
                }
                if index.elem != ElemKind::Int
                    || e.batch_rank(&index) != 0
                    || !matches!(e.cell_ty(&index), MlirTy::Ranked(dims) if dims.len() == 1)
                    || e.axes_of(&index).layers.len() != 1
                {
                    return Err(EmitError::at(
                        id,
                        "get/get0: a non-literal multi-axis selector must be one shared rank-1 integer vector",
                    ));
                }
                let size =
                    extent.ok_or_else(|| EmitError::at(id, "get/get0 requires a static axis"))?;
                let index = e.checked_index(id, &index, size, base)?;
                TensorSelector::Vector(index)
            }
        };
        selectors.push(selector);
    }
    Ok(selectors)
}
