//! Shape changes used by tensor pullbacks.

use flatppl_core::graph;
use flatppl_core::graph::fold_add;
use flatppl_core::{Axis, Dim, Module, Node, NodeId, Scalar, ScalarType, Type};
use flatppl_core::{BuiltinId, ConstRef};

use crate::{Emitter, Error, REAL, Step, callbacks, real};

pub(super) fn real_shape(module: &Module, node: NodeId) -> Option<&[Dim]> {
    real_shape_of(module.type_of(node)?)
}

pub(super) fn real_shape_of(ty: &Type) -> Option<&[Dim]> {
    real_axes_of(ty).filter(|shape| fixed(shape))
}

// Rules that only need the rank can use axes from runtime data.
pub(super) fn real_axes(module: &Module, node: NodeId) -> Option<&[Dim]> {
    real_axes_of(module.type_of(node)?)
}

pub(super) fn real_axes_of(ty: &Type) -> Option<&[Dim]> {
    match ty {
        Type::Scalar(ScalarType::Real) => Some(&[]),
        Type::Array { shape, elem } if **elem == REAL => Some(shape),
        _ => None,
    }
}

// Complex coordinates use the same broadcast axes as real ones. Real
// matrix rules still check the element type separately.
pub(super) fn complex_axes(module: &Module, node: NodeId) -> Option<&[Dim]> {
    complex_axes_of(module.type_of(node)?)
}

pub(super) fn complex_axes_of(ty: &Type) -> Option<&[Dim]> {
    match ty {
        Type::Scalar(ScalarType::Complex) => Some(&[]),
        Type::Array { shape, elem } if **elem == Type::Scalar(ScalarType::Complex) => Some(shape),
        _ => None,
    }
}

pub(super) fn tangent_axes(module: &Module, node: NodeId) -> Option<&[Dim]> {
    tangent_axes_of(module.type_of(node)?)
}

pub(super) fn tangent_axes_of(ty: &Type) -> Option<&[Dim]> {
    real_axes_of(ty).or_else(|| complex_axes_of(ty))
}

pub(super) fn nested_vector(module: &Module, node: NodeId) -> Option<(u32, u32)> {
    nested_vector_type(module.type_of(node)?)
}

pub(super) fn nested_vector_type(ty: &Type) -> Option<(u32, u32)> {
    let Type::Array { shape: outer, elem } = ty else {
        return None;
    };
    let Type::Array { shape: inner, elem } = elem.as_ref() else {
        return None;
    };
    match (outer.as_ref(), inner.as_ref()) {
        ([Dim::Static(rows)], [Dim::Static(cols)]) if *rows > 0 && *cols > 0 && **elem == REAL => {
            Some((*rows, *cols))
        }
        _ => None,
    }
}

// Array cells retain their own axes inside the outer collection.
pub(super) fn array_of_arrays(ty: &Type) -> Option<(&[Dim], &Type)> {
    let Type::Array { shape, elem } = ty else {
        return None;
    };
    let cell_shape = real_shape_of(elem)?;
    (!shape.is_empty() && fixed(shape) && !cell_shape.is_empty()).then_some((shape, elem))
}

pub(super) fn vector_of_arrays(ty: &Type) -> Option<(Dim, &Type)> {
    let (outer, elem) = array_of_arrays(ty)?;
    let [rows] = *outer else {
        return None;
    };
    (real_shape_of(elem)?.len() > 1).then_some((rows, elem))
}

pub(super) fn add_terms(emitter: &mut Emitter, primal: NodeId, terms: &[NodeId]) -> NodeId {
    if terms.len() == 1 {
        return terms[0];
    }
    if let Some(ty) = emitter.module.type_of(primal)
        && (matches!(ty, Type::Record(_) | Type::Table { .. } | Type::Tuple(_))
            || array_of_arrays(ty).is_some())
    {
        return add_typed(emitter, &ty.clone(), terms);
    }
    // A folded zero term adds nothing to the other terms.
    let nonzero: Vec<_> = terms
        .iter()
        .copied()
        .filter(|&term| {
            !matches!(emitter.module.node(term), Node::Lit(flatppl_core::Scalar::Real(v)) if *v == 0.0)
        })
        .collect();
    match nonzero.as_slice() {
        [] => terms[0],
        [term] => *term,
        _ => fold_add(&mut emitter.module, &nonzero),
    }
}

pub(super) fn add_typed(emitter: &mut Emitter, ty: &Type, terms: &[NodeId]) -> NodeId {
    if terms.len() == 1 {
        return terms[0];
    }
    if let Type::Record(fields) = ty {
        crate::record::add(emitter, fields, terms, BuiltinId::Record)
    } else if let Some(columns) = crate::table::columns(ty) {
        crate::record::add(emitter, &columns, terms, BuiltinId::Table)
    } else if let Type::Tuple(items) = ty {
        crate::tuple::add(emitter, items, terms)
    } else if let Some((count, _)) = nested_vector_type(ty) {
        let matrices: Vec<_> = terms
            .iter()
            .map(|&term| restack(emitter, term, false))
            .collect();
        let m = &mut emitter.module;
        let matrix = fold_add(m, &matrices);
        callbacks::pack_rows(m, matrix, count)
    } else if array_of_arrays(ty).is_some() {
        let m = &mut emitter.module;
        let mut entries = Vec::with_capacity(terms.len());
        let cells: Vec<_> = (0..terms.len())
            .map(|index| callbacks::callback_input(m, &format!("term_{index}"), &mut entries))
            .collect();
        let sum = fold_add(m, &cells);
        let function = callbacks::reify(m, sum, entries);
        let args: Vec<_> = std::iter::once(function)
            .chain(terms.iter().copied())
            .collect();
        graph::call(m, BuiltinId::Broadcast, &args)
    } else {
        fold_add(&mut emitter.module, terms)
    }
}

/// Erase structured derivative arithmetic into arithmetic on its real leaves.
pub(super) fn lower_tangent_arithmetic(module: &mut Module, node: NodeId) -> Option<NodeId> {
    let (Type::Tangent(components) | Type::Cotangent(components)) = module.type_of(node)? else {
        return None;
    };
    let components = components.clone();
    let Node::Call(call) = module.node(node) else {
        return None;
    };
    let op = call.head.builtin()?;
    if !matches!(
        op,
        BuiltinId::Add | BuiltinId::Sub | BuiltinId::Neg | BuiltinId::Mul
    ) {
        return None;
    }
    let args = call.args.to_vec();
    let scalar = (op == BuiltinId::Mul)
        .then(|| {
            args.iter()
                .position(|&arg| module.type_of(arg) == Some(&REAL))
        })
        .flatten();
    Some(component_arithmetic(module, &components, op, &args, scalar))
}

fn component_arithmetic(
    module: &mut Module,
    ty: &Type,
    op: BuiltinId,
    args: &[NodeId],
    scalar: Option<usize>,
) -> NodeId {
    if let Some((_, cell)) = array_of_arrays(ty) {
        let mut entries = Vec::new();
        let mut operands = Vec::new();
        let children = args
            .iter()
            .enumerate()
            .map(|(slot, &arg)| {
                if Some(slot) == scalar {
                    arg
                } else {
                    operands.push(arg);
                    callbacks::callback_input(module, &format!("term_{slot}"), &mut entries)
                }
            })
            .collect::<Vec<_>>();
        let body = component_arithmetic(module, cell, op, &children, scalar);
        let function = callbacks::reify(module, body, entries);
        let args = std::iter::once(function)
            .chain(operands)
            .collect::<Vec<_>>();
        return graph::call(module, BuiltinId::Broadcast, &args);
    }
    if let Type::Tuple(items) = ty {
        let values = items
            .iter()
            .enumerate()
            .map(|(index, ty)| {
                let children = args
                    .iter()
                    .enumerate()
                    .map(|(slot, &arg)| {
                        if Some(slot) == scalar {
                            arg
                        } else {
                            crate::tuple::project(module, arg, index)
                        }
                    })
                    .collect::<Vec<_>>();
                component_arithmetic(module, ty, op, &children, scalar)
            })
            .collect::<Vec<_>>();
        return graph::call(module, BuiltinId::Tuple, &values);
    }
    let (fields, head) = match ty {
        Type::Record(fields) => (fields.to_vec(), BuiltinId::Record),
        Type::Table { .. } => (crate::table::columns(ty).unwrap(), BuiltinId::Table),
        _ => return graph::call(module, op, args),
    };
    let fields = fields
        .iter()
        .map(|(name, ty)| {
            let children = args
                .iter()
                .enumerate()
                .map(|(slot, &arg)| {
                    if Some(slot) == scalar {
                        arg
                    } else {
                        crate::record::project(module, arg, *name)
                    }
                })
                .collect::<Vec<_>>();
            (
                *name,
                component_arithmetic(module, ty, op, &children, scalar),
            )
        })
        .collect::<Vec<_>>();
    crate::record::build_named(module, head, &fields)
}

pub(super) fn numeric_shape(module: &Module, node: NodeId) -> Option<&[Dim]> {
    numeric_axes(module, node).filter(|shape| fixed(shape))
}

pub(super) fn numeric_axes(module: &Module, node: NodeId) -> Option<&[Dim]> {
    const INTEGER: Type = Type::Scalar(ScalarType::Integer);
    match module.type_of(node)? {
        Type::Scalar(ScalarType::Integer) => Some(&[]),
        Type::Array { shape, elem } if **elem == INTEGER => Some(shape),
        _ => real_axes(module, node),
    }
}

pub(super) fn matmul(module: &Module, args: &[NodeId]) -> bool {
    let axes = |id| numeric_axes(module, id).or_else(|| complex_axes(module, id));
    matches!(
        args,
        [a, b] if matches!(axes(*a), Some([_, _]))
            && matches!(axes(*b), Some([_] | [_, _]))
    )
}

pub(super) fn fixed(shape: &[Dim]) -> bool {
    shape.iter().all(|dim| matches!(dim, Dim::Static(_)))
}

pub(super) fn boolean_shape(module: &Module, node: NodeId) -> bool {
    const BOOL: Type = Type::Scalar(ScalarType::Boolean);
    match module.type_of(node) {
        Some(ty) if *ty == BOOL => true,
        Some(Type::Array { shape, elem }) => **elem == BOOL && fixed(shape),
        _ => false,
    }
}

/// Read the shaped cotangent in the original flat traversal order.
pub(super) fn array_pullback(
    emitter: &mut Emitter,
    bar: NodeId,
    step: &Step<'_>,
) -> Option<NodeId> {
    let [data, _, order] = *step.args.as_slice() else {
        return None;
    };
    let [Dim::Static(length)] = *real_shape(&emitter.module, data)? else {
        return None;
    };
    let dimensions = real_shape(&emitter.module, step.node)?
        .iter()
        .map(|dim| match dim {
            Dim::Static(size) if *size > 0 => Some(i64::from(*size)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let m = &mut emitter.module;
    let mut strides = vec![0; dimensions.len()];
    let mut stride = 1_i64;
    for position in (0..dimensions.len()).rev() {
        let position = int(m, position as i64);
        let index = graph::call(m, BuiltinId::Get0, &[order, position]);
        let axis = flatppl_infer::fixed_int_value(m, index)?.checked_sub(1)?;
        let axis = usize::try_from(axis).ok()?;
        let axis_stride = strides.get_mut(axis)?;
        if *axis_stride != 0 {
            return None;
        }
        *axis_stride = stride;
        stride = stride.checked_mul(dimensions[axis])?;
    }
    if stride != i64::from(length) || dimensions.is_empty() {
        return None;
    }
    if dimensions.len() == 1 {
        return Some(bar);
    }

    let length = int(m, i64::from(length));
    let shape = graph::call(m, BuiltinId::Zeros, &[length]);
    let positions = graph::call(m, BuiltinId::Indicesof0, &[shape]);
    let mut formals = Vec::new();
    let position = callbacks::callback_input(m, "position", &mut formals);
    let tensor = callbacks::callback_input(m, "cotangent", &mut formals);
    let mut selectors = vec![tensor];
    for (dimension, stride) in dimensions.into_iter().zip(strides) {
        let stride = int(m, stride);
        let dimension = int(m, dimension);
        let index = graph::call(m, BuiltinId::Div, &[position, stride]);
        selectors.push(graph::call(m, BuiltinId::Mod, &[index, dimension]));
    }
    let cell = graph::call(m, BuiltinId::Get0, &selectors);
    let pick = callbacks::reify(m, cell, formals);
    // A singleton collection supplies the same tensor to every index.
    let held = graph::call(m, BuiltinId::Vector, &[bar]);
    Some(graph::call(
        m,
        BuiltinId::Broadcast,
        &[pick, positions, held],
    ))
}

pub(super) fn int(module: &mut Module, value: i64) -> NodeId {
    module.alloc(Node::Lit(Scalar::Int(value)))
}

fn constant(module: &mut Module, op: BuiltinId) -> NodeId {
    let name = module.intern(op.name());
    module.alloc(Node::Const(name))
}

// Keep literal singleton parameters and the unit cotangent visible to
// broadcast folding. A named input may replace its RHS, so leave it opaque.
pub(super) fn singleton_number(module: &Module, id: NodeId) -> Option<f64> {
    let [item] = *graph::expect_call(module, id, BuiltinId::Vector)?.args else {
        return None;
    };
    match *module.node(item) {
        Node::Lit(Scalar::Real(x)) => Some(x),
        Node::Lit(Scalar::Int(x)) => Some(x as f64),
        _ => None,
    }
}

pub(super) fn unit_vector(module: &Module, id: NodeId) -> bool {
    let Some(fill) = graph::expect_call(module, id, BuiltinId::Fill) else {
        return false;
    };
    matches!(fill.args.as_ref(), &[item, size]
        if matches!(module.node(item), Node::Lit(Scalar::Real(1.0)))
        && matches!(module.node(size), Node::Lit(Scalar::Int(n)) if *n > 0))
}

pub(super) fn broadcast(module: &mut Module, op: BuiltinId, args: &[NodeId]) -> NodeId {
    // Drop a neutral shift or scale only when the other operand supplies the axis.
    if let (BuiltinId::Sub | BuiltinId::Divide, &[value, rhs]) = (op, args)
        && singleton_number(module, rhs) == Some(if op == BuiltinId::Sub { 0.0 } else { 1.0 })
    {
        let (resolved, _) = graph::resolve_ref(module, value);
        if matches!(real_shape(module, resolved), Some([_, ..])) || unit_vector(module, value) {
            return value;
        }
    }
    if let (BuiltinId::Mul, [left, right]) = (op, args) {
        for (&unit, &value) in [(left, right), (right, left)] {
            let (resolved, _) = graph::resolve_ref(module, value);
            if let Some(shape) = real_shape(module, resolved)
                && multiplicative_unit(module, unit, shape)
            {
                return value;
            }
        }
    }
    let head = constant(module, op);
    let args: Vec<_> = std::iter::once(head).chain(args.iter().copied()).collect();
    graph::call(module, BuiltinId::Broadcast, &args)
}

fn multiplicative_unit(module: &Module, unit: NodeId, shape: &[Dim]) -> bool {
    // A reference may be a promoted host input, regardless of its original RHS.
    let one = |node| {
        matches!(
            module.node(node),
            Node::Lit(Scalar::Real(1.0) | Scalar::Int(1))
        )
    };
    if one(unit) {
        return true;
    }
    if shape.is_empty() {
        return false;
    }
    let Some(fill) = graph::expect_call(module, unit, BuiltinId::Fill) else {
        return false;
    };
    let [value, size] = *fill.args else {
        return false;
    };
    if !one(value) || !fill.named.is_empty() || fill.inputs.is_some() {
        return false;
    }
    let dimension = |node, dim: Dim| {
        matches!((module.node(node), dim),
        (Node::Lit(Scalar::Int(n)), Dim::Static(size)) if *n == i64::from(size))
    };
    if let [dim] = shape
        && dimension(size, *dim)
    {
        return true;
    }
    graph::expect_call(module, size, BuiltinId::Vector).is_some_and(|sizes| {
        sizes.args.len() == shape.len()
            && sizes
                .args
                .iter()
                .zip(shape)
                .all(|(&node, &dim)| dimension(node, dim))
    })
}

pub(super) fn fill_like(emitter: &mut Emitter, value: NodeId, primal: NodeId) -> Option<NodeId> {
    let ty = emitter.module.type_of(primal)?.clone();
    fill_typed(emitter, value, primal, &ty)
}

pub(super) fn fill_typed(
    emitter: &mut Emitter,
    value: NodeId,
    primal: NodeId,
    ty: &Type,
) -> Option<NodeId> {
    if let Type::Record(fields) = ty {
        return crate::record::fill(emitter, value, primal, fields, BuiltinId::Record);
    }
    if let Some(columns) = crate::table::columns(ty) {
        return crate::record::fill(emitter, value, primal, &columns, BuiltinId::Table);
    }
    if let Type::Tuple(items) = ty {
        return crate::tuple::fill(emitter, value, primal, items, None);
    }
    if let Some((rows, cols)) = nested_vector_type(ty) {
        let m = &mut emitter.module;
        let cols = int(m, i64::from(cols));
        let row = graph::call(m, BuiltinId::Fill, &[value, cols]);
        let rows = int(m, i64::from(rows));
        return Some(graph::call(m, BuiltinId::Fill, &[row, rows]));
    }
    if let Some((outer, cell_type)) = array_of_arrays(ty) {
        let size = shape_arg(emitter, primal, outer)?;
        let cell = first_cell(&mut emitter.module, primal, outer.len());
        let value = fill_typed(emitter, value, cell, cell_type)?;
        return Some(graph::call(
            &mut emitter.module,
            BuiltinId::Fill,
            &[value, size],
        ));
    }
    let shape = tangent_axes_of(ty)?;
    let value = if complex_axes_of(ty).is_some()
        && matches!(emitter.module.node(value), Node::Lit(Scalar::Real(_)))
    {
        let zero = real(&mut emitter.module, 0.0);
        graph::call(&mut emitter.module, BuiltinId::Complex, &[value, zero])
    } else {
        value
    };
    if shape.is_empty() {
        return Some(value);
    }
    let size = shape_arg(emitter, primal, shape)?;
    Some(graph::call(
        &mut emitter.module,
        BuiltinId::Fill,
        &[value, size],
    ))
}

pub(super) fn seed(emitter: &mut Emitter, name: &str, primal: NodeId) -> Result<NodeId, Error> {
    let fail = || {
        Error::new(
            Some(primal),
            "cannot declare a matching tangent or cotangent input",
        )
    };
    let ty = emitter.module.type_of(primal).ok_or_else(fail)?.clone();
    if let Type::Tuple(items) = &ty {
        // A tuple has no valueset. The query ABI promotes this fixed binding.
        let zero = real(&mut emitter.module, 0.0);
        let input = crate::tuple::fill(emitter, zero, primal, items, None).ok_or_else(fail)?;
        return Ok(emitter.define(name, input));
    }
    let input = if let Some(set) = seed_set(emitter, primal, &ty) {
        graph::call(&mut emitter.module, BuiltinId::Elementof, &[set])
    } else {
        // A tuple nested inside a record has no valueset either. Its fixed
        // component value is promoted by the same query ABI as a whole tuple.
        let zero = real(&mut emitter.module, 0.0);
        fill_typed(emitter, zero, primal, &ty).ok_or_else(fail)?
    };
    Ok(emitter.define(name, input))
}

pub(super) fn seed_set(emitter: &mut Emitter, primal: NodeId, ty: &Type) -> Option<NodeId> {
    if let Type::Record(fields) = ty {
        return crate::record::seed_set(emitter, primal, fields);
    }
    if matches!(ty, Type::Table { .. }) {
        return crate::table::seed_set(emitter, primal, ty);
    }
    let reals = constant(&mut emitter.module, BuiltinId::Reals);
    if let Some((rows, cols)) = nested_vector_type(ty) {
        let m = &mut emitter.module;
        let cols = int(m, i64::from(cols));
        let row_set = graph::call(m, BuiltinId::Cartpow, &[reals, cols]);
        let rows = int(m, i64::from(rows));
        Some(graph::call(m, BuiltinId::Cartpow, &[row_set, rows]))
    } else if let Some((outer, cell_type)) = array_of_arrays(ty) {
        let size = shape_arg(emitter, primal, outer)?;
        let cell = first_cell(&mut emitter.module, primal, outer.len());
        let cell_set = seed_set(emitter, cell, cell_type)?;
        Some(graph::call(
            &mut emitter.module,
            BuiltinId::Cartpow,
            &[cell_set, size],
        ))
    } else {
        let shape = tangent_axes_of(ty).filter(|shape| fixed(shape))?;
        let domain = if complex_axes_of(ty).is_some() {
            constant(&mut emitter.module, BuiltinId::Complexes)
        } else {
            reals
        };
        if shape.is_empty() {
            Some(domain)
        } else {
            let size = shape_arg(emitter, primal, shape)?;
            Some(graph::call(
                &mut emitter.module,
                BuiltinId::Cartpow,
                &[domain, size],
            ))
        }
    }
}

pub(super) fn expand_like(
    emitter: &mut Emitter,
    term: NodeId,
    primal: NodeId,
) -> Result<NodeId, Error> {
    let zero = emitter.zero_like(primal)?;
    let m = &mut emitter.module;
    let yes = m.alloc(Node::Lit(Scalar::Bool(true)));
    Ok(broadcast(m, BuiltinId::Ifelse, &[yes, term, zero]))
}

/// The zero tangent of one cell of a vector literal.
pub(super) fn vector_cell_zero(
    emitter: &mut Emitter,
    vector: NodeId,
    cell: NodeId,
) -> Option<NodeId> {
    if emitter
        .module
        .type_of(vector)
        .is_some_and(|ty| nested_vector_type(ty).is_some() || vector_of_arrays(ty).is_some())
    {
        return emitter.zero_like(cell).ok();
    }
    let m = &mut emitter.module;
    let zero = real(m, 0.0);
    Some(if crate::math::scalar_complex(m, cell) {
        graph::call(m, BuiltinId::Complex, &[zero, zero])
    } else {
        zero
    })
}

fn cat_extent(module: &Module, input: NodeId) -> Option<(i64, bool)> {
    if let Some((count, _)) = nested_vector(module, input) {
        return Some((i64::from(count), true));
    }
    match numeric_shape(module, input)? {
        [] => Some((1, false)),
        [Dim::Static(n)] => Some((i64::from(*n), true)),
        _ => None,
    }
}

pub(super) fn cat_slice(
    emitter: &mut Emitter,
    bar: NodeId,
    args: &[NodeId],
    slot: usize,
) -> Option<NodeId> {
    let &input = args.get(slot)?;
    let offset = args[..slot].iter().try_fold(0i64, |offset, &arg| {
        offset.checked_add(cat_extent(&emitter.module, arg)?.0)
    })?;
    let (_, is_vector) = cat_extent(&emitter.module, input)?;
    let input = emitter.primal(input);
    let m = &mut emitter.module;
    let start = int(m, offset);
    let selector = if is_vector {
        let indices = graph::call(m, BuiltinId::Indicesof0, &[input]);
        if offset == 0 {
            indices
        } else {
            broadcast(m, BuiltinId::Add, &[indices, start])
        }
    } else {
        start
    };
    Some(graph::call(m, BuiltinId::Get0, &[bar, selector]))
}

/// The zero tangent of one part of a `cat`.
pub(super) fn cat_part_zero(emitter: &mut Emitter, part: NodeId) -> Option<NodeId> {
    if nested_vector(&emitter.module, part).is_some() {
        return emitter.zero_like(part).ok();
    }
    let zero = real(&mut emitter.module, 0.0);
    match numeric_shape(&emitter.module, part)? {
        [] => Some(zero),
        [dim] => {
            let dim = *dim;
            let size = shape_arg(emitter, part, &[dim])?;
            Some(graph::call(
                &mut emitter.module,
                BuiltinId::Fill,
                &[zero, size],
            ))
        }
        _ => None,
    }
}

pub(super) fn stack_pick(module: &mut Module, bar: NodeId, index: i64, columns: bool) -> NodeId {
    let index = int(module, index);
    let all = constant(module, BuiltinId::All);
    let selectors = if columns { [all, index] } else { [index, all] };
    indexed(module, bar, &selectors)
}

/// The rows (columns) of a matrix as a vector of vectors. One broadcast reads them all,
/// so the expression does not grow with `count`.
pub(super) fn unstack(emitter: &mut Emitter, bar: NodeId, count: u32, columns: bool) -> NodeId {
    let bar = emitter.primal(bar);
    let module = &mut emitter.module;
    let mut entries = Vec::new();
    let index = crate::callbacks::callback_input(module, "row", &mut entries);
    let matrix = crate::callbacks::callback_input(module, "matrix", &mut entries);
    let all = constant(module, BuiltinId::All);
    let selectors = if columns { [all, index] } else { [index, all] };
    let body = indexed(module, matrix, &selectors);
    let function = crate::callbacks::reify(module, body, entries);
    let count = int(module, i64::from(count));
    let range = graph::call(module, BuiltinId::Zeros, &[count]);
    let range = graph::call(module, BuiltinId::Indicesof, &[range]);
    let singleton = graph::call(module, BuiltinId::Vector, &[bar]);
    let vector = graph::call(module, BuiltinId::Broadcast, &[function, range, singleton]);
    emitter.unstacked.insert(vector, (bar, columns));
    vector
}

/// `rowstack(value)` (`colstack` with `columns`). When `value` is the vector of all rows
/// (columns) that `unstack` took from a matrix, stacking them again is that matrix.
pub(super) fn restack(emitter: &mut Emitter, value: NodeId, columns: bool) -> NodeId {
    let mut node = value;
    let mut bound = None;
    if let Node::Ref(reference) = emitter.module.node(node)
        && reference.ns == flatppl_core::RefNs::SelfMod
        && let Some(binding) = emitter.module.binding_by_name(reference.name)
    {
        node = emitter.module.binding(binding).rhs;
        bound = Some(binding);
    }
    if let Some(&(matrix, unstacked_columns)) = emitter.unstacked.get(&node)
        && unstacked_columns == columns
    {
        emitter.folded.extend(bound);
        return matrix;
    }
    let op = if columns {
        BuiltinId::Colstack
    } else {
        BuiltinId::Rowstack
    };
    graph::call(&mut emitter.module, op, &[value])
}

fn first_cell(module: &mut Module, value: NodeId, rank: usize) -> NodeId {
    let one = int(module, 1);
    indexed(module, value, &vec![one; rank])
}

pub(super) fn shape_arg(emitter: &mut Emitter, primal: NodeId, shape: &[Dim]) -> Option<NodeId> {
    if shape
        .iter()
        .any(|dim| matches!(dim, Dim::Dynamic | Dim::Static(0)))
    {
        // Derive the exact size from the primal, including empty axes.
        let primal = emitter.primal(primal);
        return Some(graph::call(
            &mut emitter.module,
            BuiltinId::Sizeof,
            &[primal],
        ));
    }
    let sizes: Vec<_> = shape
        .iter()
        .map(|&dim| {
            let Dim::Static(n) = dim else { unreachable!() };
            int(&mut emitter.module, i64::from(n))
        })
        .collect();
    if let [n] = sizes.as_slice() {
        Some(*n)
    } else {
        Some(graph::call(&mut emitter.module, BuiltinId::Vector, &sizes))
    }
}

pub(super) fn mean_pullback(emitter: &mut Emitter, bar: NodeId, primal: NodeId) -> Option<NodeId> {
    let shape = tangent_axes(&emitter.module, primal)?;
    let count = shape.iter().try_fold(1u64, |size, dim| match dim {
        Dim::Static(n) => size.checked_mul(u64::from(*n)),
        Dim::Dynamic => None,
    })?;
    let count = real(&mut emitter.module, count as f64);
    let value = graph::call(&mut emitter.module, BuiltinId::Divide, &[bar, count]);
    fill_like(emitter, value, primal)
}

/// Sum exactly the axes that broadcast repeated. Restore singleton dimensions
/// in their original positions, including singleton axes in the middle.
pub(super) fn sum_to_shape(
    emitter: &mut Emitter,
    bar: NodeId,
    output: NodeId,
    input: NodeId,
) -> Result<NodeId, Error> {
    let fail = || Error::new(Some(output), "pullback cannot reduce to the input shape");
    let full = tangent_axes(&emitter.module, output).ok_or_else(fail)?;
    let shape = tangent_axes(&emitter.module, input).ok_or_else(fail)?;
    if full == shape {
        return Ok(bar);
    }
    if shape.is_empty() {
        return Ok(graph::call(&mut emitter.module, BuiltinId::Sum, &[bar]));
    }
    if full.len() != shape.len() {
        return Err(fail());
    }
    let (kept, reduced): (Vec<_>, Vec<_>) =
        (0..shape.len()).partition(|&axis| shape[axis] == full[axis]);
    if reduced.iter().any(|&axis| shape[axis] != Dim::Static(1)) {
        return Err(fail());
    }
    let rank = shape.len();
    if kept.is_empty() {
        let scalar = graph::call(&mut emitter.module, BuiltinId::Sum, &[bar]);
        return fill_like(emitter, scalar, input).ok_or_else(fail);
    }
    let m = &mut emitter.module;
    let axes = axes(m, rank);
    let sliced = indexed(m, bar, &axes);
    let kept_axes: Vec<_> = kept.iter().map(|&axis| axes[axis]).collect();
    let sum = aggregate(m, &kept_axes, sliced);

    let zero = int(m, 0);
    let trailing = int(m, reduced.len() as i64);
    let expanded = graph::call(m, BuiltinId::Addaxes, &[sum, zero, trailing]);
    let order: Vec<_> = kept.into_iter().chain(reduced).collect();
    if order.iter().copied().eq(0..rank) {
        return Ok(expanded);
    }
    let reordered: Vec<_> = order.iter().map(|&axis| axes[axis]).collect();
    let cells = indexed(m, expanded, &reordered);
    Ok(aggregate(m, &axes, cells))
}

pub(super) fn drop_added_axes(
    emitter: &mut Emitter,
    bar: NodeId,
    primal: NodeId,
    leading: NodeId,
    output: NodeId,
) -> Option<NodeId> {
    let rank = real_shape(&emitter.module, primal)?.len();
    let output_rank = real_shape(&emitter.module, output)?.len();
    let leading = flatppl_infer::fixed_int_value(&mut emitter.module, leading)?;
    let start = usize::try_from(leading).ok()?;
    let end = start.checked_add(rank)?;
    if rank == 0 || end > output_rank {
        return None;
    }
    let m = &mut emitter.module;
    let one = int(m, 1);
    let all = constant(m, BuiltinId::All);
    let mut selectors = vec![one; output_rank];
    selectors[start..end].fill(all);
    Some(indexed(m, bar, &selectors))
}

pub(super) fn index_axes(module: &Module, selector: NodeId) -> Option<usize> {
    if let Node::Const(name) = module.node(selector) {
        return match module.resolve(*name) {
            "all" => Some(1),
            "only" => Some(0),
            _ => None,
        };
    }
    const INTEGER: Type = Type::Scalar(ScalarType::Integer);
    match module.type_of(selector)? {
        Type::Scalar(ScalarType::Integer) => Some(0),
        Type::Array { shape, elem } if **elem == INTEGER && fixed(shape) => Some(shape.len()),
        _ => None,
    }
}

pub(super) fn full_array_cell_access(module: &Module, args: &[NodeId]) -> bool {
    let Some((&array, indices)) = args.split_first() else {
        return false;
    };
    module
        .type_of(array)
        .and_then(array_of_arrays)
        .is_some_and(|(shape, _)| shape.len() > 1 && scalar_cell_indices(module, shape, indices))
}

fn scalar_cell_indices(module: &Module, shape: &[Dim], indices: &[NodeId]) -> bool {
    shape.len() == indices.len()
        && indices
            .iter()
            .zip(shape)
            .all(|(&index, &dim)| match module.node(index) {
                Node::Const(_) => {
                    module.const_ref(index) == Some(ConstRef::Builtin(BuiltinId::Only))
                        && dim == Dim::Static(1)
                }
                _ => index_axes(module, index) == Some(0),
            })
}

pub(super) fn scatter(
    emitter: &mut Emitter,
    bar: NodeId,
    primal: NodeId,
    selectors: &[NodeId],
    base: i64,
) -> Option<NodeId> {
    let ty = emitter.module.type_of(primal)?.clone();
    scatter_typed(emitter, bar, primal, selectors, base, &ty)
}

pub(super) fn scatter_typed(
    emitter: &mut Emitter,
    bar: NodeId,
    primal: NodeId,
    selectors: &[NodeId],
    base: i64,
    ty: &Type,
) -> Option<NodeId> {
    if let Type::Record(fields) = ty {
        return crate::record::scatter(
            emitter,
            bar,
            primal,
            fields,
            selectors,
            base,
            BuiltinId::Record,
        );
    }
    if let Type::Tuple(items) = ty {
        return crate::tuple::scatter(emitter, bar, primal, items, selectors, base);
    }
    if matches!(ty, Type::Table { .. }) {
        return crate::table::scatter(emitter, bar, primal, ty, selectors, base);
    }
    if let Some((count, _)) = nested_vector_type(ty) {
        let [selector] = *selectors else {
            return None;
        };
        let is_keyword =
            |keyword| emitter.module.const_ref(selector) == Some(ConstRef::Builtin(keyword));
        if is_keyword(BuiltinId::All) {
            return Some(bar);
        }
        if is_keyword(BuiltinId::Only) && count != 1 {
            return None;
        }
        let rank = index_axes(&emitter.module, selector)?;
        let primal = emitter.primal(primal);
        let matrix = graph::call(&mut emitter.module, BuiltinId::Rowstack, &[primal]);
        let bar = match rank {
            0 => bar,
            1 => restack(emitter, bar, false),
            _ => return None,
        };
        let shape = [Dim::Static(count), Dim::Static(nested_vector_type(ty)?.1)];
        let matrix = scatter_axes(emitter, bar, matrix, selectors, base, &shape)?;
        return Some(unstack(emitter, matrix, count, false));
    }
    if let Some((_, cell_type)) = vector_of_arrays(ty) {
        let [selector] = *selectors else {
            return None;
        };
        return scatter_array_cells(emitter, bar, primal, selector, base, cell_type);
    }
    if let Some((shape, cell)) = array_of_arrays(ty)
        && shape.len() > 1
        && scalar_cell_indices(&emitter.module, shape, selectors)
    {
        return scatter_whole_cell(emitter, bar, shape, cell, selectors, base);
    }
    let shape = tangent_axes_of(ty).filter(|axes| fixed(axes))?.to_vec();
    scatter_axes(emitter, bar, primal, selectors, base, &shape)
}

// Compare one axis coordinate at a time and place the whole cell where
// every selector matches. The broadcast reconstructs the nested array.
fn scatter_whole_cell(
    emitter: &mut Emitter,
    bar: NodeId,
    shape: &[Dim],
    cell: &Type,
    selectors: &[NodeId],
    base: i64,
) -> Option<NodeId> {
    let zero = real(&mut emitter.module, 0.0);
    let zero = fill_typed(emitter, zero, bar, cell)?;
    let m = &mut emitter.module;
    let mut boundary = Vec::new();
    let mut operands = Vec::new();
    let mut selected = None;
    for (axis, (&size, &selector)) in shape.iter().zip(selectors).enumerate() {
        let Dim::Static(size) = size else {
            return None;
        };
        let dim = int(m, i64::from(size));
        let zeros = graph::call(m, BuiltinId::Zeros, &[dim]);
        let indices = graph::call(
            m,
            if base == 0 {
                BuiltinId::Indicesof0
            } else {
                BuiltinId::Indicesof
            },
            &[zeros],
        );
        let leading = int(m, axis as i64);
        let trailing = int(m, (shape.len() - axis - 1) as i64);
        operands.push(graph::call(
            m,
            BuiltinId::Addaxes,
            &[indices, leading, trailing],
        ));
        let position = callbacks::callback_input(m, &format!("position_{axis}"), &mut boundary);
        let index = if matches!(m.node(selector), Node::Const(_)) {
            int(m, base)
        } else {
            selector
        };
        operands.push(index);
        let index = callbacks::callback_input(m, &format!("index_{axis}"), &mut boundary);
        let same = graph::call(m, BuiltinId::Equal, &[position, index]);
        selected = Some(selected.map_or(same, |previous| {
            graph::call(m, BuiltinId::Land, &[previous, same])
        }));
    }
    let adjoint = callbacks::callback_input(m, "adjoint", &mut boundary);
    let empty = callbacks::callback_input(m, "empty", &mut boundary);
    let one = int(m, 1);
    let size = graph::call(m, BuiltinId::Vector, &vec![one; shape.len()]);
    operands.push(graph::call(m, BuiltinId::Fill, &[bar, size]));
    operands.push(graph::call(m, BuiltinId::Fill, &[zero, size]));
    let value = graph::call(m, BuiltinId::Ifelse, &[selected?, adjoint, empty]);
    let callback = callbacks::reify(m, value, boundary);
    operands.insert(0, callback);
    Some(graph::call(m, BuiltinId::Broadcast, &operands))
}

fn scatter_array_cells(
    emitter: &mut Emitter,
    bar: NodeId,
    primal: NodeId,
    selector: NodeId,
    base: i64,
    cell_type: &Type,
) -> Option<NodeId> {
    if emitter.module.const_ref(selector) == Some(ConstRef::Builtin(BuiltinId::All)) {
        return Some(bar);
    }
    let gather_rank = index_axes(&emitter.module, selector)?;
    if gather_rank > 1 {
        return None;
    }
    let zero = real(&mut emitter.module, 0.0);
    let zero_cell = if gather_rank == 0 {
        Some(fill_typed(emitter, zero, bar, cell_type)?)
    } else {
        None
    };
    let m = &mut emitter.module;
    let mut entries = Vec::new();
    let row = callbacks::callback_input(m, "row", &mut entries);
    let selected = callbacks::callback_input(m, "selected", &mut entries);
    let seed = callbacks::callback_input(m, "seed", &mut entries);
    let body = if gather_rank == 0 {
        let same = graph::call(m, BuiltinId::Equal, &[row, selected]);
        let empty = callbacks::callback_input(m, "empty", &mut entries);
        graph::call(m, BuiltinId::Ifelse, &[same, seed, empty])
    } else {
        let axis_nodes = axes(m, real_shape_of(cell_type)?.len() + 1);
        let (&gather, cell_axes) = axis_nodes.split_first()?;
        let selected = indexed(m, selected, &[gather]);
        let value = indexed(m, seed, &axis_nodes);
        let same = graph::call(m, BuiltinId::Equal, &[row, selected]);
        let contribution = graph::call(m, BuiltinId::Ifelse, &[same, value, zero]);
        aggregate(m, cell_axes, contribution)
    };
    let m = &mut emitter.module;
    let function = callbacks::reify(m, body, entries);
    let indices = if base == 0 {
        BuiltinId::Indicesof0
    } else {
        BuiltinId::Indicesof
    };
    let rows = graph::call(m, indices, &[primal]);
    let selector = if m.const_ref(selector) == Some(ConstRef::Builtin(BuiltinId::Only)) {
        int(m, base)
    } else {
        selector
    };
    let selector = graph::call(m, BuiltinId::Vector, &[selector]);
    let bar = graph::call(m, BuiltinId::Vector, &[bar]);
    let mut args = vec![function, rows, selector, bar];
    if let Some(zero) = zero_cell {
        args.push(graph::call(m, BuiltinId::Vector, &[zero]));
    }
    Some(graph::call(m, BuiltinId::Broadcast, &args))
}

/// The transpose of `get(x, selectors...)` is `scatter(bar, sizeof(x), selectors...)`,
/// with `all` for each axis `get` leaves implicit.
fn scatter_axes(
    emitter: &mut Emitter,
    bar: NodeId,
    primal: NodeId,
    selectors: &[NodeId],
    base: i64,
    shape: &[Dim],
) -> Option<NodeId> {
    let rank = shape.len();
    if rank == 0 || selectors.len() > rank {
        return None;
    }
    let index_rank = |&selector: &NodeId| match emitter.module.node(selector) {
        Node::Const(_) => Some(0),
        _ => index_axes(&emitter.module, selector),
    };
    if selectors
        .iter()
        .map(index_rank)
        .collect::<Option<Vec<_>>>()?
        .iter()
        .any(|&r| r > 1)
    {
        return masked_scatter_axes(emitter, bar, primal, selectors, base, rank);
    }
    let mut args = vec![bar];
    let m = &mut emitter.module;
    let sizes: Vec<NodeId> = shape
        .iter()
        .map(|dim| match dim {
            Dim::Static(n) => Some(int(m, i64::from(*n))),
            Dim::Dynamic => None,
        })
        .collect::<Option<_>>()?;
    args.push(if let [n] = sizes[..] {
        n
    } else {
        graph::call(m, BuiltinId::Vector, &sizes)
    });
    for &selector in selectors {
        args.push(emitter.primal(selector));
    }
    for _ in selectors.len()..rank {
        args.push(constant(&mut emitter.module, BuiltinId::All));
    }
    let op = if base == 0 {
        BuiltinId::Scatter0
    } else {
        BuiltinId::Scatter
    };
    Some(graph::call(&mut emitter.module, op, &args))
}

/// An index array with several axes has no `scatter` form: compare every
/// position with every gathered index and sum the matches.
fn masked_scatter_axes(
    emitter: &mut Emitter,
    bar: NodeId,
    primal: NodeId,
    selectors: &[NodeId],
    base: i64,
    rank: usize,
) -> Option<NodeId> {
    let gather_rank =
        selectors
            .iter()
            .try_fold(0, |rank, &selector| match emitter.module.node(selector) {
                Node::Const(_) => Some(rank),
                _ => Some(rank + index_axes(&emitter.module, selector)?),
            })?;
    let selector_refs: Vec<_> = selectors.iter().map(|&id| emitter.primal(id)).collect();
    let primal = emitter.primal(primal);
    let m = &mut emitter.module;
    let axis_nodes = axes(m, rank + gather_rank);
    let (input_axes, mut gather_axes) = axis_nodes.split_at(rank);
    let mut bar_axes = Vec::new();
    let mut mask = None;
    let indices = graph::call(
        m,
        if base == 0 {
            BuiltinId::Indicesof0
        } else {
            BuiltinId::Indicesof
        },
        &[primal],
    );
    for (axis, &input_axis) in input_axes.iter().enumerate() {
        let Some(&selector) = selector_refs.get(axis) else {
            bar_axes.push(input_axis);
            continue;
        };
        if m.const_ref(selector) == Some(ConstRef::Builtin(BuiltinId::All)) {
            bar_axes.push(input_axis);
            continue;
        }
        let positions = if rank == 1 {
            indices
        } else {
            let axis = int(m, axis as i64 + 1);
            indexed(m, indices, &[axis])
        };
        let position = indexed(m, positions, &[input_axis]);
        let selected = if m.const_ref(selector) == Some(ConstRef::Builtin(BuiltinId::Only)) {
            int(m, base)
        } else {
            let dims = index_axes(m, selectors[axis])?;
            let (selected_axes, rest) = gather_axes.split_at(dims);
            gather_axes = rest;
            bar_axes.extend_from_slice(selected_axes);
            if selected_axes.is_empty() {
                selector
            } else {
                indexed(m, selector, selected_axes)
            }
        };
        let equal = graph::call(m, BuiltinId::Equal, &[position, selected]);
        mask = Some(match mask {
            Some(previous) => graph::call(m, BuiltinId::Land, &[previous, equal]),
            None => equal,
        });
    }
    let Some(mask) = mask else {
        return Some(bar);
    };
    let cell = if bar_axes.is_empty() {
        bar
    } else {
        indexed(m, bar, &bar_axes)
    };
    let zero = real(m, 0.0);
    // Sum over all gathered uses so repeated indices accumulate.
    let contribution = graph::call(m, BuiltinId::Ifelse, &[mask, cell, zero]);
    Some(aggregate(m, input_axes, contribution))
}

fn axes(module: &mut Module, rank: usize) -> Vec<NodeId> {
    (0..rank)
        .map(|axis| {
            let name = module.intern(&format!("ad{axis}"));
            module.alloc(Node::Axis(Axis {
                name,
                variance: None,
            }))
        })
        .collect()
}

fn indexed(module: &mut Module, value: NodeId, selectors: &[NodeId]) -> NodeId {
    let args: Vec<_> = std::iter::once(value)
        .chain(selectors.iter().copied())
        .collect();
    graph::call(module, BuiltinId::Get, &args)
}

pub(super) fn reduce_rows(module: &mut Module, operation: BuiltinId, matrix: NodeId) -> NodeId {
    let axes = axes(module, 2);
    let cell = indexed(module, matrix, &axes);
    let row_axis = graph::call(module, BuiltinId::Vector, &axes[..1]);
    let reduction = constant(module, operation);
    graph::call(module, BuiltinId::Aggregate, &[reduction, row_axis, cell])
}

fn aggregate(module: &mut Module, output_axes: &[NodeId], expression: NodeId) -> NodeId {
    let sum = constant(module, BuiltinId::Sum);
    let axes = graph::call(module, BuiltinId::Vector, output_axes);
    graph::call(module, BuiltinId::Aggregate, &[sum, axes, expression])
}

pub(super) fn cumulative_extreme(
    emitter: &mut Emitter,
    bar: NodeId,
    input: NodeId,
    output: NodeId,
    maximum: bool,
    forward: bool,
) -> Option<NodeId> {
    let [length] = *real_shape(&emitter.module, input)? else {
        return None;
    };
    if length == Dim::Static(0) {
        return Some(bar);
    }
    let source = emitter.primal(input);
    let prefix = emitter.primal(output);
    let m = &mut emitter.module;
    let indices = graph::call(m, BuiltinId::Indicesof, &[source]);
    let one = int(m, 1);
    let previous_indices = broadcast(m, BuiltinId::Sub, &[indices, one]);
    let previous_indices = broadcast(m, BuiltinId::Max, &[previous_indices, one]);
    let previous = graph::call(m, BuiltinId::Get, &[prefix, previous_indices]);
    let first = broadcast(m, BuiltinId::Equal, &[indices, one]);
    // At equal values, keep the previous winner. A finite tie between
    // distinct arguments is outside the smooth domain.
    let compare = if maximum {
        BuiltinId::Gt
    } else {
        BuiltinId::Lt
    };
    let better = broadcast(m, compare, &[source, previous]);
    let took = broadcast(m, BuiltinId::Lor, &[first, better]);
    // Position 1 always takes, so a 1 for "no change" leaves every running
    // maximum unchanged and keeps each winner a valid index.
    let changes = broadcast(m, BuiltinId::Ifelse, &[took, indices, one]);
    let winners = graph::call(m, BuiltinId::Cummax, &[changes]);
    m.set_type(
        winners,
        Type::Array {
            shape: Box::new([length]),
            elem: Box::new(Type::Scalar(ScalarType::Integer)),
        },
    );
    if forward {
        Some(graph::call(m, BuiltinId::Get, &[bar, winners]))
    } else {
        scatter(emitter, bar, input, &[winners], 1)
    }
}

pub(super) fn logsumexp(
    emitter: &mut Emitter,
    input: NodeId,
    output: NodeId,
    bar: NodeId,
    forward: bool,
) -> Option<NodeId> {
    let [_] = real_shape(&emitter.module, input)? else {
        return None;
    };
    let [] = real_shape(&emitter.module, output)? else {
        return None;
    };
    let input = emitter.primal(input);
    let m = &mut emitter.module;
    // Subtracting the rounded logsumexp loses relative precision when the
    // logarithmic coordinates share a large common offset.
    let maximum = graph::call(m, BuiltinId::Maximum, &[input]);
    let shifted = broadcast(m, BuiltinId::Sub, &[input, maximum]);
    let weights = broadcast(m, BuiltinId::Exp, &[shifted]);
    let total = graph::call(m, BuiltinId::Sum, &[weights]);
    let weights = broadcast(m, BuiltinId::Divide, &[weights, total]);
    let term = broadcast(m, BuiltinId::Mul, &[weights, bar]);
    Some(if forward {
        graph::call(m, BuiltinId::Sum, &[term])
    } else {
        term
    })
}
