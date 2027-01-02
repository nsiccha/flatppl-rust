//! §07 "Array and table generation" (`onehot`), "Array and table operations"
//! (`reverse`, `tile`, `splitblocks`, `joinblocks`, `partition`, `blockdiagmat`,
//! `bandedmat`), "Membership, filtering, and bin selection" (`selectbins`,
//! `filter`) and "Binning" (`bincounts`).
//!
//! StableHLO shapes are static, so these operations need fixed sizes.
//! An array of arrays (§03 "Vectors of vectors are not interpreted as matrices")
//! lowers to the same tensor as a matrix, so its nesting is read from the inferred type.

use std::collections::{BTreeMap, HashSet};

use flatppl_core::{BuiltinId, ConstRef};
use flatppl_core::{CallHead, Node, NodeId, Scalar, Type};

use crate::emitter::{Axes, Emitter};
use crate::mlir::{ElemKind, MlirTy, Value};
use crate::ops::{args_exact, get_literal_value, linspace_points, static_length};
use crate::refuse::EmitError;

fn unbatched(e: &Emitter, id: NodeId, v: &Value, head: &str) -> Result<(), EmitError> {
    if e.batch_rank(v) == 0 {
        return Ok(());
    }
    Err(EmitError::at(
        id,
        format!("`{head}` has no batched lowering here"),
    ))
}

/// Static cell dimensions of an unbatched value.
fn dims(e: &Emitter, id: NodeId, v: &Value, head: &str) -> Result<Vec<u64>, EmitError> {
    unbatched(e, id, v, head)?;
    static_dims(id, e.cell_ty(v), head)
}

fn static_dims(id: NodeId, ty: MlirTy, head: &str) -> Result<Vec<u64>, EmitError> {
    match ty {
        MlirTy::Scalar => Ok(vec![]),
        MlirTy::Ranked(d) => d.into_iter().collect::<Option<Vec<_>>>().ok_or_else(|| {
            EmitError::at(id, format!("`{head}` needs a statically shaped operand"))
        }),
        _ => Err(EmitError::at(
            id,
            format!("`{head}` needs an array operand"),
        )),
    }
}

fn written_zero(e: &Emitter, node: NodeId) -> bool {
    matches!(e.node(e.resolve_ref_one(node)), Node::Lit(Scalar::Int(0)))
}

/// Read a scalar extent as shape metadata. Written sizes are positive, and
/// an extent computed from data may be zero.
pub(crate) fn fixed_extent(e: &mut Emitter, node: NodeId, head: &str) -> Result<u64, EmitError> {
    let extent = match e.unbound_node(node) {
        Some(Node::Lit(Scalar::Int(n))) => u64::try_from(*n).ok(),
        Some(Node::Call(c))
            if c.head == CallHead::Builtin(BuiltinId::Lengthof) && c.named.is_empty() =>
        {
            let [value] = args_exact(node, &c.args)?;
            Some(static_length(e, node, value)?)
        }
        _ => {
            let value = e.lower_node(node)?;
            e.constant_extent(&value)
        }
    }
    .ok_or_else(|| {
        EmitError::at(
            node,
            format!("`{head}` requires a statically known integer size"),
        )
    })?;
    if extent == 0 && written_zero(e, node) {
        return Err(EmitError::at(
            node,
            format!("a written `{head}` size must be positive"),
        ));
    }
    Ok(extent)
}

/// A vector's size can be written as either `n` or `[n]`.
pub(crate) fn fixed_vector_extent(
    e: &mut Emitter,
    node: NodeId,
    head: &str,
) -> Result<u64, EmitError> {
    if !matches!(e.type_of(node), Some(Type::Array { .. })) {
        return fixed_extent(e, node, head);
    }
    match fixed_sizes(e, node, head)?.as_slice() {
        [n] => Ok(*n),
        _ => Err(EmitError::at(
            node,
            format!("`{head}` requires a vector size"),
        )),
    }
}

fn fixed_sizes(e: &mut Emitter, node: NodeId, head: &str) -> Result<Vec<u64>, EmitError> {
    if matches!(e.type_of(node), Some(Type::Scalar(_))) {
        return Ok(vec![fixed_extent(e, node, head)?]);
    }
    if let Some(Node::Call(c)) = e.unbound_node(node)
        && c.head == CallHead::Builtin(BuiltinId::Vector)
        && c.named.is_empty()
    {
        return c
            .args
            .iter()
            .map(|&axis| fixed_extent(e, axis, head))
            .collect();
    }
    let value = e.lower_node(node)?;
    let axes = e.constant_integer_vector(&value).ok_or_else(|| {
        EmitError::at(
            node,
            format!("`{head}` requires statically known integer sizes"),
        )
    })?;
    // An earlier output can have materialized the written size vector.
    if axes.contains(&0)
        && let Node::Call(c) = e.node(e.resolve_ref_one(node))
        && c.head == CallHead::Builtin(BuiltinId::Vector)
        && axes
            .iter()
            .zip(&c.args)
            .any(|(&n, &axis)| n == 0 && written_zero(e, axis))
    {
        return Err(EmitError::at(
            node,
            format!("a written `{head}` size must be positive"),
        ));
    }
    axes.into_iter()
        .map(|n| {
            u64::try_from(n)
                .map_err(|_| EmitError::at(node, format!("`{head}` size cannot be negative")))
        })
        .collect()
}

/// The outer and inner ranks of an operand's inferred type: `(rank, 0)` for a plain
/// array, `(outer, inner)` for an array of arrays. A rowstacked matrix and a vector
/// of vectors lower to the same tensor, so only the type tells them apart.
fn nest_ranks(e: &Emitter, node: NodeId) -> Option<(usize, usize)> {
    let Type::Array { shape, elem } = e.type_of(node)? else {
        return None;
    };
    match elem.as_ref() {
        Type::Array { shape: inner, elem } if !matches!(elem.as_ref(), Type::Array { .. }) => {
            Some((shape.len(), inner.len()))
        }
        Type::Array { .. } => None,
        _ => Some((shape.len(), 0)),
    }
}

fn plain(e: &Emitter, id: NodeId, node: NodeId, head: &str) -> Result<(), EmitError> {
    match nest_ranks(e, node) {
        Some((_, 0)) => Ok(()),
        _ => Err(EmitError::at(
            id,
            format!("`{head}` lowers a plain array here, not an array of arrays"),
        )),
    }
}

fn tensor(dims: &[u64]) -> MlirTy {
    if dims.is_empty() {
        MlirTy::Scalar
    } else {
        MlirTy::Ranked(dims.iter().map(|&d| Some(d)).collect())
    }
}

fn layered(e: &mut Emitter, v: &Value, layers: Vec<usize>) -> Value {
    e.axes_view(v, Axes { batch: 0, layers })
}

/// `onehot(i, n)`: 1.0 at the 1-based position `i` of a length-`n` vector. A
/// fixed `i` outside 1..n refuses, since §07 defines no value there.
pub(crate) fn lower_onehot(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [i, n] = args_exact(id, args)?;
    let n = fixed_extent(e, n, "onehot")?;
    if n == 0 {
        return Err(EmitError::at(
            id,
            "onehot: an empty vector has no valid basis index",
        ));
    }
    let i = e.lower_node(i)?;
    unbatched(e, id, &i, "onehot")?;
    if e.cell_ty(&i) != MlirTy::Scalar {
        return Err(EmitError::at(
            id,
            "`onehot` under a broadcast has no lowering here: each cell is a vector",
        ));
    }
    if let Some(k) = e.constant_int(&i)
        && !(1..=n as i64).contains(&k)
    {
        return Err(EmitError::at(
            id,
            format!(
                "onehot: index {k} is outside 1..{n}; spec §07 defines `onehot(i, n)` for i ∈ {{1, …, n}}"
            ),
        ));
    }
    let i = e.checked_index(id, &i, n, 1)?;
    let idx = e.index_vector(n, false);
    let hit = e.compare("EQ", &idx, &i);
    Ok(e.convert(&hit, ElemKind::Real))
}

/// At high update density, avoid a full mask per update and batch lane.
pub(crate) fn point_sum(e: &mut Emitter, id: NodeId) -> Option<Result<Value, EmitError>> {
    use flatppl_core::{Dim, ScalarType};

    if e.restrict_enzyme_compatible() {
        return None;
    }
    let Type::Array { shape, elem } = e.type_of(id)? else {
        return None;
    };
    let [Dim::Static(n)] = **shape else {
        return None;
    };
    let n = n as usize;
    if n == 0 || **elem != Type::Scalar(ScalarType::Real) {
        return None;
    }
    let mut terms = Vec::new();
    let has_zero = point_terms(e, id, n, &mut HashSet::new(), &mut terms)?;
    // Each binary sum has one fewer join than updates.
    let updates = terms.len().div_ceil(2);
    if updates < 64 || updates < n.div_ceil(2) {
        return None;
    }
    if updates < n || updates < 128 {
        // Short sums usually fuse better as masks. Direct reads can become a
        // gather. Clustered writes still pay after egglog combines neighbours
        // because most additions run on scalars instead of whole vectors.
        let direct = updates >= n
            && (e.target() != crate::Target::Gpu || e.host_batch || has_zero)
            && terms.iter().flatten().all(|&(_, v)| {
                matches!(e.unbound_node(v), Some(Node::Call(c))
                    if matches!(c.head.builtin(), Some(BuiltinId::Get | BuiltinId::Get0)))
            });
        if !direct {
            let cells: HashSet<_> = terms.iter().flatten().map(|&(i, _)| i).collect();
            if cells.len() > updates / 3 {
                return None;
            }
        }
    }
    // Merge only overlapping cells. The postorder traversal keeps the
    // original grouping of additions even when several reads share a cell.
    let mut stack = Vec::new();
    for term in terms {
        if let Some((index, value)) = term {
            let v = match e.lower_node(value) {
                Ok(v) if v.elem == ElemKind::Real && v.ty == MlirTy::Scalar => v,
                Ok(_) => return None,
                Err(err) => return Some(Err(err)),
            };
            stack.push(BTreeMap::from([(index, v)]));
        } else {
            let rhs = stack.pop()?;
            let lhs = stack.last_mut()?;
            for (i, b) in rhs {
                lhs.entry(i).and_modify(|a| *a = e.add(a, &b)).or_insert(b);
            }
        }
    }
    let values = stack.pop()?;
    let add_zero = has_zero || values.len() > 1;
    let contiguous = values.keys().next_back()? + 1 - values.keys().next()? == values.len();
    let zero = e.scalar(0.0);
    let mut entries = vec![zero.clone(); n];
    for (index, value) in values {
        entries[index] = value;
    }
    let result = match e.gather_point_sums(&entries) {
        Some(sums) => sums,
        // On one GPU lane, gaps between runs make the fused concatenation
        // more expensive than independent masks.
        None if e.target() == crate::Target::Gpu && !e.host_batch && !contiguous => return None,
        None => e.vector(&entries),
    };
    // A zero initializer or a contribution to a different cell adds +0.
    // Preserve its effect on negative zero without materializing every mask.
    Some(Ok(if add_zero {
        let is_zero = e.compare("EQ", &result, &zero);
        e.select(&is_zero, &zero, &result)
    } else {
        result
    }))
}

/// Each point contributes one (index, scalar) pair. None joins two sums.
/// Return whether a literal zero vector also contributed to the sum.
fn point_terms(
    e: &Emitter,
    id: NodeId,
    n: usize,
    seen: &mut HashSet<NodeId>,
    terms: &mut Vec<Option<(usize, NodeId)>>,
) -> Option<bool> {
    if e.bound_tensor(id).is_some() {
        return None;
    }
    let Node::Call(call) = e.node(id) else {
        return None;
    };
    match (call.head.builtin()?, call.args.as_ref()) {
        // The normal memoized lowering handles shared subtrees.
        (BuiltinId::Add, &[a, b]) => {
            // A pullback can start from an explicit zero cotangent.
            for (zero, rest) in [(a, b), (b, a)] {
                if let Some(Node::Call(c)) = e.unbound_node(zero)
                    && c.head.builtin() == Some(BuiltinId::Fill)
                    && let &[v, len] = c.args.as_ref()
                    && matches!(e.unbound_node(v), Some(Node::Lit(Scalar::Real(r))) if r.to_bits() == 0)
                    && matches!(e.unbound_node(len), Some(Node::Lit(Scalar::Int(l))) if *l == n as i64)
                {
                    point_terms(e, rest, n, seen, terms)?;
                    return Some(true);
                }
            }
            // Reject ordinary chains of vector additions before walking
            // every prefix of the chain.
            if ![a, b].iter().all(|&child| {
                matches!(e.node(child), Node::Call(c) if matches!(c.head.builtin(),
                    Some(BuiltinId::Add | BuiltinId::Scatter | BuiltinId::Scatter0)))
            }) || !seen.insert(id)
            {
                return None;
            }
            let left = point_terms(e, a, n, seen, terms)?;
            let right = point_terms(e, b, n, seen, terms)?;
            terms.push(None);
            Some(left || right)
        }
        (op @ (BuiltinId::Scatter | BuiltinId::Scatter0), &[value, size, index]) => {
            // Egglog may share the same literal across sums. A memo entry
            // still denotes a fixed index when its tensor is a known scalar.
            let fixed = |v| match e.unbound_node(v) {
                Some(Node::Lit(Scalar::Int(i))) => Some(*i),
                _ => e.bound_tensor(v).and_then(|value| e.constant_int(&value)),
            };
            let size = fixed(size)?;
            let i = fixed(index)?;
            let index =
                usize::try_from(i.checked_sub(i64::from(op == BuiltinId::Scatter))?).ok()?;
            if size != n as i64 || index >= n {
                return None;
            }
            terms.push(Some((index, value)));
            Some(false)
        }
        _ => None,
    }
}

/// `scatter(values, size, selectors...)`: add each value at its selected position
/// of a zero array. An index or index vector selects coordinates of its axis. An
/// `all` axis is a whole window of `values`.
pub(crate) fn lower_scatter(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    base: i64,
) -> Result<Value, EmitError> {
    let head = if base == 0 { "scatter0" } else { "scatter" };
    let [values_id, size_id, selectors @ ..] = args else {
        return Err(EmitError::at(
            id,
            format!("`{head}` needs values, size and selectors"),
        ));
    };
    let size = fixed_sizes(e, *size_id, head)?;
    if selectors.len() != size.len() {
        return Err(EmitError::at(
            id,
            format!("`{head}` takes one selector per axis of `size` (spec §07)"),
        ));
    }
    if let [rows, _] = size[..]
        && let [indices, all] = *selectors
        && e.const_ref(all) == Some(ConstRef::Builtin(BuiltinId::All))
        && let Some(value) =
            crate::aggregate::paired_row_scatter(e, rows, base, indices, *values_id)?
    {
        return Ok(value);
    }
    if matches!(e.type_of(*values_id), Some(Type::Array { .. })) {
        plain(e, id, *values_id, head)?;
    }
    let values = e.lower_node(*values_id)?;
    let value_dims = static_dims(id, e.cell_ty(&values), head)?;
    if values.elem == ElemKind::Bool {
        return Err(EmitError::at(
            id,
            format!("`{head}` requires numeric values"),
        ));
    }
    let mut expected = Vec::new();
    let mut window = Vec::new();
    let mut selected = Vec::new();
    // Each coordinate is zero-based, with the values axis it varies along.
    let mut coordinates: Vec<(Value, Option<usize>)> = Vec::new();
    for (axis, (&selector, &n)) in selectors.iter().zip(&size).enumerate() {
        let keyword = e.const_ref(selector);
        if keyword == Some(ConstRef::Builtin(BuiltinId::All)) {
            window.push(expected.len());
            expected.push(n);
            continue;
        }
        if keyword == Some(ConstRef::Builtin(BuiltinId::Only)) {
            if n != 1 {
                return Err(EmitError::at(
                    id,
                    format!("`{head}`: `only` requires an axis of length one"),
                ));
            }
            selected.push(axis);
            coordinates.push((e.int_value_const(0), None));
            continue;
        }
        let index = crate::ops::lower_selector(e, selector)?;
        // The fixed indices of the whole axis, in order, select it as `all` does.
        let fixed = (e.batch_rank(&index) == 0)
            .then(|| e.constant_integer_vector(&index))
            .flatten();
        if fixed
            .as_deref()
            .is_some_and(|v| v.iter().copied().eq(base..base + n as i64))
        {
            window.push(expected.len());
            expected.push(n);
            continue;
        }
        selected.push(axis);
        let along = match e.cell_ty(&index) {
            MlirTy::Scalar => None,
            MlirTy::Ranked(d) if matches!(d[..], [Some(_)]) => {
                expected.push(d[0].unwrap_or_default());
                Some(expected.len() - 1)
            }
            _ => {
                return Err(EmitError::at(
                    id,
                    format!(
                        "`{head}`: a selector is an integer, an integer vector, `all` or `only`"
                    ),
                ));
            }
        };
        if index.elem != ElemKind::Int {
            return Err(EmitError::at(
                id,
                format!("`{head}`: a selector index must be an integer"),
            ));
        }
        if size.len() == 1
            && along.is_some()
            && let Some(result) =
                e.repeated_scatter(id, n, base, &index, fixed.as_deref(), &values)?
        {
            return Ok(result);
        }
        let index = e.checked_index(id, &index, n, base)?;
        let index = if base == 0 {
            index
        } else {
            let first = e.int_value_const(base);
            e.sub(&index, &first)
        };
        coordinates.push((index, along));
    }
    if expected != value_dims {
        return Err(EmitError::at(
            id,
            format!("`{head}`: `values` needs one element per selected position (spec §07)"),
        ));
    }
    if selected.is_empty() {
        return Ok(values);
    }
    if value_dims.contains(&0) {
        let zero = e.scatter_zero(values.elem);
        return Ok(e.broadcast_in_dim(&zero, &[], tensor(&size)));
    }
    // The index tensor has the shape of the non-window values axes.
    let point: Vec<u64> = value_dims
        .iter()
        .enumerate()
        .filter(|(axis, _)| !window.contains(axis))
        .map(|(_, &d)| d)
        .collect();
    // A coordinate varies along its values axis less the windows before it.
    let position = |axis: usize| window.iter().filter(|&&w| w < axis).count();
    let coordinates: Vec<(Value, Option<usize>)> = coordinates
        .into_iter()
        .map(|(index, along)| (index, along.map(|a| a - position(a))))
        .collect();
    // Each mapped invocation scatters into its own cell. Broadcast captured
    // values and indices to their common frame before expanding point axes.
    if e.batch_rank(&values) > 0 || coordinates.iter().any(|(i, _)| e.batch_rank(i) > 0) {
        let mut updates = values;
        for (index, _) in &coordinates {
            updates = e.broadcast_batches(&updates, index).0;
        }
        let batch = e.batch_rank(&updates);
        let frame = &static_dims(id, updates.ty.clone(), head)?[..batch];
        let shape = tensor(&[frame, &point].concat());
        let columns = coordinates
            .into_iter()
            .map(|(index, along)| {
                let (index, _) = e.broadcast_batches(&index, &updates);
                let map: Vec<_> = (0..batch as u64)
                    .chain(along.map(|a| (batch + a) as u64))
                    .collect();
                e.broadcast_in_dim(&index, &map, shape.clone())
            })
            .collect::<Vec<_>>();
        let window: Vec<_> = window.iter().map(|a| a + batch).collect();
        let selected: Vec<_> = selected.iter().map(|a| a + batch).collect();
        let out = e.scatter_add_selected(
            &[frame, &size].concat(),
            &selected,
            &columns,
            &window,
            &updates,
        );
        return Ok(e.axes_view(
            &out,
            Axes {
                batch,
                layers: vec![size.len()],
            },
        ));
    }
    if let Some(folded) = e.fold_scatter(&size, &selected, &coordinates, &window, &values) {
        return Ok(folded);
    }
    // One update per call is a select under a coordinate mask: elementwise, no scatter.
    if point.is_empty() {
        let shape = tensor(&size);
        let scalar = e.scatter_zero(values.elem);
        let zero = e.broadcast_in_dim(&scalar, &[], shape.clone());
        // Keep a fixed one-point update as scalar components in short GPU
        // recurrences. The next step can use them without a vector mask.
        if let Some(width) = e.step_update_width(&zero)
            && let [(index, None)] = coordinates.as_slice()
            && let Some(i) = e.constant_int(index)
            && (0..width as i64).contains(&i)
        {
            let mut rows = vec![scalar; width as usize];
            rows[i as usize] = values;
            return Ok(e.vector(&rows));
        }
        let mask = e.one_point_mask(&size, &selected, &coordinates, &zero);
        let others: Vec<u64> = (0..size.len() as u64)
            .filter(|axis| !selected.contains(&(*axis as usize)))
            .collect();
        let spread = e.broadcast_in_dim(&values, &others, shape);
        return Ok(e.select(&mask, &spread, &zero));
    }
    let columns: Vec<Value> = coordinates
        .into_iter()
        .map(|(index, along)| {
            let dims: Vec<u64> = along.map(|a| a as u64).into_iter().collect();
            e.broadcast_in_dim(&index, &dims, tensor(&point))
        })
        .collect();
    Ok(e.scatter_add_selected(&size, &selected, &columns, &window, &values))
}

/// `reverse(xs)` of a vector.
pub(crate) fn lower_reverse(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [xs] = args_exact(id, args)?;
    let v = e.lower_node(xs)?;
    static_dims(id, e.cell_ty(&v), "reverse")?;
    // A vector of vectors is a vector too: its outer order reverses.
    if !matches!(nest_ranks(e, xs), Some((1, _))) {
        return Err(EmitError::at(id, "`reverse` lowers a vector here"));
    }
    let axes = e.axes_of(&v);
    let value = e.reverse(&v, &[axes.batch as u64]);
    Ok(e.axes_view(&value, axes))
}

/// `tile(A, size)`: broadcast `A` to `[n₀, d₀, n₁, d₁, …]`, then merge each pair.
pub(crate) fn lower_tile(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [a, size] = args_exact(id, args)?;
    let v = e.lower_node(a)?;
    let d = static_dims(id, e.cell_ty(&v), "tile")?;
    let n = fixed_sizes(e, size, "tile")?;
    plain(e, id, a, "tile")?;
    if d.is_empty() || n.len() != d.len() {
        return Err(EmitError::at(
            id,
            "`tile` needs one tile count per axis of an array (spec §07)",
        ));
    }
    // Tile each cell independently. Mapped axes precede its tile counts.
    let batch = e.batch_rank(&v);
    let MlirTy::Ranked(operand) = &v.ty else {
        unreachable!("tile requires at least one cell axis")
    };
    let mut wide = operand[..batch].to_vec();
    wide.extend(n.iter().zip(&d).flat_map(|(&k, &m)| [Some(k), Some(m)]));
    let map: Vec<u64> = (0..batch)
        .chain((0..d.len()).map(|k| batch + 2 * k + 1))
        .map(|k| k as u64)
        .collect();
    let b = e.expand_axes(
        &v,
        &map,
        MlirTy::Ranked(wide),
        Axes {
            batch,
            layers: vec![2 * d.len()],
        },
    );
    let out: Vec<u64> = n.iter().zip(&d).map(|(k, m)| k * m).collect();
    Ok(e.reshape_cell(&b, tensor(&out)))
}

/// `splitblocks(A, b)`: reshape to `[q₀, b₀, q₁, b₁, …]` and move the block axes
/// inward, an array of `q` arrays of shape `b`.
pub(crate) fn lower_splitblocks(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [a, blocks] = args_exact(id, args)?;
    let v = e.lower_node(a)?;
    let d = dims(e, id, &v, "splitblocks")?;
    let b = fixed_sizes(e, blocks, "splitblocks")?;
    plain(e, id, a, "splitblocks")?;
    if d.is_empty() || b.len() != d.len() {
        return Err(EmitError::at(
            id,
            "`splitblocks` needs one block size per axis of an array",
        ));
    }
    if d.iter().zip(&b).any(|(m, k)| *k == 0 || m % k != 0) {
        return Err(EmitError::at(
            id,
            "splitblocks: each axis must be divisible by its block size (spec §07)",
        ));
    }
    let r = d.len();
    let pairs: Vec<u64> = d.iter().zip(&b).flat_map(|(m, k)| [m / k, *k]).collect();
    let v = e.reshape(&v, tensor(&pairs));
    let perm: Vec<u64> = (0..r as u64)
        .map(|k| 2 * k)
        .chain((0..r as u64).map(|k| 2 * k + 1))
        .collect();
    let t = e.transpose(&v, &perm);
    Ok(layered(e, &t, vec![r, r]))
}

/// `joinblocks(A)`: the inverse of `splitblocks`.
pub(crate) fn lower_joinblocks(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [a] = args_exact(id, args)?;
    let v = e.lower_node(a)?;
    let d = static_dims(id, e.cell_ty(&v), "joinblocks")?;
    // The type knows the nesting; a `splitblocks` result the type leaves open
    // carries it in its axes.
    let nesting = nest_ranks(e, a)
        .filter(|&(_, inner)| inner > 0)
        .or_else(|| match e.axes_of(&v).layers[..] {
            [outer, inner] => Some((outer, inner)),
            _ => None,
        });
    let Some((outer, inner)) = nesting else {
        return Err(EmitError::at(
            id,
            "`joinblocks` takes an array of arrays (spec §07)",
        ));
    };
    if outer != inner {
        return Err(EmitError::at(
            id,
            "joinblocks: the outer and inner arrays must have the same number of dimensions (spec §07)",
        ));
    }
    if d.len() != outer + inner {
        return Err(EmitError::at(
            id,
            "joinblocks: shape does not match the block structure",
        ));
    }
    let batch = e.batch_rank(&v);
    let perm = (0..batch)
        .chain((0..outer).flat_map(|k| [batch + k, batch + outer + k]))
        .map(|dim| dim as u64)
        .collect::<Vec<_>>();
    let t = e.transpose(&v, &perm);
    let t = e.axes_view(
        &t,
        Axes {
            batch,
            layers: vec![outer + inner],
        },
    );
    let out: Vec<u64> = (0..outer).map(|k| d[k] * d[outer + k]).collect();
    Ok(e.reshape_cell(&t, tensor(&out)))
}

/// `partition(xs, spec)` into equal groups, an array of arrays. Unequal groups
/// make a ragged array, which has no tensor form.
pub(crate) fn lower_partition(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [xs, spec] = args_exact(id, args)?;
    let v = e.lower_node(xs)?;
    let d = dims(e, id, &v, "partition")?;
    let [len, ref cell @ ..] = d[..] else {
        return Err(EmitError::at(id, "`partition` splits a vector"));
    };
    if !matches!(e.type_of(xs), Some(Type::Array { shape, .. }) if shape.len() == 1) {
        return Err(EmitError::at(id, "`partition` splits a vector"));
    }
    let sizes = fixed_sizes(e, spec, "partition")?;
    let n = sizes.first().copied().unwrap_or(0);
    let k = if e.node_ty(spec)?.0 == MlirTy::Scalar {
        if n == 0 || len % n != 0 {
            return Err(EmitError::at(
                id,
                format!(
                    "partition: a vector of length {len} does not split into groups of {n}; spec §07 requires the group size to divide the length"
                ),
            ));
        }
        len / n
    } else {
        let total: u64 = sizes.iter().sum();
        if total != len {
            return Err(EmitError::at(
                id,
                format!(
                    "partition: the group sizes sum to {total}, but the vector has length {len}; spec §07 requires them to sum to the length"
                ),
            ));
        }
        if sizes.iter().any(|&k| k != n) {
            return Err(EmitError::at(
                id,
                "partition: groups of unequal size make a ragged array, which has no tensor form here; equal groups lower",
            ));
        }
        sizes.len() as u64
    };
    let mut shape = vec![k, n];
    shape.extend_from_slice(cell);
    let r = e.reshape(&v, tensor(&shape));
    Ok(e.typed_axes(id, r))
}

/// `blockdiagmat(mats)`: each matrix padded to its diagonal position, summed.
/// A written `[A, B]` keeps its blocks apart, so they may differ in shape.
pub(crate) fn lower_blockdiagmat(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [mats] = args_exact(id, args)?;
    let blocks = match e.node(mats).clone() {
        Node::Call(c) if matches!(c.head, CallHead::Builtin(h) if e.resolve(h) == "vector") => c
            .args
            .iter()
            .map(|&m| e.lower_node(m))
            .collect::<Result<Vec<_>, _>>()?,
        _ => {
            let v = e.lower_node(mats)?;
            let d = dims(e, id, &v, "blockdiagmat")?;
            if nest_ranks(e, mats) != Some((1, 2)) {
                return Err(EmitError::at(
                    id,
                    "`blockdiagmat` takes a vector of matrices (spec §07)",
                ));
            }
            let [count, rows, cols] = d[..] else {
                return Err(EmitError::at(
                    id,
                    "blockdiagmat expects one outer axis and two matrix axes",
                ));
            };
            (0..count)
                .map(|i| {
                    let tile = e.slice(&v, &[i, 0, 0], &[i + 1, rows, cols], &[1, 1, 1]);
                    let block = e.reshape(&tile, tensor(&[rows, cols]));
                    layered(e, &block, vec![2])
                })
                .collect()
        }
    };
    let shapes = blocks
        .iter()
        .map(|b| match dims(e, id, b, "blockdiagmat")?[..] {
            [r, c] => Ok((r, c)),
            _ => Err(EmitError::at(
                id,
                "blockdiagmat: each block must be a matrix (spec §07)",
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (rows, cols) = shapes.iter().fold((0, 0), |(r, c), (a, b)| (r + a, c + b));
    if blocks.is_empty() {
        return Err(EmitError::at(
            id,
            "blockdiagmat: an empty vector of matrices has no tensor form here",
        ));
    }
    // The element kind inference gives the result: integer blocks stay integer.
    let kind = e.node_ty(id).map_or(ElemKind::Real, |(_, kind)| kind);
    let mut acc: Option<Value> = None;
    let (mut r0, mut c0) = (0, 0);
    for (b, (r, c)) in blocks.iter().zip(&shapes) {
        let b = e.convert(b, kind);
        let p = e.pad_zeros(&b, &[r0, c0], &[rows - r0 - r, cols - c0 - c]);
        acc = Some(match acc {
            None => p,
            Some(a) => e.add(&a, &p),
        });
        r0 += r;
        c0 += c;
    }
    Ok(acc.expect("nonempty"))
}

/// `bandedmat(v, rows)`: row `i` holds `v` from column `i`, in `v`'s element kind.
pub(crate) fn lower_bandedmat(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [v, rows] = args_exact(id, args)?;
    let v = e.lower_node(v)?;
    let [k] = dims(e, id, &v, "bandedmat")?[..] else {
        return Err(EmitError::at(id, "`bandedmat` takes a vector (spec §07)"));
    };
    let m = fixed_extent(e, rows, "bandedmat")?;
    if m == 0 {
        let empty = e.slice(&v, &[0], &[0], &[1]);
        return Ok(e.reshape(&empty, tensor(&[0, k.saturating_sub(1)])));
    }
    let row = e.reshape(&v, tensor(&[1, k]));
    let mut acc: Option<Value> = None;
    for i in 0..m {
        let p = e.pad_zeros(&row, &[i, i], &[m - 1 - i, m - 1 - i]);
        acc = Some(match acc {
            None => p,
            Some(a) => e.add(&a, &p),
        });
    }
    Ok(acc.expect("a positive row count"))
}

/// `bincounts(bins, data)` over edge vector `bins`: per bin, the number of data
/// points in `[eᵢ, eᵢ₊₁)`, the last bin closed on the right; points outside are
/// ignored. Counts are integers.
pub(crate) fn lower_bincounts(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [bins, data] = args_exact(id, args)?;
    let edges = e.lower_node(bins)?;
    let [ne] = dims(e, id, &edges, "bincounts")?[..] else {
        return Err(EmitError::at(
            id,
            "bincounts: multi-dimensional binning (a record of edge vectors) has no lowering here",
        ));
    };
    if ne < 2 {
        return Err(EmitError::at(
            id,
            "bincounts: at least two edges are needed for a bin",
        ));
    }
    let x = e.lower_node(data)?;
    let [m] = dims(e, id, &x, "bincounts")?[..] else {
        return Err(EmitError::at(id, "bincounts: the data must be a vector"));
    };
    let n = ne - 1;
    let fixed = fixed_reals(e, bins);
    let edges = e.convert(&edges, ElemKind::Real);
    let x = e.convert(&x, ElemKind::Real);
    let lo = e.slice(&edges, &[0], &[n], &[1]);
    let hi = e.slice(&edges, &[1], &[ne], &[1]);
    // §07: "Each edge vector must be strictly increasing".
    match fixed {
        Some(values) if values.windows(2).all(|pair| pair[0] < pair[1]) => {}
        Some(_) => {
            return Err(EmitError::at(
                id,
                "bincounts: the bin edges must be strictly increasing",
            ));
        }
        None => {
            let increasing = e.compare("LT", &lo, &hi);
            e.record_runtime_error(&increasing, 8);
        }
    }
    if n == 1 {
        let first = e.reshape(&lo, MlirTy::Scalar);
        let last = e.reshape(&hi, MlirTy::Scalar);
        let above = e.compare("GE", &x, &first);
        let below = e.compare("LE", &x, &last);
        let valid = e.and(&above, &below);
        let updates = e.convert(&valid, ElemKind::Int);
        let count = e.reduce_sum_last_axis(&updates);
        return Ok(e.reshape(&count, tensor(&[1])));
    }
    // Small GPU histograms fuse mask-and-reduce into one kernel. A scatter
    // needs extra launches, so reserve it for larger bin counts there.
    if e.int_fits(ne as i64) && (e.target() != crate::Target::Gpu || n > 256) {
        let zero = e.int_value_const(0);
        let one = e.int_value_const(1);
        let two = e.int_value_const(2);
        let end = e.int_value_const(ne as i64);
        let last = e.int_value_const(ne as i64 - 1);
        let mut lower = e.broadcast_in_dim(&zero, &[], tensor(&[m]));
        let mut upper = e.broadcast_in_dim(&end, &[], tensor(&[m]));
        // upper_bound(edges, x) needs at most bit_length(ne) rounds.
        // Completed searches retain their bounds and use a safe gather probe.
        for _ in 0..u64::BITS - ne.leading_zeros() {
            let active = e.compare("LT", &lower, &upper);
            let span = e.sub(&upper, &lower);
            let half = e.floor_div(&span, &two);
            let midpoint = e.add(&lower, &half);
            let probe = e.min(&midpoint, &last);
            let edge = e.gather_cells(&edges, &probe, 0);
            let right = e.compare("GE", &x, &edge);
            let left = e.not(&right);
            let right = e.and(&active, &right);
            let left = e.and(&active, &left);
            let next = e.add(&midpoint, &one);
            lower = e.select(&right, &next, &lower);
            upper = e.select(&left, &midpoint, &upper);
        }
        let first = e.gather_cells(&edges, &zero, 0);
        let final_edge = e.gather_cells(&edges, &last, 0);
        let above = e.compare("GE", &x, &first);
        let below = e.compare("LE", &x, &final_edge);
        let valid = e.and(&above, &below);
        let index = e.sub(&lower, &one);
        let final_bin = e.int_value_const(n as i64 - 1);
        let index = e.min(&index, &final_bin);
        let index = e.max(&index, &zero);
        let index = e.select(&valid, &index, &zero);
        let updates = e.convert(&valid, ElemKind::Int);
        // Independent partial histograms limit GPU atomic contention on skewed
        // data. Reduce a bounded bins-by-shards buffer, never bins-by-data.
        if e.target() == crate::Target::Gpu && m >= 4096 {
            let shards = m.div_ceil(256).min(256);
            if let Some(bins) = n
                .checked_mul(shards)
                .filter(|&bins| bins <= i32::MAX as u64)
            {
                let rows = e.index_vector(m, true);
                let width = e.int_value_const(shards as i64);
                let shard = e.floor_mod(&rows, &width);
                let index = e.mul(&index, &width);
                let index = e.add(&index, &shard);
                let counts = e.scatter_counts(bins, &index, &updates);
                let counts = e.reshape(&counts, tensor(&[n, shards]));
                return Ok(e.reduce_sum_last_axis(&counts));
            }
        }
        return Ok(e.scatter_counts(n, &index, &updates));
    }
    let grid = tensor(&[n, m]);
    let xs = e.broadcast_in_dim(&x, &[1], grid.clone());
    let los = e.broadcast_in_dim(&lo, &[0], grid.clone());
    let his = e.broadcast_in_dim(&hi, &[0], grid.clone());
    let above = e.compare("GE", &xs, &los);
    let below_open = e.compare("LT", &xs, &his);
    let below_closed = e.compare("LE", &xs, &his);
    let row = e.index_vector(n, true);
    let last_int = e.int_value_const(n as i64 - 1);
    let is_last = e.compare("EQ", &row, &last_int);
    let is_last = e.broadcast_in_dim(&is_last, &[0], grid);
    let below = e.select(&is_last, &below_closed, &below_open);
    let inside = e.and(&above, &below);
    // A sum of at most 2^24 zeros/ones is exact even in f32. Preserve the
    // faster fused GPU reduction in that range, then use native integers.
    let kind = if m <= 1 << 24 {
        ElemKind::Real
    } else {
        ElemKind::Int
    };
    let ones = e.convert(&inside, kind);
    let counts = e.reduce_sum_last_axis(&ones);
    Ok(e.convert(&counts, ElemKind::Int))
}

/// The values of a fixed real scalar or vector, ±inf included. The emitter's
/// constant table holds finite values only, so `inf`, `-inf`, a written vector
/// holding them and `extlinspace` are read from the expression.
fn fixed_reals(e: &mut Emitter, node: NodeId) -> Option<Vec<f64>> {
    let node = e.resolve_ref_one(node);
    let scalar = |e: &mut Emitter, n: NodeId| match fixed_reals(e, n)?[..] {
        [x] => Some(x),
        _ => None,
    };
    let head = match e.node(node).clone() {
        Node::Const(s) => Some((e.resolve(s).to_owned(), Vec::new())),
        Node::Call(c) => e.head_name(c.head).map(|h| (h.to_owned(), c.args.to_vec())),
        _ => None,
    };
    match head.as_ref().map(|(h, a)| (h.as_str(), &a[..])) {
        Some(("inf", [])) => return Some(vec![f64::INFINITY]),
        Some(("neg", &[x])) => return scalar(e, x).map(|x| vec![-x]),
        Some(("vector", args)) => return args.iter().map(|&a| scalar(e, a)).collect(),
        Some(("extlinspace", args)) => {
            let points = linspace_points(e, node, args).ok()?;
            let mut edges = vec![f64::NEG_INFINITY];
            edges.extend(e.constant_reals(&points)?);
            edges.push(f64::INFINITY);
            return Some(edges);
        }
        _ => {}
    }
    let v = e.lower_node(node).ok()?;
    let v = if e.cell_ty(&v) == MlirTy::Scalar {
        e.reshape(&v, MlirTy::Ranked(vec![Some(1)]))
    } else {
        v
    };
    e.constant_reals(&v)
}

/// The closed or half-open bounds of a `selectbins` region: `(lo, lo_open, hi)`.
fn region_bounds(
    e: &mut Emitter,
    id: NodeId,
    region: NodeId,
) -> Result<(f64, bool, f64), EmitError> {
    let fixed = |e: &mut Emitter, n: NodeId| match fixed_reals(e, n)?[..] {
        [x] => Some(x),
        _ => None,
    };
    let resolved = e.resolve_ref_one(region);
    match e.node(resolved).clone() {
        Node::Const(s) => match e.const_ref(resolved) {
            Some(ConstRef::Builtin(BuiltinId::Reals)) => {
                Ok((f64::NEG_INFINITY, false, f64::INFINITY))
            }
            Some(ConstRef::Builtin(BuiltinId::Posreals)) => Ok((0.0, true, f64::INFINITY)),
            Some(ConstRef::Builtin(BuiltinId::Nonnegreals)) => Ok((0.0, false, f64::INFINITY)),
            Some(ConstRef::Builtin(BuiltinId::Unitinterval)) => Ok((0.0, false, 1.0)),
            _ => Err(EmitError::at(
                id,
                format!(
                    "selectbins: region `{}` is not an interval of reals",
                    e.resolve(s)
                ),
            )),
        },
        Node::Call(c)
            if matches!(c.head, CallHead::Builtin(h) if e.resolve(h) == "interval")
                && c.args.len() == 2 =>
        {
            match (fixed(e, c.args[0]), fixed(e, c.args[1])) {
                (Some(lo), Some(hi)) => Ok((lo, false, hi)),
                _ => Err(EmitError::at(
                    id,
                    "selectbins: the region bounds must be fixed, since they decide the result length",
                )),
            }
        }
        _ => Err(EmitError::at(
            id,
            "selectbins: the region must be an interval or a predefined interval set",
        )),
    }
}

/// `selectbins(edges, region, counts)`: the counts of the bins that intersect
/// `region`. Bins are `[eᵢ, eᵢ₊₁)`, the last closed, as in `bincounts`. The
/// selection fixes the result length, so edges and region must be fixed.
pub(crate) fn lower_selectbins(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [edges, region, counts] = args_exact(id, args)?;
    let ev = e.lower_node(edges)?;
    dims(e, id, &ev, "selectbins")?;
    let Some(edges) = fixed_reals(e, edges) else {
        return Err(EmitError::at(
            id,
            "selectbins: the edges must be fixed, since they decide the result length",
        ));
    };
    let (lo, lo_open, hi) = region_bounds(e, id, region)?;
    let cv = e.lower_node(counts)?;
    let [n] = dims(e, id, &cv, "selectbins")?[..] else {
        return Err(EmitError::at(id, "selectbins: the counts must be a vector"));
    };
    if edges.len() as u64 != n + 1 {
        return Err(EmitError::at(
            id,
            "selectbins: `edges` must be one longer than `counts` (spec §07)",
        ));
    }
    if n == 0 {
        return Ok(cv);
    }
    let picked = flatppl_infer::selected_bins(&edges, lo, lo_open, hi)
        .map(|i| get_literal_value(e, id, cv.clone(), i as u64))
        .collect::<Result<Vec<_>, _>>()?;
    if picked.is_empty() {
        return Ok(e.slice(&cv, &[0], &[0], &[1]));
    }
    Ok(e.vector(&picked))
}

/// `filter(pred, xs)` over a vector. The result length is static only when the
/// predicate is known for every element at emit time, as it is over fixed data.
/// The kept elements are then read at their fixed positions.
pub(crate) fn lower_filter(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [pred, data] = args_exact(id, args).map_err(|_| refuse_filter(id))?;
    let xs = e.lower_node(data)?;
    let [n] = dims(e, id, &xs, "filter").map_err(|_| refuse_filter(id))?[..] else {
        return Err(refuse_filter(id));
    };
    if n == 0 {
        return Ok(xs);
    }
    let mask = e.lower_broadcast(id, &[pred, data])?;
    let keep = (0..n as usize)
        .map(|i| match e.fixed_scalar_at(&mask, i) {
            Some(Scalar::Bool(b)) => Some(b),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| refuse_filter(id))?;
    let kept = (0..n)
        .filter(|&i| keep[i as usize])
        .map(|i| get_literal_value(e, id, xs.clone(), i))
        .collect::<Result<Vec<_>, _>>()?;
    if kept.is_empty() {
        return Ok(e.slice(&xs, &[0], &[0], &[1]));
    }
    Ok(e.vector(&kept))
}

/// `filter`'s result length depends on the data, which StableHLO's static
/// shapes cannot carry.
pub(crate) fn refuse_filter(id: NodeId) -> EmitError {
    EmitError::at(
        id,
        "`filter` keeps a data-dependent number of elements, and StableHLO shapes are static; \
         weight or mask the elements instead (for example with `ifelse`), or filter fixed data \
         before the query",
    )
}
