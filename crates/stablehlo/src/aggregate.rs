//! `aggregate(f_reduction, output_axes, expr)` — spec §04 "Multi-axis
//! aggregation", reached from [`crate::ops::lower_builtin`]'s `"aggregate"`
//! arm (which is also where the surface `:=` sugar lands, since
//! `flatppl_syntax` desugars `C[.i, .k] := expr` to
//! `aggregate(sum, [.i, .k], expr)` in the parser). The determiniser passes
//! `aggregate` through unchanged — FlatPDL keeps it as `aggregate`, and each
//! backend lowers it as far as it needs — so this module is where it stops.
//!
//! ## The frame model
//!
//! §04 defines the operation pointwise: `aggregate` "evaluates `expr` at every
//! combination of values of its named axes and reduces the resulting scalars by
//! `f_reduction` along the axes that do not appear in `output_axes`". Unless a
//! direct reduction applies, a tensor shape represents that enumeration.
//!
//! 1. every distinct axis name in the body gets one dimension of a common
//!    **frame**, the `output_axes` first (in their declared order) and the
//!    reduced axes after them;
//! 2. every axis-indexed operand is broadcast into that frame — a
//!    literal-index position is sliced away first, and the surviving operand
//!    axes are permuted into ascending frame order so the
//!    `stablehlo.broadcast_in_dim` needs only a monotone dimension map;
//! 3. the body is evaluated ELEMENTWISE in the frame by the ordinary
//!    [`Emitter::lower_node`] walk — each `get(A, .i, .j)` node is
//!    [`Emitter::bind`]-seeded to its frame-shaped value first, exactly the
//!    mechanism `Emitter::lower_broadcast_userfn` uses for a monomorphised
//!    `functionof` input, so no arithmetic head needs an aggregate-aware
//!    variant;
//! 4. the frame's TRAILING axes (the reduced ones) are contracted with
//!    `f_reduction` ([`Emitter::reduce_trailing_axes`]), leaving the output axes
//!    in place and in declared order — no result transpose.
//!
//! Ordering the output axes FIRST is what makes step 4 a suffix reduction and
//! removes the final permutation; nothing in §04 constrains the frame's own
//! layout, only the result's ("an array of the shape declared by
//! `output_axes`").
//!
//! `mean`/`var`/`std` are DERIVED from the sum and the (statically known)
//! reduced-element count `n`, per §07's "Reductions" table: `mean` is
//! $\frac{1}{n}\sum_i x_i$, `var` is $\frac{1}{n-1}\sum_i (x_i - \bar x)^2$
//! (Bessel-corrected — §07's row, not the population variance; §04's own
//! column-wise example prints `[32, 2, 8]` for a 2-row matrix, which is the
//! $n-1$ denominator), and `std` is $\sqrt{\mathrm{var}}$.
//!
//! ## What refuses
//!
//! The frame model cannot express a repeated axis name inside ONE index list
//! (`A[.i, .i]`, a diagonal — `stablehlo.broadcast_in_dim` requires distinct
//! dimensions), a dynamic extent (the frame's shape is static text), or a
//! chained axis index (`A[.i][.j]`). Each refuses with a located diagnostic
//! rather than lowering something else. `metricsum` applies inverse-metric
//! contractions before indexing and raises output axes after reduction.

mod paired_scatter;
pub(crate) use paired_scatter::full_rows_matrix;

use std::collections::{HashMap, HashSet};

use flatppl_core::{Axis, CallHead, Dim, Node, NodeId, Scalar, ScalarType, Symbol, Type, Variance};
use flatppl_core::{BuiltinId, ConstRef};

use crate::emitter::{Axes, AxisReduce, Emitter, elem_rank};
use crate::mlir::{ElemKind, MlirTy, Value};
use crate::norms::checked_shape_product;
use crate::refuse::EmitError;

/// The eligible `f_reduction`s this module LOWERS.
///
/// §04 "Multi-axis aggregation" requires "an order-invariant vector-to-scalar
/// reduction" and, as of the `missing-reductions` spec draft (flatppl-design
/// `ee4c6fb`), lists TEN eligible built-ins: "`sum`, `prod`, `mean`, `var`, `std`,
/// `maximum`, `minimum`, `median`, `lany` and `lall`". The last two are eligible
/// and have no lowering here — see [`ELIGIBLE_BUT_UNLOWERED`], which keeps the
/// refusal from telling the caller they are ineligible when §04 says otherwise.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reduction {
    Sum,
    Prod,
    Mean,
    Var,
    Std,
    Max,
    Min,
    Median,
}

impl Reduction {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "sum" => Reduction::Sum,
            "prod" => Reduction::Prod,
            "mean" => Reduction::Mean,
            "var" => Reduction::Var,
            "std" => Reduction::Std,
            "maximum" => Reduction::Max,
            "minimum" => Reduction::Min,
            "median" => Reduction::Median,
            _ => return None,
        })
    }

    /// The `stablehlo.reduce` combine this reduction contracts with —
    /// `mean`/`var`/`std` all sum, then divide.
    fn combine(self) -> AxisReduce {
        match self {
            Reduction::Sum | Reduction::Mean | Reduction::Var | Reduction::Std => AxisReduce::Sum,
            Reduction::Prod => AxisReduce::Prod,
            Reduction::Max => AxisReduce::Max,
            Reduction::Min => AxisReduce::Min,
            Reduction::Median => unreachable!("median sorts rather than reducing"),
        }
    }

    /// Whether the reduction divides by a count.
    fn is_moment(self) -> bool {
        matches!(self, Reduction::Mean | Reduction::Var | Reduction::Std)
    }
}

/// One index selector of an axis-indexed `get`/`get0` in the body.
#[derive(Clone, Copy)]
enum Sel {
    /// An axis name — this operand dimension maps to that frame dimension.
    Axis(Axis),
    /// A literal index (already 0-based) — this operand dimension is sliced
    /// away before the operand enters the frame.
    Lit(u64),
    /// §07's `only` selector (surface `B[.i, !]`), "the unique element of an
    /// axis of size 1" — §04's "Relationship to broadcasting" indexes with it,
    /// so it is aggregation-body vocabulary. Sliced away like a [`Sel::Lit`],
    /// with the length-1 requirement checked.
    Only,
}

/// One axis-indexed `get`/`get0` call in the body: the node to bind, its
/// container, and one [`Sel`] per container dimension.
struct Site {
    get_id: NodeId,
    container: NodeId,
    sels: Vec<Sel>,
}

/// The common frame every indexed operand is broadcast into: one dimension per
/// distinct axis name, the `output_axes` first (in declared order) and the
/// reduced axes after them.
struct Frame {
    axes: Vec<Symbol>,
    lens: Vec<u64>,
    /// How many leading axes are `output_axes` — the rest are reduced away.
    n_out: usize,
}

impl Frame {
    fn ty(&self) -> MlirTy {
        MlirTy::Ranked(self.lens.iter().map(|&n| Some(n)).collect())
    }

    fn pos(&self, axis: Symbol) -> Option<usize> {
        self.axes.iter().position(|&a| a == axis)
    }
}

/// Lower `aggregate(f_reduction, output_axes, expr)` (spec §04) — see the
/// module doc for the frame model.
pub(crate) fn lower_aggregate(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [f_id, axes_id, body] = <[NodeId; 3]>::try_from(args).map_err(|_| {
        EmitError::at(
            id,
            format!(
                "aggregate: expected 3 arguments (f_reduction, output_axes, expr), got {}",
                args.len()
            ),
        )
    })?;

    let reduction = read_reduction(e, f_id)?;
    let output_axes = read_output_axes(e, axes_id, false)?;
    let output_axes = output_axes.iter().map(|axis| axis.name).collect::<Vec<_>>();
    if reduction == Reduction::Sum
        && let Some(scatter) = RowScatter::read(e, &output_axes, body)
        && let Some(result) = scatter.lower(e)?
    {
        return Ok(result);
    }

    let mut sites = Vec::new();
    collect_sites(e, body, &mut sites, &mut HashSet::new(), false)?;

    let frame = build_frame(e, id, &output_axes, &sites)?;
    if reduction == Reduction::Sum
        && e.target() == crate::Target::Cpu
        && let Some(counts) = count_thresholds(e, id, body, &sites, &frame)
    {
        return Ok(counts);
    }

    let mut bindings = Vec::with_capacity(sites.len());
    for site in &sites {
        let v = frame_operand(e, site, &frame)?;
        bindings.push((site.get_id, v));
    }

    let cell = e.lower_with_bindings(body, bindings)?;
    let cell = require_frame_shaped(e, id, &cell, &frame)?;
    reduce(e, id, reduction, &cell, &frame)
}

/// A fixed ordered grid makes the matching thresholds a prefix or suffix.
/// One binary search per point avoids the CPU's full comparison matrix.
fn count_thresholds(
    e: &mut Emitter,
    id: NodeId,
    body: NodeId,
    sites: &[Site],
    frame: &Frame,
) -> Option<Value> {
    let ([a, b], &[m, n]) = (sites, frame.lens.as_slice()) else {
        return None;
    };
    // Keep short reductions and small, foldable frames on the ordinary path.
    const SMALL_FRAME: u64 = 4_096;
    if frame.n_out != 1
        || e.node_kind(id) != ElemKind::Int
        || !e.int_fits(i64::try_from(n).ok()?)
        || n < 64
        || m.checked_mul(n)? <= SMALL_FRAME
    {
        return None;
    }
    let ([Sel::Axis(axis)], [Sel::Axis(_)]) = (&a.sels[..], &b.sels[..]) else {
        return None;
    };
    let Node::Call(call) = e.node(body) else {
        return None;
    };
    let CallHead::Builtin(op) = call.head else {
        return None;
    };
    if !call.named.is_empty() || call.args.as_ref() != [a.get_id, b.get_id] {
        return None;
    }
    let thresholds_first = axis.name == frame.axes[1];
    let direction = match (op.name(), thresholds_first) {
        ("le", true) | ("ge", false) => "LE",
        ("lt", true) | ("gt", false) => "LT",
        ("ge", true) | ("le", false) => "GE",
        ("gt", true) | ("lt", false) => "GT",
        _ => return None,
    };
    let (thresholds, points) = if thresholds_first { (a, b) } else { (b, a) };
    let mut edges = e.lower_node(thresholds.container).ok()?;
    let x = e.lower_node(points.container).ok()?;
    if e.batch_rank(&edges) != 0
        || matches!(&x.ty, MlirTy::Ranked(dims) if dims.contains(&None))
        || !matches!(edges.elem, ElemKind::Int | ElemKind::Real)
        || !matches!(x.elem, ElemKind::Int | ElemKind::Real)
        || !e.fixed_nondecreasing(&edges)
    {
        return None;
    }
    // Reverse the grid for a suffix. Complementing the opposite predicate
    // would give a full count for a NaN point, which matches no threshold.
    if matches!(direction, "GT" | "GE") {
        edges = e.reverse(&edges, &[0]);
    }
    // Each point selects one scalar from the same vector, including under
    // a mapped call. Keep the thresholds outside the callable batch.
    let axes = e.axes_of(&x);
    let x = e.axes_view(
        &x,
        Axes {
            batch: 0,
            layers: vec![axes.batch + 1],
        },
    );
    // Try extending the prefix by each power of two, starting at the largest.
    let zero = e.int_value_const(0);
    let one = e.int_value_const(1);
    let two = e.int_value_const(2);
    let last = e.int_value_const(n as i64 - 1);
    let advance = |e: &mut Emitter, count: &Value, step: &Value| {
        let offset = e.sub(step, &one);
        let index = e.add(count, &offset);
        let index = e.min(&index, &last);
        let threshold = e.gather_cells(&edges, &index, 0);
        let inside = e.compare(direction, &threshold, &x);
        let next = e.add(&index, &one);
        e.select(&inside, &next, count)
    };
    // Let mapped comparisons stay in a single CPU fusion. A constant result
    // can still fold even when the comparison frame is too big.
    if axes.batch != 0 || (m <= SMALL_FRAME && e.stored_constant_finite(&x).is_some()) {
        let mut count = zero;
        for bit in (0..=n.ilog2()).rev() {
            let step = e.int_value_const(1_i64 << bit);
            count = advance(e, &count, &step);
        }
        return Some(e.axes_view(&count, axes));
    }
    // Pair steps to halve loop-carried copies without duplicating a deep
    // chain of gathers in the CPU backend.
    let mut count = e.broadcast_in_dim(&zero, &[], x.ty.clone());
    let bits = u64::from(n.ilog2()) + 1;
    if bits % 2 == 1 {
        let step = e.int_value_const(1_i64 << (bits - 1));
        count = advance(e, &count, &step);
    }
    let pairs = bits / 2;
    let first = e.int_value_const(1_i64 << (2 * pairs - 1));
    let result = e.matrix_loop(pairs, 0, &[count], |e, index, state| {
        let shift = e.mul(index, &two);
        let step = e.binary("stablehlo.shift_right_logical", &first, &shift);
        let count = advance(e, &state[0], &step);
        let half = e.binary("stablehlo.shift_right_logical", &step, &one);
        vec![advance(e, &count, &half)]
    });
    let count = e.axes_view(&result[0], axes);
    e.set_range(&count, (0, n as i64));
    Some(count)
}

/// A sum of updates gated by equality with a leading axis position is a
/// scatter-add. Recognize it before allocating the Cartesian reduction frame.
struct RowScatter {
    len: u64,
    base: i64,
    indices: NodeId,
    updates: NodeId,
}

impl RowScatter {
    fn read(e: &Emitter, output_axes: &[Symbol], body: NodeId) -> Option<Self> {
        let [row, window @ ..] = output_axes else {
            return None;
        };
        let [mask, update, zero] = *builtin_args(e, body, "ifelse")? else {
            return None;
        };
        match e.node(zero) {
            Node::Lit(Scalar::Real(x)) if x.to_bits() == 0 => {}
            Node::Lit(Scalar::Int(0)) => {}
            _ => return None,
        }
        let [a, b] = *builtin_args(e, mask, "equal")? else {
            return None;
        };
        let (len, base, indices, use_axis) =
            Self::match_index(e, *row, a, b).or_else(|| Self::match_index(e, *row, b, a))?;
        if output_axes.contains(&use_axis) {
            return None;
        }
        let [updates, axes @ ..] = builtin_args(e, update, "get")? else {
            return None;
        };
        let Type::Array { shape, elem } = e.type_of(*updates)? else {
            return None;
        };
        if shape.len() != axes.len()
            || **elem != Type::Scalar(ScalarType::Real)
            || axes.len() != output_axes.len()
            || !axes
                .iter()
                .zip(std::iter::once(&use_axis).chain(window))
                .all(|(&node, &axis)| matches_axis(e, node, axis))
        {
            return None;
        }
        Some(Self {
            len,
            base,
            indices,
            updates: *updates,
        })
    }

    fn match_index(
        e: &Emitter,
        row: Symbol,
        range_cell: NodeId,
        index_cell: NodeId,
    ) -> Option<(u64, i64, NodeId, Symbol)> {
        let [range, row_axis] = *builtin_args(e, range_cell, "get")? else {
            return None;
        };
        if !matches_axis(e, row_axis, row) {
            return None;
        }
        let [indices, index_axis] = *builtin_args(e, index_cell, "get")? else {
            return None;
        };
        let Node::Axis(Axis {
            name,
            variance: None,
        }) = e.node(index_axis)
        else {
            return None;
        };
        let range_expr = if let Some(&[ranges, dim]) = builtin_args(e, range, "get") {
            if !matches!(e.node(dim), Node::Lit(Scalar::Int(1))) {
                return None;
            }
            ranges
        } else {
            range
        };
        let base = if matches!(builtin_args(e, range_expr, "indicesof"), Some([_])) {
            1
        } else if matches!(builtin_args(e, range_expr, "indicesof0"), Some([_])) {
            0
        } else {
            return None;
        };
        let Type::Array { shape, elem } = e.type_of(range)? else {
            return None;
        };
        let [Dim::Static(len)] = *shape.as_ref() else {
            return None;
        };
        // Subtracting one from i32::MIN wraps to i32::MAX, which must
        // remain out of bounds just as it was in the equality predicate.
        if **elem != Type::Scalar(ScalarType::Integer) || len > i32::MAX as u32 {
            return None;
        }
        Some((u64::from(len), base, indices, *name))
    }

    fn lower(self, e: &mut Emitter) -> Result<Option<Value>, EmitError> {
        if let Some(paired) = paired_scatter::PairedScatter::read(e, &self)
            && let Some(result) = paired.lower(e)?
        {
            return Ok(Some(result));
        }
        let indices = e.lower_node(self.indices)?;
        let updates = e.lower_node(self.updates)?;
        let (MlirTy::Ranked(index_dims), MlirTy::Ranked(update_dims)) = (&indices.ty, &updates.ty)
        else {
            return Ok(None);
        };
        if indices.elem != ElemKind::Int
            || updates.elem != ElemKind::Real
            || e.batch_rank(&indices) != 0
            || e.batch_rank(&updates) != 0
            || index_dims.len() != 1
            || index_dims[0].is_none()
            || update_dims.first() != index_dims.first()
            || update_dims.iter().any(Option::is_none)
        {
            return Ok(None);
        }
        let indices = if self.base == 0 {
            indices
        } else {
            let base = e.int_value_const(self.base);
            e.sub(&indices, &base)
        };
        Ok(Some(e.scatter_add_rows(self.len, &indices, &updates)))
    }
}

/// `scatter(updates, [rows, n], indices, all)` whose rows are a word-masked
/// quotient: the fused pair form of [`paired_scatter`], when it applies.
pub(crate) fn paired_row_scatter(
    e: &mut Emitter,
    rows: u64,
    base: i64,
    indices: NodeId,
    updates: NodeId,
) -> Result<Option<Value>, EmitError> {
    let row = RowScatter {
        len: rows,
        base,
        indices,
        updates,
    };
    match paired_scatter::PairedScatter::read(e, &row) {
        Some(paired) => paired.lower(e),
        None => Ok(None),
    }
}

fn builtin_args<'m>(e: &'m Emitter, node: NodeId, name: &str) -> Option<&'m [NodeId]> {
    let Node::Call(call) = e.node(node) else {
        return None;
    };
    if !call.named.is_empty()
        || !matches!(call.head, CallHead::Builtin(op) if e.resolve(op) == name)
    {
        return None;
    }
    Some(&call.args)
}

fn matches_axis(e: &Emitter, node: NodeId, name: Symbol) -> bool {
    matches!(e.node(node), Node::Axis(Axis { name: symbol, variance: None }) if *symbol == name)
}

/// §04 lowers each covariant input axis with inv(g), then raises covariant
/// output axes with g. All tensor axes retain their original storage order.
pub(crate) fn lower_metricsum(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [metric, axes_id, body] = crate::ops::args_exact(id, args)?;
    let metric = e.lower_node(metric)?;
    let inverse = e.matrix_inverse(id, &metric)?;
    let MlirTy::Ranked(metric_dims) = e.cell_ty(&metric) else {
        unreachable!()
    };
    let dimension = metric_dims[0].unwrap();
    let output_axes = read_output_axes(e, axes_id, true)?;
    let mut sites = Vec::new();
    collect_sites(e, body, &mut sites, &mut HashSet::new(), true)?;
    let mut occurrences: HashMap<Symbol, Vec<Variance>> = HashMap::new();
    for site in &sites {
        for selector in &site.sels {
            if let Sel::Axis(axis) = selector {
                occurrences
                    .entry(axis.name)
                    .or_default()
                    .push(axis.variance.unwrap());
            }
        }
    }
    for (&name, variances) in &occurrences {
        let valid = if let Some(output) = output_axes.iter().find(|a| a.name == name) {
            variances
                .iter()
                .all(|variance| Some(*variance) == output.variance)
        } else {
            variances.len() == 1 || (variances.len() == 2 && variances[0] != variances[1])
        };
        if !valid {
            return Err(EmitError::at(
                id,
                "metricsum: contracted axes must occur once upper and once lower; output axes must match their declared variance",
            ));
        }
    }
    let names = output_axes.iter().map(|a| a.name).collect::<Vec<_>>();
    let frame = build_frame(e, id, &names, &sites)?;
    if frame.lens.iter().any(|&n| n != dimension) {
        return Err(EmitError::at(
            id,
            "metricsum: tensor axes must match the metric dimension",
        ));
    }
    let mut bindings = Vec::with_capacity(sites.len());
    for site in &sites {
        let mut value = e.lower_node(site.container)?;
        for (axis, selector) in site.sels.iter().enumerate() {
            if let Sel::Axis(Axis {
                variance: Some(Variance::Lower),
                ..
            }) = selector
            {
                value = e.transform_axis(&value, &inverse, axis);
            }
        }
        let value = frame_value(e, site, &frame, value)?;
        bindings.push((site.get_id, value));
    }
    let cell = e.lower_with_bindings(body, bindings)?;
    let cell = require_frame_shaped(e, id, &cell, &frame)?;
    let mut result = reduce(e, id, Reduction::Sum, &cell, &frame)?;
    for (position, axis) in output_axes.iter().enumerate() {
        if axis.variance == Some(Variance::Lower) {
            result = e.transform_axis(&result, &metric, position);
        }
    }
    Ok(result)
}

/// §04's eligible `f_reduction`s that this module does NOT lower — a DIFFERENT
/// refusal from an ineligible name.
/// - `lany`/`lall` — a genuine `i1` reduction, and [`Emitter::reduce_trailing_axes`]
///   has no `and`/`or` combine. Adding one means an `AxisReduce` variant plus a
///   frame that is NOT widened to the aggregate node's kind, which is the one thing
///   `crate::aggregate::reduce` does to every frame today. The BARE `lany`/`lall`
///   lower ([`crate::order::lower_boolean_reduction`]), so only the aggregate
///   spelling is missing.
///
/// Recorded in `flatppl-dev/stablehlo-feature-matrix.md`.
const ELIGIBLE_BUT_UNLOWERED: &[&str] = &["lany", "lall"];

/// Read the `f_reduction` argument. §04 admits only the ten built-in
/// order-invariant reductions, named bare — a user function or a reference to a
/// binding refuses rather than being called elementwise.
fn read_reduction(e: &Emitter, f_id: NodeId) -> Result<Reduction, EmitError> {
    let name = match e.node(f_id) {
        Node::Const(sym) => e.resolve(*sym),
        _ => {
            return Err(EmitError::at(
                f_id,
                "aggregate: f_reduction must be one of the built-in reductions named bare",
            ));
        }
    };
    if let Some(r) = Reduction::parse(name) {
        return Ok(r);
    }
    if ELIGIBLE_BUT_UNLOWERED.contains(&name) {
        return Err(EmitError::at(
            f_id,
            format!(
                "aggregate: `{name}` IS an eligible reduction under §04 \"Multi-axis \
                 aggregation\", but has no lowering in this emitter. The bare `{name}(xs)` \
                 spelling lowers for `lany`/`lall`"
            ),
        ));
    }
    Err(EmitError::at(
        f_id,
        format!(
            "aggregate: `{name}` is not an eligible reduction — §04 \"Multi-axis \
             aggregation\" requires \"an order-invariant vector-to-scalar reduction\" and \
             lists the eligible built-ins as `sum`, `prod`, `mean`, `var`, `std`, `maximum`, \
             `minimum`, `median`, `lany` and `lall`"
        ),
    ))
}

/// Read `output_axes` — §04's "axis list of distinct axis names `[.name1,
/// .name2, ...]` listing the retained axes in output order. Repeated names are
/// a static error. The empty axis list `[]` is legal and denotes full reduction
/// to a scalar."
///
/// The list is the `vector(...)` call the parser builds for the bracket
/// literal; anything else (a computed value, a vector of non-axes) refuses,
/// since the result RANK would not be statically known.
fn read_output_axes(e: &Emitter, axes_id: NodeId, metric: bool) -> Result<Vec<Axis>, EmitError> {
    let refuse = || {
        EmitError::at(
            axes_id,
            "aggregate: output_axes must be a literal axis list `[.i, .k]` (possibly empty)",
        )
    };
    let Node::Call(c) = e.node(axes_id) else {
        return Err(refuse());
    };
    if !matches!(c.head, CallHead::Builtin(sym) if e.resolve(sym) == "vector") {
        return Err(refuse());
    }
    let mut out: Vec<Axis> = Vec::with_capacity(c.args.len());
    for &a in c.args.iter() {
        let Node::Axis(ax) = e.node(a) else {
            return Err(refuse());
        };
        if !metric && ax.variance.is_some() {
            return Err(EmitError::at(
                a,
                format!(
                    "aggregate: `.{}` carries a variance marker, which §05 \"Axis names and \
                     aggregation\" admits only inside `metricsum`",
                    e.resolve(ax.name)
                ),
            ));
        }
        if metric && ax.variance.is_none() {
            return Err(EmitError::at(
                a,
                "metricsum: an axis requires a variance marker",
            ));
        }
        if out.iter().any(|axis| axis.name == ax.name) {
            return Err(EmitError::at(
                a,
                format!(
                    "aggregate: output axis `.{}` is repeated — §04 requires output_axes to be \
                     distinct axis names",
                    e.resolve(ax.name)
                ),
            ));
        }
        out.push(*ax);
    }
    Ok(out)
}

/// Collect the body's axis-indexed `get`/`get0` calls, in encounter order.
///
/// Does NOT descend into a nested `aggregate`/`metricsum`: §04 makes axis names
/// "lexically scoped to the enclosing `aggregate(...)`", so an inner
/// aggregation's axes are its own and its node lowers through the ordinary
/// [`Emitter::lower_node`] dispatch (re-entering this module) when the body is
/// walked.
fn collect_sites(
    e: &Emitter,
    node: NodeId,
    out: &mut Vec<Site>,
    empty: &mut HashSet<NodeId>,
    metric: bool,
) -> Result<(), EmitError> {
    let Node::Call(c) = e.node(node) else {
        return Ok(());
    };
    if empty.contains(&node) {
        return Ok(());
    }
    let head = e.head_name(c.head).unwrap_or("");
    if matches!(head, "aggregate" | "metricsum") {
        return Ok(());
    }
    let indexing = matches!(head, "get" | "get0")
        && c.args
            .iter()
            .skip(1)
            .any(|&a| matches!(e.node(a), Node::Axis(_)));
    if indexing {
        let base: u64 = if head == "get" { 1 } else { 0 };
        let container = c.args[0];
        // A chained axis index (`A[.i][.j]`) would need this operand's own frame
        // value before the frame exists — refuse rather than order it wrongly.
        let mut inner = Vec::new();
        collect_sites(e, container, &mut inner, empty, metric)?;
        if !inner.is_empty() {
            return Err(EmitError::at(
                node,
                "aggregate: chained axis indexing (`A[.i][.j]`) has no frame form — write the \
                 axes in one index list (`A[.i, .j]`)",
            ));
        }
        let mut sels: Vec<Sel> = Vec::with_capacity(c.args.len() - 1);
        for &sel in c.args.iter().skip(1) {
            match e.node(sel) {
                Node::Axis(ax) => {
                    if !metric && ax.variance.is_some() {
                        return Err(EmitError::at(
                            sel,
                            format!(
                                "aggregate: `.{}` carries a variance marker, which §05 \"Axis \
                                 names and aggregation\" admits only inside `metricsum`",
                                e.resolve(ax.name)
                            ),
                        ));
                    }
                    if !metric
                        && sels
                            .iter()
                            .any(|s| matches!(s, Sel::Axis(a) if a.name == ax.name))
                    {
                        return Err(EmitError::at(
                            node,
                            format!(
                                "aggregate: axis `.{}` indexes two dimensions of one operand, \
                                 which denotes a diagonal — the aggregation frame gives each axis \
                                 name one dimension, so it has no form for this",
                                e.resolve(ax.name)
                            ),
                        ));
                    }
                    if metric && ax.variance.is_none() {
                        return Err(EmitError::at(
                            sel,
                            "metricsum: an axis requires a variance marker",
                        ));
                    }
                    sels.push(Sel::Axis(*ax));
                }
                Node::Lit(Scalar::Int(i)) => {
                    let Some(idx) = i
                        .checked_sub(base as i64)
                        .and_then(|k| u64::try_from(k).ok())
                    else {
                        return Err(EmitError::at(
                            sel,
                            format!("aggregate: index {i} is out of range"),
                        ));
                    };
                    sels.push(Sel::Lit(idx));
                }
                Node::Const(_) if e.const_ref(sel) == Some(ConstRef::Builtin(BuiltinId::Only)) => {
                    sels.push(Sel::Only)
                }
                Node::Const(_) if e.const_ref(sel) == Some(ConstRef::Builtin(BuiltinId::All)) => {
                    return Err(EmitError::at(
                        sel,
                        "aggregate: the `all` selector selects a whole axis (§07 \"Axis slicing \
                         with `all`\"), so the body would evaluate to an array per axis \
                         combination — §04 reduces \"the resulting scalars\". Name the axis \
                         instead (`A[.i, .j]`)",
                    ));
                }
                _ => {
                    return Err(EmitError::at(
                        sel,
                        "aggregate: an index in an aggregation body must be an axis name, an \
                         integer literal, or `!` (§04 admits `A[.i, 1, .j]` and `B[.i, !]`)",
                    ));
                }
            }
        }
        out.push(Site {
            get_id: node,
            container,
            sels,
        });
        return Ok(());
    }
    let start = out.len();
    for &a in c.args.iter() {
        collect_sites(e, a, out, empty, metric)?;
    }
    for named in c.named.iter() {
        collect_sites(e, named.value, out, empty, metric)?;
    }
    if out.len() == start {
        // Only successful zero-site scans are reusable. Positive scans must
        // still contribute sites inside later chained-index container probes.
        empty.insert(node);
    }
    Ok(())
}

/// Lower each site's container, check its shape against the site's selectors,
/// and assemble the frame: the `output_axes` in declared order, then the
/// reduced axes in first-encounter order.
///
/// §04: "All array dimensions indexed with the same axis name must have the same
/// length" (a disagreement is a static error), and "Every axis name in
/// `output_axes` must occur at least once in `expr`".
fn build_frame(
    e: &mut Emitter,
    id: NodeId,
    output_axes: &[Symbol],
    sites: &[Site],
) -> Result<Frame, EmitError> {
    // Axis extents, in first-encounter order over the sites.
    let mut lens: HashMap<Symbol, u64> = HashMap::new();
    let mut seen: Vec<Symbol> = Vec::new();
    for site in sites.iter() {
        let container = e.lower_node(site.container)?;
        let dims = match &container.ty {
            MlirTy::Ranked(dims) => dims[e.batch_rank(&container)..].to_vec(),
            other => {
                return Err(EmitError::at(
                    site.get_id,
                    format!(
                        "aggregate: an axis-indexed operand must be an array, got {other:?} — \
                         §04 indexes `expr`'s operands with axis names, so a non-tensor operand \
                         has no frame form"
                    ),
                ));
            }
        };
        if dims.len() != site.sels.len() {
            return Err(EmitError::at(
                site.get_id,
                format!(
                    "aggregate: {} index selector(s) for a rank-{} operand — a partial index \
                     yields an array per axis combination, and §04 reduces \"the resulting \
                     scalars\", so every dimension must be selected (§04's `A[.i, 1, .j]` names \
                     all three)",
                    site.sels.len(),
                    dims.len()
                ),
            ));
        }
        for (k, sel) in site.sels.iter().enumerate() {
            let Some(len) = dims[k] else {
                return Err(EmitError::at(
                    site.get_id,
                    "aggregate: a dynamic (`?`) dimension has no aggregation frame — the frame's \
                     shape is static text, and §04's equal-length rule cannot be checked against \
                     an unknown extent",
                ));
            };
            match sel {
                Sel::Lit(idx) => {
                    if *idx >= len {
                        return Err(EmitError::at(
                            site.get_id,
                            format!(
                                "aggregate: 0-based index {idx} is out of range for a dimension \
                                 of length {len}"
                            ),
                        ));
                    }
                }
                Sel::Only => {
                    if len != 1 {
                        return Err(EmitError::at(
                            site.get_id,
                            format!(
                                "aggregate: `!` indexes a dimension of length {len} — §07 \
                                 \"Singleton-axis indexing with `only`\" requires that \"the \
                                 indexed axis must be of length one\""
                            ),
                        ));
                    }
                }
                Sel::Axis(Axis { name, .. }) => match lens.get(name) {
                    Some(&prev) if prev != len => {
                        return Err(EmitError::at(
                            site.get_id,
                            format!(
                                "aggregate: axis `.{}` indexes dimensions of different lengths, \
                                 {prev} and {len} — §04 requires that \"all array dimensions \
                                 indexed with the same axis name must have the same length\"",
                                e.resolve(*name)
                            ),
                        ));
                    }
                    Some(_) => {}
                    None => {
                        lens.insert(*name, len);
                        seen.push(*name);
                    }
                },
            }
        }
    }

    let mut axes: Vec<Symbol> = Vec::with_capacity(seen.len());
    for &out in output_axes {
        if !lens.contains_key(&out) {
            return Err(EmitError::at(
                id,
                format!(
                    "aggregate: output axis `.{}` does not index anything in the body — §04 \
                     requires that \"every axis name in `output_axes` must occur at least once in \
                     `expr`\"",
                    e.resolve(out)
                ),
            ));
        }
        axes.push(out);
    }
    let n_out = axes.len();
    for name in seen {
        if !axes.contains(&name) {
            axes.push(name);
        }
    }
    let lens: Vec<u64> = axes.iter().map(|a| lens[a]).collect();
    Ok(Frame { axes, lens, n_out })
}

/// Bring one site's operand into the frame: slice away its literal-index
/// dimensions, permute the surviving ones into ascending frame order, then
/// `broadcast_in_dim` up to the frame's shape.
///
/// The permutation is emitted as its own `stablehlo.transpose` rather than
/// folded into `broadcast_in_dim`'s dimension map: StableHLO's
/// `broadcast_dimensions` need only be unique, but a NON-MONOTONE map is a
/// transposing broadcast that consumers vary in accepting, so the two steps stay
/// separate and the emitted map is always increasing.
fn frame_operand(e: &mut Emitter, site: &Site, frame: &Frame) -> Result<Value, EmitError> {
    let operand = e.lower_node(site.container)?;
    frame_value(e, site, frame, operand)
}

fn frame_value(
    e: &mut Emitter,
    site: &Site,
    frame: &Frame,
    operand: Value,
) -> Result<Value, EmitError> {
    let batch = e.batch_rank(&operand);
    for (second, sel) in site.sels.iter().enumerate() {
        if let Sel::Axis(axis) = sel
            && let Some(first) = site.sels[..second]
                .iter()
                .position(|sel| matches!(sel, Sel::Axis(previous) if previous.name == axis.name))
        {
            let diagonal = e.diagonal_axes(&operand, batch + first, batch + second);
            let mut sels = site.sels.clone();
            sels.remove(second);
            return frame_value(
                e,
                &Site {
                    get_id: site.get_id,
                    container: site.container,
                    sels,
                },
                frame,
                diagonal,
            );
        }
    }
    let MlirTy::Ranked(dims) = operand.ty.clone() else {
        // `build_frame` already refused a non-ranked operand.
        return Err(EmitError::at(
            site.get_id,
            "aggregate: operand is not ranked",
        ));
    };

    // 1. Drop the literal-index and `only` dimensions.
    let has_lit = site
        .sels
        .iter()
        .any(|s| matches!(s, Sel::Lit(_) | Sel::Only));
    let sliced = if has_lit {
        // Literal selectors address model dimensions, not enclosing callables.
        let mut starts = vec![0; batch];
        let mut limits: Vec<_> = dims[..batch].iter().map(|d| d.unwrap()).collect();
        let mut kept = dims[..batch].to_vec();
        for (k, sel) in site.sels.iter().enumerate() {
            let len = dims[batch + k].expect("static extent checked in build_frame");
            match sel {
                Sel::Lit(idx) => {
                    starts.push(*idx);
                    limits.push(idx + 1);
                }
                Sel::Only => {
                    starts.push(0);
                    limits.push(1);
                }
                Sel::Axis(_) => {
                    starts.push(0);
                    limits.push(len);
                    kept.push(Some(len));
                }
            }
        }
        // A slice that keeps every element (every dropped dimension already has
        // length 1) is emitted as nothing — only the reshape is needed.
        let trivial =
            starts.iter().all(|&s| s == 0) && limits.iter().zip(&dims).all(|(&l, d)| Some(l) == *d);
        let v = if trivial {
            operand
        } else {
            let strides = vec![1u64; dims.len()];
            e.slice(&operand, &starts, &limits, &strides)
        };
        let kept_ty = if kept.is_empty() {
            MlirTy::Scalar
        } else {
            MlirTy::Ranked(kept)
        };
        e.reshape(&v, kept_ty)
    } else {
        operand
    };

    // 2. The frame position of each surviving operand dimension, in order.
    let positions: Vec<usize> = (0..batch)
        .chain(site.sels.iter().filter_map(|s| match s {
            Sel::Axis(axis) => frame.pos(axis.name).map(|position| batch + position),
            Sel::Lit(_) | Sel::Only => None,
        }))
        .collect();

    // 3. Permute them into ascending frame order.
    let mut order: Vec<usize> = (0..positions.len()).collect();
    order.sort_by_key(|&j| positions[j]);
    let permuted = if order.windows(2).all(|w| w[0] < w[1]) {
        sliced
    } else {
        let perm: Vec<u64> = order.iter().map(|&j| j as u64).collect();
        e.transpose(&sliced, &perm)
    };
    let mut dims_map: Vec<u64> = order.iter().map(|&j| positions[j] as u64).collect();
    dims_map.sort_unstable();

    // 4. Broadcast up to the frame.
    let mut target_dims = dims[..batch].to_vec();
    target_dims.extend(frame.lens.iter().map(|&len| Some(len)));
    let frame_ty = MlirTy::Ranked(target_dims);
    if batch != 0 {
        return Ok(e.expand_axes(
            &permuted,
            &dims_map,
            frame_ty,
            Axes {
                batch,
                layers: vec![frame.lens.len()],
            },
        ));
    }
    if permuted.ty == frame_ty && dims_map.len() == frame.lens.len() {
        return Ok(permuted);
    }
    Ok(e.broadcast_in_dim(&permuted, &dims_map, frame_ty))
}

/// The body's value must have the frame's exact shape — every axis-indexed
/// operand was broadcast to the full frame, so an elementwise body is
/// frame-shaped by construction. A body that changed the rank (a `sum(...)`
/// of a frame tensor, say) refuses rather than being reduced against a shape it
/// does not have.
///
/// A SCALAR body is accepted and broadcast up: the frame is then either empty
/// (nothing in the body is axis-indexed) or the body dropped its indexed
/// operands, and either way every cell holds the same value.
fn require_frame_shaped(
    e: &mut Emitter,
    id: NodeId,
    cell: &Value,
    frame: &Frame,
) -> Result<Value, EmitError> {
    if frame.lens.is_empty() {
        return Ok(cell.clone());
    }
    let frame_ty = frame.ty();
    if e.cell_ty(cell) == frame_ty {
        return Ok(cell.clone());
    }
    if e.cell_ty(cell) == MlirTy::Scalar {
        return Ok(e.fill_cell(cell, frame_ty));
    }
    Err(EmitError::at(
        id,
        format!(
            "aggregate: the body evaluates to {:?}, not to the aggregation frame's {frame_ty:?} \
             — §04 requires `expr` to produce one value per combination of its axes, so a body \
             that reshapes or reduces its indexed operands has no frame form",
            cell.ty
        ),
    ))
}

/// Contract the frame's reduced (trailing) axes with `reduction`.
///
/// `sum`/`prod`/`maximum`/`minimum` are one [`Emitter::reduce_trailing_axes`]
/// call. `mean`/`var`/`std` are derived from the sum and the statically known
/// reduced-element count `n`, exactly as §07's "Reductions" table defines them
/// — `var` with the $n-1$ denominator, so it needs `n >= 2`.
fn reduce(
    e: &mut Emitter,
    id: NodeId,
    reduction: Reduction,
    cell: &Value,
    frame: &Frame,
) -> Result<Value, EmitError> {
    let n_red = frame.lens.len() - frame.n_out;
    if cell.elem == ElemKind::Complex
        && matches!(
            reduction,
            Reduction::Median | Reduction::Var | Reduction::Std
        )
    {
        return Err(EmitError::at(
            id,
            "aggregate: this reduction requires a real body",
        ));
    }
    if reduction == Reduction::Median {
        let cell = e.convert(cell, ElemKind::Real);
        if n_red == 0 {
            return Ok(cell);
        }
        let batch = e.batch_rank(&cell);
        let view = e.axes_view(
            &cell,
            Axes {
                batch: batch + frame.n_out,
                layers: vec![n_red],
            },
        );
        let result = crate::order::order_statistic_value(e, id, view, None)?;
        let layers = if frame.n_out == 0 {
            vec![]
        } else {
            vec![frame.n_out]
        };
        return Ok(e.axes_view(&result, Axes { batch, layers }));
    }
    let count = if reduction.is_moment() {
        checked_shape_product(id, "aggregate", &frame.lens[frame.n_out..])?
    } else {
        0
    };

    // The result must carry the element kind inference recorded for this node
    // (`Real` whenever the body's own type is `%deferred`, which is the common
    // case for an axis-indexed body) — widen the cell first so the reduction
    // runs in that kind. Only ever a widening: §03's `booleans ⊂ integers ⊂
    // reals` embedding is exact, a narrowing convert would not be.
    let target = e.node_kind(id);
    let cell = if elem_rank(cell.elem) < elem_rank(target) {
        e.convert(cell, target)
    } else {
        cell.clone()
    };
    // Promote integer moments before division. A complex mean keeps both components.
    let cell = if reduction.is_moment() && cell.elem != ElemKind::Complex {
        e.convert(&cell, ElemKind::Real)
    } else {
        cell
    };

    let total = e.reduce_trailing_axes(id, reduction.combine(), &cell, n_red)?;
    if !reduction.is_moment() {
        return Ok(total);
    }

    if count == 0 {
        return Err(EmitError::at(
            id,
            format!(
                "aggregate: `{}` over an empty axis is undefined — §07 divides by the element \
                 count, which is zero here",
                reduction_name(reduction)
            ),
        ));
    }
    let n = e.scalar(count as f64);
    let mean = e.div(&total, &n);
    if reduction == Reduction::Mean {
        return Ok(mean);
    }

    if count < 2 {
        return Err(EmitError::at(
            id,
            format!(
                "aggregate: `{}` over {count} element(s) is undefined — §07 defines it with the \
                 $n-1$ denominator, so it needs at least two elements per output cell",
                reduction_name(reduction)
            ),
        ));
    }
    // The centred sum of squares, per output cell: the mean broadcasts back over
    // the reduced axes under the identity map (it carries the frame's leading
    // `n_out` dimensions, so the map is `[0, 1, …, n_out - 1]`).
    let batch = e.batch_rank(&cell);
    let dims: Vec<u64> = (0..(batch + frame.n_out) as u64).collect();
    let mean_frame = if batch == 0 {
        e.broadcast_in_dim(&mean, &dims, frame.ty())
    } else {
        e.expand_axes(&mean, &dims, cell.ty.clone(), e.axes_of(&cell))
    };
    let dev = e.sub(&cell, &mean_frame);
    let sq = e.mul(&dev, &dev);
    let ssq = e.reduce_trailing_axes(id, AxisReduce::Sum, &sq, n_red)?;
    let denom = e.scalar((count - 1) as f64);
    let var = e.div(&ssq, &denom);
    if reduction == Reduction::Var {
        return Ok(var);
    }
    Ok(e.sqrt(&var))
}

/// The §04 spelling of a reduction, for a refusal message.
fn reduction_name(r: Reduction) -> &'static str {
    match r {
        Reduction::Sum => "sum",
        Reduction::Prod => "prod",
        Reduction::Mean => "mean",
        Reduction::Var => "var",
        Reduction::Std => "std",
        Reduction::Max => "maximum",
        Reduction::Min => "minimum",
        Reduction::Median => "median",
    }
}
