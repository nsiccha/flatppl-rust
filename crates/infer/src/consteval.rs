//! The **value domain** of the inference trace (engine-concepts §17): a
//! demand-driven const-evaluator for fixed-phase expressions at shape positions.
//! The spec lets shapes depend on fixed-phase values — `iid(M, lengthof(data))`,
//! `zeros(sizeof(M))`, `cartpow(reals, N)` — so pure-structural inference is
//! incomplete (§17.1). This resolves exactly those, "resolve, don't rewrite":
//! it READS the graph and populates dims; it never mutates the IR.
//!
//! **This is the seed of the future `flatppl-interpreter` (Phase 3), not a
//! parallel walker.** The split is deliberate (see ARCHITECTURE "The value
//! domain: const-eval and the interpreter"):
//!  - the **pure value-op core** ([`FixedValue`] + `eval_*`) carries no inference
//!    state and is the piece the interpreter will lift and reuse verbatim;
//!  - the **driver** ([`const_eval`]) walks the graph via the `Inferencer`;
//!  - the **shape observers** (`lengthof`/`sizeof`) read the inferred TYPE, not
//!    the value (the §17.1 laziness short-circuit — evaluating a shape must not
//!    force a deferred value). These are inference-specific: the interpreter,
//!    holding real values, reads the value instead. So only the pure core is
//!    shared; observers stay per-domain.
//!
//! **The op-gap / `%dynamic` distinction (§17.1 "the fixed-value boundary").**
//! [`ConstEval`] is three-valued: `Val` resolved; `Dynamic` genuinely not
//! statically knowable (a non-fixed ancestor, an `external`/`load_data` runtime
//! value, or a shape observer over a `%dynamic` dim) → legitimately `%dynamic`;
//! `Gap` every input resolved but the evaluator cannot fold this op → a LOUD
//! diagnostic at the demand site, never a silent `%dynamic`. `Dynamic` dominates
//! `Gap`: a value that is dynamic anyway is not worth nagging about.

use std::{cmp::Ordering, collections::HashSet};

use flatppl_core::{BuiltinId, ConstRef};
use flatppl_core::{
    Call, CallHead, Dim, Node, NodeId, Phase, RefNs, Scalar, ScalarType, Symbol, Type,
};

use crate::trace::Inferencer;
use crate::{Diagnostic, Level};

// ---------------------------------------------------------------------------
// Pure value-op core — no `Inferencer`, no graph. The liftable seed: the
// interpreter reuses these verbatim (widening `FixedValue` to its richer
// batched value; adding real/complex arithmetic as it needs them).
// ---------------------------------------------------------------------------

/// A statically resolved fixed-phase value. Shapes are integers or vectors of
/// integers. Booleans can select sizes but are never dimensions themselves.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum FixedValue {
    Int(i64),
    Bool(bool),
    /// A real element of fixed filter data. A real shape position stays
    /// `%dynamic`.
    Real(f64),
    Vec(Vec<FixedValue>),
}

/// Scalar operations used in sizes and their predicates. Overflow, a zero
/// divisor or unsupported operands give `Dynamic`, not an op-gap.
fn eval_binary(op: &str, a: &FixedValue, b: &FixedValue) -> Option<FixedValue> {
    use FixedValue::{Bool, Int};
    match (op, a, b) {
        ("add", Int(x), Int(y)) => x.checked_add(*y).map(Int),
        ("sub", Int(x), Int(y)) => x.checked_sub(*y).map(Int),
        ("mul", Int(x), Int(y)) => x.checked_mul(*y).map(Int),
        ("div", Int(x), Int(y)) => floor_div(*x, *y).map(Int),
        ("mod", Int(x), Int(y)) => floor_mod(*x, *y).map(Int),
        ("min", Int(x), Int(y)) => Some(Int(*x.min(y))),
        ("max", Int(x), Int(y)) => Some(Int(*x.max(y))),
        ("land", Bool(x), Bool(y)) => Some(Bool(x & y)),
        ("lor", Bool(x), Bool(y)) => Some(Bool(x | y)),
        ("lxor", Bool(x), Bool(y)) => Some(Bool(x ^ y)),
        _ => fixed_comparison(op, a, b).map(Bool),
    }
}

/// Spec §07 integer floor division `⌊a/b⌋` — distinct from Rust's truncating `/`
/// when the signs differ. `None` on division by zero or `i64::MIN / -1`.
fn floor_div(a: i64, b: i64) -> Option<i64> {
    let q = a.checked_div(b)?; // b == 0 or MIN/-1 → None
    let r = a % b;
    Some(if r != 0 && (r < 0) != (b < 0) {
        q - 1
    } else {
        q
    })
}

/// Spec §07 modulo `a − b·⌊a/b⌋` (sign of `b`; `None` on `b == 0` / overflow).
fn floor_mod(a: i64, b: i64) -> Option<i64> {
    let q = floor_div(a, b)?;
    a.checked_sub(b.checked_mul(q)?)
}

/// `prod`/`sum` over a vector of integers. `None` if an element is not a scalar
/// integer or the fold overflows → `Dynamic`.
fn eval_reduce(op: &str, elems: &[FixedValue]) -> Option<FixedValue> {
    let mut acc: i64 = i64::from(op == "prod");
    for e in elems {
        let FixedValue::Int(n) = e else {
            return None;
        };
        acc = match op {
            "prod" => acc.checked_mul(*n)?,
            "sum" => acc.checked_add(*n)?,
            _ => return None,
        };
    }
    Some(FixedValue::Int(acc))
}

// ---------------------------------------------------------------------------
// Driver — the demand-driven graph walk.
// ---------------------------------------------------------------------------

/// Three-valued const-eval result (see module docs): resolved, legitimately
/// `%dynamic`, or an op-gap carrying the unfoldable op's name.
pub(crate) enum ConstEval {
    Val(FixedValue),
    Dynamic,
    /// Every input resolved, but the evaluator cannot fold this op — a loud
    /// diagnostic at the demand site, never a silent `%dynamic`.
    Gap(String),
}

/// Const-evaluate `node`'s fixed value. Recursion is depth-bounded (ref/self
/// cycles); a non-fixed ancestor yields `Dynamic` (the value varies).
fn const_eval(inf: &mut Inferencer<'_, '_>, node: NodeId, depth: u32) -> ConstEval {
    // A substituted boundary replaces its original computation (§04). Seeds
    // carry types and sets, not concrete values, even when their phase is fixed.
    if inf.is_substituted(node) || depth > 64 {
        return ConstEval::Dynamic;
    }
    match inf.module.node(node).clone() {
        Node::Lit(Scalar::Int(n)) => ConstEval::Val(FixedValue::Int(n)),
        Node::Lit(Scalar::Bool(b)) => ConstEval::Val(FixedValue::Bool(b)),
        Node::Ref(r) if r.ns == RefNs::SelfMod => {
            let Some(rhs) = FixedReader::new(inf).binding(r.name) else {
                return ConstEval::Dynamic;
            };
            const_eval(inf, rhs, depth + 1)
        }
        Node::Call(c) => eval_call(inf, node, &c, depth),
        // As its `vector` call of literals: integers are shape values.
        Node::Packed(flatppl_core::Packed::Int(v)) => ConstEval::Val(FixedValue::Vec(
            v.iter().map(|&n| FixedValue::Int(n)).collect(),
        )),
        _ => ConstEval::Dynamic,
    }
}

fn eval_call(inf: &mut Inferencer<'_, '_>, node: NodeId, c: &Call, depth: u32) -> ConstEval {
    // A user-callable application is a widening the interpreter will handle
    // (inline the body); the shape resolver does not, so it is `Dynamic`, NOT a
    // gap — an unfoldable user call must not make a valid model ill-formed.
    let CallHead::Builtin(op) = c.head else {
        return ConstEval::Dynamic;
    };
    match inf.module.resolve(op).to_string().as_str() {
        // Shape observers: read the inferred TYPE, never recurse into the value
        // (§17.1 laziness short-circuit). Inference-specific — see module docs.
        "lengthof" => length_observer(inf, c, depth),
        "sizeof" => sizeof_observer(inf, c),

        // Pure value ops (the liftable core).
        op @ ("add" | "sub" | "mul" | "div" | "mod" | "min" | "max" | "lt" | "le" | "gt" | "ge"
        | "equal" | "unequal" | "land" | "lor" | "lxor") => binary(inf, c, depth, op),
        op @ ("neg" | "lnot") => unary(inf, c, depth, op),
        "ifelse" => select(inf, c, depth),
        op @ ("prod" | "sum") => reduce(inf, c, depth, op),
        op @ ("lall" | "lany") => {
            let Some(xs) = argument(inf, c, 0, "xs") else {
                return ConstEval::Dynamic;
            };
            FixedReader::new(inf)
                .boolean_reduction(xs, op == "lall", depth)
                .map_or(ConstEval::Dynamic, |b| ConstEval::Val(FixedValue::Bool(b)))
        }
        "checked" => {
            // §07: a size is available through the assertion only once it
            // succeeds. The call rule diagnoses failure at the assertion.
            let (Some(value), Some(condition)) = (
                argument(inf, c, 0, "value"),
                argument(inf, c, 1, "condition"),
            ) else {
                return ConstEval::Dynamic;
            };
            if fixed_bool(inf, condition, depth + 1) == Some(true) {
                const_eval(inf, value, depth + 1)
            } else {
                ConstEval::Dynamic
            }
        }
        "get" => index(inf, c, depth, 1),
        "get0" => index(inf, c, depth, 0),
        "vector" => match eval_all(inf, &c.args, depth) {
            Ok(vs) => ConstEval::Val(FixedValue::Vec(vs)),
            Err(e) => e,
        },
        "cat" => cat_value(inf, c, depth),
        "filter" => filter_value(inf, c, depth),

        // Runtime-determined value sources: known `%dynamic`, never a gap
        // (`external`/`load_data` are compile-time-unknown; the
        // parametric/stochastic sources are already non-fixed). The same set is
        // what [`crate::ops::is_opaque_value_source`] names, so it is enumerated
        // there once and read here.
        name if crate::ops::is_opaque_value_source(name) => ConstEval::Dynamic,

        // Any other head: an op-gap only if it is a fixed, value-typed op whose
        // every input resolved; otherwise `%dynamic` (see `gap_or_dynamic`).
        name => gap_or_dynamic(inf, node, c, name, depth),
    }
}

/// Distinguish an op-gap from a legitimate `%dynamic` for an unimplemented head.
/// A gap requires a fixed, value-typed node whose every input is itself
/// resolvable — a genuinely-dynamic input (e.g. `external`) dominates → dynamic.
fn gap_or_dynamic(
    inf: &mut Inferencer<'_, '_>,
    node: NodeId,
    c: &Call,
    name: &str,
    depth: u32,
) -> ConstEval {
    let (ty, phase) = inf.node_annotation(node);
    // Non-fixed ⇒ value varies; non-value (measure/kernel/function/…) ⇒ no fixed
    // value to compute. Either way `%dynamic`, not a gap.
    if phase != Phase::Fixed || !is_value_type(&ty) {
        return ConstEval::Dynamic;
    }
    match eval_all(inf, &c.args, depth) {
        // All inputs known, but we cannot fold this op → the op-gap.
        Ok(_) => ConstEval::Gap(name.to_string()),
        // A dynamic input dominates; a propagated inner gap is reported as-is.
        Err(e) => e,
    }
}

/// Evaluate a slice of nodes. `Dynamic` short-circuits and dominates any `Gap`
/// (a value dynamic anyway is not worth an op-gap error); a `Gap` with no
/// `Dynamic` propagates.
fn eval_all(
    inf: &mut Inferencer<'_, '_>,
    nodes: &[NodeId],
    depth: u32,
) -> Result<Vec<FixedValue>, ConstEval> {
    let mut out = Vec::with_capacity(nodes.len());
    let mut gap: Option<ConstEval> = None;
    for &n in nodes {
        match const_eval(inf, n, depth + 1) {
            ConstEval::Val(v) => out.push(v),
            ConstEval::Dynamic => return Err(ConstEval::Dynamic),
            ConstEval::Gap(g) => {
                gap.get_or_insert(ConstEval::Gap(g));
            }
        }
    }
    match gap {
        Some(g) => Err(g),
        None => Ok(out),
    }
}

fn binary(inf: &mut Inferencer<'_, '_>, c: &Call, depth: u32, op: &str) -> ConstEval {
    match eval_all(inf, &c.args, depth) {
        Ok(values) => match values.as_slice() {
            [x, y] => eval_binary(op, x, y).map_or(ConstEval::Dynamic, ConstEval::Val),
            _ => ConstEval::Dynamic,
        },
        Err(e) => e,
    }
}

fn unary(inf: &mut Inferencer<'_, '_>, c: &Call, depth: u32, op: &str) -> ConstEval {
    let Some(&a) = c.args.first() else {
        return ConstEval::Dynamic;
    };
    match const_eval(inf, a, depth + 1) {
        ConstEval::Val(FixedValue::Int(n)) if op == "neg" => n
            .checked_neg()
            .map_or(ConstEval::Dynamic, |v| ConstEval::Val(FixedValue::Int(v))),
        ConstEval::Val(FixedValue::Bool(b)) if op == "lnot" => ConstEval::Val(FixedValue::Bool(!b)),
        ConstEval::Val(_) => ConstEval::Dynamic,
        other => other,
    }
}

/// `ifelse` is eager (§07). Both arms must resolve, even for a literal
/// condition, and a dynamic input still dominates a gap in another argument.
fn select(inf: &mut Inferencer<'_, '_>, c: &Call, depth: u32) -> ConstEval {
    let args = match eval_all(inf, &c.args, depth) {
        Ok(args) => args,
        Err(e) => return e,
    };
    match <[_; 3]>::try_from(args) {
        Ok([FixedValue::Bool(condition), yes, no]) => {
            ConstEval::Val(if condition { yes } else { no })
        }
        _ => ConstEval::Dynamic,
    }
}

fn reduce(inf: &mut Inferencer<'_, '_>, c: &Call, depth: u32, op: &str) -> ConstEval {
    let Some(&a) = c.args.first() else {
        return ConstEval::Dynamic;
    };
    match const_eval(inf, a, depth + 1) {
        ConstEval::Val(FixedValue::Vec(elems)) => {
            eval_reduce(op, &elems).map_or(ConstEval::Dynamic, ConstEval::Val)
        }
        // `prod`/`sum` of a non-vector is a type error handled elsewhere.
        ConstEval::Val(_) => ConstEval::Dynamic,
        other => other,
    }
}

/// A named record field or a single integer index into a fixed vector.
/// The index base (1 for `get`, 0 for `get0`) only applies to vectors.
fn index(inf: &mut Inferencer<'_, '_>, c: &Call, depth: u32, base: i64) -> ConstEval {
    let [container, sel] = *c.args else {
        return ConstEval::Dynamic;
    };
    if let Node::Lit(Scalar::Str(field)) = inf.module.node(sel) {
        // Demand only the selected expression, using the same operations
        // and gap diagnostics as for a standalone size.
        if !c.named.is_empty() || inf.is_substituted(sel) {
            return ConstEval::Dynamic;
        }
        let Some(value) = FixedReader::new(inf).field(container, field, depth) else {
            return ConstEval::Dynamic;
        };
        return const_eval(inf, value, depth + 1);
    }
    match (
        const_eval(inf, container, depth + 1),
        const_eval(inf, sel, depth + 1),
    ) {
        // An index whose offset from `base` overflows `i64` is out of range, like
        // any other index outside the vector, and does not fold.
        (ConstEval::Val(FixedValue::Vec(elems)), ConstEval::Val(FixedValue::Int(i))) => i
            .checked_sub(base)
            .and_then(|k| usize::try_from(k).ok())
            .and_then(|k| elems.get(k).cloned())
            .map_or(ConstEval::Dynamic, ConstEval::Val),
        // `Dynamic` dominates `Gap` (match order matters).
        (ConstEval::Dynamic, _) | (_, ConstEval::Dynamic) => ConstEval::Dynamic,
        (ConstEval::Gap(g), _) | (_, ConstEval::Gap(g)) => ConstEval::Gap(g),
        // A non-vector container or non-integer selector: a type error elsewhere.
        _ => ConstEval::Dynamic,
    }
}

/// Value-level `cat` (spec §07): all scalars → a vector of them, all vectors →
/// their concatenation. A scalar/vector mix is not permitted (§07) and stays
/// `Dynamic` (a type error handled elsewhere).
fn cat_value(inf: &mut Inferencer<'_, '_>, c: &Call, depth: u32) -> ConstEval {
    let parts = match eval_all(inf, &c.args, depth) {
        Ok(p) => p,
        Err(e) => return e,
    };
    if parts.iter().all(|p| matches!(p, FixedValue::Int(_))) {
        ConstEval::Val(FixedValue::Vec(parts))
    } else if parts.iter().all(|p| matches!(p, FixedValue::Vec(_))) {
        let concatenated = parts
            .into_iter()
            .flat_map(|p| match p {
                FixedValue::Vec(v) => v,
                _ => Vec::new(), // unreachable (guarded above)
            })
            .collect();
        ConstEval::Val(FixedValue::Vec(concatenated))
    } else {
        ConstEval::Dynamic
    }
}

/// `lengthof(x)` — the single dim of a rank-1 array / transposed vector, or a
/// table's row count. Reads the inferred TYPE (never the value), with one
/// exception: a `filter` over fixed data with a fixed mask has a fixed length
/// (spec §07 `filter`) that its type cannot carry, so it is folded.
fn length_observer(inf: &mut Inferencer<'_, '_>, c: &Call, depth: u32) -> ConstEval {
    let Some(&arg) = c.args.first() else {
        return ConstEval::Dynamic;
    };
    if let Some(filter) = fixed_filter_call(inf, arg, depth) {
        return match filter_value(inf, &filter, depth + 1) {
            ConstEval::Val(FixedValue::Vec(kept)) => i64::try_from(kept.len())
                .map_or(ConstEval::Dynamic, |n| ConstEval::Val(FixedValue::Int(n))),
            _ => ConstEval::Dynamic,
        };
    }
    match inf.node_annotation(arg).0 {
        Type::Array { shape, .. } if shape.len() == 1 => dim_to_ce(shape[0]),
        Type::TVector { len, .. } => dim_to_ce(len),
        Type::Table { nrows, .. } => dim_to_ce(nrows),
        _ => ConstEval::Dynamic,
    }
}

/// `sizeof(x)` — the fixed vector of an array's dimensions (reads the inferred
/// TYPE). Any `%dynamic` axis makes the whole size dynamic (the value can only
/// be an all-static integer vector).
fn sizeof_observer(inf: &mut Inferencer<'_, '_>, c: &Call) -> ConstEval {
    let Some(&arg) = c.args.first() else {
        return ConstEval::Dynamic;
    };
    match inf.node_annotation(arg).0 {
        Type::Array { shape, .. } => {
            let mut dims = Vec::with_capacity(shape.len());
            for d in shape.iter() {
                match d {
                    Dim::Static(n) => dims.push(FixedValue::Int(i64::from(*n))),
                    Dim::Dynamic => return ConstEval::Dynamic,
                }
            }
            ConstEval::Val(FixedValue::Vec(dims))
        }
        Type::TVector {
            len: Dim::Static(n),
            ..
        } => ConstEval::Val(FixedValue::Vec(vec![FixedValue::Int(i64::from(n))])),
        _ => ConstEval::Dynamic,
    }
}

/// A node's fixed integer value, or `None` when it does not fold to one.
pub(crate) fn fixed_int(inf: &mut Inferencer<'_, '_>, node: NodeId) -> Option<i64> {
    match const_eval(inf, node, 0) {
        ConstEval::Val(FixedValue::Int(n)) => Some(n),
        _ => None,
    }
}

fn argument(inf: &Inferencer<'_, '_>, c: &Call, index: usize, name: &str) -> Option<NodeId> {
    c.args.get(index).copied().or_else(|| {
        c.named
            .iter()
            .find(|a| inf.module.resolve(a.name) == name)
            .map(|a| a.value)
    })
}

pub(crate) const FAILED_CHECK: &str = "`checked` assertion failed: condition is false (spec §07)";

/// A fixed assertion is independent of every substituted or promoted input.
pub(crate) fn fixed_bool(inf: &mut Inferencer<'_, '_>, node: NodeId, depth: u32) -> Option<bool> {
    if inf.lookup_phase(node)? != Phase::Fixed {
        return None;
    }
    match const_eval(inf, node, depth) {
        ConstEval::Val(FixedValue::Bool(value)) => Some(value),
        _ => None,
    }
}

fn dim_to_ce(d: Dim) -> ConstEval {
    match d {
        Dim::Static(n) => ConstEval::Val(FixedValue::Int(i64::from(n))),
        Dim::Dynamic => ConstEval::Dynamic,
    }
}

// ---------------------------------------------------------------------------
// Shape inference can count a fixed filter over literal values or a small
// index range. A runtime source or an unsupported predicate stays dynamic.
const MAX_FIXED_FILTER_INDICES: u32 = 65_536;

struct FixedReader<'a, 'm, 's> {
    inf: &'a Inferencer<'m, 's>,
}

impl<'a, 'm, 's> FixedReader<'a, 'm, 's> {
    fn new(inf: &'a Inferencer<'m, 's>) -> Self {
        Self { inf }
    }

    fn fold_kept<T>(
        &self,
        pred: NodeId,
        data: NodeId,
        initial: T,
        mut keep: impl FnMut(T, FixedValue) -> T,
    ) -> Option<T> {
        let (param, body) = self.single_input_function(pred)?;
        self.vector(data, 0)?
            .into_iter()
            .try_fold(initial, |state, value| {
                if self.predicate(body, Some((param, &value)), 0)? {
                    Some(keep(state, value))
                } else {
                    Some(state)
                }
            })
    }
}

pub(crate) fn fixed_filter_count(
    inf: &mut Inferencer<'_, '_>,
    pred: Option<NodeId>,
    data: Option<NodeId>,
) -> Option<usize> {
    if inf.level < Level::Shape {
        return None;
    }
    let pred = pred?;
    let data = data?;
    let filter = FixedReader::new(inf);
    if let Some(keep) = filter.constant_predicate(pred) {
        let Type::Array { shape, .. } = inf.node_annotation(data).0 else {
            return None;
        };
        let [Dim::Static(len)] = *shape else {
            return None;
        };
        return Some(if keep { len as usize } else { 0 });
    }
    filter.fold_kept(pred, data, 0, |count, _| count + 1)
}

pub(crate) fn fixed_selectbins_count(
    inf: &mut Inferencer<'_, '_>,
    edges: NodeId,
    region: NodeId,
    count: Dim,
) -> Option<usize> {
    if inf.level < Level::Shape {
        return None;
    }
    let Dim::Static(count) = count else {
        return None;
    };
    let reader = FixedReader::new(inf);
    let (edges, edges32) = reader.bin_edges(edges)?;
    if edges.len() != (count as usize).checked_add(1)? {
        return None;
    }
    let region = reader.container(region, 0)?;
    let (lo, open, hi) = if let Node::Const(name) = inf.module.node(region) {
        match inf.module.resolve(*name) {
            "reals" => (f64::NEG_INFINITY, false, f64::INFINITY),
            "posreals" => (0.0, true, f64::INFINITY),
            "nonnegreals" => (0.0, false, f64::INFINITY),
            "unitinterval" => (0.0, false, 1.0),
            _ => return None,
        }
    } else {
        let (lo, hi) = reader.interval(region, 0)?;
        (lo, false, hi)
    };
    // A f32 replay must see the same number of bins as f64.
    let selected = crate::selected_bins(&edges, lo, open, hi).count();
    let count32 =
        crate::selected_bins(&edges32, f64::from(lo as f32), open, f64::from(hi as f32)).count();
    (selected == count32).then_some(selected)
}

/// The value of a fixed real scalar, read through literal containers, record
/// projections and indexing. `None` for a runtime input or a value that this
/// reader does not fold.
pub(crate) fn fixed_real(inf: &Inferencer<'_, '_>, node: NodeId) -> Option<f64> {
    if inf.level < Level::Shape {
        return None;
    }
    as_real(&FixedReader::new(inf).number(node, None, 0)?)
}

/// The `filter` call behind a fixed binding or record field.
fn fixed_filter_call(inf: &mut Inferencer<'_, '_>, node: NodeId, depth: u32) -> Option<Call> {
    let node = FixedReader::new(inf).container(node, depth)?;
    match inf.module.node(node) {
        Node::Call(c) if matches!(c.head, CallHead::Builtin(BuiltinId::Filter)) => Some(c.clone()),
        _ => None,
    }
}

fn filter_value(inf: &mut Inferencer<'_, '_>, c: &Call, depth: u32) -> ConstEval {
    if depth > 64 || !c.named.is_empty() {
        return ConstEval::Dynamic;
    }
    let [pred, data] = *c.args else {
        return ConstEval::Dynamic;
    };
    FixedReader::new(inf)
        .fold_kept(pred, data, Vec::new(), |mut kept, value| {
            kept.push(value);
            kept
        })
        .map_or(ConstEval::Dynamic, |kept| {
            ConstEval::Val(FixedValue::Vec(kept))
        })
}

impl FixedReader<'_, '_, '_> {
    // A promoted input replaces its authored value even if its phase is fixed.
    // Another name of parametric phase can still have a known value: `lengthof(x)`
    // follows from the type of `x`. An input of a function or kernel does not (§04),
    // because the annotations of a body hold for every value that a call supplies.
    fn binding(&self, name: Symbol) -> Option<NodeId> {
        if self.inf.is_promoted_input(name) {
            return None;
        }
        let module = &self.inf.module;
        let rhs = module.binding(module.binding_by_name(name)?).rhs;
        (self.inf.lookup_phase(rhs)? == Phase::Fixed || !self.inf.is_callable_input(name))
            .then_some(rhs)
    }

    fn field(&self, record: NodeId, field: &str, depth: u32) -> Option<NodeId> {
        let module = &self.inf.module;
        let record = self.container(record, depth + 1)?;
        let Node::Call(c) = module.node(record) else {
            return None;
        };
        if !is_builtin(self.inf, c, "record") || !c.args.is_empty() {
            return None;
        }
        c.named
            .iter()
            .find(|a| module.resolve(a.name) == field)
            .map(|a| a.value)
    }

    fn container(&self, node: NodeId, depth: u32) -> Option<NodeId> {
        if depth > 64 || self.inf.is_substituted(node) {
            return None;
        }
        let module = &self.inf.module;
        match module.node(node) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => {
                self.container(self.binding(r.name)?, depth + 1)
            }
            Node::Call(c)
                if matches!(c.head, CallHead::Builtin(BuiltinId::Get | BuiltinId::Get0))
                    && c.named.is_empty() =>
            {
                let [record, key] = *c.args else {
                    return Some(node);
                };
                let Node::Lit(Scalar::Str(field)) = module.node(key) else {
                    return Some(node);
                };
                if self.inf.is_substituted(key) {
                    return None;
                }
                self.container(self.field(record, field, depth)?, depth + 1)
            }
            _ => Some(node),
        }
    }

    fn single_input_function(&self, node: NodeId) -> Option<(Symbol, NodeId)> {
        let node = self.container(node, 0)?;
        let Node::Call(c) = self.inf.module.node(node) else {
            return None;
        };
        if !is_builtin(self.inf, c, "functionof") {
            return None;
        }
        let Some(flatppl_core::Inputs::Spec(inputs)) = &c.inputs else {
            return None;
        };
        let [(_, r)] = inputs.as_ref() else {
            return None;
        };
        (r.ns == RefNs::Local).then_some((r.name, *c.args.first()?))
    }

    fn bin_edges(&self, node: NodeId) -> Option<(Vec<f64>, Vec<f64>)> {
        let node = self.container(node, 0)?;
        let lookup = |name| flatppl_core::graph::expect_builtin_call(self.inf.module, node, name);
        if let Some(call) = lookup("linspace").or_else(|| lookup("extlinspace")) {
            let [from, to, count] = *call.args else {
                return None;
            };
            let from = as_real(&self.number(from, None, 0)?)?;
            let to = as_real(&self.number(to, None, 0)?)?;
            let FixedValue::Int(count) = self.number(count, None, 0)? else {
                return None;
            };
            let count = u32::try_from(count).ok()?;
            if !(1..=MAX_FIXED_FILTER_INDICES).contains(&count)
                || !from.is_finite()
                || !to.is_finite()
                || (count == 1 && from != to)
            {
                return None;
            }
            let mut wide = Vec::with_capacity(count as usize + 2);
            let mut narrow = Vec::with_capacity(count as usize + 2);
            let extended = lookup("extlinspace").is_some();
            if extended {
                wide.push(f64::NEG_INFINITY);
                narrow.push(f64::NEG_INFINITY);
            }
            wide.push(from);
            narrow.push(f64::from(from as f32));
            if count > 1 {
                let width64 = (to - from) / f64::from(count - 1);
                let width32 = (to as f32 - from as f32) / (count - 1) as f32;
                for i in 1..count - 1 {
                    wide.push(from + f64::from(i) * width64);
                    narrow.push(f64::from(from as f32 + i as f32 * width32));
                }
                wide.push(to);
                narrow.push(f64::from(to as f32));
            }
            if extended {
                wide.push(f64::INFINITY);
                narrow.push(f64::INFINITY);
            }
            return Some((wide, narrow));
        }
        let edges = self
            .vector(node, 0)?
            .iter()
            .map(as_real)
            .collect::<Option<Vec<_>>>()?;
        let narrow = edges.iter().map(|&x| f64::from(x as f32)).collect();
        Some((edges, narrow))
    }

    fn vector(&self, node: NodeId, depth: u32) -> Option<Vec<FixedValue>> {
        let node = self.container(node, depth)?;
        // A packed vector reads as its `vector` call of literals.
        if let Node::Packed(packed) = self.inf.module.node(node) {
            return packed.iter().map(scalar_number).collect();
        }
        let Node::Call(c) = self.inf.module.node(node) else {
            return None;
        };
        if !c.named.is_empty() {
            return None;
        }
        if is_builtin(self.inf, c, "vector") {
            let real = matches!(
                self.inf.node_annotation(node).0,
                Type::Array { elem, .. } if *elem == Type::Scalar(ScalarType::Real)
            );
            return c
                .args
                .iter()
                .map(|&a| {
                    let value = self.number(a, None, depth + 1)?;
                    if real {
                        Some(FixedValue::Real(as_real(&value)?))
                    } else {
                        Some(value)
                    }
                })
                .collect();
        }
        let [array] = *c.args else {
            return None;
        };
        let first = if is_builtin(self.inf, c, "indicesof") {
            1i64
        } else if is_builtin(self.inf, c, "indicesof0") {
            0
        } else {
            return None;
        };
        let Type::Array { shape, .. } = self.inf.node_annotation(array).0 else {
            return None;
        };
        let [Dim::Static(len)] = *shape else {
            return None;
        };
        if len > MAX_FIXED_FILTER_INDICES {
            return None;
        }
        Some(
            (first..first + i64::from(len))
                .map(FixedValue::Int)
                .collect(),
        )
    }

    fn number(
        &self,
        node: NodeId,
        param: Option<(Symbol, &FixedValue)>,
        depth: u32,
    ) -> Option<FixedValue> {
        let node = self.container(node, depth)?;
        match self.inf.module.node(node) {
            Node::Lit(Scalar::Int(n)) => exact_filter_int(*n),
            Node::Lit(Scalar::Real(x)) => Some(FixedValue::Real(*x)),
            Node::Const(name)
                if self.inf.module.const_of(*name) == Some(ConstRef::Builtin(BuiltinId::Inf)) =>
            {
                Some(FixedValue::Real(f64::INFINITY))
            }

            Node::Ref(r) if r.ns == RefNs::Local => {
                let (name, value) = param?;
                (r.name == name).then(|| value.clone())
            }
            Node::Call(c) if c.named.is_empty() => {
                let CallHead::Builtin(head) = c.head else {
                    return None;
                };
                match self.inf.module.resolve(head) {
                    "neg" => {
                        let [arg] = *c.args else { return None };
                        match self.number(arg, param, depth + 1)? {
                            FixedValue::Int(x) => exact_filter_int(x.checked_neg()?),
                            FixedValue::Real(x) => Some(FixedValue::Real(-x)),
                            FixedValue::Bool(_) | FixedValue::Vec(_) => None,
                        }
                    }
                    op @ ("add" | "sub" | "mul" | "div" | "mod" | "min" | "max") => {
                        let [a, b] = *c.args else { return None };
                        let a = self.number(a, param, depth + 1)?;
                        let b = self.number(b, param, depth + 1)?;
                        let FixedValue::Int(value) = eval_binary(op, &a, &b)? else {
                            return None;
                        };
                        exact_filter_int(value)
                    }
                    op @ ("get" | "get0") => {
                        let (&data, selectors) = c.args.split_first()?;
                        scalar_number(self.indexed_cell(data, selectors, op, param, depth)?)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn indexed_cell(
        &self,
        data: NodeId,
        selectors: &[NodeId],
        op: &str,
        param: Option<(Symbol, &FixedValue)>,
        depth: u32,
    ) -> Option<Scalar> {
        let base = i64::from(op == "get");
        let coordinates = selectors
            .iter()
            .map(|&selector| {
                let FixedValue::Int(index) = self.number(selector, param, depth + 1)? else {
                    return None;
                };
                usize::try_from(index.checked_sub(base)?).ok()
            })
            .collect::<Option<Vec<_>>>()?;
        self.cell(data, &coordinates, depth + 1)
    }

    // §07: reduce in place, including the identity on an empty array. Visit
    // every operand even after a decisive cell: a live input elsewhere in
    // the array still makes the condition unavailable at load time.
    fn boolean_reduction(&self, node: NodeId, all: bool, depth: u32) -> Option<bool> {
        let Type::Array { shape, elem } = self.inf.lookup_type(node)? else {
            return None;
        };
        if !matches!(elem.as_ref(), Type::Scalar(ScalarType::Boolean)) {
            return None;
        }
        let mut coordinates = vec![0; shape.len()];
        let mut result = all;
        if shape.contains(&Dim::Static(0)) {
            return Some(result);
        }
        'cells: loop {
            let Scalar::Bool(value) = self.cell(node, &coordinates, depth + 1)? else {
                return None;
            };
            if all {
                result &= value;
            } else {
                result |= value;
            }
            for (index, dim) in coordinates.iter_mut().zip(shape.iter()).rev() {
                let Dim::Static(size) = dim else { return None };
                *index += 1;
                if *index < *size as usize {
                    continue 'cells;
                }
                *index = 0;
            }
            return Some(result);
        }
    }

    // Read a single fixed cell for a filter or Boolean reduction.
    // Scalar broadcasts and singleton axes do not require materializing a mask.
    fn cell(&self, node: NodeId, coordinates: &[usize], depth: u32) -> Option<Scalar> {
        let node = self.container(node, depth)?;
        if coordinates.is_empty() {
            if let Node::Lit(value) = self.inf.module.node(node) {
                return Some(value.clone());
            }
            return match self.number(node, None, depth + 1)? {
                FixedValue::Int(value) => Some(Scalar::Int(value)),
                FixedValue::Real(value) => Some(Scalar::Real(value)),
                FixedValue::Bool(value) => Some(Scalar::Bool(value)),
                FixedValue::Vec(_) => None,
            };
        }
        let Type::Array { shape, elem } = self.inf.lookup_type(node)? else {
            return None;
        };
        if coordinates.len() != shape.len()
            || coordinates
                .iter()
                .zip(shape.iter())
                .any(|(&index, dim)| !matches!(dim, Dim::Static(size) if index < *size as usize))
        {
            return None;
        }
        // A packed vector holds cells of exactly its element type.
        if let Node::Packed(packed) = self.inf.module.node(node) {
            let [index] = *coordinates else { return None };
            return packed.get(index);
        }
        let Node::Call(call) = self.inf.module.node(node) else {
            return None;
        };
        let CallHead::Builtin(head) = call.head else {
            return None;
        };
        if !call.named.is_empty() {
            return None;
        }
        let value = match (self.inf.module.resolve(head), call.args.as_ref()) {
            ("vector", values) => {
                let [index] = *coordinates else { return None };
                self.cell(*values.get(index)?, &[], depth + 1)
            }
            ("array", [values, sizes, order]) => {
                let sizes = self.literal_sizes(*sizes, depth + 1)?;
                let order = self.literal_sizes(*order, depth + 1)?;
                if sizes.len() != coordinates.len() || sizes.len() != order.len() {
                    return None;
                }
                let mut used = HashSet::new();
                let offset = order.into_iter().try_fold(0usize, |offset, axis| {
                    let axis = axis.checked_sub(1)?;
                    let size = *sizes.get(axis)?;
                    let coordinate = coordinates[axis];
                    if !used.insert(axis) || coordinate >= size {
                        return None;
                    }
                    offset.checked_mul(size)?.checked_add(coordinate)
                })?;
                self.cell(*values, &[offset], depth + 1)
            }
            (op @ ("indicesof" | "indicesof0"), [_]) => {
                let [index] = *coordinates else { return None };
                let base = i64::from(op == "indicesof");
                Some(Scalar::Int(i64::try_from(index).ok()?.checked_add(base)?))
            }
            ("addaxes", [value, leading, trailing]) => {
                let count = |node| match self.number(node, None, depth + 1)? {
                    FixedValue::Int(value) => usize::try_from(value).ok(),
                    _ => None,
                };
                let leading = count(*leading)?;
                let end = coordinates.len().checked_sub(count(*trailing)?)?;
                self.cell(*value, coordinates.get(leading..end)?, depth + 1)
            }
            ("broadcast", [op, values @ ..]) => {
                let Node::Const(op) = self.inf.module.node(*op) else {
                    return None;
                };
                let values = values
                    .iter()
                    .map(|&value| self.broadcast_cell(value, coordinates, depth + 1))
                    .collect::<Option<Vec<_>>>()?;
                match (self.inf.module.resolve(*op), values.as_slice()) {
                    ("ifelse", [Scalar::Bool(condition), yes, no]) => {
                        Some(if *condition { yes } else { no }.clone())
                    }
                    ("land", [Scalar::Bool(lhs), Scalar::Bool(rhs)]) => {
                        Some(Scalar::Bool(*lhs && *rhs))
                    }
                    ("lor", [Scalar::Bool(lhs), Scalar::Bool(rhs)]) => {
                        Some(Scalar::Bool(*lhs || *rhs))
                    }
                    ("lnot", [Scalar::Bool(value)]) => Some(Scalar::Bool(!value)),
                    (op @ ("equal" | "unequal"), [Scalar::Int(x), Scalar::Int(y)]) => {
                        Some(Scalar::Bool((x == y) == (op == "equal")))
                    }
                    (op @ ("equal" | "unequal"), [Scalar::Bool(x), Scalar::Bool(y)]) => {
                        Some(Scalar::Bool((x == y) == (op == "equal")))
                    }
                    (op, [lhs, rhs]) => fixed_comparison(
                        op,
                        &scalar_number(lhs.clone())?,
                        &scalar_number(rhs.clone())?,
                    )
                    .map(Scalar::Bool),
                    _ => None,
                }
            }
            _ => None,
        }?;
        // Array construction and ifelse join their scalar types before a cell
        // is read. Mirror numeric promotion, including its rounding.
        match (elem.as_ref(), value) {
            (Type::Scalar(ScalarType::Real), Scalar::Int(value)) => {
                Some(Scalar::Real(value as f64))
            }
            (Type::Scalar(ScalarType::Real), Scalar::Bool(value)) => {
                Some(Scalar::Real(f64::from(u8::from(value))))
            }
            (Type::Scalar(ScalarType::Integer), Scalar::Bool(value)) => {
                Some(Scalar::Int(i64::from(value)))
            }
            (_, value) => Some(value),
        }
    }

    fn broadcast_cell(&self, node: NodeId, coordinates: &[usize], depth: u32) -> Option<Scalar> {
        match self.inf.lookup_type(node)? {
            Type::Scalar(_) => self.cell(node, &[], depth + 1),
            Type::Array { shape, .. } if shape.len() == coordinates.len() => {
                let indices = shape.iter().zip(coordinates).map(|(dim, &index)| {
                    if *dim == Dim::Static(1) { 0 } else { index }
                });
                self.cell(node, &indices.collect::<Vec<_>>(), depth + 1)
            }
            _ => None,
        }
    }

    fn literal_sizes(&self, node: NodeId, depth: u32) -> Option<Vec<usize>> {
        let node = self.container(node, depth)?;
        if let Node::Packed(flatppl_core::Packed::Int(sizes)) = self.inf.module.node(node) {
            return sizes.iter().map(|&n| usize::try_from(n).ok()).collect();
        }
        let Node::Call(c) = self.inf.module.node(node) else {
            return None;
        };
        if !is_builtin(self.inf, c, "vector") || !c.named.is_empty() {
            return None;
        }
        c.args
            .iter()
            .map(|&id| {
                let Node::Lit(Scalar::Int(n)) = self.inf.module.node(id) else {
                    return None;
                };
                usize::try_from(*n).ok()
            })
            .collect()
    }

    fn interval(&self, node: NodeId, depth: u32) -> Option<(f64, f64)> {
        let node = self.container(node, depth)?;
        let Node::Call(c) = self.inf.module.node(node) else {
            return None;
        };
        if !is_builtin(self.inf, c, "interval") || !c.named.is_empty() {
            return None;
        }
        let [lo, hi] = *c.args else {
            return None;
        };
        Some((
            as_real(&self.number(lo, None, depth + 1)?)?,
            as_real(&self.number(hi, None, depth + 1)?)?,
        ))
    }

    fn constant_predicate(&self, node: NodeId) -> Option<bool> {
        let node = self.container(node, 0)?;
        let call = flatppl_core::graph::expect_builtin_call(self.inf.module, node, "functionof")?;
        let [body] = *call.args else {
            return None;
        };
        self.predicate(body, None, 0)
    }

    fn predicate(
        &self,
        body: NodeId,
        param: Option<(Symbol, &FixedValue)>,
        depth: u32,
    ) -> Option<bool> {
        if depth > 64 || self.inf.is_substituted(body) {
            return None;
        }
        let body = self.container(body, depth)?;
        let c = match self.inf.module.node(body) {
            Node::Lit(Scalar::Bool(value)) => return Some(*value),
            Node::Call(c) => c,
            _ => return None,
        };
        let CallHead::Builtin(op) = c.head else {
            return None;
        };
        if !c.named.is_empty() {
            return None;
        }
        let op = self.inf.module.resolve(op);
        match (op, c.args.as_ref()) {
            (op @ ("get" | "get0"), [data, selectors @ ..]) => {
                let Scalar::Bool(value) = self.indexed_cell(*data, selectors, op, param, depth)?
                else {
                    return None;
                };
                Some(value)
            }
            ("in", [a, set]) => {
                let x = as_real(&self.number(*a, param, depth + 1)?)?;
                let (lo, hi) = self.interval(*set, depth + 1)?;
                Some(
                    shared_real_comparison(lo, x, Ordering::is_le)?
                        && shared_real_comparison(x, hi, Ordering::is_le)?,
                )
            }
            (cmp @ ("lt" | "le" | "gt" | "ge" | "equal" | "unequal"), [a, b]) => {
                let lhs = self.number(*a, param, depth + 1)?;
                let rhs = self.number(*b, param, depth + 1)?;
                fixed_comparison(cmp, &lhs, &rhs)
            }
            ("land", [a, b]) => Some(
                self.predicate(*a, param, depth + 1)? && self.predicate(*b, param, depth + 1)?,
            ),
            ("lor", [a, b]) => Some(
                self.predicate(*a, param, depth + 1)? || self.predicate(*b, param, depth + 1)?,
            ),
            ("lnot", [a]) => Some(!self.predicate(*a, param, depth + 1)?),
            _ => None,
        }
    }
}

fn scalar_number(value: Scalar) -> Option<FixedValue> {
    match value {
        Scalar::Int(value) => exact_filter_int(value),
        Scalar::Real(value) => Some(FixedValue::Real(value)),
        _ => None,
    }
}

fn fixed_comparison(op: &str, lhs: &FixedValue, rhs: &FixedValue) -> Option<bool> {
    let test = match op {
        "lt" => Ordering::is_lt,
        "le" => Ordering::is_le,
        "gt" => Ordering::is_gt,
        "ge" => Ordering::is_ge,
        "equal" => Ordering::is_eq,
        "unequal" => Ordering::is_ne,
        _ => return None,
    };
    match (lhs, rhs) {
        (FixedValue::Int(a), FixedValue::Int(b)) => Some(test(a.cmp(b))),
        (FixedValue::Bool(a), FixedValue::Bool(b)) if matches!(op, "equal" | "unequal") => {
            Some(test(a.cmp(b)))
        }
        _ if matches!(op, "equal" | "unequal") => None,
        _ => shared_real_comparison(as_real(lhs)?, as_real(rhs)?, test),
    }
}

fn exact_filter_int(value: i64) -> Option<FixedValue> {
    i32::try_from(value).ok().map(|_| FixedValue::Int(value))
}

fn as_real(value: &FixedValue) -> Option<f64> {
    match value {
        FixedValue::Int(x) => Some(*x as f64),
        FixedValue::Real(x) => Some(*x),
        FixedValue::Bool(_) | FixedValue::Vec(_) => None,
    }
}

// Shape inference runs before a target precision is selected. Both supported
// precisions must prove the same result for each real comparison. Decline
// subnormals and underflow since a backend can flush subnormals to zero.
fn shared_real_comparison(lhs: f64, rhs: f64, test: fn(Ordering) -> bool) -> Option<bool> {
    fn narrow(value: f64) -> Option<f32> {
        let rounded = value as f32;
        (rounded.is_normal() || value == 0.0).then_some(rounded)
    }

    let wide = test(lhs.partial_cmp(&rhs)?);
    let narrow = test(narrow(lhs)?.partial_cmp(&narrow(rhs)?)?);
    (wide == narrow).then_some(wide)
}

fn is_builtin(inf: &Inferencer<'_, '_>, c: &Call, name: &str) -> bool {
    matches!(c.head, CallHead::Builtin(op) if inf.module.resolve(op) == name)
}

/// The predicate body's truth at `param = x`, or `None` outside the narrow
/// shapes this fold reads.
/// Value types can carry a fixed value; measures/kernels/functions/etc. cannot.
fn is_value_type(t: &Type) -> bool {
    matches!(
        t,
        Type::Scalar(_)
            | Type::Array { .. }
            | Type::TVector { .. }
            | Type::Record(_)
            | Type::Table { .. }
    )
}

// ---------------------------------------------------------------------------
// Shape-facing entry points — the demand sites (`iid`/`cartpow`/`zeros`/…).
// These emit the op-gap diagnostic; the pure walk above never does.
// ---------------------------------------------------------------------------

/// A single shape dim from a size expression. Literal integers resolve at every
/// level; anything else needs `Level::Shape` (§17.3 — dims stay `%dynamic`
/// below it). An op-gap here is a loud diagnostic.
///
/// A size of 0 becomes `%dynamic`, never `Dim::Static(0)` — see [`size_dim`].
pub(crate) fn resolve_dim(inf: &mut Inferencer<'_, '_>, node: NodeId) -> Dim {
    resolve_size_axis(inf, node).0
}

/// One size axis: the dim as typed, plus whether it RESOLVED to 0 (which types
/// as `%dynamic`, so the dim alone cannot say).
fn resolve_size_axis(inf: &mut Inferencer<'_, '_>, node: NodeId) -> (Dim, bool) {
    if let Node::Lit(Scalar::Int(n)) = inf.module.node(node) {
        let n = *n;
        return (size_dim(inf, node, n), n == 0);
    }
    if inf.level >= Level::Shape {
        match const_eval(inf, node, 0) {
            ConstEval::Val(FixedValue::Int(n)) => return (size_dim(inf, node, n), n == 0),
            ConstEval::Gap(op) => emit_gap(inf, node, &op),
            ConstEval::Val(_) | ConstEval::Dynamic => {}
        }
    }
    (Dim::Dynamic, false)
}

/// A COUNT, not a size: `addaxes`'s `n_leading`/`n_trailing` are non-negative
/// (spec §07 `addaxes`), so 0 is a legal resolved value and must stay
/// `Dim::Static(0)` — the size flooring of [`size_dim`] would turn
/// `addaxes(A, 0, 2)` into an unresolvable shape.
pub(crate) fn resolve_count(inf: &mut Inferencer<'_, '_>, node: NodeId) -> Dim {
    if let Node::Lit(Scalar::Int(n)) = inf.module.node(node) {
        return static_dim(*n);
    }
    if inf.level >= Level::Shape {
        match const_eval(inf, node, 0) {
            ConstEval::Val(FixedValue::Int(n)) => return static_dim(n),
            ConstEval::Gap(op) => emit_gap(inf, node, &op),
            ConstEval::Val(_) | ConstEval::Dynamic => {}
        }
    }
    Dim::Dynamic
}

/// The dims of a `size` argument (spec §07 `zeros`/`fill`/`array`/… : a scalar
/// size → rank-1, a vector size → one dim per element). A syntactic `vector`
/// literal contributes its arity even when element values are dynamic; a
/// non-literal size is const-evaluated whole (so `zeros(sizeof(M))` recovers
/// M's rank, not a rank-1 `%dynamic`).
pub(crate) fn count_dims(inf: &mut Inferencer<'_, '_>, node: NodeId) -> Box<[Dim]> {
    count_dims_with_zero(inf, node).0
}

/// [`count_dims`] plus whether any axis RESOLVED to 0. The flag is separate
/// because a resolved 0 is typed `%dynamic` (see [`size_dim`]), which makes it
/// indistinguishable from a size that never resolved. Spec §06 `iid` over a
/// record-valued measure is the one rule that must tell the two apart: a table
/// has no zero-row form.
pub(crate) fn count_dims_with_zero(
    inf: &mut Inferencer<'_, '_>,
    node: NodeId,
) -> (Box<[Dim]>, bool) {
    if let Node::Call(c) = inf.module.node(node).clone()
        && matches!(c.head, CallHead::Builtin(BuiltinId::Vector))
    {
        let mut zero = false;
        let dims = c
            .args
            .iter()
            .map(|&a| {
                let (d, z) = resolve_size_axis(inf, a);
                zero |= z;
                d
            })
            .collect();
        return (dims, zero);
    }
    if let Node::Packed(flatppl_core::Packed::Int(v)) = inf.module.node(node).clone() {
        let dims = v.iter().map(|&n| size_dim(inf, node, n)).collect();
        return (dims, v.contains(&0));
    }
    if inf.level >= Level::Shape {
        match const_eval(inf, node, 0) {
            ConstEval::Val(FixedValue::Vec(elems)) => {
                let zero = elems.contains(&FixedValue::Int(0));
                return (
                    elems.iter().map(|e| fixed_to_dim(inf, node, e)).collect(),
                    zero,
                );
            }
            ConstEval::Val(FixedValue::Int(n)) => {
                return (Box::new([size_dim(inf, node, n)]), n == 0);
            }
            ConstEval::Gap(op) => emit_gap(inf, node, &op),
            ConstEval::Val(_) | ConstEval::Dynamic => {}
        }
    }
    // A size vector fixes the result rank even when its entries arrive as data.
    if let Type::Array { shape, .. } = inf.node_annotation(node).0
        && let [Dim::Static(rank)] = *shape
    {
        let rank = rank as usize;
        if rank <= crate::ops::MAX_STRUCTURAL_RANK {
            return (vec![Dim::Dynamic; rank].into_boxed_slice(), false);
        }
        inf.diags.push(Diagnostic::error_at(
            node,
            format!(
                "size vector has {rank} axes, exceeding the implementation resource guard of {}",
                crate::ops::MAX_STRUCTURAL_RANK
            ),
        ));
    }
    (Box::new([Dim::Dynamic]), false)
}

fn fixed_to_dim(inf: &mut Inferencer<'_, '_>, node: NodeId, v: &FixedValue) -> Dim {
    match v {
        FixedValue::Int(n) => size_dim(inf, node, *n),
        _ => Dim::Dynamic,
    }
}

/// A dim from an `i64`; out-of-range (negative / > u32) falls back to `%dynamic`
/// rather than panicking (overflowed shape arithmetic).
pub(crate) fn static_dim(n: i64) -> Dim {
    u32::try_from(n).map(Dim::Static).unwrap_or(Dim::Dynamic)
}

/// A dim from a resolved SIZE, per `flatppl-dev/empty-arrays-ruling.md`
/// (2026-08-20, shape C): an extent of 0 is `%dynamic`, never `Dim::Static(0)`,
/// so §11's "a positive integer dimension size, or `%dynamic`" holds for
/// portable annotations. Compilation can recover the concrete extent privately. A written 0 is refused earlier, at the call
/// ([`crate::ops::written_size_check`]); a 0 reaching here is DERIVED, and
/// legality must not depend on how much of it the const-eval table can fold.
///
/// A NEGATIVE extent is no size at any phase, so it is a diagnostic rather
/// than the silent `%dynamic` it used to become.
fn size_dim(inf: &mut Inferencer<'_, '_>, node: NodeId, n: i64) -> Dim {
    if n < 0 {
        inf.diags.push(Diagnostic::error_at(
            node,
            format!(
                "this size resolves to {n}, but an array extent is a positive \
                 integer (spec §03 \"Cartesian power\", §07 \"Array constructors\")"
            ),
        ));
        return Dim::Dynamic;
    }
    if n == 0 && !inf.concrete_empty_axes {
        return Dim::Dynamic;
    }
    static_dim(n)
}

fn emit_gap(inf: &mut Inferencer<'_, '_>, node: NodeId, op: &str) {
    inf.diags.push(Diagnostic::error_at(
        node,
        format!(
            "could not evaluate the fixed value of `{op}`, needed for shape inference \
             (spec §17.1): the const-eval table does not fold this op"
        ),
    ));
}
