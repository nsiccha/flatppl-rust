//! The deterministic builtin-head → StableHLO op map (non-distribution
//! nodes). [`Emitter::lower_node`](crate::Emitter::lower_node)'s
//! `Call{head: CallHead::Builtin(_)}` arm (and its `Const` leaf arm, for a
//! bare built-in symbol like `inf`) dispatch every non-distribution head
//! here via [`lower_builtin`].
//!
//! `lower_builtin` composes only [`Emitter`]'s already parser-validated
//! op-helper API (Task 3, plus the `slice`/`reshape`/`broadcast_in_dim`/
//! `inf` helpers this task adds alongside it) — it never builds StableHLO
//! text itself, so every emitted op inherits that layer's assembly
//! correctness.
//!
//! The map is deliberately narrow: it covers what the determiniser emits, and
//! refuses anything else rather than guessing a lowering. `broadcast(f, …)`
//! itself is handled one level up in [`Emitter::lower_broadcast`], which strips
//! the wrapper and re-enters here with `f`'s own head — every op below that is
//! elementwise therefore batches for free.
//!
//! **`*` is not `.*`.** Spec §07 "Linear algebra": "Matrix multiplication and
//! addition use the standard `*` and `+` operators." The two spellings are
//! already distinct in FlatPDL — `.*` is `broadcast(mul, …)`, plain `*` a bare
//! `mul` — so [`classify_bare_mul`]/[`lower_bare_mul`] handle a bare `mul` as one
//! of §07's four products, and the `"mul"` entry in the map below stays purely
//! elementwise. That dispatch lives in `Emitter::lower_node`, which
//! [`Emitter::lower_broadcast`] bypasses, so a `.*`-derived `mul` can never reach
//! it.
//!
//! The four products are `matrix-matrix` and `matrix-vector` (one
//! `stablehlo.dot_general`), plus the two transposed-vector orientations §07
//! defines — `transpose(a) * b` contracting to a scalar and `a * transpose(b)`
//! spreading to a matrix. Orientation is type-level only: §03 makes a transposed
//! vector a distinct TYPE, but `crate::types::mlir_type_of` maps it and a rank-1
//! array to the same `tensor<nxf32>`, so [`lower_transpose`] emits nothing for a
//! vector and the dispatch reads the orientation off the inferred types.
//!
//! **Nor is `+` `.+`.** The same split covers the other operators §07
//! "Operator-equivalent functions" gives a narrower domain than elementwise:
//! `add`/`sub` take "scalars or arrays of same shape (real or complex)",
//! `divide`/`pow` "scalars (real or complex)". The entries below are the
//! *elementwise* lowerings the dotted spellings need, so `Emitter::lower_node`
//! routes the BARE heads through [`lower_bare_arith`] first, which refuses an
//! out-of-domain operand pair rather than letting `Emitter::broadcast_pair`
//! silently answer what `.+` asks.
//!
//! A `builtin_*` primitive (`builtin_logdensityof`, `builtin_sample`,
//! `builtin_touniform`, `builtin_fromuniform`, `builtin_tonormal`,
//! `builtin_fromnormal`) or a bare distribution constructor name (`Normal`,
//! …) is §08/registry territory. As of Task 5, `Emitter::lower_node`'s `Call`
//! dispatch recognizes `builtin_logdensityof` itself and routes it to
//! `crate::registry::lower_logdensityof` *before* ever calling into this
//! module, so the catch-all "unsupported builtin head" refusal below only
//! ever sees a genuinely unknown head (or one of the other `builtin_*`
//! primitives, still unimplemented until a later task adds a matching
//! registry gate for it).

use flatppl_core::{BuiltinId, ConstRef};
use flatppl_core::{CallHead, Dim, Node, NodeId, Scalar, Symbol, Type};

use crate::emitter::{Axes, Emitter, IntegralKind, elem_rank};
use crate::mlir::{ElemKind, Lowered, MlirTy, Value};
use crate::refuse::EmitError;

/// Lower one FlatPDL builtin call to a [`Value`]. `id` is the call (or
/// `Const`) node itself, for refusal localization — a 0-arity builtin like
/// `inf` has no argument node to blame instead. `head` is the resolved
/// builtin name; `args` its positional arguments (no op in this map reads
/// `%kwarg`/`%field` named arguments).
pub(crate) fn lower_builtin(
    e: &mut Emitter,
    id: NodeId,
    head: &str,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    if let Some(value) = crate::complex::lower_math(e, head, args) {
        return value;
    }
    match head {
        flatppl_core::LOG_INTEGRAL => e.lower_integral(id, args, IntegralKind::Log),
        flatppl_core::LOG_CDF_DIFFERENCE => {
            let [upper, lower] = args else {
                return Err(EmitError::at(id, "expected two log-CDF values"));
            };
            let upper = e.lower_node(*upper)?;
            let lower = e.lower_node(*lower)?;
            Ok(e.log_cdf_difference(id, &upper, &lower))
        }
        flatppl_core::MASS_INTEGRAL => e.lower_integral(id, args, IntegralKind::Mass),
        flatppl_core::SORT_VECTOR => {
            let [arg] = args_exact(id, args)?;
            let value = e.lower_node(arg)?;
            if value.elem != ElemKind::Real
                || !matches!(e.cell_ty(&value), MlirTy::Ranked(dims)
                    if dims.len() == 1 && dims[0].is_some())
            {
                return Err(EmitError::at(
                    id,
                    "ordered sampling requires a fixed-size real vector",
                ));
            }
            Ok(e.sort_vector(&value))
        }
        "add" => binary(e, id, args, Emitter::add),
        "sub" => binary(e, id, args, Emitter::sub),
        "mul" => binary(e, id, args, Emitter::mul),
        "conv" | "crosscorr" => lower_convolution(e, id, head, args),
        // §07 `divide` (real division `a / b`) — what the parser emits for `/`
        // and `./`. Distinct from §07 `div` (integer floor division, below):
        // `divide` always forces Real via `Emitter::div` (`binary_real`),
        // never the floored integer semantics.
        "divide" => binary(e, id, args, Emitter::div),
        "pow" => binary(e, id, args, Emitter::pow),
        // §07 `div`/`mod` (integer floor division ⌊a/b⌋ / floored modulo,
        // `Int` operands) — StableHLO's native `divide`/`remainder` truncate
        // toward zero, so `Emitter::floor_div`/`floor_mod` sign-correct them
        // (see their doc comments).
        "div" => binary(e, id, args, Emitter::floor_div),
        "mod" => binary(e, id, args, Emitter::floor_mod),
        "neg" => unary(e, id, args, Emitter::neg),
        "log" => {
            let [value] = args_exact(id, args)?;
            // Complex logarithms already took the principal-branch path above.
            // Cancel before folding exp, which can lose even a fixed operand.
            if let Some(x) = exp_argument(e, value) {
                let x = e.lower_node(x)?;
                return Ok(e.convert(&x, ElemKind::Real));
            }
            let value = e.lower_node(value)?;
            Ok(e.log(&value))
        }
        "exp" => unary(e, id, args, Emitter::exp),
        "sqrt" => unary(e, id, args, Emitter::sqrt),
        "cos" => unary(e, id, args, Emitter::cos),
        "invlogit" => unary(e, id, args, Emitter::invlogit),
        // §07 "Elementary functions", the entries whose op or `Emitter` helper
        // already existed and only lacked a head here. Domains from §07's own
        // table; each is elementwise and shape-preserving, so it batches under
        // `broadcast` for free like every other entry in this block.
        //
        "sin" => unary(e, id, args, Emitter::sin),
        "floor" => unary(e, id, args, Emitter::floor),
        "ceil" => unary(e, id, args, Emitter::ceil),
        "log2" => unary(e, id, args, Emitter::log2),
        "log10" => unary(e, id, args, Emitter::log10),
        "abs2" | "abs" | "real" | "imag"
            if args.len() == 1 && crate::complex::complex_leaf(e.type_of(args[0])) =>
        {
            crate::complex::project(e, id, head, args[0])
        }
        "abs2" => unary(e, id, args, Emitter::abs2),
        "abs" => unary(e, id, args, Emitter::abs),
        "asin" => unary(e, id, args, Emitter::asin),
        "acos" => unary(e, id, args, Emitter::acos),
        "acosh" => unary(e, id, args, Emitter::acosh),
        "loggamma" => unary(e, id, args, Emitter::lgamma),
        "gamma" => unary(e, id, args, Emitter::gamma),
        "atan2" => binary(e, id, args, Emitter::atan2),
        // §07's BINARY `min`/`max` ($\min(a, b)$ / $\max(a, b)$, domain
        // `reals`) — distinct from the `maximum`/`minimum` REDUCTIONS below.
        "min" => lower_binary_extremum(e, id, args, Extremum::Min),
        "max" => lower_binary_extremum(e, id, args, Extremum::Max),
        // §07 "Identities": `identity(x)` "returns `x` unchanged". Domain
        // "any", so no operand check beyond the one `lower_node` already makes
        // — a value with no tensor form refuses there, not here.
        "identity" | "fixed" => {
            let [a] = args_exact(id, args)?;
            e.lower_node(a)
        }
        // §06 change-of-variables heads. An open-image `pushfwd` spells THREE
        // families of head, all of which must lower or the density refuses:
        //
        // - the INVERSE (`invlogit`→`logit`, `invprobit`→`probit`,
        //   `atan`→`tan`, `expm1`→`log1p`, `sinh`→`asinh`, `asinh`→`sinh`,
        //   `tanh`→`atanh`);
        // - the head the forward's own LOG-VOLUME term spells — `cosh` for
        //   `sinh` (`log(cosh(x))`), `tanh` for `tanh` (`log(1 − tanh(x)²)`);
        // - the FORWARD itself, applied to the safe-point witness the
        //   determiniser substitutes for an out-of-image query
        //   (`probit(ifelse(gate, y, invprobit(1.0)))`) — so `invprobit`,
        //   `atan` and `expm1` are needed too, even though nothing inverts to
        //   them.
        "logit" => unary(e, id, args, Emitter::logit),
        "probit" if e.refuse_for_enzyme() => Err(EmitError::at(
            id,
            "probit has no qualified Enzyme derivative lowering",
        )),
        "probit" => unary(e, id, args, Emitter::probit),
        "invprobit" => unary(e, id, args, Emitter::invprobit),
        "tan" => unary(e, id, args, Emitter::tan),
        "atan" => unary(e, id, args, Emitter::atan),
        "log1p" => unary(e, id, args, Emitter::log1p),
        "expm1" => unary(e, id, args, Emitter::expm1),
        "log1mexp" => unary(e, id, args, Emitter::log1mexp),
        "softplus" => unary(e, id, args, Emitter::softplus),
        "logaddexp" => binary(e, id, args, Emitter::logaddexp),
        "sinh" => unary(e, id, args, Emitter::sinh),
        "cosh" => unary(e, id, args, Emitter::cosh),
        "asinh" => unary(e, id, args, Emitter::asinh),
        "atanh" => unary(e, id, args, Emitter::atanh),
        "tanh" => unary(e, id, args, Emitter::tanh),
        // §07 `round` ("nearest integer, half to even") and §07 `real`
        // ("returns `x` for real `x`") — the pair the determiniser's
        // discrete-pushforward lattice snap emits, `real(round(x))`.
        "round" => unary(e, id, args, Emitter::round_nearest_even),
        "real" => lower_real(e, id, args),
        // §07 "Linear algebra" `transpose`/`adjoint`, domain "vectors, matrices".
        "transpose" | "adjoint" => lower_transpose(e, id, args, head),
        "cross" => lower_cross(e, id, args),
        "lower_cholesky" => lower_cholesky_head(e, id, args),
        "linsolve" => lower_linsolve(e, id, args),
        "inv" => {
            let [arg] = args_exact(id, args)?;
            let a = e.lower_node(arg)?;
            require_inexact_matrix(id, &a, "inv")?;
            e.matrix_inverse(id, &a)
        }
        "det" | "logabsdet" => {
            let [arg] = args_exact(id, args)?;
            let a = e.lower_node(arg)?;
            let n = square_dim(id, &e.cell_ty(&a), head)?;
            if n == 0 || n > i32::MAX as u64 {
                return Err(EmitError::at(
                    id,
                    "determinant requires a nonempty static matrix",
                ));
            }
            require_inexact_matrix(id, &a, head)?;
            if a.elem == ElemKind::Complex {
                return e.complex_determinant(id, &a, n, head == "logabsdet");
            }
            Ok(e.matrix_determinant(&a, n, head == "logabsdet"))
        }
        "diag" => lower_diag(e, id, args),
        "diagmat" => lower_diagmat(e, id, args),
        "trace" => lower_trace(e, id, args),
        "self_outer" => lower_self_outer(e, id, args),
        "row_gram" => lower_gram(e, id, args, Gram::Row),
        "col_gram" => lower_gram(e, id, args, Gram::Col),
        "quadform" => lower_quadform(e, id, args),
        // §07 "Array and table operations" `rowstack`/`colstack` (domain
        // "vector of equal-length vectors") and `addaxes` (domain "array,
        // non-negative integer, non-negative integer") — the shape
        // constructors §03 "Arrays" names as the only way to turn a
        // vector-of-vectors into a matrix.
        "rowstack" => lower_stack(e, id, args, Stack::Rows),
        "colstack" => lower_stack(e, id, args, Stack::Cols),
        "addaxes" => lower_addaxes(e, id, args),
        "ifelse" => lower_ifelse(e, id, args),
        "inf" => lower_inf(e, id, args),
        "pi" => lower_pi(e, id, args),
        "logsumexp" => lower_logsumexp(e, id, args),
        "vector" => lower_vector(e, id, args),
        "array" => lower_array(e, id, args),
        "cat" => lower_cat(e, id, args),
        "sum" => lower_sum(e, id, args),
        "indicesof" | "indicesof0" => {
            crate::indices::lower(e, id, args, head == "indicesof0", None)
        }
        "lengthof" => {
            let [value] = args_exact(id, args)?;
            let n = static_length(e, id, value)?;
            Ok(e.int_value_const(n as i64))
        }
        "sizeof" => {
            let [value] = args_exact(id, args)?;
            let dims = match e.type_of(value) {
                Some(Type::Array { shape, .. }) => shape.to_vec(),
                Some(Type::TVector { len, .. }) => vec![*len],
                _ => vec![],
            };
            if dims.is_empty() || dims.contains(&Dim::Dynamic) {
                return Err(EmitError::at(
                    id,
                    "sizeof requires a statically-shaped array",
                ));
            }
            let values = dims
                .iter()
                .map(|dim| {
                    let Dim::Static(n) = dim else { unreachable!() };
                    e.int_value_const((*n).into())
                })
                .collect::<Vec<_>>();
            Ok(e.vector(&values))
        }
        // §07 reductions `maximum`/`minimum` ($\max_i x_i$ / $\min_i x_i$ over
        // a real array) — NOT §07's binary `max`/`min`, which this map does not
        // lower.
        "maximum" => lower_extremum(e, id, args, Extremum::Max),
        "minimum" => lower_extremum(e, id, args, Extremum::Min),
        // §07 "Reductions" and "Norms and normalization" — the remaining bare
        // heads. `crate::norms` owns every body; each contracts through
        // `Emitter::reduce_trailing_axes`, the helper `crate::aggregate` already
        // uses for §04's `f_reduction`s.
        "prod" => crate::norms::lower_reduction(e, id, args, crate::norms::BareReduction::Prod),
        "mean" => crate::norms::lower_reduction(e, id, args, crate::norms::BareReduction::Mean),
        "var" => crate::norms::lower_reduction(e, id, args, crate::norms::BareReduction::Var),
        "std" => crate::norms::lower_reduction(e, id, args, crate::norms::BareReduction::Std),
        "cumsum" => crate::norms::lower_cumulative(e, id, args, crate::norms::Cumulative::Sum),
        "cumprod" => crate::norms::lower_cumulative(e, id, args, crate::norms::Cumulative::Prod),
        "l1norm" => crate::norms::lower_norm(e, id, args, crate::norms::Norm::L1),
        "l2norm" => crate::norms::lower_norm(e, id, args, crate::norms::Norm::L2),
        "l1unit" => crate::norms::lower_norm(e, id, args, crate::norms::Norm::L1Unit),
        "l2unit" => crate::norms::lower_norm(e, id, args, crate::norms::Norm::L2Unit),
        "softmax" => crate::norms::lower_softmax(e, id, args, crate::norms::Softmax::Plain),
        "logsoftmax" => crate::norms::lower_softmax(e, id, args, crate::norms::Softmax::Log),
        // §07's boolean reductions, cumulative extrema, infinity norm and order
        // statistics — `crate::order`.
        "lany" => crate::order::lower_boolean_reduction(e, id, args, crate::order::BoolReduce::Any),
        "lall" => crate::order::lower_boolean_reduction(e, id, args, crate::order::BoolReduce::All),
        "cummax" => {
            crate::order::lower_cumulative_extremum(e, id, args, crate::emitter::AxisReduce::Max)
        }
        "cummin" => {
            crate::order::lower_cumulative_extremum(e, id, args, crate::emitter::AxisReduce::Min)
        }
        "linfnorm" => crate::order::lower_linf_norm(e, id, args),
        "median" => crate::order::lower_order_statistic(e, id, args, true),
        "quantile" => crate::order::lower_order_statistic(e, id, args, false),
        "fill" => lower_fill(e, id, args),
        // §07 "Scalar restrictions and constructors" and "Approximation functions".
        "integer" => crate::approx::lower_integer(e, id, args),
        "boolean" => crate::approx::lower_boolean(e, id, args),
        "conj" if !complex_arg(e, args) => {
            let [a] = args_exact(id, args)?;
            e.lower_node(a)
        }
        // §07 `imag` "returns `0` for real `x`".
        "imag" if !complex_arg(e, args) => {
            let [a] = args_exact(id, args)?;
            let a = e.lower_node(a)?;
            let a = e.convert(&a, ElemKind::Real);
            Ok(e.constant_like(0.0, &a))
        }
        "complex" | "cis" | "conj" => Err(EmitError::at(
            id,
            format!(
                "`{head}` makes a complex value, which has no tensor form here: project it \
                 with `real`, `imag`, `abs` or `abs2`, which lower complex arithmetic as a \
                 pair of real parts"
            ),
        )),
        "polynomial" => crate::approx::lower_polynomial(e, id, args),
        "bernstein" => crate::approx::lower_bernstein(e, id, args),
        "stepwise" => crate::approx::lower_stepwise(e, id, args),
        // §07 array and index operations (`crate::arrays`).
        "onehot" => crate::arrays::lower_onehot(e, id, args),
        "scatter" => crate::arrays::lower_scatter(e, id, args, 1),
        "scatter0" => crate::arrays::lower_scatter(e, id, args, 0),
        "reverse" => crate::arrays::lower_reverse(e, id, args),
        "tile" => crate::arrays::lower_tile(e, id, args),
        "splitblocks" => crate::arrays::lower_splitblocks(e, id, args),
        "joinblocks" => crate::arrays::lower_joinblocks(e, id, args),
        "partition" => crate::arrays::lower_partition(e, id, args),
        "blockdiagmat" => crate::arrays::lower_blockdiagmat(e, id, args),
        "bandedmat" => crate::arrays::lower_bandedmat(e, id, args),
        "bincounts" => crate::arrays::lower_bincounts(e, id, args),
        "selectbins" => crate::arrays::lower_selectbins(e, id, args),
        "filter" => crate::arrays::lower_filter(e, id, args),
        "linspace" => lower_linspace(e, id, args, false),
        "extlinspace" => lower_linspace(e, id, args, true),
        "zeros" | "ones" | "eye" => {
            let [_] = args_exact(id, args)?;
            let (ty, _) = e.node_ty(id)?;
            if !matches!(&ty, MlirTy::Ranked(dims) if dims.iter().all(Option::is_some)) {
                return Err(EmitError::at(id, format!("{head} requires a static size")));
            }
            let value = e.scalar(if head == "ones" { 1.0 } else { 0.0 });
            let value = e.fill_cell(&value, ty);
            if head != "eye" {
                return Ok(value);
            }
            let rows = e.axis_indices(&value, 0);
            let cols = e.axis_indices(&value, 1);
            let diagonal = e.compare("EQ", &rows, &cols);
            Ok(e.convert(&diagonal, ElemKind::Real))
        }
        "get0" => lower_get(e, id, args, 0),
        "get" => lower_get(e, id, args, 1),
        // §04 "Multi-axis aggregation" — the einsum-style contraction, and what
        // the surface `:=` sugar desugars to. `crate::aggregate` owns the whole
        // lowering (it binds the body's axis-indexed operands before walking the
        // body, so it cannot be composed out of the elementwise entries above).
        "aggregate" => crate::aggregate::lower_aggregate(e, id, args),
        "metricsum" => crate::aggregate::lower_metricsum(e, id, args),
        "in" => lower_in(e, id, args),
        // §07 comparison functions `lt`/`gt`/`le`/`ge` ($a < b$, $a > b$, $a \le b$,
        // $a \ge b$ over `reals`). The inclusive pair is the image gate's vocabulary
        // for a CLOSED finite endpoint (`determinizer::invert`): `pushfwd(exp, Gamma)`
        // has image [1, ∞), which no §03 set spells — `interval(1, inf)` would, but
        // its lowering is the product `(v − lo)·(hi − v) ≥ 0`, and at `v = lo` with an
        // infinite `hi` that is `0 · inf` = NaN, i.e. FALSE at the one endpoint the
        // closed bound exists to admit.
        "lt" => lower_compare(e, id, args, "LT"),
        "gt" => lower_compare(e, id, args, "GT"),
        "le" => lower_compare(e, id, args, "LE"),
        "ge" => lower_compare(e, id, args, "GE"),
        // §07 "Comparison functions" `equal`/`unequal` ($a = b$, $a \neq b$).
        // Their domain is DISCRETE ONLY — see [`lower_exact_compare`].
        "equal" => lower_exact_compare(e, id, args, "EQ"),
        "unequal" => lower_exact_compare(e, id, args, "NE"),
        "land" => lower_land(e, id, args, Connective::And),
        // §07 "Logical operators" `lor`/`lxor`/`lnot` (`a || b`, exclusive or,
        // `!a`, all over `booleans`) — `stablehlo.or`/`xor`/`not` over the same
        // `i1` predicates `land` takes, with the same operand rule.
        "lor" => lower_land(e, id, args, Connective::Or),
        "lxor" => lower_land(e, id, args, Connective::Xor),
        "lnot" => lower_lnot(e, id, args),
        "iszero" => lower_iszero(e, id, args),
        // §07 "Scalar predicates" `isfinite`/`isinf`/`isnan`.
        "isfinite" => lower_finiteness(e, id, args, Finiteness::Finite),
        "isinf" => lower_finiteness(e, id, args, Finiteness::Inf),
        "isnan" => lower_finiteness(e, id, args, Finiteness::Nan),
        // A record or table lowers field by field (`Emitter::lower_value`); only
        // a tensor position reaches this arm.
        "record" | "table" => Err(crate::refuse::record_in_tensor_position(
            id,
            &format!("`{head}(...)`"),
        )),
        // A `load_data` listed in `inputs` is pre-bound to its argument by the
        // mode builder and never lowered. Reaching here means it is used as one
        // monolithic value while its valueset is an aggregate, which the
        // per-column destructuring cannot supply.
        "load_data" => Err(EmitError::at(
            id,
            "a load_data input whose valueset is a table or record has no single \
             tensor form; read it column-wise (`data.y`) — one argument per column",
        )),
        other => Err(EmitError::at(
            id,
            format!("unsupported builtin head '{other}'"),
        )),
    }
}

/// Is the sole argument of a call complex-typed?
fn complex_arg(e: &Emitter, args: &[NodeId]) -> bool {
    matches!(
        args,
        [a] if matches!(e.type_of(*a), Some(Type::Scalar(flatppl_core::ScalarType::Complex)))
    )
}

// ---- arity-checked leaf combinators ----------------------------------------

/// Destructure `args` into exactly `N` positional arguments, or refuse.
pub(crate) fn args_exact<const N: usize>(
    id: NodeId,
    args: &[NodeId],
) -> Result<[NodeId; N], EmitError> {
    <[NodeId; N]>::try_from(args)
        .map_err(|_| EmitError::at(id, format!("expected {N} argument(s), got {}", args.len())))
}

// Both scalar and dotted exp preserve their operand's shape. Follow a
// shared definition only up to the query input or callback boundary.
fn exp_argument(e: &Emitter, value: NodeId) -> Option<NodeId> {
    let Node::Call(call) = e.definition(value)? else {
        return None;
    };
    if call.inputs.is_some() || !call.named.is_empty() {
        return None;
    }
    match (call.head.builtin(), call.args.as_ref()) {
        (Some(BuiltinId::Exp), [x]) => Some(*x),
        (Some(BuiltinId::Broadcast), [f, x])
            if e.const_ref(*f) == Some(ConstRef::Builtin(BuiltinId::Exp)) =>
        {
            Some(*x)
        }
        _ => None,
    }
}

fn unary<'m>(
    e: &mut Emitter<'m>,
    id: NodeId,
    args: &[NodeId],
    op: fn(&mut Emitter<'m>, &Value) -> Value,
) -> Result<Value, EmitError> {
    let [a] = args_exact(id, args)?;
    let a = e.lower_node(a)?;
    Ok(op(e, &a))
}

/// Refuse an operand pair whose ORIENTATION differs — a column (a rank-1
/// `Array`) against a row (a `TVector`).
///
/// The elementwise, compare and select paths all reconcile through `MlirTy`,
/// where a `TVector{n}` and a rank-1 `Array[n]` are the same `tensor<nxf32>` — so
/// §03's distinction ("In addition, transposed vectors are a distinct type in
/// FlatPPL") is invisible to `require_broadcastable` / `Emitter::compare` /
/// `Emitter::select`, and a row/column mix lowered silently. This reads the
/// INFERRED types instead, the way [`classify_bare_mul`] does, and it is why the
/// check lives in the `crate::ops` callers rather than in
/// [`require_broadcastable`], which only ever sees `MlirTy`.
///
/// Deliberately NOT the whole of [`ArithShape::differs_from`], which also reports
/// a scalar against an array: the dotted spellings exist to broadcast exactly
/// that (`s .+ v`), and the determiniser's synthesized `mul(literal, vector)`
/// idiom reaches [`binary`] too, so refusing that pair would break far more than
/// it fixes. Extent mismatches within one orientation stay
/// [`require_broadcastable`]'s job.
fn require_same_orientation(
    e: &Emitter,
    id: NodeId,
    a: NodeId,
    b: NodeId,
) -> Result<(), EmitError> {
    let (sa, sb) = (arith_shape(e, a), arith_shape(e, b));
    if matches!(
        (&sa, &sb),
        (ArithShape::Array(_), ArithShape::TVector(_))
            | (ArithShape::TVector(_), ArithShape::Array(_))
    ) {
        let shape = |n: NodeId| match e.type_of(n) {
            Some(t) => format!("{t:?}"),
            None => "unknown".to_string(),
        };
        return Err(EmitError::at(
            id,
            format!(
                "operands have different orientation: {} against {} — §03 makes a transposed \
                 vector a distinct type from a one-dimensional array, so combining a row with \
                 a column elementwise is not defined even though both are `tensor<nxf32>`. \
                 Transpose one of them to match",
                shape(a),
                shape(b)
            ),
        ));
    }
    Ok(())
}

fn binary<'m>(
    e: &mut Emitter<'m>,
    id: NodeId,
    args: &[NodeId],
    op: fn(&mut Emitter<'m>, &Value, &Value) -> Value,
) -> Result<Value, EmitError> {
    let [a, b] = args_exact(id, args)?;
    // Orientation first, from the inferred types, while the node ids are still in
    // hand — `require_broadcastable` below sees only `MlirTy`, which cannot tell a
    // row from a column.
    require_same_orientation(e, id, a, b)?;
    let a = e.lower_node(a)?;
    let b = e.lower_node(b)?;
    require_broadcastable(e, id, &a, &b)?;
    Ok(op(e, &a, &b))
}

/// Refuse an operand pair `Emitter::broadcast_pair` would panic on. The
/// `Emitter::binary`/`compare`/`select` helpers are infallible and have no
/// `Result` to carry an [`EmitError`], so the check belongs in their callers here
/// — and there are THREE, every one of which must call it or a pair with no
/// broadcast form aborts the process instead of refusing:
///
/// - [`binary`] (every arity-2 arithmetic head),
/// - [`lower_compare`] (`Emitter::compare` reconciles its operands the same way),
/// - [`lower_ifelse`] (`Emitter::select` broadcasts the branch pair, AND both
///   branches against the predicate's shape — so it checks two pairings).
///
/// An earlier round guarded only [`binary`] while claiming the panic was closed;
/// `compare` and `select` kept aborting on ordinary surface FlatPPL
/// (`ifelse(p < q, m, v)` with a matrix and a vector branch).
///
/// Enumerates the pairs `broadcast_pair` HANDLES and refuses everything else,
/// rather than listing the pairs it panics on: `MlirTy` has four variants, so a
/// `Key` or `Tuple` operand reaches its `(ta, tb) => panic!` arm exactly as a
/// rank mismatch does. Matching positively also means a variant added later
/// refuses by default instead of silently acquiring a panic path.
fn require_broadcastable(e: &Emitter, id: NodeId, a: &Value, b: &Value) -> Result<(), EmitError> {
    let refuse = |why: &str| {
        Err(EmitError::at(
            id,
            format!(
                "elementwise operands do not broadcast: {:?} against {:?} — {why}",
                a.ty, b.ty
            ),
        ))
    };
    // An rng-state key and a tuple have no arithmetic form at all, equal types or
    // not: `broadcast_pair`'s equal-type fast path would hand such a pair straight
    // through to an arithmetic op that cannot mean anything on it.
    let unarithmetic = |t: &MlirTy| matches!(t, MlirTy::Key | MlirTy::Tuple(_));
    if unarithmetic(&a.ty) || unarithmetic(&b.ty) {
        return refuse(
            "an rng-state key and a tuple have no elementwise arithmetic form (spec §07's \
             rng state is threaded, never computed on)",
        );
    }
    match (&e.cell_ty(a), &e.cell_ty(b)) {
        // A scalar operand broadcasts against any rank.
        (MlirTy::Scalar, _) | (_, MlirTy::Scalar) => Ok(()),
        (MlirTy::Ranked(da), MlirTy::Ranked(db)) => {
            let compatible = da.len() == db.len()
                && da.iter().zip(db.iter()).all(|(&x, &y)| {
                    matches!(
                        (x, y),
                        (Some(m), Some(n)) if m == n)
                        || matches!(
                            (x, y),
                            (Some(1), Some(_)) | (Some(_), Some(1)) | (None, None)
                        )
                });
            if compatible {
                Ok(())
            } else {
                refuse(
                    "§04 broadcasting needs equal rank with each axis pair equal or size 1 \
                     (a matrix product is the non-elementwise `*`, not `.*`)",
                )
            }
        }
        _ => refuse("no broadcast form for this shape pair"),
    }
}

/// What a BARE `mul` (surface `*`, spec §07 "Linear algebra") means for the
/// shapes of its operands.
enum BareMul {
    /// A rank-2 lhs against a rank-2 or rank-1 rhs: one `stablehlo.dot_general`
    /// (`matrix-matrix` / `matrix-vector` in §07's `mul` row).
    MatrixProduct,
    /// `transposed-vector–vector` — §07: "the product of a transposed vector and
    /// a non-transposed vector is a scalar".
    InnerProduct,
    /// `vector–transposed-vector` — §07: "The product of a non-transposed vector
    /// and a transposed vector is a matrix".
    OuterProduct,
    /// A row vector against a matrix, `row[k] · [k, n] → row[n]`. Not in §07's
    /// `mul` row as of design `9e35262`; flatppl-design#77 (pending owner review)
    /// adds `transposed-vector–matrix` to it.
    RowMatrixProduct,
    /// At least one operand is a scalar (or has no inferred type): the ordinary
    /// elementwise multiply, which broadcasts the scalar side.
    Elementwise,
    /// Both operands are non-scalar but the pair is not a product §07 admits — so
    /// lowering it elementwise would answer a different question than the model
    /// asked.
    Undefined,
}

/// Classify a bare `mul`'s operands by their inferred FlatPDL types — the same
/// information `infer`'s `mul_type` reads — so no operand is lowered to decide.
///
/// The admitted set is §07's `mul` row verbatim: "scalars, matrix-matrix,
/// matrix-vector, scalar-matrix, scalar-vector, transposed-vector–vector,
/// vector–transposed-vector". Orientation is load-bearing, so this reads
/// [`arith_shape`] (which keeps `Array` and `TVector` distinct, per §03's "In
/// addition, transposed vectors are a distinct type in FlatPPL") rather than a
/// bare rank.
///
/// Everything else is [`BareMul::Undefined`], and `infer` independently agrees —
/// `mul_type` returns `Type::Deferred` for each (measured):
/// - vector·vector and TVector·TVector: §07 gives `*` a vector meaning ONLY
///   through a transpose, and only in the two mixed orientations;
/// - matrix·TVector and TVector·matrix: the row lists `matrix-vector` but no
///   `vector-matrix`, and it distinguishes transposed from non-transposed exactly
///   where orientation decides the result. §03's "the term vector will represent
///   both … unless noted otherwise" could be read as widening `matrix-vector` to
///   cover a transposed rhs, but `[m,k] · row[k]` does not conform dimensionally,
///   so that reading contradicts the maths and is not taken. A row-vector–matrix
///   product IS sound maths, and admitting it would be a spec-row change rather
///   than a guard relaxation;
/// - rank 3 and above: not enumerated at all.
///
/// An operand whose type is absent (a freshly synthesized determiniser node
/// before re-inference) or scalar classifies as [`BareMul::Elementwise`], which
/// is what keeps the determiniser's own `mul(literal, vector)` idiom lowering.
fn classify_bare_mul(e: &Emitter, args: &[NodeId]) -> BareMul {
    use ArithShape::*;
    let [a, b] = match <[NodeId; 2]>::try_from(args) {
        Ok(pair) => pair,
        // Wrong arity: let `binary`'s `args_exact` produce the arity message.
        Err(_) => return BareMul::Elementwise,
    };
    match (arith_shape(e, a), arith_shape(e, b)) {
        (Scalar, _) | (_, Scalar) | (Unknown, _) | (_, Unknown) => BareMul::Elementwise,
        (Array(da), Array(db)) if da.len() == 2 && (db.len() == 2 || db.len() == 1) => {
            BareMul::MatrixProduct
        }
        (TVector(da), Array(db)) if da.len() == 1 && db.len() == 1 => BareMul::InnerProduct,
        (Array(da), TVector(db)) if da.len() == 1 && db.len() == 1 => BareMul::OuterProduct,
        // Row-vector against a matrix. AHEAD OF THE SPEC ROW: see
        // [`lower_vector_product`]'s doc for why this is admitted while the
        // mirrored `matrix * row` below stays refused.
        (TVector(da), Array(db)) if da.len() == 1 && db.len() == 2 => BareMul::RowMatrixProduct,
        _ => BareMul::Undefined,
    }
}

/// Lower a bare `mul` — the surface `*`. Routes by [`classify_bare_mul`]:
/// a matrix product to [`lower_matrix_product`], an undefined non-scalar pair to
/// a refusal, and everything else to the elementwise `mul` in [`lower_builtin`].
///
/// Reached ONLY from `Emitter::lower_node`'s dispatch, never from
/// `Emitter::lower_broadcast` — so the elementwise `.*` spelling
/// (`broadcast(mul, …)`) is not classified here and keeps its own meaning.
///
/// All four §07 products lower here: `matrix-matrix` and `matrix-vector` through
/// [`lower_matrix_product`], and the two transposed-vector orientations through
/// [`Emitter::inner_product`] / [`Emitter::outer_product`].
pub(crate) fn lower_bare_mul(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    match classify_bare_mul(e, args) {
        BareMul::MatrixProduct => lower_matrix_product(e, id, args),
        BareMul::InnerProduct => lower_vector_product(e, id, args, VectorProduct::Inner),
        BareMul::OuterProduct => lower_vector_product(e, id, args, VectorProduct::Outer),
        BareMul::RowMatrixProduct => lower_vector_product(e, id, args, VectorProduct::RowMatrix),
        BareMul::Elementwise => binary(e, id, args, Emitter::mul),
        BareMul::Undefined => {
            let shape = |n: NodeId| match e.type_of(n) {
                Some(t) => format!("{t:?}"),
                None => "unknown".to_string(),
            };
            Err(EmitError::at(
                id,
                format!(
                    "`*` has no meaning for these operand shapes: {} against {} — §07 \
                     \"Linear algebra\" gives `mul` the domain \"scalars, matrix-matrix, \
                     matrix-vector, scalar-matrix, scalar-vector, transposed-vector–vector, \
                     vector–transposed-vector\", which admits a vector pair only in a mixed \
                     transposed orientation and no rank-3 operand at all. Write `.*` for an \
                     elementwise product, `transpose(a) * b` for an inner product, or \
                     `a * transpose(b)` for an outer product",
                    shape(args[0]),
                    shape(args[1])
                ),
            ))
        }
    }
}

/// Lower §07 "Linear algebra"'s `transpose` / `adjoint`, whose domain is
/// "vectors, matrices".
///
/// A MATRIX swaps its two axes: `stablehlo.transpose … dims = [1, 0]`.
///
/// A VECTOR is a no-op at the tensor level, and that is the substantive point.
/// §07 says "The transpose of a vector is a transposed vector …, not a
/// single-row matrix", and §03 makes that transposed vector a distinct TYPE — but
/// it has no distinct tensor form, since `crate::types::mlir_type_of` maps both a
/// rank-1 `Array` and a `TVector` to `tensor<nxf32>`. So the transposition is
/// carried entirely by the inferred type, which is where `crate::ops`'s `mul`
/// dispatch reads orientation from; emitting a `stablehlo.transpose … dims = [0]`
/// would be a legal identity and pure noise. The operand's `Value` passes
/// straight through.
///
/// This also settles §07's "`transpose` and `adjoint` are self-inverse" for
/// vectors without a fold: `transpose(transpose(v))` emits nothing either time.
/// For a matrix the two `stablehlo.transpose` ops ARE both emitted — an
/// involution left to the consuming compiler to fold rather than pattern-matched
/// here, since a peephole over `%N = transpose(transpose(x))` would be this
/// crate's first such rewrite and buys nothing XLA does not already do.
///
/// Adjoint conjugates the entries before applying the same axis permutation.
///
/// Rank 3 and above refuses: §07's domain is vectors and matrices, and there is
/// no canonical permutation for a higher-rank array.
fn lower_transpose(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    head: &str,
) -> Result<Value, EmitError> {
    let [a] = args_exact(id, args)?;
    let v = e.lower_node(a)?;
    let v = if head == "adjoint" {
        crate::complex::conjugate(e, &v)
    } else {
        v
    };
    match e.cell_ty(&v) {
        // A vector or a transposed vector: the distinction is type-level only.
        MlirTy::Ranked(d) if d.len() == 1 => Ok(v),
        MlirTy::Ranked(d) if d.len() == 2 => {
            let batch = e.batch_rank(&v);
            let perm = (0..batch as u64)
                .chain([batch as u64 + 1, batch as u64])
                .collect::<Vec<_>>();
            let result = e.transpose(&v, &perm);
            if batch == 0 {
                Ok(result)
            } else {
                let identity = (0..(batch + 2) as u64).collect::<Vec<_>>();
                Ok(e.expand_axes(&result, &identity, result.ty.clone(), e.axes_of(&v)))
            }
        }
        other => Err(EmitError::at(
            id,
            format!(
                "`{head}` has no lowering for {other:?} — §07 \"Linear algebra\" gives it the \
                 domain \"vectors, matrices\", so a rank-3 or higher operand has no transpose"
            ),
        )),
    }
}

// ---- §07 linear algebra --------------------------------------------------------

/// A statically-shaped rank-2 operand's dimensions, or a refusal. Every §07
/// linear-algebra lowering below needs the two extents as NUMBERS — to check
/// squareness, to size a result, or to reject a rank the helper would panic on
/// — so a dynamic (`?`) axis refuses here rather than emitting a module whose
/// shape contract cannot be checked.
fn matrix_dims(id: NodeId, ty: &MlirTy, head: &str) -> Result<(u64, u64), EmitError> {
    match ty {
        MlirTy::Ranked(d) if d.len() == 2 => match (d[0], d[1]) {
            (Some(m), Some(n)) => Ok((m, n)),
            _ => Err(EmitError::at(
                id,
                format!(
                    "`{head}`: a dynamic matrix axis has no lowering, got {:?}",
                    ty
                ),
            )),
        },
        other => Err(EmitError::at(
            id,
            format!(
                "`{head}`: §07 \"Linear algebra\" gives this a matrix domain, so a rank-2 \
                 operand is required, got {other:?}"
            ),
        )),
    }
}

/// [`matrix_dims`] plus §07's SQUARE requirement, returning the single extent.
fn square_dim(id: NodeId, ty: &MlirTy, head: &str) -> Result<u64, EmitError> {
    let (m, n) = matrix_dims(id, ty, head)?;
    if m != n {
        return Err(EmitError::at(
            id,
            format!(
                "`{head}`: §07 \"Linear algebra\" gives this the domain \"square matrices\", \
                 got {m}x{n}"
            ),
        ));
    }
    Ok(m)
}

/// Require a matrix that lowers through floating-point arithmetic.
fn require_inexact_matrix(id: NodeId, v: &Value, head: &str) -> Result<(), EmitError> {
    if matches!(v.elem, ElemKind::Real | ElemKind::Complex) {
        return Ok(());
    }
    Err(EmitError::at(
        id,
        format!(
            "`{head}`: expected a real or complex matrix, got {:?}. Convert to reals first",
            v.elem
        ),
    ))
}

/// §07 `lower_cholesky(A)` — "lower-triangular $\mathbf{L}$ with
/// $\mathbf{A} = \mathbf{L}\mathbf{L}^\dagger$ and positive diagonal entries",
/// domain "positive definite `A`". Enzyme-restricted small matrices use a
/// decomposition; other paths use native `stablehlo.cholesky` with `lower = true`.
///
/// Positive-definiteness is §07's precondition on the CALLER, not something a
/// static emitter can check: `stablehlo.cholesky` is documented to produce
/// implementation-defined values for a non-positive-definite operand, exactly as
/// §07 leaves it a domain condition.
fn lower_cholesky_head(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [a_id] = args_exact(id, args)?;
    let a = e.lower_node(a_id)?;
    square_dim(id, &e.cell_ty(&a), "lower_cholesky")?;
    require_inexact_matrix(id, &a, "lower_cholesky")?;
    if a.elem == ElemKind::Complex {
        return Ok(e.complex_cholesky(&a));
    }
    Ok(e.cholesky(&a))
}

fn lower_linsolve(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [a_id, b_id] = args_exact(id, args)?;
    let a = e.lower_node(a_id)?;
    let b = e.lower_node(b_id)?;
    let n = square_dim(id, &e.cell_ty(&a), "linsolve")?;
    if n == 0
        || n > i32::MAX as u64
        || !matches!(e.cell_ty(&b), MlirTy::Ranked(dims) if dims.as_slice() == [Some(n)])
    {
        return Err(EmitError::at(
            id,
            "`linsolve` requires a nonempty static square matrix and matching vector (spec §07)",
        ));
    }
    e.matrix_solve(id, &a, &b)
}

fn lower_cross(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [a_id, b_id] = args_exact(id, args)?;
    let a = e.lower_node(a_id)?;
    let b = e.lower_node(b_id)?;
    for v in [&a, &b] {
        if !matches!(e.cell_ty(v), MlirTy::Ranked(dims) if dims.as_slice() == [Some(3)]) {
            return Err(EmitError::at(
                id,
                "`cross` requires two statically sized vectors of length 3 (spec §07)",
            ));
        }
    }
    let kind = if crate::complex::has_complex(&a, &b) {
        ElemKind::Complex
    } else if a.elem == ElemKind::Real || b.elem == ElemKind::Real {
        ElemKind::Real
    } else {
        ElemKind::Int
    };
    let a = e.convert(&a, kind);
    let b = e.convert(&b, kind);
    let i = [1, 2, 0].map(|n| e.int_value_const(n));
    let i = e.vector(&i);
    let j = [2, 0, 1].map(|n| e.int_value_const(n));
    let j = e.vector(&j);
    let a_i = e.gather(&a, &i, 0);
    let a_j = e.gather(&a, &j, 0);
    let b_i = e.gather(&b, &i, 0);
    let b_j = e.gather(&b, &j, 0);
    let left = e.mul(&a_i, &b_j);
    let right = e.mul(&a_j, &b_i);
    Ok(e.sub(&left, &right))
}

/// Extract a fixed offset diagonal from the trailing matrix axes.
fn lower_diag(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let (a, k) = match args {
        [a, k] => {
            let offset = match e.node(*k) {
                Node::Lit(Scalar::Int(k)) => *k,
                _ => {
                    let value = e.lower_node(*k)?;
                    match e.fixed_scalar_at(&value, 0) {
                        Some(Scalar::Int(k)) => k,
                        _ => {
                            return Err(EmitError::at(
                                id,
                                "`diag`: the offset must be a fixed integer",
                            ));
                        }
                    }
                }
            };
            (*a, offset)
        }
        _ => {
            return Err(EmitError::at(id, "`diag` expects a matrix and an offset"));
        }
    };
    let a = e.lower_node(a)?;
    let (rows, cols) = matrix_dims(id, &e.cell_ty(&a), "diag")?;
    require_inexact_matrix(id, &a, "diag")?;
    if rows == cols && k == 0 {
        return Ok(e.diag(&a));
    }
    let (row, col) = if k < 0 {
        (rows.min(k.unsigned_abs()), 0)
    } else {
        (0, cols.min(k.unsigned_abs()))
    };
    let length = (rows - row).min(cols - col);
    let MlirTy::Ranked(dims) = &a.ty else {
        unreachable!()
    };
    let mut end = dims
        .iter()
        .copied()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| EmitError::at(id, "`diag` requires fixed batch dimensions"))?;
    let mut start = vec![0; end.len()];
    let axis = end.len() - 2;
    start[axis..].copy_from_slice(&[row, col]);
    end[axis..].copy_from_slice(&[row + length, col + length]);
    let square = e.slice(&a, &start, &end, &vec![1; end.len()]);
    Ok(e.diag(&square))
}

fn lower_diagmat(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [arg] = args_exact(id, args)?;
    let x = e.lower_node(arg)?;
    let n = match e.cell_ty(&x) {
        MlirTy::Ranked(dims) if matches!(dims.as_slice(), [Some(_)]) => dims[0].unwrap(),
        _ => {
            return Err(EmitError::at(
                id,
                "diagmat requires a statically sized vector",
            ));
        }
    };
    let column = e.reshape_cell(&x, MlirTy::Ranked(vec![Some(n), Some(1)]));
    let zero = e.int_value_const(0);
    let zero = e.convert(&zero, x.elem);
    let zero = e.fill_cell(&zero, MlirTy::Ranked(vec![Some(n), Some(n)]));
    let (entries, zero) = e.broadcast_pair(&column, &zero);
    let batch = e.batch_rank(&entries);
    let rows = e.axis_indices(&entries, batch);
    let cols = e.axis_indices(&entries, batch + 1);
    let diagonal = e.compare("EQ", &rows, &cols);
    // Multiplication by an identity matrix would leak nonfinite entries off-diagonal.
    Ok(e.select(&diagonal, &entries, &zero))
}

/// §07 `trace(A)` — $\mathrm{tr}(\mathbf{A})$ over "square matrices", the sum
/// of [`Emitter::diag`]'s extraction.
fn lower_trace(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [a_id] = args_exact(id, args)?;
    let a = e.lower_node(a_id)?;
    square_dim(id, &e.cell_ty(&a), "trace")?;
    require_inexact_matrix(id, &a, "trace")?;
    let d = e.diag(&a);
    Ok(e.reduce_sum(&d))
}

/// §07 `self_outer(x)` — "$\mathbf{x} \cdot \mathbf{x}^\dagger$ (outer
/// product)", domain "vectors". One [`Emitter::outer_product`] of the operand
/// against itself, giving `[n, n]`.
///
/// Orientation is not read: §07 gives the entry ONE domain ("vectors") and one
/// result, and §03 makes a transposed vector the same tensor, so both spellings
/// lower to the same square matrix.
fn lower_self_outer(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [x_id] = args_exact(id, args)?;
    let x = e.lower_node(x_id)?;
    match e.cell_ty(&x) {
        MlirTy::Ranked(d) if d.len() == 1 => {}
        other => {
            return Err(EmitError::at(
                id,
                format!(
                    "`self_outer`: §07 \"Linear algebra\" gives it the domain \"vectors\", so a \
                     rank-1 operand is required, got {other:?}"
                ),
            ));
        }
    }
    let conjugate = crate::complex::conjugate(e, &x);
    Ok(e.outer_product(&x, &conjugate))
}

/// Which §07 Gram matrix a head builds.
#[derive(Clone, Copy)]
enum Gram {
    /// `row_gram(A)` — $\mathbf{A} \mathbf{A}^\dagger$, `[m, n] -> [m, m]`.
    Row,
    /// `col_gram(A)` — $\mathbf{A}^\dagger \mathbf{A}$, `[m, n] -> [n, n]`.
    Col,
}

/// §07 `row_gram(A)` / `col_gram(A)`, domain "matrices" — one
/// [`Emitter::transpose`] and one [`Emitter::matmat`]. Kind-polymorphic: the
/// product runs through `Emitter::dot_contract`, which widens to the operands'
/// common kind, so an integer matrix keeps an integer Gram.
fn lower_gram(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    which: Gram,
) -> Result<Value, EmitError> {
    let head = match which {
        Gram::Row => "row_gram",
        Gram::Col => "col_gram",
    };
    let [a_id] = args_exact(id, args)?;
    let a = e.lower_node(a_id)?;
    matrix_dims(id, &e.cell_ty(&a), head)?;
    Ok(match which {
        Gram::Row => row_gram(e, &a),
        Gram::Col => {
            let adjoint = adjoint_matrix(e, &a);
            e.matmat(&adjoint, &a)
        }
    })
}

/// §07 row Gram of a matrix cell, preserving any independent batch prefix.
pub(crate) fn row_gram(e: &mut Emitter, matrix: &Value) -> Value {
    let adjoint = adjoint_matrix(e, matrix);
    e.matmat(matrix, &adjoint)
}

pub(crate) fn adjoint_matrix(e: &mut Emitter, matrix: &Value) -> Value {
    let axes = e.axes_of(matrix);
    let mut permutation: Vec<_> = (0..axes.batch as u64 + 2).collect();
    permutation.swap(axes.batch, axes.batch + 1);
    let transposed = e.transpose(matrix, &permutation);
    let transposed = e.axes_view(&transposed, axes);
    crate::complex::conjugate(e, &transposed)
}

/// §07 `quadform(A, x)` — "$\mathbf{x}^\dagger \mathbf{A} \mathbf{x}$", domain
/// "square `A`, vector `x`". Associated as $\mathbf{x}^\dagger(\mathbf{A}
/// \mathbf{x})$: one [`Emitter::matvec`] then one [`Emitter::inner_product`],
/// which is two `dot_general`s rather than the three a left-to-right
/// association would need, and gives §07's scalar result.
fn lower_quadform(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [a_id, x_id] = args_exact(id, args)?;
    let a = e.lower_node(a_id)?;
    let x = e.lower_node(x_id)?;
    let n = square_dim(id, &e.cell_ty(&a), "quadform")?;
    let len = match e.cell_ty(&x) {
        MlirTy::Ranked(d) if d.len() == 1 => d[0],
        other => {
            return Err(EmitError::at(
                id,
                format!(
                    "`quadform`: §07 gives `x` the domain \"vector\", so a rank-1 operand is \
                     required, got {other:?}"
                ),
            ));
        }
    };
    if len != Some(n) {
        return Err(EmitError::at(
            id,
            format!("`quadform`: `x` must have length {n} to match the {n}x{n} `A`, got {len:?}"),
        ));
    }
    let ax = e.matvec(&a, &x);
    let conjugate = crate::complex::conjugate(e, &x);
    Ok(e.inner_product(&conjugate, &ax))
}

/// Which matrix a §07 stack constructor builds out of its argument's vectors.
#[derive(Clone, Copy)]
enum Stack {
    /// `rowstack(vs)` — "a matrix whose rows are the vectors in `vs`".
    Rows,
    /// `colstack(vs)` — "a matrix whose columns are the vectors in `vs`".
    Cols,
}

fn lower_array(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [data, size, order] = args_exact(id, args)?;
    let nested = matches!(e.type_of(data), Some(Type::Array { elem, shape })
        if shape.len() == 1 && matches!(elem.as_ref(), Type::Array { .. }));
    let data = e.lower_node(data)?;
    let size = e.lower_node(size)?;
    let order = e.lower_node(order)?;
    let size = e
        .constant_integer_vector(&size)
        .ok_or_else(|| EmitError::at(id, "array size must be fixed integers"))?;
    let order = e
        .constant_integer_vector(&order)
        .ok_or_else(|| EmitError::at(id, "array dimorder must be fixed integers"))?;
    let mut sorted = order.clone();
    sorted.sort_unstable();
    if size.is_empty()
        || size.iter().any(|&n| n <= 0)
        || sorted != (1..=size.len() as i64).collect::<Vec<_>>()
    {
        return Err(EmitError::at(
            id,
            "array requires positive sizes and a permutation of its axes",
        ));
    }
    let count = size.iter().try_fold(1_u64, |n, &d| n.checked_mul(d as u64));
    // Only the vector axis is reshaped. An element can itself be an array.
    let input = e.cell_ty(&data);
    let cell = match &input {
        MlirTy::Ranked(dims)
            if count.is_some() && dims.first() == Some(&count) && (dims.len() == 1 || nested) =>
        {
            &dims[1..]
        }
        _ => {
            return Err(EmitError::at(
                id,
                "array data length must equal the product of its sizes",
            ));
        }
    };
    let shape = order
        .iter()
        .map(|&axis| Some(size[axis as usize - 1] as u64))
        .chain(cell.iter().copied())
        .collect();
    let reshaped = e.reshape_cell(&data, MlirTy::Ranked(shape));
    let batch = e.batch_rank(&data);
    let mut permutation: Vec<u64> = (0..(batch + order.len() + cell.len()) as u64).collect();
    for (position, &axis) in order.iter().enumerate() {
        permutation[batch + axis as usize - 1] = (batch + position) as u64;
    }
    if permutation.iter().copied().eq(0..permutation.len() as u64) {
        return Ok(reshaped);
    }
    let permuted = e.transpose(&reshaped, &permutation);
    Ok(e.axes_view(&permuted, e.axes_of(&reshaped)))
}

/// Lower §07 "Array and table operations"'s `rowstack(vs)` / `colstack(vs)`,
/// whose argument is "a vector of vectors, all of the same length".
///
/// **`rowstack` preserves the physical layout.** §03
/// "Arrays" keeps a vector-of-vectors distinct from a matrix — "Vectors of
/// vectors are not interpreted as matrices implicitly, but can be turned into
/// matrices explicitly using `rowstack` or `colstack`" — but the distinction is
/// type-level only here, exactly as a transposed vector's is in
/// [`lower_transpose`]: `crate::types::mlir_type_of` FLATTENS a nested `Array`
/// element chain into one tensor shape, so `vs` has already lowered to the
/// `[n, m]` tensor whose row `i` is `vs[i]`. The outer axis leads in both
/// producers — `Emitter::vector` concatenates along dim 0, and
/// `types::flatten_elem` appends the inner dims after the outer for an ABI
/// input — so §07's row order is already the one emitted. A no-copy semantic
/// view establishes one matrix cell when the operand retains nested vector
/// layers; its identity reshape is removed by backend canonicalization.
///
/// **`colstack` is that matrix transposed**, one `stablehlo.transpose … dims =
/// [1, 0]`. §07's own worked example is the check: `colstack([[1, 2, 3], [4, 5,
/// 6]])` is the 3x2 matrix `[[1, 4], [2, 5], [3, 6]]`, which is `rowstack`'s
/// 2x3 `[[1, 2, 3], [4, 5, 6]]` with its axes swapped.
///
/// A non-rank-2 operand refuses: rank 1 is a vector of SCALARS and rank 3 a
/// vector of matrices, neither of which is §07's "vector of vectors". A RAGGED
/// container refuses one level down, in [`lower_vector`] — inference types
/// `[[1.0, 2.0], [3.0]]` as an array of `%any` rather than reporting it, so the
/// emitter is the first layer to see it, and `lower_vector`'s
/// identical-`MlirTy` check is where it is caught.
///
/// A MATRIX argument refuses too, and that check cannot be the one above: §03's
/// "Vectors of vectors are not interpreted as matrices implicitly" has a converse
/// — a matrix standing in for a vector of vectors is equally unsanctioned — but
/// the two have the SAME lowered tensor, so only the inferred type can tell them
/// apart ([`require_vector_container`]).
///
/// ORIENTATION: a container whose elements are uniformly TRANSPOSED vectors is
/// accepted. This is a CHOICE, not a settled reading. §03 "Arrays" states the
/// blanket it rests on — "The term vector will represent both non-transposed
/// vectors (one-dimensional arrays) and transposed vectors in the following,
/// unless noted otherwise" — and §07's entry names where the argument's vectors
/// go (rows / columns), which fixes the result whatever their own orientation, so
/// no number depends on the choice. But §03's array definition ("collections of
/// scalar values (real, integer, boolean and complex values) or arrays") does not
/// list transposed vectors, so an array OF transposed vectors is a value type the
/// spec leaves unspecified rather than grants; `infer` types the enclosing
/// `rowstack` `%deferred` rather than accepting it. Refusing, as `addaxes` does,
/// would have been equally defensible; accepting keeps the blanket's plain
/// reading, and `rowstack([transpose(v1), transpose(v2)])` emits the
/// byte-identical module to the plain spelling. A container that MIXES the two
/// refuses ([`require_uniform_orientation`]).
fn lower_stack(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    kind: Stack,
) -> Result<Value, EmitError> {
    let head = match kind {
        Stack::Rows => "rowstack",
        Stack::Cols => "colstack",
    };
    let [vs_id] = args_exact(id, args)?;
    require_vector_container(e, id, vs_id, head)?;
    require_uniform_orientation(e, id, vs_id, head)?;
    let vs = e.lower_node(vs_id)?;
    if !matches!(e.cell_ty(&vs), MlirTy::Ranked(dims) if dims.len() == 2) {
        return Err(EmitError::at(
            id,
            format!(
                "`{head}` has no lowering for {:?} — §07 \"Array and table operations\" gives it \
                 the domain \"vector of equal-length vectors\", so the argument must lower to a \
                 rank-2 tensor (a rank-1 operand is a vector of scalars, a rank-3 one a vector \
                 of matrices)",
                vs.ty
            ),
        ));
    }
    Ok(match kind {
        Stack::Rows => {
            // Keep the matrix boundary explicit even for folded constants or
            // callable scans whose nested element type remains deferred.
            let batch = e.batch_rank(&vs);
            e.axes_view(
                &vs,
                Axes {
                    batch,
                    layers: vec![2],
                },
            )
        }
        Stack::Cols => {
            let batch = e.batch_rank(&vs);
            let perm: Vec<_> = (0..batch as u64)
                .chain([batch as u64 + 1, batch as u64])
                .collect();
            let transposed = e.transpose(&vs, &perm);
            if batch == 0 {
                transposed
            } else {
                let identity: Vec<_> = (0..(batch + 2) as u64).collect();
                e.expand_axes(
                    &transposed,
                    &identity,
                    transposed.ty.clone(),
                    Axes {
                        batch,
                        layers: vec![2],
                    },
                )
            }
        }
    })
}

/// Refuse a `rowstack`/`colstack` argument that is a MATRIX (or any rank-2+
/// array) rather than §07's "vector of equal-length vectors".
///
/// The rank-2 check in [`lower_stack`] is on the LOWERED tensor, which cannot see
/// the difference: `types::mlir_type_of` flattens a nested element chain, so a
/// `[2]`-of-`[2]` container and a `[2, 2]` matrix are both `tensor<2x2xf32>`. That
/// is exactly what makes `rowstack` a no-op for a real container — and exactly
/// what would make `rowstack(matrix)` a silent identity and `colstack(matrix)` a
/// silent transpose of an operand §07 gives the constructor no meaning for. §03
/// "Arrays" states the direction the spec does not sanction — "Vectors of vectors
/// are not interpreted as matrices implicitly, but can be turned into matrices
/// explicitly using `rowstack` or `colstack`" — and the converse is no more
/// granted than the stated one.
///
/// Decided on the INFERRED type, the only layer that still distinguishes them,
/// and `infer` independently agrees: `rowstack_type` (`crates/infer/src/ops.rs`)
/// matches only a rank-1 array whose element is itself an array, so `rowstack(A)`
/// on a matrix `A` is already `%deferred`.
///
/// Refuses ONLY a provably rank-2-or-higher `Array`. Everything else falls
/// through to the checks that own it:
/// - an outer `TVector` — a transposed container, rank-1, accepted (see
///   [`lower_stack`]'s orientation note);
/// - a rank-1 `Array` of scalars — [`lower_stack`]'s lowered-rank refusal;
/// - a rank-1 `Array` of `%any` (what inference gives a RAGGED or
///   MIXED-orientation container) — [`lower_vector`]'s ragged refusal or
///   [`require_uniform_orientation`];
/// - no inferred type, `%deferred`, `%any` (a freshly synthesized determiniser
///   node) — the lowered-rank check, as before.
fn require_vector_container(
    e: &Emitter,
    id: NodeId,
    vs_id: NodeId,
    head: &str,
) -> Result<(), EmitError> {
    // A use site reaches its binding through one `(%ref self x)` hop, and only
    // the binding's rhs carries the inferred type in that case.
    let ty = e
        .type_of(vs_id)
        .or_else(|| e.type_of(e.resolve_ref_one(vs_id)));
    let Some(Type::Array { shape, .. }) = ty else {
        return Ok(());
    };
    if shape.len() < 2 {
        return Ok(());
    }
    Err(EmitError::at(
        id,
        format!(
            "`{head}`'s argument is a rank-{} array, not a vector of vectors — §07 \"Array and \
             table operations\" gives `{head}` the domain \"vector of equal-length vectors\", and \
             §03 \"Arrays\" says vectors of vectors \"are not interpreted as matrices implicitly, \
             but can be turned into matrices explicitly using `rowstack` or `colstack`\", so a \
             matrix standing in for the container is not sanctioned either. The two have the same \
             tensor form, so this would otherwise lower silently — an identity for `rowstack`, a \
             transpose for `colstack`. A matrix is already stacked; pass the vectors themselves",
            shape.len()
        ),
    ))
}

/// Refuse a `rowstack`/`colstack` container that MIXES orientations — one
/// element a rank-1 `Array` (a column), another a `TVector` (a row).
///
/// §03 "Arrays" makes an array's elements one type ("fixed-size, ordered,
/// n-dimensional collections of scalar values … or arrays"), and a transposed
/// vector is a distinct type from a one-dimensional array, so a mixed container
/// is not a well-typed FlatPPL array at all. Inference agrees without saying so:
/// it types `[v1, transpose(v2)]` as an array of `%any` and the enclosing
/// `rowstack` `%deferred`, so nothing upstream reports it — and both elements
/// lower to the same `tensor<nxf32>`, so [`lower_vector`]'s identical-`MlirTy`
/// check accepts the pair and the stack would lower silently. Same
/// accepts-invalid trap as [`require_same_orientation`]'s, and closed the same
/// way: on the INFERRED types, which is the only layer that can still tell a row
/// from a column.
///
/// Only a literal `vector(...)` container is inspected — that is the one shape
/// whose per-element types are visible here. A container reached any other way
/// (an ABI input, a `partition` result) has a single element type by
/// construction and cannot mix.
fn require_uniform_orientation(
    e: &Emitter,
    id: NodeId,
    vs_id: NodeId,
    head: &str,
) -> Result<(), EmitError> {
    let vs_id = e.resolve_ref_one(vs_id);
    let Node::Call(c) = e.node(vs_id) else {
        return Ok(());
    };
    if !matches!(c.head, CallHead::Builtin(sym) if e.resolve(sym) == "vector") {
        return Ok(());
    }
    let (mut saw_column, mut saw_row) = (false, false);
    for &el in c.args.iter() {
        match arith_shape(e, el) {
            ArithShape::Array(_) => saw_column = true,
            ArithShape::TVector(_) => saw_row = true,
            _ => {}
        }
    }
    if saw_column && saw_row {
        return Err(EmitError::at(
            id,
            format!(
                "`{head}`'s argument mixes vector orientations — a one-dimensional array \
                 (column) and a transposed vector (row) in one container. §03 \"Arrays\" gives \
                 an array a single element type and makes a transposed vector a distinct type \
                 from a one-dimensional array, so this is not a well-typed vector of vectors \
                 even though both lower to the same `tensor<nxf32>`. Transpose the odd element \
                 to match"
            ),
        ));
    }
    Ok(())
}

/// Lower §07 "Array and table operations"'s `addaxes(A, n_leading,
/// n_trailing)`, which "reshapes array `A` by adding `n_leading` singular
/// (size-one) axes before the axes of `A` and `n_trailing` singular axes after
/// them" — one `stablehlo.reshape`, since the element count is unchanged. §07's
/// own worked case is the check: `A` of size `(3, 4, 5)` with `addaxes(A, 2, 3)`
/// gives `(1, 1, 3, 4, 5, 1, 1, 1)`.
///
/// `addaxes(A, 0, 0)` emits nothing — the identity reshape would be noise.
///
/// The counts are read as LITERALS, not off the node's own inferred shape: §07
/// requires them to be "non-negative fixed integers", and a fixed expression is
/// already folded by the time the emitter runs (`addaxes(v, 1 + 1, 0)`
/// determinizes to `addaxes(v, 2, 0)`), so the literal path is both the exact
/// spec rule and self-contained — it does not depend on inference having
/// resolved the result shape, and it cannot silently disagree with it.
///
/// Refuses a TRANSPOSED-vector `A`: §07's domain column for this entry is
/// "array", not "vector", so §03's "the term vector will represent both …"
/// blanket does not widen it — and here the widening would change the answer
/// rather than merely permit a spelling. A row's tensor form is `[n]`, not
/// `[1, n]` (`crate::types::mlir_type_of` maps a `TVector{n}` and a rank-1
/// `Array[n]` to the same `tensor<nxf32>`), so `addaxes(transpose(v), 0, 1)`
/// would emit `[n, 1]` — a COLUMN — while the operand already reads as a row.
///
/// Refuses a dynamically-shaped or non-ranked `A` too, as [`lower_fill`] does
/// and for the same reason: `stablehlo.reshape`'s result shape is static text.
fn lower_addaxes(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [a_id, nl_id, nt_id] = args_exact(id, args)?;
    let n_leading = axis_count(e, id, nl_id, "n_leading")?;
    let n_trailing = axis_count(e, id, nt_id, "n_trailing")?;
    if matches!(e.type_of(a_id), Some(Type::TVector { .. })) {
        return Err(EmitError::at(
            id,
            "addaxes: `A` is a transposed vector — §07 \"Array and table operations\" gives \
             `addaxes` the domain \"array, non-negative integer, non-negative integer\", and a \
             row's tensor form is `[n]`, so adding a trailing axis would produce a column \
             `[n, 1]` rather than the row the operand already reads as. Transpose it first",
        ));
    }
    let a = e.lower_node(a_id)?;
    let a = e.typed_axes(a_id, a);
    let dims = match &a.ty {
        MlirTy::Ranked(dims) if dims.iter().all(Option::is_some) => dims.clone(),
        other => {
            return Err(EmitError::at(
                id,
                format!("addaxes: `A` must be a statically-shaped array, got {other:?}"),
            ));
        }
    };
    if n_leading == 0 && n_trailing == 0 {
        return Ok(a);
    }
    let batch = e.batch_rank(&a);
    // Only the outer array owns the added axes. An array of vectors keeps
    // each vector's axes inside its element, after the new trailing axes.
    let mut axes = e.axes_of(&a);
    let outer = axes.layers.first().copied().unwrap_or(dims.len() - batch);
    let mut out = dims[..batch].to_vec();
    out.resize(out.len() + n_leading, Some(1));
    out.extend_from_slice(&dims[batch..batch + outer]);
    out.resize(out.len() + n_trailing, Some(1));
    out.extend_from_slice(&dims[batch + outer..]);
    if let Some(rank) = axes.layers.first_mut() {
        *rank += n_leading + n_trailing;
    }
    let result = e.reshape(&a, MlirTy::Ranked(out));
    Ok(e.axes_view(&result, axes))
}

/// One of `addaxes`' two axis counts, which §07 requires to be a "non-negative
/// fixed integer". Anything else refuses rather than being guessed — see
/// [`lower_addaxes`] for why the literal is the right source.
///
/// ONE message for both defects, because surface FlatPPL spells a negative count
/// as `neg(1)` rather than a negative literal: `addaxes(v, -1, 0)` reaches here
/// as a call, not a `Lit`, so a separate negative-literal arm would be a wording
/// no input can produce.
fn axis_count(e: &Emitter, id: NodeId, n_id: NodeId, which: &str) -> Result<usize, EmitError> {
    match e.node(e.resolve_ref_one(n_id)) {
        Node::Lit(Scalar::Int(n)) if *n >= 0 => Ok(*n as usize),
        _ => Err(EmitError::at(
            id,
            format!(
                "addaxes: `{which}` must be a non-negative fixed integer literal (§07 \"Array and \
                 table operations\"); a fixed arithmetic expression is folded before the emitter \
                 runs, so anything left here has no compile-time axis count"
            ),
        )),
    }
}

/// Which transposed-vector product [`lower_vector_product`] emits.
#[derive(Clone, Copy)]
enum VectorProduct {
    /// `transpose(a) * b` → scalar.
    Inner,
    /// `a * transpose(b)` → matrix.
    Outer,
    /// `transpose(a) * m` → row vector.
    RowMatrix,
}

/// Lower one of §07's two transposed-vector products. Both operands are rank-1
/// tensors (§03 makes the transposed vector a distinct type, not a distinct
/// tensor shape), so the ORIENTATION comes from the inferred types
/// [`classify_bare_mul`] already read — never from the lowered values, which
/// cannot tell a row from a column.
///
/// The inner product's lengths must agree; a mismatch refuses here rather than
/// reaching [`Emitter::inner_product`]'s panic. `infer`'s `mul_type` already
/// makes a statically-unequal pair `Type::Failed` ("inner product: vector lengths
/// disagree"), so the determiniser refuses first — this is the defensive second
/// line, matching [`lower_matrix_product`]'s own inner-dimension check. The outer
/// product needs no length agreement at all: `[n] × [m] → [n, m]` for any n, m.
///
/// [`VectorProduct::RowMatrix`] (`row[k] · [k, n] → row[n]`) is the third
/// orientation, and it runs ahead of the MERGED spec: §07's `mul` row lists
/// `matrix-vector` and no `vector-matrix` as of design `9e35262`, which is why the
/// preceding wave refused it. **flatppl-design#77 (pending owner review)** adds
/// `transposed-vector–matrix` to the row and states the result directly: "the
/// product of a transposed vector and a matrix is a transposed vector" — so a row,
/// not a single-row matrix, which is why the result type is `TVector{n}` and not a
/// `[1, n]` array. The maths agrees and would have forced it anyway:
/// `(1×k)(k×n) = 1×n`.
///
/// The MIRROR case, `matrix * row`, stays refused and is NOT the same omission:
/// `[m,k] · row[k]` does not conform for any `m, k` except the degenerate `k = 1`,
/// so there is no product to admit, and #77 does not add one.
fn lower_vector_product(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    kind: VectorProduct,
) -> Result<Value, EmitError> {
    let [a, b] = args_exact(id, args)?;
    let a = e.lower_node(a)?;
    let b = e.lower_node(b)?;
    let a_ty = e.cell_ty(&a);
    let b_ty = e.cell_ty(&b);
    let rank1 = |ty: &MlirTy| matches!(ty, MlirTy::Ranked(d) if d.len() == 1);
    // The row–matrix case takes a rank-2 rhs; the two vector products take rank 1
    // on both sides.
    let want_rank2_rhs = matches!(kind, VectorProduct::RowMatrix);
    let rhs_ok = |ty: &MlirTy| matches!(ty, MlirTy::Ranked(d) if d.len() == if want_rank2_rhs { 2 } else { 1 });
    if !rank1(&a_ty) || !rhs_ok(&b_ty) {
        return Err(EmitError::at(
            id,
            format!(
                "transposed-vector product needs a rank-1 lhs and a rank-{} rhs, got {:?} \
                 against {:?}",
                if want_rank2_rhs { 2 } else { 1 },
                a.ty,
                b.ty
            ),
        ));
    }
    match kind {
        VectorProduct::Inner => {
            let (MlirTy::Ranked(da), MlirTy::Ranked(db)) = (&a_ty, &b_ty) else {
                unreachable!("rank-1 checked above");
            };
            if matches!((da[0], db[0]), (Some(m), Some(n)) if m != n) {
                return Err(EmitError::at(
                    id,
                    format!(
                        "inner product operand lengths disagree: {:?} against {:?} — \
                         `transpose(a) * b` contracts the two vectors, so they must be the \
                         same length",
                        a.ty, b.ty
                    ),
                ));
            }
            Ok(e.inner_product(&a, &b))
        }
        VectorProduct::Outer => Ok(e.outer_product(&a, &b)),
        VectorProduct::RowMatrix => {
            let (MlirTy::Ranked(da), MlirTy::Ranked(db)) = (&a_ty, &b_ty) else {
                unreachable!("ranks checked above");
            };
            // The row's length pairs with the matrix's LEADING axis.
            if matches!((da[0], db[0]), (Some(k1), Some(k2)) if k1 != k2) {
                return Err(EmitError::at(
                    id,
                    format!(
                        "row-vector–matrix product inner dimensions disagree: {:?} against \
                         {:?} — `transpose(a) * m` contracts the row against the matrix's \
                         leading axis",
                        a.ty, b.ty
                    ),
                ));
            }
            Ok(e.row_matrix_product(&a, &b))
        }
    }
}

/// What a bare `add`/`sub`/`divide`/`pow` operand's inferred type says about its
/// §07 arithmetic shape. [`ArithShape::Unknown`] is the permissive class: it
/// covers `%deferred`, `%any`, an absent type (a freshly synthesized determiniser
/// node before re-inference) and every non-arithmetic type, so the guard below
/// refuses only a shape pair it can PROVE is outside the domain.
enum ArithShape {
    Scalar,
    /// A flat axis list, nested element chains flattened as
    /// `crate::types::mlir_type_of` flattens them. `None` is a
    /// dynamic axis, which matches any extent.
    Array(Vec<Option<u32>>),
    /// A transposed (row) vector — §03 keeps it distinct from a rank-1 `Array`,
    /// so the two are never "the same shape".
    TVector(Vec<Option<u32>>),
    Unknown,
}

impl ArithShape {
    fn is_array(&self) -> bool {
        matches!(self, ArithShape::Array(_) | ArithShape::TVector(_))
    }

    /// The pair is PROVABLY not the same shape. A dynamic axis against anything
    /// is not a proof, so it passes; only a statically-unequal extent, a rank
    /// difference, an array-against-scalar mix, or an `Array`/`TVector`
    /// transposition mismatch counts.
    fn differs_from(&self, other: &ArithShape) -> bool {
        use ArithShape::*;
        match (self, other) {
            (Unknown, _) | (_, Unknown) => false,
            (Scalar, Scalar) => false,
            (Scalar, _) | (_, Scalar) => true,
            // A column vector against a row vector.
            (Array(_), TVector(_)) | (TVector(_), Array(_)) => true,
            (Array(a), Array(b)) | (TVector(a), TVector(b)) => {
                a.len() != b.len()
                    || a.iter()
                        .zip(b.iter())
                        .any(|(x, y)| matches!((x, y), (Some(m), Some(n)) if m != n))
            }
        }
    }
}

/// Classify `id`'s inferred type for the bare-arithmetic domain guard.
fn arith_shape(e: &Emitter, id: NodeId) -> ArithShape {
    /// The axes an `Array`/`TVector` element chain contributes, or `None` for a
    /// scalar leaf.
    fn axes(ty: &Type) -> Option<Vec<Option<u32>>> {
        let dim = |d: &flatppl_core::Dim| match d {
            flatppl_core::Dim::Static(n) => Some(*n),
            flatppl_core::Dim::Dynamic => None,
        };
        match ty {
            Type::Array { shape, elem } => {
                let mut v: Vec<Option<u32>> = shape.iter().map(dim).collect();
                v.extend(axes(elem).unwrap_or_default());
                Some(v)
            }
            Type::TVector { len, elem } => {
                let mut v = vec![dim(len)];
                v.extend(axes(elem).unwrap_or_default());
                Some(v)
            }
            _ => None,
        }
    }
    match e.type_of(id) {
        Some(Type::Scalar(_)) => ArithShape::Scalar,
        Some(ty @ Type::Array { .. }) => ArithShape::Array(axes(ty).unwrap_or_default()),
        Some(ty @ Type::TVector { .. }) => ArithShape::TVector(axes(ty).unwrap_or_default()),
        _ => ArithShape::Unknown,
    }
}

/// Lower a bare `add`/`sub`/`divide`/`pow` — the surface `+`, `-`, `/`, `^` —
/// refusing an operand pair outside the §07 "Operator-equivalent functions"
/// domain for that head:
///
/// - `add`/`sub`: "scalars or arrays of same shape (real or complex)". A scalar
///   against an array is OUTSIDE it, so `scalar + vector` refuses; two arrays of
///   the same shape are vector addition and stay legal.
/// - `divide`: "scalars, array-scalar, transposed-vector–scalar (real or complex)"
///   (flatppl-design#77, pending owner review; it supersedes the narrower row #75
///   introduced). §05 "No implicit operator broadcasting" states the same
///   constraint directly — "`/` requires a scalar divisor, and `^` is
///   scalar-only" — so the DIVISOR is the whole discriminator: a dividend of ANY
///   rank over a scalar divisor is scalar multiplication by the reciprocal, sound,
///   and lowers as the ordinary scalar-broadcast divide. `array` is §03's
///   rank-agnostic n-dimensional term, and `transposed-vector–scalar` names the
///   row-vector dividend outright. `scalar / vector` is NOT in the domain, and
///   neither is `array / array`; an elementwise reciprocal is `./`'s job.
/// - `pow`: "scalars (real or complex)". Any array operand refuses.
///
/// `neg` needs no guard: its domain is "scalars or arrays", so elementwise
/// negation of an array is already sound.
///
/// Reached ONLY from `Emitter::lower_node`'s dispatch, never from
/// `Emitter::lower_broadcast` — the dotted spellings (`.+`, `.-`, `./`, `.^`)
/// arrive as `broadcast(add, …)` etc. and re-enter [`lower_builtin`] directly, so
/// they keep broadcasting. Same discriminator as [`lower_bare_mul`]'s.
///
/// Classifying on the INFERRED types (not the lowered shapes) is what keeps the
/// determiniser's synthesized arithmetic lowering: a node it built fresh has no
/// type yet, and a `%local` inside a `functionof` monomorphised under `broadcast`
/// is typed scalar even though its bound value is rank-1.
pub(crate) fn lower_bare_arith<'m>(
    e: &mut Emitter<'m>,
    id: NodeId,
    head: &str,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    type BinOp<'m> = fn(&mut Emitter<'m>, &Value, &Value) -> Value;
    let (op, surface, dotted): (BinOp<'m>, &str, &str) = match head {
        "add" => (Emitter::add, "+", ".+"),
        "sub" => (Emitter::sub, "-", ".-"),
        "divide" => (Emitter::div, "/", "./"),
        "pow" => (Emitter::pow, "^", ".^"),
        other => {
            return Err(EmitError::at(
                id,
                format!("not a bare arithmetic head '{other}'"),
            ));
        }
    };
    // Wrong arity: let `binary`'s `args_exact` produce the arity message.
    let Ok([a, b]) = <[NodeId; 2]>::try_from(args) else {
        return binary(e, id, args, op);
    };
    if head == "sub"
        && let Some(result) = e.lower_signed_rectangle_difference(id, a, b)
    {
        return result;
    }
    if head == "add"
        && let Some(result) = crate::arrays::point_sum(e, id)
    {
        return result;
    }
    if head == "sub"
        && e.sufficient_statistics
        && let Some(score) = crate::registry::relative_score(e, a, b)?
    {
        return Ok(score);
    }
    let (sa, sb) = (arith_shape(e, a), arith_shape(e, b));
    let shape = |n: NodeId| match e.type_of(n) {
        Some(t) => format!("{t:?}"),
        None => "unknown".to_string(),
    };
    let refuse = |domain: &str| {
        Err(EmitError::at(
            id,
            format!(
                "`{surface}` has no meaning for these operand shapes: {} against {} — §07 \
                 \"Operator-equivalent functions\" gives `{head}` the domain {domain}. Write \
                 `{dotted}` for the elementwise form (`broadcast({head}, …)`), which broadcasts \
                 a scalar against an array",
                shape(a),
                shape(b)
            ),
        ))
    };
    // The domain named in the refusal a USER sees. It must track the row the guard
    // actually enforces: quoting the narrower pre-#77 row told anyone hitting the
    // divisor refusal that a dividend shape the engine accepts was out of bounds.
    const DIVIDE_DOMAIN: &str = "\"scalars, array-scalar, transposed-vector–scalar\"";
    match head {
        "pow" if sa.is_array() || sb.is_array() => refuse("\"scalars\""),
        // A known-array DIVISOR is proof enough on its own, whatever the dividend
        // is: it rules out `scalar / vector` and `vector / vector` together.
        "divide" if sb.is_array() => refuse(DIVIDE_DOMAIN),
        // Any-rank dividend over a scalar divisor lowers. The DIVISOR is the whole
        // discriminator: §05 "No implicit operator broadcasting" constrains only it
        // ("`/` requires a scalar divisor", unchanged by #77), and `v / s` is scalar
        // multiplication by the reciprocal, which is sound at every rank.
        //
        // Ahead of the MERGED spec row for rank 3 and above: §07's row enumerates
        // `vector-scalar` and `matrix-scalar` and stops (design `9e35262`), which is
        // why the preceding wave refused a rank-3 dividend. **flatppl-design#77
        // (pending owner review)** rewrites the row as "scalars, array-scalar,
        // transposed-vector–scalar", where `array` is §03's rank-agnostic
        // n-dimensional term — so every rank is admitted, and the transposed-vector
        // dividend is now named OUTRIGHT rather than resting on §03's "the term
        // vector will represent both" blanket, which is what the F6 fix argued from.
        // Nothing further is needed here: every dividend shape falls through, so the
        // only `divide` refusal left is the array-divisor one above.
        "add" | "sub" if sa.differs_from(&sb) => refuse("\"scalars or arrays of same shape\""),
        _ => binary(e, id, args, op),
    }
}

/// Lower a bare `mul` [`classify_bare_mul`] called a matrix product: matrix·
/// vector via [`Emitter::matvec`], matrix·matrix via [`Emitter::matmat`], both
/// one `stablehlo.dot_general`. The operand RANKS and the inner dimensions are
/// re-checked HERE so a disagreement refuses; the emitter helpers panic on one,
/// and this is the only caller that reaches them from surface `*`.
fn lower_matrix_product(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [a, b] = args_exact(id, args)?;
    if let Some(value) = e.lower_matrix_projection(id, a, b) {
        return Ok(value);
    }
    let a = e.lower_node(a)?;
    let b = e.lower_node(b)?;
    let (MlirTy::Ranked(da), MlirTy::Ranked(db)) = (e.cell_ty(&a), e.cell_ty(&b)) else {
        return Err(EmitError::at(
            id,
            "matrix product needs ranked tensor operands",
        ));
    };
    // The ranks come from the INFERRED types (`classify_bare_mul`) while the dims
    // below come from the LOWERED values; if those two ever disagree, indexing
    // `da[1]`/`db[0]` would panic in the one function whose job is to refuse
    // before the emitter's own assertions are reached. Check rather than index
    // blindly.
    if da.len() != 2 || db.is_empty() || db.len() > 2 {
        return Err(EmitError::at(
            id,
            format!(
                "matrix product operand ranks disagree with their inferred types: \
                 {:?} against {:?} — expected a rank-2 lhs and a rank-1 or rank-2 rhs",
                a.ty, b.ty
            ),
        ));
    }
    // A dynamic inner dim on either side is not a KNOWN disagreement, so it
    // passes: `dot_general` contracts it at run time.
    if matches!((da[1], db[0]), (Some(m), Some(n)) if m != n) {
        return Err(EmitError::at(
            id,
            format!(
                "matrix product inner dimensions disagree: {:?} against {:?} — the lhs's \
                 trailing axis must match the rhs's leading axis",
                a.ty, b.ty
            ),
        ));
    }
    if db.len() == 1 {
        Ok(e.matvec(&a, &b))
    } else {
        Ok(e.matmat(&a, &b))
    }
}

// ---- reductions --------------------------------------------------------------

/// Valid windows, with the kernel reversed only for convolution.
fn lower_convolution(
    e: &mut Emitter,
    id: NodeId,
    head: &str,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [v, kernel] = args_exact(id, args)?;
    let mut v = e.lower_node(v)?;
    let mut kernel = e.lower_node(kernel)?;
    let (MlirTy::Ranked(vcell), MlirTy::Ranked(kcell)) = (e.cell_ty(&v), e.cell_ty(&kernel)) else {
        return Err(EmitError::at(
            id,
            format!("{head} requires statically sized vectors"),
        ));
    };
    let ([Some(n)], [Some(k)]) = (vcell.as_slice(), kcell.as_slice()) else {
        return Err(EmitError::at(
            id,
            format!("{head} requires statically sized vectors"),
        ));
    };
    if k > n {
        return Err(EmitError::at(
            id,
            format!("{head} requires kernel length at most signal length"),
        ));
    }
    if v.elem == ElemKind::Bool {
        v = e.convert(&v, ElemKind::Int);
    }
    if kernel.elem == ElemKind::Bool {
        kernel = e.convert(&kernel, ElemKind::Int);
    }
    let (MlirTy::Ranked(vdims), MlirTy::Ranked(kdims)) = (&v.ty, &kernel.ty) else {
        unreachable!()
    };
    let vdims = vdims
        .iter()
        .copied()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| EmitError::at(id, format!("{head} requires static batch dimensions")))?;
    let kdims = kdims
        .iter()
        .copied()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| EmitError::at(id, format!("{head} requires static batch dimensions")))?;
    let length = n - k + 1;
    if *k == 0 {
        let mut dims = vdims.clone();
        *dims.last_mut().expect("vector") = length;
        let zero = e.constant(0.0, MlirTy::Ranked(dims.into_iter().map(Some).collect()));
        let target = if elem_rank(v.elem) >= elem_rank(kernel.elem) {
            v.elem
        } else {
            kernel.elem
        };
        let zero = e.convert(&zero, target);
        return Ok(e.axes_view(&zero, e.axes_of(&v)));
    }
    if e.target() == crate::Target::Cpu
        && v.elem == ElemKind::Real
        && kernel.elem == ElemKind::Real
        && e.batch_rank(&v) == 0
        && e.batch_rank(&kernel) == 0
        && k.checked_mul(length).is_some_and(|cells| cells <= 4096)
    {
        if head == "conv" {
            kernel = e.reverse(&kernel, &[0]);
        }
        // The native convolution also computes both adjoints without
        // materializing all overlapping windows.
        if *k >= 8 && length >= 8 {
            return Ok(e.valid_correlation(&v, &kernel, *n, *k));
        }
        let windows = (0..*k)
            .map(|i| {
                let mut start = vec![0; vdims.len()];
                let mut end = vdims.clone();
                *start.last_mut().expect("vector") = i;
                *end.last_mut().expect("vector") = i + length;
                e.slice(&v, &start, &end, &vec![1; vdims.len()])
            })
            .collect::<Vec<_>>();
        let matrix = e.vector(&windows);
        return Ok(e.row_matrix_product(&kernel, &matrix));
    }
    let mut sum = None;
    for i in 0..*k {
        let mut start = vec![0; vdims.len()];
        let mut end = vdims.clone();
        *start.last_mut().expect("vector") = i;
        *end.last_mut().expect("vector") = i + length;
        let window = e.slice(&v, &start, &end, &vec![1; vdims.len()]);
        let j = if head == "conv" { k - i - 1 } else { i };
        let mut start = vec![0; kdims.len()];
        let mut end = kdims.clone();
        *start.last_mut().expect("vector") = j;
        *end.last_mut().expect("vector") = j + 1;
        let weight = e.slice(&kernel, &start, &end, &vec![1; kdims.len()]);
        let term = e.mul(&window, &weight);
        sum = Some(match sum {
            Some(s) => e.add(&s, &term),
            None => term,
        });
    }
    Ok(sum.expect("nonempty kernel"))
}

/// Lower `sum` over an array. Over a table §07 "Table reductions" gives a record
/// of per-column sums, which `Emitter::lower_field` lowers one column at a time;
/// only a tensor position reaches the table refusal here.
fn lower_sum(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    if e.sufficient_statistics
        && let [arg] = args
        && let Some(value) = e.reduce_fixed_likelihood(id, *arg)?
    {
        return Ok(value);
    }
    if let [arg] = args
        && matches!(e.type_of(*arg), Some(Type::Table { .. }))
    {
        return Err(crate::norms::table_reduction_in_tensor_position(id));
    }
    unary(e, id, args, Emitter::reduce_sum)
}

// ---- ifelse / inf -----------------------------------------------------------

fn lower_ifelse(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [c, a, b] = args_exact(id, args)?;
    if let Some(choice) = e.lower_likelihood_choice(id, c, a, b) {
        return choice;
    }
    let c = lower_predicate(e, c, "ifelse condition")?;
    e.check_measure_guard(id, &c);
    // The two BRANCHES must share an orientation: selecting between a row and a
    // column is not defined, and neither the `broadcast_pair` below nor
    // `Emitter::select` can see the difference (both are `tensor<nxf32>`).
    require_same_orientation(e, id, a, b)?;
    let a = e.lower_node(a)?;
    let b = e.lower_node(b)?;
    // `Emitter::select` broadcasts the two BRANCHES against each other through
    // `broadcast_pair` (which panics on a pair with no broadcast form), and then
    // broadcasts both against the first ranked shape among {pred, a, b}. So two
    // pairings have to hold, and neither is checked by the infallible helper:
    require_broadcastable(e, id, &a, &b)?;
    require_select_predicate(
        id,
        &Value {
            ty: e.cell_ty(&c),
            ..c.clone()
        },
        &Value {
            ty: e.cell_ty(&a),
            ..a.clone()
        },
        &Value {
            ty: e.cell_ty(&b),
            ..b.clone()
        },
    )?;
    Ok(e.select(&c, &a, &b))
}

/// Refuse a `select` predicate whose shape `Emitter::select` cannot broadcast against
/// its branches.
///
/// `Emitter::select` reconciles the predicate with the branches through
/// `broadcast_pair`, which expands a size-one axis under the identity dimension map and
/// panics on a pair with no broadcast form. So the admissible cases are exactly §04
/// "Broadcasting"'s: "Along each axis, all collections must have the same size or be
/// singular (size one). Size-one array axes are implicitly expanded":
/// - a SCALAR predicate, or SCALAR branches, which broadcast up from rank 0;
/// - a ranked predicate of the branches' rank whose every axis equals the branches'
///   reconciled axis, or is size one on either side.
///
/// The comparison is against the RECONCILED branch shape, since `broadcast_pair` has
/// already expanded a size-one branch axis by the time the predicate pass runs.
///
/// This checks SHAPE only, never orientation: a predicate derived from transposed
/// vectors selecting between plain ones is deliberately admitted. `select` is
/// per-element and the result takes the BRANCHES' orientation (which
/// [`require_same_orientation`] does check), so the mask's orientation has no
/// channel through which to change a selected value or the result type — unlike
/// an elementwise `add` or a `compare`, where both operands feed the result.
fn require_select_predicate(id: NodeId, c: &Value, a: &Value, b: &Value) -> Result<(), EmitError> {
    if matches!(c.ty, MlirTy::Scalar) {
        return Ok(());
    }
    let MlirTy::Ranked(dc) = &c.ty else {
        return Err(EmitError::at(
            id,
            format!("ifelse predicate has no tensor form: {:?}", c.ty),
        ));
    };
    // The shape the branches carry into the predicate pass. `require_broadcastable`
    // has already run on the pair, so a mixed Ranked pair here is compatible.
    let branch_shape = match (&a.ty, &b.ty) {
        (MlirTy::Ranked(da), MlirTy::Ranked(db)) => Some(common_shape(da, db)),
        (MlirTy::Ranked(d), _) | (_, MlirTy::Ranked(d)) => Some(d.clone()),
        _ => None,
    };
    let broadcasts = |target: &[Option<u64>]| {
        dc.len() == target.len()
            && dc.iter().zip(target).all(|(&p, &t)| match (p, t) {
                (Some(m), Some(n)) => m == n || m == 1 || n == 1,
                (None, None) => true,
                _ => false,
            })
    };
    match branch_shape {
        None => Ok(()),
        Some(target) if broadcasts(&target) => Ok(()),
        Some(target) => Err(EmitError::at(
            id,
            format!(
                "ifelse predicate shape {:?} does not match its branches' shape {:?} — a \
                 select predicate must be a scalar or broadcast against the branches: the \
                 same rank, each axis equal or of size one (spec §04 \"Broadcasting\")",
                MlirTy::Ranked(dc.clone()),
                MlirTy::Ranked(target)
            ),
        )),
    }
}

/// The per-axis shape `Emitter::broadcast_pair` reconciles a COMPATIBLE ranked
/// pair to: an axis pair that is equal keeps its size, a size-1 axis takes the
/// other side's, and a doubly dynamic axis stays dynamic. Only meaningful after
/// [`require_broadcastable`] has accepted the pair.
fn common_shape(da: &[Option<u64>], db: &[Option<u64>]) -> Vec<Option<u64>> {
    da.iter()
        .zip(db.iter())
        .map(|(&x, &y)| match (x, y) {
            (Some(1), other) => other,
            (other, Some(1)) => other,
            (Some(m), _) => Some(m),
            (None, other) => other,
        })
        .collect()
}

/// Every §07 head whose Domains cell is a COLLECTION — arrays, vectors, matrices or
/// tables, never a scalar — with the §07 table it lives in and that cell as §07 writes
/// it. §04 applies a broadcast head to each ELEMENT, so a handler must lower collection
/// cells or refuse rather than discard the wrapper, which is what `sum.(v)` once did.
///
/// SCOPE: the six §07 tables swept are Reductions, Boolean reductions, Cumulative
/// operations, Norms and normalization, Linear algebra, and Array and table operations. A
/// head outside all six still falls through to [`lower_builtin`], so "no wrapper is
/// discarded" is a claim about these tables, not about every conceivable head.
///
/// Convolution and array generation also have collection-domain arguments. They belong
/// here so scalar-cell broadcasts cannot silently discard their domain.
///
/// A LOCAL copy of `flatppl_infer`'s table of the same name. This crate takes
/// `flatppl-infer` as a dev-dependency only — the emitter reads determinized FlatPIR and
/// does not otherwise depend on inference — so the two lists are kept honest by
/// [`collection_domain_sync_tests::the_head_table_matches_infers`] at the foot of this
/// file, which fails on any head, section or domain cell that drifts. Duplicating the
/// list beats making the emitter depend on inference in order to refuse.
pub(crate) const COLLECTION_DOMAIN_HEADS: &[(&str, &str, &str)] = &[
    ("conv", "Convolution", "vector, vector"),
    ("crosscorr", "Convolution", "vector, vector"),
    ("sum", "Reductions", "real/complex arrays"),
    ("mean", "Reductions", "real/complex arrays"),
    ("var", "Reductions", "real arrays"),
    ("std", "Reductions", "real arrays"),
    ("prod", "Reductions", "real/complex arrays"),
    ("maximum", "Reductions", "real arrays"),
    ("minimum", "Reductions", "real arrays"),
    ("median", "Reductions", "real arrays"),
    ("quantile", "Reductions", "real arrays, `interval(0, 1)`"),
    ("lengthof", "Reductions", "vectors, tables"),
    (
        "array",
        "Array and table generation",
        "vector, integer vector, integer vector",
    ),
    ("sizeof", "Reductions", "vectors, arrays"),
    ("indicesof", "Reductions", "vectors, arrays, tables"),
    ("indicesof0", "Reductions", "vectors, arrays, tables"),
    ("lany", "Boolean reductions", "boolean arrays"),
    ("lall", "Boolean reductions", "boolean arrays"),
    ("cumsum", "Cumulative operations", "vectors"),
    ("cumprod", "Cumulative operations", "vectors"),
    ("cummax", "Cumulative operations", "real vectors"),
    ("cummin", "Cumulative operations", "real vectors"),
    ("l1norm", "Norms and normalization", "real/complex vectors"),
    ("l2norm", "Norms and normalization", "real/complex vectors"),
    (
        "linfnorm",
        "Norms and normalization",
        "real/complex vectors",
    ),
    ("l1unit", "Norms and normalization", "real/complex vectors"),
    ("l2unit", "Norms and normalization", "real/complex vectors"),
    ("logsumexp", "Norms and normalization", "real vectors"),
    ("softmax", "Norms and normalization", "real vectors"),
    ("logsoftmax", "Norms and normalization", "real vectors"),
    ("transpose", "Linear algebra", "vectors, matrices"),
    ("adjoint", "Linear algebra", "vectors, matrices"),
    ("det", "Linear algebra", "square matrices"),
    ("logabsdet", "Linear algebra", "square matrices"),
    ("inv", "Linear algebra", "square matrices"),
    ("trace", "Linear algebra", "square matrices"),
    ("linsolve", "Linear algebra", "square `A`, vector `b`"),
    ("qr", "Linear algebra", "m x n, m >= n matrices"),
    ("lower_cholesky", "Linear algebra", "positive definite `A`"),
    ("row_gram", "Linear algebra", "matrices"),
    ("col_gram", "Linear algebra", "matrices"),
    ("self_outer", "Linear algebra", "vectors"),
    (
        "cross",
        "Linear algebra",
        "real or complex vectors with `lengthof(a) == lengthof(b) == 3`",
    ),
    ("diagmat", "Linear algebra", "vectors"),
    ("diag", "Linear algebra", "matrices, integer"),
    ("quadform", "Linear algebra", "square `A`, vector `x`"),
    (
        "rowstack",
        "Array and table operations",
        "vector of equal-length vectors",
    ),
    (
        "colstack",
        "Array and table operations",
        "vector of equal-length vectors",
    ),
    (
        "tile",
        "Array and table operations",
        "array, integer or integer vector",
    ),
    (
        "splitblocks",
        "Array and table operations",
        "array, integer or integer vector",
    ),
    (
        "joinblocks",
        "Array and table operations",
        "array of equal-shaped arrays",
    ),
    (
        "partition",
        "Array and table operations",
        "vector, positive integer or integer vector",
    ),
    ("reverse", "Array and table operations", "vectors, tables"),
    (
        "addaxes",
        "Array and table operations",
        "array, non-negative integer, non-negative integer",
    ),
    (
        "blockdiagmat",
        "Array and table operations",
        "vector of matrices",
    ),
    (
        "bandedmat",
        "Array and table operations",
        "vector, positive integer",
    ),
    (
        "selectbins",
        "Membership, filtering, and bin selection",
        "vector, set, vector",
    ),
    (
        "bincounts",
        "Binning",
        "vector or record of edge vectors, array or record",
    ),
    (
        "polynomial",
        "Approximation functions",
        "vector, real or complex",
    ),
    (
        "bernstein",
        "Approximation functions",
        "vector, `unitinterval`",
    ),
    (
        "stepwise",
        "Approximation functions",
        "vector, vector, real",
    ),
];

pub(crate) fn collection_domain_head(name: &str) -> Option<(&'static str, &'static str)> {
    COLLECTION_DOMAIN_HEADS
        .iter()
        .find(|(h, _, _)| *h == name)
        .map(|(_, section, domain)| (*section, *domain))
}

/// The ten built-ins §04 "Multi-axis aggregation" admits as an `aggregate` reduction:
/// "The eligible built-ins are `sum`, `prod`, `mean`, `var`, `std`, `maximum`,
/// `minimum`, `median`, `lany` and `lall`." Mirrors `flatppl_infer`'s list of the same
/// name, and is checked with the head table by
/// [`collection_domain_sync_tests::the_aggregate_eligible_list_matches_04`].
const AGGREGATE_ELIGIBLE_REDUCTIONS: &[&str] = &[
    "sum", "prod", "mean", "var", "std", "maximum", "minimum", "median", "lany", "lall",
];

/// The remedy sentence of a collection-domain refusal: the bare call to write instead,
/// with the head's §07 argument list, plus the per-axis `aggregate` form for the ten
/// heads §04 actually admits. Naming `aggregate(l2norm, …)` would send the reader
/// straight into `norms`'s eligibility refusal, and `quantile(v)` would be an arity
/// error — `quantile` is §07's one two-argument row here.
pub(crate) fn collection_domain_remedy(name: &str) -> String {
    let bare = if name == "quantile" {
        "quantile(v, p)".to_string()
    } else {
        format!("{name}(v)")
    };
    if AGGREGATE_ELIGIBLE_REDUCTIONS.contains(&name) {
        format!(
            "Use the bare `{bare}`, or `aggregate({name}, [.i], M[.i, .j])` \
             (§04 \"Multi-axis aggregation\") to reduce along one axis of a multi-axis array."
        )
    } else {
        format!("Use the bare `{bare}`.")
    }
}

/// Predicates include literals, bindings, inputs and lowered Boolean calls.
/// Check the emitted kind so synthesized nodes need no inferred type or head whitelist.
pub(crate) fn lower_predicate(
    e: &mut Emitter,
    cond: NodeId,
    what: &str,
) -> Result<Value, EmitError> {
    let value = e.lower_node(cond)?;
    if value.elem == ElemKind::Bool {
        Ok(value)
    } else {
        Err(EmitError::at(
            cond,
            format!("{what} must be a boolean predicate, got {:?}", value.elem),
        ))
    }
}

// ---- comparisons and logic ----------------------------------------------------

/// §07 `lt`/`gt` — one `stablehlo.compare` in direction `dir`. Operand shape
/// and elem-kind reconciliation is [`Emitter::compare`]'s.
fn lower_compare(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    dir: &str,
) -> Result<Value, EmitError> {
    let [a, b] = args_exact(id, args)?;
    // Comparing a row against a column is not defined either, and `MlirTy` cannot
    // tell them apart — same reasoning as [`binary`]'s.
    require_same_orientation(e, id, a, b)?;
    let a = e.lower_node(a)?;
    let b = e.lower_node(b)?;
    // `Emitter::compare` reconciles its operands through `broadcast_pair` exactly
    // as `Emitter::binary` does, and is equally infallible.
    require_broadcastable(e, id, &a, &b)?;
    Ok(e.compare(dir, &a, &b))
}

/// §07 "Comparison functions" `equal`/`unequal` — one `stablehlo.compare`
/// `EQ`/`NE`.
///
/// The operand domain is §07's verbatim: "`integers`, `booleans`, strings", and
/// §07 states why — "Exact equality (`equal` / `==` and `unequal` / `!=`) is
/// restricted to discrete domains to avoid dependence on numerical precision.
/// To compare real-valued quantities for exact equality, use a function that
/// guarantees a discrete result like `integer(x)`, `floor(x)`, `ceil(x)`, or
/// `round(x)`." So a `Real` operand is REFUSED rather than compared: emitting
/// a float `compare EQ` would answer a question §07 declines to define, and
/// §07 already names `iszero` as the one exact test that does admit a
/// non-discrete input. A string operand has no tensor form and refuses in
/// `crate::types` before reaching here.
///
/// The refusal reads the LOWERED operand kinds, not the inferred types: a
/// determiniser-synthesized node may carry no type, and it is the emitted
/// element type that decides whether the comparison is float or integer.
fn lower_exact_compare(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    dir: &str,
) -> Result<Value, EmitError> {
    let [a_id, b_id] = args_exact(id, args)?;
    require_same_orientation(e, id, a_id, b_id)?;
    let a = e.lower_node(a_id)?;
    let b = e.lower_node(b_id)?;
    require_broadcastable(e, id, &a, &b)?;
    for v in [&a, &b] {
        if v.elem == ElemKind::Real {
            return Err(EmitError::at(
                id,
                "equal/unequal: §07 \"Comparison functions\" gives these the domain \
                 \"`integers`, `booleans`, strings\" and states that exact equality \"is \
                 restricted to discrete domains to avoid dependence on numerical precision\". \
                 A real operand has no `==` lowering — wrap it in a function that guarantees \
                 a discrete result (`integer`, `floor`, `ceil`, `round`), or use `iszero`, \
                 which §07 defines for a non-discrete input",
            ));
        }
    }
    Ok(e.compare(dir, &a, &b))
}

/// Which §07 "Logical operators" connective a two-operand logic head is.
#[derive(Clone, Copy)]
enum Connective {
    /// `land` — `a && b`.
    And,
    /// `lor` — `a || b`.
    Or,
    /// `lxor` — §07's exclusive disjunction ("no infix operator").
    Xor,
}

/// §07 `land`/`lor`/`lxor` (`a && b`, `a || b`, exclusive or, all over
/// `booleans`) — one `stablehlo.and`/`or`/`xor` over two `i1` predicates.
///
/// Explicit broadcasts may expand singleton axes. The emitter aligns both
/// Boolean operands before rendering the shared result type.
fn lower_land(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    which: Connective,
) -> Result<Value, EmitError> {
    let name = match which {
        Connective::And => "land",
        Connective::Or => "lor",
        Connective::Xor => "lxor",
    };
    let [a_id, b_id] = args_exact(id, args)?;
    require_same_orientation(e, id, a_id, b_id)?;
    let a = lower_predicate(e, a_id, &format!("{name} operand"))?;
    let b = lower_predicate(e, b_id, &format!("{name} operand"))?;
    require_broadcastable(e, id, &a, &b)?;
    Ok(match which {
        Connective::And => e.and(&a, &b),
        Connective::Or => e.or(&a, &b),
        Connective::Xor => e.xor(&a, &b),
    })
}

/// §07 `lnot` (`!a`, over `booleans`) — one `stablehlo.not` over a Boolean value.
fn lower_lnot(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [a_id] = args_exact(id, args)?;
    let a = lower_predicate(e, a_id, "lnot operand")?;
    Ok(e.not(&a))
}

/// Which §07 "Scalar predicates" finiteness test a head is.
#[derive(Clone, Copy)]
enum Finiteness {
    /// `isfinite` — "`x` is a finite number (not ±∞, not NaN)".
    Finite,
    /// `isinf` — "`x` is $+\infty$ or $-\infty$".
    Inf,
    /// `isnan` — "`x` is NaN".
    Nan,
}

/// §07 `isfinite`/`isinf`/`isnan`, composed out of ops this crate has already
/// validated rather than the `chlo.is_inf` family:
///
/// - `isnan(x)` is `x != x`, the IEEE-754 definition (NaN is the one value not
///   equal to itself);
/// - `isinf(x)` is `abs(x) == inf`, true for both signs and false for NaN
///   (`NaN == inf` is false);
/// - `isfinite(x)` is `abs(x) < inf`, false for ±∞ AND false for NaN (an
///   unordered comparison is false), which is exactly §07's "not ±∞, not NaN".
///
/// An `Int` operand takes the same path: `stablehlo.abs` is defined over signed
/// integers, and [`Emitter::compare`] then widens the result to the float dtype
/// exactly (§03 `booleans ⊂ integers ⊂ reals`), so `isfinite` is `true` and the
/// other two `false` — the right answers for a value family with no infinities.
/// Verified by execution at `{0, 5, -7, i32::MAX}`.
///
/// A `Bool` operand is REFUSED for `isfinite`/`isinf`, and the asymmetry with
/// `isnan` is real rather than an oversight. `stablehlo.abs` is defined over
/// signed integer, float and complex operands, never over `pred`, so
/// [`Emitter::abs`] — kind-polymorphic, so it renders the operand's own kind —
/// emits `stablehlo.abs %n : tensor<i1>`, which IREE rejects outright
/// ("operand #0 must be ranked tensor of … signless integer or … float or
/// complex …, but got 'tensor<i1>'"). §03's `booleans ⊂ integers ⊂ reals` does
/// put a boolean inside §07's `reals` domain, so this is a helper that does not
/// cover its head's whole domain, and the head refuses the uncovered corner
/// rather than emitting a module that cannot compile. `isnan` is unaffected: it
/// returns before the `abs`, and `stablehlo.compare NE` over `tensor<i1>` is
/// legal (compiles, and answers `false` — a boolean is never NaN, which is
/// right).
///
/// The `abs` head itself has the same hole (`abs(lt(x, 1.0))` fails identically
/// at base), which is PRE-EXISTING and carded separately; widening
/// [`Emitter::abs`] to convert a `Bool` operand up would close this corner and
/// that one together, and is the better long-term fix than this guard.
fn lower_finiteness(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    which: Finiteness,
) -> Result<Value, EmitError> {
    let [a_id] = args_exact(id, args)?;
    let a = e.lower_node(a_id)?;
    if matches!(which, Finiteness::Nan) {
        return Ok(e.compare("NE", &a, &a));
    }
    if a.elem == ElemKind::Bool {
        return Err(EmitError::at(
            id,
            "isfinite/isinf: a boolean operand has no lowering here — these compose from \
             `stablehlo.abs`, which is defined over signed integer, float and complex operands \
             but not over `pred`, so an `i1` operand would emit a module the target rejects. \
             §03's `booleans ⊂ integers ⊂ reals` does put a boolean in §07's domain, so convert \
             to reals first; `isnan` needs no conversion (it has no `abs`) and answers `false`, \
             since a boolean is never NaN",
        ));
    }
    if a.elem == ElemKind::Complex {
        let (re, im) = crate::complex::split(e, &a);
        let (re, im) = (e.abs(&re), e.abs(&im));
        let inf = e.inf_like(&re);
        return Ok(match which {
            Finiteness::Finite => {
                let re = e.compare("LT", &re, &inf);
                let im = e.compare("LT", &im, &inf);
                e.and(&re, &im)
            }
            Finiteness::Inf => {
                let re = e.compare("EQ", &re, &inf);
                let im = e.compare("EQ", &im, &inf);
                e.or(&re, &im)
            }
            Finiteness::Nan => unreachable!("handled above"),
        });
    }
    let mag = e.abs(&a);
    let inf = e.inf_like(&mag);
    Ok(match which {
        Finiteness::Finite => e.compare("LT", &mag, &inf),
        Finiteness::Inf => e.compare("EQ", &mag, &inf),
        Finiteness::Nan => unreachable!("handled above"),
    })
}

/// §07 `iszero` — `stablehlo.compare EQ` against zero. §07: "`iszero` checks
/// that its argument is exactly zero, with no tolerance for numerical
/// precision", so NO epsilon is introduced. An `Int` operand is widened to the
/// float dtype by [`Emitter::compare`]'s own kind reconciliation, which is
/// exact (§03 `integers ⊂ reals`) and so preserves exactness.
fn lower_iszero(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [a] = args_exact(id, args)?;
    let a = e.lower_node(a)?;
    let zero = e.constant_like(0.0, &a);
    Ok(e.compare("EQ", &a, &zero))
}

// ---- real / extrema / fill -----------------------------------------------------

/// §07 `real` — "returns `x` for real `x`". Value identity: NO rounding, clamping or
/// truncation. It may emit the exact §03 `booleans ⊂ integers ⊂ reals` embedding for an
/// integer-typed operand, and nothing for an already-real one. Decided on the operand's
/// own lowered kind, not the node's name — the determiniser wraps `round` in `real` to
/// stop `exp(round(x))` typing as `integers` and evaluating in integer arithmetic.
///
fn lower_real(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [a] = args_exact(id, args)?;
    let a = e.lower_node(a)?;
    Ok(if a.elem == ElemKind::Complex {
        e.complex_part(&a, false)
    } else {
        e.convert(&a, ElemKind::Real)
    })
}

#[derive(Clone, Copy)]
pub(crate) enum Extremum {
    Max,
    Min,
}

/// §07 `maximum(xs)` / `minimum(xs)` — a full reduction over a real ARRAY
/// ($\max_i x_i$ / $\min_i x_i$). A scalar operand is refused rather than
/// silently returned: §07 lists these under reductions with domain "real
/// arrays", and the binary §07 `max`/`min` are different functions this map
/// does not lower. A non-`Real` operand is refused too — the ±inf reduction
/// identity has no integer or boolean form (see [`Emitter::reduce_min`]).
fn lower_extremum(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    which: Extremum,
) -> Result<Value, EmitError> {
    let [xs] = args_exact(id, args)?;
    if matches!(e.type_of(xs), Some(Type::Table { .. })) {
        return Err(crate::norms::table_reduction_in_tensor_position(id));
    }
    let xs = e.lower_node(xs)?;
    extremum_value(e, id, xs, which)
}

/// [`lower_extremum`] over an already-lowered operand.
pub(crate) fn extremum_value(
    e: &mut Emitter,
    id: NodeId,
    xs: Value,
    which: Extremum,
) -> Result<Value, EmitError> {
    if !matches!(xs.ty, MlirTy::Ranked(_)) {
        return Err(EmitError::at(
            id,
            format!(
                "maximum/minimum: operand must be an array, got {:?} (the binary \
                 max/min are separate functions with no lowering here)",
                xs.ty
            ),
        ));
    }
    if xs.elem != ElemKind::Real {
        return Err(EmitError::at(
            id,
            format!(
                "maximum/minimum: only a real array is supported, got {:?}",
                xs.elem
            ),
        ));
    }
    Ok(match which {
        Extremum::Max => e.reduce_max(&xs),
        Extremum::Min => e.reduce_min(&xs),
    })
}

/// §07 "Elementary functions" `min(a, b)` / `max(a, b)` — the BINARY pair,
/// one `stablehlo.minimum`/`maximum`. Distinct from [`lower_extremum`]'s
/// same-family `minimum`/`maximum` reductions, which take one array.
///
/// A `Bool` operand refuses: §07's domain here is `reals`, and while §03 nests
/// `booleans ⊂ integers ⊂ reals` so an INTEGER operand is in domain (and keeps
/// an integer result through [`Emitter::min`]'s kind-polymorphic
/// [`Emitter::binary`]), `stablehlo.minimum` over `i1` is a conjunction, which
/// is §07's `land` rather than its `min`.
fn lower_binary_extremum(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    which: Extremum,
) -> Result<Value, EmitError> {
    let [a_id, b_id] = args_exact(id, args)?;
    require_same_orientation(e, id, a_id, b_id)?;
    let a = e.lower_node(a_id)?;
    let b = e.lower_node(b_id)?;
    require_broadcastable(e, id, &a, &b)?;
    for v in [&a, &b] {
        if v.elem == ElemKind::Bool {
            return Err(EmitError::at(
                id,
                "min/max: §07 \"Elementary functions\" gives the binary `min`/`max` the domain \
                 `reals`, and over booleans `stablehlo.minimum`/`maximum` is a conjunction / \
                 disjunction — §07's `land`/`lor`, not its `min`/`max`. Convert to reals first",
            ));
        }
    }
    Ok(match which {
        Extremum::Max => e.max(&a, &b),
        Extremum::Min => e.min(&a, &b),
    })
}

/// §07 `fill(x, size)` — "creates an array of shape `size` filled with value
/// `x`", one `stablehlo.broadcast_in_dim` of `x`. An array `x` gives an array of
/// arrays.
///
/// The inferred result type or a folded size supplies the static shape.
/// For `fill(scalar, sizeof(array))` the array itself supplies any runtime
/// extents to `dynamic_broadcast_in_dim`.
///
/// A fill value whose kind OUTRANKS the array's element kind is refused too:
/// [`Emitter::convert`] is exact only going UP §03's `booleans ⊂ integers ⊂ reals`
/// chain, and a real value into an integer array would truncate toward zero.
/// Inference should reject that upstream, so this is a narrow-and-refuse guard.
fn lower_fill(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [x_id, size] = args_exact(id, args)?;
    let (mut ty, kind) = e.node_ty(id)?;
    if let MlirTy::Ranked(dims) = &ty
        && dims.iter().any(Option::is_none)
    {
        // A reduction pullback fills the primal's shape. Use that value
        // directly as the source for dynamic extents, including empty axes.
        if let Some(Node::Call(call)) = e.unbound_node(size)
            && matches!(call.head, CallHead::Builtin(sym) if e.resolve(sym) == "sizeof")
            && let [source] = *call.args
            && matches!(e.type_of(source), Some(Type::Array { elem, .. }) if matches!(**elem, Type::Scalar(_)))
            && matches!(e.type_of(x_id), Some(Type::Scalar(_)))
        {
            let target = e.lower_node(source)?;
            let x = e.lower_node(x_id)?;
            if elem_rank(x.elem) <= elem_rank(kind) && e.cell_ty(&x) == MlirTy::Scalar {
                let x = e.convert(&x, kind);
                return Ok(e.broadcast_in_dim_like(&x, &[], &target));
            }
        }
        let value = e.lower_node(size)?;
        if let Some(sizes) = e.constant_integer_vector(&value)
            && sizes.len() <= dims.len()
            && sizes.iter().all(|&n| n >= 0)
        {
            let mut resolved = sizes
                .into_iter()
                .map(|n| Some(n as u64))
                .collect::<Vec<_>>();
            resolved.extend_from_slice(&dims[resolved.len()..]);
            ty = MlirTy::Ranked(resolved);
        } else if ty == MlirTy::Ranked(vec![None])
            && let Some(n) = e.constant_extent(&value)
        {
            ty = MlirTy::Ranked(vec![Some(n)]);
        }
    }
    match &ty {
        MlirTy::Ranked(dims) if dims.iter().all(Option::is_some) => {}
        other => {
            return Err(EmitError::at(
                id,
                format!("fill: result must be a statically-shaped array, got {other:?}"),
            ));
        }
    }
    let x = e.lower_node(x_id)?;
    if elem_rank(x.elem) > elem_rank(kind) {
        return Err(EmitError::at(
            id,
            format!(
                "fill: fill value is {:?} but the array element type is {kind:?}; \
                 narrowing it would not be value-preserving",
                x.elem
            ),
        ));
    }
    let x = e.convert(&x, kind);
    let cell = e.cell_ty(&x);
    if cell == MlirTy::Scalar {
        return Ok(e.fill_cell(&x, ty));
    }
    e.fill_array(&x, &ty).ok_or_else(|| {
        EmitError::at(
            id,
            format!("fill: the fill value {cell:?} does not end the result shape {ty:?}"),
        )
    })
}

/// The vector length or table row count used by `lengthof`.
pub(crate) fn static_length(e: &mut Emitter, id: NodeId, value: NodeId) -> Result<u64, EmitError> {
    let length = match e.type_of(value) {
        Some(Type::Array { shape, .. }) if shape.len() == 1 => shape[0],
        Some(Type::TVector { len, .. }) => *len,
        Some(Type::Table {
            nrows: Dim::Static(n),
            ..
        }) => return Ok(u64::from(*n)),
        _ => {
            return Err(EmitError::at(
                id,
                "lengthof requires a statically-sized vector or table",
            ));
        }
    };
    if let Dim::Static(n) = length {
        return Ok(n.into());
    }
    let value = e.lower_node(value)?;
    if let MlirTy::Ranked(dims) = e.cell_ty(&value)
        && let [Some(n)] = dims[..]
    {
        return Ok(n);
    }
    Err(EmitError::at(
        id,
        "lengthof requires a statically-sized vector",
    ))
}

/// §07 `linspace(from, to, n)`: `n` evenly spaced reals with both ends included,
/// and `extlinspace` is `cat([-inf], linspace(from, to, n), [inf])`. Both ends
/// are selected exactly, so rounding the step preserves them. `n = 1` is
/// `[from]` when `from == to`, and `[NaN]` otherwise.
fn lower_linspace(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
    overflow: bool,
) -> Result<Value, EmitError> {
    let points = linspace_points(e, id, args)?;
    if !overflow {
        return Ok(points);
    }
    let low = e.scalar(f64::NEG_INFINITY);
    let low = e.vector(&[low]);
    let high = e.scalar(f64::INFINITY);
    let high = e.vector(&[high]);
    e.concatenate(id, &[low, points, high])
}

/// The `linspace(from, to, n)` points of a `linspace` or `extlinspace` call `id`,
/// without the overflow edges.
pub(crate) fn linspace_points(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [from, to, count] = args_exact(id, args)?;
    let n = crate::arrays::fixed_extent(e, count, "linspace")?;
    let from = e.lower_node(from)?;
    let to = e.lower_node(to)?;
    if from.ty != MlirTy::Scalar || to.ty != MlirTy::Scalar {
        return Err(EmitError::at(
            id,
            "linspace: batched end points are not supported",
        ));
    }
    let from = e.convert(&from, ElemKind::Real);
    let to = e.convert(&to, ElemKind::Real);
    if n == 0 {
        return Ok(e.fill_cell(&from, MlirTy::Ranked(vec![Some(0)])));
    }
    let points = if n == 1 {
        // §07 requires `from == to`. Infer checks written ends; runtime ends
        // poison the point with NaN, as an undefined interval mass does.
        let equal = e.compare("EQ", &from, &to);
        let nan = e.scalar(f64::NAN);
        let point = e.select(&equal, &from, &nan);
        e.vector(&[point])
    } else {
        let index = e.index_vector(n, true);
        let index = e.convert(&index, ElemKind::Real);
        let width = e.sub(&to, &from);
        let last = e.scalar((n - 1) as f64);
        let step = e.div(&width, &last);
        let offset = e.mul(&index, &step);
        let points = e.add(&offset, &from);
        let at_end = e.compare("EQ", &index, &last);
        let points = e.select(&at_end, &to, &points);
        let zero = e.scalar(0.0);
        let at_start = e.compare("EQ", &index, &zero);
        e.select(&at_start, &from, &points)
    };
    Ok(points)
}

fn lower_inf(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    args_exact::<0>(id, args)?;
    Ok(e.inf(MlirTy::Scalar))
}

/// §03 `pi` — "the mathematical constant $\pi$". Gate vocabulary: `atan`'s
/// image endpoint is `pi / 2` (`crate`-external, `determinizer::invert`).
/// `f64`'s `Display` is shortest-round-trip, so the emitted decimal literal
/// recovers the `f64` value exactly and the nearest `f32` to it at `Dtype::F32`
/// — the same rounding every other real literal in an f32 module takes.
fn lower_pi(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    args_exact::<0>(id, args)?;
    Ok(e.scalar(std::f64::consts::PI))
}

// ---- logsumexp ---------------------------------------------------------------

/// `logsumexp(v)` (spec §07) via the numerically-stable shift identity
/// `log(Σ exp(v - s)) + s` with `s = floor(max(v))`. Every shifted term is
/// below `e`, and the largest is at least `1`, so the sum neither overflows
/// nor underflows. The determiniser always
/// wraps its argument in a `vector(t1, …, tk)` call (superpose/discrete-
/// marginal); `lower_node`'s `"vector"` head (below, [`Emitter::vector`])
/// is what turns that into the rank-1 tensor `v` this function reduces
/// over — this function itself only ever sees the one already-resolved
/// argument node, whatever built it. `max(v)`/`Σ` reduce to a `Scalar`;
/// `v - s` needs `s` broadcast back up to `v`'s shape first
/// (StableHLO's elementwise ops require identical operand shapes — no
/// implicit scalar broadcast).
///
/// Enzyme uses `floor(max(v))` as the shift. A source derivative uses the
/// maximum itself to share the shifted weights with the pullback. The
/// value and gradient do not depend on the shift, but the adjoint of a
/// max-reduce must recover which element attained the max, so Enzyme-JAX
/// keeps an argmax on the tape. `floor` has a zero derivative, so no adjoint
/// reaches the max-reduce. StableHLO has no stop-gradient op.
///
/// An infinite max would make `v - s` equal `(±inf) - (±inf) = NaN`. The
/// gate tests `|m| = inf`, as [`lower_logaddexp`] does, and then subtracts
/// `0` instead and adds `1` to the sum. The result is `s` itself: `-inf` with
/// a zero gradient when every term is `-inf`, and `+inf` when a term is
/// `+inf` (that term's gradient stays `NaN`). Both selects act on the reduced
/// shape, not inside the per-element loop. A `NaN` max fails the test and
/// propagates.
///
/// In the Enzyme path the terms pass through `optimization_barrier`, so XLA computes them once
/// for both reductions. Without it, any op between the max-reduce and its
/// broadcast lets XLA CPU recompute the terms inside each reduce fusion,
/// which doubled the forward cost of a Poisson mixture.
///
/// A statically two-element `vector(a, b)` of SCALAR terms takes
/// [`lower_logaddexp`] instead and never builds the tensor at all. That is
/// the shape every two-mixand `superpose` reaches. Measured on
/// `signal-background-counting` before the floor shift, the reduce form cost
/// 192 bytes of gradient scratch per event and the scalar form is flat in
/// event count.
fn lower_logsumexp(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [v] = args_exact(id, args)?;
    if let Some([t0, t1]) = static_pair_terms(e, v) {
        let a = e.lower_node(t0)?;
        let b = e.lower_node(t1)?;
        if e.cell_ty(&a) == MlirTy::Scalar && e.cell_ty(&b) == MlirTy::Scalar {
            return Ok(lower_logaddexp(e, &a, &b));
        }
        // Ranked terms: the reduce below contracts the stacked axis together with
        // the elements' own axes, which the scalar identity cannot express.
    }
    // Keep an explicit row of batched terms in columns. Its pullback
    // uses the same shift and exponentials. Packing just the forward
    // pass into a matrix would recompute both reductions.
    if e.source_derivative
        && let Node::Call(call) = e.node(e.resolve_ref_one(v))
        && matches!(call.head, CallHead::Builtin(sym) if e.resolve(sym) == "vector")
        && call.args.len() > 2
    {
        let ids = call.args.clone();
        let terms = ids
            .into_iter()
            .map(|t| e.lower_node(t))
            .collect::<Result<Vec<_>, _>>()?;
        if terms.iter().any(|t| e.batch_rank(t) != 0)
            && terms
                .iter()
                .all(|t| e.cell_ty(t) == MlirTy::Scalar && t.elem == ElemKind::Real)
        {
            let high = terms.iter().cloned().reduce(|a, b| e.max(&a, &b)).unwrap();
            let magnitude = e.abs(&high);
            let inf = e.inf(MlirTy::Scalar);
            let saturated = e.compare("EQ", &magnitude, &inf);
            let mut sum = e.scalar(0.0);
            for t in terms {
                let gap = e.sub(&t, &high);
                let x = e.exp(&gap);
                sum = e.add(&sum, &x);
            }
            let correction = e.log(&sum);
            let result = e.add(&high, &correction);
            return Ok(e.select(&saturated, &high, &result));
        }
    }
    let v = e.lower_node(v)?;
    if let Some((_, total)) = e.unshifted_weights(&v) {
        return Ok(e.log(&total));
    }
    // The source pullback uses exp(v - maximum(v)) / sum(exp(...)).
    // Use that exact shift to share the maximum, numerator and denominator.
    // Enzyme never differentiates a source derivative.
    if e.source_derivative {
        let m = e.reduce_max(&v);
        let m_full = broadcast_to(e, id, &m, &v)?;
        let shifted = e.sub(&v, &m_full);
        let weights = e.exp(&shifted);
        let sum = e.reduce_sum(&weights);
        let log_sum = e.log(&sum);
        let result = e.add(&log_sum, &m);
        let magnitude = e.abs(&m);
        let inf = e.inf(MlirTy::Scalar);
        let saturated = e.compare("EQ", &magnitude, &inf);
        // A CPU max reduction can return its identity on a NaN row. In
        // that case propagate the NaN from the shifted sum as before.
        let saturated = if e.target() == crate::Target::Cpu {
            let valid = e.compare("EQ", &v, &v);
            let valid = e.reduce_all(&valid);
            // Keep the guard pure so adjacent normalizers can pack together.
            e.binary("stablehlo.and", &saturated, &valid)
        } else {
            saturated
        };
        return Ok(e.select(&saturated, &m, &result));
    }
    let v = e.unary("stablehlo.optimization_barrier", &v);
    let m = e.reduce_max(&v);
    let shift = e.floor(&m);
    let mag = e.abs(&m);
    let inf = e.inf(MlirTy::Scalar);
    let saturated = e.compare("EQ", &mag, &inf);
    let zero = e.scalar(0.0);
    let one = e.scalar(1.0);
    // Select on `m` and floor afterwards: batched emission replays a select at
    // the broadcast shape, but never a unary op, so the shift stays per row.
    let finite_max = e.select(&saturated, &zero, &m);
    let finite_shift = e.floor(&finite_max);
    let shift_bc = broadcast_to(e, id, &finite_shift, &v)?;
    let shifted = e.sub(&v, &shift_bc);
    let exp_shifted = e.exp(&shifted);
    let sum = e.reduce_sum(&exp_shifted);
    let sum_guard = e.select(&saturated, &one, &zero);
    let sum = e.add(&sum, &sum_guard);
    let log_sum = e.log(&sum);
    Ok(e.add(&log_sum, &shift))
}

/// The two element nodes of a statically two-element `vector(a, b)` argument;
/// `None` for any other operand (a longer vector literal, an ABI input, a
/// `partition` result — anything whose length is not visible here).
fn static_pair_terms(e: &Emitter, v: NodeId) -> Option<[NodeId; 2]> {
    let v = e.resolve_ref_one(v);
    let Node::Call(c) = e.node(v) else {
        return None;
    };
    if !matches!(c.head, CallHead::Builtin(sym) if e.resolve(sym) == "vector") {
        return None;
    }
    match c.args.as_ref() {
        [a, b] => Some([*a, *b]),
        _ => None,
    }
}

/// `logsumexp([a, b])` as scalar elementwise ops:
/// `max(a, b) + log1p(exp(-|a - b|))`, with the difference gated to `0` on an
/// exact tie.
///
/// Algebraically the shift-by-max identity with the two terms written out:
/// with `m = max(a, b)` one shifted exponential is `exp(0) = 1` and the other
/// is `exp(-|a - b|)`, so `log(1 + exp(-|a - b|))` replaces the whole
/// `reduce max` / broadcast / `reduce add` chain. `log1p` rather than
/// `log(1 + …)` keeps the small-argument end accurate: for `|a - b|` around
/// 30 the addend is at the f32 epsilon boundary, where `1 + x` rounds to `1`
/// and `log` returns exactly `0` while `log1p` returns `x`.
///
/// `a - b` is the one ill-defined step: IEEE gives `(±inf) - (±inf) = NaN`,
/// which the reduce form turns into a NaN density for a mixture whose every
/// component has zero density at the point. `m` is the maximum, so `|m| =
/// inf` covers every operand pair that can reach that subtraction, and in ALL
/// of them the answer is `m` itself: `m = -inf` forces both terms to `-inf`,
/// and `m = +inf` swamps whatever the other term is. So
/// `select(|m| == inf, 0, a - b)` gives `m + log1p(exp(0)) = m + log 2`,
/// which is `±inf` — the right answer, and reached without evaluating the
/// subtraction's NaN.
///
/// The gate deliberately does NOT fire on a finite tie. Gating every `a == b`
/// is one op cheaper and gives the same values, but it cuts the `a - b` path
/// out of the adjoint exactly where both terms contribute equally, and the
/// tie gradient comes back `(1, 0)` from `maximum` alone instead of the
/// correct `(0.5, 0.5)`. Keying on `|m|` leaves the finite tie on the
/// ordinary path, where `a - b` is already `0` and the adjoint splits
/// correctly. It also keys on a magnitude rather than a `NaN` test of the
/// difference, so nothing here depends on a compiler preserving `x != x`.
///
/// Extremes, all checked against the reduce form and against mpmath at 50
/// digits, value and Enzyme adjoint, in f32 and f64: a finite tie gives
/// `a + log 2` with adjoint `(0.5, 0.5)`; one term `-inf` gives the other
/// term, because `-|(-inf) - b|` is `-inf` and `log1p(exp(-inf))` is `0`; a
/// large gap underflows `exp` to `0` and returns `max` exactly; a NaN term
/// propagates through `max`.
///
/// The reduce path in [`lower_logsumexp`] uses the same `|m| = inf` test.
fn lower_logaddexp(e: &mut Emitter, a: &Value, b: &Value) -> Value {
    let m = e.max(a, b);
    let mag = e.abs(&m);
    // `Emitter::inf`, not `scalar(f64::INFINITY)`: a decimal float literal
    // prints as `inf`, which MLIR's float-attribute grammar rejects.
    let inf = e.inf(MlirTy::Scalar);
    let saturated = e.compare("EQ", &mag, &inf);
    let raw = e.sub(a, b);
    let zero = e.scalar(0.0);
    let d = e.select(&saturated, &zero, &raw);
    let gap = e.abs(&d);
    let neg_gap = e.neg(&gap);
    let ex = e.exp(&neg_gap);
    let l = e.log1p(&ex);
    e.add(&m, &l)
}

/// Broadcast a value `a` up to `ty`'s shape via [`Emitter::broadcast_in_dim`]
/// when the shapes differ; returns `a` unchanged (no op emitted) when they
/// already match — e.g. `logsumexp` over a length-1 vector, or `in`'s bound
/// already matching a scalar variate. Two shape-mismatched forms are
/// supported, both under an IDENTITY dimension mapping (spec §04
/// "Broadcasting" — size-1 axes expand by repetition, never NumPy-style
/// rank-prepending):
///
/// - `a` is a `Scalar`: the established rank-0 `dims = []` broadcast form
///   (`logsumexp`'s reduced max, `in`'s interval bounds — both callers'
///   existing case, unchanged);
/// - `a` is `Ranked` with the SAME RANK as `ty` and every axis either
///   already matches `ty`'s or is size-1 (a length-1 `iid(Dist, n)`
///   parameter broadcasting up to the length-`n` variate's shape, reached
///   here if a future caller passes a ranked size-1 operand — today's two
///   callers only ever pass a `Scalar` `a`, so this arm is not yet
///   exercised but is no longer refused).
///
/// Refuses (rather than mis-emitting a shape-mismatched op) for anything
/// else — a rank mismatch, or an axis that is neither equal nor size-1.
fn broadcast_to(
    e: &mut Emitter,
    id: NodeId,
    a: &Value,
    target: &Value,
) -> Result<Value, EmitError> {
    if e.batch_rank(a) != 0 || e.batch_rank(target) != 0 {
        require_broadcastable(e, id, a, target)?;
        return Ok(e.broadcast_pair(a, target).0);
    }
    let ty = &target.ty;
    if &a.ty == ty {
        return Ok(a.clone());
    }
    match (&a.ty, ty) {
        (MlirTy::Scalar, _) => Ok(e.broadcast_in_dim_like(a, &[], target)),
        (MlirTy::Ranked(da), MlirTy::Ranked(db))
            if da.len() == db.len() && da.iter().zip(db).all(|(x, y)| x == y || *x == Some(1)) =>
        {
            let dims: Vec<u64> = (0..da.len() as u64).collect();
            Ok(e.broadcast_in_dim_like(a, &dims, target))
        }
        _ => Err(EmitError::at(
            id,
            format!("shape mismatch: cannot broadcast {:?} to {ty:?}", a.ty),
        )),
    }
}

// ---- vector -------------------------------------------------------------------

/// `vector(t1, …, tk)` (spec §07 vector literal): packs `k` already-lowered
/// elements into a tensor one rank higher than the elements via
/// [`Emitter::vector`] — scalar elements (the determiniser's own shape,
/// wrapping a `logsumexp` argument for superpose/discrete-marginal) stack
/// into a rank-1 tensor; same-shape ARRAY elements (a legal
/// vector-of-vectors, spec §03 — distinct from a matrix) stack into a
/// rank-2-or-higher tensor. Refuses on zero elements (`concatenate` needs at
/// least one operand, and `Emitter::vector` asserts on that as an internal
/// invariant, not a well-formed-but-empty case worth tolerating here) and on
/// RAGGED elements (not all the same `MlirTy` — e.g. vector-of-vectors whose
/// inner vectors have different lengths): §03 arrays are fixed-size/
/// rectangular, so a ragged `vector(...)` has no tensor form at all —
/// refused here, before `Emitter::vector`, rather than let its own
/// identical-shape assertion fire as an internal-invariant panic. Each
/// element is [`Emitter::convert`]ed to `id`'s own inferred elem kind first
/// (e.g. a homogeneous-`Int` literal array like `[2, 3, 5]` stays `Int`
/// throughout; a mixed literal array — individually-tagged `Lit` nodes that
/// inference has already unified to one array element type — converges on
/// that unified kind) so `Emitter::vector`'s own elem-uniformity invariant
/// always holds by construction, never by luck.
fn lower_vector(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    if args.is_empty() {
        return Err(EmitError::at(id, "vector: expected at least one element"));
    }
    let target = e.node_kind(id);
    if let Some(value) = e.literal_vector(args, target) {
        return Ok(value);
    }
    let elems: Vec<Value> = args
        .iter()
        .map(|&a| e.lower_node(a))
        .collect::<Result<_, _>>()?;
    let elem_ty = e.cell_ty(&elems[0]);
    if elems.iter().any(|v| e.cell_ty(v) != elem_ty) {
        return Err(EmitError::at(
            id,
            "vector elements must have identical shape; ragged vector-of-vectors has no tensor form",
        ));
    }
    let elems: Vec<Value> = elems.iter().map(|v| e.convert(v, target)).collect();
    if let Some(value) = e.contiguous_rows(&elems) {
        return Ok(value);
    }
    Ok(e.vector(&elems))
}

/// A packed literal vector lowers exactly as its `vector` call of literals:
/// one dense constant, or element by element when an entry has no constant
/// form at the node's kind.
pub(crate) fn lower_packed(
    e: &mut Emitter,
    id: NodeId,
    packed: &flatppl_core::Packed,
) -> Result<Value, EmitError> {
    if packed.is_empty() {
        return Err(EmitError::at(id, "vector: expected at least one element"));
    }
    let target = e.node_kind(id);
    if let Some(value) = e.packed_vector(packed, target) {
        return Ok(value);
    }
    let elems: Vec<Value> = packed
        .iter()
        .map(|value| e.lower_literal(id, &value))
        .collect::<Result<_, _>>()?;
    let elems: Vec<Value> = elems.iter().map(|v| e.convert(v, target)).collect();
    if let Some(value) = e.contiguous_rows(&elems) {
        return Ok(value);
    }
    Ok(e.vector(&elems))
}

// ---- get / get0 ---------------------------------------------------------------

fn lower_cat(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    if args.is_empty() {
        return Err(EmitError::at(id, "cat: expected at least one argument"));
    }
    let target = e.node_kind(id);
    let values = args
        .iter()
        .map(|&arg| {
            // A built vector of vectors and an input one must agree on nesting.
            let value = e.lower_node(arg)?;
            let value = e.with_typed_axes(arg, value);
            Ok(e.convert(&value, target))
        })
        .collect::<Result<Vec<_>, EmitError>>()?;
    if values.iter().all(|v| e.cell_ty(v) == MlirTy::Scalar) {
        return Ok(e.vector(&values));
    }
    e.concatenate(id, &values)
}

/// `get0(container, selectors...)` / `get(container, selectors...)` (spec §07):
/// zero- vs one-based element access. These cases are implemented:
///
/// - A **literal-integer** selector into a rank-1 tensor container (the
///   shape the determiniser itself emits) — [`lower_get_literal`], via
///   `slice` (extract the one element) + `reshape` (drop the now-length-1
///   axis, yielding a `Scalar`).
/// - A runtime scalar integer selector, including per-batch selectors and nested cells.
/// - A runtime vector integer selector, including per-batch selectors and nested cells.
/// - Multi-axis numeric tensor selection with shared rank-1 integer-vector,
///   literal integer, `all`, and `only` selectors — [`crate::indexing::lower_multi_axis`].
///
/// Structural record and tuple projections are lowered separately.
fn lower_get(e: &mut Emitter, id: NodeId, args: &[NodeId], base: i64) -> Result<Value, EmitError> {
    if args.len() != 2 {
        return crate::indexing::lower_multi_axis(e, id, args, base);
    }
    let [container, index] = args_exact(id, args)?;

    if let Ok(selector) = literal_index(e, id, index) {
        return lower_get_literal(e, id, container, selector, base);
    }
    let axis_keyword = matches!(
        e.const_ref(index),
        Some(ConstRef::Builtin(BuiltinId::All | BuiltinId::Only))
    );
    if matches!(e.type_of(container), Some(Type::Array { shape, .. }) if shape.len() > 1 || axis_keyword)
    {
        return crate::indexing::lower_multi_axis(e, id, args, base);
    }
    lower_get_gather(e, id, container, index, base)
}

/// The refusal for a statically known `get`/`get0` index outside the axis, naming
/// the index as written, the base and, when known, the axis length.
pub(crate) fn index_out_of_range(id: NodeId, index: i64, base: i64, len: Option<u64>) -> EmitError {
    let (head, order) = if base == 1 {
        ("get", "1-based")
    } else {
        ("get0", "0-based")
    };
    EmitError::at(
        id,
        match len {
            Some(n) => format!("{head}: index {index} is out of range for length {n} ({order})"),
            None => format!("{head}: index {index} is out of range; indices are {order}"),
        },
    )
}

/// The literal-selector fast path — see [`lower_get`].
fn lower_get_literal(
    e: &mut Emitter,
    id: NodeId,
    container: NodeId,
    selector: i64,
    base: i64,
) -> Result<Value, EmitError> {
    let Some(idx) = selector.checked_sub(base).filter(|index| *index >= 0) else {
        return Err(index_out_of_range(id, selector, base, None));
    };
    if let Some(result) = crate::indices::projection(e, id, container, idx as usize) {
        return result;
    }

    let v = e.lower_node(container)?;
    let v = e.with_typed_axes(container, v);
    get_literal_value_at(e, id, v, idx as u64, base)
}

/// Select element `idx` (0-based) of `v`'s outer vector axis.
pub(crate) fn get_literal_value(
    e: &mut Emitter,
    id: NodeId,
    v: Value,
    idx: u64,
) -> Result<Value, EmitError> {
    get_literal_value_at(e, id, v, idx, 0)
}

/// As [`get_literal_value`], reporting an out-of-range `idx` in the caller's
/// `base` (1 for `get`, 0 for `get0`).
fn get_literal_value_at(
    e: &mut Emitter,
    id: NodeId,
    v: Value,
    idx: u64,
    base: i64,
) -> Result<Value, EmitError> {
    let len = match &e.cell_ty(&v) {
        MlirTy::Ranked(dims) if e.axes_of(&v).layers.first() == Some(&1) => dims[0],
        other => {
            return Err(EmitError::at(
                id,
                format!(
                    "get/get0: only single-selector indexing into a rank-1 tensor is supported, got {other:?}"
                ),
            ));
        }
    };
    if let Some(len) = len
        && idx >= len
    {
        let shown = i64::try_from(idx).map_or(i64::MAX, |i| i.saturating_add(base));
        return Err(index_out_of_range(id, shown, base, Some(len)));
    }

    if let Some(row) = e.known_row(&v, idx) {
        return Ok(e.with_typed_axes(id, row));
    }
    let batch = e.batch_rank(&v);
    if batch == 0 && matches!(&v.ty, MlirTy::Ranked(dims) if dims.len() == 1) {
        let sliced = e.slice(&v, &[idx], &[idx + 1], &[1]);
        return Ok(e.reshape(&sliced, MlirTy::Scalar));
    }
    let sliced = slice_outer_axis(e, id, &v, idx, idx + 1)?;
    let mut result_dims = match &v.ty {
        MlirTy::Ranked(dims) => dims.clone(),
        _ => unreachable!(),
    };
    result_dims.remove(batch);
    let result = e.reshape(&sliced, MlirTy::Ranked(result_dims));
    Ok(e.with_typed_axes(id, result))
}

/// Slice the first cell axis, retaining the batch prefix and even a singleton axis.
fn slice_outer_axis(
    e: &mut Emitter,
    id: NodeId,
    v: &Value,
    start: u64,
    end: u64,
) -> Result<Value, EmitError> {
    let mut limits = match &v.ty {
        MlirTy::Ranked(dims) => dims.iter().copied().collect::<Option<Vec<_>>>(),
        _ => None,
    }
    .ok_or_else(|| EmitError::at(id, "slicing needs a static shape"))?;
    let axis = e.batch_rank(v);
    let mut starts = vec![0; limits.len()];
    starts[axis] = start;
    limits[axis] = end;
    Ok(e.slice(v, &starts, &limits, &vec![1; limits.len()]))
}

/// The runtime-index fallback — see [`lower_get`]. Reached once
/// `literal_index` fails on `index`. Scalar selectors consume one outer vector
/// axis per batch. Vector selectors retain that axis with the selected extent.
fn lower_get_gather(
    e: &mut Emitter,
    id: NodeId,
    container: NodeId,
    index: NodeId,
    base: i64,
) -> Result<Value, EmitError> {
    let operand = e.lower_node(container)?;
    let operand = e.with_typed_axes(container, operand);
    let idx = lower_selector(e, index)?;
    get_gather_value(e, id, operand, idx, base)
}

/// Gather `operand`'s outer vector cells at the runtime selector `idx`.
fn get_gather_value(
    e: &mut Emitter,
    id: NodeId,
    operand: Value,
    idx: Value,
    base: i64,
) -> Result<Value, EmitError> {
    let scalar = e.cell_ty(&idx) == MlirTy::Scalar;
    // An unrolled scan step reads a constant index statically.
    if scalar
        && e.unrolling > 0
        && e.batch_rank(&idx) == 0
        && let Some(position) = e.constant_int(&idx)
        && let Some(cell) = position
            .checked_sub(base)
            .and_then(|p| u64::try_from(p).ok())
        && matches!(e.cell_ty(&operand), MlirTy::Ranked(dims) if dims.first().copied().flatten().is_some_and(|n| cell < n))
    {
        return get_literal_value_at(e, id, operand, cell, base);
    }
    let vector = matches!(e.cell_ty(&idx), MlirTy::Ranked(dims) if dims.len() == 1);
    if idx.elem == ElemKind::Int
        && (scalar || vector)
        && e.axes_of(&operand).layers.first() == Some(&1)
        && matches!(&operand.ty, MlirTy::Ranked(dims) if dims.iter().all(Option::is_some))
        && (scalar || e.batch_rank(&idx) != 0 || e.axes_of(&operand).layers.len() > 1)
    {
        let MlirTy::Ranked(dims) = e.cell_ty(&operand) else {
            unreachable!()
        };
        let idx = e.checked_index(id, &idx, dims[0].expect("static shape checked"), base)?;
        return Ok(e.gather_cells(&operand, &idx, base));
    }

    let is_rank1 = |ty: &MlirTy| matches!(ty, MlirTy::Ranked(dims) if dims.len() == 1);
    let batch = e.batch_rank(&operand);
    let static_batch = match &operand.ty {
        MlirTy::Ranked(dims) => dims[..batch].iter().all(Option::is_some),
        _ => false,
    };
    if !static_batch
        || !is_rank1(&e.cell_ty(&operand))
        || !is_rank1(&idx.ty)
        || idx.elem != ElemKind::Int
        || (batch != 0 && e.batch_rank(&idx) != 0)
    {
        return Err(EmitError::at(
            id,
            format!(
                "get/get0: a runtime selector must be an integer scalar or vector \
                 indexing statically sized outer vector cells; got container \
                 {:?} index {:?} ({:?})",
                operand.ty, idx.ty, idx.elem
            ),
        ));
    }
    let MlirTy::Ranked(dims) = e.cell_ty(&operand) else {
        unreachable!()
    };
    let idx = e.checked_index(id, &idx, dims[0].expect("static shape checked"), base)?;
    Ok(e.gather(&operand, &idx, base))
}

/// `get(v, index)` over an already-lowered `v` whose outer axis is a vector
/// axis — a table column indexed by row.
pub(crate) fn get_outer(
    e: &mut Emitter,
    id: NodeId,
    v: Value,
    index: NodeId,
    base: i64,
) -> Result<Value, EmitError> {
    if let Ok(selector) = literal_index(e, id, index) {
        if selector < base {
            return Err(index_out_of_range(id, selector, base, None));
        }
        return get_literal_value_at(e, id, v, (selector - base) as u64, base);
    }
    let idx = lower_selector(e, index)?;
    get_gather_value(e, id, v, idx, base)
}

/// Lower a runtime selector. Discrete samplers hold their integer values in
/// real tensors, so an integer-typed real converts exactly.
pub(crate) fn lower_selector(e: &mut Emitter, node: NodeId) -> Result<Value, EmitError> {
    let value = e.lower_node(node)?;
    let integer = match e.type_of(node) {
        Some(Type::Scalar(flatppl_core::ScalarType::Integer)) => true,
        Some(Type::Array { elem, .. }) => {
            matches!(**elem, Type::Scalar(flatppl_core::ScalarType::Integer))
        }
        _ => false,
    };
    Ok(if integer && value.elem == ElemKind::Real {
        e.convert(&value, ElemKind::Int)
    } else {
        value
    })
}

/// `get`/`get0`'s selector must be a literal integer (matching how the
/// determiniser always builds it, `Node::Lit(Scalar::Int(_))`) — refused
/// otherwise rather than attempting to lower a general expression to a
/// compile-time slice bound.
fn literal_index(e: &Emitter, id: NodeId, index: NodeId) -> Result<i64, EmitError> {
    match e.node(index) {
        Node::Lit(Scalar::Int(i)) => Ok(*i),
        _ => Err(EmitError::at(
            id,
            "get/get0: selector must be a literal integer",
        )),
    }
}

// ---- in (interval membership) ------------------------------------------------

/// The §03 element sets `in(v, S)` lowers a membership test for. Every other
/// set expression refuses.
#[derive(Clone, Copy)]
enum ElemSet {
    Reals,
    Complexes,
    /// §03 `interval(lo, hi)` — "denotes the closed interval $[lo, hi]$".
    Interval(NodeId, NodeId),
    /// §03 `posreals` — "$(0, +\infty]$, the positive reals including
    /// $+\infty$". OPEN at zero.
    PosReals,
    /// §03 `nonnegreals` — "$[0, +\infty]$, the non-negative reals including
    /// $+\infty$". CLOSED at zero.
    NonNegReals,
    UnitInterval,
    /// §03 `integers`, `posintegers` and `nonnegintegers`. Unlike the real
    /// sets, they hold no infinity (§03 "Note on infinities").
    Integers,
    PosIntegers,
    NonNegIntegers,
}

/// `in(v, S)` (spec §06 membership predicate `_ in R`) over a §03 element set,
/// or over `cartpow(S, n)` of one for a vector variate.
///
/// Positional `cartprod` checks consecutive scalar or vector components.
/// Named `cartprod` checks the corresponding record fields.
fn lower_in(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    let [v_id, set_id] = args_exact(id, args)?;
    // The ABI represents a table by its columns. Treating those columns as
    // a record point requires the explicit record(table) conversion.
    fn contains_table(ty: &Type) -> bool {
        match ty {
            Type::Table { .. } => true,
            Type::Record(fields) => fields.iter().any(|(_, ty)| contains_table(ty)),
            _ => false,
        }
    }
    if e.type_of(v_id).is_some_and(contains_table) {
        return Err(EmitError::at(id, "'in' over a table point is unsupported"));
    }
    let point = e.lower_value(v_id)?;
    lower_membership(e, id, &point, set_id)
}

/// The fields of a record set `cartprod(name = S, …)`, by name.
fn record_set_fields(e: &Emitter, set_id: NodeId) -> Option<Vec<(Symbol, NodeId)>> {
    let Node::Call(c) = e.node(set_id) else {
        return None;
    };
    (matches!(c.head, CallHead::Builtin(s) if e.resolve(s) == "cartprod")
        && c.args.is_empty()
        && !c.named.is_empty())
    .then(|| c.named.iter().map(|n| (n.name, n.value)).collect())
}

fn lower_membership(
    e: &mut Emitter,
    id: NodeId,
    point: &Lowered,
    set_id: NodeId,
) -> Result<Value, EmitError> {
    let set_id = e.resolve_ref_one(set_id);

    // §03: a record lies in `cartprod(name = S, …)` when each field lies in the set
    // of the same name, so the record needs no tensor form.
    if let Some(sets) = record_set_fields(e, set_id) {
        let Lowered::Record(fields) = point else {
            return Err(EmitError::at(
                id,
                "'in' over a record set needs a record point",
            ));
        };
        if fields.len() != sets.len() {
            return Err(EmitError::at(
                id,
                "'in' over a record set: the point and the set have different fields",
            ));
        }
        let mut members = Vec::with_capacity(sets.len());
        for (name, set) in sets {
            let Some((_, field)) = fields.iter().find(|(n, _)| n == e.resolve(name)) else {
                return Err(EmitError::at(
                    id,
                    format!(
                        "'in' over a record set: the point has no field `{}`",
                        e.resolve(name)
                    ),
                ));
            };
            members.push(lower_membership(e, id, field, set)?);
        }
        return members
            .into_iter()
            .reduce(|a, b| e.and(&a, &b))
            .ok_or_else(|| EmitError::at(id, "'in' over an empty record set is unsupported"));
    }

    let Lowered::Tensor(v) = point else {
        return Err(EmitError::at(
            id,
            "'in' with a record point needs a record set",
        ));
    };

    if let Some(sets) = positional_sets(e, set_id) {
        let pending = sets.iter().rev().copied().collect();
        return product_membership(e, id, v, pending);
    }

    // §03 `cartpow(S, size)`: "the Cartesian power of `S` with shape `size`" —
    // membership holds when EVERY cell is in `S`, so the per-cell predicate is
    // all-reduced to the scalar `i1` the enclosing `ifelse` needs.
    if let Some((elem_id, n_id)) = cartpow_parts(e, set_id) {
        let len = membership_vector_len(e, id, v, "cartpow")?;
        // A literal power that disagrees with the point's own static length is a
        // type error upstream, not something to lower against one of the two.
        if let (Node::Lit(Scalar::Int(n)), Some(len)) = (e.node(n_id), len)
            && (*n < 0 || (*n as u64) != len)
        {
            return Err(EmitError::at(
                id,
                format!("'in' over cartpow({n}): point has length {len}"),
            ));
        }
        let set = classify_elem_set(e, id, elem_id)?;
        let per_cell = elem_membership(e, id, v, set)?;
        return Ok(e.reduce_boolean("stablehlo.and", "true", &per_cell));
    }

    if let Some((set, n_id)) = vector_set_parts(e, set_id) {
        return vector_set_membership(e, id, v, set, n_id);
    }

    if let Some(n_id) = corr_cholesky_size(e, set_id) {
        return corr_cholesky_membership(e, id, v, n_id);
    }

    let set = classify_elem_set(e, id, set_id)?;
    elem_membership(e, id, v, set)
}

/// A batch prefix belongs to the caller, outside the point tested by `in`.
fn membership_vector_len(
    e: &Emitter,
    id: NodeId,
    v: &Value,
    set: &str,
) -> Result<Option<u64>, EmitError> {
    match e.cell_ty(v) {
        MlirTy::Ranked(dims) if dims.len() == 1 => Ok(dims[0]),
        other => Err(EmitError::at(
            id,
            format!("'in' over {set}: only a rank-1 (vector) point is supported, got {other:?}"),
        )),
    }
}

fn positional_sets<'a>(e: &'a Emitter, set: NodeId) -> Option<&'a [NodeId]> {
    let Node::Call(c) = e.node(set) else {
        return None;
    };
    (c.head == CallHead::Builtin(BuiltinId::Cartprod) && c.named.is_empty()).then_some(&c.args)
}

/// §03: a positional product concatenates the members of its component sets.
/// Walk nested products in order, consuming each leaf's width exactly once.
fn product_membership(
    e: &mut Emitter,
    id: NodeId,
    v: &Value,
    mut pending: Vec<NodeId>,
) -> Result<Value, EmitError> {
    let Some(len) = membership_vector_len(e, id, v, "cartprod")? else {
        return Err(EmitError::at(
            id,
            "'in' over cartprod needs a statically sized vector",
        ));
    };
    let mismatch = || {
        EmitError::at(
            id,
            format!("'in' over cartprod: component sizes do not match point length {len}"),
        )
    };
    let mut start = 0u64;
    let mut members = Vec::with_capacity(pending.len());
    while let Some(set) = pending.pop() {
        let set = e.resolve_ref_one(set);
        if let Some(parts) = positional_sets(e, set) {
            pending.extend(parts.iter().rev().copied());
            continue;
        }
        let size = cartpow_parts(e, set)
            .map(|(_, size)| size)
            .or_else(|| vector_set_parts(e, set).map(|(_, size)| size));
        let point = if let Some(size) = size {
            let width = crate::arrays::fixed_vector_extent(e, size, "cartprod")?;
            let end = start
                .checked_add(width)
                .filter(|&n| n <= len)
                .ok_or_else(mismatch)?;
            let block = slice_outer_axis(e, id, v, start, end)?;
            start = end;
            block
        } else {
            if start >= len {
                return Err(mismatch());
            }
            let index = e.int_value_const(start as i64);
            start += 1;
            e.gather_cells(v, &index, 0)
        };
        members.push(lower_membership(e, id, &Lowered::Tensor(point), set)?);
    }
    if start != len {
        return Err(mismatch());
    }
    members
        .into_iter()
        .reduce(|a, b| e.and(&a, &b))
        .ok_or_else(|| EmitError::at(id, "'in' over an empty cartprod is unsupported"))
}

/// The §03 sets of real n-vectors that `in` tests as a whole.
#[derive(Clone, Copy)]
enum VectorSet {
    /// §03 "Standard simplex": entries `>= 0` summing to 1.
    StdSimplex,
    /// §03 "Ordered vectors": strictly increasing entries.
    Ordered,
    /// §03 "Zero-sum vectors": entries summing to 0.
    ZeroSum,
}

/// Destructure `stdsimplex(n)`, `ordered(n)` or `zerosum(n)`; `None` otherwise.
fn vector_set_parts(e: &Emitter, set_id: NodeId) -> Option<(VectorSet, NodeId)> {
    let Node::Call(c) = e.node(set_id) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    let set = match e.resolve(sym) {
        "stdsimplex" => VectorSet::StdSimplex,
        "ordered" => VectorSet::Ordered,
        "zerosum" => VectorSet::ZeroSum,
        _ => return None,
    };
    match &c.args[..] {
        [n] if c.named.is_empty() => Some((set, *n)),
        _ => None,
    }
}

/// Membership of a rank-1 point in a [`VectorSet`], all-reduced to one `i1`.
///
/// Affine sums tolerate reduction and chart roundoff: `8*n*epsilon` times
/// `max(sum(abs(x)), abs(target))`. There is no absolute unit floor for zero-sum
/// vectors, so membership remains invariant under rescaling. Non-finite sums
/// refuse instead of passing the indeterminate `inf <= inf` comparison.
fn vector_set_membership(
    e: &mut Emitter,
    id: NodeId,
    v: &Value,
    set: VectorSet,
    n_id: NodeId,
) -> Result<Value, EmitError> {
    let Some(len) = membership_vector_len(e, id, v, "a vector set")? else {
        return Err(EmitError::at(
            id,
            "'in' over a vector set: the point's length must be static",
        ));
    };
    if let Node::Lit(Scalar::Int(n)) = e.node(n_id)
        && (*n < 0 || *n as u64 != len)
    {
        return Err(EmitError::at(
            id,
            format!("'in' over a vector set of size {n}: point has length {len}"),
        ));
    }
    let real = e.compare("EQ", v, v);
    let per_cell = match set {
        VectorSet::ZeroSum => real,
        VectorSet::StdSimplex => {
            let zero = e.constant_like(0.0, v);
            e.compare("GE", v, &zero)
        }
        VectorSet::Ordered if len < 2 => real,
        VectorSet::Ordered => {
            // `NaN` makes a difference `NaN`, and `NaN > 0` is false.
            let upper = slice_outer_axis(e, id, v, 1, len)?;
            let lower = slice_outer_axis(e, id, v, 0, len - 1)?;
            let gap = e.sub(&upper, &lower);
            let zero = e.constant_like(0.0, &gap);
            e.compare("GT", &gap, &zero)
        }
    };
    let mut membership = e.reduce_boolean("stablehlo.and", "true", &per_cell);
    if matches!(set, VectorSet::StdSimplex | VectorSet::ZeroSum) {
        let coordinates = e.convert(v, ElemKind::Real);
        let sum = e.reduce_sum(&coordinates);
        let absolute = e.abs(&coordinates);
        let magnitude = e.reduce_sum(&absolute);
        let target = e.scalar(if matches!(set, VectorSet::StdSimplex) {
            1.0
        } else {
            0.0
        });
        let difference = e.sub(&sum, &target);
        let residual = e.abs(&difference);
        let scale = e.max(&magnitude, &target);
        let epsilon = match e.dtype() {
            crate::Dtype::F32 => f64::from(f32::EPSILON),
            crate::Dtype::F64 => f64::EPSILON,
        };
        let rounding = e.scalar(8.0 * len as f64 * epsilon);
        let tolerance = e.mul(&rounding, &scale);
        let on_plane = e.compare("LE", &residual, &tolerance);
        let infinity = e.scalar(f64::INFINITY);
        let finite = e.compare("LT", &scale, &infinity);
        let valid = e.and(&on_plane, &finite);
        membership = e.and(&membership, &valid);
    }
    if matches!(e.node(n_id), Node::Lit(Scalar::Int(_))) {
        return Ok(membership);
    }
    let declared_size = e.lower_node(n_id)?;
    let point_size = e.int_value_const(len as i64);
    let size_matches = e.compare("EQ", &declared_size, &point_size);
    Ok(e.and(&membership, &size_matches))
}

/// The size argument of the fork's `corrcholesky(n)`; `None` for any other set.
fn corr_cholesky_size(e: &Emitter, set_id: NodeId) -> Option<NodeId> {
    let Node::Call(c) = e.node(set_id) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    match &c.args[..] {
        [n] if e.resolve(sym) == "corrcholesky" && c.named.is_empty() => Some(*n),
        _ => None,
    }
}

/// Membership of an n×n point in `corrcholesky(n)`, the support of §08
/// LKJCholesky: one `i1` per batch cell, all-reduced over the matrix.
///
/// The predicate is LKJCholesky's own support check
/// ([`crate::registry::corr_cholesky_support`]), so `in`, `Lebesgue(support =
/// corrcholesky(n))` and the LKJCholesky density agree on every point: an
/// exactly zero upper triangle, a positive diagonal and unit row norms within
/// a precision-scaled rounding tolerance. Unlike the affine vector sets, the
/// unit-norm equality is checked (to that tolerance): the density's diagonal
/// is read from the point, so a point off the manifold would score as if on it.
fn corr_cholesky_membership(
    e: &mut Emitter,
    id: NodeId,
    v: &Value,
    n_id: NodeId,
) -> Result<Value, EmitError> {
    let n = match e.cell_ty(v) {
        MlirTy::Ranked(dims) if dims.len() == 2 => match (dims[0], dims[1]) {
            (Some(rows), Some(cols)) if rows == cols => rows,
            (Some(rows), Some(cols)) => {
                return Err(EmitError::at(
                    id,
                    format!("'in' over corrcholesky: the point is {rows}x{cols}, not square"),
                ));
            }
            _ => {
                return Err(EmitError::at(
                    id,
                    "'in' over corrcholesky: the point's shape must be static",
                ));
            }
        },
        other => {
            return Err(EmitError::at(
                id,
                format!(
                    "'in' over corrcholesky: only a rank-2 (matrix) point is supported, got {other:?}"
                ),
            ));
        }
    };
    if let Node::Lit(Scalar::Int(size)) = e.node(n_id)
        && (*size < 0 || *size as u64 != n)
    {
        return Err(EmitError::at(
            id,
            format!("'in' over corrcholesky({size}): the point is {n}x{n}"),
        ));
    }
    let coordinates = e.convert(v, ElemKind::Real);
    let (membership, _) = crate::registry::corr_cholesky_support(e, &coordinates, n);
    if matches!(e.node(n_id), Node::Lit(Scalar::Int(_))) {
        return Ok(membership);
    }
    let declared_size = e.lower_node(n_id)?;
    let point_size = e.int_value_const(n as i64);
    let size_matches = e.compare("EQ", &declared_size, &point_size);
    Ok(e.and(&membership, &size_matches))
}

/// Simplex support of one vector cell, retaining independent batch axes.
pub(crate) fn simplex_membership(
    e: &mut Emitter,
    id: NodeId,
    v: &Value,
) -> Result<Value, EmitError> {
    let MlirTy::Ranked(dims) = e.cell_ty(v) else {
        return Err(EmitError::at(id, "simplex membership requires a vector"));
    };
    let [Some(n)] = dims.as_slice() else {
        return Err(EmitError::at(
            id,
            "simplex membership requires a static vector",
        ));
    };
    let zero = e.constant_like(0.0, v);
    let nonnegative = e.compare("GE", v, &zero);
    let nonnegative = e.reduce_boolean("stablehlo.and", "true", &nonnegative);
    let total = e.reduce_sum(v);
    let magnitude = e.abs(v);
    let magnitude = e.reduce_sum(&magnitude);
    let one = e.scalar(1.0);
    let difference = e.sub(&total, &one);
    let difference = e.abs(&difference);
    let scale = e.max(&magnitude, &one);
    let epsilon = match e.dtype() {
        crate::Dtype::F32 => f64::from(f32::EPSILON),
        crate::Dtype::F64 => f64::EPSILON,
    };
    let rounding = e.scalar(8.0 * *n as f64 * epsilon);
    let tolerance = e.mul(&rounding, &scale);
    let near = e.compare("LE", &difference, &tolerance);
    let infinity = e.scalar(f64::INFINITY);
    let finite = e.compare("LT", &scale, &infinity);
    let valid = e.and(&near, &finite);
    Ok(e.and(&valid, &nonnegative))
}

/// The membership predicate for one [`ElemSet`], elementwise at `v`'s shape.
///
/// `interval(lo, hi)` lowers to two separate comparisons, `v ≥ lo` and
/// `v ≤ hi`, ANDed together. NOT the algebraic identity `(v - lo) · (hi - v)
/// ≥ 0`: that product is `0 · inf = NaN` at `v = lo` when `hi` is infinite,
/// so `interval(lo, inf)` mis-lowered FALSE at its own closed lower bound —
/// `truncate(Normal, interval(0, inf))` scored `-inf` at `y = 0` where the
/// finite half-normal density is owed (measured, Enzyme-JAX f32; see
/// `flatppl-dev/TODO-flatppl-rust.md`'s `ge`/`le` follow-up).
///
/// `posreals`/`nonnegreals` lower to one comparison against zero, and the
/// DIRECTION is not interchangeable: §03 makes `posreals` $(0, +\infty]$ (open
/// at zero, so `GT`) and `nonnegreals` $[0, +\infty]$ (closed, so `GE`). Both
/// admit `+inf` (§03 "Note on infinities"), which both directions already
/// accept; `NaN` compares false in either, i.e. is outside the set.
fn elem_membership(
    e: &mut Emitter,
    id: NodeId,
    v: &Value,
    set: ElemSet,
) -> Result<Value, EmitError> {
    if matches!(set, ElemSet::Complexes) {
        let (re, im) = crate::complex::split(e, v);
        let re = e.abs(&re);
        let im = e.abs(&im);
        let inf = e.inf_like(&re);
        let real = e.compare("LT", &re, &inf);
        let imaginary = e.compare("LT", &im, &inf);
        return Ok(e.and(&real, &imaginary));
    }
    if v.elem == ElemKind::Complex {
        let zero = e.constant_like(0.0, v);
        return Ok(e.compare("NE", &zero, &zero));
    }
    match set {
        ElemSet::Complexes => unreachable!("handled above"),
        ElemSet::Reals => Ok(e.compare("EQ", v, v)),
        ElemSet::PosReals => {
            let zero = e.constant_like(0.0, v);
            Ok(e.compare("GT", v, &zero))
        }
        ElemSet::NonNegReals => {
            let zero = e.constant_like(0.0, v);
            Ok(e.compare("GE", v, &zero))
        }
        ElemSet::UnitInterval => {
            let zero = e.constant_like(0.0, v);
            let one = e.constant_like(1.0, v);
            let above = e.compare("GE", v, &zero);
            let below = e.compare("LE", v, &one);
            Ok(e.and(&above, &below))
        }
        ElemSet::Integers | ElemSet::PosIntegers | ElemSet::NonNegIntegers => {
            let integral = if matches!(v.elem, ElemKind::Int) {
                e.compare("EQ", v, v)
            } else {
                // floor(inf) == inf, so finiteness is a separate test.
                let floor = e.floor(v);
                let whole = e.compare("EQ", &floor, v);
                let magnitude = e.abs(v);
                let infinity = e.constant_like(f64::INFINITY, v);
                let finite = e.compare("LT", &magnitude, &infinity);
                e.and(&whole, &finite)
            };
            let lower = match set {
                ElemSet::PosIntegers => 1.0,
                ElemSet::NonNegIntegers => 0.0,
                _ => return Ok(integral),
            };
            let lower = e.constant_like(lower, v);
            let above = e.compare("GE", v, &lower);
            Ok(e.and(&integral, &above))
        }
        ElemSet::Interval(lo_id, hi_id) => {
            let lo = e.lower_node(lo_id)?;
            let hi = e.lower_node(hi_id)?;
            let lo = broadcast_to(e, id, &lo, v)?;
            let hi = broadcast_to(e, id, &hi, v)?;
            let above_lo = e.compare("GE", v, &lo);
            let below_hi = e.compare("LE", v, &hi);
            Ok(e.and(&above_lo, &below_hi))
        }
    }
}

/// Classify `S` as an [`ElemSet`], refusing any other set expression.
///
/// One `(%ref self x)` level is resolved first: a support set is usually a named
/// binding (`window = interval(0.0, 10.0)`), and the determiniser's `in(v, S)`
/// gates carry that ref rather than the interval it names.
fn classify_elem_set(e: &Emitter, id: NodeId, set_id: NodeId) -> Result<ElemSet, EmitError> {
    let set_id = e.resolve_ref_one(set_id);
    let refuse = || {
        EmitError::at(
            id,
            "'in': only an interval(lo, hi), reals, complexes, posreals, nonnegreals, unitinterval, \
             integers, posintegers or nonnegintegers set is supported (optionally under one \
             cartpow), or stdsimplex(n), ordered(n), zerosum(n) or corrcholesky(n)",
        )
    };
    match e.node(set_id) {
        Node::Const(_) => match e.const_ref(set_id) {
            Some(ConstRef::Builtin(BuiltinId::Reals)) => Ok(ElemSet::Reals),
            Some(ConstRef::Builtin(BuiltinId::Complexes)) => Ok(ElemSet::Complexes),
            Some(ConstRef::Builtin(BuiltinId::Posreals)) => Ok(ElemSet::PosReals),
            Some(ConstRef::Builtin(BuiltinId::Nonnegreals)) => Ok(ElemSet::NonNegReals),
            Some(ConstRef::Builtin(BuiltinId::Unitinterval)) => Ok(ElemSet::UnitInterval),
            Some(ConstRef::Builtin(BuiltinId::Integers)) => Ok(ElemSet::Integers),
            Some(ConstRef::Builtin(BuiltinId::Posintegers)) => Ok(ElemSet::PosIntegers),
            Some(ConstRef::Builtin(BuiltinId::Nonnegintegers)) => Ok(ElemSet::NonNegIntegers),
            _ => Err(refuse()),
        },
        Node::Call(c) => match c.head {
            CallHead::Builtin(sym) if e.resolve(sym) == "interval" => args_exact::<2>(id, &c.args)
                .map(|[lo, hi]| ElemSet::Interval(lo, hi))
                .map_err(|_| refuse()),
            _ => Err(refuse()),
        },
        _ => Err(refuse()),
    }
}

/// Destructure `cartpow(S, n)` into `(S, n)`; `None` for anything else.
fn cartpow_parts(e: &Emitter, set_id: NodeId) -> Option<(NodeId, NodeId)> {
    match e.node(set_id) {
        Node::Call(c) => match c.head {
            CallHead::Builtin(sym) if e.resolve(sym) == "cartpow" && c.args.len() == 2 => {
                Some((c.args[0], c.args[1]))
            }
            _ => None,
        },
        _ => None,
    }
}

/// The one place the emitter's copy of the §07 collection-domain table is checked
/// against inference's. A unit test rather than an integration one, because
/// [`COLLECTION_DOMAIN_HEADS`] is `pub(crate)` and `flatppl-infer` is a dev-dependency:
/// both are in scope here and neither is in scope from `tests/`.
#[cfg(test)]
mod collection_domain_sync_tests {
    /// Head for head, section for section, domain cell for domain cell. A head added to
    /// one side only is how the mislowering this table closes survived in the first
    /// place: the emitter lowered a family inference never typed.
    #[test]
    fn the_head_table_matches_infers() {
        assert_eq!(
            super::COLLECTION_DOMAIN_HEADS,
            flatppl_infer::collection_domain_heads(),
            "crates/stablehlo/src/ops.rs's COLLECTION_DOMAIN_HEADS has drifted from \
             crates/infer/src/ops.rs's — a head, section or domain cell differs"
        );
    }

    /// §04 names exactly ten eligible built-ins, and the remedy sentence offers
    /// `aggregate` only for those. A head added here that §04 does not admit turns the
    /// remedy into a pointer at a second refusal.
    #[test]
    fn the_aggregate_eligible_list_matches_04() {
        assert_eq!(
            super::AGGREGATE_ELIGIBLE_REDUCTIONS,
            flatppl_infer::aggregate_eligible_reductions(),
            "the two AGGREGATE_ELIGIBLE_REDUCTIONS lists have drifted"
        );
        for head in super::AGGREGATE_ELIGIBLE_REDUCTIONS {
            assert!(
                super::collection_domain_head(head).is_some(),
                "`{head}` is §04-eligible but missing from COLLECTION_DOMAIN_HEADS"
            );
        }
        // §07 "Cumulative operations" states the four scans "are not eligible
        // reductions for multi-axis aggregation", so none may leak into the list.
        for head in [
            "cumsum", "cumprod", "cummax", "cummin", "l2norm", "softmax", "quantile",
        ] {
            assert!(
                !super::AGGREGATE_ELIGIBLE_REDUCTIONS.contains(&head),
                "`{head}` is not one of §04's ten eligible built-ins"
            );
        }
    }

    /// The remedy must never name a spelling that is itself an error. `quantile` is
    /// §07's one two-argument row in the table, so `quantile(v)` would be an arity error.
    #[test]
    fn the_remedy_names_a_callable_spelling() {
        assert!(super::collection_domain_remedy("quantile").contains("`quantile(v, p)`"));
        assert!(!super::collection_domain_remedy("quantile").contains("aggregate"));
        let sum = super::collection_domain_remedy("sum");
        assert!(sum.contains("`sum(v)`") && sum.contains("aggregate(sum, [.i]"));
        let norm = super::collection_domain_remedy("l2norm");
        assert!(norm.contains("`l2norm(v)`") && !norm.contains("aggregate"));
    }
}
