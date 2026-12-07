//! Local derivatives for pivoted LU and reduced QR.

use super::*;
use flatppl_core::BuiltinId;
use flatppl_core::StdModule;
use flatppl_core::graph;

pub(super) fn check_types(module: &Module, step: &Step<'_>) -> Result<(), Error> {
    if let [input] = step.args.as_slice()
        && let Some((rows, cols)) = tensor::real_shape(module, *input).and_then(matrix_shape)
        && (if step.op == "lu" {
            rows == cols
        } else {
            rows >= cols
        })
        && matches!(module.type_of(step.node), Some(ty @ Type::Record(_)) if record::is_differentiable(ty))
    {
        return Ok(());
    }
    Err(Error::new(
        Some(step.node),
        format!(
            "`{}` AD needs fixed real matrices and decomposition factors",
            step.op
        ),
    ))
}

fn right_solve(m: &mut Module, tri: NodeId, a: NodeId, upper: NodeId, adjoint: bool) -> NodeId {
    let a = transpose(m, a);
    let upper = if adjoint { upper } else { transpose(m, upper) };
    let solution = triangular_call(m, tri, upper, a, !adjoint, false);
    transpose(m, solution)
}

pub(in crate::linalg) fn field(m: &mut Module, value: NodeId, name: &str) -> NodeId {
    let name = m.intern(name);
    record::project(m, value, name)
}

fn diagonal_nonzero(m: &mut Module, a: NodeId) -> NodeId {
    let diagonal = graph::call(m, BuiltinId::Diag, &[a]);
    let magnitude = tensor::broadcast(m, BuiltinId::Abs, &[diagonal]);
    let minimum = graph::call(m, BuiltinId::Minimum, &[magnitude]);
    let zero = real(m, 0.0);
    graph::call(m, BuiltinId::Lt, &[zero, minimum])
}

pub(in crate::linalg) fn guarded(m: &mut Module, value: NodeId, valid: NodeId) -> NodeId {
    let nan = real(m, f64::NAN);
    tensor::broadcast(m, BuiltinId::Ifelse, &[valid, value, nan])
}

fn named_factors(m: &mut Module, fields: &[(&str, NodeId)]) -> NodeId {
    let fields = fields
        .iter()
        .map(|&(name, value)| (m.intern(name), value))
        .collect::<Vec<_>>();
    record::build_named(m, BuiltinId::Record, &fields)
}

pub(crate) fn factorization_part(
    emitter: &mut Emitter,
    step: &Step<'_>,
    bar: NodeId,
    forward: bool,
) -> Option<NodeId> {
    let [a] = *step.args.as_slice() else {
        return None;
    };
    let (rows, cols) = matrix_shape(tensor::real_shape(&emitter.module, a)?)?;
    let m = &mut emitter.module;
    let tri = if step.op == "lu" {
        let callee = callee(m, step.node)?;
        member(m, callee, SOLVE_TRIANGULAR)?
    } else {
        let alias = flatppl_core::graph::standard_module_alias(
            m,
            StdModule::ExtLinearAlgebra,
            "__ext_linear_algebra",
        );
        flatppl_core::graph::member_ref(m, alias, SOLVE_TRIANGULAR)
    };
    let output = emitter.primal(step.node);
    let m = &mut emitter.module;
    Some(if step.op == "lu" {
        lu_part(m, output, bar, rows, tri, forward)
    } else {
        qr_part(m, output, bar, (rows, cols), tri, forward)
    })
}

fn lu_part(
    m: &mut Module,
    output: NodeId,
    bar: NodeId,
    n: i64,
    tri: NodeId,
    forward: bool,
) -> NodeId {
    let p = field(m, output, "P");
    let l = field(m, output, "L");
    let u = field(m, output, "U");
    let candidates = triangle(m, l, n, true, true);
    let magnitude = tensor::broadcast(m, BuiltinId::Abs, &[candidates]);
    let largest = graph::call(m, BuiltinId::Maximum, &[magnitude]);
    let one = real(m, 1.0);
    // Subdiagonal entries are candidate-to-pivot ratios. A unit magnitude
    // identifies a tie in partial pivoting at that step.
    let unique = graph::call(m, BuiltinId::Lt, &[largest, one]);
    let invertible = diagonal_nonzero(m, u);
    let valid = graph::call(m, BuiltinId::Land, &[unique, invertible]);
    if forward {
        let pa = product(m, p, bar);
        let ly = triangular_call(m, tri, l, pa, true, true);
        let y = right_solve(m, tri, ly, u, false);
        let lower = triangle(m, y, n, true, true);
        let upper = triangle(m, y, n, false, false);
        let dl = product(m, l, lower);
        let du = product(m, upper, u);
        let dl = guarded(m, dl, valid);
        let du = guarded(m, du, valid);
        let zero = real(m, 0.0);
        let n = tensor::int(m, n);
        let dims = graph::call(m, BuiltinId::Vector, &[n, n]);
        let dp = graph::call(m, BuiltinId::Fill, &[zero, dims]);
        let dp = guarded(m, dp, valid);
        named_factors(m, &[("P", dp), ("L", dl), ("U", du)])
    } else {
        let dl = field(m, bar, "L");
        let du = field(m, bar, "U");
        let lt = transpose(m, l);
        let ut = transpose(m, u);
        let lower = product(m, lt, dl);
        let lower = triangle(m, lower, n, true, true);
        let upper = product(m, du, ut);
        let upper = triangle(m, upper, n, false, false);
        let y = graph::call(m, BuiltinId::Add, &[lower, upper]);
        let x = triangular_call(m, tri, lt, y, false, true);
        let x = right_solve(m, tri, x, u, true);
        let pt = transpose(m, p);
        let x = product(m, pt, x);
        guarded(m, x, valid)
    }
}

// Peel the native Householder reflectors from thin Q. In the current
// reflector's coordinates, Q[k,k] is the original pivot divided by R[k,k].
// A zero pivot can switch the returned column signs under perturbation.
fn qr_signs_regular(m: &mut Module, q: NodeId, rows: i64, cols: i64) -> NodeId {
    let axis = indices(m, 1, rows);
    let all = m.intern("all");
    let all = m.alloc(Node::Const(all));
    let mut regular = m.alloc(Node::Lit(Scalar::Bool(true)));
    let mut peeled = q;
    let zero = real(m, 0.0);
    let one = real(m, 1.0);
    let two = real(m, 2.0);
    for k in 1..=cols {
        let index = tensor::int(m, k);
        let pivot = graph::call(m, BuiltinId::Get, &[peeled, index, index]);
        let pivot_zero = graph::call(m, BuiltinId::Iszero, &[pivot]);
        let pivot_nonzero = graph::call(m, BuiltinId::Lnot, &[pivot_zero]);
        regular = graph::call(m, BuiltinId::Land, &[regular, pivot_nonzero]);
        if k == cols {
            break;
        }
        let vector = graph::call(m, BuiltinId::Get, &[peeled, all, index]);
        let at = tensor::broadcast(m, BuiltinId::Equal, &[axis, index]);
        let basis = tensor::broadcast(m, BuiltinId::Ifelse, &[at, one, zero]);
        let w = graph::call(m, BuiltinId::Sub, &[basis, vector]);
        let norm_squared = math::dot(m, w, w);
        let factor = graph::call(m, BuiltinId::Divide, &[two, norm_squared]);
        let w = column(m, w);
        let wt = transpose(m, w);
        let projection = product(m, wt, peeled);
        let correction = product(m, w, projection);
        let correction = product(m, factor, correction);
        peeled = graph::call(m, BuiltinId::Sub, &[peeled, correction]);
    }
    regular
}

fn qr_part(
    m: &mut Module,
    output: NodeId,
    bar: NodeId,
    shape: (i64, i64),
    tri: NodeId,
    forward: bool,
) -> NodeId {
    let (rows, n) = shape;
    let q = field(m, output, "Q");
    let r = field(m, output, "R");
    let qt = transpose(m, q);
    let rt = transpose(m, r);
    let invertible = diagonal_nonzero(m, r);
    let signs_regular = qr_signs_regular(m, q, rows, n);
    let valid = graph::call(m, BuiltinId::Land, &[invertible, signs_regular]);
    // For F = dA R^-1 and C = Q^T F, dQ = F - Q K and dR = K R,
    // where K is C minus its strictly lower, skew-symmetric part.
    if forward {
        let f = right_solve(m, tri, bar, r, false);
        let c = product(m, qt, f);
        let lower = triangle(m, c, n, true, true);
        let upper = triangle(m, c, n, false, false);
        let lower_t = transpose(m, lower);
        let k = graph::call(m, BuiltinId::Add, &[upper, lower_t]);
        let qk = product(m, q, k);
        let dq = graph::call(m, BuiltinId::Sub, &[f, qk]);
        let dr = product(m, k, r);
        let dq = guarded(m, dq, valid);
        let dr = guarded(m, dr, valid);
        named_factors(m, &[("Q", dq), ("R", dr)])
    } else {
        let dq = field(m, bar, "Q");
        let dr = field(m, bar, "R");
        let right = product(m, dr, rt);
        let left = product(m, qt, dq);
        let dk = graph::call(m, BuiltinId::Sub, &[right, left]);
        let upper = triangle(m, dk, n, false, false);
        let strict_upper = triangle(m, dk, n, false, true);
        let strict_lower = transpose(m, strict_upper);
        let dc = graph::call(m, BuiltinId::Add, &[upper, strict_lower]);
        let qdc = product(m, q, dc);
        let df = graph::call(m, BuiltinId::Add, &[dq, qdc]);
        let da = right_solve(m, tri, df, r, true);
        guarded(m, da, valid)
    }
}
