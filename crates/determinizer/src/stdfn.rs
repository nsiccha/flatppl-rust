//! Lower a §09 standard-module FUNCTION member call in a VALUE position into a
//! base-op subtree.
//!
//! Spec §09 "Standard modules" gives each of these members a closed form over the
//! `base` module's own deterministic operations (§07 "Built-in functions"). A
//! member call parses as a USER-headed call whose callee is a
//! `(%ref <alias> member)`. Portable FlatPDL expands these calls; a backend may
//! explicitly retain a supported member for its own semantic lowering.
//!
//! This is the FUNCTION counterpart to the constructor-tag path: a §09
//! DISTRIBUTION member keeps its module-qualified call and becomes a kernel tag in
//! `density::split_kernel_constructor`. A function member is not a measure, so it
//! must be inlined here instead.
//!
//! ## Why the pass runs before the measure-reduction loop
//!
//! A member call feeds an ordinary value — typically a distribution parameter
//! (`Normal(mu = hep.interp_pwlin(...), ...)`). Inlining it before the loop leaves
//! the loop and the density lowering looking at base ops only, so no downstream
//! path needs to know §09 exists.
//!
//! ## Members without a base-op form
//!
//! A member with no base-op form (`special-functions`, `ext-linear-algebra`, the
//! higher-order `distances` members) is left ALONE here.
//! FlatPDL keeps the call and its `standard_module` binding, and each engine
//! lowers or refuses the member itself.
//!
//! A member this pass does implement, but whose call shape it cannot read (invalid
//! arguments, wrong arity, or a shape outside the portable profile), is likewise left alone.

use flatppl_core::graph;
use std::collections::{HashMap, HashSet};

use flatppl_core::graph::callee_member;
use flatppl_core::{
    BuiltinId, Call, CallHead, Inputs, MemberId, Module, Node, NodeId, Ref, RefNs, Scalar,
    ScalarType, Type,
};

use crate::density::resolve_ref;
use crate::refuse::RefuseError;

mod distances;
mod orthogonal;
mod pyhf;
mod spline_basis;
mod spline_interpolation;
mod splines;

/// Expand a spline member into its tensor expression and domain predicate.
/// Backends retaining the call can attach their runtime error status.
pub fn expand_spline(m: &mut Module, args: &[NodeId], member: &str) -> Option<(NodeId, NodeId)> {
    match member {
        "interp_linear" | "interp_cubic" | "interp_pchip" => {
            spline_interpolation::lower(m, args, member)
        }
        _ => spline_basis::lower(m, args, member),
    }
}

/// Barrier polynomials $\chi_\ell$ for [`blatt_weisskopf`], ascending in $z$.
///
/// §09 spells $\chi_0..\chi_3$ and says the family continues through $\ell = 7$,
/// which is the range it declares the function defined over. The remaining four
/// come from the identity $\chi_\ell(x^2) = x^{2\ell+2}(j_\ell(x)^2 +
/// y_\ell(x)^2)$ over the spherical Bessel functions — the maths behind the
/// Blatt-Weisskopf factor, not another engine's table. The same identity
/// reproduces §09's own four exactly. Every entry is an integer below $2^{53}$,
/// so none is rounded.
const BARRIER_CHI: [&[f64]; 8] = [
    &[1.0],
    &[1.0, 1.0],
    &[9.0, 3.0, 1.0],
    &[225.0, 45.0, 6.0, 1.0],
    &[11025.0, 1575.0, 135.0, 10.0, 1.0],
    &[893025.0, 99225.0, 6300.0, 315.0, 15.0, 1.0],
    &[108056025.0, 9823275.0, 496125.0, 18900.0, 630.0, 21.0, 1.0],
    &[
        18261468225.0,
        1404728325.0,
        58939650.0,
        1819125.0,
        47250.0,
        1134.0,
        28.0,
        1.0,
    ],
];

/// Rewrite every lowerable §09 function-member call in `m` into base ops.
///
/// Iterates to a fixed point: a replacement subtree carries the original call's
/// ARGUMENTS over unchanged, so a member call nested inside another member call's
/// argument (`hep.kallen(hep.kallen(x, y, z), y, z)`) surfaces as a top-level
/// target on the next pass. Each pass replaces at least one call and introduces
/// none. Retained calls only normalize their arguments once. The number of
/// calls needing expansion or argument normalization decreases each pass.
pub(crate) fn lower_std_module_functions(
    m: &mut Module,
    options: &crate::LoweringOptions<'_>,
) -> Result<(), RefuseError> {
    let mut pyhf_functions = HashMap::new();
    for _ in 0..MAX_PASSES {
        let targets = collect_member_calls(m);
        let mut replacements: HashMap<NodeId, NodeId> = HashMap::new();
        for (id, member) in targets {
            if options.retains(member) || !has_base_op_form(member) {
                if let Some(new) = normalize_member_call(m, id, member) {
                    replacements.insert(id, new);
                }
                continue;
            }
            if let Some(new) = lower_member_call(m, id, member, &mut pyhf_functions) {
                replacements.insert(id, new);
            }
        }
        if replacements.is_empty() {
            return Ok(());
        }
        let pairs: Vec<(flatppl_core::BindingId, NodeId)> =
            m.bindings().map(|(bid, b)| (bid, b.rhs)).collect();
        for (bid, root) in pairs {
            let new =
                crate::driver::map_tree(m, root, &mut |_m, id| replacements.get(&id).copied());
            if new != root {
                m.set_binding_rhs(bid, new);
            }
        }
    }
    Ok(())
}

/// Pass bound for [`lower_std_module_functions`]. One pass per nesting level of
/// member-call-inside-member-call-argument; no realistic model nests deeply.
const MAX_PASSES: usize = 64;

/// Every `(node, member)` for a direct or broadcast call of a §09 standard-module
/// member, anywhere in a binding RHS. A `(%ref self …)` alias chain is followed on
/// the callee, so `f = hep.kallen; f(x, y, z)` is found too.
fn collect_member_calls(m: &Module) -> Vec<(NodeId, MemberId)> {
    fn walk(m: &Module, id: NodeId, seen: &mut HashSet<NodeId>, out: &mut Vec<(NodeId, MemberId)>) {
        if !seen.insert(id) {
            return;
        }
        if let Node::Call(c) = m.node(id) {
            let callee = match c.head {
                CallHead::User(callee) => Some(callee),
                CallHead::Builtin(BuiltinId::Broadcast) => c.args.first().copied(),
                _ => None,
            };
            if let Some(member) = callee.and_then(|callee| callee_member(m, callee)) {
                out.push((id, member));
            }
        }
        for child in m.node(id).children() {
            walk(m, child, seen, out);
        }
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (_bid, b) in m.bindings() {
        walk(m, b.rhs, &mut seen, &mut out);
    }
    out
}

/// Retain the resolved callee, but bind ordinary call forms once. Backend
/// lowerings then receive the catalogue's positional order, including splats.
fn normalize_member_call(m: &mut Module, id: NodeId, member: MemberId) -> Option<NodeId> {
    let (module, member) = (member.module().name(), member.member());
    let Node::Call(call) = m.node(id) else {
        return None;
    };
    let mut call = call.clone();
    let names = flatppl_infer::builtin_catalogue().module_param_names(module, member)?;
    let names: Vec<_> = names.iter().map(|name| m.intern(name)).collect();
    let offset = usize::from(matches!(call.head, CallHead::Builtin(BuiltinId::Broadcast)));
    let bound = crate::kernel::bind_call_args(m, &names, &call.args[offset..], &call.named, false)?;
    let args: Vec<_> = call.args[..offset].iter().copied().chain(bound).collect();
    if call.named.is_empty() && call.args.as_ref() == args {
        return None;
    }
    call.args = args.into();
    call.named = Box::default();
    Some(m.alloc(Node::Call(call)))
}

/// Build the base-op replacement for the member call at `id`, or `None` to leave
/// the call alone (no base-op form for this member, or a call shape this pass
/// cannot read: invalid arguments, wrong arity, or a non-literal integer degree).
fn lower_member_call(
    m: &mut Module,
    id: NodeId,
    member_id: MemberId,
    pyhf_functions: &mut pyhf::Functions,
) -> Option<NodeId> {
    let id = normalize_member_call(m, id, member_id).unwrap_or(id);
    let c = match m.node(id) {
        Node::Call(c) => c.clone(),
        _ => return None,
    };
    if let MemberId::PyhfHelpers(member) = member_id {
        let args = pyhf::ordered_args(m, &c, member.name())?;
        let broadcast = matches!(c.head, CallHead::Builtin(BuiltinId::Broadcast));
        return pyhf::lower_call(m, &args, member, broadcast, pyhf_functions);
    }
    if !c.named.is_empty() {
        return None;
    }
    if matches!(c.head, CallHead::Builtin(BuiltinId::Broadcast)) {
        return lower_member_broadcast(m, &c.args[1..], member_id);
    }
    lower_member_function(m, &c.args, member_id)
}

/// Reify the existing scalar/cell formula, leaving shape expansion to the
/// ordinary callable broadcast path. All non-literal arguments become inputs:
/// outer query locals stay outside this new scope, not accidental captures.
fn lower_member_broadcast(m: &mut Module, args: &[NodeId], member: MemberId) -> Option<NodeId> {
    let scope = m.node_count();
    let mut inputs = Vec::with_capacity(args.len());
    let mut cells = Vec::with_capacity(args.len());
    for (i, &arg) in args.iter().enumerate() {
        let label = m.intern(&format!("stdfn_arg_{i}"));
        let name = m.intern(&format!("_stdfn_{scope}_{i}_"));
        let reference = Ref {
            ns: RefNs::Local,
            name,
        };
        inputs.push((label, reference));
        let resolved = resolve_ref(m, arg).0;
        // Literal degrees must remain visible to degree-specialized formulas.
        // Keep their broadcast arguments too, preserving arity and shape checks.
        let cell = if matches!(m.node(resolved), Node::Lit(_)) {
            resolved
        } else {
            let ty = formal_type(m, arg);
            let cell = m.alloc(Node::Ref(reference));
            m.set_type(cell, ty);
            cell
        };
        cells.push(cell);
    }
    let body = lower_member_function(m, &cells, member)?;
    let head = CallHead::Builtin(flatppl_core::BuiltinId::Functionof);
    let function = m.alloc(Node::Call(Call {
        head,
        args: vec![body].into(),
        named: vec![].into(),
        inputs: Some(Inputs::Spec(inputs.into())),
    }));
    let mut mapped_args = Vec::with_capacity(args.len() + 1);
    mapped_args.push(function);
    mapped_args.extend_from_slice(args);
    Some(graph::call(m, BuiltinId::Broadcast, &mapped_args))
}

/// The type of one broadcast cell of `arg`. The identity folds trust this type,
/// so it must describe the bound argument, not the declared domain.
fn formal_type(m: &Module, arg: NodeId) -> Type {
    let resolved = resolve_ref(m, arg).0;
    match m.type_of(arg).or_else(|| m.type_of(resolved)).cloned() {
        Some(Type::Array { elem, .. } | Type::TVector { elem, .. }) => *elem,
        Some(Type::Table { columns, .. }) => Type::Record(columns),
        Some(ty) => ty,
        None => match m.node(resolved) {
            Node::Lit(Scalar::Real(_)) => Type::Scalar(ScalarType::Real),
            Node::Lit(Scalar::Int(_)) => Type::Scalar(ScalarType::Integer),
            Node::Lit(Scalar::Bool(_)) => Type::Scalar(ScalarType::Boolean),
            _ => Type::Any,
        },
    }
}

/// Whether [`lower_member_function`] expands `module.member` into base ops. Such a
/// call that survives the pass has a shape the pass cannot read, so it refuses.
/// Every other §09 function member stays a call in FlatPDL.
pub(crate) fn has_base_op_form(member: MemberId) -> bool {
    use flatppl_core::member::members::{ParticlePhysics as P, Splines};
    match member {
        // Every member of these three modules has a portable expansion.
        MemberId::PyhfHelpers(_) | MemberId::Polynomials(_) | MemberId::Distances(_) => true,
        MemberId::Splines(s) => matches!(s, Splines::ThinplateBasis | Splines::ThinplatePenalty),
        MemberId::ParticlePhysics(p) => matches!(
            p,
            P::InterpPwlin
                | P::InterpPwexp
                | P::InterpPoly2Lin
                | P::InterpPoly6Lin
                | P::InterpPoly6Exp
                | P::Kallen
                | P::BreakupMomentum
                | P::BlattWeisskopf
                | P::ResonanceBreitwigner
                | P::Wignerd
                | P::WignerD
                | P::WignerdDoublearg
                | P::WignerDDoublearg
        ),
        _ => false,
    }
}

fn lower_member_function(m: &mut Module, args: &[NodeId], member_id: MemberId) -> Option<NodeId> {
    if !has_base_op_form(member_id) {
        return None;
    }
    let member = member_id.member();
    match (member_id.module().name(), member) {
        ("pyhf-helpers", member) => pyhf::lower_function(m, args, member),
        ("splines", member) => splines::lower_function(m, args, member),
        ("distances", "minkowski" | "jensenshannon" | "pairwise_distance" | "cross_distance") => {
            distances::lower_function(m, args, member)
        }
        ("particle-physics", "interp_pwlin") => arity::<4>(args).map(|a| interp_pwlin(m, a)),
        ("particle-physics", "interp_pwexp") => arity::<4>(args).map(|a| interp_pwexp(m, a)),
        ("particle-physics", "interp_poly2_lin") => {
            arity::<4>(args).map(|a| interp_poly2_lin(m, a))
        }
        ("particle-physics", "interp_poly6_lin") => {
            arity::<4>(args).map(|a| interp_poly6_lin(m, a))
        }
        ("particle-physics", "interp_poly6_exp") => {
            arity::<4>(args).map(|a| interp_poly6_exp(m, a))
        }
        ("particle-physics", "kallen") => arity::<3>(args).map(|a| kallen(m, a)),
        ("particle-physics", "breakup_momentum") => {
            arity::<3>(args).map(|a| breakup_momentum(m, a))
        }
        ("particle-physics", "blatt_weisskopf") => {
            let a = arity::<3>(args)?;
            blatt_weisskopf(m, a)
        }
        ("particle-physics", "resonance_breitwigner") => {
            let a = arity::<7>(args)?;
            resonance_breitwigner(m, a)
        }
        ("particle-physics", "wignerd") => {
            let [j, m1, m2, cosbeta] = arity::<4>(args)?;
            let doubled = [j, m1, m2].map(|n| literal_int(m, n).and_then(|n| n.checked_mul(2)));
            wignerd(m, doubled, cosbeta)
        }
        ("particle-physics", "wignerd_doublearg") => {
            let [j, m1, m2, cosbeta] = arity::<4>(args)?;
            let doubled = [j, m1, m2].map(|n| literal_int(m, n));
            wignerd(m, doubled, cosbeta)
        }
        ("particle-physics", "wignerD") => {
            let [j, m1, m2, alpha, cosbeta, gamma] = arity::<6>(args)?;
            let doubled = [j, m1, m2].map(|n| literal_int(m, n).and_then(|n| n.checked_mul(2)));
            wigner_big_d(m, doubled, [alpha, cosbeta, gamma])
        }
        ("particle-physics", "wignerD_doublearg") => {
            let [j, m1, m2, alpha, cosbeta, gamma] = arity::<6>(args)?;
            let doubled = [j, m1, m2].map(|n| literal_int(m, n));
            wigner_big_d(m, doubled, [alpha, cosbeta, gamma])
        }
        ("polynomials", name @ ("legendre" | "hermite" | "laguerre" | "chebyshev")) => {
            let [n, x] = arity::<2>(args)?;
            orthogonal::lower(m, name, n, x)
        }
        ("distances", "euclidean") => arity::<2>(args).map(|[u, v]| {
            let d = sub(m, u, v);
            graph::call(m, BuiltinId::L2norm, &[d])
        }),
        ("distances", "squared_euclidean") => arity::<2>(args).map(|[u, v]| {
            let d = sub(m, u, v);
            let dt = graph::call(m, BuiltinId::Transpose, &[d]);
            mul(m, dt, d)
        }),
        ("distances", "manhattan") => arity::<2>(args).map(|[u, v]| {
            let d = sub(m, u, v);
            graph::call(m, BuiltinId::L1norm, &[d])
        }),
        ("distances", "chebyshev") => arity::<2>(args).map(|[u, v]| {
            let d = sub(m, u, v);
            graph::call(m, BuiltinId::Linfnorm, &[d])
        }),
        ("distances", "cosine") => arity::<2>(args).map(|[u, v]| cosine(m, u, v)),
        _ => None,
    }
}

/// The positional arguments as a fixed-size array, or `None` on an arity
/// mismatch — a call shape this pass declines rather than mislowers.
fn arity<const N: usize>(args: &[NodeId]) -> Option<[NodeId; N]> {
    args.try_into().ok()
}

/// A literal integer, written as a literal or as the negation of one (§11 "Literal
/// values" spells a negative literal `neg(<magnitude>)`).
fn literal_int(m: &Module, id: NodeId) -> Option<i64> {
    let node = resolve_ref(m, id).0;
    match m.node(node) {
        Node::Lit(Scalar::Int(n)) => Some(*n),
        Node::Call(c)
            if matches!(c.head, CallHead::Builtin(BuiltinId::Neg))
                && c.args.len() == 1
                && c.named.is_empty() =>
        {
            literal_int(m, c.args[0]).and_then(i64::checked_neg)
        }
        _ => None,
    }
}

// -- node builders ---------------------------------------------------------

/// A real literal, spelled `neg(<magnitude>)` when negative.
///
/// §11 "Literal values": a scalar literal carries no leading sign, and a negated
/// literal is the call `(neg <magnitude>)`. The FlatPIR reader enforces it, so a
/// signed `Node::Lit` here makes the emitted module unreadable — the same rule
/// `canon::fold` follows at its three fold sites. Every negative constant in this
/// module goes through here, so the rule holds by construction.
fn lit(m: &mut Module, v: f64) -> NodeId {
    if v < 0.0 {
        let magnitude = m.alloc(Node::Lit(Scalar::Real(-v)));
        return neg(m, magnitude);
    }
    m.alloc(Node::Lit(Scalar::Real(v)))
}
// Adding or subtracting zero, and multiplying or dividing by one, return `x`
// promoted to real. FlatPPL real arithmetic has no signed zero.
fn add(m: &mut Module, a: NodeId, b: NodeId) -> NodeId {
    if is_zero(m, a) {
        return promote(m, b);
    }
    if is_zero(m, b) {
        return promote(m, a);
    }
    graph::call(m, BuiltinId::Add, &[a, b])
}
fn sub(m: &mut Module, a: NodeId, b: NodeId) -> NodeId {
    if is_zero(m, b) {
        return promote(m, a);
    }
    graph::call(m, BuiltinId::Sub, &[a, b])
}
fn mul(m: &mut Module, a: NodeId, b: NodeId) -> NodeId {
    if is_one(m, a) {
        return promote(m, b);
    }
    if is_one(m, b) {
        return promote(m, a);
    }
    graph::call(m, BuiltinId::Mul, &[a, b])
}
fn divide(m: &mut Module, a: NodeId, b: NodeId) -> NodeId {
    if is_one(m, b) {
        return promote(m, a);
    }
    graph::call(m, BuiltinId::Divide, &[a, b])
}

/// `x` itself when its elements are real or complex, else `x / 1.0`. The
/// integer arithmetic that follows would otherwise wrap where real arithmetic
/// does not.
fn promote(m: &mut Module, x: NodeId) -> NodeId {
    if is_floating(m, x, 8) {
        return x;
    }
    let one = lit(m, 1.0);
    graph::call(m, BuiltinId::Divide, &[x, one])
}

fn is_zero(m: &Module, id: NodeId) -> bool {
    matches!(m.node(id), Node::Lit(Scalar::Real(v)) if *v == 0.0)
}

fn is_one(m: &Module, id: NodeId) -> bool {
    matches!(m.node(id), Node::Lit(Scalar::Real(v)) if *v == 1.0)
}

/// Whether the elements of `id` are real or complex. Then adding zero or
/// multiplying by one changes neither the value nor the type. An integer or
/// Boolean operand would be promoted. Nodes made here carry no type until
/// inference runs, so the operations that build them decide.
fn is_floating(m: &Module, id: NodeId, depth: usize) -> bool {
    let floating = |ty: &Type| matches!(ty, Type::Scalar(ScalarType::Real | ScalarType::Complex));
    if let Some(ty) = m.type_of(id) {
        return match ty {
            Type::Array { elem, .. } | Type::TVector { elem, .. } => floating(elem),
            ty => floating(ty),
        };
    }
    let Node::Call(c) = m.node(id) else {
        return matches!(m.node(id), Node::Lit(Scalar::Real(_)));
    };
    let CallHead::Builtin(head) = c.head else {
        return false;
    };
    match head {
        BuiltinId::Divide | BuiltinId::Exp | BuiltinId::Log | BuiltinId::Sqrt => true,
        BuiltinId::Add | BuiltinId::Sub | BuiltinId::Mul | BuiltinId::Neg => {
            depth > 0 && c.args.iter().any(|&a| is_floating(m, a, depth - 1))
        }
        BuiltinId::Get => depth > 0 && is_floating(m, c.args[0], depth - 1),
        BuiltinId::Ifelse => {
            depth > 0
                && c.args.len() == 3
                && c.args[1..].iter().all(|&a| is_floating(m, a, depth - 1))
        }
        _ => false,
    }
}
fn neg(m: &mut Module, a: NodeId) -> NodeId {
    graph::call(m, BuiltinId::Neg, &[a])
}
fn exp(m: &mut Module, a: NodeId) -> NodeId {
    graph::call(m, BuiltinId::Exp, &[a])
}
fn log(m: &mut Module, a: NodeId) -> NodeId {
    graph::call(m, BuiltinId::Log, &[a])
}
fn sqrt(m: &mut Module, a: NodeId) -> NodeId {
    graph::call(m, BuiltinId::Sqrt, &[a])
}

/// `x * scale` with `scale` a compile-time constant.
fn scale(m: &mut Module, x: NodeId, k: f64) -> NodeId {
    let c = lit(m, k);
    mul(m, x, c)
}

/// `ifelse(gt(a, 1), up, ifelse(lt(a, -1), dn, mid))` — the shared shape of every
/// §09 three-point interpolator that switches at $\alpha = \pm 1$.
fn split_at_unit(m: &mut Module, alpha: NodeId, up: NodeId, dn: NodeId, mid: NodeId) -> NodeId {
    let one = lit(m, 1.0);
    let minus_one = lit(m, -1.0);
    let above = graph::call(m, BuiltinId::Gt, &[alpha, one]);
    let below = graph::call(m, BuiltinId::Lt, &[alpha, minus_one]);
    let inner = graph::call(m, BuiltinId::Ifelse, &[below, dn, mid]);
    graph::call(m, BuiltinId::Ifelse, &[above, up, inner])
}

// -- particle-physics: three-point interpolation ---------------------------

/// §09 `interp_pwlin`: `center + alpha*(right - center)` for `alpha >= 0`,
/// `center + alpha*(center - left)` otherwise.
fn interp_pwlin(m: &mut Module, [left, center, right, alpha]: [NodeId; 4]) -> NodeId {
    let up_slope = sub(m, right, center);
    let dn_slope = sub(m, center, left);
    let up_step = mul(m, alpha, up_slope);
    let dn_step = mul(m, alpha, dn_slope);
    let up = add(m, center, up_step);
    let dn = add(m, center, dn_step);
    let zero = lit(m, 0.0);
    let nonneg = graph::call(m, BuiltinId::Ge, &[alpha, zero]);
    graph::call(m, BuiltinId::Ifelse, &[nonneg, up, dn])
}

/// §09 `interp_pwexp`: `exp(interp_pwlin(log left, log center, log right, alpha))`.
/// §09 requires strictly positive anchors; a non-positive one reaches `log` and
/// the engine's own domain handling, exactly as a hand-written `log` would.
fn interp_pwexp(m: &mut Module, [left, center, right, alpha]: [NodeId; 4]) -> NodeId {
    let ll = log(m, left);
    let lc = log(m, center);
    let lr = log(m, right);
    let inner = interp_pwlin(m, [ll, lc, lr, alpha]);
    exp(m, inner)
}

/// §09 `interp_poly2_lin`: quadratic `center + S*alpha + A*alpha^2` inside
/// `[-1, 1]` with `S = (right - left)/2`, `A = (right + left)/2 - center`;
/// outside, the line continuing with slope `S + 2A` (right) or `S - 2A` (left)
/// from the quadratic's own endpoint value.
fn interp_poly2_lin(m: &mut Module, [left, center, right, alpha]: [NodeId; 4]) -> NodeId {
    let diff = sub(m, right, left);
    let s = scale(m, diff, 0.5);
    let total = add(m, right, left);
    let half = scale(m, total, 0.5);
    let a = sub(m, half, center);

    let alpha2 = mul(m, alpha, alpha);
    let s_term = mul(m, s, alpha);
    let a_term = mul(m, a, alpha2);
    let mid_part = add(m, s_term, a_term);
    let mid = add(m, center, mid_part);

    // f(+1) = center + S + A, continuing with slope S + 2A.
    let two_a = scale(m, a, 2.0);
    let up_slope = add(m, s, two_a);
    let up_end = add(m, s, a);
    let up_base = add(m, center, up_end);
    let one = lit(m, 1.0);
    let up_shift = sub(m, alpha, one);
    let up_step = mul(m, up_shift, up_slope);
    let up = add(m, up_base, up_step);

    // f(-1) = center - S + A, continuing with slope S - 2A.
    let dn_slope = sub(m, s, two_a);
    let dn_end = sub(m, a, s);
    let dn_base = add(m, center, dn_end);
    let dn_shift = add(m, alpha, one);
    let dn_step = mul(m, dn_shift, dn_slope);
    let dn = add(m, dn_base, dn_step);

    split_at_unit(m, alpha, up, dn, mid)
}

/// §09 `interp_poly6_lin`: with `Sup = right - center`, `Sdn = center - left`,
/// `S = (Sup + Sdn)/2` and `A = (Sup - Sdn)/16`, the degree-6 polynomial
/// `center + alpha*(S + alpha*A*(15 - 10*alpha^2 + 3*alpha^4))` inside `[-1, 1]`
/// and the lines `center + alpha*Sup` / `center + alpha*Sdn` outside.
///
/// Those coefficients are the unique solution of §09's six conditions — `f(±1)`,
/// `f'(±1)` and `f''(±1)` matched to the linear extrapolation with `f(0) =
/// center` — checked against an independent 6×6 linear solve, not against another
/// engine.
fn interp_poly6_lin(m: &mut Module, [left, center, right, alpha]: [NodeId; 4]) -> NodeId {
    let sup = sub(m, right, center);
    let sdn = sub(m, center, left);
    let sum = add(m, sup, sdn);
    let s = scale(m, sum, 0.5);
    let diff = sub(m, sup, sdn);
    let a = scale(m, diff, 1.0 / 16.0);

    let alpha2 = mul(m, alpha, alpha);
    // 15 - 10*alpha^2 + 3*alpha^4, by Horner in alpha^2.
    let three = lit(m, 3.0);
    let minus_ten = lit(m, -10.0);
    let fifteen = lit(m, 15.0);
    let t = mul(m, alpha2, three);
    let t = add(m, minus_ten, t);
    let t = mul(m, alpha2, t);
    let bracket = add(m, fifteen, t);

    let a_alpha = mul(m, a, alpha);
    let quad = mul(m, a_alpha, bracket);
    let inner = add(m, s, quad);
    let mid_part = mul(m, alpha, inner);
    let mid = add(m, center, mid_part);

    let up_step = mul(m, alpha, sup);
    let up = add(m, center, up_step);
    let dn_step = mul(m, alpha, sdn);
    let dn = add(m, center, dn_step);

    split_at_unit(m, alpha, up, dn, mid)
}

/// §09 `interp_poly6_exp`: degree-6 polynomial inside `[-1, 1]`, exponential
/// extrapolation `f(±1)*exp((alpha ∓ 1)*f'(±1)/f(±1))` outside.
///
/// §09 fixes the extrapolation from `f(±1)` and `f'(±1)`, which by itself leaves
/// the polynomial underdetermined: with `f(0) = center` and the §09 anchors
/// `f(-1) = left`, `f(+1) = right` there are five conditions for six
/// coefficients. The remaining degree of freedom is fixed by taking the
/// extrapolation to be the exponential through the anchors,
/// `center*(right/center)^alpha` for `alpha > 1` and
/// `center*(left/center)^(-alpha)` for `alpha < -1` — which reproduces §09's own
/// formula (`f'(1)/f(1) = log(right/center)`) and makes the six conditions
/// linear. Checked against an independent 6×6 linear solve of those conditions.
fn interp_poly6_exp(m: &mut Module, [left, center, right, alpha]: [NodeId; 4]) -> NodeId {
    let r_hi = divide(m, right, center);
    let r_lo = divide(m, left, center);
    let log_hi = log(m, r_hi);
    let log_lo = log(m, r_lo);

    // Value, first and second derivative of each extrapolation at its boundary,
    // as ratios to `center`. The sign on the low side follows d/dalpha of
    // (left/center)^(-alpha).
    let up_1 = mul(m, r_hi, log_hi);
    let dn_1_pos = mul(m, r_lo, log_lo);
    let dn_1 = neg(m, dn_1_pos);
    let up_2 = mul(m, up_1, log_hi);
    let dn_2_neg = mul(m, dn_1, log_lo);
    let dn_2 = neg(m, dn_2_neg);

    let sym = |m: &mut Module, hi: NodeId, lo: NodeId| {
        let t = add(m, hi, lo);
        scale(m, t, 0.5)
    };
    let anti = |m: &mut Module, hi: NodeId, lo: NodeId| {
        let t = sub(m, hi, lo);
        scale(m, t, 0.5)
    };
    let s0 = sym(m, r_hi, r_lo);
    let a0 = anti(m, r_hi, r_lo);
    let s1 = sym(m, up_1, dn_1);
    let a1 = anti(m, up_1, dn_1);
    let s2 = sym(m, up_2, dn_2);
    let a2 = anti(m, up_2, dn_2);

    // The six coefficients of `mod(alpha) - 1`, ascending in alpha.
    let coeffs = [
        weighted_sum(m, &[(15.0, a0), (-7.0, s1), (1.0, a2)], 0.0, 1.0 / 8.0),
        weighted_sum(m, &[(24.0, s0), (-9.0, a1), (1.0, s2)], -24.0, 1.0 / 8.0),
        weighted_sum(m, &[(-5.0, a0), (5.0, s1), (-1.0, a2)], 0.0, 0.25),
        weighted_sum(m, &[(-12.0, s0), (7.0, a1), (-1.0, s2)], 12.0, 0.25),
        weighted_sum(m, &[(3.0, a0), (-3.0, s1), (1.0, a2)], 0.0, 1.0 / 8.0),
        weighted_sum(m, &[(8.0, s0), (-5.0, a1), (1.0, s2)], -8.0, 1.0 / 8.0),
    ];
    // Three independent linear pairs, then Horner in alpha squared.
    let pairs = [0, 2, 4].map(|i| {
        let t = mul(m, alpha, coeffs[i + 1]);
        add(m, coeffs[i], t)
    });
    let alpha2 = mul(m, alpha, alpha);
    let t = mul(m, alpha2, pairs[2]);
    let t = add(m, pairs[1], t);
    let t = mul(m, alpha2, t);
    let acc = add(m, pairs[0], t);
    let t = mul(m, alpha, acc);
    let one = lit(m, 1.0);
    let mod_val = add(m, one, t);
    let mid = mul(m, center, mod_val);

    let up_arg = mul(m, alpha, log_hi);
    // Multiply by the Real logarithm before negation, so integer alpha cannot
    // wrap at its minimum value before entering the exponential tail.
    let dn_arg = mul(m, alpha, log_lo);
    let dn_arg = neg(m, dn_arg);
    // Choose by sign before exp, including inside the polynomial region, so
    // an inactive reciprocal of a tiny anchor cannot poison the derivative.
    let zero = lit(m, 0.0);
    let above = graph::call(m, BuiltinId::Gt, &[alpha, zero]);
    let tail_arg = graph::call(m, BuiltinId::Ifelse, &[above, up_arg, dn_arg]);
    let tail_factor = exp(m, tail_arg);
    let tail = mul(m, center, tail_factor);

    split_at_unit(m, alpha, tail, tail, mid)
}

/// `factor * (constant + sum_i k_i * term_i)`.
fn weighted_sum(m: &mut Module, terms: &[(f64, NodeId)], constant: f64, factor: f64) -> NodeId {
    let mut acc = lit(m, constant);
    for &(k, term) in terms {
        let scaled = scale(m, term, k);
        acc = add(m, acc, scaled);
    }
    scale(m, acc, factor)
}

// -- particle-physics: kinematics ------------------------------------------

/// §09 `kallen`: $\lambda(x, y, z) = x^2 + y^2 + z^2 - 2xy - 2yz - 2zx$.
fn kallen(m: &mut Module, [x, y, z]: [NodeId; 3]) -> NodeId {
    let x2 = mul(m, x, x);
    let y2 = mul(m, y, y);
    let z2 = mul(m, z, z);
    let squares = add(m, x2, y2);
    let squares = add(m, squares, z2);
    let xy = mul(m, x, y);
    let yz = mul(m, y, z);
    let zx = mul(m, z, x);
    let cross = add(m, xy, yz);
    let cross = add(m, cross, zx);
    let cross2 = scale(m, cross, 2.0);
    sub(m, squares, cross2)
}

/// §09 `breakup_momentum`:
/// $p = \sqrt{(m - (m_a + m_b))(m + (m_a + m_b))}\sqrt{(m - (m_a - m_b))(m + (m_a - m_b))} / (2m)$.
/// §09 gives this factored form alongside $\sqrt{\lambda(m^2, m_a^2, m_b^2)}/(2m)$;
/// the factored one is emitted because it avoids the catastrophic cancellation the
/// Källén form suffers near threshold.
fn breakup_momentum(m: &mut Module, [mass, ma, mb]: [NodeId; 3]) -> NodeId {
    let s_plus = add(m, ma, mb);
    let s_minus = sub(m, ma, mb);
    let lo_p = sub(m, mass, s_plus);
    let hi_p = add(m, mass, s_plus);
    let prod_p = mul(m, lo_p, hi_p);
    let root_p = sqrt(m, prod_p);
    let lo_m = sub(m, mass, s_minus);
    let hi_m = add(m, mass, s_minus);
    let prod_m = mul(m, lo_m, hi_m);
    let root_m = sqrt(m, prod_m);
    let numer = mul(m, root_p, root_m);
    let denom = scale(m, mass, 2.0);
    divide(m, numer, denom)
}

/// §09 `blatt_weisskopf`: with $z = (dp)^2$, $F_\ell = \sqrt{z^\ell/\chi_\ell(z)}$.
///
/// The angular momentum is discrete. Literal labels select one polynomial;
/// a runtime label selects among the eight polynomials in the defined domain.
fn blatt_weisskopf(m: &mut Module, [l, p, d]: [NodeId; 3]) -> Option<NodeId> {
    let literal = literal_int(m, l);
    let dp = mul(m, d, p);
    let z = mul(m, dp, dp);
    let ratio = if let Some(ell) = literal {
        let ell = usize::try_from(ell).ok()?;
        barrier_ratio(m, ell, z, BARRIER_CHI.get(ell)?)
    } else {
        let mut ratio = lit(m, f64::NAN);
        for (ell, coefficients) in BARRIER_CHI.iter().enumerate().rev() {
            let label = m.alloc(Node::Lit(Scalar::Int(ell as i64)));
            let matches = graph::call(m, BuiltinId::Equal, &[l, label]);
            let selected = barrier_ratio(m, ell, z, coefficients);
            ratio = graph::call(m, BuiltinId::Ifelse, &[matches, selected, ratio]);
        }
        ratio
    };
    Some(sqrt(m, ratio))
}

fn barrier_ratio(m: &mut Module, ell: usize, z: NodeId, chi_coeffs: &[f64]) -> NodeId {
    // chi(z) by Horner, descending.
    let (leading, coefficients) = chi_coeffs
        .split_last()
        .expect("nonempty barrier polynomial");
    let mut chi = lit(m, *leading);
    for &c in coefficients.iter().rev() {
        let t = mul(m, z, chi);
        let c = lit(m, c);
        chi = add(m, c, t);
    }
    let mut z_pow = lit(m, 1.0);
    for _ in 0..ell {
        z_pow = mul(m, z_pow, z);
    }
    divide(m, z_pow, chi)
}

// -- particle-physics: resonances and rotations ----------------------------

/// §09 `resonance_breitwigner`:
/// $\mathrm{BW}(\sigma) = 1/(m^2 - \sigma - i m \Gamma(\sigma))$ with
/// $\Gamma(\sigma) = \Gamma \frac{m}{\sqrt\sigma} \frac{p(\sigma)}{p_0}
/// (F_\ell(p(\sigma))/F_\ell(p_0))^2$, where $p(\sigma)$ is `breakup_momentum` at
/// $\sqrt\sigma$, $p_0$ its on-shell value at $m$, and $F_\ell$ `blatt_weisskopf`.
fn resonance_breitwigner(
    m: &mut Module,
    [sigma, mass, width, ma, mb, l, d]: [NodeId; 7],
) -> Option<NodeId> {
    let root = sqrt(m, sigma);
    let p = breakup_momentum(m, [root, ma, mb]);
    let p0 = breakup_momentum(m, [mass, ma, mb]);
    let f = blatt_weisskopf(m, [l, p, d])?;
    let f0 = blatt_weisskopf(m, [l, p0, d])?;
    let barrier = divide(m, f, f0);
    let barrier = mul(m, barrier, barrier);
    let momentum = divide(m, p, p0);
    let mass_ratio = divide(m, mass, root);
    let running = mul(m, width, mass_ratio);
    let running = mul(m, running, momentum);
    let running = mul(m, running, barrier);
    let mass2 = mul(m, mass, mass);
    let re = sub(m, mass2, sigma);
    let im = mul(m, mass, running);
    let im = neg(m, im);
    let denominator = graph::call(m, BuiltinId::Complex, &[re, im]);
    let one = lit(m, 1.0);
    Some(divide(m, one, denominator))
}

/// Largest doubled spin $2j$ the Wigner lowerings unroll, so that the emitted sum
/// of at most $2j + 1$ terms stays bounded. Well past any spin a model writes.
const MAX_TWO_J: i64 = 40;

/// §09 `wignerd` and `wignerd_doublearg` at literal doubled momenta $2j$, $2m_1$,
/// $2m_2$: the matrix element $\langle j\, m_1 | e^{-i\beta J_y} | j\, m_2 \rangle$,
/// by Wigner's formula
///
/// $$d^j_{m_1 m_2} = \sum_s (-1)^{m_1 - m_2 + s}
/// \frac{\sqrt{(j+m_1)!\,(j-m_1)!\,(j+m_2)!\,(j-m_2)!}}
/// {(j+m_2-s)!\,s!\,(m_1-m_2+s)!\,(j-m_1-s)!}
/// \cos^{2j+m_2-m_1-2s}\tfrac\beta2 \, \sin^{m_1-m_2+2s}\tfrac\beta2.$$
///
/// With $c = \cos\beta$, $\cos^2\frac\beta2 = (1+c)/2$ and
/// $\sin^2\frac\beta2 = (1-c)/2$. Each power's parity is the same in every term,
/// so at most one square root of each is taken. Momenta that are not literal, or
/// that break $|m_i| \le j$ or the parity of $j$, are declined.
fn wignerd(m: &mut Module, doubled: [Option<i64>; 3], cosbeta: NodeId) -> Option<NodeId> {
    let [two_j, two_m1, two_m2] = [doubled[0]?, doubled[1]?, doubled[2]?];
    if !(0..=MAX_TWO_J).contains(&two_j)
        || !(-two_j..=two_j).contains(&two_m1)
        || !(-two_j..=two_j).contains(&two_m2)
        || (two_j + two_m1) % 2 != 0
        || (two_j + two_m2) % 2 != 0
    {
        return None;
    }
    let j_plus_m1 = (two_j + two_m1) / 2;
    let j_minus_m1 = (two_j - two_m1) / 2;
    let j_plus_m2 = (two_j + two_m2) / 2;
    let j_minus_m2 = (two_j - two_m2) / 2;
    let m1_minus_m2 = (two_m1 - two_m2) / 2;
    let factorial = |n: i64| (1..=n).map(|k| k as f64).product::<f64>();
    let norm = (factorial(j_plus_m1)
        * factorial(j_minus_m1)
        * factorial(j_plus_m2)
        * factorial(j_minus_m2))
    .sqrt();
    let first = 0.max(-m1_minus_m2);
    let last = j_plus_m2.min(j_minus_m1);
    // Powers of cos(beta/2) and sin(beta/2) in the term with s = first.
    let cos_power = two_j - m1_minus_m2 - 2 * first;
    let sin_power = m1_minus_m2 + 2 * first;
    let one = lit(m, 1.0);
    let half = lit(m, 0.5);
    let up = add(m, one, cosbeta);
    let cos2 = mul(m, up, half);
    let one = lit(m, 1.0);
    let down = sub(m, one, cosbeta);
    let sin2 = mul(m, down, half);
    let mut sum = None;
    for s in first..=last {
        let sign = if (m1_minus_m2 + s) % 2 == 0 {
            1.0
        } else {
            -1.0
        };
        let coefficient = sign * norm
            / (factorial(j_plus_m2 - s)
                * factorial(s)
                * factorial(m1_minus_m2 + s)
                * factorial(j_minus_m1 - s));
        let shift = 2 * (s - first);
        let mut term = lit(m, coefficient);
        for _ in 0..(cos_power - shift) / 2 {
            term = mul(m, term, cos2);
        }
        for _ in 0..(sin_power + shift) / 2 {
            term = mul(m, term, sin2);
        }
        sum = Some(match sum {
            None => term,
            Some(acc) => add(m, acc, term),
        });
    }
    let mut d = sum?;
    if cos_power % 2 != 0 {
        let root = sqrt(m, cos2);
        d = mul(m, d, root);
    }
    if sin_power % 2 != 0 {
        let root = sqrt(m, sin2);
        d = mul(m, d, root);
    }
    Some(d)
}

/// §09 `wignerD` and `wignerD_doublearg`:
/// $D = \mathrm{cis}(-(m_1\alpha + m_2\gamma))\, d^j_{m_1 m_2}(\beta)$.
fn wigner_big_d(
    m: &mut Module,
    doubled: [Option<i64>; 3],
    [alpha, cosbeta, gamma]: [NodeId; 3],
) -> Option<NodeId> {
    let small = wignerd(m, doubled, cosbeta)?;
    let a = scale(m, alpha, doubled[1]? as f64 / 2.0);
    let g = scale(m, gamma, doubled[2]? as f64 / 2.0);
    let angle = add(m, a, g);
    let angle = neg(m, angle);
    let phase = graph::call(m, BuiltinId::Cis, &[angle]);
    Some(mul(m, phase, small))
}

// -- distances -------------------------------------------------------------

/// §09 `cosine`: $1 - \frac{\mathbf{u}\cdot\mathbf{v}}{\|u\|_2\|v\|_2}$. The inner
/// product is `transpose(u) * v` — §07 lists transposed-vector–vector as a `mul`
/// domain, and `mul` on two plain vectors is not elementwise.
fn cosine(m: &mut Module, u: NodeId, v: NodeId) -> NodeId {
    let ut = graph::call(m, BuiltinId::Transpose, &[u]);
    let dot = mul(m, ut, v);
    let nu = graph::call(m, BuiltinId::L2norm, &[u]);
    let nv = graph::call(m, BuiltinId::L2norm, &[v]);
    let denom = mul(m, nu, nv);
    let ratio = divide(m, dot, denom);
    let one = lit(m, 1.0);
    sub(m, one, ratio)
}

// -- conformance support ---------------------------------------------------

/// The qualified name a residual `CallHead::User` call's callee spells, when that
/// callee is a module-namespace member ref. Lets `conformance::is_flatpdl` name the
/// member in its refusal instead of reporting the generic "residual user call" —
/// the surviving calls are exactly the §09 function members
/// [`lower_std_module_functions`] has no base-op form for.
///
/// Prefers the `standard_module` MODULE name, which needs the alias binding.
/// Root-based DCE runs between the lowering pass and the conformance check and can
/// drop that binding, so the fallback reads the alias and member straight off the
/// surviving ref node — DCE removes bindings, never nodes.
pub(crate) fn residual_std_member(m: &Module, call: NodeId) -> Option<String> {
    let Node::Call(c) = m.node(call) else {
        return None;
    };
    let CallHead::User(callee) = c.head else {
        return None;
    };
    if let Some(spelling) = flatppl_core::graph::standard_member_spelling(m, callee) {
        return Some(spelling);
    }
    let ref_id = resolve_ref(m, callee).0;
    let Node::Ref(Ref {
        ns: RefNs::Module(alias),
        name: member,
    }) = *m.node(ref_id)
    else {
        return None;
    };
    // A `load_module` alias would also match this shape, but such a ref is grafted
    // to a local callee before the loop; one reaching here has no live alias
    // binding at all, so the spelling is all there is to report.
    m.binding_by_name(alias)
        .is_none()
        .then(|| format!("{}.{}", m.resolve(alias), m.resolve(member)))
}

#[cfg(test)]
mod tests {
    use super::*;

    type Fold = fn(&mut Module, NodeId) -> NodeId;

    /// The six identity folds, each applied to an operand `x`.
    const FOLDS: [(&str, Fold); 6] = [
        ("0.0 + x", |m, x| {
            let zero = lit(m, 0.0);
            add(m, zero, x)
        }),
        ("x + 0.0", |m, x| {
            let zero = lit(m, 0.0);
            add(m, x, zero)
        }),
        ("x - 0.0", |m, x| {
            let zero = lit(m, 0.0);
            sub(m, x, zero)
        }),
        ("x / 1.0", |m, x| {
            let one = lit(m, 1.0);
            divide(m, x, one)
        }),
        ("1.0 * x", |m, x| {
            let one = lit(m, 1.0);
            mul(m, one, x)
        }),
        ("x * 1.0", |m, x| {
            let one = lit(m, 1.0);
            mul(m, x, one)
        }),
    ];

    fn operand(m: &mut Module, ty: Option<ScalarType>) -> NodeId {
        let name = m.intern("x");
        let x = m.alloc(Node::Ref(Ref {
            ns: RefNs::Local,
            name,
        }));
        if let Some(ty) = ty {
            m.set_type(x, Type::Scalar(ty));
        }
        x
    }

    fn is_promotion(m: &Module, id: NodeId, x: NodeId) -> bool {
        matches!(m.node(id), Node::Call(c)
            if c.head == CallHead::Builtin(BuiltinId::Divide)
                && c.args[0] == x
                && is_one(m, c.args[1]))
    }

    #[test]
    fn identity_folds_return_a_floating_operand() {
        for ty in [ScalarType::Real, ScalarType::Complex] {
            for (name, fold) in FOLDS {
                let mut m = Module::new();
                let x = operand(&mut m, Some(ty));
                assert_eq!(fold(&mut m, x), x, "{name} on {ty:?}");
            }
        }
    }

    /// Integer sums near the limit wrap, so the fold keeps the operand real.
    #[test]
    fn identity_folds_promote_an_operand_not_proven_real() {
        for ty in [Some(ScalarType::Integer), Some(ScalarType::Boolean), None] {
            for (name, fold) in FOLDS {
                let mut m = Module::new();
                let x = operand(&mut m, ty);
                let folded = fold(&mut m, x);
                assert!(is_promotion(&m, folded, x), "{name} on {ty:?}");
            }
        }
    }
}
