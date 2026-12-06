use crate::refuse::{NonConformKind, NonConformance};
use flatppl_core::BuiltinId;
use flatppl_core::{CallHead, Inputs, Module, Node, NodeId, Phase, Ref, RefNs, Type};
use std::collections::HashSet;

/// FlatPDL conformance over `flatppl-infer` output: no `Measure`/`Likelihood`-typed node;
/// `Kernel` type only as an argument of a `builtin_*` primitive (the constructor-tag arg —
/// its position varies: arg 0 for `builtin_logdensityof` and the transports, arg 1 for
/// `builtin_sample`); no `Stochastic` phase; no residual `Type::Failed` node (a
/// generic backstop — any node `flatppl-infer` could not type is ill-formed, whatever
/// produced it); and no dangling `(%ref self <name>)` — a body reference or a
/// `functionof`/`kernelof` reification `Inputs` boundary entry naming a binding
/// that is not present in the module (the self-check against any binding-removal
/// pass, e.g. root-based DCE, leaving a stranded pointer).
/// Three further rejections: no residual `CallHead::User` application, no
/// wrong-arity call to one of the six `builtin_*` primitives (§07), and no bare
/// atom or unresolvable call head naming something outside the `base`
/// namespace — a free variable, which `flatppl-infer` already refuses at source
/// but which this scan re-checks structurally. Mostly a read
/// of the inferred side-tables — run `infer` first — plus those structural
/// checks, which read the call shape because `flatppl-infer` types both shapes
/// without complaint.
pub fn is_flatpdl(m: &Module) -> Result<(), Vec<NonConformance>> {
    is_flatpdl_with_options(m, &crate::LoweringOptions::default())
}

/// Check the same deterministic contract while admitting the target's resolved
/// standard functions. This does not admit arbitrary residual user calls.
pub fn is_flatpdl_with_options(
    m: &Module,
    options: &crate::LoweringOptions<'_>,
) -> Result<(), Vec<NonConformance>> {
    let mut bad = Vec::new();
    check_integrals(m, options, &mut bad);
    let tags = kernel_tag_slots(m);
    let mut seen = HashSet::new();
    let mut pending = Vec::new();
    for (_bid, binding) in m.bindings() {
        pending.push((binding.rhs, false));
        while let Some((id, kernel_allowed)) = pending.pop() {
            // A shared kernel can occur both inside and outside a builtin_* call.
            // Its two contexts must be checked independently.
            if !seen.insert((id, kernel_allowed)) {
                continue;
            }
            check_node(m, id, kernel_allowed, &tags, options, &mut bad);
            let node = m.node(id);
            let child_kernel_allowed = matches!(node, Node::Call(c)
                if matches!(c.head, CallHead::Builtin(op)
                    if m.resolve(op).starts_with("builtin_")));
            let start = pending.len();
            node.for_each_child(|child| pending.push((child, child_kernel_allowed)));
            pending[start..].reverse();
        }
    }
    if bad.is_empty() { Ok(()) } else { Err(bad) }
}

/// The exact node ids in a kernel-TAG SLOT, from
/// `flatppl_infer::builtins::kernel_tag_node` — the same table spec-§04 name
/// resolution uses, so the resolver and this scan cannot disagree about which
/// argument is a tag.
fn kernel_tag_slots(m: &Module) -> HashSet<NodeId> {
    let mut out = HashSet::new();
    let mut seen = HashSet::new();
    let mut pending = Vec::new();
    for (_bid, b) in m.bindings() {
        pending.push(b.rhs);
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Node::Call(c) = m.node(id) {
                out.extend(flatppl_infer::builtins::kernel_tag_node(m, c));
            }
            m.node(id).for_each_child(|child| pending.push(child));
        }
    }
    out
}

/// Required argument count of a `builtin_*` primitive, and whether that count is
/// a minimum. §07 "Measure kernel evaluation primitives" fixes each signature;
/// only `builtin_sample` is variadic, its trailing sample shape `n, m, …` being
/// optional ("or a scalar `X` if no `n, m, ...` are given"). A name that is not one
/// of the six is not checked here — there is no arity table for the rest of the
/// builtins, and duplicating `flatppl-infer`'s per-op rules would drift from them.
///
/// The tag-INDEX counterpart is `flatppl_infer::builtins::kernel_tag_index`. It
/// lives in `flatppl-infer` rather than beside this table because name resolution
/// needs it and the crate direction only runs one way.
fn builtin_primitive_arity(name: &str) -> Option<(usize, bool)> {
    match name {
        "builtin_logdensityof"
        | "builtin_touniform"
        | "builtin_fromuniform"
        | "builtin_tonormal"
        | "builtin_fromnormal" => Some((3, false)),
        "builtin_sample" => Some((3, true)),
        _ => None,
    }
}

// A `Kernel`-typed node is allowed inside a `builtin_*` call. Its argument
// position varies by primitive, so the enclosing call supplies the context.
fn check_node(
    m: &Module,
    id: NodeId,
    kernel_allowed: bool,
    tags: &HashSet<NodeId>,
    options: &crate::LoweringOptions<'_>,
    bad: &mut Vec<NonConformance>,
) {
    if matches!(m.phase_of(id), Some(Phase::Stochastic)) {
        bad.push(NonConformance {
            node: id,
            kind: NonConformKind::StochasticPhase,
            reason: "stochastic-phase node (a `draw` survives)".into(),
        });
    }
    match m.type_of(id) {
        Some(Type::Measure { .. }) => bad.push(NonConformance {
            node: id,
            kind: NonConformKind::MeasureTyped,
            reason: "measure-typed node".into(),
        }),
        Some(Type::Likelihood { .. }) => bad.push(NonConformance {
            node: id,
            kind: NonConformKind::LikelihoodTyped,
            reason: "likelihood-typed node".into(),
        }),
        Some(Type::Kernel { .. }) if !kernel_allowed => bad.push(NonConformance {
            node: id,
            kind: NonConformKind::KernelNotBuiltinArg,
            reason: "kernel outside a builtin_* argument".into(),
        }),
        Some(Type::Failed(reason)) => bad.push(NonConformance {
            node: id,
            kind: NonConformKind::Failed,
            reason: reason.to_string(),
        }),
        _ => {}
    }

    // Dangling self-ref check: a `(%ref self <name>)` — as this node itself, or
    // as one of the current node's reification `Inputs` boundary entries (which
    // `children()`/`for_each_child` deliberately exclude, see
    // `Module::collect_referenced_names`) — must name a binding still present
    // in the module. A miss here means some earlier pass (a binding-removal
    // pass, first introduced by root-based DCE) dropped a binding something
    // else still points at.
    if let Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }) = m.node(id)
        && m.binding_by_name(*name).is_none()
    {
        bad.push(NonConformance {
            node: id,
            kind: NonConformKind::DanglingSelfRef,
            reason: format!(
                "dangling (%ref self {}) — no binding of that name in the module",
                m.resolve(*name)
            ),
        });
    }
    // Free-name check, over BOTH shapes the `base` namespace can be spelled in:
    // a bare atom (`Node::Const`) and a builtin call head
    // (`CallHead::Builtin`). Either one naming nothing in `base` binds nowhere —
    // a free variable, or a call to a function that does not exist. Structural on
    // purpose: `Failed` above catches the same node only while `flatppl-infer`
    // types it that way, and the whole point of this arm is to hold if a future
    // path types one as an ordinary value again.
    let free_name = match m.node(id) {
        Node::Const(sym) => Some((m.resolve(*sym), "free variable")),
        // A reification's head is the construct itself (`functionof` /
        // `kernelof`), always a real builtin, so no special case is needed.
        Node::Call(c) => c.head.bare_name(m).map(|name| (name, "free call head")),
        _ => None,
    };
    if let Some((name, what)) = free_name {
        // A distribution constructor IN THE TAG SLOT is exempt: the determiniser
        // deliberately emits a §09 constructor BARE as a kernel tag, dropping its
        // module qualification because both engines key the registry bare. A tag
        // is not a variable reference. Position AND name, both required — the
        // name alone would exempt a constructor sitting in the observed-value,
        // params or rngstate argument, and `kallen` (a §09 non-constructor) is
        // caught in every position.
        let is_tag = tags.contains(&id)
            && flatppl_infer::builtins::is_kernel_tag_name(name)
            && (options.restricted_sampling
                || flatppl_core::RestrictedSample::from_tag(name).is_none())
            // A link density belongs to a backend's lowered stage, never to FlatPDL.
            && flatppl_core::LinkDensity::from_tag(name).is_none();
        let intrinsic = matches!(
            name,
            flatppl_core::LOG_INTEGRAL
                | flatppl_core::MASS_INTEGRAL
                | flatppl_core::INTEGRATION_POINT
        ) || (options.vector_sort && name == flatppl_core::SORT_VECTOR)
            || (options.compact_log_cdf_difference && name == flatppl_core::LOG_CDF_DIFFERENCE);
        if !is_tag && !intrinsic && !flatppl_infer::builtins::is_base_name(name) {
            bad.push(NonConformance {
                node: id,
                kind: NonConformKind::FreeBareName,
                reason: format!("{what} `{name}` — names no built-in and no binding"),
            });
        }
    }
    if let Node::Call(c) = m.node(id) {
        // A residual `CallHead::User` application. `canon::inline` leaves a call it
        // cannot reduce in place refuse-free, so an unresolved callee or an arity mismatch
        // reaches exit as a live `(%call (%ref self f) …)`. FlatPDL admits deterministic
        // ops and the six `builtin_*` primitives (§07 "Measure kernel evaluation
        // primitives"), and the surface printer spells a user call `f(x)` exactly like a
        // builtin one, so nothing downstream can tell them apart.
        let retained = match c.head {
            // FlatPDL may call a §09 function member with no base-op form, and each
            // engine lowers or refuses it. A member `crate::stdfn` expands survives
            // only with a call shape it cannot read, unless the backend retains it.
            CallHead::User(callee) => {
                flatppl_core::graph::callee_member(m, callee).is_some_and(|member| {
                    flatppl_infer::builtin_catalogue()
                        .is_module_function(member.module().name(), member.member())
                        && (options.retains(member) || !crate::stdfn::has_base_op_form(member))
                })
            }
            _ => false,
        };
        if matches!(c.head, CallHead::User(_)) && !retained {
            // Name the member: the generic reason gives no clue which call is at fault.
            let alias_live = matches!(c.head, CallHead::User(callee)
                if flatppl_core::graph::standard_member_spelling(m, callee).is_some());
            let reason = match crate::stdfn::residual_std_member(m, id) {
                Some(name) if alias_live => format!(
                    "§09 standard-module call `{name}` has no FlatPDL form: the member \
                     is not a function, or its arguments do not fit its definition"
                ),
                Some(name) => format!(
                    "§09 standard-module function `{name}` lost its `standard_module` \
                     binding — FlatPDL calls a standard module only through one"
                ),
                None => "residual user call — FlatPDL admits deterministic ops, the six \
                         builtin_* primitives and §09 standard-module functions only"
                    .to_string(),
            };
            bad.push(NonConformance {
                node: id,
                kind: NonConformKind::ResidualUserCall,
                reason,
            });
        }
        // Arity of the six `builtin_*` primitives. `flatppl-infer` has no arity
        // rule for them — `builtin_logdensityof(1.0, 2.0)` types as
        // `Scalar(Real)`, not `Type::Failed` — so the generic `Failed` backstop
        // never fires and a mis-arity primitive would pass the gate.
        if let CallHead::Builtin(op) = c.head {
            let name = m.resolve(op);
            if let Some((mut want, variadic)) = builtin_primitive_arity(name) {
                // A measure is a nullary kernel and takes no input argument (§07).
                let tag = usize::from(name == "builtin_sample");
                if c.args.get(tag).is_some_and(|&t| {
                    matches!(m.type_of(t), Some(flatppl_core::Type::Measure { .. }))
                }) {
                    want -= 1;
                }
                let got = c.args.len() + c.named.len();
                if got < want || (!variadic && got > want) {
                    bad.push(NonConformance {
                        node: id,
                        kind: NonConformKind::BuiltinArity,
                        reason: format!(
                            "{name} takes {}{want} arguments, got {got}",
                            if variadic { "at least " } else { "" }
                        ),
                    });
                }
            }
        }
        if let Some(Inputs::Spec(entries)) = &c.inputs {
            for (input_name, r) in entries.iter() {
                if r.ns == RefNs::SelfMod && m.binding_by_name(r.name).is_none() {
                    bad.push(NonConformance {
                        node: id,
                        kind: NonConformKind::DanglingSelfRef,
                        reason: format!(
                            "dangling reification input `{}` = (%ref self {}) — no binding of \
                             that name in the module",
                            m.resolve(*input_name),
                            m.resolve(r.name)
                        ),
                    });
                }
            }
        }
    }
}

/// Numerical coordinates are lexical binders, never ordinary fixed inputs.
fn check_integrals(
    m: &Module,
    options: &crate::LoweringOptions<'_>,
    bad: &mut Vec<NonConformance>,
) {
    let mut seen = HashSet::new();
    let free = [None; 2];
    let mut pending = m.bindings().map(|(_, b)| (b.rhs, free)).collect::<Vec<_>>();
    while let Some((id, bound)) = pending.pop() {
        if !seen.insert((id, bound)) {
            continue;
        }
        if let Node::Ref(r) = m.node(id)
            && r.ns == RefNs::SelfMod
            && let Some(binding) = m.binding_by_name(r.name)
        {
            pending.push((m.binding(binding).rhs, free));
            continue;
        }
        if let Node::Call(c) = m.node(id)
            && let CallHead::Builtin(head) = c.head
        {
            match m.resolve(head) {
                flatppl_core::LOG_INTEGRAL | flatppl_core::MASS_INTEGRAL => {
                    if !options.numerical_integrals {
                        bad.push(NonConformance { node: id, kind: NonConformKind::NumericalIntegral,
                            reason: "no closed form covers this marginal or normalizer; numerical integration requires explicit opt-in".into() });
                        continue;
                    }
                    if !matches!(c.args.len(), 4 | 7) || !c.named.is_empty() || bound != free {
                        bad.push(NonConformance {
                            node: id,
                            kind: NonConformKind::NumericalIntegral,
                            reason: "numerical integration requires a nonnested scalar or rectangular integral".into(),
                        });
                        continue;
                    }
                    let points = [Some(c.args[1]), c.args.get(4).copied()];
                    let valid_point = |point| {
                        matches!(m.node(point), Node::Call(p)
                            if matches!(p.head, CallHead::Builtin(BuiltinId::IntegrationPoint)))
                    };
                    if points[0] == points[1] || !points.into_iter().flatten().all(valid_point) {
                        bad.push(NonConformance {
                            node: id,
                            kind: NonConformKind::NumericalIntegral,
                            reason: "numerical integral needs distinct bound coordinates".into(),
                        });
                        continue;
                    }
                    pending.push((c.args[0], points));
                    for axis in c.args[1..].as_chunks::<3>().0 {
                        pending.push((axis[0], points));
                        pending.extend(axis[1..].iter().map(|&node| (node, free)));
                    }
                    continue;
                }
                flatppl_core::INTEGRATION_POINT
                    if !bound.contains(&Some(id))
                        || c.args.len() != 1
                        || !c.named.is_empty()
                        || !matches!(
                            c.args.first().map(|&n| m.node(n)),
                            Some(Node::Lit(flatppl_core::Scalar::Int(_)))
                        ) =>
                {
                    bad.push(NonConformance {
                        node: id,
                        kind: NonConformKind::NumericalIntegral,
                        reason: "integration coordinate escaped its integral".into(),
                    });
                }
                _ => (),
            }
        }
        m.for_each_child(id, |child| pending.push((child, bound)));
    }
}
