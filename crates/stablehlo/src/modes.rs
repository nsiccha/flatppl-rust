//! The mode builders — [`emit_logdensity_abi`] and [`emit_sample_abi`] — that
//! turn a determinized FlatPDL [`Module`] into one complete `func.func`
//! StableHLO module, driven by the model's explicit `inputs`/`outputs`
//! compilation ABI (see [`Abi`]/[`read_abi`]).
//!
//! **Free parameters vs. fixed data.** A determinized module's top-level
//! bindings carry a `Phase` (spec §04): `elementof(...)`-declared parameters
//! are `Phase::Parametric`, everything derived from them (including the
//! query itself) is *also* `Parametric` (phase is a taint over the whole
//! dependent subtree, not a leaf marker), and already-pinned observed data is
//! `Phase::Fixed`. The phase alone therefore cannot identify the free
//! parameters — [`is_free_param`] also checks that the binding's RHS is
//! *structurally* a bare `elementof(...)` call, i.e. a parameter *declaration*
//! rather than a computation that merely depends on one.
//!
//! Each ABI input becomes a fresh `func.func` argument (`%argN : tensor<...>`,
//! in the declared `inputs` order — no source-order dependence), and its RHS
//! `NodeId` is [`Emitter::bind`]-seeded to that argument's [`Value`] *before*
//! the query is walked. This is essential, not cosmetic: `elementof` has no
//! op-map lowering (it is a declaration, not a computation), so if the query
//! walk ever reached an unbound `elementof(...)` node directly, it would
//! refuse. Pre-binding means a `Ref` back to the parameter resolves straight
//! to the pre-allocated `Value` via `Emitter::lower_node`'s memo, and the
//! `elementof` node itself is never visited. Fixed data needs no special
//! handling: `Emitter::lower_node`'s ordinary `Lit` dispatch turns a fixed
//! scalar leaf into a `stablehlo.constant` when the query walk reaches it.
//!
//! An input with no single tensor form — a table or record — is instead
//! destructured into ONE ARGUMENT PER TENSOR LEAF, depth-first in declared field
//! order ([`bind_input`]/[`bind_leaves`]), each field pre-bound through
//! [`Emitter::bind_field`] so a field access resolves to it.
//!
//! **Record outputs.** An output whose value is a record or table — a
//! `record(...)`, a §07 table reduction, a table row — contributes one result
//! per tensor leaf in the same order ([`lower_output`]). The CLI writes no
//! metadata, so this order is the ABI. `flatppl-host`'s query `Schema` records
//! the field paths of the same leaves.
//!
//! **Designating the query.** Nothing in FlatPDL marks a binding as "the"
//! output; the query is designated *explicitly* by the reserved
//! `outputs = (…)` binding ([`read_abi`]). The last-public-binding heuristic
//! this module once used — which was silent-wrong-result-capable, since
//! [`Module`]'s own doc disclaims that binding order carries spec meaning —
//! has been removed: a module declaring neither `inputs` nor `outputs` is
//! refused by [`crate::emit`] rather than guessed at. [`emit_logdensity_abi`]
//! lowers each declared output; `inputs` is exhaustive over its free runtime
//! leaves. Reified callable boundaries bind their own parameters.
//!
//! **`@sample`.** [`emit_sample_abi`] mirrors [`emit_logdensity_abi`] but
//! threads the rng key: the `%key : tensor<2xui64>` argument (spec §07
//! `rand(m, rstate) -> (value, new_rstate)`) is bound from the rng source
//! reachable from the declared outputs ([`find_rng_source`]). §13 calls that
//! state "a promoted fixed input", so when `inputs` lists the source binding,
//! `%key` IS that declared argument at its declared position; a module that
//! does not list it gets `%key` prepended as arg 0 and the binding stays exempt
//! from the inputs-exhaustiveness check. Each declared sample output's value
//! component (a value-terminal `rand(lawof(x), rng)` lowers to
//! `get0(builtin_sample(rng, ctor, kernel_input), 0)`) is projected by
//! [`Emitter::lower_node`]'s dispatch, which recognizes a `get0`/`get`
//! projection of a `builtin_sample` call structurally and reads the registry's
//! already-computed drawn value straight through (see
//! `Emitter::sample_tuple_slot`).
//!
//! **Sample results are positional.** Every declared output becomes its own
//! `func.func` result, in declared order, and a record-shaped output becomes
//! one result per tensor leaf ([`lower_sample_output`]). The final RNG state is
//! appended unless an output already names it. Nothing is ever wrapped in a
//! `stablehlo.tuple`: a tuple-typed result fails `hlo_call` import in
//! Enzyme-JAX before any gradient runs, while a multi-result `func.func`
//! imports, executes and differentiates.

pub(crate) mod signature;

use std::collections::{HashMap, HashSet};

use flatppl_core::{
    CallHead, Inputs, Module, NamedKind, Node, NodeId, Phase, Ref, RefNs, Scalar, Symbol, Type,
};

use crate::emitter::{BoundTuple, Emitter};
use crate::mlir::{ElemKind, Lowered, MlirTy, Value};
use crate::refuse::EmitError;
use crate::types::{mlir_type_of, mlir_type_of_ty};
use crate::{Dtype, EmitOptions, RulePolicy};

/// The compilation ABI declared by the reserved `inputs = …` / `outputs = …`
/// top-level bindings (design doc
/// `crates/stablehlo/docs/inputs-outputs-abi.md`): an
/// explicit, ordered argument/result list for the emitted `func.func`. This
/// is the sole way a query and its arguments are designated — the legacy
/// source-order / last-public-binding heuristic has been removed. `inputs` are
/// resolved to the referenced binding's [`Symbol`] (in declared order: each
/// must be an `elementof` parameter or fixed input — see
/// [`emit_logdensity_abi`]);
/// `outputs` are the declared query [`NodeId`]s (in declared order — already
/// reduced to deterministic expressions by determinization, per the module doc
/// comment's "Designating the query").
pub(crate) struct Abi {
    pub inputs: Vec<Symbol>,
    pub outputs: Vec<NodeId>,
}

/// Read the `inputs`/`outputs` ABI off `m`, if declared. Returns `None` when
/// NEITHER reserved binding is present — [`crate::emit`] then refuses (the
/// last-public-binding/source-order heuristic has been removed, so there is no
/// fallback). `inputs`/`outputs` survive determinization (they are the DCE
/// roots, design doc "Dead-code elimination"), so this reads them straight off
/// the determinized module by binding name; no new IR field is needed.
///
/// Each reserved binding's RHS is a single value or a `tuple(...)` call (the
/// surface `(v1, v2, …)` sugar) — [`tuple_elems`] normalizes both to a
/// `Vec<NodeId>` in source order. `inputs` elements are further resolved
/// through `(%ref self x)` to the referenced binding's [`Symbol`].
///
/// **Every declared `inputs` element must survive into `Abi::inputs`.** An
/// element that is not a `(%ref self x)` — a literal, an inline expression —
/// names no binding to promote, so it REFUSES here. Dropping it instead (what
/// this did before) let the emitted argument list silently shrink below the
/// declared one: `inputs = (mu, 1.0)` declared two arguments and emitted one,
/// at exit 0, so every caller passing two arguments to the one-argument
/// function was wrong with no diagnostic. A repeated element refuses for the
/// same reason — one binding cannot occupy two argument positions.
pub(crate) fn read_abi(m: &Module) -> Result<Option<Abi>, EmitError> {
    let inputs_binding = m.bindings().find(|(_, b)| m.resolve(b.name) == "inputs");
    let outputs_binding = m.bindings().find(|(_, b)| m.resolve(b.name) == "outputs");
    if inputs_binding.is_none() && outputs_binding.is_none() {
        return Ok(None);
    }
    let declared = inputs_binding
        .map(|(_, b)| tuple_elems(m, b.rhs))
        .unwrap_or_default();
    let mut inputs: Vec<Symbol> = Vec::with_capacity(declared.len());
    // An alias and its target are one object (§04), so they share a position.
    let mut targets = Vec::with_capacity(declared.len());
    for (position, elem) in declared.iter().enumerate() {
        let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(*elem)
        else {
            return Err(EmitError::at(
                *elem,
                format!(
                    "`inputs` element {position} does not name a binding; every element must \
                     be a reference to a top-level binding, since each one becomes a \
                     function argument (spec §13 signature)"
                ),
            ));
        };
        let target = m.alias_target(*name);
        if inputs.contains(name) || target.is_some() && targets.contains(&target) {
            return Err(EmitError::at(
                *elem,
                format!(
                    "`inputs` names `{}` more than once; each binding becomes exactly one \
                     function argument",
                    m.resolve(*name)
                ),
            ));
        }
        inputs.push(*name);
        targets.push(target);
    }
    let outputs = outputs_binding
        .map(|(_, b)| tuple_elems(m, b.rhs))
        .unwrap_or_default();
    Ok(Some(Abi { inputs, outputs }))
}

/// Normalize a reserved `inputs`/`outputs` binding's RHS — a single value, or
/// a `tuple(...)` call (the surface `(v1, v2, …)` sugar, see
/// [`crate::modes`]'s design-doc reference) — to its element [`NodeId`]s in
/// declared order.
fn tuple_elems(m: &Module, rhs: NodeId) -> Vec<NodeId> {
    if is_builtin_call(m, rhs, "tuple")
        && let Node::Call(c) = m.node(rhs)
    {
        return c.args.to_vec();
    }
    vec![rhs]
}

/// Check that every runtime leaf reached by the outputs is a declared input.
/// Reified callable boundaries bind their own parameters within the body.
/// `bound_nodes` names additional roots already bound by the emitter, such as
/// the sample mode's inline RNG source.
pub fn check_query_inputs(
    module: &Module,
    outputs: &[NodeId],
    inputs: &HashSet<Symbol>,
    bound_nodes: &[NodeId],
) -> Result<(), EmitError> {
    check_query_inputs_for_dtype(module, outputs, inputs, bound_nodes, Dtype::F64)
}

/// Check the query boundary and the literals the query reads before folding
/// or packing constants. Runtime inputs replace their defining expressions.
pub fn check_query_inputs_for_dtype(
    module: &Module,
    outputs: &[NodeId],
    inputs: &HashSet<Symbol>,
    bound_nodes: &[NodeId],
    dtype: Dtype,
) -> Result<(), EmitError> {
    // Every name on an input's alias chain is that input (§04).
    let inputs: HashSet<Symbol> = inputs
        .iter()
        .flat_map(|&name| module.alias_chain(name))
        .collect();
    let inputs = &inputs;
    let mut pending = outputs
        .iter()
        .map(|&id| (id, Vec::<Symbol>::new()))
        .collect::<Vec<_>>();
    let mut seen = HashSet::new();
    while let Some((node, mut bound)) = pending.pop() {
        if bound_nodes.contains(&node) || !seen.insert((node, bound.clone())) {
            continue;
        }
        if let Node::Lit(value) = module.node(node) {
            // A decimal that fits binary64 is already a Real in the arena.
            let overflow = match value {
                Scalar::Decimal(_) => true,
                Scalar::Real(x) if matches!(dtype, Dtype::F32) => {
                    x.is_finite() && (*x as f32).is_infinite()
                }
                _ => false,
            };
            if overflow {
                let ty = MlirTy::Scalar.element_type(dtype, ElemKind::Real);
                return Err(EmitError::at(node, format!("real literal overflows {ty}")));
            }
            continue;
        }
        if let Node::Call(call) = module.node(node)
            && is_builtin_call(module, node, "functionof")
            && let Some(&body) = call.args.first()
            && let Some(declared) = &call.inputs
        {
            let entries = match declared {
                Inputs::Spec(entries) => entries.as_ref(),
                Inputs::Auto => module.auto_inputs_of(node).unwrap_or_default(),
            };
            for (_, reference) in entries {
                if reference.ns == RefNs::SelfMod && !bound.contains(&reference.name) {
                    bound.push(reference.name);
                }
            }
            pending.push((body, bound));
            continue;
        }
        if let Node::Ref(r) = module.node(node)
            && r.ns == RefNs::SelfMod
        {
            if !inputs.contains(&r.name)
                && !bound.contains(&r.name)
                && let Some(binding) = module.binding_by_name(r.name)
            {
                let rhs = module.binding(binding).rhs;
                if is_free_param(module, rhs) || is_fixed_input(module, rhs) {
                    return Err(EmitError::at(
                        rhs,
                        format!(
                            "runtime binding `{}` is not listed in `inputs`; list it in inputs to pass it as a runtime argument",
                            module.resolve(r.name)
                        ),
                    ));
                }
                pending.push((rhs, bound));
            }
            continue;
        }
        if is_builtin_call(module, node, "elementof") || is_fixed_input(module, node) {
            return Err(EmitError::at(
                node,
                "a reached runtime value must be declared in inputs",
            ));
        }
        module.for_each_child(node, |child| pending.push((child, bound.clone())));
    }
    Ok(())
}

/// Emit `@logdensity` for a determinized module `m` that declares the
/// `inputs`/`outputs` ABI (see [`Abi`]/[`read_abi`]) — the `LogDensity`-mode
/// ABI path. Replaces the removed source-order free-param loop and
/// last-public-binding query convention: arguments are built from `abi.inputs`
/// in declared order and results from `abi.outputs` in declared order
/// (multi-result via [`Emitter::finish`], already multi-result for
/// [`emit_sample_abi`]'s two rets).
///
/// Scope: an ABI input is either an `elementof` parameter or ANY fixed-phase
/// binding — `external(S)` (a scalar/shaped runtime arg typed from `S`),
/// `load_data(source, valueset)` (shaped from `valueset`, never from reading
/// `source`; values are never baked), or a derived fixed value such as
/// `rnginit(seed)`, which §13's phase table promotes to a "function argument,
/// replacing the computed value". [`bind_input`] builds each entry's
/// argument(s). A parametric binding that is not an `elementof` declaration
/// is a function OF the parameters, not an argument, and refuses. `inputs` is
/// authoritative and exhaustive for runtime leaves reached by the outputs,
/// respecting reified callable boundaries. A fixed-phase binding
/// (`external`/`load_data`) reached but NOT listed in `inputs` also refuses, pointing at the
/// ABI — data is passed as a runtime argument, never baked (design doc
/// phase→ABI table).
pub(crate) fn emit_logdensity_abi(
    m: &Module,
    abi: &Abi,
    opts: &EmitOptions,
    rules: &RulePolicy,
    signature: Option<(&mut signature::QuerySignature, &Module)>,
) -> Result<String, EmitError> {
    check_query_inputs_for_dtype(
        m,
        &abi.outputs,
        &abi.inputs.iter().copied().collect(),
        &[],
        opts.dtype,
    )?;

    if abi.outputs.is_empty() {
        return Err(EmitError::whole(
            "`outputs` ABI binding is missing or empty; at least one output is required",
        ));
    }

    let optimised = crate::optimise_query_with_rules(m, opts, rules);
    let optimised_outputs;
    let (m, outputs) = if let Some((m, root)) = &optimised {
        optimised_outputs = tuple_elems(m, *root);
        (m, optimised_outputs.as_slice())
    } else {
        (m, abi.outputs.as_slice())
    };
    // A rewrite re-infers portable shapes, where a derived zero is dynamic.
    // Specialize the final graph before binding inputs and lowering outputs.
    let specialized = flatppl_infer::specialize_empty_axes(m);
    let m = specialized.as_ref().unwrap_or(m);
    let mut e = Emitter::for_query_with_rules(m, opts, rules);
    let mut args: Vec<(String, MlirTy, ElemKind)> = Vec::with_capacity(abi.inputs.len());
    let mut next_arg = 0usize;
    for &sym in &abi.inputs {
        bind_input(m, &mut e, sym, opts, &mut args, &mut next_arg)?;
    }
    check_arity(abi, args.len())?;

    let lower_outputs = |e: &mut Emitter| -> Result<Vec<Value>, EmitError> {
        let mut rets_vals: Vec<Value> = Vec::with_capacity(outputs.len());
        for &node in outputs {
            let before = rets_vals.len();
            lower_output(e, node, &mut rets_vals)?;
            // A drawn successor state is threaded by `@sample` (spec §07 rng ABI,
            // §13 output reduction). A key computed from a seed is an ordinary value.
            if rets_vals[before..].iter().any(|v| v.ty == MlirTy::Key) && reaches_sample(m, node) {
                return Err(EmitError::at(
                    node,
                    "this output is an rng state, which logdensity mode does not return; \
                     a query that threads the random state needs `--mode sample` (spec §07 \
                     \"Random number generation\", §13 \"Output reduction\")",
                ));
            }
        }
        Ok(rets_vals)
    };
    // odesolve sensitivity control lowers the outputs twice (`ode.rs`).
    let rets_vals = e.lower_outputs_with_ode_sensitivities(outputs, lower_outputs)?;
    let rets: Vec<&Value> = rets_vals.iter().collect();
    let entry = "logdensity";
    if let Some((signature, declared)) = signature {
        let source = read_abi(declared)?.expect("declared query ABI");
        signature.entry = entry;
        signature.describe(declared, &source, opts.dtype, &args, &rets_vals)?;
        signature.runtime_status = e
            .runtime_status()
            .map(|status| status.ty.element_type(opts.dtype, status.elem));
        signature.runtime_codes = e.runtime_codes();
    }
    Ok(e.finish(entry, &args, &rets))
}

/// The arity-integrity gate: the emitted argument list must account for every
/// declared `inputs` element.
///
/// One element normally contributes one argument; an aggregate contributes one
/// per column, so `emitted` can exceed the declared count but must never fall
/// below it. [`read_abi`] rejects a dropped or repeated element and
/// [`bind_input`] rejects an entry it cannot bind, so this is the backstop that
/// turns any remaining shrink into a refusal rather than a silently
/// wrong-arity `func.func` (RUST-STABLEHLO-001).
fn check_arity(abi: &Abi, emitted: usize) -> Result<(), EmitError> {
    if emitted < abi.inputs.len() {
        return Err(EmitError::whole(format!(
            "emitted {emitted} function arguments for {} declared `inputs` elements; the \
             argument list must account for every declared input",
            abi.inputs.len()
        )));
    }
    Ok(())
}

/// Emit `@sample` for a determinized module `m` that declares the
/// `inputs`/`outputs` ABI — the Sample-mode analogue of
/// [`emit_logdensity_abi`].
///
/// **Outputs.** Every declared output is emitted as its own `func.func` result,
/// in declared order — §13 output reduction licenses several: "Sampled outputs
/// consume the RNG-state input sequentially in `outputs` order … an exported
/// RNG state is the state after the last sampled output". So `outputs =
/// (v1, v2, s3)` emits three results. Results are ALWAYS positional, never a
/// `stablehlo.tuple`: a tuple-typed result fails `hlo_call` import in
/// Enzyme-JAX before any gradient runs, while a multi-result `func.func`
/// imports, executes and differentiates (measured). When `outputs` does not
/// name the final RNG state, it is appended as the trailing result so a caller
/// can always thread the next call.
///
/// **`%key`.** The threaded RNG state (spec §07's `rand(m, rstate) -> (value,
/// new_rstate)`) is the promoted fixed source reachable from the outputs
/// ([`find_rng_source`]). When listed in `inputs`, `%key` occupies its declared
/// position; otherwise the existing ABI prepends it. A source computed from a
/// declared input is instead lowered from that input, with no extra key argument.
///
/// `abi.inputs`'s other entries are numbered `%arg0..` independently of
/// `%key`, in declared order.
pub(crate) fn emit_sample_abi(
    m: &Module,
    abi: &Abi,
    opts: &EmitOptions,
    rules: &RulePolicy,
) -> Result<String, EmitError> {
    if abi.outputs.is_empty() {
        return Err(EmitError::whole(
            "`outputs` ABI binding is missing or empty; a sample query needs at least one \
             output (the sampled value)",
        ));
    }

    let specialized = flatppl_infer::specialize_empty_axes(m);
    let m = specialized.as_ref().unwrap_or(m);
    // Outputs that read no draw consume no randomness. Keep the threaded-key
    // signature and return the state unchanged.
    if find_rng_source(m, &abi.outputs).is_none()
        && !abi.outputs.iter().any(|&node| reaches_sample(m, node))
    {
        check_query_inputs_for_dtype(
            m,
            &abi.outputs,
            &abi.inputs.iter().copied().collect(),
            &[],
            opts.dtype,
        )?;
        let mut e = Emitter::for_query_with_rules(m, opts, rules);
        let key = Value {
            ssa: "%key".to_string(),
            ty: MlirTy::Key,
            elem: ElemKind::Real,
        };
        let mut args = vec![(key.ssa.clone(), MlirTy::Key, ElemKind::Real)];
        let mut next_arg = 0usize;
        for &sym in &abi.inputs {
            bind_input(m, &mut e, sym, opts, &mut args, &mut next_arg)?;
        }
        check_arity(abi, args.len() - 1)?;
        let mut rets_vals = Vec::with_capacity(abi.outputs.len() + 1);
        for &node in &abi.outputs {
            lower_sample_output(m, &mut e, node, &mut rets_vals)?;
        }
        rets_vals.push(key);
        let rets: Vec<&Value> = rets_vals.iter().collect();
        return Ok(e.finish("sample", &args, &rets));
    }

    // The rng source seeding the whole threaded chain, searched across ALL
    // declared outputs: with several sampled outputs the source sits in the
    // first one's slice, and the later outputs read its advanced key.
    let src = find_rng_source(m, &abi.outputs).ok_or_else(|| {
        EmitError::at(
            abi.outputs[0],
            "no rng source to bind to %key: the declared sample outputs reach \
             no rnginit/external(rngstates) source to thread from",
        )
    })?;
    let key_name = "%key".to_string();
    let mut e = Emitter::for_query_with_rules(m, opts, rules);
    let resolved_src = resolve_self_ref(m, src);
    let source_input = match m.node(src) {
        Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) => {
            let source_chain = m.alias_chain(*name);
            abi.inputs.iter().copied().find(|&s| {
                m.alias_chain(s)
                    .iter()
                    .any(|name| source_chain.contains(name))
            })
        }
        _ => None,
    };
    let computed = (m.phase_of(resolved_src) == Some(Phase::Parametric)
        && !(source_input.is_some() && is_free_param(m, resolved_src)))
        || (source_input.is_none() && reaches_declared_input(m, resolved_src, &abi.inputs));
    if !computed {
        e.bind(
            src,
            Value {
                ssa: key_name.clone(),
                ty: MlirTy::Key,
                elem: ElemKind::Real,
            },
        );
        e.bind(
            resolved_src,
            Value {
                ssa: key_name.clone(),
                ty: MlirTy::Key,
                elem: ElemKind::Real,
            },
        );
    }

    // Exhaustiveness over the ABI inputs, mirroring emit_logdensity_abi — with
    // ONE exemption: the rng-source binding is bound to `%key`. `src` is that
    // source's rng-argument node; when it is a `(%ref self s)` the exempt
    // binding is `s` (a bare `external(rngstates)` rng source would otherwise
    // trip the fixed-input check below).
    let rng_src_sym = match m.node(src) {
        Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) => Some(*name),
        _ => None,
    };
    // Bind the source BINDING's own RHS to `%key` as well, not just the one
    // rng-argument node `find_rng_source` returned. Two samples reading the
    // same state are two distinct `(%ref self s)` nodes, and only one of them
    // is `src`: without this the other resolves through to `s`'s RHS and the
    // walk would reach the seed expression instead of the promoted input.
    if !computed
        && let Some(sym) = rng_src_sym
        && let Some(bid) = m.binding_by_name(sym)
    {
        e.bind(
            m.binding(bid).rhs,
            Value {
                ssa: key_name.clone(),
                ty: MlirTy::Key,
                elem: ElemKind::Real,
            },
        );
    }
    let mut inputs = abi.inputs.iter().copied().collect::<HashSet<_>>();
    if !computed {
        inputs.extend(rng_src_sym);
    }
    let bound_src = [src];
    check_query_inputs_for_dtype(
        m,
        &abi.outputs,
        &inputs,
        if computed { &[] } else { &bound_src },
        opts.dtype,
    )?;

    // Build the argument list from `inputs` in declared order. `%key` occupies
    // the rng-source entry's own position when it is declared, and is prepended
    // otherwise unless the state is computed. Non-key arguments are numbered `%arg0..` INDEPENDENTLY of
    // `%key` — reproducing the pre-purge `emit_sample` signature exactly
    // (`%key`, `%arg0`, `%arg1`, …) so the frozen sample goldens stay
    // byte-identical.
    let key_arg = (key_name, MlirTy::Key, ElemKind::Real);
    let key_declared = !computed && source_input.is_some();
    let mut args: Vec<(String, MlirTy, ElemKind)> = if key_declared || computed {
        Vec::with_capacity(abi.inputs.len())
    } else {
        vec![key_arg.clone()]
    };
    let mut next_arg = 0usize;
    for &sym in &abi.inputs {
        if key_declared && Some(sym) == source_input {
            args.push(key_arg.clone());
            continue;
        }
        bind_input(m, &mut e, sym, opts, &mut args, &mut next_arg)?;
    }
    check_arity(abi, args.len())?;

    // Each declared output is a `(%ref self draws)` node (ABI outputs are refs,
    // unlike the legacy path's binding RHS); resolve it to the underlying
    // `rand`/tuple before extracting the value component, so a sampled result
    // is the drawn value — not the `tuple(value, advanced_rng)` (spec §07
    // `rand -> (value, new_rstate)`).
    let mut rets_vals: Vec<Value> = Vec::with_capacity(abi.outputs.len() + 1);
    for &node in &abi.outputs {
        lower_sample_output(m, &mut e, node, &mut rets_vals)?;
    }
    // Export the final RNG state unless an output already names it. §13 pins it
    // to "the state after the last sampled output", which is `cur_key` here.
    if !rets_vals.iter().any(|v| matches!(v.ty, MlirTy::Key)) {
        rets_vals.push(e.cur_key());
    }
    let rets: Vec<&Value> = rets_vals.iter().collect();
    Ok(e.finish("sample", &args, &rets))
}

/// Whether `root` reads a `builtin_sample` draw.
pub(crate) fn reaches_sample(m: &Module, root: NodeId) -> bool {
    let mut pending = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        match m.node(node) {
            Node::Call(c) if matches!(c.head, CallHead::Builtin(sym) if m.resolve(sym) == "builtin_sample") =>
            {
                return true;
            }
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => {
                if let Some(binding) = m.binding_by_name(*name) {
                    pending.push(m.binding(binding).rhs);
                }
            }
            _ => m.for_each_child(node, |child| pending.push(child)),
        }
    }
    false
}

/// A fixed source derived from a promoted input must be computed from that
/// input, not replaced with a separate implicit key.
fn reaches_declared_input(m: &Module, root: NodeId, inputs: &[Symbol]) -> bool {
    let inputs: HashSet<Symbol> = inputs.iter().flat_map(|&s| m.alias_chain(s)).collect();
    let mut pending = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(node)
        {
            if inputs.contains(name) {
                return true;
            }
            if let Some(binding) = m.binding_by_name(*name) {
                pending.push(m.binding(binding).rhs);
            }
        } else {
            m.for_each_child(node, |child| pending.push(child));
        }
    }
    false
}

/// Append the `func.func` result(s) one declared `@sample` output contributes.
///
/// A record-shaped output — the hierarchical forward model's
/// `record(mu = …, y = …)`, `flatppl_determinizer::sample`'s
/// `lower_shared_record_sample` shape — has no tensor form of its own, so its
/// FIELDS become results, in declared field order, recursively. Positional
/// results, never a `stablehlo.tuple`: a tuple-typed result fails `hlo_call`
/// import in Enzyme-JAX before any gradient runs.
fn lower_sample_output(
    m: &Module,
    e: &mut Emitter,
    node: NodeId,
    out: &mut Vec<Value>,
) -> Result<(), EmitError> {
    let resolved = query_value_component(m, e.resolve_tuple_projections(node));
    if let Node::Call(c) = m.node(resolved)
        && matches!(c.head, CallHead::Builtin(sym) if m.resolve(sym) == "record")
    {
        let fields: Vec<NodeId> = c
            .named
            .iter()
            .filter(|na| na.kind == NamedKind::Field)
            .map(|na| na.value)
            .collect();
        if fields.is_empty() {
            return Err(EmitError::at(
                resolved,
                "a record-shaped sample output with no fields contributes no result",
            ));
        }
        for field in fields {
            lower_sample_output(m, e, field, out)?;
        }
        return Ok(());
    }
    lower_output(e, resolved, out)
}

/// Append the tensor leaves of an output, depth-first in tuple or field order.
fn lower_output(e: &mut Emitter, node: NodeId, out: &mut Vec<Value>) -> Result<(), EmitError> {
    if matches!(e.type_of(node), Some(Type::Tuple(_))) {
        if let Some(input) = e.tuple_input(node) {
            input.leaves(out);
            return Ok(());
        }
        let resolved = e.resolve_tuple_projections(node);
        if let Some(indices) = crate::indices::outputs(e, resolved) {
            out.extend(indices?);
            return Ok(());
        }
        if let Node::Call(call) = e.node(resolved)
            && matches!(call.head, CallHead::Builtin(head) if e.resolve(head) == "tuple")
        {
            for item in call.args.clone() {
                lower_output(e, item, out)?;
            }
            return Ok(());
        }
    }
    let start = out.len();
    e.lower_value(node)?.leaves(out);
    if out.len() == start {
        return Err(EmitError::at(
            node,
            "a record output with no fields contributes no result",
        ));
    }
    Ok(())
}

/// The value component of a `@sample` query. A destructured `rand` whose
/// binding is used directly as the output is a bare `tuple(value, advanced_rng)`
/// (the determiniser's [`flatppl_determinizer::sample`] shape) — lower only the
/// `value` slot; every other query shape (a value-terminal `get0(sample, 0)`,
/// a `record(...)`, a bare ref) is already the value and is returned unchanged.
fn query_value_component(m: &Module, query_rhs: NodeId) -> NodeId {
    if m.is_sample_result(query_rhs)
        && let Node::Call(c) = m.node(query_rhs)
        && let CallHead::Builtin(sym) = c.head
        && m.resolve(sym) == "tuple"
        && c.args.len() == 2
    {
        return c.args[0];
    }
    query_rhs
}

/// Find the FlatPDL rng SOURCE reachable from the `@sample` outputs — the
/// `builtin_sample` whose rng argument does NOT (transitively) resolve to
/// another sample's advanced-key slot, i.e. the `rnginit(...)`/
/// `external(rngstates)` that seeds the whole threaded chain (spec §07). The
/// returned [`NodeId`] is that source sample's rng-argument node, which
/// [`emit_sample_abi`] binds to `%key` so [`crate::registry::lower_sample`]'s
/// `e.lower_node(rng)` resolves straight to the func argument (the `rnginit`
/// node itself is never lowered — its seed→state math is out of scope).
///
/// Searched across every declared output, since with several sampled outputs
/// only the first one's slice holds the source.
///
/// `None` when no such source exists (every sample's rng arg is another
/// sample's advanced key — a cycle, or a model whose only rng comes from a
/// slot with no root): [`emit_sample_abi`] then refuses rather than silently
/// dropping the key. In a well-formed threaded chain there is exactly one
/// source; the first found (in reachability-walk order) is returned.
///
/// A sample inside a scan step reads its rng state from the carry, a local.
/// The chain's source is then the rng field of the scan's initial record.
fn find_rng_source(m: &Module, outputs: &[NodeId]) -> Option<NodeId> {
    for &output in outputs {
        for call in collect_sample_calls(m, output) {
            let Node::Call(c) = m.node(call) else {
                continue;
            };
            let candidates: Vec<NodeId> = if is_builtin_call(m, call, "scan") {
                let init = c.args.get(1).map(|&init| resolve_self_ref(m, init));
                match init.map(|init| m.node(init)) {
                    Some(Node::Call(record)) if is_builtin_call(m, init.unwrap(), "record") => {
                        record
                            .named
                            .iter()
                            .map(|field| field.value)
                            .filter(|&value| {
                                m.type_of(resolve_self_ref(m, value)) == Some(&Type::RngState)
                                    || m.type_of(value) == Some(&Type::RngState)
                            })
                            .collect()
                    }
                    _ => Vec::new(),
                }
            } else {
                c.args.first().copied().into_iter().collect()
            };
            if let Some(rng) = candidates
                .into_iter()
                .find(|&rng| !derives_from_sample(m, rng) && !reads_local(m, rng))
            {
                return Some(rng);
            }
        }
    }
    None
}

/// Whether `id` reads a local, such as a scan step's carry.
fn reads_local(m: &Module, id: NodeId) -> bool {
    let mut stack = vec![id];
    while let Some(node) = stack.pop() {
        if matches!(
            m.node(node),
            Node::Ref(Ref {
                ns: RefNs::Local,
                ..
            })
        ) {
            return true;
        }
        m.for_each_child(node, |child| stack.push(child));
    }
    false
}

/// Collect every `builtin_sample` and `scan` [`NodeId`] reachable from `root`, following
/// `(%ref self x)` leaves to their bound RHS (transitively) as well as
/// [`Module::for_each_child`] — a record/hierarchical query's samples sit one
/// or more binding-hops away on ref-resolved RHSs, so a purely structural walk
/// that did not follow refs would miss them. Deduplicated (a sample projected
/// as both `get0(s, 0)` and `get0(s, 1)` is one node) via the visited set.
fn collect_sample_calls(m: &Module, root: NodeId) -> Vec<NodeId> {
    let mut stack = vec![root];
    let mut seen: HashSet<NodeId> = HashSet::new();
    let mut samples = Vec::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if is_builtin_call(m, id, "builtin_sample") || is_builtin_call(m, id, "scan") {
            samples.push(id);
        }
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(id)
            && let Some(bid) = m.binding_by_name(*name)
        {
            stack.push(m.binding(bid).rhs);
        }
        m.for_each_child(id, |c| stack.push(c));
    }
    samples
}

/// Whether `id` — resolved through `(%ref self x)` hops and literal `tuple`/
/// `get`/`get0` projections — ultimately derives from a `builtin_sample`
/// (i.e. is some sample's drawn value or advanced key). Used by
/// [`find_rng_source`] to distinguish a chained sample's rng arg (a prior
/// sample's advanced-key slot, `get0(sample, 1)` — possibly via a
/// `tuple(...)` the determiniser built and a 1-based `get(_, 2)`) from a true
/// source (`rnginit`/`external`, which is not sample-derived).
fn derives_from_sample(m: &Module, id: NodeId) -> bool {
    let id = resolve_self_ref(m, id);
    let Node::Call(c) = m.node(id) else {
        return false;
    };
    let Some(head) = c.head.bare_name(m) else {
        return false;
    };
    let base = match head {
        "get0" => 0,
        "get" => 1,
        _ => return false,
    };
    let [container, index] = match <[NodeId; 2]>::try_from(&c.args[..]) {
        Ok(pair) => pair,
        Err(_) => return false,
    };
    let container = resolve_self_ref(m, container);
    if is_builtin_call(m, container, "builtin_sample") {
        return true;
    }
    // `get`/`get0` of a literal `tuple(...)` → recurse into the projected slot.
    if let Node::Call(tc) = m.node(container)
        && let CallHead::Builtin(sym) = tc.head
        && m.resolve(sym) == "tuple"
        && let Node::Lit(Scalar::Int(sel)) = m.node(index)
    {
        let idx = sel - base;
        if idx >= 0 && (idx as usize) < tc.args.len() {
            return derives_from_sample(m, tc.args[idx as usize]);
        }
    }
    false
}

/// Resolve `id` through `(%ref self x)` hops transitively (a cycle-guarded
/// generalization of the emitter's one-hop `resolve_ref_one`), returning the
/// first non-`SelfMod`-ref node. Used by [`derives_from_sample`] to see
/// through the determiniser's binding chains (`s2 = get(__0x1, 2)`, etc.).
fn resolve_self_ref(m: &Module, id: NodeId) -> NodeId {
    let mut cur = id;
    let mut seen: HashSet<NodeId> = HashSet::new();
    while seen.insert(cur) {
        match m.node(cur) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => match m.binding_by_name(*name) {
                Some(bid) => cur = m.binding(bid).rhs,
                None => return cur,
            },
            _ => return cur,
        }
    }
    cur
}

/// Append the `func.func` argument(s) the `inputs` entry `sym` contributes, in
/// declared order, and pre-bind each so the query walk resolves to it.
///
/// `next_arg` is the `%argN` counter, threaded separately from `args.len()` so
/// `emit_sample_abi`'s `%key` can sit anywhere in the list without entering the
/// numbering.
///
/// Usually one argument, typed by [`mlir_type_of`]. An entry whose type is a
/// table or a record — the shapes a `load_data(source, cartpow(cartprod(…), N))`
/// / `cartprod(…)` valueset declares (spec §07 `load_data`) — has no monolithic
/// tensor form and becomes ONE ARGUMENT PER TENSOR LEAF, depth-first in declared
/// field order (see the crate doc's flattening convention). Each top-level
/// field is bound via [`Emitter::bind_field`], so a field access (`data.y`,
/// `p.inner.v`) reads its own argument.
///
/// Refuses an entry that is neither an `elementof` parameter nor a fixed input
/// (`external`/`load_data`), a `load_data` over `anything` (§07: engines must
/// not infer the shape from the source, and §13's signature subsection says
/// `anything` "declares none and cannot be promoted"), and a leaf with no
/// tensor form, naming its path.
fn bind_input(
    m: &Module,
    e: &mut Emitter,
    sym: Symbol,
    opts: &EmitOptions,
    args: &mut Vec<(String, MlirTy, ElemKind)>,
    next_arg: &mut usize,
) -> Result<(), EmitError> {
    // An alias names its target's construct (§04), so classify and bind that;
    // the argument keeps the name `inputs` lists.
    let bid = m.alias_target(sym).ok_or_else(|| {
        EmitError::whole(format!(
            "`inputs` names `{}`, which is not a binding of the determinized module",
            m.resolve(sym)
        ))
    })?;
    let rhs = m.binding(bid).rhs;
    // Accept `elementof` (parametric) and ANY fixed-phase binding. §13's
    // phase table gives fixed bindings four rows and maps every one listed in
    // `inputs` to a function argument: `external`, `load_data`, and a *derived*
    // value such as `rnginit(seed)` — "function argument, replacing the
    // computed value". A parametric binding that is not itself an
    // `elementof` declaration is a function OF the parameters, not an argument,
    // and a stochastic binding is not a value at all; both refuse.
    if !is_free_param(m, rhs) && m.phase_of(rhs) != Some(Phase::Fixed) {
        return Err(EmitError::at(
            rhs,
            format!(
                "`inputs` entry `{}` is neither an elementof parameter nor a fixed-phase \
                 binding, so it cannot be a function argument — a value computed from the \
                 parameters is a result, not an argument (spec §13 signature)",
                m.resolve(sym)
            ),
        ));
    }

    if matches!(m.type_of(rhs), Some(Type::Any)) {
        return Err(EmitError::at(
            rhs,
            format!(
                "`inputs` entry `{}` declares no shape (`anything`) and cannot be promoted \
                 to a function argument (spec §13 signature); give it the value set it \
                 actually holds",
                m.resolve(sym)
            ),
        ));
    }

    if let Some(ty @ Type::Tuple(_)) = m.type_of(rhs) {
        let mut path = vec![m.resolve(sym).to_owned()];
        let value = bind_tuple_leaves(m, e, rhs, ty, &mut path, opts, args, next_arg)?;
        e.bind_tuple_input(rhs, value);
        return Ok(());
    }
    if let Some(columns) = aggregate_columns(m, rhs) {
        // An aggregate with no columns would contribute no argument at all and
        // shrink the emitted arity below the declared one — refuse instead.
        if columns.is_empty() {
            return Err(EmitError::at(
                rhs,
                format!(
                    "`inputs` entry `{}` is an aggregate with no columns, so it contributes \
                     no function argument; give it the value set it actually holds",
                    m.resolve(sym)
                ),
            ));
        }
        for (name, column_ty) in columns {
            let mut path = vec![m.resolve(sym).to_owned(), name.clone()];
            let value = bind_leaves(m, e, rhs, &column_ty, &mut path, opts, args, next_arg)?;
            e.bind_field(rhs, name, value);
        }
        return Ok(());
    }

    let ssa = format!("%arg{next_arg}");
    *next_arg += 1;
    // Use the inferred element kind (not a hardcoded `Real`): an integer /
    // boolean `elementof` (or int `load_data`) input must arrive as an int/bool
    // tensor arg so the value-path widening reconciles correctly.
    let (ty, elem) = mlir_type_of(m, rhs, opts.dtype)?;
    e.require_static_shape(rhs, &ty)?;
    e.bind(
        rhs,
        Value {
            ssa: ssa.clone(),
            ty: ty.clone(),
            elem,
        },
    );
    args.push((ssa, ty, elem));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bind_tuple_leaves(
    m: &Module,
    e: &mut Emitter,
    rhs: NodeId,
    ty: &Type,
    path: &mut Vec<String>,
    opts: &EmitOptions,
    args: &mut Vec<(String, MlirTy, ElemKind)>,
    next_arg: &mut usize,
) -> Result<BoundTuple, EmitError> {
    let Type::Tuple(items) = ty else {
        return bind_leaves(m, e, rhs, ty, path, opts, args, next_arg).map(BoundTuple::Value);
    };
    let mut values = Vec::with_capacity(items.len());
    for (index, ty) in items.iter().enumerate() {
        path.push((index + 1).to_string());
        values.push(bind_tuple_leaves(
            m, e, rhs, ty, path, opts, args, next_arg,
        )?);
        path.pop();
    }
    Ok(BoundTuple::Items(values))
}

/// Allocate one argument per tensor leaf of `ty`, depth-first in declared field
/// order. A table's column carries the row axis first, and a column that is
/// itself a table nests the same way (spec §03 "Tables").
#[allow(clippy::too_many_arguments)]
fn bind_leaves(
    m: &Module,
    e: &mut Emitter,
    rhs: NodeId,
    ty: &Type,
    path: &mut Vec<String>,
    opts: &EmitOptions,
    args: &mut Vec<(String, MlirTy, ElemKind)>,
    next_arg: &mut usize,
) -> Result<Lowered, EmitError> {
    if let Some(fields) = fields_of(m, ty) {
        let mut lowered = Vec::with_capacity(fields.len());
        for (name, field_ty) in fields {
            path.push(name.clone());
            let value = bind_leaves(m, e, rhs, &field_ty, path, opts, args, next_arg)?;
            path.pop();
            lowered.push((name, value));
        }
        return Ok(Lowered::Record(lowered));
    }
    let (ty, elem) = mlir_type_of_ty(rhs, ty, opts.dtype).map_err(|err| {
        EmitError::at(
            rhs,
            format!(
                "`inputs` field `{}` has no tensor form, so it cannot be a function argument: {}",
                path.join("."),
                err.msg
            ),
        )
    })?;
    e.require_static_shape(rhs, &ty)?;
    let ssa = format!("%arg{next_arg}");
    *next_arg += 1;
    args.push((ssa.clone(), ty.clone(), elem));
    Ok(Lowered::Tensor(Value { ssa, ty, elem }))
}

/// The fields of a record type, or the whole-column types of a table type.
///
/// A `Table { columns, nrows }` column stores its PER-ROW type, so the whole
/// column is that type under one leading `nrows` axis: a scalar column of a
/// 4-row table is `tensor<4xf32>`, a `cartpow(reals, 3)` column
/// `tensor<4x3xf32>`, and a record-valued column a table of `nrows` rows.
fn fields_of(m: &Module, ty: &Type) -> Option<Vec<(String, Type)>> {
    match ty {
        Type::Table { columns, nrows } => Some(
            columns
                .iter()
                .map(|(name, column)| {
                    let column = match column {
                        Type::Record(fields) => Type::Table {
                            columns: fields.clone(),
                            nrows: *nrows,
                        },
                        row => Type::Array {
                            shape: Box::new([*nrows]),
                            elem: Box::new(row.clone()),
                        },
                    };
                    (m.resolve(*name).to_string(), column)
                })
                .collect(),
        ),
        Type::Record(fields) => Some(
            fields
                .iter()
                .map(|(name, field)| (m.resolve(*name).to_string(), field.clone()))
                .collect(),
        ),
        _ => None,
    }
}

/// The top-level fields an aggregate ABI input destructures into, as
/// `(name, whole-field type)` in declared order — `None` for a type with a
/// tensor form of its own (the ordinary one-argument case). See [`fields_of`].
fn aggregate_columns(m: &Module, rhs: NodeId) -> Option<Vec<(String, Type)>> {
    fields_of(m, m.type_of(rhs)?)
}

/// Every node from which an `odesolve` call is reachable, through module-level
/// bindings and called functions, starting from `roots`: what the coupled
/// pass of odesolve sensitivity control lowers again.
pub(crate) fn reaching_odesolve(m: &Module, roots: &[NodeId]) -> HashSet<NodeId> {
    let mut reaches: HashMap<NodeId, bool> = HashMap::new();
    let mut stack: Vec<(NodeId, bool)> = roots.iter().map(|&root| (root, false)).collect();
    while let Some((node, ready)) = stack.pop() {
        if reaches.contains_key(&node) && !ready {
            continue;
        }
        let mut children = m.node(node).children();
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = m.node(node)
            && let Some(binding) = m.binding_by_name(*name)
        {
            children.push(m.binding(binding).rhs);
        }
        if ready {
            let hit = is_builtin_call(m, node, "odesolve")
                || children
                    .iter()
                    .any(|child| reaches.get(child) == Some(&true));
            reaches.insert(node, hit);
        } else {
            // Mark the node in progress, so a shared descendant is visited once.
            reaches.insert(node, false);
            stack.push((node, true));
            stack.extend(
                children
                    .into_iter()
                    .filter(|child| !reaches.contains_key(child))
                    .map(|child| (child, false)),
            );
        }
    }
    reaches
        .into_iter()
        .filter(|&(_, hit)| hit)
        .map(|(node, _)| node)
        .collect()
}

/// A free-parameter declaration: `Phase::Parametric` (spec §04 "Phase of
/// an expression") AND structurally a bare `elementof(...)` call. The phase
/// check alone is not enough — see the module doc comment on why phase is a
/// taint over the whole dependent subtree, not a parameter-leaf marker.
fn is_free_param(m: &Module, rhs: NodeId) -> bool {
    m.phase_of(rhs) == Some(Phase::Parametric) && is_builtin_call(m, rhs, "elementof")
}

/// A fixed-phase input construct: structurally a bare `external(...)` or
/// `load_data(...)` call (spec §04 "fixed" phase — set at initialization,
/// immutable after). Listed in `inputs`, such a binding becomes a runtime
/// argument (the values are NOT baked; `load_data`'s shape comes from its
/// declared `valueset`); NOT listed, [`emit_logdensity_abi`] refuses. A purely structural check (like
/// [`is_free_param`]'s `elementof` test) — the phase taint is not needed to
/// distinguish these declarations.
fn is_fixed_input(m: &Module, rhs: NodeId) -> bool {
    is_builtin_call(m, rhs, "external") || is_builtin_call(m, rhs, "load_data")
}

/// Whether `id` is (structurally) a `Call` whose head is the builtin named
/// `name` — shared by [`is_free_param`]'s `elementof(...)` check,
/// [`is_fixed_input`]'s `external`/`load_data` check, and [`tuple_elems`]'s
/// `tuple(...)` check.
fn is_builtin_call(m: &Module, id: NodeId, name: &str) -> bool {
    matches!(
        m.node(id),
        Node::Call(c) if matches!(
            c.head,
            CallHead::Builtin(sym) if m.resolve(sym) == name
        )
    )
}
