//! Structural disintegration split for the explicit-DAG case (spec §06
//! "Structural disintegration").
//!
//! A literal record split exposes its complement fields as keyword-only inputs.
//! A literal vector split exposes one ordered input, `complement`, containing the
//! non-selected values in source order. Both preserve the selected value DAG and
//! refuse empty partitions and repeated vector selectors. A reversed record
//! partition additionally supports one affine Gaussian edge.

use crate::density::resolve_ref;
use flatppl_core::BuiltinId;
use flatppl_core::graph;
use flatppl_core::{
    Call, CallHead, Dim, Inputs, Module, NamedArg, NamedKind, Node, NodeId, Ref, RefNs, Scalar,
    Symbol, Type,
};
use std::collections::HashSet;

/// Split `disint_node = disintegrate(selector, lawof(record(fields)))` into a
/// `(kernel, marginal)` pair, structurally (spec §06 "Structural
/// disintegration").
///
/// - `kernel` = `kernelof(record(<selected %fields, verbatim value nodes>),
///   <keyword-only non-selected fields>)` — the conditional of
///   the SELECTED fields, with the NON-selected fields as boundary inputs (so
///   `likelihoodof(kernel, data)` scores the selected fields given the rest).
/// - `marginal` = `lawof(record(<non-selected %fields, verbatim value nodes>))`
///   — the joint law over the NON-selected fields.
///
/// Returns an error (caller refuses) for any shape outside the explicit DAG case:
/// - `disint_node` is not a 2-arg `disintegrate` call;
/// - the measure (after its alias chain) is not `lawof(record(field…))`, or the
///   record carries positional args / a non-`%field` named entry;
/// - the selector is not a string literal or `vector` of string literals
///   naming fields of the record (a name not present in the record, or an
///   empty selector, refuses);
/// - the selected or the non-selected set is empty (a vacuous split);
/// - a NON-selected field's value is not a bare `%ref` (its boundary-input
///   `Ref` cannot be formed — outside the explicit-DAG shape);
/// - outside the affine Gaussian case, the NON-selected marginal is not closed: some non-selected field
///   transitively DEPENDS on a selected field (a causally REVERSED selector), so
///   `jointchain(marginal, kernel) ≢ joint` (§06 "Structural disintegration").
///
/// A `jointchain` joint splits along its last kernel ([`split_jointchain`]), a
/// `joint` along any whole components ([`split_joint`]). The error text names the obstacle.
pub fn split_disintegrate(m: &mut Module, disint_node: NodeId) -> Result<(NodeId, NodeId), String> {
    // 1. Recognize `disintegrate(selector, M)` with exactly two arguments.
    let c = graph::expect_call(m, disint_node, BuiltinId::Disintegrate).ok_or(NOT_EXPLICIT)?;
    if c.args.len() != 2 {
        return Err(NOT_EXPLICIT.into());
    }
    let selector = c.args[0];
    let measure = c.args[1];

    let (resolved, _) = crate::density::resolve_ref_chain(m, measure);
    match crate::density::builtin_op(m, resolved) {
        Some(op @ (BuiltinId::Jointchain | BuiltinId::Joint)) => {
            let selection = parse_selection(m, selector).ok_or(
                "a `disintegrate` selector must be a literal name, index, or vector of them",
            )?;
            return split_product(m, &selection, resolved, op);
        }
        Some(BuiltinId::Kchain) => {
            return Err(
                "a `kchain` marginalizes its intermediate variates, so its DAG \
                        has no factor boundary to split along"
                    .into(),
            );
        }
        _ => {}
    }

    // 2. Parse the selector into the SELECTED field-name set, then run the shared
    //    structural split on `M`.
    let split = if let Some(selected_names) = selector_names(m, selector) {
        split_law_record(m, &selected_names, measure).and_then(|(kernel, marginal)| {
            if !matches!(m.node(selector), Node::Lit(Scalar::Str(_))) {
                return Some((kernel, marginal));
            }
            let Node::Call(mut call) = m.node(kernel).clone() else {
                return None;
            };
            let selected = graph::expect_call(m, call.args[0], BuiltinId::Record)?
                .named
                .first()?
                .value;
            call.args = Box::new([selected]);
            let scalar = m.alloc(Node::Call(call));
            m.set_auto_inputs(scalar, m.auto_inputs_of(kernel)?.to_vec().into());
            Some((scalar, marginal))
        })
    } else {
        split_law_vector(m, selector, measure)
    };
    split.ok_or_else(|| NOT_EXPLICIT.into())
}

const NOT_EXPLICIT: &str = "disintegrate is not an explicit `lawof(record(…))`, `lawof(vector(…))`, \
     `joint(…)` or `jointchain(…)` structural split";

/// A parsed `disintegrate` selector (spec §06: selectors work like in `get`).
/// `bare` marks a single name or index, which selects the bare value.
enum Selection {
    Names { names: Vec<Box<str>>, bare: bool },
    Indices { indices: Vec<i64>, bare: bool },
}

fn parse_selection(m: &Module, node: NodeId) -> Option<Selection> {
    let bare = matches!(m.node(node), Node::Lit(_));
    if let Some(names) = selector_names(m, node) {
        return Some(Selection::Names { names, bare });
    }
    let indices = match m.node(node) {
        Node::Lit(Scalar::Int(index)) => vec![*index],
        Node::Call(call) if matches!(call.head, CallHead::Builtin(BuiltinId::Vector)) => call
            .args
            .iter()
            .map(|id| match m.node(*id) {
                Node::Lit(Scalar::Int(index)) => Some(*index),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?,
        _ => return None,
    };
    (!indices.is_empty()).then_some(Selection::Indices { indices, bare })
}

fn split_product(
    m: &mut Module,
    selection: &Selection,
    node: NodeId,
    op: BuiltinId,
) -> Result<(NodeId, NodeId), String> {
    if op == BuiltinId::Joint {
        split_joint(m, selection, node)
    } else {
        split_jointchain(m, selection, node)
    }
}

/// The variate slots one component of a `joint` or `jointchain` fills: record
/// fields, or a run of vector positions.
#[derive(Clone)]
enum Slots {
    Fields(Vec<Symbol>),
    Positions { len: u32, scalar: bool },
}

/// The `(label, component)` pairs of a `joint` or `jointchain` call, `None` for
/// a call that mixes positional and keyword components.
fn components_of(m: &Module, node: NodeId, op: BuiltinId) -> Option<Vec<(Option<Symbol>, NodeId)>> {
    let call = graph::expect_call(m, node, op)?;
    if !call.args.is_empty() && !call.named.is_empty() {
        return None;
    }
    let mut components: Vec<_> = call.args.iter().map(|&arg| (None, arg)).collect();
    components.extend(call.named.iter().map(|arg| (Some(arg.name), arg.value)));
    Some(components)
}

/// The slots of a component whose variate has type `domain`. A label holds the
/// whole variate (§06 keyword forms).
fn slots_of(label: Option<Symbol>, domain: Option<&Type>) -> Option<Slots> {
    if let Some(label) = label {
        return Some(Slots::Fields(vec![label]));
    }
    match domain? {
        Type::Record(fields) => Some(Slots::Fields(
            fields.iter().map(|(name, _)| *name).collect(),
        )),
        Type::Scalar(_) => Some(Slots::Positions {
            len: 1,
            scalar: true,
        }),
        Type::Array { shape, .. } if shape.len() == 1 => match shape[0] {
            Dim::Static(len) => Some(Slots::Positions { len, scalar: false }),
            Dim::Dynamic => None,
        },
        _ => None,
    }
}

/// Which components a selection takes. `Ok(None)` when the selection divides
/// the variate of some component, `Err` for a malformed selection.
fn select_components(
    m: &Module,
    slots: &[Slots],
    selection: &Selection,
    op: &str,
) -> Result<Option<Vec<bool>>, String> {
    let mut covered: Vec<usize> = vec![0; slots.len()];
    match selection {
        Selection::Names { names, .. } => {
            let distinct: HashSet<&str> = names.iter().map(|s| s.as_ref()).collect();
            if distinct.len() != names.len() {
                return Err(format!("the selector {names:?} names a field twice"));
            }
            for name in names {
                let owner = slots.iter().position(|s| match s {
                    Slots::Fields(fields) => fields.iter().any(|f| m.resolve(*f) == name.as_ref()),
                    Slots::Positions { .. } => false,
                });
                let Some(owner) = owner else {
                    return Err(format!(
                        "the selector names {name:?}, which is not a field of the `{op}` variate"
                    ));
                };
                covered[owner] += 1;
            }
        }
        Selection::Indices { indices, .. } => {
            if indices.windows(2).any(|w| w[0] >= w[1]) {
                return Err(format!(
                    "the selector {indices:?} must list positions in ascending order"
                ));
            }
            let mut start = 1i64;
            let mut ranges = Vec::with_capacity(slots.len());
            for s in slots {
                let Slots::Positions { len, .. } = s else {
                    return Err(format!(
                        "a record-valued `{op}` is split by field names, not indices"
                    ));
                };
                ranges.push(start..start + i64::from(*len));
                start += i64::from(*len);
            }
            for index in indices {
                let Some(owner) = ranges.iter().position(|r| r.contains(index)) else {
                    return Err(format!(
                        "the selector index {index} is outside the `{op}` variate of length {}",
                        start - 1
                    ));
                };
                covered[owner] += 1;
            }
        }
    }
    let mut mask = Vec::with_capacity(slots.len());
    for (s, &count) in slots.iter().zip(&covered) {
        let size = match s {
            Slots::Fields(fields) => fields.len(),
            Slots::Positions { len, .. } => *len as usize,
        };
        if count != 0 && count != size {
            return Ok(None);
        }
        mask.push(count != 0);
    }
    Ok(Some(mask))
}

fn describe(m: &Module, slots: &[Slots]) -> String {
    let mut start = 1;
    let parts: Vec<String> = slots
        .iter()
        .map(|s| match s {
            Slots::Fields(fields) => {
                let names: Vec<&str> = fields.iter().map(|f| m.resolve(*f)).collect();
                format!("{names:?}")
            }
            Slots::Positions { len, .. } => {
                let range = format!("[{}..{}]", start, start + len - 1);
                start += len;
                range
            }
        })
        .collect();
    parts.join(", ")
}

/// Split `jointchain(M, K₁, …, Kₙ)` along the variates of `Kₙ`.
///
/// `jointchain` is left-associative, so the chain is `jointchain(A, Kₙ)` with
/// `A = jointchain(M, K₁, …, Kₙ₋₁)` (`A = M` for one kernel). Its density is
/// `p_A(c) · p_Kₙ(s | c)`, where `c` is the `cat` of the variates left of `Kₙ`,
/// which is also what `Kₙ` receives. So `(c ↦ Kₙ(c), A)` satisfies the
/// disintegration identity exactly. Any other selection would need a marginal
/// inside a kernel or a composition of several kernels, so it refuses.
fn split_jointchain(
    m: &mut Module,
    selection: &Selection,
    chain: NodeId,
) -> Result<(NodeId, NodeId), String> {
    let components = components_of(m, chain, BuiltinId::Jointchain).ok_or(
        "a `jointchain` with both positional and keyword components has no single variate \
         layout to split",
    )?;
    let n = components.len();
    if n < 2 {
        return Err("a `jointchain` needs a base and at least one kernel to split".into());
    }
    let Some(domain) = measure_domain(m, chain) else {
        return Err("the `jointchain` variate type is unresolved".into());
    };
    // A kernel's variate is its body's; a component that is not a reified
    // callable leaves its slots unknown.
    let slots: Vec<Option<Slots>> = components
        .iter()
        .enumerate()
        .map(|(i, &(label, node))| {
            let source = if i == 0 {
                Some(node)
            } else {
                crate::kernel::resolve_reified(m, node).map(|kernel| kernel.body)
            };
            slots_of(label, source.and_then(|s| measure_domain(m, s)).as_ref())
        })
        .collect();
    let last = slots[n - 1].clone().ok_or(
        "the variate of the last `jointchain` kernel is unresolved, or the kernel is not a \
         reified callable",
    )?;
    let mask = slots
        .iter()
        .cloned()
        .collect::<Option<Vec<_>>>()
        .map(|known| select_components(m, &known, selection, "jointchain"))
        .transpose()?
        .flatten();
    let only_last = |mask: &[bool]| mask.iter().enumerate().all(|(i, &s)| s == (i == n - 1));
    let spans_trailing = |mask: &[bool]| {
        let first = mask.iter().position(|&s| s);
        matches!(first, Some(j) if j >= 1 && j < n - 1 && mask[j..].iter().all(|&s| s))
    };
    match &mask {
        Some(mask) if only_last(mask) => {}
        Some(mask) if spans_trailing(mask) => {
            return Err(
                "the selector spans several trailing `jointchain` kernels, and a split needs \
                 one: write one kernel that draws all the selected variates, and pass it as the \
                 last `jointchain` argument"
                    .into(),
            );
        }
        _ => {
            let drawn = describe(m, std::slice::from_ref(&last));
            let named = match selection {
                Selection::Names { names, .. } => format!("{names:?}"),
                Selection::Indices { indices, .. } => format!("{indices:?}"),
            };
            return Err(format!(
                "disintegrate of a `jointchain` splits only along the variates of its last \
                 kernel: the selector names {named}, the last kernel draws {drawn}"
            ));
        }
    }
    let (label, kernel_node) = components[n - 1];
    let marginal_prefix = |m: &mut Module| {
        crate::jointchain::prefix_chain(m, chain, n - 1).expect("the chain is a jointchain")
    };
    match (&domain, selection, &last) {
        (Type::Record(fields), Selection::Names { names, bare }, Slots::Fields(last_fields)) => {
            if *bare && label.is_none() {
                return Err(bare_name_refusal("jointchain", &names[0]));
            }
            let complement: Vec<Symbol> = fields
                .iter()
                .map(|(name, _)| *name)
                .filter(|name| !last_fields.contains(name))
                .collect();
            let (entries, values) = record_placeholders(m, &complement);
            // `Kₙ` receives the record of the preceding variates, as in the chain.
            let input = crate::density::build_record(m, &values);
            let applied = apply(m, kernel_node, input);
            let body = match label {
                Some(label) if !*bare => keyword_joint(m, &[(label, applied)]),
                _ => applied,
            };
            let kernel = record_kernel(m, body, entries);
            let marginal = match components[0] {
                _ if n > 2 => marginal_prefix(m),
                (Some(label), base) => keyword_joint(m, &[(label, base)]),
                (None, base) => base,
            };
            Ok((kernel, marginal))
        }
        (
            Type::Array { .. },
            Selection::Indices { indices, bare },
            Slots::Positions { scalar, .. },
        ) => {
            if *bare && !scalar {
                return Err(bare_index_refusal("jointchain", indices[0]));
            }
            let base_scalar = matches!(slots[0], Some(Slots::Positions { scalar: true, .. }));
            let (reference, point) = placeholder(m, "complement");
            // The first kernel receives the base variate unchanged, later ones the `cat`.
            let input = if n == 2 && base_scalar {
                let one = m.alloc(Node::Lit(Scalar::Int(1)));
                graph::call(m, BuiltinId::Get, &[point, one])
            } else {
                point
            };
            let applied = apply(m, kernel_node, input);
            let body = if *scalar && !*bare {
                single_vector(m, applied)
            } else {
                applied
            };
            let kernel = vector_kernel(m, body, reference);
            // The positional complement is a vector even for one scalar base.
            let marginal = match components[0].1 {
                _ if n > 2 => marginal_prefix(m),
                base if base_scalar => single_vector(m, base),
                base => base,
            };
            Ok((kernel, marginal))
        }
        _ => Err("disintegrate of a `jointchain` needs a record or vector variate".into()),
    }
}

/// Split an independent `joint(M₁, …, Mₖ)` along any subset of its components.
///
/// The density is `∏ pᵢ(vᵢ)`, so for a selected set `S` and its complement `R`,
/// `ν(C × B) = M_R(C) · M_S(B) = ∫_C M_S(B) dM_R`. The kernel is therefore the
/// constant `c ↦ joint(S)` and the marginal is `joint(R)`, each in the original
/// component order. A selection that divides one component's variate refuses.
fn split_joint(
    m: &mut Module,
    selection: &Selection,
    product: NodeId,
) -> Result<(NodeId, NodeId), String> {
    let components = components_of(m, product, BuiltinId::Joint).ok_or(
        "a `joint` with both positional and keyword components has no single variate layout \
         to split",
    )?;
    let slots = components
        .iter()
        .map(|&(label, node)| slots_of(label, measure_domain(m, node).as_ref()))
        .collect::<Option<Vec<_>>>()
        .ok_or("the variate of a `joint` component is unresolved")?;
    let Some(mask) = select_components(m, &slots, selection, "joint")? else {
        let named = match selection {
            Selection::Names { names, .. } => format!("{names:?}"),
            Selection::Indices { indices, .. } => format!("{indices:?}"),
        };
        return Err(format!(
            "disintegrate of a `joint` splits only along whole components: the selector names \
             {named}, the components draw {}",
            describe(m, &slots)
        ));
    };
    if mask.iter().all(|&s| s) {
        return Err(
            "the selector takes every `joint` component, which leaves nothing to \
                    condition on"
                .into(),
        );
    }
    let pick =
        |want: bool| -> Vec<usize> { (0..mask.len()).filter(|&i| mask[i] == want).collect() };
    let (selected, rest) = (pick(true), pick(false));
    let keyword = components[0].0.is_some();
    match selection {
        Selection::Names { names, bare } => {
            if *bare && !keyword {
                return Err(bare_name_refusal("joint", &names[0]));
            }
            let body = if *bare {
                components[selected[0]].1
            } else {
                part_measure(m, &components, &slots, &selected)
            };
            let complement: Vec<Symbol> = rest
                .iter()
                .flat_map(|&i| match &slots[i] {
                    Slots::Fields(fields) => fields.clone(),
                    Slots::Positions { .. } => Vec::new(),
                })
                .collect();
            let (entries, _) = record_placeholders(m, &complement);
            let kernel = record_kernel(m, body, entries);
            Ok((kernel, part_measure(m, &components, &slots, &rest)))
        }
        Selection::Indices { indices, bare } => {
            let scalar = matches!(slots[selected[0]], Slots::Positions { scalar: true, .. });
            if *bare && !scalar {
                return Err(bare_index_refusal("joint", indices[0]));
            }
            let body = if *bare {
                components[selected[0]].1
            } else {
                part_measure(m, &components, &slots, &selected)
            };
            let (reference, _) = placeholder(m, "complement");
            let kernel = vector_kernel(m, body, reference);
            Ok((kernel, part_measure(m, &components, &slots, &rest)))
        }
    }
}

/// The `joint` of the components at `picked`, shaped like the original variate:
/// a record for labelled or record components, a vector for positions.
fn part_measure(
    m: &mut Module,
    components: &[(Option<Symbol>, NodeId)],
    slots: &[Slots],
    picked: &[usize],
) -> NodeId {
    if let Some(labelled) = picked
        .iter()
        .map(|&i| components[i].0.map(|label| (label, components[i].1)))
        .collect::<Option<Vec<_>>>()
    {
        return keyword_joint(m, &labelled);
    }
    if let [only] = picked {
        return match slots[*only] {
            Slots::Positions { scalar: true, .. } => single_vector(m, components[*only].1),
            _ => components[*only].1,
        };
    }
    let nodes: Vec<NodeId> = picked.iter().map(|&i| components[i].1).collect();
    graph::call(m, BuiltinId::Joint, &nodes)
}

fn bare_name_refusal(op: &str, name: &str) -> String {
    format!(
        "a bare-name selector would unwrap a field of a `{op}` component's record; select \
         [{name:?}] instead"
    )
}

fn bare_index_refusal(op: &str, index: i64) -> String {
    format!(
        "a bare index selects a scalar, but the selected `{op}` component draws a vector; \
         select [{index}] instead"
    )
}

type Field = (Symbol, NodeId);

/// Keyword-only placeholders for a record complement (§06: "For a record-shaped
/// complement, `kernel` takes its fields as keyword-only inputs").
fn record_placeholders(m: &mut Module, complement: &[Symbol]) -> (Vec<(Symbol, Ref)>, Vec<Field>) {
    let mut entries = Vec::with_capacity(complement.len());
    let mut values = Vec::with_capacity(complement.len());
    for &name in complement {
        let (reference, point) = placeholder(m, m.resolve(name).to_string().as_str());
        entries.push((name, reference));
        values.push((name, point));
    }
    (entries, values)
}

/// `functionof(body)` with keyword-only inputs. The body is a measure, so it is
/// `functionof`, not `kernelof` (§04).
fn record_kernel(m: &mut Module, body: NodeId, entries: Vec<(Symbol, Ref)>) -> NodeId {
    let kernel = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(BuiltinId::Functionof),
        args: Box::new([body]),
        named: Box::default(),
        inputs: Some(Inputs::Auto),
    }));
    m.set_auto_inputs(kernel, entries.into());
    kernel
}

/// `functionof(body)` with one ordered input, `complement` (§06).
fn vector_kernel(m: &mut Module, body: NodeId, reference: Ref) -> NodeId {
    let label = m.intern("complement");
    m.alloc(Node::Call(Call {
        head: CallHead::Builtin(BuiltinId::Functionof),
        args: Box::new([body]),
        named: Box::default(),
        inputs: Some(Inputs::Spec(Box::new([(label, reference)]))),
    }))
}

fn measure_domain(m: &Module, node: NodeId) -> Option<Type> {
    let (resolved, _) = crate::density::resolve_ref_chain(m, node);
    match m.type_of(node).or_else(|| m.type_of(resolved))? {
        Type::Measure { domain, .. } => Some(domain.as_ref().clone()),
        _ => None,
    }
}

/// A fresh `%local` boundary placeholder and a reference to it.
fn placeholder(m: &mut Module, stem: &str) -> (Ref, NodeId) {
    let reference = Ref {
        ns: RefNs::Local,
        name: m.intern(&format!("_{stem}_{}_", m.node_count())),
    };
    (reference, m.alloc(Node::Ref(reference)))
}

fn apply(m: &mut Module, callee: NodeId, argument: NodeId) -> NodeId {
    m.alloc(Node::Call(Call {
        head: CallHead::User(callee),
        args: Box::new([argument]),
        named: Box::default(),
        inputs: None,
    }))
}

/// `joint(label = measure, …)`: labelled variates as one record (§06 keyword form).
fn keyword_joint(m: &mut Module, labelled: &[(Symbol, NodeId)]) -> NodeId {
    m.alloc(Node::Call(Call {
        head: CallHead::Builtin(BuiltinId::Joint),
        args: Box::default(),
        named: labelled
            .iter()
            .map(|&(name, value)| NamedArg {
                kind: NamedKind::Field,
                name,
                value,
            })
            .collect(),
        inputs: None,
    }))
}

/// `iid(measure, 1)`: a scalar variate as a one-element vector.
fn single_vector(m: &mut Module, measure: NodeId) -> NodeId {
    let one = m.alloc(Node::Lit(Scalar::Int(1)));
    graph::call(m, BuiltinId::Iid, &[measure, one])
}

/// The core structural split (spec §06 "Structural disintegration"), factored out
/// of [`split_disintegrate`] so the `restrict` desugaring
/// ([`rewrite_restrict`]) can reuse it directly with the field-names of the
/// observed record — without fabricating a synthetic `disintegrate(vector(…), M)`
/// node. `selected_names` are the already-parsed SELECTED field names; `measure`
/// is `M` (resolved through its alias chain below to `lawof(record(field…))`).
///
/// Returns the same `(kernel, marginal)` pair as [`split_disintegrate`], and
/// `None` (caller refuses) for every shape outside the explicit DAG case — see
/// [`split_disintegrate`]'s doc for the exhaustive list.
fn split_law_record(
    m: &mut Module,
    selected_names: &[Box<str>],
    measure: NodeId,
) -> Option<(NodeId, NodeId)> {
    // Resolve `M` through its alias chain to `lawof(record(field…))`.
    let (measure_resolved, _) = resolve_ref(m, measure);
    let lawof = graph::expect_call(m, measure_resolved, BuiltinId::Lawof)?;
    if lawof.args.len() != 1 {
        return None;
    }
    let record_arg = lawof.args[0];
    let (record_resolved, _) = resolve_ref(m, record_arg);
    let record = graph::expect_call(m, record_resolved, BuiltinId::Record)?;
    if !record.args.is_empty() {
        // A record with positional args is not a field-keyed product.
        return None;
    }
    // Gather the record's `%field name value` entries (verbatim value nodes),
    // in order; refuse any non-`%field` named entry.
    let mut fields: Vec<(Symbol, NodeId)> = Vec::with_capacity(record.named.len());
    for na in record.named.iter() {
        if na.kind != NamedKind::Field {
            return None;
        }
        fields.push((na.name, na.value));
    }
    if fields.is_empty() {
        return None;
    }

    // Every selected name must be a field of the record.
    let is_selected = |name: Symbol| selected_names.iter().any(|s| m.resolve(name) == &**s);
    let all_present = selected_names
        .iter()
        .all(|s| fields.iter().any(|(n, _)| m.resolve(*n) == &**s));
    if !all_present {
        return None;
    }

    // Partition the record fields into SELECTED and NON-selected, preserving
    //    record order within each group.
    let mut selected_fields: Vec<(Symbol, NodeId)> = Vec::new();
    let mut nonselected_fields: Vec<(Symbol, NodeId)> = Vec::new();
    for &(name, value) in &fields {
        if is_selected(name) {
            selected_fields.push((name, value));
        } else {
            nonselected_fields.push((name, value));
        }
    }
    // A vacuous split (nothing selected, or nothing left to condition on) is not
    // a structural disintegration.
    if selected_fields.is_empty() || nonselected_fields.is_empty() {
        return None;
    }

    // The kernel's boundary inputs are the NON-selected fields. Each entry is
    // `(name, ref)` where `ref` is how the value is referenced — a bare `%ref`
    // in the explicit-DAG shape (`(%field theta1 (%ref self theta1))`). A
    // non-ref value falls outside the case → refuse.
    let mut spec_inputs: Vec<(Symbol, Ref)> = Vec::with_capacity(nonselected_fields.len());
    for &(name, value) in &nonselected_fields {
        let Node::Ref(r) = m.node(value) else {
            return None;
        };
        spec_inputs.push((name, *r));
    }

    // Enforce the closed-marginal invariant (spec §06 "Structural disintegration":
    // the split is valid only when `jointchain(marginal, kernel) ≡ joint`). The
    // NON-selected fields form the marginal; for that equivalence the SELECTED
    // fields must be causally DOWNSTREAM — so no NON-selected field may
    // (transitively) DEPEND on a SELECTED variate.
    //
    // The comparison is between RESOLVED BINDING NAMES on both sides, NOT the
    // selector's surface field LABELS. A record may alias a variate under a field
    // whose label differs from its binding (`(%field mu_param (%ref self theta1))`);
    // intersecting the non-selected closure (a set of BINDING names) against the
    // selector's field-name strings — a DIFFERENT namespace — would then miss the
    // dependency and wrongly emit a vacuous kernel + non-closed marginal for a
    // causally REVERSED selector (a silent-wrong-density). So compare like with
    // like:
    //   - `selected_bindings`: the binding names each SELECTED field's value
    //     DIRECTLY references, plus every name a bare-name alias chain from them
    //     reaches (a transform value's whole subtree is scanned, but a variate's
    //     rhs is NOT descended into, since we want the selected variates
    //     themselves, not their upstream closure).
    //     `(%field mu_param (%ref self theta1))` ⇒ `theta1`; with `T1 = theta1`,
    //     `(%field mu_param (%ref self T1))` ⇒ `T1`, `theta1`.
    //   - `reachable`: the transitive generative closure of the NON-selected
    //     fields (following `(%ref self …)` into each binding's rhs AND across a
    //     reified callable's `%specinputs` cut).
    // Symbols come from the same module interner on both sides, so a bare-name
    // intersection is exact. If it is non-empty, a non-selected field
    // (transitively) depends on a selected variate → the marginal is not closed
    // and the selector is causally REVERSED → refuse (fail-closed,
    // refuse-don't-mislower). One affine Gaussian edge instead has an exact
    // reverse conditional. Its complement still uses the ordinary marginalizer.
    let mut selected_bindings: HashSet<Symbol> = HashSet::new();
    for &(_, value) in &selected_fields {
        collect_selected_bindings(m, value, &mut selected_bindings);
    }
    let mut reachable: HashSet<Symbol> = HashSet::new();
    for &(_, value) in &nonselected_fields {
        collect_reachable_bindings(m, value, &mut reachable);
    }
    if reachable
        .iter()
        .any(|name| selected_bindings.contains(name))
    {
        let draw =
            crate::marginal::gaussian::conditional_draw(m, &selected_fields, &nonselected_fields)?;
        selected_fields[0].1 = draw;
    }

    // Build the kernel: `kernelof(record(<selected fields>), %specinputs(…))`.
    let record_sym = flatppl_core::BuiltinId::Record;
    let kernel_body = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(record_sym),
        args: Vec::<NodeId>::new().into(),
        named: selected_fields
            .iter()
            .map(|&(name, value)| NamedArg {
                kind: NamedKind::Field,
                name,
                value,
            })
            .collect::<Vec<_>>()
            .into(),
        inputs: None,
    }));
    let kernelof_sym = flatppl_core::BuiltinId::Kernelof;
    let kernel = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(kernelof_sym),
        args: vec![kernel_body].into(),
        named: Vec::<NamedArg>::new().into(),
        inputs: Some(Inputs::Auto),
    }));
    m.set_auto_inputs(kernel, spec_inputs.into());

    // Build the marginal: `lawof(record(<non-selected fields>))`.
    let marginal_body = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(record_sym),
        args: Vec::<NodeId>::new().into(),
        named: nonselected_fields
            .iter()
            .map(|&(name, value)| NamedArg {
                kind: NamedKind::Field,
                name,
                value,
            })
            .collect::<Vec<_>>()
            .into(),
        inputs: None,
    }));
    let lawof_sym = flatppl_core::BuiltinId::Lawof;
    let marginal = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(lawof_sym),
        args: vec![marginal_body].into(),
        named: Vec::<NamedArg>::new().into(),
        inputs: None,
    }));

    Some((kernel, marginal))
}

/// Indexed explicit DAGs retain their vector complement as one ordered input.
fn split_law_vector(m: &mut Module, selector: NodeId, measure: NodeId) -> Option<(NodeId, NodeId)> {
    let measure = crate::density::resolve_ref_chain(m, measure).0;
    let law = graph::expect_call(m, measure, BuiltinId::Lawof)?;
    let vector = crate::density::resolve_ref_chain(m, *law.args.first()?).0;
    let values = graph::expect_call(m, vector, BuiltinId::Vector)?
        .args
        .to_vec();
    let (indices, scalar) = match m.node(selector) {
        Node::Lit(Scalar::Int(index)) => (vec![*index], true),
        Node::Call(call) if matches!(call.head, CallHead::Builtin(BuiltinId::Vector)) => (
            call.args
                .iter()
                .map(|id| match m.node(*id) {
                    Node::Lit(Scalar::Int(index)) => Some(*index),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?,
            false,
        ),
        _ => return None,
    };
    if indices.is_empty()
        || indices.iter().any(|i| *i < 1 || *i as usize > values.len())
        || indices.iter().collect::<HashSet<_>>().len() != indices.len()
    {
        return None;
    }
    let fields: Vec<_> = values
        .iter()
        .enumerate()
        .map(|(i, value)| (m.intern(&format!("component_{}", i + 1)), *value))
        .collect();
    let selected: Vec<Box<str>> = indices
        .iter()
        .map(|i| format!("component_{i}").into())
        .collect();
    let record = crate::density::build_record(m, &fields);
    let record_law = graph::call(m, BuiltinId::Lawof, &[record]);
    let (named_kernel, _) = split_law_record(m, &selected, record_law)?;
    let boundary = m.auto_inputs_of(named_kernel)?.to_vec();
    let named_body = graph::expect_call(m, named_kernel, BuiltinId::Kernelof)?.args[0];
    let named_fields = &graph::expect_call(m, named_body, BuiltinId::Record)?.named;
    let selected_values: Vec<_> = selected
        .iter()
        .map(|label| {
            named_fields
                .iter()
                .find(|field| m.resolve(field.name) == label.as_ref())
                .map(|field| field.value)
        })
        .collect::<Option<_>>()?;
    let body = if scalar {
        selected_values[0]
    } else {
        graph::call(m, BuiltinId::Vector, &selected_values)
    };
    let complement: Vec<_> = values
        .iter()
        .enumerate()
        .filter(|(i, _)| !indices.contains(&(*i as i64 + 1)))
        .map(|(_, value)| *value)
        .collect();
    let marginal_body = graph::call(m, BuiltinId::Vector, &complement);
    let marginal = graph::call(m, BuiltinId::Lawof, &[marginal_body]);
    let label = m.intern("complement");
    let reference = Ref {
        ns: RefNs::Local,
        name: m.intern(&format!("_complement_{}_", m.node_count())),
    };
    let point = m.alloc(Node::Ref(reference));
    let bound: Vec<_> = boundary
        .iter()
        .enumerate()
        .map(|(i, (_, target))| {
            let index = m.alloc(Node::Lit(Scalar::Int(i as i64 + 1)));
            (*target, graph::call(m, BuiltinId::Get, &[point, index]))
        })
        .collect();
    let body =
        crate::kernel::substitute_admitted(m, body, &bound, crate::kernel::Substitute::All, true);
    let kernelof = flatppl_core::BuiltinId::Kernelof;
    let kernel = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(kernelof),
        args: Box::new([body]),
        named: Box::default(),
        inputs: Some(Inputs::Spec(Box::new([(label, reference)]))),
    }));
    Some((kernel, marginal))
}

/// Collect (into `out`) the names of every top-level binding transitively
/// reachable from `start` by following `(%ref self …)` edges into each
/// referenced binding's rhs — the generative closure of `start` (spec §06,
/// the sub-DAG a field depends on). Used by [`split_law_record`] to test the
/// closed-marginal invariant: the non-selected marginal is closed iff none of
/// its fields' closures reach a selected variate's binding.
///
/// `out` doubles as the visited-set for bindings, so a binding's rhs is walked
/// at most once — the walk terminates even on a (malformed) cyclic self-ref
/// graph. Only `(%ref self …)` edges are followed (module/local refs cannot name
/// a top-level selected field of this record, so ignoring them is sound and
/// conservative).
///
/// The walk also follows a `Call`'s reification boundary inputs
/// (`Inputs::Spec` — the `%specinputs`/`kernelof`/`functionof` cut). Those
/// `(Symbol, Ref)` source refs are a real dependency edge but are NOT visited by
/// `Node::children()` (core `node.rs`, `for_each_child` — the `Inputs` bucket is
/// name/ref leaves, not child sub-nodes). Without following them, a non-selected
/// field whose closure passes through a reified callable whose cut references a
/// SELECTED variate would be invisible here → under-refuse. Each boundary
/// `Ref(SelfMod, …)` is treated exactly like a `(%ref self …)` edge (a `%local`
/// placeholder is not a binding ref, so it is skipped).
fn collect_reachable_bindings(m: &Module, start: NodeId, out: &mut HashSet<Symbol>) {
    let mut stack = vec![start];
    while let Some(id) = stack.pop() {
        let node = m.node(id);
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = node
        {
            let name = *name;
            // First visit of this binding: record it, then descend into its rhs.
            if out.insert(name)
                && let Some(bid) = m.binding_by_name(name)
            {
                stack.push(m.declared_binding_rhs(bid));
            }
            continue;
        }
        // Follow a reification's `%specinputs` boundary source refs (invisible to
        // `children()`), enqueuing each `(%ref self …)` cut like a body edge.
        if let Node::Call(c) = node
            && let Some(Inputs::Spec(entries)) = &c.inputs
        {
            for (_, r) in entries.iter() {
                if r.ns == RefNs::SelfMod
                    && out.insert(r.name)
                    && let Some(bid) = m.binding_by_name(r.name)
                {
                    stack.push(m.declared_binding_rhs(bid));
                }
            }
        }
        for c in node.children() {
            stack.push(c);
        }
    }
}

/// Collect (into `out`) the binding names a SELECTED field's value DIRECTLY
/// references — the selected variates themselves. Unlike
/// [`collect_reachable_bindings`], this does NOT descend into a referenced
/// binding's rhs: it scans only the syntactic subtree of `start`, recording each
/// `(%ref self …)` name (and each `%specinputs` boundary `Ref(SelfMod, …)`) as a
/// leaf. Descending would fold the selected variate's own upstream closure into
/// the set and OVER-refuse the valid direction (e.g. selecting the downstream
/// `obs` whose rhs references the non-selected `theta1`/`theta2` would then
/// wrongly intersect them). `seen` bounds the syntactic walk against shared DAG
/// nodes.
fn collect_selected_bindings(m: &Module, start: NodeId, out: &mut HashSet<Symbol>) {
    let mut stack = vec![start];
    let mut seen: HashSet<NodeId> = HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = m.node(id);
        if let Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }) = node
        {
            // A selected variate: record it, but do NOT descend into its rhs.
            // A bare-name alias names the same variate (§04), so follow it.
            out.insert(*name);
            if let Some(bid) = m.binding_by_name(*name)
                && let rhs = m.binding(bid).rhs
                && matches!(m.node(rhs), Node::Ref(r) if r.ns == RefNs::SelfMod)
            {
                stack.push(rhs);
            }
            continue;
        }
        if let Node::Call(c) = node
            && let Some(Inputs::Spec(entries)) = &c.inputs
        {
            for (_, r) in entries.iter() {
                if r.ns == RefNs::SelfMod {
                    out.insert(r.name);
                }
            }
        }
        for c in node.children() {
            stack.push(c);
        }
    }
}

/// Desugar `restrict(M, x)` into `bayesupdate(likelihoodof(kernel, x), marginal)`
/// where `(kernel, marginal) = disintegrate([field-names of x], M)` (spec §06
/// "Measure restriction": `restrict(M, x)` is the non-normalized conditional of
/// `M` given the observed values `x`). Returns the desugared node — the driver
/// substitutes it for the `restrict` binding's RHS, and the resulting
/// `bayesupdate` lowers via the existing posterior path.
///
/// `x` may be given either as an explicit `record(field…)` positional argument,
/// or as the spec's idiomatic keyword-splat — `restrict(M, a = …, b = …)`,
/// auto-splat-equivalent to `restrict(M, record(a = …, b = …))` (spec §06
/// "Measure restriction"). The parser leaves a splat's `field = value` pairs as
/// bare `%kwarg` entries directly on the `restrict` call (`named_kind_for` in
/// `crates/syntax/src/parser.rs` only tags `%field` for
/// record/table/joint/jointchain/cartprod, not `restrict`) rather than
/// synthesizing a `record(...)` node, so this normalizes them into one,
/// re-tagged `NamedKind::Field`, before the rest of the desugar runs — both
/// forms then share the same downstream path.
///
/// The selector is exactly the `%field` names of `x`: the observed record names
/// which variates of `M` are conditioned on (bi4 ⇒ `["obs"]`), so the split is
/// the SAME `(kernel, marginal)` the bi3 explicit `disintegrate(["obs"], M)`
/// produces, and the emitted `likelihoodof(kernel, x)` scores that kernel at the
/// observed `x`.
///
/// A `jointchain` or `joint` `M` splits as in [`split_disintegrate`].
///
/// Returns an error (caller refuses — refuse-don't-mislower) for any shape outside
/// the explicit-DAG case this handles:
/// - `restrict_node` is not a 2-arg `restrict` call with no stray named args,
///   AND not a 1-arg `restrict` call carrying at least one keyword-splat entry
///   (a 2-arg call that ALSO carries a named arg — e.g. a malformed `restrict(M,
///   x, bogus = …)` — refuses rather than silently dropping `bogus`);
/// - `x` (arg1, explicit form) is not a `record(field…)` of observed values
///   (positional args or a non-`%field` named entry refuse);
/// - the disintegration on `x`'s field names does not split
///   ([`split_law_record`] returns `None`) — `M` is not a `lawof(record(…))`, or
///   a field of `x` names no variate of `M`.
pub fn rewrite_restrict(m: &mut Module, restrict_node: NodeId) -> Result<NodeId, String> {
    rewrite_restrict_inner(m, restrict_node)?.ok_or_else(|| RESTRICT_NOT_EXPLICIT.into())
}

const RESTRICT_NOT_EXPLICIT: &str = "restrict(M, x) is not the explicit structural case: x must \
     be a record of observed values whose fields are all variates of a lawof(record(…)), \
     joint(…) or jointchain(…) M";

/// `Ok(None)` for a shape outside the structural case, `Err` for a jointchain
/// split that refuses with its own reason.
fn rewrite_restrict_inner(m: &mut Module, restrict_node: NodeId) -> Result<Option<NodeId>, String> {
    let Some(c) = graph::expect_call(m, restrict_node, BuiltinId::Restrict) else {
        return Ok(None);
    };
    let measure = match c.args.first() {
        Some(&measure) => measure,
        None => return Ok(None),
    };
    let (resolved, _) = crate::density::resolve_ref_chain(m, measure);
    let op = match crate::density::builtin_op(m, resolved) {
        Some(op @ (BuiltinId::Jointchain | BuiltinId::Joint)) => op,
        _ => return Ok(rewrite_restrict_with(m, restrict_node, split_law_record)),
    };
    let mut refusal = None;
    let rewritten = rewrite_restrict_with(m, restrict_node, |m, names, _| {
        let selection = Selection::Names {
            names: names.to_vec(),
            bare: false,
        };
        split_product(m, &selection, resolved, op)
            .map_err(|reason| refusal = Some(reason))
            .ok()
    });
    match refusal {
        Some(reason) => Err(reason),
        None => Ok(rewritten),
    }
}

fn rewrite_restrict_with(
    m: &mut Module,
    restrict_node: NodeId,
    mut split: impl FnMut(&mut Module, &[Box<str>], NodeId) -> Option<(NodeId, NodeId)>,
) -> Option<NodeId> {
    /// The observed argument `x`, before normalization: either the explicit
    /// positional node, or the keyword-splat's `(name, value)` pairs (owned,
    /// copied out of the `restrict` call's `named` entries).
    enum XArg {
        Explicit(NodeId),
        Splat(Vec<(Symbol, NodeId)>),
    }

    // 1. Recognize `restrict(M, x)` (explicit form, 2 positional args, and NO
    //    stray named args — a `restrict(M, x, bogus = …)` carries a kwarg this
    //    desugaring does not understand, and silently taking just the 2
    //    positionals would mislower the malformed call) or `restrict(M, a = …, b
    //    = …)` (keyword-splat form: 1 positional arg + at least one `%kwarg`).
    let (measure, x_arg) = {
        let c = graph::expect_call(m, restrict_node, BuiltinId::Restrict)?;
        if c.args.len() == 2 && c.named.is_empty() {
            (c.args[0], XArg::Explicit(c.args[1]))
        } else if c.args.len() == 1 && !c.named.is_empty() {
            (
                c.args[0],
                XArg::Splat(c.named.iter().map(|na| (na.name, na.value)).collect()),
            )
        } else {
            return None;
        }
    };

    // 2. `x` must be a `record(field…)` — either the explicit positional node,
    //    or synthesized here from the keyword-splat's pairs, re-tagged
    //    `NamedKind::Field` (the SAME shape `record_field_names` expects from an
    //    explicit `record(...)` argument, so the rest of the desugar —
    //    selector = field-names, `likelihoodof(kernel, x)`, `bayesupdate` — is
    //    unchanged for both forms). The disintegration selector is `x`'s
    //    field-names (resolve the alias chain for the explicit form, in case `x` is
    //    bound by name).
    let x = match x_arg {
        XArg::Explicit(x) => x,
        XArg::Splat(fields) => {
            let record_sym = flatppl_core::BuiltinId::Record;
            m.alloc(Node::Call(Call {
                head: CallHead::Builtin(record_sym),
                args: Vec::<NodeId>::new().into(),
                named: fields
                    .into_iter()
                    .map(|(name, value)| NamedArg {
                        kind: NamedKind::Field,
                        name,
                        value,
                    })
                    .collect::<Vec<_>>()
                    .into(),
                inputs: None,
            }))
        }
    };
    let (x_resolved, _) = resolve_ref(m, x);
    let x_field_names = record_field_names(m, x_resolved)?;

    // 3. Split `M` on `x`'s field-names → the SAME (kernel, marginal) the
    //    equivalent `disintegrate([field-names of x], M)` yields. A field of `x`
    //    that is not a variate of `M`, or a non-`lawof(record)` `M`, refuses here.
    let (kernel, marginal) = split(m, &x_field_names, measure)?;

    // 4. Build `bayesupdate(likelihoodof(kernel, x), marginal)`. `likelihoodof`
    //    scores the kernel at the observed values `x` (the original arg1 node,
    //    verbatim); `bayesupdate` reweights the marginal by that likelihood.
    let likelihoodof_sym = flatppl_core::BuiltinId::Likelihoodof;
    let likelihood = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(likelihoodof_sym),
        args: vec![kernel, x].into(),
        named: Vec::<NamedArg>::new().into(),
        inputs: None,
    }));
    let bayesupdate_sym = flatppl_core::BuiltinId::Bayesupdate;
    let posterior = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(bayesupdate_sym),
        args: vec![likelihood, marginal].into(),
        named: Vec::<NamedArg>::new().into(),
        inputs: None,
    }));
    Some(posterior)
}

/// The `%field` names of a `record(field…)` node, in order (as `Box<str>`, to
/// feed [`split_law_record`]'s selector). `None` when `id` is not a `record`
/// builtin call, carries positional args, or has a non-`%field` named entry —
/// the caller refuses (the observed `x` must be a clean field-keyed record).
fn record_field_names(m: &Module, id: NodeId) -> Option<Vec<Box<str>>> {
    let rec = graph::expect_call(m, id, BuiltinId::Record)?;
    if !rec.args.is_empty() {
        return None;
    }
    let mut names = Vec::with_capacity(rec.named.len());
    for na in rec.named.iter() {
        if na.kind != NamedKind::Field {
            return None;
        }
        names.push(Box::from(m.resolve(na.name)));
    }
    Some(names)
}

/// The field names a `disintegrate` selector picks (spec §06: works like `get`
/// — `"obs"` selects field `obs`; `["obs", …]` selects each named field).
/// `Some` only when every entry is a literal string (a bare `Scalar::Str`, or a
/// `vector(...)` of `Scalar::Str`); an index selector, a non-literal, or an
/// empty `vector` ⇒ `None` (mirrors `flatppl_infer`'s `selector_field_names`).
fn selector_names(m: &Module, node: NodeId) -> Option<Vec<Box<str>>> {
    match m.node(node) {
        Node::Lit(Scalar::Str(s)) => Some(vec![s.clone()]),
        Node::Call(c) => {
            let CallHead::Builtin(op) = c.head else {
                return None;
            };
            if op != BuiltinId::Vector {
                return None;
            }
            let names: Option<Vec<Box<str>>> = c
                .args
                .iter()
                .map(|&a| match m.node(a) {
                    Node::Lit(Scalar::Str(s)) => Some(s.clone()),
                    _ => None,
                })
                .collect();
            // An empty selector (`[]` → `(vector)`) has no defined meaning.
            names.filter(|v| !v.is_empty())
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::split_disintegrate;
    use flatppl_core::{
        BuiltinId, Call, CallHead, Inputs, Module, NamedKind, Node, NodeId, Ref, RefNs,
    };

    fn parse_infer(src: &str) -> Module {
        let mut m = flatppl_syntax::parse(src).unwrap();
        let _ = flatppl_infer::infer(&mut m);
        m
    }

    /// Locate the `disintegrate(...)` call node in an inferred module (the rhs of
    /// the desugared `__0xN` binding).
    fn find_disintegrate(m: &Module) -> NodeId {
        for (_, b) in m.bindings() {
            if let Node::Call(c) = m.node(b.rhs)
                && let CallHead::Builtin(op) = c.head
                && op == BuiltinId::Disintegrate
            {
                return b.rhs;
            }
        }
        panic!("no disintegrate node in module");
    }

    /// The builtin-call node at `id`, asserting its head name.
    fn expect_call<'a>(m: &'a Module, id: NodeId, name: &str) -> &'a Call {
        let Node::Call(c) = m.node(id) else {
            panic!("node is not a call: {:?}", m.node(id));
        };
        let CallHead::Builtin(op) = c.head else {
            panic!("call is not a builtin");
        };
        assert_eq!(m.resolve(op), name, "unexpected head");
        c
    }

    /// The `%field` entries of a `record(...)` node as `(name, value)` pairs.
    fn record_fields(m: &Module, id: NodeId) -> Vec<(String, NodeId)> {
        let rec = expect_call(m, id, "record");
        assert!(rec.args.is_empty(), "record has positional args");
        rec.named
            .iter()
            .map(|na| {
                assert_eq!(na.kind, NamedKind::Field, "non-field entry in record");
                (m.resolve(na.name).to_string(), na.value)
            })
            .collect()
    }

    /// A `(%ref self <name>)` value node → its bound name.
    fn self_ref_name(m: &Module, id: NodeId) -> String {
        match m.node(id) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => m.resolve(*name).to_string(),
            other => panic!("expected `(%ref self …)`, got {other:?}"),
        }
    }

    /// A minimal bi3-shape joint: two prior variates and an iid observation,
    /// bundled into a joint law and split with `disintegrate(["obs"], …)`.
    const BI3: &str = "\
theta1 ~ Normal(mu = 0, sigma = 1)
theta2 ~ Gamma(shape = 2, rate = 1)
obs ~ iid(Normal(mu = theta1, sigma = theta2), 10)
joint_model = lawof(record(theta1 = theta1, theta2 = theta2, obs = obs))
forward_kernel, prior = disintegrate([\"obs\"], joint_model)";

    #[test]
    fn splits_bi3_into_kernel_and_marginal() {
        let mut m = parse_infer(BI3);
        let disint = find_disintegrate(&m);
        let (kernel, marginal) =
            split_disintegrate(&mut m, disint).expect("bi3 explicit-DAG disintegration must split");

        // Kernel = kernelof(record(obs = <obs rhs>), %specinputs(theta1, theta2)):
        // the SELECTED field `obs` is the body, the NON-selected fields are the
        // boundary inputs (verbatim value refs).
        let k = expect_call(&m, kernel, "kernelof");
        assert_eq!(k.args.len(), 1, "kernelof takes one positional body");
        let body_fields = record_fields(&m, k.args[0]);
        assert_eq!(
            body_fields
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            vec!["obs"],
            "kernel body must be exactly the selected `obs` field"
        );
        assert_eq!(
            self_ref_name(&m, body_fields[0].1),
            "obs",
            "kernel body `obs` field must carry the verbatim `(%ref self obs)`"
        );
        // Boundary inputs are exactly the NON-selected fields, as `(name, ref)`.
        assert!(matches!(k.inputs, Some(Inputs::Auto)));
        let entries = m.auto_inputs_of(kernel).expect("keyword-only boundary");
        let got: Vec<(String, RefNs, String)> = entries
            .iter()
            .map(|(nm, r)| {
                (
                    m.resolve(*nm).to_string(),
                    r.ns,
                    m.resolve(r.name).to_string(),
                )
            })
            .collect();
        assert_eq!(
            got,
            vec![
                ("theta1".into(), RefNs::SelfMod, "theta1".into()),
                ("theta2".into(), RefNs::SelfMod, "theta2".into()),
            ],
            "boundary inputs must be exactly the non-selected fields bound to their value refs"
        );

        // Marginal = lawof(record(theta1 = …, theta2 = …)) over non-selected only.
        let law = expect_call(&m, marginal, "lawof");
        assert_eq!(law.args.len(), 1, "lawof takes one positional body");
        let marg_fields = record_fields(&m, law.args[0]);
        assert_eq!(
            marg_fields
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            vec!["theta1", "theta2"],
            "marginal must carry exactly the non-selected fields, in order"
        );
        assert_eq!(self_ref_name(&m, marg_fields[0].1), "theta1");
        assert_eq!(self_ref_name(&m, marg_fields[1].1), "theta2");
    }

    #[test]
    fn refuses_selector_naming_a_non_field() {
        // `["bogus"]` names no field of the record → refuse (None).
        let src = "\
theta1 ~ Normal(mu = 0, sigma = 1)
obs ~ Normal(mu = theta1, sigma = 1)
joint_model = lawof(record(theta1 = theta1, obs = obs))
fk, pr = disintegrate([\"bogus\"], joint_model)";
        let mut m = parse_infer(src);
        let disint = find_disintegrate(&m);
        assert!(
            split_disintegrate(&mut m, disint).is_err(),
            "a selector naming no field must refuse"
        );
    }

    #[test]
    fn refuses_selecting_all_fields() {
        // Selecting every field leaves an empty non-selected (conditioning) set
        // → a vacuous split → refuse.
        let src = "\
theta1 ~ Normal(mu = 0, sigma = 1)
obs ~ Normal(mu = theta1, sigma = 1)
joint_model = lawof(record(theta1 = theta1, obs = obs))
fk, pr = disintegrate([\"theta1\", \"obs\"], joint_model)";
        let mut m = parse_infer(src);
        let disint = find_disintegrate(&m);
        assert!(
            split_disintegrate(&mut m, disint).is_err(),
            "selecting all fields (empty conditioning set) must refuse"
        );
    }

    #[test]
    fn refuses_reversed_selector_under_field_aliasing() {
        // The record ALIASES the upstream roots under labels (`mu_param`,
        // `sigma_param`) that differ from their bindings (`theta1`, `theta2`),
        // and the selector names those LABELS. The closed-marginal guard must
        // compare RESOLVED BINDING NAMES: selected {mu_param→theta1,
        // sigma_param→theta2} ⇒ {theta1, theta2}; non-selected `obs` closure
        // {obs, theta1, theta2}; intersection {theta1, theta2} ≠ ∅ → REFUSE. A
        // guard comparing surface labels would see an empty intersection and
        // wrongly split (a reopened silent-wrong-density).
        let src = "\
theta1 ~ Normal(mu = 0, sigma = 1)
theta2 ~ Exponential(rate = 1)
obs ~ iid(Normal(mu = theta1, sigma = theta2), 10)
joint_model = lawof(record(mu_param = theta1, sigma_param = theta2, obs = obs))
fk, pr = disintegrate([\"mu_param\", \"sigma_param\"], joint_model)";
        let mut m = parse_infer(src);
        let disint = find_disintegrate(&m);
        assert!(
            split_disintegrate(&mut m, disint).is_err(),
            "a reversed selector under field aliasing (non-closed marginal) must refuse"
        );
    }

    #[test]
    fn splits_valid_aliased_marginal_fields() {
        // The VALID direction with the MARGINAL fields aliased too
        // (`mu_param = theta1`, `sigma_param = theta2`, `data = obs`), selecting
        // the downstream `obs` under the label `data`. The fix must NOT
        // over-refuse: selected {data→obs} ⇒ {obs}; non-selected
        // {mu_param→theta1, sigma_param→theta2} closure {theta1, theta2};
        // intersection ∅ → SPLIT. (This shape splits correctly but does not lower
        // end-to-end — its posterior θ point over the aliased marginal cannot bind
        // in the likelihood path, which still requires θ field names to name
        // module bindings; that is a separate, out-of-scope likelihood-path limit,
        // so this asserts at the split level.)
        let src = "\
theta1 ~ Normal(mu = 0, sigma = 1)
theta2 ~ Exponential(rate = 1)
obs ~ iid(Normal(mu = theta1, sigma = theta2), 10)
joint_model = lawof(record(mu_param = theta1, sigma_param = theta2, data = obs))
fk, pr = disintegrate([\"data\"], joint_model)";
        let mut m = parse_infer(src);
        let disint = find_disintegrate(&m);
        let (kernel, marginal) = split_disintegrate(&mut m, disint)
            .expect("the valid direction with aliased marginal fields must split, not over-refuse");

        // Kernel body = the selected `data` field (aliasing `obs`); its boundary
        // inputs are the non-selected aliased fields, bound to their value refs.
        let k = expect_call(&m, kernel, "kernelof");
        let body_fields = record_fields(&m, k.args[0]);
        assert_eq!(
            body_fields
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            vec!["data"],
            "kernel body must be exactly the selected aliased field `data`"
        );
        assert_eq!(
            self_ref_name(&m, body_fields[0].1),
            "obs",
            "the selected field `data` must carry the verbatim `(%ref self obs)`"
        );
        assert!(matches!(k.inputs, Some(Inputs::Auto)));
        let entries = m.auto_inputs_of(kernel).expect("keyword-only boundary");
        let got: Vec<(String, String)> = entries
            .iter()
            .map(|(nm, r)| (m.resolve(*nm).to_string(), m.resolve(r.name).to_string()))
            .collect();
        assert_eq!(
            got,
            vec![
                ("mu_param".into(), "theta1".into()),
                ("sigma_param".into(), "theta2".into()),
            ],
            "boundary inputs keep the aliased field labels, sourced from their binding refs"
        );

        // Marginal = lawof(record(mu_param = …, sigma_param = …)) over the
        // non-selected aliased fields.
        let law = expect_call(&m, marginal, "lawof");
        let marg_fields = record_fields(&m, law.args[0]);
        assert_eq!(
            marg_fields
                .iter()
                .map(|(n, _)| n.as_str())
                .collect::<Vec<_>>(),
            vec!["mu_param", "sigma_param"],
            "marginal must carry exactly the non-selected aliased fields, in order"
        );
        assert_eq!(self_ref_name(&m, marg_fields[0].1), "theta1");
        assert_eq!(self_ref_name(&m, marg_fields[1].1), "theta2");
    }
}
