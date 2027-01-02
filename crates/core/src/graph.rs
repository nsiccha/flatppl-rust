//! Build and rewrite the binding graph of a module.

use std::collections::{HashMap, HashSet};

use crate::ty::{VariateKind, variate_kind};
use crate::{
    BindingId, BuiltinId, Call, CallHead, Inputs, MemberId, MemberRef, Module, NamedArg, NamedKind,
    Node, NodeId, Ref, RefNs, StdModule, Symbol,
};

/// Arguments of a scalar log density mapped over explicitly bound inputs.
pub struct DensityOperands {
    pub tag: NodeId,
    pub fields: Vec<(Symbol, NodeId)>,
    pub observation: NodeId,
}

/// Match a scalar density body which uses only its explicit input leaves.
/// Fields and the observation are given as the actual outer broadcast operands.
pub fn mapped_density(module: &Module, call: &Call) -> Option<DensityOperands> {
    if call.head != CallHead::Builtin(BuiltinId::Broadcast) || !call.named.is_empty() {
        return None;
    }
    let (&head, args) = call.args.split_first()?;
    let function = expect_call(module, head, BuiltinId::Functionof)?;
    let Some(crate::Inputs::Spec(entries)) = function.inputs.as_ref() else {
        return None;
    };
    if args.len() != entries.len() {
        return None;
    }
    let [body] = *function.args else {
        return None;
    };
    let density = expect_call(module, body, BuiltinId::BuiltinLogdensityof)?;
    let [tag, params, observation] = *density.args else {
        return None;
    };
    let record = expect_call(module, params, BuiltinId::Record)?;
    if !density.named.is_empty()
        || !record.args.is_empty()
        || record
            .named
            .iter()
            .any(|field| field.kind != NamedKind::Field)
    {
        return None;
    }
    let operand = |target| {
        let Node::Ref(reference) = module.node(target) else {
            return None;
        };
        if reference.ns != RefNs::Local {
            return None;
        }
        entries
            .iter()
            .zip(args)
            .find_map(|((_, boundary), &arg)| (boundary == reference).then_some(arg))
    };
    let fields = record
        .named
        .iter()
        .map(|field| Some((field.name, operand(field.value)?)))
        .collect::<Option<_>>()?;
    Some(DensityOperands {
        tag,
        fields,
        observation: operand(observation)?,
    })
}

/// Follow `(%ref self x)` indirection through every bare-name alias: return the
/// first right-hand side that is not itself a self-ref, with the binding that
/// holds it, or `(id, None)` when `id` is not a self-ref.
///
/// §04 *Name resolution* makes `M = a` name the very expression `a` names, so a
/// caller that stopped one hop off `M` would hold the ref node `a` and refuse a
/// legal alias. Bounded by the binding count, so a cyclic module cannot hang.
pub fn resolve_ref(m: &Module, id: NodeId) -> (NodeId, Option<BindingId>) {
    let (mut node, mut bid) = resolve_ref_one(m, id);
    for _ in 0..m.binding_count() {
        match resolve_ref_one(m, node) {
            (next, Some(next_bid)) => (node, bid) = (next, Some(next_bid)),
            (_, None) => break,
        }
    }
    (node, bid)
}

/// Follow aliases to the model declaration, even after a query pinned a draw.
/// The last binding in the chain owns the declaration.
pub fn declared_binding(m: &Module, mut node: NodeId) -> (NodeId, Option<BindingId>) {
    let mut holder = None;
    for _ in 0..m.binding_count() {
        let Node::Ref(reference) = m.node(node) else {
            break;
        };
        if reference.ns != RefNs::SelfMod {
            break;
        }
        let Some(binding) = m.binding_by_name(reference.name) else {
            break;
        };
        node = m.declared_binding_rhs(binding);
        holder = Some(binding);
    }
    (node, holder)
}

/// Follow one level of `(%ref self x)` indirection: if `id` is a self-ref,
/// return `(binding.rhs, Some(bid))`; otherwise return `(id, None)`. Only a
/// caller that inspects each hop wants this; the rest use [`resolve_ref`].
pub fn resolve_ref_one(m: &Module, id: NodeId) -> (NodeId, Option<BindingId>) {
    if let Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }) = m.node(id)
        && let Some(bid) = m.binding_by_name(*name)
    {
        return (m.binding(bid).rhs, Some(bid));
    }
    (id, None)
}

/// The references in `body` that read one of a callable's `inputs`, each with the index
/// of that input. References to other bindings are followed to their right-hand sides.
///
/// §04 "Placeholder variables" scopes an input to the nearest enclosing reification that
/// declares it. A reference inside a nested reification with an equal input reads that
/// callable's input, so it is not in the result.
pub fn input_reads(m: &Module, body: NodeId, inputs: &[(Symbol, Ref)]) -> HashMap<NodeId, usize> {
    let mut reads = HashMap::new();
    // A scope marks the inputs that no reification on the path from `body` declares again.
    let mut scopes = vec![vec![true; inputs.len()]];
    let mut seen = HashSet::new();
    let mut pending = vec![(body, 0)];
    while let Some((id, mut scope)) = pending.pop() {
        if !seen.insert((id, scope)) {
            continue;
        }
        match m.node(id) {
            Node::Ref(reference) => {
                if let Some(index) = inputs.iter().position(|(_, input)| input == reference) {
                    if scopes[scope][index] {
                        reads.insert(id, index);
                    }
                } else if let (rhs, Some(_)) = resolve_ref_one(m, id) {
                    pending.push((rhs, scope));
                }
            }
            Node::Call(call) => {
                let nested = match &call.inputs {
                    Some(Inputs::Spec(entries)) if call.is_reification() => entries.as_ref(),
                    Some(Inputs::Auto) if call.is_reification() => {
                        m.auto_inputs_of(id).unwrap_or_default()
                    }
                    _ => &[],
                };
                if !nested.is_empty() {
                    let active: Vec<_> = inputs
                        .iter()
                        .zip(&scopes[scope])
                        .map(|((_, input), &active)| {
                            active && !nested.iter().any(|(_, target)| target == input)
                        })
                        .collect();
                    scope = scopes.iter().position(|s| *s == active).unwrap_or_else(|| {
                        scopes.push(active);
                        scopes.len() - 1
                    });
                }
                m.for_each_child(id, |child| pending.push((child, scope)));
            }
            _ => {}
        }
    }
    reads
}

/// Is `node` exactly the boundary-input reference `(%ref self|%local input)` —
/// the latent feeding a parameter directly (not a derived expression)?
pub fn is_input_ref(m: &Module, node: NodeId, input: Symbol) -> bool {
    matches!(
        m.node(node),
        Node::Ref(Ref { ns, name })
            if matches!(ns, RefNs::SelfMod | RefNs::Local) && *name == input
    )
}

/// The structural kind of a value known to be non-scalar, following its aliases.
pub fn confirmed_non_scalar(m: &Module, value: NodeId) -> Option<VariateKind> {
    let (resolved, _) = resolve_ref(m, value);
    match variate_kind(m.type_of(resolved)?)? {
        VariateKind::Scalar => None,
        kind => Some(kind),
    }
}

/// If `id` is a call of the built-in `op`, return its [`Call`].
pub fn expect_call(m: &Module, id: NodeId, op: BuiltinId) -> Option<&Call> {
    match m.node(id) {
        Node::Call(c) if c.head == CallHead::Builtin(op) => Some(c),
        _ => None,
    }
}

/// Allocate a positional call of the built-in `op`.
pub fn call(m: &mut Module, op: BuiltinId, args: &[NodeId]) -> NodeId {
    m.alloc(Node::Call(Call {
        head: CallHead::Builtin(op),
        args: args.to_vec().into(),
        named: Box::new([]),
        inputs: None,
    }))
}

/// Extract the main diagonal of a matrix.
pub fn main_diagonal(m: &mut Module, matrix: NodeId) -> NodeId {
    let zero = m.alloc(Node::Lit(crate::Scalar::Int(0)));
    call(m, BuiltinId::Diag, &[matrix, zero])
}

/// If `id` is a builtin call with head named `name`, return its [`Call`].
pub fn expect_builtin_call<'a>(m: &'a Module, id: NodeId, name: &str) -> Option<&'a Call> {
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    if c.head.bare_name(m)? == name {
        Some(c)
    } else {
        None
    }
}

/// The catalogue row a constructor call `node` names: its built-in head, or a §09
/// distribution member called bare or through a standard-module alias.
pub fn constructor_id(m: &Module, node: NodeId) -> Option<crate::CatalogueId> {
    let Node::Call(c) = m.node(node) else {
        return None;
    };
    constructor_of_head(m, c.head)
}

/// [`constructor_id`] for a call head.
pub fn constructor_of_head(m: &Module, head: CallHead) -> Option<crate::CatalogueId> {
    match head {
        CallHead::Builtin(op) => Some(crate::CatalogueId::Base(op)),
        CallHead::Member(member) => Some(crate::CatalogueId::Member(member)),
        CallHead::User(callee) => callee_member(m, callee)
            .filter(|member| member.is_distribution())
            .map(crate::CatalogueId::Member),
        CallHead::Unresolved(_) => None,
    }
}

/// If `id` is `draw(mᵢ)`, return `mᵢ`; otherwise `None`.
pub fn draw_argument(m: &Module, id: NodeId) -> Option<NodeId> {
    let c = expect_call(m, id, BuiltinId::Draw)?;
    if c.args.len() != 1 {
        return None;
    }
    Some(c.args[0])
}

/// Allocate a positional builtin call `head(args…)`.
pub fn build_call(m: &mut Module, head: &str, args: &[NodeId]) -> NodeId {
    let head = CallHead::bare(m, head);
    m.alloc(Node::Call(Call {
        head,
        args: args.to_vec().into(),
        named: Vec::<NamedArg>::new().into(),
        inputs: None,
    }))
}

/// Reuse or introduce the standard special-functions module for generated expressions.
pub fn special_functions_alias(m: &mut Module) -> Symbol {
    standard_module_alias(m, StdModule::SpecialFunctions, "__special_functions")
}

/// Reuse or introduce a standard module for generated expressions.
pub fn standard_module_alias(m: &mut Module, module: StdModule, prefix: &str) -> Symbol {
    let (module_name, version) = (module.name(), module.version());
    let is_load = |m: &Module, rhs: NodeId| match m.node(rhs) {
        Node::Call(c) => {
            c.head == CallHead::Builtin(BuiltinId::StandardModule)
                && matches!(c.args.as_ref(), [n, v]
                    if matches!(m.node(*n), Node::Lit(crate::Scalar::Str(s)) if s.as_ref() == module_name)
                        && matches!(m.node(*v), Node::Lit(crate::Scalar::Str(s)) if s.as_ref() == version))
        }
        _ => false,
    };
    if let Some(name) = m
        .bindings()
        .find(|(_, b)| is_load(m, b.rhs))
        .map(|(_, b)| b.name)
    {
        return name;
    }
    let mut index = 0;
    let name = loop {
        let name = m.intern(&format!("{prefix}_{index}"));
        if m.binding_by_name(name).is_none() {
            break name;
        }
        index += 1;
    };
    let module = m.alloc(Node::Lit(crate::Scalar::Str(module_name.into())));
    let version = m.alloc(Node::Lit(crate::Scalar::Str(version.into())));
    let rhs = m.alloc(Node::Call(Call {
        head: CallHead::Builtin(BuiltinId::StandardModule),
        args: Box::new([module, version]),
        named: Box::new([]),
        inputs: None,
    }));
    m.add_binding(crate::Binding {
        name,
        rhs,
        doc: None,
        public: false,
        synthetic: true,
    });
    name
}

/// Allocate the reference `alias.member` and record its member id. `alias` must
/// bind `member`'s module, as [`standard_module_alias`] returns it.
pub fn member_ref(m: &mut Module, alias: Symbol, member: MemberId) -> NodeId {
    let name = m.intern(member.member());
    let id = m.alloc(Node::Ref(Ref {
        ns: RefNs::Module(alias),
        name,
    }));
    m.set_member(id, MemberRef::Catalogue(member));
    id
}

/// The compiled-in member a callee names, directly or through a `(%ref self …)`
/// alias chain, as inference, a reader or [`member_ref`] recorded it.
///
/// # Panics
///
/// On a reference into a `standard_module` binding with no recorded entry. Such
/// a reference lost its entry in a pass, which must build it with [`member_ref`].
pub fn callee_member(m: &Module, callee: NodeId) -> Option<MemberId> {
    match callee_member_ref(m, callee)? {
        MemberRef::Catalogue(member) => Some(member),
        MemberRef::External => None,
    }
}

/// Like [`callee_member`], but also reports a member of a host-supplied catalogue.
///
/// # Panics
///
/// As [`callee_member`].
pub fn callee_member_ref(m: &Module, callee: NodeId) -> Option<MemberRef> {
    for id in [callee, resolve_ref(m, callee).0] {
        let Node::Ref(Ref {
            ns: RefNs::Module(alias),
            ..
        }) = *m.node(id)
        else {
            continue;
        };
        return match m.member_ref_of(id) {
            Some(member) => Some(member),
            None if is_standard_alias(m, alias) => {
                panic!("a standard-module reference lost its member entry")
            }
            None => None,
        };
    }
    None
}

/// The spelling `module.member` of a callee that reaches a live `standard_module`
/// binding, directly or through one alias hop. For diagnostics: a host-catalogue
/// member has no compiled-in id, so its spelling is all a message can name.
pub fn standard_member_spelling(m: &Module, callee: NodeId) -> Option<String> {
    [callee, resolve_ref(m, callee).0]
        .into_iter()
        .find_map(|id| {
            let Node::Ref(Ref {
                ns: RefNs::Module(alias),
                name,
            }) = *m.node(id)
            else {
                return None;
            };
            let load = m.binding(m.alias_target(alias)?).rhs;
            let Node::Call(c) = m.node(load) else {
                return None;
            };
            if c.head != CallHead::Builtin(BuiltinId::StandardModule) {
                return None;
            }
            let Node::Lit(crate::Scalar::Str(module)) = m.node(*c.args.first()?) else {
                return None;
            };
            Some(format!("{module}.{}", m.resolve(name)))
        })
}

/// Whether `alias` binds a `standard_module(...)` load, directly or through aliases.
fn is_standard_alias(m: &Module, alias: Symbol) -> bool {
    m.alias_target(alias).is_some_and(|b| {
        matches!(m.node(m.binding(b).rhs),
            Node::Call(c) if c.head == CallHead::Builtin(BuiltinId::StandardModule))
    })
}

/// The member a `(%ref <alias> <member>)` node names, read off the
/// `standard_module(name, version)` binding of its alias: the catalogue's own
/// resolution rule, for a reader or a pass that has no inference result.
/// A module the compiled-in catalogue lacks belongs to a host catalogue. A
/// compiled-in module at an unknown version, or with no such member, gets no
/// entry: inference reports it.
pub fn standard_member_of_ref(m: &Module, id: NodeId) -> Option<MemberRef> {
    let Node::Ref(Ref {
        ns: RefNs::Module(alias),
        name,
    }) = *m.node(id)
    else {
        return None;
    };
    let load = m.binding(m.alias_target(alias)?).rhs;
    let Node::Call(c) = m.node(load) else {
        return None;
    };
    if c.head != CallHead::Builtin(BuiltinId::StandardModule) {
        return None;
    }
    let literal = |i: usize| {
        let (id, _) = resolve_ref(m, *c.args.get(i)?);
        match m.node(id) {
            Node::Lit(crate::Scalar::Str(s)) => Some(s.as_ref()),
            _ => None,
        }
    };
    let (module, compat) = (literal(0)?, literal(1)?);
    let Some(known) = StdModule::ALL.iter().find(|known| known.name() == module) else {
        return Some(MemberRef::External);
    };
    if !crate::member::version_satisfies(known.version(), compat) {
        return None;
    }
    MemberId::from_names(module, known.version(), m.resolve(name)).map(MemberRef::Catalogue)
}

/// Record the member of every standard-module reference that has no entry yet.
/// The parsers call it, so a module read back from text needs no inference
/// before a pass reads its members.
pub fn derive_members(m: &mut Module) {
    for i in 0..m.node_count() {
        let id = <NodeId as crate::Idx>::from_usize(i);
        if m.member_ref_of(id).is_none()
            && let Some(member) = standard_member_of_ref(m, id)
        {
            m.set_member(id, member);
        }
    }
}

/// Check that every reachable reference into a `standard_module` binding records
/// its member (see [`Module::member_ref_of`]). A pass that allocates such a
/// reference uses [`member_ref`], or re-runs inference. Returns the references
/// that lack an entry.
pub fn verify_members(m: &Module) -> Result<(), Vec<NodeId>> {
    let mut seen = HashSet::new();
    let mut stack: Vec<NodeId> = m.bindings().map(|(_, b)| b.rhs).collect();
    let mut missing = Vec::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Node::Ref(Ref {
            ns: RefNs::Module(alias),
            ..
        }) = *m.node(id)
            && is_standard_alias(m, alias)
            && m.member_ref_of(id).is_none()
        {
            missing.push(id);
        }
        m.for_each_child(id, |child| stack.push(child));
    }
    if missing.is_empty() {
        Ok(())
    } else {
        missing.sort();
        Err(missing)
    }
}

/// Allocate a `record(%field name value ...)` call from `(name, value)` pairs.
pub fn build_record(m: &mut Module, fields: &[(Symbol, NodeId)]) -> NodeId {
    let named: Vec<NamedArg> = fields
        .iter()
        .map(|&(name, value)| NamedArg {
            kind: NamedKind::Field,
            name,
            value,
        })
        .collect();
    m.alloc(Node::Call(Call {
        head: CallHead::Builtin(BuiltinId::Record),
        args: Vec::<NodeId>::new().into(),
        named: named.into(),
        inputs: None,
    }))
}

/// Rebuild a call using the child order of [`Node::for_each_child`]. The new call
/// keeps its parameter names, callable boundary and sample-result provenance.
///
/// # Panics
///
/// The caller must supply a call node and one replacement per child.
pub fn rebuild_with_children(m: &mut Module, id: NodeId, new_children: &[NodeId]) -> NodeId {
    let Node::Call(orig_call) = m.node(id) else {
        panic!("rebuild_with_children requires a call");
    };
    let head = orig_call.head;
    let inputs = orig_call.inputs.clone();
    let pos_count = orig_call.args.len();
    let named_count = orig_call.named.len();

    // `for_each_child` visits: callee (User head) first, then positional args,
    // then named values — mirror that partition here.
    let (new_head, child_slice) = match head {
        CallHead::User(_) => (CallHead::User(new_children[0]), &new_children[1..]),
        head @ (CallHead::Builtin(_) | CallHead::Member(_) | CallHead::Unresolved(_)) => {
            (head, new_children)
        }
    };

    assert_eq!(child_slice.len(), pos_count + named_count);
    let new_args: Vec<NodeId> = child_slice[..pos_count].to_vec();
    let new_named_values: Vec<NodeId> = child_slice[pos_count..pos_count + named_count].to_vec();

    // Rebuild named args with updated values but original names/kinds.
    let new_named: Vec<NamedArg> = orig_call
        .named
        .iter()
        .zip(new_named_values.iter())
        .map(|(n, &v)| NamedArg {
            kind: n.kind,
            name: n.name,
            value: v,
        })
        .collect();

    let auto_inputs = m.auto_inputs_of(id).map(<[_]>::to_vec);
    let rebuilt = m.alloc(Node::Call(Call {
        head: new_head,
        args: new_args.into(),
        named: new_named.into(),
        inputs,
    }));
    if let Some(entries) = auto_inputs {
        m.set_auto_inputs(rebuilt, entries.into());
    }
    if m.is_sample_result(id) {
        m.mark_sample_result(rebuilt);
    }
    if m.is_guarded_likelihood(id) {
        m.mark_guarded_likelihood(rebuilt);
    }
    if m.is_measure_guard(id) {
        m.mark_measure_guard(rebuilt);
    }
    if m.is_volume_subtraction(id) {
        m.mark_volume_subtraction(rebuilt);
    }
    m.inherit_sample_origin(id, rebuilt);
    rebuilt
}

/// Keep the bindings reachable from the named roots through self references
/// and reification inputs. Absent roots are ignored.
pub fn retain_reachable(m: &mut Module, roots: &[Symbol]) {
    // Seed the worklist with the root bindings that exist.
    let mut keep: HashSet<BindingId> = HashSet::new();
    let mut work: Vec<BindingId> = Vec::new();
    for &r in roots {
        if let Some(bid) = m.binding_by_name(r)
            && keep.insert(bid)
        {
            work.push(bid);
        }
    }
    // Transitive closure: for each kept binding, mark every binding it references.
    // Shared expression nodes contribute the same dependencies to the closure
    // no matter which reachable binding first visits them.
    let mut visited = HashSet::new();
    while let Some(bid) = work.pop() {
        let rhs = m.binding(bid).rhs;
        let mut names: HashSet<Symbol> = HashSet::new();
        m.collect_unvisited_names(rhs, &mut names, &mut visited);
        for name in names {
            if let Some(dep) = m.binding_by_name(name)
                && keep.insert(dep)
            {
                work.push(dep);
            }
        }
    }
    m.retain_bindings(&keep);
}

/// Add the terms in a balanced tree. Each pair contains adjacent terms in
/// their original order. This keeps the depth logarithmic.
///
/// # Panics
///
/// Panics if `terms` is empty.
pub fn fold_add(m: &mut Module, terms: &[NodeId]) -> NodeId {
    debug_assert!(!terms.is_empty(), "fold_add requires at least one term");
    // Pair front-to-back into `level`, then repeat over that. An odd tail term
    // carries forward unpaired, which keeps the sequence order and leaves
    // N <= 2 byte-identical to the old left fold.
    let mut level: Vec<NodeId> = terms.to_vec();
    let mut next: Vec<NodeId> = Vec::new();
    while level.len() > 1 {
        next.clear();
        next.reserve(level.len().div_ceil(2));
        let (pairs, remainder) = level.as_chunks::<2>();
        for pair in pairs {
            next.push(call(m, BuiltinId::Add, &[pair[0], pair[1]]));
        }
        next.extend_from_slice(remainder);
        std::mem::swap(&mut level, &mut next);
    }
    level[0]
}
