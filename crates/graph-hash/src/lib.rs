//! Canonical identities for resolved, unoptimised FlatPPL computations.
//! Literal spans refer to the caller's original module text. Hosts keep
//! supplied values and inference settings outside this graph.
mod canonical;
mod cbor;

use canonical::Row;
pub use canonical::{Encoding, Port, digest_bytes};
use flatppl_core::{
    BuiltinId, Call, CallHead, Inputs, Module, NamedArg, NamedKind, Node, NodeId, Ref, RefNs,
    Scalar, Symbol, Type, calling, graph,
};
use flatppl_infer::ModuleBundle;
use std::collections::{HashMap, HashSet};

type Key = (usize, NodeId);

#[derive(Clone, Copy, PartialEq, Eq)]
struct Operand {
    key: Key,
    reference: bool,
}

struct Slots<'a> {
    names: Vec<&'a str>,
    auto: bool,
}

fn is_tuple(m: &Module, arg: NodeId) -> bool {
    matches!(m.type_of(arg), Some(Type::Tuple(_)))
        || graph::expect_call(m, graph::resolve_ref(m, arg).0, BuiltinId::Tuple).is_some()
}

impl Slots<'_> {
    fn catalogue(head: CallHead) -> Option<Self> {
        let catalogue = flatppl_infer::builtin_catalogue();
        let names = match head {
            CallHead::Builtin(op) => catalogue.base_param_names_of(op)?,
            CallHead::Member(id) => {
                catalogue.module_param_names(id.module().name(), id.member())?
            }
            _ => return None,
        };
        Some(Self {
            names: names.iter().map(String::as_str).collect(),
            auto: false,
        })
    }

    fn splats(&self) -> bool {
        self.auto || self.names.len() != 1
    }
}

struct Instance<'a> {
    path: &'a str,
    module: &'a Module,
    source: &'a str,
    assignments: HashMap<Symbol, Operand>,
}

pub struct Graph<'a> {
    bundle: &'a ModuleBundle,
    sources: &'a HashMap<String, String>,
    modules: Vec<Instance<'a>>,
    imports: HashMap<Key, usize>,
    inferred: HashMap<&'a str, Module>,
    ids: HashMap<Key, usize>,
    bound: HashMap<Key, usize>,
    active: HashSet<Key>,
    locals: Vec<Vec<Symbol>>,
    axes: Vec<HashMap<Symbol, usize>>,
    rows: Vec<Row>,
}

impl Row {
    fn plain(op: &str, children: Vec<usize>) -> Self {
        let mut header = Vec::new();
        cbor::array(&mut header, 2);
        cbor::text(&mut header, op);
        cbor::array(&mut header, children.len());
        Self {
            header,
            children,
            ..Self::default()
        }
    }
}

impl<'a> Graph<'a> {
    pub fn new(
        module: &'a Module,
        source: &'a str,
        bundle: &'a ModuleBundle,
        sources: &'a HashMap<String, String>,
    ) -> Self {
        Self {
            bundle,
            sources,
            modules: vec![Instance {
                path: bundle.root(),
                module,
                source,
                assignments: HashMap::new(),
            }],
            imports: HashMap::new(),
            inferred: HashMap::new(),
            bound: HashMap::new(),
            ids: HashMap::new(),
            active: HashSet::new(),
            locals: Vec::new(),
            axes: Vec::new(),
            rows: Vec::new(),
        }
    }

    pub fn target(&mut self, names: &[&str]) -> Result<Encoding, String> {
        if names.is_empty() {
            return Err("select at least one target".into());
        }
        let m = self.modules[0].module;
        let mut roots = vec![];
        for name in names {
            let b = m
                .symbol(name)
                .and_then(|s| m.binding_by_name(s))
                .ok_or_else(|| format!("unknown binding {name}"))?;
            roots.push(self.root(m.binding(b).rhs)?);
        }
        Ok(canonical::target(&self.rows, &roots))
    }

    pub fn model(mut self) -> Result<Encoding, String> {
        let m = self.modules[0].module;
        for (_, b) in m.bindings() {
            if matches!(
                m.node(graph::resolve_ref(m, b.rhs).0),
                Node::Call(Call {
                    head: CallHead::Builtin(BuiltinId::LoadModule | BuiltinId::StandardModule),
                    ..
                })
            ) {
                continue;
            }
            self.root(b.rhs)?;
        }
        canonical::model(&self.rows)
    }

    // An alias at a root selects its referent. Only a literal used as an
    // operand needs the extra boundary distinguishing it from inline data.
    fn root(&mut self, id: NodeId) -> Result<usize, String> {
        let target = self.resolve((0, id))?;
        self.visit(target.key)
    }

    // Follow references across module boundaries. A substitution replaces
    // the whole operand, including whether it was an inline literal.
    fn resolve(&mut self, key: Key) -> Result<Operand, String> {
        let mut operand = Operand {
            key,
            reference: false,
        };
        let mut seen = HashSet::new();
        loop {
            let key = operand.key;
            let m = self.modules[key.0].module;
            if let Node::Ref(r) = m.node(key.1)
                && m.member_of(key.1).is_none()
                && r.ns != RefNs::Local
            {
                if !seen.insert(key) {
                    return Err("cyclic alias".into());
                }
                operand = self.binding(key.0, *r)?;
            } else {
                return Ok(operand);
            }
        }
    }

    fn import(&mut self, owner: usize, name: Symbol) -> Result<usize, String> {
        let m = self.modules[owner].module;
        let binding = m.alias_target(name).ok_or("missing import")?;
        let root = m.binding(binding).rhs;
        if let Some(&instance) = self.imports.get(&(owner, root)) {
            return Ok(instance);
        }
        let call =
            graph::expect_call(m, root, BuiltinId::LoadModule).ok_or("unresolved module member")?;
        let path = flatppl_infer::module_source(m, call).ok_or("missing module path")?;
        let path = self
            .bundle
            .identity_of(self.modules[owner].path, path)
            .ok_or("unresolved module")?;
        let module = self.bundle.get_by_id(path).ok_or("missing module")?;
        let source = self.sources.get(path).ok_or("missing imported source")?;
        let mut assignments = HashMap::new();
        for arg in &call.named {
            let dest = module
                .symbol(m.resolve(arg.name))
                .ok_or("missing substitution target")?;
            let key = (owner, arg.value);
            if self.active.len() > 512 || !self.active.insert(key) {
                return Err("cyclic or deeply nested substitution".into());
            }
            let operand = self.resolve(key);
            self.active.remove(&key);
            assignments.insert(dest, operand?);
        }
        // Repeated loads with the same resolved source and substitutions
        // share one instance. A second draw in another module stays distinct.
        if let Some(id) = self
            .modules
            .iter()
            .position(|instance| instance.path == path && instance.assignments == assignments)
        {
            self.imports.insert((owner, root), id);
            return Ok(id);
        }
        let id = self.modules.len();
        self.modules.push(Instance {
            path,
            module,
            source,
            assignments,
        });
        self.imports.insert((owner, root), id);
        Ok(id)
    }

    fn binding(&mut self, owner: usize, r: Ref) -> Result<Operand, String> {
        let (owner, sym) = match r.ns {
            RefNs::Local => return Err("unbound placeholder".into()),
            RefNs::SelfMod => (owner, r.name),
            RefNs::Module(alias) => {
                let name = self.modules[owner].module.resolve(r.name);
                let child = self.import(owner, alias)?;
                (
                    child,
                    self.modules[child]
                        .module
                        .symbol(name)
                        .ok_or("missing module member")?,
                )
            }
        };
        let instance = &self.modules[owner];
        if let Some(key) = instance.assignments.get(&sym) {
            return Ok(*key);
        }
        let m = instance.module;
        let id = m
            .binding_by_name(sym)
            .ok_or_else(|| format!("unknown binding {}", m.resolve(sym)))?;
        Ok(Operand {
            key: (owner, m.binding(id).rhs),
            reference: true,
        })
    }

    fn visit(&mut self, key: Key) -> Result<usize, String> {
        if let Some(index) = self.ids.get(&key) {
            return Ok(*index);
        }
        if self.active.len() > 512 || !self.active.insert(key) {
            return Err("cyclic or deeply nested graph".into());
        }
        let result = self.visit_new(key);
        self.active.remove(&key);
        if let Ok(index) = result {
            self.ids.insert(key, index);
        }
        result
    }

    fn visit_new(&mut self, (owner, id): Key) -> Result<usize, String> {
        let instance = &self.modules[owner];
        let m = instance.module;
        let mut row = Row::default();
        let h = &mut row.header;
        match m.node(id) {
            Node::Lit(v) => {
                let token = m
                    .span_of(id)
                    .and_then(|s| instance.source.get(s.start as usize..s.end as usize));
                row.header = cbor::scalar(v, token)?;
            }
            Node::Ref(_) if m.member_of(id).is_some() => {
                let member = m.member_of(id).unwrap();
                cbor::array(h, 4);
                cbor::text(h, "%member");
                cbor::text(h, member.module().name());
                cbor::text(h, member.module().version());
                cbor::text(h, member.member());
            }
            Node::Ref(r) if r.ns == RefNs::Local => {
                for (depth, scope) in self.locals.iter().rev().enumerate() {
                    if let Some(slot) = scope.iter().position(|&s| s == r.name) {
                        cbor::array(h, 3);
                        cbor::text(h, "%local");
                        cbor::index(h, depth);
                        cbor::index(h, slot);
                        break;
                    }
                }
                if h.is_empty() {
                    return Err("unresolved local".into());
                }
            }
            Node::Ref(r) => {
                let Operand { key, reference } = self.binding(owner, *r)?;
                let target = self.visit(key)?;
                if !reference || !matches!(self.modules[key.0].module.node(key.1), Node::Lit(_)) {
                    return Ok(target);
                }
                // A reference to a constant is a possible differentiation boundary.
                if let Some(&slot) = self.bound.get(&key) {
                    return Ok(slot);
                }
                self.bound.insert(key, self.rows.len());
                cbor::array(h, 2);
                cbor::text(h, "%literal-ref");
                cbor::array(h, 1);
                row.children.push(target);
            }
            Node::Const(sym) => {
                cbor::array(h, 2);
                cbor::text(h, "%const");
                cbor::text(h, m.resolve(*sym));
            }
            // Only loaded data is packed, and the caller digests its file separately.
            Node::Packed(_) => return Err("loaded data cells have no source literals".into()),
            Node::Hole => return Err("unresolved placeholder".into()),
            Node::Axis(axis) => {
                let axes = self.axes.last_mut().ok_or("axis outside aggregation")?;
                let next = axes.len();
                let slot = *axes.entry(axis.name).or_insert(next);
                cbor::array(h, 3);
                cbor::text(h, "%axis");
                cbor::index(h, slot);
                cbor::text(
                    h,
                    match axis.variance {
                        None => "",
                        Some(flatppl_core::Variance::Upper) => "+",
                        Some(flatppl_core::Variance::Lower) => "-",
                    },
                );
            }
            Node::Call(call) => {
                let local = call.is_reification() && matches!(call.inputs, Some(Inputs::Spec(_)));
                if let Some(Inputs::Spec(spec)) = &call.inputs
                    && local
                {
                    self.locals.push(spec.iter().map(|(_, r)| r.name).collect());
                }
                let aggregation = matches!(
                    call.head,
                    CallHead::Builtin(BuiltinId::Aggregate | BuiltinId::Metricsum)
                );
                if aggregation {
                    self.axes.push(HashMap::new());
                }
                let result = self.call(owner, call);
                if aggregation {
                    self.axes.pop();
                }
                if local {
                    self.locals.pop();
                }
                row = result?;
            }
        }
        let index = self.rows.len();
        self.rows.push(row);
        Ok(index)
    }

    fn call(&mut self, owner: usize, call: &Call) -> Result<Row, String> {
        let m = self.modules[owner].module;
        let mut row = Row::default();
        let mut labels = Vec::new();
        let mut start = 0;
        let mut positional = &*call.args;
        let mut named = &*call.named;
        let op = match call.head {
            CallHead::Builtin(op) => {
                if op == BuiltinId::Get
                    && call.args.len() == 2
                    && let Node::Lit(flatppl_core::Scalar::Str(name)) = m.node(call.args[1])
                {
                    row.field = Some(name.to_string());
                }
                if op == BuiltinId::LoadData {
                    let input =
                        flatppl_infer::module_source(m, call).ok_or("unresolved data source")?;
                    row.port = Some((self.modules[owner].path.to_string(), input.to_string()));
                    start = 1;
                }
                op.name()
            }
            CallHead::Member(member) => {
                labels.push(format!(
                    "{}@{}",
                    member.module().name(),
                    member.module().version()
                ));
                member.member()
            }
            CallHead::Unresolved(_) => return Err("unresolved operation".into()),
            CallHead::User(head) => {
                return self.application(owner, "%call", head, &[], positional, named);
            }
        };
        if let CallHead::Builtin(kind @ (BuiltinId::Broadcast | BuiltinId::Ksuperpose)) = call.head
        {
            let prefix = if kind == BuiltinId::Broadcast { 1 } else { 2 };
            let (fixed, args) = positional
                .split_at_checked(prefix)
                .ok_or("missing callback")?;
            return self.application(owner, op, fixed[0], &fixed[1..], args, named);
        }
        // Most builtin calls are already positional. Normalize ordinary
        // keyword calls and splats, leaving structural entries ordered.
        if start == 0
            && (!named.is_empty() || positional.len() == 1)
            && let Some(slots) = Slots::catalogue(call.head)
            && (!named.is_empty() || slots.splats())
        {
            row.children = self.bound_args(owner, slots, positional, named)?;
            positional = &[];
            named = &[];
        }
        for (i, &arg) in positional.iter().enumerate().skip(start) {
            let value = self.visit((owner, arg))?;
            row.children.push(value);
            if let CallHead::Builtin(kind) = call.head {
                let implicit_call = match kind {
                    BuiltinId::Likelihoodof => i == 0,
                    BuiltinId::Joint | BuiltinId::Superpose => true,
                    BuiltinId::Fchain => i > 0 && !self.returns_tuple(owner, positional[i - 1])?,
                    BuiltinId::Kchain | BuiltinId::Jointchain => i > 0,
                    BuiltinId::Pushfwd
                    | BuiltinId::Weighted
                    | BuiltinId::Logweighted
                    | BuiltinId::Filter => i == 0 && positional.len() == 2,
                    BuiltinId::Markovchain => i == 0 && positional.len() == 3,
                    _ => false,
                };
                if implicit_call {
                    self.callback_fields(owner, arg, value, kind, i, &mut labels)?;
                }
            }
        }
        let positional_count = row.children.len();
        if let Some(inputs) = &call.inputs {
            match inputs {
                Inputs::Auto => labels.push("%auto".to_string()),
                Inputs::Spec(spec) => {
                    labels.push("%explicit".to_string());
                    for (name, r) in spec {
                        // Derivative labels are observable in the result.
                        if !call.is_reification() {
                            labels.push(format!("field:{}", m.resolve(*name)));
                        }
                        if r.ns == RefNs::Local {
                            labels.push("%local".into());
                        } else {
                            labels.push("%boundary".into());
                            let key = self.binding(owner, *r)?.key;
                            row.children.push(self.visit(key)?);
                        }
                    }
                }
            }
        }
        let mut args = Vec::new();
        for arg in named {
            let label = match arg.kind {
                NamedKind::Field => format!("field:{}", m.resolve(arg.name)),
                NamedKind::Assign => format!("assign:{}", m.resolve(arg.name)),
                NamedKind::Kwarg => format!("key:{}", m.resolve(arg.name)),
            };
            args.push((label, arg.value));
        }
        if named.iter().all(|arg| arg.kind != NamedKind::Field) {
            args.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        }
        for (i, (label, node)) in args.into_iter().enumerate() {
            labels.push(label);
            let value = self.visit((owner, node))?;
            row.children.push(value);
            if let CallHead::Builtin(kind) = call.head
                && (kind == BuiltinId::Joint || kind == BuiltinId::Jointchain && i > 0)
            {
                self.callback_fields(owner, node, value, kind, i, &mut labels)?;
            }
        }
        let h = &mut row.header;
        cbor::array(h, if labels.is_empty() { 2 } else { 3 });
        cbor::text(h, op);
        if !labels.is_empty() {
            cbor::array(h, labels.len() + 1);
            cbor::index(h, positional_count);
            for label in labels {
                cbor::text(h, &label);
            }
        }
        cbor::array(h, row.children.len());
        Ok(row)
    }

    fn application(
        &mut self,
        owner: usize,
        op: &str,
        head: NodeId,
        fixed: &[NodeId],
        args: &[NodeId],
        named: &[NamedArg],
    ) -> Result<Row, String> {
        let callee = self.visit((owner, head))?;
        let mut children = vec![callee];
        for &arg in fixed {
            children.push(self.visit((owner, arg))?);
        }
        let (module, base) = self.interface((owner, head))?;
        if let Some(slots) = self.slots(module, base, callee)? {
            children.extend(self.bound_args(owner, slots, args, named)?);
        } else {
            // A higher-order callback can receive a record or table through
            // an untyped placeholder. Its field-to-slot mapping is unknown.
            let m = self.modules[owner].module;
            if !named.is_empty()
                || matches!(args, [arg] if calling::is_splattable(m,*arg)
                || matches!(m.type_of(*arg), None | Some(Type::Any | Type::Var(_) | Type::Deferred)))
            {
                return Err("unresolved callable argument wiring".into());
            }
            for &arg in args {
                children.push(self.visit((owner, arg))?);
            }
        }
        Ok(Row::plain(op, children))
    }

    fn returns_tuple(&mut self, owner: usize, head: NodeId) -> Result<bool, String> {
        let (child, id) = self.resolve((owner, head))?.key;
        let m = self.modules[child].module;
        Ok(graph::expect_call(m, id, BuiltinId::Functionof)
            .and_then(|f| f.args.first())
            .is_some_and(|&body| is_tuple(m, body)))
    }

    // The bundle stores the parsed dependencies. Infer a dependency only
    // when an operation needs to distinguish a measure from a callback.
    fn operand_type(&mut self, child: usize, id: NodeId) -> Option<&Type> {
        let instance = &self.modules[child];
        if child == 0 || instance.module.type_of(id).is_some() {
            return instance.module.type_of(id);
        }
        let module = self.inferred.entry(instance.path).or_insert_with(|| {
            let mut module = instance.module.clone();
            let mut bundle = self.bundle.clone();
            bundle.set_root(instance.path);
            flatppl_infer::infer_module(&mut module, &bundle, flatppl_infer::Level::Type);
            module
        });
        module.type_of(id)
    }

    // Likelihood points and joint kernel inputs bind by name even for
    // one input. Ordinary callbacks only bind fields when they splat.
    fn callback_fields(
        &mut self,
        owner: usize,
        head: NodeId,
        callee: usize,
        kind: BuiltinId,
        index: usize,
        labels: &mut Vec<String>,
    ) -> Result<(), String> {
        let (child, id) = self.interface((owner, head))?;
        let source = self.modules[child].module;
        // Builtins already identify their signature. A joint kernel
        // records each component's field mapping at the joint itself.
        if matches!(source.node(id), Node::Const(_))
            || graph::expect_call(source, id, BuiltinId::Joint).is_some()
        {
            return Ok(());
        }
        let Some(slots) = self.slots(child, id, callee)? else {
            // A wrapped kernel may itself be typed as a measure. Only
            // trust the operand at the end of the forwarding chain.
            if !matches!(
                source.node(id),
                Node::Ref(_)
                    | Node::Call(Call {
                        head: CallHead::User(_),
                        ..
                    })
            ) && matches!(
                (kind, self.operand_type(child, id)),
                (
                    BuiltinId::Joint | BuiltinId::Superpose,
                    Some(Type::Measure { .. })
                ) | (
                    BuiltinId::Weighted | BuiltinId::Logweighted,
                    Some(Type::Scalar(_))
                )
            ) {
                return Ok(());
            }
            return Err("unresolved callback argument wiring".into());
        };
        if matches!(
            kind,
            BuiltinId::Likelihoodof | BuiltinId::Joint | BuiltinId::Superpose
        ) || slots.splats()
        {
            labels.extend(
                slots
                    .names
                    .into_iter()
                    .map(|name| format!("input:{index}:{name}")),
            );
        }
        Ok(())
    }

    // Follow the operand whose input interface is forwarded, including
    // the uniform kernel extension (§06) and the first link of a chain.
    fn interface(&mut self, mut key: Key) -> Result<Key, String> {
        loop {
            let (owner, id) = self.resolve(key)?.key;
            let m = self.modules[owner].module;
            let Node::Call(call) = m.node(id) else {
                return Ok((owner, id));
            };
            // A helper can return a wrapped kernel. Follow its body, but
            // never guess what a local callable parameter denotes.
            if let CallHead::User(head) = call.head {
                let (def, f) = self.resolve((owner, head))?.key;
                if let Some(function) =
                    graph::expect_call(self.modules[def].module, f, BuiltinId::Functionof)
                    && let Some(&body) = function.args.first()
                {
                    key = (def, body);
                    continue;
                }
            }
            let CallHead::Builtin(op) = call.head else {
                return Ok((owner, id));
            };
            let next = match op {
                BuiltinId::Jointchain => call
                    .args
                    .first()
                    .copied()
                    .or_else(|| call.named.first().map(|arg| arg.value)),
                BuiltinId::Fchain
                | BuiltinId::Kchain
                | BuiltinId::Broadcasted
                | BuiltinId::Relabel
                | BuiltinId::Bijection
                | BuiltinId::Likelihoodof
                | BuiltinId::Normalize
                | BuiltinId::Iid
                | BuiltinId::Truncate
                | BuiltinId::Locscale => call.args.first().copied(),
                BuiltinId::Pushfwd
                | BuiltinId::Weighted
                | BuiltinId::Logweighted
                | BuiltinId::Filter => call.args.get(1).copied(),
                _ => return Ok((owner, id)),
            };
            key = (owner, next.ok_or("unresolved callable interface")?);
        }
    }

    // Symbols from different modules are comparable only after looking up their spellings.
    fn slots(
        &mut self,
        child: usize,
        base: NodeId,
        callee: usize,
    ) -> Result<Option<Slots<'a>>, String> {
        let m = self.modules[child].module;
        if let Node::Const(sym) = m.node(base) {
            return Ok(Slots::catalogue(CallHead::of_symbol(m, *sym)));
        }
        if let Some(member) = m.member_of(base) {
            return Ok(Slots::catalogue(CallHead::Member(member)));
        }
        let Node::Call(f) = m.node(base) else {
            return Ok(None);
        };
        if !f.is_reification() {
            return Ok(None);
        }
        let inputs = f.inputs.as_ref().unwrap();
        let args = calling::reified_inputs(m, base, inputs)
            .or_else(|| self.bundle.auto_inputs_of(self.modules[child].path, base))
            .ok_or("missing callable inputs")?;
        let auto = matches!(inputs, Inputs::Auto);
        let mut slots = Vec::new();
        for (i, (name, r)) in args.iter().enumerate() {
            let index = if auto {
                let key = self.binding(child, *r)?.key;
                let boundary = self.visit(key)?;
                self.position(callee, boundary)
                    .ok_or("ambiguous argument")?
            } else {
                i
            };
            slots.push((index, m.resolve(*name)));
        }
        slots.sort_unstable_by_key(|s| s.0);
        if slots.windows(2).any(|s| s[0].0 == s[1].0) {
            return Err("ambiguous argument".into());
        }
        Ok(Some(Slots {
            names: slots.into_iter().map(|(_, name)| name).collect(),
            auto,
        }))
    }

    fn bound_args(
        &mut self,
        owner: usize,
        slots: Slots<'a>,
        args: &[NodeId],
        named: &[NamedArg],
    ) -> Result<Vec<usize>, String> {
        let caller = self.modules[owner].module;
        // A splat reads projections of a single shared value, even when
        // the argument is a literal record or tuple.
        if slots.splats()
            && named.is_empty()
            && let [arg] = *args
        {
            let tuple = is_tuple(caller, arg);
            if tuple && slots.auto || !tuple && !calling::is_splattable(caller, arg) {
                return Err("unresolved argument projection".into());
            }
            let input = self.visit((owner, arg))?;
            let mut values = Vec::new();
            for (i, name) in slots.names.into_iter().enumerate() {
                let selector = if tuple {
                    Scalar::Int(i as i64 + 1)
                } else {
                    Scalar::Str(name.into())
                };
                let id = self.rows.len();
                self.rows.push(Row {
                    header: cbor::scalar(&selector, None)?,
                    ..Row::default()
                });
                let mut get = Row::plain(BuiltinId::Get.name(), vec![input, id]);
                if !tuple {
                    get.field = Some(name.into())
                }
                values.push(self.rows.len());
                self.rows.push(get);
            }
            return Ok(values);
        }
        let mut values = Vec::new();
        for (i, name) in slots.names.into_iter().enumerate() {
            let node = args
                .get(i)
                .copied()
                .or_else(|| {
                    named
                        .iter()
                        .find(|a| caller.resolve(a.name) == name)
                        .map(|a| a.value)
                })
                .ok_or("unbound argument")?;
            values.push(self.visit((owner, node))?);
        }
        if values.len() != args.len() + named.len() {
            return Err("invalid argument count".into());
        }
        Ok(values)
    }

    fn position(&self, root: usize, needle: usize) -> Option<usize> {
        let mut seen = HashSet::new();
        let mut stack = vec![root];
        while let Some(i) = stack.pop() {
            if !seen.insert(i) {
                continue;
            }
            if i == needle {
                return Some(seen.len() - 1);
            }
            stack.extend(self.rows[i].children.iter().rev());
        }
        None
    }
}
