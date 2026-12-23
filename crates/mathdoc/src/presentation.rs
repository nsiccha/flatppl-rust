//! Optional reading styles for the viewer and document exporters.
//! Transform the mathematical tree only. Navigation and dependencies use the
//! original bindings, even when a group has a shorter name on the page.
use crate::ast::{BinOp, Math, Op, Rel};
use crate::lower::Kind;
use crate::names::{Atom, display_name};
use crate::notation::{NotationEntry, NoteSegment};
use crate::render::{IndexRange, Rendering};
use flatppl_core::{Module, Type};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(
    feature = "json",
    derive(serde::Deserialize),
    serde(rename_all = "lowercase")
)]
// Only JSON hosts can request the additional reading modes.
#[cfg_attr(not(feature = "json"), allow(dead_code))]
pub(crate) enum Mode {
    #[default]
    Compact,
    Explicit,
    Expanded,
}

#[derive(Default)]
#[cfg_attr(feature = "json", derive(serde::Deserialize), serde(default))]
pub(crate) struct Presentation {
    mode: Mode,
    rows: HashMap<String, Mode>,
    pub(crate) aliases: BTreeMap<String, String>,
    unpack: HashSet<String>,
    follow: Option<Observation>,
}

fn signature(args: &[Math]) -> Option<String> {
    if args.len() < 3 {
        return None;
    }
    let names = args
        .iter()
        .map(|m| match m {
            Math::Ident(id) if id.indices.is_empty() => id.target.as_deref(),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    Some(format!("@{}", names.join(",")))
}

// The key is based on the displayed form, so theta1 and theta_1 cannot
// silently become two different variables denoted by the same symbol.
fn key(s: &str) -> String {
    crate::tex::expr(&Math::ident(s, None))
}

fn short_name(name: &str) -> Option<String> {
    let tail = name.rsplit('.').next()?;
    if !matches!(display_name(tail).head, Atom::Word(_)) {
        return Some(tail.to_string());
    }
    let mut parts = tail
        .split('_')
        .filter_map(|s| s.chars().next())
        .filter(char::is_ascii_alphabetic);
    let mut short = parts.next()?.to_string();
    for letter in parts {
        short.push('_');
        short.push(letter);
    }
    Some(short)
}

fn field(parts: &[Math]) -> Option<String> {
    if let [Math::Ident(t), Math::Op(Op::Dot), Math::Ident(c)] = parts
        && t.indices.is_empty()
        && c.target.is_none()
    {
        return Some(format!("{}.{}", t.target.as_ref()?, c.name));
    }
    None
}

// Plain field labels do not bind symbols. Free indices, sums, lambda
// parameters and local variables do, even when they occur only on the right.
fn reserve(m: &Math, used: &mut HashSet<String>, indices: &mut HashMap<String, Vec<Math>>) {
    if matches!(m, Math::Row(parts) if field(parts).is_some()) {
        return;
    }
    if let Math::Ident(id) = m
        && (id.target.is_none() || !id.indices.is_empty())
    {
        used.insert(crate::tex::expr(m));
    }
    match m {
        Math::Ident(id)
            if let Some(name) = &id.target
                && let [index] = id.indices.as_slice() =>
        {
            indices.entry(name.clone()).or_default().push(index.clone());
        }
        Math::Sub(base, index)
            if let Math::Row(parts) = &**base
                && let Some(path) = field(parts) =>
        {
            indices.entry(path).or_default().push(*index.clone());
        }
        _ => {}
    }
    for child in m.children() {
        reserve(child, used, indices);
    }
}

// A short name must be free both on its own and with the indices the
// equations attach to it. Otherwise a scalar x_i could become column x at i.
fn claim(symbol: &str, indices: &[Math], used: &mut HashSet<String>) -> bool {
    let mut forms = vec![key(symbol)];
    for i in indices {
        let term = Math::subscript(Math::ident(symbol, None), i.clone());
        forms.push(crate::tex::expr(&term));
    }
    if forms.iter().any(|form| used.contains(form)) {
        return false;
    }
    used.extend(forms);
    true
}

// Substitution can turn 2x into a pair of numbers, which need a visible dot.
fn separate_factors(m: &mut Math) {
    for child in m.children_mut() {
        separate_factors(child);
    }
    if let Math::Binary {
        op: op @ BinOp::Juxtapose,
        lhs,
        rhs,
    } = m
    {
        *op = Math::product_op(lhs, rhs);
    }
}

fn abbreviate(m: &mut Math, names: &HashMap<String, String>, groups: &BTreeMap<String, Math>) {
    if let Math::Row(parts) = m
        && let Some(path) = field(parts)
        && let Some(symbol) = names.get(&path)
    {
        let Math::Ident(mut alias) = Math::ident(symbol, path.split('.').next()) else {
            unreachable!()
        };
        alias.name = path;
        *m = Math::Ident(alias);
        return;
    }
    for child in m.children_mut() {
        abbreviate(child, names, groups);
    }
    match m {
        Math::Ident(id) if let Some(name) = id.target.as_ref().and_then(|n| names.get(n)) => {
            id.display = display_name(name)
        }
        Math::Sub(base, index) if matches!(**base, Math::Ident(_)) => {
            *m = Math::subscript(*base.clone(), *index.clone());
        }
        Math::Apply { head, args } if matches!(&**head,Math::Ident(id) if id.target.is_some()) => {
            if let Some(g) = signature(args).and_then(|k| groups.get(&k)) {
                *args = vec![g.clone()];
            }
        }
        Math::Row(parts) => {
            if let Some(bar) = parts.iter().position(|v| matches!(v, Math::Op(Op::Bar))) {
                let args: Vec<_> = parts[bar + 1..].iter().step_by(2).cloned().collect();
                if let Some(g) = signature(&args).and_then(|k| groups.get(&k)) {
                    parts.truncate(bar + 1);
                    parts.push(g.clone());
                }
            }
            if parts
                .iter()
                .any(|v| matches!(v, Math::Op(Op::Differential)))
                && let Some(Math::Fenced { items, .. }) = parts.last_mut()
                && let Some(g) = signature(items).and_then(|k| groups.get(&k))
            {
                *items = vec![g.clone()];
            }
        }
        _ => {}
    }
}

// Substitute only definitions whose left side denotes a single value.
// A draw, a function, a record label or a dummy variable is never a macro.
fn expand(m: &mut Math, defs: &HashMap<String, (Math, Vec<Math>)>, depth: usize, room: &mut usize) {
    if depth == 0
        || *room == 0
        || matches!(
            m,
            Math::Relation {
                rel: Rel::MapsTo,
                ..
            }
        )
    {
        return;
    }
    if let Math::Ident(id) = m
        && let Some(name) = &id.target
        && let Some((rhs, indices)) = defs.get(name)
        && indices == &id.indices
        && crate::layout::width(rhs) <= *room
    {
        *room = room.saturating_sub(crate::layout::width(rhs).max(1));
        *m = rhs.clone();
        expand(m, defs, depth - 1, room);
        return;
    }
    for child in m.children_mut() {
        expand(child, defs, depth, room);
    }
}

fn note(name: &str, form: Math, text: &str) -> NotationEntry {
    NotationEntry {
        name: name.into(),
        form,
        note: vec![NoteSegment::Text(text.into())],
    }
}

impl Presentation {
    // Model authors can give a binding or a field a portable display name.
    // These are identifiers, never user-provided TeX or HTML.
    #[cfg(feature = "json")]
    pub fn with_comments(mut self, source: &str) -> Self {
        for line in source.lines() {
            if let Some((name, alias)) = line
                .trim_start()
                .strip_prefix('#')
                .and_then(|s| s.trim_start().strip_prefix("@math "))
                .and_then(|s| s.split_once('='))
            {
                self.aliases
                    .entry(name.trim().to_owned())
                    .or_insert_with(|| alias.trim().to_owned());
            }
        }
        self
    }

    pub fn for_row(&self, name: &str) -> Mode {
        self.rows.get(name).copied().unwrap_or(self.mode)
    }

    pub fn apply(&self, module: &Module, r: &mut Rendering) {
        let mut used = HashSet::from([key("pi")]);
        let mut columns = HashMap::new();
        let mut sizes = HashMap::new();
        let mut literals = HashSet::new();
        let mut originals = HashSet::new();
        let mut candidates = Vec::new();
        for (_, b) in module.bindings() {
            let name = module.resolve(b.name);
            used.insert(key(name));
            if let flatppl_core::Node::Call(c) = module.node(b.rhs)
                && matches!(c.head.bare_name(module), Some("table" | "vector"))
            {
                literals.insert(name);
            }
            if let Some(n) = module.type_of(b.rhs).and_then(crate::lower::range_size) {
                sizes.insert(name, n);
            }
            if let Some(Type::Table {
                columns: fields, ..
            }) = module.type_of(b.rhs)
            {
                for (col, _) in fields {
                    let path = format!("{name}.{}", module.resolve(*col));
                    candidates.push(path.clone());
                    columns.insert(path, name);
                }
            }
        }
        let mut parameters = BTreeMap::new();
        let mut indices = HashMap::new();
        for b in &r.bindings {
            let s = &b.statement;
            reserve(&s.lhs, &mut used, &mut indices);
            reserve(&s.rhs, &mut used, &mut indices);
            if matches!(b.kind, Kind::Callable | Kind::Likelihood)
                && let Math::Apply { args, .. } = &s.lhs
                && let Some(k) = signature(args)
            {
                parameters.insert(k, args.clone());
            }
            for name in &b.names {
                originals.insert(name.clone());
                if matches!(display_name(name).head, Atom::Word(_))
                    && !columns.values().any(|t| *t == name)
                    && !matches!(b.kind, Kind::Callable | Kind::Module)
                    && (name.contains('_') || name.len() > 6)
                {
                    candidates.push(name.clone());
                }
            }
        }
        let mut legend = Vec::new();
        let mut names = HashMap::new();
        for name in self.aliases.keys().cloned().chain(candidates) {
            if names.contains_key(&name)
                || !columns.contains_key(&name) && !originals.contains(&name)
            {
                continue;
            }
            let Some(alias) = self
                .aliases
                .get(&name)
                .cloned()
                .or_else(|| short_name(&name))
            else {
                continue;
            };
            if alias.is_empty()
                || alias.len() > 64
                || !alias.starts_with(|c: char| c.is_ascii_alphabetic())
                || !alias.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                continue;
            }
            if key(&alias) == key(&name) || display_name(&alias).wrap.is_some() {
                continue;
            }
            let mut symbol = alias.clone();
            let mut i = 1;
            let subs = indices.get(&name).map_or(&[][..], Vec::as_slice);
            while !claim(&symbol, subs, &mut used) {
                symbol = if i == 1 && alias.len() == 1 && name.contains('.') {
                    let field = name.rsplit('.').next().unwrap();
                    field
                        .chars()
                        .nth(1)
                        .filter(char::is_ascii_alphabetic)
                        .map_or_else(
                            || format!("{alias}_v1"),
                            |letter| format!("{alias}_{letter}"),
                        )
                } else {
                    format!("{alias}_v{i}")
                };
                i += 1;
            }
            let target = columns.get(&name).copied().unwrap_or(&name);
            let form = Math::ident(&symbol, Some(target));
            legend.push(note(&format!("alias:{name}"), form, &name));
            names.insert(name, symbol);
        }
        let mut groups = BTreeMap::new();
        let mut n = 0;
        for (k, mut args) in parameters {
            let symbol = loop {
                let s = match n {
                    0 => "theta".into(),
                    1 => "phi".into(),
                    2 => "psi".into(),
                    _ => format!("theta_p{n}"),
                };
                n += 1;
                if used.insert(key(&s)) {
                    break s;
                }
            };
            for a in &mut args {
                abbreviate(a, &names, &groups);
            }
            let form = Math::ident(&symbol, Some(&k));
            legend.push(note(
                &k,
                Math::relation(form.clone(), Rel::Eq, Math::paren(args)),
                "Parameters",
            ));
            if !self.unpack.contains(&k) {
                groups.insert(k, form);
            }
        }
        let mut compact = false;
        for b in &mut r.bindings {
            let s = &mut b.statement;
            if let Math::Ident(id) = &s.lhs
                && let [Math::Ident(i)] = id.indices.as_slice()
                && i.target.is_none()
                && let Some(&n) = sizes.get(b.name.as_str()).filter(|n| **n > 0)
            {
                b.range = Some(IndexRange {
                    count: n,
                    symbol: Some(i.name.clone()),
                    selected: None,
                });
                let range = format!("{} = 1, …, {n}", i.name);
                b.annotation = Some(
                    b.annotation
                        .take()
                        .map_or_else(|| range.clone(), |a| format!("{range}; {a}")),
                );
            } else if literals.contains(b.name.as_str())
                && let Some(&n) = sizes.get(b.name.as_str()).filter(|n| **n > 0)
            {
                b.range = Some(IndexRange {
                    count: n,
                    symbol: None,
                    selected: None,
                });
            }
        }
        // Follow source references before expanding definitions or folding
        // parameter lists. Otherwise a sum inlined here could bind the
        // selected index and a gather could lose its upstream equations.
        if let Some(obs) = &self.follow {
            obs.apply(module, r);
        }
        let mut defs = HashMap::new();
        if r.bindings
            .iter()
            .any(|b| self.for_row(&b.name) == Mode::Expanded)
        {
            for b in &r.bindings {
                let s = &b.statement;
                if let Math::Ident(id) = &s.lhs
                    && b.kind == Kind::Value
                    && s.rel == Rel::Eq
                    && !b.elided
                    && s.mark.is_none()
                    && !matches!(s.rhs, Math::Code(_))
                {
                    defs.insert(b.name.clone(), (s.rhs.clone(), id.indices.clone()));
                }
            }
        }
        for b in &mut r.bindings {
            let s = &mut b.statement;
            match self.for_row(&b.name) {
                Mode::Expanded if b.kind != Kind::Likelihood && matches!(s.lhs, Math::Ident(_)) => {
                    let mut budget = 256;
                    let mut expanded = s.rhs.clone();
                    expand(&mut expanded, &defs, 3, &mut budget);
                    if expanded.depth() <= flatppl_core::DEFAULT_MAX_DEPTH {
                        s.rhs = expanded;
                    }
                }
                Mode::Compact => {
                    compact = true;
                    abbreviate(&mut s.lhs, &names, &groups);
                    abbreviate(&mut s.rhs, &names, &groups);
                }
                _ => {}
            }
            separate_factors(&mut s.rhs);
            b.mathml = crate::mathml::fragment(&b.name, s);
        }
        if compact {
            legend.append(&mut r.notation);
            r.notation = legend;
        }
    }
}

// Only follow indices actually used by the selected definition. In particular,
// a[g[i]] follows row g[i] of a, even if a and g happen to have the same size.
#[derive(Default)]
#[cfg_attr(feature = "json", derive(serde::Deserialize))]
struct Observation {
    name: String,
    index: usize,
}

fn columns(module: &Module) -> HashMap<String, flatppl_core::NodeId> {
    use flatppl_core::Node;
    let mut out = HashMap::new();
    for (_, b) in module.bindings() {
        let name = module.resolve(b.name);
        let mut rhs = b.rhs;
        if let Node::Call(c) = module.node(rhs)
            && c.head.bare_name(module) == Some("fixed")
            && let [value] = &*c.args
        {
            rhs = *value;
        }
        out.insert(name.to_string(), rhs);
        if let Node::Call(c) = module.node(rhs)
            && c.head.bare_name(module) == Some("table")
        {
            for field in &c.named {
                out.insert(
                    format!("{name}.{}", module.resolve(field.name)),
                    field.value,
                );
            }
        }
    }
    out
}

struct Trace<'m> {
    module: &'m Module,
    lowerer: crate::lower::Lowerer<'m>,
    columns: HashMap<String, flatppl_core::NodeId>,
    pending: Vec<(String, usize)>,
}

impl Trace<'_> {
    fn value(&mut self, name: &str, index: usize) -> Option<Math> {
        use flatppl_core::{Node, RefNs, Scalar};
        let m = self.module;
        let mut id = *self.columns.get(name)?;
        let mut visited = HashSet::new();
        while visited.insert(id) {
            let key = match m.node(id) {
                Node::Ref(r) if r.ns == RefNs::SelfMod => m.resolve(r.name).to_owned(),
                Node::Call(c)
                    if c.head.bare_name(m) == Some("get")
                        && let [base, field] = &*c.args
                        && let Node::Ref(r) = m.node(*base)
                        && r.ns == RefNs::SelfMod
                        && let Node::Lit(Scalar::Str(col)) = m.node(*field) =>
                {
                    format!("{}.{col}", m.resolve(r.name))
                }
                _ => break,
            };
            id = *self.columns.get(&key)?;
        }
        let Node::Call(v) = m.node(id) else {
            return None;
        };
        if v.head.bare_name(m) != Some("vector") {
            return None;
        }
        let cell = *v.args.get(index.checked_sub(1)?)?;
        match m.node(cell) {
            Node::Lit(_) => {}
            Node::Call(c)
                if c.head.bare_name(m) == Some("neg")
                    && c.args.len() == 1
                    && matches!(m.node(c.args[0]), Node::Lit(_)) => {}
            _ => return None,
        }
        Some(self.lowerer.expr(cell))
    }

    fn specialise(&mut self, term: &mut Math, index: &Math, i: usize) -> bool {
        if matches!(
            term,
            Math::Relation {
                rel: Rel::MapsTo,
                ..
            }
        ) {
            return false;
        }
        if let Math::Relation {
            lhs,
            rel: Rel::Eq,
            rhs,
        } = term
            && matches!(&**lhs, Math::Ident(id) if id.target.is_none())
        {
            return self.specialise(rhs, index, i);
        }
        if term == index {
            *term = Math::int(i as i64);
            return true;
        }
        // A column named like the index is a literal field, not a variable.
        if matches!(&*term, Math::Row(parts) if field(parts).is_some()) {
            return false;
        }
        let mut touched = false;
        for child in term.children_mut() {
            touched |= self.specialise(child, index, i);
        }
        if !touched {
            return false;
        }
        let lookup = match &*term {
            Math::Ident(id)
                if id.target.is_some()
                    && let [Math::Num(k)] = id.indices.as_slice() =>
            {
                Some((id.name.clone(), k))
            }
            Math::Sub(base, sub)
                if let Math::Row(parts) = &**base
                    && let Math::Num(k) = &**sub =>
            {
                field(parts).map(|p| (p, k))
            }
            _ => None,
        };
        if let Some((name, k)) = lookup
            && let Ok(row) = k.parse::<usize>()
        {
            if let Some(value) = self.value(&name, row) {
                *term = value;
            }
            let source = name.split_once('.').map_or(name.as_str(), |(t, _)| t);
            self.pending.push((source.to_owned(), row));
        }
        true
    }
}

impl Observation {
    fn apply(&self, module: &Module, r: &mut Rendering) {
        let lookup: HashMap<_, _> = r
            .bindings
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.clone(), i))
            .collect();
        let mut trace = Trace {
            module,
            lowerer: crate::lower::Lowerer::new(module),
            columns: columns(module),
            pending: vec![(self.name.clone(), self.index)],
        };
        let mut seen = HashSet::new();
        while let Some((name, i)) = trace.pending.pop() {
            let Some(&j) = lookup.get(&name) else {
                continue;
            };
            let b = &mut r.bindings[j];
            let Some(range) = &mut b.range else { continue };
            let n = range.count;
            if i == 0 || i > n as usize || !seen.insert(name) {
                continue;
            }
            range.selected = Some(i);
            if range.symbol.is_none() {
                if let Some(value) = trace.value(&b.name, i) {
                    let s = &mut b.statement;
                    s.lhs = Math::subscript(s.lhs.clone(), Math::int(i as i64));
                    s.rel = Rel::Eq;
                    s.rhs = value;
                }
                continue;
            }
            let Math::Ident(lhs) = &mut b.statement.lhs else {
                continue;
            };
            let [index @ Math::Ident(_)] = lhs.indices.as_mut_slice() else {
                continue;
            };
            if !matches!(&*index, Math::Ident(id) if id.target.is_none()) {
                continue;
            }
            trace.specialise(&mut b.statement.rhs, index, i);
            if let Some(note) = &mut b.annotation {
                *note = note.replacen(&format!("1, …, {n}"), &format!("{i} of {n}"), 1);
            }
            *index = Math::int(i as i64);
        }
    }
}
