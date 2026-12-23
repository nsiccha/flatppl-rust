//! Parse canonical FlatPPL surface text into a [`Module`], stripping syntactic
//! sugar (spec §05 → §04 lowered form).
//!
//! Two passes over the statement list: a **name pre-pass** collects every
//! binding's LHS name (FlatPPL is order-irrelevant, so a call `f(x)` can't be
//! classified built-in-vs-user until all names are known), then each statement
//! is parsed and lowered with that name set in hand. A call head bound in the
//! module lowers to `(%call (%ref self f) …)`; otherwise it is a bare built-in.
//!
//! **Covered:** the full spec §05 statement grammar — `=` / `~` bindings,
//! decomposition, `:=` sum-aggregate and `metric: …` metricsum statements,
//! calls (positional + keyword), operators with precedence + comparison
//! chaining (incl. `in` membership), member access (`self.` / `base.` /
//! `mod.`), field access and indexing with `:` / `!` slicing, axis names with
//! variance markers, arrays / records / tuples, dot-broadcast (`a .+ b`,
//! `f.(x)`), lambdas and `fn`/holes (both lower to `functionof`), and the
//! reification ops `functionof` / `kernelof` / `lawof` as **un-traced
//! construct calls**. Printer operator/indexing re-sugaring is a deferred
//! enhancement (the lowered linear form is canonical).

use std::collections::{HashMap, HashSet};

use flatppl_core::{
    Axis, Binding, BindingId, BuiltinId, Call, CallHead, Doc as CoreDoc, Idx, Inputs, Markup,
    Module, NamedArg, NamedKind, Node, NodeId, Ref, RefNs, Scalar, Span, Variance,
};

use crate::error::{Error, Result};
use crate::token::{self, Doc, Token, TokenKind};

/// Bound parser-built tree depth that is not visible as recursive source syntax.
const MAX_CONSTRUCTED_EXPR_DEPTH: usize = 4096;

/// An error anchored to `tok`'s span (widened to one byte for the
/// zero-width Eof token).
fn err_at(tok: &Token, message: impl Into<String>) -> Error {
    Error::at_span(tok.line, (tok.start, tok.end.max(tok.start + 1)), message)
}

/// The source span covering a whole statement's body tokens (first token start
/// through last token end). Used to span synthetic nodes the statement layer
/// introduces, which have no single natural token of their own.
fn stmt_span(toks: &[Token]) -> Span {
    let start = toks.first().map(|t| t.start).unwrap_or(0);
    let end = toks.last().map(|t| t.end).unwrap_or(start);
    Span { start, end }
}

/// Parse canonical FlatPPL surface text into a [`Module`].
pub fn parse(input: &str) -> Result<Module> {
    parse_source(input, None)
}

/// Parse a source and locate the complete right-hand side of each `=`
/// assignment. A decomposition is located at its shared source binding.
pub fn parse_with_assignment_spans(input: &str) -> Result<(Module, Vec<(BindingId, Span)>)> {
    let mut assignments = Vec::new();
    let module = parse_source(input, Some(&mut assignments))?;
    Ok((module, assignments))
}

fn parse_source(
    input: &str,
    mut assignments: Option<&mut Vec<(BindingId, Span)>>,
) -> Result<Module> {
    let tokens = token::tokenize(input)?;
    let statements = split_statements(&tokens)?;

    // Name pre-pass: every binding LHS name (for user-vs-builtin call
    // resolution) and every module-binding name (RHS head `load_module` /
    // `standard_module` — member access `m.x` resolves to a cross-module ref).
    let mut names = Names::default();
    for st in &statements {
        collect_lhs_names(st, &mut names)?;
    }
    for st in &statements {
        collect_module_name(st, &mut names);
    }
    // §04 *Aliasing*: `H = h` binds the same module, so `H.x` is a member
    // access too. Repeat until no chain grows; statement order is free.
    while statements
        .iter()
        .any(|st| collect_module_alias(st, &mut names))
    {}

    let mut module = Module::new();
    let mut synth: u64 = 0;
    for st in &statements {
        let first = module.binding_count();
        if let Some(span) = lower_statement(&mut module, st, &names, &mut synth)?
            && let Some(assignments) = assignments.as_mut()
        {
            assignments.push((BindingId::from_usize(first), span));
        }
    }
    flatppl_core::graph::derive_members(&mut module);
    module.seal_source();
    Ok(module)
}

/// The pre-pass result: which names the module binds, and which of those are
/// module bindings (their RHS is a `load_module` / `standard_module` call).
#[derive(Default)]
struct Names {
    bound: HashSet<String>,
    modules: HashSet<String>,
}

/// One surface statement: its body tokens (no separators, no doc-comments) plus
/// an optional attached doc-comment (leading or trailing).
struct Stmt {
    tokens: Vec<Token>,
    doc: Option<Doc>,
}

fn split_statements(tokens: &[Token]) -> Result<Vec<Stmt>> {
    let mut statements = Vec::new();
    let mut cur: Vec<Token> = Vec::new();
    let mut trailing: Option<Doc> = None;
    let mut pending_leading: Option<Doc> = None;
    // Span source for an orphan doc-comment reported after the final flush.
    let mut last_doc_tok: Option<Token> = None;

    let flush = |cur: &mut Vec<Token>,
                 trailing: &mut Option<Doc>,
                 pending: &mut Option<Doc>,
                 out: &mut Vec<Stmt>| {
        if cur.is_empty() {
            return;
        }
        let doc = trailing.take().or_else(|| pending.take());
        out.push(Stmt {
            tokens: std::mem::take(cur),
            doc,
        });
    };

    for tok in tokens {
        match &tok.kind {
            TokenKind::Eof => break,
            TokenKind::Newline | TokenKind::Semi => {
                flush(
                    &mut cur,
                    &mut trailing,
                    &mut pending_leading,
                    &mut statements,
                );
            }
            // A binding carries at most ONE doc-comment, leading or trailing
            // but not both (spec §04 Documentation) — accepting more would
            // silently drop content.
            TokenKind::Doc(doc) => {
                if doc.trailing {
                    if pending_leading.is_some() || trailing.is_some() {
                        return Err(err_at(
                            tok,
                            "a binding may carry at most one doc-comment \
                             (leading or trailing, not both)",
                        ));
                    }
                    trailing = Some(doc.clone());
                    last_doc_tok = Some(tok.clone());
                } else if !cur.is_empty() {
                    return Err(err_at(tok, "a doc-comment may not interrupt a statement"));
                } else if pending_leading.is_some() {
                    return Err(err_at(
                        tok,
                        "only one doc-comment may precede a binding \
                         (use a `%%%` block for multi-line content)",
                    ));
                } else {
                    // A standalone leading doc-comment; attaches to the next stmt.
                    pending_leading = Some(doc.clone());
                    last_doc_tok = Some(tok.clone());
                }
            }
            _ => cur.push(tok.clone()),
        }
    }
    flush(
        &mut cur,
        &mut trailing,
        &mut pending_leading,
        &mut statements,
    );
    // Nothing followed the doc-comment, so it attaches to no binding. §04
    // Documentation calls that invalid code; reporting it keeps `fmt` from
    // dropping the text on a silent re-print.
    if pending_leading.is_some() || trailing.is_some() {
        let message = "a doc-comment must attach to a binding";
        return Err(match &last_doc_tok {
            Some(tok) => err_at(tok, message),
            None => Error::new(message),
        });
    }
    Ok(statements)
}

/// Collect the binding name(s) on a statement's LHS: the leading
/// `Name (',' Name)*` run, up to the binding operator / `[` / `:`.
/// `_` is the discard name, not a binding. A `metric: result[…] := …`
/// statement binds the name *after* the colon (the metric is a reference).
fn collect_lhs_names(stmt: &Stmt, names: &mut Names) -> Result<()> {
    let toks = &stmt.tokens;

    // Metricsum statement: `Name ':' Name '[' …` — only the second name binds.
    if matches!(toks.first().map(|t| &t.kind), Some(TokenKind::Name(_)))
        && matches!(toks.get(1).map(|t| &t.kind), Some(TokenKind::Colon))
    {
        if let Some(TokenKind::Name(result)) = toks.get(2).map(|t| &t.kind)
            && result != "_"
        {
            insert_bound_name(names, result, &toks[2])?;
        }
        return Ok(());
    }

    let mut i = 0;
    while let Some(TokenKind::Name(n)) = toks.get(i).map(|t| &t.kind) {
        if n != "_" {
            insert_bound_name(names, n, &toks[i])?;
        }
        i += 1;
        if matches!(toks.get(i).map(|t| &t.kind), Some(TokenKind::Comma)) {
            i += 1;
        } else {
            break;
        }
    }
    Ok(())
}

fn insert_bound_name(names: &mut Names, name: &str, tok: &Token) -> Result<()> {
    if !names.bound.insert(name.to_owned()) {
        return Err(err_at(tok, format!("duplicate binding `{name}`")));
    }
    Ok(())
}

/// Collect an actual builtin loader result after every user binding is known.
/// User bindings shadow builtins throughout the module, independent of order.
fn collect_module_name(stmt: &Stmt, names: &mut Names) {
    let toks = &stmt.tokens;
    let bare_builtin = matches!(toks.get(2).map(|t| &t.kind),
        Some(TokenKind::Name(h))
            if (h == "load_module" || h == "standard_module")
                && !names.bound.contains(h))
        && matches!(toks.get(3).map(|t| &t.kind), Some(TokenKind::LParen));
    let qualified_builtin = matches!(toks.get(2).map(|t| &t.kind),
        Some(TokenKind::Name(base)) if base == "base")
        && matches!(toks.get(3).map(|t| &t.kind), Some(TokenKind::Dot))
        && matches!(toks.get(4).map(|t| &t.kind),
            Some(TokenKind::Name(h)) if h == "load_module" || h == "standard_module")
        && matches!(toks.get(5).map(|t| &t.kind), Some(TokenKind::LParen));
    if matches!(toks.first().map(|t| &t.kind), Some(TokenKind::Name(_)))
        && matches!(toks.get(1).map(|t| &t.kind), Some(TokenKind::Assign))
        && (bare_builtin || qualified_builtin)
        && let Some(TokenKind::Name(m)) = toks.first().map(|t| &t.kind)
    {
        names.modules.insert(m.clone());
    }
}

/// Record `lhs` of a bare-name statement `lhs = rhs` whose `rhs` is a module.
/// Returns whether that added a name.
fn collect_module_alias(stmt: &Stmt, names: &mut Names) -> bool {
    let [lhs, assign, rhs] = stmt.tokens.as_slice() else {
        return false;
    };
    match (&lhs.kind, &assign.kind, &rhs.kind) {
        (TokenKind::Name(lhs), TokenKind::Assign, TokenKind::Name(rhs))
            if names.modules.contains(rhs) =>
        {
            names.modules.insert(lhs.clone())
        }
        _ => false,
    }
}

fn lower_statement(
    module: &mut Module,
    stmt: &Stmt,
    names: &Names,
    synth: &mut u64,
) -> Result<Option<Span>> {
    let toks = &stmt.tokens;

    // LHS: leading `Name (',' Name)*`, then the binding operator. The token
    // of each name rides along to anchor binding-name diagnostics.
    let mut lhs = Vec::new();
    let mut lhs_toks = Vec::new();
    let mut i = 0;
    while let Some(TokenKind::Name(n)) = toks.get(i).map(|t| &t.kind) {
        lhs.push(n.clone());
        lhs_toks.push(&toks[i]);
        i += 1;
        if matches!(toks.get(i).map(|t| &t.kind), Some(TokenKind::Comma)) {
            i += 1;
        } else {
            break;
        }
    }
    match toks.get(i).map(|t| &t.kind) {
        // `C[.i, .k] := expr` — sum-aggregate.
        Some(TokenKind::LBracket) => {
            if lhs.len() != 1 {
                return Err(err_at(
                    &toks[0],
                    "an aggregate target must be a single name",
                ));
            }
            check_binding_name(&lhs[0], lhs_toks[0])?;
            let mut ep = ExprParser::new(&toks[i..], module, names);
            let rhs = ep.parse_aggregate()?;
            ep.expect_end()?;
            bind_name(module, names, &lhs[0], rhs, stmt.doc.as_ref(), synth);
            Ok(None)
        }
        // `metric: result[.axes…] := expr` — metric-aware Einstein summation
        // (spec §04), lowering to `metricsum(metric, [.axes…], expr)`. The
        // leading name is a *reference* to the metric, not a binding.
        Some(TokenKind::Colon) => {
            if lhs.len() != 1 {
                return Err(err_at(&toks[0], "a metricsum metric must be a single name"));
            }
            let mut ep = ExprParser::new(&toks[i + 1..], module, names);
            let result = ep.expect_name("a result name after the metric `:`")?;
            check_binding_name(&result, ep.prev_token().unwrap_or(&toks[0]))?;
            let rhs = ep.parse_metricsum(&lhs[0])?;
            ep.expect_end()?;
            bind_name(module, names, &result, rhs, stmt.doc.as_ref(), synth);
            Ok(None)
        }
        // `f(arg1, arg2, …) = expr` — function-definition sugar (spec §05
        // "Function definition syntax"): a named binding of `f` to the lambda
        // `(arg1, …) -> expr`. It reuses the lambda desugaring verbatim, so it
        // produces the same `functionof` node and IR as the explicit lambda
        // form. The name-collection loop above stops at `(`, leaving `i` on it.
        Some(TokenKind::LParen) => {
            if lhs.len() != 1 {
                return Err(err_at(
                    &toks[0],
                    "a function definition target must be a single name",
                ));
            }
            check_binding_name(&lhs[0], lhs_toks[0])?;
            // At least one argument is required; `f() = expr` is not legal.
            if matches!(toks.get(i + 1).map(|t| &t.kind), Some(TokenKind::RParen)) {
                return Err(err_at(
                    &toks[i],
                    "a function definition needs at least one argument (`f() = …` is not legal; bind a plain value with `f = …`)",
                ));
            }
            // Parse the `( Name (',' Name)* )` parameter list, then `=`.
            let mut j = i + 1;
            let mut params = Vec::new();
            loop {
                match toks.get(j).map(|t| &t.kind) {
                    Some(TokenKind::Name(n)) => {
                        params.push(n.clone());
                        j += 1;
                    }
                    _ => {
                        return Err(err_at(
                            toks.get(j).unwrap_or(&toks[i]),
                            "expected an argument name in the function definition",
                        ));
                    }
                }
                match toks.get(j).map(|t| &t.kind) {
                    Some(TokenKind::Comma) => j += 1,
                    Some(TokenKind::RParen) => {
                        j += 1;
                        break;
                    }
                    _ => {
                        return Err(err_at(
                            toks.get(j).unwrap_or(&toks[i]),
                            "expected `,` or `)` in the function definition argument list",
                        ));
                    }
                }
            }
            if !matches!(toks.get(j).map(|t| &t.kind), Some(TokenKind::Assign)) {
                return Err(err_at(
                    toks.get(j).unwrap_or(&toks[i]),
                    "expected `=` after the function definition argument list",
                ));
            }
            j += 1; // consume `=`; the rest of the statement is the lambda body
            let mut ep = ExprParser::new(&toks[j..], module, names);
            for p in &params {
                ep.check_lambda_param(p)?;
            }
            ep.reify_frames.push(ReifyFrame::Lambda(params.clone()));
            let body = ep.parse_expr()?;
            ep.reify_frames.pop();
            let rhs = ep.lower_lambda(params, 0, body);
            ep.expect_end()?;
            bind_name(module, names, &lhs[0], rhs, stmt.doc.as_ref(), synth);
            Ok(None)
        }
        Some(op @ (TokenKind::Assign | TokenKind::Tilde)) => {
            for (name, tok) in lhs.iter().zip(&lhs_toks) {
                check_binding_name(name, tok)?;
            }
            let is_tilde = matches!(op, TokenKind::Tilde);
            let mut ep = ExprParser::new(&toks[i + 1..], module, names);
            let mut rhs = ep.parse_expr()?;
            ep.expect_end()?;
            if is_tilde {
                rhs = wrap_draw(module, rhs, stmt_span(toks));
            }
            if lhs.len() == 1 {
                bind_name(module, names, &lhs[0], rhs, stmt.doc.as_ref(), synth);
            } else if lhs.is_empty() {
                return Err(err_at(&toks[0], "binding has no name"));
            } else {
                lower_decomposition(module, names, &lhs, rhs, synth, stmt_span(toks));
            }
            Ok((!is_tilde).then(|| stmt_span(&toks[i + 1..])))
        }
        _ => Err(err_at(
            toks.get(i).unwrap_or(&toks[0]),
            "expected `=`, `~`, or `[…] :=` after the binding name",
        )),
    }
}

/// The keywords spec §05 recognizes before `Name`, so they are never a binding,
/// argument or keyword-argument name.
fn is_reserved_word(name: &str) -> bool {
    matches!(name, "true" | "false" | "in" | "all" | "only")
}

/// Reject names that cannot be bound: reserved words (spec §05), the reserved
/// modules `self` / `base` (spec §04), and the placeholder lexical class
/// (spec §04 binding names). `_` is allowed — it discards (see [`bind_name`]).
fn check_binding_name(name: &str, tok: &Token) -> Result<()> {
    match name {
        "_" => Ok(()),
        _ if is_reserved_word(name) => Err(err_at(
            tok,
            format!("`{name}` is a reserved word and cannot be bound"),
        )),
        "self" | "base" => Err(err_at(
            tok,
            format!("`{name}` is a reserved module name and cannot be bound"),
        )),
        _ if is_placeholder(name) => Err(err_at(
            tok,
            format!("placeholder `{name}` cannot be a module-level binding"),
        )),
        _ => Ok(()),
    }
}

/// Bind `rhs` to `name`; `_` discards by binding to a fresh auto-generated
/// private name instead (spec §04 binding names).
fn bind_name(
    module: &mut Module,
    names: &Names,
    name: &str,
    rhs: NodeId,
    doc: Option<&Doc>,
    synth: &mut u64,
) {
    if name == "_" {
        let tmp = next_synthetic_name(names, synth);
        let tmp_sym = module.intern(&tmp);
        module.add_binding(Binding {
            name: tmp_sym,
            rhs,
            doc: doc.map(lower_doc),
            public: false,
            synthetic: true,
        });
    } else {
        add_simple_binding(module, name, rhs, doc);
    }
}

fn next_synthetic_name(names: &Names, synth: &mut u64) -> String {
    loop {
        *synth += 1;
        let candidate = format!("__0x{:x}", *synth);
        if !names.bound.contains(&candidate) {
            return candidate;
        }
    }
}

/// Wrap a measure node in `draw(…)` (the lowering of a `~` binding). The
/// synthetic `draw` call has no token of its own, so it takes the statement's
/// span.
fn wrap_draw(module: &mut Module, measure: NodeId, span: Span) -> NodeId {
    let draw = CallHead::Builtin(BuiltinId::Draw);
    let id = module.alloc(Node::Call(Call {
        head: draw,
        args: Box::new([measure]),
        named: Box::new([]),
        inputs: None,
    }));
    module.set_span(id, span);
    id
}

fn add_simple_binding(module: &mut Module, name: &str, rhs: NodeId, doc: Option<&Doc>) {
    let public = !name.starts_with('_');
    let name_sym = module.intern(name);
    let doc = doc.map(lower_doc);
    module.add_binding(Binding {
        name: name_sym,
        rhs,
        doc,
        public,
        synthetic: false,
    });
}

/// `a, b, _ = expr`: bind the source to a fresh synthetic name, then project
/// each non-`_` target by 1-based position (`get(tmp, k)`). The shared `tmp`
/// keeps every projection reading the *same* value — essential when the source
/// is stochastic (re-evaluating it would redraw).
fn lower_decomposition(
    module: &mut Module,
    all_names: &Names,
    names: &[String],
    source: NodeId,
    synth: &mut u64,
    span: Span,
) {
    let tmp_name = next_synthetic_name(all_names, synth);
    let tmp_sym = module.intern(&tmp_name);
    module.add_binding(Binding {
        name: tmp_sym,
        rhs: source,
        doc: None,
        public: false,
        synthetic: true,
    });

    // The projection nodes are synthetic (no token of their own), so each takes
    // the originating statement's span.
    for (k, name) in names.iter().enumerate() {
        if name == "_" {
            continue; // discard this component
        }
        let idx = module.alloc(Node::Lit(Scalar::Int((k + 1) as i64)));
        module.set_span(idx, span);
        let tmp_ref = module.alloc(Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name: tmp_sym,
        }));
        module.set_span(tmp_ref, span);
        let get = CallHead::Builtin(BuiltinId::Get);
        let proj = module.alloc(Node::Call(Call {
            head: get,
            args: Box::new([tmp_ref, idx]),
            named: Box::new([]),
            inputs: None,
        }));
        module.set_span(proj, span);
        add_simple_binding(module, name, proj, None);
    }
}

fn lower_doc(doc: &Doc) -> CoreDoc {
    let markup = match doc.tag.as_deref() {
        Some("typ") => Markup::Typ,
        _ => Markup::Md,
    };
    CoreDoc {
        markup,
        lines: doc
            .lines
            .iter()
            .map(|l| l.clone().into_boxed_str())
            .collect(),
    }
}

/// Recursive-descent / precedence-climbing expression parser. Lowers directly
/// into `module`'s node arena as it parses.
struct ExprParser<'a> {
    toks: &'a [Token],
    pos: usize,
    module: &'a mut Module,
    names: &'a Names,
    /// The enclosing reification frames (innermost last). Placeholders are
    /// scoped to the **nearest** enclosing reification (spec §04), so the
    /// parser-introduced ones (lambda args, holes) resolve only in the
    /// innermost frame; a match in an outer frame is the spec's DISALLOWED
    /// cross-reification capture and errors.
    reify_frames: Vec<ReifyFrame>,
}

/// One enclosing reification while its body is being parsed. Every variant is
/// a placeholder-scope boundary; lambdas and `fn` additionally bind names.
enum ReifyFrame {
    /// Lambda argument names: occurrences lower to the placeholder `_name_`.
    Lambda(Vec<String>),
    /// `fn(…)`: collects one `(arg<n>, %local _arg<n>_)` entry per `_` hole.
    Fn(Vec<(flatppl_core::Symbol, Ref)>),
    /// An explicit `functionof(…)` / `kernelof(…)` call. Binds nothing the
    /// parser can know (its boundary kwargs come after the body and are
    /// validated later), but still cuts off outer lambda args and holes.
    Explicit,
}

/// The namespace a `<name>.<member>` access goes through (spec §04 name
/// resolution): the current module, the built-ins, or a loaded module.
enum MemberNs {
    SelfMod,
    Base,
    Module(flatppl_core::Symbol),
}

/// Continuations of the expression grammar. Child expressions return through
/// `value` in the driver, never through the native call stack.
enum ExprFrame {
    Expr,
    Level(Precedence),
    BinaryTail(Precedence, usize),
    BinaryRhs(Precedence, usize, NodeId, CmpOp),
    /// Operands so far, and each comparison operator with its token index.
    Compare(usize, Vec<NodeId>, Vec<(CmpOp, usize)>),
    Unary(usize, CmpOp),
    Power(usize),
    PowerRhs(usize, NodeId, bool),
    Postfix(usize),
    Group(usize),
    List(ListArgs),
    ListItem(ListArgs),
    Call(CallArgs),
    /// A call argument and its keyword with the keyword's span, if it has one.
    CallItem(CallArgs, Option<(String, Option<Span>)>),
    Lambda(usize, Vec<String>),
    Fn(usize),
}

#[derive(Clone, Copy)]
enum Precedence {
    Or,
    And,
    Comparison,
    Add,
    Mul,
    Unary,
    Power,
    Postfix,
    Primary,
}

enum Primary {
    Ready(NodeId),
    Call(CallTarget),
    Fn,
}

enum CallTarget {
    Name(String),
    Builtin(String),
    Record,
    Ref(Ref),
    Applied(NodeId),
    Broadcast(NodeId),
}

struct CallArgs {
    target: CallTarget,
    start: usize,
    positional: Vec<NodeId>,
    named: Vec<NamedArg>,
    /// The span of each `named` entry's keyword. A bare boundary name has none.
    keyword_spans: Vec<Option<Span>>,
    reify: bool,
    boundary_start: Option<usize>,
    /// For a reification, whether its boundary inputs so far were bare names
    /// (`Some(true)`) or keywords (`Some(false)`); spec §04 forbids mixing them.
    bare_boundaries: Option<bool>,
}

enum ListKind {
    Array,
    Tuple,
    Index,
}

struct ListArgs {
    kind: ListKind,
    start: usize,
    elems: Vec<NodeId>,
}

impl<'a> ExprParser<'a> {
    fn new(toks: &'a [Token], module: &'a mut Module, names: &'a Names) -> Self {
        ExprParser {
            toks,
            pos: 0,
            module,
            names,
            reify_frames: Vec::new(),
        }
    }

    fn peek(&self) -> Option<&TokenKind> {
        self.toks.get(self.pos).map(|t| &t.kind)
    }

    fn peek_at(&self, n: usize) -> Option<&TokenKind> {
        self.toks.get(self.pos + n).map(|t| &t.kind)
    }

    /// An error anchored to the token at the cursor (or the last token when
    /// the cursor has run off the end of the slice).
    fn err_here(&self, message: impl Into<String>) -> Error {
        match self.toks.get(self.pos).or_else(|| self.toks.last()) {
            Some(t) => err_at(t, message),
            None => Error::new(message),
        }
    }

    /// An error anchored to the most recently consumed token — for
    /// "this thing you just wrote is invalid" diagnostics.
    fn err_prev(&self, message: impl Into<String>) -> Error {
        match self.prev_token() {
            Some(t) => err_at(t, message),
            None => Error::new(message),
        }
    }

    /// The most recently consumed token, if any.
    fn prev_token(&self) -> Option<&Token> {
        self.toks.get(self.pos.saturating_sub(1))
    }

    fn advance(&mut self) {
        self.pos += 1;
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.peek() == Some(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, what: &str) -> Result<()> {
        if self.eat(kind) {
            Ok(())
        } else {
            Err(self.err_here(format!("expected {what}")))
        }
    }

    fn expect_end(&self) -> Result<()> {
        if self.pos >= self.toks.len() {
            Ok(())
        } else {
            Err(self.err_here("unexpected trailing tokens in expression"))
        }
    }

    // ---- node constructors ----

    /// Allocate `node` and record its source span as
    /// `[toks[start].start, toks[self.pos - 1].end)` — from the first token of
    /// the (sub)expression that began at token index `start` through the last
    /// token consumed. Token offsets are absolute into the original source.
    fn alloc_spanned(&mut self, node: Node, start: usize) -> NodeId {
        let id = self.module.alloc(node);
        let lo = self.toks[start].start;
        let hi = self
            .toks
            .get(self.pos.saturating_sub(1))
            .map(|t| t.end)
            .unwrap_or(lo);
        self.module.set_span(id, Span { start: lo, end: hi });
        id
    }

    fn builtin_call(&mut self, op: &str, args: Vec<NodeId>, start: usize) -> NodeId {
        let head = CallHead::bare(self.module, op);
        self.alloc_spanned(
            Node::Call(Call {
                head,
                args: args.into(),
                named: Box::new([]),
                inputs: None,
            }),
            start,
        )
    }

    // ---- precedence levels (low → high) ----

    /// Parse an expression and check the resulting tree before consumers see it.
    fn parse_expr(&mut self) -> Result<NodeId> {
        let id = self.parse_expr_body()?;
        self.guard_constructed_depth(id)?;
        Ok(id)
    }

    /// Retain the constructed-tree guard for downstream recursive consumers.
    fn guard_constructed_depth(&self, root: NodeId) -> Result<()> {
        let mut deepest = HashMap::new();
        let mut pending = vec![(root, 1usize)];
        while let Some((id, depth)) = pending.pop() {
            if depth > MAX_CONSTRUCTED_EXPR_DEPTH {
                return Err(self.err_prev(format!(
                    "constructed expression depth exceeds the limit of {MAX_CONSTRUCTED_EXPR_DEPTH}; this is a resource guard, not a language rule"
                )));
            }
            if deepest.get(&id).is_some_and(|&seen| seen >= depth) {
                continue;
            }
            deepest.insert(id, depth);
            pending.extend(
                self.module
                    .node(id)
                    .children()
                    .into_iter()
                    .map(|child| (child, depth + 1)),
            );
        }
        Ok(())
    }

    fn parse_expr_body(&mut self) -> Result<NodeId> {
        // Child frames consume `value` before scheduling their child; the
        // continuation receives exactly one completed NodeId. The stack owns
        // partial argument lists and scope exits, so error unwinding also
        // avoids recursively traversing parser state.
        let mut work = vec![ExprFrame::Expr];
        let mut value = None;
        while let Some(frame) = work.pop() {
            match frame {
                ExprFrame::Expr => {
                    let start = self.pos;
                    if let Some(params) = self.try_lambda_params()? {
                        self.reify_frames.push(ReifyFrame::Lambda(params.clone()));
                        work.push(ExprFrame::Lambda(start, params));
                        work.push(ExprFrame::Expr);
                    } else {
                        work.push(ExprFrame::Level(Precedence::Or));
                    }
                }
                ExprFrame::Level(level) => {
                    let start = self.pos;
                    match level {
                        Precedence::Or | Precedence::And | Precedence::Add | Precedence::Mul => {
                            work.push(ExprFrame::BinaryTail(level, start));
                            work.push(ExprFrame::Level(level.operand()));
                        }
                        Precedence::Comparison => {
                            work.push(ExprFrame::Compare(start, Vec::new(), Vec::new()));
                            work.push(ExprFrame::Level(Precedence::Add));
                        }
                        Precedence::Unary => {
                            let op = match self.peek() {
                                Some(TokenKind::Minus) => Some(CmpOp {
                                    func: "neg",
                                    dotted: false,
                                }),
                                Some(TokenKind::Bang) => Some(CmpOp {
                                    func: "lnot",
                                    dotted: false,
                                }),
                                Some(TokenKind::DotMinus) => Some(CmpOp {
                                    func: "neg",
                                    dotted: true,
                                }),
                                Some(TokenKind::DotBang) => Some(CmpOp {
                                    func: "lnot",
                                    dotted: true,
                                }),
                                _ => None,
                            };
                            if let Some(op) = op {
                                self.advance();
                                work.push(ExprFrame::Unary(start, op));
                                work.push(ExprFrame::Level(Precedence::Unary));
                            } else {
                                work.push(ExprFrame::Level(Precedence::Power));
                            }
                        }
                        Precedence::Power => {
                            work.push(ExprFrame::Power(start));
                            work.push(ExprFrame::Level(Precedence::Postfix));
                        }
                        Precedence::Postfix => {
                            work.push(ExprFrame::Postfix(start));
                            work.push(ExprFrame::Level(Precedence::Primary));
                        }
                        Precedence::Primary => match self.peek() {
                            Some(TokenKind::LParen) => {
                                self.advance();
                                if matches!(self.peek(), Some(TokenKind::Name(_)))
                                    && self.peek_at(1) == Some(&TokenKind::Assign)
                                {
                                    self.schedule_primary(
                                        Primary::Call(CallTarget::Record),
                                        start,
                                        &mut work,
                                        &mut value,
                                    );
                                } else {
                                    work.push(ExprFrame::Group(start));
                                    work.push(ExprFrame::Expr);
                                }
                            }
                            Some(TokenKind::LBracket) => {
                                self.advance();
                                work.push(ExprFrame::List(ListArgs {
                                    kind: ListKind::Array,
                                    start,
                                    elems: Vec::new(),
                                }));
                            }
                            _ => {
                                let primary = self.parse_primary()?;
                                self.schedule_primary(primary, start, &mut work, &mut value);
                            }
                        },
                    }
                }
                ExprFrame::BinaryTail(level, start) => {
                    if let Some(op) = self.peek().and_then(|token| level.operator(token)) {
                        self.advance();
                        work.push(ExprFrame::BinaryRhs(
                            level,
                            start,
                            value.take().unwrap(),
                            op,
                        ));
                        work.push(ExprFrame::Level(level.operand()));
                    }
                }
                ExprFrame::BinaryRhs(level, start, lhs, op) => {
                    let rhs = value.take().unwrap();
                    value = Some(self.apply_binop(op.func, op.dotted, lhs, rhs, start));
                    work.push(ExprFrame::BinaryTail(level, start));
                }
                ExprFrame::Compare(start, mut operands, mut ops) => {
                    operands.push(value.take().unwrap());
                    if let Some(op) = self.peek().and_then(cmp_op) {
                        ops.push((op, self.pos));
                        self.advance();
                        work.push(ExprFrame::Compare(start, operands, ops));
                        work.push(ExprFrame::Level(Precedence::Add));
                    } else {
                        value = Some(self.lower_comparison(start, operands, ops)?);
                    }
                }
                ExprFrame::Unary(start, op) => {
                    let operand = value.take().unwrap();
                    value = Some(if op.dotted {
                        self.broadcast_unop(op.func, operand, start)
                    } else {
                        self.builtin_call(op.func, vec![operand], start)
                    });
                }
                ExprFrame::Power(start) => {
                    // The RHS is Unary: powers associate right and bind more
                    // tightly than a leading minus, including `a ^ -b ^ c`.
                    if matches!(self.peek(), Some(TokenKind::Caret | TokenKind::DotCaret)) {
                        let dotted = self.peek() == Some(&TokenKind::DotCaret);
                        self.advance();
                        work.push(ExprFrame::PowerRhs(start, value.take().unwrap(), dotted));
                        work.push(ExprFrame::Level(Precedence::Unary));
                    }
                }
                ExprFrame::PowerRhs(start, lhs, dotted) => {
                    let rhs = value.take().unwrap();
                    value = Some(self.apply_binop("pow", dotted, lhs, rhs, start));
                }
                ExprFrame::Postfix(start) => {
                    let expr = value.take().unwrap();
                    let primary = match self.peek() {
                        Some(TokenKind::Dot) => {
                            self.advance();
                            let name = self.expect_name("a member or field name after `.`")?;
                            if let Some(ns) = self.member_namespace(expr) {
                                self.lower_member(ns, &name, start)?
                            } else {
                                let key = self.alloc_spanned(
                                    Node::Lit(Scalar::Str(name.into_boxed_str())),
                                    start,
                                );
                                Primary::Ready(self.builtin_call("get", vec![expr, key], start))
                            }
                        }
                        Some(TokenKind::LBracket) => {
                            self.advance();
                            work.push(ExprFrame::Postfix(start));
                            work.push(ExprFrame::List(ListArgs {
                                kind: ListKind::Index,
                                start,
                                elems: vec![expr],
                            }));
                            continue;
                        }
                        Some(TokenKind::DotLParen) => {
                            self.advance();
                            Primary::Call(CallTarget::Broadcast(expr))
                        }
                        Some(TokenKind::LParen) => {
                            self.advance();
                            Primary::Call(CallTarget::Applied(expr))
                        }
                        _ => {
                            value = Some(expr);
                            continue;
                        }
                    };
                    work.push(ExprFrame::Postfix(start));
                    self.schedule_primary(primary, start, &mut work, &mut value);
                }
                ExprFrame::Group(start) => {
                    if self.eat(&TokenKind::Comma) {
                        work.push(ExprFrame::List(ListArgs {
                            kind: ListKind::Tuple,
                            start,
                            elems: vec![value.take().unwrap()],
                        }));
                    } else {
                        self.expect(&TokenKind::RParen, "`)` to close the group")?;
                    }
                }
                ExprFrame::List(mut list) => {
                    if self.peek() == Some(&list.kind.close()) {
                        value = Some(self.finish_list(list)?);
                        continue;
                    }
                    let selector = if matches!(list.kind, ListKind::Index) {
                        match self.peek() {
                            Some(TokenKind::Colon) => Some("all"),
                            Some(TokenKind::Bang)
                                if matches!(
                                    self.peek_at(1),
                                    Some(TokenKind::Comma | TokenKind::RBracket)
                                ) =>
                            {
                                Some("only")
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some(selector) = selector {
                        self.advance();
                        let sym = self.module.intern(selector);
                        list.elems
                            .push(self.alloc_spanned(Node::Const(sym), self.pos - 1));
                        if self.eat(&TokenKind::Comma) {
                            work.push(ExprFrame::List(list));
                        } else {
                            value = Some(self.finish_list(list)?);
                        }
                    } else {
                        work.push(ExprFrame::ListItem(list));
                        work.push(ExprFrame::Expr);
                    }
                }
                ExprFrame::ListItem(mut list) => {
                    list.elems.push(value.take().unwrap());
                    if self.eat(&TokenKind::Comma) {
                        work.push(ExprFrame::List(list));
                    } else {
                        value = Some(self.finish_list(list)?);
                    }
                }
                ExprFrame::Call(call) => {
                    if self.peek() == Some(&TokenKind::RParen) {
                        value = Some(self.finish_call(call)?);
                    } else {
                        let mut call = call;
                        let key = if let (Some(TokenKind::Name(n)), Some(TokenKind::Assign)) =
                            (self.peek(), self.peek_at(1))
                        {
                            let key = n.clone();
                            if is_reserved_word(&key) {
                                return Err(self.err_here(format!(
                                    "`{key}` is a reserved word and cannot be a keyword \
                                     argument name (spec §05)"
                                )));
                            }
                            if call
                                .boundary_start
                                .is_some_and(|n| call.positional.len() >= n)
                            {
                                self.boundary_form(&mut call, false)?;
                            }
                            let token = &self.toks[self.pos];
                            let span = Span {
                                start: token.start,
                                end: token.end,
                            };
                            self.advance();
                            self.advance();
                            Some((key, Some(span)))
                        } else if call
                            .boundary_start
                            .is_some_and(|n| call.positional.len() >= n)
                        {
                            match (self.peek(), self.peek_at(1)) {
                                (
                                    Some(TokenKind::Name(n)),
                                    Some(TokenKind::Comma | TokenKind::RParen),
                                ) => {
                                    let n = n.clone();
                                    self.boundary_form(&mut call, true)?;
                                    Some((self.bare_boundary_name(&n)?, None))
                                }
                                _ => {
                                    return Err(self.err_here(
                                        "expected a bare name or keyword boundary binding",
                                    ));
                                }
                            }
                        } else if !call.named.is_empty() {
                            return Err(self
                                .err_here("positional arguments must precede keyword arguments"));
                        } else if matches!(call.target, CallTarget::Record) {
                            return Err(self.err_here("expected a named record field"));
                        } else {
                            None
                        };
                        work.push(ExprFrame::CallItem(call, key));
                        work.push(ExprFrame::Expr);
                    }
                }
                ExprFrame::CallItem(mut call, key) => {
                    let arg = value.take().unwrap();
                    if let Some((key, span)) = key {
                        call.named.push(NamedArg {
                            kind: NamedKind::Kwarg,
                            name: self.module.intern(&key),
                            value: arg,
                        });
                        call.keyword_spans.push(span);
                    } else {
                        call.positional.push(arg);
                    }
                    if self.eat(&TokenKind::Comma) {
                        work.push(ExprFrame::Call(call));
                    } else {
                        value = Some(self.finish_call(call)?);
                    }
                }
                ExprFrame::Lambda(start, params) => {
                    self.reify_frames.pop();
                    value = Some(self.lower_lambda(params, start, value.take().unwrap()));
                }
                ExprFrame::Fn(start) => {
                    value = Some(self.lower_fn(start, value.take().unwrap())?);
                }
            }
        }
        Ok(value.expect("expression continuation returns one value"))
    }

    fn schedule_primary(
        &mut self,
        primary: Primary,
        start: usize,
        work: &mut Vec<ExprFrame>,
        value: &mut Option<NodeId>,
    ) {
        match primary {
            Primary::Ready(id) => *value = Some(id),
            Primary::Fn => {
                self.reify_frames.push(ReifyFrame::Fn(Vec::new()));
                work.push(ExprFrame::Fn(start));
                work.push(ExprFrame::Expr);
            }
            Primary::Call(target) => {
                // Both bare and base-qualified constructs scope their whole
                // argument list, including the boundary keyword arguments.
                let reify = match &target {
                    CallTarget::Name(name) => {
                        matches!(name.as_str(), "functionof" | "kernelof")
                            && !self.names.bound.contains(name)
                    }
                    CallTarget::Builtin(name) => {
                        matches!(name.as_str(), "functionof" | "kernelof")
                    }
                    _ => false,
                };
                if reify {
                    self.reify_frames.push(ReifyFrame::Explicit);
                }
                let boundary_start = match &target {
                    CallTarget::Name(name) if self.names.bound.contains(name) => None,
                    CallTarget::Name(name) | CallTarget::Builtin(name) => match name.as_str() {
                        "functionof" | "kernelof" | "gradient" => Some(1),
                        "jvp" | "vjp" => Some(2),
                        _ => None,
                    },
                    _ => None,
                };
                work.push(ExprFrame::Call(CallArgs {
                    target,
                    start,
                    positional: Vec::new(),
                    named: Vec::new(),
                    keyword_spans: Vec::new(),
                    reify,
                    boundary_start,
                    bare_boundaries: None,
                }));
            }
        }
    }

    /// Record a reification boundary entry's form. Spec §04: "Boundary inputs are
    /// given either all as bare names or all as keyword arguments; mixing the two
    /// forms is a static error."
    fn boundary_form(&self, call: &mut CallArgs, bare: bool) -> Result<()> {
        match call.bare_boundaries {
            Some(seen) if seen != bare => Err(self.err_here(
                "boundary inputs are given either all as bare names or all as keyword \
                 arguments; mixing the two forms is a static error (spec §04)",
            )),
            _ => {
                call.bare_boundaries = Some(bare);
                Ok(())
            }
        }
    }

    /// The input name a bare boundary entry declares. Spec §04: a module binding
    /// `a` expands to `a = a`, and a placeholder `_x_` to `x = _x_`; "Derived
    /// names must be legal argument names".
    fn bare_boundary_name(&self, entry: &str) -> Result<String> {
        if !is_placeholder(entry) {
            return Ok(entry.to_string());
        }
        let name = &entry[1..entry.len() - 1];
        // `self` and `base` are barred only as module bindings (spec §04), so
        // they stay legal argument names.
        if is_reserved_word(name) {
            return Err(self.err_here(format!(
                "placeholder `{entry}` would name its boundary input `{name}`, which is a \
                 reserved word; bind it with a keyword, as in `other = {entry}` (spec §04)"
            )));
        }
        Ok(name.to_string())
    }

    fn finish_call(&mut self, call: CallArgs) -> Result<NodeId> {
        if call.positional.is_empty() && call.named.is_empty() {
            return Err(self.err_here("nullary calls are not allowed"));
        }
        if call.reify {
            self.reify_frames.pop();
        }
        let close = if matches!(call.target, CallTarget::Broadcast(_)) {
            "`)` to close dot-call"
        } else {
            "`)` to close the call"
        };
        self.expect(&TokenKind::RParen, close)?;
        let CallArgs {
            target,
            start,
            positional,
            named,
            keyword_spans,
            reify,
            ..
        } = call;
        // Capture the boundary spans now: the reification keeps its entries as
        // plain data and drops the value nodes from its tree.
        let boundary_spans: Option<Box<[(Span, Span)]>> = if reify {
            named
                .iter()
                .zip(&keyword_spans)
                .map(|(arg, keyword)| Some(((*keyword)?, self.module.span_of(arg.value)?)))
                .collect()
        } else {
            None
        };
        let id = match target {
            CallTarget::Name(name) => self.make_call(&name, positional, named, start),
            CallTarget::Builtin(name) => self.make_builtin_call(&name, positional, named, start),
            CallTarget::Record => self.make_builtin_call("record", positional, named, start),
            CallTarget::Ref(r) => Ok(self.make_user_call(r, positional, named, start)),
            CallTarget::Applied(callee) => {
                Ok(self.make_applied_call(callee, positional, named, start))
            }
            CallTarget::Broadcast(callee) => {
                let mut args = vec![callee];
                args.extend(positional);
                let head = CallHead::Builtin(BuiltinId::Broadcast);
                Ok(self.alloc_spanned(
                    Node::Call(Call {
                        head,
                        args: args.into(),
                        named: named.into(),
                        inputs: None,
                    }),
                    start,
                ))
            }
        }?;
        if let Some(spans) = boundary_spans
            && !spans.is_empty()
            && matches!(
                self.module.node(id),
                Node::Call(Call {
                    inputs: Some(Inputs::Spec(_)),
                    ..
                })
            )
        {
            self.module.set_boundary_spans(id, spans);
        }
        Ok(id)
    }

    fn finish_list(&mut self, list: ListArgs) -> Result<NodeId> {
        let (op, close) = match list.kind {
            ListKind::Array => ("vector", "`]` to close the array"),
            ListKind::Tuple => ("tuple", "`)` to close the tuple"),
            ListKind::Index => ("get", "`]` to close indexing"),
        };
        self.expect(&list.kind.close(), close)?;
        Ok(self.builtin_call(op, list.elems, list.start))
    }

    /// `a < b <= c` lowers to `land(a < b, b <= c)` (spec §05). Dotted operators
    /// are broadcast sugar, so `a .< b .<= c` lowers to `land.(a .< b, b .<= c)`.
    /// A chain that mixes dotted and plain comparisons has no such reading.
    fn lower_comparison(
        &mut self,
        start: usize,
        operands: Vec<NodeId>,
        ops: Vec<(CmpOp, usize)>,
    ) -> Result<NodeId> {
        let Some(&(first, _)) = ops.first() else {
            return Ok(operands[0]);
        };
        if let Some(&(_, at)) = ops.iter().find(|(op, _)| op.dotted != first.dotted) {
            return Err(err_at(
                &self.toks[at],
                "a comparison chain mixes dotted and plain comparisons; write every comparison \
                 dotted (`a .< b .<= c`) or none (`a < b <= c`) (spec §05)",
            ));
        }
        let terms: Vec<_> = ops
            .iter()
            .enumerate()
            .map(|(k, (op, _))| {
                self.apply_binop(op.func, op.dotted, operands[k], operands[k + 1], start)
            })
            .collect();
        let mut acc = terms[0];
        for &term in &terms[1..] {
            acc = self.apply_binop("land", first.dotted, acc, term, start);
        }
        Ok(acc)
    }

    /// Bounded lookahead for a lambda head — `name ->` or `(name, name, …) ->`
    /// (spec §05). Consumes the head through `->` and returns the parameter
    /// names iff it is one; otherwise consumes nothing.
    fn try_lambda_params(&mut self) -> Result<Option<Vec<String>>> {
        if let (Some(TokenKind::Name(n)), Some(TokenKind::Arrow)) = (self.peek(), self.peek_at(1)) {
            let n = n.clone();
            self.check_lambda_param(&n)?;
            self.advance();
            self.advance();
            return Ok(Some(vec![n]));
        }
        if !matches!(self.peek(), Some(TokenKind::LParen)) {
            return Ok(None);
        }
        // Scan `( Name (, Name)* ) ->` without consuming.
        let mut k = 1;
        let mut params = Vec::new();
        loop {
            match self.peek_at(k) {
                Some(TokenKind::Name(n)) => {
                    params.push(n.clone());
                    k += 1;
                }
                _ => return Ok(None),
            }
            match self.peek_at(k) {
                Some(TokenKind::Comma) => k += 1,
                Some(TokenKind::RParen) => {
                    k += 1;
                    break;
                }
                _ => return Ok(None),
            }
        }
        if !matches!(self.peek_at(k), Some(TokenKind::Arrow)) {
            return Ok(None);
        }
        if params.len() == 1 {
            return Err(
                self.err_here("`(arg) -> expr` is not valid lambda syntax; write `arg -> expr`")
            );
        }
        for p in &params {
            self.check_lambda_param(p)?;
        }
        self.pos += k + 1; // consume `( … ) ->`
        Ok(Some(params))
    }

    fn check_lambda_param(&self, name: &str) -> Result<()> {
        let reserved = matches!(
            name,
            "_" | "true" | "false" | "in" | "all" | "only" | "self" | "base"
        );
        if reserved || is_placeholder(name) {
            return Err(self.err_here(format!("`{name}` cannot be a lambda argument name")));
        }
        Ok(())
    }

    /// Lambda sugar (spec §04): `x -> expr` resolves to
    /// `functionof(expr', x = _x_)` where free occurrences of `x` in `expr`
    /// are rewritten to the placeholder `_x_`.
    fn lower_lambda(&mut self, params: Vec<String>, start: usize, body: NodeId) -> NodeId {
        let mut entries = Vec::with_capacity(params.len());
        for p in &params {
            let name_sym = self.module.intern(p);
            let ph_sym = self.module.intern(&format!("_{p}_"));
            entries.push((
                name_sym,
                Ref {
                    ns: RefNs::Local,
                    name: ph_sym,
                },
            ));
        }
        let head = CallHead::Builtin(BuiltinId::Functionof);
        self.alloc_spanned(
            Node::Call(Call {
                head,
                args: Box::new([body]),
                named: Box::new([]),
                inputs: Some(Inputs::Spec(entries.into())),
            }),
            start,
        )
    }

    /// `fn(expr)` hole sugar (spec §04): each `_` in `expr` becomes a distinct
    /// positional input `arg<n>` in left-to-right reading order, lowering to
    /// `functionof(expr', arg1 = _arg1_, …)`. The `fn(…)` call delimits the
    /// hole scope. The opening `(` has already been consumed.
    fn lower_fn(&mut self, start: usize, body: NodeId) -> Result<NodeId> {
        let Some(ReifyFrame::Fn(entries)) = self.reify_frames.pop() else {
            unreachable!("Fn frame pushed above");
        };
        self.expect(&TokenKind::RParen, "`)` to close `fn(…)`")?;
        if entries.is_empty() {
            return Err(self.err_prev("`fn(…)` requires at least one `_` hole in its expression"));
        }
        let head = CallHead::Builtin(BuiltinId::Functionof);
        Ok(self.alloc_spanned(
            Node::Call(Call {
                head,
                args: Box::new([body]),
                named: Box::new([]),
                inputs: Some(Inputs::Spec(entries.into())),
            }),
            start,
        ))
    }

    fn parse_primary(&mut self) -> Result<Primary> {
        let start = self.pos;
        match self.peek() {
            Some(TokenKind::Int(n)) => {
                let n = *n;
                self.advance();
                Ok(Primary::Ready(
                    self.alloc_spanned(Node::Lit(Scalar::Int(n)), start),
                ))
            }
            Some(TokenKind::Real(r)) => {
                let r = *r;
                self.advance();
                Ok(Primary::Ready(
                    self.alloc_spanned(Node::Lit(Scalar::Real(r)), start),
                ))
            }
            Some(TokenKind::Str(s)) => {
                let s = s.clone();
                self.advance();
                Ok(Primary::Ready(self.alloc_spanned(
                    Node::Lit(Scalar::Str(s.into_boxed_str())),
                    start,
                )))
            }
            Some(TokenKind::Name(n)) => {
                let n = n.clone();
                self.advance();
                self.parse_name_tail(n, start)
            }
            // A leading `.name` is an axis label (legal inside aggregate bodies /
            // indexing); a `.name` *after* an expression is field access (postfix).
            Some(TokenKind::Dot) => self.parse_axis_node().map(Primary::Ready),
            other => {
                Err(self.err_here(format!("expected an expression, found {}", describe(other))))
            }
        }
    }

    fn parse_axis_node(&mut self) -> Result<NodeId> {
        let start = self.pos;
        self.advance(); // .
        let mut name = self.expect_name("an axis name after `.`")?;
        // Variance markers (spec §05 axis names): a trailing `_` in the lexed
        // name is the lower marker (axis names themselves may not end in `_`);
        // an immediately following `^` is the upper marker.
        let mut variance = None;
        if let Some(stripped) = name.strip_suffix('_') {
            name = stripped.to_string();
            variance = Some(Variance::Lower);
        } else if self.eat(&TokenKind::Caret) {
            variance = Some(Variance::Upper);
        }
        let valid =
            !name.is_empty() && name.as_bytes()[0].is_ascii_alphabetic() && !name.ends_with('_');
        if !valid {
            return Err(self.err_prev(format!(
                "invalid axis name `.{name}`: must start with a letter and not end in `_`"
            )));
        }
        let sym = self.module.intern(&name);
        Ok(self.alloc_spanned(
            Node::Axis(Axis {
                name: sym,
                variance,
            }),
            start,
        ))
    }

    /// Parse `[.i, .k] := <body>` (the LHS bracket onward) into
    /// `aggregate(sum, [.i, .k], <body>)`. Position starts at the `[`.
    fn parse_aggregate(&mut self) -> Result<NodeId> {
        let start = self.pos;
        let (axes_vec, body) = self.parse_axes_walrus_body()?;
        let sum_sym = self.module.intern("sum");
        let sum = self.alloc_spanned(Node::Const(sum_sym), start);
        Ok(self.builtin_call("aggregate", vec![sum, axes_vec, body], start))
    }

    /// Parse `[.axes…] := <body>` (the result-name bracket onward) into
    /// `metricsum(metric, [.axes…], <body>)` (spec §04 metricsum shorthand).
    fn parse_metricsum(&mut self, metric: &str) -> Result<NodeId> {
        let start = self.pos;
        let metric_node = self.resolve_bare_name(metric, start);
        let (axes_vec, body) = self.parse_axes_walrus_body()?;
        Ok(self.builtin_call("metricsum", vec![metric_node, axes_vec, body], start))
    }

    /// The shared `[.i, .k] := <body>` tail of `:=` statements: the axis list
    /// (possibly empty) as a `vector` literal, and the body expression.
    fn parse_axes_walrus_body(&mut self) -> Result<(NodeId, NodeId)> {
        let start = self.pos;
        self.expect(&TokenKind::LBracket, "`[` to open the axis list")?;
        let mut axes = Vec::new();
        while !matches!(self.peek(), Some(TokenKind::RBracket)) {
            axes.push(self.parse_axis_node()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBracket, "`]` to close the axis list")?;
        // The `vector` of axes spans only the bracket list, not the body.
        let axes_end = self.pos;
        self.expect(&TokenKind::Walrus, "`:=`")?;
        let body = self.parse_expr()?;
        let saved = self.pos;
        self.pos = axes_end;
        let axes_vec = self.builtin_call("vector", axes, start);
        self.pos = saved;
        Ok((axes_vec, body))
    }

    /// Resolve a bare (non-call) name: a module binding is a self-ref,
    /// anything else a built-in constant.
    fn resolve_bare_name(&mut self, name: &str, start: usize) -> NodeId {
        let sym = self.module.intern(name);
        let node = if self.names.bound.contains(name) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name: sym,
            })
        } else {
            Node::Const(sym)
        };
        self.alloc_spanned(node, start)
    }

    /// If `expr` is a bare name that opens a namespace — the reserved `self` /
    /// `base` modules or a `load_module` / `standard_module` binding — return
    /// that namespace.
    fn member_namespace(&self, expr: NodeId) -> Option<MemberNs> {
        match self.module.node(expr) {
            Node::Const(sym) => match self.module.resolve(*sym) {
                "self" => Some(MemberNs::SelfMod),
                "base" => Some(MemberNs::Base),
                _ => None,
            },
            Node::Ref(r) if matches!(r.ns, RefNs::SelfMod) => {
                let name = self.module.resolve(r.name);
                if self.names.modules.contains(name) {
                    Some(MemberNs::Module(r.name))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Lower `<ns>.<name>` — optionally followed by a call — to a ref, a bare
    /// built-in constant, or a call through the namespace. `base.foo` always
    /// denotes the built-in and lowers to the bare form (spec §11).
    fn lower_member(&mut self, ns: MemberNs, name: &str, start: usize) -> Result<Primary> {
        let is_call = self.eat(&TokenKind::LParen);
        if let MemberNs::Base = ns {
            return if is_call {
                Ok(Primary::Call(CallTarget::Builtin(name.to_owned())))
            } else {
                let sym = self.module.intern(name);
                Ok(Primary::Ready(self.alloc_spanned(Node::Const(sym), start)))
            };
        }
        let name_sym = self.module.intern(name);
        let r = Ref {
            ns: match ns {
                MemberNs::SelfMod => RefNs::SelfMod,
                MemberNs::Module(alias) => RefNs::Module(alias),
                MemberNs::Base => unreachable!(),
            },
            name: name_sym,
        };
        if is_call {
            Ok(Primary::Call(CallTarget::Ref(r)))
        } else {
            Ok(Primary::Ready(self.alloc_spanned(Node::Ref(r), start)))
        }
    }

    /// A bare name has already been consumed; decide literal / call / reference.
    /// `start` is the token index of that name (its span anchor).
    fn parse_name_tail(&mut self, name: String, start: usize) -> Result<Primary> {
        // `true` / `false` are boolean literals (never callable).
        if name == "true" {
            return Ok(Primary::Ready(
                self.alloc_spanned(Node::Lit(Scalar::Bool(true)), start),
            ));
        }
        if name == "false" {
            return Ok(Primary::Ready(
                self.alloc_spanned(Node::Lit(Scalar::Bool(false)), start),
            ));
        }

        // `_` is a hole (spec §04): valid only when the *innermost* enclosing
        // reification is the `fn(…)` that binds it — an intervening lambda or
        // `functionof` would leave the generated placeholder unbound there.
        if name == "_" {
            if !matches!(self.reify_frames.last(), Some(ReifyFrame::Fn(_))) {
                let separated = self
                    .reify_frames
                    .iter()
                    .any(|f| matches!(f, ReifyFrame::Fn(_)));
                let msg = if separated {
                    "`_` hole is separated from its `fn(…)` by an enclosing reification \
                     (placeholders are scoped to the nearest enclosing `functionof`)"
                } else {
                    "`_` hole is only valid inside `fn(…)`"
                };
                return Err(self.err_prev(msg));
            }
            let Some(ReifyFrame::Fn(entries)) = self.reify_frames.last_mut() else {
                unreachable!("checked above");
            };
            let n = entries.len() + 1;
            let arg_sym = self.module.intern(&format!("arg{n}"));
            let ph_sym = self.module.intern(&format!("_arg{n}_"));
            let r = Ref {
                ns: RefNs::Local,
                name: ph_sym,
            };
            entries.push((arg_sym, r));
            return Ok(Primary::Ready(self.alloc_spanned(Node::Ref(r), start)));
        }

        // A lambda argument shadows module bindings and built-ins inside its
        // body (spec §05), and §04 "Lambda notation" rewrites every free
        // occurrence of it to the placeholder `_name_`, nested reifications
        // included. A nested `functionof` or `kernelof` that lists the
        // placeholder as a boundary input binds it, as in
        // `g(mu) = functionof(Normal(mu, 1.0), mu = mu)`. One that does not,
        // like a closure `x -> (y -> x + y)`, is refused by the reification's
        // boundary check (§04 "Placeholders and holes").
        let lambda_arg =
            |f: &ReifyFrame| matches!(f, ReifyFrame::Lambda(args) if args.contains(&name));
        if self.reify_frames.iter().any(lambda_arg) {
            let ph_sym = self.module.intern(&format!("_{name}_"));
            let r = Ref {
                ns: RefNs::Local,
                name: ph_sym,
            };
            if self.eat(&TokenKind::LParen) {
                return Ok(Primary::Call(CallTarget::Ref(r)));
            }
            return Ok(Primary::Ready(self.alloc_spanned(Node::Ref(r), start)));
        }
        if matches!(self.peek(), Some(TokenKind::LParen)) {
            self.advance();
            // `fn(expr)` starts its own hole scope.
            return Ok(if name == "fn" {
                Primary::Fn
            } else {
                Primary::Call(CallTarget::Name(name))
            });
        }

        // A bare reference: a placeholder (`_x_`, reserved lexical class) is a
        // `%local` ref; a module binding is a self-ref; anything else is a
        // built-in constant / set / function-as-value.
        let sym = self.module.intern(&name);
        let node = if is_placeholder(&name) {
            Node::Ref(flatppl_core::Ref {
                ns: RefNs::Local,
                name: sym,
            })
        } else if self.names.bound.contains(&name) {
            Node::Ref(flatppl_core::Ref {
                ns: RefNs::SelfMod,
                name: sym,
            })
        } else {
            Node::Const(sym)
        };
        Ok(Primary::Ready(self.alloc_spanned(node, start)))
    }

    fn make_call(
        &mut self,
        name: &str,
        positional: Vec<NodeId>,
        named: Vec<NamedArg>,
        start: usize,
    ) -> Result<NodeId> {
        if self.names.bound.contains(name) {
            let sym = self.module.intern(name);
            let r = Ref {
                ns: RefNs::SelfMod,
                name: sym,
            };
            return Ok(self.make_user_call(r, positional, named, start));
        }
        self.make_builtin_call(name, positional, named, start)
    }

    /// A call to a user-defined callable named by `r` — `(%call (%ref …) …)`.
    fn make_user_call(
        &mut self,
        r: Ref,
        positional: Vec<NodeId>,
        named: Vec<NamedArg>,
        start: usize,
    ) -> NodeId {
        let callee = self.alloc_spanned(Node::Ref(r), start);
        self.make_applied_call(callee, positional, named, start)
    }

    /// Apply a callable-valued expression — `(%call <callable> …)` with an
    /// expression callee (spec §11). Named arguments stay `%kwarg`.
    fn make_applied_call(
        &mut self,
        callee: NodeId,
        positional: Vec<NodeId>,
        named: Vec<NamedArg>,
        start: usize,
    ) -> NodeId {
        self.alloc_spanned(
            Node::Call(Call {
                head: CallHead::User(callee),
                args: positional.into(),
                named: named.into(),
                inputs: None,
            }),
            start,
        )
    }

    fn make_builtin_call(
        &mut self,
        name: &str,
        positional: Vec<NodeId>,
        named: Vec<NamedArg>,
        start: usize,
    ) -> Result<NodeId> {
        if matches!(name, "gradient" | "jvp" | "vjp") {
            let count = if name == "gradient" { 1 } else { 2 };
            if positional.len() != count || named.is_empty() {
                return Err(self.err_here(format!(
                    "`{name}` needs {count} positional arguments and a nonempty named boundary"
                )));
            }
            let mut entries = Vec::with_capacity(named.len());
            for n in &named {
                let Node::Ref(r) = self.module.node(n.value) else {
                    return Err(self.err_here(format!(
                        "`{name}` boundary input `{}` must name a graph node",
                        self.module.resolve(n.name)
                    )));
                };
                entries.push((n.name, *r));
            }
            let mut args = positional;
            if name == "gradient" {
                args.push(self.alloc_spanned(Node::Lit(Scalar::Real(1.0)), start));
            }
            let head = CallHead::bare(self.module, if name == "jvp" { "jvp" } else { "vjp" });
            let product = self.alloc_spanned(
                Node::Call(Call {
                    head,
                    args: args.into(),
                    named: Box::new([]),
                    inputs: Some(Inputs::Spec(entries.into())),
                }),
                start,
            );
            return Ok(if name == "gradient" {
                self.builtin_call("untangent", vec![product], start)
            } else {
                product
            });
        }
        // Reification (spec §11 "Reified callables"): the single positional is
        // the reified output; boundary kwargs become the `%specinputs` entries
        // (each value must be a module binding or a placeholder — already
        // lowered to a Ref node); no kwargs means `%autoinputs` (cut deferred
        // to phase inference).
        if name == "functionof" || name == "kernelof" {
            if positional.len() != 1 {
                return Err(
                    self.err_here(format!("`{name}` takes exactly one expression to reify"))
                );
            }
            let inputs = if named.is_empty() {
                Inputs::Auto
            } else {
                let mut entries = Vec::with_capacity(named.len());
                for n in &named {
                    let Node::Ref(r) = self.module.node(n.value) else {
                        return Err(self.err_here(format!(
                                "`{name}` boundary input `{}` must be a module binding or a placeholder",
                                self.module.resolve(n.name)
                            ),
                        ));
                    };
                    entries.push((n.name, *r));
                }
                Inputs::Spec(entries.into())
            };
            let head = CallHead::bare(self.module, name);
            return Ok(self.alloc_spanned(
                Node::Call(Call {
                    head,
                    args: Box::new([positional[0]]),
                    named: Box::new([]),
                    inputs: Some(inputs),
                }),
                start,
            ));
        }

        // Built-in data/binding constructors use ordered `%field` / `%assign`
        // entries, not order-insignificant `%kwarg` (spec §11).
        let head = CallHead::bare(self.module, name);
        let kind = named_kind_for(name);
        let named: Vec<NamedArg> = named.into_iter().map(|a| NamedArg { kind, ..a }).collect();
        Ok(self.alloc_spanned(
            Node::Call(Call {
                head,
                args: positional.into(),
                named: named.into(),
                inputs: None,
            }),
            start,
        ))
    }

    // ---- broadcast helpers (dotted operators) ----

    fn broadcast_op(&mut self, func: &str, lhs: NodeId, rhs: NodeId, start: usize) -> NodeId {
        let fsym = self.module.intern(func);
        let f = self.alloc_spanned(Node::Const(fsym), start);
        self.builtin_call("broadcast", vec![f, lhs, rhs], start)
    }

    fn broadcast_unop(&mut self, func: &str, operand: NodeId, start: usize) -> NodeId {
        let fsym = self.module.intern(func);
        let f = self.alloc_spanned(Node::Const(fsym), start);
        self.builtin_call("broadcast", vec![f, operand], start)
    }

    fn apply_binop(
        &mut self,
        func: &str,
        dotted: bool,
        lhs: NodeId,
        rhs: NodeId,
        start: usize,
    ) -> NodeId {
        if dotted {
            self.broadcast_op(func, lhs, rhs, start)
        } else {
            self.builtin_call(func, vec![lhs, rhs], start)
        }
    }

    fn expect_name(&mut self, what: &str) -> Result<String> {
        match self.peek() {
            Some(TokenKind::Name(n)) => {
                let n = n.clone();
                self.advance();
                Ok(n)
            }
            _ => Err(self.err_here(format!("expected {what}"))),
        }
    }
}

/// An operator's lowered function name and whether it is dotted.
#[derive(Clone, Copy)]
struct CmpOp {
    func: &'static str,
    dotted: bool,
}

impl Precedence {
    fn operand(self) -> Self {
        match self {
            Self::Or => Self::And,
            Self::And => Self::Comparison,
            Self::Add => Self::Mul,
            Self::Mul => Self::Unary,
            _ => unreachable!("only binary precedence levels have operands"),
        }
    }

    fn operator(self, token: &TokenKind) -> Option<CmpOp> {
        let (func, dotted) = match (self, token) {
            (Self::Or, TokenKind::PipePipe) => ("lor", false),
            (Self::Or, TokenKind::DotPipePipe) => ("lor", true),
            (Self::And, TokenKind::AmpAmp) => ("land", false),
            (Self::And, TokenKind::DotAmpAmp) => ("land", true),
            (Self::Add, TokenKind::Plus) => ("add", false),
            (Self::Add, TokenKind::Minus) => ("sub", false),
            (Self::Add, TokenKind::DotPlus) => ("add", true),
            (Self::Add, TokenKind::DotMinus) => ("sub", true),
            (Self::Mul, TokenKind::Star) => ("mul", false),
            (Self::Mul, TokenKind::Slash) => ("divide", false),
            (Self::Mul, TokenKind::DotStar) => ("mul", true),
            (Self::Mul, TokenKind::DotSlash) => ("divide", true),
            _ => return None,
        };
        Some(CmpOp { func, dotted })
    }
}

impl ListKind {
    fn close(&self) -> TokenKind {
        match self {
            Self::Tuple => TokenKind::RParen,
            Self::Array | Self::Index => TokenKind::RBracket,
        }
    }
}

fn cmp_op(kind: &TokenKind) -> Option<CmpOp> {
    let (func, dotted) = match kind {
        TokenKind::Lt => ("lt", false),
        TokenKind::Gt => ("gt", false),
        TokenKind::EqEq => ("equal", false),
        TokenKind::BangEq => ("unequal", false),
        TokenKind::Le => ("le", false),
        TokenKind::Ge => ("ge", false),
        // Set membership `x in S` (reserved word; no dotted form, spec §05).
        TokenKind::Name(n) if n == "in" => ("in", false),
        TokenKind::DotLt => ("lt", true),
        TokenKind::DotGt => ("gt", true),
        TokenKind::DotEqEq => ("equal", true),
        TokenKind::DotBangEq => ("unequal", true),
        TokenKind::DotLe => ("le", true),
        TokenKind::DotGe => ("ge", true),
        _ => return None,
    };
    Some(CmpOp { func, dotted })
}

/// Is `name` a placeholder (spec §04: `^_[A-Za-z]([A-Za-z0-9_]*[A-Za-z0-9])?_$`
/// — single leading and trailing underscore)? Placeholders are a reserved
/// lexical class: they may not be module bindings, so the classification is
/// context-free. (The printer shares this to exclude placeholder-shaped names
/// from lambda re-sugaring.)
pub(crate) fn is_placeholder(name: &str) -> bool {
    let b = name.as_bytes();
    b.len() >= 3
        && b[0] == b'_'
        && b[b.len() - 1] == b'_'
        && b[1].is_ascii_alphabetic()
        && (b.len() == 3 || b[b.len() - 2].is_ascii_alphanumeric())
}

/// Which FlatPIR named-entry kind a built-in's `name = value` arguments use.
fn named_kind_for(op: &str) -> NamedKind {
    match op {
        "record" | "table" | "joint" | "jointchain" | "cartprod" => NamedKind::Field,
        "load_module" | "standard_module" => NamedKind::Assign,
        _ => NamedKind::Kwarg,
    }
}

fn describe(kind: Option<&TokenKind>) -> String {
    match kind {
        None => "end of input".to_string(),
        Some(k) => format!("{k:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_node_has_a_span() {
        use flatppl_core::{Idx, NodeId};
        let src = "y = add(mul(2, x), 1)\nx = Normal(0, 1)";
        let m = parse(src).expect("parses");
        for i in 0..m.node_count() {
            let id = NodeId::from_usize(i);
            assert!(m.span_of(id).is_some(), "node {i} has no span");
        }
    }

    #[test]
    fn span_covers_the_construct() {
        let src = "z = add(1, 2)";
        let m = parse(src).expect("parses");
        let (_bid, b) = m.bindings().next().unwrap();
        let span = m.span_of(b.rhs).expect("call has a span");
        assert_eq!(&src[span.start as usize..span.end as usize], "add(1, 2)");
    }

    #[test]
    fn trailing_operator_continuation_parses_to_one_statement() {
        let joined = parse("rate = mu_sig * yield_sig +\n  mu_bkg * yield_bkg").expect("parses");
        let flat = parse("rate = mu_sig * yield_sig + mu_bkg * yield_bkg").expect("parses");
        assert_eq!(crate::print(&joined), crate::print(&flat));
        assert_eq!(joined.bindings().count(), 1);
    }

    #[test]
    fn trailing_binder_continuation_parses_to_one_statement() {
        for src in [
            "x ~\n  Normal(0, 1)",
            "x =\n  1",
            "g = eye(2)\nL = eye(2)\ng:\n  M[.mu^, .rho_] := L[.mu^, .rho_]",
        ] {
            parse(src).unwrap_or_else(|e| panic!("{src:?}: {e}"));
        }
    }

    #[test]
    fn axis_variance_marker_ends_the_statement() {
        let m = parse("g = eye(2)\nL = eye(2)\ng: M[.mu^] := L[.mu^]\ny = 2").expect("parses");
        assert_eq!(m.bindings().count(), 4);
    }

    #[test]
    fn leading_operator_is_still_a_parse_error() {
        assert!(parse("x = a\n* b").is_err());
    }

    #[test]
    fn a_trailing_operator_does_not_continue_across_a_semicolon() {
        assert!(parse("x = 1 +; 2").is_err());
        assert!(parse("x = 1 +\n2").is_ok());
    }

    #[test]
    fn an_orphan_doc_comment_is_a_parse_error() {
        // §04 Documentation: "A doc-comment that doesn't attach to a binding is
        // invalid code." Accepting it silently loses the text on re-print.
        for src in [
            "% orphan",
            "% orphan\n",
            "%%%\norphan\n%%%\n",
            "x = 1\n% tail\n",
        ] {
            let err = parse(src).expect_err(&format!("{src:?} must not parse"));
            assert!(
                err.message.contains("must attach to a binding"),
                "{src:?}: {err}"
            );
        }
    }

    #[test]
    fn a_cr_terminated_statement_survives() {
        let m = parse("x = 1 # comment\ry = 2\r").expect("parses");
        assert_eq!(m.bindings().count(), 2);
    }

    #[test]
    fn node_at_offset_finds_the_inner_literal() {
        let src = "z = add(1, 2)";
        let m = parse(src).expect("parses");
        let off = src.find('2').unwrap() as u32;
        let node = m.node_at_offset(off).expect("a node under `2`");
        let span = m.span_of(node).unwrap();
        assert_eq!(&src[span.start as usize..span.end as usize], "2");
    }
}
