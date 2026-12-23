//! Small recursive-descent / Pratt parser for HS3 C-like expression strings.
//!
//! `parse_expr_as_fn` is the primary entry point: it wraps the parsed
//! expression in a fixed FlatPPL lambda `(x, parameters) -> <expr>`, together
//! with the parameter object supplied to `weighted(w, Lebesgue(reals), p)`.
//!
//! `parse_expr_inline` returns the raw expression node (no lambda wrapper),
//! for cases where a plain value is needed (e.g. `functions` block entries
//! in `generic_function`).
//!
//! Grammar summary (precedence, lowest to highest):
//!   expr        = ternary
//!   ternary     = or ( '?' ternary ':' ternary )?   — right-associative
//!   or          = and ( '||' and )*
//!   and         = equality ( '&&' equality )*
//!   equality    = cmp ( ('==' | '!=' | '===' | '!==') … )?  — rejected at operator detection (RHS not parsed)
//!   cmp         = add ( ('<' | '<=' | '>' | '>=') add )?      — non-associative
//!   add_expr    = mul_expr ( ('+' | '-') mul_expr )*
//!   mul_expr    = unary   ( ('*' | '/') unary   )*
//!   unary       = '-' unary  |  '!' unary  |  pow_expr
//!   pow_expr    = atom ('^' unary)*    — right-associative
//!   atom        = NUMBER | IDENT | '(' expr ')' | IDENT '(' args ')'
//!
//! FlatPPL builtin mapping:
//!   `+` → `add`, `-` → `sub`, `*` → `mul`, `/` → `divide`, `^` → `pow`
//!   unary `-` → `neg`, unary `!` → `lnot`
//!   `<` → `lt`, `<=` → `le`, `>` → `gt`, `>=` → `ge`
//!   `&&` → `land`, `||` → `lor`
//!   `a ? b : c` → `ifelse(a, b, c)`
//!   Math fns: `exp log sqrt abs sin cos tan asin acos atan` (1-arg)
//!             `min max pow` (2-arg)
//!   Constants: `PI` → lit_real(π), `EULER` → lit_real(e),
//!              `TRUE`/`FALSE` → lit_bool
//!
//! NOT supported (rejected with `Error::Unimplemented`, never silently
//! parsed): equality `== != === !==` — FlatPPL restricts `equal`/`unequal` to
//! discrete domains (§07 "Comparison functions") and HS3 expression operands
//! are untyped reals, so no honest lowering exists. Chained comparisons
//! (`a < b < c`) are rejected too (`Error::Unsupported`): the grammar is
//! non-associative at the `cmp` level, so this is a genuine parse error, not
//! an unimplemented-but-valid construct.

use crate::error::{Error, Result};
use flatppl_convert::Builder;
use flatppl_core::id::NodeId;
use flatppl_core::node::{Call, CallHead, Inputs, Node, Ref, RefNs};

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Parse an HS3 expression into a fixed callback over the observable and its
/// remaining parameters, together with the object passed as the final argument.
///
/// The observable variable name must match the one used in the expression;
/// by HS3 convention this is `"x"` for most distributions.
pub(crate) fn parse_expr_as_fn(b: &mut Builder, src: &str, obs_name: &str) -> Result<Callback> {
    let body = parse_expr_inline(b, src)?;
    Ok(wrap_callback(b, body, &[obs_name], false))
}

/// A fixed callable and its explicit value reference or parameter tuple.
pub(crate) struct Callback {
    pub function: NodeId,
    pub parameters: Option<NodeId>,
}

impl Callback {
    pub fn apply_weight(self, b: &mut Builder, operator: &str, measure: NodeId) -> NodeId {
        let mut args = vec![self.function, measure];
        args.extend(self.parameters);
        b.call(operator, &args)
    }
}

/// Parse an HS3 expression string into an inline FlatPPL expression node.
///
/// Identifier references become `self_ref` nodes (resolved at module level).
/// Numeric literals become `lit_real` nodes.
pub fn parse_expr_inline(b: &mut Builder, src: &str) -> Result<NodeId> {
    parse(b, src, false)
}

pub(crate) fn parse_v03(b: &mut Builder, src: &str) -> Result<NodeId> {
    parse(b, src, true)
}

fn parse(b: &mut Builder, src: &str, v03: bool) -> Result<NodeId> {
    let tokens = tokenize(src, v03)?;
    let mut p = Parser::new(&tokens, b, v03);
    let node = p.parse_expr()?;
    if p.pos < p.tokens.len() {
        return Err(Error::Unsupported(format!(
            "expression parser: unexpected token `{}` at position {}",
            token_repr(&p.tokens[p.pos]),
            p.pos
        )));
    }
    Ok(node)
}

/// Collect the *variable* identifiers referenced in an HS3 expression string.
///
/// Tokenizes `src` with the same tokenizer the parser uses and returns each
/// `Tok::Ident` that is NOT immediately followed by `(` — i.e. a value
/// reference, never a function call (`sqrt`, `abs`, `sin`, …). Results are
/// deduplicated, preserving first-occurrence order.
///
/// The constants `PI`/`Pi`/`pi`, `EULER`/`Euler`, and the boolean literals
/// `TRUE`/`True`/`true`/`FALSE`/`False`/`false` are inlined as literals by
/// the parser (never module references), so they are excluded here too.
///
/// A malformed expression that fails to tokenize yields an empty list rather
/// than an error: this helper is used to *discover* declarations, and any real
/// tokenization failure surfaces later when the expression itself is parsed.
pub fn free_identifiers(src: &str) -> Vec<String> {
    identifiers(src, false).unwrap_or_default()
}

pub(crate) fn v03_identifiers(src: &str) -> Result<Vec<String>> {
    identifiers(src, true)
}

fn identifiers(src: &str, v03: bool) -> Result<Vec<String>> {
    let toks = tokenize(src, v03)?;
    let mut out: Vec<String> = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        if let Tok::Ident(name) = t {
            // A following `(` makes this a function call, not a value reference.
            if matches!(toks.get(i + 1), Some(Tok::LParen)) {
                continue;
            }
            // Parser-inlined constants are never module references.
            if matches!(name.as_str(), "PI" | "EULER" | "TRUE" | "FALSE")
                || !v03
                    && matches!(
                        name.as_str(),
                        "PI" | "Pi"
                            | "pi"
                            | "EULER"
                            | "Euler"
                            | "TRUE"
                            | "True"
                            | "true"
                            | "FALSE"
                            | "False"
                            | "false"
                    )
            {
                continue;
            }
            if !out.iter().any(|s| s == name) {
                out.push(name.clone());
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Lambda wrapper with explicit parameter values
// ---------------------------------------------------------------------------

pub(crate) fn value_references(b: &Builder, body: NodeId) -> Vec<flatppl_core::id::Symbol> {
    fn collect(b: &Builder, node: NodeId, names: &mut Vec<flatppl_core::id::Symbol>) {
        match b.m.node(node) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => {
                if !names.contains(&r.name) {
                    names.push(r.name);
                }
            }
            Node::Call(call) => {
                for &arg in call.args.iter().chain(call.named.iter().map(|a| &a.value)) {
                    collect(b, arg, names);
                }
            }
            _ => {}
        }
    }
    let mut captures = Vec::new();
    collect(b, body, &mut captures);
    captures
}

/// Bind the observable (or whole observable record) and pass all other value
/// references through one explicit parameter. Two or more references form a
/// tuple; a sole reference is passed directly because tuples need two entries.
/// User-call heads remain fixed helpers
/// or standard modules; their varying arguments occur in the call's children.
pub(crate) fn wrap_callback(
    b: &mut Builder,
    body: NodeId,
    obs_names: &[&str],
    record: bool,
) -> Callback {
    let mut captures = value_references(b, body);
    captures.retain(|name| !obs_names.contains(&b.m.resolve(*name)));
    let mut rewritten = body;
    let mut entries = Vec::new();
    let point_sym = b.m.intern("_point_");
    if record {
        entries.push((
            b.m.intern("point"),
            Ref {
                ns: RefNs::Local,
                name: point_sym,
            },
        ));
    }
    for name in obs_names {
        let name_sym = b.m.intern(name);
        let ph_sym = b.m.intern(&format!("_{name}_"));
        let local = b.m.alloc(Node::Ref(Ref {
            ns: RefNs::Local,
            name: if record { point_sym } else { ph_sym },
        }));
        let replacement = if record {
            let field = b.str_lit(name);
            b.call("get", &[local, field])
        } else {
            entries.push((
                name_sym,
                Ref {
                    ns: RefNs::Local,
                    name: ph_sym,
                },
            ));
            local
        };
        rewritten = rewrite_self_ref(b, rewritten, name_sym, replacement);
    }
    let parameters = if captures.is_empty() {
        None
    } else {
        let mut name = "parameters".to_string();
        while obs_names.contains(&name.as_str()) {
            name.push('_');
        }
        let parameter_sym = b.m.intern(&format!("_{name}_"));
        let parameter_ref = Ref {
            ns: RefNs::Local,
            name: parameter_sym,
        };
        entries.push((b.m.intern(&name), parameter_ref));
        let local = b.m.alloc(Node::Ref(parameter_ref));
        let single = captures.len() == 1;
        let mut values = Vec::new();
        for (index, capture) in captures.into_iter().enumerate() {
            values.push(b.m.alloc(Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name: capture,
            })));
            let value = if single {
                local
            } else {
                let index = b.lit_int((index + 1) as i64);
                b.call("get", &[local, index])
            };
            rewritten = rewrite_self_ref(b, rewritten, capture, value);
        }
        Some(if single {
            values[0]
        } else {
            b.call("tuple", &values)
        })
    };
    let head = CallHead::Builtin(flatppl_core::BuiltinId::Functionof);
    let function = b.m.alloc(Node::Call(Call {
        head,
        args: Box::new([rewritten]),
        named: Box::new([]),
        inputs: Some(Inputs::Spec(entries.into_boxed_slice())),
    }));
    Callback {
        function,
        parameters,
    }
}

/// Recursively copy the sub-graph rooted at `node`, replacing every
/// `SelfMod` ref named `target_sym` with the supplied expression.
/// Returns the (possibly new) root NodeId.
pub(crate) fn rewrite_self_ref(
    b: &mut Builder,
    node: NodeId,
    target_sym: flatppl_core::id::Symbol,
    replacement: NodeId,
) -> NodeId {
    // Only Ref and Call nodes need handling. Inspect by reference and clone the
    // Call (which owns boxed children) lazily — leaves (Lit/Const/Hole/Axis) carry
    // no refs and are returned unchanged without an allocation.
    match b.m.node(node) {
        Node::Ref(r) if r.ns == RefNs::SelfMod && r.name == target_sym => replacement,
        Node::Call(_) => {
            // Clone the Call so we can recurse without holding a borrow of `b.m`.
            let Node::Call(call) = b.m.node(node).clone() else {
                unreachable!("matched Node::Call above")
            };
            // Rewrite head if it is a User(callee) node.
            let new_head = match call.head {
                CallHead::User(callee_id) => {
                    CallHead::User(rewrite_self_ref(b, callee_id, target_sym, replacement))
                }
                other => other,
            };
            let new_args: Vec<NodeId> = call
                .args
                .iter()
                .map(|&a| rewrite_self_ref(b, a, target_sym, replacement))
                .collect();
            let new_named: Vec<_> = call
                .named
                .iter()
                .map(|na| {
                    let mut na2 = *na;
                    na2.value = rewrite_self_ref(b, na.value, target_sym, replacement);
                    na2
                })
                .collect();
            // Preserve inputs (boundary spec) unchanged — inputs are lambda/fn
            // declarations, not expression sub-nodes.
            b.m.alloc(Node::Call(Call {
                head: new_head,
                args: new_args.into_boxed_slice(),
                named: new_named.into_boxed_slice(),
                inputs: call.inputs,
            }))
        }
        // Ref (non-matching), Lit, Const, Hole, Axis — no rewritable refs inside.
        _ => node,
    }
}

// ---------------------------------------------------------------------------
// Tokeniser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Int(i64),
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
    // comparison / logic / ternary operators
    EqEq,
    BangEq,
    EqEqEq,
    BangEqEq,
    Lt,
    Le,
    Gt,
    Ge,
    AmpAmp,
    PipePipe,
    Bang,
    Question,
    Colon,
}

fn token_repr(t: &Tok) -> &'static str {
    match t {
        Tok::Int(_) | Tok::Num(_) => "<number>",
        Tok::Ident(_) => "<ident>",
        Tok::Plus => "+",
        Tok::Minus => "-",
        Tok::Star => "*",
        Tok::Slash => "/",
        Tok::Caret => "^",
        Tok::LParen => "(",
        Tok::RParen => ")",
        Tok::Comma => ",",
        Tok::EqEq => "==",
        Tok::BangEq => "!=",
        Tok::EqEqEq => "===",
        Tok::BangEqEq => "!==",
        Tok::Lt => "<",
        Tok::Le => "<=",
        Tok::Gt => ">",
        Tok::Ge => ">=",
        Tok::AmpAmp => "&&",
        Tok::PipePipe => "||",
        Tok::Bang => "!",
        Tok::Question => "?",
        Tok::Colon => ":",
    }
}

fn tokenize(src: &str, v03: bool) -> Result<Vec<Tok>> {
    if v03 && !src.is_ascii() {
        return Err(Error::Unsupported(
            "HS3 expression identifiers must be ASCII".into(),
        ));
    }
    let mut toks = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            ' ' | '\t' | '\r' | '\n' => {
                i += 1;
                if v03 && matches!(toks.last(), Some(Tok::Ident(_))) && chars.get(i) == Some(&'(') {
                    return Err(Error::Unsupported(
                        "whitespace before a function's opening parenthesis".into(),
                    ));
                }
            }
            '0'..='9' | '.' => {
                let start = i;
                while i < chars.len()
                    && (chars[i].is_ascii_digit()
                        || chars[i] == '.'
                        || chars[i] == 'e'
                        || chars[i] == 'E')
                {
                    // Allow sign after e/E
                    if (chars[i] == 'e' || chars[i] == 'E')
                        && i + 1 < chars.len()
                        && (chars[i + 1] == '+' || chars[i + 1] == '-')
                    {
                        i += 2;
                        continue;
                    }
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                if v03 && s.bytes().all(|c| c.is_ascii_digit()) {
                    let integer = s.parse::<i64>().map_err(|_| {
                        Error::Unsupported(format!(
                            "HS3 integer literal outside the FlatPPL integer range: {s}"
                        ))
                    })?;
                    toks.push(Tok::Int(integer));
                    continue;
                }
                let v = s.parse::<f64>().map_err(|_| {
                    Error::Unsupported(format!("expression parser: bad number literal `{s}`"))
                })?;
                if v03 && !v.is_finite() {
                    return Err(Error::Unsupported(format!(
                        "nonfinite HS3 number literal `{s}`"
                    )));
                }
                toks.push(Tok::Num(v));
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let name: String = chars[start..i].iter().collect();
                toks.push(Tok::Ident(name));
            }
            '+' => {
                toks.push(Tok::Plus);
                i += 1;
            }
            '-' => {
                toks.push(Tok::Minus);
                i += 1;
            }
            // Report the non-standard ROOT spelling in the 0.3 document checker.
            '*' if v03 && chars.get(i + 1) == Some(&'*') => {
                toks.push(Tok::Caret);
                i += 2;
            }
            '*' => {
                toks.push(Tok::Star);
                i += 1;
            }
            '/' => {
                toks.push(Tok::Slash);
                i += 1;
            }
            '^' => {
                toks.push(Tok::Caret);
                i += 1;
            }
            '(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            ',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            '=' => {
                if i + 2 < chars.len() && chars[i + 1] == '=' && chars[i + 2] == '=' {
                    toks.push(Tok::EqEqEq);
                    i += 3;
                } else if i + 1 < chars.len() && chars[i + 1] == '=' {
                    toks.push(Tok::EqEq);
                    i += 2;
                } else {
                    return Err(Error::Unsupported(
                        "expression operator '=' not supported (did you mean `==`?)".into(),
                    ));
                }
            }
            '!' => {
                if i + 2 < chars.len() && chars[i + 1] == '=' && chars[i + 2] == '=' {
                    toks.push(Tok::BangEqEq);
                    i += 3;
                } else if i + 1 < chars.len() && chars[i + 1] == '=' {
                    toks.push(Tok::BangEq);
                    i += 2;
                } else {
                    toks.push(Tok::Bang);
                    i += 1;
                }
            }
            '<' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    toks.push(Tok::Le);
                    i += 2;
                } else {
                    toks.push(Tok::Lt);
                    i += 1;
                }
            }
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    toks.push(Tok::Ge);
                    i += 2;
                } else {
                    toks.push(Tok::Gt);
                    i += 1;
                }
            }
            '&' => {
                if i + 1 < chars.len() && chars[i + 1] == '&' {
                    toks.push(Tok::AmpAmp);
                    i += 2;
                } else {
                    return Err(Error::Unsupported(
                        "expression operator '&' not supported".into(),
                    ));
                }
            }
            '|' => {
                if i + 1 < chars.len() && chars[i + 1] == '|' {
                    toks.push(Tok::PipePipe);
                    i += 2;
                } else {
                    return Err(Error::Unsupported(
                        "expression operator '|' not supported".into(),
                    ));
                }
            }
            '?' if !v03 => {
                toks.push(Tok::Question);
                i += 1;
            }
            ':' if !v03 => {
                toks.push(Tok::Colon);
                i += 1;
            }
            c => {
                return Err(Error::Unsupported(format!(
                    "expression parser: unexpected character `{c}`"
                )));
            }
        }
    }
    Ok(toks)
}

// ---------------------------------------------------------------------------
// Pratt / recursive-descent parser
// ---------------------------------------------------------------------------

/// Free helper (not a method): the spec-grounded equality rejection.
/// HS3 `==`/`!=` are approx-equal on floats (implementation-defined ULP
/// tolerance) and `===`/`!==` exact; FlatPPL restricts `equal`/`unequal`
/// to discrete domains (§07 "Comparison functions") and HS3 expressions
/// are untyped, so no honest lowering exists. `Unimplemented` (not
/// `Unsupported`): a document using them is valid HS3 — the testsuite
/// must SKIP it, never hard-fail it.
fn equality_unsupported(op: &str) -> Error {
    Error::Unimplemented(format!(
        "expression operator '{op}' cannot be lowered: FlatPPL restricts \
         equality to discrete domains and HS3 expression operands are \
         untyped reals — use <, <=, >, >= or a discrete cast \
         (round/floor/ceil)"
    ))
}

struct Parser<'b, 'm> {
    v03: bool,
    tokens: &'b [Tok],
    pos: usize,
    b: &'b mut Builder<'m>,
    /// Recursion budget for nested HS3 expressions. Every nested construct
    /// re-enters through `parse_expr`, so guarding it bounds the whole
    /// precedence ladder; without it a deeply nested `expression` string
    /// aborted with a stack overflow above about 10000 levels.
    depth: flatppl_core::Depth,
}

impl<'b, 'm> Parser<'b, 'm> {
    fn new(tokens: &'b [Tok], b: &'b mut Builder<'m>, v03: bool) -> Self {
        Parser {
            v03,
            tokens,
            pos: 0,
            b,
            depth: flatppl_core::Depth::default(),
        }
    }

    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos)
    }

    /// Advance past the current token, returning it (or `None` at end of input).
    fn advance(&mut self) -> Option<&Tok> {
        let t = self.tokens.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    /// If the current token is a number, consume and return its value.
    fn next_num(&mut self) -> Option<f64> {
        match self.tokens.get(self.pos) {
            Some(Tok::Num(v)) => {
                let v = *v;
                self.pos += 1;
                Some(v)
            }
            _ => None,
        }
    }

    /// If the current token is an identifier, consume and return its name.
    fn next_ident(&mut self) -> Option<String> {
        match self.tokens.get(self.pos) {
            Some(Tok::Ident(s)) => {
                let s = s.clone();
                self.pos += 1;
                Some(s)
            }
            _ => None,
        }
    }

    // expr = ternary
    //
    // §07 note ("Logic and conditionals"): `ifelse` and `land`/`lor` do NOT
    // guarantee short-circuit evaluation; HS3 §3.1 makes no laziness promise
    // either, so the lowering is semantics-preserving on values.
    /// Guarded entry to the expression grammar. Charges one level of nesting,
    /// parses, then gives the level back, so breadth is free.
    fn parse_expr(&mut self) -> Result<NodeId> {
        let deeper = self
            .depth
            .deeper("HS3 expression")
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        let saved = self.depth;
        self.depth = deeper;
        let result = self.parse_ternary();
        self.depth = saved;
        result
    }

    // ternary = or ( '?' ternary ':' ternary )?   — right-associative
    fn parse_ternary(&mut self) -> Result<NodeId> {
        let cond = self.parse_or()?;
        if !matches!(self.peek(), Some(Tok::Question)) {
            return Ok(cond);
        }
        self.advance();
        let then_branch = self.parse_ternary()?;
        match self.peek() {
            Some(Tok::Colon) => {
                self.advance();
            }
            _ => {
                return Err(Error::Unsupported(
                    "expression parser: ternary `?` without matching `:`".into(),
                ));
            }
        }
        let else_branch = self.parse_ternary()?;
        Ok(self.b.call("ifelse", &[cond, then_branch, else_branch]))
    }

    // or = and ( '||' and )*
    fn parse_or(&mut self) -> Result<NodeId> {
        let mut lhs = self.parse_and()?;
        while matches!(self.peek(), Some(Tok::PipePipe)) {
            self.advance();
            let rhs = self.parse_and()?;
            lhs = self.b.call("lor", &[lhs, rhs]);
        }
        Ok(lhs)
    }

    // and = equality ( '&&' equality )*
    fn parse_and(&mut self) -> Result<NodeId> {
        let mut lhs = self.parse_equality()?;
        while matches!(self.peek(), Some(Tok::AmpAmp)) {
            self.advance();
            let rhs = self.parse_equality()?;
            lhs = self.b.call("land", &[lhs, rhs]);
        }
        Ok(lhs)
    }

    // equality = cmp — the four HS3 equality operators are recognized here
    // and rejected (see `equality_unsupported`).
    fn parse_equality(&mut self) -> Result<NodeId> {
        let lhs = self.parse_cmp()?;
        let Some(op @ (Tok::EqEq | Tok::BangEq | Tok::EqEqEq | Tok::BangEqEq)) =
            self.peek().cloned()
        else {
            return Ok(lhs);
        };
        if !self.v03 {
            return Err(equality_unsupported(token_repr(&op)));
        }
        self.advance();
        let rhs = self.parse_cmp()?;
        let discrete = |id| match self.b.m.node(id) {
            Node::Lit(flatppl_core::Scalar::Int(_) | flatppl_core::Scalar::Bool(_)) => true,
            Node::Call(call) => matches!(
                call.head.builtin().map(|b| b.name()),
                Some(
                    "ceil"
                        | "floor"
                        | "land"
                        | "lor"
                        | "lnot"
                        | "lt"
                        | "le"
                        | "gt"
                        | "ge"
                        | "equal"
                        | "unequal"
                )
            ),
            _ => false,
        };
        if discrete(lhs) && discrete(rhs) {
            let cmp = if matches!(op, Tok::BangEq | Tok::BangEqEq) {
                "unequal"
            } else {
                "equal"
            };
            return Ok(self.b.call(cmp, &[lhs, rhs]));
        }
        // Inclusive order in both directions includes equal infinities and
        // signed zero. Neither order holds for NaN.
        let le = self.b.call("le", &[lhs, rhs]);
        let ge = self.b.call("ge", &[lhs, rhs]);
        let mut equal = self.b.call("land", &[le, ge]);
        if matches!(op, Tok::EqEq | Tok::BangEq) {
            // Four machine epsilons relative to magnitude correspond to
            // four to eight ULPs. The floor retains subnormal resolution.
            let a = self.b.call("abs", &[lhs]);
            let b = self.b.call("abs", &[rhs]);
            let scale = self.b.call("max", &[a, b]);
            let min = self.b.lit_real(f64::MIN_POSITIVE);
            let scale = self.b.call("max", &[min, scale]);
            let eps = self.b.lit_real(4.0 * f64::EPSILON);
            let tol = self.b.call("mul", &[eps, scale]);
            let delta = self.b.call("sub", &[lhs, rhs]);
            let distance = self.b.call("abs", &[delta]);
            let close = self.b.call("le", &[distance, tol]);
            let finite = self.b.call("isfinite", &[scale]);
            let close = self.b.call("land", &[finite, close]);
            equal = self.b.call("lor", &[equal, close]);
        }
        Ok(if matches!(op, Tok::BangEq | Tok::BangEqEq) {
            self.b.call("lnot", &[equal])
        } else {
            equal
        })
    }

    // cmp = add ( ('<'|'<='|'>'|'>=') add )?   — NON-associative: chaining
    // like `a < b < c` is almost always a modeling error (the C reading
    // compares the boolean `a < b` to a real) and has no faithful FlatPPL
    // lowering, so it is rejected outright.
    fn parse_cmp(&mut self) -> Result<NodeId> {
        let lhs = self.parse_add()?;
        let op = match self.peek() {
            Some(Tok::Lt) => "lt",
            Some(Tok::Le) => "le",
            Some(Tok::Gt) => "gt",
            Some(Tok::Ge) => "ge",
            _ => return Ok(lhs),
        };
        self.advance();
        let rhs = self.parse_add()?;
        if matches!(
            self.peek(),
            Some(Tok::Lt) | Some(Tok::Le) | Some(Tok::Gt) | Some(Tok::Ge)
        ) {
            return Err(Error::Unsupported(
                "expression parser: chained comparison (a < b < c) is not \
                 well-formed — split into `a < b && b < c`"
                    .into(),
            ));
        }
        Ok(self.b.call(op, &[lhs, rhs]))
    }

    // add_expr = mul_expr ( ('+' | '-') mul_expr )*
    fn parse_add(&mut self) -> Result<NodeId> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.peek() {
                Some(Tok::Plus) => {
                    self.advance();
                    let rhs = self.parse_mul()?;
                    lhs = self.b.call("add", &[lhs, rhs]);
                }
                Some(Tok::Minus) => {
                    self.advance();
                    let rhs = self.parse_mul()?;
                    lhs = self.b.call("sub", &[lhs, rhs]);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    // mul_expr = unary ( ('*' | '/') unary )*
    fn parse_mul(&mut self) -> Result<NodeId> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(Tok::Star) => {
                    self.advance();
                    let rhs = self.parse_unary()?;
                    lhs = self.b.call("mul", &[lhs, rhs]);
                }
                Some(Tok::Slash) => {
                    self.advance();
                    let rhs = self.parse_unary()?;
                    lhs = self.b.call("divide", &[lhs, rhs]);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    // unary = '-' unary | '!' unary | pow_expr
    fn parse_unary(&mut self) -> Result<NodeId> {
        match self.peek() {
            Some(Tok::Minus) => {
                self.advance();
                let operand = self.parse_unary()?;
                Ok(self.b.call("neg", &[operand]))
            }
            Some(Tok::Bang) => {
                self.advance();
                let operand = self.parse_unary()?;
                Ok(self.b.call("lnot", &[operand]))
            }
            _ => self.parse_pow(),
        }
    }

    // pow_expr = atom ('^' unary)*   — right-assoc via recursion
    fn parse_pow(&mut self) -> Result<NodeId> {
        let base = self.parse_atom()?;
        if matches!(self.peek(), Some(Tok::Caret)) {
            self.advance();
            // right-associative: exponent parsed as unary (allows `a^-b`)
            let exp = self.parse_unary()?;
            Ok(self.b.call("pow", &[base, exp]))
        } else {
            Ok(base)
        }
    }

    // atom = NUMBER | '(' expr ')' | IDENT | IDENT '(' args... ')'
    fn parse_atom(&mut self) -> Result<NodeId> {
        match self.peek() {
            Some(Tok::Int(v)) => {
                let v = *v;
                self.advance();
                Ok(self.b.lit_int(v))
            }
            Some(Tok::Num(_)) => {
                let v = self.next_num().expect("peeked Num");
                Ok(self.b.lit_real(v))
            }
            Some(Tok::LParen) => {
                self.advance();
                let inner = self.parse_expr()?;
                match self.peek() {
                    Some(Tok::RParen) => {
                        self.advance();
                    }
                    _ => {
                        return Err(Error::Unsupported(
                            "expression parser: missing `)` after sub-expression".into(),
                        ));
                    }
                }
                Ok(inner)
            }
            Some(Tok::Ident(_)) => {
                let name = self.next_ident().expect("peeked Ident");
                // Check for function call: IDENT '('
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.advance(); // consume '('
                    self.parse_call(&name)
                } else {
                    // Variable reference or constant
                    Ok(self.ident_node(&name))
                }
            }
            Some(t) => {
                let msg = format!(
                    "expression parser: unexpected token `{}` at start of atom",
                    token_repr(t)
                );
                Err(Error::Unsupported(msg))
            }
            None => Err(Error::Unsupported(
                "expression parser: unexpected end of input".into(),
            )),
        }
    }

    /// Map an identifier to a FlatPPL node.
    /// Constants `PI` and `EULER` are inlined as real literals; `TRUE`/`FALSE`
    /// (and their case variants) are inlined as boolean literals.
    /// All other identifiers become `self_ref` nodes.
    fn ident_node(&mut self, name: &str) -> NodeId {
        if self.v03 && !matches!(name, "PI" | "EULER" | "TRUE" | "FALSE") {
            return self.b.self_ref(name);
        }
        match name {
            "PI" | "Pi" | "pi" => self.b.lit_real(std::f64::consts::PI),
            "EULER" | "Euler" => self.b.lit_real(std::f64::consts::E),
            "TRUE" | "True" | "true" => self.b.lit_bool(true),
            "FALSE" | "False" | "false" => self.b.lit_bool(false),
            other => self.b.self_ref(other),
        }
    }

    /// Parse a function call `name(arg, ...)` where the opening `(` is already consumed.
    fn parse_call(&mut self, name: &str) -> Result<NodeId> {
        // Collect arguments
        let mut args = Vec::new();
        if !matches!(self.peek(), Some(Tok::RParen)) {
            args.push(self.parse_expr()?);
            while matches!(self.peek(), Some(Tok::Comma)) {
                self.advance();
                args.push(self.parse_expr()?);
            }
        }
        match self.peek() {
            Some(Tok::RParen) => {
                self.advance();
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "expression parser: missing `)` after arguments to `{name}`"
                )));
            }
        }

        // Map to FlatPPL builtins
        let flatppl_name = match name {
            "floor" | "ceil" if self.v03 && args.len() == 1 => name,
            "ifelse" if self.v03 && args.len() == 3 => name,
            // 1-argument math functions
            "exp" | "log" | "sqrt" | "abs" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" => {
                if args.len() != 1 {
                    return Err(Error::Unsupported(format!(
                        "expression parser: `{name}` expects 1 argument, got {}",
                        args.len()
                    )));
                }
                name
            }
            // 2-argument functions
            "min" | "max" | "pow" => {
                if args.len() != 2 {
                    return Err(Error::Unsupported(format!(
                        "expression parser: `{name}` expects 2 arguments, got {}",
                        args.len()
                    )));
                }
                name
            }
            "erf" | "erfc" if !self.v03 || name == "erf" => {
                if args.len() != 1 {
                    return Err(Error::Unsupported(format!(
                        "expression parser: `{name}` expects 1 argument, got {}",
                        args.len()
                    )));
                }
                // special-functions module member: alias `specfun`.
                return Ok(self.b.module_user_call("specfun", name, &args));
            }
            other => {
                return Err(Error::Unsupported(format!(
                    "expression parser: unknown function `{other}`"
                )));
            }
        };

        Ok(self.b.call(flatppl_name, &args))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use flatppl_convert::Builder;
    use flatppl_core::Module;
    use flatppl_syntax::{Syntax, parse, print_with};

    fn parsed_text(src: &str) -> String {
        let mut m = Module::new();
        let node = {
            let mut b = Builder::new(&mut m);
            parse_expr_inline(&mut b, src).expect("parse_expr_inline failed")
        };
        {
            let mut b = Builder::new(&mut m);
            b.bind("result", node);
        }
        print_with(&m, Syntax::Minimal)
    }

    fn parsed_fn_text(src: &str, obs: &str) -> String {
        let mut m = Module::new();
        let node = {
            let mut b = Builder::new(&mut m);
            parse_expr_as_fn(&mut b, src, obs).expect("parse_expr_as_fn failed")
        };
        {
            let mut b = Builder::new(&mut m);
            if let Some(parameters) = node.parameters {
                b.bind("parameters", parameters);
            }
            b.bind("result", node.function);
        }
        print_with(&m, Syntax::Minimal)
    }

    #[test]
    fn linear_expr_structure() {
        // "mu + sigma * x" → add(mu, mul(sigma, x))
        let text = parsed_text("mu + sigma * x");
        eprintln!("linear_expr: {text}");
        assert!(text.contains("mu"), "got: {text}");
        assert!(text.contains("sigma"), "got: {text}");
        assert!(text.contains("x"), "got: {text}");
        // round-trip parse
        let rt = parse(&text);
        assert!(rt.is_ok(), "round-trip failed: {:?}\n{text}", rt.err());
    }

    #[test]
    fn gaussian_exponent_structure() {
        // "exp(-0.5*((x-mu)/sigma)^2)"
        let text = parsed_text("exp(-0.5*((x-mu)/sigma)^2)");
        eprintln!("gaussian_exponent: {text}");
        assert!(text.contains("exp"), "missing exp, got: {text}");
        assert!(text.contains("mu"), "missing mu, got: {text}");
        assert!(text.contains("sigma"), "missing sigma, got: {text}");
        assert!(text.contains("0.5"), "missing 0.5, got: {text}");
        let rt = parse(&text);
        assert!(rt.is_ok(), "round-trip failed: {:?}\n{text}", rt.err());
    }

    #[test]
    fn pi_inlined_as_real() {
        let text = parsed_text("PI * x");
        eprintln!("pi_inline: {text}");
        // PI must NOT appear as an identifier — it is inlined as a literal
        assert!(!text.contains("PI"), "PI should be inlined, got: {text}");
        assert!(
            text.contains("3.14") || text.contains("3.1415"),
            "expected π literal, got: {text}"
        );
        let rt = parse(&text);
        assert!(rt.is_ok(), "round-trip failed: {:?}\n{text}", rt.err());
    }

    #[test]
    fn euler_inlined_as_real() {
        let text = parsed_text("EULER ^ x");
        eprintln!("euler_inline: {text}");
        assert!(
            !text.contains("EULER"),
            "EULER should be inlined, got: {text}"
        );
        let rt = parse(&text);
        assert!(rt.is_ok(), "round-trip failed: {:?}\n{text}", rt.err());
    }

    // HS3 §3.1 boolean literals lower to FlatPPL booleans, never free params.
    #[test]
    fn boolean_literals_lower() {
        let text = parsed_text("TRUE");
        assert!(text.contains("result = true"), "got:\n{text}");
        let text = parsed_text("FALSE");
        assert!(text.contains("result = false"), "got:\n{text}");
    }

    #[test]
    fn boolean_literals_are_not_free_identifiers() {
        assert!(free_identifiers("TRUE + x").iter().all(|s| s != "TRUE"));
        assert!(free_identifiers("FALSE").is_empty());
        // All accepted spellings, mirroring the PI/Pi/pi precedent.
        for s in ["TRUE", "True", "true", "FALSE", "False", "false"] {
            assert!(
                free_identifiers(s).is_empty(),
                "`{s}` must not be a free identifier"
            );
        }
    }

    #[test]
    fn as_fn_produces_lambda() {
        // parse_expr_as_fn wraps in x -> <body>
        let text = parsed_fn_text("mu + sigma * x", "x");
        eprintln!("as_fn: {text}");
        // Lambda form should contain `x ->` or be printed as a functionof
        assert!(
            text.contains("x ->") || text.contains("functionof"),
            "missing lambda, got: {text}"
        );
        // x should NOT appear as a free self-ref (it's the lambda param)
        // mu and sigma are supplied in the explicit parameter tuple.
        assert!(text.contains("mu"), "missing mu, got: {text}");
        assert!(text.contains("sigma"), "missing sigma, got: {text}");
        let rt = parse(&text);
        assert!(rt.is_ok(), "round-trip failed: {:?}\n{text}", rt.err());
    }

    #[test]
    fn normalize_weighted_lebesgue_roundtrips() {
        // Full pattern: normalize(weighted(<fn>, Lebesgue(reals)))
        let mut m = Module::new();
        let fn_node = {
            let mut b = Builder::new(&mut m);
            parse_expr_as_fn(&mut b, "exp(-0.5*((x-mu)/sigma)^2)", "x").unwrap()
        };
        {
            let mut b = Builder::new(&mut m);
            // Lebesgue(reals)
            let reals_sym = b.m.intern("reals");
            let reals_node = b.m.alloc(flatppl_core::node::Node::Const(reals_sym));
            let lebesgue = b.call("Lebesgue", &[reals_node]);
            let weighted = fn_node.apply_weight(&mut b, "weighted", lebesgue);
            let norm = b.call("normalize", &[weighted]);
            b.bind("gauss_density", norm);
        }
        let text = print_with(&m, Syntax::Minimal);
        eprintln!("normalize_weighted_lebesgue:\n{text}");
        assert!(text.contains("normalize"), "missing normalize, got: {text}");
        assert!(text.contains("weighted"), "missing weighted, got: {text}");
        assert!(text.contains("Lebesgue"), "missing Lebesgue, got: {text}");
        let rt = parse(&text);
        assert!(rt.is_ok(), "round-trip failed: {:?}\n{text}", rt.err());
    }

    #[test]
    fn unsupported_comparison_fails_loud() {
        let mut m = Module::new();
        let mut b = Builder::new(&mut m);
        let result = parse_expr_inline(&mut b, "x == 1");
        assert!(
            matches!(result, Err(Error::Unimplemented(_))),
            "expected Unimplemented error for `==`, got: {:?}",
            result
        );
    }

    #[test]
    fn free_identifiers_excludes_calls_and_constants() {
        // `sqrt`, `abs`, `sin` are calls (followed by `(`) — excluded.
        // `x`, `alpha` are value references — included, in first-occurrence order.
        // `PI` is an inlined constant — excluded.
        let ids = free_identifiers("(1 + 0.1 * abs(x) + sin(sqrt(abs(x * alpha + 0.1)))) / PI");
        assert_eq!(ids, vec!["x".to_string(), "alpha".to_string()]);
    }

    #[test]
    fn free_identifiers_dedups_preserving_order() {
        let ids = free_identifiers("mean2 + sqrt(mean2) - other");
        assert_eq!(ids, vec!["mean2".to_string(), "other".to_string()]);
    }

    #[test]
    fn free_identifiers_bad_expr_is_empty() {
        // Unterminated/garbage tokenization → no discovered identifiers (the real
        // failure surfaces when the expression is parsed).
        assert!(free_identifiers("@@@").is_empty());
    }

    // §07 lowerings: comparisons → lt/le/gt/ge, booleans → land/lor/lnot,
    // ternary → ifelse. Spec: docs 07-functions.md "Comparison functions",
    // "Logic and conditionals".
    #[test]
    fn comparison_operators_lower() {
        for (src, call) in [
            ("x < 1.0", "lt(x, 1"),
            ("x <= 1.0", "le(x, 1"),
            ("x > 1.0", "gt(x, 1"),
            ("x >= 1.0", "ge(x, 1"),
        ] {
            let text = parsed_text(src);
            assert!(
                text.contains(call),
                "`{src}` should contain `{call}`, got:\n{text}"
            );
        }
    }

    #[test]
    fn boolean_operators_lower() {
        let text = parsed_text("x < 1.0 && y > 2.0");
        assert!(text.contains("land(lt(x, 1"), "got:\n{text}");
        let text = parsed_text("x < 1.0 || y > 2.0");
        assert!(text.contains("lor(lt(x, 1"), "got:\n{text}");
        let text = parsed_text("!(x < 1.0)");
        assert!(text.contains("lnot(lt(x, 1"), "got:\n{text}");
    }

    #[test]
    fn ternary_lowers_to_ifelse_right_assoc() {
        let text = parsed_text("x > 0.0 ? 1.0 : x > -1.0 ? 2.0 : 3.0");
        // Right-associative: else-branch nests another ifelse.
        assert!(text.contains("ifelse(gt(x, 0"), "got:\n{text}");
        assert!(text.matches("ifelse(").count() == 2, "got:\n{text}");
    }

    #[test]
    fn precedence_and_binds_tighter_than_or() {
        // a || b && c  ≡  a || (b && c)
        let text = parsed_text("x > 0.0 || y > 0.0 && z > 0.0");
        assert!(text.contains("lor(gt(x, 0"), "got:\n{text}");
        assert!(text.contains("land(gt(y, 0"), "got:\n{text}");
    }

    #[test]
    fn comparison_is_non_associative() {
        let err = {
            let mut m = Module::new();
            let mut b = Builder::new(&mut m);
            parse_expr_inline(&mut b, "1.0 < x < 3.0").unwrap_err()
        };
        let msg = err.to_string();
        assert!(
            msg.contains("chained comparison"),
            "chained comparison must be rejected, got: {msg}"
        );
    }

    #[test]
    fn equality_operators_reject_with_spec_grounds() {
        for (src, op) in [
            ("x == 1.0", "=="),
            ("x != 1.0", "!="),
            ("x === 1.0", "==="),
            ("x !== 1.0", "!=="),
        ] {
            let err = {
                let mut m = Module::new();
                let mut b = Builder::new(&mut m);
                parse_expr_inline(&mut b, src).unwrap_err()
            };
            let msg = err.to_string();
            assert!(
                msg.starts_with("unimplemented HS3 construct:")
                    && msg.contains(op)
                    && msg.contains("discrete"),
                "`{src}`: expected prefixed spec-grounded rejection naming `{op}`, got: {msg}"
            );
        }
    }

    #[test]
    fn wrap_callback_binds_both_observables() {
        let mut m = flatppl_core::Module::new();
        {
            let mut b = Builder::new(&mut m);
            // body: logdensityof(Normal(mu = y, sigma = 1.0), x)  with x,y as self-refs
            let y = b.self_ref("y");
            let one = b.lit_real(1.0);
            let normal = b.call_kw("Normal", &[("mu", y), ("sigma", one)]);
            let x = b.self_ref("x");
            let body = b.call("logdensityof", &[normal, x]);
            let lam = super::wrap_callback(&mut b, body, &["x", "y"], false);
            assert!(lam.parameters.is_none());
            b.bind("w", lam.function);
        }
        let text = flatppl_syntax::print_with(&m, flatppl_syntax::Syntax::Minimal);
        // Minimal syntax prints the lambda as `functionof(<body>, x = _x_, y = _y_)`
        // (the `(x, y) ->` arrow is the canonical-printer sugar, not Minimal).
        assert!(text.contains("functionof("), "missing lambda: {text}");
        assert!(
            text.contains("x = _x_") && text.contains("y = _y_"),
            "both params not bound as locals: {text}"
        );
        // Body self-refs to x and y were rewritten to the lambda placeholders.
        assert!(
            text.contains("logdensityof(Normal(mu = _y_"),
            "body not rewritten to placeholders: {text}"
        );
    }
}
