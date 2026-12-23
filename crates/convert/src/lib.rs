//! Ergonomic helpers for building flatppl_core IR.
mod logpdf;

pub use logpdf::exponentially_modified_normal_logpdf;

use flatppl_core::id::{NodeId, Symbol};
use flatppl_core::node::{
    Axis, Call, CallHead, Inputs, NamedArg, NamedKind, Node, Ref, RefNs, Scalar,
};
use flatppl_core::{Binding, Doc, Markup, Module};

/// Names a converted document may not bind. The first group is what the parser
/// refuses (spec §05 / its `check_binding_name`). The numeric constants `im`,
/// `pi` and `inf` are legal FlatPPL bindings (spec §04 "Name resolution": every
/// built-in is shadowable) but stay refused here: the converter emits the
/// built-in constant (`inf` bounds, `pi` in expressions), and HS3 / pyhf
/// expression text reads a bare `pi` as the constant, so a source parameter of
/// that name could not be told apart from it. The name allocator must never
/// hand any of these back.
const RESERVED: &[&str] = &[
    "true", "false", "in", "all", "only", "self", "base", "im", "pi", "inf",
];

/// Reserved top-level binding names: the determinization signature (spec §05
/// "Note on reserved words", §13).
const RESERVED_TOPLEVEL: &[&str] = &["inputs", "outputs"];

/// Whether `name` is a placeholder `_x_` (spec §05 "Note on holes and
/// placeholders"): legal inside `functionof`/`kernelof`, never a module binding.
/// Mirrors `flatppl_syntax`'s own `is_placeholder`, which is not public.
fn is_placeholder(name: &str) -> bool {
    let b = name.as_bytes();
    b.len() >= 3
        && b[0] == b'_'
        && b[b.len() - 1] == b'_'
        && b[1].is_ascii_alphabetic()
        && (b.len() == 3 || b[b.len() - 2].is_ascii_alphanumeric())
}

/// Reject a source-document name that cannot be a FlatPPL top-level binding.
///
/// Spec §05 grammar: `Name ::= (Letter | "_") (Letter | Digit | "_")*` with
/// `Letter ::= "a" .. "z" | "A" .. "Z"`, minus the reserved words, the
/// determinization signature names, and the placeholder form.
///
/// Native HS3 bindings retain their names. The pyhf reader maps unsupported
/// parameter names explicitly before this check. Generated intermediates and
/// metadata labels use `alloc_name`. `what` names the source block for the error.
pub fn check_binding_name(name: &str, what: &str) -> Result<(), String> {
    let bad = |why: &str| {
        Err(format!(
            "{what} name `{name}` {why}, so it cannot be a FlatPPL binding (spec §05 `Name`)"
        ))
    };
    let Some(first) = name.chars().next() else {
        return bad("is empty");
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return bad("does not start with a letter or `_`");
    }
    if let Some(c) = name
        .chars()
        .find(|c| !(c.is_ascii_alphanumeric() || *c == '_'))
    {
        return bad(&format!("contains `{c}`"));
    }
    if RESERVED.contains(&name) {
        return bad("is a reserved word");
    }
    if RESERVED_TOPLEVEL.contains(&name) {
        return bad("is reserved for the determinization signature");
    }
    if name == "_" {
        return bad("is the hole");
    }
    if is_placeholder(name) {
        return bad("is a placeholder");
    }
    Ok(())
}

/// Sanitize an arbitrary source string (a pyhf/HS3 channel, sample, or modifier
/// name) into a valid FlatPPL identifier: every character outside
/// `[A-Za-z0-9_]` becomes `_`, a leading digit is prefixed with `_`, and the
/// empty string becomes `_`. Distinct inputs may sanitize to the same identifier
/// (e.g. `a-b` and `a.b`); the allocator's dedup step resolves that.
pub fn sanitize_ident(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        out.push('_');
    }
    if out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, '_');
    }
    out
}

pub struct Builder<'m> {
    pub m: &'m mut Module,
}

impl<'m> Builder<'m> {
    pub fn new(m: &'m mut Module) -> Self {
        Builder { m }
    }

    pub fn sym(&mut self, s: &str) -> Symbol {
        self.m.intern(s)
    }

    pub fn lit_real(&mut self, v: f64) -> NodeId {
        self.m.alloc(Node::Lit(Scalar::Real(v)))
    }

    pub fn lit_int(&mut self, v: i64) -> NodeId {
        self.m.alloc(Node::Lit(Scalar::Int(v)))
    }

    pub fn lit_bool(&mut self, v: bool) -> NodeId {
        self.m.alloc(Node::Lit(Scalar::Bool(v)))
    }

    pub fn str_lit(&mut self, s: &str) -> NodeId {
        self.m.alloc(Node::Lit(Scalar::Str(s.into())))
    }

    pub fn self_ref(&mut self, name: &str) -> NodeId {
        let name = self.sym(name);
        self.m.alloc(Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }))
    }

    pub fn call(&mut self, head: &str, args: &[NodeId]) -> NodeId {
        let head = CallHead::bare(self.m, head);
        self.m.alloc(Node::Call(Call {
            head,
            args: args.to_vec().into(),
            named: Vec::new().into(),
            inputs: None,
        }))
    }

    pub fn call_kw(&mut self, head: &str, kw: &[(&str, NodeId)]) -> NodeId {
        let head = CallHead::bare(self.m, head);
        let named = kw
            .iter()
            .map(|(k, v)| NamedArg {
                kind: NamedKind::Kwarg,
                name: self.m.intern(k),
                value: *v,
            })
            .collect::<Vec<_>>();
        self.m.alloc(Node::Call(Call {
            head,
            args: Vec::new().into(),
            named: named.into(),
            inputs: None,
        }))
    }

    /// A call with `name = value` **field**-named arguments, e.g.
    /// `table(x = …, y = …)`, `cartprod(a = …, b = …)`, `record(p = …)`.
    /// Distinct from [`Builder::call_kw`], which emits function **kwargs**
    /// (`Normal(mu = …)`); the field form is the record/table/set-product
    /// constructor syntax (spec §03).
    pub fn call_fields(&mut self, head: &str, fields: &[(&str, NodeId)]) -> NodeId {
        let head = CallHead::bare(self.m, head);
        let named = fields
            .iter()
            .map(|(k, v)| NamedArg {
                kind: NamedKind::Field,
                name: self.m.intern(k),
                value: *v,
            })
            .collect::<Vec<_>>();
        self.m.alloc(Node::Call(Call {
            head,
            args: Vec::new().into(),
            named: named.into(),
            inputs: None,
        }))
    }

    /// Array literal `[a,b,...]`. Uses `vector` (the canonical FlatPPL builtin).
    pub fn array(&mut self, elems: &[NodeId]) -> NodeId {
        self.call("vector", elems)
    }

    /// Sum a matrix's rows while retaining its columns (spec §04 aggregate).
    pub fn column_sums(&mut self, matrix: NodeId) -> NodeId {
        self.matrix_reduction("sum", matrix, false)
    }

    /// Multiply each row's entries while retaining the rows (spec §04 aggregate).
    pub fn row_products(&mut self, matrix: NodeId) -> NodeId {
        self.matrix_reduction("prod", matrix, true)
    }

    /// `aggregate(reduction, [.row] or [.col], matrix[.row, .col])`.
    fn matrix_reduction(&mut self, reduction: &str, matrix: NodeId, keep_rows: bool) -> NodeId {
        let mut axis = |name: &str| {
            let name = self.sym(name);
            self.m.alloc(Node::Axis(Axis {
                name,
                variance: None,
            }))
        };
        let row = axis("row");
        let col = axis("col");
        let cell = self.call("get", &[matrix, row, col]);
        let outputs = self.array(&[if keep_rows { row } else { col }]);
        let reduction = self.call_head(reduction);
        self.call("aggregate", &[reduction, outputs, cell])
    }

    /// Stamp the module with `flatppl_compat = "<version>"` (spec §11: an ordinary
    /// string binding declaring the targeted FlatPPL language version). Call this
    /// **first** when building a generated module so it lands as the first binding.
    /// The version is [`flatppl_core::FLATPPL_COMPAT`], the ecosystem-wide pin.
    pub fn stamp_compat(&mut self) {
        let v = self.str_lit(flatppl_core::FLATPPL_COMPAT);
        self.bind("flatppl_compat", v);
    }

    pub fn bind(&mut self, name: &str, rhs: NodeId) {
        let name = self.sym(name);
        self.m.add_binding(Binding {
            name,
            rhs,
            doc: None,
            public: true,
            synthetic: false,
        });
    }

    /// Like [`Self::bind`] but attaches a Markdown doc-comment to the binding.
    ///
    /// Used for non-1:1 HS3 → FlatPPL lowerings so that the emitted FlatPPL
    /// carries a human-readable `% HS3 <type> → <what was emitted>` provenance
    /// note (spec §05 / §11 doc-comment syntax).
    pub fn bind_doc(&mut self, name: &str, rhs: NodeId, doc_lines: &[&str]) {
        let name = self.sym(name);
        let lines: Box<[Box<str>]> = doc_lines.iter().map(|s| Box::from(*s)).collect();
        self.m.add_binding(Binding {
            name,
            rhs,
            doc: Some(Doc {
                markup: Markup::Md,
                lines,
            }),
            public: true,
            synthetic: false,
        });
    }

    /// `name = elementof(<set_node>)`.
    pub fn bind_set(&mut self, name: &str, set: NodeId) {
        let eo = self.call("elementof", &[set]);
        self.bind(name, eo);
    }

    /// A built-in used as a value (head passed positionally, e.g. into broadcast).
    pub fn call_head(&mut self, name: &str) -> NodeId {
        let sym = self.sym(name);
        self.m.alloc(Node::Const(sym))
    }

    /// A module-qualified callable `alias.name` (e.g. `hepphys.ContinuedPoisson`) as a value.
    pub fn module_call(&mut self, alias: &str, name: &str) -> NodeId {
        let alias = self.sym(alias);
        let name = self.sym(name);
        self.m.alloc(Node::Ref(Ref {
            ns: RefNs::Module(alias),
            name,
        }))
    }

    /// A module-member application `alias.name(args...)` — emits `CallHead::User` over a
    /// module ref, which prints as `alias.name(arg0, arg1, ...)` and round-trips correctly.
    pub fn module_user_call(&mut self, alias: &str, name: &str, args: &[NodeId]) -> NodeId {
        let callee = self.module_call(alias, name);
        self.m.alloc(Node::Call(Call {
            head: CallHead::User(callee),
            args: args.to_vec().into(),
            named: Vec::new().into(),
            inputs: None,
        }))
    }

    /// A clash-free binding name derived from `desired`: sanitize it to a valid
    /// identifier, then — if that name is already a module binding (params,
    /// `flatppl_compat`, `hepphys`, an earlier intermediate) or a reserved word —
    /// append `_2`, `_3`, … until free. Guarantees a unique, valid name for any
    /// input, so generated intermediate names never collide regardless of how the
    /// source document is written. The check is against the live module, so it
    /// works across the several `Builder`s the HS3 path creates (each new binding
    /// is registered immediately, so the next call sees it).
    pub fn alloc_name(&mut self, desired: &str) -> String {
        let base = sanitize_ident(desired);
        let mut cand = base.clone();
        let mut i = 2u32;
        loop {
            let reserved = RESERVED.contains(&cand.as_str())
                || RESERVED_TOPLEVEL.contains(&cand.as_str())
                || cand == "_"
                || is_placeholder(&cand);
            let sym = self.m.intern(&cand);
            if !reserved && self.m.binding_by_name(sym).is_none() {
                return cand;
            }
            cand = format!("{base}_{i}");
            i += 1;
        }
    }

    /// Like [`Self::bind_unique_doc`] with no doc-comment.
    pub fn bind_unique(&mut self, desired: &str, rhs: NodeId) -> String {
        let name = self.alloc_name(desired);
        self.bind(&name, rhs);
        name
    }

    /// [`Self::alloc_name`] + [`Self::bind_doc`]: bind `rhs` under a clash-free name derived
    /// from `desired`, with a one-line `%` doc-comment (spec §05). Returns the
    /// clash-free name actually used (for `self_ref`s to it).
    pub fn bind_unique_doc(&mut self, desired: &str, rhs: NodeId, doc: &str) -> String {
        let name = self.alloc_name(desired);
        self.bind_doc(&name, rhs, &[doc]);
        name
    }

    /// A bare reification `functionof(<body>)` with auto-inferred inputs
    /// (`%autoinputs`). Wraps a parameter-dependent measure into a kernel so it
    /// can feed `likelihoodof` (spec §06: `likelihoodof` takes a kernel, not a
    /// measure). The input list is left for inference's auto-trace to fill — the
    /// converter deliberately imposes no parameter order (a pyhf workspace has no
    /// canonical one).
    pub fn functionof(&mut self, body: NodeId) -> NodeId {
        self.m.alloc(Node::Call(Call {
            head: CallHead::Builtin(flatppl_core::BuiltinId::Functionof),
            args: vec![body].into(),
            named: Vec::new().into(),
            inputs: Some(Inputs::Auto),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flatppl_syntax::{Syntax, print_with};

    #[test]
    fn builds_normal_call() {
        let mut m = flatppl_core::Module::new();
        {
            let mut b = Builder::new(&mut m);
            let mu = b.self_ref("mu_param");
            let sigma = b.self_ref("sigma_param");
            let normal = b.call_kw("Normal", &[("mu", mu), ("sigma", sigma)]);
            b.bind("mass", normal);
        }
        let text = print_with(&m, Syntax::Minimal);
        assert!(text.contains("Normal"), "got: {text}");
        assert!(text.contains("mu_param"), "got: {text}");
    }

    #[test]
    fn sanitize_handles_illegal_chars_and_leading_digit() {
        assert_eq!(sanitize_ident("a-b.c"), "a_b_c");
        assert_eq!(sanitize_ident("2bins"), "_2bins");
        assert_eq!(sanitize_ident(""), "_");
        assert_eq!(sanitize_ident("ok_name"), "ok_name");
    }

    #[test]
    fn alloc_name_dedups_and_avoids_reserved() {
        let mut m = flatppl_core::Module::new();
        let mut b = Builder::new(&mut m);
        // A colliding desired name gets a `_2`, `_3`, … suffix.
        let a = b.lit_real(1.0);
        assert_eq!(b.bind_unique_doc("expected", a, "d"), "expected");
        let c = b.lit_real(2.0);
        assert_eq!(b.bind_unique_doc("expected", c, "d"), "expected_2");
        let d = b.lit_real(3.0);
        assert_eq!(b.bind_unique_doc("expected", d, "d"), "expected_3");
        // Reserved words are never handed back.
        let e = b.lit_real(4.0);
        assert_eq!(b.bind_unique_doc("self", e, "d"), "self_2");
    }

    #[test]
    fn functionof_wraps_body_as_reification() {
        let mut m = flatppl_core::Module::new();
        {
            let mut b = Builder::new(&mut m);
            let mu = b.lit_real(0.0);
            let sigma = b.lit_real(1.0);
            let normal = b.call_kw("Normal", &[("mu", mu), ("sigma", sigma)]);
            let k = b.functionof(normal);
            b.bind("k", k);
        }
        let text = print_with(&m, Syntax::Minimal);
        assert!(text.contains("functionof"), "got: {text}");
        assert!(text.contains("Normal"), "got: {text}");
    }
}
