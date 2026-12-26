//! FlatPIR JSON (the `.flatpir.json` encoding).
//!
//! A *syntactic* transducer between the canonical S-expression representation
//! and JSON — it carries no FlatPIR semantics of its own. All semantics
//! (the `%meta` type grammar, atom classification, `%autoinputs` side-table
//! projection, canonical float formatting) stay in [`reader`](crate::reader) /
//! [`writer`](crate::writer); the JSON layer leans on them via the text bridge:
//!
//! ```text
//! to_json   :  Module --writer::write--> text --parse_top--> Sexpr --enc--> JSON
//! from_json :  JSON --emit--> canonical text --reader::read--> Module
//! ```
//!
//! Shape: structural kinds (`%module`/`%bind`/`%ref`/`%meta`/`%doc`/
//! `%kwarg`/`%field`/`%assign`/axes, reified input lists) are tagged objects;
//! calls are arrays `[head, …elements]`; atoms are explicit literal wrappers
//! (`{int}`/`{real}`/`{str}`/`{bool}`/`{const}`/`{hole}`).

use serde::{
    Deserialize,
    de::{MapAccess, SeqAccess, Visitor},
};
use serde_json::{Map, Value, json, value::RawValue};

use crate::error::{Error, Result};
use crate::reader::classify_number;
use crate::sexpr::{self, Sexpr, SexprKind};
use crate::writer::quote_string;
use flatppl_core::{Module, Scalar};

// ===========================================================================
// Encode:  Module -> canonical text -> Sexpr -> JSON
// ===========================================================================

/// Encode a [`Module`] as a JSON value. Magnitudes that a [`Value`] cannot
/// represent exactly use strings inside their numeric wrappers. Use [`write_json`]
/// for FlatPIR files, which always use unquoted numbers.
///
/// Precondition: the `Module` must be writable as valid FlatPIR (true for any
/// module produced by [`read`](crate::read)). Symbol/const names containing
/// whitespace or any of `()";` are out of contract; on such a module this
/// panics. Use [`try_to_json`] to handle that case as an error instead.
pub fn to_json(module: &Module) -> Value {
    try_to_json(module)
        .expect("to_json: module is not writable as valid FlatPIR (see precondition)")
}

/// Fallible [`to_json`] with the same string fallback for exact magnitudes.
/// Use [`write_json`] for files. Returns an error instead of panicking
/// if the module is not writable as valid FlatPIR — a symbol or const name
/// containing whitespace or `()";`, which the canonical text cannot represent,
/// or annotations that render past a reader resource guard.
pub fn try_to_json(module: &Module) -> Result<Value> {
    let (_, forms) = crate::writer::write_verified(module)?;
    let form = forms
        .first()
        .ok_or_else(|| Error::new("writer produced no top-level form"))?;
    Ok(enc_module(form))
}

/// The head symbol of a list form, if it has one.
fn list_head(form: &Sexpr) -> Option<&str> {
    form.as_list()
        .and_then(|items| items.first())
        .and_then(Sexpr::as_atom)
}

/// The unescaped text of a string-literal node (caller guarantees the kind).
fn str_text(form: &Sexpr) -> &str {
    match &form.kind {
        SexprKind::Str(s) => s,
        _ => unreachable!("expected a string literal"),
    }
}

fn enc_module(form: &Sexpr) -> Value {
    let items = form.as_list().expect("%module is a list");
    let mut public: Vec<Value> = Vec::new();
    let mut binds: Vec<Value> = Vec::new();
    for elem in &items[1..] {
        let inner = elem.as_list().expect("module element is a list");
        match inner.first().and_then(Sexpr::as_atom) {
            Some("%public") => {
                public = inner[1..]
                    .iter()
                    .map(|n| json!(n.as_atom().expect("public name is a symbol")))
                    .collect();
            }
            Some("%bind") => binds.push(enc_bind(inner)),
            _ => {}
        }
    }
    json!({ "%module": { "public": public, "binds": binds } })
}

fn enc_bind(items: &[Sexpr]) -> Value {
    let name = items[1].as_atom().expect("bind name is a symbol");
    let mut rest = &items[2..];
    let mut doc: Option<Value> = None;
    if let Some(last) = rest.last()
        && list_head(last) == Some("%doc")
    {
        doc = Some(enc_doc(last));
        rest = &rest[..rest.len() - 1];
    }
    let mut obj = Map::new();
    obj.insert("name".into(), json!(name));
    obj.insert("expr".into(), enc(&rest[0]));
    if let Some(d) = doc {
        obj.insert("doc".into(), d);
    }
    Value::Object(obj)
}

fn enc_doc(form: &Sexpr) -> Value {
    let items = form.as_list().expect("%doc is a list");
    let lines: Vec<Value> = items[2..].iter().map(|l| json!(str_text(l))).collect();
    json!({ "tag": items[1].as_atom().expect("doc tag is a symbol"), "lines": lines })
}

/// Encode one expression node.
fn enc(form: &Sexpr) -> Value {
    match &form.kind {
        SexprKind::Str(s) => json!({ "str": s }),
        SexprKind::Atom(a) => enc_atom(a),
        SexprKind::List(items) => enc_list(items),
    }
}

fn enc_atom(a: &str) -> Value {
    match a {
        "true" => json!({ "bool": true }),
        "false" => json!({ "bool": false }),
        "_" => json!({ "hole": true }),
        // A dynamic dimension. Encoded as a dedicated tagged atom (not `{const}`
        // / not a bare head) so it is unambiguous in any position, including as
        // the first element of an `%array` shape list (§10.3).
        "%dynamic" => json!({ "%dynamic": true }),
        _ => match classify_number(a) {
            Some(Scalar::Int(n)) => json!({ "int": n }),
            Some(Scalar::Real(r)) => {
                // Shortest decimal renderers may break ties differently.
                let number = json!(r);
                if classify_number(&number.to_string()) == Some(Scalar::Real(r)) {
                    json!({"real":number})
                } else {
                    json!({"real":a})
                }
            }
            Some(Scalar::BigInt(text)) => match text.parse::<u64>() {
                Ok(n) => json!({"int": n}),
                Err(_) => json!({"int":text}),
            },
            Some(Scalar::Decimal(text)) => json!({"real":text}),
            _ => json!({ "const": a }),
        },
    }
}

/// The head of a list, if it is a *symbol* (not a numeric/boolean literal). A
/// list with a symbol head is a call or structural form; a list whose first
/// element is a literal or sub-list is a bare parenthesised list (e.g. the
/// `(<dim>…)` shape inside an `%array` type).
fn symbol_head(items: &[Sexpr]) -> Option<&str> {
    let h = items.first()?.as_atom()?;
    // `true`/`false`/numbers/`%dynamic` are atom *values*, never call heads — a
    // list led by one (e.g. an `%array` shape `(%dynamic 3)`) is headless.
    if h == "true" || h == "false" || h == "%dynamic" || classify_number(h).is_some() {
        return None;
    }
    Some(h)
}

fn enc_list(items: &[Sexpr]) -> Value {
    let Some(head) = symbol_head(items) else {
        // Headless list (no symbol head): encode every element, no leading head.
        return Value::Array(items.iter().map(enc).collect());
    };
    match head {
        "%ref" => json!({ "%ref": {
            "ns": items[1].as_atom().expect("ref ns"),
            "name": items[2].as_atom().expect("ref name"),
        }}),
        "%axis" | "%uaxis" | "%laxis" => {
            json!({ head: items[1].as_atom().expect("axis name") })
        }
        "%kwarg" | "%field" | "%assign" => json!({ head: {
            "name": items[1].as_atom().expect("named-entry name"),
            "value": enc(&items[2]),
        }}),
        "%meta" => json!({ "%meta": enc_meta(items) }),
        "%call" => {
            let mut arr = vec![json!("%call"), enc(&items[1])];
            arr.extend(items[2..].iter().map(enc));
            Value::Array(arr)
        }
        "functionof" | "kernelof" => enc_reified(head, items),
        "jvp" | "vjp" => {
            let mut result = enc_reified(
                head,
                &[
                    items[0].clone(),
                    items[1].clone(),
                    items[3].clone(),
                    items[4].clone(),
                ],
            );
            result
                .as_array_mut()
                .expect("boundary call")
                .insert(2, enc(&items[2]));
            result
        }
        _ => {
            let mut arr = vec![json!(head)];
            arr.extend(items[1..].iter().map(enc));
            Value::Array(arr)
        }
    }
}

fn enc_meta(items: &[Sexpr]) -> Value {
    // (%meta (<type> <phase> <valueset>) <expr>) — a transparent wrapper around
    // any expression (spec §11). The triple is grouped; the wrapped expr follows.
    let triple = items[1].as_list().expect("%meta triple is a list");
    json!({
        "type": enc(&triple[0]),
        "phase": triple[1].as_atom().expect("phase is a symbol"),
        "valueset": enc(&triple[2]),
        "expr": enc(&items[2]),
    })
}

fn enc_reified(head: &str, items: &[Sexpr]) -> Value {
    // (functionof <output> <origin> <inputs|%deferred>) — any `%meta` wraps the
    // whole form externally, so it never appears as a leading operand here.
    let mut arr = vec![json!(head)];
    let rest = &items[1..];
    arr.push(enc(&rest[0])); // output
    let origin = rest[1].as_atom().expect("reification origin tag");
    let list = match rest[2].as_atom() {
        Some(tag) => json!(tag), // "%deferred"
        None => {
            // each entry is a 2-list  (<name> (%ref …))
            let entries: Vec<Value> = rest[2]
                .as_list()
                .expect("input list")
                .iter()
                .map(|e| {
                    let pair = e.as_list().expect("input entry is a pair");
                    json!([pair[0].as_atom().expect("input name"), enc(&pair[1])])
                })
                .collect();
            Value::Array(entries)
        }
    };
    arr.push(json!({ "%inputs": { "origin": origin, "list": list } }));
    Value::Array(arr)
}

// ===========================================================================
// Decode:  JSON -> canonical text -> reader::read -> Module
// ===========================================================================

/// Write compact FlatPIR JSON without limiting numeric atoms to binary64 or i64.
pub fn write_json(module: &Module) -> Result<String> {
    use serde::ser::{Serialize, SerializeMap, Serializer};

    struct Wire<'a>(&'a Value);
    impl Serialize for Wire<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
            match self.0 {
                Value::Object(obj) => {
                    let mut map = serializer.serialize_map(Some(obj.len()))?;
                    for (key, value) in obj {
                        if matches!(key.as_str(), "int" | "real")
                            && let Value::String(number) = value
                        {
                            let raw: &RawValue =
                                serde_json::from_str(number).map_err(serde::ser::Error::custom)?;
                            map.serialize_entry(key, raw)?;
                        } else {
                            map.serialize_entry(key, &Wire(value))?;
                        }
                    }
                    map.end()
                }
                Value::Array(items) => serializer.collect_seq(items.iter().map(Wire)),
                other => other.serialize(serializer),
            }
        }
    }
    serde_json::to_string(&Wire(&try_to_json(module)?)).map_err(|e| Error::new(e.to_string()))
}

// Only the int/real wrappers contain JSON numbers. Read those tokens raw,
// without changing how serde_json decodes numbers for other workspace users.
struct Json(Value);
impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Node;
        impl<'de> Visitor<'de> for Node {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a FlatPIR JSON value")
            }
            fn visit_bool<E>(self, b: bool) -> std::result::Result<Json, E> {
                Ok(Json(b.into()))
            }
            fn visit_str<E>(self, s: &str) -> std::result::Result<Json, E> {
                Ok(Json(s.into()))
            }
            fn visit_unit<E>(self) -> std::result::Result<Json, E> {
                Ok(Json(Value::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Json, A::Error> {
                let mut values = Vec::new();
                while let Some(Json(value)) = seq.next_element()? {
                    values.push(value);
                }
                Ok(Json(Value::Array(values)))
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Json, A::Error> {
                let mut fields = Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    let value = if matches!(key.as_str(), "int" | "real") {
                        let raw = map.next_value::<&RawValue>()?.get();
                        if !raw.as_bytes()[0].is_ascii_digit() {
                            return Err(serde::de::Error::custom(format!(
                                "`{key}` requires an unsigned JSON number"
                            )));
                        }
                        Value::String(raw.into())
                    } else {
                        map.next_value::<Json>()?.0
                    };
                    fields.insert(key, value);
                }
                Ok(Json(Value::Object(fields)))
            }
        }
        d.deserialize_any(Node)
    }
}

/// Decode the in-memory representation produced by [`to_json`]. Use [`read_json`]
/// for files to avoid rounding numbers when constructing a [`Value`].
pub fn from_json(value: &Value) -> Result<Module> {
    let text = emit_module(value)?;
    crate::read(&text)
}

/// JSON nesting [`read_json`] parses. The encoding spends at most two JSON
/// levels on one FlatPIR list and a few more on the module wrappers, so this
/// admits every module the s-expression reader admits.
const MAX_JSON_NESTING: usize = 2 * flatppl_core::DEFAULT_MAX_DEPTH + 8;

/// Read FlatPIR JSON text. Nesting is bounded in FlatPIR levels, as for the
/// s-expression reader, rather than by the JSON parser's own fixed limit.
pub fn read_json(text: &str) -> Result<Module> {
    check_nesting(text)?;
    let mut parser = serde_json::Deserializer::from_str(text);
    // The scan above bounds the recursion the parser would otherwise bound.
    parser.disable_recursion_limit();
    let Json(value) = Json::deserialize(&mut parser)
        .and_then(|value| parser.end().map(|()| value))
        .map_err(|e| Error::new(format!("invalid `.flatpir.json`: {e}")))?;
    from_json(&value)
}

fn check_nesting(text: &str) -> Result<()> {
    let (mut depth, mut in_string, mut escaped) = (0usize, false, false);
    for byte in text.bytes() {
        if in_string {
            match byte {
                _ if escaped => escaped = false,
                b'\\' => escaped = true,
                b'"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'[' | b'{' => {
                depth += 1;
                if depth > MAX_JSON_NESTING {
                    return Err(Error::new(
                        flatppl_core::TooDeep {
                            construct: "JSON".to_string(),
                            limit: MAX_JSON_NESTING,
                        }
                        .to_string(),
                    ));
                }
            }
            b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    Ok(())
}

fn obj<'a>(v: &'a Value, ctx: &str) -> Result<&'a Map<String, Value>> {
    v.as_object()
        .ok_or_else(|| Error::new(format!("expected a JSON object for {ctx}")))
}

fn get<'a>(o: &'a Map<String, Value>, key: &str, ctx: &str) -> Result<&'a Value> {
    o.get(key)
        .ok_or_else(|| Error::new(format!("missing `{key}` in {ctx}")))
}

fn as_str<'a>(v: &'a Value, ctx: &str) -> Result<&'a str> {
    v.as_str()
        .ok_or_else(|| Error::new(format!("expected a string for {ctx}")))
}

/// A decoded string bound for a *bare atom* position in the canonical text.
///
/// `emit_*` builds text that [`reader::read`](crate::reader::read) re-parses, so
/// a decoded name holding a delimiter would become syntax: §11 "Naming
/// convention" gives FlatPIR only `%`-prefixed structural keywords and bare
/// built-in / user-defined names, so a name is one atom or it is not a name.
fn atom_str<'a>(v: &'a Value, ctx: &str) -> Result<&'a str> {
    let s = as_str(v, ctx)?;
    if !sexpr::is_atom_text(s) {
        return Err(Error::new(format!(
            "{ctx} is not a single FlatPIR atom: {s:?}"
        )));
    }
    Ok(s)
}

fn emit_module(value: &Value) -> Result<String> {
    let root = obj(value, "the top-level form")?;
    let m = obj(get(root, "%module", "the top-level form")?, "%module")?;
    let mut out = String::from("(%module");

    let publics = get(m, "public", "%module")?
        .as_array()
        .ok_or_else(|| Error::new("`public` must be an array"))?;
    // Always emit the public form, even when empty: a hand-authored empty
    // `public` array must decode to a module with no public bindings, not fall
    // through to the reader's name-convention fallback.
    out.push_str("\n  (%public");
    for p in publics {
        out.push(' ');
        out.push_str(atom_str(p, "a public name")?);
    }
    out.push(')');

    for b in get(m, "binds", "%module")?
        .as_array()
        .ok_or_else(|| Error::new("`binds` must be an array"))?
    {
        out.push_str("\n\n  ");
        out.push_str(&emit_bind(b)?);
    }
    out.push(')');
    Ok(out)
}

fn emit_bind(value: &Value) -> Result<String> {
    let b = obj(value, "a binding")?;
    let name = atom_str(get(b, "name", "a binding")?, "a binding name")?;
    let expr = emit(get(b, "expr", "a binding")?, 0)?;
    let mut s = format!("(%bind {name} {expr}");
    if let Some(doc) = b.get("doc") {
        s.push(' ');
        s.push_str(&emit_doc(doc)?);
    }
    s.push(')');
    Ok(s)
}

fn emit_doc(value: &Value) -> Result<String> {
    let d = obj(value, "a doc form")?;
    let tag = atom_str(get(d, "tag", "a doc form")?, "a doc tag")?;
    let mut parts = vec![format!("%doc {tag}")];
    for line in get(d, "lines", "a doc form")?
        .as_array()
        .ok_or_else(|| Error::new("doc `lines` must be an array"))?
    {
        parts.push(quote_string(as_str(line, "a doc line")?));
    }
    Ok(format!("({})", parts.join(" ")))
}

/// Maximum JSON expression nesting `from_json` will follow. Past this, decoding
/// returns `Err` rather than recursing until the native stack overflows (which
/// would abort the process, uncatchably). Generous for any real FlatPIR program.
///
/// This was a local constant that happened to equal the shared default. It is
/// now the shared one, so every reader in the workspace refuses at the same
/// depth and the number is derived in one place
/// (`flatppl_core::depth::DEFAULT_MAX_DEPTH`).
const MAX_DEPTH: usize = flatppl_core::DEFAULT_MAX_DEPTH;

/// Emit one expression. The result may be more than one space-separated token
/// (the reified `%inputs` element expands to `<origin> <list>`); callers always
/// join emitted pieces with spaces, so that is fine. `depth` bounds recursion on
/// adversarial input (see [`MAX_DEPTH`]).
fn emit(value: &Value, depth: usize) -> Result<String> {
    if depth > MAX_DEPTH {
        return Err(Error::new(
            flatppl_core::TooDeep {
                construct: "JSON expression".to_string(),
                limit: MAX_DEPTH,
            }
            .to_string(),
        ));
    }
    match value {
        Value::Array(arr) => emit_call(arr, depth),
        Value::Object(o) => emit_obj(o, depth),
        _ => Err(Error::new(format!("not a FlatPIR expression: {value}"))),
    }
}

fn emit_obj(o: &Map<String, Value>, depth: usize) -> Result<String> {
    // A node object is a single tagged expression; extra keys would otherwise
    // be silently dropped, whether they are known tags or misspellings.
    if o.len() > 1 {
        return Err(Error::new(
            "ambiguous node object: expected exactly one discriminator key",
        ));
    }
    for key in ["int", "real"] {
        if let Some(value) = o.get(key) {
            let mut text = match value {
                Value::Number(n) => n.to_string(),
                Value::String(s)
                    if s.as_bytes().first().is_some_and(u8::is_ascii_digit)
                        && serde_json::from_str::<&RawValue>(s).is_ok() =>
                {
                    s.clone()
                }
                _ => return Err(Error::new(format!("`{key}` must be a number"))),
            };
            let decimal = text.contains(['.', 'e', 'E']);
            if key == "int" && decimal {
                return Err(Error::new("`int` must be an integer"));
            }
            if key == "real" && !decimal {
                text.push_str(".0");
            }
            return Ok(text);
        }
    }
    if let Some(v) = o.get("bool") {
        return Ok(if v
            .as_bool()
            .ok_or_else(|| Error::new("`bool` must be a boolean"))?
        {
            "true"
        } else {
            "false"
        }
        .to_string());
    }
    if let Some(v) = o.get("str") {
        return Ok(quote_string(as_str(v, "a string literal")?));
    }
    if let Some(v) = o.get("const") {
        let s = atom_str(v, "a const symbol")?;
        // A const that would re-classify on re-read (hole/bool/number) is not
        // representable as a bare atom: reject rather than silently mutate it.
        if s == "_" || s == "true" || s == "false" || classify_number(s).is_some() {
            return Err(Error::new(format!(
                "const symbol is not representable as a bare atom: {s}"
            )));
        }
        return Ok(s.to_string());
    }
    for (tag, atom) in [("hole", "_"), ("%dynamic", "%dynamic")] {
        if let Some(value) = o.get(tag) {
            if value != &Value::Bool(true) {
                return Err(Error::new(format!("`{tag}` must be true")));
            }
            return Ok(atom.to_string());
        }
    }
    if let Some(v) = o.get("%ref") {
        let r = obj(v, "a %ref")?;
        return Ok(format!(
            "(%ref {} {})",
            atom_str(get(r, "ns", "a %ref")?, "ref ns")?,
            atom_str(get(r, "name", "a %ref")?, "ref name")?
        ));
    }
    for ax in ["%axis", "%uaxis", "%laxis"] {
        if let Some(v) = o.get(ax) {
            return Ok(format!("({ax} {})", atom_str(v, "an axis name")?));
        }
    }
    for nk in ["%kwarg", "%field", "%assign"] {
        if let Some(v) = o.get(nk) {
            let e = obj(v, nk)?;
            return Ok(format!(
                "({nk} {} {})",
                atom_str(get(e, "name", nk)?, "a named-entry name")?,
                emit(get(e, "value", nk)?, depth + 1)?
            ));
        }
    }
    if let Some(v) = o.get("%meta") {
        return emit_meta(obj(v, "%meta")?, depth);
    }
    if let Some(v) = o.get("%inputs") {
        return emit_inputs(obj(v, "%inputs")?, depth);
    }
    Err(Error::new("unrecognized JSON node object"))
}

fn emit_meta(m: &Map<String, Value>, depth: usize) -> Result<String> {
    Ok(format!(
        "(%meta ({} {} {}) {})",
        emit(get(m, "type", "%meta")?, depth + 1)?,
        atom_str(get(m, "phase", "%meta")?, "a phase")?,
        emit(get(m, "valueset", "%meta")?, depth + 1)?,
        emit(get(m, "expr", "%meta")?, depth + 1)?
    ))
}

fn emit_inputs(i: &Map<String, Value>, depth: usize) -> Result<String> {
    let origin = atom_str(get(i, "origin", "%inputs")?, "an origin tag")?;
    let list = get(i, "list", "%inputs")?;
    let list_text = match list {
        Value::String(tag) => tag.clone(), // "%deferred"
        Value::Array(entries) => {
            // SPEC §9: a reified input list MUST NOT be empty (callables cannot
            // be nullary). Enforce it here rather than deferring to the reader.
            if entries.is_empty() {
                return Err(Error::new(
                    "a reified input list cannot be empty (callables cannot be nullary)",
                ));
            }
            let mut parts = Vec::with_capacity(entries.len());
            for e in entries {
                let pair = e
                    .as_array()
                    .ok_or_else(|| Error::new("an input entry must be a [name, ref] pair"))?;
                if pair.len() != 2 {
                    return Err(Error::new("an input entry must be a [name, ref] pair"));
                }
                // SPEC §9: each entry is `[name, ref]` where `ref` is a `{"%ref"}`.
                if !matches!(pair[1].as_object(), Some(o) if o.contains_key("%ref")) {
                    return Err(Error::new("an input entry's ref must be a %ref object"));
                }
                parts.push(format!(
                    "({} {})",
                    atom_str(&pair[0], "an input name")?,
                    emit(&pair[1], depth + 1)?
                ));
            }
            format!("({})", parts.join(" "))
        }
        _ => return Err(Error::new("`%inputs.list` must be a string or array")),
    };
    Ok(format!("{origin} {list_text}"))
}

fn emit_call(arr: &[Value], depth: usize) -> Result<String> {
    if arr.is_empty() {
        return Err(Error::new("a call array cannot be empty"));
    }
    let mut parts: Vec<String> = Vec::with_capacity(arr.len());
    let elements = match arr[0].as_str() {
        // A string first element is the call/structural head.
        Some(_) => {
            parts.push(atom_str(&arr[0], "a call head")?.to_string());
            &arr[1..]
        }
        // A non-string first element means a headless, bare parenthesised list
        // (e.g. an `%array` shape `(<dim>…)`): every element is a value.
        None => arr,
    };
    // The %inputs element (reified callables) expands in place to two tokens;
    // every other element emits as a single expression. emit() returns the
    // already-space-joined text either way.
    for elem in elements {
        parts.push(emit(elem, depth + 1)?);
    }
    Ok(format!("({})", parts.join(" ")))
}
