//! Host-side data loading (spec §07 `load_data`). The declared domain determines
//! shape and selection; [`crate::readers`] decodes the source by its extension.

use std::collections::{HashMap, HashSet};

use flatppl_core::decimal::parts;
use flatppl_core::{
    CallHead, Dim, Module, Node, NodeId, RefNs, Scalar, ScalarType, Symbol, Type, ValueSet,
};

use crate::compiler::resolve_ref;
use crate::constants::ArrayData;
use crate::readers::{Datum, Leaves, decode, format};
use crate::{Constant, Dtype};

/// A `load_data` source that cannot be loaded, localized to its call when the
/// call is known.
#[derive(Debug)]
pub struct DataError {
    /// The `load_data` call, in the module passed to [`load_fixed_data`].
    pub node: Option<NodeId>,
    /// The source as the call names it, after path resolution.
    pub source: Option<String>,
    pub message: String,
}

impl std::fmt::Display for DataError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.source {
            Some(source) => write!(f, "load_data({source:?}): {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl From<String> for DataError {
    fn from(message: String) -> Self {
        DataError {
            node: None,
            source: None,
            message,
        }
    }
}

impl From<&str> for DataError {
    fn from(message: &str) -> Self {
        message.to_owned().into()
    }
}

/// Resolve data source names before a module is grafted into its importer.
/// The caller supplies the declaring file's path and bundle policy; no data is read.
pub fn resolve_data_sources(
    module: &mut Module,
    mut resolve: impl FnMut(&str) -> Result<String, String>,
) -> Result<(), String> {
    rewrite(module, &mut |module, node| {
        if !builtin(module, node, "load_data") {
            return Ok(None);
        }
        let Node::Call(mut call) = module.node(node).clone() else {
            unreachable!()
        };
        let source = call.args.first().copied().or_else(|| {
            call.named
                .iter()
                .find(|arg| module.resolve(arg.name) == "source")
                .map(|arg| arg.value)
        });
        let Some(source) = source else {
            return Ok(None);
        };
        let Node::Lit(Scalar::Str(source)) = module.node(resolve_ref(module, source)) else {
            return Ok(None);
        };
        let resolved = resolve(source)?;
        let value = module.alloc(Node::Lit(Scalar::Str(resolved.into())));
        if let Some(first) = call.args.first_mut() {
            *first = value;
        } else if let Some(arg) = call
            .named
            .iter_mut()
            .find(|arg| module.resolve(arg.name) == "source")
        {
            arg.value = value;
        }
        Ok(Some(module.alloc(Node::Call(call))))
    })
}

/// Bake reached, unpromoted `load_data` values into a determinized module.
/// Scalars, arrays, records and tables are read from JSON, CSV, WSV, Arrow IPC
/// and Safetensors sources (§07). `read` retains the caller's file-access/cache
/// policy. Runtime inputs are never read.
pub fn load_fixed_data(
    module: &mut Module,
    read: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(), DataError> {
    load_fixed_data_for_dtype(module, Dtype::F64, read)
}

/// Load selected data and check its domain at the requested execution precision.
pub fn load_fixed_data_for_dtype(
    module: &mut Module,
    dtype: Dtype,
    read: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(), DataError> {
    load_from(module, None, dtype, read)
}

/// When checking assertions before lowering, read only their dependencies
/// and share those same literals with the query that uses the checked values.
pub(crate) fn load_from(
    module: &mut Module,
    conditions: Option<&mut [NodeId]>,
    dtype: Dtype,
    mut read: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<(), DataError> {
    let inputs = flatppl_core::query::promoted_input_names(module);
    let mut pending = conditions
        .as_deref()
        .map(<[_]>::to_vec)
        .or_else(|| binding(module, "outputs").map(|node| vec![node]))
        .unwrap_or_else(|| {
            module
                .bindings()
                .filter(|(_, b)| !inputs.contains(&b.name))
                .map(|(_, b)| b.rhs)
                .collect()
        });
    let mut seen = HashSet::new();
    let mut replacements = HashMap::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        if let Node::Ref(reference) = module.node(node) {
            if reference.ns == RefNs::SelfMod
                && !inputs.contains(&reference.name)
                && let Some(binding) = module.binding_by_name(reference.name)
            {
                pending.push(module.binding(binding).rhs);
            }
        } else if builtin(module, node, "load_data") {
            let Node::Call(call) = module.node(node) else {
                unreachable!()
            };
            let source = call
                .args
                .first()
                .copied()
                .or_else(|| {
                    call.named
                        .iter()
                        .find(|arg| module.resolve(arg.name) == "source")
                        .map(|arg| arg.value)
                })
                .ok_or("load_data requires a source")?;
            let Node::Lit(Scalar::Str(source)) = module.node(resolve_ref(module, source)) else {
                return Err("load_data requires a fixed source string".into());
            };
            let fail = |message: String| DataError {
                node: Some(node),
                source: Some(source.to_string()),
                message,
            };
            let format = format(source).map_err(fail)?;
            let bytes = read(source).map_err(fail)?;
            let datum = decode(format, &bytes).map_err(fail)?;
            let ty = module
                .type_of(node)
                .ok_or_else(|| fail("unresolved data type".into()))?;
            let set = module
                .valueset_of(node)
                .ok_or_else(|| fail("unresolved data domain".into()))?;
            let value = selected_value(module, &datum, ty, set)
                .map_err(fail)?
                .validated(module, node)
                .map_err(fail)?;
            if matches!(dtype, Dtype::F32) {
                let mut rounded = value.clone();
                round_to_f32(&mut rounded).map_err(fail)?;
                rounded
                    .validated(module, node)
                    .map_err(|e| fail(format!("Float32 conversion: {e}")))?;
            }
            let value = value.alloc(module)?;
            replacements.insert(node, value);
        } else {
            pending.extend(module.node(node).children());
        }
    }
    if !replacements.is_empty() {
        let query = conditions.is_none();
        rewrite_roots(module, conditions.unwrap_or_default(), &mut |_, node| {
            Ok(replacements.get(&node).copied())
        })?;
        // The assertion pass re-infers the query only after validation.
        if query
            && let Some(error) = flatppl_infer::infer(module)
                .into_iter()
                .find(|error| error.severity == flatppl_infer::Severity::Error)
        {
            return Err(error.message.into());
        }
    }
    Ok(())
}

fn round_to_f32(value: &mut Constant) -> Result<(), String> {
    fn rounded(x: f64) -> Result<f32, String> {
        let y = x as f32;
        if x.is_finite() && y.is_infinite() {
            return Err(format!("value {x} exceeds the Float32 range"));
        }
        Ok(y)
    }
    match value {
        Constant::Real(x) => *value = Constant::Real32(rounded(*x)?),
        Constant::Complex(x, y) => {
            *x = f64::from(rounded(*x)?);
            *y = f64::from(rounded(*y)?);
        }
        Constant::Array { data, .. } => match data {
            ArrayData::Real(xs) => {
                *data =
                    ArrayData::Real32(xs.iter().copied().map(rounded).collect::<Result<_, _>>()?);
            }
            ArrayData::Complex(xs) => {
                for (x, y) in std::sync::Arc::make_mut(xs) {
                    *x = f64::from(rounded(*x)?);
                    *y = f64::from(rounded(*y)?);
                }
            }
            ArrayData::Values(xs) => xs.iter_mut().try_for_each(round_to_f32)?,
            _ => {}
        },
        Constant::Table(fields) | Constant::Record(fields) => {
            for (_, field) in fields {
                round_to_f32(field)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn element_set(set: &ValueSet) -> &ValueSet {
    match set {
        ValueSet::CartPow(elem, _) => elem,
        ValueSet::StdSimplex(_) => &ValueSet::NonNegReals,
        _ => set,
    }
}

fn field_set(set: &ValueSet, name: Symbol) -> &ValueSet {
    if let ValueSet::RecordSet(fields) = set
        && let Some((_, field)) = fields.iter().find(|(key, _)| *key == name)
    {
        return field;
    }
    &ValueSet::Unknown
}

fn selected_value(
    module: &Module,
    datum: &Datum,
    ty: &Type,
    set: &ValueSet,
) -> Result<Constant, String> {
    if let Datum::Unreadable(reason) = datum {
        return Err(reason.clone());
    }
    match ty {
        Type::Scalar(scalar) => scalar_value(datum, *scalar, set),
        Type::Array { shape, elem } => {
            let dims = shape
                .iter()
                .map(|dim| match dim {
                    Dim::Static(n) => Ok(*n),
                    Dim::Dynamic => Err("load_data dimensions must be fixed".to_string()),
                })
                .collect::<Result<Vec<_>, _>>()?;
            // §07 lets a delimited or Arrow source with one column hold a vector.
            let datum = match datum {
                Datum::Columns(columns) if dims.len() == 1 && columns.len() == 1 => &columns[0].1,
                Datum::Columns(columns) if dims.len() == 1 => {
                    return Err(format!(
                        "a vector reads a source with exactly one column, and this one has {}",
                        columns.len()
                    ));
                }
                datum => datum,
            };
            let mut data = Entries::new(elem);
            match datum {
                Datum::Tensor {
                    shape,
                    data: leaves,
                } => tensor_prefix(module, shape, leaves, &dims, elem, &mut data)?,
                datum => array_prefix(module, datum, &dims, dims.len(), elem, set, &mut data)?,
            }
            Ok(Constant::Array {
                shape: dims,
                data: data.finish(),
            })
        }
        Type::Record(fields) => fields
            .iter()
            .map(|(name, ty)| {
                let domain = field_set(element_set(set), *name);
                let name = module.resolve(*name);
                let field = datum
                    .field(name)
                    .ok_or_else(|| format!("missing field `{name}`"))?;
                Ok((name.into(), selected_value(module, field, ty, domain)?))
            })
            .collect::<Result<_, _>>()
            .map(Constant::Record),
        Type::Table { columns, nrows } => {
            // §07 JSON: struct-of-arrays, or array-of-structs read row by row.
            let rows = match datum {
                Datum::List(rows) => Some(rows),
                _ => None,
            };
            columns
                .iter()
                .map(|(name, ty)| {
                    let domain = field_set(element_set(set), *name);
                    let name = module.resolve(*name);
                    let transposed;
                    let field = match rows {
                        Some(rows) => {
                            transposed = Datum::List(
                                rows.iter()
                                    .enumerate()
                                    .map(|(i, row)| {
                                        row.field(name).cloned().ok_or_else(|| {
                                            format!("row {} is missing field `{name}`", i + 1)
                                        })
                                    })
                                    .collect::<Result<_, _>>()?,
                            );
                            &transposed
                        }
                        None => datum
                            .field(name)
                            .ok_or_else(|| format!("missing column `{name}`"))?,
                    };
                    let column = Type::Array {
                        shape: vec![*nrows].into(),
                        elem: Box::new(ty.clone()),
                    };
                    Ok((
                        name.into(),
                        selected_value(
                            module,
                            field,
                            &column,
                            &ValueSet::CartPow(Box::new(domain.clone()), *nrows),
                        )?,
                    ))
                })
                .collect::<Result<_, _>>()
                .map(Constant::Table)
        }
        _ => Err("load_data needs a declared numeric scalar, array, record or table domain".into()),
    }
}

/// A scalar of `kind`. A typed source (Arrow, Safetensors, a JSON integer or
/// boolean) keeps its kind for the §03 inclusion check. An untyped one (a JSON
/// number with a fraction or exponent, a delimited cell) is decided by its value:
/// an integral value is an integer, and `true`/`false` read as 1 and 0 in a
/// numeric set.
fn scalar_value(datum: &Datum, kind: ScalarType, set: &ValueSet) -> Result<Constant, String> {
    match (datum, kind) {
        (Datum::Real(_) | Datum::Real32(_), ScalarType::Integer | ScalarType::Boolean) => {
            return Err("a real value where the declared set holds integers or booleans".into());
        }
        (Datum::Int(_), ScalarType::Boolean) => {
            return Err("an integer value where the declared set holds booleans".into());
        }
        _ => {}
    }
    match datum {
        Datum::Bool(b) => Ok(Constant::Bool(*b)),
        Datum::Int(i) => Ok(Constant::Integer(*i)),
        Datum::Real(x) => Ok(Constant::Real(*x)),
        Datum::Real32(x) => Ok(Constant::Real32(*x)),
        Datum::Number(x) => untyped_number(x, kind, set, || format!("value {x}")),
        Datum::Null => Err("a value is missing".into()),
        Datum::Tensor { shape, data } if shape.is_empty() => {
            scalar_value(&data.get(0).ok_or("expected a scalar")?, kind, set)
        }
        Datum::Text(cell) => {
            if cell.eq_ignore_ascii_case("true") || cell.eq_ignore_ascii_case("false") {
                return Ok(Constant::Bool(cell.eq_ignore_ascii_case("true")));
            }
            if kind == ScalarType::Boolean {
                return Err(format!("cell `{cell}` is not `true` or `false`"));
            }
            untyped_number(cell, kind, set, || format!("cell `{cell}`"))
        }
        _ => Err("expected a scalar".into()),
    }
}

fn untyped_number(
    text: &str,
    kind: ScalarType,
    set: &ValueSet,
    shown: impl FnOnce() -> String,
) -> Result<Constant, String> {
    if kind == ScalarType::Boolean {
        return Err(format!("{} is not a boolean", shown()));
    }
    let Some(x) = text.parse::<f64>().ok().filter(|x| !x.is_nan()) else {
        return Err(format!("{} is not a value of its declared set", shown()));
    };
    let magnitude = text.trim_start_matches(['+', '-']);
    let explicit_infinity =
        magnitude.eq_ignore_ascii_case("inf") || magnitude.eq_ignore_ascii_case("infinity");
    if kind == ScalarType::Integer {
        if explicit_infinity {
            return Err(format!("{} is not an integer", shown()));
        }
        if let Ok(i) = text.parse() {
            return Ok(Constant::Integer(i));
        }
        let (digits, places) = parts(text);
        if digits.is_empty() {
            return Ok(Constant::Integer(0));
        }
        let places = places.unwrap_or(if x == 0.0 { i64::MIN } else { i64::MAX });
        if places < digits.len() as i64 {
            return Err(format!("{} is not an integer", shown()));
        }
        if places <= 19 {
            let mut integer = if text.starts_with('-') {
                String::from("-")
            } else {
                String::new()
            };
            integer.push_str(&digits);
            integer.extend(std::iter::repeat_n('0', places as usize - digits.len()));
            if let Ok(i) = integer.parse() {
                return Ok(Constant::Integer(i));
            }
        }
        return Err(format!("integer {text} exceeds int64"));
    }
    if x.is_infinite() && !explicit_infinity {
        return Err(format!("{} exceeds the Float64 range", shown()));
    }
    // A correctly rounded value can cross a closed bound only by landing on it.
    if x == 0.0 && !parts(text).0.is_empty() {
        if x.is_sign_negative()
            && matches!(
                set,
                ValueSet::UnitInterval | ValueSet::NonNegReals | ValueSet::PosReals
            )
        {
            return Err(format!("{} is outside {set}", shown()));
        }
        if matches!(set, ValueSet::PosReals) {
            return Err(format!(
                "Float64 conversion of {} is outside {set}",
                shown()
            ));
        }
    }
    if x == 1.0 && matches!(set, ValueSet::UnitInterval) {
        let (digits, places) = parts(text);
        if places == Some(1) && digits.len() > 1 {
            return Err(format!("{} is outside {set}", shown()));
        }
    }
    Ok(Constant::Real(x))
}

/// Fill `data` from nested lists in row-major order. §07 lets a vector read its
/// first `n` entries; a multi-dimensional array must match its shape exactly.
fn array_prefix(
    module: &Module,
    datum: &Datum,
    shape: &[u32],
    rank: usize,
    elem: &Type,
    set: &ValueSet,
    data: &mut Entries,
) -> Result<(), String> {
    let Some((&n, rest)) = shape.split_first() else {
        data.push(selected_value(module, datum, elem, set)?);
        return Ok(());
    };
    let available = match datum {
        Datum::List(values) => values.len(),
        Datum::Leaves(values) => values.len(),
        Datum::Text(_) => {
            return Err(
                "a delimited cell holds one scalar, and §07 gives an array-valued column no \
                 CSV or WSV layout"
                    .into(),
            );
        }
        _ => return Err("expected an array".into()),
    };
    if available < n as usize {
        return Err(format!(
            "requested {n} entries but only {available} are available"
        ));
    }
    if rank > 1 && available != n as usize {
        return Err(format!(
            "an axis holds {available} entries, but the declared shape needs exactly {n}"
        ));
    }
    match datum {
        Datum::List(values) => {
            for value in &values[..n as usize] {
                array_prefix(module, value, rest, rank, elem, element_set(set), data)?;
            }
        }
        Datum::Leaves(values) => {
            for i in 0..n as usize {
                let value = values.get(i).expect("index below len");
                array_prefix(module, &value, rest, rank, elem, element_set(set), data)?;
            }
        }
        _ => unreachable!("checked above"),
    }
    Ok(())
}

/// A Safetensors tensor as the declared array: the shape must match, except that a
/// vector may read its first `n` entries (§07 "the first `n` entries").
fn tensor_prefix(
    module: &Module,
    shape: &[usize],
    leaves: &Leaves,
    dims: &[u32],
    elem: &Type,
    data: &mut Entries,
) -> Result<(), String> {
    let fits = shape.len() == dims.len()
        && shape
            .iter()
            .zip(dims)
            .enumerate()
            .all(|(axis, (&have, &want))| {
                have == want as usize || (dims.len() == 1 && axis == 0 && have >= want as usize)
            });
    if !fits {
        return Err(format!(
            "tensor shape {shape:?} does not match the declared shape {dims:?}"
        ));
    }
    let count = dims.iter().map(|&d| d as usize).product::<usize>();
    for i in 0..count {
        let leaf = leaves
            .get(i)
            .ok_or("the tensor holds fewer leaves than its shape")?;
        data.push(selected_value(module, &leaf, elem, &ValueSet::Unknown)?);
    }
    Ok(())
}

/// An array's entries as they are selected, in one buffer while they are
/// scalars of one kind. An entry takes the declared scalar kind as
/// [`Constant::normalized`] would give it later (an integer or boolean entry of
/// a real array is that real), so mixed spellings of one kind share the buffer.
enum Entries {
    Typed {
        kind: Option<ScalarType>,
        buffer: Option<Buffer>,
    },
    Values(Vec<Constant>),
}

enum Buffer {
    Bool(Vec<bool>),
    Integer(Vec<i64>),
    Real(Vec<f64>),
    Real32(Vec<f32>),
}

impl Entries {
    fn new(elem: &Type) -> Self {
        let kind = match elem {
            Type::Scalar(kind) => Some(*kind),
            _ => None,
        };
        Entries::Typed { kind, buffer: None }
    }

    fn push(&mut self, value: Constant) {
        let Entries::Typed { kind, buffer } = self else {
            let Entries::Values(values) = self else {
                unreachable!()
            };
            values.push(value);
            return;
        };
        let value = match (*kind, value) {
            (Some(ScalarType::Real), Constant::Integer(i)) => Constant::Real(i as f64),
            (Some(ScalarType::Real), Constant::Bool(b)) => Constant::Real(f64::from(b)),
            (Some(ScalarType::Integer), Constant::Bool(b)) => Constant::Integer(i64::from(b)),
            (_, value) => value,
        };
        let pushed = match (buffer.as_mut(), &value) {
            (None, Constant::Bool(b)) => {
                *buffer = Some(Buffer::Bool(vec![*b]));
                true
            }
            (None, Constant::Integer(i)) => {
                *buffer = Some(Buffer::Integer(vec![*i]));
                true
            }
            (None, Constant::Real(x)) => {
                *buffer = Some(Buffer::Real(vec![*x]));
                true
            }
            (None, Constant::Real32(x)) => {
                *buffer = Some(Buffer::Real32(vec![*x]));
                true
            }
            (Some(Buffer::Bool(v)), Constant::Bool(b)) => {
                v.push(*b);
                true
            }
            (Some(Buffer::Integer(v)), Constant::Integer(i)) => {
                v.push(*i);
                true
            }
            (Some(Buffer::Real(v)), Constant::Real(x)) => {
                v.push(*x);
                true
            }
            (Some(Buffer::Real32(v)), Constant::Real32(x)) => {
                v.push(*x);
                true
            }
            _ => false,
        };
        if !pushed {
            let mut values = std::mem::replace(self, Entries::Values(Vec::new()))
                .finish()
                .iter()
                .collect::<Vec<_>>();
            values.push(value);
            *self = Entries::Values(values);
        }
    }

    fn finish(self) -> ArrayData {
        match self {
            Entries::Typed { buffer: None, .. } => ArrayData::Values(Vec::new()),
            Entries::Typed {
                buffer: Some(buffer),
                ..
            } => match buffer {
                Buffer::Bool(v) => ArrayData::Bool(v.into()),
                Buffer::Integer(v) => ArrayData::Integer(v.into()),
                Buffer::Real(v) => ArrayData::Real(v.into()),
                Buffer::Real32(v) => ArrayData::Real32(v.into()),
            },
            Entries::Values(values) => values.into(),
        }
    }
}

fn binding(module: &Module, name: &str) -> Option<NodeId> {
    module
        .bindings()
        .find(|(_, binding)| module.resolve(binding.name) == name)
        .map(|(_, b)| b.rhs)
}

fn builtin(module: &Module, node: NodeId, name: &str) -> bool {
    matches!(module.node(node), Node::Call(call) if matches!(call.head, CallHead::Builtin(head) if module.resolve(head) == name))
}

pub(crate) fn rewrite(
    module: &mut Module,
    replace: &mut impl FnMut(&mut Module, NodeId) -> Result<Option<NodeId>, String>,
) -> Result<(), String> {
    rewrite_roots(module, &mut [], replace)
}

fn rewrite_roots(
    module: &mut Module,
    extra: &mut [NodeId],
    replace: &mut impl FnMut(&mut Module, NodeId) -> Result<Option<NodeId>, String>,
) -> Result<(), String> {
    fn visit(
        module: &mut Module,
        node: NodeId,
        replace: &mut impl FnMut(&mut Module, NodeId) -> Result<Option<NodeId>, String>,
        memo: &mut HashMap<NodeId, NodeId>,
    ) -> Result<NodeId, String> {
        if let Some(&mapped) = memo.get(&node) {
            return Ok(mapped);
        }
        let mapped = if let Some(mapped) = replace(module, node)? {
            mapped
        } else if let Node::Call(mut call) = module.node(node).clone() {
            if let CallHead::User(callee) = &mut call.head {
                *callee = visit(module, *callee, replace, memo)?;
            }
            for arg in call.args.iter_mut() {
                *arg = visit(module, *arg, replace, memo)?;
            }
            for arg in call.named.iter_mut() {
                arg.value = visit(module, arg.value, replace, memo)?;
            }
            if module.node(node) == &Node::Call(call.clone()) {
                node
            } else {
                module.alloc(Node::Call(call))
            }
        } else {
            node
        };
        if mapped != node
            && let Some(span) = module.span_of(node)
        {
            module.set_span(mapped, span);
        }
        memo.insert(node, mapped);
        Ok(mapped)
    }
    let roots: Vec<_> = module
        .bindings()
        .map(|(id, binding)| (id, binding.rhs))
        .collect();
    let mut memo = HashMap::new();
    for (binding, node) in roots {
        let rhs = visit(module, node, replace, &mut memo)?;
        module.set_binding_rhs(binding, rhs);
    }
    for node in extra {
        *node = visit(module, *node, replace, &mut memo)?;
    }
    Ok(())
}
