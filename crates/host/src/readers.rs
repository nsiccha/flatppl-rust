//! Decode a `load_data` source by its extension (spec §07 `load_data`): JSON, CSV
//! and WSV, Arrow IPC, and Safetensors, each through its one reader in
//! `flatppl-data`. Decoding infers no FlatPPL shape. The declared value set
//! selects and checks the value ([`crate::data`]).

use flatppl_data::safetensors::{self, TensorValues};
use flatppl_data::{ColumnValues, Table};
use serde_json::value::RawValue;

/// A decoded source, before the declared value set selects from it.
#[derive(Clone, Debug)]
pub(crate) enum Datum<'a> {
    /// A missing cell: an empty delimited field, an Arrow null, a JSON null.
    Null,
    Bool(bool),
    Int(i64),
    Real(f64),
    /// A JSON number outside the compact integer representation or
    /// with a sign on zero. Keep the token until its domain is known.
    Number(&'a str),
    /// A binary32 (or narrower) value, kept at its source precision.
    Real32(f32),
    /// A delimited cell, parsed only once its scalar set is known.
    Text(String),
    List(Vec<Datum<'a>>),
    /// A list of scalars of one kind, unboxed: the [`Datum::List`] of
    /// those scalars without one enum per entry.
    Leaves(Leaves<'a>),
    /// A JSON object or a Safetensors record.
    Map(Vec<(String, Datum<'a>)>),
    /// Named columns of a delimited or Arrow table.
    Columns(Vec<(String, Datum<'a>)>),
    /// A Safetensors tensor: row-major leaves of a fixed shape.
    Tensor {
        shape: Vec<usize>,
        data: Leaves<'a>,
    },
    /// A column no value set can select, with the reason. It refuses only when
    /// selected.
    Unreadable(String),
}

/// Scalars of one kind; entry `i` reads as the scalar [`Datum`] of that kind.
#[derive(Clone, Debug)]
pub(crate) enum Leaves<'a> {
    Bool(Vec<bool>),
    Int(Vec<i64>),
    Real(Vec<f64>),
    /// Numeric JSON arrays borrow the original tokens. Selecting an integer
    /// after a decimal must never round the integer through a float.
    Number(Vec<&'a RawValue>),
    Real32(Vec<f32>),
}

impl<'a> Leaves<'a> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Leaves::Bool(v) => v.len(),
            Leaves::Int(v) => v.len(),
            Leaves::Real(v) => v.len(),
            Leaves::Number(v) => v.len(),
            Leaves::Real32(v) => v.len(),
        }
    }

    pub(crate) fn get(&self, i: usize) -> Option<Datum<'a>> {
        Some(match self {
            Leaves::Bool(v) => Datum::Bool(*v.get(i)?),
            Leaves::Int(v) => Datum::Int(*v.get(i)?),
            Leaves::Real(v) => Datum::Real(*v.get(i)?),
            Leaves::Number(v) => json_number(v.get(i)?.get()),
            Leaves::Real32(v) => Datum::Real32(*v.get(i)?),
        })
    }
}

impl<'a> Datum<'a> {
    /// The named entry of a record-like datum.
    pub(crate) fn field(&self, name: &str) -> Option<&Datum<'a>> {
        match self {
            Datum::Map(fields) | Datum::Columns(fields) => {
                fields.iter().find(|(n, _)| n == name).map(|(_, v)| v)
            }
            _ => None,
        }
    }
}

/// The formats §07 requires, by extension.
pub(crate) enum Format {
    Json,
    Csv,
    Wsv,
    Arrow,
    Safetensors,
}

/// The format of `source` from its extension, ignoring a URL query or fragment.
pub(crate) fn format(source: &str) -> Result<Format, String> {
    let path = source.split(['?', '#']).next().unwrap_or(source);
    let name = path.rsplit('/').next().unwrap_or(path);
    let extension = name
        .rsplit_once('.')
        .map(|(_, ext)| ext.to_ascii_lowercase())
        .unwrap_or_default();
    match extension.as_str() {
        "json" => Ok(Format::Json),
        "csv" => Ok(Format::Csv),
        "wsv" => Ok(Format::Wsv),
        "arrow" | "arrows" => Ok(Format::Arrow),
        "safetensors" => Ok(Format::Safetensors),
        _ => Err(format!(
            "unsupported file extension {}; §07 `load_data` reads `.json`, `.csv`, `.wsv`, \
             `.arrow`, `.arrows` and `.safetensors`",
            if extension.is_empty() {
                "(none)".to_owned()
            } else {
                format!("`.{extension}`")
            }
        )),
    }
}

/// Decode `bytes` in `format`.
pub(crate) fn decode(format: Format, bytes: &[u8]) -> Result<Datum<'_>, String> {
    match format {
        Format::Json => serde_json::from_slice(bytes)
            .and_then(|v| json_datum(v, 0))
            .map_err(|e| format!("JSON: {e}")),
        Format::Csv => flatppl_data::read_csv(bytes)
            .map(text_columns)
            .map_err(|e| e.0),
        Format::Wsv => flatppl_data::read_wsv(bytes)
            .map(text_columns)
            .map_err(|e| e.0),
        Format::Arrow => Table::from_arrow_ipc_values(bytes)
            .map(arrow_columns)
            .map_err(|e| e.0),
        Format::Safetensors => safetensors::read(bytes)
            .map(safetensors_entry)
            .map_err(|e| e.0),
    }
}

// Keep numeric tokens intact until selection. In particular JSON -0 must
// survive when the requested column holds reals.
fn json_datum(json: &RawValue, depth: usize) -> serde_json::Result<Datum<'_>> {
    use serde::de::Error;
    if depth >= 128 {
        return Err(serde_json::Error::custom("recursion limit exceeded"));
    }
    let text = json.get();
    Ok(match text.as_bytes()[0] {
        b'n' => Datum::Null,
        b't' | b'f' => Datum::Bool(text == "true"),
        b'"' => Datum::Unreadable(format!("JSON string {text} is not a number or a boolean")),
        b'[' => {
            let items = serde_json::from_str::<Vec<&RawValue>>(text)?;
            if !items.is_empty()
                && items
                    .iter()
                    .all(|v| matches!(v.get().as_bytes()[0], b'-' | b'0'..=b'9'))
            {
                Datum::Leaves(Leaves::Number(items))
            } else if !items.is_empty() && items.iter().all(|v| matches!(v.get(), "true" | "false"))
            {
                Datum::Leaves(Leaves::Bool(
                    items.iter().map(|v| v.get() == "true").collect(),
                ))
            } else {
                Datum::List(
                    items
                        .into_iter()
                        .map(|v| json_datum(v, depth + 1))
                        .collect::<Result<_, _>>()?,
                )
            }
        }
        b'{' => Datum::Map(
            serde_json::from_str::<std::collections::BTreeMap<String, &RawValue>>(text)?
                .into_iter()
                .map(|(k, v)| Ok((k, json_datum(v, depth + 1)?)))
                .collect::<serde_json::Result<_>>()?,
        ),
        _ => json_number(text),
    })
}

fn json_number(text: &str) -> Datum<'_> {
    if text != "-0"
        && let Ok(i) = text.parse()
    {
        Datum::Int(i)
    } else {
        Datum::Number(text)
    }
}

/// Columns of text cells from a delimited source. An empty cell is missing.
fn text_columns(table: flatppl_data::TextTable) -> Datum<'static> {
    Datum::Columns(
        table
            .names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let cells = table
                    .column(i)
                    .map(|cell| {
                        if cell.is_empty() {
                            Datum::Null
                        } else {
                            Datum::Text(cell.to_owned())
                        }
                    })
                    .collect();
                (name.clone(), Datum::List(cells))
            })
            .collect(),
    )
}

fn arrow_columns(table: Table) -> Datum<'static> {
    let mut columns: Vec<(String, Datum)> = table
        .columns
        .into_iter()
        .map(|column| {
            let flatppl_data::Column {
                name,
                values,
                valid,
            } = column;
            let valid = |i: usize| valid.as_ref().is_none_or(|v| v[i]);
            let cells = match values {
                ColumnValues::Real32(v) => Leaves::Real32(v),
                ColumnValues::Real64(v) => Leaves::Real(v),
                ColumnValues::Int(v) => Leaves::Int(v),
                ColumnValues::Bool(v) => Leaves::Bool(v),
                // Arrow is typed, and a string is not a number.
                ColumnValues::Factor { .. } => {
                    let reason = format!(
                        "column `{name}` holds Arrow strings, and `load_data` reads numbers and \
                         booleans"
                    );
                    return (name, Datum::Unreadable(reason));
                }
            };
            // A null cell is a missing value, which only a boxed list holds.
            if (0..cells.len()).all(valid) {
                return (name, Datum::Leaves(cells));
            }
            let cells = (0..cells.len())
                .map(|i| {
                    if valid(i) {
                        cells.get(i).expect("index below len")
                    } else {
                        Datum::Null
                    }
                })
                .collect();
            (name, Datum::List(cells))
        })
        .collect();
    columns.extend(
        table
            .unreadable
            .into_iter()
            .map(|(name, reason)| (name, Datum::Unreadable(reason))),
    );
    Datum::Columns(columns)
}

/// A Safetensors record tree, each tensor's leaves at their source kind.
fn safetensors_entry(entry: safetensors::Entry) -> Datum<'static> {
    match entry {
        safetensors::Entry::Record(fields) => Datum::Map(
            fields
                .into_iter()
                .map(|(name, entry)| (name, safetensors_entry(entry)))
                .collect(),
        ),
        safetensors::Entry::Tensor(tensor) => {
            let data = match tensor.values {
                TensorValues::Real32(v) => Leaves::Real32(v),
                TensorValues::Real64(v) => Leaves::Real(v),
                TensorValues::Int(v) => Leaves::Int(v),
                TensorValues::Bool(v) => Leaves::Bool(v),
            };
            Datum::Tensor {
                shape: tensor.shape,
                data,
            }
        }
    }
}
