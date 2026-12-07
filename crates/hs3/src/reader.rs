//! Select the native HS3 dialect before applying its schema.
use crate::{Diagnostic, Error, Result};
use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::fmt;

pub(crate) enum Version {
    Legacy,
    V03,
}

pub(crate) fn version(document: &Value) -> Result<Version> {
    let invalid = |message: String| {
        Error::Validation(vec![Diagnostic::error("/metadata/hs3_version", message)])
    };
    let v = document
        .pointer("/metadata/hs3_version")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("expected an HS3 version string".into()))?;
    let fields: Vec<_> = v.split('.').collect();
    if fields.iter().any(|s| {
        s.is_empty()
            || !s.bytes().all(|c| c.is_ascii_digit())
            || (s.len() > 1 && s.starts_with('0'))
    }) {
        return Err(invalid(format!("invalid metadata.hs3_version `{v}`")));
    }
    match fields.as_slice() {
        ["0", "3"] => Ok(Version::V03),
        ["0", "0" | "1" | "2"] | ["0", "0" | "1" | "2", _] => Ok(Version::Legacy),
        _ => Err(invalid(format!("unsupported HS3 version `{v}`"))),
    }
}

/// serde_json::Value normally keeps the last member when a name occurs twice.
pub(crate) fn parse(text: &str) -> Result<Value> {
    let mut reader = serde_json::Deserializer::from_str(text);
    let mut unique = Members {
        path: String::new(),
        issues: Vec::new(),
    };
    let value = (&mut unique).deserialize(&mut reader)?;
    reader.end()?;
    if unique.issues.is_empty() {
        Ok(value)
    } else {
        Err(Error::Validation(unique.issues))
    }
}

struct Members {
    path: String,
    issues: Vec<Diagnostic>,
}

impl<'de> DeserializeSeed<'de> for &mut Members {
    type Value = Value;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> std::result::Result<Value, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for &mut Members {
    type Value = Value;
    fn expecting(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str("a JSON value")
    }
    fn visit_unit<E>(self) -> std::result::Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_bool<E>(self, v: bool) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E>(self, v: i64) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E>(self, v: u64) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E: serde::de::Error>(self, v: f64) -> std::result::Result<Value, E> {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("HS3 numbers must be finite"))
    }
    fn visit_str<E>(self, v: &str) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_string<E>(self, v: String) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Value, A::Error> {
        let mut values = Vec::new();
        let parent = self.path.len();
        loop {
            use std::fmt::Write;
            write!(self.path, "/{}", values.len()).expect("writing to a String");
            let item = seq.next_element_seed(&mut *self)?;
            self.path.truncate(parent);
            match item {
                Some(v) => values.push(v),
                None => break,
            }
        }
        Ok(Value::Array(values))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Value, A::Error> {
        let mut values = Map::new();
        let parent = self.path.len();
        while let Some(key) = map.next_key::<String>()? {
            self.path.push('/');
            for c in key.chars() {
                match c {
                    '~' => self.path.push_str("~0"),
                    '/' => self.path.push_str("~1"),
                    v => self.path.push(v),
                }
            }
            let value = map.next_value_seed(&mut *self)?;
            if values.insert(key, value).is_some() {
                self.issues
                    .push(Diagnostic::error(&self.path, "duplicate JSON member"));
            }
            self.path.truncate(parent);
        }
        Ok(Value::Object(values))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reports_every_duplicate_with_its_json_pointer() {
        let err = parse(r#"{"a/b":[{"~x":1,"~x":2}],"a/b":3}"#).unwrap_err();
        let Error::Validation(d) = err else {
            panic!("expected diagnostics")
        };
        assert_eq!(
            d.iter().map(|d| d.path.as_str()).collect::<Vec<_>>(),
            ["/a~1b/0/~0x", "/a~1b"]
        );
    }

    #[test]
    fn versions_after_02_require_exactly_two_components() {
        for v in ["0.3.0", "0.03", "0.4", "0", "0.3x"] {
            assert!(version(&serde_json::json!({"metadata":{"hs3_version":v}})).is_err());
        }
        assert!(matches!(
            version(&serde_json::json!({"metadata":{"hs3_version":"0.2.9"}})),
            Ok(Version::Legacy)
        ));
    }
}
