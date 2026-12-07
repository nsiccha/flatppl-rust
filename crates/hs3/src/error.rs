//! Converter error type.
use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    /// Malformed or schema-invalid JSON.
    Json(serde_json::Error),
    /// Conformance violations in an HS3 document, with JSON Pointer locations.
    Validation(Vec<crate::Diagnostic>),
    /// A distribution `type` with no mapping.
    UnknownDistType(String),
    /// A histfactory modifier `type` with no mapping.
    UnknownModifier(String),
    /// A string reference that names no parameter/function/distribution.
    UnresolvedRef(String),
    /// A construct outside this importer's supported subset.
    Unsupported(String),
    /// A valid HS3 construct the importer does not lower YET (distinct from
    /// `Unsupported`, which marks invalid/ill-defined documents). The display
    /// prefix `unimplemented HS3 construct: ` is a stable marker the
    /// conversion testsuite matches to classify a clean SKIP.
    Unimplemented(String),
    /// Same-named modifiers declare incompatible constraint types.
    IncompatibleConstraint { parameter: String },
    /// No observation data found for the named channel.
    NoObservation(String),
    /// The built module failed to print-then-reparse cleanly: the importer
    /// produced surface text that `flatppl_syntax` cannot parse back. Carries
    /// the parser's error message.
    RoundTrip(String),
    /// An error of the pyhf / HistFactory lowering, which a native HS3
    /// `histfactory_dist` shares. Displays as the wrapped error.
    Pyhf(flatppl_pyhf::Error),
}

impl From<flatppl_pyhf::Error> for Error {
    fn from(e: flatppl_pyhf::Error) -> Self {
        Error::Pyhf(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Json(e) => write!(f, "invalid HS3 JSON: {e}"),
            Error::Validation(issues) => {
                let plural = if issues.len() == 1 { "" } else { "s" };
                write!(f, "HS3 check found {} violation{plural}", issues.len())?;
                for issue in issues {
                    write!(f, "\n  {issue}")?;
                }
                Ok(())
            }
            Error::UnknownDistType(t) => write!(f, "unsupported HS3 distribution type: {t}"),
            Error::UnknownModifier(t) => write!(f, "unsupported histfactory modifier: {t}"),
            Error::UnresolvedRef(n) => write!(f, "unresolved reference: {n}"),
            Error::Unsupported(w) => write!(f, "unsupported HS3 construct: {w}"),
            Error::Unimplemented(w) => write!(f, "unimplemented HS3 construct: {w}"),
            Error::IncompatibleConstraint { parameter } => {
                write!(
                    f,
                    "modifier `{parameter}` used with incompatible constraint types"
                )
            }
            Error::NoObservation(ch) => {
                write!(f, "no observation data for channel `{ch}`")
            }
            Error::RoundTrip(msg) => {
                write!(f, "imported module failed to re-parse: {msg}")
            }
            Error::Pyhf(e) => fmt::Display::fmt(e, f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Json(e) => Some(e),
            Error::Pyhf(e) => std::error::Error::source(e),
            _ => None,
        }
    }
}

/// A binding name the module can hold, else [`Error::Unsupported`].
pub(crate) fn check_binding_name(name: &str, what: &str) -> Result<()> {
    flatppl_convert::check_binding_name(name, what).map_err(Error::Unsupported)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn json_error_wraps() {
        let e: Error = serde_json::from_str::<serde_json::Value>("{")
            .unwrap_err()
            .into();
        assert!(matches!(e, Error::Json(_)));
    }
}
