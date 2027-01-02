//! Fixed assertions (spec §07 "Checked values"), validated before lowering.

use std::borrow::Cow;

use flatppl_core::{Module, Symbol};
use flatppl_infer::{ModuleBundle, Severity};

use crate::{Diagnostic, Dtype};

/// Validate the §07 assertions that `roots` reach (those of every binding when
/// `None`) and return the query without them. Call it before differentiation,
/// shape specialization or a rewrite can drop the last use of a checked value.
/// `source` is the name and text that locate an error, and `read` supplies the
/// bytes of a `load_data` source that a condition depends on.
///
/// A query without assertions comes back unchanged. Otherwise the result holds
/// the imports and the loaded data that the conditions needed.
pub fn validate_checks<'m>(
    module: &'m Module,
    bundle: &ModuleBundle,
    roots: Option<&[Symbol]>,
    dtype: Dtype,
    source: (&str, &str),
    read: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<Cow<'m, Module>, Diagnostic> {
    if !module.has_checks() && !bundle.modules().any(Module::has_checks) {
        return Ok(Cow::Borrowed(module));
    }
    let (name, text) = source;
    let fail = |stage, message: String| Diagnostic::new(stage, name, message);
    let retain = |query: &mut Module| {
        if let Some(roots) = roots {
            flatppl_core::graph::retain_reachable(query, roots);
        }
    };
    let mut query = module.clone();
    retain(&mut query);
    if bundle.modules().next().is_some() {
        query = flatppl_determinizer::graft_imports(&query, bundle)
            .map_err(|e| fail("determinize", e.reason))?
            .module;
        // Imported load_data declarations need their domains in this graph.
        let _ = flatppl_infer::infer(&mut query);
    }
    let mut conditions = flatppl_determinizer::extract_checks(&mut query)
        .map_err(|e| fail("determinize", e.reason).at(&query, Some(e.node), text))?;
    if conditions.is_empty() {
        return Ok(Cow::Borrowed(module));
    }
    crate::data::load_from(&mut query, Some(&mut conditions), dtype, read)
        .map_err(|e| fail("load_data", e.to_string()).at(&query, e.node, text))?;
    flatppl_infer::check_conditions(&mut query, &conditions)
        .map_err(|e| fail("infer", e.message).at(&query, e.node, text))?;
    retain(&mut query);
    if let Some(error) = flatppl_infer::infer(&mut query)
        .into_iter()
        .find(|e| e.severity == Severity::Error)
    {
        return Err(fail("infer", error.message).at(&query, error.node, text));
    }
    Ok(Cow::Owned(query))
}
