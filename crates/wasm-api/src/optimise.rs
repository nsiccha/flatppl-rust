use std::collections::BTreeMap;

use flatppl_core::Module;
use flatppl_infer::{Level, ModuleBundle, Severity};
use flatppl_optimise::Profile;
use serde::Serialize;

use crate::derivatives::{Failure, Request, failure};

#[derive(Serialize)]
struct Rewrite {
    source: String,
    sources: BTreeMap<String, String>,
}

/// Apply the portable source-stage rewrites to a host-resolved model bundle.
/// Returns JSON `null` when the source is unchanged, or `{source,sources}`
/// with the root text and any changed imports at their original identities.
/// Source errors use the derivative API's `{error:{message,path,loc?}}` form.
pub fn optimise_source_str(input: &str) -> Result<String, String> {
    let request: Request =
        serde_json::from_str(input).map_err(|error| format!("request: {error}"))?;
    match optimise(&request) {
        Ok(response) => serde_json::to_string(&response).map_err(|error| error.to_string()),
        Err(error) => serde_json::to_string(&serde_json::json!({"error":error}))
            .map_err(|error| error.to_string()),
    }
}

fn optimise(request: &Request) -> Result<Option<Rewrite>, Failure> {
    let path = request.path.as_deref().unwrap_or("model.flatppl");
    let mut root = flatppl_syntax::parse(&request.source)
        .map_err(|error| failure(path, &request.source, error.span, error.message))?;
    // Keep source-level data paths. Rebasing is needed only for a grafted graph.
    let mut bundle = request.resolve_modules(&root, path)?;
    let source = rewrite(&mut root, &bundle, path, &request.source)?;
    let imports: BTreeMap<_, _> = bundle
        .module_entries()
        .map(|(path, module)| (path.to_string(), module.clone()))
        .collect();
    let mut sources = BTreeMap::new();
    for (path, mut module) in imports {
        bundle.set_root(path.clone());
        if let Some(rewritten) = rewrite(&mut module, &bundle, &path, &request.sources[&path])? {
            sources.insert(path, rewritten);
        }
    }
    Ok((source.is_some() || !sources.is_empty()).then(|| Rewrite {
        source: source.unwrap_or_else(|| request.source.clone()),
        sources,
    }))
}

fn rewrite(
    module: &mut Module,
    bundle: &ModuleBundle,
    path: &str,
    source: &str,
) -> Result<Option<String>, Failure> {
    if let Some(error) = flatppl_infer::infer_module(module, bundle, Level::Shape)
        .into_iter()
        .find(|diagnostic| diagnostic.severity == Severity::Error)
    {
        let span = error
            .node
            .and_then(|node| module.span_of(node))
            .map(|span| (span.start, span.end));
        return Err(failure(path, source, span, error.message));
    }
    let Some(rewritten) =
        flatppl_optimise::optimise_with_bundle(module, None, Profile::Portable, bundle)
    else {
        return Ok(None);
    };
    let (_, assignments) = flatppl_syntax::parse_with_assignment_spans(source)
        .map_err(|error| failure(path, source, error.span, error.message))?;
    let text = flatppl_syntax::print_source_rewrites(source, &assignments, module, &rewritten);
    Ok((text != source).then_some(text))
}
