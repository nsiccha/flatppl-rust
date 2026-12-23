//! Per-binding rendering: the module as a list of fragments (the viewer's
//! unit, contract §4 of `flatppl-dev/math-view-design.md`).
//!
//! [`render`] takes an already-parsed module — typed and phased if the caller
//! ran inference, bare otherwise — and produces one [`BindingRender`] per row
//! in source order. [`render_source`] is the host-facing convenience that
//! parses the primary module and a pre-resolved `{resolved path: text}`
//! bundle, runs inference, and renders; parse failures are errors, inference
//! failures are diagnostics on a module that still renders.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use flatppl_core::{CallHead, Doc, Idx, Module, Node, NodeId};
use flatppl_fileaccess::Location;
use flatppl_infer::{Level, ModuleBundle};

use crate::ast::Statement;
use crate::lower::{self, Kind, Row};
use crate::mathml;

/// The one-based bounds of an indexed equation or a literal data column.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "json", derive(serde::Serialize))]
pub struct IndexRange {
    pub count: u32,
    pub symbol: Option<String>,
    pub selected: Option<usize>,
}

/// One rendered row.
#[derive(Clone, Debug, PartialEq)]
pub struct BindingRender {
    /// The row's primary name (the first of `names`).
    pub name: String,
    /// Every binding the row binds — one, or a decomposition's targets.
    pub names: Vec<String>,
    pub kind: Kind,
    /// The statement as a `<math display="block">` fragment.
    pub mathml: String,
    /// The statement tree, for document assembly.
    pub statement: Statement,
    /// The other bindings the row refers to (its own `names` excluded), in
    /// order of appearance, left-hand side first.
    pub refs: Vec<String>,
    /// Source byte range of the binding's right-hand side, when known.
    pub loc: Option<(u32, u32)>,
    pub annotation: Option<String>,
    pub range: Option<IndexRange>,
    /// The row summarizes literal data whose full values belong in the
    /// data appendix.
    pub elided: bool,
    /// The binding's doc-comment, when it has one.
    pub doc: Option<Doc>,
}

/// A construct a row could not render, or an inference message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    /// The row the message belongs to; empty for a module-level message.
    pub binding: String,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rendering {
    /// Row names in source order.
    pub order: Vec<String>,
    pub bindings: Vec<BindingRender>,
    pub notation: Vec<crate::notation::NotationEntry>,
    pub diagnostics: Vec<Diagnostic>,
    /// The module doc: the doc-comment on `flatppl_compat`, when there is one.
    pub module_doc: Option<Doc>,
}

/// Render every binding of `module` in source order.
pub fn render(module: &Module) -> Rendering {
    render_with_source(module, None)
}

/// [`render`] with the module's source text at hand: a row that falls back
/// to source text then quotes the expression as written, and the fallback
/// never has to print a deep expression.
pub fn render_with_source(module: &Module, source: Option<&str>) -> Rendering {
    render_for(module, source, None)
}

fn render_for(
    module: &Module,
    source: Option<&str>,
    style: Option<&crate::presentation::Presentation>,
) -> Rendering {
    let rows = lower::lower_for(module, source, style);
    let mut bindings = Vec::with_capacity(rows.len());
    let mut sizes = None;
    let mut diagnostics = Vec::new();
    for row in rows {
        let Row {
            binding,
            names,
            kind,
            statement,
            annotation,
            elided,
            diagnostics: row_diags,
        } = row;
        let name = names[0].clone();
        for message in row_diags {
            diagnostics.push(Diagnostic {
                binding: name.clone(),
                message,
            });
        }
        let b = module.binding(binding);
        let mut refs = statement.refs();
        // A named iid count moves from the exponent into the index range.
        // Keep the dependency even if inference resolved the count.
        if statement.rel == crate::ast::Rel::Sim && statement.mark.is_some() {
            let lowerer = sizes.get_or_insert_with(|| lower::Lowerer::new(module));
            if let Some(size) = lowerer.iid_size(b.rhs) {
                for name in lowerer.expr(size).refs() {
                    if !refs.contains(&name) {
                        refs.push(name);
                    }
                }
            }
        }
        refs.retain(|r| !names.contains(r));
        bindings.push(BindingRender {
            // The presentation pass writes the final fragment after substitution.
            mathml: if style.is_some() {
                String::new()
            } else {
                mathml::fragment(&name, &statement)
            },
            refs,
            loc: module.span_of(b.rhs).map(|s| (s.start, s.end)),
            doc: b.doc.clone(),
            range: None,
            name,
            names,
            kind,
            statement,
            annotation,
            elided,
        });
    }
    let module_doc = module
        .bindings()
        .find(|(_, b)| module.resolve(b.name) == "flatppl_compat")
        .and_then(|(_, b)| b.doc.clone());
    let mut rendering = Rendering {
        notation: crate::notation::entries(module, &bindings),
        order: bindings.iter().map(|b| b.name.clone()).collect(),
        bindings,
        diagnostics,
        module_doc,
    };
    if let Some(style) = style {
        style.apply(module, &mut rendering);
    }
    rendering
}

/// Parse `source` (the module at `path`) and the dependency texts in
/// `bundle`, infer, and render.
///
/// `bundle` is keyed by each dependency's **resolved** path — the
/// `load_module` directive joined to its importer's directory per spec §04
/// ("relative to the directory of the file containing the call", `/`
/// separator, `..` allowed; an `http`/`https` URL as is), which is what a host
/// resolved to load the text in the first place. Directives are walked from
/// `path` through the bundle, so a transitive dependency's directive resolves
/// against *its* importer. A key spelled exactly as a directive is accepted
/// too, for a one-level bundle that did no resolution of its own.
pub fn render_source(
    source: &str,
    path: &str,
    bundle: &HashMap<String, String>,
) -> Result<Rendering, String> {
    render_source_resolved(source, path, bundle, &HashMap::new())
}

/// Host-resolved import edges, keyed first by importer identity, then source argument.
pub type ImportResolutions = HashMap<String, HashMap<String, String>>;

/// Render a bundle with explicit import identities, including archive entrypoints.
pub fn render_source_resolved(
    source: &str,
    path: &str,
    bundle: &HashMap<String, String>,
    resolutions: &ImportResolutions,
) -> Result<Rendering, String> {
    render_source_with_module(source, path, bundle, resolutions).map(|(_, rendering)| rendering)
}

/// Retain the inferred module for document appendices without parsing twice.
pub(crate) fn render_source_with_module(
    source: &str,
    path: &str,
    bundle: &HashMap<String, String>,
    resolutions: &ImportResolutions,
) -> Result<(Module, Rendering), String> {
    render_presented(source, path, bundle, resolutions, None)
}

pub(crate) fn render_presented(
    source: &str,
    path: &str,
    bundle: &HashMap<String, String>,
    resolutions: &ImportResolutions,
    style: Option<&crate::presentation::Presentation>,
) -> Result<(Module, Rendering), String> {
    let mut module = flatppl_syntax::parse(source).map_err(|e| format!("{path}: {e}"))?;
    let deps = resolve_bundle(&module, path, bundle, resolutions)?;
    let infer_diags = flatppl_infer::infer_module(&mut module, &deps, Level::Shape);
    let mut rendering = render_for(&module, Some(source), style);
    attach_inference_diagnostics(&mut rendering, &module, &infer_diags);
    Ok((module, rendering))
}

/// Add inference ERRORS to `rendering` as diagnostics on the binding whose
/// right-hand side holds the offending node (module-level when there is
/// none). Notes — honest `%deferred` gaps — are not rendering defects and are
/// left out.
pub fn attach_inference_diagnostics(
    rendering: &mut Rendering,
    module: &Module,
    diags: &[flatppl_infer::Diagnostic],
) {
    for d in diags {
        if d.severity != flatppl_infer::Severity::Error {
            continue;
        }
        let binding = d
            .node
            .and_then(|n| owning_binding(module, n))
            .unwrap_or_default();
        rendering.diagnostics.push(Diagnostic {
            binding,
            message: d.message.clone(),
        });
    }
}

/// Parse modules reached through `load_module`, leaving bundled data opaque.
pub fn resolve_bundle(
    root: &Module,
    root_path: &str,
    bundle: &HashMap<String, String>,
    resolutions: &ImportResolutions,
) -> Result<ModuleBundle, String> {
    // Hosts bundle both module sources and load_data payloads. The directive,
    // not the file suffix, determines which entries contain FlatPPL source.
    let mut by_norm = HashMap::new();
    for (key, text) in bundle {
        by_norm.insert(
            Location::parse(key).normalized().display(),
            (key.as_str(), text.as_str()),
        );
    }
    let sources = BundleSources {
        bundle,
        resolutions,
        by_norm,
    };
    let mut deps = ModuleBundle::new();
    deps.set_root(root_path.to_string());
    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<(String, Arc<Module>)> = VecDeque::new();
    for literal in load_module_literals(root) {
        link(
            root_path,
            &literal,
            &sources,
            &mut deps,
            &mut visited,
            &mut queue,
        )?;
    }
    while let Some((importer, importer_module)) = queue.pop_front() {
        for literal in load_module_literals(&importer_module) {
            link(
                &importer,
                &literal,
                &sources,
                &mut deps,
                &mut visited,
                &mut queue,
            )?;
        }
    }
    Ok(deps)
}

struct BundleSources<'a> {
    bundle: &'a HashMap<String, String>,
    resolutions: &'a ImportResolutions,
    by_norm: HashMap<String, (&'a str, &'a str)>,
}

/// Record that `literal`, spelled in `importer`, denotes the bundle entry it
/// resolves to (resolved path first, bare directive second), and queue that
/// entry for its own directives.
fn link(
    importer: &str,
    literal: &str,
    sources: &BundleSources<'_>,
    deps: &mut ModuleBundle,
    visited: &mut HashSet<String>,
    queue: &mut VecDeque<(String, Arc<Module>)>,
) -> Result<(), String> {
    let entry = if let Some(key) = sources
        .resolutions
        .get(importer)
        .and_then(|edges| edges.get(literal))
    {
        // Archive identities are opaque. Joining `a.zip` cannot select its entrypoint.
        Some((
            key.as_str(),
            sources
                .bundle
                .get(key)
                .ok_or_else(|| {
                    format!("{importer}: resolved module `{key}` is absent from the bundle")
                })?
                .as_str(),
        ))
    } else {
        let importer_location = Location::parse(importer);
        if matches!(importer_location, Location::Invalid(_)) {
            return Err(format!(
                "{importer}: missing resolved import edge for `{literal}`"
            ));
        }
        let resolved = importer_location.join(literal).normalized().display();
        sources
            .by_norm
            .get(&resolved)
            .or_else(|| {
                sources
                    .by_norm
                    .get(&Location::parse(literal).normalized().display())
            })
            .copied()
    };
    let Some((key, text)) = entry else {
        return Ok(());
    };
    let arc = match deps.get_arc_by_id(key) {
        Some(parsed) => parsed.clone(),
        None => Arc::new(flatppl_syntax::parse(text).map_err(|e| format!("{key}: {e}"))?),
    };
    deps.insert_resolved(
        importer.to_string(),
        literal.to_string(),
        key.to_string(),
        arc.clone(),
    );
    if visited.insert(key.to_string()) {
        queue.push_back((key.to_string(), arc));
    }
    Ok(())
}

/// The `load_module` source literals of `module` (positional or `source =`).
fn load_module_literals(module: &Module) -> Vec<String> {
    let mut out = Vec::new();
    for i in 0..module.node_count() {
        let Node::Call(call) = module.node(NodeId::from_usize(i)) else {
            continue;
        };
        let CallHead::Builtin(head) = call.head else {
            continue;
        };
        if module.resolve(head) != "load_module" {
            continue;
        }
        let source = flatppl_infer::module_source(module, call);
        if let Some(s) = source {
            out.push(s.to_string());
        }
    }
    out
}

/// The binding whose right-hand side contains `node`, by name.
fn owning_binding(module: &Module, node: NodeId) -> Option<String> {
    fn contains(module: &Module, root: NodeId, node: NodeId) -> bool {
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            if n == node {
                return true;
            }
            module.for_each_child(n, |c| stack.push(c));
        }
        false
    }
    module
        .bindings()
        .find(|(_, b)| contains(module, b.rhs, node))
        .map(|(_, b)| module.resolve(b.name).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untyped_tilt_keeps_its_measure_kind() {
        let module = flatppl_syntax::parse("q = tilt(Normal(0, 1), Lebesgue(reals))").unwrap();
        let rendered = render(&module);
        assert_eq!(rendered.bindings[0].kind, lower::Kind::Measure);
    }

    #[test]
    fn ordered_and_zerosum_sets_take_their_symbols_in_every_format() {
        let src = "n = external(posintegers)\na = elementof(ordered(3))\nb = elementof(ordered(n))\nc = elementof(zerosum(3))\nd = elementof(zerosum(n))";
        let r = render_source(src, "m.flatppl", &HashMap::new()).expect("renders");
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        for (name, tex, typst, mathml) in [
            (
                "a",
                r"{\mathbb{R}}_{\uparrow}^{3}",
                "attach(ℝ, br: arrow.t, tr: 3)",
                "<msubsup><mi>ℝ</mi><mo>↑</mo><mn>3</mn></msubsup>",
            ),
            (
                "b",
                r"{\mathbb{R}}_{\uparrow}^{n}",
                "attach(ℝ, br: arrow.t, tr: n)",
                "<msubsup><mi>ℝ</mi><mo>↑</mo><mi data-flatppl-ref=\"n\">n</mi></msubsup>",
            ),
            (
                "c",
                r"{\mathbf{1}}_{3}^{\perp}",
                "attach(bold(1), br: 3, tr: perp)",
                "<msubsup><mn>𝟏</mn><mn>3</mn><mo>⊥</mo></msubsup>",
            ),
            (
                "d",
                r"{\mathbf{1}}_{n}^{\perp}",
                "attach(bold(1), br: n, tr: perp)",
                "<msubsup><mn>𝟏</mn><mi data-flatppl-ref=\"n\">n</mi><mo>⊥</mo></msubsup>",
            ),
        ] {
            let row = r.bindings.iter().find(|b| b.name == name).unwrap();
            assert_eq!(crate::tex::expr(&row.statement.rhs), tex, "{name}");
            assert_eq!(crate::typst::expr(&row.statement.rhs), typst, "{name}");
            assert_eq!(crate::mathml::expr(&row.statement.rhs), mathml, "{name}");
        }
    }

    /// The fork-only `corrcholesky(n)` has no conventional symbol, so it keeps
    /// its written name and size rather than borrowing another set's glyph.
    #[test]
    fn corrcholesky_keeps_its_name() {
        let src = "L = elementof(corrcholesky(3))";
        let r = render_source(src, "m.flatppl", &HashMap::new()).expect("renders");
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        let row = r.bindings.iter().find(|b| b.name == "L").unwrap();
        for markup in [
            crate::tex::expr(&row.statement.rhs),
            crate::typst::expr(&row.statement.rhs),
            crate::mathml::expr(&row.statement.rhs),
        ] {
            assert!(
                markup.contains("corrcholesky") && markup.contains('3'),
                "{markup}"
            );
        }
    }

    #[test]
    fn statistical_symbols_keep_parameter_roles_and_extended_support() {
        let r = render_source("s = elementof(reals)\nx ~ StudentT(5)\ny ~ ChiSquared(3)\nu = Uniform(unitinterval)\ng = Gamma(2, 3)\nL = lawof(x)", "m.flatppl", &HashMap::new()).unwrap();
        for (name, markup) in [
            ("s", "<mover><mi>ℝ</mi><mo>¯</mo></mover>"),
            ("x", "<msub><mi>t</mi><mn>5</mn></msub>"),
            ("y", "<msubsup><mi>χ</mi><mn>3</mn><mn>2</mn></msubsup>"),
            ("u", "𝒰"),
            ("g", "<mn>2</mn><mo>,</mo><mn>3</mn>"),
            ("L", "<mi>Law</mi>"),
        ] {
            let row = r.bindings.iter().find(|b| b.name == name).unwrap();
            assert!(row.mathml.contains(markup), "{name}: {}", row.mathml);
        }
    }

    #[test]
    fn a_unit_normal_scale_is_not_squared() {
        let src = "a = Normal(0, 1)\nb = Normal(0, 1.0)\nc = Normal(0, 2)\ns = 1\nd = Normal(0, s)";
        let r = render_source(src, "m.flatppl", &HashMap::new()).unwrap();
        let row = |name| r.bindings.iter().find(|b| b.name == name).unwrap();
        for name in ["a", "b"] {
            assert!(
                row(name)
                    .mathml
                    .contains("<mn>0</mn><mo>,</mo><mn>1</mn><mo stretchy=\"false\">)</mo>"),
                "{}",
                row(name).mathml
            );
            assert!(!row(name).mathml.contains("<msup>"), "{}", row(name).mathml);
        }
        // Any other scale, a binding named `s` with value 1 included, is squared.
        assert!(
            row("c")
                .mathml
                .contains("<msup><mn>2</mn><mn>2</mn></msup>")
        );
        assert!(
            row("d")
                .mathml
                .contains("<msup><mi data-flatppl-ref=\"s\">s</mi><mn>2</mn></msup>"),
            "{}",
            row("d").mathml
        );
    }

    #[test]
    fn normal_shows_the_scale_squared_without_folding_or_losing_refs() {
        let src = "mu = elementof(reals)\na = elementof(posreals)\nb = elementof(posreals)\nn = Normal(0, 2)\np = Normal(sigma = a + b, mu = mu)\nv = Normal.(mu, [2, 3])\nm = MvNormal([0, 0], eye(2))\nq = Normal(0, a^2)";
        let r = render_source(src, "model.flatppl", &HashMap::new()).unwrap();
        let row = |name| r.bindings.iter().find(|b| b.name == name).unwrap();
        assert!(row("n").mathml.contains("𝒩"));
        assert!(
            row("n")
                .mathml
                .contains("<msup><mn>2</mn><mn>2</mn></msup>")
        );
        assert!(
            row("p")
                .mathml
                .contains(r#"<msup><mrow><mo stretchy="false">(</mo>"#)
        );
        assert!(row("p").mathml.contains("</mo></mrow><mn>2</mn></msup>"));
        assert_eq!(row("p").refs, ["mu", "a", "b"]);
        assert!(row("v").mathml.contains("𝒩"));
        assert!(row("v").mathml.contains("<msup>"));
        assert!(row("m").mathml.contains("𝒩"));
        assert!(!row("m").mathml.contains("<msup>"));
        assert!(
            row("q")
                .mathml
                .contains(r#"<msup><mrow><mo stretchy="false">(</mo><msup>"#)
        );
        assert!(crate::tex::statement(&row("q").statement).contains(r"{\left({a}^{2}\right)}^{2}"));
        assert!(
            crate::typst::statement(&row("q").statement)
                .contains(r"attach(lr(\( attach(a, tr: 2) \)), tr: 2)")
        );
    }

    #[test]
    fn numeric_coefficients_read_first_without_folding_normal_variances() {
        let src = "sigma = elementof(posreals)\nx ~ Normal(0, sigma * 3)\nz = cis(-1.2)";
        let r = render_source(src, "m.flatppl", &HashMap::new()).expect("renders");
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        let x = &r.bindings[1];
        let (start, end) = x.loc.expect("source link");
        assert_eq!(
            &src[start as usize..end as usize],
            "x ~ Normal(0, sigma * 3)"
        );
        assert_eq!(
            crate::tex::expr(&x.statement.rhs),
            r"\mathcal{N}\left(0, {\left(3  σ\right)}^{2}\right)"
        );
        assert!(
            x.mathml
                .contains(r#"<mn>3</mn><mo>&#x2062;</mo><mi data-flatppl-ref="sigma">σ</mi>"#)
        );
        assert_eq!(x.refs, ["sigma"]);
        assert_eq!(
            crate::tex::expr(&r.bindings[2].statement.rhs),
            r"{e}^{- 1.2  \mathrm{i}}"
        );
        assert_eq!(
            crate::typst::expr(&r.bindings[2].statement.rhs),
            "attach(e, tr: − 1.2 upright(i))"
        );
    }

    #[test]
    fn wrapped_sums_keep_subtraction_scope_and_outer_square() {
        let src = "first_coefficient = elementof(reals)\nsecond_coefficient = elementof(reals)\nthird_coefficient = elementof(reals)\nx = abs(first_coefficient * second_coefficient + second_coefficient * third_coefficient - (third_coefficient + first_coefficient))^2";
        let r = render_source(src, "m.flatppl", &HashMap::new()).expect("renders");
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        let x = &r.bindings[3];
        let tex = crate::tex::expr(&x.statement.rhs);
        assert_eq!(tex.matches(r"\\").count(), 2, "{tex}");
        assert!(
            tex.contains(
                r"- \left(\mathrm{third\_coefficient} + \mathrm{first\_coefficient}\right)"
            ),
            "{tex}"
        );
        assert!(tex.ends_with(r"\end{aligned}\right|}^{2}"), "{tex}");
        assert!(x.mathml.contains("class=\"flatppl-sum\""));
        assert!(
            x.mathml
                .contains(r#"<mo form="infix">−</mo><mrow><mo stretchy="false">(</mo>"#),
            "{}",
            x.mathml
        );
        assert!(crate::typst::expr(&x.statement.rhs).contains("vec(delim: #none, align: #left,"));
        assert_eq!(
            x.refs,
            [
                "first_coefficient",
                "second_coefficient",
                "third_coefficient"
            ]
        );
    }

    #[test]
    fn nested_negative_coefficients_cannot_read_as_subtraction() {
        let src = "a = elementof(reals)\nb = elementof(reals)\ny = a * (b * -3)";
        let r = render_source(src, "m.flatppl", &HashMap::new()).expect("renders");
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        let y = &r.bindings[2];
        assert_eq!(
            crate::tex::expr(&y.statement.rhs),
            r"a  \left(- 3  b\right)"
        );
        assert_eq!(crate::typst::expr(&y.statement.rhs), r"a lr(\( − 3 b \))");
        assert!(
            y.mathml
                .contains(r#"<mo stretchy="false">(</mo><mrow><mrow><mo>−</mo><mn>3</mn>"#),
            "{}",
            y.mathml
        );
        assert_eq!(y.refs, ["a", "b"]);
    }

    #[test]
    fn reciprocal_products_keep_grouping_and_symbolic_factor_order() {
        let src = "a = elementof(reals)\nb = elementof(posreals)\nc = elementof(reals)\ny = (a + c) * (1 / (b + 2))\nA = elementof(cartpow(reals, [2, 2]))\nB = elementof(cartpow(reals, [2, 2]))\nC = (A * B) * (1 / b)";
        let r = render_source(src, "m.flatppl", &HashMap::new()).expect("renders");
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        let y = &r.bindings[3];
        assert_eq!(crate::tex::expr(&y.statement.rhs), r"\frac{a + c}{b + 2}");
        assert_eq!(crate::typst::expr(&y.statement.rhs), "frac(a + c, b + 2)");
        assert!(y.mathml.contains("<mfrac>"));
        for name in ["a", "c", "b"] {
            assert!(y.mathml.contains(&format!("data-flatppl-ref=\"{name}\"")));
        }
        assert_eq!(y.refs, ["a", "c", "b"]);
        let c = &r.bindings[6];
        assert_eq!(crate::tex::expr(&c.statement.rhs), r"\frac{A  B}{b}");
        assert_eq!(c.refs, ["A", "B", "b"]);
    }

    #[test]
    fn render_lists_rows_in_source_order_with_refs_and_kinds() {
        let src = "%%%\n# Title\n%%%\nflatppl_compat = \"0.1\"\n% the mean\nmu ~ Normal(0, 5)\nx = 2 * mu\nK = kernelof(x, mu = mu)";
        let r = render_source(src, "m.flatppl", &HashMap::new()).expect("renders");
        assert_eq!(r.order, vec!["mu", "x", "K"]);
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        let mu = &r.bindings[0];
        assert_eq!(mu.kind, Kind::Draw);
        assert!(
            mu.mathml
                .starts_with("<math display=\"block\" data-flatppl-binding=\"mu\">")
        );
        assert_eq!(mu.doc.as_ref().map(|d| d.lines.len()), Some(1));
        assert!(mu.loc.is_some());
        assert!(mu.refs.is_empty(), "a row does not refer to itself");
        let x = &r.bindings[1];
        assert_eq!(x.refs, vec!["mu"]);
        let k = &r.bindings[2];
        assert_eq!(k.kind, Kind::Callable);
        // `K(μ) = x`: the parameter on the left is a reference, the row's own
        // name is not.
        assert_eq!(k.refs, vec!["mu", "x"]);
    }

    #[test]
    fn inference_errors_become_diagnostics_and_the_module_still_renders() {
        let src = "y = Normal(0, 1, 2)\nz = y";
        let r = render_source(src, "m.flatppl", &HashMap::new()).expect("renders");
        assert_eq!(r.order, vec!["y", "z"]);
        assert!(
            r.diagnostics.iter().any(|d| d.binding == "y"),
            "{:?}",
            r.diagnostics
        );
        assert!(r.bindings[0].mathml.contains("<mi>Normal</mi>"));
    }

    #[test]
    fn a_parse_error_is_an_error() {
        assert!(render_source("x = (", "m.flatppl", &HashMap::new()).is_err());
    }

    #[test]
    fn bundle_keys_are_resolved_paths_and_transitive_directives_resolve_against_their_importer() {
        let mut bundle = HashMap::new();
        bundle.insert(
            "lib/h.flatppl".to_string(),
            "u = load_module(\"util.flatppl\")\ng(x) = u.twice(x)".to_string(),
        );
        bundle.insert(
            "lib/util.flatppl".to_string(),
            "twice(x) = 2 * x".to_string(),
        );
        let src = "h = load_module(\"../lib/h.flatppl\")\ny = h.g(1.0)";
        let r = render_source(src, "models/m.flatppl", &bundle).expect("renders");
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        assert_eq!(r.bindings[0].kind, Kind::Module);
        assert!(
            r.bindings[1]
                .mathml
                .contains("<mi data-flatppl-ref=\"h\">h</mi><mo>.</mo><mi>g</mi>")
        );
        // `./` and `..` spellings of the same key still match.
        let mut spelled = HashMap::new();
        spelled.insert(
            "./lib/./h.flatppl".to_string(),
            bundle["lib/h.flatppl"].clone(),
        );
        spelled.insert(
            "lib/x/../util.flatppl".to_string(),
            bundle["lib/util.flatppl"].clone(),
        );
        let r = render_source(src, "models/m.flatppl", &spelled).expect("renders");
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
    }

    #[test]
    fn a_joint_of_loaded_module_laws_claims_no_independence() {
        // §06's own example: the two laws share the draw `z` inside `sub`.
        let mut bundle = HashMap::new();
        bundle.insert(
            "sub.flatppl".to_string(),
            "z ~ Normal(0, 1)\na ~ Normal(z, 1.0)\nb ~ Normal(z, 2.0)\nLa = lawof(a)\nLb = lawof(b)"
                .to_string(),
        );
        let src = "s = load_module(\"sub.flatppl\")\nj = joint(s.La, s.Lb)";
        let r = render_source(src, "m.flatppl", &bundle).expect("renders");
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        let j = &r.bindings[1].mathml;
        assert!(j.contains("<mi>joint</mi>"), "{j}");
        assert!(!j.contains("<mo>⊗</mo>"), "{j}");
    }

    #[test]
    fn dependencies_resolve_from_the_bundle() {
        let mut bundle = HashMap::new();
        bundle.insert(
            "helpers.flatppl".to_string(),
            "f(x) = 2 * x\nc = elementof(reals)".to_string(),
        );
        let src = "h = load_module(\"helpers.flatppl\")\ny = h.f(3.0)";
        let r = render_source(src, "m.flatppl", &bundle).expect("renders");
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        assert_eq!(r.bindings[0].kind, Kind::Module);
        assert!(
            r.bindings[1]
                .mathml
                .contains("<mi data-flatppl-ref=\"h\">h</mi><mo>.</mo><mi>f</mi>")
        );
    }

    #[test]
    fn module_imports_determine_which_bundle_entries_are_parsed() {
        let bundle = HashMap::from([
            (
                "lib/helpers".to_string(),
                "d = load_data(\"data.json\", cartprod(x = reals))\nf(x) = x + d.x".to_string(),
            ),
            ("lib/data.json".to_string(), "{\"x\":1}".to_string()),
        ]);
        let source = "h = load_module(\"../lib/helpers\")\ny = h.f(2)";
        let rendered = render_source(source, "models/main.flatppl", &bundle).unwrap();
        assert!(
            rendered.diagnostics.is_empty(),
            "{:?}",
            rendered.diagnostics
        );
        assert_eq!(rendered.bindings[0].kind, Kind::Module);

        // A real module import must still report malformed source, regardless
        // of the suffix. The same text is data only when used as data.
        let error = render_source(
            "d = load_module(\"../lib/data.json\")",
            "models/main.flatppl",
            &bundle,
        )
        .unwrap_err();
        assert!(
            error.starts_with("lib/data.json: FlatPPL parse error"),
            "{error}"
        );
    }
}
