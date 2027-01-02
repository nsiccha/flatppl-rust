//! Host-owned source snapshots. Imported definitions never cache inferred instances.

mod pack;

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use flatppl_bundle::{Bundle, Limits};
use flatppl_core::{Binding, CallHead, Idx, Module, Node, NodeId, RefNs};
use flatppl_fileaccess::{Cache, DenyAll, Location, OfflineFetcher, Resolver};
use flatppl_infer::{Level, ModuleBundle, Severity};
use flatppl_pyhf::PyhfOptions;
use flatppl_stablehlo::{BatchSpec, Dtype, EmitOptions, RulePolicy};
use serde::Serialize;

use crate::export::{Export, emit_prepared, emit_query};
use crate::inspect::{self, BindingKind, Domain, InputInfo};
use crate::posterior::{PosteriorTrace, PosteriorUpdate};
use crate::{Constant, DerivativeMode};

fn real_precision(dtype: Dtype) -> flatppl_determinizer::RealPrecision {
    match dtype {
        Dtype::F32 => flatppl_determinizer::RealPrecision::F32,
        Dtype::F64 => flatppl_determinizer::RealPrecision::F64,
    }
}

/// A compiler error. `span` holds byte offsets into the text of `source`.
#[derive(Debug, Serialize)]
pub struct Diagnostic {
    pub stage: &'static str,
    pub source: Box<str>,
    pub message: String,
    pub span: Option<(u32, u32)>,
    /// Written as the keys `line`, `column` and `excerpt` when the span is known.
    #[serde(flatten)]
    pub position: Option<Box<Position>>,
    pub import_chain: Vec<String>,
    #[serde(skip_serializing_if = "<[PosteriorUpdate]>::is_empty")]
    pub posterior_updates: Box<[PosteriorUpdate]>,
}

/// Where a span starts: the line and column count from 1, the column in
/// Unicode characters, and `excerpt` is the text of that line.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Position {
    pub line: u32,
    pub column: u32,
    pub excerpt: Box<str>,
}

impl Diagnostic {
    pub(crate) fn with_posteriors(mut self, updates: Vec<PosteriorUpdate>) -> Self {
        use std::fmt::Write;
        for update in &updates {
            let _ = write!(self.message, "\n{update}");
        }
        self.posterior_updates = updates.into_boxed_slice();
        self
    }

    pub(crate) fn new(stage: &'static str, source: &str, message: impl ToString) -> Self {
        Self {
            stage,
            source: source.into(),
            message: message.to_string(),
            span: None,
            position: None,
            import_chain: Vec::new(),
            posterior_updates: Box::default(),
        }
    }

    /// Locate the error at `node`, whose span indexes `text`.
    fn at(self, module: &Module, node: Option<NodeId>, text: &str) -> Self {
        let span = node.and_then(|id| module.span_of(id));
        self.spanned(span.map(|s| (s.start, s.end)), text)
    }

    fn spanned(mut self, span: Option<(u32, u32)>, text: &str) -> Self {
        self.span = span;
        self.position = span
            .and_then(|(start, _)| inspect::locate(text, start))
            .map(|(line, column, excerpt)| {
                Box::new(Position {
                    line,
                    column,
                    excerpt: excerpt.into(),
                })
            });
        self
    }
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}): {}", self.source, self.stage, self.message)
    }
}

impl std::error::Error for Diagnostic {}

#[derive(Clone)]
enum Origin {
    File {
        location: Location,
        bundle_root: Option<PathBuf>,
    },
    Inline {
        name: String,
        file: Option<Location>,
    },
    Archive {
        bundle: Bundle,
        member: String,
    },
}

struct Definition {
    identity: String,
    label: String,
    source: String,
    origin: Origin,
    parsed: Arc<Module>,
    imports: Vec<(String, Arc<Definition>)>,
    data_roots: Vec<(String, PathBuf)>,
    fingerprint: OnceLock<[u8; 32]>,
}

enum DataSource {
    File { canonical: PathBuf, bytes: Vec<u8> },
    Archive { bundle: Bundle, member: String },
}

/// An immutable root instance and the parsed definitions required to compile it.
pub struct LoadedModule {
    owner: Arc<()>,
    definition: Arc<Definition>,
    typed: Module,
    /// `typed` with fixed interval endpoints resolved, on first use.
    supports: OnceLock<Option<Module>>,
    bundle: ModuleBundle,
    data: Arc<Mutex<HashMap<String, DataSource>>>,
    shared_normal_scale_score: Option<Arc<LoadedModule>>,
    chart_density: bool,
}

/// Data preparation and scoring queries with an explicit summary boundary.
pub struct PreparedLikelihood {
    pub preparation: Arc<LoadedModule>,
    pub score: Arc<LoadedModule>,
    /// Preparation outputs, in the order appended to the scoring inputs.
    pub summaries: Vec<String>,
}

/// One public binding as hosts see it. Positions refer to the right-hand side
/// in the module's source text. A value bound by [`Context::set`] has none.
#[derive(Serialize)]
pub struct BindingInfo {
    pub name: String,
    pub kind: BindingKind,
    pub value_type: Option<String>,
    pub phase: Option<String>,
    pub domain: Option<Domain>,
    /// Array extents, `None` per dynamic extent. Absent for records, tuples,
    /// tables and non-values.
    pub shape: Option<Vec<Option<u32>>>,
    /// The number of scalar elements, when every extent is known.
    pub size: Option<u64>,
    pub span: Option<(u32, u32)>,
    pub source: Option<String>,
    pub line: Option<u32>,
    pub column: Option<u32>,
    /// The public bindings this one references directly.
    pub dependencies: Vec<String>,
    /// A kernel's or likelihood's interface inputs, with the support of the
    /// value each boundary binds. `None` for other bindings.
    pub inputs: Option<Vec<InputInfo>>,
}

/// One binding rendered as mathematics.
#[derive(Debug, Serialize)]
pub struct MathRow {
    pub name: String,
    /// Every binding the row binds: one, or a decomposition's targets.
    pub names: Vec<String>,
    /// `draw`, `value`, `measure`, `callable`, `likelihood` or `module`.
    pub kind: &'static str,
    pub text: String,
}

/// The notation [`LoadedModule::math`] writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MathFormat {
    Tex,
    MathMl,
    Typst,
}

impl LoadedModule {
    pub(crate) fn parsed(&self) -> &Module {
        &self.definition.parsed
    }

    pub fn source(&self) -> &str {
        &self.definition.source
    }

    pub fn source_name(&self) -> &str {
        &self.definition.label
    }

    /// The module to read value sets from. Its bindings keep the ids of
    /// `typed`, but its nodes do not index the source.
    fn supports(&self) -> &Module {
        self.supports
            .get_or_init(|| {
                crate::supports::resolve(&self.typed, &self.bundle, |source| self.read_data(source))
            })
            .as_ref()
            .unwrap_or(&self.typed)
    }

    /// The public bindings. A domain includes interval endpoints computed from
    /// fixed data, which reads the `load_data` sources they depend on.
    pub fn bindings(&self) -> Vec<BindingInfo> {
        let module = &self.typed;
        let supports = self.supports();
        let text = self.source();
        module
            .public_bindings()
            .map(|(id, b)| {
                let span = module.span_of(b.rhs).map(|s| (s.start, s.end));
                let position = span.and_then(|(start, _)| inspect::locate(text, start));
                let ty = module.type_of(b.rhs);
                let support = supports.binding(id).rhs;
                BindingInfo {
                    name: module.resolve(b.name).into(),
                    kind: inspect::kind(module, b.rhs),
                    value_type: ty.map(|t| module.display_type(t)),
                    phase: module
                        .phase_of(b.rhs)
                        .map(|p| format!("{p:?}").to_lowercase()),
                    domain: supports
                        .valueset_of(support)
                        .map(|s| inspect::typed_domain(supports, s, ty)),
                    shape: ty.and_then(inspect::shape),
                    size: ty.and_then(inspect::size),
                    span,
                    source: span
                        .and_then(|(start, end)| text.get(start as usize..end as usize))
                        .map(String::from),
                    line: position.as_ref().map(|p| p.0),
                    column: position.as_ref().map(|p| p.1),
                    dependencies: inspect::dependencies(module, id),
                    inputs: inspect::inputs(supports, support),
                }
            })
            .collect()
    }

    /// Read a public binding's right-hand side back as a value.
    ///
    /// The read is structural. See [`Constant`] for what reads back. Any other
    /// expression is refused, because the host evaluates nothing.
    pub fn constant(&self, name: &str) -> Result<Constant, Diagnostic> {
        let module = &self.typed;
        let fail = |message: String| Diagnostic::new("constant", self.source_name(), message);
        let (_, binding) = module
            .public_bindings()
            .find(|(_, b)| module.resolve(b.name) == name)
            .ok_or_else(|| fail(format!("no public binding named `{name}`")))?;
        Constant::read(module, binding.rhs).map_err(|message| {
            fail(format!("`{name}` does not read back as a value: {message}")).at(
                module,
                Some(binding.rhs),
                self.source(),
            )
        })
    }

    /// Render every binding as mathematics, in source order.
    pub fn math(&self, format: MathFormat) -> Vec<MathRow> {
        flatppl_mathdoc::render_with_source(&self.typed, Some(self.source()))
            .bindings
            .into_iter()
            .map(|row| MathRow {
                text: match format {
                    MathFormat::Tex => flatppl_mathdoc::tex::statement(&row.statement),
                    MathFormat::MathMl => row.mathml,
                    MathFormat::Typst => flatppl_mathdoc::typst::statement(&row.statement),
                },
                name: row.name,
                names: row.names,
                kind: row.kind.as_str(),
            })
            .collect()
    }

    pub fn compile(&self, options: &EmitOptions) -> Result<Export, Diagnostic> {
        self.compile_with_rules(options, &RulePolicy::default())
    }

    /// Compile this query with explicit egglog rule controls.
    pub fn compile_with_rules(
        &self,
        options: &EmitOptions,
        rules: &RulePolicy,
    ) -> Result<Export, Diagnostic> {
        self.compile_export(options, None, false, rules, &[])
    }

    /// Compile independent calls over explicit host batch axes.
    pub fn compile_batched(
        &self,
        options: &EmitOptions,
        batch: &BatchSpec,
    ) -> Result<Export, Diagnostic> {
        self.compile_batched_with_rules(options, batch, &RulePolicy::default())
    }

    /// Compile a batched query with explicit egglog rule controls.
    pub fn compile_batched_with_rules(
        &self,
        options: &EmitOptions,
        batch: &BatchSpec,
        rules: &RulePolicy,
    ) -> Result<Export, Diagnostic> {
        self.compile_export(options, Some(batch), false, rules, &[])
    }

    /// Compile fixed-data likelihood summaries into an optional zero-input
    /// [`Export::preparation`]. Queries without summaries compile normally.
    pub fn compile_prepared(&self, options: &EmitOptions) -> Result<Export, Diagnostic> {
        self.compile_prepared_with_rules(options, &RulePolicy::default())
    }

    /// Compile a query and its fixed-data preparation with the same rule policy.
    pub fn compile_prepared_with_rules(
        &self,
        options: &EmitOptions,
        rules: &RulePolicy,
    ) -> Result<Export, Diagnostic> {
        self.compile_export(options, None, true, rules, &[])
    }

    /// Batch a prepared score. The batch spec covers every physical argument,
    /// with an unmapped row for each trailing preparation result.
    pub fn compile_batched_prepared(
        &self,
        options: &EmitOptions,
        batch: &BatchSpec,
    ) -> Result<Export, Diagnostic> {
        self.compile_batched_prepared_with_rules(options, batch, &RulePolicy::default())
    }

    /// Compile a batched score and its preparation with the same rule policy.
    pub fn compile_batched_prepared_with_rules(
        &self,
        options: &EmitOptions,
        batch: &BatchSpec,
        rules: &RulePolicy,
    ) -> Result<Export, Diagnostic> {
        self.compile_export(options, Some(batch), true, rules, &[])
    }

    /// Apply source derivatives in order to the live part of a query.
    /// Tangent and cotangent inputs precede any shared fixed-data summaries.
    pub fn compile_source(
        &self,
        options: &EmitOptions,
        batch: Option<&BatchSpec>,
        prepare_fixed_data: bool,
        derivatives: &[(DerivativeMode, Vec<String>)],
    ) -> Result<Export, Diagnostic> {
        self.compile_source_with_rules(
            options,
            batch,
            prepare_fixed_data,
            derivatives,
            &RulePolicy::default(),
        )
    }

    /// Apply source derivatives and cost the resulting query for the requested workload.
    pub fn compile_source_with_rules(
        &self,
        options: &EmitOptions,
        batch: Option<&BatchSpec>,
        prepare_fixed_data: bool,
        derivatives: &[(DerivativeMode, Vec<String>)],
        rules: &RulePolicy,
    ) -> Result<Export, Diagnostic> {
        let options = EmitOptions {
            source_derivative: true,
            restrict_enzyme_compatible: false,
            ..*options
        };
        self.compile_export(&options, batch, prepare_fixed_data, rules, derivatives)
    }

    fn compile_export(
        &self,
        options: &EmitOptions,
        batch: Option<&BatchSpec>,
        prepare_fixed_data: bool,
        rules: &RulePolicy,
        derivatives: &[(DerivativeMode, Vec<String>)],
    ) -> Result<Export, Diagnostic> {
        if options.lowering_options().share_normal_scale
            && let Some(score) = &self.shared_normal_scale_score
        {
            return score.compile_export(options, batch, prepare_fixed_data, rules, derivatives);
        }
        let typed = &self.typed;
        let lowered = self.lower_query(options, None, rules)?;
        let locate = |stage, node: Option<NodeId>, message| {
            Diagnostic::new(stage, self.source_name(), message).at(
                typed,
                node.filter(|id| id.index() < typed.node_count()),
                self.source(),
            )
        };
        // Some fixed-data rules match before load_data is materialized.
        // Split the ordinarily lowered query to retain their summary bindings.
        let split = if prepare_fixed_data && options.sufficient_statistics {
            flatppl_determinizer::prepare_fixed_likelihood_for_precision(
                &lowered,
                real_precision(options.dtype),
            )
            .map_err(|e| locate("prepare_likelihood", Some(e.node), e.reason))?
        } else {
            None
        };
        // Differentiate the prepared score, keeping the summary arguments fixed.
        // Its output tuple, unlike the primal's, supplies its own ABI names.
        let source = derivatives.is_empty().then_some(typed);
        let differentiate = |mut score: Module| {
            let lowering = options.lowering_options();
            if !derivatives.is_empty() {
                score = options.prepare_source_ad(score, rules);
            }
            for (mode, names) in derivatives {
                let wrt: Vec<_> = names.iter().map(String::as_str).collect();
                let transform = match mode {
                    DerivativeMode::Gradient => flatppl_autodiff::gradient_with_options,
                    DerivativeMode::Jvp => flatppl_autodiff::jvp_with_options,
                    DerivativeMode::Vjp => flatppl_autodiff::vjp_with_options,
                };
                score = transform(&score, &wrt, &lowering)
                    .map_err(|error| locate("autodiff", error.node, error.to_string()))?;
            }
            Ok::<_, Diagnostic>(score)
        };
        match split {
            Some(mut prepared) => {
                drop(lowered);
                prepared.score = differentiate(prepared.score)?;
                emit_prepared(prepared, source, options, batch, rules, self.chart_density)
            }
            None => emit_query(
                differentiate(lowered)?,
                source,
                options,
                batch,
                rules,
                self.chart_density,
                &[],
            ),
        }
        .map_err(|e| locate("stablehlo", e.node, e.msg))
    }

    pub(crate) fn may_have_posteriors(&self) -> bool {
        fn contains_update(m: &Module) -> bool {
            (0..m.node_count()).any(|i| matches!(m.node(NodeId::from_usize(i)), Node::Call(c)
                if matches!(c.head, CallHead::Builtin(s) if matches!(m.resolve(s), "bayesupdate" | "restrict"))))
        }
        if contains_update(&self.typed) {
            return true;
        }
        let mut seen = std::collections::HashSet::new();
        let mut imports: Vec<_> = self.definition.imports.iter().collect();
        while let Some((_, definition)) = imports.pop() {
            if seen.insert(&definition.identity) {
                if contains_update(&definition.parsed) {
                    return true;
                }
                imports.extend(&definition.imports);
            }
        }
        false
    }

    /// Inspect posterior updates and the native samplers retained by Rust StableHLO lowering.
    pub fn posterior_updates(&self) -> Result<Vec<PosteriorUpdate>, Diagnostic> {
        if !self.may_have_posteriors() {
            return Ok(Vec::new());
        }
        self.compilation_analysis(true).map(|(_, updates)| updates)
    }

    pub(crate) fn compilation_analysis(
        &self,
        enabled: bool,
    ) -> Result<(flatppl_determinizer::ReductionReport, Vec<PosteriorUpdate>), Diagnostic> {
        let mut report = flatppl_determinizer::ReductionReport::default();
        let rules = RulePolicy::default();
        let mut trace = PosteriorTrace::new(&rules);
        let lowered = self.lower_query(
            &EmitOptions {
                sufficient_statistics: enabled,
                ..Default::default()
            },
            Some((&mut report, &mut trace)),
            &rules,
        );
        let updates = trace.finish(lowered.as_ref().ok());
        match lowered {
            Ok(_) => Ok((report, updates)),
            Err(error) => Err(error.with_posteriors(updates)),
        }
    }

    fn lower_query(
        &self,
        options: &EmitOptions,
        mut report: Option<(
            &mut flatppl_determinizer::ReductionReport,
            &mut PosteriorTrace<'_>,
        )>,
        rules: &RulePolicy,
    ) -> Result<Module, Diagnostic> {
        let typed = &self.typed;
        let roots: Vec<_> = typed
            .public_bindings()
            .filter(|(_, b)| matches!(typed.resolve(b.name), "inputs" | "outputs"))
            .map(|(_, b)| b.name)
            .collect();
        if roots.is_empty() {
            return Err(Diagnostic::new(
                "signature",
                self.source_name(),
                "declare inputs and outputs before compiling a module",
            ));
        }
        let lowering = flatppl_determinizer::LoweringOptions {
            preserve_rand_tuple: true,
            ..options.lowering_options()
        };
        let differentiated =
            self.lower_expression_requests(&roots, &lowering, rules, options.dtype)?;
        let typed = differentiated.as_ref();
        let mut lowered = match report.as_mut() {
            Some((reductions, trace)) => {
                flatppl_determinizer::determinize_with_sampling_report_and_rules(
                    typed,
                    &self.bundle,
                    Some(&roots),
                    &lowering,
                    reductions,
                    *trace,
                    rules,
                )
            }
            None => flatppl_determinizer::determinize_with_options_and_rules(
                typed,
                &self.bundle,
                Some(&roots),
                &lowering,
                rules,
            ),
        }
        .map_err(|e| {
            Diagnostic::new("determinize", self.source_name(), e.reason).at(
                typed,
                Some(e.node),
                self.source(),
            )
        })?;
        crate::load_fixed_data_for_dtype(&mut lowered, options.dtype, |source| {
            self.read_data(source)
        })
        .map_err(|error| {
            // Lowering appends nodes and never renumbers, so only nodes of the
            // typed root module index its source.
            let node = error.node.filter(|id| id.index() < typed.node_count());
            Diagnostic::new("load_data", self.source_name(), error.to_string()).at(
                typed,
                node,
                self.source(),
            )
        })?;
        if options.sufficient_statistics {
            flatppl_determinizer::sufficient_statistics_for_target(
                &mut lowered,
                lowering.share_normal_scale,
                report.map(|(reductions, _)| reductions),
            );
        }
        Ok(lowered)
    }

    /// Validate assertions on the source query before differentiation, shape
    /// specialization or a rewrite can drop the last use of a checked value.
    fn checked_query(
        &self,
        roots: &[flatppl_core::Symbol],
        dtype: Dtype,
    ) -> Result<std::borrow::Cow<'_, Module>, Diagnostic> {
        if !self.typed.has_checks() && !self.bundle.modules().any(Module::has_checks) {
            return Ok(std::borrow::Cow::Borrowed(&self.typed));
        }
        let fail = |message: String| Diagnostic::new("infer", self.source_name(), message);
        let mut query = self.typed.clone();
        flatppl_core::graph::retain_reachable(&mut query, roots);
        if self.bundle.modules().next().is_some() {
            query = flatppl_determinizer::graft_imports(&query, &self.bundle)
                .map_err(|e| fail(e.reason))?
                .module;
            // Imported load_data declarations need their domains in this graph.
            let _ = flatppl_infer::infer(&mut query);
        }
        let mut conditions = flatppl_determinizer::extract_checks(&mut query)
            .map_err(|e| fail(e.reason).at(&query, Some(e.node), self.source()))?;
        if conditions.is_empty() {
            return Ok(std::borrow::Cow::Borrowed(&self.typed));
        }
        crate::data::load_from(&mut query, Some(&mut conditions), dtype, |source| {
            self.read_data(source)
        })
        .map_err(|e| {
            Diagnostic::new("load_data", self.source_name(), e.to_string()).at(
                &query,
                e.node,
                self.source(),
            )
        })?;
        flatppl_infer::check_conditions(&mut query, &conditions)
            .map_err(|e| fail(e.message).at(&query, e.node, self.source()))?;
        flatppl_core::graph::retain_reachable(&mut query, roots);
        if let Some(error) = flatppl_infer::infer(&mut query)
            .into_iter()
            .find(|e| e.severity == Severity::Error)
        {
            return Err(fail(error.message).at(&query, error.node, self.source()));
        }
        Ok(std::borrow::Cow::Owned(query))
    }

    fn lower_expression_requests(
        &self,
        roots: &[flatppl_core::Symbol],
        lowering: &flatppl_determinizer::LoweringOptions<'_>,
        rules: &RulePolicy,
        dtype: Dtype,
    ) -> Result<std::borrow::Cow<'_, Module>, Diagnostic> {
        let query = self.checked_query(roots, dtype)?;
        let typed = query.as_ref();
        if !flatppl_autodiff::has_graph_requests(typed)
            && !self
                .bundle
                .modules()
                .any(flatppl_autodiff::has_graph_requests)
        {
            return Ok(query);
        }
        let prepared = flatppl_determinizer::prepare_graph_requests(
            typed,
            &self.bundle,
            Some(roots),
            lowering,
            rules,
        )
        .map_err(|error| {
            Diagnostic::new("determinize", self.source_name(), error.reason).at(
                typed,
                Some(error.node),
                self.source(),
            )
        })?;
        flatppl_autodiff::lower_graph_requests_with(&prepared, lowering, rules)
            .map(std::borrow::Cow::Owned)
            .map_err(|error| {
                Diagnostic::new("autodiff", self.source_name(), error.to_string()).at(
                    typed,
                    error.node,
                    self.source(),
                )
            })
    }

    pub(crate) fn read_data(&self, source: &str) -> Result<Vec<u8>, String> {
        self.definition.read_data(&self.data, source)
    }
}

impl Definition {
    fn read_data(
        &self,
        data: &Mutex<HashMap<String, DataSource>>,
        source: &str,
    ) -> Result<Vec<u8>, String> {
        let mut data = data.lock().map_err(|error| error.to_string())?;
        if let Some(loaded) = data.get(source) {
            return match loaded {
                DataSource::File { canonical, bytes } => {
                    self.check_data_path(source, canonical)?;
                    Ok(bytes.clone())
                }
                DataSource::Archive { bundle, member } => bundle
                    .read(member)
                    .map(|bytes| bytes.to_vec())
                    .map_err(|error| error.to_string()),
            };
        }
        if source.starts_with(flatppl_bundle::DATA_SOURCE_PREFIX) {
            return Err("archive data has no mapped member".into());
        }
        let location = Location::parse(source);
        if matches!(&location, Location::Local(path) if path.starts_with("/__flatppl_bundle__")) {
            return Err("archive data has no mapped member".into());
        }
        if matches!(&location, Location::Local(path) if path.is_relative()) {
            return Err("provide source_path for relative data sources in inline code".into());
        }
        let mut cache = Cache::from_env();
        cache.set_offline(true);
        let resolver = Resolver::new(cache, &OfflineFetcher, &DenyAll);
        let path = resolver
            .local_path(&location)
            .map_err(|error| error.to_string())?;
        let canonical = std::fs::canonicalize(&path).map_err(|error| error.to_string())?;
        self.check_data_path(source, &canonical)?;
        let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
        data.insert(
            source.into(),
            DataSource::File {
                canonical,
                bytes: bytes.clone(),
            },
        );
        Ok(bytes)
    }

    fn check_data_path(&self, source: &str, canonical: &Path) -> Result<(), String> {
        let mut pending = vec![self];
        let mut seen = HashSet::new();
        while let Some(definition) = pending.pop() {
            if !seen.insert(&definition.identity) {
                continue;
            }
            for (name, root) in &definition.data_roots {
                if name == source {
                    check_bundle_path(canonical, Some(root), source)
                        .map_err(|error| error.to_string())?;
                }
            }
            pending.extend(definition.imports.iter().map(|(_, child)| child.as_ref()));
        }
        Ok(())
    }
}

/// Append-only definitions and explicit names. Existing modules own their import closure.
#[derive(Default)]
pub struct Context {
    owner: Arc<()>,
    registry: HashMap<String, Arc<Definition>>,
    files: HashMap<(String, Option<PathBuf>), Arc<Definition>>,
    sources: HashMap<String, String>,
    next_inline: usize,
    data: Arc<Mutex<HashMap<String, DataSource>>>,
    fingerprint: OnceLock<[u8; 32]>,
}

impl Context {
    /// Return a lowered query and read-only structural facts over its ABI.
    /// Data classification is explicit. No coordinate map changes the query.
    pub fn analyze_model(
        &self,
        module: &LoadedModule,
        data_inputs: &[String],
    ) -> Result<(Module, flatppl_determinizer::ModelAnalysis), Diagnostic> {
        self.analyze_model_for_dtype(module, data_inputs, Dtype::F64)
    }

    fn analyze_model_for_dtype(
        &self,
        module: &LoadedModule,
        data_inputs: &[String],
        dtype: Dtype,
    ) -> Result<(Module, flatppl_determinizer::ModelAnalysis), Diagnostic> {
        let fail =
            |message: String| Diagnostic::new("analyze_model", module.source_name(), message);
        if !self.owns(module) {
            return Err(fail("the module belongs to a different context".into()));
        }
        let roots = module
            .typed
            .public_bindings()
            .filter(|(_, binding)| {
                matches!(module.typed.resolve(binding.name), "inputs" | "outputs")
            })
            .map(|(_, binding)| binding.name)
            .collect::<Vec<_>>();
        let lowering = flatppl_determinizer::LoweringOptions {
            disable_sufficient_statistics: true,
            // Preparation reads the laws, and compiling its queries runs
            // the lowered stage of their target.
            disable_lowered_stage: true,
            preserve_rand_tuple: true,
            ..Default::default()
        };
        let typed =
            module.lower_expression_requests(&roots, &lowering, &RulePolicy::default(), dtype)?;
        let lowered = flatppl_determinizer::determinize_with_options(
            &typed,
            &module.bundle,
            Some(&roots),
            &lowering,
        )
        .map_err(|error| fail(error.reason).at(&module.typed, Some(error.node), module.source()))?;
        let report = flatppl_determinizer::analyze_model(&lowered, data_inputs)
            .map_err(|error| fail(error.to_string()))?;
        Ok((lowered, report))
    }

    pub(crate) fn owns(&self, module: &LoadedModule) -> bool {
        Arc::ptr_eq(&self.owner, &module.owner)
    }

    /// Compile companions for one explicitly selected scalar Normal coordinate.
    /// The original query and all other input slots stay unchanged. `logdensity`
    /// adds the forward log Jacobian. Fixed file data loads once for all queries.
    /// Check each `(value, valid)` output and the separate native runtime status.
    pub fn prepare_normal_coordinate(
        &mut self,
        module: &LoadedModule,
        data_inputs: &[String],
        parameter: &str,
        logdensity: bool,
        options: &EmitOptions,
    ) -> Result<crate::NormalCoordinateExports, Diagnostic> {
        let prepared = self.prepare_normal_coordinate_queries(
            module,
            data_inputs,
            parameter,
            logdensity,
            options.dtype,
        )?;
        Ok(crate::NormalCoordinateExports {
            score: prepared.score.compile(options)?,
            forward: prepared.forward.compile(options)?,
            inverse: prepared.inverse.compile(options)?,
            log_jacobian: prepared.log_jacobian.compile(options)?,
            coordinate_input: prepared.coordinate_input,
        })
    }

    /// Prepare portable companions for hosts that compile, batch or serialize
    /// queries separately. Use the same `dtype` for every later compilation.
    pub fn prepare_normal_coordinate_queries(
        &mut self,
        module: &LoadedModule,
        data_inputs: &[String],
        parameter: &str,
        logdensity: bool,
        dtype: flatppl_stablehlo::Dtype,
    ) -> Result<crate::PreparedNormalCoordinate, Diagnostic> {
        self.prepare_normal_coordinate_queries_at_path(
            module,
            data_inputs,
            &flatppl_determinizer::InputPath {
                input: parameter.into(),
                fields: vec![],
            },
            logdensity,
            dtype,
        )
    }

    /// Prepare a conditional Normal map for one explicit record field path.
    pub fn prepare_normal_coordinate_queries_at_path(
        &mut self,
        module: &LoadedModule,
        data_inputs: &[String],
        path: &flatppl_determinizer::InputPath,
        logdensity: bool,
        dtype: flatppl_stablehlo::Dtype,
    ) -> Result<crate::PreparedNormalCoordinate, Diagnostic> {
        let fail = |message: String| {
            Diagnostic::new("prepare_normal_coordinate", module.source_name(), message)
        };
        let (mut lowered, _) = self.analyze_model_for_dtype(module, data_inputs, dtype)?;
        crate::load_fixed_data_for_dtype(&mut lowered, dtype, |source| module.read_data(source))
            .map_err(|error| fail(error.to_string()))?;
        let precision = real_precision(dtype);
        let plan = flatppl_determinizer::prepare_normal_coordinate_at_path(
            &lowered,
            data_inputs,
            path,
            precision,
            logdensity,
        )
        .map_err(|error| fail(error.to_string()))?;
        Ok(crate::PreparedNormalCoordinate {
            score: self.prepared_query(module, plan.score)?,
            forward: self.prepared_query(module, plan.forward)?,
            inverse: self.prepared_query(module, plan.inverse)?,
            log_jacobian: self.prepared_query(module, plan.log_jacobian)?,
            coordinate_input: plan.coordinate_input,
        })
    }

    /// Prepare a joint triangular Normal map over explicitly selected paths.
    pub fn prepare_normal_coordinates_queries(
        &mut self,
        module: &LoadedModule,
        data_inputs: &[String],
        paths: &[flatppl_determinizer::InputPath],
        logdensity: bool,
        dtype: flatppl_stablehlo::Dtype,
    ) -> Result<crate::PreparedNormalCoordinates, Diagnostic> {
        let fail = |message: String| {
            Diagnostic::new("prepare_normal_coordinates", module.source_name(), message)
        };
        let (mut lowered, _) = self.analyze_model_for_dtype(module, data_inputs, dtype)?;
        crate::load_fixed_data_for_dtype(&mut lowered, dtype, |source| module.read_data(source))
            .map_err(|error| fail(error.to_string()))?;
        let precision = real_precision(dtype);
        let plan = flatppl_determinizer::prepare_normal_coordinates(
            &lowered,
            data_inputs,
            paths,
            precision,
            logdensity,
        )
        .map_err(|error| fail(error.to_string()))?;
        Ok(crate::PreparedNormalCoordinates {
            score: self.prepared_query(module, plan.score)?,
            forward: self.prepared_query(module, plan.forward)?,
            inverse: self.prepared_query(module, plan.inverse)?,
            log_jacobian: self.prepared_query(module, plan.log_jacobian)?,
            coordinate_inputs: plan.coordinate_inputs,
            paths: plan.paths,
        })
    }

    /// Evaluate a native-coordinate score and its exact terms in one query.
    pub fn prepare_inspection(
        &mut self,
        module: &LoadedModule,
    ) -> Result<(Arc<LoadedModule>, Vec<crate::InspectionTerm>), Diagnostic> {
        let fail = |message| Diagnostic::new("prepare_inspection", module.source_name(), message);
        if !self.owns(module) {
            return Err(fail(
                "the module belongs to a different context".to_string(),
            ));
        }
        let roots = ["inputs", "outputs"]
            .into_iter()
            .filter_map(|s| module.typed.symbol(s))
            .collect::<Vec<_>>();
        let typed = module.lower_expression_requests(
            &roots,
            &Default::default(),
            &RulePolicy::default(),
            Dtype::F64,
        )?;
        let (mut query, terms) =
            flatppl_determinizer::inspection_query(&typed, &module.bundle).map_err(fail)?;
        crate::load_fixed_data(&mut query, |source| module.read_data(source))
            .map_err(|error| fail(error.to_string()))?;
        Ok((self.prepared_query(module, query)?, terms))
    }

    /// Evaluate a deterministic quantity with draw bindings supplied by a record.
    /// Keep imports, fixed data and other expressions in their original context.
    pub fn inspection_projection(
        &mut self,
        module: &LoadedModule,
        output: &str,
        domain: &str,
        fields: &[(String, String)],
    ) -> Result<Arc<LoadedModule>, Diagnostic> {
        use flatppl_core::{Ref, calling};
        let fail =
            |message| Diagnostic::new("inspection_projection", module.source_name(), message);
        if !self.owns(module) {
            return Err(fail(
                "the module belongs to a different context".to_string(),
            ));
        }
        let mut m = (*module.definition.parsed).clone();
        let root = m
            .symbol(output)
            .filter(|s| m.binding_by_name(*s).is_some())
            .ok_or_else(|| fail(format!("unknown quantity {output}")))?;
        let point = (0..)
            .map(|i| format!("__inspection_point_{i}"))
            .find(|s| m.symbol(s).is_none())
            .unwrap();
        let name = m.intern(&point);
        let reference = m.alloc(Node::Ref(Ref {
            ns: RefNs::SelfMod,
            name,
        }));
        for (binding, key) in fields {
            if let Some(bid) = m.symbol(binding).and_then(|s| m.binding_by_name(s)) {
                let key = m.intern(key);
                let access = calling::project_field(&mut m, reference, key);
                m.set_binding_rhs(bid, access);
            }
        }
        let keep = inspect::reachable(&m, &[root]);
        m.retain_bindings(&keep);
        let source = format!(
            "{}\n{point}=elementof({domain})\ninputs={point}\noutputs={output}\n",
            flatppl_syntax::print(&m)
        );
        let query = flatppl_syntax::parse(&source).map_err(|e| fail(e.message))?;
        self.prepared_query(module, query)
    }

    /// Export ordinary scalar term queries plus their original-tree combiner.
    /// Fixed file data loads once for the entire plan. Re-evaluate terms after
    /// explicit dependency changes and check each native status before caching.
    /// Cached values alone do not supply parameter gradients; store term
    /// gradients or evaluate every term required for the requested gradient.
    pub fn prepare_incremental_score(
        &mut self,
        module: &LoadedModule,
        data_inputs: &[String],
    ) -> Result<crate::IncrementalScoreQueries, Diagnostic> {
        let fail = |message: String| {
            Diagnostic::new("prepare_incremental_score", module.source_name(), message)
        };
        let (mut lowered, _) = self.analyze_model(module, data_inputs)?;
        crate::load_fixed_data(&mut lowered, |source| module.read_data(source))
            .map_err(|error| fail(error.to_string()))?;
        let plan = flatppl_determinizer::prepare_incremental_score(&lowered, data_inputs)
            .map_err(|error| fail(error.to_string()))?;
        let mut terms = Vec::with_capacity(plan.terms.len());
        for (index, term) in plan.terms.iter().enumerate() {
            let query = plan
                .term_query(index)
                .map_err(|error| fail(error.to_string()))?;
            terms.push(crate::IncrementalTermQuery {
                query: self.prepared_query(module, query)?,
                dependencies: term.dependencies.clone(),
                input_paths: term.input_paths.clone(),
                input_cells: term.input_cells.clone(),
                cache_input: term.cache_input.clone(),
            });
        }
        let combine = self.prepared_query(module, plan.combine)?;
        Ok(crate::IncrementalScoreQueries::new(
            terms,
            combine,
            plan.inputs,
            plan.input_paths,
            plan.input_arrays,
        ))
    }

    /// Separate data-only summaries from repeated likelihood evaluation.
    ///
    /// `data_inputs` names declared inputs supplied to the preparation query.
    /// Compile both returned modules normally, then pass the preparation results
    /// to the score query in `summaries` order. Data needed by other outputs
    /// remains an input of the score query.
    ///
    /// Parameters that change together can also form a preparation block.
    /// For example, prepare the covariance inputs of an MvNormal once, then
    /// vary its mean. Recompute the summaries whenever those inputs change.
    /// Derivatives of the score hold its summaries fixed.
    ///
    /// To reuse a regression design or explicit `qr(X)` across responses, split
    /// the preparation too. Include fixed row weights with the design.
    /// `design.score` maps each new `y` and the saved QR factors to the inputs
    /// appended to `fit.score`.
    /// ```ignore
    /// let fit = context.prepare_likelihood(&query, &["X".into(), "y".into()])?;
    /// let design = context.prepare_likelihood(&fit.preparation, &["X".into()])?;
    /// ```
    pub fn prepare_likelihood(
        &mut self,
        module: &LoadedModule,
        data_inputs: &[String],
    ) -> Result<PreparedLikelihood, Diagnostic> {
        self.prepare_likelihood_with_options(module, data_inputs, &Default::default())
    }

    /// Prepare with explicit portable summary-layout controls.
    pub fn prepare_likelihood_with_options(
        &mut self,
        module: &LoadedModule,
        data_inputs: &[String],
        options: &flatppl_determinizer::PreparationOptions,
    ) -> Result<PreparedLikelihood, Diagnostic> {
        self.prepare_likelihood_with_options_and_rules(
            module,
            data_inputs,
            options,
            &RulePolicy::default(),
        )
    }

    /// Prepare a likelihood with explicit summary layout and source rule controls.
    pub fn prepare_likelihood_with_options_and_rules(
        &mut self,
        module: &LoadedModule,
        data_inputs: &[String],
        options: &flatppl_determinizer::PreparationOptions,
        rules: &RulePolicy,
    ) -> Result<PreparedLikelihood, Diagnostic> {
        let fail =
            |message: String| Diagnostic::new("prepare_likelihood", module.source_name(), message);
        if !self.owns(module) {
            return Err(fail("the module belongs to a different context".into()));
        }
        let typed = &module.typed;
        let roots: Vec<_> = typed
            .public_bindings()
            .filter(|(_, b)| matches!(typed.resolve(b.name), "inputs" | "outputs"))
            .map(|(_, b)| b.name)
            .collect();
        let lowering = flatppl_determinizer::LoweringOptions {
            disable_sufficient_statistics: true,
            // Preparation reads the laws, and compiling its queries runs
            // the lowered stage of their target.
            disable_lowered_stage: true,
            preserve_rand_tuple: true,
            ..Default::default()
        };
        let differentiated =
            module.lower_expression_requests(&roots, &lowering, rules, Dtype::F64)?;
        let typed = differentiated.as_ref();
        let mut lowered = flatppl_determinizer::determinize_with_options_and_rules(
            typed,
            &module.bundle,
            Some(&roots),
            &lowering,
            rules,
        )
        .map_err(|e| fail(e.reason).at(typed, Some(e.node), module.source()))?;
        crate::load_fixed_data(&mut lowered, |source| module.read_data(source)).map_err(|e| {
            let node = e.node.filter(|id| id.index() < typed.node_count());
            fail(e.to_string()).at(typed, node, module.source())
        })?;
        let prepared = flatppl_determinizer::prepare_likelihood_with_options(
            &lowered,
            data_inputs,
            options,
            None,
        )
        .map_err(|e| {
            let node = (e.node.index() < typed.node_count()).then_some(e.node);
            fail(e.reason).at(typed, node, module.source())
        })?;
        let optimized = prepared.shared_normal_scale_score();
        let preparation = self.prepared_query(module, prepared.preparation)?;
        let mut score = self.prepared_query(module, prepared.score)?;
        if let Some(optimized) = optimized {
            Arc::get_mut(&mut score)
                .expect("newly instantiated score")
                .shared_normal_scale_score = Some(self.prepared_query(module, optimized)?);
        }
        Ok(PreparedLikelihood {
            preparation,
            score,
            summaries: prepared.summaries,
        })
    }

    pub(crate) fn prepared_query(
        &mut self,
        original: &LoadedModule,
        mut module: Module,
    ) -> Result<Arc<LoadedModule>, Diagnostic> {
        flatppl_determinizer::prepare_serialization(&mut module, None);
        let source = flatppl_syntax::print(&module);
        // Generated nodes have no source span. Reparse the printed query so
        // subsequent diagnostics and binding metadata refer to its actual text.
        let mut parsed = flatppl_syntax::parse(&source).map_err(|error| {
            Diagnostic::new("prepare_likelihood", original.source_name(), error.message)
                .spanned(error.span, &source)
        })?;
        // The printer preserves binding names but the parser cannot tell
        // which design factors were generated by the preceding preparation.
        let mut factors = Vec::new();
        for (_, binding) in module.bindings() {
            let name = module.resolve(binding.name);
            if binding.synthetic
                && name.starts_with("__likelihood_design_")
                && let Some(id) = parsed.symbol(name).and_then(|s| parsed.binding_by_name(s))
            {
                let mut factor = parsed.binding(id).clone();
                factor.synthetic = true;
                factors.push((id, factor));
            }
        }
        if !factors.is_empty() {
            let mut keep = parsed.bindings().map(|(id, _)| id).collect::<HashSet<_>>();
            for (id, _) in &factors {
                keep.remove(id);
            }
            parsed.retain_bindings(&keep);
            for (_, factor) in factors {
                parsed.add_binding(factor);
            }
        }
        let identity = format!("prepared:{}", self.next_inline);
        self.next_inline += 1;
        self.instantiate(Arc::new(Definition {
            identity,
            label: original.definition.label.clone(),
            source,
            origin: original.definition.origin.clone(),
            parsed: Arc::new(parsed),
            imports: original.definition.imports.clone(),
            data_roots: original.definition.data_roots.clone(),
            fingerprint: OnceLock::new(),
        }))
    }

    /// Wrap a query with the canonical coordinates of its single continuous input.
    ///
    /// `logdensity` adds the forward log-Jacobian to a scalar log density with
    /// respect to the domain's coordinate Lebesgue measure. Ordinary outputs
    /// only receive transformed inputs. The original module remains unchanged.
    pub fn transform(
        &mut self,
        module: &LoadedModule,
        logdensity: bool,
    ) -> Result<crate::TransformedQueries, Diagnostic> {
        self.transform_with_correlation_factors(module, logdensity, &[])
    }

    /// Wrap a formula query, using LKJ Cholesky coordinates for named input fields.
    #[doc(hidden)]
    pub fn transform_with_correlation_factors(
        &mut self,
        module: &LoadedModule,
        logdensity: bool,
        correlation_factors: &[String],
    ) -> Result<crate::TransformedQueries, Diagnostic> {
        let fail = |message: String| Diagnostic::new("transform", module.source_name(), message);
        if !self.owns(module) {
            return Err(fail("the module belongs to a different context".into()));
        }
        let typed = &module.typed;
        let binding = |name: &str| {
            typed
                .public_bindings()
                .find(|(_, b)| typed.resolve(b.name) == name)
                .map(|(_, b)| b.rhs)
        };
        let mut input = binding("inputs").ok_or_else(|| {
            fail("declare one continuous input before transforming a query".into())
        })?;
        if let Node::Call(call) = typed.node(input)
            && matches!(call.head, CallHead::Builtin(s) if typed.resolve(s) == "tuple")
            && call.args.len() == 1
        {
            input = call.args[0];
        }
        let Node::Ref(reference) = typed.node(input) else {
            return Err(fail("coordinate transforms require one input; group parameters in a record or vector and bind data before compiling".into()));
        };
        let name = typed.resolve(reference.name);
        let rhs =
            binding(name).ok_or_else(|| fail("the input must name a local binding".into()))?;
        if inspect::kind(typed, rhs) != BindingKind::Parameter {
            return Err(fail(
                "the transformed input must be declared with elementof".into(),
            ));
        }
        let Some(ty) = typed
            .type_of(rhs)
            .filter(|ty| crate::transforms::supported_container(ty))
        else {
            return Err(fail(
                "coordinate transforms require scalar or scalar-array leaves in records and table rows".into(),
            ));
        };
        let output = binding("outputs")
            .ok_or_else(|| fail("declare outputs before transforming a query".into()))?;
        if logdensity
            && typed.type_of(output)
                != Some(&flatppl_core::Type::Scalar(flatppl_core::ScalarType::Real))
        {
            return Err(fail(
                "a log-density transform requires one real scalar output".into(),
            ));
        }
        let supports = module.supports();
        let domain = supports
            .binding_by_name(reference.name)
            .and_then(|id| supports.valueset_of(supports.binding(id).rhs))
            .ok_or_else(|| fail("the input has no known domain".into()))?;
        let domain = Domain::of_value(typed, domain, ty);
        let chart = domain
            .chart_with_correlation_factors("point", correlation_factors)
            .map_err(fail)?;
        let registered = loop {
            let name = format!("__flatppl_coordinates_{}.flatppl", self.next_inline);
            self.next_inline += 1;
            if !self.registry.contains_key(&name) {
                break name;
            }
        };
        self.register(&registered, module)?;
        let output = if logdensity {
            let image = domain
                .chart_with_correlation_factors("image", correlation_factors)
                .map_err(fail)?;
            format!(
                "ifelse({}, _model.outputs + ({}), -inf)",
                image.valid_image, chart.log_det
            )
        } else {
            "_model.outputs".to_string()
        };
        let source = format!(
            "flatppl_compat = \"0.1\"\npoint = elementof({})\n\
             image = {}\n_model = load_module(\"{registered}\", {name} = image)\n\
             inputs = point\noutputs = {output}\n",
            chart.free, chart.constrain,
        );
        let mut unconstrained = self.parse(&source, None, None)?;
        Arc::get_mut(&mut unconstrained)
            .expect("newly instantiated chart")
            .chart_density = logdensity;
        let make = |domain: &str, expression: &str| {
            format!(
                "flatppl_compat = \"0.1\"\npoint = elementof({domain})\ninputs = point\noutputs = {expression}\n"
            )
        };
        let constrain = self.parse(&make(&chart.free, &chart.constrain), None, None)?;
        let unconstrain = self.parse(&make(&chart.domain, &chart.unconstrain), None, None)?;
        Ok(crate::TransformedQueries {
            unconstrained,
            constrain,
            unconstrain,
        })
    }

    /// Bind fixed values to declared externals in a new immutable module.
    pub fn set(
        &mut self,
        module: &LoadedModule,
        constants: &[(String, Constant)],
    ) -> Result<Arc<LoadedModule>, Diagnostic> {
        let fail = |message: String| Diagnostic::new("constants", module.source_name(), message);
        if !Arc::ptr_eq(&self.owner, &module.owner) {
            return Err(fail("the module belongs to a different context".into()));
        }
        let mut parsed = (*module.definition.parsed).clone();
        let mut declarations = Vec::new();
        let mut seen = HashSet::new();
        for (name, value) in constants {
            if !seen.insert(name.as_str()) {
                return Err(fail(format!("constant `{name}` was supplied twice")));
            }
            let bid = parsed
                .public_bindings()
                .find(|(_, b)| parsed.resolve(b.name) == name)
                .map(|(bid, _)| bid)
                .ok_or_else(|| fail(format!("no external binding named `{name}`")))?;
            if !matches!(parsed.node(parsed.binding(bid).rhs), Node::Call(c)
                if matches!(c.head, CallHead::Builtin(s) if parsed.resolve(s) == "external"))
            {
                return Err(fail(format!("`{name}` is not an unbound external")));
            }
            declarations.push((bid, parsed.binding(bid).rhs));
            let ty = module
                .typed
                .type_of(module.typed.binding(bid).rhs)
                .ok_or_else(|| fail(format!("unresolved type for `{name}`")))?;
            let value = value
                .normalized(&module.typed, ty)
                .map_err(|error| fail(format!("constant `{name}`: {error}")))?;
            let node = value.alloc(&mut parsed).map_err(fail)?;
            parsed.set_binding_rhs(bid, node);
        }
        // A newly bound size is already fixed when validating other constants
        // in this call. Remove it from the runtime inputs before inference.
        let inputs = parsed
            .public_bindings()
            .find(|(_, b)| parsed.resolve(b.name) == "inputs")
            .map(|(bid, b)| (bid, b.clone()));
        if let Some((bid, binding)) = inputs {
            let entries = match parsed.node(binding.rhs) {
                Node::Call(c) if matches!(c.head, CallHead::Builtin(s) if parsed.resolve(s) == "tuple") => {
                    c.args.to_vec()
                }
                _ => vec![binding.rhs],
            };
            let remaining: Vec<_> = entries.into_iter().filter(|&id| {
                !matches!(parsed.node(id), Node::Ref(r) if r.ns == RefNs::SelfMod && seen.contains(parsed.resolve(r.name)))
            }).collect();
            match remaining.as_slice() {
                [] => {
                    let keep = parsed
                        .bindings()
                        .filter(|(id, _)| *id != bid)
                        .map(|(id, _)| id)
                        .collect();
                    parsed.retain_bindings(&keep);
                }
                [only] => parsed.set_binding_rhs(bid, *only),
                _ => {
                    let rhs = crate::constants::call(&mut parsed, "tuple", remaining, vec![]);
                    parsed.set_binding_rhs(bid, rhs);
                }
            }
        }
        // Resolve every declaration after simultaneous substitution, including
        // dimensions supplied in this call. Keep these roots out of the snapshot.
        let mut validation = parsed.clone();
        for (i, &(_, rhs)) in declarations.iter().enumerate() {
            let name = validation.intern(&format!("<constant-domain-{i}>"));
            validation.add_binding(Binding {
                name,
                rhs,
                synthetic: true,
                public: false,
                doc: None,
            });
        }
        if let Some(d) = flatppl_infer::infer_module(&mut validation, &module.bundle, Level::Shape)
            .into_iter()
            .find(|d| d.severity == Severity::Error)
        {
            return Err(fail(d.message));
        }
        for ((name, value), (bid, declaration)) in constants.iter().zip(declarations) {
            let value = value
                .validated(&validation, declaration)
                .map_err(|error| fail(format!("constant `{name}`: {error}")))?;
            let node = value.alloc(&mut parsed).map_err(fail)?;
            parsed.set_binding_rhs(bid, node);
        }
        let identity = format!("bound:{}", self.next_inline);
        self.next_inline += 1;
        self.instantiate(Arc::new(Definition {
            identity,
            label: module.definition.label.clone(),
            source: module.definition.source.clone(),
            origin: module.definition.origin.clone(),
            parsed: Arc::new(parsed),
            imports: module.definition.imports.clone(),
            data_roots: module.definition.data_roots.clone(),
            fingerprint: OnceLock::new(),
        }))
    }

    /// Keep the bindings that `outputs` reach, transitively, in a new module.
    ///
    /// The result's source is the printed slice, so its positions index that
    /// text. Imports resolve as they did for `module`, and values bound by
    /// [`Self::set`] carry over.
    pub fn slice(
        &mut self,
        module: &LoadedModule,
        outputs: &[&str],
    ) -> Result<Arc<LoadedModule>, Diagnostic> {
        let fail = |message: String| Diagnostic::new("slice", module.source_name(), message);
        if !Arc::ptr_eq(&self.owner, &module.owner) {
            return Err(fail("the module belongs to a different context".into()));
        }
        let mut parsed = (*module.definition.parsed).clone();
        let roots = outputs
            .iter()
            .map(|name| {
                parsed
                    .public_bindings()
                    .find(|(_, b)| parsed.resolve(b.name) == *name)
                    .map(|(_, b)| b.name)
                    .ok_or_else(|| fail(format!("no public binding named `{name}`")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let keep = inspect::reachable(&parsed, &roots);
        parsed.retain_bindings(&keep);
        let source = flatppl_syntax::print(&parsed);
        let identity = format!("slice:{}", self.next_inline);
        self.next_inline += 1;
        // Data paths already name this snapshot's resolved sources. Parsing
        // refreshes spans but must not resolve those paths as new user imports.
        let parsed = flatppl_syntax::parse(&source).map_err(|error| fail(error.message))?;
        self.instantiate(Arc::new(Definition {
            identity,
            label: module.definition.label.clone(),
            source,
            origin: module.definition.origin.clone(),
            parsed: Arc::new(parsed),
            imports: module.definition.imports.clone(),
            data_roots: module.definition.data_roots.clone(),
            fingerprint: OnceLock::new(),
        }))
    }

    pub fn parse(
        &mut self,
        source: &str,
        name: Option<&str>,
        source_path: Option<&str>,
    ) -> Result<Arc<LoadedModule>, Diagnostic> {
        let logical = match name {
            Some(name) => registry_name(name)?,
            None => format!("<inline-{}>", self.next_inline),
        };
        let identity = format!("inline:{}", self.next_inline);
        self.next_inline += 1;
        let file = source_path.map(absolute_location).transpose()?;
        let label = file
            .as_ref()
            .map_or_else(|| logical.clone(), Location::display);
        let origin = Origin::Inline {
            name: logical,
            file,
        };
        let definition =
            self.definition(identity, label, source.into(), origin, &mut Vec::new())?;
        self.instantiate(definition)
    }

    /// Import a pyhf model or workspace into this context.
    ///
    /// `options` selects the measurement and whether observations are bound.
    /// The returned source is generated FlatPPL. Names, source origins, and
    /// registration follow the same rules as [`Self::parse`].
    pub fn import_pyhf(
        &mut self,
        json: &str,
        options: &PyhfOptions,
        name: Option<&str>,
        source_path: Option<&str>,
    ) -> Result<Arc<LoadedModule>, Diagnostic> {
        let module = flatppl_pyhf::read_pyhf_with(json, options).map_err(|error| {
            Diagnostic::new("pyhf", source_path.or(name).unwrap_or("<pyhf>"), error)
        })?;
        let source = flatppl_syntax::print_with(&module, flatppl_syntax::Syntax::Minimal);
        self.parse(&source, name, source_path)
    }

    pub fn load(&mut self, path: &str) -> Result<Arc<LoadedModule>, Diagnostic> {
        let location = absolute_location(path)?;
        let definition = self.file(location, None, &mut Vec::new())?;
        let module = self.instantiate(definition.clone())?;
        self.restore_registry(&definition)?;
        Ok(module)
    }

    /// Load an immutable ZIP snapshot without extracting files or reading the host filesystem.
    pub fn load_bundle(
        &mut self,
        name: &str,
        bytes: &[u8],
    ) -> Result<Arc<LoadedModule>, Diagnostic> {
        let identity = format!("memory:{}:{name}", self.next_inline);
        self.next_inline += 1;
        let bundle = Bundle::open(identity, bytes.into(), Limits::default())
            .map_err(|error| Diagnostic::new("bundle", name, error))?;
        let definition = self.archive_member(bundle, "main.flatppl", &mut Vec::new())?;
        let module = self.instantiate(definition.clone())?;
        self.restore_registry(&definition)?;
        Ok(module)
    }

    pub fn register(&mut self, name: &str, module: &LoadedModule) -> Result<(), Diagnostic> {
        let name = registry_name(name)?;
        if !Arc::ptr_eq(&self.owner, &module.owner) {
            return Err(Diagnostic::new(
                "context",
                &name,
                "the module belongs to a different context",
            ));
        }
        if self.registry.contains_key(&name) {
            return Err(Diagnostic::new(
                "context",
                &name,
                "the name is already registered; use a new context to change a definition",
            ));
        }
        self.registry.insert(name, module.definition.clone());
        self.fingerprint.take();
        Ok(())
    }

    /// Whether a name is already registered in this context.
    pub fn contains(&self, name: &str) -> bool {
        self.registry.contains_key(name)
    }

    fn instantiate(&self, definition: Arc<Definition>) -> Result<Arc<LoadedModule>, Diagnostic> {
        let mut bundle = ModuleBundle::new();
        bundle.set_root(&definition.identity);
        let mut pending = vec![definition.clone()];
        let mut seen = HashSet::new();
        while let Some(parent) = pending.pop() {
            if !seen.insert(parent.identity.clone()) {
                continue;
            }
            for (literal, child) in &parent.imports {
                bundle.insert_resolved(
                    &parent.identity,
                    literal,
                    &child.identity,
                    child.parsed.clone(),
                );
                pending.push(child.clone());
            }
        }
        let mut typed = (*definition.parsed).clone();
        let (diagnostics, bundle) =
            flatppl_infer::infer_module_with_inputs(&mut typed, bundle, Level::Shape);
        if let Some(d) = diagnostics
            .into_iter()
            .find(|d| d.severity == Severity::Error)
        {
            return Err(Diagnostic::new("infer", &definition.label, d.message).at(
                &typed,
                d.node,
                &definition.source,
            ));
        }
        Ok(Arc::new(LoadedModule {
            owner: self.owner.clone(),
            definition,
            typed,
            supports: OnceLock::new(),
            bundle,
            data: self.data.clone(),
            shared_normal_scale_score: None,
            chart_density: false,
        }))
    }

    fn definition(
        &mut self,
        identity: String,
        label: String,
        source: String,
        origin: Origin,
        stack: &mut Vec<String>,
    ) -> Result<Arc<Definition>, Diagnostic> {
        if stack.contains(&identity) {
            return Err(Diagnostic::new("resolve", &label, "cyclic module imports"));
        }
        let mut parsed = flatppl_syntax::parse(&source)
            .map_err(|e| Diagnostic::new("parse", &label, e.message).spanned(e.span, &source))?;
        let mut data_roots = Vec::new();
        crate::resolve_data_sources(&mut parsed, |literal| {
            if let Origin::Archive { bundle, member } = &origin {
                let path = bundle
                    .resolve(member, literal)
                    .map_err(|error| error.to_string())?;
                let name = bundle.data_identity_for(&path);
                self.data
                    .lock()
                    .map_err(|error| error.to_string())?
                    .entry(name.clone())
                    .or_insert_with(|| DataSource::Archive {
                        bundle: bundle.clone(),
                        member: path,
                    });
                return Ok(name);
            }
            let (base, root) = match &origin {
                Origin::File {
                    location,
                    bundle_root,
                } => (Some(location), bundle_root.as_deref()),
                Origin::Inline { file, .. } => (file.as_ref(), None),
                Origin::Archive { .. } => unreachable!(),
            };
            if root.is_some() {
                check_bundle_source(literal).map_err(|error| error.to_string())?;
            }
            let location = match base {
                Some(base) => join_source(base, literal, root.is_some()),
                None => Location::parse(literal).normalized(),
            };
            let name = location.display();
            if let (Some(root), Location::Local(path)) = (root, &location) {
                check_bundle_path(path, Some(root), &name).map_err(|error| error.to_string())?;
                data_roots.push((name.clone(), root.to_path_buf()));
            }
            Ok(name)
        })
        .map_err(|error| Diagnostic::new("load_data", &label, error))?;
        let mut literals = Vec::new();
        for i in 0..parsed.node_count() {
            if let Node::Call(c) = parsed.node(NodeId::from_usize(i))
                && matches!(c.head, CallHead::Builtin(s) if parsed.resolve(s) == "load_module")
                && let Some(literal) = flatppl_infer::module_source(&parsed, c)
                && !literals.iter().any(|value| value == literal)
            {
                literals.push(literal.to_owned());
            }
        }
        stack.push(identity.clone());
        let imports = literals
            .into_iter()
            .map(|literal| {
                self.resolve(&origin, &literal, stack)
                    .map(|d| (literal, d))
                    .map_err(|mut e| {
                        e.import_chain.insert(0, label.clone());
                        e
                    })
            })
            .collect::<Result<Vec<_>, _>>();
        stack.pop();
        Ok(Arc::new(Definition {
            identity,
            label,
            source,
            origin,
            parsed: Arc::new(parsed),
            imports: imports?,
            data_roots,
            fingerprint: OnceLock::new(),
        }))
    }

    fn resolve(
        &mut self,
        origin: &Origin,
        literal: &str,
        stack: &mut Vec<String>,
    ) -> Result<Arc<Definition>, Diagnostic> {
        if let Origin::Archive { bundle, member } = origin {
            let path = bundle
                .resolve(member, literal)
                .map_err(|error| Diagnostic::new("resolve", literal, error))?;
            return self.archive_member(bundle.clone(), &path, stack);
        }
        let Origin::Inline { name, file } = origin else {
            let Origin::File {
                location,
                bundle_root,
            } = origin
            else {
                unreachable!()
            };
            if bundle_root.is_some() {
                check_bundle_source(literal)?;
            }
            return self.file(
                join_source(location, literal, bundle_root.is_some()),
                bundle_root.clone(),
                stack,
            );
        };
        let explicit_location =
            flatppl_core::text::uri_scheme(literal).is_some() || Path::new(literal).is_absolute();
        let location = if explicit_location {
            Some(Location::parse(literal))
        } else {
            file.as_ref().map(|f| f.join(literal))
        };
        let registered = if explicit_location {
            None
        } else {
            let relative = Path::new(name)
                .parent()
                .unwrap_or(Path::new(""))
                .join(literal);
            registry_name(&relative.to_string_lossy())
                .ok()
                .and_then(|key| self.registry.get(&key))
                .cloned()
        };
        if let Some(definition) = registered {
            if let Some(Location::Local(path)) = &location
                && path.exists()
            {
                let root = if path.is_dir() {
                    Some(
                        std::fs::canonicalize(path)
                            .map_err(|e| Diagnostic::new("resolve", literal, e))?,
                    )
                } else {
                    None
                };
                let target = if root.is_some() {
                    path.join("main.flatppl")
                } else {
                    path.clone()
                };
                let canonical = std::fs::canonicalize(target)
                    .map_err(|e| Diagnostic::new("resolve", literal, e))?;
                let key = (canonical.to_string_lossy().into_owned(), root);
                let file_id = self
                    .files
                    .get(&key)
                    .map_or_else(|| file_identity(&key), |value| value.identity.clone());
                if file_id != definition.identity {
                    return Err(Diagnostic::new(
                        "resolve",
                        literal,
                        "ambiguous registered and file source",
                    ));
                }
            }
            return Ok(definition);
        }
        match location {
            Some(location) => self.file(location, None, stack),
            None => Err(Diagnostic::new(
                "resolve",
                literal,
                "no registered module; provide source_path for relative file imports",
            )),
        }
    }

    fn file(
        &mut self,
        mut location: Location,
        mut bundle_root: Option<PathBuf>,
        stack: &mut Vec<String>,
    ) -> Result<Arc<Definition>, Diagnostic> {
        if bundle_root.is_none() {
            location = location.normalized();
        }
        let archive = location.name().to_ascii_lowercase().ends_with(".zip");
        let requested = location.display();
        let request_key = (requested.clone(), bundle_root.clone());
        if let Some(definition) = self.files.get(&request_key) {
            return Ok(definition.clone());
        }
        if let Location::Local(path) = &location {
            let path = if path.is_dir() {
                let directory = std::fs::canonicalize(path)
                    .map_err(|e| Diagnostic::new("resolve", &requested, e))?;
                check_bundle_path(&directory, bundle_root.as_deref(), &requested)?;
                bundle_root = Some(directory);
                path.join("main.flatppl")
            } else {
                path.clone()
            };
            location = Location::Local(
                std::fs::canonicalize(path)
                    .map_err(|e| Diagnostic::new("resolve", &requested, e))?,
            );
            if let Location::Local(path) = &location {
                check_bundle_path(path, bundle_root.as_deref(), &requested)?;
            }
        }
        let label = location.display();
        let key = (label.clone(), bundle_root.clone());
        if let Some(definition) = self.files.get(&key).cloned() {
            self.files.insert(request_key, definition.clone());
            return Ok(definition);
        }
        let identity = file_identity(&key);
        if archive {
            let mut cache = Cache::from_env();
            cache.set_offline(true);
            let bytes = Resolver::new(cache, &OfflineFetcher, &DenyAll)
                .read(&location)
                .map_err(|error| Diagnostic::new("resolve", &label, error))?;
            let bundle = Bundle::open(label.clone(), bytes.into(), Limits::default())
                .map_err(|error| Diagnostic::new("bundle", &label, error))?;
            let definition = self.archive_member(bundle, "main.flatppl", stack)?;
            self.files.insert(key, definition.clone());
            self.files.insert(request_key, definition.clone());
            return Ok(definition);
        }
        let source = if let Some(source) = self.sources.get(&label) {
            source.clone()
        } else {
            let mut cache = Cache::from_env();
            cache.set_offline(true);
            let resolver = Resolver::new(cache, &OfflineFetcher, &DenyAll);
            let bytes = resolver
                .read(&location)
                .map_err(|e| Diagnostic::new("resolve", &label, e))?;
            let source =
                String::from_utf8(bytes).map_err(|e| Diagnostic::new("parse", &label, e))?;
            self.sources.insert(label.clone(), source.clone());
            source
        };
        let definition = self.definition(
            identity,
            label,
            source,
            Origin::File {
                location,
                bundle_root,
            },
            stack,
        )?;
        self.files.insert(key, definition.clone());
        self.files.insert(request_key, definition.clone());
        Ok(definition)
    }

    fn archive_member(
        &mut self,
        mut bundle: Bundle,
        path: &str,
        stack: &mut Vec<String>,
    ) -> Result<Arc<Definition>, Diagnostic> {
        let fail = |error| Diagnostic::new("bundle", &bundle.identity_for(path), error);
        let mut member = bundle.resolve("", path).map_err(fail)?;
        if bundle.is_dir(&member).map_err(fail)? {
            bundle = bundle.subdirectory(&member).map_err(fail)?;
            member = bundle.entrypoint().to_owned();
        } else if member.to_ascii_lowercase().ends_with(".zip") {
            bundle = bundle.nested(&member).map_err(fail)?;
            member = bundle.entrypoint().to_owned();
        }
        let label = bundle.identity_for(&member);
        let key = (label.clone(), None);
        if let Some(definition) = self.files.get(&key) {
            return Ok(definition.clone());
        }
        let bytes = bundle
            .read(&member)
            .map_err(|error| Diagnostic::new("bundle", &label, error))?;
        let source = std::str::from_utf8(&bytes)
            .map_err(|error| Diagnostic::new("parse", &label, error))?
            .to_owned();
        let definition = self.definition(
            label.clone(),
            label,
            source,
            Origin::Archive { bundle, member },
            stack,
        )?;
        self.files.insert(key, definition.clone());
        Ok(definition)
    }
}

fn file_identity(key: &(String, Option<PathBuf>)) -> String {
    format!("file:{key:?}")
}

fn check_bundle_source(source: &str) -> Result<(), Diagnostic> {
    if Path::new(source).is_absolute()
        || flatppl_core::text::uri_scheme(source).is_some()
        || source.contains('\\')
    {
        Err(Diagnostic::new(
            "resolve",
            source,
            "bundle sources must be relative paths using `/`",
        ))
    } else {
        Ok(())
    }
}

fn join_source(base: &Location, source: &str, contained: bool) -> Location {
    if contained && let Location::Local(path) = base {
        // Physical canonicalization must follow links before processing `..`.
        Location::Local(path.parent().unwrap_or(Path::new("")).join(source))
    } else {
        base.join(source).normalized()
    }
}

fn check_bundle_path(path: &Path, root: Option<&Path>, label: &str) -> Result<(), Diagnostic> {
    if root.is_some_and(|root| !path.starts_with(root)) {
        return Err(Diagnostic::new(
            "resolve",
            label,
            "relative import escapes its bundle root",
        ));
    }
    Ok(())
}

fn absolute_location(source: &str) -> Result<Location, Diagnostic> {
    let location = Location::parse(source);
    match location {
        Location::Local(path) if path.is_relative() => Ok(Location::Local(
            std::env::current_dir()
                .map_err(|e| Diagnostic::new("resolve", source, e))?
                .join(path),
        )
        .normalized()),
        location => Ok(location.normalized()),
    }
}

fn registry_name(name: &str) -> Result<String, Diagnostic> {
    let mut parts = Vec::new();
    for part in Path::new(name).components() {
        match part {
            Component::Normal(p) => parts.push(p.to_string_lossy().into_owned()),
            Component::CurDir => {}
            Component::ParentDir if !parts.is_empty() => {
                parts.pop();
            }
            _ => {
                return Err(Diagnostic::new(
                    "context",
                    name,
                    "registry names must stay within the context's relative namespace",
                ));
            }
        }
    }
    if parts.is_empty() || flatppl_core::text::uri_scheme(name).is_some() {
        return Err(Diagnostic::new(
            "context",
            name,
            "expected a nonempty relative registry name",
        ));
    }
    Ok(parts.join("/"))
}

pub(crate) fn resolve_ref(module: &Module, mut id: NodeId) -> NodeId {
    let mut seen = HashSet::new();
    while seen.insert(id) {
        if let Node::Ref(r) = module.node(id)
            && r.ns == RefNs::SelfMod
            && let Some(b) = module.binding_by_name(r.name)
        {
            id = module.binding(b).rhs;
        } else {
            break;
        }
    }
    id
}
