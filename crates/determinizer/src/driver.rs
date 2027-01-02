//! Greedy legalizer driver: repeatedly scans for measure-layer nodes, applies the
//! first matching rewrite rule, and loops until the module is FlatPDL-conformant
//! or no rule applies (refusal).
//!
//! **Task 2 rules implemented here:**
//! - β-law: `lawof(draw ?m)` → `?m`   (spec §04 identity)
//! - refuse-everything-else: any other measure-layer construct → `RefuseError`
//!
//! Task 3+ will add `logdensityof` lowering and combinator rules; the dispatch
//! table (`apply_rule`) is the single extension point.

use crate::refuse::RefuseError;
use flatppl_core::BuiltinId;
use flatppl_core::graph;
pub(crate) use flatppl_core::graph::rebuild_with_children;
use flatppl_core::{BindingId, CallHead, Idx, Module, Node, NodeId, Scalar, Symbol};
use flatppl_infer::ModuleBundle;
use flatppl_optimise::RulePolicy;

/// The measure-algebra vocabulary: op names whose presence signals a node that
/// must be eliminated before the module is FlatPDL-conformant. This list matches
/// the spec §04 / §06 measure-layer operations listed in the task brief.
const MEASURE_VOCAB: &[BuiltinId] = &[
    BuiltinId::Draw,
    BuiltinId::Lawof,
    BuiltinId::Kernelof,
    BuiltinId::Joint,
    BuiltinId::Iid,
    BuiltinId::Jointchain,
    BuiltinId::Kchain,
    BuiltinId::Markovchain,
    BuiltinId::Kscan,
    BuiltinId::Superpose,
    BuiltinId::Weighted,
    BuiltinId::Logweighted,
    BuiltinId::Normalize,
    BuiltinId::Tilt,
    BuiltinId::Truncate,
    BuiltinId::Pushfwd,
    BuiltinId::Locscale,
    BuiltinId::Bayesupdate,
    BuiltinId::Disintegrate,
    BuiltinId::Restrict,
    BuiltinId::Logdensityof,
    BuiltinId::Densityof,
    BuiltinId::Rand,
    // `totalmass` is OUT of FlatPDL: it is a query op that takes a measure, which
    // is no longer a value (see ARCHITECTURE.md "Lowering" and the FlatPDL boundary in
    // this crate's `lib.rs` header). It must be eliminated (refused, in this MVP) like
    // any other measure-layer op — never emitted.
    BuiltinId::Totalmass,
    BuiltinId::Likelihoodof,
    BuiltinId::JointLikelihood,
];

/// Transform `m` into a FlatPDL-conformant module, or return the first construct
/// that cannot be legalized.
///
/// Works on a clone of `m`; the original is not modified. Resolves only
/// same-module refs — a cross-module (`load_module`) measure ref refuses. For a
/// model with loaded dependencies, use [`determinize_with`] and supply the
/// dependency bundle.
pub fn determinize(m: &Module) -> Result<Module, RefuseError> {
    determinize_with_roots(m, &ModuleBundle::new(), None)
}

/// Like [`determinize`], but resolves cross-module (`load_module`) measure refs
/// against `bundle` — the same `ModuleBundle` the host assembled for inference
/// (path → parsed dependency `Module`). A `(%ref <alias> member)` reaching a
/// measure/likelihood-kernel position is grafted from the loaded submodule into
/// the host and then lowered like any local measure (see
/// [`crate::crossmodule`]). With an empty bundle this is byte-identical to
/// [`determinize`] for every self-contained model.
///
/// Works on a clone of `m`; the original is not modified.
pub fn determinize_with(m: &Module, bundle: &ModuleBundle) -> Result<Module, RefuseError> {
    determinize_with_roots(m, bundle, None)
}

/// Like [`determinize_with`], but when `roots` is `Some`, runs root-based DCE
/// (Pass 4-A) after canonicalization: only bindings reachable from
/// the requested-output `roots` survive in the returned module. `roots = None`
/// keeps every binding — byte-identical to [`determinize_with`]
/// (backward-compatible).
///
/// Works on a clone of `m`; the original is not modified.
pub fn determinize_with_roots(
    m: &Module,
    bundle: &ModuleBundle,
    roots: Option<&[Symbol]>,
) -> Result<Module, RefuseError> {
    determinize_with_options(m, bundle, roots, &crate::LoweringOptions::default())
}

/// Transform `m` using the host's lowering options, including retained standard
/// functions and intact `rand` tuples. Defaults preserve ordinary lowering.
pub fn determinize_with_options(
    m: &Module,
    bundle: &ModuleBundle,
    roots: Option<&[Symbol]>,
    options: &crate::LoweringOptions<'_>,
) -> Result<Module, RefuseError> {
    determinize_with_options_and_rules(m, bundle, roots, options, &RulePolicy::default())
}

/// The lowered stage of the portable rules, typed, or `None` when it changes
/// nothing. It runs after the sufficient-statistics reductions, which read the
/// laws it rewrites. A caller that runs those reductions after determinizing,
/// such as likelihood preparation, determinizes with `disable_lowered_stage`
/// and calls this on the reduced module.
pub fn lowered_stage(
    module: &Module,
    options: &crate::LoweringOptions<'_>,
    rules: &RulePolicy,
) -> Option<Module> {
    if options.disable_optimizations || options.disable_lowered_stage {
        return None;
    }
    let mut lowered = flatppl_optimise::optimise_lowered_with_statistics(
        module,
        None,
        rules,
        !options.disable_sufficient_statistics,
    )?;
    let _ = flatppl_infer::infer(&mut lowered);
    Some(lowered)
}

/// Transform `m` using a caller-selected policy for portable egglog rewrites.
pub fn determinize_with_options_and_rules(
    m: &Module,
    bundle: &ModuleBundle,
    roots: Option<&[Symbol]>,
    options: &crate::LoweringOptions<'_>,
    rules: &RulePolicy,
) -> Result<Module, RefuseError> {
    determinize_inner(m, bundle, roots, options, None, None, rules, Mode::Ordinary)
}

/// Lower a grafted numeric query for source AD. Run the portable source
/// rewrites while preserving the lowered graph for differentiation.
pub fn determinize_before_ad(m: &Module, roots: &[Symbol]) -> Result<Module, RefuseError> {
    let options = crate::LoweringOptions {
        disable_optimizations: true,
        ..Default::default()
    };
    determinize_inner(
        m,
        &ModuleBundle::new(),
        Some(roots),
        &options,
        None,
        None,
        &RulePolicy::default(),
        Mode::BeforeAd,
    )
}

/// Lower measure queries before expression differentiation, preserving graph
/// boundaries and draws until the derivative requests have consumed them.
/// The returned graph still requires ordinary determinization after AD.
pub fn prepare_graph_requests(
    module: &Module,
    bundle: &ModuleBundle,
    roots: Option<&[Symbol]>,
    options: &crate::LoweringOptions<'_>,
    rules: &RulePolicy,
) -> Result<Module, RefuseError> {
    let options = crate::LoweringOptions {
        disable_optimizations: true,
        disable_sufficient_statistics: true,
        ..*options
    };
    determinize_inner(
        module,
        bundle,
        roots,
        &options,
        None,
        None,
        rules,
        Mode::GraphRequests,
    )
}

/// Trace the actual lowering-time reductions without changing the result.
pub fn determinize_with_options_and_report(
    m: &Module,
    bundle: &ModuleBundle,
    roots: Option<&[Symbol]>,
    options: &crate::LoweringOptions<'_>,
    report: &mut crate::ReductionReport,
) -> Result<Module, RefuseError> {
    determinize_with_options_report_and_rules(
        m,
        bundle,
        roots,
        options,
        report,
        &RulePolicy::default(),
    )
}

/// Trace lowering-time reductions with a caller-selected egglog rule policy.
pub fn determinize_with_options_report_and_rules(
    m: &Module,
    bundle: &ModuleBundle,
    roots: Option<&[Symbol]>,
    options: &crate::LoweringOptions<'_>,
    report: &mut crate::ReductionReport,
    rules: &RulePolicy,
) -> Result<Module, RefuseError> {
    determinize_inner(
        m,
        bundle,
        roots,
        options,
        Some(report),
        None,
        rules,
        Mode::Ordinary,
    )
}

/// Inspect source measures after dependency resolution and inference, before
/// query lowering. Track returned identities through copies and sampled outputs.
pub fn determinize_with_sampling_report(
    m: &Module,
    bundle: &ModuleBundle,
    roots: Option<&[Symbol]>,
    options: &crate::LoweringOptions<'_>,
    reductions: &mut crate::ReductionReport,
    inspect: &mut dyn SamplingObserver,
) -> Result<Module, RefuseError> {
    determinize_with_sampling_report_and_rules(
        m,
        bundle,
        roots,
        options,
        reductions,
        inspect,
        &RulePolicy::default(),
    )
}

/// Trace sampled measure identities with a caller-selected egglog rule policy.
pub fn determinize_with_sampling_report_and_rules(
    m: &Module,
    bundle: &ModuleBundle,
    roots: Option<&[Symbol]>,
    options: &crate::LoweringOptions<'_>,
    reductions: &mut crate::ReductionReport,
    inspect: &mut dyn SamplingObserver,
    rules: &RulePolicy,
) -> Result<Module, RefuseError> {
    determinize_inner(
        m,
        bundle,
        roots,
        options,
        Some(reductions),
        Some(inspect),
        rules,
        Mode::Ordinary,
    )
}

/// Observe the same source and instantiated measures consumed by lowering.
pub trait SamplingObserver {
    fn source_measures(&mut self, m: &Module) -> Vec<NodeId>;
    fn sampled_measures(&mut self, m: &Module, owner: Symbol, measures: &[NodeId]);
}

struct SamplingInspection<'a> {
    observer: Option<&'a mut dyn SamplingObserver>,
    refresh: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Ordinary,
    BeforeAd,
    GraphRequests,
}

#[allow(clippy::too_many_arguments)]
fn determinize_inner(
    m: &Module,
    bundle: &ModuleBundle,
    roots: Option<&[Symbol]>,
    options: &crate::LoweringOptions<'_>,
    mut report: Option<&mut crate::ReductionReport>,
    mut observer: Option<&mut dyn SamplingObserver>,
    rules: &RulePolicy,
    mode: Mode,
) -> Result<Module, RefuseError> {
    let graph_requests = mode == Mode::GraphRequests;
    let mut work = m.clone();
    let mut imports = crate::crossmodule::GraftState::default();

    // Cross-module alias resolution pre-pass: resolve every top-level
    // host binding whose RHS is a bare cross-module `(%ref <alias> member)` ref IN
    // PLACE — graft the referenced submodule subtree into the host and rewrite the
    // alias binding's RHS to the grafted-local root, deduplicated across the whole
    // pass. This makes the host self-contained (no `RefNs::Module` ref among the
    // resolved aliases) BEFORE the measure-reduction loop, so the loop and the
    // density lowering (including the variate destructuring, which follows only
    // `SelfMod` refs) run collision-free. A self-contained model has no such
    // bindings, so this is a no-op there.
    crate::crossmodule::resolve_crossmodule_aliases(&mut work, bundle, &mut imports)?;

    // Lower local §09 functions before the application-graft guards. Their
    // unused arguments may contain module refs that root-based DCE will drop.
    crate::stdfn::lower_std_module_functions(&mut work, options)?;

    // Resolve imported callees and arguments before measure lowering.
    let app_bindings: Vec<_> = work.bindings().map(|(bid, b)| (bid, b.rhs)).collect();
    let mut grafted_application = false;
    for (bid, rhs) in app_bindings {
        if let Some(rebuilt) =
            crate::density::graft_kernel_application_callee(&mut work, rhs, bundle, &mut imports)?
        {
            work.set_binding_rhs(bid, rebuilt);
            grafted_application = true;
        }
    }
    if grafted_application {
        crate::stdfn::lower_std_module_functions(&mut work, options)?;
    }
    crate::canon::normalize_call_wrappers(&mut work);
    if let Err(error) = (if graph_requests {
        Ok(())
    } else {
        crate::free_draw::refuse_measure_roots(&work, roots)
    })
    .and_then(|()| crate::free_draw::refuse_free_draws(&work, roots))
    {
        if let Some(observer) = observer.as_mut() {
            let _ = flatppl_infer::infer(&mut work);
            let _ = observer.source_measures(&work);
        }
        return Err(error);
    }

    let mut specialize_sequences = true;
    let mut optimise_source = !options.disable_optimizations || mode == Mode::BeforeAd;
    let mut has_mass_queries = false;
    let mut sampling = SamplingInspection {
        observer,
        refresh: true,
    };
    loop {
        // Re-run inference (idempotent) so type / phase tables are fresh.
        let _ = flatppl_infer::infer(&mut work);
        // Requested outputs are not the full set of source dependencies until
        // every query has consumed its draw provenance.
        if std::mem::take(&mut optimise_source)
            && let Some(optimised) = flatppl_optimise::optimise_with_rules(
                &work,
                None,
                flatppl_optimise::Profile::Portable,
                rules,
            )
        {
            work = optimised;
        }
        if std::mem::take(&mut sampling.refresh)
            && let Some(observer) = sampling.observer.as_mut()
        {
            let origins = observer.source_measures(&work);
            work.trace_sample_origins(origins.into_iter());
        }
        // A closed built-in measure in a primitive's kernel slot splits into its
        // kernel and input (spec §07).
        if crate::primitives::split_measure_kernels(&mut work) {
            // The split leaves a named measure unreferenced.
            if let Some(roots) = roots {
                crate::canon::retain_reachable(&mut work, roots);
            } else {
                sweep_dead_measure_bindings(&mut work);
            }
            continue;
        }
        if specialize_sequences {
            specialize_sequences = false;
            let applied = rewrite_calls(&mut work, |m, id| {
                Ok(crate::density::apply_deferred_score(m, id))
            })?;
            if crate::density::broadcast::specialize_sequence_parameters(&mut work) || applied {
                // No query has pinned latent provenance yet. Drop generic
                // helpers whose object inputs were specialized at their uses.
                if let Some(roots) = roots {
                    crate::canon::retain_reachable(&mut work, roots);
                } else {
                    sweep_dead_measure_bindings(&mut work);
                }
                let _ = flatppl_infer::infer(&mut work);
            }
        }

        // Once every query has consumed its declared draw provenance, named
        // deterministic intermediates may also be dead. Prune their draws
        // before the generic scan can reject an unreachable measure node.
        if let Some(roots) = roots
            && find_op_node(
                &work,
                &[
                    BuiltinId::Logdensityof,
                    BuiltinId::Densityof,
                    BuiltinId::Totalmass,
                    BuiltinId::Rand,
                ],
            )
            .is_none()
        {
            // Applying an explicit stochastic boundary can remove the final
            // draw dependency from a deterministic derived-value query.
            if crate::canon::inline_user_calls(&mut work) {
                let _ = flatppl_infer::infer(&mut work);
            }
            crate::canon::retain_reachable(&mut work, roots);
        }

        // `get(disintegrate(…), i)` and `restrict` desugar first, one rewrite per
        // pass, so a `logdensityof`/`bayesupdate` never consumes them (see
        // `desugar_restrict_or_disintegrate_once`).
        if desugar_restrict_or_disintegrate_once(&mut work, true)? {
            sampling.refresh = true;
            continue;
        }

        // Check for measure-layer nodes.
        let target = find_measure_node(&work, graph_requests);

        match target {
            None => {
                // Call inlining is still required to reach FlatPDL when the
                // caller requests the graph before optimization.
                if options.disable_optimizations {
                    // Specializing a sequence callback can expose another
                    // applied callable, and inlining can expose a sequence.
                    for _ in 0..12 {
                        let inlined = crate::canon::inline_user_calls(&mut work);
                        if inlined {
                            let _ = flatppl_infer::infer(&mut work);
                        }
                        let specialized =
                            crate::density::broadcast::specialize_callable_sequences(&mut work);
                        if !inlined && !specialized {
                            break;
                        }
                        if specialized {
                            let _ = flatppl_infer::infer(&mut work);
                        }
                    }
                    if let Some(roots) = roots {
                        crate::canon::retain_reachable(&mut work, roots);
                    }
                } else {
                    crate::canon::canonicalize(&mut work, roots);
                }
                if work.has_volume_subtractions() {
                    let mut pass = crate::volume::Stabilize::new(&work);
                    if rewrite_calls(&mut work, |m, id| Ok(pass.rewrite(m, id)))? {
                        let _ = flatppl_infer::infer(&mut work);
                    }
                }
                if has_mass_queries && crate::log_mass::lower(&mut work) {
                    if let Some(roots) = roots {
                        crate::canon::retain_reachable(&mut work, roots);
                    }
                    let _ = flatppl_infer::infer(&mut work);
                }
                // Closed inner integrals need their own binding before the
                // nonnested-integral check, including on the AD input path.
                if options.disable_optimizations
                    && options.numerical_integrals
                    && crate::canon::hoist_integrals(&mut work)
                {
                    let _ = flatppl_infer::infer(&mut work);
                }
                if !options.disable_optimizations && !options.disable_sufficient_statistics {
                    crate::sufficient_statistics_for_target(
                        &mut work,
                        options.share_normal_scale,
                        report.as_deref_mut(),
                    );
                } else if let Some(report) = report.as_deref_mut() {
                    report.record_disabled(&work);
                }
                // After the reductions, which read the laws the lowered rules
                // rewrite, and before conformance, which the rewrite must pass.
                if let Some(lowered) = lowered_stage(&work, options, rules) {
                    work = lowered;
                }
                if graph_requests {
                    let _ = flatppl_infer::infer(&mut work);
                    crate::graph_calls::specialize(&mut work);
                    if let Some(roots) = roots {
                        crate::canon::retain_reachable(&mut work, roots);
                    }
                    return Ok(work);
                }
                match crate::is_flatpdl_with_options(&work, options) {
                    Ok(()) => return Ok(work),
                    Err(violations) => {
                        // Simplification must discard unused arguments and
                        // bindings before nested import guards can refuse them.
                        if graft_application_callees(&mut work, bundle, &mut imports)?
                            || crate::crossmodule::resolve_crossmodule_values(
                                &mut work,
                                bundle,
                                &mut imports,
                            )?
                        {
                            crate::stdfn::lower_std_module_functions(&mut work, options)?;
                            sampling.refresh = true;
                            continue;
                        }
                        // Residual conformance issue not covered by the
                        // measure-vocab scan (e.g. a stochastic-phase Ref that
                        // slipped through). Report the first violation as a
                        // refusal so the caller gets a clear signal.
                        let v = &violations[0];
                        return Err(RefuseError {
                            node: v.node,
                            construct: format!("{:?}", v.kind),
                            reason: v.reason.clone(),
                        });
                    }
                }
            }
            Some((bid, node_id)) => {
                has_mass_queries |= is_op(&work, node_id, BuiltinId::Totalmass);
                if let Err(error) = apply_rule(
                    &mut work,
                    bid,
                    node_id,
                    bundle,
                    &mut imports,
                    options,
                    &mut sampling,
                ) {
                    if !needs_posterior_operands(&work, node_id)
                        || !crate::crossmodule::resolve_crossmodule_values(
                            &mut work,
                            bundle,
                            &mut imports,
                        )?
                    {
                        return Err(error);
                    }
                    // Inspect locally constructed updates after imported operands have types.
                    crate::stdfn::lower_std_module_functions(&mut work, options)?;
                    sampling.refresh = true;
                }
                // Loop: re-scan after the rewrite.
            }
        }
    }
}

fn needs_posterior_operands(m: &Module, id: NodeId) -> bool {
    match crate::density::builtin_op(m, id) {
        Some(BuiltinId::Totalmass) => true,
        Some(BuiltinId::Logdensityof | BuiltinId::Densityof) => {
            let Node::Call(call) = m.node(id) else {
                return false;
            };
            call.args.first().is_some_and(|&measure| {
                is_op(
                    m,
                    flatppl_core::graph::resolve_ref(m, measure).0,
                    BuiltinId::Normalize,
                )
            })
        }
        _ => false,
    }
}

/// Visit each shared node once, without adding a recursion-depth limit.
/// Only callees cross the boundary; the existing argument guards still apply.
fn graft_application_callees(
    m: &mut Module,
    bundle: &ModuleBundle,
    imports: &mut crate::crossmodule::GraftState,
) -> Result<bool, RefuseError> {
    rewrite_calls(m, |m, id| {
        crate::density::graft_kernel_application_callee(m, id, bundle, imports)
    })
}

/// Split a private query into its values and the §07 assertions that must
/// succeed before using them. Normalize keyword and aggregate calls first.
/// The bottom-up walk keeps nested checks, even inside another condition.
#[must_use = "the host must validate every condition before using the query"]
pub fn extract_checks(m: &mut Module) -> Result<Vec<NodeId>, RefuseError> {
    if crate::canon::normalize_call_wrappers(m) {
        // A normalized load_data call needs its domain before the host reads it.
        let _ = flatppl_infer::infer(m);
    }
    let mut conditions = Vec::new();
    rewrite_calls(m, |m, id| {
        let Some(call) = graph::expect_call(m, id, BuiltinId::Checked) else {
            return Ok(None);
        };
        let [value, condition] = *call.args else {
            return Err(crate::density::refuse(
                id,
                m,
                "`checked` needs a value and a condition",
            ));
        };
        conditions.push(condition);
        Ok(Some(value))
    })?;
    Ok(conditions)
}

fn rewrite_calls(
    m: &mut Module,
    mut rewrite: impl FnMut(&mut Module, NodeId) -> Result<Option<NodeId>, RefuseError>,
) -> Result<bool, RefuseError> {
    let bindings: Vec<_> = m.bindings().map(|(bid, b)| (bid, b.rhs)).collect();
    let mut mapped: Vec<Option<NodeId>> = vec![None; m.node_count()];
    let mut stack = Vec::new();
    let mut changed = false;
    for (bid, root) in bindings {
        stack.push((root, false));
        while let Some((id, finish)) = stack.pop() {
            if mapped[id.index()].is_some() {
                continue;
            }
            if !finish {
                stack.push((id, true));
                m.for_each_child(id, |child| stack.push((child, false)));
                continue;
            }
            let children = m.node(id).children();
            let replacements: Vec<_> = children
                .iter()
                .map(|child| mapped[child.index()].expect("children precede parents"))
                .collect();
            let mut rhs = if children == replacements {
                id
            } else {
                rebuild_with_children(m, id, &replacements)
            };
            // References keep their identity; their binding roots are visited
            // separately, including bindings that occur later in source order.
            if let Some(replacement) = rewrite(m, rhs)? {
                rhs = replacement;
                changed = true;
            }
            mapped[id.index()] = Some(rhs);
        }
        let rhs = mapped[root.index()].expect("binding root visited");
        if rhs != root {
            m.set_binding_rhs(bid, rhs);
        }
    }
    Ok(changed)
}

/// Scan bindings for the next measure-layer node to reduce. Returns
/// `(binding_id, node_id)` of the chosen node.
///
/// **Two-pass, query-first.** A `logdensityof`/`densityof` query pins the latent
/// `draw`s it scores (it rewrites their bindings to the scored value), so it must
/// fire *before* those bare `draw` bindings are reached and refused: a draw
/// consumed by a density query is reducible *through* that query, not on its own.
/// So we first look for any `logdensityof`/`densityof` node (scanning bindings in
/// source order, outermost-first), and only if neither exists fall back to the
/// general outermost-measure scan (β-law `lawof`, or a refusal target). Without
/// this, the source-order scan would hit a `draw` binding first and refuse before
/// the query that would have legalised it — the exact misleading-refuse-citing-
/// `draw` regression a `densityof` query over a `draw` binding hit before this
/// probe covered it too (only `logdensityof` was probed).
///
/// **`rand` gets the same early-probe treatment**, for the identical reason: a
/// `rand(lawof(record(x = x)), rng)` query samples (and thereby legalises) the
/// `x = draw(...)` binding it closes over, so it must fire before the
/// source-order scan reaches that `draw` binding on its own and refuses it.
fn find_measure_node(m: &Module, graph_requests: bool) -> Option<(BindingId, NodeId)> {
    // `logdensityof` and `densityof` share the same query-first priority: a
    // `densityof(M, v)` pins latent draws exactly like `logdensityof(M, v)` does
    // (`densityof` lowers via the same core dispatch, wrapped in `exp`), so both
    // op names must be probed here before the general scan reaches a `draw`.
    // Apply an enclosing callback before lowering queries whose measure object
    // is still one of that callback's unbound inputs.
    for ops in [
        &[
            BuiltinId::Logdensityof,
            BuiltinId::Densityof,
            BuiltinId::Totalmass,
        ][..],
        &[BuiltinId::Rand][..],
    ] {
        if let Some(hit) = find_op_node_in_scope(m, ops, true, graph_requests) {
            return Some(hit);
        }
    }
    if let Some(hit) = find_op_node_in_scope(
        m,
        &[
            BuiltinId::Logdensityof,
            BuiltinId::Densityof,
            BuiltinId::Totalmass,
        ],
        false,
        graph_requests,
    ) {
        return Some(hit);
    }
    if let Some(hit) = find_op_node_in_scope(m, &[BuiltinId::Rand], false, graph_requests) {
        return Some(hit);
    }
    find_op_node_in_scope(m, &[BuiltinId::LogIntervalMass], false, graph_requests).or_else(|| {
        find_node_in_scope(m, false, graph_requests, |id| {
            is_measure_layer(m, id)
                && !(graph_requests && is_op(m, id, BuiltinId::Draw))
                && !(graph_requests && crate::kernel::contains_graph_request(m, id))
        })
    })
}

/// Find the first node (outermost, BFS) whose builtin head is named one of
/// `ops`, including broadcast density queries, scanning bindings in source order.
fn find_op_node(m: &Module, ops: &[BuiltinId]) -> Option<(BindingId, NodeId)> {
    find_op_node_in_scope(m, ops, false, false)
}

fn find_op_node_in_scope(
    m: &Module,
    ops: &[BuiltinId],
    skip_reified: bool,
    graph_requests: bool,
) -> Option<(BindingId, NodeId)> {
    let density_queries =
        ops.contains(&BuiltinId::Logdensityof) || ops.contains(&BuiltinId::Densityof);
    find_node_in_scope(m, skip_reified, false, |id| {
        (matches!(m.node(id), Node::Call(c)
            if matches!(c.head, CallHead::Builtin(op) if ops.contains(&op)))
            || (density_queries
                && crate::density::broadcast_query_head(m, id)
                    .is_some_and(|head| ops.contains(&head)))
            || (ops.contains(&BuiltinId::Totalmass)
                && crate::density::integral::log_stable_interval_query(m, id).is_some()))
            && (!graph_requests || !crate::kernel::contains_graph_request(m, id))
    })
}

/// Search each binding breadth-first, preserving source order. A node's match
/// is independent of its path, so revisit neither shared nodes nor their children.
/// The module stays immutable for this scan; the next rewrite gets a fresh cache.
pub(crate) fn find_node(
    m: &Module,
    matches: impl Fn(NodeId) -> bool,
) -> Option<(BindingId, NodeId)> {
    find_node_in_scope(m, false, false, matches)
}

fn find_node_in_scope(
    m: &Module,
    skip_reified: bool,
    skip_draws: bool,
    matches: impl Fn(NodeId) -> bool,
) -> Option<(BindingId, NodeId)> {
    let mut seen = vec![false; m.node_count()];
    let mut queue = Vec::new();
    for (bid, binding) in m.bindings() {
        queue.clear();
        queue.push(binding.rhs);
        let mut qi = 0;
        while qi < queue.len() {
            let id = queue[qi];
            qi += 1;
            if seen[id.index()] {
                continue;
            }
            seen[id.index()] = true;
            if matches(id) {
                return Some((bid, id));
            }
            if skip_reified && matches!(m.node(id), Node::Call(c) if c.is_reification()) {
                continue;
            }
            if skip_draws && is_op(m, id, BuiltinId::Draw) {
                continue;
            }
            m.for_each_child(id, |child| queue.push(child));
        }
    }
    None
}

/// Scan bindings (source order) for the first `get(disintegrate(…), i)` node —
/// the highest-priority driver target. Eliminating this `get` into the structural
/// disintegration split (`split_disintegrate`) must precede the `logdensityof`
/// scan: a `disintegrate` tuple is consumed by `forward_kernel = get(D, 1)` /
/// `prior = get(D, 2)`, and if the density query lowered first it would reach the
/// still-present `get` through the primitive-constructor path and refuse.
fn find_get_disintegrate(m: &Module) -> Option<(BindingId, NodeId)> {
    find_node(m, |id| match_get_disintegrate(m, id).is_some())
}

/// Match `get(D, i)` where `D` resolves (through a `(%ref self …)` alias chain) to a
/// `disintegrate(…)` call. Returns `(disintegrate_node, i)` — the resolved
/// disintegrate call node and the 1-based tuple index literal — or `None` when
/// the node is not a well-formed `get` over a disintegrate.
fn match_get_disintegrate(m: &Module, node: NodeId) -> Option<(NodeId, i64)> {
    let Node::Call(c) = m.node(node) else {
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    if sym != BuiltinId::Get || c.args.len() != 2 || !c.named.is_empty() {
        return None;
    }
    // arg0 must resolve (through its alias chain) to a `disintegrate(…)` call.
    let (target, _) = crate::density::resolve_ref(m, c.args[0]);
    if crate::density::builtin_op(m, target) != Some(BuiltinId::Disintegrate) {
        return None;
    }
    // arg1 is the 1-based tuple index literal (`get(tmp, k+1)`, syntax/parser.rs).
    let Node::Lit(Scalar::Int(i)) = m.node(c.args[1]) else {
        return None;
    };
    Some((target, *i))
}

/// Desugar every `get(disintegrate(…), i)` and `restrict(M, x)` in `m` into the
/// structural measure terms of spec §06 "Structural disintegration" and
/// "Measure restriction": the kernel or marginal of the split, and
/// `bayesupdate(likelihoodof(kernel, x), marginal)`. The result stays at the
/// measure level and is re-inferred. Returns whether anything changed. A shape
/// outside the explicit structural case refuses.
///
/// No binding is removed. The joint `lawof` and the `disintegrate` tuple
/// bindings stay, unreferenced, so every binding a caller may target survives.
pub fn desugar_restrict_and_disintegrate(m: &mut Module) -> Result<bool, RefuseError> {
    let mut changed = false;
    loop {
        let _ = flatppl_infer::infer(m);
        if !desugar_restrict_or_disintegrate_once(m, false)? {
            return Ok(changed);
        }
        changed = true;
    }
}

/// Apply the first pending desugaring: a `get(disintegrate(…), i)` before a
/// `restrict`, each in binding source order. Returns `false` when neither occurs.
///
/// Both must fire before a density query: a `logdensityof` over a still-present
/// `get` or `restrict` would reach the primitive-constructor refuse in
/// `lower_measure_density`. The rewritten `bayesupdate` and split components lower
/// through the existing posterior and kernel paths. With `sweep`, the dead
/// measure scaffolding is removed after each rewrite, as the driver requires.
pub(crate) fn desugar_restrict_or_disintegrate_once(
    m: &mut Module,
    sweep: bool,
) -> Result<bool, RefuseError> {
    if let Some((bid, node)) = find_get_disintegrate(m) {
        desugar_get_disintegrate(m, bid, node)?;
    } else if let Some((bid, node)) = find_op_node(m, &[BuiltinId::Restrict]) {
        desugar_restrict(m, bid, node)?;
    } else {
        return Ok(false);
    }
    if sweep {
        sweep_dead_measure_bindings(m);
    }
    Ok(true)
}

/// Replace `get(disintegrate(sel, lawof(record …)), i)` at `target_node` with the
/// kernel (`i = 1`) or the marginal (`i = 2`) of the structural split.
fn desugar_get_disintegrate(
    m: &mut Module,
    bid: BindingId,
    target_node: NodeId,
) -> Result<(), RefuseError> {
    let (disint_node, index) =
        match_get_disintegrate(m, target_node).expect("the caller matched a get(disintegrate)");
    // The pinned bi3 IR consumes a `disintegrate` tuple through two `get`s —
    // `forward_kernel = get(D, 1)` (the KERNEL, tuple elem 1) and
    // `prior = get(D, 2)` (the MARGINAL, tuple elem 2), 1-based per the tuple-
    // destructuring desugar (`get(tmp, k+1)`, syntax/parser.rs:437). Replace the
    // `get` with the matching component of the structural split so the downstream
    // `likelihoodof(kernel, obs)` / `bayesupdate(L, marginal)` lower via the
    // existing paths (spec §06 "Structural disintegration").
    //
    // Only the 1-based kernel (1) / marginal (2) projections of the pair are
    // meaningful; any other index is out of range — refuse, don't mislower.
    if index != 1 && index != 2 {
        return Err(RefuseError {
            node: target_node,
            construct: "get".to_string(),
            reason: format!(
                "get index {index} out of range for a disintegrate (kernel, marginal) tuple"
            ),
        });
    }
    // Structural split; a non-explicit-DAG disintegrate (§06 permits refusing
    // intractable / non-`lawof(record)` disintegrations) yields None → refuse.
    let (kernel, marginal) =
        crate::disintegrate::split_disintegrate(m, disint_node).map_err(|reason| RefuseError {
            node: disint_node,
            construct: "disintegrate".to_string(),
            reason,
        })?;
    let replacement = if index == 1 { kernel } else { marginal };
    let new_rhs = substitute_in_tree(m, m.binding(bid).rhs, target_node, replacement);
    m.set_binding_rhs(bid, new_rhs);
    // Once BOTH gets are eliminated the `D = disintegrate(…)` binding (and the
    // `joint_model = lawof(record(…))` it consumes) are unreferenced. The split
    // components carry verbatim `(%ref self …)` value nodes to the draws, so the
    // draw bindings stay referenced and survive; only the disintegrate/joint
    // scaffold is dead. Sweep it (disintegrate is on `COMBINATOR_OPS`) so the
    // general scan never reaches the bare `disintegrate` and refuses — this is
    // what makes each rewrite strictly remove a `get`/`disintegrate` node and
    // the driver terminate. The caller sweeps.
    Ok(())
}

/// Replace `restrict(M, x)` at `target_node` with
/// `bayesupdate(likelihoodof(kernel, x), marginal)`, where `(kernel, marginal)`
/// is the structural disintegration of `M` on `x`'s field names (spec §06
/// "Measure restriction"). A shape the desugaring cannot handle (`x` not a
/// record, a field of `x` naming no variate of `M`, or a non-`lawof(record)` `M`)
/// refuses rather than mislowers.
fn desugar_restrict(
    m: &mut Module,
    bid: BindingId,
    target_node: NodeId,
) -> Result<(), RefuseError> {
    let desugared =
        crate::disintegrate::rewrite_restrict(m, target_node).map_err(|reason| RefuseError {
            node: target_node,
            construct: "restrict".to_string(),
            reason,
        })?;
    let new_rhs = substitute_in_tree(m, m.binding(bid).rhs, target_node, desugared);
    m.set_binding_rhs(bid, new_rhs);
    // The desugared `bayesupdate` carries the split kernel/marginal, whose
    // verbatim `(%ref self …)` value nodes reach the draws directly, so the
    // `M = lawof(record(…))` joint binding is now unreferenced (dead
    // scaffold). Sweep it (`lawof` is on `COMBINATOR_OPS`) so the general scan
    // never reaches the bare `lawof(record(…))` and refuses. The caller sweeps.
    Ok(())
}

/// A node is in the measure layer if it is a `Call` whose builtin head is in
/// `MEASURE_VOCAB`. Distribution constructors (`Normal`, `Bernoulli`, …) produce
/// `Measure`-typed values but are *not* measure-algebra operations — they are
/// primitive data constructors that remain as arguments to `draw` after β-law, or
/// as arguments to `logdensityof`/`densityof` in Task 3+. Scanning by op name
/// (not type) ensures we target algebra operations, not their primitive operands.
fn is_measure_layer(m: &Module, id: NodeId) -> bool {
    matches!(m.node(id), Node::Call(c)
        if matches!(c.head, CallHead::Builtin(op) if MEASURE_VOCAB.contains(&op)))
}

/// Constructor densities and interval masses only build expressions. Use one
/// inference pass for consecutive peers in the driver's breadth-first order.
/// Stop before any query that can pin draws. Never descend into a selected
/// query, since its replacement can change which operands survive.
fn sibling_queries(m: &Module, root: NodeId, first: NodeId) -> Vec<NodeId> {
    use crate::density::builtin_op;
    let interval = is_op(m, first, BuiltinId::LogIntervalMass);
    if root == first || m.has_graph_ad() || (!interval && !constructor_density(m, first)) {
        return vec![first];
    }
    let mut pending = std::collections::VecDeque::from([root]);
    let mut seen = vec![false; m.node_count()];
    let mut queries = Vec::new();
    while let Some(id) = pending.pop_front() {
        if std::mem::replace(&mut seen[id.index()], true) {
            continue;
        }
        if matches!(m.node(id), Node::Call(call) if call.is_reification()) {
            continue;
        }
        if interval && is_op(m, id, BuiltinId::LogIntervalMass) {
            queries.push(id);
        } else if !interval
            && matches!(
                builtin_op(m, id),
                Some(BuiltinId::Logdensityof | BuiltinId::Densityof)
            )
        {
            if !constructor_density(m, id) {
                break;
            }
            queries.push(id);
        } else if !interval
            && (is_op(m, id, BuiltinId::Totalmass)
                || crate::density::broadcast_query_head(m, id).is_some()
                || crate::density::integral::log_stable_interval_query(m, id).is_some())
        {
            break;
        } else {
            m.for_each_child(id, |child| pending.push_back(child));
        }
    }
    if queries.first() != Some(&first) {
        return vec![first];
    }
    // A shared query may also occur inside another candidate. A replacement
    // is opaque to map_tree, so substituting both would duplicate that score.
    if queries.len() > 1 {
        seen.fill(false);
        pending.clear();
        for &id in &queries {
            m.for_each_child(id, |child| pending.push_back(child));
        }
        while let Some(id) = pending.pop_back() {
            if !std::mem::replace(&mut seen[id.index()], true) {
                m.for_each_child(id, |child| pending.push_back(child));
            }
        }
        if queries.iter().any(|id| seen[id.index()]) {
            return vec![first];
        }
    }
    queries
}

fn constructor_density(m: &Module, query: NodeId) -> bool {
    let Node::Call(call) = m.node(query) else {
        return false;
    };
    let [mut base, _] = *call.args else {
        return false;
    };
    while let Node::Call(call) = m.node(base) {
        match call.head {
            CallHead::Builtin(BuiltinId::Dist(_)) => return true,
            CallHead::Builtin(BuiltinId::Normalize | BuiltinId::Truncate)
                if !call.args.is_empty() =>
            {
                base = call.args[0]
            }
            _ => break,
        }
    }
    false
}

/// Attempt to rewrite `target_node` (inside `bid`'s subtree) using the first
/// matching rule. Returns `Ok(())` on a successful rewrite; `Err(RefuseError)`
/// when no rule applies.
///
/// After a successful rewrite the module's node arena has grown by at most one
/// node (β-law replaces a `lawof(draw ?m)` with a reference to `?m`'s node —
/// zero new nodes since we reuse the existing `?m` NodeId). Each rewrite
/// strictly lowers the count of measure-layer nodes, guaranteeing termination.
/// The cross-module-graft branch (`graft_query_target`) is the exception — it
/// can add many nodes and leaves the `logdensityof` in place for the next
/// iteration — and instead relies on the progress invariant documented at
/// `graft_query_target`: the query target goes from a module-ref to a local
/// node, so a given query can graft at most once.
fn apply_rule(
    m: &mut Module,
    bid: BindingId,
    target_node: NodeId,
    bundle: &ModuleBundle,
    imports: &mut crate::crossmodule::GraftState,
    options: &crate::LoweringOptions<'_>,
    sampling: &mut SamplingInspection<'_>,
) -> Result<(), RefuseError> {
    if let Some(query) = crate::density::lower_broadcast_query(m, target_node) {
        let rhs = substitute_in_tree(m, m.binding(bid).rhs, target_node, query);
        m.set_binding_rhs(bid, rhs);
        return Ok(());
    }

    if let Some(interval) = crate::density::integral::log_stable_interval_query(m, target_node) {
        let root = graph::call(m, BuiltinId::LogIntervalMass, &interval);
        let rhs = substitute_in_tree(m, m.binding(bid).rhs, target_node, root);
        m.set_binding_rhs(bid, rhs);
        sweep_dead_measure_bindings(m);
        return Ok(());
    }

    if is_op(m, target_node, BuiltinId::Totalmass) {
        let Node::Call(call) = m.node(target_node) else {
            unreachable!()
        };
        let measure = call
            .args
            .first()
            .copied()
            .filter(|_| call.args.len() == 1 && call.named.is_empty())
            .ok_or_else(|| {
                crate::density::refuse(target_node, m, "totalmass expects one positional measure")
            })?;
        let root = crate::density::closed_form_totalmass(m, measure)
            .map(Ok)
            .or_else(|| {
                crate::density::integral::lebesgue_totalmass(
                    m,
                    measure,
                    options.numerical_integrals,
                )
            })
            .ok_or_else(|| {
                crate::density::check_weights(m, measure)
                    .err()
                    .unwrap_or_else(|| {
                        crate::density::refuse(target_node, m, "totalmass needs a closed-form mass")
                    })
            })??;
        let root = if let Some(exp) = graph::expect_call(m, root, BuiltinId::Exp)
            && let [log_mass] = *exp.args
        {
            graph::call(m, BuiltinId::MassFromLog, &[log_mass])
        } else {
            root
        };
        let rhs = substitute_in_tree(m, m.binding(bid).rhs, target_node, root);
        m.set_binding_rhs(bid, rhs);
        sweep_dead_measure_bindings(m);
        return Ok(());
    }

    if matches!(
        crate::density::builtin_op(m, target_node),
        Some(BuiltinId::Logdensityof | BuiltinId::Densityof | BuiltinId::LogIntervalMass)
    ) {
        let mut replacements = std::collections::HashMap::new();
        let mut grafted = false;
        for id in sibling_queries(m, m.binding(bid).rhs, target_node) {
            let root = if is_op(m, id, BuiltinId::LogIntervalMass) {
                crate::density::integral::lower_interval_mass(m, id, options)
            } else if let Some(query) = crate::density::graft_query_target(m, id, bundle, imports)?
            {
                // A new dependency needs standard-function lowering and fresh
                // inference (e.g. to recover an iid domain) before scoring.
                replacements.insert(id, query);
                grafted = true;
                break;
            } else if is_op(m, id, BuiltinId::Logdensityof) {
                crate::density::lower_logdensityof(m, id, bundle, imports)
            } else {
                crate::density::lower_densityof(m, id, bundle, imports)
            };
            // Retry a later failure as the driver target: it may need imported
            // operands that the first query did not require.
            if id != target_node && root.is_err() {
                break;
            }
            replacements.insert(id, root?);
        }
        let rhs = map_tree(m, m.binding(bid).rhs, &mut |_, id| {
            replacements.get(&id).copied()
        });
        m.set_binding_rhs(bid, rhs);
        if grafted {
            sampling.refresh = true;
            crate::stdfn::lower_std_module_functions(m, options)?;
        }
        sweep_dead_measure_bindings(m);
        return Ok(());
    }

    // --- rand / builtin_sample: sampling-side slice ---
    // `rand(lawof(M), rng)` threads an RNG through M's generative subgraph,
    // replacing each `draw(mᵢ)` with `builtin_sample(rngᵢ, mᵢ, inputᵢ)` (spec §07).
    if is_op(m, target_node, BuiltinId::Rand) {
        let new_root = crate::sample::lower_rand(m, bid, target_node, options.preserve_rand_tuple)?;
        if let Some(observer) = &mut sampling.observer {
            let measures = m.take_sampled_measures();
            if !measures.is_empty() {
                observer.sampled_measures(m, m.binding(bid).name, &measures);
            }
        }
        let new_rhs = substitute_in_tree(m, m.binding(bid).rhs, target_node, new_root);
        m.set_binding_rhs(bid, new_rhs);
        // As with `logdensityof`, sampling a draw leaves its `x = draw(...)`
        // binding referenced by nothing (the sampled value is a fresh inline
        // node, not a ref to `x`) — sweep it out before the next scan.
        sweep_dead_measure_bindings(m);
        return Ok(());
    }

    // --- β-law: lawof(draw ?m) → ?m ---
    if let Some(measure_id) = try_beta_law(m, target_node) {
        // Replace every occurrence of `target_node` in the binding tree.
        // Because we scan outermost-first the target IS the binding's RHS
        // in all current Task-2 cases, but we use the general substitution
        // helper for correctness when future rules create nested patterns.
        let new_rhs = substitute_in_tree(m, m.binding(bid).rhs, target_node, measure_id);
        m.set_binding_rhs(bid, new_rhs);
        return Ok(());
    }

    // --- No rule matched: refuse with the op name ---
    let construct = op_name(m, target_node);
    let reason = if is_op(m, target_node, BuiltinId::Draw) {
        "FlatPDL cannot hold a `draw` without an RNG state: sample it with `rand` from \
         `rnginit` or `external(rngstates)`, or retain only bindings that do not read its value"
            .to_string()
    } else {
        format!("no determinization rule for the `{construct}` measure-layer construct")
    };
    Err(RefuseError {
        node: target_node,
        construct,
        reason,
    })
}

/// Match `lawof(draw ?m)` at `node_id`. Returns `Some(m_id)` — the NodeId of
/// the inner measure `?m` — if the pattern matches.
///
/// Shape (confirmed via FlatPIR dump):
///   `lawof` is `Node::Call { head: Builtin("lawof"), args: [draw_node], .. }`
///   `draw`  is `Node::Call { head: Builtin("draw"),  args: [m_node],    .. }`
fn try_beta_law(m: &Module, node_id: NodeId) -> Option<NodeId> {
    let Node::Call(lawof_call) = m.node(node_id) else {
        return None;
    };
    let CallHead::Builtin(lawof_sym) = lawof_call.head else {
        return None;
    };
    if lawof_sym != BuiltinId::Lawof {
        return None;
    }
    if lawof_call.args.len() != 1 {
        return None;
    }
    let draw_id = lawof_call.args[0];
    let Node::Call(draw_call) = m.node(draw_id) else {
        return None;
    };
    let CallHead::Builtin(draw_sym) = draw_call.head else {
        return None;
    };
    if draw_sym != BuiltinId::Draw {
        return None;
    }
    if draw_call.args.len() != 1 {
        return None;
    }
    Some(draw_call.args[0])
}

/// Replace all occurrences of `old` with `new_id` in the subtree rooted at
/// `root`. Returns the (possibly new) NodeId for the root after substitution.
pub(crate) fn substitute_in_tree(
    m: &mut Module,
    root: NodeId,
    old: NodeId,
    new_id: NodeId,
) -> NodeId {
    map_tree(m, root, &mut |_m, id| (id == old).then_some(new_id))
}

/// Bottom-up leaf-substituting rebuild of the subtree at `root`.
///
/// This is the single shared engine behind [`substitute_in_tree`] (which keys on
/// a target NodeId) and `density::substitute_refs_by_name` (which keys on a
/// `Ref(SelfMod, name)` leaf): both walk the same `children()` enumeration,
/// rebuild only-if-changed, and reconstruct a `Call` from its mapped children.
/// They differ ONLY in the leaf predicate, so that is the injected closure `f`:
/// for each visited node, if `f` returns `Some(replacement)` that node is
/// replaced wholesale (and its children are NOT visited — the caller decides what
/// stands in); if it returns `None`, we recurse into the node's children and
/// rebuild the `Call` when any child changed.
///
/// The arena is append-only: a `Call` whose children are unchanged is reused (no
/// allocation), keeping the arena compact for simple rewrites. Only `Call` nodes
/// carry children (see [`Node::for_each_child`]).
/// Each original node is mapped once per invocation, preserving shared DAG
/// structure. The predicate must return the same answer for a given node during
/// that invocation; the cache is not shared across different substitutions.
///
/// [`Inputs`](flatppl_core::Inputs) entries are `(Symbol, Ref)` leaves, NOT child
/// sub-nodes, so this walk deliberately does not touch them — it clones them
/// unchanged, exactly as both original functions did. A `Ref` slot in `Inputs`
/// also cannot hold an arbitrary replacement node (it is a name reference, not a
/// `NodeId`), so a leaf mapping that yields a value node has no representable
/// target there; callers that must not silently skip such an input assert on it
/// (see `density::substitute_refs_by_name`).
pub(crate) fn map_tree(
    m: &mut Module,
    root: NodeId,
    f: &mut impl FnMut(&Module, NodeId) -> Option<NodeId>,
) -> NodeId {
    map_tree_memoized(m, root, f, &mut std::collections::HashMap::new())
}

fn map_tree_memoized(
    m: &mut Module,
    root: NodeId,
    f: &mut impl FnMut(&Module, NodeId) -> Option<NodeId>,
    mapped: &mut std::collections::HashMap<NodeId, NodeId>,
) -> NodeId {
    if let Some(&result) = mapped.get(&root) {
        return result;
    }
    // Leaf replacement decided by the caller's predicate. A replaced node stands
    // in wholesale, so we do NOT descend into its (now-irrelevant) children.
    if let Some(replacement) = f(m, root) {
        mapped.insert(root, replacement);
        return replacement;
    }

    // Collect children and map each; only `Call` nodes have any.
    let children: Vec<NodeId> = m.node(root).children();
    let new_children: Vec<NodeId> = children
        .iter()
        .map(|&c| map_tree_memoized(m, c, f, mapped))
        .collect();

    // If nothing changed, keep the original node.
    let result = if new_children == children {
        root
    } else {
        rebuild_with_children(m, root, &new_children)
    };
    mapped.insert(root, result);
    result
}

/// True iff `id` is a builtin call whose head is named `op`.
fn is_op(m: &Module, id: NodeId, op: BuiltinId) -> bool {
    matches!(m.node(id), Node::Call(c) if c.head == CallHead::Builtin(op))
}

/// The op name for a measure-layer node (for refusal messages).
fn op_name(m: &Module, id: NodeId) -> String {
    if let Node::Call(c) = m.node(id)
        && let CallHead::Builtin(sym) = c.head
    {
        return m.resolve(sym).to_string();
    }
    // Fallback for Measure/Likelihood-typed non-call nodes.
    format!("{:?}", m.type_of(id))
}

// ---------------------------------------------------------------------------
// Dead-binding sweep — post-logdensityof cleanup
// ---------------------------------------------------------------------------

/// Measure-layer ops that can become dead bindings after `logdensityof`
/// lowering. These are consumed *through* a density rule (the rule inlines a
/// deterministic copy of what it needs) and left behind as orphaned bindings.
///
/// Includes the combinators (`weighted`/`superpose`/… and the `bijection`
/// argument they carry) AND the Kleisli / reification vocabulary a `kchain`
/// marginal consumes: the latent `draw`, the `lawof` of the latent record, the
/// `kernelof` kernel, and the `kchain` node itself. After the marginal is lowered
/// to a self-contained `logsumexp` (with fresh inlined copies of the latent's
/// distribution and the per-atom kernel bodies), none of these are referenced.
///
/// Cross-reference: `density.rs::MEASURE_COMBINATOR_OPS` encodes the same
/// measure-combinator vocabulary for a DIFFERENT purpose (rejecting a composed
/// truncation base in the `normalize(truncate)` CDF-Z path) and intentionally
/// has different membership — this list is about DCE eligibility, not leaf-vs-
/// combinator classification. A new measure-algebra op may need adding to
/// both lists — check `density.rs` too.
const COMBINATOR_OPS: &[BuiltinId] = &[
    BuiltinId::Tilt,
    BuiltinId::Weighted,
    BuiltinId::Logweighted,
    BuiltinId::Superpose,
    BuiltinId::Normalize,
    BuiltinId::Truncate,
    BuiltinId::Pushfwd,
    BuiltinId::Bijection,
    // Kleisli-marginal vocabulary (Task 5): orphaned after a kchain density rule.
    BuiltinId::Kchain,
    BuiltinId::Kernelof,
    BuiltinId::Lawof,
    BuiltinId::Draw,
    // Independent-product combinator (Task 1 follow-on): `iid(M, N)` is consumed
    // through the density rule (unrolled into per-element terms), so a `d =
    // iid(...)` binding referenced only by the now-lowered `logdensityof` query
    // is orphaned the same way a `weighted`/`superpose` binding is.
    BuiltinId::Iid,
    // Positional-joint combinator (Task 2 follow-on): `joint(M1, …, Mk)` is
    // likewise consumed through the density rule (unrolled into per-component
    // terms), so a `d = joint(...)` binding referenced only by the now-lowered
    // `logdensityof` query is orphaned the same way.
    BuiltinId::Joint,
    // Likelihood combinator (Task 3; measure-algebra audit, 2026-06, finding H2): a
    // `obs = likelihoodof(K, data)`
    // binding is unwrapped at the `logdensityof` entry (its `K` is scored at the
    // baked-in `data`), so a binding referenced only by the now-lowered
    // `logdensityof` query is orphaned the same way.
    BuiltinId::Likelihoodof,
    // Structural-disintegration scaffold (Task 4): after `get(D, 1)` / `get(D, 2)`
    // are eliminated into the split kernel/marginal, the `D = disintegrate(…)`
    // binding is unreferenced. It types to a `%tuple`, not a `Measure`, so the
    // type arm below does not catch it — the op-name arm sweeps the dead scaffold
    // (its `lawof(record(…))` joint argument is caught by the existing `lawof`
    // entry once `D` is gone). Only zeroed when unreferenced, so a `disintegrate`
    // whose `get`s are still present is never swept.
    BuiltinId::Disintegrate,
    // Likelihood-combining op (§06 "Combining likelihoods"): a
    // `L = joint_likelihood(L1, …, Lk)` binding is unwrapped at the
    // `logdensityof` entry (each component scored at the shared θ and summed), so
    // it is orphaned the same way. It is REQUIRED on the op-name list — unlike a
    // `likelihoodof`, a `joint_likelihood` may infer to `%deferred` (its obstype
    // resolution is a separate infer limitation), so the `Measure`/`Likelihood`
    // type arm would not catch it; without this, the dead `L` binding survives
    // and keeps its components referenced, so the driver later trips over a
    // standalone component `likelihoodof`.
    BuiltinId::JointLikelihood,
];

/// After a `logdensityof` rewrite, scan all bindings whose RHS is a measure
/// combinator op.  If no other binding tree references the binding by name,
/// remove the binding so the driver loop no longer sees it as a measure-layer
/// node.
///
/// Removal, not a placeholder value: a determinized module is measure-free, so a
/// measure binding or an unread draw has no value it could carry there, and any
/// fixed value would be a wrong one. A public binding is removed too. A host that
/// later reads it from the determinized module gets the unknown-member error at
/// the read site, instead of a silent number.
///
/// This handles the common pattern:
/// ```text
/// m = weighted(w, Normal(...))
/// a = draw(m)               ← pinned to the scored value after logdensityof lowering
/// lp = logdensityof(...)    ← already lowered
/// ```
/// After lowering, `a` is a Real literal, so `m` is an unreferenced measure
/// binding.  Without this sweep the driver would encounter `weighted` on the
/// next iteration and refuse, since there is no standalone rule for it.
///
/// **Soundness invariant.** A binding is removed iff it is BOTH (a) an
/// eliminable measure binding — either a combinator op (`is_combinator_rhs`) OR a
/// `Measure`/`Likelihood`-typed RHS (`is_measure_typed_rhs`) — AND (b) provably
/// unreferenced: no *other* binding subtree contains a `(%ref self name)` to it
/// (see [`referenced_binding_names`]). Removing such a binding is sound dead-code
/// elimination inside the module, because no binding reads it. The guard below never touches anything that fails *either* condition, so
/// it cannot disturb a live value, a non-measure binding, or a still-referenced
/// measure.
///
/// The type-based arm generalises past the fixed `COMBINATOR_OPS` op-name list:
/// distribution *constructors* (`Normal`, `Beta`, …) are not a closed set, so a
/// standalone `gauss_x = Normal(mu, sigma)` orphaned after a `likelihoodof`
/// density query (measure-algebra audit, 2026-06, finding H2) cannot be caught by op name.
/// Keying the second arm
/// on the *inferred type* — which `is_flatpdl` itself uses to reject residual
/// measure-layer values — sweeps exactly the bindings that would otherwise trip
/// the conformance gate, and no others (a value-typed binding never matches).
/// A query-pinned latent's PRIOR is exempt while another query is still unreduced —
/// see [`referenced_binding_names`].
fn sweep_dead_measure_bindings(m: &mut Module) {
    // §13 "Output reduction" reduces PER OUTPUT, so a second query over the same
    // measure re-reads the `draw(prior)` an earlier query's pin overwrote
    // (`Module::declared_binding_rhs`). Until the last query is lowered, that prior
    // is live even though no CURRENT right-hand side mentions it. Once the measure
    // layer is gone the exemption lifts and `canon` sweeps the prior for real.
    let queries_pending = find_op_node(
        m,
        &[
            BuiltinId::Logdensityof,
            BuiltinId::Densityof,
            BuiltinId::Totalmass,
            BuiltinId::Rand,
        ],
    )
    .is_some();

    // Iterate to a fixpoint so dead-binding *cascades* are fully eliminated.
    // A `kchain` marginal leaves a chain `pp = kchain(M, k)` → `k = kernelof(…)`
    // → `z = draw(…)`: only `pp` is unreferenced at first (the still-present-but-
    // dead `k` references `z`, and `pp` references `k`). Removing `pp` orphans
    // `k`; removing `k` orphans `z`. A `likelihoodof` query leaves an analogous
    // chain `obs = likelihoodof(iid(gauss_x, 1), …)` → `gauss_x = Normal(…)`:
    // sweeping the `obs` combinator orphans the `gauss_x` constructor, caught by
    // the type arm. One pass only kills the currently-orphaned bindings; we
    // repeat until a pass kills nothing.
    loop {
        // Collect bindings whose RHS is eliminable (combinator op OR
        // Measure/Likelihood-typed) AND that no other binding references. Both
        // predicates are read-only over `m`, so we settle the full kill-set
        // before any mutation (a later removal in this pass cannot make a
        // previously-live binding look dead).
        let mut dead: Vec<BindingId> = m
            .bindings()
            .filter(|(_, b)| is_eliminable_measure_rhs(m, b.rhs))
            .map(|(bid, _)| bid)
            .collect();

        // Already-lowered modules need no reference walk.
        if dead.is_empty() {
            return;
        }
        let referenced = referenced_binding_names(m, queries_pending);
        dead.retain(|bid| !referenced.contains(&m.binding(*bid).name));
        if dead.is_empty() {
            return;
        }

        // Removal can only remove references, so the sweep's reference set
        // remains a conservative guard throughout this kill-set.
        let dead: std::collections::HashSet<BindingId> = dead.into_iter().collect();
        let keep: std::collections::HashSet<BindingId> = m
            .bindings()
            .map(|(bid, _)| bid)
            .filter(|bid| !dead.contains(bid))
            .collect();
        m.retain_bindings(&keep);
    }
}

/// True iff `rhs` is an eliminable measure binding: a combinator op
/// (`is_combinator_rhs`) OR a node whose inferred type is `Measure`/`Likelihood`
/// (`is_measure_typed_rhs`). Either alone suffices — the op-name arm catches
/// combinators before inference has classified them, and the type arm catches
/// distribution constructors, which are not on the op-name list.
fn is_eliminable_measure_rhs(m: &Module, rhs: NodeId) -> bool {
    is_combinator_rhs(m, rhs) || is_measure_typed_rhs(m, rhs) || is_reified_query(m, rhs)
}

/// An unused callback with a measure query is scaffolding after its applications
/// have been specialized. Its unresolved formal measure inputs are not queries
/// of the enclosing module.
fn is_reified_query(m: &Module, rhs: NodeId) -> bool {
    if !matches!(m.node(rhs), Node::Call(c) if c.is_reification()) {
        return false;
    }
    let mut pending = vec![rhs];
    let mut seen = std::collections::HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        if matches!(
            crate::density::builtin_op(m, node),
            Some(BuiltinId::Densityof | BuiltinId::Logdensityof | BuiltinId::Rand)
        ) {
            return true;
        }
        m.for_each_child(node, |child| pending.push(child));
    }
    false
}

/// True iff `rhs`'s inferred type is `Measure`, `Likelihood`, or `Kernel` — the
/// residual measure-layer value types `is_flatpdl` rejects (it flags a `Kernel`
/// outside a `builtin_*` argument, so a bare `Kernel`-typed binding RHS is
/// rejected exactly as a `Measure`/`Likelihood` one is). Used to sweep an orphaned
/// distribution-constructor binding (`gauss_x = Normal(…)`) whose op name is not on
/// `COMBINATOR_OPS`, and a dead reified-measure binding
/// (`k = functionof(broadcast(Poisson, …), …)`, `Kernel`-typed) left behind once a
/// likelihood query over it is lowered: `functionof` is deliberately NOT on
/// `COMBINATOR_OPS` / `MEASURE_VOCAB` (a `functionof` over a deterministic body is
/// a legal FlatPDL FUNCTION, `Function`-typed — never matched here), so the
/// reified-MEASURE case (always `Kernel`-typed) is caught by this type arm instead.
fn is_measure_typed_rhs(m: &Module, rhs: NodeId) -> bool {
    matches!(
        m.type_of(rhs),
        Some(flatppl_core::Type::Measure { .. })
            | Some(flatppl_core::Type::Likelihood { .. })
            | Some(flatppl_core::Type::Kernel { .. })
    )
}

/// True iff `rhs` is a builtin call whose head is in [`COMBINATOR_OPS`].
fn is_combinator_rhs(m: &Module, rhs: NodeId) -> bool {
    if let Node::Call(c) = m.node(rhs)
        && let CallHead::Builtin(op) = c.head
    {
        return COMBINATOR_OPS.contains(&op);
    }
    false
}

/// Names referenced by another binding, including reification input boundaries.
/// Compute once per sweep, not by scanning all bindings for each candidate.
///
/// While queries remain, include query-pinned DECLARED right-hand sides: after
/// `theta ~ p` is pinned to one query's point, a later query still needs `p`.
/// The canonical sweep runs after query lowering and excludes that provenance.
pub(crate) fn referenced_binding_names(
    m: &Module,
    include_pinned_priors: bool,
) -> std::collections::HashSet<Symbol> {
    let mut referenced = std::collections::HashSet::new();
    let mut names = std::collections::HashSet::new();
    for (bid, binding) in m.bindings() {
        names.clear();
        m.collect_referenced_names(binding.rhs, &mut names);
        if include_pinned_priors && let Some(rhs) = m.query_pinned_rhs(bid) {
            m.collect_referenced_names(rhs, &mut names);
        }
        // A binding's own self-reference never kept it alive in either sweep.
        referenced.extend(names.iter().copied().filter(|name| *name != binding.name));
    }
    referenced
}

#[cfg(test)]
mod tests {
    use super::*;
    use flatppl_core::{Binding, Call, DistId, Inputs, Mass, NamedArg, Ref, RefNs, Type};

    #[test]
    fn substitution_visits_shared_nodes_once() {
        let mut m = Module::new();
        let old = m.alloc(Node::Lit(Scalar::Real(1.0)));
        let replacement = m.alloc(Node::Lit(Scalar::Real(2.0)));
        let add = m.intern("+");
        let mut root = old;
        for _ in 0..12 {
            root = m.alloc(Node::Call(Call {
                head: CallHead::Unresolved(add),
                args: vec![root, root].into(),
                named: Box::new([]),
                inputs: None,
            }));
        }
        let mut visits = 0;
        let mapped = map_tree(&mut m, root, &mut |_, id| {
            visits += 1;
            (id == old).then_some(replacement)
        });
        assert_eq!(visits, 13);
        let mut node = mapped;
        for _ in 0..12 {
            let Node::Call(call) = m.node(node) else {
                panic!("expected shared addition");
            };
            assert_eq!(call.args[0], call.args[1]);
            node = call.args[0];
        }
        assert_eq!(node, replacement);
        let mut unchanged_visits = 0;
        assert_eq!(
            map_tree(&mut m, root, &mut |_, _| {
                unchanged_visits += 1;
                None
            }),
            root
        );
        assert_eq!(unchanged_visits, 13);
    }

    /// A `Measure`-typed constructor binding referenced ONLY through another
    /// binding's `functionof` / `kernelof` reification `Inputs` boundary entry
    /// (`(g, %ref self g)`) must NOT be swept as dead. `children()` excludes the
    /// `Inputs` bucket (core `node.rs`), so a body-only reference check judged `g`
    /// unreferenced and the type arm zeroed it — leaving the live reification `k`
    /// closing over a zeroed constructor. The `Inputs`-aware reference walk
    /// sees the boundary reference, so the sweep leaves `g` alone. This drives the
    /// sweep directly (the full `determinize` over such a shape refuses anyway,
    /// because the surviving `g` is a residual measure-layer binding — the point
    /// here is that the sweep does not UNSOUNDLY zero it out from under `k`).
    #[test]
    fn sweep_preserves_binding_referenced_only_via_reification_input() {
        let mut m = Module::new();

        // g = Normal(mu=0.0, sigma=1.0) — a Measure-typed constructor.
        let normal = flatppl_core::BuiltinId::Dist(flatppl_core::DistId::Normal);
        let mu = m.intern("mu");
        let sigma = m.intern("sigma");
        let z0 = m.alloc(Node::Lit(Scalar::Real(0.0)));
        let one = m.alloc(Node::Lit(Scalar::Real(1.0)));
        let g_rhs = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(normal),
            args: Vec::<NodeId>::new().into(),
            named: vec![
                NamedArg {
                    kind: flatppl_core::NamedKind::Kwarg,
                    name: mu,
                    value: z0,
                },
                NamedArg {
                    kind: flatppl_core::NamedKind::Kwarg,
                    name: sigma,
                    value: one,
                },
            ]
            .into(),
            inputs: None,
        }));
        m.set_type(
            g_rhs,
            Type::Measure {
                domain: Box::new(Type::Scalar(flatppl_core::ScalarType::Real)),
                mass: Mass::Normalized,
            },
        );
        let g_name = m.intern("g");
        let g_bid = m.add_binding(Binding {
            name: g_name,
            rhs: g_rhs,
            doc: None,
            public: true,
            synthetic: false,
        });

        // k = functionof(_x_, x = _x_, g = g) — references `g` ONLY via its
        // reification `Inputs`, never in the body.
        let functionof = flatppl_core::BuiltinId::Functionof;
        let x = m.intern("x");
        let ph_x = m.intern("_x_");
        let body = m.alloc(Node::Ref(Ref {
            ns: RefNs::Local,
            name: ph_x,
        }));
        let k_rhs = m.alloc(Node::Call(Call {
            head: CallHead::Builtin(functionof),
            args: vec![body].into(),
            named: Vec::<NamedArg>::new().into(),
            inputs: Some(Inputs::Spec(
                vec![
                    (
                        x,
                        Ref {
                            ns: RefNs::Local,
                            name: ph_x,
                        },
                    ),
                    (
                        g_name,
                        Ref {
                            ns: RefNs::SelfMod,
                            name: g_name,
                        },
                    ),
                ]
                .into(),
            )),
        }));
        let k_name = m.intern("k");
        let _k_bid = m.add_binding(Binding {
            name: k_name,
            rhs: k_rhs,
            doc: None,
            public: true,
            synthetic: false,
        });

        sweep_dead_measure_bindings(&mut m);

        // `g` must survive: still a live `Normal` binding, not removed by the sweep.
        assert_eq!(
            m.binding_by_name(g_name),
            Some(g_bid),
            "g was removed by the sweep"
        );
        let g_after = m.binding(g_bid).rhs;
        assert!(
            matches!(m.node(g_after), Node::Call(c) if matches!(c.head, CallHead::Builtin(BuiltinId::Dist(DistId::Normal)))),
            "g referenced only via k's reification Inputs must not be swept: got {:?}",
            m.node(g_after)
        );
    }
}
