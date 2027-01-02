//! The StableHLO emitter core: SSA bookkeeping, the `NodeId` → [`Value`] memo
//! map, and the typed op-helper API every later lowering task builds on.
//!
//! [`Emitter`] accumulates one textual MLIR line per emitted op into an
//! internal buffer; [`Emitter::finish`] wraps that buffer in a `module {
//! func.func @name(...) -> ret_ty { ... return ... } }` skeleton, 2-space
//! indented per nesting level (mirroring `flatppl_flatpir::writer`'s
//! canonical-text formatting style).
//!
//! Every op helper takes already-typed [`Value`]s and returns a fresh one —
//! no `Result`: these are pure text-emission primitives over values the
//! caller (Task 4's `lower_node`, and later tasks) has already type-checked
//! against the FlatPDL side-tables. Refuse-don't-mislower happens one layer
//! up, at the point an untranslatable FlatPDL node is encountered — not
//! here, where a bad shape reaching one of these helpers is an internal
//! invariant violation (hence the `panic!`s on e.g. a non-square `diag`
//! operand, rather than a `Result`).
//!
//! [`MlirTy`] (Task 2) carries shape only, no element dtype: elementwise ops
//! copy the operand's `MlirTy` unchanged (`dtype` only matters at
//! [`MlirTy::render`] time). [`Emitter::compare`]'s result is logically an
//! `i1` tensor of the same shape; since `MlirTy` has no boolean variant,
//! this module renders that one `tensor<...xi1>` text form locally
//! ([`render_i1`]) rather than extending `MlirTy` — [`Emitter::select`] does
//! the same for its predicate operand.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use flatppl_core::{
    CallHead, Inputs, Module, NamedKind, Node, NodeId, Ref, RefNs, Scalar, Symbol, Type, ValueSet,
};

use crate::Dtype;
use crate::mlir::{ElemKind, Lowered, MlirTy, Value};
use crate::refuse::EmitError;
use flatppl_core::member::members::{
    ExtLinearAlgebra as La, PyhfHelpers, SpecialFunctions as Sf, Splines,
};
use flatppl_core::{BuiltinId, ConstRef, DistId, MemberId};

#[path = "affine_scan.rs"]
mod affine_scan;
#[path = "batching.rs"]
mod batching;
#[path = "companion_scan.rs"]
mod companion_scan;
#[path = "constants.rs"]
mod constants;
#[path = "enzyme.rs"]
mod enzyme;
#[path = "integration.rs"]
mod integration;
pub(crate) use integration::IntegralKind;
#[path = "ext_linalg.rs"]
mod ext_linalg;
#[path = "factor_solve.rs"]
mod factor_solve;
#[path = "fixed_design.rs"]
mod fixed_design;
#[path = "hermitian.rs"]
mod hermitian;
#[path = "kronecker.rs"]
mod kronecker;
#[path = "likelihood_reductions.rs"]
mod likelihood_reductions;
#[path = "linalg.rs"]
mod linalg;
#[path = "log_beta.rs"]
mod log_beta;
#[path = "lu.rs"]
mod lu;
#[path = "matrix_eigen.rs"]
mod matrix_eigen;
#[path = "matrix_exp.rs"]
mod matrix_exp;
#[path = "matrix_projection.rs"]
mod matrix_projection;
#[path = "selected_product.rs"]
mod selected_product;

#[path = "matrix_svd.rs"]
mod matrix_svd;
#[path = "ode.rs"]
mod ode;
#[path = "packed_gathers.rs"]
mod packed_gathers;
#[path = "packing.rs"]
mod packing;
#[path = "parallel_sums.rs"]
mod parallel_sums;
#[path = "param_domains.rs"]
mod param_domains;
#[path = "pointwise.rs"]
mod pointwise;
#[path = "pyhf.rs"]
mod pyhf;
#[path = "quadrature.rs"]
mod quadrature;
#[path = "records.rs"]
mod records;
#[path = "runtime_status.rs"]
mod runtime_status;
#[path = "special.rs"]
mod special;
#[path = "splines.rs"]
mod splines;
use runtime_status::append_runtime_status;
#[path = "segment_reductions.rs"]
mod segment_reductions;
#[path = "sequences.rs"]
mod sequences;
#[path = "tensor_batch.rs"]
mod tensor_batch;
pub(crate) use batching::Axes;
use batching::shape;
use pointwise::Pointwise;

const MATRIX_UNROLL_LIMIT: u64 = 8;

/// The dtype-exact `stablehlo.reduce` identity for `stablehlo.maximum`: real
/// negative infinity, spelled as the raw bit pattern MLIR's float-attribute
/// hex-literal syntax expects (`0xFF800000` / `0xFFF0000000000000`). A finite
/// stand-in like `-1e30` is silently wrong for any input at or below it
/// (e.g. `log(0)`), since it would then compare as the (wrong) max.
fn reduce_max_identity(dtype: Dtype) -> &'static str {
    match dtype {
        Dtype::F32 => "0xFF800000",
        Dtype::F64 => "0xFFF0000000000000",
    }
}

/// The dtype-exact StableHLO literal for **positive** infinity — the mirror
/// of [`reduce_max_identity`] (same magnitude bit pattern, sign bit
/// cleared). See [`Emitter::inf`] for why the decimal-literal path
/// (`render_float_literal`) can't be used instead.
fn pos_inf_literal(dtype: Dtype) -> &'static str {
    match dtype {
        Dtype::F32 => "0x7F800000",
        Dtype::F64 => "0x7FF0000000000000",
    }
}

/// The canonical spec §03 embedding order `booleans ⊂ integers ⊂ reals`, as
/// a rank: [`Emitter::binary`]'s mismatched-operand-kind widening converges
/// on whichever of its two operands' kinds has the HIGHER rank (e.g. a
/// `bool`-vs-`int` mismatch widens to `int`, an `int`-vs-`real` mismatch to
/// `real`), never the other way — the embedding only ever goes "up" the
/// inclusion chain. `crate::ops` reads it too, to REFUSE a narrowing convert
/// rather than emit one ([`ops::lower_fill`](crate::ops::lower_fill)).
pub(crate) fn elem_rank(k: ElemKind) -> u8 {
    match k {
        ElemKind::Bool => 0,
        ElemKind::Int => 1,
        ElemKind::Real => 2,
        ElemKind::Complex => 3,
    }
}

/// One order-invariant per-axis reduction [`Emitter::reduce_trailing_axes`]
/// contracts an aggregation frame with. §04's other three eligible reductions
/// (`mean`, `var`, `std`) are compositions over [`AxisReduce::Sum`] and are
/// derived in `crate::aggregate`, not spelled as combines here.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AxisReduce {
    Sum,
    Prod,
    Max,
    Min,
}

impl AxisReduce {
    /// The §04 spelling, for a refusal message.
    fn spec_name(self) -> &'static str {
        match self {
            AxisReduce::Sum => "sum",
            AxisReduce::Prod => "prod",
            AxisReduce::Max => "maximum",
            AxisReduce::Min => "minimum",
        }
    }
}

#[derive(Clone)]
pub(crate) enum BoundTuple {
    Items(Vec<Self>),
    Value(Lowered),
}

impl BoundTuple {
    pub(crate) fn leaves(&self, out: &mut Vec<Value>) {
        match self {
            Self::Items(items) => items.iter().for_each(|item| item.leaves(out)),
            Self::Value(value) => value.clone().leaves(out),
        }
    }
}

/// A fresh frame only shadows the values it writes. The rest of the
/// enclosing graph stays available without copying its entire SSA cache.
#[derive(Clone, Default)]
struct NodeMemo {
    values: HashMap<NodeId, Value>,
    frames: Vec<HashMap<NodeId, Option<Value>>>,
}

impl NodeMemo {
    fn get(&self, id: &NodeId) -> Option<&Value> {
        self.values.get(id)
    }

    fn contains_key(&self, id: &NodeId) -> bool {
        self.values.contains_key(id)
    }

    fn enter(&mut self) {
        self.frames.push(HashMap::new());
    }

    fn insert(&mut self, id: NodeId, value: Value) -> Option<Value> {
        let old = self.values.insert(id, value);
        if let Some(frame) = self.frames.last_mut() {
            frame.entry(id).or_insert_with(|| old.clone());
        }
        old
    }

    fn remove(&mut self, id: &NodeId) {
        if let Some(old) = self.values.remove(id)
            && let Some(frame) = self.frames.last_mut()
        {
            frame.entry(*id).or_insert(Some(old));
        }
    }

    fn leave(&mut self, keep: impl Fn(NodeId) -> bool) {
        for (id, old) in self.frames.pop().expect("active memo frame") {
            if let Some(previous) = old {
                self.values.insert(id, previous);
            } else if keep(id) {
                // A retained value is still local to the enclosing frame.
                if let Some(parent) = self.frames.last_mut() {
                    parent.entry(id).or_insert(None);
                }
            } else {
                self.values.remove(&id);
            }
        }
    }
}

/// Emits textual StableHLO into an internal buffer while assigning fresh SSA
/// names and tracking which FlatPDL [`NodeId`]s have already been lowered.
#[derive(Clone)]
pub struct Emitter<'m> {
    /// The FlatPDL module being lowered. Read by [`Emitter::lower_node`]'s
    /// dispatch (node structure) and by [`Emitter::node`]/[`Emitter::resolve`]
    /// (narrow accessors `crate::ops::lower_builtin` uses to inspect a call's
    /// structure from outside this module).
    m: &'m Module,
    dtype: Dtype,
    restrict_enzyme_compatible: bool,
    /// See [`crate::EmitOptions::source_derivative`].
    pub(crate) source_derivative: bool,
    check_parameters: bool,
    pub(crate) sufficient_statistics: bool,
    /// A tentative fixed-design reduction can materialize small integer histories.
    fold_design_scans: bool,
    integration: Option<crate::IntegrationOptions>,
    target: crate::Target,
    /// Step odesolve on the error of its sensitivities too (see `ode.rs`).
    pub(crate) ode_sensitivity_control: bool,
    /// The outputs are lowered twice, once per step regime (logdensity mode).
    pub(crate) ode_two_pass: bool,
    /// This lowering is the second pass, on the coupled steps.
    pub(crate) ode_coupled_pass: bool,
    /// The first pass lowered an odesolve with sensitivity directions.
    pub(crate) ode_coupled_needed: bool,
    rules: crate::RulePolicy,
    /// The program is replayed over host batch axes after lowering.
    pub(crate) host_batch: bool,
    runtime_batch_rank: usize,
    runtime_status: Option<Value>,
    runtime_unmapped_check: bool,
    /// Every code a runtime check can report.
    runtime_codes: BTreeSet<i64>,
    /// Parameter values already checked against a set at the top level, keyed
    /// by SSA name and set.
    checked_parameters: HashSet<(String, String)>,
    /// Prevent sibling yield discovery while lowering a shared lane buffer.
    pooling_yields: bool,
    integrating: bool,
    next: u32,
    /// Memoizes `NodeId -> Value` so a shared sub-expression is lowered (and
    /// its op line emitted) once — see [`Emitter::lower_node`]. Also the seed
    /// point for a caller-bound leaf (a function/kernel argument's `NodeId`
    /// pre-bound to its `%argN` `Value` via [`Emitter::bind`]) before the body
    /// graph that references it is walked.
    memo: NodeMemo,
    /// A caller-supplied value can replace the source expression. Memoized
    /// computations retain their definition, even if a sibling used them first.
    bound: HashSet<NodeId>,
    /// Concrete callback annotations are scoped to the current application.
    scoped_types: HashMap<NodeId, Type>,
    scoped_inputs: HashMap<NodeId, Type>,
    inference_module: Option<Module>,
    /// Exact pure-operation RHS -> SSA, confined to the current region.
    pure_ops: HashMap<(String, Option<Axes>), String>,
    /// Typed numeric producers; their SSA operands never change.
    pointwise: HashMap<String, pointwise::Producer>,
    // Quotients that hold a softmax, so a density can take their exact log.
    softmaxes: HashSet<String>,
    /// Expanded results belong to the current region, just like pure_ops.
    expanded: HashMap<(String, Vec<Option<u64>>, Axes), Value>,
    axes: HashMap<String, Axes>,
    constants: HashMap<String, constants::Constant>,
    /// Tensors whose leading-axis rows are known values, by SSA: a read of a row at a
    /// constant index is that value, so an unrolled scan needs no history buffer.
    known_rows: HashMap<String, Vec<Value>>,
    /// Nesting depth of unrolled scan steps. Their constant-index reads and full
    /// history writes fold; other code keeps its lowering byte for byte.
    pub(crate) unrolling: usize,
    /// Inclusive bounds of integer values, by SSA, from their producers.
    pub(crate) index_ranges: HashMap<String, (i64, i64)>,
    /// Checked indices, by index SSA, base and upper bound.
    pub(crate) checked_indices: HashMap<(String, i64, u64), Value>,
    /// Products lowered as one-element dots, by result SSA: the factors.
    elementwise_products: HashMap<String, (Value, Value)>,
    broadcast_frame: Vec<Option<u64>>,
    call_frame: Vec<Option<u64>>,
    /// Nesting depth for region-local runtime checks.
    region_depth: usize,
    body: String,
    /// Portable private solve definitions, shared by shape-specialized calls.
    solve_helpers: BTreeMap<String, String>,
    /// The threaded rng-state key (spec §07 rng ABI). Set by
    /// [`crate::registry::lower_sample`] from a `builtin_sample`'s rng arg
    /// before the distribution builder draws; each [`Emitter::rng`] call
    /// advances it via `stablehlo.rng_bit_generator`. `None` until the first
    /// sample seeds it — a draw with no key set is an internal invariant
    /// violation (see [`Emitter::cur_key`]).
    cur_key: Option<Value>,
    /// A distribution builder owns its key and IID shape. Lowering a parameter
    /// may visit another draw or a scan, whose sampling context is independent.
    building_sample: bool,
    /// The advanced key each `builtin_sample` node produced, keyed by that
    /// node's [`NodeId`] — the tensor-side realization of spec §07's
    /// `(value, new_rngstate)` pair's second slot. Read by
    /// [`Emitter::lower_node`]'s `get0(sample, 1)`/`get(sample, 2)` arm so a
    /// chained `rand` threads the advanced key onward without re-drawing.
    sample_keys: HashMap<NodeId, Value>,
    /// The final carried key of each scan, by SSA name, with the scan length.
    /// It stands for the scan's rng-state column, of which only the last row
    /// is kept.
    pub(crate) final_scan_keys: HashMap<String, u64>,
    /// Proven output demand for top-level scans in this query.
    scan_demand: Option<OnceLock<flatppl_optimise::ScanOutputDemand>>,
    /// Terminal values are not interchangeable with full scan histories.
    scan_terminals: HashMap<NodeId, sequences::Components>,
    /// The scalar item and its inclusive bounds during a scan callback.
    scan_index: Option<(String, i64, i64)>,
    /// A step with sparse updates can consume short rows by component.
    step_point_updates: bool,
    /// The fan-out batch shape, set by [`crate::registry::lower_sample`] around
    /// a batched `builtin_sample(rng, ctor, input, n)` (spec §07 size dims).
    /// When `Some`, [`Emitter::rng`] OVERRIDES the per-element `out_ty` the
    /// distribution builder passes and draws one `[n]`-shaped batch with a
    /// single `rng_bit_generator` advance; the builder's scalar params/constants
    /// then broadcast over that batch via [`Emitter::binary`]'s auto-broadcast.
    /// `None` (the scalar case) leaves every draw sized exactly as before.
    batch_shape: Option<Vec<u64>>,
    /// The bound fields of record and table values, keyed by the container's
    /// [`NodeId`] and the field name: the per-field `func.func` arguments an
    /// aggregate ABI input was destructured into (see `crate::modes` and the
    /// crate doc), a scan's record state, a callable's record argument. A
    /// record has no monolithic tensor form, so its node is never bound in
    /// `memo`; a field access reaching it resolves here instead
    /// ([`Emitter::lower_field`]).
    columns: HashMap<(NodeId, String), Lowered>,
    tuple_inputs: HashMap<NodeId, BoundTuple>,
}

impl<'m> Emitter<'m> {
    pub fn new(m: &'m Module, dtype: Dtype) -> Self {
        Emitter {
            m,
            dtype,
            restrict_enzyme_compatible: crate::EmitOptions::default().restrict_enzyme_compatible,
            source_derivative: false,
            check_parameters: true,
            sufficient_statistics: true,
            fold_design_scans: false,
            integration: None,
            target: crate::Target::Cpu,
            ode_sensitivity_control: false,
            ode_two_pass: false,
            ode_coupled_pass: false,
            ode_coupled_needed: false,
            rules: crate::RulePolicy::default(),
            host_batch: false,
            runtime_batch_rank: 0,
            runtime_status: None,
            runtime_unmapped_check: false,
            runtime_codes: BTreeSet::new(),
            checked_parameters: HashSet::new(),
            pooling_yields: false,
            integrating: false,
            next: 0,
            memo: NodeMemo::default(),
            bound: HashSet::new(),
            scoped_types: HashMap::new(),
            scoped_inputs: HashMap::new(),
            inference_module: None,
            pure_ops: HashMap::new(),
            pointwise: HashMap::new(),
            softmaxes: HashSet::new(),
            expanded: HashMap::new(),
            axes: HashMap::new(),
            constants: HashMap::new(),
            known_rows: HashMap::new(),
            unrolling: 0,
            index_ranges: HashMap::new(),
            checked_indices: HashMap::new(),
            elementwise_products: HashMap::new(),
            broadcast_frame: Vec::new(),
            call_frame: Vec::new(),
            region_depth: 0,
            body: String::new(),
            solve_helpers: BTreeMap::new(),
            cur_key: None,
            building_sample: false,
            sample_keys: HashMap::new(),
            final_scan_keys: HashMap::new(),
            scan_demand: None,
            scan_terminals: HashMap::new(),
            scan_index: None,
            step_point_updates: false,
            batch_shape: None,
            columns: HashMap::new(),
            tuple_inputs: HashMap::new(),
        }
    }

    pub fn with_options(m: &'m Module, opts: &crate::EmitOptions) -> Self {
        Self::with_options_and_rules(m, opts, &crate::RulePolicy::default())
    }

    /// Create an emitter using a caller-selected egglog rule policy.
    pub fn with_options_and_rules(
        m: &'m Module,
        opts: &crate::EmitOptions,
        rules: &crate::RulePolicy,
    ) -> Self {
        let mut emitter = Self::new(m, opts.dtype);
        emitter.restrict_enzyme_compatible = opts.restrict_enzyme_compatible;
        emitter.source_derivative = opts.source_derivative;
        emitter.check_parameters = opts.check_parameters;
        emitter.sufficient_statistics = opts.sufficient_statistics;
        emitter.integration = opts.integration;
        emitter.target = opts.target;
        emitter.ode_sensitivity_control = opts.ode_sensitivity_control;
        emitter.rules = rules.clone();
        emitter
    }

    /// Create an emitter for the validated `inputs` and `outputs` ABI. The
    /// caller must bind those inputs and lower only leaves of those outputs.
    #[doc(hidden)]
    pub fn for_query(m: &'m Module, opts: &crate::EmitOptions) -> Self {
        Self::for_query_with_rules(m, opts, &crate::RulePolicy::default())
    }

    #[doc(hidden)]
    pub fn for_query_with_rules(
        m: &'m Module,
        opts: &crate::EmitOptions,
        rules: &crate::RulePolicy,
    ) -> Self {
        let mut emitter = Self::with_options_and_rules(m, opts, rules);
        emitter.scan_demand = rules.enables_ruleset("scan-demand").then(OnceLock::new);
        emitter
    }

    /// Drop the lowered values of `nodes`, so the next lowering recomputes them.
    pub(crate) fn forget_nodes(&mut self, nodes: &HashSet<NodeId>) {
        // Record each removal so an enclosing region gets its values back.
        for node in nodes {
            self.memo.remove(node);
        }
        self.columns.retain(|(node, _), _| !nodes.contains(node));
    }

    /// A new region's scratch emitter must preserve target restrictions.
    pub(super) fn scratch_emitter(&self) -> Self {
        let mut emitter = Self::new(self.m, self.dtype);
        emitter.restrict_enzyme_compatible = self.restrict_enzyme_compatible;
        emitter.source_derivative = self.source_derivative;
        emitter.check_parameters = self.check_parameters;
        emitter.sufficient_statistics = self.sufficient_statistics;
        emitter.integration = self.integration;
        emitter.target = self.target;
        emitter.ode_sensitivity_control = self.ode_sensitivity_control;
        emitter.rules = self.rules.clone();
        emitter.host_batch = self.host_batch;
        emitter.runtime_batch_rank = self.runtime_batch_rank;
        emitter.region_depth = self.region_depth + 1;
        emitter
    }

    /// Mark a lowering whose program is replayed over host batch axes, so
    /// layout choices can favour the batched graph.
    pub fn lower_for_host_batch(&mut self) {
        self.host_batch = true;
    }

    pub(crate) fn restrict_enzyme_compatible(&self) -> bool {
        self.restrict_enzyme_compatible
    }

    /// Whether a refusal that exists only because Enzyme cannot differentiate a
    /// lowering applies: never to a source derivative, which no Enzyme pass sees.
    pub(crate) fn refuse_for_enzyme(&self) -> bool {
        self.restrict_enzyme_compatible && !self.source_derivative
    }

    pub(crate) fn require_static_shape(&self, id: NodeId, ty: &MlirTy) -> Result<(), EmitError> {
        // Only a numeric tensor has a shape to check; an rng key (`tensor<2xui64>`)
        // or a tuple is judged by its own rules, not here.
        let dynamic = matches!(ty, MlirTy::Ranked(dims) if dims.contains(&None));
        if self.restrict_enzyme_compatible && dynamic {
            return Err(EmitError::at(
                id,
                "Enzyme restrictions require static tensor shapes",
            ));
        }
        Ok(())
    }

    // ---- rng-key threading (spec §07 rng ABI) -------------------------------

    /// Seed the threaded rng key — [`crate::registry::lower_sample`] calls this
    /// with a `builtin_sample`'s (already-lowered) rng argument before running
    /// the distribution builder, so every [`Emitter::rng`] draw the builder
    /// makes advances from this key.
    pub(crate) fn set_cur_key(&mut self, k: Value) {
        self.cur_key = Some(k);
    }

    /// Keep a sampler's ambient state separate from source nodes its builder
    /// lowers. The outermost sample still leaves its advanced key for @sample.
    pub(crate) fn with_sample_builder(
        &mut self,
        build: impl FnOnce(&mut Self) -> Result<Value, EmitError>,
    ) -> Result<Value, EmitError> {
        let previous = self.building_sample;
        self.building_sample = true;
        let result = build(self);
        self.building_sample = previous;
        result
    }

    /// The current threaded rng key. Panics if no key has been set — a draw
    /// reaching [`Emitter::rng`] outside a `builtin_sample` (which is the only
    /// thing that seeds a key) is an internal invariant violation, mirroring
    /// this module's other panic-on-bad-state discipline.
    pub(crate) fn cur_key(&self) -> Value {
        self.cur_key
            .clone()
            .expect("rng draw with no threaded key (builtin_sample must set_cur_key first)")
    }

    /// Record the advanced key `k` a `builtin_sample` node `id` produced, for
    /// the `get0(sample, 1)`/`get(sample, 2)` projection to read back.
    pub(crate) fn record_sample_key(&mut self, id: NodeId, k: Value) {
        self.sample_keys.insert(id, k);
    }

    /// The advanced key recorded for `builtin_sample` node `id`, or `None` if
    /// that node has not been lowered yet.
    pub(crate) fn sample_key(&self, id: NodeId) -> Option<Value> {
        self.sample_keys.get(&id).cloned()
    }

    /// `get0(states, n - 1)` / `get(states, n)` over a scan's rng-state column.
    /// The scan keeps only the state after its last step.
    fn final_scan_key(
        &mut self,
        id: NodeId,
        name: &str,
        args: &[NodeId],
    ) -> Result<Option<Value>, EmitError> {
        let [states, index] = args else {
            return Ok(None);
        };
        if !matches!(self.type_of(*states), Some(Type::Array { elem, .. }) if **elem == Type::RngState)
        {
            return Ok(None);
        }
        let column = self.lower_node(*states)?;
        let Some(&n) = self.final_scan_keys.get(&column.ssa) else {
            return Err(EmitError::at(
                id,
                "an array of rng states has no StableHLO lowering",
            ));
        };
        let last = match name {
            "get0" => n - 1,
            _ => n,
        };
        if matches!(self.m.node(*index), Node::Lit(Scalar::Int(k)) if *k == last as i64) {
            Ok(Some(column))
        } else {
            Err(EmitError::at(
                id,
                "a scan keeps only its last rng state; read it with get0(states, n - 1)",
            ))
        }
    }

    /// Set the fan-out batch shape [`Emitter::rng`] draws at — called by
    /// [`crate::registry::lower_sample`] with `[n]` around a batched iid
    /// `builtin_sample`, then [`Emitter::clear_batch_shape`]ed (even on error)
    /// so a later scalar sample in the same module is unaffected.
    pub(crate) fn set_batch_shape(&mut self, dims: Vec<u64>) {
        self.batch_shape = Some(dims);
    }

    /// Clear the fan-out batch shape — see [`Emitter::set_batch_shape`].
    pub(crate) fn clear_batch_shape(&mut self) {
        self.batch_shape = None;
    }

    /// The current fan-out batch shape, if a batched `builtin_sample` set one.
    /// `crate::registry`'s rejection samplers read this to switch a scalar
    /// [`draw_gamma`]-style `while` to its batched `[n]` form (Tier 2 fan-out):
    /// they must ALSO size their pre-drawn candidate batches at `[MAXITER, n]`,
    /// which needs the concrete `n` here, not just the `Emitter::rng` override.
    pub(crate) fn batch_shape(&self) -> Option<Vec<u64>> {
        self.batch_shape.clone()
    }

    /// The lowering profile, for samplers that choose their form by target.
    pub(crate) fn target(&self) -> crate::Target {
        self.target
    }

    /// Allocate a fresh SSA name (`%0`, `%1`, ...).
    fn fresh(&mut self) -> String {
        let name = format!("%{}", self.next);
        self.next += 1;
        name
    }

    /// Append an already-formatted op (one line, or a region's several
    /// lines) to the function body.
    fn push(&mut self, text: &str) {
        for line in text.lines() {
            self.body.push_str(line);
            self.body.push('\n');
        }
    }

    /// Reuse only explicitly pure, single-result operations. Keeping the full
    /// RHS preserves operand order, attributes, and concrete element types.
    fn pure(&mut self, rhs: String) -> String {
        self.pure_axes(rhs, Axes::default())
    }

    // ---- elementary ops -------------------------------------------------

    /// `%N = stablehlo.constant dense<x> : ty` — a (possibly splat, for a
    /// non-scalar `ty`) constant.
    pub fn constant(&mut self, x: f64, ty: MlirTy) -> Value {
        let ty_text = ty.render(self.dtype, ElemKind::Real);
        let lit = float_literal(self.dtype, x);
        let ssa = self.pure(format!("stablehlo.constant dense<{lit}> : {ty_text}"));
        self.remember_constant(&ssa, [Scalar::Real(x)]);
        // Finiteness predicates compare fixed values against infinity.
        // Arithmetic folds still reject non-finite results.
        if x.is_infinite() {
            self.constants
                .insert(ssa.clone(), flatppl_core::Packed::Real([x].into()));
        }
        Value {
            ssa,
            ty,
            elem: ElemKind::Real,
        }
    }

    /// A scalar-literal convenience: `constant(x, MlirTy::Scalar)`.
    pub fn scalar(&mut self, x: f64) -> Value {
        self.constant(x, MlirTy::Scalar)
    }

    /// The inclusive bounds of an integer value: from its producer, or from its fixed cells.
    pub(crate) fn known_range(&self, v: &Value) -> Option<(i64, i64)> {
        if v.elem != ElemKind::Int {
            return None;
        }
        if let Some(&range) = self.index_ranges.get(&v.ssa) {
            return Some(range);
        }
        let data = self.constants.get(&v.ssa)?;
        data.iter()
            .try_fold(None, |range: Option<(i64, i64)>, cell| match cell {
                Scalar::Int(n) => Some(Some(
                    range.map_or((n, n), |(lo, hi)| (lo.min(n), hi.max(n))),
                )),
                _ => None,
            })?
    }

    /// Whether a pure result is defined in the current region.
    pub(crate) fn pure_in_scope(&self, ssa: &str) -> bool {
        self.pure_ops.values().any(|known| known == ssa)
    }

    pub(crate) fn set_range(&mut self, v: &Value, range: (i64, i64)) {
        if v.elem == ElemKind::Int {
            self.index_ranges.insert(v.ssa.clone(), range);
        }
    }

    fn copy_range(&mut self, from: &Value, to: &Value) {
        if to.elem == ElemKind::Int
            && let Some(range) = self.known_range(from)
        {
            self.set_range(to, range);
        }
    }

    fn range_of_pair(
        &mut self,
        out: &Value,
        a: &Value,
        b: &Value,
        combine: impl Fn((i64, i64), (i64, i64)) -> Option<(i64, i64)>,
    ) {
        // Even an unknown integer acquires one bound from min or max.
        // A later sum or difference may wrap at the target width.
        let full = match self.dtype {
            Dtype::F32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
            Dtype::F64 => (i64::MIN, i64::MAX),
        };
        // On CPU the guard on a batched gather shares the index tensor
        // across readers. Removing it can duplicate the whole index map.
        let infer_partial = self.target != crate::Target::Cpu || out.ty == MlirTy::Scalar;
        let bounds = |v| {
            self.known_range(v)
                .or_else(|| infer_partial.then_some(full))
        };
        if out.elem == ElemKind::Int
            && let (Some(a), Some(b)) = (bounds(a), bounds(b))
            && let Some(range) = combine(a, b)
            && range != full
            && self.int_fits(range.0)
            && self.int_fits(range.1)
        {
            self.set_range(out, range);
        }
    }

    pub(crate) fn index_vector(&mut self, length: u64, zero_based: bool) -> Value {
        let ty = MlirTy::Ranked(vec![Some(length)]);
        let ssa = self.pure(format!(
            "stablehlo.iota dim = 0 : {}",
            ty.render(self.dtype, ElemKind::Int)
        ));
        let indices = Value {
            ssa,
            ty,
            elem: ElemKind::Int,
        };
        let start = i64::from(!zero_based);
        if let Ok(last) = i64::try_from(length) {
            self.set_range(&indices, (0, last - 1));
        }
        let result = if zero_based {
            indices
        } else {
            let one = self.int_value_const(1);
            self.add(&indices, &one)
        };
        if length <= constants::MAX_FOLDED_ELEMENTS as u64 {
            self.remember_constant(
                &result.ssa,
                (0..length).map(|i| Scalar::Int(i as i64 + start)),
            );
        }
        result
    }

    /// Pack literal data without emitting a scalar operation per element.
    /// Mixed kinds retain the normal path and its intermediate conversions.
    pub(crate) fn literal_vector(&mut self, args: &[NodeId], elem: ElemKind) -> Option<Value> {
        // Even literal nodes can be rebound by the declared runtime inputs.
        if args.iter().any(|id| self.memo.contains_key(id)) {
            return None;
        }
        let m: &Module = self.m;
        let values = args
            .iter()
            .map(|&id| match m.node(id) {
                Node::Lit(x) => Some(x),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let packed = flatppl_core::Packed::from_scalars(values)?;
        self.packed_vector(&packed, elem)
    }

    /// One dense constant for a packed literal vector, written straight from
    /// its buffer and remembered without copying it. `None` when an element
    /// has no constant form at `elem` (a kind mismatch, a non-finite real, an
    /// integer outside the dtype): the element-wise path handles those.
    pub(crate) fn packed_vector(
        &mut self,
        packed: &flatppl_core::Packed,
        elem: ElemKind,
    ) -> Option<Value> {
        use flatppl_core::Packed;
        use std::fmt::Write;
        let representable = match (packed, elem) {
            (Packed::Bool(_), ElemKind::Bool) => true,
            (Packed::Int(v), ElemKind::Int) => v.iter().all(|&i| self.int_fits(i)),
            (Packed::Real(v), ElemKind::Real) => v.iter().all(|x| x.is_finite()),
            _ => false,
        };
        if !representable || packed.is_empty() {
            return None;
        }
        let ty = MlirTy::Ranked(vec![Some(packed.len() as u64)]);
        let ty_text = ty.render(self.dtype, elem);
        let mut text = String::with_capacity(packed.len() * 4 + ty_text.len() + 32);
        text.push_str("stablehlo.constant dense<[");
        for i in 0..packed.len() {
            if i != 0 {
                text.push_str(", ");
            }
            match packed {
                Packed::Bool(v) => text.push_str(if v[i] { "true" } else { "false" }),
                Packed::Int(v) => write!(text, "{}", v[i]).expect("write to String"),
                Packed::Real(v) => {
                    // `render_float_literal` without allocating each token.
                    let start = text.len();
                    write!(text, "{}", v[i]).expect("write to String");
                    if !text[start..].contains(['.', 'e', 'E']) {
                        text.push_str(".0");
                    }
                }
            }
        }
        write!(text, "]> : {ty_text}").expect("write to String");
        let ssa = self.pure(text);
        self.remember_packed(&ssa, packed);
        Some(Value { ssa, ty, elem })
    }

    /// Positive infinity, including the `neg(inf)` log-density floor.
    pub fn inf(&mut self, ty: MlirTy) -> Value {
        self.constant(f64::INFINITY, ty)
    }

    /// One elementwise unary op: `%N = {op} %a : ty`. Result type copies the
    /// operand's `MlirTy` — elementwise ops are shape-preserving. The result
    /// `elem` copies `a`'s (kind-polymorphic `neg`/`abs` pass their operand's
    /// own `Int`/`Real` through unchanged; every real-only caller
    /// (`log`/`exp`/`sqrt`/`cos`/`invlogit`/…) only ever reaches this with an
    /// already-`Real` `a` — the caller converted it first — so the pass-
    /// through is equally correct there).
    pub fn unary(&mut self, op: &str, a: &Value) -> Value {
        if let Some(value) = self.fold_unary(op, a) {
            return value;
        }
        // Unary maps commute with a change of logical axes. Evaluate the map
        // on the source so that other views can share its physical result.
        if self.source_derivative
            && self.target == crate::Target::Cpu
            && let Some(Pointwise::Reshape(input)) = self.pointwise.get(&a.ssa).map(|p| &p.op)
            && input.ty == a.ty
        {
            let input = input.clone();
            let out = self.unary(op, &input);
            return self.axes_view(&out, self.axes_of(a));
        }
        let ssa = if self.target == crate::Target::Cpu
            && matches!(self.dtype, Dtype::F64)
            && matches!(
                op,
                "stablehlo.exponential" | "stablehlo.sine" | "stablehlo.log" | "stablehlo.logistic"
            )
            && let Some(value) = self.repeated_unary(op, a)
        {
            value.ssa
        } else if self.source_derivative
            && op == "stablehlo.logistic"
            // GPU f32 recomputes the sigmoid more cheaply than storing its tail.
            && (self.target == crate::Target::Cpu || matches!(self.dtype, Dtype::F64))
            && let Some(value) = self.shared_logistic(a)
        {
            value.ssa
        } else {
            self.pure_like(self.unary_rhs(op, a), a)
        };
        // A downstream density can still recover its log rate or logit.
        self.remember_pointwise(&ssa, a, Pointwise::Unary(op.to_owned(), a.clone()));
        Value {
            ssa,
            ty: a.ty.clone(),
            elem: a.elem,
        }
    }

    fn unary_rhs(&self, op: &str, a: &Value) -> String {
        format!("{op} {} : {}", a.ssa, a.ty.render(self.dtype, a.elem))
    }

    fn cached_unary(&self, op: &str, a: &Value) -> Option<Value> {
        let key = (self.unary_rhs(op, a), self.axes.get(&a.ssa).cloned());
        let ssa = self.pure_ops.get(&key)?.clone();
        Some(Value {
            ssa,
            ty: a.ty.clone(),
            elem: a.elem,
        })
    }

    /// Emit one elementwise binary op at `a`'s shape, with NO broadcasting —
    /// the raw text primitive [`Emitter::binary`] wraps. Both operands are
    /// assumed to already share `a`'s shape (the caller has broadcast a scalar
    /// operand up first, if needed) AND `a`'s `elem` (the caller has
    /// reconciled a kind mismatch first, if needed) — the result `elem`
    /// copies `a`'s.
    fn emit_binary(&mut self, op: &str, a: &Value, b: &Value) -> Value {
        if let Some(value) = self.fold_binary(op, a, b) {
            return value;
        }
        // As for unary maps, the primal and its pullback may see the
        // same columns through different logical axes. Both operands
        // already have their final physical shape after broadcast_pair.
        if self.source_derivative
            && self.target == crate::Target::Cpu
            && let Some(Pointwise::Reshape(x)) = self.pointwise.get(&a.ssa).map(|p| &p.op)
            && let Some(Pointwise::Reshape(y)) = self.pointwise.get(&b.ssa).map(|p| &p.op)
            && x.ty == a.ty
            && y.ty == b.ty
            && self.axes_of(x) == self.axes_of(y)
        {
            let (x, y) = (x.clone(), y.clone());
            let out = self.emit_binary(op, &x, &y);
            return self.axes_view(&out, self.axes_of(a));
        }
        // A loop step often reads these components again before storing the
        // vector. Keeping them scalar avoids one GPU kernel per intermediate
        // vector. Slicing a computed tensor can instead duplicate its producer.
        if let Some(width) = self.step_width(a)
            && matches!(
                op,
                "stablehlo.add" | "stablehlo.subtract" | "stablehlo.multiply" | "stablehlo.divide"
            )
            && self.batch_rank(a) == 0
            && self.batch_rank(b) == 0
            && ((self.component_step_operand(a) && self.simple_step_operand(b))
                || (self.component_step_operand(b) && self.simple_step_operand(a)))
        {
            let rows = (0..width)
                .map(|i| {
                    let a = self.step_component(a, i);
                    let b = self.step_component(b, i);
                    self.emit_binary(op, &a, &b)
                })
                .collect::<Vec<_>>();
            let v = self.vector(&rows);
            return self.axes_view(&v, self.axes_of(a));
        }
        // Scalar dots through slice/reshape chains crash Enzyme's adjoint.
        // Only products of two dynamic tensors need the dot lowering to
        // preserve zero-factor derivatives.
        let ssa = if self.restrict_enzyme_compatible
            && a.elem == ElemKind::Real
            && op == "stablehlo.multiply"
            && !shape(&a.ty).is_empty()
            && !self.constants.contains_key(&a.ssa)
            && !self.constants.contains_key(&b.ssa)
        {
            self.product_pair(a, b).ssa
        } else {
            let ty_text = a.ty.render(self.dtype, a.elem);
            self.pure_like(format!("{op} {}, {} : {ty_text}", a.ssa, b.ssa), a)
        };
        self.remember_pointwise(
            &ssa,
            a,
            Pointwise::Binary(op.to_owned(), a.clone(), b.clone()),
        );
        Value {
            ssa,
            ty: a.ty.clone(),
            elem: a.elem,
        }
    }

    /// One elementwise binary op: `%N = {op} %a, %b : ty`. Two operand
    /// mismatches are reconciled before emitting, so every direct caller
    /// (both `crate::ops`'s dispatch table AND `crate::registry`'s
    /// distribution builders, which call `add`/`sub`/`mul`/`neg`/`abs`
    /// directly — those never carry a `NodeId` to coerce against an inferred
    /// result kind) gets well-typed StableHLO with no extra ceremony:
    ///
    /// - **Elem-kind** (spec §03 `booleans ⊂ integers ⊂ reals`): a mismatched
    ///   pair widens the narrower operand up to the wider (via
    ///   [`Emitter::convert`], [`elem_rank`]'s ordering) BEFORE anything else —
    ///   e.g. an `Int` `k` mixed with a `Real` parameter (a discrete
    ///   distribution's logpdf, `k * log(rate)`) converts `k` to `Real`
    ///   first. A matching pair (both `Int`, e.g. Binomial's `n - k`) is left
    ///   alone, so an all-integer expression stays integer end to end.
    /// - **Shape** ([`Emitter::broadcast_pair`], spec §04 "Broadcasting"):
    ///   when one operand is a `Scalar` and the other `Ranked`, the scalar is
    ///   [`Emitter::broadcast_scalar`]d up to the ranked shape (StableHLO's
    ///   elementwise ops require identical operand shapes) — the mechanism a
    ///   fan-out Tier-1 iid draw relies on to mix a batched `[n]` draw with
    ///   the distribution's scalar parameters/constants. When BOTH operands
    ///   are `Ranked` but their shapes differ, each size-1 axis expands to
    ///   the other side's size via [`Emitter::broadcast_in_dim`] — the
    ///   mechanism an `iid(Dist, n)` density's length-1 array-of-records
    ///   parameters need to combine with the length-`n` observation vector.
    ///
    /// When both already match (every `@logdensity` path and every scalar
    /// `@sample` this emitter built before Task A2 — inference has kind- and
    /// shape-unified their operands upstream, plus every same-length batched
    /// pair), neither reconciliation emits anything and the output is
    /// byte-identical to before. A genuinely incompatible Ranked-vs-Ranked
    /// pair (different rank, or an axis neither equal nor size-1) panics — an
    /// internal invariant violation upstream type-checking should have ruled
    /// out, per this module's doc comment.
    pub fn binary(&mut self, op: &str, a: &Value, b: &Value) -> Value {
        if crate::complex::has_complex(a, b)
            && matches!(
                op,
                "stablehlo.add"
                    | "stablehlo.subtract"
                    | "stablehlo.multiply"
                    | "stablehlo.divide"
                    | "stablehlo.power"
            )
        {
            let left = crate::complex::split(self, a);
            if op == "stablehlo.divide" && b.elem != ElemKind::Complex {
                let re = self.div(&left.0, b);
                let im = self.div(&left.1, b);
                return self.join_complex(&re, &im);
            }
            let right = crate::complex::split(self, b);
            let (re, im) = crate::complex::binary_parts(self, op, left, right);
            return self.join_complex(&re, &im);
        }
        // §03 embeds booleans as 0 and 1 in arithmetic. Even a pair
        // of predicates needs integer width for the sum or difference.
        let target = if a.elem == ElemKind::Bool
            && b.elem == ElemKind::Bool
            && matches!(
                op,
                "stablehlo.add" | "stablehlo.subtract" | "stablehlo.multiply"
            ) {
            ElemKind::Int
        } else if elem_rank(a.elem) >= elem_rank(b.elem) {
            a.elem
        } else {
            b.elem
        };
        let a = self.convert(a, target);
        let b = self.convert(b, target);
        let (a, b) = self.broadcast_pair(&a, &b);
        self.emit_binary(op, &a, &b)
    }

    pub fn add(&mut self, a: &Value, b: &Value) -> Value {
        let out = self.binary("stablehlo.add", a, b);
        self.range_of_pair(&out, a, b, |(a, b), (c, d)| {
            Some((a.checked_add(c)?, b.checked_add(d)?))
        });
        out
    }
    pub fn sub(&mut self, a: &Value, b: &Value) -> Value {
        let out = self.binary("stablehlo.subtract", a, b);
        self.range_of_pair(&out, a, b, |(a, b), (c, d)| {
            Some((a.checked_sub(d)?, b.checked_sub(c)?))
        });
        out
    }
    pub fn mul(&mut self, a: &Value, b: &Value) -> Value {
        self.binary("stablehlo.multiply", a, b)
    }
    /// A binary op that ONLY has real semantics (`divide`/`power`): both
    /// operands are [`Emitter::convert`]ed to [`ElemKind::Real`] first,
    /// unconditionally — unlike [`Emitter::binary`]'s kind-polymorphic
    /// widening (which would leave a matching `Int`/`Int` pair alone),
    /// `divide(3, 4)` must still be the real division `0.75`, never an
    /// integer floor division (that's the separate, unimplemented `div`
    /// head). Both callers (`crate::ops`'s dispatch table AND
    /// `crate::registry`'s distribution builders, e.g. a literal-parameter
    /// `Gamma(2, 1)`'s `rate^shape`) get this for free with no extra
    /// ceremony at the call site.
    fn binary_real(&mut self, op: &str, a: &Value, b: &Value) -> Value {
        if crate::complex::has_complex(a, b) {
            return self.binary(op, a, b);
        }
        let a = self.convert(a, ElemKind::Real);
        let b = self.convert(b, ElemKind::Real);
        self.binary(op, &a, &b)
    }

    /// A unary op that ONLY has real semantics (`log`/`exp`/`sqrt`/`cos`/
    /// `invlogit`/`sin`/`floor` — none of these are meaningful StableHLO
    /// integer ops): the operand is [`Emitter::convert`]ed to
    /// [`ElemKind::Real`] first, unconditionally. Unlike [`Emitter::unary`]
    /// (kind-polymorphic `neg`/`abs`, which pass an `Int` operand through),
    /// this fixes e.g. `crate::registry::gamma_logpdf`'s `log(&rate)`/
    /// `lgamma(&shape)` for a literal-parameter `Gamma(2, 1)` — `shape`/
    /// `rate` are `Int` value constants there, with no `NodeId` for the
    /// caller to coerce against an inferred result kind (registry.rs calls
    /// these directly, never through `crate::ops`'s dispatch table).
    fn unary_real(&mut self, op: &str, a: &Value) -> Value {
        let a = self.convert(a, ElemKind::Real);
        self.unary(op, &a)
    }

    pub fn div(&mut self, a: &Value, b: &Value) -> Value {
        if let Some(value) = self.unshifted_softmax(a, b) {
            return value;
        }
        self.binary_real("stablehlo.divide", a, b)
    }
    pub fn pow(&mut self, a: &Value, b: &Value) -> Value {
        self.binary_real("stablehlo.power", a, b)
    }

    /// `%N = stablehlo.divide %a, %b : ty` — the raw, KIND-POLYMORPHIC divide
    /// [`Emitter::binary`] wraps, unlike [`Emitter::div`]'s `binary_real`
    /// (which unconditionally forces both operands to `Real`). [`Emitter::
    /// floor_div`]'s correction algorithm needs StableHLO's native INTEGER
    /// `divide` — truncating toward zero — so it must stay off `div`'s
    /// real-forcing path entirely; every caller here already has both
    /// operands `Int` (spec §07 `div`'s domain, from inference), so
    /// `binary`'s kind-polymorphic widening is a no-op and this simply emits
    /// the same op text at `Int`.
    fn trunc_div(&mut self, a: &Value, b: &Value) -> Value {
        self.binary("stablehlo.divide", a, b)
    }

    /// `%N = stablehlo.remainder %a, %b : ty` — StableHLO's native truncated
    /// remainder (sign of the dividend `a`), kind-polymorphic via
    /// [`Emitter::binary`] like [`Emitter::trunc_div`]. Used by [`Emitter::
    /// floor_mod`]'s correction algorithm; unlike `div`, `mod` has no
    /// real-only counterpart to stay off — nothing else in this emitter
    /// needs a real remainder.
    fn rem(&mut self, a: &Value, b: &Value) -> Value {
        self.binary("stablehlo.remainder", a, b)
    }

    /// `div(a, b) = ⌊a/b⌋` (spec §07 integer floor division, `Int` operands,
    /// `b ≠ 0`). StableHLO's integer `divide` ([`Emitter::trunc_div`])
    /// truncates TOWARD ZERO, not down, so the two disagree exactly when the
    /// truncated remainder `r = a - q_t*b` is nonzero AND its sign differs
    /// from the divisor's — the one case corrected here by stepping the
    /// truncated quotient down by one. `signs_differ` is a boolean XOR,
    /// computed as `r_neg != b_neg` via [`Emitter::compare`]'s `"NE"`
    /// direction (valid for `i1` operands, unlike an ordering compare).
    pub fn floor_div(&mut self, a: &Value, b: &Value) -> Value {
        let q_t = self.trunc_div(a, b);
        let prod = self.mul(&q_t, b);
        let r = self.sub(a, &prod);
        let zero = self.int_value_const(0);
        let r_nz = self.compare("NE", &r, &zero);
        let r_neg = self.compare("LT", &r, &zero);
        let b_neg = self.compare("LT", b, &zero);
        let signs_differ = self.compare("NE", &r_neg, &b_neg);
        let need_fix = self.and(&r_nz, &signs_differ);
        let one = self.int_value_const(1);
        let q_minus1 = self.sub(&q_t, &one);
        self.select(&need_fix, &q_minus1, &q_t)
    }

    /// `mod(a, b) = a − b·⌊a/b⌋` (spec §07 floored modulo, `Int` operands,
    /// `b ≠ 0`; the result takes the DIVISOR's sign — Python `%`, not C `%`).
    /// Same sign-correction shape as [`Emitter::floor_div`], applied to
    /// StableHLO's truncated `remainder` ([`Emitter::rem`], sign of the
    /// dividend `a`) instead: nonzero and sign-disagreeing with `b` means the
    /// floored remainder is `r_t + b`.
    pub fn floor_mod(&mut self, a: &Value, b: &Value) -> Value {
        let r_t = self.rem(a, b);
        let zero = self.int_value_const(0);
        let r_nz = self.compare("NE", &r_t, &zero);
        let r_neg = self.compare("LT", &r_t, &zero);
        let b_neg = self.compare("LT", b, &zero);
        let signs_differ = self.compare("NE", &r_neg, &b_neg);
        let need_fix = self.and(&r_nz, &signs_differ);
        let r_plus_b = self.add(&r_t, b);
        self.select(&need_fix, &r_plus_b, &r_t)
    }

    pub fn neg(&mut self, a: &Value) -> Value {
        if a.elem == ElemKind::Bool {
            let integer = self.convert(a, ElemKind::Int);
            return self.unary("stablehlo.negate", &integer);
        }
        self.unary("stablehlo.negate", a)
    }
    pub fn log(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.log", a)
    }
    pub fn exp(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.exponential", a)
    }
    pub fn sqrt(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.sqrt", a)
    }
    pub fn abs(&mut self, a: &Value) -> Value {
        // Both absolute value and squaring preserve 0 and 1.
        if a.elem == ElemKind::Bool {
            return self.convert(a, ElemKind::Real);
        }
        if a.elem == ElemKind::Complex {
            let (re, im) = crate::complex::split(self, a);
            return crate::complex::magnitude(self, &re, &im);
        }
        self.unary("stablehlo.abs", a)
    }
    pub fn cos(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.cosine", a)
    }
    /// `invlogit(x) = 1/(1+exp(-x))` (the logistic sigmoid, §07) — emitted as the
    /// native `stablehlo.logistic`, which is numerically stable (no `exp`
    /// overflow for large-magnitude `x`) and IREE-supported, rather than the
    /// naive composition. Rank-preserving, so it batches under `broadcast`
    /// (`invlogit.(linear_predictor)`) via the shared unary path.
    pub fn invlogit(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.logistic", a)
    }
    /// `stablehlo.sine` — a NEW op form for this crate (Task 14's Cauchy
    /// `@sample`, which needs `tan(t) = sin(t) / cos(t)`; no `chlo`/
    /// `stablehlo` `tan` op is used, mirroring [`Emitter::cos`]'s existing
    /// `stablehlo.cosine`). Parser-validated against the real StableHLO
    /// parser (jax 0.10.2, `jax._src.interpreters.mlir.make_ir_context`),
    /// same discipline as every other op text this module emits.
    pub fn sin(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.sine", a)
    }
    /// `stablehlo.floor` — a NEW op form for this crate (Task 16's Geometric
    /// `@sample`, `floor(log(U) / log(1 - p))`, the only discrete sampler that
    /// rounds a real-valued inverse-CDF down to an integer count). Elementwise,
    /// shape-preserving, same plain `: ty` form as every other `stablehlo.*`
    /// unary; parser-validated against the real StableHLO parser (jax 0.10.2),
    /// same discipline as [`Emitter::sin`].
    pub fn floor(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.floor", a)
    }
    /// `stablehlo.round_nearest_even` — spec §07 `round`, "nearest integer,
    /// half to even (IEEE 754 default)". StableHLO's other rounding op
    /// (`round_nearest_afz`) breaks ties away from zero, so it is the wrong
    /// one. The result stays in the FLOAT dtype (an f32/f64 holding an
    /// integral value), never converted to an integer tensor: the
    /// determiniser's discrete-pushforward gate wraps this in §07 `real`
    /// precisely so the forward map is not re-evaluated in integer
    /// arithmetic.
    pub fn round_nearest_even(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.round_nearest_even", a)
    }
    /// `stablehlo.ceil` — spec §07 `ceil`, $\lceil x \rceil$. The mirror of
    /// [`Emitter::floor`], same plain `: ty` unary form; parser-validated
    /// against `iree-base-compiler` 3.11's StableHLO parser.
    pub fn ceil(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.ceil", a)
    }
    /// Spec §07 `log10`, $\log_{10}(x)$ — `log(x) / ln(10)`, with `ln(10)` a
    /// literal constant rather than a runtime `log(10)`. StableHLO has no
    /// base-10 log op.
    ///
    /// Written as a DIVISION by `ln(10)`, not a multiply by its reciprocal:
    /// `1/ln(10)` is not exactly representable, so the multiply would add a
    /// second rounding on top of the division's one.
    pub fn log10(&mut self, a: &Value) -> Value {
        let lx = self.log(a);
        let ln10 = self.constant_like(std::f64::consts::LN_10, &lx);
        self.div(&lx, &ln10)
    }
    /// Spec §07 `log2`, $\log_{2}(x)$ — `log(x) / ln(2)`, exactly as
    /// [`Emitter::log10`] handles its base. StableHLO has no base-2 log op, and
    /// the division keeps the single rounding a multiply by the inexact
    /// `1/ln(2)` would double.
    pub fn log2(&mut self, a: &Value) -> Value {
        let lx = self.log(a);
        let ln2 = self.constant_like(std::f64::consts::LN_2, &lx);
        self.div(&lx, &ln2)
    }
    /// Spec §07 `abs2`, $\vert x\vert^2$ — `x * x` over the reals this crate
    /// emits (no complex element type, so $\vert x\vert^2 = x^2$). Kind-
    /// polymorphic through [`Emitter::mul`], so an integer operand keeps an
    /// integer square.
    pub fn abs2(&mut self, a: &Value) -> Value {
        // Both absolute value and squaring preserve 0 and 1.
        if a.elem == ElemKind::Bool {
            return self.convert(a, ElemKind::Real);
        }
        if a.elem == ElemKind::Complex {
            let (re, im) = crate::complex::split(self, a);
            return crate::complex::squared_magnitude(self, &re, &im);
        }
        self.mul(a, a)
    }
    /// Spec §07 `atan2(y, x)`, in the correct quadrant — the core
    /// `stablehlo.atan2` op [`Emitter::atan`] already partially applies, plus
    /// an origin gate.
    ///
    /// The gate is normative, not defensive. §07: "`atan2(0, 0)` returns `0`",
    /// and the bare op does NOT deliver it: compiled through
    /// `iree-base-compiler` 3.11 (llvm-cpu) `stablehlo.atan2 0, 0` returns
    /// **NaN**, because the pipeline lowers it as an `atan(y/x)` with a
    /// quadrant fixup and `0/0` is NaN before the fixup runs. Every other
    /// quadrant and both axes match `np.arctan2` to f32, measured — so only
    /// the one point §07 pins needs selecting over.
    ///
    /// [`Emitter::atan`] deliberately does NOT route through here: its `x` is
    /// the constant `1`, so the origin is unreachable and the gate would be
    /// three dead ops in every `atan` a `pushfwd` emits.
    pub fn atan2(&mut self, y: &Value, x: &Value) -> Value {
        let raw = self.binary_real("stablehlo.atan2", y, x);
        let zero = self.constant_like(0.0, &raw);
        let y_zero = self.compare("EQ", y, &zero);
        let x_zero = self.compare("EQ", x, &zero);
        let origin = self.and(&y_zero, &x_zero);
        self.select(&origin, &zero, &raw)
    }
    /// Spec §07 binary `min(a, b)` / `max(a, b)`, $\min(a, b)$ / $\max(a, b)$
    /// — NOT the same-named-family reductions `minimum`/`maximum`, which
    /// [`crate::ops::lower_extremum`] lowers over an array. Kind-polymorphic
    /// through [`Emitter::binary`], so an all-integer pair stays integer;
    /// `crate::ops` refuses a `Bool` operand, which §07's `reals` domain does
    /// not admit.
    pub fn min(&mut self, a: &Value, b: &Value) -> Value {
        let out = self.binary("stablehlo.minimum", a, b);
        self.range_of_pair(&out, a, b, |(a, b), (c, d)| Some((a.min(c), b.min(d))));
        out
    }
    /// See [`Emitter::min`].
    pub fn max(&mut self, a: &Value, b: &Value) -> Value {
        let out = self.binary("stablehlo.maximum", a, b);
        self.range_of_pair(&out, a, b, |(a, b), (c, d)| Some((a.max(c), b.max(d))));
        out
    }

    // ---- §06 change-of-variables inverse heads -----------------------------
    //
    // The inverses `crate::ops` needs for an open-image `pushfwd` density:
    // each forward map's partner (`invlogit`→`logit`, `atan`→`tan`, …) plus
    // the two heads a forward's own log-volume term spells (`cosh` for
    // `sinh`, `tanh` for `tanh`). Every construct below was checked against
    // the real MLIR parser AND Enzyme-JAX for value and gradient; where the
    // obvious single op is differentiated WRONGLY, the composed form is used
    // instead and the reason recorded on the helper.

    /// `logit(p) = log(p / (1 − p))` — spec §07's formula verbatim, over core
    /// StableHLO ops. §07: "`logit` and `probit` evaluate to `-inf` at
    /// $p = 0$ and `inf` at $p = 1$", which IEEE division delivers with no
    /// gate: at `p = 0` the ratio is `0/1 = 0` so `log 0 = −inf`, and at
    /// `p = 1` it is `1/0 = +inf` so `log(+inf) = +inf`.
    pub(crate) fn logit(&mut self, a: &Value) -> Value {
        let one = self.constant_like(1.0, a);
        let omp = self.sub(&one, a);
        let ratio = self.div(a, &omp);
        self.log(&ratio)
    }

    /// `probit(p) = Φ⁻¹(p)` (spec §07's standard-normal quantile), as the rational
    /// approximation of the Cephes `ndtri`:
    ///
    /// - for `exp(-2) < p ≤ 1 − exp(-2)`, with `w = p − ½`:
    ///   `Φ⁻¹(p) = √(2π) · (w + w³ R(w²)/S(w²))`;
    /// - in either tail, with `y = min(p, 1 − p)` and `z = √(−2 ln y)`:
    ///   `Φ⁻¹(p) = ±(z − ln z / z − P(1/z) / (z Q(1/z)))`, one rational pair for
    ///   `z < 8` and one beyond.
    ///
    /// The tail never forms `2p − 1`, so `p = 1e-20` keeps its full precision
    /// (`√2 · erf_inv(2p − 1)` gave `-inf` there). `p = 0` and `p = 1` give
    /// `∓inf`, and `p` outside `[0, 1]` or NaN gives NaN. Every step is an
    /// elementary operation, so the lowering has a derivative under any
    /// transform.
    #[allow(clippy::excessive_precision)] // the digits as published
    pub(crate) fn probit(&mut self, p: &Value) -> Value {
        let p = &self.convert(p, ElemKind::Real);
        let expm2 = 0.135_335_283_236_612_69; // exp(-2)
        let low = self.constant_like(expm2, p);
        let high = self.constant_like(1.0 - expm2, p);
        let one = self.constant_like(1.0, p);
        let half = self.constant_like(0.5, p);
        let zero = self.constant_like(0.0, p);
        let in_low = self.compare("LE", p, &low);
        let in_high = self.compare("GT", p, &high);
        let tail = self.or(&in_low, &in_high);

        // Centre: each lane reads w at the centre or at 0.
        let w_all = self.sub(p, &half);
        let w = self.select(&tail, &zero, &w_all);
        let w2 = self.mul(&w, &w);
        let r = self.polynomial(&w2, &NDTRI_P0, false);
        let s = self.polynomial(&w2, &NDTRI_Q0, true);
        let ratio = self.div(&r, &s);
        let cubic = self.mul(&w2, &ratio);
        let correction = self.mul(&w, &cubic);
        let centre = self.add(&w, &correction);
        let s2pi = self.constant_like(2.506_628_274_631_000_502_42, p);
        let centre = self.mul(&centre, &s2pi);

        // Tails: each lane reads y in the tail or at ½.
        let upper = self.sub(&one, p);
        let y_all = self.select(&in_high, &upper, p);
        let y = self.select(&tail, &y_all, &half);
        let log_y = self.log(&y);
        let minus_two = self.constant_like(-2.0, p);
        let z2 = self.mul(&minus_two, &log_y);
        let z = self.sqrt(&z2);
        let log_z = self.log(&z);
        let lead = self.div(&log_z, &z);
        let x0 = self.sub(&z, &lead);
        let inv = self.div(&one, &z);
        let near = self.polynomial(&inv, &NDTRI_P1, false);
        let near_q = self.polynomial(&inv, &NDTRI_Q1, true);
        let near = self.div(&near, &near_q);
        let far = self.polynomial(&inv, &NDTRI_P2, false);
        let far_q = self.polynomial(&inv, &NDTRI_Q2, true);
        let far = self.div(&far, &far_q);
        let eight = self.constant_like(8.0, p);
        let is_near = self.compare("LT", &z, &eight);
        let rational = self.select(&is_near, &near, &far);
        let x1 = self.mul(&inv, &rational);
        let magnitude = self.sub(&x0, &x1);
        let negative = self.neg(&magnitude);
        let tail_value = self.select(&in_high, &magnitude, &negative);

        let value = self.select(&tail, &tail_value, &centre);
        // The endpoints are exact: ln 0 would give inf − inf in the tail.
        let at_zero = self.compare("EQ", p, &zero);
        let at_one = self.compare("EQ", p, &one);
        let minus_inf = self.constant_like(f64::NEG_INFINITY, p);
        let plus_inf = self.constant_like(f64::INFINITY, p);
        let value = self.select(&at_zero, &minus_inf, &value);
        self.select(&at_one, &plus_inf, &value)
    }

    /// `Σ cᵢ xⁿ⁻ⁱ` for `coeffs = [c₀, …, cₙ₋₁]` (highest power first), with a leading
    /// `xⁿ` term when `monic`: the Cephes `polevl` and `p1evl` forms.
    fn polynomial(&mut self, x: &Value, coeffs: &[f64], monic: bool) -> Value {
        let mut coeffs = coeffs.iter();
        let mut acc = if monic {
            let c = self.constant_like(*coeffs.next().expect("a non-empty table"), x);
            self.add(x, &c)
        } else {
            self.constant_like(*coeffs.next().expect("a non-empty table"), x)
        };
        for &c in coeffs {
            let scaled = self.mul(&acc, x);
            let c = self.constant_like(c, x);
            acc = self.add(&scaled, &c);
        }
        acc
    }

    /// `invprobit(x) = Φ(x) = ½·erfc(-x / √2)` (spec §07's standard-normal
    /// CDF). The complementary error function retains lower-tail probabilities
    /// where adding one to `erf(x / √2)` would cancel.
    pub(crate) fn invprobit(&mut self, a: &Value) -> Value {
        let sqrt2 = self.constant_like(std::f64::consts::SQRT_2, a);
        let z = self.div(a, &sqrt2);
        let neg_z = self.neg(&z);
        let tail = self.chlo_unary("chlo.erfc", &neg_z);
        let half = self.constant_like(0.5, a);
        self.mul(&half, &tail)
    }

    /// `expm1(x) = eˣ − 1` (spec §07) — core
    /// `stablehlo.exponential_minus_one`.
    pub(crate) fn expm1(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.exponential_minus_one", a)
    }

    /// `log1mexp(x) = ln(1 − eˣ)` (spec §07, domain `interval(-inf, 0)`). Above
    /// −ln 2, `log(−expm1(x))` keeps the accuracy of `1 − eˣ` near 0; at or below
    /// it, `log1p(−eˣ)` does. Each branch reads `x` held at an interior point of
    /// its own range (−½ and −1), so the branch a target may also evaluate stays
    /// finite. The held point is not the cut: `select(x > c, x, c)` folds to
    /// `max(x, c)`, whose derivative at the tie x = c is not the branch's.
    /// `log1mexp(0) = −inf`; above 0 the value is nan, outside the domain.
    pub(crate) fn log1mexp(&mut self, a: &Value) -> Value {
        let a = self.convert(a, ElemKind::Real);
        let cut = self.constant_like(-std::f64::consts::LN_2, &a);
        let near = self.compare("GT", &a, &cut);
        let near_hold = self.constant_like(-0.5, &a);
        let far_hold = self.constant_like(-1.0, &a);
        let near_x = self.select(&near, &a, &near_hold);
        let far_x = self.select(&near, &far_hold, &a);
        let small = self.expm1(&near_x);
        let small = self.neg(&small);
        let near_v = self.log(&small);
        let large = self.exp(&far_x);
        let large = self.neg(&large);
        let far_v = self.log1p(&large);
        self.select(&near, &near_v, &far_v)
    }

    /// softplus(x) = max(x, 0) + log1p(exp(−|x|)).
    /// Opposite logits share the tail and its choice of side at zero.
    /// Select the complete branches so AD cannot break a separate max tie.
    pub(crate) fn softplus(&mut self, a: &Value) -> Value {
        let a = self.convert(a, ElemKind::Real);
        let (x, reversed) = match self.pointwise.get(&a.ssa).map(|p| &p.op) {
            Some(Pointwise::Unary(op, x)) if op == "stablehlo.negate" => (x.clone(), true),
            _ => (a.clone(), false),
        };
        let zero = self.constant_like(0.0, &x);
        let nonnegative = self.compare("GE", &x, &zero);
        let exponent = if self.restrict_enzyme_compatible {
            let negative = self.neg(&x);
            self.select(&nonnegative, &negative, &x)
        } else {
            let magnitude = self.abs(&x);
            self.neg(&magnitude)
        };
        let decay = self.exp(&exponent);
        let tail = self.log1p(&decay);
        let shifted = self.add(&a, &tail);
        if reversed {
            self.select(&nonnegative, &tail, &shifted)
        } else {
            self.select(&nonnegative, &shifted, &tail)
        }
    }

    /// `logaddexp(a, b) = ln(eᵃ + eᵇ)` (spec §07): the larger argument plus
    /// `log1p(e^{smaller − larger})`, which never overflows. Ordering by `a ≥ b`
    /// rather than by `max` gives each argument a derivative of ½ at a tie. Two
    /// equal infinite arguments give that infinity; their difference would be nan,
    /// so both read 0 in the other branch.
    pub(crate) fn logaddexp(&mut self, a: &Value, b: &Value) -> Value {
        let (a, b) = self.broadcast_pair(a, b);
        let a = self.convert(&a, ElemKind::Real);
        let b = self.convert(&b, ElemKind::Real);
        let inf = self.constant_like(f64::INFINITY, &a);
        let zero = self.constant_like(0.0, &a);
        let same = self.compare("EQ", &a, &b);
        let magnitude = self.abs(&a);
        let infinite = self.compare("EQ", &magnitude, &inf);
        let both_infinite = self.and(&same, &infinite);
        let a_first = self.compare("GE", &a, &b);
        let high = self.select(&a_first, &a, &b);
        let low = self.select(&a_first, &b, &a);
        let high_safe = self.select(&both_infinite, &zero, &high);
        let low_safe = self.select(&both_infinite, &zero, &low);
        let gap = self.sub(&low_safe, &high_safe);
        let gap = self.exp(&gap);
        let tail = self.log1p(&gap);
        let finite_v = self.add(&high_safe, &tail);
        self.select(&both_infinite, &a, &finite_v)
    }

    /// `tan(x) = sin(x) / cos(x)` (spec §07) — the composition
    /// [`Emitter::sin`]'s doc comment records as this crate's choice, both
    /// factors core StableHLO ops. `atan`'s image gate keeps the argument
    /// strictly inside `(−π/2, π/2)`, so the poles are never reached.
    pub(crate) fn tan(&mut self, a: &Value) -> Value {
        let s = self.sin(a);
        let c = self.cos(a);
        self.div(&s, &c)
    }

    /// `log1p(x) = ln(1 + x)` (spec §07) — core `stablehlo.log_plus_one`,
    /// which honours §07's "`log1p` evaluates to `-inf` at $x = -1$"
    /// directly.
    pub(crate) fn log1p(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.log_plus_one", a)
    }

    /// `tanh(x)` (spec §07) — core `stablehlo.tanh`. Reached as the head of
    /// `tanh`'s OWN log-volume term, `log(1 − tanh(x)²)`, not as an inverse.
    pub(crate) fn tanh(&mut self, a: &Value) -> Value {
        self.unary_real("stablehlo.tanh", a)
    }

    /// `sinh(x)` (spec §07) — `chlo.sinh`. Preferred over
    /// `(eˣ − e⁻ˣ)/2`, which overflows for large `|x|` where the single op
    /// does not.
    pub(crate) fn sinh(&mut self, a: &Value) -> Value {
        self.chlo_unary("chlo.sinh", a)
    }

    /// `cosh(x)` (spec §07) — `chlo.cosh`. Reached as the head of `sinh`'s
    /// log-volume term, `log(cosh(x))`, not as an inverse.
    pub(crate) fn cosh(&mut self, a: &Value) -> Value {
        self.chlo_unary("chlo.cosh", a)
    }

    /// `asinh(x)` = $\operatorname{arsinh}(x)$ (spec §07) — `chlo.asinh`.
    /// Preferred over `log(x + √(x² + 1))`, whose `x²` overflows for large
    /// `|x|`.
    pub(crate) fn asinh(&mut self, a: &Value) -> Value {
        self.chlo_unary("chlo.asinh", a)
    }

    /// `atanh(x)` = $\operatorname{artanh}(x)$ (spec §07), composed as
    /// `½·(log1p(x) − log1p(−x))`.
    ///
    /// NOT `chlo.atanh`: that op's value is right but Enzyme differentiates
    /// it to the NEGATED derivative (measured `−1/(1 − x²)` at every probed
    /// point), which would silently invert the gradient of any density that
    /// reached it. The composed form is gradient-correct and keeps §07's
    /// endpoints — at `x = ±1` one `log_plus_one` is `−inf`, giving `±inf`.
    pub(crate) fn atanh(&mut self, a: &Value) -> Value {
        let neg = self.neg(a);
        let plus = self.log1p(a);
        let minus = self.log1p(&neg);
        let diff = self.sub(&plus, &minus);
        let half = self.constant_like(0.5, a);
        self.mul(&half, &diff)
    }

    /// `%N = stablehlo.compare {dir}, %a, %b : (lhs, rhs) -> i1-shape`.
    /// `dir` is a StableHLO `comparison_direction` (`"LT"`, `"GE"`, `"EQ"`,
    /// ...). The result is logically an `i1` tensor of the operands' shape —
    /// see the module doc comment for why that is rendered via [`render_i1`]
    /// rather than through `MlirTy`/`Dtype`; the returned `Value`'s `ty` still
    /// carries that shape so a later [`Emitter::select`] can reuse it.
    ///
    /// Shape reconciliation is [`Emitter::broadcast_pair`], the same
    /// mechanism [`Emitter::binary`] uses (StableHLO's `compare` requires
    /// identical operand shapes, no implicit broadcast): a `Scalar`-vs-
    /// `Ranked` pair splats the scalar up first — the mechanism a batched
    /// (Tier-2 fan-out) rejection sampler leans on to test a `[n]` candidate
    /// against a scalar bound — and a `Ranked`-vs-`Ranked` pair with a size-1
    /// axis expands it to the other side's size. When the shapes already
    /// match (every scalar `@sample` / `@logdensity` path, inference-unified
    /// upstream, plus every same-length batched pair), no broadcast is
    /// emitted and the output is byte-identical to before.
    ///
    /// A mismatched-elem-kind operand pair is ALSO reconciled first, same
    /// widening rule as [`Emitter::binary`] ([`elem_rank`]'s order, via
    /// [`Emitter::convert`]) — e.g. `ops::lower_in`'s `compare(int_product,
    /// real_zero)` (an all-integer `in(k, interval(0, 10))`) widens the
    /// product to `Real` before comparing. A matching pair (both operands
    /// already the same kind — every existing caller, all-`Real`) converts
    /// nothing, so the output stays byte-identical to before.
    pub fn compare(&mut self, dir: &str, a: &Value, b: &Value) -> Value {
        if crate::complex::has_complex(a, b) && matches!(dir, "EQ" | "NE") {
            let (ar, ai) = crate::complex::split(self, a);
            let (br, bi) = crate::complex::split(self, b);
            let re = self.compare(dir, &ar, &br);
            let im = self.compare(dir, &ai, &bi);
            return if dir == "EQ" {
                self.and(&re, &im)
            } else {
                self.or(&re, &im)
            };
        }
        let target = if elem_rank(a.elem) >= elem_rank(b.elem) {
            a.elem
        } else {
            b.elem
        };
        let a = self.convert(a, target);
        let b = self.convert(b, target);
        let (a, b) = self.broadcast_pair(&a, &b);
        if let Some(value) = self.fold_compare(dir, &a, &b) {
            return value;
        }
        let lhs_ty = a.ty.render(self.dtype, a.elem);
        let rhs_ty = b.ty.render(self.dtype, b.elem);
        let result_ty = render_i1(&a.ty);
        // StableHLO requires an explicit `compare_type` only to disambiguate
        // integer signedness (a `Bool` operand must NOT carry one; a `Real`
        // operand pair is left to its FLOAT default) — this emitter's `Int`
        // values are always signed (`i32`/`i64`), so a reconciled `Int` pair
        // appends `SIGNED` (matching `Emitter::int_compare`'s raw form); a
        // `Real`/`Bool` pair emits exactly as before, byte-identical.
        let compare_type = if a.elem == ElemKind::Int {
            ", SIGNED"
        } else {
            ""
        };
        let ssa = self.pure_like(format!(
            "stablehlo.compare {dir}, {}, {}{compare_type} : ({lhs_ty}, {rhs_ty}) -> {result_ty}",
            a.ssa, b.ssa
        ), &a);
        self.remember_pointwise(
            &ssa,
            &a,
            Pointwise::Compare(dir.to_owned(), a.clone(), b.clone()),
        );
        Value {
            ssa,
            ty: a.ty,
            elem: ElemKind::Bool,
        }
    }

    /// `%N = stablehlo.select %pred, %a, %b : (i1-shape, ty, ty) -> ty`.
    /// `c` is treated as an `i1` tensor of its own `MlirTy` shape (typically
    /// an [`Emitter::compare`] result) regardless of what element type its
    /// `MlirTy` would otherwise render as — see the module doc comment.
    ///
    /// A mixed `Scalar`/`Ranked` operand set auto-broadcasts every scalar VALUE
    /// operand up to the ranked shape (StableHLO's `select` requires
    /// `on_true`/`on_false` to share the result shape) — the mechanism a
    /// batched (Tier-2 fan-out) rejection sampler uses to fold a `[n]`
    /// candidate against a scalar fallback, or pick a per-lane sign. `a`/`b`
    /// are first reconciled to each other via [`Emitter::broadcast_pair`]
    /// (so a `Ranked`-vs-`Ranked` size-1 mismatch between the two VALUE
    /// branches expands, same as [`Emitter::binary`]); a second pass then
    /// picks up the PREDICATE's shape too, for the case broadcast_pair alone
    /// can't see — `a`/`b` both `Scalar` but `c` `Ranked` (`floor_div`/
    /// `floor_mod`'s `need_fix` compare result against scalar-arithmetic
    /// branches). StableHLO accepts a rank-0 `pred` with ranked operands
    /// (parse-validated), so a scalar predicate itself never needs
    /// broadcasting. When all three already share a shape (every scalar
    /// path, inference-unified upstream), no broadcast is emitted and the
    /// output is byte-identical to before.
    ///
    /// `a`/`b` are ALSO reconciled to one elem kind first, same widening rule
    /// as [`Emitter::binary`]/[`Emitter::compare`] ([`elem_rank`]'s order, via
    /// [`Emitter::convert`]) — an `ifelse` over two `Int` branches must return
    /// an `Int`-tagged value whose tag matches the emitted `i32` SSA, not a
    /// hardcoded `Real`. A matching pair (every existing caller, all-`Real`)
    /// converts nothing, so the output stays byte-identical to before.
    pub fn select(&mut self, c: &Value, a: &Value, b: &Value) -> Value {
        let out = self.select_unranged(c, a, b);
        self.range_of_pair(&out, a, b, |(a, b), (c, d)| Some((a.min(c), b.max(d))));
        out
    }

    fn select_unranged(&mut self, c: &Value, a: &Value, b: &Value) -> Value {
        let elem_target = if elem_rank(a.elem) >= elem_rank(b.elem) {
            a.elem
        } else {
            b.elem
        };
        if self.restrict_enzyme_compatible && elem_target == ElemKind::Complex {
            let (ar, ai) = crate::complex::split(self, a);
            let (br, bi) = crate::complex::split(self, b);
            let re = self.select(c, &ar, &br);
            let im = self.select(c, &ai, &bi);
            return self.join_complex(&re, &im);
        }
        let a = self.convert(a, elem_target);
        let b = self.convert(b, elem_target);
        let (a, b) = self.broadcast_pair(&a, &b);
        let batched = [c, &a, &b].iter().any(|v| self.batch_rank(v) != 0);
        let (c, a, b) = if batched || c.ty != MlirTy::Scalar {
            let (c, a) = self.broadcast_pair(c, &a);
            let (b, _) = self.broadcast_pair(&b, &a);
            (c, a, b)
        } else {
            (c.clone(), a, b)
        };
        if let Some(value) = self.fold_select(&c, &a, &b) {
            return value;
        }
        let pred_ty = render_i1(&c.ty);
        let ty_text = a.ty.render(self.dtype, a.elem);
        let ssa = self.pure_like(
            format!(
                "stablehlo.select {}, {}, {} : ({pred_ty}, {ty_text}, {ty_text}) -> {ty_text}",
                c.ssa, a.ssa, b.ssa
            ),
            &a,
        );
        // A scalar predicate stays a recipe so a host batch can broadcast it.
        if (c.ty == a.ty || c.ty == MlirTy::Scalar) && c.elem == ElemKind::Bool {
            self.remember_pointwise(&ssa, &a, Pointwise::Select(c, a.clone(), b));
        }
        Value {
            ssa,
            ty: a.ty,
            elem: elem_target,
        }
    }

    /// `%N = stablehlo.convert %a : (from) -> to` — a canonical scalar-kind
    /// embedding (spec §03 `booleans ⊂ integers ⊂ reals`), e.g. widening an
    /// `i32` operand up to `f32` at a real-only op's boundary. Numerically
    /// exact for every embedding this emitter ever performs (an integer or
    /// boolean value has an exact real representation). A no-op — returns
    /// `v` unchanged, emits no line — when `v` is already at `target`, so
    /// callers can convert unconditionally without checking first.
    pub fn convert(&mut self, v: &Value, target: ElemKind) -> Value {
        let out = self.convert_unranged(v, target);
        self.copy_range(v, &out);
        out
    }

    fn convert_unranged(&mut self, v: &Value, target: ElemKind) -> Value {
        if v.elem == target {
            return v.clone();
        }
        if target == ElemKind::Complex {
            let re = self.convert(v, ElemKind::Real);
            let im = self.constant_like(0.0, &re);
            return self.join_complex(&re, &im);
        }
        if let Some(value) = self.fold_convert(v, target) {
            return value;
        }
        let from = v.ty.render(self.dtype, v.elem);
        let to = v.ty.render(self.dtype, target);
        let ssa = self.pure_like(format!("stablehlo.convert {} : ({from}) -> {to}", v.ssa), v);
        self.remember_pointwise(&ssa, v, Pointwise::Convert(v.clone(), target));
        Value {
            ssa,
            ty: v.ty.clone(),
            elem: target,
        }
    }

    pub(crate) fn join_complex(&mut self, re: &Value, im: &Value) -> Value {
        let re = self.convert(re, ElemKind::Real);
        let im = self.convert(im, ElemKind::Real);
        let (re, im) = self.broadcast_pair(&re, &im);
        let from = re.ty.render(self.dtype, ElemKind::Real);
        let to = re.ty.render(self.dtype, ElemKind::Complex);
        let ssa = self.pure_like(
            format!(
                "stablehlo.complex {}, {} : ({from}, {from}) -> {to}",
                re.ssa, im.ssa
            ),
            &re,
        );
        self.remember_pointwise(&ssa, &re, Pointwise::JoinComplex(re.clone(), im));
        Value {
            ssa,
            ty: re.ty,
            elem: ElemKind::Complex,
        }
    }

    pub(crate) fn complex_part(&mut self, value: &Value, imaginary: bool) -> Value {
        if let Some(Pointwise::JoinComplex(re, im)) =
            self.pointwise.get(&value.ssa).map(|recipe| &recipe.op)
        {
            let part = if imaginary { im } else { re }.clone();
            return self.axes_view(&part, self.axes_of(value));
        }
        let ty = value.ty.clone();
        let from = ty.render(self.dtype, ElemKind::Complex);
        let to = ty.render(self.dtype, ElemKind::Real);
        let op = if imaginary { "imag" } else { "real" };
        let ssa = self.pure_like(
            format!("stablehlo.{op} {} : ({from}) -> {to}", value.ssa),
            value,
        );
        self.remember_pointwise(
            &ssa,
            value,
            Pointwise::ComplexPart(value.clone(), imaginary),
        );
        Value {
            ssa,
            ty,
            elem: ElemKind::Real,
        }
    }

    // Keep layout changes on real tensors for Enzyme's complex lowering.
    pub(super) fn map_complex_shape(
        &mut self,
        value: &Value,
        mut lower: impl FnMut(&mut Self, &Value) -> Value,
    ) -> Option<Value> {
        if !self.restrict_enzyme_compatible || value.elem != ElemKind::Complex {
            return None;
        }
        let (re, im) = crate::complex::split(self, value);
        let re = lower(self, &re);
        let im = lower(self, &im);
        Some(self.join_complex(&re, &im))
    }

    pub(super) fn split_complex_shapes(&mut self, values: &[Value]) -> (Vec<Value>, Vec<Value>) {
        values
            .iter()
            .map(|v| crate::complex::split(self, v))
            .unzip()
    }

    pub(crate) fn bound_tensor(&self, id: NodeId) -> Option<Value> {
        self.memo.get(&id).cloned()
    }

    /// `%N = stablehlo.bitcast_convert %a : (from) -> to` between a real and
    /// the integer of the same width. Integer results carry no derivative.
    pub(crate) fn bitcast(&mut self, v: &Value, target: ElemKind) -> Value {
        let from = v.ty.render(self.dtype, v.elem);
        let to = v.ty.render(self.dtype, target);
        let ssa = self.pure_like(
            format!("stablehlo.bitcast_convert {} : ({from}) -> {to}", v.ssa),
            v,
        );
        self.remember_pointwise(&ssa, v, Pointwise::Bitcast(v.clone(), target));
        Value {
            ssa,
            ty: v.ty.clone(),
            elem: target,
        }
    }

    // ---- shape ops (Task 4: `get`/`get0`, `logsumexp`/`in` broadcasting) ---

    /// `%N = stablehlo.slice %a [s0:l0, s1:l1:t1, ...] : (operand_ty) ->
    /// result_ty` — a static per-axis slice (`starts`/`limits`/`strides`,
    /// one triple per `a`'s rank; StableHLO's pretty form omits `:stride`
    /// when it's `1`). Each result dimension is `(limit - start).div_ceil(stride)`.
    /// Shape-only — StableHLO requires a slice's result element type to
    /// match its operand's exactly, so the result `elem` copies `a`'s (an
    /// `Int`-array `get`/`get0` slices out an `Int` scalar, not a `Real` one).
    pub fn slice(&mut self, a: &Value, starts: &[u64], limits: &[u64], strides: &[u64]) -> Value {
        self.slice_value(a, starts, limits, strides, true)
    }

    fn slice_value(
        &mut self,
        a: &Value,
        starts: &[u64],
        limits: &[u64],
        strides: &[u64],
        reusable: bool,
    ) -> Value {
        if let Some(value) = self.map_complex_shape(a, |e, v| {
            e.slice_value(v, starts, limits, strides, reusable)
        }) {
            return value;
        }
        let dims = match &a.ty {
            MlirTy::Ranked(dims) => dims,
            other => panic!("slice expects a ranked operand, got {other:?}"),
        };
        assert_eq!(dims.len(), starts.len(), "slice: starts rank mismatch");
        assert_eq!(dims.len(), limits.len(), "slice: limits rank mismatch");
        assert_eq!(dims.len(), strides.len(), "slice: strides rank mismatch");

        if self.restrict_enzyme_compatible && strides.iter().any(|&stride| stride != 1) {
            let mut value = self.slice_value(a, starts, limits, &vec![1; strides.len()], reusable);
            for (axis, &stride) in strides
                .iter()
                .enumerate()
                .filter(|(_, stride)| **stride != 1)
            {
                value = self.enzyme_strided_axis(&value, axis, stride);
            }
            return value;
        }

        let ranges: Vec<String> = starts
            .iter()
            .zip(limits)
            .zip(strides)
            .map(|((s, l), t)| {
                if *t == 1 {
                    format!("{s}:{l}")
                } else {
                    format!("{s}:{l}:{t}")
                }
            })
            .collect();
        let result_dims: Vec<Option<u64>> = starts
            .iter()
            .zip(limits)
            .zip(strides)
            .map(|((s, l), t)| Some((l - s).div_ceil(*t)))
            .collect();
        let result_ty = MlirTy::Ranked(result_dims);

        if let Some(value) = self.fold_extract(a, starts, result_ty.clone()) {
            return value;
        }

        let operand_ty = a.ty.render(self.dtype, a.elem);
        let result_ty_text = result_ty.render(self.dtype, a.elem);
        let rhs = format!(
            "stablehlo.slice {} [{}] : ({operand_ty}) -> {result_ty_text}",
            a.ssa,
            ranges.join(", ")
        );
        let ssa = if reusable {
            self.pure_like(rhs, a)
        } else {
            let ssa = self.fresh();
            self.push(&format!("{ssa} = {rhs}"));
            self.remember_axes(&ssa, self.axes_of(a));
            ssa
        };
        let out = Value {
            ssa,
            ty: result_ty,
            elem: a.elem,
        };
        self.remember_pointwise(
            &out.ssa,
            &out,
            Pointwise::Slice(
                a.clone(),
                starts.to_vec(),
                limits.to_vec(),
                strides.to_vec(),
            ),
        );
        out
    }

    /// `%N = stablehlo.reshape %a : (operand_ty) -> result_ty` — reinterprets
    /// `a`'s elements (same element count) under a different static shape,
    /// e.g. dropping `get0`/`get`'s now-length-1 sliced axis down to a
    /// `Scalar`. Shape-only — same element-type-preserving contract as
    /// [`Emitter::slice`], so the result `elem` copies `a`'s.
    pub fn reshape(&mut self, a: &Value, ty: MlirTy) -> Value {
        let out = self.reshape_unranged(a, ty);
        self.copy_range(a, &out);
        out
    }

    fn reshape_unranged(&mut self, a: &Value, ty: MlirTy) -> Value {
        let batch = self.batch_rank(a);
        let rank = shape(&ty).len() - batch;
        let axes = Axes {
            batch,
            layers: if rank == 0 { vec![] } else { vec![rank] },
        };
        self.reshape_axes(a, ty, axes)
    }

    pub(super) fn reshape_axes(&mut self, a: &Value, ty: MlirTy, axes: Axes) -> Value {
        if let Some(value) =
            self.map_complex_shape(a, |e, v| e.reshape_axes(v, ty.clone(), axes.clone()))
        {
            return value;
        }
        let operand_ty = a.ty.render(self.dtype, a.elem);
        let result_ty_text = ty.render(self.dtype, a.elem);
        let ssa = self.pure_axes(
            format!(
                "stablehlo.reshape {} : ({operand_ty}) -> {result_ty_text}",
                a.ssa
            ),
            axes,
        );
        let out = Value {
            ssa,
            ty,
            elem: a.elem,
        };
        self.copy_constant(a, &out);
        self.remember_pointwise(&out.ssa, &out, Pointwise::Reshape(a.clone()));
        out
    }

    /// `%N = stablehlo.broadcast_in_dim %a, dims = [...] : (operand_ty) ->
    /// ty` — broadcasts `a` up to the (larger) shape `ty`, mapping `a`'s
    /// existing dimensions onto the `dims` positions of the result, in
    /// order. A rank-0 (`Scalar`) operand takes `dims = []`, StableHLO's
    /// documented scalar-broadcast form — the only shape this emitter's
    /// callers need today (`logsumexp`'s reduced max, `in`'s interval bounds,
    /// broadcast back up to the input vector/variate's shape; StableHLO's
    /// elementwise ops require identical operand shapes, no implicit
    /// broadcast). Shape-only — same element-type-preserving contract as
    /// [`Emitter::slice`], so the result `elem` copies `a`'s.
    pub fn broadcast_in_dim(&mut self, a: &Value, dims: &[u64], ty: MlirTy) -> Value {
        if a.ty == ty && dims.iter().copied().eq(0..dims.len() as u64) {
            return a.clone();
        }
        let out = self.broadcast_in_dim_unranged(a, dims, ty);
        self.copy_range(a, &out);
        out
    }

    fn broadcast_in_dim_unranged(&mut self, a: &Value, dims: &[u64], ty: MlirTy) -> Value {
        if let Some(value) =
            self.map_complex_shape(a, |e, v| e.broadcast_in_dim(v, dims, ty.clone()))
        {
            return value;
        }
        let operand_ty = a.ty.render(self.dtype, a.elem);
        let result_ty_text = ty.render(self.dtype, a.elem);
        let dims_text = dims
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let ssa = self.pure(format!(
            "stablehlo.broadcast_in_dim {}, dims = [{dims_text}] : ({operand_ty}) -> {result_ty_text}",
            a.ssa
        ));
        let out = Value {
            ssa,
            ty,
            elem: a.elem,
        };
        if dims.windows(2).all(|pair| pair[0] < pair[1]) {
            self.copy_constant(a, &out);
        }
        self.remember_pointwise(
            &out.ssa,
            &out,
            Pointwise::Broadcast(a.clone(), dims.to_vec()),
        );
        out
    }

    /// Select vector cells using a rank-1 integer index. With a batched operand,
    /// the shared indices select its last axis, retaining the batch prefix as
    /// gather offset dimensions. Otherwise the result inherits the index layout.
    /// The caller validates shapes and rejects batch-varying indices against
    /// batched operands. Indices use FlatPPL's `base`, StableHLO uses zero.
    pub fn gather(&mut self, operand: &Value, idx: &Value, base: i64) -> Value {
        assert!(
            matches!(&self.cell_ty(operand), MlirTy::Ranked(dims) if dims.len() == 1),
            "gather expects vector cells, got {:?}",
            operand.ty
        );
        let out = self.gather_axis(operand, idx, base, 0);
        // A mapped scalar selector carries the batch on the index, not on
        // the shared vector. Preserve that layout on the rank-1 path.
        let mut axes = self.axes_of(idx);
        let batch = self.batch_rank(operand);
        if batch != 0 {
            axes.batch = batch;
        }
        self.remember_axes(&out.ssa, axes);
        out
    }

    /// Select outer vector elements per callable batch, retaining inner cells.
    /// A scalar selector removes the outer axis; a vector replaces its extent.
    pub(crate) fn gather_cells(&mut self, operand: &Value, idx: &Value, base: i64) -> Value {
        if let Some(value) = self.map_complex_shape(operand, |e, v| e.gather_cells(v, idx, base)) {
            return value;
        }
        if let MlirTy::Ranked(dims) = &operand.ty
            && dims.len() == 1
            && self.batch_rank(operand) == 0
            && let Some(index) = self
                .constant_extent(idx)
                .and_then(|i| i.checked_sub(base as u64))
            && dims[0].is_some_and(|n| index < n)
        {
            let selected = self.slice(operand, &[index], &[index + 1], &[1]);
            return self.reshape(&selected, MlirTy::Scalar);
        }
        // Mapped scalar indices can select from a shared operand directly. Broadcasting
        // it across the index batch would create a quadratic intermediate.
        let index_batch = self.batch_rank(idx);
        let shared =
            self.batch_rank(operand) == 0 && index_batch > 0 && shape(&idx.ty).len() == index_batch;
        let (operand, idx) = if shared {
            (operand.clone(), idx.clone())
        } else {
            self.broadcast_batches(operand, idx)
        };
        let batch = self.batch_rank(&operand);
        let index_rank = shape(&idx.ty).len();
        let scalar = shared || index_rank == batch;
        let base = self.int_value_const(base);
        let idx = self.sub(&idx, &base);
        let mut index_dims = shape(&idx.ty).to_vec();
        index_dims.push(Some(1));
        let idx = self.reshape(&idx, MlirTy::Ranked(index_dims));
        let mut result_dims = shape(&idx.ty)[..index_rank].to_vec();
        result_dims.extend_from_slice(&shape(&operand.ty)[batch + 1..]);
        let ty = batching::tensor(result_dims);
        let offsets = (index_rank..shape(&ty).len())
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let batches = (0..batch)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let sizes = shape(&operand.ty)
            .iter()
            .enumerate()
            .map(|(i, d)| {
                if i < batch {
                    d.expect("static gather batch").min(1)
                } else if i == batch {
                    1
                } else {
                    d.expect("static gather cell")
                }
                .to_string()
            })
            .collect::<Vec<_>>()
            .join(", ");
        let mut axes = self.axes_of(&operand);
        if shared {
            axes.batch = index_batch;
        }
        if scalar {
            axes.layers.remove(0);
        }
        if let Some(value) = self.fold_gather_cells(&operand, &idx, ty.clone(), axes.clone()) {
            return value;
        }
        let batching_dims = if shared {
            String::new()
        } else {
            format!(
                "operand_batching_dims = [{batches}], start_indices_batching_dims = [{batches}], "
            )
        };
        let ssa = self.pure_axes(format!(
            "\"stablehlo.gather\"({}, {}) <{{dimension_numbers = #stablehlo.gather<offset_dims = [{offsets}], collapsed_slice_dims = [{batch}], {batching_dims}start_index_map = [{batch}], index_vector_dim = {index_rank}>, indices_are_sorted = false, slice_sizes = array<i64: {sizes}>}}> : ({}, {}) -> {}",
            operand.ssa, idx.ssa, operand.ty.render(self.dtype, operand.elem),
            idx.ty.render(self.dtype, idx.elem), ty.render(self.dtype, operand.elem),
        ), axes);
        let out = Value {
            ssa,
            ty,
            elem: operand.elem,
        };
        self.remember_pointwise(
            &out.ssa,
            &out,
            Pointwise::DynamicGather(
                operand.clone(),
                idx.clone(),
                pointwise::GatherDimensions {
                    offsets: (index_rank..shape(&out.ty).len()).collect(),
                    collapsed: vec![batch],
                    operand_batches: (0..batch).collect(),
                    index_batches: (0..batch).collect(),
                    index_map: vec![batch],
                    index_vector: index_rank,
                    slice_sizes: shape(&operand.ty)
                        .iter()
                        .enumerate()
                        .map(|(i, d)| {
                            if i < batch {
                                d.unwrap().min(1)
                            } else if i == batch {
                                1
                            } else {
                                d.unwrap()
                            }
                        })
                        .collect(),
                },
            ),
        );
        out
    }

    /// Select one cell axis with a shared rank-1 integer index, replacing that
    /// axis by the index length. Callable batch axes remain leading offset
    /// dimensions and are never indexed. [`Emitter::gather`] is the rank-1
    /// compatibility wrapper; keeping this generalization here gives both
    /// paths one StableHLO dimension-number construction.
    pub(crate) fn gather_axis(
        &mut self,
        operand: &Value,
        idx: &Value,
        base: i64,
        cell_axis: usize,
    ) -> Value {
        if let Some(value) =
            self.map_complex_shape(operand, |e, v| e.gather_axis(v, idx, base, cell_axis))
        {
            return value;
        }
        let cell_dims = match self.cell_ty(operand) {
            MlirTy::Ranked(dims) => dims,
            other => panic!("gather_axis expects ranked cells, got {other:?}"),
        };
        assert!(
            cell_axis < cell_dims.len(),
            "gather_axis cell axis {cell_axis} out of range for {:?}",
            operand.ty
        );
        let n = match &idx.ty {
            MlirTy::Ranked(dims) if dims.len() == 1 => dims[0],
            other => panic!("gather expects a rank-1 index, got {other:?}"),
        };
        assert_eq!(
            idx.elem,
            ElemKind::Int,
            "gather: index must be an Int tensor"
        );

        let base_const = self.int_value_const(base);
        let idx0 = self.sub(idx, &base_const);
        let batch = self.batch_rank(operand);
        let axis = batch + cell_axis;
        let operand_dims = shape(&operand.ty);
        let indices = self
            .constants
            .get(&idx0.ssa)
            // Keep large splats compact instead of expanding optional metadata.
            .filter(|data| n.and_then(|n| usize::try_from(n).ok()) == Some(data.len()))
            .and_then(|data| {
                data.iter()
                    .map(|value| match value {
                        Scalar::Int(value) => u64::try_from(value)
                            .ok()
                            .filter(|&v| Some(v) < operand_dims[axis]),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
            });
        if let Some(indices) = &indices
            && let Some(value) = self.regular_gather_slice(operand, axis, indices)
        {
            return value;
        }
        if operand.elem == ElemKind::Int
            && operand_dims.len() == 1
            && let Some(value) =
                self.fold_gather_cells(operand, &idx0, idx.ty.clone(), self.axes_of(operand))
        {
            return value;
        }

        let idx2d = self.reshape(&idx0, MlirTy::Ranked(vec![n, Some(1)]));
        let mut result_dims = operand_dims.to_vec();
        result_dims[axis] = n;
        let result_ty = MlirTy::Ranked(result_dims);
        let offset_dims = (0..operand_dims.len())
            .filter(|&d| d != axis)
            .map(|d| d.to_string())
            .collect::<Vec<_>>();
        let offsets = if offset_dims.is_empty() {
            String::new()
        } else {
            format!("offset_dims = [{}], ", offset_dims.join(", "))
        };
        let slice_sizes = operand_dims
            .iter()
            .enumerate()
            .map(|(d, extent)| {
                if d == axis {
                    "1".into()
                } else {
                    extent.expect("static gather shape checked").to_string()
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        let operand_ty = operand.ty.render(self.dtype, operand.elem);
        let idx_ty = idx2d.ty.render(self.dtype, idx2d.elem);
        let result_ty_text = result_ty.render(self.dtype, operand.elem);
        let rhs = format!(
            "\"stablehlo.gather\"({}, {}) <{{dimension_numbers = #stablehlo.gather<{offsets}collapsed_slice_dims = [{axis}], start_index_map = [{axis}], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: {slice_sizes}>}}> : ({operand_ty}, {idx_ty}) -> {result_ty_text}",
            operand.ssa, idx2d.ssa
        );
        let ssa = if self.restrict_enzyme_compatible {
            self.pure_like(rhs, operand)
        } else {
            let ssa = self.fresh();
            self.push(&format!("{ssa} = {rhs}"));
            ssa
        };
        self.remember_axes(&ssa, self.axes_of(operand));
        let out = Value {
            ssa,
            ty: result_ty,
            elem: operand.elem,
        };
        // Preserve selection provenance for reductions and tensor packing.
        if let Some(indices) = indices {
            self.remember_pointwise(
                &out.ssa,
                &out,
                Pointwise::Gather(operand.clone(), axis, indices),
            );
        } else {
            self.remember_pointwise(
                &out.ssa,
                &out,
                Pointwise::DynamicGather(
                    operand.clone(),
                    idx2d.clone(),
                    pointwise::GatherDimensions {
                        offsets: (0..operand_dims.len()).filter(|&d| d != axis).collect(),
                        collapsed: vec![axis],
                        operand_batches: vec![],
                        index_batches: vec![],
                        index_map: vec![axis],
                        index_vector: 1,
                        slice_sizes: operand_dims
                            .iter()
                            .enumerate()
                            .map(|(d, n)| if d == axis { 1 } else { n.unwrap() })
                            .collect(),
                    },
                ),
            );
        }
        out
    }

    /// Stack rows that select adjacent equal-width blocks of one vector's
    /// cells as one slice and a reshape. One slice per row lets XLA:CPU
    /// duplicate the shared producer into every row's fusion.
    pub(crate) fn contiguous_rows(&mut self, rows: &[Value]) -> Option<Value> {
        let selection = |row: &Value| match &self.pointwise.get(&row.ssa)?.op {
            Pointwise::Gather(base, axis, indices) => Some((base.clone(), *axis, indices.clone())),
            _ => None,
        };
        let (base, axis, first) = selection(rows.first()?)?;
        let width = first.len() as u64;
        if rows.len() < 2
            || width < 2
            || axis + 1 != shape(&base.ty).len()
            || axis != self.batch_rank(&base)
        {
            return None;
        }
        for (k, row) in rows.iter().enumerate() {
            let (source, row_axis, indices) = selection(row)?;
            let start = first[0] + k as u64 * width;
            if source != base
                || row_axis != axis
                || !indices.iter().copied().eq(start..start + width)
            {
                return None;
            }
        }
        let indices: Vec<u64> = (first[0]..first[0] + rows.len() as u64 * width).collect();
        let block = self.regular_gather_slice(&base, axis, &indices)?;
        let mut dims = shape(&base.ty).to_vec();
        dims.splice(axis.., [Some(rows.len() as u64), Some(width)]);
        let mut axes = self.axes_of(&rows[0]);
        axes.layers.insert(0, 1);
        Some(self.reshape_axes(&block, MlirTy::Ranked(dims), axes))
    }

    /// Increasing progressions and repeated contiguous blocks need no index
    /// tensor. Retain the gather's provenance and packing boundaries.
    fn regular_gather_slice(
        &mut self,
        operand: &Value,
        axis: usize,
        indices: &[u64],
    ) -> Option<Value> {
        // One index is a unit-stride slice. A gather would cost a scatter adjoint.
        let stride = match indices {
            [_] => 1,
            _ => indices.get(1)?.checked_sub(indices[0])?,
        };
        if stride == 0 {
            return None;
        }
        let block = indices
            .windows(2)
            .position(|p| p[1].checked_sub(p[0]) != Some(stride))
            .map_or(indices.len(), |i| i + 1);
        let repeated = block != indices.len();
        if repeated
            && (stride != 1
                || !indices.len().is_multiple_of(block)
                || indices
                    .chunks_exact(block)
                    .any(|part| part != &indices[..block]))
        {
            return None;
        }
        let mut limits = shape(&operand.ty)
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()?;
        let mut starts = vec![0; limits.len()];
        let mut strides = vec![1; limits.len()];
        starts[axis] = indices[0];
        limits[axis] = indices[block - 1].checked_add(1)?;
        strides[axis] = stride;
        // Unrestricted emission retains existing horizontal-packing regions.
        let mut value = self.slice_value(
            operand,
            &starts,
            &limits,
            &strides,
            self.restrict_enzyme_compatible,
        );
        if repeated {
            // Insert the repetition axis before the selected block, so the
            // final reshape repeats whole blocks rather than single entries.
            let mut dims = shape(&value.ty).to_vec();
            let mapping: Vec<_> = (0..dims.len())
                .map(|i| (i + usize::from(i >= axis)) as u64)
                .collect();
            dims.insert(axis, Some((indices.len() / block) as u64));
            value = self.broadcast_in_dim(&value, &mapping, MlirTy::Ranked(dims));
            let mut result = shape(&operand.ty).to_vec();
            result[axis] = Some(indices.len() as u64);
            value = self.reshape_axes(&value, MlirTy::Ranked(result), self.axes_of(operand));
        }
        self.remember_pointwise(
            &value.ssa,
            &value,
            Pointwise::Gather(operand.clone(), axis, indices.to_vec()),
        );
        Some(value)
    }

    /// `%N = stablehlo.concatenate %a, %b, ..., dim = 0 : (op1_ty, op2_ty,
    /// ...) -> result_ty` — packs `elems` into a tensor one rank higher than
    /// each element, of length `elems.len()` along the new leading dim:
    /// Singleton stacks only reshape; repeated elements broadcast. Otherwise,
    /// every element is first `reshape`d to add a length-1 leading axis
    /// (`tensor<1x...>`, `...` being the element's own shape), then
    /// concatenated along dim 0. Rank-generic because spec §03 arrays may
    /// nest (a `vector(...)` of scalars is the common case — used by
    /// `logsumexp(vector(t1, …, tk))`, superpose/discrete-marginal — but a
    /// `vector(...)` of same-shape ARRAY elements, a legal vector-of-vectors
    /// distinct from a matrix, is equally valid and must lower to a rank-2
    /// tensor, not silently truncate to rank-1 by assuming a scalar
    /// element). Every `elems[i].ty` must be identical — checked by the
    /// caller (`ops::lower_vector`, which has the `NodeId` to blame and
    /// returns a precise refusal for a ragged vector-of-vectors); a shape
    /// mismatch reaching this point is an internal invariant violation, per
    /// this module's doc comment. Parser-validated against the real
    /// StableHLO parser (jax 0.10.2) for both the scalar-element rank-1 case
    /// (`stablehlo.concatenate %a, %b, dim = 0 : (tensor<1xf32>,
    /// tensor<1xf32>) -> tensor<2xf32>`) and the vector-element rank-2 case
    /// (`stablehlo.concatenate %a, %b, dim = 0 : (tensor<1x3xf32>,
    /// tensor<1x3xf32>) -> tensor<2x3xf32>`).
    pub fn vector(&mut self, elems: &[Value]) -> Value {
        let value = self.vector_rows(elems);
        if (self.unrolling > 0 || self.step_width(&value).is_some())
            && self.batch_rank(&value) == 0
            && elems.iter().all(|v| self.batch_rank(v) == 0)
        {
            self.remember_rows(&value, elems.to_vec());
        }
        value
    }

    const STEP_WIDTHS: std::ops::RangeInclusive<u64> = 2..=4;

    fn step_width(&self, v: &Value) -> Option<u64> {
        if self.region_depth == 0
            || self.target != crate::Target::Gpu
            || self.restrict_enzyme_compatible
        {
            return None;
        }
        match shape(&v.ty) {
            [Some(n)] if v.elem == ElemKind::Real && Self::STEP_WIDTHS.contains(n) => Some(*n),
            _ => None,
        }
    }

    pub(crate) fn step_update_width(&self, v: &Value) -> Option<u64> {
        self.step_width(v).filter(|_| self.step_point_updates)
    }

    fn component_step_operand(&self, v: &Value) -> bool {
        self.known_rows.contains_key(&v.ssa)
            || (self.step_point_updates
                && matches!(
                    self.pointwise.get(&v.ssa).map(|p| &p.op),
                    Some(Pointwise::DynamicGather(..))
                ))
    }

    fn simple_step_operand(&self, v: &Value) -> bool {
        if self.component_step_operand(v) {
            return true;
        }
        match self.pointwise.get(&v.ssa).map(|p| &p.op) {
            None | Some(Pointwise::Broadcast(..)) => true,
            Some(Pointwise::Select(c, _, _)) => self.step_point_updates && c.ty == MlirTy::Scalar,
            _ => false,
        }
    }

    fn step_component(&mut self, v: &Value, i: u64) -> Value {
        if let Some(row) = self.known_row(v, i) {
            return row;
        }
        if let Some(Pointwise::Broadcast(scalar, _)) = self.pointwise.get(&v.ssa).map(|p| &p.op)
            && scalar.ty == MlirTy::Scalar
        {
            return scalar.clone();
        }
        let row = self.slice(v, &[i], &[i + 1], &[1]);
        self.reshape(&row, MlirTy::Scalar)
    }

    /// Remember the leading-axis rows of an unbatched tensor.
    pub(crate) fn remember_rows(&mut self, value: &Value, rows: Vec<Value>) {
        if matches!(&value.ty, MlirTy::Ranked(dims) if dims.first() == Some(&Some(rows.len() as u64)))
        {
            self.known_rows.insert(value.ssa.clone(), rows);
        }
    }

    /// Row `index` of an unbatched tensor whose rows are known.
    pub(crate) fn known_row(&self, value: &Value, index: u64) -> Option<Value> {
        if self.batch_rank(value) != 0 {
            return None;
        }
        self.known_rows
            .get(&value.ssa)?
            .get(usize::try_from(index).ok()?)
            .cloned()
    }

    pub(crate) fn known_rows_of(&self, value: &Value) -> Option<Vec<Value>> {
        self.known_rows.get(&value.ssa).cloned()
    }

    fn vector_rows(&mut self, elems: &[Value]) -> Value {
        assert!(!elems.is_empty(), "vector: expected at least one element");
        if self.restrict_enzyme_compatible && elems[0].elem == ElemKind::Complex {
            let (re, im) = self.split_complex_shapes(elems);
            let re = self.vector(&re);
            let im = self.vector(&im);
            return self.join_complex(&re, &im);
        }
        if elems.iter().any(|v| self.batch_rank(v) != 0) {
            return self.vector_batched(elems);
        }
        let elem_ty = elems[0].ty.clone();
        let elem_kind = elems[0].elem;
        let mut axes = self.axes_of(&elems[0]);
        axes.layers.insert(0, 1);
        assert!(
            elems.iter().all(|v| v.ty == elem_ty),
            "vector: elements must have identical shape (ragged vector-of-vectors \
             must be refused by the caller before this is reached)"
        );
        assert!(
            elems.iter().all(|v| v.elem == elem_kind),
            "vector: elements must share one elem kind (the caller reconciles a kind \
             mismatch — e.g. via node_kind — before this is reached)"
        );
        let inner_dims: Vec<Option<u64>> = match &elem_ty {
            MlirTy::Scalar => Vec::new(),
            MlirTy::Ranked(dims) => dims.clone(),
            MlirTy::Tuple(_) => panic!("vector: tuple elements have no tensor form"),
            MlirTy::Key => panic!("vector: an rng key has no tensor form to stack"),
        };
        let stacked_elem_ty = {
            let mut dims = Vec::with_capacity(inner_dims.len() + 1);
            dims.push(Some(1));
            dims.extend(inner_dims.iter().copied());
            MlirTy::Ranked(dims)
        };
        if elems.len() == 1 {
            return self.reshape_axes(&elems[0], stacked_elem_ty, axes);
        }

        let mut result_dims = Vec::with_capacity(inner_dims.len() + 1);
        result_dims.push(Some(elems.len() as u64));
        result_dims.extend(inner_dims.iter().copied());
        let result_ty = MlirTy::Ranked(result_dims);
        if elems.iter().all(|v| v == &elems[0]) {
            let dims: Vec<u64> = (1..=inner_dims.len() as u64).collect();
            return self.expand_axes(&elems[0], &dims, result_ty, axes);
        }
        if let Some(value) = self.fold_vector(elems, result_ty.clone(), axes.clone()) {
            return value;
        }
        if let Some((source, indices)) = self.static_selections(elems, false)
            && let Some(value) = self.assemble_selection(&source, &indices, axes.clone())
        {
            return value;
        }

        let reshaped: Vec<Value> = elems
            .iter()
            .map(|v| self.reshape(v, stacked_elem_ty.clone()))
            .collect();

        self.concatenate_parts(reshaped, 0, result_ty, axes)
    }

    /// Concatenate vector cells, preserving batch prefixes and nested cells.
    pub(crate) fn concatenate(&mut self, id: NodeId, values: &[Value]) -> Result<Value, EmitError> {
        let first = &values[0];
        if self.restrict_enzyme_compatible && first.elem == ElemKind::Complex {
            let (re, im) = self.split_complex_shapes(values);
            let re = self.concatenate(id, &re)?;
            let im = self.concatenate(id, &im)?;
            return Ok(self.join_complex(&re, &im));
        }
        let cell = self.cell_ty(first);
        let inner = match &cell {
            MlirTy::Ranked(dims) if self.axes_of(first).layers.first() == Some(&1) => &dims[1..],
            _ => return Err(EmitError::at(id, "cat: expected vector arguments")),
        };
        for v in values {
            if self.axes_of(v).layers != self.axes_of(first).layers
                || shape(&self.cell_ty(v)).get(1..) != Some(inner)
            {
                return Err(EmitError::at(id, "cat: vector element shapes must match"));
            }
        }
        let mut target = first.clone();
        for v in &values[1..] {
            target = self.broadcast_batches(&target, v).0;
        }
        let parts = values
            .iter()
            .map(|v| self.broadcast_batches(v, &target).0)
            .collect::<Vec<_>>();
        let axes = self.axes_of(&target);
        let mut dims = shape(&target.ty).to_vec();
        dims[axes.batch] = parts
            .iter()
            .try_fold(0_u64, |n, v| n.checked_add(shape(&v.ty)[axes.batch]?));
        if dims[axes.batch].is_none() {
            return Err(EmitError::at(
                id,
                "cat: vector lengths must be static and fit u64",
            ));
        }
        let ty = MlirTy::Ranked(dims);
        let parts = self.coalesce_input_slices(&parts, &axes);
        if parts.len() == 1 {
            return Ok(parts[0].clone());
        }
        // Unbatched concatenation keeps payloads in flat storage order. Retain
        // fixed templates so downstream coefficients fold at target precision.
        if axes.batch == 0
            && let Some(value) = self.fold_vector(&parts, ty.clone(), axes.clone())
        {
            return Ok(value);
        }
        Ok(self.concatenate_parts(parts, axes.batch, ty, axes))
    }

    /// Join physically aligned parts along an axis of a known result shape.
    fn concatenate_parts(
        &mut self,
        parts: Vec<Value>,
        axis: usize,
        ty: MlirTy,
        axes: Axes,
    ) -> Value {
        let elem = parts[0].elem;
        let names = parts
            .iter()
            .map(|v| v.ssa.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let types = parts
            .iter()
            .map(|v| v.ty.render(self.dtype, v.elem))
            .collect::<Vec<_>>()
            .join(", ");
        let result = ty.render(self.dtype, elem);
        let ssa = self.pure_axes(
            format!("stablehlo.concatenate {names}, dim = {axis} : ({types}) -> {result}"),
            axes,
        );
        let value = Value { ssa, ty, elem };
        self.remember_pointwise(&value.ssa, &value, Pointwise::Concat(parts, axis));
        value
    }

    /// `%N = stablehlo.transpose %a, dims = [perm...] : (operand_ty) ->
    /// result_ty` — permutes `a`'s axes so result axis `k` is operand axis
    /// `perm[k]` (result dim sizes reordered to match). Used by the fanned
    /// Dirichlet draw to reorient the axis-0 column stack `[d, m]` (the d
    /// per-component `[m]` Gamma columns [`Emitter::vector`] stacks on dim 0)
    /// into the `[m, d]` batch of simplex rows. Panics on a non-`Ranked`
    /// operand or a permutation whose length differs from the operand rank —
    /// an internal invariant violation, per this module's doc comment.
    /// Parser-validated against the real StableHLO parser (jax 0.10.2) for the
    /// rank-2 `[d, m] -> [m, d]` case (`dims = [1, 0]`). Shape-only — same
    /// element-type-preserving contract as [`Emitter::slice`], so the result
    /// `elem` copies `a`'s.
    pub fn transpose(&mut self, a: &Value, perm: &[u64]) -> Value {
        if let Some(value) = self.map_complex_shape(a, |e, v| e.transpose(v, perm)) {
            return value;
        }
        let in_dims = match &a.ty {
            MlirTy::Ranked(dims) => dims.clone(),
            other => panic!("transpose expects a ranked operand, got {other:?}"),
        };
        assert_eq!(
            perm.len(),
            in_dims.len(),
            "transpose: permutation length must equal operand rank"
        );
        let out_dims: Vec<Option<u64>> = perm.iter().map(|&p| in_dims[p as usize]).collect();
        let result_ty = MlirTy::Ranked(out_dims);
        let operand_ty = a.ty.render(self.dtype, a.elem);
        let result_ty_text = result_ty.render(self.dtype, a.elem);
        let dims_text = perm
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let ssa = self.pure(format!(
            "stablehlo.transpose {}, dims = [{dims_text}] : ({operand_ty}) -> {result_ty_text}",
            a.ssa
        ));
        let out = Value {
            ssa,
            ty: result_ty,
            elem: a.elem,
        };
        self.remember_pointwise(
            &out.ssa,
            &out,
            Pointwise::Transpose(a.clone(), perm.to_vec()),
        );
        out
    }

    /// `%N = stablehlo.reverse %a, dims = [...] : ty` — reverses `a` along `dims`.
    /// Shape- and element-type-preserving.
    pub fn reverse(&mut self, a: &Value, dims: &[u64]) -> Value {
        if let Some(value) = self.map_complex_shape(a, |e, v| e.reverse(v, dims)) {
            return value;
        }
        let ty = a.ty.render(self.dtype, a.elem);
        let dims_text = dims
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let ssa = self.pure(format!(
            "stablehlo.reverse {}, dims = [{dims_text}] : {ty}",
            a.ssa
        ));
        let out = Value {
            ssa,
            ty: a.ty.clone(),
            elem: a.elem,
        };
        self.copy_range(a, &out);
        self.remember_pointwise(&out.ssa, &out, Pointwise::Reverse(a.clone(), dims.to_vec()));
        if let Some(values) = self.fixed_reversed(a, dims) {
            self.remember_constant(&out.ssa, values);
        }
        if dims == [0]
            && let Some(mut rows) = self.known_rows_of(a)
        {
            rows.reverse();
            self.remember_rows(&out, rows);
        }
        out
    }

    /// `%N = stablehlo.pad %a, %zero, low = [...], high = [...], interior = [...]`
    /// — `a` placed `low[k]` cells from the start of axis `k` in a zero tensor
    /// `low[k] + n_k + high[k]` long. The padding covers physical axes.
    pub fn pad_zeros(&mut self, a: &Value, low: &[u64], high: &[u64]) -> Value {
        if let Some(value) = self.map_complex_shape(a, |e, v| e.pad_zeros(v, low, high)) {
            return value;
        }
        let dims = shape(&a.ty);
        let out = MlirTy::Ranked(
            dims.iter()
                .zip(low.iter().zip(high))
                .map(|(d, (l, h))| d.map(|d| d + l + h))
                .collect(),
        );
        let zero = match a.elem {
            ElemKind::Int => self.int_value_const(0),
            ElemKind::Bool => {
                let z = self.scalar(0.0);
                self.convert(&z, ElemKind::Bool)
            }
            ElemKind::Real | ElemKind::Complex => {
                let zero = self.scalar(0.0);
                self.convert(&zero, a.elem)
            }
        };
        let list = |v: &[u64]| v.iter().map(u64::to_string).collect::<Vec<_>>().join(", ");
        let interior = list(&vec![0; low.len()]);
        let ssa = self.pure(format!(
            "stablehlo.pad {}, {}, low = [{}], high = [{}], interior = [{interior}] : ({}, {}) -> {}",
            a.ssa,
            zero.ssa,
            list(low),
            list(high),
            a.ty.render(self.dtype, a.elem),
            MlirTy::Scalar.render(self.dtype, a.elem),
            out.render(self.dtype, a.elem),
        ));
        let value = Value {
            ssa,
            ty: out,
            elem: a.elem,
        };
        self.remember_pointwise(
            &value.ssa,
            &value,
            Pointwise::PadZeros(a.clone(), low.to_vec(), high.to_vec()),
        );
        value
    }

    // ---- CHLO special functions ------------------------------------------

    /// One elementwise CHLO unary op, `%N = {op} %a : ty -> ty`. CHLO spells
    /// its operand and result types either side of a `->`, both written out,
    /// rather than the single-`: ty` form [`Emitter::unary`] emits; the op
    /// does not parse without both. Real-only, like [`Emitter::unary_real`]:
    /// no CHLO op here has integer semantics.
    fn chlo_unary(&mut self, op: &str, a: &Value) -> Value {
        let a = &self.convert(a, ElemKind::Real);
        if let Some(value) = self.fold_unary(op, a) {
            return value;
        }
        let ty_text = a.ty.render(self.dtype, a.elem);
        let ssa = self.pure_like(format!("{op} {} : {ty_text} -> {ty_text}", a.ssa), a);
        self.remember_pointwise(&ssa, a, Pointwise::ChloUnary(op.to_owned(), a.clone()));
        Value {
            ssa,
            ty: a.ty.clone(),
            elem: ElemKind::Real,
        }
    }

    /// One elementwise CHLO binary op, `%N = {op} %a, %b : ty, ty -> ty`, in the
    /// same function-type form as [`Emitter::chlo_unary`]. Real-only.
    fn chlo_binary(&mut self, op: &str, a: &Value, b: &Value) -> Value {
        let a = self.convert(a, ElemKind::Real);
        let b = self.convert(b, ElemKind::Real);
        let (a, b) = self.broadcast_pair(&a, &b);
        let ty_text = a.ty.render(self.dtype, a.elem);
        let ssa = self.pure_like(
            format!(
                "{op} {}, {} : {ty_text}, {ty_text} -> {ty_text}",
                a.ssa, b.ssa
            ),
            &a,
        );
        self.remember_pointwise(
            &ssa,
            &a,
            Pointwise::ChloBinary(op.to_owned(), a.clone(), b.clone()),
        );
        Value {
            ssa,
            ty: a.ty.clone(),
            elem: ElemKind::Real,
        }
    }

    /// `chlo.lgamma` — the log-gamma function. Real-only conversion matters
    /// here: a literal-parameter `Gamma(2, 1)`'s `shape` reaches
    /// `crate::registry::gamma_logpdf`'s `lgamma(&shape)` as a bare `Int`
    /// value constant, with no `NodeId` for the caller to coerce against an
    /// inferred result kind (`crate::registry` calls this directly, never
    /// through `crate::ops`'s dispatch table).
    pub fn lgamma(&mut self, a: &Value) -> Value {
        self.chlo_unary("chlo.lgamma", a)
    }

    /// Spec §07 `gamma`, $\Gamma(x)$ over `posreals` — `exp(lgamma(x))`.
    ///
    /// `chlo.lgamma` is $\log\vert\Gamma\vert$, so `exp` of it recovers
    /// $\vert\Gamma\vert$, not $\Gamma$. That is exactly $\Gamma$ on §07's
    /// stated domain (`posreals`), where $\Gamma > 0$; no sign correction is
    /// therefore in the lowering, and a non-positive argument is out of domain
    /// rather than wrong.
    pub fn gamma(&mut self, a: &Value) -> Value {
        let lg = self.lgamma(a);
        self.exp(&lg)
    }

    /// Spec §07 `asin`/`acos`/`acosh` — `chlo.asin`/`acos`/`acosh`, the CHLO
    /// ops for the three inverse trig/hyperbolic functions with no core
    /// StableHLO op. Same `: ty -> ty` form as [`Emitter::lgamma`]; each
    /// parser-validated (and compiled) against `iree-base-compiler` 3.11.
    pub fn asin(&mut self, a: &Value) -> Value {
        self.chlo_unary("chlo.asin", a)
    }
    /// See [`Emitter::asin`].
    pub fn acos(&mut self, a: &Value) -> Value {
        self.chlo_unary("chlo.acos", a)
    }
    /// See [`Emitter::asin`].
    pub fn acosh(&mut self, a: &Value) -> Value {
        self.chlo_unary("chlo.acosh", a)
    }

    // VonMises log-I₀ (Task 10) must inline a polynomial approximation —
    // `chlo.bessel_i0e` is not a real CHLO op (no pretty or generic form
    // parses), so there is no op helper for it here.

    // ---- reductions -------------------------------------------------------

    // A broadcast guard can prevent CPU vectorization of an entire score.
    // Sum each arm in the original order and check the predicate once.
    // A uniform fallback adds no second traversal of the input data.
    fn guarded_sum(&mut self, a: &Value) -> Option<Value> {
        if a.elem != ElemKind::Real
            || self.batch_rank(a) != 0
            || !matches!(batching::shape(&a.ty), [Some(1..)])
        {
            return None;
        }
        let mut current = a;
        while let Some(Pointwise::Reshape(v)) = self.pointwise.get(&current.ssa).map(|p| &p.op) {
            if v.ty != a.ty || v.ssa == current.ssa {
                return None;
            }
            current = v;
        }
        let Pointwise::Select(c, x, y) = &self.pointwise.get(&current.ssa)?.op else {
            return self.masked_sum(a);
        };
        let predicate = self.scalar_source(c);
        if predicate.ty != MlirTy::Scalar || self.scalar_source(y).ty != MlirTy::Scalar {
            return None;
        }
        let (x, y) = (x.clone(), y.clone());
        let terms = self.axes_view(&x, self.axes_of(a));
        let fallback = self.axes_view(&y, self.axes_of(a));
        let sum = self.reduce_sum(&terms);
        let other = self.reduce_sum(&fallback);
        Some(self.select(&predicate, &sum, &other))
    }

    /// Full reduction (all axes) to a scalar via repeated `stablehlo.add`.
    pub fn reduce_sum(&mut self, a: &Value) -> Value {
        self.reduce_full("stablehlo.add", "0.000000e+00", a)
    }

    /// Full reduction (all axes) to a scalar via repeated `stablehlo.maximum`.
    pub fn reduce_max(&mut self, a: &Value) -> Value {
        let identity = reduce_max_identity(self.dtype);
        self.reduce_full("stablehlo.maximum", identity, a)
    }

    /// Full reduction (all axes) to a scalar via repeated `stablehlo.minimum`
    /// — spec §07 `minimum(xs)`, $\min_i x_i$. Mirror of
    /// [`Emitter::reduce_max`]; its identity is `+inf`
    /// ([`pos_inf_literal`], the sign-flipped counterpart of
    /// [`reduce_max_identity`]).
    pub fn reduce_min(&mut self, a: &Value) -> Value {
        let identity = pos_inf_literal(self.dtype);
        self.reduce_full("stablehlo.minimum", identity, a)
    }

    /// Reduce ONLY the innermost (last) axis via `stablehlo.add`, leaving every
    /// outer axis intact: `[m, n] → [m]`, `[m, n, d] → [m, n]`, `[n] → Scalar`.
    /// Unlike [`Emitter::reduce_sum`] (which collapses EVERY axis to a scalar
    /// via [`Emitter::reduce_full`]), this reduces the single last dimension —
    /// the per-lane reduction a fanned discrete draw needs, where the outer
    /// `[m]` fan-out axis must SURVIVE while the distribution's own inner axis
    /// (a Binomial's `n` Bernoulli trials, [`binomial_sample`]) is summed away
    /// to one count per lane. For a rank-1 `[n]` operand the last axis is axis
    /// 0, so this emits the identical `stablehlo.reduce(... dimensions = [0]
    /// ...)` [`Emitter::reduce_sum`] does — the scalar Binomial path is
    /// unchanged whichever it calls. Emits one `stablehlo.reduce` over
    /// `dimensions = [<last>]` (via [`Emitter::reduce_axis`]). Panics on a
    /// rank-0 (`Scalar`) or non-`Ranked` operand — no inner axis to reduce, an
    /// internal invariant violation mirroring [`Emitter::reduce_axis`]'s
    /// panic-on-bad-shape discipline.
    pub fn reduce_sum_last_axis(&mut self, a: &Value) -> Value {
        let rank = match &a.ty {
            MlirTy::Ranked(dims) => dims.len(),
            other => panic!("reduce_sum_last_axis expects a ranked operand, got {other:?}"),
        };
        assert!(
            rank >= 1,
            "reduce_sum_last_axis: operand must have rank >= 1 (a last axis to reduce)"
        );
        self.reduce_axis("stablehlo.add", "0.000000e+00", a, rank - 1)
    }

    pub(crate) fn scatter_zero(&mut self, elem: ElemKind) -> Value {
        match elem {
            ElemKind::Int => self.int_value_const(0),
            ElemKind::Real => self.scalar(0.0),
            ElemKind::Complex => {
                let zero = self.scalar(0.0);
                self.convert(&zero, elem)
            }
            ElemKind::Bool => unreachable!("scatter requires numeric updates"),
        }
    }

    /// Accumulate native integer counts at already-validated zero-based bins.
    pub(crate) fn scatter_counts(&mut self, bins: u64, indices: &Value, updates: &Value) -> Value {
        debug_assert_eq!(updates.elem, ElemKind::Int);
        self.scatter_add_rows(bins, indices, updates)
    }

    // Invert a fixed, injective scatter. Missing cells gather the padded zero.
    // A gather can fuse with adjacent CPU arithmetic. A scatter cannot.
    fn inverse_scatter(&mut self, rows: u64, indices: &Value, updates: &Value) -> Option<Value> {
        if self.target != crate::Target::Cpu
            || rows > constants::MAX_FOLDED_ELEMENTS as u64
            || updates.ty != indices.ty
            || self.batch_rank(updates) != 0
        {
            return None;
        }
        let [Some(count)] = *shape(&indices.ty) else {
            return None;
        };
        if count == 0 || count > rows {
            return None;
        }
        let mut inverse = vec![Scalar::Int(count as i64); rows as usize];
        for (i, dst) in self
            .constant_integer_vector(indices)?
            .into_iter()
            .enumerate()
        {
            let slot = inverse.get_mut(usize::try_from(dst).ok()?)?;
            if !matches!(slot, Scalar::Int(n) if *n == count as i64) {
                return None;
            }
            *slot = Scalar::Int(i as i64);
        }
        let ids =
            self.folded_constant(inverse, MlirTy::Ranked(vec![Some(rows)]), Axes::default())?;
        let data = if count < rows {
            self.pad_zeros(updates, &[0], &[1])
        } else {
            updates.clone()
        };
        Some(self.gather(&data, &ids, 0))
    }

    /// Add each update row at its zero-based index. Trailing dimensions form
    /// the update window and stay in their original order.
    pub(crate) fn scatter_add_rows(
        &mut self,
        rows: u64,
        indices: &Value,
        updates: &Value,
    ) -> Value {
        debug_assert_eq!(indices.elem, ElemKind::Int);
        if let Some(result) = self.inverse_scatter(rows, indices, updates) {
            return result;
        }
        if let Some(parts) =
            self.map_complex_shape(updates, |e, part| e.scatter_add_rows(rows, indices, part))
        {
            return parts;
        }
        let mut output_shape = shape(&updates.ty).to_vec();
        output_shape[0] = Some(rows);
        let window: Vec<_> = (1..output_shape.len()).collect();
        self.scatter_add(
            MlirTy::Ranked(output_shape),
            &[0],
            std::slice::from_ref(indices),
            &window,
            updates,
            0,
        )
    }

    /// Repeating a vector of positions is a broadcast. Its transpose
    /// sums the repeated updates before scattering to those positions.
    pub(crate) fn repeated_scatter(
        &mut self,
        id: NodeId,
        n: u64,
        base: i64,
        index: &Value,
        fixed: Option<&[i64]>,
        values: &Value,
    ) -> Result<Option<Value>, EmitError> {
        fn layout(
            rows: u64,
            base: i64,
            ids: impl ExactSizeIterator<Item = i64> + Clone,
        ) -> Option<([u64; 2], usize)> {
            let count = ids.len() as u64;
            if rows == 0 || count <= rows || !count.is_multiple_of(rows) {
                return None;
            }
            let repeats = count / rows;
            if ids
                .clone()
                .enumerate()
                .all(|(i, v)| v == base + (i as u64 % rows) as i64)
            {
                Some(([repeats, rows], 0))
            } else if ids
                .enumerate()
                .all(|(i, v)| v == base + (i as u64 / repeats) as i64)
            {
                Some(([rows, repeats], 1))
            } else {
                None
            }
        }

        if self.batch_rank(values) != 0
            || self.batch_rank(index) != 0
            || index.ty != values.ty
            || self.constants.contains_key(&values.ssa)
        {
            return Ok(None);
        }
        let (source, plan) = match self.pointwise.get(&index.ssa).map(|p| &p.op) {
            // The same whole-axis selection can repeat a *computed* index
            // vector. Every element participates, so check it only once.
            Some(Pointwise::Gather(source, 0, ids))
                if let [Some(rows)] = *shape(&source.ty)
                    && self.batch_rank(source) == 0 =>
            {
                (Some(source), layout(rows, 0, ids.iter().map(|&i| i as i64)))
            }
            _ if let Some(ids) = fixed => (None, layout(n, base, ids.iter().copied())),
            _ => return Ok(None),
        };
        let Some(([m, k], axis)) = plan else {
            return Ok(None);
        };
        // A short row reduction can add a GPU kernel and a materialized
        // update buffer. Scatter directly below one block of updates.
        if self.target == crate::Target::Gpu && axis == 1 && m * k < 1024 {
            return Ok(None);
        }
        let source = source.cloned();
        let matrix = self.reshape(values, MlirTy::Ranked(vec![Some(m), Some(k)]));
        let updates = self.reduce_axis("stablehlo.add", "0.000000e+00", &matrix, axis);
        let Some(source) = source else {
            return Ok(Some(updates));
        };
        let mut positions = self.checked_index(id, &source, n, base)?;
        if base != 0 {
            let first = self.int_value_const(base);
            positions = self.sub(&positions, &first);
        }
        Ok(Some(self.scatter_add_rows(n, &positions, &updates)))
    }

    /// Add `updates` into a zero array of shape `dims`. Operand axis
    /// `selected[k]` takes its zero-based coordinate from `columns[k]`, which
    /// has the shape of the non-window update axes. Every other operand axis is
    /// a whole window and matches update axis `window[j]`, in order.
    pub(crate) fn scatter_add_selected(
        &mut self,
        dims: &[u64],
        selected: &[usize],
        columns: &[Value],
        window: &[usize],
        updates: &Value,
    ) -> Value {
        // The transpose of a fixed contiguous slice is zero padding.
        if self.batch_rank(updates) == 0
            && let ([axis], [column]) = (selected, columns)
            && let [Some(count)] = *shape(&column.ty)
            && count > 0
            && let Some(ids) = self.constant_integer_vector(column)
            && let Some(&first) = ids.first()
            && let Ok(first) = u64::try_from(first)
            && first
                .checked_add(count)
                .is_some_and(|end| end <= dims[*axis])
            && ids
                .iter()
                .copied()
                .eq((first..first + count).map(|i| i as i64))
            && shape(&updates.ty).len() == dims.len()
            && !window.contains(axis)
        {
            let mut low = vec![0; dims.len()];
            let mut high = low.clone();
            low[*axis] = first;
            high[*axis] = dims[*axis] - first - count;
            return self.pad_zeros(updates, &low, &high);
        }
        if let Some(parts) = self.map_complex_shape(updates, |e, part| {
            e.scatter_add_selected(dims, selected, columns, window, part)
        }) {
            return parts;
        }
        let ty = MlirTy::Ranked(dims.iter().map(|&d| Some(d)).collect());
        self.scatter_add(
            ty,
            selected,
            columns,
            window,
            updates,
            self.batch_rank(updates),
        )
    }

    fn scatter_add(
        &mut self,
        ty: MlirTy,
        selected: &[usize],
        columns: &[Value],
        window: &[usize],
        updates: &Value,
        batch: usize,
    ) -> Value {
        let zero = self.scatter_zero(updates.elem);
        let initial = self.broadcast_in_dim(&zero, &[], ty.clone());
        let mut point: Vec<_> = shape(&updates.ty)
            .iter()
            .enumerate()
            .filter(|(axis, _)| !window.contains(axis))
            .map(|(_, &d)| d)
            .collect();
        let index_dim = point.len();
        point.push(Some(1));
        let parts: Vec<Value> = columns
            .iter()
            .map(|c| self.reshape(c, MlirTy::Ranked(point.clone())))
            .collect();
        point[index_dim] = Some(columns.len() as u64);
        let index_ty = MlirTy::Ranked(point);
        let indices = if let [only] = parts.as_slice() {
            only.clone()
        } else {
            let names: Vec<_> = parts.iter().map(|v| v.ssa.as_str()).collect();
            let types: Vec<_> = parts
                .iter()
                .map(|v| v.ty.render(self.dtype, ElemKind::Int))
                .collect();
            let ssa = self.pure(format!(
                "stablehlo.concatenate {}, dim = {index_dim} : ({}) -> {}",
                names.join(", "),
                types.join(", "),
                index_ty.render(self.dtype, ElemKind::Int)
            ));
            Value {
                ssa,
                ty: index_ty,
                elem: ElemKind::Int,
            }
        };
        let list = |xs: &[usize]| {
            xs.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let window_dims = if window.is_empty() {
            String::new()
        } else {
            format!("update_window_dims = [{}], ", list(window))
        };
        let batching = match batch {
            0 => String::new(),
            n => {
                let axes = list(&(0..n).collect::<Vec<_>>());
                format!(
                    "input_batching_dims = [{axes}], scatter_indices_batching_dims = [{axes}], "
                )
            }
        };
        let axes = list(selected);
        let scalar_ty = MlirTy::Scalar.render(self.dtype, updates.elem);
        let result_ty = ty.render(self.dtype, updates.elem);
        let left = self.fresh();
        let right = self.fresh();
        let sum = self.fresh();
        // live_region drops unused pure operations by line. Keep the
        // combiner on the same line as the scatter that owns it.
        let ssa = self.pure(format!(
            "\"stablehlo.scatter\"({}, {}, {}) \
             <{{indices_are_sorted = false, \
             scatter_dimension_numbers = #stablehlo.scatter<{window_dims}inserted_window_dims = [{axes}], \
             {batching}scatter_dims_to_operand_dims = [{axes}], index_vector_dim = {index_dim}>, unique_indices = false}}> ({{ \
             ^bb0({left}: {scalar_ty}, {right}: {scalar_ty}): \
             {sum} = stablehlo.add {left}, {right} : {scalar_ty} \
             stablehlo.return {sum} : {scalar_ty} \
             }}) : ({result_ty}, {}, {}) -> {result_ty}",
            initial.ssa,
            indices.ssa,
            updates.ssa,
            indices.ty.render(self.dtype, ElemKind::Int),
            updates.ty.render(self.dtype, updates.elem),
        ));
        let result = Value {
            ssa,
            ty,
            elem: updates.elem,
        };
        self.remember_pointwise(
            &result.ssa,
            &result,
            Pointwise::ScatterAdd {
                updates: updates.clone(),
                columns: columns.to_vec(),
                selected: selected.to_vec(),
                window: window.to_vec(),
                batch,
            },
        );
        result
    }

    /// [`Emitter::reduce_sum_last_axis`] with `stablehlo.maximum`: the largest
    /// element of each innermost row.
    pub fn reduce_max_last_axis(&mut self, a: &Value) -> Value {
        let rank = match &a.ty {
            MlirTy::Ranked(dims) if !dims.is_empty() => dims.len(),
            other => panic!("reduce_max_last_axis expects a ranked operand, got {other:?}"),
        };
        let identity = reduce_max_identity(self.dtype);
        self.reduce_axis("stablehlo.maximum", identity, a, rank - 1)
    }

    /// Reduce cell axes only. Callable batch axes represent independent
    /// applications and must survive reductions inside the body.
    fn reduce_full(&mut self, combine_op: &str, identity_lit: &str, a: &Value) -> Value {
        let rank = match &a.ty {
            MlirTy::Scalar => 0,
            MlirTy::Ranked(dims) => dims.len(),
            MlirTy::Tuple(_) => panic!("reduce over a tuple type has no lowering"),
            MlirTy::Key => panic!("reduce over an rng key has no lowering"),
        };
        let mut cur = a.clone();
        let batch = self.batch_rank(a);
        for _ in batch..rank {
            cur = self.reduce_axis(combine_op, identity_lit, &cur, batch);
        }
        cur
    }

    /// A single-axis reduction: reduces `axis` of the `n`-D `Ranked` operand
    /// `a`, leaving an `(n-1)`-D tensor (or a `Scalar` when `n == 1`), via
    /// `stablehlo.reduce`'s pretty form: `stablehlo.reduce(%in init: %init)
    /// applies {combine_op} across dimensions = [axis] : (in_ty, init_ty) ->
    /// out_ty` — no region block needed (unlike the generic form).
    ///
    /// Used by [`Emitter::reduce_full`] (repeatedly, to reach a
    /// scalar) and by [`Emitter::diag`]'s row-sum. The public reduction API
    /// (`reduce_sum`/`reduce_max`) always fully reduces to a scalar; a
    /// partial per-axis reduction is not yet part of the typed op-helper API.
    ///
    /// The init constant and result carry `a`'s own `elem` (e.g. `sum` over
    /// an `Int`-typed array stays `Int` end to end) rather than a hardcoded
    /// `Real` — StableHLO requires a `stablehlo.reduce`'s operand/init/result
    /// element types to all agree. `identity_lit` is used verbatim only for a
    /// `Real` operand (byte-identical to before this fix — every existing
    /// caller); a non-`Real` operand needs its OWN identity literal in that
    /// kind's own syntax, not `identity_lit`'s float formatting (`"0"`,
    /// never the float-only `"0.000000e+00"` or a dtype-exact -inf bit
    /// pattern). Only the additive (`stablehlo.add`) identity has a
    /// non-`Real` form implemented — `reduce_max` is only ever reached via
    /// `ops::lower_logsumexp`, whose vector argument is always `Real` by
    /// construction (see its own doc comment: every element is a
    /// `logdensityof` term), so a non-`Real` operand reaching the `maximum`
    /// combine is an internal invariant violation, not a case this emitter
    /// has a literal for.
    ///
    /// A `Bool` operand is PROMOTED to `Int` first (`stablehlo.convert`, the
    /// canonical §03 `booleans` $\subset$ `integers` embedding), because no
    /// `i1` combine computes a reduction: `stablehlo.add` on `i1` is a wrapping
    /// 1-bit add — parity, not a count — and `stablehlo.multiply` a
    /// conjunction. §03 "Bool" mandates the promotion: "In arithmetic contexts,
    /// `false` is promoted to zero and `true` to one, permitting expressions
    /// such as `true + true`, `3 * false`, and `sum(mask)` to count true
    /// entries". The result then carries `Int`, agreeing with what
    /// `infer::ops::reduced_scalar` types `sum(bool_array)` as — so the emitted
    /// ABI return type and the inferred type stay the same type. Before this,
    /// `sum([true, true, false])` IREE-executed to `false`.
    pub(super) fn reduce_axis(
        &mut self,
        combine_op: &str,
        identity_lit: &str,
        a: &Value,
        axis: usize,
    ) -> Value {
        if combine_op == "stablehlo.add"
            && let Some(sum) = self.guarded_sum(a)
        {
            return sum;
        }
        let promoted = if a.elem == ElemKind::Bool {
            self.convert(a, ElemKind::Int)
        } else {
            a.clone()
        };
        let a = &promoted;
        let init_lit: &str = match a.elem {
            ElemKind::Complex => "(0.000000e+00,0.000000e+00)",
            ElemKind::Real => identity_lit,
            ElemKind::Int => "0",
            // Unreachable: `Bool` was promoted to `Int` above.
            ElemKind::Bool => "false",
        };
        assert!(
            a.elem == ElemKind::Real || combine_op == "stablehlo.add",
            "reduce_axis: a non-Real reduction identity exists only for the additive \
             (stablehlo.add) combine; reduce_max/reduce_min have no integer ±inf identity"
        );
        self.reduce_axis_lit(combine_op, init_lit, a, axis)
    }

    /// [`Emitter::reduce_axis`]'s emission half, with the init constant's
    /// literal already resolved for `a`'s element kind. Split out so
    /// [`Emitter::reduce_trailing_axes`] can supply a per-kind identity its own
    /// combine needs (`stablehlo.multiply`'s one, which the additive-only
    /// selection above has no form for) without duplicating the op text.
    ///
    /// Takes its operand at the element kind it is to reduce in: `reduce_axis`
    /// has already promoted a `Bool` operand to `Int`, and
    /// [`Emitter::reduce_trailing_axes`]'s caller (`aggregate::reduce`) widens
    /// the frame to the aggregate node's own inferred kind. Packed Boolean
    /// reductions also use this helper, retaining their logical combine and
    /// Boolean identity without arithmetic promotion.
    fn reduce_axis_lit(
        &mut self,
        combine_op: &str,
        init_lit: &str,
        a: &Value,
        axis: usize,
    ) -> Value {
        if combine_op == "stablehlo.add"
            && let Some(value) = self.map_complex_shape(a, |e, v| {
                e.reduce_axis_lit(combine_op, "0.000000e+00", v, axis)
            })
        {
            return value;
        }
        let dims = match &a.ty {
            MlirTy::Ranked(dims) => dims.clone(),
            other => panic!("reduce_axis expects a ranked operand, got {other:?}"),
        };
        let mut result_dims = dims;
        result_dims.remove(axis);
        let result_ty = if result_dims.is_empty() {
            MlirTy::Scalar
        } else {
            MlirTy::Ranked(result_dims)
        };

        let elem_ty = MlirTy::Scalar.render(self.dtype, a.elem);
        let operand_ty = a.ty.render(self.dtype, a.elem);
        let result_ty_text = result_ty.render(self.dtype, a.elem);

        let mut axes = self.axes_of(a);
        if axis < axes.batch {
            axes.batch -= 1;
        } else {
            let mut cell_axis = axis - axes.batch;
            for rank in &mut axes.layers {
                if cell_axis < *rank {
                    *rank -= 1;
                    break;
                }
                cell_axis -= *rank;
            }
            axes.layers.retain(|&rank| rank != 0);
        }
        if let Some(out) = self.fold_reduce_axis(
            combine_op,
            init_lit,
            a,
            axis,
            result_ty.clone(),
            axes.clone(),
        ) {
            return out;
        }
        if self.restrict_enzyme_compatible
            && combine_op == "stablehlo.multiply"
            && (a.elem == ElemKind::Complex
                || (a.elem == ElemKind::Real && self.target == crate::Target::Cpu))
            && let Some(out) = self.product_tree(a, axis, &result_ty, &axes)
        {
            self.remember_pointwise(
                &out.ssa,
                &out,
                Pointwise::Reduce(a.clone(), axis, combine_op.to_owned(), init_lit.to_owned()),
            );
            return out;
        }
        let init_ssa = self.pure(format!("stablehlo.constant dense<{init_lit}> : {elem_ty}"));
        let ssa = self.pure_axes(format!(
            "stablehlo.reduce({} init: {init_ssa}) applies {combine_op} across dimensions = [{axis}] : ({operand_ty}, {elem_ty}) -> {result_ty_text}",
            a.ssa
        ), axes);
        let out = Value {
            ssa: ssa.clone(),
            ty: result_ty,
            elem: a.elem,
        };
        self.remember_pointwise(
            &ssa,
            &out,
            Pointwise::Reduce(a.clone(), axis, combine_op.to_owned(), init_lit.to_owned()),
        );
        out
    }

    /// Reduce `a`'s `n` TRAILING axes with `kind`, leaving the leading axes in
    /// place and in their existing order — the contraction step of §04
    /// "Multi-axis aggregation" (`crate::aggregate` orders its frame with the
    /// `output_axes` leading, so the result needs no permutation afterwards).
    /// `n == 0` returns `a` unchanged, emitting nothing: reducing over no axis
    /// leaves a one-element multiset, which every [`AxisReduce`] maps to that
    /// element.
    ///
    /// Refuses rather than emitting an identity constant that does not mean the
    /// reduction it is spelled for:
    ///
    /// - `maximum`/`minimum` over a non-`Real` operand — the ±inf identity has
    ///   no integer or boolean form. §07 gives both the domain "real arrays",
    ///   and `ops::lower_extremum` reports the same limit for `maximum(xs)`.
    /// - `prod` or `sum` over a `Bool` operand — on `i1`,
    ///   `stablehlo.multiply` is a conjunction and `stablehlo.add` is a WRAPPING
    ///   1-bit add (`true + true == false`, i.e. parity), so neither computes
    ///   what §07 defines. A boolean array reaches a §07 reduction only through
    ///   the promotion §03 "Bool" states — "`false` is promoted to zero and
    ///   `true` to one, permitting expressions such as `true + true`, `3 *
    ///   false`, and `sum(mask)` to count true entries" — i.e. WIDENED first,
    ///   which is what `crate::aggregate::reduce` does before calling here. So a
    ///   `Bool` operand arriving at this method means the node's inferred kind
    ///   disagrees with its own caller; refusing surfaces that, where reducing in
    ///   i1 would answer parity and reducing in a wider kind would contradict the
    ///   declared result type.
    ///
    /// `aggregate(sum, [], A[.i])` and `sum(A)` now agree on an integer result
    /// kind: `infer::ops::reduced_scalar` passes an integer body's kind
    /// through instead of falling back to `Real`. An integer-bodied
    /// `maximum`/`minimum` therefore reaches the Int refusal arm above, per
    /// §07's real-array domain for both.
    pub(crate) fn reduce_trailing_axes(
        &mut self,
        id: NodeId,
        kind: AxisReduce,
        a: &Value,
        n: usize,
    ) -> Result<Value, EmitError> {
        if n == 0 {
            return Ok(a.clone());
        }
        self.require_static_shape(id, &a.ty)?;
        let rank = match &a.ty {
            MlirTy::Ranked(dims) => dims.len(),
            other => {
                return Err(EmitError::at(
                    id,
                    format!("aggregate: {other:?} has no axis to reduce"),
                ));
            }
        };
        assert!(
            n <= rank,
            "reduce_trailing_axes: {n} trailing axes asked of a rank-{rank} operand"
        );
        let (combine_op, identity) = match (kind, a.elem) {
            (AxisReduce::Sum, ElemKind::Real) => ("stablehlo.add", "0.000000e+00"),
            (AxisReduce::Sum, ElemKind::Int) => ("stablehlo.add", "0"),
            (AxisReduce::Sum, ElemKind::Complex) => ("stablehlo.add", "(0.0,0.0)"),
            (AxisReduce::Prod, ElemKind::Complex) => ("stablehlo.multiply", "(1.0,0.0)"),
            (AxisReduce::Prod, ElemKind::Real) => ("stablehlo.multiply", "1.000000e+00"),
            (AxisReduce::Prod, ElemKind::Int) => ("stablehlo.multiply", "1"),
            (AxisReduce::Max, ElemKind::Real) => {
                ("stablehlo.maximum", reduce_max_identity(self.dtype))
            }
            (AxisReduce::Min, ElemKind::Real) => ("stablehlo.minimum", pos_inf_literal(self.dtype)),
            (kind, elem) => {
                return Err(EmitError::at(
                    id,
                    format!(
                        "aggregate: the {} reduction has no {elem:?} identity that means what §07 \
                         defines — §07 gives `maximum`/`minimum` the domain \"real arrays\" and the \
                         ±inf identity has no integer or boolean form, while over booleans \
                         `stablehlo.multiply` is a conjunction and `stablehlo.add` a wrapping \
                         1-bit add (parity), neither of which is §07's product or sum. Convert the \
                         body to reals first",
                        kind.spec_name()
                    ),
                ));
            }
        };
        let mut cur = a.clone();
        for i in 0..n {
            cur = self.reduce_axis_lit(combine_op, identity, &cur, rank - 1 - i);
        }
        Ok(cur)
    }

    /// A PREFIX SCAN along the last axis: `result[..., i]` is `combine_op` over
    /// `a[..., 0..=i]`, the shape §07 "Cumulative operations" gives `cumsum`
    /// ($(x_1, x_1+x_2, \dots)$) and its kin. Leading axes are broadcast cells,
    /// each scanned independently. StableHLO has no cumulative op.
    ///
    /// The profile picks the form ([`crate::Target::serial_scans`]). CPU runs a
    /// `stablehlo.while` with one combine per element over every cell at once.
    /// GPU runs a log-depth Hillis-Steele scan. The loop combines left to
    /// right. The doubling form associates differently, so a floating-point
    /// prefix can round differently. §07 defines the mathematical prefix, not an
    /// association order.
    ///
    /// The operand must be statically shaped with a scan axis of length
    /// **>= 1**. `crate::norms::lower_cumulative` and
    /// `crate::order::lower_cumulative_extremum` refuse a non-vector cell and
    /// return an empty vector themselves.
    pub(crate) fn prefix_scan(&mut self, combine_op: &str, identity_lit: &str, a: &Value) -> Value {
        let dims = batching::shape(&a.ty)
            .iter()
            .map(|d| d.expect("prefix_scan: operand axes must be statically sized"))
            .collect::<Vec<_>>();
        let n = *dims
            .last()
            .expect("prefix_scan expects an operand with a scan axis");
        assert!(n >= 1, "prefix_scan: the caller answers a length-0 scan");
        if n == 1 {
            return a.clone();
        }
        // Enzyme differentiates the static slice/concatenate/multiply scan
        // without taping a loop or dividing by a zero-valued prefix.
        let enzyme_product = self.restrict_enzyme_compatible
            && a.elem == ElemKind::Real
            && combine_op == "stablehlo.multiply";
        if self.target.serial_scans() && !enzyme_product {
            self.prefix_scan_loop(combine_op, identity_lit, a, &dims)
        } else {
            self.prefix_scan_doubling(combine_op, identity_lit, a, &dims)
        }
    }

    /// `identity_lit` at shape `dims`, typed like `a`'s elements.
    fn identity_fill(&mut self, identity_lit: &str, dims: &[u64], a: &Value) -> Value {
        let ty = batching::tensor(dims.iter().map(|&d| Some(d)).collect());
        let rhs = format!(
            "stablehlo.constant dense<{identity_lit}> : {}",
            ty.render(self.dtype, a.elem)
        );
        Value {
            ssa: self.pure(rhs),
            ty,
            elem: a.elem,
        }
    }

    /// One `stablehlo.while` step per element. The carry holds the running value
    /// of every cell, and each step writes it into the result buffer.
    fn prefix_scan_loop(
        &mut self,
        combine_op: &str,
        identity_lit: &str,
        a: &Value,
        dims: &[u64],
    ) -> Value {
        let n = *dims.last().expect("scan axis");
        let axis = dims.len() - 1;
        let counter = self.int_value_const(0);
        let running = self.identity_fill(identity_lit, &dims[..axis], a);
        let buffer = self.identity_fill(identity_lit, dims, a);
        let inits = [counter, running, buffer];
        let types = inits
            .iter()
            .map(|v| v.ty.render(self.dtype, v.elem))
            .collect::<Vec<_>>();
        let results = self.while_loop(
            &inits,
            &types,
            |e, args| {
                let limit = e.int_value_const(n as i64);
                e.compare("LT", &args[0], &limit)
            },
            |e, args| {
                let index = &args[0];
                let rank = dims.len();
                let zero = (rank > 1).then(|| e.int_value_const(0));
                let mut starts = vec![zero.as_ref().map_or("", |z| z.ssa.as_str()); rank];
                starts[axis] = &index.ssa;
                let starts = starts.join(", ");
                let indices = vec![index.ty.render(e.dtype, index.elem); rank].join(", ");
                let mut one = dims.iter().map(|&d| Some(d)).collect::<Vec<_>>();
                one[axis] = Some(1);
                let one_ty = MlirTy::Ranked(one.clone());
                let sizes = one
                    .iter()
                    .map(|d| d.expect("static").to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let ssa = e.pure(format!(
                    "stablehlo.dynamic_slice {}, {starts}, sizes = [{sizes}] : ({}, {indices}) -> {}",
                    a.ssa,
                    a.ty.render(e.dtype, a.elem),
                    one_ty.render(e.dtype, a.elem)
                ));
                let item = e.reshape(
                    &Value {
                        ssa,
                        ty: one_ty.clone(),
                        elem: a.elem,
                    },
                    args[1].ty.clone(),
                );
                let running = e.binary(combine_op, &args[1], &item);
                let update = e.reshape(&running, one_ty.clone());
                let ssa = e.pure(format!(
                    "stablehlo.dynamic_update_slice {}, {}, {starts} : ({}, {}, {indices}) -> {}",
                    args[2].ssa,
                    update.ssa,
                    args[2].ty.render(e.dtype, a.elem),
                    one_ty.render(e.dtype, a.elem),
                    args[2].ty.render(e.dtype, a.elem)
                ));
                let step = e.int_value_const(1);
                let next = e.add(index, &step);
                vec![
                    next,
                    running,
                    Value {
                        ssa,
                        ..args[2].clone()
                    },
                ]
            },
        );
        let result = results[2].clone();
        let axes = self.axes_of(a);
        self.remember_axes(&result.ssa, axes);
        result
    }

    /// Hillis-Steele prefix scan along the last axis: after the level with
    /// shift `s`, each cell combines the last `2s` elements. The front cells of
    /// each shifted copy hold the identity.
    fn prefix_scan_doubling(
        &mut self,
        combine_op: &str,
        identity_lit: &str,
        a: &Value,
        dims: &[u64],
    ) -> Value {
        let n = *dims.last().expect("scan axis");
        let axis = dims.len() - 1;
        let mut x = a.clone();
        let mut s = 1;
        while s < n {
            let mut fill_dims = dims[..axis].to_vec();
            fill_dims.push(s);
            let fill = self.identity_fill(identity_lit, &fill_dims, a);
            let mut limits = dims.to_vec();
            limits[axis] -= s;
            let kept = self.slice(&x, &vec![0; dims.len()], &limits, &vec![1; dims.len()]);
            let shifted = self.concat_time(&fill, &kept, a);
            x = self.binary(combine_op, &x, &shifted);
            s *= 2;
        }
        x
    }

    /// Ascending sort of one real vector cell, preserving any callable batches.
    pub(crate) fn sort_vector(&mut self, value: &Value) -> Value {
        let dimension = self.batch_rank(value);
        let scalar_ty = MlirTy::Scalar.render(self.dtype, value.elem);
        let vector_ty = value.ty.render(self.dtype, value.elem);
        let (left, right, predicate) = (self.fresh(), self.fresh(), self.fresh());
        let ssa = self.fresh();
        self.push(&format!(
            "{ssa} = \"stablehlo.sort\"({}) ({{\n\
             ^bb0({left}: {scalar_ty}, {right}: {scalar_ty}):\n\
               {predicate} = stablehlo.compare LT, {left}, {right}, FLOAT : ({scalar_ty}, {scalar_ty}) -> tensor<i1>\n\
               stablehlo.return {predicate} : tensor<i1>\n\
             }}) {{dimension = {dimension} : i64, is_stable = true}} : ({vector_ty}) -> {vector_ty}",
            value.ssa
        ));
        self.remember_axes(&ssa, self.axes_of(value));
        Value {
            ssa,
            ty: value.ty.clone(),
            elem: value.elem,
        }
    }

    // ---- matrix helpers -----------------------------------------------------

    /// Lower Cholesky factor with the input's matrix-cell and batch shapes.
    pub fn cholesky(&mut self, a: &Value) -> Value {
        let a = if self.restrict_enzyme_compatible {
            // Retain the symmetric cotangent even when the native op reads one
            // triangle. This form also avoids overflowing on a symmetric input.
            let batch = self.batch_rank(a);
            let mut permutation = (0..batch as u64).collect::<Vec<_>>();
            permutation.extend([batch as u64 + 1, batch as u64]);
            let transpose = self.transpose(a, &permutation);
            let transpose = self.axes_view(&transpose, self.axes_of(a));
            let difference = self.sub(&transpose, a);
            let half = self.scalar(0.5);
            let correction = self.mul(&half, &difference);
            self.add(a, &correction)
        } else {
            a.clone()
        };
        self.cholesky_factor(&a)
    }

    /// Keep the factor identifiable for subsequent solves even when unrolled.
    pub(super) fn cholesky_factor(&mut self, a: &Value) -> Value {
        let result = if self.decompose_small_matrix(a) {
            self.cholesky_decomposed(a)
        } else {
            let ty_text = a.ty.render(self.dtype, a.elem);
            let ssa = self.pure_like(
                format!("stablehlo.cholesky {}, lower = true : {ty_text}", a.ssa),
                a,
            );
            Value {
                ssa,
                ty: a.ty.clone(),
                elem: ElemKind::Real,
            }
        };
        self.remember_pointwise(&result.ssa, &result, Pointwise::Cholesky(a.clone()));
        result
    }

    /// The diagonal of a square matrix `a` (`Ranked([n, n])`) as a length-`n`
    /// vector — used by multivariate-normal-style densities for the
    /// log-determinant of a Cholesky factor (`2 * sum(log(diag(chol)))`).
    ///
    /// StableHLO has no native "extract diagonal" op, so this lowers via the
    /// standard iota/compare/select/reduce idiom: build row- and
    /// column-index tensors, mask everything off the diagonal to zero, then
    /// row-sum (exactly one nonzero survives per row).
    pub fn diag(&mut self, a: &Value) -> Value {
        let batch = self.batch_rank(a);
        match self.cell_ty(a) {
            MlirTy::Ranked(dims) if dims.len() == 2 => {}
            other => panic!("diag expects a rank-2 (square matrix) operand, got {other:?}"),
        }
        let mat_ty = a.ty.clone();
        let mat_ty_text = mat_ty.render(self.dtype, ElemKind::Real);

        // Pure iotas are host-batch invariants, so a lane batch can share them.
        let row_ssa = self.pure_like(format!("stablehlo.iota dim = {batch} : {mat_ty_text}"), a);
        let row = Value {
            ssa: row_ssa,
            ty: mat_ty.clone(),
            elem: ElemKind::Real,
        };

        let col_axis = batch + 1;
        let col_ssa = self.pure_like(
            format!("stablehlo.iota dim = {col_axis} : {mat_ty_text}"),
            a,
        );
        let col = Value {
            ssa: col_ssa,
            ty: mat_ty.clone(),
            elem: ElemKind::Real,
        };

        let mask = self.compare("EQ", &row, &col);
        let zero = self.constant_like(0.0, a);
        let masked = self.select(&mask, a, &zero);

        self.reduce_axis("stablehlo.add", "0.000000e+00", &masked, col_axis)
    }

    /// Matrix-vector product `a @ b` via `stablehlo.dot_general`'s pretty
    /// form, contracting `a`'s (rank-2, `[m, n]`) last dimension against `b`'s
    /// (rank-1, `[n]`) only dimension: `a, b, contracting_dims = [1] x [0],
    /// precision = [HIGHEST, HIGHEST] : (a_ty, b_ty) -> r_ty`. The result
    /// takes `a`'s leading dimension (`[m]`), *not* `b`'s type — a `[m, n]`
    /// times `[n]` product has shape `[m]`, which only coincides with `b`'s
    /// `[n]` shape in the square (`m == n`) case.
    pub fn matvec(&mut self, a: &Value, b: &Value) -> Value {
        let a_dims = match self.cell_ty(a) {
            MlirTy::Ranked(dims) if dims.len() == 2 => dims,
            other => panic!("matvec expects a rank-2 (matrix) lhs operand, got {other:?}"),
        };
        let b_dims = match self.cell_ty(b) {
            MlirTy::Ranked(dims) if dims.len() == 1 => dims,
            other => panic!("matvec expects a rank-1 (vector) rhs operand, got {other:?}"),
        };
        if a_dims[1] != b_dims[0] {
            panic!(
                "matvec: lhs trailing dim {:?} does not match rhs length {:?}",
                a_dims[1], b_dims[0]
            );
        }

        // A CPU column dot avoids copying the transpose. Keep row dots for
        // skinny products (throughput) and long f32 sums (roundoff). A dot
        // producer can choose its own layout. A fixed leading entry suggests
        // a foldable design, where keeping the row form enables group reuse.
        if self.target == crate::Target::Cpu
            && let [Some(columns), Some(rows)] = *a_dims
            && columns.min(rows) >= 8
            && (matches!(self.dtype, Dtype::F64) || rows <= 128)
            && let Some(Pointwise::Transpose(input, perm)) =
                self.pointwise.get(&a.ssa).map(|p| &p.op)
            && perm == &[1, 0]
            && self.batch_rank(input) == 0
            && !matches!(
                self.pointwise.get(&input.ssa).map(|p| &p.op),
                Some(Pointwise::Dot(..))
            )
            && self.fixed_scalar_at(input, 0).is_none()
        {
            let input = input.clone();
            return self.dot_contract(&input, b, 0, 0, MlirTy::Ranked(vec![a_dims[0]]));
        }
        self.dot_contract(a, b, 1, 0, MlirTy::Ranked(vec![a_dims[0]]))
    }

    /// Matrix-matrix product `a @ b` (spec §07 "Linear algebra": "Matrix
    /// multiplication and addition use the standard `*` and `+` operators"),
    /// contracting `a`'s (`[m, k]`) trailing dimension against `b`'s (`[k, n]`)
    /// leading one — the same `contracting_dims = [1] x [0]` as
    /// [`Emitter::matvec`], with `b` one rank higher, so the result is
    /// `[m, n]`. Panics on a non-rank-2 operand or a disagreeing inner
    /// dimension, like [`Emitter::matvec`]: `crate::ops`'s `mul` dispatch
    /// checks both before calling, so a caller-facing shape error refuses
    /// there rather than reaching here.
    pub fn matmat(&mut self, a: &Value, b: &Value) -> Value {
        let dims = |v: &Value, side: &str| match self.cell_ty(v) {
            MlirTy::Ranked(d) if d.len() == 2 => d,
            other => panic!("matmat expects a rank-2 (matrix) {side} operand, got {other:?}"),
        };
        let a_dims = dims(a, "lhs");
        let b_dims = dims(b, "rhs");
        if a_dims[1] != b_dims[0] {
            panic!(
                "matmat: lhs trailing dim {:?} does not match rhs leading dim {:?}",
                a_dims[1], b_dims[0]
            );
        }
        // CPU backends can spend more time dispatching a narrow product
        // than executing an elementwise reduction fused with its consumers.
        if self.target == crate::Target::Cpu
            && self.source_derivative
            && a.elem == ElemKind::Real
            && b.elem == ElemKind::Real
            && self.batch_rank(a) == 0
            && self.batch_rank(b) == 0
            && let [Some(m), Some(k)] = a_dims[..]
            && let Some(n) = b_dims[1]
            && m.min(n).min(k) <= 4
            && m.max(n).max(k) >= 16
            && m.saturating_mul(k).saturating_mul(n) <= 4096
        {
            let dims = MlirTy::Ranked(vec![Some(m), Some(k), Some(n)]);
            let left = self.broadcast_in_dim(a, &[0, 1], dims.clone());
            let right = self.broadcast_in_dim(b, &[1, 2], dims);
            let terms = self.mul(&left, &right);
            return self.reduce_axis("stablehlo.add", "0.000000e+00", &terms, 1);
        }
        self.dot_contract(a, b, 1, 0, MlirTy::Ranked(vec![a_dims[0], b_dims[1]]))
    }

    /// Inner (dot) product of a TRANSPOSED vector and a vector, spec §07 "Linear
    /// algebra": "the product of a transposed vector and a non-transposed vector
    /// is a scalar". Both operands are rank-1 tensors — §03 keeps the transposed
    /// vector a distinct TYPE, but it has no distinct tensor form — so this
    /// contracts axis 0 against axis 0 and yields a rank-0 result, typed
    /// [`MlirTy::Scalar`] so downstream arithmetic treats it as the scalar it is.
    /// Panics on a non-rank-1 operand or disagreeing lengths; `crate::ops`'s `mul`
    /// dispatch checks both first.
    pub fn inner_product(&mut self, a: &Value, b: &Value) -> Value {
        let dims = |v: &Value, side: &str| match self.cell_ty(v) {
            MlirTy::Ranked(d) if d.len() == 1 => d,
            other => panic!("inner_product expects a rank-1 {side} operand, got {other:?}"),
        };
        let a_dims = dims(a, "lhs");
        let b_dims = dims(b, "rhs");
        if matches!((a_dims[0], b_dims[0]), (Some(m), Some(n)) if m != n) {
            panic!(
                "inner_product: lengths disagree ({:?} vs {:?})",
                a_dims[0], b_dims[0]
            );
        }
        self.dot_contract(a, b, 0, 0, MlirTy::Scalar)
    }

    /// Valid cross-correlation of two unbatched real vectors. The batch and
    /// feature axes are singletons in the StableHLO convolution.
    pub(crate) fn valid_correlation(
        &mut self,
        signal: &Value,
        kernel: &Value,
        n: u64,
        k: u64,
    ) -> Value {
        let shape = |width| MlirTy::Ranked(vec![Some(1), Some(1), Some(width)]);
        let width = n - k + 1;
        let signal = self.reshape(signal, shape(n));
        let kernel = self.reshape(kernel, shape(k));
        let ty = shape(width);
        let ssa = self.pure(format!(
            "stablehlo.convolution({}, {}) dim_numbers = [b, f, 0]x[o, i, 0]->[b, f, 0], \
             window = {{stride = [1], pad = [[0, 0]], lhs_dilate = [1], rhs_dilate = [1], reverse = [false]}} \
             {{batch_group_count = 1 : i64, feature_group_count = 1 : i64, \
             precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}} : ({}, {}) -> {}",
            signal.ssa, kernel.ssa, signal.ty.render(self.dtype, ElemKind::Real),
            kernel.ty.render(self.dtype, ElemKind::Real), ty.render(self.dtype, ElemKind::Real),
        ));
        let output = Value {
            ssa,
            ty,
            elem: ElemKind::Real,
        };
        self.reshape(&output, MlirTy::Ranked(vec![Some(width)]))
    }

    /// Row-vector–matrix product: a TRANSPOSED vector against a matrix,
    /// `row[k] · [k, n] → row[n]`, contracting the lhs's only axis against the
    /// matrix's LEADING one. `result[j] = Σ_k a[k] · b[k, j]`.
    ///
    /// Contrast [`Emitter::matvec`], which contracts the matrix's TRAILING axis
    /// (`[m, k] · [k] → [m]`): here the matrix is on the right, so it is dim 0 that
    /// pairs with the row. The result is a row vector — one rank-1 tensor, with the
    /// orientation carried by the inferred type, since MLIR has no row/column
    /// distinction (see `crate::ops::lower_transpose`).
    ///
    /// Panics on a non-rank-1 lhs, a non-rank-2 rhs, or a disagreeing inner
    /// dimension; `crate::ops`'s `mul` dispatch checks all three first.
    pub fn row_matrix_product(&mut self, a: &Value, b: &Value) -> Value {
        let a_dims = match self.cell_ty(a) {
            MlirTy::Ranked(d) if d.len() == 1 => d,
            other => panic!("row_matrix_product expects a rank-1 lhs, got {other:?}"),
        };
        let b_dims = match self.cell_ty(b) {
            MlirTy::Ranked(d) if d.len() == 2 => d,
            other => panic!("row_matrix_product expects a rank-2 rhs, got {other:?}"),
        };
        if matches!((a_dims[0], b_dims[0]), (Some(k1), Some(k2)) if k1 != k2) {
            panic!(
                "row_matrix_product: lhs length {:?} does not match rhs leading dim {:?}",
                a_dims[0], b_dims[0]
            );
        }
        self.dot_contract(a, b, 0, 0, MlirTy::Ranked(vec![b_dims[1]]))
    }

    /// Outer product of a vector and a TRANSPOSED vector, spec §07 "Linear
    /// algebra": "The product of a non-transposed vector and a transposed vector
    /// is a matrix". `[n] × [m] → [n, m]` with `result[i, j] = a[i] · b[j]`.
    ///
    /// Built from two [`Emitter::broadcast_in_dim`]s and a multiply rather than a
    /// `dot_general` with an EMPTY contracting-dims list: the empty pretty form
    /// (`contracting_dims = [] x []`) is not one this crate has validated against
    /// a real StableHLO parser, while a rank-1 `broadcast_in_dim` under a
    /// single-axis `dims` list is the form already used throughout. `a` spreads
    /// along axis 0 and `b` along axis 1, so the multiply is the outer product.
    /// Panics on a non-rank-1 operand; `crate::ops`'s `mul` dispatch checks first.
    pub fn outer_product(&mut self, a: &Value, b: &Value) -> Value {
        let dims = |v: &Value, side: &str| match self.cell_ty(v) {
            MlirTy::Ranked(d) if d.len() == 1 => d,
            other => panic!("outer_product expects a rank-1 {side} operand, got {other:?}"),
        };
        let n = dims(a, "lhs")[0];
        let m = dims(b, "rhs")[0];
        let (a, b) = self.broadcast_batches(a, b);
        let batch = self.batch_rank(&a);
        let mut out = shape(&a.ty)[..batch].to_vec();
        out.extend([n, m]);
        let out = batching::tensor(out);
        let axes = Axes {
            batch,
            layers: vec![2],
        };
        let left = (0..=batch as u64).collect::<Vec<_>>();
        let right = (0..batch as u64)
            .chain([batch as u64 + 1])
            .collect::<Vec<_>>();
        let a_full = self.expand_axes(&a, &left, out.clone(), axes.clone());
        let b_full = self.expand_axes(&b, &right, out, axes);
        self.mul(&a_full, &b_full)
    }

    /// Emit one `stablehlo.dot_general` in the pretty form, contracting `a`'s
    /// dimension `la` against `b`'s `lb` and producing `result_dims`. Shared by
    /// [`Emitter::matvec`] and [`Emitter::matmat`], which differ only in the
    /// result shape; each validates its own operand ranks first.
    ///
    /// StableHLO's `isPromotableElementType` (openxla/stablehlo
    /// `TypeInference.cpp`) requires a `dot_general`'s lhs, rhs and result to
    /// share ONE base type category — `IntegerType`, `FloatType`, `ComplexType`
    /// or quantized — and permits only a bit-width widening within it. So the
    /// operands are widened to their common kind first (up §03's
    /// `booleans ⊂ integers ⊂ reals` chain, which [`Emitter::convert`] embeds
    /// exactly) and the result carries that kind. An all-integer matrix product
    /// therefore stays `Int`, matching both the maths and `infer`'s own
    /// `mul_type`, which types it `integers`.
    ///
    /// Hardcoding a `Real` result emitted `(tensor<2x3xi32>, tensor<3x2xi32>) ->
    /// tensor<2x2xf32>`, which crosses categories and is out of spec. Note that
    /// it was not caught by execution: `iree-base-compiler` parses that module,
    /// verifies it, compiles it and runs it, silently returning `f32` where
    /// `infer` says integer — IREE does not enforce the constraint, which is
    /// exactly why the spec rule rather than a compiler error is the ground here.
    ///
    /// PRE-EXISTING and pre-existing-REACHABLE, not a defect introduced with the
    /// §07 stack constructors: `fill(1, [2, 3]) * fill(1, [3, 2])` and an integer
    /// matrix ABI input both reach it without them. `rowstack` of integer literals
    /// — §04's own aggregate example prelude — is one more door to it, and the one
    /// that surfaced it. A `Real` operand pair (every other caller) converts
    /// nothing and emits byte-identical text.
    fn dot_contract(
        &mut self,
        a: &Value,
        b: &Value,
        la: usize,
        lb: usize,
        result_ty: MlirTy,
    ) -> Value {
        if crate::complex::has_complex(a, b) {
            let left = crate::complex::split(self, a);
            let right = crate::complex::split(self, b);
            let (re, im) = crate::complex::multiply_parts(self, left, right, |e, a, b| {
                e.dot_contract(a, b, la, lb, result_ty.clone())
            });
            return self.join_complex(&re, &im);
        }
        let kind = if elem_rank(a.elem) >= elem_rank(b.elem) {
            a.elem
        } else {
            b.elem
        };
        let a = self.convert(a, kind);
        let b = self.convert(b, kind);
        let (a, b) = self.broadcast_batches(&a, &b);
        let batch = self.batch_rank(&a);
        let layers = if shape(&result_ty).is_empty() {
            vec![]
        } else {
            vec![shape(&result_ty).len()]
        };
        let result_ty = batching::tensor(
            shape(&a.ty)[..batch]
                .iter()
                .chain(shape(&result_ty))
                .copied()
                .collect(),
        );
        let la = la + batch;
        let lb = lb + batch;
        let dimensions = (0..batch)
            .map(|axis| axis.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let batching = if batch == 0 {
            String::new()
        } else {
            format!("batching_dims = [{dimensions}] x [{dimensions}], ")
        };
        let ssa = self.fresh();
        let a_ty = a.ty.render(self.dtype, kind);
        let b_ty = b.ty.render(self.dtype, kind);
        let result_ty_text = result_ty.render(self.dtype, kind);
        // DEFAULT permits reduced mantissa precision on accelerators (TF32 on
        // NVIDIA GPUs). Density residuals and their derivatives need the
        // selected floating-point precision, as do the linalg contractions.
        self.push(&format!(
            "{ssa} = stablehlo.dot_general {}, {}, {batching}contracting_dims = [{la}] x [{lb}], precision = [HIGHEST, HIGHEST] : ({a_ty}, {b_ty}) -> {result_ty_text}",
            a.ssa, b.ssa
        ));
        let result = Value {
            ssa,
            ty: result_ty,
            elem: kind,
        };
        self.remember_axes(&result.ssa, Axes { batch, layers });
        self.remember_pointwise(&result.ssa, &result, Pointwise::Dot(a, b, la, lb, batch));
        result
    }

    /// Batched row-wise mat-vec: apply the shared `[d, d]` matrix `l` to every
    /// row of `z` (`[n, d]`), yielding `[n, d]` whose row `i` is `l @ z_i` —
    /// the fanned MvNormal transform (Task 10b: `mu + L·z` over `n` independent
    /// standard-normal rows at once). Equal to `z @ lᵀ`: `result[i, j] = Σ_k
    /// z[i, k] · l[j, k] = (l @ z_i)[j]`, so it contracts `z`'s trailing dim
    /// against `l`'s TRAILING dim (`lᵀ`) — `stablehlo.dot_general`'s pretty form
    /// with `contracting_dims = [1] x [1]` (cf. [`Emitter::matvec`]'s `[1] x
    /// [0]` for the un-batched `l @ z`). The result takes `z`'s leading dim
    /// (`[n]`) then `l`'s leading dim (`[d]`). Panics on bad ranks / a
    /// contracting-dim mismatch (an internal invariant violation, mirroring
    /// [`Emitter::matvec`]).
    pub fn batched_row_matvec(&mut self, z: &Value, l: &Value) -> Value {
        let z_dims = match &z.ty {
            MlirTy::Ranked(dims) if dims.len() == 2 => dims.clone(),
            other => {
                panic!("batched_row_matvec expects a rank-2 (batch) lhs operand, got {other:?}")
            }
        };
        let l_dims = match &l.ty {
            MlirTy::Ranked(dims) if dims.len() == 2 => dims.clone(),
            other => {
                panic!("batched_row_matvec expects a rank-2 (matrix) rhs operand, got {other:?}")
            }
        };
        if z_dims[1] != l_dims[1] {
            panic!(
                "batched_row_matvec: lhs trailing dim {:?} does not match rhs trailing dim {:?}",
                z_dims[1], l_dims[1]
            );
        }

        let ssa = self.fresh();
        let z_ty = z.ty.render(self.dtype, z.elem);
        let l_ty = l.ty.render(self.dtype, l.elem);
        let result_ty = MlirTy::Ranked(vec![z_dims[0], l_dims[0]]);
        let result_ty_text = result_ty.render(self.dtype, ElemKind::Real);
        self.push(&format!(
            "{ssa} = stablehlo.dot_general {}, {}, contracting_dims = [1] x [1], precision = [HIGHEST, HIGHEST] : ({z_ty}, {l_ty}) -> {result_ty_text}",
            z.ssa, l.ssa
        ));
        Value {
            ssa,
            ty: result_ty,
            elem: ElemKind::Real,
        }
    }

    /// Solve `l @ y = b` for matrix cells `[n, n]` and `[n, k]`, preserving
    /// the RHS shape.
    pub fn tri_solve(&mut self, l: &Value, b: &Value) -> Value {
        let (l, b) = self.broadcast_batches(l, b);
        self.tri_solve_matrix(&l, &b, false, true)
    }

    /// Solve `l @ y = b` for vector cells `[n]`. On CPU the native form solves
    /// `y^T l^T = b^T`, so mapped points fold into RHS rows without a
    /// transpose, as in JAX's own vector solve. GPU keeps the column form,
    /// which measured faster for A100 gradients.
    pub fn tri_solve_vector(&mut self, l: &Value, b: &Value, n: u64) -> Value {
        let vector = MlirTy::Ranked(vec![Some(n)]);
        if self.target == crate::Target::Gpu {
            let column = self.reshape_cell(b, MlirTy::Ranked(vec![Some(n), Some(1)]));
            let y = self.tri_solve(l, &column);
            return self.reshape_cell(&y, vector);
        }
        let row = self.reshape_cell(b, MlirTy::Ranked(vec![Some(1), Some(n)]));
        let (l, row) = self.broadcast_batches(l, &row);
        let y = self.tri_solve_matrix(&l, &row, true, true);
        self.reshape_cell(&y, vector)
    }

    /// `right_side` solves `x @ l^T = b`, the transpose of `l @ x^T = b^T`.
    /// `l` and `b` share their leading batch dimensions.
    pub(super) fn tri_solve_matrix(
        &mut self,
        l: &Value,
        b: &Value,
        right_side: bool,
        lower: bool,
    ) -> Value {
        // Avoid kernel launches on small GPU cells. CPU vector solves stay
        // native so that mapped points can share the right-hand side.
        if !right_side
            && self.decompose_small_matrix(l)
            && (self.target == crate::Target::Gpu || shape(&b.ty).last() == Some(&Some(2)))
        {
            return self.tri_solve_decomposed(l, b, lower);
        }
        let (left_side, transpose) = if right_side {
            ("false", "TRANSPOSE")
        } else {
            ("true", "NO_TRANSPOSE")
        };
        let l_ty = l.ty.render(self.dtype, l.elem);
        let b_ty = b.ty.render(self.dtype, b.elem);
        let result_ty = b.ty.clone();
        let result_ty_text = result_ty.render(self.dtype, ElemKind::Real);
        let ssa = self.pure_like(format!(
            "\"stablehlo.triangular_solve\"({}, {}) <{{left_side = {left_side}, lower = {lower}, unit_diagonal = false, transpose_a = #stablehlo<transpose {transpose}>}}> : ({l_ty}, {b_ty}) -> {result_ty_text}",
            l.ssa, b.ssa
        ), b);
        let result = Value {
            ssa,
            ty: result_ty,
            elem: ElemKind::Real,
        };
        self.remember_pointwise(
            &result.ssa,
            &result,
            Pointwise::TriSolve(l.clone(), b.clone(), right_side, lower),
        );
        result
    }

    // ---- sampling (Task 6) --------------------------------------------------

    /// Initialize the Threefry key by hashing the seed bytes with two FNV-1a
    /// streams. Integer seeds use exactly their eight little-endian bytes.
    fn lower_rnginit(&mut self, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
        let [seed] = crate::ops::args_exact(id, args)?;
        let seed = self.lower_node(seed)?;
        if seed.elem != ElemKind::Int || self.batch_rank(&seed) != 0 {
            return Err(EmitError::at(
                id,
                "rnginit requires an unbatched integer or byte vector",
            ));
        }
        let length = match &seed.ty {
            MlirTy::Scalar => 8,
            MlirTy::Ranked(dims) if dims.len() == 1 => match dims[0] {
                Some(n @ 1..=4096) => n,
                _ => {
                    return Err(EmitError::at(
                        id,
                        "rnginit requires a nonempty static byte vector of at most 4096 elements",
                    ));
                }
            },
            _ => {
                return Err(EmitError::at(
                    id,
                    "rnginit requires an integer or byte vector",
                ));
            }
        };
        let zero = self.int_value_const(0);
        let nonnegative = self.compare("GE", &seed, &zero);
        let valid = if matches!(seed.ty, MlirTy::Scalar) {
            nonnegative
        } else {
            let max = self.int_value_const(255);
            let in_range = self.compare("LE", &seed, &max);
            let all = self.and(&nonnegative, &in_range);
            self.reduce_all(&all)
        };
        self.record_runtime_error(&valid, 6);
        let seed = self.select(&valid, &seed, &zero);
        let seed_ty = seed.ty.render(self.dtype, ElemKind::Int);
        let mut hashes = [
            self.pure("stablehlo.constant dense<14695981039346656037> : tensor<ui64>".to_string()),
            self.pure("stablehlo.constant dense<7809847782465536322> : tensor<ui64>".to_string()),
        ];
        let prime = self.pure("stablehlo.constant dense<1099511628211> : tensor<ui64>".to_string());
        let mask = self.pure("stablehlo.constant dense<255> : tensor<ui64>".to_string());
        let scalar_seed = if matches!(seed.ty, MlirTy::Scalar) {
            Some(self.pure(format!(
                "stablehlo.convert {} : ({seed_ty}) -> tensor<ui64>",
                seed.ssa
            )))
        } else {
            None
        };
        for i in 0..length {
            let byte = if let Some(scalar) = &scalar_seed {
                let shift = self.pure(format!(
                    "stablehlo.constant dense<{}> : tensor<ui64>",
                    i * 8
                ));
                let shifted = self.pure(format!(
                    "stablehlo.shift_right_logical {scalar}, {shift} : tensor<ui64>"
                ));
                self.pure(format!("stablehlo.and {shifted}, {mask} : tensor<ui64>"))
            } else {
                let part = self.slice(&seed, &[i], &[i + 1], &[1]);
                let part = self.reshape(&part, MlirTy::Scalar);
                let ty = part.ty.render(self.dtype, part.elem);
                self.pure(format!(
                    "stablehlo.convert {} : ({ty}) -> tensor<ui64>",
                    part.ssa
                ))
            };
            for hash in &mut hashes {
                let xored = self.pure(format!("stablehlo.xor {hash}, {byte} : tensor<ui64>"));
                *hash = self.pure(format!(
                    "stablehlo.multiply {xored}, {prime} : tensor<ui64>"
                ));
            }
        }
        let a = self.pure(format!(
            "stablehlo.reshape {} : (tensor<ui64>) -> tensor<1xui64>",
            hashes[0]
        ));
        let b = self.pure(format!(
            "stablehlo.reshape {} : (tensor<ui64>) -> tensor<1xui64>",
            hashes[1]
        ));
        let ssa = self.pure(format!("stablehlo.concatenate {a}, {b}, dim = 0 : (tensor<1xui64>, tensor<1xui64>) -> tensor<2xui64>"));
        Ok(Value {
            ssa,
            ty: MlirTy::Key,
            elem: ElemKind::Real,
        })
    }

    /// Draw a standard `out_ty`-shaped variate from the threaded rng key
    /// (spec §07 rng ABI), advancing [`Emitter::cur_key`]. `dist` is the
    /// sampling family (`"NORMAL"`/`"UNIFORM"`), returning a standard normal
    /// or a uniform in `[0, 1)` — every one of the 26 distribution builders
    /// that call this applies its OWN location/scale to the standard draw
    /// (e.g. `normal_sample`'s `mu + sigma * z`, in `crate::registry`), so
    /// there is no affine `a`/`b` here to duplicate that: an earlier revision
    /// threaded `a`/`b` bounds through this call and had every builder pass
    /// the identity `(0, 1)`, making the affine dead ops on every single draw.
    ///
    /// Fan-out (Tier 1): when [`Emitter::set_batch_shape`] has set a `[n]`
    /// batch shape, the draw is sized to `[n]` instead of `out_ty` (one
    /// `rng_bit_generator` advance for the whole iid batch — spec §07 size
    /// dims); the calling straight-line builder's own scalar params broadcast
    /// over it via [`Emitter::binary`]. This is why the builders stay
    /// unchanged for both the scalar and the fanned draw.
    ///
    /// Threaded, not XLA-seeded: raw bits come from
    /// `stablehlo.rng_bit_generator` on `self.cur_key` (which this call then
    /// replaces with the generator's advanced state), mapped to a uniform in
    /// `[0, 1)` and — for `NORMAL` — through the `chlo.erf_inv` probit. Every
    /// op form is the exact text pinned in the rng-threaded-rand plan's Task-1
    /// spike (parse-validated against the real StableHLO parser, jax 0.10.2,
    /// and Enzyme-executed). See [`Emitter::rng_bit_generator_uniform`] /
    /// [`Emitter::uniform_to_normal`].
    ///
    /// Panics (an internal invariant violation, not a user-facing refusal —
    /// mirrors `diag`/`matvec`'s panic-on-bad-shape discipline) if `out_ty`
    /// has a dynamic dimension or is a `Tuple`/`Key` (no static bits-tensor
    /// form), or if `dist` is not a supported family — and, via
    /// [`Emitter::cur_key`], if no key is threaded.
    pub fn rng(&mut self, dist: &str, out_ty: &MlirTy) -> Value {
        // Fan-out override (spec §07 size dims): a batched iid draw sizes the
        // draw by `batch_shape`, ignoring the per-element `out_ty` the builder
        // passed — one `rng_bit_generator` advance yields the whole `[n]` batch.
        // A `None` batch shape (the scalar case) leaves the draw at `out_ty`.
        let draw_ty = match &self.batch_shape {
            Some(dims) => MlirTy::Ranked(dims.iter().map(|d| Some(*d)).collect()),
            None => out_ty.clone(),
        };

        // Draw uniform bits from (and advance) the threaded key.
        let (new_key, u01) = self.rng_bit_generator_uniform(&draw_ty);
        self.cur_key = Some(new_key);

        match dist {
            "UNIFORM" => u01,
            "NORMAL" => self.uniform_to_normal(&u01),
            other => panic!("rng: unsupported distribution family {other:?}"),
        }
    }

    /// Emit a `stablehlo.constant` with the verbatim literal text `lit` (not a
    /// re-formatted `f64`) at `ty`'s shape — for the rng math's pinned
    /// dtype-exact float constants (`2^-23`, `√2`), whose spike-validated
    /// spellings must be reproduced exactly rather than round-tripped through
    /// [`render_float_literal`].
    fn const_lit(&mut self, lit: &str, ty: MlirTy) -> Value {
        let ssa = self.fresh();
        let ty_text = ty.render(self.dtype, ElemKind::Real);
        self.push(&format!(
            "{ssa} = stablehlo.constant dense<{lit}> : {ty_text}"
        ));
        Value {
            ssa,
            ty,
            elem: ElemKind::Real,
        }
    }

    /// Draw `out_ty`-shaped raw bits from the threaded key and map them to a
    /// uniform in `[0, 1)`, returning `(advanced_key, uniform)`. Emits the
    /// plan's Task-1-pinned op forms: `stablehlo.rng_bit_generator` in its
    /// custom-assembly `THREE_FRY` spelling (the attribute-dict form is
    /// rejected by the parser; the pretty-printer's two spaces after
    /// `algorithm =` are the exact round-tripped text), then a shift-right /
    /// `convert` / multiply-by-scale bits→uniform sequence — DTYPE-AWARE, not
    /// a fixed f32-mantissa pipeline hardwired regardless of the emitter's
    /// configured precision: `Dtype::F32` draws `ui32` bits, shifts right 9
    /// (keeping the top `32 - 9 = 23` bits, an f32 mantissa's width) and
    /// scales by `2^-23`; `Dtype::F64` draws `ui64` bits, shifts right 12
    /// (keeping the top `64 - 12 = 52` bits, an f64 mantissa's width) and
    /// scales by `2^-52`. Using the f32 pipeline unconditionally for an
    /// `F64` emitter would silently quantize every `@sample` draw to ~2^23
    /// levels regardless of `dtype`; matching the shift to the mantissa width
    /// (so the shifted integer's range is exactly `[0, 2^mantissa)`) is also
    /// what keeps the scaled result inside `[0, 1)` — a shift one bit
    /// shallower would let the integer reach `2^mantissa` and the draw touch
    /// `1.0`. The bits tensor's element type is always `ui32`/`ui64` per the
    /// above (the generator's raw output width, never this emitter's float
    /// `dtype`); its shape follows `out_ty` (rank-0 for a scalar draw,
    /// `tensor<N x {ui32,ui64}>` for a length-`N` batch). Panics on a
    /// dynamic/`Tuple`/`Key` `out_ty` ([`render_bits_ty`] has no such form).
    fn rng_bit_generator_uniform(&mut self, out_ty: &MlirTy) -> (Value, Value) {
        let key = self.cur_key();
        let key_ty_text = MlirTy::Key.render(self.dtype, ElemKind::Real);
        let bits_ty_text = render_bits_ty(out_ty, self.dtype);
        let float_ty_text = out_ty.render(self.dtype, ElemKind::Real);

        let state_ssa = self.fresh();
        let bits_ssa = self.fresh();
        self.push(&format!(
            "{state_ssa}, {bits_ssa} = stablehlo.rng_bit_generator {}, algorithm =  THREE_FRY : ({key_ty_text}) -> ({key_ty_text}, {bits_ty_text})",
            key.ssa
        ));
        let new_key = Value {
            ssa: state_ssa,
            ty: MlirTy::Key,
            elem: ElemKind::Real,
        };

        // (shift, scale) per dtype: shift keeps the top `mantissa_bits` of the
        // raw integer (`32 - 9 = 23` for f32, `64 - 12 = 52` for f64); scale
        // is `2^-mantissa_bits`, the pinned exact spellings.
        let (shift, scale_lit) = match self.dtype {
            Dtype::F32 => (9, "1.1920929E-7"),           // 2^-23
            Dtype::F64 => (12, "2.220446049250313E-16"), // 2^-52
        };
        let c_shift_ssa = self.fresh();
        self.push(&format!(
            "{c_shift_ssa} = stablehlo.constant dense<{shift}> : {bits_ty_text}"
        ));
        let hi_ssa = self.fresh();
        self.push(&format!(
            "{hi_ssa} = stablehlo.shift_right_logical {bits_ssa}, {c_shift_ssa} : {bits_ty_text}"
        ));
        let f_ssa = self.fresh();
        self.push(&format!(
            "{f_ssa} = stablehlo.convert {hi_ssa} : ({bits_ty_text}) -> {float_ty_text}"
        ));
        let scale = self.const_lit(scale_lit, out_ty.clone());
        let u_ssa = self.fresh();
        self.push(&format!(
            "{u_ssa} = stablehlo.multiply {f_ssa}, {} : {float_ty_text}",
            scale.ssa
        ));
        let u = Value {
            ssa: u_ssa,
            ty: out_ty.clone(),
            elem: ElemKind::Real,
        };
        (new_key, u)
    }

    /// Map a uniform-in-`[0, 1)` draw `u` to a standard normal via the plan's
    /// Task-1-pinned probit path (Path A, which won over Box–Muller):
    /// `z = √2 · erf_inv(2u − 1)`. Shape-preserving; `chlo.erf_inv` is the
    /// CHLO function-type op (`operand-ty -> result-ty`), same assembly shape
    /// as [`Emitter::lgamma`].
    fn uniform_to_normal(&mut self, u: &Value) -> Value {
        let two = self.constant_like(2.0, u);
        let one = self.constant_like(1.0, u);
        let t = self.mul(u, &two);
        let s = self.sub(&t, &one);
        let e = self.erf_inv(&s);
        let sqrt2 = self.constant_like(std::f64::consts::SQRT_2, u);
        self.mul(&e, &sqrt2)
    }

    /// `%N = chlo.erf %a : ty -> ty` — the error function, a CHLO function-type
    /// op like [`Emitter::erf_inv`]/[`Emitter::lgamma`] (parses + Enzyme-
    /// executes; a golden using it must therefore carry the `chlo` dialect).
    /// The Normal CDF's core (spec §07 `builtin_touniform`, see
    /// [`crate::registry::normal_cdf`]).
    pub(crate) fn erf(&mut self, a: &Value) -> Value {
        self.chlo_unary("chlo.erf", a)
    }

    /// `atan(a)` (the arctangent, `(-π/2, π/2)`), via the core StableHLO binary
    /// `stablehlo.atan2(a, 1)` — `atan2(y, x)` is `atan(y/x)` in the correct
    /// quadrant, so `atan2(a, 1) = atan(a)`. Preferred over a unary `chlo.atan`
    /// because `stablehlo.atan2` is a core StableHLO op (guaranteed parse +
    /// Enzyme-differentiable). `atan(±inf) = ±π/2`.
    pub(crate) fn atan(&mut self, a: &Value) -> Value {
        let one = self.constant_like(1.0, a);
        self.binary("stablehlo.atan2", a, &one)
    }

    /// `chlo.erf_inv` — the inverse error function, the probit's core. Parses
    /// and Enzyme-EXECUTES, but Enzyme cannot DIFFERENTIATE it ("could not
    /// compute the adjoint for this operation"), so any density path reaching
    /// [`Emitter::probit`] yields values without gradients.
    fn erf_inv(&mut self, a: &Value) -> Value {
        self.chlo_unary("chlo.erf_inv", a)
    }

    /// Broadcast a `Scalar` operand `s` up to `out_ty` (a no-op clone when
    /// `out_ty` is itself scalar), so [`Emitter::rng`]'s affine can lift a
    /// scalar bound onto a shaped (batched) draw — StableHLO's elementwise ops
    /// require identical operand shapes. Delegates to
    /// [`Emitter::broadcast_in_dim`]'s documented scalar form (`dims = []`).
    fn broadcast_scalar(&mut self, s: &Value, out_ty: &MlirTy) -> Value {
        if &s.ty == out_ty {
            s.clone()
        } else {
            self.broadcast_in_dim(s, &[], out_ty.clone())
        }
    }

    /// Reconcile two operands' SHAPES to a common broadcast shape (spec §04
    /// "Broadcasting": collections share RANK — no NumPy-style rank-
    /// prepending — and each axis either already matches or one side is
    /// size-1 and expands by repetition). Element KIND is assumed already
    /// reconciled by the caller — [`Emitter::binary`]/[`Emitter::compare`]/
    /// [`Emitter::select`] each [`Emitter::convert`] both operands to one
    /// [`ElemKind`] before calling this, exactly as they did before this
    /// helper existed. Returns both operands re-expressed at the common
    /// shape:
    ///
    /// - equal shapes (the overwhelming common case — every scalar
    ///   `@sample`/`@logdensity` path, inference-unified upstream, plus a
    ///   same-length batched pair) → both returned unchanged, no op
    ///   emitted: byte-identical to this crate's behavior before this
    ///   helper existed;
    /// - `(Scalar, Ranked)` / `(Ranked, Scalar)` → the scalar side is
    ///   splatted up via [`Emitter::broadcast_scalar`] (the existing
    ///   mechanism, unchanged) — a Tier-1/Tier-2 fan-out mixing a batched
    ///   draw with a scalar parameter/constant/bound;
    /// - `(Ranked(da), Ranked(db))` of equal rank, NOT already equal → the
    ///   axis-wise common size (both concrete and equal → that size; one
    ///   side `Some(1)` → the other; both `None` → `None`), then whichever
    ///   operand's shape differs from that common shape is broadcast up via
    ///   [`Emitter::broadcast_in_dim`] under the IDENTITY dimension map `[0,
    ///   1, …, rank-1]` (StableHLO's `broadcast_in_dim` expands a size-1
    ///   axis to the target size under an identity mapping) — the mechanism
    ///   an `iid(Dist, n)` density's length-1 array-of-records parameters
    ///   need to combine with the length-`n` observation vector
    ///   (`crate::registry`'s `Params::get`, feeding a rank-agnostic logpdf
    ///   builder's `Emitter::sub`/`div`/... calls).
    ///
    /// Panics on a genuinely incompatible pair (different rank, or an axis
    /// pair that is neither equal nor size-1-vs-concrete) rather than
    /// silently emitting a shape-mismatched op — an internal invariant
    /// upstream shape/type inference should have ruled out, matching
    /// [`Emitter::slice`]/[`Emitter::gather`]'s established
    /// refuse(panic)-don't-mislower discipline for this crate's infallible
    /// helpers (`binary`/`compare`/`select` have no `Result` to propagate a
    /// caller-facing [`EmitError`] through — see their own doc comments).
    pub(crate) fn broadcast_pair(&mut self, a: &Value, b: &Value) -> (Value, Value) {
        if self.batch_rank(a) != 0 || self.batch_rank(b) != 0 {
            return self.broadcast_batched_pair(a, b);
        }
        if a.ty == b.ty {
            return (a.clone(), b.clone());
        }
        match (&a.ty, &b.ty) {
            (MlirTy::Scalar, MlirTy::Ranked(_)) => {
                (self.broadcast_in_dim_like(a, &[], b), b.clone())
            }
            (MlirTy::Ranked(_), MlirTy::Scalar) => {
                (a.clone(), self.broadcast_in_dim_like(b, &[], a))
            }
            (MlirTy::Ranked(da), MlirTy::Ranked(db)) => {
                assert_eq!(
                    da.len(),
                    db.len(),
                    "broadcast_pair: rank mismatch ({da:?} vs {db:?}) — §04 broadcasting \
                     requires equal rank (addaxes handles rank differences upstream)"
                );
                let common: Vec<Option<u64>> = da
                    .iter()
                    .zip(db.iter())
                    .map(|(&x, &y)| match (x, y) {
                        (Some(m), Some(n)) if m == n => Some(m),
                        (Some(1), extent) | (extent, Some(1)) => extent,
                        (None, None) => None,
                        _ => panic!(
                            "broadcast_pair: incompatible axis sizes ({x:?} vs {y:?}) in \
                             {da:?} vs {db:?} — neither equal nor size-1 (§04 broadcasting \
                             invariant violated upstream)"
                        ),
                    })
                    .collect();
                let common_ty = MlirTy::Ranked(common);
                let dims: Vec<u64> = (0..da.len() as u64).collect();
                if shape(&common_ty).contains(&None) {
                    let sources = [(a, dims.as_slice()), (b, dims.as_slice())];
                    let axes = self.axes_of(a);
                    let a =
                        self.expand_axes_from(a, &dims, common_ty.clone(), axes.clone(), &sources);
                    let b = self.expand_axes_from(b, &dims, common_ty, axes, &sources);
                    return (a, b);
                }
                let a_out = if a.ty == common_ty {
                    a.clone()
                } else {
                    self.broadcast_in_dim(a, &dims, common_ty.clone())
                };
                let b_out = if b.ty == common_ty {
                    b.clone()
                } else {
                    self.broadcast_in_dim(b, &dims, common_ty)
                };
                (a_out, b_out)
            }
            (ta, tb) => panic!(
                "broadcast_pair: unsupported shape pair ({ta:?}, {tb:?}) — no broadcast form"
            ),
        }
    }

    // ---- rejection sampling (Task 15) ---------------------------------------

    /// The configured floating-point element type — a narrow accessor
    /// (mirroring [`Emitter::node`]/[`Emitter::resolve`]) for
    /// `crate::registry`'s rejection samplers, which must render the
    /// float-typed carried variable of a [`Emitter::while_loop`] (its
    /// `tensor<f32>`/`tensor<f64>` result) as text alongside the fixed
    /// `tensor<i32>`/`tensor<i1>` loop-counter/accept-flag types — neither of
    /// which [`MlirTy`] can express (see [`Emitter::int_const`]/
    /// [`Emitter::bool_const`]).
    pub(crate) fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// `%N = stablehlo.constant dense<x> : tensor<i32>` — a rank-0 signed
    /// 32-bit integer constant. StableHLO's `while`-loop counter (and the
    /// [`Emitter::dynamic_slice_scalar`] start index it feeds) is an INTEGER
    /// tensor, never this emitter's `f32`/`f64` element dtype, so — like
    /// [`Emitter::rng`]'s integer shape-constant — it is built as raw text
    /// here rather than through the dtype-parameterized [`Emitter::constant`].
    /// The returned [`Value`]'s `ty` is a placeholder [`MlirTy::Scalar`]: it
    /// must only ever be fed to the integer-typed helpers below
    /// ([`Emitter::int_add`]/[`Emitter::int_compare`]/
    /// [`Emitter::dynamic_slice_scalar`]), never a float op — whose `render`
    /// would (wrongly) spell it `tensor<f32>`.
    pub fn int_const(&mut self, x: i64) -> Value {
        let ssa = self.pure(format!("stablehlo.constant dense<{x}> : tensor<i32>"));
        Value {
            ssa,
            ty: MlirTy::Scalar,
            elem: ElemKind::Real,
        }
    }

    /// `%N = stablehlo.constant dense<{true|false}> : tensor<i1>` — a rank-0
    /// boolean constant (the accept-flag carried variable's initial `false`).
    /// Same dtype-independent raw-text reasoning as [`Emitter::int_const`];
    /// its `ty` placeholder must only reach the [`render_i1`]-based helpers
    /// ([`Emitter::compare`]/[`Emitter::select`]/[`Emitter::and`]/
    /// [`Emitter::not`]), never a float op.
    pub fn bool_const(&mut self, b: bool) -> Value {
        let ssa = self.pure(format!("stablehlo.constant dense<{b}> : tensor<i1>"));
        Value {
            ssa,
            ty: MlirTy::Scalar,
            elem: ElemKind::Real,
        }
    }

    /// Whether an integer value fits the dtype's integer width: the f32 dtype
    /// uses i32 integer arithmetic and f64 uses i64, so a computed value
    /// beyond it wraps as that arithmetic does.
    pub(crate) fn int_fits(&self, i: i64) -> bool {
        matches!(self.dtype, Dtype::F64) || i32::try_from(i).is_ok()
    }

    /// Convert a long decimal literal to the target integer directly. A
    /// floating intermediate would lose low bits above 2^53 or reject i64::MAX.
    pub(crate) fn decimal_integer(&self, id: NodeId) -> Result<Option<i64>, EmitError> {
        let Some((Scalar::Decimal(text), negative)) = self.m.written_literal(id) else {
            return Ok(None);
        };
        let (digits, point) = flatppl_core::decimal::parts(text);
        if let Some(size) = point
            && (digits.len() as i64..=19).contains(&size)
            && let Ok(n) = digits.parse::<i128>()
        {
            let magnitude = n * 10_i128.pow((size as usize - digits.len()) as u32);
            if let Ok(value) = i64::try_from(if negative { -magnitude } else { magnitude })
                && self.int_fits(value)
            {
                return Ok(Some(value));
            }
        }
        Err(EmitError::at(
            id,
            "`integer(x)` requires an integral value within the emitted integer width",
        ))
    }

    /// The magnitude of the minimum signed integer exceeds the positive
    /// range. Only the negated value has to fit.
    fn negated_wide_literal(&self, id: NodeId) -> Option<i64> {
        let Node::Call(call) = self.m.node(id) else {
            return None;
        };
        let CallHead::Builtin(head) = call.head else {
            return None;
        };
        let [arg] = *call.args else {
            return None;
        };
        if self.m.resolve(head) != "neg" || !call.named.is_empty() || self.memo.contains_key(&arg) {
            return None;
        }
        match self.m.node(arg) {
            Node::Lit(Scalar::Int(p)) if !self.int_fits(*p) => p.checked_neg(),
            Node::Lit(Scalar::BigInt(p)) => p.parse::<i128>().ok()?.checked_neg()?.try_into().ok(),
            _ => None,
        }
    }

    /// `%N = stablehlo.constant dense<{i}> : tensor<i32|i64>` — a rank-0
    /// VALUE-path integer literal (`Node::Lit(Scalar::Int(_))`, spec §03),
    /// rendered at [`ElemKind::Int`] via [`MlirTy::render`] (dtype-configurable
    /// `i32`/`i64`, unlike the fixed-`i32` control-flow [`Emitter::int_const`]
    /// this is deliberately distinct from — that one is a loop counter, never
    /// reaching a FlatPDL value; this is the FlatPDL integer VALUE itself).
    pub fn int_value_const(&mut self, i: i64) -> Value {
        let ty_text = MlirTy::Scalar.render(self.dtype, ElemKind::Int);
        let ssa = self.pure(format!("stablehlo.constant dense<{i}> : {ty_text}"));
        self.remember_constant(&ssa, [Scalar::Int(i)]);
        Value {
            ssa,
            ty: MlirTy::Scalar,
            elem: ElemKind::Int,
        }
    }

    /// `%N = stablehlo.constant dense<{true|false}> : tensor<i1>` — a rank-0
    /// VALUE-path boolean literal (`Node::Lit(Scalar::Bool(_))`, spec §03).
    /// Textually identical to [`Emitter::bool_const`] (`i1` is dtype-
    /// independent either way) but distinct in *kind*: the returned
    /// [`Value`]'s `elem` is [`ElemKind::Bool`], not the control-flow
    /// placeholder's [`ElemKind::Real`] — this is the FlatPDL boolean VALUE
    /// itself, not a loop's accept-flag.
    pub fn bool_value_const(&mut self, b: bool) -> Value {
        let ssa = self.pure(format!("stablehlo.constant dense<{b}> : tensor<i1>"));
        self.remember_constant(&ssa, [Scalar::Bool(b)]);
        Value {
            ssa,
            ty: MlirTy::Scalar,
            elem: ElemKind::Bool,
        }
    }

    /// `%N = stablehlo.add %a, %b : tensor<i32>` — integer add (the loop
    /// counter's `i + 1`). Separate from [`Emitter::add`] because that renders
    /// its operand type via the float [`Dtype`]; both operands here are the
    /// integer counter (see [`Emitter::int_const`]).
    pub fn int_add(&mut self, a: &Value, b: &Value) -> Value {
        let ssa = self.fresh();
        self.push(&format!(
            "{ssa} = stablehlo.add {}, {} : tensor<i32>",
            a.ssa, b.ssa
        ));
        Value {
            ssa,
            ty: MlirTy::Scalar,
            elem: ElemKind::Real,
        }
    }

    /// `%N = stablehlo.compare {dir}, %a, %b, SIGNED : (tensor<i32>,
    /// tensor<i32>) -> tensor<i1>` — integer comparison (the loop counter's
    /// `i < MAXITER`). Unlike [`Emitter::compare`]'s float form, an integer
    /// comparison carries an explicit `SIGNED` `compare_type` (parser-
    /// validated against the real StableHLO parser, jax 0.10.2). The result
    /// is an `i1`, rendered like [`Emitter::compare`]'s.
    pub fn int_compare(&mut self, dir: &str, a: &Value, b: &Value) -> Value {
        let ssa = self.fresh();
        self.push(&format!(
            "{ssa} = stablehlo.compare {dir}, {}, {}, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>",
            a.ssa, b.ssa
        ));
        Value {
            ssa,
            ty: MlirTy::Scalar,
            elem: ElemKind::Real,
        }
    }

    /// `%N = stablehlo.and %a, %b : tensor<i1>` — boolean conjunction of two
    /// `i1` predicates (the rejection test's `v > 0 && log(u) < ...`). Both
    /// operands are [`Emitter::compare`]-shaped `i1`s; rendered via
    /// [`render_i1`], like `compare`/`select`.
    pub fn and(&mut self, a: &Value, b: &Value) -> Value {
        let (a, b) = self.broadcast_pair(a, b);
        if a.elem == ElemKind::Bool
            && b.elem == ElemKind::Bool
            && let Some(value) = self.fold_binary("stablehlo.and", &a, &b)
        {
            return value;
        }
        let ssa = self.fresh();
        let ty = render_i1(&a.ty);
        self.push(&format!(
            "{ssa} = stablehlo.and {}, {} : {ty}",
            a.ssa, b.ssa
        ));
        self.remember_axes(&ssa, self.axes_of(&a));
        if a.elem == ElemKind::Bool && b.elem == ElemKind::Bool {
            self.remember_pointwise(
                &ssa,
                &a,
                Pointwise::Binary("stablehlo.and".to_owned(), a.clone(), b.clone()),
            );
        }
        Value {
            ssa,
            ty: a.ty.clone(),
            elem: ElemKind::Bool,
        }
    }

    /// `%N = stablehlo.or %a, %b : tensor<i1>` — boolean disjunction of two
    /// `i1` predicates. Added for the batched (Tier-2 fan-out) rejection loop's
    /// per-lane `accepted := accepted || accept_this` carry (a lane latches
    /// once it first accepts). Same [`render_i1`] shape-rendering as
    /// [`Emitter::and`]; both operands share `a`'s shape (`tensor<i1>` scalar
    /// or `tensor<Nxi1>` batch).
    pub fn or(&mut self, a: &Value, b: &Value) -> Value {
        let (a, b) = self.broadcast_pair(a, b);
        if a.elem == ElemKind::Bool
            && b.elem == ElemKind::Bool
            && let Some(value) = self.fold_binary("stablehlo.or", &a, &b)
        {
            return value;
        }
        let ssa = self.fresh();
        let ty = render_i1(&a.ty);
        self.push(&format!("{ssa} = stablehlo.or {}, {} : {ty}", a.ssa, b.ssa));
        self.remember_axes(&ssa, self.axes_of(&a));
        if a.elem == ElemKind::Bool && b.elem == ElemKind::Bool {
            self.remember_pointwise(
                &ssa,
                &a,
                Pointwise::Binary("stablehlo.or".to_owned(), a.clone(), b.clone()),
            );
        }
        Value {
            ssa,
            ty: a.ty.clone(),
            elem: ElemKind::Bool,
        }
    }

    /// `%N = stablehlo.xor %a, %b : tensor<i1>` — spec §07 `lxor`, exclusive
    /// disjunction of two `i1` predicates. Same [`render_i1`] shape-rendering
    /// as [`Emitter::and`]/[`Emitter::or`]; parser-validated (and compiled)
    /// against `iree-base-compiler` 3.11.
    pub fn xor(&mut self, a: &Value, b: &Value) -> Value {
        let (a, b) = self.broadcast_pair(a, b);
        if a.elem == ElemKind::Bool
            && b.elem == ElemKind::Bool
            && let Some(value) = self.fold_binary("stablehlo.xor", &a, &b)
        {
            return value;
        }
        let ssa = self.fresh();
        let ty = render_i1(&a.ty);
        self.push(&format!(
            "{ssa} = stablehlo.xor {}, {} : {ty}",
            a.ssa, b.ssa
        ));
        self.remember_axes(&ssa, self.axes_of(&a));
        if a.elem == ElemKind::Bool && b.elem == ElemKind::Bool {
            self.remember_pointwise(
                &ssa,
                &a,
                Pointwise::Binary("stablehlo.xor".to_owned(), a.clone(), b.clone()),
            );
        }
        Value {
            ssa,
            ty: a.ty.clone(),
            elem: ElemKind::Bool,
        }
    }

    /// `%N = stablehlo.not %a : tensor<i1>` — boolean negation of an `i1`
    /// predicate (the loop condition's `!accepted`). Rendered via
    /// [`render_i1`], like [`Emitter::and`].
    pub fn not(&mut self, a: &Value) -> Value {
        if a.elem == ElemKind::Bool
            && let Some(value) = self.fold_unary("stablehlo.not", a)
        {
            return value;
        }
        let ssa = self.fresh();
        let ty = render_i1(&a.ty);
        self.push(&format!("{ssa} = stablehlo.not {} : {ty}", a.ssa));
        self.remember_axes(&ssa, self.axes_of(a));
        if a.elem == ElemKind::Bool {
            self.remember_pointwise(
                &ssa,
                a,
                Pointwise::Unary("stablehlo.not".to_owned(), a.clone()),
            );
        }
        Value {
            ssa,
            ty: a.ty.clone(),
            elem: ElemKind::Bool,
        }
    }

    /// `%N = stablehlo.constant dense<{b}> : tensor<Nxi1>` — a rank-1 boolean
    /// (splat) constant, the batched (Tier-2 fan-out) rejection loop's initial
    /// per-lane `accepted` flags (all `false`). The `[n]` analogue of
    /// [`Emitter::bool_const`]: same dtype-independent raw-text reasoning (`i1`
    /// is never this emitter's float dtype), but its `ty` carries the `[n]`
    /// shape so the loop's [`Emitter::and`]/[`Emitter::or`]/[`Emitter::not`]
    /// render `tensor<Nxi1>`.
    pub fn bool_batch_const(&mut self, n: u64, b: bool) -> Value {
        let ty = MlirTy::Ranked(vec![Some(n)]);
        let ty_text = render_i1(&ty);
        let ssa = self.fresh();
        self.push(&format!(
            "{ssa} = stablehlo.constant dense<{b}> : {ty_text}"
        ));
        Value {
            ssa,
            ty,
            elem: ElemKind::Real,
        }
    }

    /// Reduce a rank-1 `[n]` boolean (`i1`) tensor to a scalar `i1` via
    /// `stablehlo.reduce` with a `stablehlo.and` combine and a `true` identity
    /// — the "all lanes accepted" test the batched (Tier-2 fan-out) rejection
    /// loop's condition needs (`!all(accepted)`; `stablehlo` has no scalar
    /// boolean all-reduce op). Mirrors [`Emitter::reduce_axis`]'s pretty
    /// `stablehlo.reduce(... init: ...) applies ... across dimensions = [0]`
    /// form, but over `i1` (rendered via [`render_i1`], since [`MlirTy`] carries
    /// no boolean element type — see [`Emitter::and`]) rather than the float
    /// dtype. Returns a `Scalar`-shaped `i1` value of [`ElemKind::Bool`]; panics
    /// on a non-rank-1 operand (an internal invariant violation, mirroring the
    /// other shape-typed helpers).
    pub fn reduce_all(&mut self, a: &Value) -> Value {
        // The result is an `i1` truth value, so it carries the boolean kind. Its
        // consumers ([`Emitter::not`], [`Emitter::and`], [`Emitter::or`],
        // [`Emitter::select`]) render `i1` from the shape either way.
        self.reduce_boolean("stablehlo.and", "true", a)
    }

    /// Reduce every cell axis of a boolean (`i1`) tensor with
    /// `combine_op` and `identity_lit` — spec §07 "Boolean reductions" `lany`
    /// (`stablehlo.or` / `false`) and `lall` (`stablehlo.and` / `true`).
    ///
    /// A GENUINE boolean reduction, and the reason it does not route through
    /// [`Emitter::reduce_axis`]: that method PROMOTES an `i1` operand to `Int`
    /// first, because on `i1` `stablehlo.add` is a wrapping 1-bit add (parity) and
    /// `stablehlo.multiply` a conjunction, so §07's `sum` and `prod` cannot be
    /// computed there. `lany`/`lall` are the opposite case — §07 defines them AS
    /// the disjunction and the conjunction, `booleans` is closed under both, and
    /// §03 "Bool"'s promotion sentence covers "arithmetic contexts", which a truth
    /// value is not. So `i1` is the correct width and promoting would be the bug.
    ///
    /// The result carries [`ElemKind::Bool`], so [`Emitter::finish`] renders the
    /// module's return type `tensor<i1>` — agreeing with the `Scalar(Boolean)`
    /// `infer` types the call. Rank-agnostic: §07's domain is "boolean arrays", and
    /// each cell axis is reduced in turn like [`Emitter::reduce_full`], keeping
    /// callable batch axes intact. Internal rejection flags have no such prefix.
    pub(crate) fn reduce_boolean(
        &mut self,
        combine_op: &str,
        identity_lit: &str,
        a: &Value,
    ) -> Value {
        let rank = match &a.ty {
            MlirTy::Ranked(dims) => dims.len(),
            other => panic!("reduce_boolean expects a ranked operand, got {other:?}"),
        };
        let scalar_i1 = render_i1(&MlirTy::Scalar);
        let mut cur = Value {
            ssa: a.ssa.clone(),
            ty: a.ty.clone(),
            elem: ElemKind::Bool,
        };
        let batch = self.batch_rank(a);
        for _ in batch..rank {
            let operand_ty = render_i1(&cur.ty);
            let mut dims = match &cur.ty {
                MlirTy::Ranked(dims) => dims.clone(),
                other => panic!("reduce_boolean lost its shape: {other:?}"),
            };
            dims.remove(batch);
            let result_ty = if dims.is_empty() {
                MlirTy::Scalar
            } else {
                MlirTy::Ranked(dims)
            };
            let result_ty_text = render_i1(&result_ty);
            let cell_rank = shape(&result_ty).len() - batch;
            let axes = Axes {
                batch,
                layers: if cell_rank == 0 {
                    vec![]
                } else {
                    vec![cell_rank]
                },
            };
            if let Some(out) = self.fold_reduce_axis(
                combine_op,
                identity_lit,
                &cur,
                batch,
                result_ty.clone(),
                axes.clone(),
            ) {
                cur = out;
                continue;
            }
            let init_ssa = self.pure(format!(
                "stablehlo.constant dense<{identity_lit}> : {scalar_i1}"
            ));
            let ssa = self.pure_axes(format!(
                "stablehlo.reduce({} init: {init_ssa}) applies {combine_op} across dimensions = [{batch}] : ({operand_ty}, {scalar_i1}) -> {result_ty_text}",
                cur.ssa
            ),
                axes,
            );
            let out = Value {
                ssa: ssa.clone(),
                ty: result_ty,
                elem: ElemKind::Bool,
            };
            self.remember_pointwise(
                &ssa,
                &out,
                Pointwise::Reduce(cur, batch, combine_op.to_owned(), identity_lit.to_owned()),
            );
            cur = out;
        }
        cur
    }

    /// A prefix scan whose combine is `maximum` or `minimum` — spec §07
    /// "Cumulative operations" `cummax`/`cummin`, one
    /// [`Emitter::prefix_scan`] over the window this method seeds.
    ///
    /// The seed is the combine's IDENTITY, so the `n - 1` padded positions in
    /// window `i` contribute nothing and `result[i]` is the extremum of
    /// `a[0..=i]` alone — the first element falls out of the window shape, with no
    /// first-element special case. Verified by execution rather than argued:
    /// `cummax([3, 1, 7, 5])` is `[3, 3, 7, 7]` and `cummax([-3, -7, -1, -5])` is
    /// `[-3, -3, -1, -1]`, so the `-inf` pad never surfaces, and
    /// `cummax([NaN, 1, 2, 3])` is `[NaN, NaN, NaN, NaN]` — `stablehlo.maximum`
    /// PROPAGATES NaN, which `maximum(-inf, NaN)` returning NaN is what makes the
    /// pad invisible there too. (`accumulate(max, ·)` in Julia agrees on all
    /// three, including mid-input NaN: `cummax([1, NaN, 2])` is `[1, NaN, NaN]`.)
    ///
    /// The `Real` identities are the very literals
    /// [`Emitter::reduce_trailing_axes`]'s `Max`/`Min` arms use, so the reduce and
    /// the scan cannot disagree about what `-inf` is spelled as. `Int` gets the
    /// type's extreme value instead: over the integers `maximum` has no ±inf, and
    /// `infer`'s `SameAsArg(0)` row types `cummax` of an integer vector an INTEGER
    /// vector, so widening to reals would make the emitted return type disagree
    /// with the inferred one.
    ///
    /// A `Bool` operand REFUSES. §03's `booleans ⊂ integers ⊂ reals` puts it in
    /// §07's "real vectors", and `max`/`min` over booleans are exactly `lor`/`land`
    /// — but IREE 3.11 cannot compile ANY `i1` `reduce_window` region: the combine
    /// fails to legalize with "'arith.ori' op requires the same type for all
    /// operands and results" (probed at `stablehlo.or`, `stablehlo.and` and
    /// `stablehlo.maximum` alike). Promoting to `Int` instead would contradict the
    /// inferred boolean result type, which is the disagreement
    /// `infer::ops::refuse_nonscalar_operand` exists to prevent, so this refuses
    /// and says why.
    pub(crate) fn prefix_scan_extremum(
        &mut self,
        id: NodeId,
        kind: AxisReduce,
        a: &Value,
    ) -> Result<Value, EmitError> {
        let (op, identity) = match (kind, a.elem, self.dtype) {
            (AxisReduce::Max, ElemKind::Real, _) => {
                ("stablehlo.maximum", reduce_max_identity(self.dtype))
            }
            (AxisReduce::Min, ElemKind::Real, _) => {
                ("stablehlo.minimum", pos_inf_literal(self.dtype))
            }
            (AxisReduce::Max, ElemKind::Int, Dtype::F32) => ("stablehlo.maximum", "-2147483648"),
            (AxisReduce::Max, ElemKind::Int, Dtype::F64) => {
                ("stablehlo.maximum", "-9223372036854775808")
            }
            (AxisReduce::Min, ElemKind::Int, Dtype::F32) => ("stablehlo.minimum", "2147483647"),
            (AxisReduce::Min, ElemKind::Int, Dtype::F64) => {
                ("stablehlo.minimum", "9223372036854775807")
            }
            (kind, elem, _) => {
                return Err(EmitError::at(
                    id,
                    format!(
                        "the {} scan has no {elem:?} form here: IREE 3.11 cannot compile an `i1` \
                         `stablehlo.reduce_window` region at all (the combine fails to legalize, \
                         \"'arith.ori' op requires the same type for all operands and results\"), \
                         and promoting a boolean operand would contradict the boolean result type \
                         `infer` gives the call. Convert to integers or reals first",
                        kind.spec_name()
                    ),
                ));
            }
        };
        Ok(self.prefix_scan(op, identity, a))
    }

    /// Extract element `index` (a runtime `i32` scalar — see
    /// [`Emitter::int_const`]) of the rank-1 tensor `operand` as a `Scalar`,
    /// via `stablehlo.dynamic_slice` + [`Emitter::reshape`] — the
    /// runtime-index analogue of the static-index slice+reshape idiom
    /// [`Emitter::slice`]/`registry::slice_indexed_prob` use.
    /// `stablehlo.dynamic_slice` clamps its start index into
    /// `[0, len - size]`, so an index at (or past) the batch length is safe —
    /// the rejection loop's counter never exceeds its bound while the loop
    /// runs, and even a clamped out-of-range read only re-reads the last batch
    /// element (never out-of-bounds memory). Panics on a non-rank-1 operand
    /// (an internal invariant violation, mirroring [`Emitter::diag`]/
    /// [`Emitter::matvec`]).
    pub fn dynamic_slice_scalar(&mut self, operand: &Value, index: &Value) -> Value {
        match &operand.ty {
            MlirTy::Ranked(dims) if dims.len() == 1 => {}
            other => panic!("dynamic_slice_scalar expects a rank-1 operand, got {other:?}"),
        }
        let operand_ty = operand.ty.render(self.dtype, operand.elem);
        let slice_ty = MlirTy::Ranked(vec![Some(1)]);
        let slice_ty_text = slice_ty.render(self.dtype, ElemKind::Real);
        let ssa = self.fresh();
        self.push(&format!(
            "{ssa} = stablehlo.dynamic_slice {}, {}, sizes = [1] : ({operand_ty}, tensor<i32>) -> {slice_ty_text}",
            operand.ssa, index.ssa
        ));
        let sliced = Value {
            ssa,
            ty: slice_ty,
            elem: ElemKind::Real,
        };
        self.reshape(&sliced, MlirTy::Scalar)
    }

    /// Extract row `index` (a runtime `i32` scalar — see [`Emitter::int_const`])
    /// of a rank-2 `[m, n]` tensor `operand` as a rank-1 `[n]` vector, via
    /// `stablehlo.dynamic_slice` (`sizes = [1, n]`, a zero start on the trailing
    /// axis) + [`Emitter::reshape`] dropping the length-1 leading axis. The
    /// rank-2 analogue of [`Emitter::dynamic_slice_scalar`]: a batched (Tier-2
    /// fan-out) rejection loop reads its `[MAXITER, n]` pre-drawn candidate
    /// batch one `[n]` row per iteration this way (drawing the whole batch
    /// OUTSIDE the loop keeps the key advance fixed and the draw reproducible).
    /// Like `dynamic_slice`, the leading start index is clamped into range, so a
    /// counter at/past `MAXITER` only re-reads the last row (never out of
    /// bounds). Panics on a non-rank-2 (or dynamic-trailing-dim) operand — an
    /// internal invariant violation, mirroring [`Emitter::dynamic_slice_scalar`].
    pub fn dynamic_slice_row(&mut self, operand: &Value, index: &Value) -> Value {
        let n = match &operand.ty {
            MlirTy::Ranked(dims) if dims.len() == 2 => dims[1]
                .expect("dynamic_slice_row: trailing dim must be static (no dynamic ui32 form)"),
            other => panic!("dynamic_slice_row expects a rank-2 operand, got {other:?}"),
        };
        let operand_ty = operand.ty.render(self.dtype, operand.elem);
        let zero_i = self.int_const(0);
        let slice_ty = MlirTy::Ranked(vec![Some(1), Some(n)]);
        let slice_ty_text = slice_ty.render(self.dtype, ElemKind::Real);
        let ssa = self.fresh();
        self.push(&format!(
            "{ssa} = stablehlo.dynamic_slice {}, {}, {}, sizes = [1, {n}] : ({operand_ty}, tensor<i32>, tensor<i32>) -> {slice_ty_text}",
            operand.ssa, index.ssa, zero_i.ssa
        ));
        let sliced = Value {
            ssa,
            ty: slice_ty,
            elem: ElemKind::Real,
        };
        self.reshape(&sliced, MlirTy::Ranked(vec![Some(n)]))
    }

    /// Emit a `stablehlo.while` carrying the [`Value`]s `inits` (one per
    /// carried variable), with `carried_tys[k]` the rendered MLIR type text of
    /// `inits[k]`. The types are passed explicitly because the loop counter's
    /// `tensor<i32>` and the accept-flag's `tensor<i1>` are types [`MlirTy`]
    /// cannot express (see [`Emitter::int_const`]/[`Emitter::bool_const`]).
    ///
    /// `cond` builds the loop-condition `i1` predicate from the carried
    /// variables (passed as the regions' block arguments); `body` builds the
    /// next carried-variable values (one per `inits` entry, same order). Both
    /// closures may reference values defined BEFORE the loop —
    /// `stablehlo.while` regions are not isolated-from-above — which is
    /// exactly how the rejection samplers read their pre-drawn candidate
    /// batches inside the loop body without redrawing (an in-loop
    /// [`Emitter::rng`] could repeat values in this XLA-seeded vertical; see
    /// the registry's `draw_gamma` doc comment).
    ///
    /// Returns the loop's results (`%r#0`, `%r#1`, …), each typed from its
    /// `inits` entry. The two region bodies are emitted into a scratch buffer
    /// (via `std::mem::take`/`replace` on `self.body`) so their op lines land
    /// inside the `cond {…}`/`do {…}` blocks rather than the enclosing
    /// function body; the shared `fresh()` counter keeps every SSA name
    /// globally unique across the swap. Parser-validated (the header's
    /// `%r:N = stablehlo.while(%arg = %init, …) : tys` form, the `cond`/`do`
    /// region keywords, region-captured outer operands, and the `%r#k`
    /// multi-result projection) against the real StableHLO parser, jax 0.10.2.
    pub fn while_loop(
        &mut self,
        inits: &[Value],
        carried_tys: &[String],
        cond: impl FnOnce(&mut Self, &[Value]) -> Value,
        body: impl FnOnce(&mut Self, &[Value]) -> Vec<Value>,
    ) -> Vec<Value> {
        self.try_while_loop(inits, carried_tys, cond, |e, args| Ok(body(e, args)))
            .expect("infallible loop body")
    }

    fn try_while_loop(
        &mut self,
        inits: &[Value],
        carried_tys: &[String],
        cond: impl FnOnce(&mut Self, &[Value]) -> Value,
        body: impl FnOnce(&mut Self, &[Value]) -> Result<Vec<Value>, EmitError>,
    ) -> Result<Vec<Value>, EmitError> {
        let typed = |names: &[String]| {
            names
                .iter()
                .zip(inits)
                .map(|(ssa, init)| Value {
                    ssa: ssa.clone(),
                    ty: init.ty.clone(),
                    elem: init.elem,
                })
                .collect::<Vec<_>>()
        };
        let names = inits.iter().map(|v| v.ssa.clone()).collect::<Vec<_>>();
        self.try_while_ssa(
            &names,
            carried_tys,
            |e, args| cond(e, &typed(args)).ssa,
            |e, args| body(e, &typed(args)).map(|next| next.into_iter().map(|v| v.ssa).collect()),
        )
        .map(|names| typed(&names))
    }

    // The region writer also supports compiler counters whose type is independent
    // of query precision. Such counters never need a public Value element kind.
    fn try_while_ssa(
        &mut self,
        inits: &[String],
        carried_tys: &[String],
        cond: impl FnOnce(&mut Self, &[String]) -> String,
        body: impl FnOnce(&mut Self, &[String]) -> Result<Vec<String>, EmitError>,
    ) -> Result<Vec<String>, EmitError> {
        assert_eq!(
            inits.len(),
            carried_tys.len(),
            "while_loop: inits/carried_tys length mismatch"
        );
        assert!(
            !inits.is_empty(),
            "while_loop: expected at least one carried variable"
        );

        // Region block-argument names (the iterArgs), shared by cond and body.
        let mut arg_names: Vec<String> = inits.iter().map(|_| self.fresh()).collect();
        // The multi-result group name (%r:N -> %r#0, %r#1, ...).
        let result_name = self.fresh();

        // cond region, captured into its own buffer.
        let saved = std::mem::take(&mut self.body);
        let saved_pure_ops = std::mem::take(&mut self.pure_ops);
        let saved_expanded = std::mem::take(&mut self.expanded);
        let incoming_status = self.runtime_status.take();
        let incoming_unmapped = std::mem::take(&mut self.runtime_unmapped_check);
        self.region_depth += 1;
        let pred = cond(&mut *self, &arg_names);
        self.region_depth -= 1;
        let condition_status = self.runtime_status.take();
        let cond_body = std::mem::replace(&mut self.body, saved);
        self.pure_ops = saved_pure_ops;
        self.expanded = saved_expanded;
        if condition_status.is_some() {
            self.runtime_status = incoming_status;
            self.runtime_unmapped_check = incoming_unmapped;
            return Err(EmitError::whole(
                "runtime checks in a while condition are not supported",
            ));
        }

        // do region, captured into its own buffer.
        let saved = std::mem::take(&mut self.body);
        let saved_pure_ops = std::mem::take(&mut self.pure_ops);
        let saved_expanded = std::mem::take(&mut self.expanded);
        self.region_depth += 1;
        let next = body(&mut *self, &arg_names);
        self.region_depth -= 1;
        let body_status = self.runtime_status.take();
        let body_unmapped = std::mem::take(&mut self.runtime_unmapped_check);
        let mut do_body = std::mem::replace(&mut self.body, saved);
        let body_ops = std::mem::replace(&mut self.pure_ops, saved_pure_ops);
        self.expanded = saved_expanded;
        self.runtime_status = incoming_status.clone();
        self.runtime_unmapped_check = incoming_unmapped;
        let mut next = next?;
        if body_unmapped {
            return Err(EmitError::whole(
                "runtime checks in a flattened host batch loop are not supported",
            ));
        }
        assert_eq!(
            next.len(),
            inits.len(),
            "while_loop: body must return one value per carried variable"
        );

        let mut loop_inits = inits.to_vec();
        let mut loop_tys = carried_tys.to_vec();
        if let Some(body_status) = body_status {
            let status_ty = match &incoming_status {
                Some(old)
                    if old.ty != MlirTy::Scalar
                        && body_status.ty != MlirTy::Scalar
                        && old.ty != body_status.ty =>
                {
                    return Err(EmitError::whole(
                        "runtime status shapes differ across a while loop",
                    ));
                }
                Some(old) if old.ty != MlirTy::Scalar => old.ty.clone(),
                _ => body_status.ty.clone(),
            };
            if shape(&status_ty).iter().any(Option::is_none) {
                return Err(EmitError::whole(
                    "runtime status in a while loop requires static batch dimensions",
                ));
            }
            let initial = incoming_status.unwrap_or_else(|| self.int_value_const(0));
            let initial = if initial.ty == status_ty {
                initial
            } else {
                self.broadcast_scalar(&initial, &status_ty)
            };
            let status_arg = self.fresh();
            let status_axes = if body_status.ty == status_ty {
                self.axes_of(&body_status)
            } else {
                self.axes_of(&initial)
            };
            self.remember_axes(&status_arg, status_axes);
            let carried = Value {
                ssa: status_arg.clone(),
                ty: status_ty.clone(),
                elem: ElemKind::Int,
            };
            let saved = std::mem::replace(&mut self.body, do_body);
            let saved_pure_ops = std::mem::take(&mut self.pure_ops);
            let saved_expanded = std::mem::take(&mut self.expanded);
            let merged = self.merge_runtime_status(&carried, &body_status);
            do_body = std::mem::replace(&mut self.body, saved);
            self.pure_ops = saved_pure_ops;
            self.expanded = saved_expanded;
            arg_names.push(status_arg);
            loop_inits.push(initial.ssa);
            loop_tys.push(status_ty.render(self.dtype, ElemKind::Int));
            next.push(merged.ssa);
            self.runtime_status = Some(Value {
                ssa: format!("{result_name}#{}", inits.len()),
                ty: status_ty,
                elem: ElemKind::Int,
            });
            self.remember_axes(
                &format!("{result_name}#{}", inits.len()),
                self.axes_of(&carried),
            );
        }
        let arity = loop_inits.len();
        let bindings = arg_names
            .iter()
            .zip(&loop_inits)
            .map(|(n, init)| format!("{n} = {init}"))
            .collect::<Vec<_>>()
            .join(", ");
        let tys = loop_tys.join(", ");

        let mut text = String::new();
        text.push_str(&format!(
            "{result_name}:{arity} = stablehlo.while({bindings}) : {tys}\n"
        ));
        text.push_str("cond {\n");
        for line in cond_body.lines() {
            text.push_str("  ");
            text.push_str(line);
            text.push('\n');
        }
        text.push_str(&format!("  stablehlo.return {pred} : tensor<i1>\n"));
        text.push_str("} do {\n");
        for line in Self::live_region(&do_body, body_ops.values(), next.iter()) {
            text.push_str("  ");
            text.push_str(line);
            text.push('\n');
        }
        let ret_ssas = next.join(", ");
        text.push_str(&format!("  stablehlo.return {ret_ssas} : {tys}\n"));
        text.push('}');
        self.push(&text);

        Ok((0..inits.len())
            .map(|k| format!("{result_name}#{k}"))
            .collect())
    }

    /// If `args` is `get0`/`get`'s `[container, index]` pair and `container`
    /// resolves (see [`Emitter::resolves_to_builtin_sample`]) to a
    /// `builtin_sample(...)` call, return the requested slot's ZERO-based
    /// index: `0` is the drawn-value slot — exactly what
    /// [`crate::registry::lower_sample`]'s dispatch already computes for the
    /// `builtin_sample` node itself, so `lower_node_uncached` reads it
    /// straight through rather than trying to tensor-slice a sampled
    /// `(value, new_rngstate)` pair, which has no rank-1-tensor form. `1` is
    /// the advanced rng-state slot, which has no tensor form at all in this
    /// vertical (see [`Emitter::rng`]'s doc comment). `base` distinguishes
    /// `get0` (0-based) from `get` (1-based), mirroring
    /// `ops::lower_builtin`'s own dispatch. `None` when `container` is not a
    /// sampled-tuple projection at all — the caller falls back to
    /// `ops::lower_builtin`'s ordinary rank-1-tensor `get`/`get0`.
    fn sample_tuple_slot(&self, args: &[NodeId], base: i64) -> Option<i64> {
        let [container, index] = <[NodeId; 2]>::try_from(args).ok()?;
        if !self.resolves_to_builtin_sample(container) {
            return None;
        }
        match self.m.node(index) {
            Node::Lit(Scalar::Int(i)) => i.checked_sub(base),
            _ => None,
        }
    }

    /// If `args` is `get`/`get0`'s `[container, index]` pair and `container`
    /// resolves through refs and nested projections to a
    /// literal `tuple(...)` call with a literal-integer `index`, return the
    /// projected element's [`NodeId`]. The determiniser builds a
    /// `tuple(value, advanced_rng)` for a DESTRUCTURED `rand` (spec §07's full
    /// `(value, new_rstate)` contract) and then projects it with the parser's
    /// 1-based `get(_, 1)`/`get(_, 2)` (or a user's 0-based `get0`); this lets
    /// [`Emitter::lower_node`] follow that projection straight to the element
    /// (itself a `get0(builtin_sample, j)`), so a chained `rand` resolves
    /// value/advanced-key through the tuple without a tensor `get`. `None`
    /// when `container` is not a tuple literal (the caller then tries
    /// [`Emitter::sample_tuple_slot`], else the ordinary tensor `get`).
    fn tuple_projection(&self, args: &[NodeId], base: i64) -> Option<NodeId> {
        self.tuple_projection_at(args, base, 0)
    }

    fn tuple_projection_at(&self, args: &[NodeId], base: i64, depth: usize) -> Option<NodeId> {
        let [container, index] = <[NodeId; 2]>::try_from(args).ok()?;
        let resolved = if matches!(self.type_of(container), Some(Type::Tuple(_))) {
            self.resolve_tuple_projections_at(container, depth + 1)
        } else {
            self.resolve_ref_one(container)
        };
        if self.memo.contains_key(&resolved) || self.tuple_input(resolved).is_some() {
            return None;
        }
        let elems = match self.m.node(resolved) {
            Node::Call(c) => match c.head {
                CallHead::Builtin(sym) if self.m.resolve(sym) == "tuple" => &c.args,
                _ => return None,
            },
            _ => return None,
        };
        let selector = match self.m.node(index) {
            Node::Lit(Scalar::Int(i)) => *i,
            _ => return None,
        };
        let idx = usize::try_from(selector.checked_sub(base)?).ok()?;
        elems.get(idx).copied()
    }

    /// Resolve refs and literal tuple projections before inspecting a record.
    /// Destructured `rand` values reach their record through `get(tuple, 1)`;
    /// lowering that projection as a tensor would lose the record's fields.
    pub(crate) fn resolve_tuple_projections(&self, id: NodeId) -> NodeId {
        self.resolve_tuple_projections_at(id, 0)
    }

    fn resolve_tuple_projections_at(&self, mut id: NodeId, depth: usize) -> NodeId {
        if depth >= flatppl_core::DEFAULT_MAX_DEPTH {
            return id;
        }
        let mut seen = HashSet::new();
        while seen.insert(id) && !self.memo.contains_key(&id) && self.tuple_input(id).is_none() {
            let resolved = self.resolve_ref_one(id);
            if resolved != id {
                id = resolved;
                continue;
            }
            let Node::Call(call) = self.m.node(id) else {
                break;
            };
            let base = match call.head {
                CallHead::Builtin(sym) if self.m.resolve(sym) == "get" => 1,
                CallHead::Builtin(sym) if self.m.resolve(sym) == "get0" => 0,
                _ => break,
            };
            let Some(projected) = self.tuple_projection_at(&call.args, base, depth) else {
                break;
            };
            id = projected;
        }
        id
    }

    /// Record `value` as the `func.func` argument holding column/field `name` of
    /// the aggregate ABI input `container` — the per-column destructuring
    /// `crate::modes::bind_input` performs for a table/record input. The
    /// aggregate node itself is never bound in the memo (it has no monolithic
    /// tensor form), so a field access reads this side table
    /// ([`Emitter::lower_field`]).
    pub fn bind_column(&mut self, container: NodeId, name: String, value: Value) {
        self.bind_field(container, name, Lowered::Tensor(value));
    }

    /// [`Emitter::bind_column`] for a field that may itself be a record.
    pub fn bind_field(&mut self, container: NodeId, name: String, value: Lowered) {
        let container = self.column_container(container);
        self.columns.insert((container, name), value);
    }

    pub(crate) fn bind_tuple_input(&mut self, rhs: NodeId, value: BoundTuple) {
        self.tuple_inputs.insert(rhs, value);
    }

    pub(crate) fn tuple_input(&self, mut node: NodeId) -> Option<&BoundTuple> {
        if self.tuple_inputs.is_empty() {
            return None;
        }
        let mut path = Vec::new();
        loop {
            let resolved = self.resolve_ref_one(node);
            if let Some(input) = self.tuple_inputs.get(&resolved) {
                return path.into_iter().rev().try_fold(input, |part, index| {
                    let BoundTuple::Items(items) = part else {
                        return None;
                    };
                    items.get(index)
                });
            }
            let Node::Call(call) = self.m.node(resolved) else {
                return None;
            };
            let base = match call.head {
                CallHead::Builtin(head) if self.m.resolve(head) == "get" => 1,
                CallHead::Builtin(head) if self.m.resolve(head) == "get0" => 0,
                _ => return None,
            };
            let &[container, selector] = call.args.as_ref() else {
                return None;
            };
            if !matches!(self.type_of(container), Some(Type::Tuple(_))) {
                return None;
            }
            let Node::Lit(Scalar::Int(index)) = self.m.node(selector) else {
                return None;
            };
            path.push(usize::try_from(index.checked_sub(base)?).ok()?);
            node = container;
        }
    }

    /// Resolve `id` through at most one level of `(%ref self x)` indirection
    /// (mirroring [`Emitter::lower_ref`]'s `SelfMod` case, and the
    /// determinizer's own `resolve_ref_one`: a shared latent's
    /// `builtin_sample` is bound to a name by
    /// `flatppl_determinizer::sample::lower_shared_record_sample`, an inline
    /// single draw's is not, via that module's `build_sample_term`) — a
    /// narrow accessor shared by [`Emitter::resolves_to_builtin_sample`]
    /// (below) and `crate::registry`'s matrix-distribution builders (Task
    /// 13), which need it to read a FIXED-phase kwarg field (e.g. `LKJ`'s
    /// `n`) down to its literal value: a fixed-phase binding's *use site* is
    /// exactly this one-level `(%ref self n)` indirection to the literal
    /// `(%bind n 3)`, never the literal inlined directly at the call site
    /// (spec §04's phase system). Returns `id` unchanged when it is not this
    /// shape (already a literal, a `Local`/`Module` ref, or any other node).
    ///
    /// One hop suffices because every entry point first points alias and
    /// literal references at the end of their chain
    /// (`flatppl_determinizer::resolve_alias_chains`). A promoted `inputs`
    /// binding keeps its references, so the hop stops at its right-hand side.
    pub(crate) fn resolve_ref_one(&self, id: NodeId) -> NodeId {
        match self.m.node(id) {
            Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) => self
                .m
                .binding_by_name(*name)
                .map(|bid| self.m.binding(bid).rhs)
                .unwrap_or(id),
            _ => id,
        }
    }

    /// Read the source expression only when neither it nor its reference already
    /// has a value, including a promoted input or a mapped callback argument.
    pub(crate) fn unbound_node(&self, id: NodeId) -> Option<&'m Node> {
        let rhs = self.resolve_ref_one(id);
        (!self.memo.contains_key(&id) && !self.memo.contains_key(&rhs)).then(|| self.m.node(rhs))
    }

    /// The key [`Emitter::bind_column`] and [`Emitter::column_arg`] share: the
    /// end of `id`'s ref chain. A promoted input keeps its references, so an
    /// aliased one (`inputs = (D)`, `D = data`) still reads through `D`.
    fn column_container(&self, mut id: NodeId) -> NodeId {
        for _ in 0..self.m.binding_count() {
            let next = self.resolve_ref_one(id);
            if next == id {
                break;
            }
            id = next;
        }
        id
    }

    /// Whether `id` — resolved via [`Emitter::resolve_ref_one`] — is a
    /// `builtin_sample(...)` call.
    fn resolves_to_builtin_sample(&self, id: NodeId) -> bool {
        let resolved = self.resolve_ref_one(id);
        matches!(
            self.m.node(resolved),
            Node::Call(c) if matches!(
                c.head,
                CallHead::Builtin(sym) if self.m.resolve(sym) == "builtin_sample"
            )
        )
    }

    // ---- node dispatch (Task 4) ---------------------------------------------

    /// Pre-bind `id` to `value` in the memo map, without emitting any op.
    /// Used by the mode builder (Task 5+) to seed a model input's `NodeId`
    /// with its already-allocated `%argN` value before the body graph that
    /// references it is walked — [`Emitter::lower_node`]'s `Ref{Local, ..}`
    /// case (a `%local` function/kernel argument) refuses precisely because
    /// it expects the caller to have done this first, rather than guessing an
    /// argument's `Value` itself.
    pub fn bind(&mut self, id: NodeId, value: Value) {
        self.bound.insert(id);
        self.memo.insert(id, value);
    }

    /// Follow aliases only as far as the first supplied value.
    pub(crate) fn definition(&self, mut id: NodeId) -> Option<&'m Node> {
        for _ in 0..=self.m.binding_count() {
            if self.bound.contains(&id) {
                return None;
            }
            let rhs = self.resolve_ref_one(id);
            if rhs == id {
                return Some(self.m.node(id));
            }
            id = rhs;
        }
        None
    }

    /// Read a node from the underlying module. A narrow accessor for
    /// `crate::ops::lower_builtin` (a sibling module, so it cannot reach the
    /// private `m` field directly) to inspect a call's structure — e.g. a
    /// `get`/`get0` selector, which must be a literal, not a general
    /// expression to recursively lower.
    pub(crate) fn node(&self, id: NodeId) -> &Node {
        self.m.node(id)
    }

    /// What the bare value name at `id` denotes (see [`Module::const_ref`]).
    pub(crate) fn const_ref(&self, id: NodeId) -> Option<flatppl_core::ConstRef> {
        self.m.const_ref(id)
    }

    /// The compiled-in standard-module member a callee names (see
    /// [`flatppl_core::graph::callee_member`]).
    pub(crate) fn member(&self, callee: NodeId) -> Option<MemberId> {
        flatppl_core::graph::callee_member(self.m, callee)
    }

    /// The spelling of a bare call head. `None` for a user call.
    pub(crate) fn head_name(&self, head: CallHead) -> Option<&str> {
        head.bare_name(self.m)
    }

    /// Resolve an interned name. A narrow accessor mirroring [`Emitter::node`].
    pub(crate) fn resolve(&self, name: impl flatppl_core::Spelled) -> &str {
        self.m.resolve(name)
    }

    /// A node's inferred FlatPDL `Type`. A narrow accessor mirroring
    /// [`Emitter::node`], for `crate::ops`'s `mul` dispatch, which reads the
    /// operands' ranks to tell a matrix product from an elementwise one WITHOUT
    /// lowering either operand first.
    pub(crate) fn type_of(&self, id: NodeId) -> Option<&Type> {
        self.scoped_types.get(&id).or_else(|| self.m.type_of(id))
    }

    /// Apply the inferred array nesting for an operation that must distinguish
    /// one flat matrix cell from a vector whose elements are vectors.
    pub(crate) fn with_typed_axes(&mut self, id: NodeId, value: Value) -> Value {
        self.typed_axes(id, value)
    }

    /// Resolve a node's statically-known [`ValueSet`] (spec §03), read
    /// straight from the FlatPDL module's `Module::valueset_of` side table.
    /// A narrow accessor mirroring [`Emitter::node`]/[`Emitter::resolve`] —
    /// used by `registry::uniform_logpdf` to inspect a `support` set
    /// expression's closed-form Lebesgue measure (e.g. an `interval(lo,
    /// hi)` call's inferred `ValueSet::Interval(lo, hi)`) without lowering
    /// it as a tensor: a set expression has no tensor form of its own (see
    /// `ops::lower_in`'s identical structural, not-a-tensor treatment of
    /// `in`'s second argument).
    pub(crate) fn valueset_of(&self, id: NodeId) -> Option<&ValueSet> {
        self.m.valueset_of(id)
    }

    /// `id`'s inferred scalar kind (spec §03 boolean/integer/real), via
    /// [`crate::types::mlir_type_of`] — the downstream contract a value-
    /// producing op's result `elem` must satisfy (`crate::ops`'s operand-
    /// coercion arms read this to decide the target kind their operands
    /// convert to). Falls back to [`ElemKind::Real`] when `id` has no
    /// inferred type recorded (a hand-built test `Module` that never called
    /// `set_type` — every such existing test predates per-kind tensors and
    /// is built entirely from `Real` operands, so the fallback reproduces
    /// its prior all-`Real` behaviour exactly) or when the type has no
    /// tensor form at all (e.g. a residual measure-layer type): either way,
    /// a bare bool is not a meaningful signal to propagate as an
    /// [`EmitError`] from a `Result`-less accessor.
    pub(crate) fn node_kind(&self, id: NodeId) -> ElemKind {
        self.node_ty(id).map(|(_, k)| k).unwrap_or(ElemKind::Real)
    }

    /// The full [`crate::types::mlir_type_of`] result for `id`, propagating the
    /// refusal rather than falling back like [`Emitter::node_kind`] — for a
    /// caller that needs the node's inferred SHAPE and has no operand to read
    /// it off instead (`ops::lower_fill`, whose `size` argument is the
    /// determiniser's `lengthof(v)` rather than a literal).
    pub(crate) fn node_ty(&self, id: NodeId) -> Result<(MlirTy, ElemKind), EmitError> {
        let ty = self
            .type_of(id)
            .ok_or_else(|| EmitError::at(id, "node has no inferred type"))?;
        crate::types::mlir_type_of_ty(id, ty, self.dtype)
    }

    /// Lower one FlatPDL node to a [`Value`], memoizing the result so a
    /// shared sub-expression — reached from more than one parent, e.g. a
    /// `Ref`ed top-level binding used twice, or a caller-[`Emitter::bind`]-
    /// bound argument read at several sites — is only ever emitted once:
    /// later calls for the same `id` return the *same* `Value` (same SSA
    /// name) without appending any further op text.
    pub fn lower_node(&mut self, id: NodeId) -> Result<Value, EmitError> {
        if let Some(v) = self.memo.get(&id) {
            return Ok(v.clone());
        }
        let value = if self.building_sample {
            // A parameter may lower independent draws, including a scan that
            // publishes its final key. Keep their recorded keys and values,
            // but restore the enclosing builder's current key and IID shape.
            let key = self.cur_key.take();
            let batch = self.batch_shape.take();
            self.building_sample = false;
            let result = self.lower_node_uncached(id);
            self.building_sample = true;
            self.cur_key = key;
            self.batch_shape = batch;
            result?
        } else {
            self.lower_node_uncached(id)?
        };
        self.memo.insert(id, value.clone());
        Ok(value)
    }

    /// Evaluate a transformed density at safe coordinates and retain its
    /// runtime diagnostics only where the physical chart image is valid.
    pub fn lower_chart_density(
        &mut self,
        id: NodeId,
        bind_score_inputs: impl FnOnce(&mut Self, &Value),
    ) -> Result<Value, EmitError> {
        let id = self.resolve_ref_one(id);
        let Some(call) = flatppl_core::graph::expect_call(self.m, id, BuiltinId::Ifelse) else {
            return self.lower_node(id);
        };
        let &[predicate, score, outside] = call.args.as_ref() else {
            return self.lower_node(id);
        };
        // The score must not reuse an overflowing chart operation from the
        // predicate. Its reverse pass uses the re-bound, finite coordinates.
        let outer = self.memo.clone();
        let valid = self.lower_node(predicate)?;
        let rejected = self.lower_node(outside)?;
        let clear = self.int_value_const(0);
        let prior = self.runtime_status.take();
        self.memo = outer;
        bind_score_inputs(self, &valid);
        let value = self.lower_node(score)?;
        let status = self
            .runtime_status
            .take()
            .map(|s| self.select(&valid, &s, &clear));
        self.runtime_status = match (prior, status) {
            (Some(a), Some(b)) => Some(self.merge_runtime_status(&a, &b)),
            (a, b) => a.or(b),
        };
        Ok(self.select(&valid, &value, &rejected))
    }

    /// Lower a guarded compact likelihood without evaluating its inactive arm.
    /// The ordinary `ifelse` continues to lower eagerly with `stablehlo.select`.
    pub(crate) fn lower_likelihood_choice(
        &mut self,
        id: NodeId,
        predicate: NodeId,
        grouped: NodeId,
        original: NodeId,
    ) -> Option<Result<Value, EmitError>> {
        if !self.m.is_guarded_likelihood(id) {
            return None;
        }
        if !self.sufficient_statistics
            || self.target != crate::Target::Cpu
            || self.host_batch
            || self.region_depth != 0
            || !self.call_frame.is_empty()
        {
            return Some(self.lower_node(original));
        }
        Some(self.likelihood_case(predicate, grouped, original))
    }

    fn likelihood_case(
        &mut self,
        predicate: NodeId,
        grouped: NodeId,
        original: NodeId,
    ) -> Result<Value, EmitError> {
        let predicate = self.lower_node(predicate)?;
        if predicate.ty != MlirTy::Scalar || predicate.elem != ElemKind::Bool {
            return self.lower_node(original);
        }

        let capture = |id, next| {
            let mut region = self.clone();
            region.next = next;
            region.region_depth += 1;
            region.body.clear();
            region.pure_ops.clear();
            region.expanded.clear();
            region.runtime_status = None;
            region.runtime_unmapped_check = false;
            let value = region.lower_node(id).ok()?;
            // Both generated arms contain only checked fixed gathers and
            // Poisson parameters proven by exp. Keep the native expression
            // if another lowering policy records any region-local status.
            if region.runtime_status.is_some()
                || region.runtime_unmapped_check
                || value.ty != MlirTy::Scalar
                || value.elem != ElemKind::Real
            {
                return None;
            }
            let body = region.live_lines(&region.body, &[&value]).join("\n");
            Some((body, value, region.next))
        };
        let Some((native_body, native, next)) = capture(original, self.next) else {
            return self.lower_node(original);
        };
        let Some((compact_body, compact, next)) = capture(grouped, next) else {
            return self.lower_node(original);
        };
        self.next = next;
        let index = self.pure(format!(
            "stablehlo.convert {} : (tensor<i1>) -> tensor<i32>",
            predicate.ssa
        ));
        let ty = native.ty.render(self.dtype, native.elem);
        let ssa = self.fresh();
        self.push(&format!(
            "{ssa} = \"stablehlo.case\"({index}) ({{\n{native_body}\n stablehlo.return {} : {ty}\n}}, \
             {{\n{compact_body}\n stablehlo.return {} : {ty}\n}}) : (tensor<i32>) -> {ty}",
            native.ssa, compact.ssa,
        ));
        Ok(Value { ssa, ..native })
    }

    /// Lower `broadcast(f, rest...)` (§04 sec:broadcasting): apply the callable
    /// `f` (`args[0]`) elementwise over `rest`, scalars auto-broadcasting.
    ///
    /// `f` is either a bare builtin name (`Const`) — `Emitter::binary` and the
    /// registry logpdf builders are rank-agnostic (scalar↔rank-1 auto-broadcast),
    /// so the `broadcast`+`f` wrapper is stripped and `rest` routed to the SAME
    /// handler the un-broadcast form uses, the batch shape flowing through the
    /// arithmetic — or a **reified user function** (`functionof`, reached via a
    /// `SelfMod` ref to a top-level fn binding or inline). FlatPPL is loop-free,
    /// so a `functionof` under `broadcast` is a deterministic elementwise map:
    /// it is monomorphised by binding each declared input to the (already-
    /// lowered, possibly rank-1) broadcast argument and lowering the body — the
    /// body's own pure-arithmetic ops then auto-broadcast, exactly as the bare-
    /// builtin path relies on (`crate::ops::lower_builtin`). See
    /// [`Emitter::lower_broadcast_userfn`].
    ///
    /// `broadcast(add, s, vec)` → `ops::lower_builtin("add", …)` (a rank-1 add);
    /// `broadcast(predict, a=…, b=…, x=vec)` with `predict(a,b,x)=a+b*x` inlines
    /// to a rank-1 `a + b*x`; the dotted density `broadcast(builtin_logdensityof,
    /// Dist, broadcast(record, …), vec)` → `registry::lower_logdensityof` over the
    /// batched record + vector variate, yielding a rank-1 vector of
    /// log-densities (its `sum` caller reduces it to the iid log-likelihood).
    pub(crate) fn lower_broadcast(
        &mut self,
        id: NodeId,
        args: &[NodeId],
    ) -> Result<Value, EmitError> {
        // A vector of consecutive rows has the same physical layout as the matrix.
        if args.len() == 3
            && let Some(matrix) = crate::aggregate::full_rows_matrix(self, id)
        {
            return self.lower_node(matrix);
        }
        if let Some(value) = self.selected_reads(id, args)? {
            return Ok(value);
        }
        if let Some(value) = self.lower_companion_history(args) {
            return value;
        }
        if let Some(value) = self.lower_scan_history_map(id, args) {
            return value;
        }
        let f = *args
            .first()
            .ok_or_else(|| EmitError::at(id, "broadcast: missing callable"))?;
        if let Some(result) = crate::complex::lower_user(self, id, f, &args[1..], true) {
            return result;
        }
        if let Some(result) = self.lower_pyhf_call(id, f, &args[1..], true) {
            return result;
        }
        if let Some(result) = self.lower_spline_call(id, f, &args[1..], true) {
            return result;
        }
        if let Some(result) = self.lower_special_function_call(id, f, &args[1..], true) {
            return result;
        }
        if let Some(result) = self.lower_svd_call(id, f, &args[1..], true) {
            return result;
        }
        if let Some(result) = self.lower_ext_linalg_call(id, f, &args[1..], true) {
            return result;
        }
        if let Some(result) = self.lower_eigen_extremum(id, f, &args[1..], true) {
            return result;
        }
        if let Some(result) = self.lower_matrix_exp_call(id, f, &args[1..], true) {
            return result;
        }
        if let Some(result) = self.lower_kronecker_call(id, f, &args[1..], true) {
            return result;
        }
        if let Node::Const(symbol) = self.m.node(f)
            && let [_, value] = args
            && crate::complex::complex_leaf(self.type_of(*value))
            && matches!(self.m.resolve(*symbol), "real" | "imag" | "abs" | "abs2")
        {
            let name = self.m.resolve(*symbol).to_owned();
            return crate::complex::project(self, id, &name, *value);
        }
        let fname = match self.m.node(f) {
            Node::Const(sym) => self.m.resolve(*sym).to_string(),
            _ => {
                // Not a bare builtin: the only other lowerable callable is a
                // reified `functionof` (a user function passed in higher-order
                // position — the determiniser inlines direct user calls, but a
                // callable under `broadcast` survives as a first-class value).
                // Anything else (a kernel, a `%local`, an unresolved ref) is
                // genuinely un-lowerable and refuses — refuse-don't-mislower.
                // A per-cell density whose callee builds the kernel-input record from its
                // own operands lowers like the spelling with the record as an operand.
                // Array parameters, as the per-cell callee of a density broadcast over a
                // table or matrix has, keep the user-function path.
                if let Some((ctor, fields, observed)) =
                    self.per_cell_density(args).filter(|(_, fields, _)| {
                        fields.iter().all(|(_, value)| {
                            matches!(self.m.type_of(*value), Some(Type::Scalar(_)))
                        })
                    })
                {
                    return crate::registry::lower_per_cell_density(
                        self, id, f, &ctor, fields, observed,
                    );
                }
                if let Some(fn_id) = self.resolve_functionof(f) {
                    return self.lower_broadcast_userfn(id, fn_id, &args[1..]);
                }
                return Err(EmitError::at(
                    f,
                    "broadcast: callable must be a bare builtin name or a reified function",
                ));
            }
        };
        let positional;
        let rest = if matches!(
            fname.as_str(),
            "linsolve" | "conv" | "crosscorr" | "cross" | "quadform"
        ) {
            let named = match self.node(id) {
                Node::Call(c) => c.named.as_ref(),
                _ => &[],
            };
            if named.is_empty() {
                &args[1..]
            } else {
                let lookup = |name: &str, index: usize| {
                    named
                        .iter()
                        .find(|arg| self.resolve(arg.name) == name)
                        .map(|arg| arg.value)
                        .or_else(|| args.get(index + 1).copied())
                };
                let (first, second) = match fname.as_str() {
                    "linsolve" => ("A", "b"),
                    "cross" => ("a", "b"),
                    "quadform" => ("A", "x"),
                    _ => ("v", "kernel"),
                };
                positional = [
                    lookup(first, 0).ok_or_else(|| {
                        EmitError::at(id, format!("broadcast {fname}: missing {first}"))
                    })?,
                    lookup(second, 1).ok_or_else(|| {
                        EmitError::at(id, format!("broadcast {fname}: missing {second}"))
                    })?,
                ];
                &positional[..]
            }
        } else {
            &args[1..]
        };
        if matches!(fname.as_str(), "get" | "get0") && rest.len() >= 2 {
            // Index each collection cell, including a vector held in a singleton
            // wrapper. `all` and `only` are multi-axis selector markers.
            let operands: Vec<_> = rest
                .iter()
                .copied()
                .filter(|&node| {
                    !matches!(
                        self.m.const_ref(node),
                        Some(ConstRef::Builtin(BuiltinId::All | BuiltinId::Only))
                    )
                })
                .collect();
            self.lower_broadcast_cells(id, &operands, |e, _| {
                crate::ops::lower_builtin(e, id, &fname, rest)
            })
        } else if fname == "builtin_logdensityof" {
            // Batched density: `Params::field_id` reads the batched
            // `broadcast(record, %kwarg…)` kernel input; a rank-agnostic logpdf
            // builder auto-broadcasts over the rank-1 variate → a rank-1
            // log-density vec. The route is each registry entry's
            // `registry::Broadcast`: the knowledge belongs with the
            // distribution, not here.
            crate::registry::lower_logdensityof_batched(self, id, rest)
        } else if matches!(
            fname.as_str(),
            "sum"
                | "prod"
                | "mean"
                | "var"
                | "std"
                | "maximum"
                | "minimum"
                | "median"
                | "quantile"
                | "lany"
                | "lall"
                | "sizeof"
                | "indicesof"
                | "indicesof0"
                | "lower_cholesky"
                | "inv"
                | "det"
                | "logabsdet"
                | "linsolve"
                | "conv"
                | "crosscorr"
                | "cross"
                | "cumsum"
                | "cumprod"
                | "cummax"
                | "cummin"
                | "reverse"
                | "row_gram"
                | "col_gram"
                | "quadform"
                | "self_outer"
                | "softmax"
                | "logsoftmax"
                | "l2norm"
                | "l1unit"
                | "l2unit"
        ) {
            self.lower_broadcast_reduction(id, &fname, rest)
        } else if let Some((section, domain)) = crate::ops::collection_domain_head(&fname) {
            // Other collection handlers do not yet separate batch and cell
            // axes. Dropping the broadcast wrapper would reduce the whole
            // collection or scan along the wrong axis.
            Err(EmitError::at(
                id,
                format!(
                    "`{fname}` under a broadcast has no tensor form: §04 \"Broadcasting\" \
                     applies it to each ELEMENT, while §07 \"{section}\" gives `{fname}` the \
                     domain \"{domain}\". Emitting it as the whole-array \
                     `{fname}` would answer a different question. {}",
                    crate::ops::collection_domain_remedy(&fname)
                ),
            ))
        } else {
            // Elementwise arithmetic/unary (`add`/`mul`/… from `.+`/`.*`): the
            // op's `Emitter::binary`/`unary` auto-broadcasts scalar↔rank-1. An op
            // this emitter doesn't lower (e.g. `divide`) refuses there — same
            // message as its non-broadcast form.
            crate::ops::lower_builtin(self, id, &fname, rest)
        }
    }

    /// Resolve a `broadcast` callable node (`args[0]`) to a reified
    /// `functionof`, following a `SelfMod` ref to its top-level binding rhs
    /// (the common `predict = (a,b,x) -> …` case) or accepting an inline
    /// reification directly. Returns the reification node's [`NodeId`], or
    /// `None` for anything that is not a `functionof` (a bare builtin `Const`,
    /// a kernel, a `%local`, …) — the caller handles / refuses those.
    pub(super) fn resolve_functionof(&self, callable: NodeId) -> Option<NodeId> {
        let mut id = callable;
        // Follow `SelfMod` ref hops (a fn bound to a name); bounded so a
        // pathological self-referential binding can't spin forever.
        for _ in 0..64 {
            match self.m.node(id) {
                Node::Ref(Ref {
                    ns: RefNs::SelfMod,
                    name,
                }) => {
                    id = self.m.binding(self.m.binding_by_name(*name)?).rhs;
                }
                Node::Call(c) => {
                    let is_functionof = matches!(
                        c.head,
                        CallHead::Builtin(s) if self.m.resolve(s) == "functionof"
                    );
                    return (is_functionof && c.inputs.is_some()).then_some(id);
                }
                _ => return None,
            }
        }
        None
    }

    /// Lower `broadcast(f, rest...)` where `f` is a reified `functionof`
    /// (`fn_id`) by monomorphising it elementwise (§04 sec:broadcasting; §05
    /// "Named functions" — a named function is sugar for `functionof`). FlatPPL
    /// is loop-free, so this application is a deterministic map: each declared
    /// input is bound to its broadcast argument (positional in `rest`, or by
    /// keyword name from the call's `%kwarg` entries, per §04 "Keyword arguments
    /// bind inputs by name … positional binding is also permitted"), then the
    /// body is lowered once. Each input's outer collection layer becomes a
    /// batch prefix; the body retains its own cell axes. Nested reductions
    /// therefore contract components, not observations. No per-element clone
    /// or loop is emitted.
    ///
    /// Inputs are bound by seeding each body `%local` ref's `NodeId` in the memo
    /// (via [`Emitter::bind`], the same mechanism the mode builder uses for model
    /// arguments). The body subtree's memo entries are snapshotted and restored
    /// around the lowering, so the SAME `functionof` broadcast at two sites with
    /// different arguments re-lowers freshly rather than reusing a stale memo.
    fn lower_broadcast_userfn(
        &mut self,
        id: NodeId,
        fn_id: NodeId,
        positional_rest: &[NodeId],
    ) -> Result<Value, EmitError> {
        self.lower_broadcast_components(id, fn_id, positional_rest)?
            .tensor(id)
    }

    /// The operand of the broadcast `id` for each input in `entries`, by keyword or position.
    fn broadcast_operands(
        &self,
        id: NodeId,
        entries: &[(Symbol, Ref)],
        positional: &[NodeId],
    ) -> Result<Vec<NodeId>, EmitError> {
        let named = match self.m.node(id) {
            Node::Call(c) => c.named.as_ref(),
            _ => &[],
        };
        entries
            .iter()
            .enumerate()
            .map(|(i, (input, _))| {
                named
                    .iter()
                    .find(|n| n.kind == NamedKind::Kwarg && n.name == *input)
                    .map(|n| n.value)
                    .or_else(|| positional.get(i).copied())
                    .ok_or_else(|| {
                        EmitError::at(
                            id,
                            format!("broadcast: missing input '{}'", self.m.resolve(*input)),
                        )
                    })
            })
            .collect()
    }

    /// [`Emitter::lower_broadcast_userfn`] for any result structure: a callable
    /// returning a record gives a table, one column per field (spec §03
    /// "Tables").
    fn lower_broadcast_components(
        &mut self,
        id: NodeId,
        fn_id: NodeId,
        positional_rest: &[NodeId],
    ) -> Result<sequences::Components, EmitError> {
        let (body, entries) = self.callable_parts(fn_id)?;
        let operands = self.broadcast_operands(id, &entries, positional_rest)?;
        let mut args = Vec::with_capacity(entries.len());
        let mut types = Vec::with_capacity(entries.len());
        let mut mapped = Vec::with_capacity(entries.len());
        let mut leaves = Vec::new();
        for arg in operands {
            let mut parts = self.lower_components(arg)?;
            let is_collection = !matches!(self.type_of(arg), Some(Type::Record(_)));
            let item_type = self.sequence_item_type(arg)?;
            if matches!(self.type_of(arg), Some(Type::Table { .. })) {
                let mut columns = Vec::new();
                sequences::leaf_types(&item_type, &mut columns);
                for (value, column) in parts.values.iter_mut().zip(&columns) {
                    // A table maps its row axis, even when a column's physical
                    // tensor has several axes or nested array cells.
                    let mut axes = self.axes_of(value);
                    axes.layers = vec![1];
                    let mut column = column;
                    loop {
                        match column {
                            Type::Array { shape, elem } => {
                                axes.layers.push(shape.len());
                                column = elem;
                            }
                            Type::TVector { elem, .. } => {
                                axes.layers.push(1);
                                column = elem;
                            }
                            _ => break,
                        }
                    }
                    *value = self.axes_view(value, axes);
                }
            }
            types.push(item_type);
            if is_collection {
                leaves.extend(parts.values.clone());
            }
            mapped.push(is_collection);
            args.push(parts);
        }
        let parent = self.enter_broadcast(id, &mut leaves)?;
        let extent_operands = if self.broadcast_frame.contains(&None) {
            leaves.clone()
        } else {
            Vec::new()
        };
        let mut leaves = leaves.into_iter();
        for (arg, mapped) in args.iter_mut().zip(mapped) {
            if mapped {
                for value in &mut arg.values {
                    *value = leaves.next().expect("one mapped value per leaf");
                }
            }
        }
        let result = self
            .call_components(body, &entries, &args, &types)
            .map(|mut parts| {
                let frame = self.broadcast_frame.clone();
                for value in &mut parts.values {
                    *value =
                        self.finish_broadcast_from(value, &frame, parent.len(), &extent_operands);
                }
                parts
            });
        self.broadcast_frame = parent;
        result
    }

    /// A scalar literal; `id` is blamed for one without a tensor form.
    pub(crate) fn lower_literal(&mut self, id: NodeId, value: &Scalar) -> Result<Value, EmitError> {
        match value {
            Scalar::BigInt(i) => Err(EmitError::at(id, format!("integer {i} exceeds i64"))),
            Scalar::Decimal(_) => Err(EmitError::at(id, "real literal overflows f64")),
            Scalar::Int(i) if !self.int_fits(*i) => Err(wide_integer(id, *i)),
            Scalar::Int(i) => Ok(self.int_value_const(*i)),
            Scalar::Real(x) => Ok(self.constant(*x, MlirTy::Scalar)),
            Scalar::Bool(b) => Ok(self.bool_value_const(*b)),
            Scalar::Str(_) => Err(EmitError::at(id, "string literal has no tensor form")),
        }
    }

    /// The uncached half of [`Emitter::lower_node`]'s dispatch: every FlatPDL
    /// leaf/call kind that can reach this emitter, matched once. `self.m` is
    /// read out as a plain `&'m Module` up front — an ordinary reference
    /// value copied out of the field, not a borrow of `self` — so the match
    /// arms below stay free to call back into `&mut self` (e.g. `self.add`,
    /// `self.lower_node`) while still holding a node/child reference derived
    /// from it.
    fn lower_node_uncached(&mut self, id: NodeId) -> Result<Value, EmitError> {
        let m: &'m Module = self.m;
        if let Some(i) = self.negated_wide_literal(id) {
            return if self.int_fits(i) {
                Ok(self.int_value_const(i))
            } else {
                Err(wide_integer(id, i))
            };
        }
        match m.node(id) {
            Node::Lit(value) => self.lower_literal(id, value),
            // A bare built-in constant (`inf`, `pi`, ...) — dispatched through
            // the same builtin-head map as a zero-arg call, so `inf`'s entry
            // there is the single source of truth for both spellings.
            Node::Const(sym) => {
                let name = m.resolve(*sym).to_string();
                crate::ops::lower_builtin(self, id, &name, &[])
            }
            Node::Ref(r) => self.lower_ref(id, *r),
            Node::Hole => Err(EmitError::at(id, "bare hole has no tensor form")),
            Node::Axis(_) => Err(EmitError::at(id, "axis label has no tensor form")),
            Node::Packed(p) => crate::ops::lower_packed(self, id, p),
            Node::Call(call) => match call.head {
                head @ (CallHead::Builtin(_) | CallHead::Member(_) | CallHead::Unresolved(_)) => {
                    let name = head.bare_name(m).unwrap_or_default().to_string();
                    // The registry gate: `builtin_logdensityof`/`builtin_sample`
                    // dispatch to the distribution registry (`crate::registry`),
                    // never to `ops::lower_builtin`'s deterministic
                    // (non-distribution) map — see that module's doc comment.
                    if name == "builtin_logdensityof" {
                        crate::registry::lower_logdensityof(self, id, &call.args)
                    } else if name == "builtin_sample" {
                        crate::registry::lower_sample(self, id, &call.args)
                    } else if name == "builtin_touniform" {
                        crate::registry::lower_touniform(self, id, &call.args)
                    } else if name == "rnginit" {
                        self.lower_rnginit(id, &call.args)
                    } else if name == "rngstate" {
                        Err(EmitError::at(
                            id,
                            "rngstate byte deserialization is not supported",
                        ))
                    } else if matches!(
                        name.as_str(),
                        "builtin_fromuniform" | "builtin_tonormal" | "builtin_fromnormal"
                    ) {
                        crate::registry::lower_transport(self, id, &name, &call.args)
                    } else if name == "broadcast" {
                        self.lower_broadcast(id, &call.args)
                    } else if matches!(name.as_str(), "scan" | "reduce") {
                        self.lower_sequence(id, &call.args, name == "reduce")?
                            .tensor(id)
                    } else if name == "odesolve" {
                        self.lower_odesolve(id, &call.args)
                    } else if name == "mul" {
                        // A BARE `mul` is the surface `*`, which spec §07 "Linear
                        // algebra" defines as the MATRIX product ("Matrix
                        // multiplication and addition use the standard `*` and
                        // `+` operators") — not as an elementwise op.
                        // `ops::lower_bare_mul` routes by operand shape and
                        // refuses a non-scalar pair §07 gives no meaning. The
                        // elementwise `.*` spelling arrives as `broadcast(mul, …)`
                        // and reaches `ops::lower_builtin` through
                        // `lower_broadcast` instead, which never passes through
                        // this dispatch — so the two spellings cannot be
                        // confused, and no state flag is needed to tell them
                        // apart.
                        crate::ops::lower_bare_mul(self, id, &call.args)
                    } else if matches!(name.as_str(), "add" | "sub" | "divide" | "pow") {
                        // The same bare-vs-dotted split as `mul` above, for the
                        // other operators §07 "Operator-equivalent functions"
                        // gives a narrower domain than elementwise: `add`/`sub`
                        // take "scalars or arrays of same shape", `divide`/`pow`
                        // "scalars". A bare `scalar + vector` is outside the
                        // domain — `ops::lower_bare_arith` refuses it and names
                        // `.+`. The dotted spellings arrive as
                        // `broadcast(add, …)` through `lower_broadcast`, which
                        // bypasses this dispatch, so they keep broadcasting.
                        crate::ops::lower_bare_arith(self, id, &name, &call.args)
                    } else if matches!(name.as_str(), "get0" | "get") {
                        if let Some(value) = self.lower_scan_terminal(id, &call.args) {
                            return value.and_then(|parts| parts.tensor(id));
                        }
                        // `get0(builtin_sample(...), k)` / `get((%ref self
                        // <shared-latent>), k)`: a projection of a sampled
                        // `(value, new_rngstate)` pair (slot 0 = drawn value,
                        // slot 1 = advanced rng key), or a `get`/`get0` of a
                        // `tuple(value, advanced_rng)` the determiniser built
                        // for a destructured `rand` — neither is a real rank-1
                        // tensor. See `Emitter::sample_tuple_slot` /
                        // `Emitter::tuple_projection`. Anything else (the
                        // ordinary case) falls through to `ops::lower_builtin`'s
                        // generic rank-1-tensor `get`/`get0`.
                        let base = if name == "get0" { 0 } else { 1 };
                        if let Some(BoundTuple::Value(Lowered::Tensor(value))) =
                            self.tuple_input(id)
                        {
                            return Ok(value.clone());
                        }
                        if let Some((container, field)) = self.record_projection(&call.args) {
                            return match self.lower_field(container, &field)? {
                                Lowered::Tensor(value) => Ok(value),
                                Lowered::Record(_) => Err(records::record_in_tensor_position(
                                    id,
                                    &format!("field `{field}`"),
                                )),
                            };
                        }
                        if let Some(field) = self.sequence_field(&call.args, base) {
                            return match field? {
                                Lowered::Tensor(value) => Ok(value),
                                Lowered::Record(_) => {
                                    Err(records::record_in_tensor_position(id, "tuple item"))
                                }
                            };
                        }
                        if let Some(elem) = self.tuple_projection(&call.args, base) {
                            return self.lower_node(elem);
                        }
                        match self.sample_tuple_slot(&call.args, base) {
                            Some(0) => {
                                let value = self.lower_node(call.args[0])?;
                                Ok(self.with_typed_axes(id, value))
                            }
                            Some(1) => {
                                // Advanced rng key: lower the sample first
                                // (populating `sample_keys` — a `get0(_, 1)` may
                                // be visited before its `get0(_, 0)`), then read
                                // the recorded key.
                                let sample_node = self.resolve_ref_one(call.args[0]);
                                self.lower_node(call.args[0])?;
                                self.sample_key(sample_node).ok_or_else(|| {
                                    EmitError::at(
                                        id,
                                        "advanced rng key not recorded for this sample",
                                    )
                                })
                            }
                            Some(_) => Err(EmitError::at(
                                id,
                                "sample tuple has only slots 0 (value) and 1 (rng)",
                            )),
                            None => match self.final_scan_key(id, &name, &call.args)? {
                                Some(last) => Ok(last),
                                None => crate::ops::lower_builtin(self, id, &name, &call.args),
                            },
                        }
                    } else {
                        crate::ops::lower_builtin(self, id, &name, &call.args)
                    }
                }
                CallHead::User(callee) => {
                    crate::complex::lower_user(self, id, callee, &call.args, false)
                        .or_else(|| self.lower_pyhf_call(id, callee, &call.args, false))
                        .or_else(|| self.lower_spline_call(id, callee, &call.args, false))
                        .or_else(|| self.lower_special_function_call(id, callee, &call.args, false))
                        .or_else(|| self.lower_svd_call(id, callee, &call.args, false))
                        .or_else(|| self.lower_ext_linalg_call(id, callee, &call.args, false))
                        .or_else(|| self.lower_eigen_extremum(id, callee, &call.args, false))
                        .or_else(|| self.lower_matrix_exp_call(id, callee, &call.args, false))
                        .or_else(|| self.lower_kronecker_call(id, callee, &call.args, false))
                        .unwrap_or_else(|| {
                            Err(EmitError::at(
                                id,
                                match flatppl_core::graph::standard_member_spelling(self.m, callee)
                                {
                                    Some(member) => format!("{member} has no StableHLO lowering"),
                                    None => {
                                        "user-callable application has no lowering (expected to \
                                     be inlined by determinize)"
                                            .to_string()
                                    }
                                },
                            ))
                        })
                }
            },
        }
    }

    /// Resolve a `Ref` leaf. `SelfMod` dereferences through the module's
    /// top-level binding table and recurses (memoized, so re-`Ref`ing the
    /// same binding from several call sites still emits its RHS only once).
    /// `Local` (a `%local` function/kernel argument) refuses: the caller is
    /// expected to have pre-bound it via [`Emitter::bind`] before this node
    /// is ever visited, so reaching here means it didn't. `Module` (a
    /// standard-module member reference) has no lowering yet.
    fn lower_ref(&mut self, id: NodeId, r: Ref) -> Result<Value, EmitError> {
        match r.ns {
            RefNs::SelfMod => {
                let bid = self.m.binding_by_name(r.name).ok_or_else(|| {
                    EmitError::at(
                        id,
                        format!("unresolved reference '{}'", self.m.resolve(r.name)),
                    )
                })?;
                let rhs = self.m.binding(bid).rhs;
                // Module bindings have no lexical broadcast frame. Cache their
                // value at module scope, not with the first caller's batch axes.
                let frame = std::mem::replace(&mut self.broadcast_frame, self.call_frame.clone());
                let value = self.lower_node(rhs);
                self.broadcast_frame = frame;
                value
            }
            RefNs::Local => Err(EmitError::at(
                id,
                "unbound %local reference (expected to be pre-bound by the caller via Emitter::bind)",
            )),
            RefNs::Module(_) => Err(EmitError::at(
                id,
                "module-member reference has no lowering yet",
            )),
        }
    }

    // ---- module assembly ----------------------------------------------------

    /// Wrap the accumulated body in `module { func.func @{name}(<args>) ->
    /// <ret-tys> { <body> return <ret-ssas> : <ret-tys> } }`, 2-space indented
    /// per nesting level (mirroring `flatppl_flatpir::writer`'s canonical-text
    /// formatting style).
    ///
    /// `rets` is a slice so this serves both the single-result `@logdensity`
    /// output and the multi-result `@sample` `(value, new_key)` ABI (and
    /// a record-output `@sample` later). A single-element slice
    /// renders `-> T` / `return %x : T` (no parenthesized tuple), byte-for-byte
    /// identical to the previous single-`ret` output; two-or-more render the
    /// parenthesized result-type list and comma-joined return.
    pub fn finish(
        mut self,
        func_name: &str,
        args: &[(String, MlirTy, ElemKind)],
        rets: &[&Value],
    ) -> String {
        let status = self.final_runtime_status();
        let mut rets = rets.to_vec();
        let attribute = append_runtime_status(&mut rets, status.as_ref());
        format!(
            "module{attribute} {{\n{}}}\n",
            self.finish_function(func_name, args, &rets, false)
        )
    }

    /// Map a compiled call over host batch axes entirely inside StableHLO.
    /// This preserves per-lane control flow and exact RNG-state semantics.
    pub fn finish_batched(
        mut self,
        func_name: &str,
        args: &[(String, MlirTy, ElemKind)],
        rets: &[&Value],
        batch: &crate::BatchSpec,
    ) -> Result<String, EmitError> {
        if batch.shape.is_empty() {
            if batch.input_axes.len() != args.len()
                || batch.input_axes.iter().any(|axes| !axes.is_empty())
            {
                return Err(EmitError::whole(
                    "one empty axis row is required per unbatched ABI input",
                ));
            }
            return Ok(self.finish(func_name, args, rets));
        }
        let status = self.final_runtime_status();
        let mut rets = rets.to_vec();
        let attribute = append_runtime_status(&mut rets, status.as_ref());
        let types = rets.iter().map(|v| (&v.ty, v.elem)).collect::<Vec<_>>();
        let callee = format!("{func_name}_cell");
        let wrapper = batch.wrapper(func_name, &callee, args, &types, self.dtype)?;
        let cell = self.finish_function(&callee, args, &rets, true);
        Ok(format!("module{attribute} {{\n{wrapper}{cell}}}\n"))
    }

    fn finish_function(
        self,
        func_name: &str,
        args: &[(String, MlirTy, ElemKind)],
        rets: &[&Value],
        private: bool,
    ) -> String {
        debug_assert!(
            !rets.is_empty(),
            "finish requires at least one return value"
        );
        // Enzyme can invalidate adjoints after cross-expression packet packing.
        // Keep source tensor operations, but omit this extra fusion pass.
        let packed = if self.restrict_enzyme_compatible {
            None
        } else {
            packing::pack(&self, args, rets)
        };
        let rets = packed.as_ref().map_or_else(
            || rets.to_vec(),
            |(_, values)| values.iter().collect::<Vec<_>>(),
        );
        let dtype = self.dtype;
        let arg_list = args
            .iter()
            .map(|(name, ty, elem)| format!("{name}: {}", ty.render(dtype, *elem)))
            .collect::<Vec<_>>()
            .join(", ");
        let ret_tys: Vec<String> = rets.iter().map(|r| r.ty.render(dtype, r.elem)).collect();
        let ret_tys_joined = ret_tys.join(", ");
        let ret_ty_text = if ret_tys.len() == 1 {
            ret_tys_joined.clone()
        } else {
            format!("({ret_tys_joined})")
        };
        let ret_ssas = rets
            .iter()
            .map(|r| r.ssa.clone())
            .collect::<Vec<_>>()
            .join(", ");

        let mut out = self.solve_helpers.values().cloned().collect::<String>();
        let visibility = if private { "private " } else { "" };
        out.push_str(&format!(
            "  func.func {visibility}@{func_name}({arg_list}) -> {ret_ty_text} {{\n"
        ));
        let emitter = packed.as_ref().map_or(&self, |(emitter, _)| emitter);
        let body = segment_reductions::finish(emitter, args, &rets);
        let shared = emitter.shared_cpu_maps(&body, &rets);
        for line in body.lines() {
            out.push_str("    ");
            if !shared.is_empty()
                && let Some((name, rhs)) = line.split_once(" = ")
                && let Some(&value) = shared.get(name)
            {
                let mut temp = value.clone();
                temp.ssa = format!("%map{}", &name[1..]);
                if !args.iter().any(|(arg, ..)| arg == &temp.ssa) {
                    let barrier = emitter.unary_rhs("stablehlo.optimization_barrier", &temp);
                    out.push_str(&format!("{} = {rhs}\n    {name} = {barrier}\n", temp.ssa));
                    continue;
                }
            }
            out.push_str(line);
            out.push('\n');
        }
        out.push_str(&format!("    return {ret_ssas} : {ret_tys_joined}\n"));
        out.push_str("  }\n");
        out
    }

    fn live_lines<'a>(&self, body: &'a str, rets: &[&Value]) -> Vec<&'a str> {
        Self::live_region(body, self.pure_ops.values(), rets.iter().map(|v| &v.ssa))
    }

    fn live_region<'a, 'b>(
        body: &'a str,
        pure: impl Iterator<Item = &'b String>,
        results: impl Iterator<Item = &'b String>,
    ) -> Vec<&'a str> {
        // Only single-result pure operations in the current scope can be dropped.
        // A use in a nested region must still keep the outer definition live.
        let mut unused: std::collections::HashSet<&str> = pure.map(String::as_str).collect();
        for result in results {
            unused.remove(result.as_str());
        }
        let mut lines = Vec::new();
        for line in body.lines().rev() {
            if let Some((ssa, _)) = line.trim().split_once(" = ")
                && unused.contains(ssa)
            {
                continue;
            }
            for (_, name) in packing::ssa_uses(line) {
                unused.remove(name);
            }
            lines.push(line);
        }
        lines.reverse();
        lines
    }
}

/// Format a float as an MLIR-parseable literal, always with a `.` so it
/// reads back as a float attribute rather than an integer one (same
/// reasoning as `flatpir::writer::render_real`, reimplemented locally since
/// that helper is private to the `flatpir` crate).
/// A float literal for `dtype`: decimal when finite; MLIR requires dtype-exact
/// bits for infinities and NaNs.
fn float_literal(dtype: Dtype, x: f64) -> String {
    if x.is_finite() {
        return render_float_literal(x);
    }
    match dtype {
        Dtype::F32 => format!("0x{:08X}", (x as f32).to_bits()),
        Dtype::F64 => format!("0x{:016X}", x.to_bits()),
    }
}

fn render_float_literal(x: f64) -> String {
    let mut s = format!("{x}");
    if !s.contains(['.', 'e', 'E']) {
        s.push_str(".0");
    }
    s
}

/// Render `ty`'s shape as a boolean (`i1`-element) MLIR tensor type text.
/// `MlirTy` (Task 2) carries no element dtype, so this can't go through
/// `MlirTy::render` — see the module doc comment on why `compare`/`select`
/// need this local override instead of a `MlirTy` boolean variant.
fn render_i1(ty: &MlirTy) -> String {
    match ty {
        MlirTy::Scalar => "tensor<i1>".to_string(),
        MlirTy::Ranked(dims) => {
            let mut out = String::from("tensor<");
            for dim in dims {
                match dim {
                    Some(n) => out.push_str(&n.to_string()),
                    None => out.push('?'),
                }
                out.push('x');
            }
            out.push_str("i1");
            out.push('>');
            out
        }
        MlirTy::Tuple(_) => panic!("compare/select over a tuple type has no i1 rendering"),
        MlirTy::Key => panic!("compare/select over an rng key has no i1 rendering"),
    }
}

/// Render `ty`'s shape as a `ui32`- or `ui64`-element MLIR tensor type — the
/// raw-bits tensor `stablehlo.rng_bit_generator` produces (spec §07 rng ABI),
/// `ui32` for `Dtype::F32` and `ui64` for `Dtype::F64` (see
/// [`Emitter::rng_bit_generator_uniform`]'s doc comment on why the bits width
/// tracks `dtype`). `MlirTy` carries no element dtype, and the bits element
/// (`ui32`/`ui64`) is never this emitter's float dtype (`f32`/`f64`) either,
/// so — exactly like [`render_i1`] — this render is done locally rather than
/// through `MlirTy::render`.
fn render_bits_ty(ty: &MlirTy, dtype: Dtype) -> String {
    let elem = match dtype {
        Dtype::F32 => "ui32",
        Dtype::F64 => "ui64",
    };
    match ty {
        MlirTy::Scalar => format!("tensor<{elem}>"),
        MlirTy::Ranked(dims) => {
            let mut out = String::from("tensor<");
            for dim in dims {
                match dim {
                    Some(n) => out.push_str(&n.to_string()),
                    None => panic!("rng bits over a dynamic dimension has no static {elem} form"),
                }
                out.push('x');
            }
            out.push_str(elem);
            out.push('>');
            out
        }
        MlirTy::Tuple(_) => panic!("rng bits over a tuple type have no {elem} rendering"),
        MlirTy::Key => panic!("rng bits over an rng key have no {elem} rendering"),
    }
}

/// An out-of-range literal would wrap or fail to parse downstream.
fn wide_integer(id: NodeId, i: i64) -> EmitError {
    EmitError::at(
        id,
        format!(
            "integer {i} is outside i32, the integer width of the f32 dtype; \
             emit with the f64 dtype for i64 integers"
        ),
    )
}

// Rational coefficients of the standard-normal quantile, highest power first (the
// `Q` tables omit their leading 1). Source: the Cephes Math Library `ndtri`
// (S. L. Moshier, 1984–1989), as distributed in SciPy under BSD-3-Clause and in
// JAX under Apache-2.0.
#[allow(clippy::excessive_precision)] // the digits as published
const NDTRI_P0: [f64; 5] = [
    -5.996_335_010_141_078_952_67e1,
    9.800_107_541_859_996_615_36e1,
    -5.667_628_574_690_702_934_39e1,
    1.393_126_093_872_796_795_03e1,
    -1.239_165_838_673_812_580_16e0,
];
#[allow(clippy::excessive_precision)] // the digits as published
const NDTRI_Q0: [f64; 8] = [
    1.954_488_583_381_417_598_34e0,
    4.676_279_128_988_815_384_53e0,
    8.636_024_213_908_905_905_75e1,
    -2.254_626_878_541_193_705_27e2,
    2.002_602_123_800_606_603_59e2,
    -8.203_722_561_683_333_399_12e1,
    1.590_562_251_262_116_955_15e1,
    -1.183_316_211_213_300_031_42e0,
];
#[allow(clippy::excessive_precision)] // the digits as published
const NDTRI_P1: [f64; 9] = [
    4.055_448_923_059_624_199_23e0,
    3.152_510_945_998_938_661_54e1,
    5.716_281_922_464_212_881_62e1,
    4.408_050_738_932_008_347_00e1,
    1.468_495_619_288_580_240_14e1,
    2.186_633_068_507_902_675_39e0,
    -1.402_560_791_713_544_958_75e-1,
    -3.504_246_268_278_482_034_18e-2,
    -8.574_567_851_546_854_136_11e-4,
];
#[allow(clippy::excessive_precision)] // the digits as published
const NDTRI_Q1: [f64; 8] = [
    1.577_998_832_564_667_497_31e1,
    4.539_076_351_288_792_105_84e1,
    4.131_720_382_546_720_304_40e1,
    1.504_253_856_929_075_034_08e1,
    2.504_649_462_083_094_159_79e0,
    -1.421_829_228_547_877_885_74e-1,
    -3.808_064_076_915_782_771_94e-2,
    -9.332_594_808_954_574_273_72e-4,
];
#[allow(clippy::excessive_precision)] // the digits as published
const NDTRI_P2: [f64; 9] = [
    3.237_748_917_769_460_359_70e0,
    6.915_228_890_689_842_116_95e0,
    3.938_810_252_924_744_434_15e0,
    1.333_034_608_158_075_423_89e0,
    2.014_853_895_491_790_815_38e-1,
    1.237_166_348_178_200_213_58e-2,
    3.015_815_535_082_354_160_07e-4,
    2.658_069_746_867_375_508_32e-6,
    6.239_745_391_849_832_937_30e-9,
];
#[allow(clippy::excessive_precision)] // the digits as published
const NDTRI_Q2: [f64; 8] = [
    6.024_270_393_647_420_142_55e0,
    3.679_835_638_561_608_594_03e0,
    1.377_020_994_890_813_302_71e0,
    2.162_369_935_944_966_358_90e-1,
    1.342_040_060_885_431_890_37e-2,
    3.280_144_646_821_277_391_04e-4,
    2.892_478_647_453_806_839_36e-6,
    6.790_194_080_099_812_744_25e-9,
];

#[cfg(test)]
mod tests {
    use super::*;
    use flatppl_core::Idx;

    #[test]
    fn a_shared_aggregate_value_stays_in_its_enclosing_region() {
        let module = Module::new();
        let mut e = Emitter::new(&module, Dtype::F32);
        let [arg, shared] = [0, 1].map(NodeId::from_usize);
        let outer = e.scalar(1.0);
        let inner = e.scalar(2.0);
        e.memo.insert(arg, outer.clone());
        e.memo.enter();
        e.forget_nodes(&HashSet::from([arg]));
        assert!(!e.memo.contains_key(&arg));
        e.memo.insert(arg, inner.clone());
        e.memo.enter();
        e.memo.insert(arg, outer.clone());
        e.memo.insert(shared, inner.clone());
        e.memo.leave(|id| id == shared);
        assert_eq!(e.memo.get(&arg).unwrap().ssa, inner.ssa);
        assert_eq!(e.memo.get(&shared).unwrap().ssa, inner.ssa);
        e.memo.leave(|_| false);
        assert_eq!(e.memo.get(&arg).unwrap().ssa, outer.ssa);
        assert!(!e.memo.contains_key(&shared));
    }

    #[test]
    fn loop_body_keeps_only_live_pure_results() {
        let module = Module::new();
        let mut e = Emitter::new(&module, Dtype::F32);
        let start = e.scalar(0.0);
        let limit = e.scalar(4.0);
        let step = e.scalar(1.0);
        let result = e.while_loop(
            &[start],
            &["tensor<f32>".into()],
            |e, state| e.compare("LT", &state[0], &limit),
            |e, state| {
                let next = e.add(&state[0], &step);
                let unused = e.mul(&next, &limit);
                e.add(&unused, &next);
                vec![next]
            },
        );
        let ir = e.finish("main", &[], &[&result[0]]);
        assert!(ir.contains("stablehlo.compare"), "{ir}");
        assert_eq!(ir.matches("stablehlo.add").count(), 1, "{ir}");
        assert!(!ir.contains("stablehlo.multiply"), "{ir}");
    }

    #[test]
    fn unused_scatter_drops_its_combiner() {
        let module = Module::new();
        let mut e = Emitter::new(&module, Dtype::F32);
        let index = e.int_value_const(1);
        let x = e.scalar(2.0);
        let indices = e.vector(&[index.clone(), index]);
        let updates = e.vector(&[x.clone(), x.clone()]);
        e.scatter_add_rows(3, &indices, &updates);
        let ir = e.finish("main", &[], &[&x]);
        assert!(!ir.contains("stablehlo.scatter"), "{ir}");
        assert!(!ir.contains("^bb0"), "{ir}");
    }

    #[test]
    fn reduce_all_carries_the_boolean_kind() {
        let module = Module::new();
        let mut e = Emitter::new(&module, Dtype::F32);
        let lanes = Value {
            ssa: "%lanes".into(),
            ty: MlirTy::Ranked(vec![Some(4)]),
            elem: ElemKind::Bool,
        };
        let all = e.reduce_all(&lanes);
        assert_eq!(all.elem, ElemKind::Bool);
        assert_eq!(all.ty, MlirTy::Scalar);
        assert!(e.body.contains("stablehlo.and"), "{}", e.body);
    }
}
