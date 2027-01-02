//! The distribution registry: the ctor-name-keyed dispatch table
//! `builtin_logdensityof` and `builtin_sample` use to reach a distribution's
//! closed-form builder. Adding a distribution is a new table entry here —
//! never an [`Emitter`] or [`crate::ops`] edit.
//!
//! [`Emitter::lower_node`](crate::emitter::Emitter::lower_node)'s `Call`
//! dispatch (`emitter.rs`) recognizes the `builtin_logdensityof`/
//! `builtin_sample` heads itself and routes them to [`lower_logdensityof`]/
//! [`lower_sample`] here, rather than letting either fall through to
//! `crate::ops::lower_builtin`'s catch-all "unsupported builtin head"
//! refusal — see that module's doc comment.

use flatppl_core::{BuiltinId, ConstRef};
use flatppl_core::{CallHead, NamedKind, Node, NodeId, RestrictedSample, Scalar, Type, ValueSet};

use crate::Dtype;
use crate::emitter::{Axes, Emitter};
use crate::mlir::{ElemKind, MlirTy, Value};
use crate::refuse::EmitError;

mod bessel;
mod circular;
mod hep;
mod regression;
mod regression_broadcast;
mod relative;
pub(crate) use relative::relative_score;
mod restricted;

/// `fn(emitter, params, variate) -> log f(variate; params)` — a
/// distribution's closed-form log-density/-mass builder (§08/§09/§12/§13).
pub type LogpdfBuilder = fn(&mut Emitter, &Params, &Value) -> Result<Value, EmitError>;

/// `fn(emitter, params) -> a drawn variate` — a distribution's sampling
/// builder (`stablehlo.rng` for straight-line dists, a hand-written
/// `stablehlo.while` for rejection-based ones).
pub type SampleBuilder = fn(&mut Emitter, &Params) -> Result<Value, EmitError>;

/// `fn(emitter, params, x) -> F(x; params)` — a univariate continuous
/// distribution's closed-form cumulative distribution function `F`, i.e. the
/// canonical measurable transport to the standard uniform reference (spec §07
/// "Measure kernel evaluation primitives": for kernels of univariate
/// continuous measures, `builtin_touniform` *is* the CDF `F`). Only the
/// distributions whose CDF has a closed form the emitter can render carry one;
/// see [`lower_touniform`].
pub type CdfBuilder = fn(&mut Emitter, &Params, &Value) -> Result<Value, EmitError>;

/// One registered distribution's builders. `sample` is `None` until that
/// distribution's `@sample` builder is added — reaching `@sample` for such a
/// distribution refuses precisely (see [`lower_sample`]), rather than
/// silently reusing `logpdf` or guessing a sampler. `touniform` is likewise
/// `None` except for the univariate continuous distributions whose CDF the
/// emitter renders in closed form — reaching `builtin_touniform` for any other
/// distribution refuses precisely (see [`lower_touniform`]), never mislowered.
pub struct DistLowering {
    pub logpdf: LogpdfBuilder,
    pub sample: Option<SampleBuilder>,
    pub touniform: Option<CdfBuilder>,
    /// How the density scores under broadcast: `D.(args)`, `iid(D(...), n)` and
    /// `ksuperpose(D, ...)` all reach it (§04, §06).
    pub broadcast: Broadcast,
}

/// The broadcast route of a distribution's density.
pub enum Broadcast {
    /// The density builder is elementwise in its parameters and the variate, so
    /// it scores a batch of scalar cells as it is.
    Elementwise,
    /// A dedicated builder scores the batch.
    Batched(LogpdfBuilder),
    /// One vector or matrix cell per element: the variate and the named
    /// parameters enter a broadcast frame, and the ordinary builder reads the cells.
    PerCell(&'static [&'static str]),
    /// Dirac compares its atom with each cell.
    Atom,
}

/// The ctor-name-keyed table: a linear scan over a short static list. The
/// full registry stays well under a hundred entries end-to-end (spec
/// §08/§09/§12/§13), so this beats the bookkeeping of a `HashMap`/`phf` for
/// no measurable runtime cost.
static REGISTRY: &[(&str, DistLowering)] = &[
    regression::BERNOULLI,
    regression::BINOMIAL,
    regression::CATEGORICAL,
    regression::NORMAL,
    regression::POISSON,
    regression::NEGATIVE_BINOMIAL,
    regression::STUDENT_T,
    regression::GAMMA,
    regression::ORDERED,
    regression::BETA,
    (
        "Normal",
        DistLowering {
            logpdf: normal_logpdf,
            sample: Some(normal_sample),
            touniform: Some(normal_cdf),
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Cauchy",
        DistLowering {
            logpdf: cauchy_logpdf,
            sample: Some(cauchy_sample),
            touniform: Some(cauchy_cdf),
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Logistic",
        DistLowering {
            logpdf: logistic_logpdf,
            sample: Some(logistic_sample),
            touniform: Some(logistic_cdf),
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Laplace",
        DistLowering {
            logpdf: laplace_logpdf,
            sample: Some(laplace_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Exponential",
        DistLowering {
            logpdf: exponential_logpdf,
            sample: Some(exponential_sample),
            touniform: Some(exponential_cdf),
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Gamma",
        DistLowering {
            logpdf: gamma_logpdf,
            sample: Some(gamma_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Weibull",
        DistLowering {
            logpdf: weibull_logpdf,
            sample: Some(weibull_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Rayleigh",
        DistLowering {
            logpdf: rayleigh_logpdf,
            sample: Some(rayleigh_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Pareto",
        DistLowering {
            logpdf: pareto_logpdf,
            sample: Some(pareto_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "InverseGamma",
        DistLowering {
            logpdf: inverse_gamma_logpdf,
            sample: Some(inverse_gamma_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "ChiSquared",
        DistLowering {
            logpdf: chi_squared_logpdf,
            sample: Some(chi_squared_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "LogNormal",
        DistLowering {
            logpdf: lognormal_logpdf,
            sample: Some(lognormal_sample),
            touniform: Some(lognormal_cdf),
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Uniform",
        DistLowering {
            logpdf: uniform_logpdf,
            sample: Some(uniform_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Beta",
        DistLowering {
            logpdf: beta_logpdf,
            sample: Some(beta_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "StudentT",
        DistLowering {
            logpdf: studentt_logpdf,
            sample: Some(studentt_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "GeneralizedNormal",
        DistLowering {
            logpdf: generalized_normal_logpdf,
            sample: Some(generalized_normal_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "VonMises",
        DistLowering {
            logpdf: von_mises_logpdf,
            sample: Some(circular::von_mises_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Bernoulli",
        DistLowering {
            logpdf: bernoulli_logpdf,
            sample: Some(bernoulli_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Poisson",
        DistLowering {
            logpdf: poisson_logpdf,
            sample: Some(poisson_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Binomial",
        DistLowering {
            logpdf: binomial_logpdf,
            sample: Some(binomial_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Geometric",
        DistLowering {
            logpdf: geometric_logpdf,
            sample: Some(geometric_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "NegativeBinomial",
        DistLowering {
            logpdf: negative_binomial_logpdf,
            sample: Some(negative_binomial_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "NegativeBinomial2",
        DistLowering {
            logpdf: negative_binomial2_logpdf,
            sample: Some(negative_binomial2_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Categorical",
        DistLowering {
            logpdf: categorical_logpdf,
            sample: Some(categorical_sample),
            touniform: None,
            broadcast: Broadcast::Batched(categorical_logpdf_batched),
        },
    ),
    (
        "Categorical0",
        DistLowering {
            logpdf: categorical0_logpdf,
            sample: Some(categorical0_sample),
            touniform: None,
            broadcast: Broadcast::Batched(categorical0_logpdf_batched),
        },
    ),
    (
        "MvNormal",
        DistLowering {
            logpdf: mvnormal_logpdf,
            sample: Some(mvnormal_sample),
            touniform: None,
            broadcast: Broadcast::Batched(mvnormal_logpdf_batched),
        },
    ),
    (
        "Dirichlet",
        DistLowering {
            logpdf: dirichlet_logpdf,
            sample: Some(dirichlet_sample),
            touniform: None,
            broadcast: Broadcast::PerCell(&["alpha"]),
        },
    ),
    (
        "Multinomial",
        DistLowering {
            logpdf: multinomial_logpdf,
            sample: Some(multinomial_sample),
            touniform: None,
            broadcast: Broadcast::PerCell(&["n", "p"]),
        },
    ),
    (
        "Wishart",
        DistLowering {
            logpdf: wishart_logpdf,
            sample: Some(|e, p| wishart_sample(e, p, false)),
            touniform: None,
            broadcast: Broadcast::PerCell(&["nu", "scale"]),
        },
    ),
    (
        "InverseWishart",
        DistLowering {
            logpdf: inverse_wishart_logpdf,
            sample: Some(|e, p| wishart_sample(e, p, true)),
            touniform: None,
            broadcast: Broadcast::PerCell(&["nu", "scale"]),
        },
    ),
    (
        "LKJ",
        DistLowering {
            logpdf: lkj_logpdf,
            sample: Some(lkj_sample),
            touniform: None,
            broadcast: Broadcast::PerCell(&["n", "eta"]),
        },
    ),
    (
        "LKJCholesky",
        DistLowering {
            logpdf: lkj_cholesky_logpdf,
            sample: Some(lkj_cholesky_sample),
            touniform: None,
            broadcast: Broadcast::PerCell(&["n", "eta"]),
        },
    ),
    (
        "Dirac",
        DistLowering {
            logpdf: dirac_logpdf,
            sample: Some(dirac_sample),
            touniform: None,
            broadcast: Broadcast::Atom,
        },
    ),
    // §09 particle-physics standard-module densities. Reached exactly like a §08
    // base constructor: the determiniser emits the BARE member name as the kernel
    // tag, so the module qualification is gone by the time `lookup` runs.
    (
        "Voigtian",
        DistLowering {
            logpdf: hep::voigtian_logpdf,
            sample: Some(hep::voigtian_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Landau",
        DistLowering {
            logpdf: hep::landau_logpdf,
            sample: Some(hep::landau_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "CrystalBall",
        DistLowering {
            logpdf: hep::crystal_ball_logpdf,
            sample: Some(hep::crystal_ball_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "DoubleSidedCrystalBall",
        DistLowering {
            logpdf: hep::double_sided_crystal_ball_logpdf,
            sample: Some(hep::double_sided_crystal_ball_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "RelativisticBreitWigner",
        DistLowering {
            logpdf: relativistic_breit_wigner_logpdf,
            sample: Some(hep::relativistic_breit_wigner_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "BifurcatedNormal",
        DistLowering {
            logpdf: bifurcated_normal_logpdf,
            sample: Some(hep::bifurcated_normal_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "Argus",
        DistLowering {
            logpdf: hep::argus_logpdf,
            sample: Some(hep::argus_sample),
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "ContinuedPoisson",
        DistLowering {
            logpdf: continued_poisson_logpdf,
            sample: None,
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    // flatppl_core::LinkDensity: a law scored from the operand of its link.
    (
        "%density_bernoulli_logit",
        DistLowering {
            logpdf: bernoulli_logit_logpdf,
            sample: None,
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "%density_binomial_logit",
        DistLowering {
            logpdf: binomial_logit_logpdf,
            sample: None,
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "%density_poisson_log",
        DistLowering {
            logpdf: poisson_log_logpdf,
            sample: None,
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "%density_continued_poisson_log",
        DistLowering {
            logpdf: continued_poisson_log_logpdf,
            sample: None,
            touniform: None,
            broadcast: Broadcast::Elementwise,
        },
    ),
    (
        "%density_categorical_logit",
        DistLowering {
            logpdf: categorical_logit_logpdf,
            sample: None,
            touniform: None,
            broadcast: Broadcast::PerCell(&["eta"]),
        },
    ),
];

/// Look up a distribution's lowering by its constructor name (`"Normal"`,
/// …). `None` for an unregistered ctor — the caller turns that into a
/// precise [`EmitError`] (refuse-don't-mislower: a not-yet-implemented
/// distribution must never silently fall through to a wrong lowering).
pub fn lookup(ctor: &str) -> Option<&'static DistLowering> {
    REGISTRY
        .iter()
        .find(|(name, _)| *name == ctor)
        .map(|(_, dist)| dist)
}

/// Resolves a `builtin_logdensityof`/`builtin_sample` kernel's kwargs — its
/// `kernel_input`, a determinizer-built `record(%field name = value, …)`
/// (spec §07) — to already-[`Emitter::lower_node`]d [`Value`]s, one named
/// field at a time.
pub struct Params {
    kernel_input: NodeId,
    /// Scored node for shape checks and diagnostics. Sampling has no variate.
    variate: Option<NodeId>,
    /// Outer axes of a broadcasted scalar kernel; primitive samplers use flat lanes.
    sample_shape: Option<Vec<u64>>,
    /// The parameters by name when a per-cell callee builds the kernel input itself and
    /// takes them as operands, so no kernel-input node holds them.
    fields: Option<Vec<(String, NodeId)>>,
}

impl Params {
    /// Lower the kernel-input record field named `name` (e.g. `"mu"`,
    /// `"sigma"`) to a [`Value`]. Refuses if `name` is not a `%field` of the
    /// kernel-input record — an internal-contract violation (the
    /// determiniser always emits exactly the fields a ctor's registry entry
    /// expects), not a user-facing shape mismatch, but still reported via
    /// [`EmitError`] rather than panicking: a registry builder is reachable
    /// from an arbitrary FlatPDL `builtin_logdensityof` node, not only ones
    /// this crate's own determinizer built.
    pub fn get(&self, e: &mut Emitter, name: &str) -> Result<Value, EmitError> {
        let field = self.field_id(e, name)?;
        let mut value = e.lower_node(field)?;
        if let Some(shape) = &self.sample_shape
            && let MlirTy::Ranked(dims) = &value.ty
        {
            if dims.len() != shape.len()
                || dims
                    .iter()
                    .zip(shape)
                    .any(|(d, n)| *d != Some(1) && *d != Some(*n))
            {
                return Err(EmitError::at(
                    field,
                    "broadcast sample parameter shape mismatch",
                ));
            }
            let ty = MlirTy::Ranked(shape.iter().copied().map(Some).collect());
            if value.ty != ty {
                value = e.broadcast_in_dim(&value, &(0..dims.len() as u64).collect::<Vec<_>>(), ty);
            }
            let n = shape.iter().product();
            let flat = MlirTy::Ranked(vec![Some(n)]);
            if value.ty != flat {
                value = e.reshape(&value, flat);
            }
        }
        Ok(value)
    }

    /// The raw (pre-[`Emitter::lower_node`]) [`NodeId`] of the kernel-input
    /// record field named `name` — the structural half of [`Params::get`]
    /// (which lowers it to a [`Value`] immediately after this lookup), split
    /// out for a caller that needs to inspect a field BEFORE lowering it —
    /// e.g. [`uniform_logpdf`]'s `support`, a set expression like
    /// `interval(lo, hi)` with no tensor form of its own to lower (see
    /// [`Emitter::valueset_of`]'s doc comment).
    pub fn field_id(&self, e: &Emitter, name: &str) -> Result<NodeId, EmitError> {
        if let Some(fields) = &self.fields {
            return fields
                .iter()
                .find_map(|(n, value)| (n == name).then_some(*value))
                .ok_or_else(|| {
                    EmitError::at(
                        self.kernel_input,
                        format!("distribution parameter '{name}' missing from kernel input"),
                    )
                });
        }
        let field = match e.node(self.kernel_input) {
            Node::Call(c) => {
                // Two kernel-input shapes carry the params as named entries keyed
                // by field name: a plain `record(%field name val ...)`, and a
                // batched `broadcast(record, %kwarg name val, ...)` — the
                // per-observation kernel of a dotted `builtin_logdensityof.(Dist,
                // broadcast(record, ...), vec)` (§04 sec:broadcasting), whose
                // vector-valued fields drive the batched density. The plain form
                // uses `%field`; the broadcast form uses `%kwarg`.
                let is_broadcast_record = matches!(c.head, CallHead::Builtin(s) if e.resolve(s) == "broadcast")
                    && c.args.first().is_some_and(|&a| {
                        e.const_ref(a) == Some(ConstRef::Builtin(BuiltinId::Record))
                    });
                let want = if is_broadcast_record {
                    NamedKind::Kwarg
                } else {
                    NamedKind::Field
                };
                c.named
                    .iter()
                    .find_map(|n| (n.kind == want && e.resolve(n.name) == name).then_some(n.value))
            }
            _ => None,
        };
        field.ok_or_else(|| {
            EmitError::at(
                self.kernel_input,
                format!("distribution parameter '{name}' missing from kernel input"),
            )
        })
    }

    /// Scored node for density diagnostics, absent in sampling contexts.
    pub fn variate_id(&self) -> Result<NodeId, EmitError> {
        self.variate.ok_or_else(|| {
            EmitError::at(
                self.kernel_input,
                "no scored variate in this context (only builtin_logdensityof provides one)",
            )
        })
    }
}

/// The kernel-input field `name`, with the one-element `vector` wrapper a
/// BATCHED kernel input puts around a per-batch-constant parameter stripped off.
///
/// The determiniser lowers `iid(D(args), n)` to
/// `builtin_logdensityof.(D, broadcast(record, arg = [v]), variate_vec)` — §04
/// broadcasting makes the size-1 field shared by every batch element, and it is
/// the only shape a fan-out over ONE parameter node can produce. An arithmetic
/// builder never notices, because a `tensor<1xf32>` auto-broadcasts against the
/// batch. A builder that reads the field STRUCTURALLY does notice: `[S]` is not
/// a set, and `[p]` is not a rank-1 probability vector. This unwraps exactly one
/// such level, so the same builder serves both the scalar and the batched call.
///
/// A wrapper of length > 1 is a genuinely per-element parameter, which none of
/// these builders can express, so it is left alone and refuses downstream on its
/// own shape rather than being silently read as the first element.
fn unbatch_field_id(e: &Emitter, p: &Params, name: &str) -> Result<NodeId, EmitError> {
    let field = e.resolve_ref_one(p.field_id(e, name)?);
    Ok(e.sole_element(field))
}

/// Check the parameters of `ctor` in `p` against their declared value sets
/// before a builder reads them (see [`Emitter::check_parameter_domains`]). A
/// field the kernel input lacks is left to the builder's own refusal.
fn check_parameters(e: &mut Emitter, ctor: &str, p: &Params) -> Result<(), EmitError> {
    let (Some(names), Some(sets)) = (
        flatppl_infer::distribution_param_names(ctor),
        flatppl_infer::distribution_param_sets(ctor),
    ) else {
        return Ok(());
    };
    let fields = names
        .iter()
        .zip(sets)
        .filter_map(|(name, set)| Some((name.as_str(), p.field_id(e, name).ok()?, set)))
        .collect::<Vec<_>>();
    e.check_parameter_domains(ctor, &fields)
}

/// Score each variate cell with its own parameters, in one vectorized program:
/// the variate and every per-cell parameter enter the broadcast frame, a parameter
/// shared by every cell (a one-element `vector` wrapper) rides along, and the
/// distribution's own builder reads the cells through the frame.
fn score_per_cell(
    e: &mut Emitter,
    id: NodeId,
    ctor: &str,
    params: &Params,
    v: NodeId,
    names: &[&str],
) -> Result<Value, EmitError> {
    let dist = lookup(ctor)
        .ok_or_else(|| EmitError::at(id, format!("no lowering for distribution '{ctor}'")))?;
    let mut fields = Vec::with_capacity(names.len());
    let mut cells = Vec::with_capacity(names.len() + 1);
    for &name in names {
        let field = e.resolve_ref_one(params.field_id(e, name)?);
        let shared = unbatch_field_id(e, params, name)?;
        if shared == field {
            cells.push(field);
        }
        fields.push((name.to_string(), shared));
    }
    cells.push(v);
    let cell_params = Params {
        kernel_input: params.kernel_input,
        variate: Some(v),
        sample_shape: None,
        fields: Some(fields),
    };
    check_parameters(e, ctor, &cell_params)?;
    e.lower_broadcast_cells(id, &cells, |e, values| {
        let variate = values.last().expect("the variate is a cell").clone();
        let density = (dist.logpdf)(e, &cell_params, &variate)?;
        Ok(infinite_variate_scores_zero(e, dist, &variate, density))
    })
}

/// §03 "Note on infinities": `reals` admits `±inf` as legal values, but "the
/// reference measure is the ordinary Lebesgue measure on the finite-real part;
/// the points ±∞ carry zero Lebesgue mass". So `±inf` lies outside the support
/// of every elementwise density, each density tends to 0 there, and the
/// log-density is `-inf`. A formula such as `(k - 1) log(x) - rate x` gives
/// the IEEE artifact `inf - inf = NaN` instead. NaN stays NaN.
fn infinite_variate_scores_zero(
    e: &mut Emitter,
    dist: &DistLowering,
    variate: &Value,
    density: Value,
) -> Value {
    if !matches!(dist.broadcast, Broadcast::Elementwise)
        || variate.elem != ElemKind::Real
        || variate.ty != density.ty
    {
        return density;
    }
    // A fixed variate settles the guard at emission: finite cells keep their
    // folded density, and an all-infinite variate scores `-inf` outright.
    if let Some(cells) = e.fixed_finite_cells(variate) {
        if cells.iter().all(|&finite| finite) {
            return density;
        }
        if cells.iter().all(|&finite| !finite) {
            return e.constant_like(f64::NEG_INFINITY, &density);
        }
    }
    let magnitude = e.abs(variate);
    let inf = e.inf_like(variate);
    let infinite = e.compare("EQ", &magnitude, &inf);
    let zero = e.constant_like(f64::NEG_INFINITY, &density);
    e.select(&infinite, &zero, &density)
}

/// The broadcast-density entry point: `builtin_logdensityof.(Dist,
/// broadcast(record, …), variate_vec)`, called by
/// `Emitter::lower_broadcast`. Routes each distribution by the [`Broadcast`]
/// route its registry entry declares.
pub(crate) fn lower_logdensityof_batched(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let ctor = match args.first().map(|&d| e.node(d)) {
        Some(Node::Const(sym)) => e.resolve(*sym).to_string(),
        _ => {
            return Err(EmitError::at(
                id,
                "broadcast(builtin_logdensityof, …): distribution must be a bare constructor",
            ));
        }
    };
    let [_, kernel_input, v] = <[NodeId; 3]>::try_from(args).map_err(|_| {
        EmitError::at(
            id,
            format!(
                "builtin_logdensityof: expected 3 arguments, got {}",
                args.len()
            ),
        )
    })?;
    let params = Params {
        kernel_input,
        variate: Some(v),
        sample_shape: None,
        fields: None,
    };
    lower_logdensityof_batched_with(e, id, &ctor, params, v)
}

/// The batched density of a per-cell callee that builds the kernel input record itself
/// and takes its parameters as operands: `broadcast(fn(builtin_logdensityof(K,
/// record(p0 = _, ..), _)), a0, .., obs)`. `callee` stands for the kernel input in
/// diagnostics, and `fields` are the operands by parameter name. The result is that of the
/// spelling with the record as an operand.
pub(crate) fn lower_per_cell_density(
    e: &mut Emitter,
    id: NodeId,
    callee: NodeId,
    ctor: &str,
    fields: Vec<(String, NodeId)>,
    v: NodeId,
) -> Result<Value, EmitError> {
    let params = Params {
        kernel_input: callee,
        variate: Some(v),
        sample_shape: None,
        fields: Some(fields),
    };
    lower_logdensityof_batched_with(e, id, ctor, params, v)
}

fn lower_logdensityof_batched_with(
    e: &mut Emitter,
    id: NodeId,
    ctor: &str,
    params: Params,
    v: NodeId,
) -> Result<Value, EmitError> {
    let dist = lookup(ctor)
        .ok_or_else(|| EmitError::at(id, format!("no lowering for distribution '{ctor}'")))?;
    match dist.broadcast {
        Broadcast::Atom => {
            let atom = params.field_id(e, "value")?;
            e.lower_broadcast_cells(id, &[atom, v], |e, values| {
                let eq = e.dirac_tensor_equal(id, &values[0], &values[1])?;
                Ok(dirac_score(e, &eq))
            })
        }
        Broadcast::Elementwise => score_with(e, id, ctor, params, v),
        Broadcast::PerCell(names) => score_per_cell(e, id, ctor, &params, v, names),
        Broadcast::Batched(builder) => {
            check_parameters(e, ctor, &params)?;
            let value = e.lower_node(v)?;
            builder(e, &params, &value)
        }
    }
}

pub(crate) fn lower_logdensityof(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [kernel, kernel_input, v] = <[NodeId; 3]>::try_from(args).map_err(|_| {
        EmitError::at(
            id,
            format!(
                "builtin_logdensityof: expected 3 arguments, got {}",
                args.len()
            ),
        )
    })?;

    let ctor = match e.node(kernel) {
        Node::Const(sym) => e.resolve(*sym).to_string(),
        _ => {
            return Err(EmitError::at(
                kernel,
                "builtin_logdensityof: kernel must be a bare distribution constructor",
            ));
        }
    };
    let params = Params {
        kernel_input,
        variate: Some(v),
        sample_shape: None,
        fields: None,
    };
    score_with(e, id, &ctor, params, v)
}

fn score_with(
    e: &mut Emitter,
    id: NodeId,
    ctor: &str,
    params: Params,
    v: NodeId,
) -> Result<Value, EmitError> {
    let dist = lookup(ctor)
        .ok_or_else(|| EmitError::at(id, format!("no lowering for distribution '{ctor}'")))?;
    if ctor == "Dirac" {
        let atom = params.field_id(e, "value")?;
        let eq = e.dirac_equal(atom, v)?;
        return Ok(dirac_score(e, &eq));
    }
    check_parameters(e, ctor, &params)?;
    let value = e.lower_node(v)?;
    let density = (dist.logpdf)(e, &params, &value)?;
    Ok(infinite_variate_scores_zero(e, dist, &value, density))
}

/// `builtin_touniform(kernel, kernel_input, x)` (spec §07 "Measure kernel
/// evaluation primitives") — the canonical measurable transport of
/// `kernel(kernel_input)` to the standard uniform reference. For kernels of
/// univariate continuous measures this *is* the cumulative distribution
/// function `F`, evaluated at `x`; the determiniser emits it as the
/// truncation/normalisation normaliser `F(hi) - F(lo)` (e.g.
/// `normalize(truncate(Cauchy(0, 5), interval(0, inf)))`). Same call shape as
/// [`lower_logdensityof`] — `kernel` a bare `Const(ctor)` constructor,
/// `kernel_input` its kwargs record, `x` the transported value — dispatched to
/// `lookup(ctor).touniform`. Refuses precisely for a malformed call shape, an
/// unregistered ctor, or a registered ctor with **no** closed-form CDF builder
/// (spec §07: "use of an undefined transport function is a static error"):
/// refuse-don't-mislower, never a guessed transport.
pub(crate) fn lower_touniform(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [kernel, kernel_input, x] = <[NodeId; 3]>::try_from(args).map_err(|_| {
        EmitError::at(
            id,
            format!(
                "builtin_touniform: expected 3 arguments, got {}",
                args.len()
            ),
        )
    })?;

    let ctor = match e.node(kernel) {
        Node::Const(sym) => e.resolve(*sym).to_string(),
        _ => {
            return Err(EmitError::at(
                kernel,
                "builtin_touniform: kernel must be a bare distribution constructor",
            ));
        }
    };
    let dist = lookup(&ctor)
        .ok_or_else(|| EmitError::at(id, format!("no lowering for distribution '{ctor}'")))?;
    let cdf = dist.touniform.ok_or_else(|| {
        EmitError::at(
            id,
            format!("builtin_touniform (CDF) not defined for distribution '{ctor}'"),
        )
    })?;

    let params = Params {
        kernel_input,
        variate: Some(x),
        sample_shape: None,
        fields: None,
    };
    check_parameters(e, &ctor, &params)?;
    let value = e.lower_node(x)?;
    cdf(e, &params, &value)
}

/// Explicit closed-form subset of the §07 transports. Do not route an inverse
/// through `probit`: its `erf_inv` path has no qualified Enzyme derivative and
/// loses small f32 probabilities when forming `2p - 1`.
pub(crate) fn lower_transport(
    e: &mut Emitter,
    id: NodeId,
    head: &str,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    let [kernel, kernel_input, x] = <[NodeId; 3]>::try_from(args).map_err(|_| {
        EmitError::at(
            id,
            format!("{head}: expected 3 arguments, got {}", args.len()),
        )
    })?;
    let ctor = match e.node(kernel) {
        Node::Const(sym) => e.resolve(*sym).to_string(),
        _ => {
            return Err(EmitError::at(
                kernel,
                format!("{head}: kernel must be a bare distribution constructor"),
            ));
        }
    };
    if lookup(&ctor).is_none() {
        return Err(EmitError::at(
            id,
            format!("no lowering for distribution '{ctor}'"),
        ));
    }
    if !matches!(
        (head, ctor.as_str()),
        (
            "builtin_tonormal" | "builtin_fromnormal",
            "Normal" | "LogNormal"
        ) | ("builtin_fromuniform", "Cauchy" | "Exponential" | "Logistic")
    ) {
        return Err(EmitError::at(
            id,
            format!("{head}: transport for distribution '{ctor}' is unavailable or undefined"),
        ));
    }
    let p = Params {
        kernel_input,
        variate: Some(x),
        sample_shape: None,
        fields: None,
    };
    check_parameters(e, &ctor, &p)?;
    if head == "builtin_fromuniform" {
        let literal = match e.node(x) {
            Node::Lit(Scalar::Real(value)) => Some(*value),
            Node::Lit(Scalar::Int(value)) => Some(*value as f64),
            Node::Lit(Scalar::Bool(value)) => Some(u8::from(*value) as f64),
            _ => None,
        };
        if literal.is_some_and(|value| !(0.0..=1.0).contains(&value)) {
            return Err(EmitError::at(
                x,
                format!("{head}: uniform variate must be in [0, 1]"),
            ));
        }
    }
    let x = e.lower_node(x)?;
    if e.cell_ty(&x) != MlirTy::Scalar {
        return Err(EmitError::at(
            id,
            format!("{head}: {ctor} requires a scalar variate"),
        ));
    }
    let x = e.convert(&x, ElemKind::Real);
    let x = if head == "builtin_fromuniform" {
        let zero = e.scalar(0.0);
        let one = e.scalar(1.0);
        let lower = e.compare("GE", &x, &zero);
        let upper = e.compare("LE", &x, &one);
        let valid = e.and(&lower, &upper);
        e.record_runtime_error(&valid, 5);
        let safe = e.scalar(0.5);
        e.select(&valid, &x, &safe)
    } else {
        x
    };
    let scalar_param = |e: &mut Emitter, name: &str| -> Result<Value, EmitError> {
        let value = p.get(e, name)?;
        if e.cell_ty(&value) != MlirTy::Scalar {
            return Err(EmitError::at(
                id,
                format!("{head}: {ctor} parameter '{name}' must be scalar"),
            ));
        }
        Ok(e.convert(&value, ElemKind::Real))
    };
    match (head, ctor.as_str()) {
        ("builtin_tonormal", "Normal") => {
            let mu = scalar_param(e, "mu")?;
            let sigma = scalar_param(e, "sigma")?;
            let diff = e.sub(&x, &mu);
            Ok(e.div(&diff, &sigma))
        }
        ("builtin_fromnormal", "Normal") => {
            let mu = scalar_param(e, "mu")?;
            let sigma = scalar_param(e, "sigma")?;
            let scaled = e.mul(&sigma, &x);
            Ok(e.add(&mu, &scaled))
        }
        ("builtin_tonormal", "LogNormal") => {
            let mu = scalar_param(e, "mu")?;
            let sigma = scalar_param(e, "sigma")?;
            let zero = e.scalar(0.0);
            let positive = e.compare("GT", &x, &zero);
            let one = e.scalar(1.0);
            let safe = e.select(&positive, &x, &one);
            let log_x = e.log(&safe);
            let difference = e.sub(&log_x, &mu);
            let normal = e.div(&difference, &sigma);
            let outside = e.scalar(f64::NEG_INFINITY);
            let result = e.select(&positive, &normal, &outside);
            let nan = e.compare("NE", &x, &x);
            Ok(e.select(&nan, &x, &result))
        }
        ("builtin_fromnormal", "LogNormal") => {
            let mu = scalar_param(e, "mu")?;
            let sigma = scalar_param(e, "sigma")?;
            let scaled = e.mul(&sigma, &x);
            let exponent = e.add(&mu, &scaled);
            Ok(e.exp(&exponent))
        }
        ("builtin_fromuniform", "Exponential") => {
            let rate = scalar_param(e, "rate")?;
            let neg_x = e.neg(&x);
            let log = e.log1p(&neg_x);
            let neg_log = e.neg(&log);
            Ok(e.div(&neg_log, &rate))
        }
        ("builtin_fromuniform", "Logistic") => {
            let mu = scalar_param(e, "mu")?;
            let scale = scalar_param(e, "s")?;
            let z = e.logit(&x);
            let scaled = e.mul(&scale, &z);
            Ok(e.add(&mu, &scaled))
        }
        ("builtin_fromuniform", "Cauchy") => {
            let location = scalar_param(e, "location")?;
            let scale = scalar_param(e, "scale")?;
            Ok(cauchy_quantile(e, &location, &scale, &x))
        }
        _ => unreachable!("transport support checked above"),
    }
}

/// `builtin_sample(rng, ctor, kernel_input)` (`flatppl_determinizer::sample`'s
/// `build_sample_term`/`lower_shared_record_sample`): `rng` is the threaded
/// RNG-state argument (spec §07 rng ABI). It is lowered to the current key and
/// [`Emitter::set_cur_key`]-seeded BEFORE the distribution builder runs, so
/// every `Emitter::rng` draw the builder makes advances from it; after the
/// builder, the advanced key ([`Emitter::cur_key`]) is recorded on this node
/// ([`Emitter::record_sample_key`]) so a `get0(sample, 1)`/`get(sample, 2)`
/// projection can thread it onward (the `(value, new_rngstate)` pair's second
/// slot — see the `get0/get` arm in `emitter.rs`). `ctor` is a bare
/// distribution constructor or `broadcasted(ctor)` for one product of scalar
/// row laws; `kernel_input` is its kwargs record. Both reuse the registered
/// primitive sampler, retaining the row axes separately from the variate.
pub(crate) fn lower_sample(
    e: &mut Emitter,
    id: NodeId,
    args: &[NodeId],
) -> Result<Value, EmitError> {
    e.with_sample_builder(|e| lower_sample_inner(e, id, args))
}

fn lower_sample_inner(e: &mut Emitter, id: NodeId, args: &[NodeId]) -> Result<Value, EmitError> {
    if e.restrict_enzyme_compatible() {
        return Err(EmitError::at(
            id,
            "Enzyme restrictions require a deterministic query",
        ));
    }
    let [rng, ctor, kernel_input, size_args @ ..] = args else {
        return Err(EmitError::at(
            id,
            "builtin_sample expects RNG state, constructor and parameters",
        ));
    };
    let (rng, ctor, kernel_input) = (*rng, *ctor, *kernel_input);
    let (ctor, broadcasted) = match e.node(ctor) {
        Node::Call(call)
            if matches!(call.head, CallHead::Builtin(op) if e.resolve(op) == "broadcasted")
                && call.args.len() == 1 =>
        {
            (call.args[0], true)
        }
        _ => (ctor, false),
    };
    if broadcasted
        && size_args.is_empty()
        && let Node::Const(symbol) = e.node(ctor)
        && regression_broadcast::supports(e.resolve(*symbol))
    {
        let name = e.resolve(*symbol).to_owned();
        return regression_broadcast::sample(e, id, rng, &name, kernel_input);
    }
    let mut batch_shape = size_args
        .iter()
        .map(|&dim| match e.node(dim) {
            Node::Lit(Scalar::Int(n)) if *n > 0 => Ok(*n as u64),
            _ => Err(EmitError::at(
                dim,
                "builtin_sample fan-out dimensions must be positive integer literals",
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if broadcasted {
        if !size_args.is_empty() {
            return Err(EmitError::at(
                id,
                "IID copies of broadcasted kernels are not yet supported",
            ));
        }
        let Some(Type::Tuple(parts)) = e.type_of(id) else {
            return Err(EmitError::at(
                id,
                "broadcast sample requires known scalar cell and outer axes",
            ));
        };
        match parts.first() {
            Some(Type::Scalar(_)) => {}
            Some(Type::Array { shape, elem }) if matches!(elem.as_ref(), Type::Scalar(_)) => {
                batch_shape = shape
                    .iter()
                    .map(|dim| match dim {
                        flatppl_core::Dim::Static(n) => Ok(*n as u64),
                        _ => Err(EmitError::at(
                            id,
                            "broadcast sample requires static outer axes",
                        )),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            _ => {
                return Err(EmitError::at(
                    id,
                    "broadcast sample requires scalar outcome kernels",
                ));
            }
        }
    }
    let batch_n = if batch_shape.is_empty() {
        None
    } else {
        Some(
            batch_shape
                .iter()
                .try_fold(1u64, |n, &dim| n.checked_mul(dim))
                .ok_or_else(|| EmitError::at(id, "builtin_sample fan-out size overflows"))?,
        )
    };

    let ctor_name = match e.node(ctor) {
        Node::Const(sym) => e.resolve(*sym).to_string(),
        _ => {
            return Err(EmitError::at(
                ctor,
                "builtin_sample: ctor must be a bare distribution constructor",
            ));
        }
    };
    let restricted = RestrictedSample::from_tag(&ctor_name);
    let base = restricted.map_or(ctor_name.as_str(), |sample| sample.constructor());
    if broadcasted
        && !flatppl_infer::distribution_param_ranks(base)
            .is_some_and(|ranks| ranks.iter().all(|&rank| rank == 0))
    {
        // Vector parameters own event axes and need a dedicated lowering.
        return Err(EmitError::at(
            id,
            format!("broadcast sampling for '{ctor_name}' is not yet supported"),
        ));
    }
    let dist = lookup(base)
        .ok_or_else(|| EmitError::at(id, format!("no lowering for distribution '{ctor_name}'")))?;
    let sample = dist
        .sample
        .ok_or_else(|| EmitError::at(id, format!("no @sample lowering for '{ctor_name}'")))?;

    // Fan-out (iid) covers Tier 1 (elementwise) + Tier 2 (the Marsaglia–Tsang
    // rejection family, batched per-lane in `draw_gamma_batched`) — see
    // `FANOUT_SAFE`. Anything else (multivariate/vector-variate samplers, the
    // discrete `while`/inverse-CDF samplers) is not yet batch-shape-generic and
    // refuses here rather than mislower.
    if batch_n.is_some() && restricted.is_none() && !FANOUT_SAFE.contains(&base) {
        return Err(EmitError::at(
            id,
            format!(
                "fan-out (iid) @sample for '{ctor_name}' not yet supported \
                 (multivariate/discrete fan-out — deferred)"
            ),
        ));
    }

    // Seed the threaded key from this sample's rng arg (the source sample's
    // arg is pre-bound to `%key` by `modes::emit_sample`; a chained sample's
    // resolves to the previous sample's recorded advanced key).
    let key = e.lower_node(rng)?;
    e.set_cur_key(key);

    let params = Params {
        kernel_input,
        variate: None,
        sample_shape: broadcasted.then(|| batch_shape.clone()),
        fields: None,
    };
    if matches!(ctor_name.as_str(), "Categorical" | "Categorical0") {
        check_categorical_sample(e, &params)?;
    }
    check_parameters(e, base, &params)?;
    // Existing samplers consume a flat product batch. Restore its outer axes
    // after sampling, keeping the inner event axes and RNG advances unchanged.
    if let Some(n) = batch_n {
        e.set_batch_shape(vec![n]);
    }
    let result = match restricted {
        Some(kind) => restricted::sample(e, &params, kind),
        None => sample(e, &params),
    };
    e.clear_batch_shape();
    let mut value = result?;
    if batch_shape.len() > 1 {
        let MlirTy::Ranked(dims) = &value.ty else {
            return Err(EmitError::at(id, "iid sampler did not return a batch"));
        };
        if dims.first() != Some(&batch_n) {
            return Err(EmitError::at(
                id,
                "iid sampler returned the wrong batch size",
            ));
        }
        let mut shape: Vec<_> = batch_shape.iter().copied().map(Some).collect();
        shape.extend_from_slice(&dims[1..]);
        value = e.reshape(&value, MlirTy::Ranked(shape));
    }
    // §08 gives discrete distributions the domain `integers`. Some samplers
    // count in reals, so convert the result to the inferred outcome kind.
    if let Some(Type::Tuple(parts)) = e.type_of(id)
        && let Some(variate) = parts.first()
        && let Ok((_, elem)) = crate::types::mlir_type_of_ty(id, variate, e.dtype())
    {
        value = e.convert(&value, elem);
    }

    // Sampling uses temporary batch axes for the kernel. Once the draw is
    // complete, the requested iid dimensions are ordinary array axes.
    if !batch_shape.is_empty() && e.batch_rank(&value) != 0 {
        let rank = batch_shape.len();
        let mut layers = vec![rank];
        if let MlirTy::Ranked(dims) = &value.ty
            && dims.len() > rank
        {
            layers.push(dims.len() - rank);
        }
        value = e.axes_view(&value, Axes { batch: 0, layers });
    }

    // The builder advanced the key via `Emitter::rng`; record it for this
    // node's advanced-rng slot. Fan-out draws ONE `[n]` batch, so a fanned
    // sample records exactly one advanced key too (spec §07: a size-dims
    // builtin_sample returns one new_rngstate for the whole batch).
    let advanced = e.cur_key();
    e.record_sample_key(id, advanced);
    Ok(value)
}

/// Constructors whose `@sample` builder produces a `[n]` fanned iid draw with
/// one `rng_bit_generator` advance (spec §07 size dims), broadcasting its
/// scalar params over the batch. Two families qualify (each confirmed by
/// reading the builder below):
///
/// - Fan-out **Tier 1** — purely elementwise builders (only [`Emitter::rng`]
///   plus shape-preserving unary / [`Emitter::binary`] ops, and — since 10a's
///   auto-broadcasting [`Emitter::compare`]/[`Emitter::select`] — the
///   `select`-on-a-`compare` idiom too): Normal/Exponential/Uniform/Cauchy/
///   Logistic/Pareto/Weibull/Rayleigh/LogNormal (continuous); [`laplace_sample`] (its
///   `sgn(U - 1/2)` composed from that same `compare`/`select` pair); and two
///   DISCRETE samplers that happen to be straight-line elementwise rather than
///   `while`/unrolled — [`bernoulli_sample`] (`select(U < p, 1, 0)`) and
///   [`geometric_sample`] (`floor(log(U) / log(1 - p))`, the only Tier-1
///   builder needing [`Emitter::floor`], itself shape-preserving).
/// - Fan-out **Tier 2** — the Marsaglia–Tsang rejection family, batched via
///   [`draw_gamma_batched`]'s per-lane masked `stablehlo.while` (a
///   `tensor<n×i1>` accept mask redraws only rejected lanes): Gamma and every
///   reducer that composes it with elementwise ops — ChiSquared/StudentT/
///   InverseGamma/Beta/GeneralizedNormal. Each draws one masked `while` sized
///   to `[n]`. (This tier is what made [`Emitter::compare`]/[`Emitter::select`]
///   auto-broadcast a scalar operand over a `[n]` batch, like
///   [`Emitter::binary`] already did — GeneralizedNormal's per-lane sign and
///   the Gamma boost need it.)
/// - Fan-out **Tier 2 (multivariate)** — the two vector-variate samplers,
///   whose variate is itself a `d`-vector, so the fanned draw is a rank-2
///   `[m, d]` batch of iid draws:
///   - MvNormal ([`mvnormal_sample`]): one `rng_bit_generator` advance sized to
///     `[m, d]` (a genuine `tensor<m×d>` draw — the m rows are independent), one
///     shared `stablehlo.cholesky` on the `[d, d]` cov, and the row-wise affine
///     `mu + L·z_i` for all rows as a batched [`Emitter::batched_row_matvec`]
///     (`z · Lᵀ`), with `mu` broadcast across the rows.
///   - Dirichlet ([`dirichlet_sample`]): its per-component `g_j ~ Gamma(α_j, 1)`
///     unroll (one [`draw_gamma`] per component) fans out with NO rank-3
///     machinery — under the `[m]` fan-out shape each [`draw_gamma`] dispatches
///     to [`draw_gamma_batched`], yielding an `[m]` column per component. The
///     `d` columns stack on axis 0 ([`Emitter::vector`]) → `[d, m]`, reoriented
///     to `[m, d]` by ONE new [`Emitter::transpose`] (`dims = [1, 0]`), then
///     each row is normalized by its row-sum via
///     [`Emitter::reduce_sum_last_axis`] then broadcast then divide — so
///     `[m, d]`, each row a simplex, the m rows independent.
/// - Fan-out **Tier 3 (discrete, non-elementwise)** — two discrete samplers
///   whose scalar draw is NOT purely elementwise, so neither belongs on the
///   Tier-1 list above, yet each fans out cleanly without a `while`:
///   - Binomial ([`binomial_sample`]): its scalar draw already owns an inner
///     axis — the `n` Bernoulli trials it `reduce_sum`s to one count. The fanned
///     draw is a rank-2 `[m, n]` uniform batch (`m` independent variates, each
///     an `n`-Bernoulli row — a genuine `[m, n]` `rng_bit_generator` output, one
///     advance, rows independent) reduced over the INNER count axis to `[m]` by
///     the NEW [`Emitter::reduce_sum_last_axis`] (the outer `m` lanes survive,
///     unlike the scalar path's full [`Emitter::reduce_sum`]).
///   - Categorical/Categorical0 ([`draw_categorical`]): NO new primitive — one
///     scalar `U` becomes a `[m]` draw under the fan-out batch shape, and the
///     inverse-CDF unroll's running count is promoted to `[m]` by the
///     auto-broadcasting [`Emitter::compare`]/[`Emitter::select`]/
///     [`Emitter::add`] (a single-category `p` — an empty unroll — is lifted to
///     `[m]` explicitly, see [`draw_categorical`]).
/// - Fan-out **Tier 4 (discrete rejection `while`)** — [`draw_poisson`] uses
///   per-lane acceptance masks and loop-carried RNG state for both waiting-time
///   and PTRS sampling. The NegativeBinomial mixtures feed the `[m]` per-lane
///   rates from [`draw_gamma_batched`] into the same sampler.
///
/// Deliberately EXCLUDED (fan-out for these still refuses):
/// - The one `while` discrete sampler still not batched: Multinomial (a bounded
///   `while` over `n` Categorical draws) — its `while` shape is not covered by
///   the masked-lane loops. (Bernoulli/Geometric look like they belong on this
///   list too — they're discrete — but their builders are straight-line
///   elementwise, so they're Tier 1 above; Binomial and Categorical/Categorical0
///   are the discrete Tier-3 cases; Poisson and the NegativeBinomial mixtures
///   are the Tier-4 cases just admitted.)
const FANOUT_SAFE: &[&str] = &[
    "Dirac",
    "BernoulliLogitGLM",
    "BinomialLogitGLM",
    "CategoricalLogitGLM",
    "NormalGLM",
    "PoissonLogGLM",
    "NegativeBinomial2LogGLM",
    "StudentTGLM",
    "GammaLogGLM",
    "OrderedLogitGLM",
    "BetaLogitGLM",
    // Tier 1 (elementwise continuous)
    "Normal",
    "Exponential",
    "Uniform",
    "Cauchy",
    "Logistic",
    "Pareto",
    "Weibull",
    "Rayleigh",
    "LogNormal",
    "Laplace",
    // Tier 1 (elementwise discrete — straight-line, not while/unroll)
    "Bernoulli",
    "Geometric",
    // Tier 2 (batched Marsaglia–Tsang rejection — draw_gamma_batched)
    "Gamma",
    "ChiSquared",
    "StudentT",
    "InverseGamma",
    "Beta",
    "GeneralizedNormal",
    // Batched vector/matrix draws share parameters and retain independent lanes.
    "MvNormal",
    "Dirichlet",
    "Wishart",
    "InverseWishart",
    "LKJ",
    "LKJCholesky",
    // Tier 3 (batched discrete NON-elementwise — inner-axis reduce / broadcast):
    // each already owns (or lacks) an inner axis a plain `[m]` fan-out cannot
    // express, so neither is Tier 1. Binomial draws a rank-2 `[m, n]` uniform
    // (m lanes × n Bernoulli trials) reduced over the inner count axis to `[m]`
    // by `reduce_sum_last_axis` (see `binomial_sample`); Categorical/Categorical0
    // fan out with NO new primitive — their scalar-vs-batch running count is
    // promoted to `[m]` by the auto-broadcasting `compare`/`select`/`add`
    // (see `draw_categorical`).
    "Binomial",
    "Categorical",
    "Categorical0",
    // Tier 4: masked Poisson loops, also used by the Gamma–Poisson mixtures.
    "Poisson",
    "NegativeBinomial",
    "NegativeBinomial2",
    // Batched circular rejection.
    "VonMises",
    // Scalar HEP laws: analytic transforms, bracketed inversion, or masked rejection.
    "CrystalBall",
    "DoubleSidedCrystalBall",
    "Argus",
    "RelativisticBreitWigner",
    "Voigtian",
    "Landau",
    "BifurcatedNormal",
];

// ---- constrained-support masking -------------------------------------------

/// Mask a constrained-support continuous log-density to the measure-theoretic
/// `-inf` off-support (spec §08 "Variate domain and support": "outside the
/// support the density is zero"; a zero density is a `-inf` log-density). Two
/// distinct concerns, both handled here:
///
/// 1. **Value.** A distribution's density is only defined on its support; a
///    builder's closed-form log-density formula returns a finite but *wrong*
///    number (Exponential: `log(rate) - rate*x` at `x < 0`) or a `nan`
///    (anything reading `log(x)`/`log(1-x)`/`scale/x` off-support) there.
///    `superpose` mixtures make this observable: `logsumexp` evaluates *every*
///    mixand at the *same* point, so a `Gamma` mixand seen at a `Normal`
///    sibling's `x <= 0` must contribute `-inf` (density 0), never a wrong
///    number or a `nan` that poisons the whole sum.
///
/// 2. **Gradient (reverse-mode / HMC).** `stablehlo.select` is *elementwise*,
///    not short-circuit: a `nan` in the unused branch is discarded for the
///    forward VALUE but still poisons the reverse-mode gradient. So it is not
///    enough to wrap `select(in_support, formula(x), -inf)` around a `formula`
///    that still computes `log(x)` on a negative `x`. Instead the formula is
///    evaluated at `x' = select(in_support, x, safe)`, where `safe` is a
///    constant strictly inside the support — so no `log`/division in `body`
///    ever sees an off-support input, keeping BOTH the value and the gradient
///    `nan`-free — and only then masked: `select(in_support, body(x'), -inf)`.
///
/// `in_support` is an `i1` predicate at `v`'s shape (an [`Emitter::compare`]/
/// [`Emitter::and`] result); `safe` a constant in the support; `body` the
/// distribution's existing closed-form log-density, computed on the guarded
/// variate `x'` this passes it (NOT the raw `v`).
fn mask_support(
    e: &mut Emitter,
    v: &Value,
    in_support: &Value,
    safe: &Value,
    body: impl FnOnce(&mut Emitter, &Value) -> Result<Value, EmitError>,
) -> Result<Value, EmitError> {
    let v_safe = e.select(in_support, v, safe);
    let dens = body(e, &v_safe)?;
    let pos_inf = e.inf_like(&dens);
    let neg_inf = e.neg(&pos_inf);
    Ok(e.select(in_support, &dens, &neg_inf))
}

// ---- §08 Normal -------------------------------------------------------------

/// §08 Normal, verbatim: `log f = -log(sigma) - 1/2 * log(2*pi) - (x -
/// mu)^2 / (2*sigma^2)`.
///
/// Same op sequence/count as the plan's sketch (`e.neg(&{ let l =
/// e.log(&sigma); l })`, `e.div(&e.sub(v, &mu), &sigma)`, …) — each
/// intermediate is bound to its own `let` because `Emitter`'s op helpers all
/// take `&mut self`, and Rust does not allow two nested calls to mutably
/// borrow the same `e` within one expression (the sketch's nesting is
/// illustrative of the arithmetic, not literal executable Rust).
fn normal_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let mu = p.get(e, "mu")?;
    let sigma = p.get(e, "sigma")?;

    let log_sigma = e.log(&sigma);
    let neg_log_sigma = e.neg(&log_sigma);
    let c = e.scalar(-0.5 * (2.0 * std::f64::consts::PI).ln());

    let diff = e.sub(v, &mu);
    let z = e.div(&diff, &sigma);
    let half = e.scalar(-0.5);
    let z_sq = e.mul(&z, &z);
    let quad = e.mul(&half, &z_sq);

    let neg_log_sigma_plus_c = e.add(&neg_log_sigma, &c);
    Ok(e.add(&neg_log_sigma_plus_c, &quad))
}

/// Normal CDF (spec §07 `builtin_touniform` for a univariate continuous
/// kernel): `F(x) = ½·erfc(-(x − μ) / (σ·√2))`. `erfc(±inf) = {0, 2}` yields the
/// correct `F(±inf) = {1, 0}` limits, so the determiniser's `F(inf)`/`F(0)`
/// truncation normaliser evaluates without special-casing.
fn normal_cdf(e: &mut Emitter, p: &Params, x: &Value) -> Result<Value, EmitError> {
    let mu = p.get(e, "mu")?;
    let sigma = p.get(e, "sigma")?;
    if x.ssa == mu.ssa {
        // The interval normalizer evaluates the CDF at its own mean to
        // validate the parameters. Its finite result is always one half.
        let mu_abs = e.abs(&mu);
        let infinity = e.inf_like(&mu_abs);
        let finite_mean = e.compare("LT", &mu_abs, &infinity);
        let zero = e.scalar(0.0);
        let nonzero_scale = e.compare("NE", &sigma, &zero);
        let real_scale = e.compare("EQ", &sigma, &sigma);
        let valid_scale = e.and(&nonzero_scale, &real_scale);
        let valid = e.and(&finite_mean, &valid_scale);
        let half = e.scalar(0.5);
        let nan = e.scalar(f64::NAN);
        return Ok(e.select(&valid, &half, &nan));
    }

    let diff = e.sub(x, &mu);
    let z = e.div(&diff, &sigma);
    Ok(e.invprobit(&z))
}

/// §08 Normal's sampling transform, verbatim: `mu + sigma * Z`, `Z ~
/// Normal(0, 1)`. `Z` is drawn at `mu`'s own shape (`&mu.ty`) — the variate
/// shape a scalar or (later) vector-valued Normal draw needs, mirroring how
/// [`normal_logpdf`] reads its parameters via [`Params::get`]. Same
/// let-per-intermediate discipline as [`normal_logpdf`] (nested `&mut
/// Emitter` calls do not borrow-check) — the brief's `e.add(&mu,
/// &e.mul(&sigma, &z))` sketch is illustrative of the arithmetic, not
/// literal executable Rust.
fn normal_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let mu = p.get(e, "mu")?;
    let sigma = p.get(e, "sigma")?;

    let z = e.rng("NORMAL", &mu.ty);

    let sigma_z = e.mul(&sigma, &z);
    Ok(e.add(&mu, &sigma_z))
}

// ---- §08 Cauchy -------------------------------------------------------------

/// §08 Cauchy, verbatim: `log f = -log(pi) - log(gamma) - log(1 + ((x -
/// x0) / gamma)^2)`.
fn cauchy_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let location = p.get(e, "location")?;
    let scale = p.get(e, "scale")?;

    let neg_log_pi = e.scalar(-std::f64::consts::PI.ln());
    let log_scale = e.log(&scale);
    let neg_log_scale = e.neg(&log_scale);

    let diff = e.sub(v, &location);
    let z = e.div(&diff, &scale);
    let z_sq = e.mul(&z, &z);
    let one = e.scalar(1.0);
    let one_plus_z_sq = e.add(&one, &z_sq);
    let log_one_plus_z_sq = e.log(&one_plus_z_sq);
    let neg_log_one_plus_z_sq = e.neg(&log_one_plus_z_sq);

    let neg_log_pi_scale = e.add(&neg_log_pi, &neg_log_scale);
    Ok(e.add(&neg_log_pi_scale, &neg_log_one_plus_z_sq))
}

/// Cauchy CDF (spec §07 `builtin_touniform` for a univariate continuous
/// kernel): `F(x) = ½ + (1/π)·atan((x − x₀) / γ)`, with location `x₀` and scale
/// `γ`. `atan2(1, ∓inf) = {π, 0}` yields the correct `F(±inf) = {1, 0}` limits,
/// so the determiniser's `F(inf)`/`F(0)` truncation normaliser evaluates
/// without special-casing.
fn cauchy_cdf(e: &mut Emitter, p: &Params, x: &Value) -> Result<Value, EmitError> {
    let location = p.get(e, "location")?;
    let scale = p.get(e, "scale")?;

    let diff = e.sub(x, &location);
    let z = e.div(&diff, &scale);
    // F = 1/2 + atan(z)/π, written as atan2(1, -z)/π: left of the location
    // that is atan(1/|z|)/π, so the small left-tail mass does not round away
    // against 1/2. The constant `y = 1` never meets the origin, so the raw op
    // needs no gate from [`Emitter::atan2`].
    let one = e.constant_like(1.0, &z);
    let reflected = e.neg(&z);
    let angle = e.binary("stablehlo.atan2", &one, &reflected);
    let inv_pi = e.scalar(std::f64::consts::FRAC_1_PI);
    Ok(e.mul(&inv_pi, &angle))
}

/// The Cauchy quantile `location + scale · tan(π(u − ½))`, written as `∓cot(π·t)`
/// with `t = min(u, 1 − u)`, so a tail `u` near 0 or 1 keeps its precision.
/// `u = 0` and `1` give `∓inf`.
fn cauchy_quantile(e: &mut Emitter, location: &Value, scale: &Value, u: &Value) -> Value {
    let zero = e.scalar(0.0);
    let one = e.scalar(1.0);
    let half = e.scalar(0.5);
    let at_zero = e.compare("EQ", u, &zero);
    let at_one = e.compare("EQ", u, &one);
    let safe = e.select(&at_zero, &half, u);
    let safe = e.select(&at_one, &half, &safe);
    let lower = e.compare("LT", &safe, &half);
    let reflected = e.sub(&one, &safe);
    let tail = e.select(&lower, &safe, &reflected);
    let pi = e.scalar(std::f64::consts::PI);
    let angle = e.mul(&pi, &tail);
    let sine = e.sin(&angle);
    let cosine = e.cos(&angle);
    let cotangent = e.div(&cosine, &sine);
    let neg_cotangent = e.neg(&cotangent);
    let tangent = e.select(&lower, &neg_cotangent, &cotangent);
    let scaled = e.mul(scale, &tangent);
    let result = e.add(location, &scaled);
    let inf = e.inf_like(&result);
    let neg_inf = e.neg(&inf);
    let result = e.select(&at_zero, &neg_inf, &result);
    e.select(&at_one, &inf, &result)
}

/// §08 Cauchy's sampling transform `x0 + gamma * tan(pi * (U - 1/2))`, `U ~
/// Uniform(0, 1)`, through [`cauchy_quantile`]. `U` is drawn at `location`'s own
/// shape, mirroring [`normal_sample`]'s `&mu.ty` convention (the FIRST parameter
/// [`cauchy_logpdf`] itself reads).
fn cauchy_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let location = p.get(e, "location")?;
    let scale = p.get(e, "scale")?;

    let u = e.rng("UNIFORM", &location.ty);
    Ok(cauchy_quantile(e, &location, &scale, &u))
}

// ---- §08 Logistic -----------------------------------------------------------

/// §08 Logistic, verbatim: with `u = (x - mu) / s`, `log f = -u - log(s) -
/// 2 * log(1 + exp(-u))`.
fn lognormal_cdf(e: &mut Emitter, p: &Params, x: &Value) -> Result<Value, EmitError> {
    let zero = e.scalar(0.0);
    let positive = e.compare("GT", x, &zero);
    let one = e.scalar(1.0);
    let safe = e.select(&positive, x, &one);
    let log_x = e.log(&safe);
    let cdf = normal_cdf(e, p, &log_x)?;
    let result = e.select(&positive, &cdf, &zero);
    let nan = e.compare("NE", x, x);
    Ok(e.select(&nan, x, &result))
}

fn logistic_cdf(e: &mut Emitter, p: &Params, x: &Value) -> Result<Value, EmitError> {
    let mu = p.get(e, "mu")?;
    let scale = p.get(e, "s")?;
    let difference = e.sub(x, &mu);
    let z = e.div(&difference, &scale);
    Ok(e.invlogit(&z))
}

fn exponential_cdf(e: &mut Emitter, p: &Params, x: &Value) -> Result<Value, EmitError> {
    let rate = p.get(e, "rate")?;
    let zero = e.scalar(0.0);
    let nonnegative = e.max(x, &zero);
    let scaled = e.mul(&rate, &nonnegative);
    let negative = e.neg(&scaled);
    let survival_delta = e.expm1(&negative);
    Ok(e.neg(&survival_delta))
}

fn logistic_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let mu = p.get(e, "mu")?;
    let s = p.get(e, "s")?;

    let diff = e.sub(v, &mu);
    let u = e.div(&diff, &s);
    let neg_u = e.neg(&u);

    let log_s = e.log(&s);
    let neg_log_s = e.neg(&log_s);

    let exp_neg_u = e.exp(&neg_u);
    let one = e.scalar(1.0);
    let one_plus_exp_neg_u = e.add(&one, &exp_neg_u);
    let log_term = e.log(&one_plus_exp_neg_u);
    let two = e.scalar(2.0);
    let two_log_term = e.mul(&two, &log_term);
    let neg_two_log_term = e.neg(&two_log_term);

    let neg_u_minus_log_s = e.add(&neg_u, &neg_log_s);
    Ok(e.add(&neg_u_minus_log_s, &neg_two_log_term))
}

/// §08 Logistic's sampling transform, verbatim: `mu + s * log(U / (1 -
/// U))`, `U ~ Uniform(0, 1)`, drawn at `mu`'s own shape (mirrors
/// [`normal_sample`]).
fn logistic_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let mu = p.get(e, "mu")?;
    let s = p.get(e, "s")?;

    let one = e.scalar(1.0);
    let u = e.rng("UNIFORM", &mu.ty);

    let one_minus_u = e.sub(&one, &u);
    let ratio = e.div(&u, &one_minus_u);
    let log_ratio = e.log(&ratio);

    let s_log_ratio = e.mul(&s, &log_ratio);
    Ok(e.add(&mu, &s_log_ratio))
}

// ---- §08 Laplace ------------------------------------------------------------

/// §08 Laplace, verbatim: `log f = -log(2 * b) - |x - mu| / b`.
fn laplace_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let location = p.get(e, "location")?;
    let scale = p.get(e, "scale")?;

    let two = e.scalar(2.0);
    let two_b = e.mul(&two, &scale);
    let log_two_b = e.log(&two_b);
    let neg_log_two_b = e.neg(&log_two_b);

    let diff = e.sub(v, &location);
    let abs_diff = e.abs(&diff);
    let term = e.div(&abs_diff, &scale);
    let neg_term = e.neg(&term);

    Ok(e.add(&neg_log_two_b, &neg_term))
}

/// §08 Laplace's sampling transform, verbatim: `mu - b * sgn(U - 1/2) *
/// log(1 - 2 * |U - 1/2|)`, `U ~ Uniform(0, 1)`, drawn at `location`'s own
/// shape (mirrors [`normal_sample`]). `sgn(U - 1/2)` is composed via
/// [`Emitter::compare`]/[`Emitter::select`] (`+1` when `U - 1/2 >= 0`, else
/// `-1`) rather than a `stablehlo.sign` op — the task brief's own preferred
/// fallback (mirroring [`log_bessel_i0`]'s existing branch-via-`select`
/// idiom); the `U = 1/2` boundary is a measure-zero tie broken toward `+1`,
/// where `log(1 - 2*|U - 1/2|) = log(1) = 0` either way, so the branch
/// choice there is immaterial to the transform's value.
fn laplace_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let location = p.get(e, "location")?;
    let scale = p.get(e, "scale")?;

    let zero = e.scalar(0.0);
    let one = e.scalar(1.0);
    let u = e.rng("UNIFORM", &location.ty);

    let half = e.scalar(0.5);
    let centered = e.sub(&u, &half);

    let is_nonneg = e.compare("GE", &centered, &zero);
    let pos_one = e.scalar(1.0);
    let neg_one = e.scalar(-1.0);
    let sign = e.select(&is_nonneg, &pos_one, &neg_one);

    let abs_centered = e.abs(&centered);
    let two = e.scalar(2.0);
    let two_abs_centered = e.mul(&two, &abs_centered);
    let one_minus_two_abs = e.sub(&one, &two_abs_centered);
    let log_term = e.log(&one_minus_two_abs);

    let sign_log_term = e.mul(&sign, &log_term);
    let b_sign_log_term = e.mul(&scale, &sign_log_term);
    let neg_b_sign_log_term = e.neg(&b_sign_log_term);

    Ok(e.add(&location, &neg_b_sign_log_term))
}

// ---- §08 gamma-family / positive-support continuous batch -------------------
//
// Exponential/Gamma/Weibull/Rayleigh/Pareto/InverseGamma/ChiSquared/LogNormal,
// registered alongside Normal/Cauchy/Logistic/Laplace in `REGISTRY`.
// Gamma/InverseGamma/ChiSquared's log-forms need the log-gamma special
// function, `chlo.lgamma` ([`Emitter::lgamma`]); the others compose only the
// elementary-op helpers. Task 14 gives Exponential/Weibull/Pareto/LogNormal a
// straight-line inverse-CDF/reparam `@sample` builder (`sample: Some(..)`
// below); Gamma/InverseGamma/ChiSquared have no such closed-form inverse-CDF
// (their CDFs are the regularized incomplete gamma function, not invertible in
// closed form), so Task 15 gives them a rejection-based `@sample` builder
// instead — the shared Marsaglia–Tsang [`draw_gamma`] loop (see the Task-15
// rejection batch at the end of this file).

/// §08 Exponential, verbatim: `log f = log(rate) - rate * x`.
fn exponential_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let rate = p.get(e, "rate")?;

    // §08 Exponential support is `nonnegreals`: `-inf` off-support (a wrong
    // finite value otherwise, since the formula has no `log(x)` to `nan` on).
    let zero = e.scalar(0.0);
    let in_support = e.compare("GE", v, &zero);
    let safe = e.scalar(1.0);
    mask_support(e, v, &in_support, &safe, |e, v| {
        let log_rate = e.log(&rate);
        let rate_x = e.mul(&rate, v);
        let neg_rate_x = e.neg(&rate_x);

        Ok(e.add(&log_rate, &neg_rate_x))
    })
}

/// §08 Exponential's sampling transform, verbatim: `-log(U) / rate`, `U ~
/// Uniform(0, 1)`, drawn at `rate`'s own shape (mirrors [`normal_sample`]).
fn exponential_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let rate = p.get(e, "rate")?;

    let u = e.rng("UNIFORM", &rate.ty);

    let log_u = e.log(&u);
    let neg_log_u = e.neg(&log_u);
    Ok(e.div(&neg_log_u, &rate))
}

/// §08 Gamma, verbatim: `log f = shape * log(rate) - lgamma(shape) +
/// (shape - 1) * log(x) - rate * x`. Gamma's CDF has no closed-form inverse
/// (see the batch doc comment), so its `@sample` builder ([`gamma_sample`],
/// Task 15) is the Marsaglia–Tsang rejection loop [`draw_gamma`] rather than
/// a straight-line inverse-CDF.
fn gamma_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let shape = p.get(e, "shape")?;
    let rate = p.get(e, "rate")?;

    // §08 Gamma support is `posreals`: `-inf` off-support (`log(x)` would `nan`
    // at `x <= 0`); the formula is evaluated at a guarded `x > 0`.
    let zero = e.scalar(0.0);
    let in_support = e.compare("GT", v, &zero);
    let safe = e.scalar(1.0);
    mask_support(e, v, &in_support, &safe, |e, v| {
        let log_rate = e.log(&rate);
        let shape_log_rate = e.mul(&shape, &log_rate);

        let lgamma_shape = e.lgamma(&shape);
        let neg_lgamma_shape = e.neg(&lgamma_shape);

        let one = e.scalar(1.0);
        let shape_minus_one = e.sub(&shape, &one);
        let log_x = e.log(v);
        let shape_minus_one_log_x = e.mul(&shape_minus_one, &log_x);

        let rate_x = e.mul(&rate, v);
        let neg_rate_x = e.neg(&rate_x);

        let t1 = e.add(&shape_log_rate, &neg_lgamma_shape);
        let t2 = e.add(&t1, &shape_minus_one_log_x);
        Ok(e.add(&t2, &neg_rate_x))
    })
}

/// §08 Weibull, verbatim: with `u = x / scale`, `log f = log(shape) -
/// log(scale) + (shape - 1) * log(u) - u^shape`.
fn weibull_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let shape = p.get(e, "shape")?;
    let scale = p.get(e, "scale")?;

    // §08 Weibull support is `nonnegreals`: `-inf` off-support. `log(x/scale)`
    // would `nan` at `x <= 0` (and diverge at the measure-zero boundary `x = 0`
    // for `shape != 1`), so the formula is evaluated at a guarded `x > 0`.
    let zero = e.scalar(0.0);
    let in_support = e.compare("GT", v, &zero);
    let safe = e.scalar(1.0);
    mask_support(e, v, &in_support, &safe, |e, v| {
        let log_shape = e.log(&shape);
        let log_scale = e.log(&scale);
        let neg_log_scale = e.neg(&log_scale);

        let u = e.div(v, &scale);
        let log_u = e.log(&u);
        let one = e.scalar(1.0);
        let shape_minus_one = e.sub(&shape, &one);
        let shape_minus_one_log_u = e.mul(&shape_minus_one, &log_u);

        let u_pow_shape = e.pow(&u, &shape);
        let neg_u_pow_shape = e.neg(&u_pow_shape);

        let t1 = e.add(&log_shape, &neg_log_scale);
        let t2 = e.add(&t1, &shape_minus_one_log_u);
        Ok(e.add(&t2, &neg_u_pow_shape))
    })
}

/// §08 Weibull's sampling transform, verbatim: `scale * (-log(U))^(1 /
/// shape)`, `U ~ Uniform(0, 1)`, drawn at `shape`'s own shape (mirrors
/// [`normal_sample`]; `shape` here is the distribution PARAMETER, not a
/// [`crate::mlir::MlirTy`] — same overloaded English word [`weibull_logpdf`]
/// already lives with).
fn weibull_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let shape = p.get(e, "shape")?;
    let scale = p.get(e, "scale")?;

    let one = e.scalar(1.0);
    let u = e.rng("UNIFORM", &shape.ty);

    let log_u = e.log(&u);
    let neg_log_u = e.neg(&log_u);

    let inv_shape = e.div(&one, &shape);
    let powered = e.pow(&neg_log_u, &inv_shape);

    Ok(e.mul(&scale, &powered))
}

/// §08 Rayleigh: with `u = x / scale`, `log f = log(u) - log(scale) - u^2 / 2`,
/// the log of `x / scale^2 * exp(-x^2 / (2 scale^2))`.
fn rayleigh_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let scale = p.get(e, "scale")?;

    // §08 Rayleigh support is `nonnegreals`, and the density is 0 at `x = 0`.
    // The formula is evaluated at a guarded `x > 0`, so `x <= 0` gives `-inf`
    // through the mask instead of `log(0)` or `nan`.
    let zero = e.scalar(0.0);
    let in_support = e.compare("GT", v, &zero);
    let safe = e.scalar(1.0);
    mask_support(e, v, &in_support, &safe, |e, v| {
        let u = e.div(v, &scale);
        let log_u = e.log(&u);
        let log_scale = e.log(&scale);
        let neg_log_scale = e.neg(&log_scale);

        let u_sq = e.mul(&u, &u);
        let half = e.scalar(0.5);
        let half_u_sq = e.mul(&half, &u_sq);
        let neg_half_u_sq = e.neg(&half_u_sq);

        let t1 = e.add(&log_u, &neg_log_scale);
        Ok(e.add(&t1, &neg_half_u_sq))
    })
}

/// §08 Rayleigh's sampling transform: `scale * sqrt(-2 * log(U))`, `U ~
/// Uniform(0, 1)`, the inverse CDF of `1 - exp(-x^2 / (2 scale^2))` at `1 - U`.
/// Drawn at `scale`'s own shape (mirrors [`weibull_sample`]).
fn rayleigh_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let scale = p.get(e, "scale")?;

    let u = e.rng("UNIFORM", &scale.ty);

    let log_u = e.log(&u);
    let minus_two = e.scalar(-2.0);
    let radicand = e.mul(&minus_two, &log_u);
    let root = e.sqrt(&radicand);

    Ok(e.mul(&scale, &root))
}

/// §08 Pareto, verbatim: `log f = log(shape) + shape * log(scale) -
/// (shape + 1) * log(x)`.
fn pareto_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let shape = p.get(e, "shape")?;
    let scale = p.get(e, "scale")?;

    // §08 Pareto's density is defined only for `x >= x_m` (the `scale`
    // parameter, "the minimum value of the support"): `-inf` below `scale` (a
    // wrong finite value otherwise). `scale > 0`, so it is itself a valid
    // in-support guard value (`log(scale)` is finite).
    let in_support = e.compare("GE", v, &scale);
    mask_support(e, v, &in_support, &scale, |e, v| {
        let log_shape = e.log(&shape);
        let log_scale = e.log(&scale);
        let shape_log_scale = e.mul(&shape, &log_scale);

        let one = e.scalar(1.0);
        let shape_plus_one = e.add(&shape, &one);
        let log_x = e.log(v);
        let shape_plus_one_log_x = e.mul(&shape_plus_one, &log_x);
        let neg_shape_plus_one_log_x = e.neg(&shape_plus_one_log_x);

        let t1 = e.add(&log_shape, &shape_log_scale);
        Ok(e.add(&t1, &neg_shape_plus_one_log_x))
    })
}

/// §08 Pareto's sampling transform, verbatim: `scale * U^(-1 / shape)`
/// (the task brief's `x_m * U^(-1/alpha)`, spelled in this registry's own
/// `shape`/`scale` field names — see [`pareto_logpdf`]), `U ~ Uniform(0,
/// 1)`, drawn at `shape`'s own shape (mirrors [`normal_sample`]).
fn pareto_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let shape = p.get(e, "shape")?;
    let scale = p.get(e, "scale")?;

    let u = e.rng("UNIFORM", &shape.ty);

    let neg_one = e.scalar(-1.0);
    let neg_inv_shape = e.div(&neg_one, &shape);
    let powered = e.pow(&u, &neg_inv_shape);

    Ok(e.mul(&scale, &powered))
}

/// §08 InverseGamma, verbatim: `log f = shape * log(scale) - lgamma(shape) -
/// (shape + 1) * log(x) - scale / x`. Its `@sample` builder
/// ([`inverse_gamma_sample`], Task 15) is `1 / Gamma(shape, rate = scale)`,
/// on the shared [`draw_gamma`] rejection core (like Gamma, no closed-form
/// inverse-CDF — the batch doc comment).
fn inverse_gamma_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let shape = p.get(e, "shape")?;
    let scale = p.get(e, "scale")?;

    // §08 InverseGamma support is `posreals`: `-inf` off-support (`log(x)` and
    // `scale/x` would `nan`/diverge at `x <= 0`); formula guarded at `x > 0`.
    let zero = e.scalar(0.0);
    let in_support = e.compare("GT", v, &zero);
    let safe = e.scalar(1.0);
    mask_support(e, v, &in_support, &safe, |e, v| {
        let log_scale = e.log(&scale);
        let shape_log_scale = e.mul(&shape, &log_scale);

        let lgamma_shape = e.lgamma(&shape);
        let neg_lgamma_shape = e.neg(&lgamma_shape);

        let one = e.scalar(1.0);
        let shape_plus_one = e.add(&shape, &one);
        let log_x = e.log(v);
        let shape_plus_one_log_x = e.mul(&shape_plus_one, &log_x);
        let neg_shape_plus_one_log_x = e.neg(&shape_plus_one_log_x);

        let scale_over_x = e.div(&scale, v);
        let neg_scale_over_x = e.neg(&scale_over_x);

        let t1 = e.add(&shape_log_scale, &neg_lgamma_shape);
        let t2 = e.add(&t1, &neg_shape_plus_one_log_x);
        Ok(e.add(&t2, &neg_scale_over_x))
    })
}

/// §08 ChiSquared, verbatim: with `half_k = k / 2`, `log f = -half_k *
/// log(2) - lgamma(half_k) + (half_k - 1) * log(x) - x / 2`. `log(2)` is a
/// plain numeric constant (independent of `k`), so it is folded to a scalar
/// literal (`std::f64::consts::LN_2`) rather than emitted as its own
/// `stablehlo.log` — same reasoning as [`cauchy_logpdf`]'s `log(pi)` fold.
/// ChiSquared is `Gamma(k/2, 1/2)`, so its `@sample` builder
/// ([`chi_squared_sample`], Task 15) is exactly that reduction on the shared
/// [`draw_gamma`] rejection core.
fn chi_squared_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let k = p.get(e, "k")?;

    // §08 ChiSquared support is `posreals`: `-inf` off-support (`log(x)` would
    // `nan` at `x <= 0`); formula guarded at `x > 0`.
    let zero = e.scalar(0.0);
    let in_support = e.compare("GT", v, &zero);
    let safe = e.scalar(1.0);
    mask_support(e, v, &in_support, &safe, |e, v| {
        let half = e.scalar(0.5);
        let half_k = e.mul(&half, &k);

        let ln_two = e.scalar(std::f64::consts::LN_2);
        let half_k_ln_two = e.mul(&half_k, &ln_two);
        let neg_half_k_ln_two = e.neg(&half_k_ln_two);

        let lgamma_half_k = e.lgamma(&half_k);
        let neg_lgamma_half_k = e.neg(&lgamma_half_k);

        let one = e.scalar(1.0);
        let half_k_minus_one = e.sub(&half_k, &one);
        let log_x = e.log(v);
        let half_k_minus_one_log_x = e.mul(&half_k_minus_one, &log_x);

        let two = e.scalar(2.0);
        let x_over_two = e.div(v, &two);
        let neg_x_over_two = e.neg(&x_over_two);

        let t1 = e.add(&neg_half_k_ln_two, &neg_lgamma_half_k);
        let t2 = e.add(&t1, &half_k_minus_one_log_x);
        Ok(e.add(&t2, &neg_x_over_two))
    })
}

/// §08 LogNormal, verbatim: `log f = -log(x) - log(sigma) - 1/2 * log(2*pi) -
/// (log(x) - mu)^2 / (2*sigma^2)`. The quadratic term is composed exactly
/// like [`normal_logpdf`]'s (`z = (log(x) - mu) / sigma`, `-0.5 * z^2`), with
/// `log(x)` in place of `x` — and the same `log(x)` [`Value`] is reused for
/// both the leading `-log(x)` term and this quadratic term, rather than
/// calling [`Emitter::log`] on `v` a second time (each call emits a fresh
/// `stablehlo.log` op; unlike [`Emitter::lower_node`], these op helpers do
/// not memoize by FlatPDL `NodeId`).
fn lognormal_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let mu = p.get(e, "mu")?;
    let sigma = p.get(e, "sigma")?;

    // §08 LogNormal support is `posreals`: `-inf` off-support (`log(x)` would
    // `nan` at `x <= 0`); formula guarded at `x > 0`.
    let zero = e.scalar(0.0);
    let in_support = e.compare("GT", v, &zero);
    let safe = e.scalar(1.0);
    mask_support(e, v, &in_support, &safe, |e, v| {
        let log_x = e.log(v);
        let neg_log_x = e.neg(&log_x);

        let log_sigma = e.log(&sigma);
        let neg_log_sigma = e.neg(&log_sigma);

        let c = e.scalar(-0.5 * (2.0 * std::f64::consts::PI).ln());

        let diff = e.sub(&log_x, &mu);
        let z = e.div(&diff, &sigma);
        let neg_half = e.scalar(-0.5);
        let z_sq = e.mul(&z, &z);
        let quad = e.mul(&neg_half, &z_sq);

        let t1 = e.add(&neg_log_x, &neg_log_sigma);
        let t2 = e.add(&t1, &c);
        Ok(e.add(&t2, &quad))
    })
}

/// §08 LogNormal's sampling transform, verbatim: `exp(mu + sigma * Z)`, `Z ~
/// Normal(0, 1)` — [`normal_sample`]'s own transform, with a trailing
/// [`Emitter::exp`]. Drawn at `mu`'s own shape, same convention as
/// [`normal_sample`].
fn lognormal_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let mu = p.get(e, "mu")?;
    let sigma = p.get(e, "sigma")?;

    let z = e.rng("NORMAL", &mu.ty);

    let sigma_z = e.mul(&sigma, &z);
    let mu_plus_sigma_z = e.add(&mu, &sigma_z);
    Ok(e.exp(&mu_plus_sigma_z))
}

// ---- §08 remaining univariate continuous batch (Task 10) --------------------
//
// Uniform/Beta/StudentT/GeneralizedNormal/VonMises, registered alongside the
// rest of §08 in `REGISTRY`. Beta/StudentT/GeneralizedNormal need only
// `chlo.lgamma` and the elementary op helpers, same as Task 9's gamma-family
// batch. Uniform and VonMises are each a special case in their own way:
//
// - Uniform's `-log(lambda(S))` needs `S`'s statically-known LENGTH, not a
//   per-observation formula in `v` at all (`v` is unused: `S`-membership
//   itself is a separate concern the measure layer handles upstream via
//   `restrict`/`truncate`, same division of labour every other §08 builder
//   here already assumes — none of them re-check their own support either,
//   e.g. `gamma_logpdf` never checks `x > 0`). See [`uniform_logpdf`].
// - VonMises needs `log I_0(kappa)`, the log of the order-0 modified Bessel
//   function of the first kind — StableHLO/CHLO has NO Bessel op at all
//   (`chlo.bessel_i0e` does not exist; no pretty or generic form parses), so
//   [`log_bessel_i0`] inlines the Abramowitz & Stegun 9.8.1/9.8.2 rational
//   approximations instead of emitting a nonexistent op.
//
// Task 14 gives Uniform a straight-line `@sample` builder (`sample:
// Some(..)` below, reading the same statically-known interval bounds as
// [`uniform_logpdf`]); Beta/StudentT/GeneralizedNormal have no closed-form
// inverse-CDF (Beta and StudentT are gamma-ratio-family distributions, same
// limitation as Gamma/InverseGamma/ChiSquared above; GeneralizedNormal needs
// rejection sampling), so Task 15 gives all three a rejection-based `@sample`
// builder on the shared Marsaglia–Tsang [`draw_gamma`] core (see the Task-15
// batch at the end of this file). The VonMises sampler uses bounded-period
// rejection with a wrapped Cauchy envelope at higher concentrations.

/// The `(lo, hi)` bounds of a support `S`, when `S` is a closed-form
/// measurable interval: a plain `ValueSet::Interval(lo, hi)` with finite,
/// correctly-ordered bounds, or the named `unitinterval` (`[0, 1]`). Its
/// Lebesgue measure `lambda(S)` is then `hi - lo`. `None` for anything else —
/// `Unknown`/`Deferred` (the support's bounds are not static literals — spec
/// §03's `ValueSet::Interval` only ever holds compile-time-constant bounds,
/// never a parameter-dependent one), an unbounded set (`Reals`/`PosReals`/
/// `NonNegReals`/…, infinite Lebesgue measure — spec §08 requires `0 <
/// lambda(S) < infinity`), a discrete set, or a `CartProd`/`CartPow`/
/// `RecordSet` "box" shape: `Uniform`'s FlatPDL domain is hardcoded to
/// `scalar(real)` regardless of its support argument's shape (`crates/infer`'s
/// catalogue, `Distribution(domain: Scalar(Real), support: Structural, ...)`
/// — support is the only arg-dependent half), so a multi-dimensional support
/// set could never actually bind a usable variate downstream; refusing it
/// here rather than lowering a `-log(box-volume)` nobody could reach is the
/// refuse-don't-mislower call. [`uniform_logpdf`] and [`uniform_sample`] each
/// turn `None` into a precise refusal.
fn uniform_bounds(e: &Emitter, support: NodeId) -> Option<(f64, f64)> {
    let support = e.resolve_ref_one(support);
    // Named set constants carry no interval metadata; read their denotation.
    if e.const_ref(support) == Some(ConstRef::Builtin(BuiltinId::Unitinterval)) {
        return Some((0.0, 1.0));
    }
    match e.valueset_of(support)? {
        ValueSet::Interval(lo, hi) if lo.is_finite() && hi.is_finite() && hi > lo => {
            Some((*lo, *hi))
        }
        ValueSet::UnitInterval => Some((0.0, 1.0)),
        _ => None,
    }
}

fn dynamic_interval(
    e: &mut Emitter,
    support: NodeId,
    op: &str,
) -> Result<(Value, Value), EmitError> {
    let refuse = || {
        EmitError::at(
            support,
            format!("Uniform {op} needs a measurable interval/box support"),
        )
    };
    if !matches!(
        e.valueset_of(support),
        None | Some(ValueSet::Anything | ValueSet::Unknown | ValueSet::Deferred)
    ) {
        return Err(refuse());
    }
    let Node::Call(c) = e.node(e.resolve_ref_one(support)) else {
        return Err(refuse());
    };
    if !matches!(c.head, CallHead::Builtin(s) if e.resolve(s) == "interval") || c.args.len() != 2 {
        return Err(refuse());
    }
    let (lo, hi) = (c.args[0], c.args[1]);
    let lo = e.lower_node(lo)?;
    let hi = e.lower_node(hi)?;
    let lo = e.convert(&lo, ElemKind::Real);
    let hi = e.convert(&hi, ElemKind::Real);
    Ok((lo, hi))
}

/// §08 Uniform, verbatim: `log f = -log(lambda(S))` inside `S`, `S` the
/// `support` parameter, and §08's shared rule "outside the support the density
/// is zero" — so `-inf` off `S`. `support`'s raw kernel-input [`NodeId`] — not
/// its lowered [`Value`]: a set expression like `interval(lo, hi)` has no
/// tensor form of its own, see `Emitter::valueset_of`'s doc comment — is read
/// via [`unbatch_field_id`]. Static supports use [`uniform_bounds`]; a dynamic
/// interval keeps its endpoints live for values and differentiation.
///
/// §03 "Interval" makes `interval(lo, hi)` the CLOSED $[lo, hi]$, hence the
/// `GE`/`LE` guard rather than Beta's strict one: the constant density has no
/// `log(x)` to `nan` at an endpoint, so there is no reason to exclude it.
///
/// The mask is what makes this builder RANK-AGNOSTIC, and therefore batchable:
/// `in_support` carries the variate's shape and `Emitter::select` broadcasts
/// the rank-0 density constant onto it, so a batched
/// `iid(Uniform(S), n)` density is a rank-1 vector of `n` entries. Returning
/// the bare constant made the caller's `sum` count one term instead of `n`.
fn uniform_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let support = unbatch_field_id(e, p, "support")?;
    let (lo_c, hi_c, dens) = if let Some((lo, hi)) = uniform_bounds(e, support) {
        (e.scalar(lo), e.scalar(hi), e.scalar(-(hi - lo).ln()))
    } else {
        let (lo, hi) = dynamic_interval(e, support, "logpdf")?;
        let width = e.sub(&hi, &lo);
        let log_width = e.log(&width);
        let density = e.neg(&log_width);
        (lo, hi, density)
    };
    let above = e.compare("GE", v, &lo_c);
    let below = e.compare("LE", v, &hi_c);
    let in_support = e.and(&above, &below);

    // The [`mask_support`] tail, written out: this density is constant in v, so
    // there is no formula to feed a domain-safe variate to, and routing through
    // that helper would emit a `select` onto a `safe` value nothing reads.
    let pos_inf = e.inf_like(&dens);
    let neg_inf = e.neg(&pos_inf);
    Ok(e.select(&in_support, &dens, &neg_inf))
}

/// §08 Uniform's sampling transform, verbatim: `a + (b - a) * U`, `U ~
/// Uniform(0, 1)`, `[a, b]` the `support` interval — read exactly like
/// [`uniform_logpdf`] reads it (via [`Emitter::valueset_of`] +
/// [`uniform_bounds`]). Drawn at `MlirTy::Scalar`, not any kwarg's own shape:
/// `support` has no tensor form to read a shape from, and Uniform's FlatPDL
/// domain is hardcoded to `scalar(real)` regardless of `support`'s own shape
/// (see [`uniform_bounds`]'s doc comment). This is the `@sample` path, which
/// has no batched form, so it reads the field with [`Params::field_id`]
/// directly rather than through [`unbatch_field_id`].
fn uniform_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let support = p.field_id(e, "support")?;
    let u = e.rng("UNIFORM", &MlirTy::Scalar);
    let (a, width) = if let Some((lo, hi)) = uniform_bounds(e, support) {
        (e.scalar(lo), e.scalar(hi - lo))
    } else {
        let (lo, hi) = dynamic_interval(e, support, "sample")?;
        let width = e.sub(&hi, &lo);
        let zero = e.scalar(0.0);
        let inf = e.inf_like(&width);
        let positive = e.compare("GT", &width, &zero);
        let finite = e.compare("LT", &width, &inf);
        let valid = e.and(&positive, &finite);
        e.record_parameter_validity(&valid);
        (lo, width)
    };
    let width_u = e.mul(&width, &u);
    Ok(e.add(&a, &width_u))
}

/// §08 Beta: `log f = (alpha - 1) * log(x) + (beta - 1) * log(1 - x) -
/// log B(alpha, beta)`, with `log B` from [`Emitter::log_beta`]. Beta
/// is a ratio of Gammas, so its `@sample` builder ([`beta_sample`], Task 15)
/// is `X / (X + Y)` for `X ~ Gamma(alpha, 1)`, `Y ~ Gamma(beta, 1)` on the
/// shared [`draw_gamma`] rejection core (no closed-form inverse-CDF — the
/// gamma-family batch doc comment).
fn beta_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let alpha = p.get(e, "alpha")?;
    let beta = p.get(e, "beta")?;

    // §08 Beta support is `unitinterval`: `-inf` outside `0 < x < 1` (both
    // `log(x)` and `log(1 - x)` would `nan`); formula guarded to that interval
    // (the endpoints are a measure-zero boundary where `x^{a-1}` diverges for
    // `a < 1`, so the strict `<`/`>` guard also avoids a `nan` there).
    let zero = e.scalar(0.0);
    let one_bound = e.scalar(1.0);
    let above_zero = e.compare("GT", v, &zero);
    let below_one = e.compare("LT", v, &one_bound);
    let in_support = e.and(&above_zero, &below_one);
    let safe = e.scalar(0.5);
    mask_support(e, v, &in_support, &safe, |e, v| {
        let one = e.scalar(1.0);
        let alpha_minus_one = e.sub(&alpha, &one);
        let log_x = e.log(v);
        let t1 = e.mul(&alpha_minus_one, &log_x);

        // log1p(-x), not log(1 - x): rounding 1 - x costs an ulp that (beta - 1)
        // multiplies, and a small x loses most of its digits.
        let beta_minus_one = e.sub(&beta, &one);
        let neg_x = e.neg(v);
        let log_one_minus_x = e.log1p(&neg_x);
        let t2 = e.mul(&beta_minus_one, &log_one_minus_x);

        let log_beta = e.log_beta(&alpha, &beta);
        let t3 = e.add(&t1, &t2);
        Ok(e.sub(&t3, &log_beta))
    })
}

/// §08 StudentT, verbatim: with `half_nu_plus_one = (nu + 1) / 2`, `log f =
/// lgamma(half_nu_plus_one) - 1/2 * log(nu * pi) - lgamma(nu / 2) -
/// half_nu_plus_one * log(1 + x^2 / nu)`. `half_nu_plus_one` is computed once
/// and its [`Value`] reused for both `lgamma`'s argument and the trailing
/// term's coefficient — the spec's `(nu + 1) / 2` appears in both positions
/// verbatim, same reuse discipline as [`lognormal_logpdf`]'s shared `log(x)`.
/// StudentT is a Normal/ChiSquared ratio, so its `@sample` builder
/// ([`studentt_sample`], Task 15) is `Z / sqrt(V / nu)` for `Z ~ Normal(0, 1)`,
/// `V ~ ChiSquared(nu)` on the shared [`draw_gamma`] rejection core.
fn studentt_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let nu = p.get(e, "nu")?;

    let one = e.scalar(1.0);
    let half = e.scalar(0.5);

    let nu_plus_one = e.add(&nu, &one);
    let half_nu_plus_one = e.mul(&half, &nu_plus_one);
    let lgamma_a = e.lgamma(&half_nu_plus_one);

    let pi = e.scalar(std::f64::consts::PI);
    let nu_pi = e.mul(&nu, &pi);
    let log_nu_pi = e.log(&nu_pi);
    let half_log_nu_pi = e.mul(&half, &log_nu_pi);
    let neg_half_log_nu_pi = e.neg(&half_log_nu_pi);

    let half_nu = e.mul(&half, &nu);
    let lgamma_b = e.lgamma(&half_nu);
    let neg_lgamma_b = e.neg(&lgamma_b);

    let x_sq = e.mul(v, v);
    let x_sq_over_nu = e.div(&x_sq, &nu);
    let one_plus_x_sq_over_nu = e.add(&one, &x_sq_over_nu);
    let log_one_plus = e.log(&one_plus_x_sq_over_nu);
    let coef_log = e.mul(&half_nu_plus_one, &log_one_plus);
    let neg_coef_log = e.neg(&coef_log);

    let t1 = e.add(&lgamma_a, &neg_half_log_nu_pi);
    let t2 = e.add(&t1, &neg_lgamma_b);
    Ok(e.add(&t2, &neg_coef_log))
}

/// §08 GeneralizedNormal, verbatim: `log f = log(beta) - log(2 * alpha) -
/// lgamma(1 / beta) - (|x - mean| / alpha)^beta`. Its `@sample` builder
/// ([`generalized_normal_sample`], Task 15) is `mean + alpha * sgn(U - 1/2) *
/// Gamma(1/beta, 1)^(1/beta)` on the shared [`draw_gamma`] rejection core (no
/// closed-form inverse-CDF for a general shape exponent `beta`).
fn generalized_normal_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let mean = p.get(e, "mean")?;
    let alpha = p.get(e, "alpha")?;
    let beta = p.get(e, "beta")?;

    let log_beta = e.log(&beta);

    let two = e.scalar(2.0);
    let two_alpha = e.mul(&two, &alpha);
    let log_two_alpha = e.log(&two_alpha);
    let neg_log_two_alpha = e.neg(&log_two_alpha);

    let one = e.scalar(1.0);
    let inv_beta = e.div(&one, &beta);
    let lgamma_inv_beta = e.lgamma(&inv_beta);
    let neg_lgamma_inv_beta = e.neg(&lgamma_inv_beta);

    let diff = e.sub(v, &mean);
    let abs_diff = e.abs(&diff);
    let z = e.div(&abs_diff, &alpha);
    let z_pow_beta = e.pow(&z, &beta);
    let neg_z_pow_beta = e.neg(&z_pow_beta);

    let t1 = e.add(&log_beta, &neg_log_two_alpha);
    let t2 = e.add(&t1, &neg_lgamma_inv_beta);
    Ok(e.add(&t2, &neg_z_pow_beta))
}

/// §08 VonMises, verbatim: `log f = kappa * cos(x - mu) - log(2 * pi) -
/// log(I_0(kappa))`. `log(I_0(kappa))` is [`log_bessel_i0`]'s inlined
/// approximation (no `chlo.bessel_i0e` op exists — see the batch doc
/// comment).
fn von_mises_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let mu = p.get(e, "mu")?;
    let kappa = p.get(e, "kappa")?;
    let lo = e.scalar(-std::f64::consts::PI);
    let hi = e.scalar(std::f64::consts::PI);
    let above = e.compare("GE", v, &lo);
    let below = e.compare("LE", v, &hi);
    let supported = e.and(&above, &below);
    let safe = e.scalar(0.0);
    mask_support(e, v, &supported, &safe, |e, v| {
        let diff = e.sub(v, &mu);
        let cos_diff = e.cos(&diff);
        let kappa_cos = e.mul(&kappa, &cos_diff);

        let neg_log_two_pi = e.scalar(-(2.0 * std::f64::consts::PI).ln());

        let log_i0 = log_bessel_i0(e, &kappa);
        let neg_log_i0 = e.neg(&log_i0);

        let t1 = e.add(&kappa_cos, &neg_log_two_pi);
        Ok(e.add(&t1, &neg_log_i0))
    })
}

/// Double precision uses Cephes' scaled expansion; float32 retains the shorter
/// Abramowitz & Stegun 9.8.1/9.8.2 polynomials (accuracy about 1e-7).
/// CHLO has no `bessel_i0e` operation, so both paths emit ordinary arithmetic.
fn log_bessel_i0(e: &mut Emitter, kappa: &Value) -> Value {
    if matches!(e.dtype(), crate::Dtype::F64) {
        return bessel::log_i0(e, kappa);
    }
    let threshold = e.scalar(3.75);
    let is_small = e.compare("LT", kappa, &threshold);
    // Inactive operands still execute and participate in AD. In particular,
    // the large expansion must never divide by zero at the uniform limit.
    // Distinct interior values prevent simplification to min/max, whose tie
    // derivative would change the selected branch at the approximation split.
    let small_safe = e.scalar(1.0);
    let large_safe = e.scalar(8.0);
    let small_kappa = e.select(&is_small, kappa, &small_safe);
    let large_kappa = e.select(&is_small, &large_safe, kappa);

    // Small branch (A&S 9.8.1): t = (kappa / 3.75)^2, I_0 ~= a degree-6
    // polynomial in t (Horner form), then log.
    let ratio = e.div(&small_kappa, &threshold);
    let t_small = e.mul(&ratio, &ratio);
    let i0_small = horner(
        e,
        &t_small,
        &[
            1.0, 3.5156229, 3.0899424, 1.2067492, 0.2659732, 0.0360768, 0.0045813,
        ],
    );
    let log_i0_small = e.log(&i0_small);

    // Large branch (A&S 9.8.2): t = 3.75 / kappa, log I_0 = kappa -
    // 1/2 * log(kappa) + log(a degree-8 polynomial in t, Horner form).
    let t_large = e.div(&threshold, &large_kappa);
    let poly_large = horner(
        e,
        &t_large,
        &[
            0.39894228,
            0.01328592,
            0.00225319,
            -0.00157565,
            0.00916281,
            -0.02057706,
            0.02635537,
            -0.01647633,
            0.00392377,
        ],
    );
    let log_poly_large = e.log(&poly_large);
    let log_kappa = e.log(&large_kappa);
    let half = e.scalar(0.5);
    let half_log_kappa = e.mul(&half, &log_kappa);
    let neg_half_log_kappa = e.neg(&half_log_kappa);
    let kappa_minus_half_log_kappa = e.add(kappa, &neg_half_log_kappa);
    let log_i0_large = e.add(&kappa_minus_half_log_kappa, &log_poly_large);

    e.select(&is_small, &log_i0_small, &log_i0_large)
}

/// Horner-scheme evaluation, at `t`, of the polynomial whose
/// ascending-power coefficients are `coeffs` (`coeffs[0]` the constant
/// term): composes only [`Emitter::mul`]/[`Emitter::add`]/[`Emitter::scalar`]
/// — no raw op text — shared by [`log_bessel_i0`]'s two A&S rational-
/// approximation branches. Panics on an empty `coeffs` (an internal-caller
/// invariant — both [`log_bessel_i0`] call sites pass a fixed non-empty
/// literal array — mirroring this crate's other panic-on-bad-input helpers,
/// e.g. `Emitter::vector`'s empty-elems assert).
pub(crate) fn horner(e: &mut Emitter, t: &Value, coeffs: &[f64]) -> Value {
    let (&last, init) = coeffs
        .split_last()
        .expect("horner: coeffs must be non-empty");
    let mut acc = e.scalar(last);
    for &c in init.iter().rev() {
        let scaled = e.mul(&acc, t);
        let c_val = e.scalar(c);
        acc = e.add(&scaled, &c_val);
    }
    acc
}

// ---- §08 univariate discrete batch (Task 11) --------------------------------
//
// Bernoulli/Poisson/Binomial/Geometric/NegativeBinomial/NegativeBinomial2/
// Categorical/Categorical0, registered alongside the rest of §08 in
// `REGISTRY`. Their `@sample` builders (`sample: Some(..)`) land in Task 16's
// discrete batch at the end of this file, alongside Multinomial's and the
// finalized refuse-@sample set. Binomial needs `logC(n, k) = lgamma(n+1) -
// lgamma(k+1) - lgamma(n-k+1)`, inlined directly in [`binomial_logpdf`] (the
// task brief's general form; NegativeBinomial/NegativeBinomial2 below use
// their own already-lgamma-reduced log-forms instead, so this closed form
// has only the one call site — no shared helper). Poisson/NegativeBinomial/
// NegativeBinomial2 also need `log(k!) = lgamma(k+1)` directly. Categorical/
// Categorical0 are a special case in their own way, same division as
// Uniform/VonMises in the continuous batches above: their density is `log
// p_k`, a `get`/`get0` selector into the probability vector `p` rather than
// a per-observation formula built from arithmetic on `v` — see
// [`categorical_logpdf`]'s doc comment.

/// The smaller outcome probability q = invlogit(-|z|) is at most 1/2.
/// The more likely outcome has log mass log1p(-q), and the less likely
/// outcome's log mass is smaller by |z|, even after q underflows.
fn binary_logit_terms(e: &mut Emitter, z: &Value) -> (Value, Value) {
    let magnitude = e.abs(z);
    let log_odds = e.neg(&magnitude);
    if e.target() == crate::Target::Cpu && matches!(e.dtype(), Dtype::F64) {
        // x = exp(-|z|) lies in [0, 1]. Correct the rounding in 1+x before
        // using the vectorizable CPU log: log1p(x) = log(u) + log1p(error/u).
        // |error/u| <= eps, so replacing its log1p by error/u loses O(eps^2).
        // Keep u rounded; algebraic cancellation would discard small tails.
        let x = e.exp(&log_odds);
        let one = e.scalar(1.0);
        let sum = e.add(&one, &x);
        let sum = e.unary("stablehlo.optimization_barrier", &sum);
        let increment = e.sub(&sum, &one);
        let error = e.sub(&x, &increment);
        let correction = e.div(&error, &sum);
        let logarithm = e.log(&sum);
        let common = e.add(&logarithm, &correction);
        return (e.neg(&common), log_odds);
    }
    let small = e.invlogit(&log_odds);
    let minus_small = e.neg(&small);
    (e.log1p(&minus_small), log_odds)
}

/// A select would expand shared logits to the observation shape before
/// the nonlinear terms. Keep it when any lane might be outside support.
fn supported_logit(e: &mut Emitter, logit: &Value, supported: &Value) -> Value {
    if e.always_true(supported) {
        return logit.clone();
    }
    let zero = e.scalar(0.0);
    e.select(supported, logit, &zero)
}

/// The Bernoulli log mass at logit `logit` of a supported observation.
pub(crate) fn bernoulli_logit_score(
    e: &mut Emitter,
    logit: &Value,
    success: &Value,
    supported: &Value,
) -> Value {
    let z = supported_logit(e, logit, supported);
    let (common, log_odds) = binary_logit_terms(e, &z);
    let offset = bernoulli_offset(e, &z, success, &log_odds);
    e.add(&offset, &common)
}

pub(crate) fn bernoulli_offset(
    e: &mut Emitter,
    z: &Value,
    success: &Value,
    log_odds: &Value,
) -> Value {
    let zero = e.scalar(0.0);
    let nonnegative = e.compare("GE", z, &zero);
    let likely = e.compare("EQ", success, &nonnegative);
    e.select(&likely, &zero, log_odds)
}

/// A Bernoulli or Binomial success parameter: a probability, or its logit.
enum Success {
    Probability(Value),
    Logit(Value),
}

/// Select the observed probability before taking its log, including p=0 and p=1.
fn bernoulli_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let prob = p.get(e, "p")?;
    bernoulli_mass(e, Success::Probability(prob), v)
}

/// `Bernoulli(invlogit(eta))`: the log probability before it rounds to an endpoint.
fn bernoulli_logit_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let eta = p.get(e, "eta")?;
    bernoulli_mass(e, Success::Logit(eta), v)
}

fn bernoulli_mass(
    e: &mut Emitter,
    success_parameter: Success,
    v: &Value,
) -> Result<Value, EmitError> {
    let one = e.scalar(1.0);
    let zero = e.scalar(0.0);
    let success = e.compare("EQ", v, &one);
    let failure = e.compare("EQ", v, &zero);
    let supported = e.or(&success, &failure);
    // A probability written as invlogit(eta) in a form the link rules do not
    // reach, such as a broadcast callback, still scores from its logit.
    let success_parameter = match success_parameter {
        Success::Probability(prob) => match e.invlogit_operand(&prob) {
            Some(logit) => Success::Logit(logit),
            None => Success::Probability(prob),
        },
        logit => logit,
    };
    let score = match success_parameter {
        Success::Logit(logit) => bernoulli_logit_score(e, &logit, &success, &supported),
        Success::Probability(prob) => {
            let one_minus_p = e.sub(&one, &prob);
            let selected = e.select(&success, &prob, &one_minus_p);
            let safe = e.select(&supported, &selected, &one);
            e.log(&safe)
        }
    };
    Ok(outside_count_support(e, &supported, &score))
}

/// §08 Poisson uses the same expression as §09 ContinuedPoisson on its
/// integer domain, including the rate-zero limit. Share the stable arithmetic.
/// ContinuedPoisson extends it to real counts; Poisson is zero off the integers.
fn poisson_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let Some(whole) = whole_count(e, v) else {
        return continued_poisson_logpdf(e, p, v);
    };
    // Let the same support mask protect the score and its derivative.
    let outside = e.scalar(-1.0);
    let safe = e.select(&whole, v, &outside);
    continued_poisson_logpdf(e, p, &safe)
}

/// Whether a real-typed count `k` is a whole number, or `None` for an integer
/// variate, which is whole by type. §08 count densities have the domain
/// `integers`, so a real point with a fractional part has density zero.
fn whole_count(e: &mut Emitter, k: &Value) -> Option<Value> {
    if k.elem != ElemKind::Real {
        return None;
    }
    if let Some(x) = e.constant_real(k) {
        return Some(e.bool_value_const(x.fract() == 0.0));
    }
    let floor = e.floor(k);
    Some(e.compare("EQ", k, &floor))
}

/// The support of an integer-domain count density (§08: `nonnegintegers`, or
/// `interval(0, n)` for Binomial): a whole `k` with `0 <= k`, and `k <= upper`
/// when given. Returns
/// the in-support predicate and `k` with out-of-support lanes replaced by 0, an
/// in-support stand-in, so neither the score nor its unused derivative sees the
/// out-of-support point. Pair it with [`outside_count_support`].
fn count_support(e: &mut Emitter, k: &Value, upper: Option<&Value>) -> (Value, Value) {
    let zero = e.scalar(0.0);
    let above = e.compare("GE", k, &zero);
    let supported = match upper {
        Some(upper) => {
            let below = e.compare("LE", k, upper);
            e.and(&above, &below)
        }
        None => above,
    };
    let supported = match whole_count(e, k) {
        Some(whole) => e.and(&supported, &whole),
        None => supported,
    };
    let safe = e.select(&supported, k, &zero);
    (supported, safe)
}

/// `score` where `supported`, else `-inf`: the density is zero outside the support.
fn outside_count_support(e: &mut Emitter, supported: &Value, score: &Value) -> Value {
    let inf = e.inf_like(score);
    let outside = e.neg(&inf);
    e.select(supported, score, &outside)
}

/// A zero count of the less likely outcome can occur at an infinite logit.
/// Replace its unused log odds before multiplication.
pub(crate) fn binomial_logit_score(
    e: &mut Emitter,
    z: &Value,
    successes: &Value,
    failures: &Value,
) -> Value {
    let zero = e.scalar(0.0);
    let nonnegative = e.compare("GE", z, &zero);
    let (common, log_odds) = binary_logit_terms(e, z);
    let trials = e.add(successes, failures);
    let common = e.mul(&trials, &common);
    let count = e.select(&nonnegative, failures, successes);
    let empty = e.compare("EQ", &count, &zero);
    let safe = e.select(&empty, &zero, &log_odds);
    let linear = e.mul(&count, &safe);
    e.add(&linear, &common)
}

/// Guard each unused logarithm before differentiation. For probabilities
/// shared by many cells, guard the two endpoints once and mask the cells
/// that need the singular term. Keep both logs at the parameter shape.
pub(crate) fn binomial_probability_score(
    e: &mut Emitter,
    p: &Value,
    successes: &Value,
    failures: &Value,
    coefficients: &Value,
    support: Option<&Value>,
) -> Value {
    let shared = failures.ty != MlirTy::Scalar
        && (p.ty == MlirTy::Scalar
            || matches!(&p.ty, MlirTy::Ranked(dims) if dims.iter().all(|d| *d == Some(1)))
            || e.repeats_over(p, failures) && support.is_none_or(|s| e.always_true(s)));
    let zero = e.scalar(0.0);
    let one = e.scalar(1.0);
    let (p, skip_success, skip_failure) = if shared {
        (
            p.clone(),
            e.compare("EQ", p, &zero),
            e.compare("EQ", p, &one),
        )
    } else {
        let safe = if let Some(valid) = support {
            let half = e.scalar(0.5);
            e.select(valid, p, &half)
        } else {
            p.clone()
        };
        (
            safe,
            e.compare("EQ", successes, &zero),
            e.compare("EQ", failures, &zero),
        )
    };
    let safe = e.select(&skip_success, &one, &p);
    let log_p = e.log(&safe);
    let safe = e.select(&skip_failure, &zero, &p);
    let neg_p = e.neg(&safe);
    let log_q = e.log1p(&neg_p);
    let first = e.mul(successes, &log_p);
    let second = e.mul(failures, &log_q);
    let score = e.add(coefficients, &first);
    let score = e.add(&score, &second);
    if !shared {
        return score;
    }

    let has_success = e.compare("GT", successes, &zero);
    let has_failure = e.compare("GT", failures, &zero);
    let impossible_success = e.and(&skip_success, &has_success);
    let impossible_failure = e.and(&skip_failure, &has_failure);
    let impossible = e.or(&impossible_success, &impossible_failure);
    let inf = e.inf_like(&score);
    let outside = e.neg(&inf);
    e.select(&impossible, &outside, &score)
}

/// §08 Binomial: `log f = logC(n, k) + k * log(p) + (n - k) * log(1 - p)`,
/// with `logC(n, k) = -log1p(n) - log B(k + 1, n - k + 1)`, which equals
/// `lgamma(n+1) - lgamma(k+1) - lgamma(n-k+1)`. `n - k` is computed once and its
/// `Value` reused for both `logC`'s `log B` argument and the trailing
/// `(n-k) * log(1-p)` term — the spec's `n - k` appears in both positions
/// verbatim, same reuse discipline as [`lognormal_logpdf`]'s shared `log(x)`.
/// Its `@sample` builder is [`binomial_sample`] (Task 16) — the exact sum of
/// `n` Bernoulli indicators.
fn binomial_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let n = p.get(e, "n")?;
    let prob = p.get(e, "p")?;
    let parameter = binomial_probability(e, prob);
    binomial_mass(e, n, &parameter, v)
}

fn binomial_probability(e: &mut Emitter, prob: Value) -> Success {
    e.invlogit_operand(&prob)
        .map_or(Success::Probability(prob), Success::Logit)
}

/// `Binomial(n, invlogit(eta))`: the less likely outcome keeps its log odds.
fn binomial_logit_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    // The tag has no catalogue entry. Binomial's checks find its count `n`.
    check_parameters(e, "Binomial", p)?;
    let n = p.get(e, "n")?;
    let eta = p.get(e, "eta")?;
    binomial_mass(e, n, &Success::Logit(eta), v)
}

/// §08: log C(n,k) is finite on the integer support. Drop it only from
/// the two sides of an explicit difference. Each side still checks its
/// parameters and scores impossible observations as -inf before subtraction.
fn relative_binomial(
    e: &mut Emitter,
    (left, p): (&Params, &str),
    (right, q): (&Params, &str),
) -> Result<Option<Value>, EmitError> {
    // Let fixed-design grouping see the predictor before it is memoized.
    let n = left.get(e, "n")?;
    let k = e.lower_node(left.variate_id()?)?;
    let m = right.get(e, "n")?;
    let j = e.lower_node(right.variate_id()?)?;
    if n != m || k != j || n.elem != ElemKind::Int || k.elem != ElemKind::Int {
        return Ok(None);
    }
    // Keep compile-time coefficients and pooled fixed-data summaries.
    if e.fixed_scalar_at(&k, 0).is_some() && e.fixed_scalar_at(&n, 0).is_some() {
        return Ok(None);
    }
    let mut parameter = |params: &Params, name| -> Result<_, EmitError> {
        check_parameters(e, "Binomial", params)?;
        let value = params.get(e, name)?;
        Ok(if name == "p" {
            binomial_probability(e, value)
        } else {
            Success::Logit(value)
        })
    };
    let left = parameter(left, p)?;
    let right = parameter(right, q)?;
    let zero = e.scalar(0.0);
    let (supported, successes) = count_support(e, &k, Some(&n));
    let failures = e.sub(&n, &successes);
    let lhs = binomial_score(e, &left, &supported, &successes, &failures, &zero);
    let rhs = binomial_score(e, &right, &supported, &successes, &failures, &zero);
    if lhs.ty != rhs.ty || e.axes_of(&lhs) != e.axes_of(&rhs) {
        return Ok(None);
    }
    // Subtract before reduction so a small difference isn't lost between two large totals.
    let direct = e.sub(&lhs, &rhs);
    let (near, success, failure, pair) = close_binomial_terms(e, &left, &right);
    let pairs = e.min(&successes, &failures);
    let common = e.mul(&pairs, &pair);
    let extra = e.sub(&successes, &failures);
    let positive = e.compare("GT", &extra, &zero);
    let term = e.select(&positive, &success, &failure);
    let count = e.abs(&extra);
    let rest = e.mul(&count, &term);
    let score = e.add(&common, &rest);
    let use_ratio = e.and(&near, &supported);
    Ok(Some(e.select(&use_ratio, &score, &direct)))
}

// For t=(p-q)/(q(1-q)), the two probability ratios are 1+t(1-q)
// and 1-tq. Their product is 1+t(1-p-q): pair opposite outcomes
// before weighting so a balanced count retains the quadratic term.
fn close_binomial_terms(
    e: &mut Emitter,
    left: &Success,
    right: &Success,
) -> (Value, Value, Value, Value) {
    let one = e.scalar(1.0);
    let half = e.scalar(0.5);
    let zero = e.scalar(0.0);
    let (near, t, q, tail, balance) = match (left, right) {
        (Success::Probability(p), Success::Probability(q)) => {
            let tail = e.sub(&one, q);
            let limit = e.min(q, &tail);
            let limit = e.mul(&half, &limit);
            let d = e.sub(p, q);
            let gap = e.abs(&d);
            let near = e.compare("LT", &gap, &limit);
            let d = e.select(&near, &d, &zero);
            let q = e.select(&near, q, &half);
            let tail = e.sub(&one, &q);
            let variance = e.mul(&q, &tail);
            let t = e.div(&d, &variance);
            let centered = e.sub(&tail, &q);
            let balance = e.sub(&centered, &d);
            (near, t, q, tail, balance)
        }
        _ => {
            // In a mixed pair, logit(p)=2 atanh(2p-1) around the centre.
            let mut logit = |parameter: &Success| match parameter {
                Success::Logit(z) => e.convert(z, ElemKind::Real),
                Success::Probability(p) => {
                    let offset = e.sub(p, &half);
                    let centered = e.add(&offset, &offset);
                    let magnitude = e.abs(&centered);
                    let central = e.compare("LT", &magnitude, &half);
                    let safe = e.select(&central, &centered, &zero);
                    let half_logit = e.atanh(&safe);
                    let z = e.add(&half_logit, &half_logit);
                    let outside = e.inf_like(&z);
                    e.select(&central, &z, &outside)
                }
            };
            let x = logit(left);
            let y = logit(right);
            // Write the shift in odds as expm1(x-y) without rounding either tail.
            let d = e.sub(&x, &y);
            let gap = e.abs(&d);
            let near = e.compare("LT", &gap, &half);
            let d = e.select(&near, &d, &zero);
            let shift = e.expm1(&d);
            let q = e.invlogit(&y);
            let opposite = e.neg(&y);
            let tail = e.invlogit(&opposite);
            let change = e.mul(&q, &shift);
            let denominator = e.add(&one, &change);
            let t = e.div(&shift, &denominator);
            let variance = e.mul(&q, &tail);
            let d = e.mul(&variance, &t);
            let centered = e.mul(&opposite, &half);
            let centered = e.tanh(&centered);
            let balance = e.sub(&centered, &d);
            (near, t, q, tail, balance)
        }
    };
    let first = e.mul(&t, &tail);
    let second = e.mul(&t, &q);
    let second = e.neg(&second);
    let pair = e.mul(&t, &balance);
    (near, e.log1p(&first), e.log1p(&second), e.log1p(&pair))
}

fn binomial_mass(
    e: &mut Emitter,
    n: Value,
    success_parameter: &Success,
    v: &Value,
) -> Result<Value, EmitError> {
    let fixed_log_choose = e.fold_log_choose(&n, v);
    let zero = e.scalar(0.0);
    let (supported, v) = count_support(e, v, Some(&n));
    let one = e.scalar(1.0);

    let n_minus_k = e.sub(&n, &v);
    // logC(n, k) = -log1p(n) - log B(k + 1, n - k + 1): no large log-gammas cancel.
    let log_choose_nk = fixed_log_choose.unwrap_or_else(|| {
        let k_plus_one = e.add(&v, &one);
        let n_minus_k_plus_one = e.add(&n_minus_k, &one);
        let log_beta = e.log_beta(&k_plus_one, &n_minus_k_plus_one);
        let log1p_n = e.log1p(&n);
        let neg_log1p_n = e.neg(&log1p_n);
        let coefficient = e.sub(&neg_log1p_n, &log_beta);
        // C(n, 0) and C(n, n) are one. Roundoff here can erase either logit tail.
        let no_successes = e.compare("EQ", &v, &zero);
        let no_failures = e.compare("EQ", &n_minus_k, &zero);
        let endpoint = e.or(&no_successes, &no_failures);
        e.select(&endpoint, &zero, &coefficient)
    });

    Ok(binomial_score(
        e,
        success_parameter,
        &supported,
        &v,
        &n_minus_k,
        &log_choose_nk,
    ))
}

fn binomial_score(
    e: &mut Emitter,
    parameter: &Success,
    supported: &Value,
    k: &Value,
    failures: &Value,
    coefficient: &Value,
) -> Value {
    let score = match parameter {
        Success::Logit(logit) => {
            let safe = supported_logit(e, logit, supported);
            let term = binomial_logit_score(e, &safe, k, failures);
            e.add(coefficient, &term)
        }
        Success::Probability(p) => {
            binomial_probability_score(e, p, k, failures, coefficient, Some(supported))
        }
    };
    outside_count_support(e, supported, &score)
}

/// §09 `RelativisticBreitWigner(mean, width)` on `x > 0`:
/// `log f = -log M - log((x² - m²)² + m²Γ²)` with §09's closed form
/// `M = π·√(m² + γ) / (2√2·m·Γ·γ)`, `γ = √(m²(m² + Γ²))`. Outside the support
/// `posreals` the density is zero (§08's shared rule).
fn relativistic_breit_wigner_logpdf(
    e: &mut Emitter,
    p: &Params,
    v: &Value,
) -> Result<Value, EmitError> {
    let m = p.get(e, "mean")?;
    let width = p.get(e, "width")?;
    let zero = e.scalar(0.0);
    let in_support = e.compare("GT", v, &zero);
    let safe = e.scalar(1.0);
    mask_support(e, v, &in_support, &safe, |e, v| {
        let m_sq = e.mul(&m, &m);
        let width_sq = e.mul(&width, &width);
        let m_sq_plus_width_sq = e.add(&m_sq, &width_sq);
        let gamma_sq = e.mul(&m_sq, &m_sq_plus_width_sq);
        let gamma = e.sqrt(&gamma_sq);
        let m_sq_plus_gamma = e.add(&m_sq, &gamma);
        let root = e.sqrt(&m_sq_plus_gamma);
        let pi = e.scalar(std::f64::consts::PI);
        let numerator = e.mul(&pi, &root);
        let two_sqrt2 = e.scalar(2.0 * std::f64::consts::SQRT_2);
        let m_width = e.mul(&m, &width);
        let m_width_gamma = e.mul(&m_width, &gamma);
        let denominator = e.mul(&two_sqrt2, &m_width_gamma);
        let mass = e.div(&numerator, &denominator);
        let log_mass = e.log(&mass);

        let x_sq = e.mul(v, v);
        let gap = e.sub(&x_sq, &m_sq);
        let gap_sq = e.mul(&gap, &gap);
        let m_sq_width_sq = e.mul(&m_sq, &width_sq);
        let shape = e.add(&gap_sq, &m_sq_width_sq);
        let log_shape = e.log(&shape);
        let total = e.add(&log_mass, &log_shape);
        Ok(e.neg(&total))
    })
}

/// §09 `BifurcatedNormal(mean, sigmaL, sigmaR)`:
/// `log f = log √(2/π) - log(σL + σR) - (x - μ)² / (2σ²)`, with `σ = σL` left of
/// the mean and `σR` from it on.
fn bifurcated_normal_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let mean = p.get(e, "mean")?;
    let sigma_l = p.get(e, "sigmaL")?;
    let sigma_r = p.get(e, "sigmaR")?;
    let diff = e.sub(v, &mean);
    let zero = e.scalar(0.0);
    let on_left = e.compare("LT", &diff, &zero);
    let sigma = e.select(&on_left, &sigma_l, &sigma_r);
    let z = e.div(&diff, &sigma);
    let z_sq = e.mul(&z, &z);
    let neg_half = e.scalar(-0.5);
    let exponent = e.mul(&neg_half, &z_sq);
    let sigma_sum = e.add(&sigma_l, &sigma_r);
    let log_sigma_sum = e.log(&sigma_sum);
    let log_coef = e.scalar((2.0 / std::f64::consts::PI).sqrt().ln());
    let normalized = e.sub(&log_coef, &log_sigma_sum);
    Ok(e.add(&normalized, &exponent))
}

/// §09 `ContinuedPoisson(rate)` — the continuous extension of Poisson to the
/// reals, density `λ^x·e^{-λ}/Γ(x+1)` for `x ≥ 0` w.r.t. `Lebesgue(reals)`. In
/// log form, verbatim: `x·log(rate) − rate − lgamma(x + 1)`. That is
/// [`poisson_logpdf`]'s expression with §09's stated continuation already in
/// place — the Poisson factorial read as `Γ(x+1)` — so a non-integer `x` (an
/// Asimov dataset, a HistFactory effective count) scores instead of being a
/// counting-measure category error.
///
/// §09 makes this measure NOT normalized and NOT a probability measure, so
/// there is no normalizing constant to derive, and `sample` stays `None`: §09
/// says `rand(ContinuedPoisson(rate), rstate)` is not a well-defined operation
/// in FlatPPL.
///
/// Masked to `nonnegreals`, §09's stated support, per §08's shared rule
/// "outside the support the density is zero". The mask is not cosmetic: `Γ` has
/// poles at the non-positive integers, so the raw formula returns a finite but
/// WRONG value on `-1 < x < 0` and a `+inf`/`nan` at `x = -1, -2, …`, and
/// `stablehlo.select` is elementwise — a `nan` in the unused branch survives
/// into the reverse-mode gradient. [`mask_support`] evaluates the formula at a
/// guarded variate first, which keeps both the value and the gradient clean.
/// §09 also permits rate zero: its density limit is one at zero and zero
/// elsewhere. Guard the logarithm before selecting that boundary value.
///
/// Rank-agnostic, hence [`Broadcast::Elementwise`]: every parameter read is a
/// [`Params::get`] and the mask carries the variate's shape, exactly as
/// [`uniform_logpdf`]'s does. That is what lets HistFactory's staterror
/// constraint — `functionof(hepphys.ContinuedPoisson.(mcstat .* mcstat_tau))`,
/// one dotted per-bin density the determiniser keeps axis-native rather than
/// unrolling — reach StableHLO at all; without it every HistFactory model
/// carrying a `staterror` refused as "not rank-agnostic".
fn continued_poisson_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    poisson_score(e, p, v, false)
}

// Use the saddle-point form sooner when the calculation folds at compile time.
// Near the mode, x log(rate) - rate - log(x!) loses precision in f32.
// Relative scores must use the same cutoff on both sides of the subtraction.
fn poisson_cutoff(e: &mut Emitter, x: &Value, rate: &Value, relative: bool) -> Value {
    let fold =
        !relative && matches!(e.dtype(), Dtype::F32) && e.is_literal(rate) && e.is_literal(x);
    e.scalar(if fold { 16.0 } else { 64.0 })
}

fn poisson_score(
    e: &mut Emitter,
    p: &Params,
    v: &Value,
    relative: bool,
) -> Result<Value, EmitError> {
    let zero = e.scalar(0.0);
    let in_support = e.compare("GE", v, &zero);
    // A mapped body or opaque container need not have reached link extraction.
    // Score the log rate directly before exp can round it to zero.
    let mut field = p.field_id(e, "rate")?;
    // iid wraps each shared parameter once per observation axis.
    if let MlirTy::Ranked(axes) = &v.ty {
        for _ in axes {
            let Some(Node::Call(c)) = e.definition(field) else {
                break;
            };
            let (CallHead::Builtin(BuiltinId::Vector), &[cell]) = (c.head, &*c.args) else {
                break;
            };
            field = cell;
        }
    }
    if let Some(eta) = link_argument(e, field, BuiltinId::Exp) {
        let eta = e.lower_node(eta)?;
        return poisson_log_score(e, &eta, v, &in_support, relative);
    }
    let rate = p.get(e, "rate")?;
    if let Some(eta) = e.log_operand(&rate) {
        return poisson_log_score(e, &eta, v, &in_support, relative);
    }
    let safe = e.scalar(1.0);
    let integer_ratio = relative && v.elem == ElemKind::Int;
    mask_support(e, v, &in_support, &safe, |e, v| {
        let zero_rate = e.compare("EQ", &rate, &zero);
        let safe_rate = e.select(&zero_rate, &safe, &rate);
        let neg_rate = e.neg(&rate);

        let regular = if integer_ratio {
            let log_rate = e.log(&safe_rate);
            // k log(rate) cannot overflow for an integer k and finite rate.
            // Nearby rates are paired in relative::close_poisson.
            let product = e.mul(v, &log_rate);
            e.sub(&product, &safe_rate)
        } else {
            // Small counts retain the direct formula without saddle-point overhead.
            let cutoff = poisson_cutoff(e, v, &rate, relative);
            let large = e.compare("GE", v, &cutoff);
            // Guard unused branches before arithmetic: select alone cannot prevent
            // an overflowing lgamma or singular reciprocal from poisoning AD.
            let small_x = e.select(&large, &safe, v);
            let small_rate = e.select(&large, &safe, &safe_rate);
            let large_x = e.select(&large, v, &cutoff);
            let log_x = e.log(&large_x);
            // Logarithms of the rate alone stay hoistable out of a batch over the
            // variate. Large lanes select safe_rate, so it stands for large_rate.
            let log_rate = e.log(&safe_rate);
            let log_x_over_rate = log_ratio(e, &large_x, &log_x, &safe_rate, &log_rate);
            let x_log_rate = e.mul(&small_x, &log_rate);
            let small = poisson_small_logpdf(e, &small_x, &x_log_rate, &small_rate, relative);

            let large_rate = e.select(&large, &safe_rate, &cutoff);
            let stable =
                poisson_large_logpdf(e, &large_x, &large_rate, &log_x, &log_x_over_rate, relative);
            e.select(&large, &stable, &small)
        };
        let zero_variate = e.compare("EQ", v, &zero);
        let inf = e.inf(MlirTy::Scalar);
        let neg_inf = e.neg(&inf);
        // At x=0 the log-density is -rate, including its boundary derivative.
        let boundary = e.select(&zero_variate, &neg_rate, &neg_inf);
        Ok(e.select(&zero_rate, &boundary, &regular))
    })
}

/// `ContinuedPoisson(exp(eta))`, scored from the log rate `eta`. The rate's log
/// is `eta` itself, so no `log(exp(eta))` round trip loses it. Once `exp(eta)`
/// overflows, the exact log density is below the range and rounds to -inf; at
/// `eta = +inf` the rate is `inf`, a legal parameter whose log mass at a finite
/// count is -inf. At `eta = -inf` the rate is zero, as in
/// [`continued_poisson_logpdf`].
fn continued_poisson_log_logpdf(
    e: &mut Emitter,
    p: &Params,
    v: &Value,
) -> Result<Value, EmitError> {
    let eta = p.get(e, "eta")?;
    let zero = e.scalar(0.0);
    let in_support = e.compare("GE", v, &zero);
    poisson_log_score(e, &eta, v, &in_support, false)
}

/// `Poisson(exp(eta))`: [`continued_poisson_log_logpdf`] on the integers, as
/// [`poisson_logpdf`] is on [`continued_poisson_logpdf`].
fn poisson_log_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let eta = p.get(e, "eta")?;
    // Match the source product's integer support test before widening.
    let zero = e.int_value_const(0);
    let in_support = e.compare("GE", v, &zero);
    let in_support = match whole_count(e, v) {
        Some(whole) => e.and(&in_support, &whole),
        None => in_support,
    };
    poisson_log_score(e, &eta, v, &in_support, false)
}

/// The Poisson log mass at log rate `eta`, `x*eta - exp(eta) - lgamma(x + 1)`,
/// where `in_support`, else -inf.
///
/// A reverse pass multiplies the cotangent of `exp(eta)` by `exp(eta)`. Where
/// every use of an exp is unused, that cotangent is zero, and zero times an
/// overflowed exp is nan. So the lane where `exp(eta)` overflows scores
/// `-exp(eta)`, its value there, and keeps that exp live. Every other exp and
/// the large-count path read eta only where `exp(eta)` stays finite.
fn poisson_log_score(
    e: &mut Emitter,
    eta: &Value,
    v: &Value,
    in_support: &Value,
    relative: bool,
) -> Result<Value, EmitError> {
    let zero = e.scalar(0.0);
    let safe = e.scalar(1.0);
    let integer_ratio = relative && v.elem == ElemKind::Int;
    mask_support(e, v, in_support, &safe, |e, v| {
        let inf = e.inf(MlirTy::Scalar);
        let neg_inf = e.neg(&inf);
        let zero_rate = e.compare("EQ", eta, &neg_inf);
        let rate_eta = e.select(in_support, eta, &zero);
        let rate = e.exp(&rate_eta);
        let neg_rate = e.neg(&rate);
        let overflow = e.compare("EQ", &rate, &inf);
        let overflow_or_zero = e.or(&overflow, &zero_rate);
        let finite_eta = e.select(&overflow_or_zero, &zero, eta);
        let regular = if integer_ratio {
            let product = e.mul(v, &finite_eta);
            e.sub(&product, &rate)
        } else {
            let cutoff = poisson_cutoff(e, v, eta, relative);
            let large = e.compare("GE", v, &cutoff);
            let small_x = e.select(&large, &safe, v);
            let x_eta = e.mul(&small_x, &finite_eta);
            let small = poisson_small_logpdf(e, &small_x, &x_eta, &rate, relative);
            let large_x = e.select(&large, v, &cutoff);
            let log_x = e.log(&large_x);
            let log_cutoff = e.log(&cutoff);
            let large_eta = e.select(&large, &finite_eta, &log_cutoff);
            let large_rate = if e.target() == crate::Target::Cpu {
                // Reuse exp(eta) on the active lanes. The guarded log rate is
                // zero at either boundary and log(cutoff) for small counts.
                let finite_rate = e.select(&overflow_or_zero, &safe, &rate);
                e.select(&large, &finite_rate, &cutoff)
            } else {
                // Separate exponentials let XLA fuse each GPU branch independently.
                e.exp(&large_eta)
            };
            let log_x_over_rate = e.sub(&log_x, &large_eta);
            let stable =
                poisson_large_logpdf(e, &large_x, &large_rate, &log_x, &log_x_over_rate, relative);
            e.select(&large, &stable, &small)
        };
        let zero_variate = e.compare("EQ", v, &zero);
        // At x=0 the log-density is -rate, including its boundary derivative.
        let boundary = e.select(&zero_variate, &neg_rate, &neg_inf);
        let score = e.select(&zero_rate, &boundary, &regular);
        Ok(e.select(&overflow, &neg_rate, &score))
    })
}

/// Only a difference at the same count can omit the finite log factorial.
fn poisson_small_logpdf(
    e: &mut Emitter,
    x: &Value,
    product: &Value,
    rate: &Value,
    relative: bool,
) -> Value {
    if relative {
        return e.sub(product, rate);
    }
    let one = e.scalar(1.0);
    let x_plus_one = e.add(x, &one);
    let lgamma_x1 = e.lgamma(&x_plus_one);
    let score = e.sub(product, rate);
    e.sub(&score, &lgamma_x1)
}

/// Loader's saddle-point form: -D(x, rate) - log(2*pi*x)/2 - Stirling(x).
/// Five Stirling terms at x >= 16 have absolute truncation error < 1.1e-16
/// (DLMF 5.11.1 and 5.11(ii)). All operations remain pointwise/broadcastable.
fn poisson_large_logpdf(
    e: &mut Emitter,
    x: &Value,
    rate: &Value,
    log_x: &Value,
    log_x_over_rate: &Value,
    relative: bool,
) -> Value {
    if relative {
        let deviance = e.native_products(|e| poisson_deviance(e, x, rate, log_x_over_rate));
        return e.neg(&deviance);
    }
    let one = e.scalar(1.0);
    let inverse = e.div(&one, x);
    let inverse2 = e.mul(&inverse, &inverse);
    let correction = horner(
        e,
        &inverse2,
        &[
            1.0 / 12.0,
            -1.0 / 360.0,
            1.0 / 1260.0,
            -1.0 / 1680.0,
            1.0 / 1188.0,
        ],
    );
    let correction = e.mul(&inverse, &correction);
    let deviance = e.native_products(|e| poisson_deviance(e, x, rate, log_x_over_rate));
    let half = e.scalar(0.5);
    let half_log_x = e.mul(&half, log_x);
    let constant = e.scalar(-0.5 * (2.0 * std::f64::consts::PI).ln());
    let result = e.sub(&constant, &half_log_x);
    let result = e.sub(&result, &correction);
    e.sub(&result, &deviance)
}

/// x*log(x/rate) + rate - x without cancellation near x=rate.
/// Loader (2002), equation 7 and the deviance series. For |v| < 0.1, eight
/// odd terms leave < 6e-19 relative truncation error against the leading term.
fn poisson_deviance(e: &mut Emitter, x: &Value, rate: &Value, log_x_over_rate: &Value) -> Value {
    let zero = e.scalar(0.0);
    let difference = e.sub(x, rate);
    let half = e.scalar(0.5);
    let half_x = e.mul(&half, x);
    let half_rate = e.mul(&half, rate);
    let midpoint = e.add(&half_x, &half_rate);
    let v = e.div(&difference, &midpoint);
    let v = e.mul(&v, &half);
    let abs_v = e.abs(&v);
    let threshold = e.scalar(0.1);
    let near = e.compare("LT", &abs_v, &threshold);
    let v = e.select(&near, &v, &zero);
    let v2 = e.mul(&v, &v);
    let series = horner(
        e,
        &v2,
        &[
            1.0 / 3.0,
            1.0 / 5.0,
            1.0 / 7.0,
            1.0 / 9.0,
            1.0 / 11.0,
            1.0 / 13.0,
            1.0 / 15.0,
            1.0 / 17.0,
        ],
    );
    let x_v = e.mul(x, &v);
    let two = e.scalar(2.0);
    let twice_x_v = e.mul(&two, &x_v);
    let tail = e.mul(&v2, &series);
    let tail = e.mul(&twice_x_v, &tail);
    let leading = e.mul(&difference, &v);
    let close = e.add(&leading, &tail);
    let far = e.mul(x, log_x_over_rate);
    let far = e.sub(&far, &difference);
    e.select(&near, &close, &far)
}

/// `log(a / b)` for positive normal `a` and `b`, without forming the ratio.
/// Subtracting `log(a)` and `log(b)` would cancel two large logarithms, so
/// split off exact powers of two first:
/// `log(a / b) = log(a_m) - log(b_m) + (n_a - n_b) ln 2`. The mantissa
/// logarithms stay below ln(2)/2 in magnitude, so the rounding bound matches
/// that of a direct `log(a / b)`. Each split depends on one operand only, so a rate-only
/// split hoists out of a batch over the variate. `log_a` and `log_b` only
/// choose the exponents and may be rounded.
fn log_ratio(e: &mut Emitter, a: &Value, log_a: &Value, b: &Value, log_b: &Value) -> Value {
    let (a_mantissa, a_exponent) = split_exponent(e, a, log_a);
    let (b_mantissa, b_exponent) = split_exponent(e, b, log_b);
    let log_a = e.log(&a_mantissa);
    let log_b = e.log(&b_mantissa);
    let mantissas = e.sub(&log_a, &log_b);
    let exponents = e.sub(&a_exponent, &b_exponent);
    // Cody-Waite split of ln 2: the high part has trailing zero bits, so its
    // product with an exponent difference is exact.
    let (high, low) = match e.dtype() {
        Dtype::F32 => (0.693_145_751_953_125, 1.428_606_820_309_417_2e-6),
        Dtype::F64 => (6.931_471_803_691_238e-1, 1.908_214_929_270_587_7e-10),
    };
    let ln2_high = e.scalar(high);
    let ln2_low = e.scalar(low);
    let high = e.mul(&exponents, &ln2_high);
    let low = e.mul(&exponents, &ln2_low);
    let sum = e.add(&high, &mantissas);
    e.add(&sum, &low)
}

/// `(m, n)` with `x = m * 2^n` exactly, `n` an integer and `m` in
/// [sqrt(1/2), sqrt(2)) up to the rounding of `log_x`. The scale `2^-n` is built from integer bits; the
/// path to it starts at `floor`, so it carries no derivative and
/// `d log(m) / dx = 1 / x`.
fn split_exponent(e: &mut Emitter, x: &Value, log_x: &Value) -> (Value, Value) {
    let (mantissa_bits, bias) = match e.dtype() {
        Dtype::F32 => (23, 127),
        Dtype::F64 => (52, 1023),
    };
    let inverse_ln2 = e.scalar(std::f64::consts::LOG2_E);
    let log2_x = e.mul(log_x, &inverse_ln2);
    let half = e.scalar(0.5);
    let log2_x = e.add(&log2_x, &half);
    let exponent = e.floor(&log2_x);
    // Keep 2^-n a normal number.
    let lowest = e.scalar(f64::from(1 - bias));
    let highest = e.scalar(f64::from(bias - 1));
    let exponent = e.max(&exponent, &lowest);
    let exponent = e.min(&exponent, &highest);
    let n = e.convert(&exponent, ElemKind::Int);
    let bias_value = e.int_value_const(i64::from(bias));
    let scale_exponent = e.sub(&bias_value, &n);
    let shift = e.int_value_const(mantissa_bits);
    let scale_bits = e.binary("stablehlo.shift_left", &scale_exponent, &shift);
    let scale = e.bitcast(&scale_bits, ElemKind::Real);
    (e.mul(x, &scale), exponent)
}

/// §06 Dirac scores the whole variate: log-density 0 at the atom and -inf elsewhere.
/// Record dispatch precedes tensor lowering; the dedicated broadcast path
/// establishes batch axes before reducing event axes, including scalar iid
/// mixtures. Sampling remains the identity [`dirac_sample`].
fn dirac_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let value = p.get(e, "value")?;
    let eq = e.dirac_tensor_equal(p.variate_id()?, &value, v)?;
    Ok(dirac_score(e, &eq))
}

fn dirac_score(e: &mut Emitter, eq: &Value) -> Value {
    let zero = e.scalar(0.0);
    let pos_inf = e.inf(MlirTy::Scalar);
    let neg_inf = e.neg(&pos_inf);
    e.select(eq, &zero, &neg_inf)
}

/// §06 Dirac's sampling transform: `rand(Dirac(value = v), rng)` returns the
/// atom `v` deterministically, consuming NO randomness — the point mass is
/// supported only at `v`, so a draw is `v` with probability 1. The builder
/// simply lowers the `value` param and returns it; it makes no [`Emitter::rng`]
/// call, so [`lower_sample`]'s post-builder [`Emitter::cur_key`] is the seeded
/// key untouched — the `(value, new_rngstate)` pair threads the RNG state
/// through unchanged (spec §07 rng ABI: a deterministic draw advances no key).
fn dirac_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let point = p.get(e, "value")?;
    let Some(batch) = e.batch_shape() else {
        return Ok(point);
    };
    // A broadcast already carries its own points. An iid draw repeats
    // the same whole event along the new sample axes without using the key.
    let event: &[_] = match &point.ty {
        MlirTy::Scalar => &[],
        MlirTy::Ranked(_) if p.sample_shape.is_some() => return Ok(point),
        MlirTy::Ranked(shape) => shape,
        _ => {
            return Err(EmitError::at(
                p.kernel_input,
                "iid point sampling requires a tensor value",
            ));
        }
    };
    let mut shape: Vec<_> = batch.into_iter().map(Some).collect();
    let start = shape.len() as u64;
    shape.extend_from_slice(event);
    let axes: Vec<_> = (start..shape.len() as u64).collect();
    Ok(e.broadcast_in_dim(&point, &axes, MlirTy::Ranked(shape)))
}

/// §08 Geometric, verbatim: `log f = log(p) + k * log(1 - p)` — `k` is the
/// number of FAILURES before the first success (0-based, `k in nonnegintegers`;
/// see [`geometric_logpdf`]'s numeric verification against `scipy.stats.geom`
/// in the Task 11 report, whose own `k` convention counts TRIALS, 1-based).
/// Its `@sample` builder is [`geometric_sample`] (Task 16) —
/// `floor(log(U) / log(1 - p))`.
fn geometric_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let prob = p.get(e, "p")?;
    let (supported, v) = count_support(e, v, None);

    let log_p = e.log(&prob);

    // log1p(-p), not log(1 - p), for the reason in [`beta_logpdf`].
    let neg_prob = e.neg(&prob);
    let log_one_minus_p = e.log1p(&neg_prob);
    let k_log_one_minus_p = e.mul(&v, &log_one_minus_p);

    let score = e.add(&log_p, &k_log_one_minus_p);
    Ok(outside_count_support(e, &supported, &score))
}

/// `logC(k + r - 1, k) = lgamma(k + r) - lgamma(r) - lgamma(k + 1)`, the negative
/// binomial count coefficient. Use `-log(k + r) - log B(r, k + 1)` when the
/// individual log-gammas are too large to subtract accurately.
fn log_count_choose(e: &mut Emitter, k: &Value, r: &Value) -> Value {
    // At zero counts the coefficient is exactly one for every shape.
    // Differentiating the log-beta expression there cancels terms of order 1/r.
    let fixed = e
        .constant_real(k)
        .or_else(|| e.constant_int(k).map(|n| n as f64));
    if fixed == Some(0.0) {
        return e.constant_like(0.0, r);
    }
    let one = e.scalar(1.0);
    let k_plus_one = e.add(k, &one);
    let general = |e: &mut Emitter| {
        let log_beta = e.log_beta(r, &k_plus_one);
        let k_plus_r = e.add(k, r);
        let log_k_plus_r = e.log(&k_plus_r);
        let neg_log_k_plus_r = e.neg(&log_k_plus_r);
        e.sub(&neg_log_k_plus_r, &log_beta)
    };
    if e.target() != crate::Target::Cpu
        || !matches!(e.dtype(), Dtype::F64)
        || r.ty != MlirTy::Scalar
        || e.fixed_scalar_at(r, 0).is_some()
        || !e
            .constant_reals(k)
            .is_some_and(|ks| !ks.is_empty() && ks.iter().all(|&k| k.is_finite() && k >= 8.0))
    {
        return general(e);
    }

    // At fixed t = k+1, the ratio Gamma(t+d)/Gamma(t), d = r-1, cancels
    // the leading Stirling terms before rounding. Both arguments are >= 8.
    // For 1 <= r <= 128 the shared lgamma(r) stays below 492. Above that
    // use log beta to avoid cancellation as the shape increases.
    let limit = e.scalar(128.0);
    let large = e.compare("GT", r, &limit);
    let bounded = e.select(&large, &one, r);
    let fast = e.native_products(|e| {
        let d = e.sub(&bounded, &one);
        let total = e.add(&k_plus_one, &d);
        let half = e.scalar(0.5);
        let total_minus_half = e.sub(&total, &half);
        let fraction = e.div(&d, &k_plus_one);
        let log_ratio = e.log1p(&fraction);
        let shift = e.mul(&total_minus_half, &log_ratio);
        let shift = e.sub(&shift, &d);
        let end = e.log_gamma_correction(&total);
        let start = e.log_gamma_correction(&k_plus_one);
        let correction = e.sub(&end, &start);
        let shift = e.add(&shift, &correction);
        let log_base = e.log(&k_plus_one);
        let leading = e.mul(&d, &log_base);
        let ratio = e.add(&leading, &shift);
        let normalization = e.lgamma(&bounded);
        e.sub(&ratio, &normalization)
    });
    e.matrix_if_for_reverse(&large, &fast, general)
}

fn score_with_zero_count(e: &mut Emitter, k: &Value, zero_score: &Value, score: &Value) -> Value {
    // At k = 0 only the shape term remains in either parameterization.
    let zero = e.scalar(0.0);
    let positive = e.compare("GT", k, &zero);
    e.select(&positive, score, zero_score)
}

/// For large shapes and counts, the combinatorial and probability terms nearly
/// cancel at the mean. Conditional Poisson deviances retain their small difference.
fn concentrated_negative_binomial(e: &mut Emitter, a: &Value, k: &Value, beta: &Value) -> Value {
    let one = e.scalar(1.);
    let total = e.add(a, k);
    let denom = e.add(beta, &one);
    let p = e.div(beta, &denom);
    let mean_a = e.mul(&total, &p);
    let mean_k = e.div(&total, &denom);
    let deviance = |e: &mut Emitter, x: &Value, mean: &Value| {
        let log_x = e.log(x);
        let log_mean = e.log(mean);
        let log_ratio = log_ratio(e, x, &log_x, mean, &log_mean);
        e.native_products(|e| poisson_deviance(e, x, mean, &log_ratio))
    };
    let da = deviance(e, a, &mean_a);
    let dk = deviance(e, k, &mean_k);
    // log(a/total) + log Pois(a;mean_a) + log Pois(k;mean_k) - log Pois(total;total),
    // using the gamma continuation for a and total and cancelling the leading terms.
    let k_over_a = e.div(k, a);
    let log_total_over_a = e.log1p(&k_over_a);
    let log_k = e.log(k);
    let log_variance = e.add(&log_k, &log_total_over_a);
    let log_tau = e.scalar((2. * std::f64::consts::PI).ln());
    let normalizer = e.add(&log_tau, &log_variance);
    let minus_half = e.scalar(-0.5);
    let value = e.mul(&minus_half, &normalizer);
    let rt = e.log_gamma_correction(&total);
    let ra = e.log_gamma_correction(a);
    let rk = e.log_gamma_correction(k);
    let correction = e.sub(&rt, &ra);
    let correction = e.sub(&correction, &rk);
    let value = e.add(&value, &correction);
    let value = e.sub(&value, &da);
    e.sub(&value, &dk)
}

/// §08 NegativeBinomial: `log f = logC(k + alpha - 1, alpha - 1) +
/// alpha * (log(beta) - log(beta + 1)) - k * log(beta + 1)`, computed as
/// `-alpha * log1p(1 / beta) - k * log1p(beta)`, with the coefficient from
/// [`log_count_choose`]. Its `@sample` builder is
/// [`negative_binomial_sample`] (Task 16) — the Gamma–Poisson mixture.
fn negative_binomial_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let alpha = p.get(e, "alpha")?;
    let beta = p.get(e, "beta")?;
    let small_fixed = |x: &Value| {
        e.constant_real(x).is_some_and(|x| x < 64.) || e.constant_int(x).is_some_and(|x| x < 64)
    };
    let always_small = small_fixed(v) || small_fixed(&alpha);
    let (supported, v) = count_support(e, v, None);
    let v = &v;

    let one = e.scalar(1.0);
    let t2 = log_count_choose(e, v, &alpha);

    // log(beta / (beta + 1)) = -log1p(1 / beta) and log(beta + 1) =
    // log1p(beta). A difference of two logarithms cancels when beta is large,
    // in the value and in its derivative.
    let inv_beta = e.div(&one, &beta);
    let log1p_inv_beta = e.log1p(&inv_beta);
    let log_ratio = e.neg(&log1p_inv_beta);
    let alpha_log_ratio = e.mul(&alpha, &log_ratio);

    let log_beta_plus_one = e.log1p(&beta);
    let k_log_beta_plus_one = e.mul(v, &log_beta_plus_one);
    let neg_k_log_beta_plus_one = e.neg(&k_log_beta_plus_one);

    let t3 = e.add(&t2, &alpha_log_ratio);
    let score = e.add(&t3, &neg_k_log_beta_plus_one);
    let score = if always_small {
        score
    } else {
        let cutoff = e.scalar(64.);
        let big_a = e.compare("GE", &alpha, &cutoff);
        let big_k = e.compare("GE", v, &cutoff);
        let large = e.and(&big_a, &big_k);
        let a = e.select(&large, &alpha, &cutoff);
        let k = e.select(&large, v, &cutoff);
        let rate = e.select(&large, &beta, &one);
        let centered = concentrated_negative_binomial(e, &a, &k, &rate);
        e.select(&large, &centered, &score)
    };
    let score = score_with_zero_count(e, v, &alpha_log_ratio, &score);
    Ok(outside_count_support(e, &supported, &score))
}

/// §08 NegativeBinomial2: `log f = logC(k + psi - 1, k) + k * (log(mu) -
/// log(mu + psi)) + psi * (log(psi) - log(mu + psi))`, computed as
/// `-k * log1p(psi / mu) - psi * log1p(mu / psi)`, with the coefficient from
/// [`log_count_choose`]. Its `@sample` builder is
/// [`negative_binomial2_sample`] (Task 16) — the Gamma–Poisson mixture.
fn negative_binomial2_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let mu = p.get(e, "mu")?;
    let psi = p.get(e, "psi")?;
    let (supported, v) = count_support(e, v, None);
    let v = &v;

    let t2 = log_count_choose(e, v, &psi);

    // log(mu / (mu + psi)) = -log1p(psi / mu), and likewise for psi. The
    // difference of two logarithms cancels when mu >> psi, in the value and
    // in its derivative k/mu - k/(mu + psi).
    let psi_over_mu = e.div(&psi, &mu);
    let log1p_psi_over_mu = e.log1p(&psi_over_mu);
    let log_ratio_mu = e.neg(&log1p_psi_over_mu);
    let k_log_ratio_mu = e.mul(v, &log_ratio_mu);

    let mu_over_psi = e.div(&mu, &psi);
    let log1p_mu_over_psi = e.log1p(&mu_over_psi);
    let log_ratio_psi = e.neg(&log1p_mu_over_psi);
    let psi_log_ratio_psi = e.mul(&psi, &log_ratio_psi);

    let t3 = e.add(&t2, &k_log_ratio_mu);
    let score = e.add(&t3, &psi_log_ratio_psi);
    let score = score_with_zero_count(e, v, &psi_log_ratio_psi, &score);
    Ok(outside_count_support(e, &supported, &score))
}

/// Read a direct link only inside the current query. A bound probability or
/// rate is an input in its own right, even if its old definition was a link.
fn link_argument(e: &Emitter, field: NodeId, op: BuiltinId) -> Option<NodeId> {
    let Node::Call(call) = e.definition(field)? else {
        return None;
    };
    let [arg] = *call.args else {
        return None;
    };
    (call.head == CallHead::Builtin(op) && call.named.is_empty() && call.inputs.is_none())
        .then_some(arg)
}

/// Category scores gather probabilities before taking logarithms, so unused zero
/// probabilities cannot poison reverse mode. Invalid categories select a safe
/// probability and then return -inf, never the gather's clamped category.
fn categorical_score(
    e: &mut Emitter,
    id: NodeId,
    probs: &Value,
    idx: &Value,
    base: i64,
) -> Result<Value, EmitError> {
    if let Some(logs) = e.log_of_softmax(probs).or_else(|| e.log_operand(probs)) {
        return categorical_select(e, id, &logs, idx, base, true);
    }
    categorical_select(e, id, probs, idx, base, false)
}

/// `Categorical(softmax(eta))` at one category: `logsoftmax(eta)` selected, so a
/// probability that underflows keeps its finite log.
fn categorical_logit_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let eta = p.field_id(e, "eta")?;
    let variate = p.variate_id()?;
    let logs = crate::norms::lower_softmax(e, variate, &[eta], crate::norms::Softmax::Log)?;
    whole_category(e, v, |e, v| {
        categorical_select(e, variate, &logs, v, 1, true)
    })
}

/// The probability or, with `logs`, the log probability of category `idx`.
fn categorical_select(
    e: &mut Emitter,
    id: NodeId,
    probs: &Value,
    idx: &Value,
    base: i64,
    logs: bool,
) -> Result<Value, EmitError> {
    let n = match e.cell_ty(probs) {
        MlirTy::Ranked(dims) if dims.len() == 1 => dims[0],
        _ => None,
    }
    .ok_or_else(|| {
        EmitError::at(
            id,
            "Categorical requires statically-sized probability vectors",
        )
    })?;
    let scalar = e.cell_ty(idx) == MlirTy::Scalar;
    if n == 0
        || idx.elem != ElemKind::Int
        || (!scalar && !matches!(e.cell_ty(idx), MlirTy::Ranked(dims) if dims.len() == 1))
    {
        return Err(EmitError::at(
            id,
            "Categorical requires integer scalar or vector observations",
        ));
    }
    if let Some(category) = e.constant_extent(idx)
        && category >= base as u64
        && category - (base as u64) < n
    {
        let selected = e.gather_cells(probs, idx, base);
        return Ok(if logs { selected } else { e.log(&selected) });
    }
    let lower = e.int_value_const(base);
    let upper = e.int_value_const(base + n as i64);
    let ge = e.compare("GE", idx, &lower);
    let lt = e.compare("LT", idx, &upper);
    let valid = e.and(&ge, &lt);
    let safe_idx = e.select(&valid, idx, &lower);
    let selected = if scalar || e.batch_rank(probs) != 0 || e.batch_rank(idx) != 0 {
        e.gather_cells(probs, &safe_idx, base)
    } else {
        e.gather(probs, &safe_idx, base)
    };
    Ok(masked_category(e, selected, logs, &valid))
}

fn masked_category(e: &mut Emitter, selected: Value, logs: bool, valid: &Value) -> Value {
    let score = if logs {
        selected
    } else {
        let one = e.scalar(1.0);
        let safe_prob = e.select(valid, &selected, &one);
        e.log(&safe_prob)
    };
    let outside = e.inf(MlirTy::Scalar);
    let outside = e.neg(&outside);
    e.select(valid, &score, &outside)
}

fn categorical_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    categorical_field(e, p.variate_id()?, p.field_id(e, "p")?, v, 1)
}

fn categorical0_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    categorical_field(e, p.variate_id()?, p.field_id(e, "p")?, v, 0)
}

fn categorical_field(
    e: &mut Emitter,
    variate: NodeId,
    field: NodeId,
    v: &Value,
    base: i64,
) -> Result<Value, EmitError> {
    let (values, logs) = probability_values(e, field)?;
    whole_category(e, v, |e, v| {
        categorical_select(e, variate, &values, v, base, logs)
    })
}

/// Prefer log probabilities for a softmax. Ordinary simplex inputs still
/// require the observation mask before taking any logarithm.
fn probability_values(e: &mut Emitter, field: NodeId) -> Result<(Value, bool), EmitError> {
    if let Some(eta) = link_argument(e, field, BuiltinId::Softmax) {
        let logs = crate::norms::lower_softmax(e, field, &[eta], crate::norms::Softmax::Log)?;
        return Ok((logs, true));
    }
    let probs = e.lower_node(field)?;
    Ok(match e.log_of_softmax(&probs) {
        Some(logs) => (logs, true),
        None => (probs, false),
    })
}

/// A real-typed category scores like the integer it equals, and has density zero
/// off the integers (§08 domain `integers`). A negative label is outside both
/// index bases. The ordinary range check then masks the gather and logarithm.
fn whole_category(
    e: &mut Emitter,
    v: &Value,
    score: impl FnOnce(&mut Emitter, &Value) -> Result<Value, EmitError>,
) -> Result<Value, EmitError> {
    let Some(whole) = whole_count(e, v) else {
        return score(e, v);
    };
    let stand_in = e.scalar(-1.0);
    let safe = e.select(&whole, v, &stand_in);
    let category = e.convert(&safe, ElemKind::Int);
    score(e, &category)
}

fn categorical_batched(
    e: &mut Emitter,
    p: &Params,
    v: &Value,
    base: i64,
) -> Result<Value, EmitError> {
    let field = e.resolve_ref_one(p.field_id(e, "p")?);
    let probs_id = unbatch_field_id(e, p, "p")?;
    if probs_id != field {
        return categorical_field(e, p.variate_id()?, probs_id, v, base);
    }
    let variate = p.variate_id()?;
    // Rows selected by an index vector, `rows[idx]`: score each observation from its
    // source row, without gathering a whole row per observation.
    if let Some(gathered) = row_gather(e, field)?
        && matches!(e.cell_ty(v), MlirTy::Ranked(dims) if dims.len() == 1)
        && e.batch_rank(v) == 0
    {
        return whole_category(e, v, |e, v| {
            categorical_row_score(e, variate, &gathered, v, base)
        });
    }
    // An array of probability vectors pairs one vector with each variate cell.
    e.lower_broadcast_cells(variate, &[field, variate], |e, values| {
        whole_category(e, &values[1], |e, v| {
            categorical_score(e, variate, &values[0], v, base)
        })
    })
}

/// `rows[idx]` where `rows` is a static `[m, n]` matrix of vectors and `idx` an
/// integer vector: the source rows and the checked, 0-based row indices.
pub(crate) struct RowGather {
    pub(crate) rows: Value,
    pub(crate) index: Value,
    pub(crate) n: u64,
}

/// Recognize a `get`/`get0` of whole rows by one integer index vector. `None` for
/// any other selection, which keeps its general lowering.
pub(crate) fn row_gather(e: &mut Emitter, id: NodeId) -> Result<Option<RowGather>, EmitError> {
    let Some(Node::Call(c)) = e.definition(id) else {
        return Ok(None);
    };
    let base = match c.head {
        CallHead::Builtin(s) if e.resolve(s) == "get" => 1,
        CallHead::Builtin(s) if e.resolve(s) == "get0" => 0,
        _ => return Ok(None),
    };
    let [rows_id, index_id] = c.args[..] else {
        return Ok(None);
    };
    if !c.named.is_empty() {
        return Ok(None);
    }
    let vector_rows = match e.type_of(rows_id) {
        Some(Type::Array { shape, elem }) if shape.len() == 2 => {
            matches!(elem.as_ref(), Type::Scalar(_))
        }
        Some(Type::Array { shape, elem }) if shape.len() == 1 => {
            matches!(elem.as_ref(), Type::Array { shape, elem } if shape.len() == 1 && matches!(elem.as_ref(), Type::Scalar(_)))
        }
        _ => false,
    };
    let integer_vector = matches!(
        e.type_of(index_id),
        Some(Type::Array { shape, elem }) if shape.len() == 1
            && matches!(elem.as_ref(), Type::Scalar(flatppl_core::ScalarType::Integer))
    );
    if !vector_rows || !integer_vector {
        return Ok(None);
    }
    let rows = e.lower_node(rows_id)?;
    let index = e.lower_node(index_id)?;
    let (MlirTy::Ranked(rows_dims), MlirTy::Ranked(index_dims)) = (&rows.ty, &index.ty) else {
        return Ok(None);
    };
    let (&[Some(m), Some(n)], &[Some(_)]) = (&rows_dims[..], &index_dims[..]) else {
        return Ok(None);
    };
    if e.batch_rank(&rows) != 0 || e.batch_rank(&index) != 0 || index.elem != ElemKind::Int {
        return Ok(None);
    }
    // The same bounds check, and status, as `get` itself.
    let index = e.checked_index(id, &index, m, base)?;
    let first = e.int_value_const(base);
    let index = e.sub(&index, &first);
    Ok(Some(RowGather { rows, index, n }))
}

/// Categorical scores of `w[i]` under row `index[i]` of `rows`: one probability
/// per observation, gathered from the flattened rows, with the invalid-category
/// handling of [`categorical_score`].
fn categorical_row_score(
    e: &mut Emitter,
    id: NodeId,
    gathered: &RowGather,
    v: &Value,
    base: i64,
) -> Result<Value, EmitError> {
    if v.elem != ElemKind::Int {
        return Err(EmitError::at(
            id,
            "Categorical requires integer scalar or vector observations",
        ));
    }
    let n = gathered.n;
    let lower = e.int_value_const(base);
    let upper = e.int_value_const(base + n as i64);
    let ge = e.compare("GE", v, &lower);
    let lt = e.compare("LT", v, &upper);
    let valid = e.and(&ge, &lt);
    let safe = e.select(&valid, v, &lower);
    let category = e.sub(&safe, &lower);
    let width = e.int_value_const(n as i64);
    let row_start = e.mul(&gathered.index, &width);
    let flat_index = e.add(&row_start, &category);
    // `row_gather` admits only static [m, n] rows.
    let MlirTy::Ranked(dims) = &gathered.rows.ty else {
        unreachable!("row_gather admits only ranked rows");
    };
    let cells = dims
        .iter()
        .map(|d| d.expect("static rows"))
        .product::<u64>();
    let logs = e
        .log_of_softmax(&gathered.rows)
        .or_else(|| e.log_operand(&gathered.rows));
    let flat = e.reshape(
        logs.as_ref().unwrap_or(&gathered.rows),
        MlirTy::Ranked(vec![Some(cells)]),
    );
    let selected = e.gather(&flat, &flat_index, 0);
    Ok(masked_category(e, selected, logs.is_some(), &valid))
}

fn categorical_logpdf_batched(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    categorical_batched(e, p, v, 1)
}

fn categorical0_logpdf_batched(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    categorical_batched(e, p, v, 0)
}

// ---- §08/§09 multivariate vector batch (Task 12) ----------------------------
//
// MvNormal/Dirichlet/Multinomial, registered alongside the rest of §08 in
// `REGISTRY` (MvNormal's straight-line reparam sampler landed in Task 14,
// Dirichlet's per-component Gamma rejection sampler in Task 15 — see the
// Task-15 batch at the end of this file; Multinomial's is [`multinomial_sample`]
// in Task 16's discrete batch at the end of this file). Unlike every scalar builder above,
// `mu`/`cov`/`alpha`/`p`/`v` here are rank-1 (vector) or rank-2 (matrix)
// `Value`s, not `Scalar`s: [`Emitter::lgamma`]/[`Emitter::log`]/
// [`Emitter::neg`] are elementwise (same shape in, same shape out — see
// their own doc comments), so they apply to a vector operand exactly as they
// do to a scalar one; only the FINAL combination (after a
// [`Emitter::reduce_sum`] has collapsed a vector term to a `Scalar`) ever
// mixes shapes. A vector/matrix-shaped additive identity (e.g. Dirichlet's
// `alpha - 1`) needs a same-shape constant, not a bare [`Emitter::scalar`]:
// StableHLO's elementwise ops require identical operand *types* (no implicit
// scalar broadcast — see `ops::broadcast_to`'s doc comment for the same
// constraint elsewhere in this crate), so [`Emitter::constant`] is called
// directly with the operand's own `MlirTy` to get an already-shaped splat
// constant instead.

/// MvNormal's normalization uses the static vector-cell length, excluding
/// any active broadcast axes.
fn static_vector_len(e: &Emitter, blame: NodeId, v: &Value) -> Result<u64, EmitError> {
    match e.cell_ty(v) {
        MlirTy::Ranked(dims) if dims.len() == 1 => dims[0].ok_or_else(|| {
            EmitError::at(
                blame,
                "MvNormal logdensity needs a statically-known vector length for 'mu'",
            )
        }),
        other => Err(EmitError::at(
            blame,
            format!("MvNormal logdensity: 'mu' must be a rank-1 vector, got {other:?}"),
        )),
    }
}

/// Check each covariance cell against the mean's length before emitting
/// Cholesky and the triangular solve.
fn require_square_cov(e: &Emitter, blame: NodeId, cov: &Value, n: u64) -> Result<(), EmitError> {
    match e.cell_ty(cov) {
        MlirTy::Ranked(dims) if dims.len() == 2 && dims[0] == Some(n) && dims[1] == Some(n) => {
            Ok(())
        }
        other => Err(EmitError::at(
            blame,
            format!(
                "MvNormal cov must be an {n}x{n} matrix matching mu's length {n}, got {other:?}"
            ),
        )),
    }
}

/// §08 MvNormal, verbatim: `log f = -(n/2)*log(2*pi) - 1/2*log|Sigma| -
/// 1/2*(x-mu)^T Sigma^-1 (x-mu)`. Cholesky supplies the log determinant;
/// solving `L y = x-mu` supplies the quadratic form without an inverse.
/// Broadcast axes remain separate.
fn mvnormal_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let mu_id = p.field_id(e, "mu")?;
    let mu = e.lower_node(mu_id)?;
    let cov_id = p.field_id(e, "cov")?;
    let cov = e.lower_node(cov_id)?;
    let n = static_vector_len(e, mu_id, &mu)?;
    require_square_cov(e, cov_id, &cov, n)?;

    let pd = e.positive_definite_factor(cov_id, "MvNormal", "cov", &cov)?;
    let l = pd.factor.clone();
    let log_diag_l = e.log(&pd.diagonal);
    let sum_log_diag_l = e.reduce_sum(&log_diag_l);
    e.finish_positive_definite(&pd, Some(&sum_log_diag_l));
    let two = e.scalar(2.0);
    let log_det = e.mul(&two, &sum_log_diag_l);
    let neg_half = e.scalar(-0.5);
    let neg_half_log_det = e.mul(&neg_half, &log_det);

    let diff = e.sub(v, &mu);
    let y = e.tri_solve_vector(&l, &diff, n);
    let y_sq = e.mul(&y, &y);
    let quad = e.reduce_sum(&y_sq);
    let neg_half_quad = e.mul(&neg_half, &quad);

    let c = e.scalar(-0.5 * n as f64 * (2.0 * std::f64::consts::PI).ln());

    let t1 = e.add(&c, &neg_half_log_det);
    Ok(e.add(&t1, &neg_half_quad))
}

fn mvnormal_logpdf_batched(e: &mut Emitter, p: &Params, _: &Value) -> Result<Value, EmitError> {
    let variate = p.variate_id()?;
    let args = [p.field_id(e, "mu")?, p.field_id(e, "cov")?, variate];
    e.lower_broadcast_cells(variate, &args, |e, values| {
        mvnormal_logpdf(e, p, &values[2])
    })
}

/// §08 MvNormal's sampling transform, verbatim: `mu + L @ z`, `L =
/// cholesky(cov)` (lower, [`Emitter::cholesky`] — reused rather than
/// recomputed via a second `stablehlo.cholesky` op, mirroring
/// [`lognormal_sample`]'s reuse of [`normal_sample`]'s own transform), `z` a
/// length-`n` `Z ~ Normal(0, 1)` vector, `n` `mu`'s own statically-known
/// length. Same [`static_vector_len`]/[`require_square_cov`] shape guards as
/// [`mvnormal_logpdf`], applied BEFORE any matrix op runs, for the identical
/// reason: neither `cholesky` nor [`Emitter::matvec`] validates `cov`'s
/// shape itself.
fn mvnormal_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let mu_id = p.field_id(e, "mu")?;
    let mu = e.lower_node(mu_id)?;
    let cov_id = p.field_id(e, "cov")?;
    let cov = e.lower_node(cov_id)?;
    let d = static_vector_len(e, mu_id, &mu)?;
    require_square_cov(e, cov_id, &cov, d)?;

    // Cholesky ONCE on the `[d, d]` cov, shared across every draw (scalar or
    // fanned): `L` is a deterministic function of `cov`, not of the rng.
    let pd = e.positive_definite_factor(cov_id, "MvNormal", "cov", &cov)?;
    e.finish_positive_definite(&pd, None);
    let l = pd.factor.clone();

    let vec_ty = MlirTy::Ranked(vec![Some(d)]);

    match e.batch_shape() {
        // Scalar MvNormal — UNCHANGED (byte-identical to the pre-Task-10b path):
        // draw one `[d]` standard normal `z`, return `mu + L·z`.
        None => {
            let z = e.rng("NORMAL", &vec_ty);
            let l_z = e.matvec(&l, &z);
            Ok(e.add(&mu, &l_z))
        }
        // Fanned iid `[n, d]` (Task 10b): `n` independent draws of the whole
        // `d`-vector. `lower_sample` set the batch shape to `[n]`; MvNormal's
        // variate is itself a `d`-vector, so the draw is a rank-2 `[n, d]`.
        Some(batch) => {
            let n = batch[0];
            let batch_ty = MlirTy::Ranked(vec![Some(n), Some(d)]);
            // One `rng_bit_generator` advance sized to `[n, d]` — a GENUINE
            // `tensor<n×d>` draw (each of the n·d elements is a distinct rng
            // bit, so the n rows are independent), NOT a `[d]` draw broadcast
            // across n. `Emitter::rng` sizes to the batch shape, so widen it to
            // `[n, d]` for the draw, then restore `lower_sample`'s `[n]`.
            e.set_batch_shape(vec![n, d]);
            let z = e.rng("NORMAL", &vec_ty);
            e.set_batch_shape(vec![n]);
            // Row-wise `L·z_i` for all rows = `z · Lᵀ` → `[n, d]`.
            let l_z = e.batched_row_matvec(&z, &l);
            // `mu` (a `[d]` vector) broadcasts across the `n` rows → `[n, d]`.
            let mu_bc = e.broadcast_in_dim(&mu, &[1], batch_ty);
            Ok(e.add(&mu_bc, &l_z))
        }
    }
}

/// §08 Dirichlet: `log f = lgamma(sum(alpha)) - sum(lgamma(alpha)) + sum((alpha -
/// 1) * log(x))`, with the normalizer from [`Emitter::log_multivariate_beta`], so no
/// large log-gammas cancel. `alpha - 1` needs a vector-shaped `1`
/// (`Emitter::constant_like(1.0, &alpha)`, a splat — see the batch doc
/// comment on why a bare `Emitter::scalar` cannot be subtracted from a
/// vector directly). Its `@sample` builder ([`dirichlet_sample`], Task 15)
/// draws `g_i ~ Gamma(alpha_i, 1)` per component (one [`draw_gamma`]
/// rejection loop each) and returns `g / sum(g)`.
fn dirichlet_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let alpha = p.get(e, "alpha")?;
    let log_norm = e.log_multivariate_beta(&alpha);
    let in_support = crate::ops::simplex_membership(e, p.variate_id()?, v)?;
    let dimension = static_vector_len(e, p.variate_id()?, v)?;
    let interior = e.constant_like(1.0 / dimension as f64, v);
    let safe_v = e.select(&in_support, v, &interior);

    let one_vec = e.constant_like(1.0, &alpha);
    let alpha_minus_one = e.sub(&alpha, &one_vec);
    // x^0 is one at a simplex boundary, where a raw 0 * log(0) is NaN.
    let safe_x = if e
        .constant_reals(&safe_v)
        .is_some_and(|values| values.iter().all(|x| *x != 0.0))
    {
        safe_v
    } else {
        let zero = e.constant_like(0.0, &alpha_minus_one);
        let zero_exponent = e.compare("EQ", &alpha_minus_one, &zero);
        let zero_variate = e.compare("EQ", &safe_v, &zero);
        let removable = e.and(&zero_exponent, &zero_variate);
        e.select(&removable, &one_vec, &safe_v)
    };
    let log_x = e.log(&safe_x);
    let term = e.mul(&alpha_minus_one, &log_x);
    let sum_term = e.reduce_sum(&term);

    let density = e.sub(&sum_term, &log_norm);
    let outside = e.scalar(f64::NEG_INFINITY);
    Ok(e.select(&in_support, &density, &outside))
}

/// §08 Multinomial, verbatim: `log f = lgamma(n+1) - sum(lgamma(x+1)) +
/// sum(x * log(p))`. `x + 1` needs a vector-shaped `1`, same reasoning as
/// [`dirichlet_logpdf`]'s `alpha - 1`; `n + 1` (the trial-count scalar
/// parameter, unrelated to `x`'s vector shape) needs only the ordinary
/// scalar one. Its `@sample` builder is [`multinomial_sample`] (Task 16) — a
/// bounded `while` over `n` Categorical(p) draws accumulated into counts.
fn multinomial_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let n = p.get(e, "n")?;
    let zero = e.constant_like(0.0, v);
    let fixed_valid = e.constant_reals(v).and_then(|values| {
        let valid = values
            .iter()
            .all(|x| x.is_finite() && *x >= 0.0 && x.fract() == 0.0);
        (valid || e.batch_rank(v) == 0).then_some(valid)
    });
    let valid = if let Some(valid) = fixed_valid {
        e.bool_value_const(valid)
    } else {
        let nonnegative = e.compare("GE", v, &zero);
        let rounded = e.floor(v);
        let integral = e.compare("EQ", v, &rounded);
        let valid = e.and(&nonnegative, &integral);
        e.reduce_boolean("stablehlo.and", "true", &valid)
    };
    let total = e.reduce_sum(v);
    let total_matches = e.compare("EQ", &total, &n);
    // Keep exact integer equality, and reject sums that wrapped around it.
    // A valid nonnegative sum is n; a wrapped match is at least n + 2^bits.
    let real_counts = e.convert(v, ElemKind::Real);
    let real_total = e.reduce_sum(&real_counts);
    let two = e.scalar(2.0);
    let limit = e.mul(&n, &two);
    let no_wrap = e.compare("LE", &real_total, &limit);
    let valid_total = e.and(&total_matches, &no_wrap);
    let in_support = e.and(&valid, &valid_total);
    let safe_v = e.select(&valid, v, &zero);

    let one = e.scalar(1.0);
    let n_plus_one = e.add(&n, &one);
    let lgamma_n1 = e.lgamma(&n_plus_one);

    let one_vec = e.constant_like(1.0, v);
    let x_plus_one = e.add(&safe_v, &one_vec);
    let lgamma_x1 = e.lgamma(&x_plus_one);
    let sum_lgamma_x1 = e.reduce_sum(&lgamma_x1);
    let neg_sum_lgamma_x1 = e.neg(&sum_lgamma_x1);

    // Invalid rows must avoid log(0) even in the inactive AD branch.
    let active_v = e.select(&in_support, &safe_v, &zero);
    let empty = e.compare("EQ", &active_v, &zero);
    let (values, logs) = probability_values(e, p.field_id(e, "p")?)?;
    let log_p = if logs {
        let zeros = e.constant_like(0.0, &values);
        e.select(&empty, &zeros, &values)
    } else {
        let safe_probs = e.select(&empty, &one_vec, &values);
        e.log(&safe_probs)
    };
    let x_log_p = e.mul(&active_v, &log_p);
    let sum_x_log_p = e.reduce_sum(&x_log_p);

    let t1 = e.add(&lgamma_n1, &neg_sum_lgamma_x1);
    let score = e.add(&t1, &sum_x_log_p);
    let outside = e.scalar(f64::NEG_INFINITY);
    Ok(e.select(&in_support, &score, &outside))
}

// ---- §08 matrix distribution batch (Task 13) --------------------------------
//
// Matrix densities share the same Cholesky, trace and normalizer helpers.
//
// Three shared building blocks, used across all four builders below:
//
// - `log|A|` for an SPD matrix `A`, from an already-computed Cholesky factor
//   `L = cholesky(A)`: `2 * sum(log(diag(L)))` — the same identity
//   [`mvnormal_logpdf`] (Task 12) already uses for `log|Sigma|`, factored out
//   here as [`log_det_from_chol`] since every builder in this batch needs it
//   at least once (Wishart/InverseWishart twice each, LKJ once).
// - `tr(A^-1 B)`, from already-computed Cholesky factors `L_A`/`L_B`, via the
//   Frobenius identity `tr(A^-1 B) = ||L_A^-1 L_B||_F^2` (task brief,
//   verbatim): `W = tri_solve(L_A, L_B)` solves `L_A W = L_B` for the MATRIX
//   right-hand side `L_B` (`tri_solve` is shape-generic — its result type is
//   simply its r.h.s. operand's own type, vector or matrix alike; see its own
//   doc comment), then `tr = sum(W .* W)` — [`trace_via_frobenius`]. Never a
//   matrix inverse or a transposed solve.
// - `log Γ_n(a) = (n(n-1)/4) log(pi) + sum_{j=1}^n lgamma(a + (1-j)/2)`
//   (task brief, verbatim), the multivariate gamma function's log — §08's
//   Wishart/InverseWishart normalizer, [`log_mv_gamma`]. `n` is the FIXED
//   matrix dimension (already read off `scale`'s own shape by the caller —
//   see [`static_square_matrix_dim`]), so the `j` sum unrolls into `n`
//   `lgamma` calls at EMIT time (an ordinary Rust `for` loop), never a
//   StableHLO-level reduction; `a` (`nu/2`) is an ordinary runtime `Value`.
//
// LKJ/LKJCholesky additionally share `log c_n(eta)` (§08's normalizer for
// both, verbatim) — [`log_cn_lkj`] — whose own `k = 1..n-1` sum unrolls the
// same way; `eta` is again an ordinary runtime `Value`, composed via op
// helpers regardless of whether it happens to be a compile-time literal or a
// free `elementof`-declared parameter (this emitter never special-cases a
// `Value`'s origin — see e.g. [`normal_logpdf`]'s identical treatment of
// `sigma`).
//
// Unlike Wishart/InverseWishart (whose dimension `n` is always the row/
// column count of `scale`, a matrix-shaped kwarg — spec §08), LKJ/
// LKJCholesky have an explicit `n` kwarg of their own (spec: `n =
// elementof(posintegers)`) that must be spec's FIXED phase (no `elementof`/
// `draw` ancestor — spec §04) for a Rust `u64` value to exist at emit time at
// all. Verified against the real determinizer output: a fixed-phase
// binding's use site is `(%ref self n)`, one level of `(%ref self x)`
// indirection to the actual `(%bind n 3)` literal — never the literal
// inlined directly at the call site, the way e.g. a `get`/`get0` selector
// literal is (`ops::literal_index`). [`literal_fixed_positive_int`] follows
// that one level via [`Emitter::resolve_ref_one`] before matching the
// literal; a `%parametric` (`elementof`-declared) `n` has no such literal
// to find and refuses precisely, rather than reaching a Rust `for j in
// 1..=n` with no `n` at all.

/// The statically-known dimension `n` of a square matrix `Value` (`Ranked([n,
/// n])`), or a precise refusal naming `ctor`/`param_name` — the square-matrix
/// analogue of [`static_vector_len`] (Task 12's `mu`-length check), used by
/// [`wishart_logpdf`]/[`inverse_wishart_logpdf`] to read `n` off `scale`'s own
/// shape (spec §08: "the dimension n is the row/column count of scale").
fn static_square_matrix_dim(
    e: &Emitter,
    blame: NodeId,
    m: &Value,
    ctor: &str,
    param_name: &str,
) -> Result<u64, EmitError> {
    match &e.cell_ty(m) {
        MlirTy::Ranked(dims) if dims.len() == 2 => match (dims[0], dims[1]) {
            (Some(a), Some(b)) if a == b => Ok(a),
            // Both dims ARE statically known here — just unequal (e.g.
            // `[2, 3]`) — so this must not reuse the "not statically known"
            // wording below; that would misreport a perfectly well-known,
            // merely non-square shape as an unknown one.
            (Some(_), Some(_)) => Err(EmitError::at(
                blame,
                format!(
                    "{ctor}: '{param_name}' must be a square matrix, got {:?}",
                    m.ty
                ),
            )),
            _ => Err(EmitError::at(
                blame,
                format!(
                    "{ctor} needs a statically-known square matrix for \
                     '{param_name}', got {:?}",
                    m.ty
                ),
            )),
        },
        other => Err(EmitError::at(
            blame,
            format!("{ctor}: '{param_name}' must be a rank-2 square matrix, got {other:?}"),
        )),
    }
}

/// `m`'s `MlirTy` must be exactly the square `n`x`n` matrix `param_name` is
/// expected to be — a refusal, not a downstream panic (refuse-don't-
/// mislower), mirroring [`require_square_cov`] (Task 12) for every
/// cross-check this batch needs (a scored variate against `scale`'s/`n`'s own
/// dimension): neither `cholesky`, `diag`, nor `tri_solve` validates a shape
/// mismatch itself (see `require_square_cov`'s doc comment for the same
/// reasoning), so every builder below must, before any matrix op runs.
fn require_matrix_dim(
    e: &Emitter,
    blame: NodeId,
    m: &Value,
    n: u64,
    ctor: &str,
    param_name: &str,
) -> Result<(), EmitError> {
    match &e.cell_ty(m) {
        MlirTy::Ranked(dims) if dims.len() == 2 && dims[0] == Some(n) && dims[1] == Some(n) => {
            Ok(())
        }
        other => Err(EmitError::at(
            blame,
            format!("{ctor} {param_name} must be an {n}x{n} matrix, got {other:?}"),
        )),
    }
}

/// The literal positive-integer value of the kernel-input field `field_name`
/// — needed by [`lkj_logpdf`]/[`lkj_cholesky_logpdf`] (to unroll
/// [`log_cn_lkj`]'s `k` sum) and by [`binomial_sample`]/[`multinomial_sample`]
/// (to size a static-length `stablehlo.rng` batch/`while` bound) to get their
/// explicit `n` kwarg as a Rust `u64` at EMIT time. Follows at most one level
/// of `(%ref self x)` indirection via [`Emitter::resolve_ref_one`] — a
/// FIXED-phase field's use site is that indirection, not the literal inlined
/// directly (see the batch doc comment) — then requires a positive
/// `Node::Lit(Scalar::Int(_))`. Refuses (never panics) for anything else,
/// e.g. a `%parametric` (`elementof`-declared) `n`, which has no such
/// literal to find. `mode` (`"logdensity"` or `"sample"`) names which side is
/// asking, so the message accurately says which lowering needs the literal
/// — LKJ/LKJCholesky's `logdensity` callers pass `"logdensity"`; Binomial/
/// Multinomial's `sample` callers pass `"sample"`.
/// The positive integer every cell of the fixed value `id` holds, if they agree.
fn fixed_common_positive_int(e: &mut Emitter, id: NodeId) -> Option<u64> {
    let value = e.lower_node(id).ok()?;
    if value.elem != ElemKind::Int {
        return None;
    }
    let count = match &value.ty {
        MlirTy::Scalar => 1,
        MlirTy::Ranked(dims) => dims
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul((*d)? as usize))?,
        _ => return None,
    };
    let mut common = None;
    for i in 0..count {
        let Some(Scalar::Int(n)) = e.fixed_scalar_at(&value, i) else {
            return None;
        };
        if n <= 0 || common.is_some_and(|c| c != n) {
            return None;
        }
        common = Some(n);
    }
    common.map(|n| n as u64)
}

fn literal_fixed_positive_int(
    e: &mut Emitter,
    p: &Params,
    field_name: &str,
    ctor: &str,
    mode: &str,
) -> Result<u64, EmitError> {
    let field = p.field_id(e, field_name)?;
    let resolved = e.resolve_ref_one(field);
    if let Node::Lit(Scalar::Int(i)) = e.node(resolved)
        && *i > 0
    {
        return Ok(*i as u64);
    }
    // A fixed value read once per broadcast cell, such as `ksuperpose(LKJ, w, n = [2, 2],
    // ...)`, fixes the dimension when every cell holds the same positive integer.
    if let Some(n) = fixed_common_positive_int(e, resolved) {
        return Ok(n);
    }
    Err(EmitError::at(
        field,
        format!("{ctor} {mode} needs a fixed-phase positive integer literal for '{field_name}'"),
    ))
}

/// `log|A|` for an SPD matrix `A`, from an already-computed Cholesky factor
/// `l = cholesky(A)`: `2 * sum(log(diag(l)))` — see the batch doc comment.
fn log_det_from_chol(e: &mut Emitter, l: &Value) -> Value {
    let diag_l = e.diag(l);
    log_det_from_diag(e, &diag_l)
}

/// [`log_det_from_chol`] from the factor's diagonal.
fn log_det_from_diag(e: &mut Emitter, diag_l: &Value) -> Value {
    let log_diag_l = e.log(diag_l);
    let sum_log_diag_l = e.reduce_sum(&log_diag_l);
    let two = e.scalar(2.0);
    e.mul(&two, &sum_log_diag_l)
}

/// `tr(A^-1 B)` via the Frobenius identity `tr(A^-1 B) = ||L_A^-1 L_B||_F^2`
/// (task brief, verbatim): `l_a`/`l_b` are already-computed Cholesky factors
/// of `A`/`B`. See the batch doc comment for why this needs no matrix
/// inverse or transposed solve. [`wishart_logpdf`] calls this as
/// `(l_v, l_x)` for `tr(V^-1 X)`; [`inverse_wishart_logpdf`] as `(l_x,
/// l_psi)` for `tr(Psi X^-1) = tr(X^-1 Psi)` (trace is cyclic) — see that
/// function's doc comment.
fn trace_via_frobenius(e: &mut Emitter, l_a: &Value, l_b: &Value) -> Value {
    let w = e.tri_solve(l_a, l_b);
    let w_sq = e.mul(&w, &w);
    e.reduce_sum(&w_sq)
}

/// `log Γ_n(a) = (n(n-1)/4) log(pi) + sum_{j=1}^n lgamma(a + (1-j)/2)` (task
/// brief, verbatim) — see the batch doc comment. `n` is always
/// [`static_square_matrix_dim`]'s return value (a matrix's own row/column
/// count), so `n >= 1` in every real caller; asserted rather than silently
/// trusted, since `n * (n - 1)` on `u64` would otherwise underflow (wrap in
/// release, panic with an opaque message in debug) for a hypothetical
/// `n == 0`.
fn log_mv_gamma(e: &mut Emitter, n: u64, a: &Value) -> Value {
    assert!(n >= 1, "log_mv_gamma: n must be >= 1, got {n}");
    let mut acc = e.scalar((n * (n - 1)) as f64 / 4.0 * std::f64::consts::PI.ln());
    for j in 1..=n {
        let shift = e.scalar((1.0 - j as f64) / 2.0);
        let a_j = e.add(a, &shift);
        let lgamma_j = e.lgamma(&a_j);
        acc = e.add(&acc, &lgamma_j);
    }
    acc
}

/// `log c_n(eta) = (sum_{k=1}^{n-1} (2 eta - 2 + n - k)(n - k)) log(2) +
/// sum_{k=1}^{n-1} (n - k) log B(eta + (n-k-1)/2, eta + (n-k-1)/2)`, with
/// `log B(a, a) = 2 lgamma(a) - lgamma(2a)` (task brief, verbatim) — the LKJ/
/// LKJCholesky shared normalizer (see the batch doc comment for `n`/`eta`'s
/// fixed/runtime split). The `log(2)`-exponent sum and the log-beta sum are
/// accumulated separately across the loop and combined once at the end (one
/// final `log(2)` multiply, rather than `n-1` of them). For `n = 1` (a
/// degenerate 1x1 "correlation matrix", always exactly `[1]`) the loop runs
/// zero times and this correctly returns `log(1) = 0`.
fn log_cn_lkj(e: &mut Emitter, n: u64, eta: &Value) -> Value {
    let two = e.scalar(2.0);
    let two_eta = e.mul(&two, eta);

    let mut pow2_exponent: Option<Value> = None;
    let mut logbeta_sum: Option<Value> = None;
    for k in 1..n {
        let m = n - k;
        let m_val = e.scalar(m as f64);

        let base_shift = e.scalar(m as f64 - 2.0);
        let base = e.add(&two_eta, &base_shift); // 2*eta - 2 + m
        let term = e.mul(&base, &m_val); // (2*eta - 2 + m) * m
        pow2_exponent = Some(match pow2_exponent {
            None => term,
            Some(acc) => e.add(&acc, &term),
        });

        let a_shift = e.scalar((m as f64 - 1.0) / 2.0);
        let a = e.add(eta, &a_shift); // eta + (m-1)/2
        let two_a = e.mul(&two, &a);
        let lgamma_a = e.lgamma(&a);
        let two_lgamma_a = e.mul(&two, &lgamma_a);
        let lgamma_two_a = e.lgamma(&two_a);
        let logbeta = e.sub(&two_lgamma_a, &lgamma_two_a); // 2 lgamma(a) - lgamma(2a)
        let m_logbeta = e.mul(&m_val, &logbeta);
        logbeta_sum = Some(match logbeta_sum {
            None => m_logbeta,
            Some(acc) => e.add(&acc, &m_logbeta),
        });
    }

    let ln_two = e.scalar(std::f64::consts::LN_2);
    let term1 = match pow2_exponent {
        Some(exponent) => e.mul(&exponent, &ln_two),
        None => e.scalar(0.0),
    };
    let term2 = logbeta_sum.unwrap_or_else(|| e.scalar(0.0));
    e.add(&term1, &term2)
}

/// Extract element `idx` (0-based) of a rank-1 tensor `vec` as a `Scalar`,
/// via `stablehlo.slice` + `stablehlo.reshape` — the same idiom
/// used for fixed components. No bounds-check plumbing is needed because
/// [`lkj_cholesky_logpdf`]'s `idx` always ranges over `0..n` for the ALREADY
/// statically-known `n` (its own caller's loop bound), never an arbitrary
/// selector reachable from untrusted FlatPDL.
fn vector_elem(e: &mut Emitter, vec: &Value, idx: u64) -> Value {
    let batch = e.batch_rank(vec);
    if batch == 0 {
        let sliced = e.slice(vec, &[idx], &[idx + 1], &[1]);
        return e.reshape(&sliced, MlirTy::Scalar);
    }
    // Element `idx` of every vector cell: slice the cell axis behind the batch axes.
    let MlirTy::Ranked(dims) = &vec.ty else {
        unreachable!("a batched vector is ranked")
    };
    let dims = dims
        .iter()
        .map(|d| d.expect("a batched vector cell has static extents"))
        .collect::<Vec<_>>();
    let mut starts = vec![0; dims.len()];
    let mut limits = dims.clone();
    starts[batch] = idx;
    limits[batch] = idx + 1;
    let sliced = e.slice(vec, &starts, &limits, &vec![1; dims.len()]);
    e.reshape_cell(&sliced, MlirTy::Scalar)
}

/// §08 Wishart, verbatim: `((nu-n-1)/2) log|X| - (1/2) tr(V^-1 X) -
/// (nu*n/2) log2 - (nu/2) log|V| - logGamma_n(nu/2)`. `n` (the row/column
/// count of `scale`, i.e. `V`) comes from `scale`'s own statically-known
/// shape ([`static_square_matrix_dim`]); the variate `X` is then checked
/// against that same `n` by [`require_matrix_dim`] BEFORE any matrix op
/// runs — same discipline as [`mvnormal_logpdf`]/[`require_square_cov`]
/// (Task 12). `L_V = cholesky(V)`/`L_X = cholesky(X)` are each computed ONCE
/// and reused for both their own `log|.|` term and
/// [`trace_via_frobenius`]'s `tr(V^-1 X)`; `nu/2` is likewise computed once
/// and reused for [`log_mv_gamma`]'s argument and its own `log|V|`
/// coefficient.
fn wishart_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let scale_id = p.field_id(e, "scale")?;
    let scale = e.lower_node(scale_id)?;
    let n = static_square_matrix_dim(e, scale_id, &scale, "Wishart", "scale")?;
    require_matrix_dim(e, p.variate_id()?, v, n, "Wishart", "X")?;
    let nu = p.get(e, "nu")?;

    let pd = e.positive_definite_factor(scale_id, "Wishart", "scale", &scale)?;
    let l_v = pd.factor.clone();
    let l_x = e.cholesky(v);
    let log_det_x = log_det_from_chol(e, &l_x);
    let log_det_v = log_det_from_diag(e, &pd.diagonal);
    e.finish_positive_definite(&pd, Some(&log_det_v));
    let tr = trace_via_frobenius(e, &l_v, &l_x);

    let half = e.scalar(0.5);
    let n_plus_one = e.scalar(n as f64 + 1.0);
    let nu_minus_n1 = e.sub(&nu, &n_plus_one); // nu - n - 1
    let coef1 = e.mul(&half, &nu_minus_n1);
    let term1 = e.mul(&coef1, &log_det_x); // (nu-n-1)/2 * log|X|

    let neg_half = e.scalar(-0.5);
    let term2 = e.mul(&neg_half, &tr); // -1/2 * tr(V^-1 X)

    let n_val = e.scalar(n as f64);
    let nu_n = e.mul(&nu, &n_val);
    let ln_two = e.scalar(std::f64::consts::LN_2);
    let nu_n_ln_two = e.mul(&nu_n, &ln_two);
    let neg_half_nu_n_ln_two = e.mul(&neg_half, &nu_n_ln_two); // -(nu*n/2) * log2

    let half_nu = e.mul(&half, &nu);
    let neg_half_nu = e.neg(&half_nu);
    let term4 = e.mul(&neg_half_nu, &log_det_v); // -(nu/2) * log|V|

    let log_mvgamma = log_mv_gamma(e, n, &half_nu);
    let neg_log_mvgamma = e.neg(&log_mvgamma);

    let t1 = e.add(&term1, &term2);
    let t2 = e.add(&t1, &neg_half_nu_n_ln_two);
    let t3 = e.add(&t2, &term4);
    Ok(e.add(&t3, &neg_log_mvgamma))
}

/// §08 InverseWishart, verbatim: `(nu/2) log|Psi| - ((nu+n+1)/2) log|X| -
/// (1/2) tr(Psi X^-1) - (nu*n/2) log2 - logGamma_n(nu/2)`. Same `n`/shape-
/// guard discipline as [`wishart_logpdf`], reading `n` off `scale` (i.e.
/// `Psi`) and checking the variate `X` against it. `tr(Psi X^-1)` is
/// computed as `tr(X^-1 Psi)` instead (trace is cyclic: `tr(AB) = tr(BA)`),
/// via [`trace_via_frobenius`]`(l_x, l_psi)` — exactly the task brief's
/// "symmetric" `tr(Psi X^-1) = ||L_X^-1 L_Psi||_F^2` form, so `L_X` (needed
/// anyway for `log|X|`) doubles as the trace's left Cholesky factor instead
/// of computing a third one. `nu/2` is reused for [`log_mv_gamma`]'s
/// argument and the leading `log|Psi|` coefficient, same reuse discipline as
/// [`wishart_logpdf`].
fn inverse_wishart_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let scale_id = p.field_id(e, "scale")?;
    let psi = e.lower_node(scale_id)?;
    let n = static_square_matrix_dim(e, scale_id, &psi, "InverseWishart", "scale")?;
    require_matrix_dim(e, p.variate_id()?, v, n, "InverseWishart", "X")?;
    let nu = p.get(e, "nu")?;

    let pd = e.positive_definite_factor(scale_id, "InverseWishart", "scale", &psi)?;
    let l_psi = pd.factor.clone();
    let l_x = e.cholesky(v);
    let log_det_psi = log_det_from_diag(e, &pd.diagonal);
    e.finish_positive_definite(&pd, Some(&log_det_psi));
    let log_det_x = log_det_from_chol(e, &l_x);
    let tr = trace_via_frobenius(e, &l_x, &l_psi); // tr(X^-1 Psi) = tr(Psi X^-1)

    let half = e.scalar(0.5);
    let half_nu = e.mul(&half, &nu);
    let term1 = e.mul(&half_nu, &log_det_psi); // (nu/2) * log|Psi|

    let n_plus_one = e.scalar(n as f64 + 1.0);
    let nu_plus_n1 = e.add(&nu, &n_plus_one); // nu + n + 1
    let neg_half = e.scalar(-0.5);
    let neg_half_nu_n1 = e.mul(&neg_half, &nu_plus_n1);
    let term2 = e.mul(&neg_half_nu_n1, &log_det_x); // -(nu+n+1)/2 * log|X|

    let term3 = e.mul(&neg_half, &tr); // -1/2 * tr(...)

    let n_val = e.scalar(n as f64);
    let nu_n = e.mul(&nu, &n_val);
    let ln_two = e.scalar(std::f64::consts::LN_2);
    let nu_n_ln_two = e.mul(&nu_n, &ln_two);
    let neg_half_nu_n_ln_two = e.mul(&neg_half, &nu_n_ln_two); // -(nu*n/2) * log2

    let log_mvgamma = log_mv_gamma(e, n, &half_nu);
    let neg_log_mvgamma = e.neg(&log_mvgamma);

    let t1 = e.add(&term1, &term2);
    let t2 = e.add(&t1, &term3);
    let t3 = e.add(&t2, &neg_half_nu_n_ln_two);
    Ok(e.add(&t3, &neg_log_mvgamma))
}

/// §08 LKJ, verbatim: `log f = (eta-1) log det(C) - log c_n(eta)`. `n`
/// (fixed, spec's own explicit dimension kwarg — see the batch doc comment)
/// is read via [`literal_fixed_positive_int`], then the variate `C` is
/// checked against it by [`require_matrix_dim`] before `cholesky` runs. No
/// `@sample` builder (`sample: None`).
fn correlation_masks(e: &mut Emitter, v: &Value, n: u64) -> (Value, Value) {
    let positions = e.index_vector(n, true);
    let square = MlirTy::Ranked(vec![Some(n), Some(n)]);
    let rows = e.broadcast_in_dim(&positions, &[0], square.clone());
    let cols = e.broadcast_in_dim(&positions, &[1], square);
    let diagonal = e.compare("EQ", &rows, &cols);
    let upper = e.compare("LT", &rows, &cols);
    let zero = e.scalar(0.0);
    let one = e.scalar(1.0);
    let identity = e.select(&diagonal, &one, &zero);
    let batch = e.batch_rank(v) as u64;
    let lift = |e: &mut Emitter, value: &Value| {
        let lifted = e.broadcast_in_dim(value, &[batch, batch + 1], v.ty.clone());
        e.axes_view(&lifted, e.axes_of(v))
    };
    (lift(e, &identity), lift(e, &upper))
}

/// Match the affine/simplex membership convention: allow eight rounding errors
/// per row entry. The tolerance scales with the emitted precision, not f64.
fn correlation_tolerance(e: &mut Emitter, n: u64) -> Value {
    let epsilon = match e.dtype() {
        Dtype::F32 => f64::from(f32::EPSILON),
        Dtype::F64 => f64::EPSILON,
    };
    e.scalar(8.0 * n as f64 * epsilon)
}

fn lkj_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let n = literal_fixed_positive_int(e, p, "n", "LKJ", "logdensity")?;
    require_matrix_dim(e, p.variate_id()?, v, n, "LKJ", "C")?;
    let eta = p.get(e, "eta")?;

    let (identity, _) = correlation_masks(e, v, n);
    let tolerance = correlation_tolerance(e, n);
    let one = e.scalar(1.0);
    let limit = e.add(&one, &tolerance);
    let magnitude = e.abs(v);
    let bounded = e.compare("LE", &magnitude, &limit);
    let bounded = e.reduce_all(&bounded);
    let diagonal = e.diag(v);
    let difference = e.sub(&diagonal, &one);
    let difference = e.abs(&difference);
    let unit = e.compare("LE", &difference, &tolerance);
    let unit = e.reduce_all(&unit);
    let batch = e.batch_rank(v);
    let mut permutation = (0..batch as u64).collect::<Vec<_>>();
    permutation.extend([batch as u64 + 1, batch as u64]);
    let transpose = e.transpose(v, &permutation);
    let transpose = e.axes_view(&transpose, e.axes_of(v));
    let difference = e.sub(v, &transpose);
    let difference = e.abs(&difference);
    let symmetric = e.compare("LE", &difference, &tolerance);
    let symmetric = e.reduce_all(&symmetric);
    let structural = e.and(&bounded, &unit);
    let structural = e.and(&structural, &symmetric);
    let safe = e.select(&structural, v, &identity);
    let l_c = e.cholesky(&safe);
    let diagonal = e.diag(&l_c);
    let zero = e.scalar(0.0);
    let positive = e.compare("GT", &diagonal, &zero);
    let infinity = e.scalar(f64::INFINITY);
    let finite = e.compare("LT", &diagonal, &infinity);
    let positive = e.and(&positive, &finite);
    let positive = e.reduce_all(&positive);
    let supported = e.and(&structural, &positive);
    let l_c = e.select(&supported, &l_c, &identity);
    let log_det_c = log_det_from_chol(e, &l_c);

    let eta = e.select(&supported, &eta, &one);
    let eta_minus_one = e.sub(&eta, &one);
    let term1 = e.mul(&eta_minus_one, &log_det_c);

    let log_cn = log_cn_lkj(e, n, &eta);
    let neg_log_cn = e.neg(&log_cn);
    let density = e.add(&term1, &neg_log_cn);
    let outside = e.scalar(f64::NEG_INFINITY);
    Ok(e.select(&supported, &density, &outside))
}

/// Membership of a (possibly batched) real n×n matrix `v` in §08
/// LKJCholesky's support, the fork's `corrcholesky(n)`: lower-triangular with
/// a positive diagonal and unit-norm rows. Returns the per-cell `i1` predicate
/// and `v` with every cell outside the support replaced by the identity, so
/// a density can read it without non-finite intermediates.
///
/// Only rounding is tolerated: entries at most `1 + tol` in magnitude, an
/// exactly zero upper triangle, a diagonal `> 0`, and `|sum_j L_ij^2 - 1| <=
/// tol` per row, with [`correlation_tolerance`]'s precision-scaled `tol`.
/// `NaN` fails the magnitude bound.
pub(crate) fn corr_cholesky_support(e: &mut Emitter, v: &Value, n: u64) -> (Value, Value) {
    let (identity, upper) = correlation_masks(e, v, n);
    let tolerance = correlation_tolerance(e, n);
    let zero = e.scalar(0.0);
    let one = e.scalar(1.0);
    let limit = e.add(&one, &tolerance);
    let magnitude = e.abs(v);
    let bounded = e.compare("LE", &magnitude, &limit);
    let bounded = e.reduce_all(&bounded);
    let diagonal = e.diag(v);
    let positive = e.compare("GT", &diagonal, &zero);
    let positive = e.reduce_all(&positive);
    let upper_values = e.select(&upper, v, &zero);
    let triangular = e.compare("EQ", &upper_values, &zero);
    let triangular = e.reduce_all(&triangular);
    let structural = e.and(&bounded, &positive);
    let structural = e.and(&structural, &triangular);
    let safe = e.select(&structural, v, &identity);
    let squares = e.mul(&safe, &safe);
    let norms = e.reduce_sum_last_axis(&squares);
    let difference = e.sub(&norms, &one);
    let difference = e.abs(&difference);
    let unit = e.compare("LE", &difference, &tolerance);
    let unit = e.reduce_all(&unit);
    let supported = e.and(&structural, &unit);
    let safe = e.select(&supported, &safe, &identity);
    (supported, safe)
}

/// §08 LKJCholesky, verbatim: `log f = sum_{i=2}^{n} (n-i+2*eta-2) log L_ii -
/// log c_n(eta)`, `L_ii = diag(L)` (`i` 1-based, spec's own convention — its
/// 0-based array position is `i-1`, read via [`vector_elem`]). The variate
/// `L` (already itself the Cholesky factor — unlike [`lkj_logpdf`]'s `C`,
/// nothing here calls [`Emitter::cholesky`] at all) is checked square/sized
/// against `n` by [`require_matrix_dim`] before [`Emitter::diag`] runs. No
/// `@sample` builder (`sample: None`).
fn lkj_cholesky_logpdf(e: &mut Emitter, p: &Params, v: &Value) -> Result<Value, EmitError> {
    let n = literal_fixed_positive_int(e, p, "n", "LKJCholesky", "logdensity")?;
    require_matrix_dim(e, p.variate_id()?, v, n, "LKJCholesky", "L")?;
    let eta = p.get(e, "eta")?;

    let (supported, safe) = corr_cholesky_support(e, v, n);
    let one = e.scalar(1.0);
    let diag_l = e.diag(&safe);
    let eta = e.select(&supported, &eta, &one);
    let two = e.scalar(2.0);
    let two_eta = e.mul(&two, &eta);

    let mut acc: Option<Value> = None;
    for i in 2..=n {
        let l_ii = vector_elem(e, &diag_l, i - 1);
        let log_l_ii = e.log(&l_ii);
        let coef_shift = e.scalar(n as f64 - i as f64 - 2.0);
        let coef = e.add(&two_eta, &coef_shift); // n - i + 2*eta - 2
        let term = e.mul(&coef, &log_l_ii);
        acc = Some(match acc {
            None => term,
            Some(a) => e.add(&a, &term),
        });
    }
    let sum_terms = acc.unwrap_or_else(|| e.scalar(0.0));

    let log_cn = log_cn_lkj(e, n, &eta);
    let neg_log_cn = e.neg(&log_cn);
    let density = e.add(&sum_terms, &neg_log_cn);
    let outside = e.scalar(f64::NEG_INFINITY);
    Ok(e.select(&supported, &density, &outside))
}

// ---- §08 rejection-based continuous `@sample` batch (Task 15) ---------------
//
// Gamma/Beta/ChiSquared/StudentT/InverseGamma/GeneralizedNormal + Dirichlet:
// the distributions whose sampler needs a rejection loop (no closed-form
// inverse-CDF), built on the shared Marsaglia–Tsang Gamma core
// [`draw_gamma`]. Every one of them reduces to Gamma draws (§08 equivalences):
// Beta is a ratio of two Gammas, ChiSquared is `Gamma(k/2, 1/2)`, StudentT is
// a Normal/ChiSquared ratio, InverseGamma is `1/Gamma`, GeneralizedNormal is a
// signed Gamma power, and Dirichlet normalizes a vector of independent Gammas.
//
// [`draw_gamma`] emits a single `stablehlo.while` (via
// [`Emitter::while_loop`]): it pre-draws a fixed-size candidate batch
// (`MAXITER` standard-normal `Z` and uniform `U` values) OUTSIDE the loop and
// indexes it by the loop counter with [`Emitter::dynamic_slice_scalar`],
// because `stablehlo.rng` is XLA-seeded/stateless — an in-loop `rng` call
// could repeat values (biasing or hanging the loop), and the no-arg `@sample`
// surface deliberately threads no `rng_bit_generator` state. `MAXITER = 128`:
// Marsaglia–Tsang's per-candidate acceptance is ≈95% (for the boosted shape
// `>= 1` it targets), so P(all 128 candidates reject) ≈ 0.05^128 ≈ 1e-166 —
// far below f32 rounding. On the (astronomically unlikely) all-reject path the
// loop returns its LAST candidate rather than looping forever; the resulting
// tail bias is ~1e-166, orders of magnitude below f32 epsilon (~1e-7) — an
// acceptable, documented approximation, NOT a mislowering.
//
// The shape `alpha` may be a runtime (`elementof`-declared) parameter, so this
// cannot branch structurally at emit time on `alpha < 1` (Marsaglia–Tsang
// itself needs `alpha >= 1`). Instead it uses the standard boost: draw with
// `alpha_boosted = select(alpha < 1, alpha + 1, alpha)` (always `>= 1`), then
// multiply by `select(alpha < 1, U0^(1/alpha), 1)` for one extra uniform `U0`
// — matching `jax.random.gamma`, correct for every `alpha > 0` with no
// emit-time case split (verified distributionally, Task 15 report).
//
// Independence caveat: Beta/StudentT draw two Gammas, each with its own
// `Z`/`U`/`U0` `stablehlo.rng` ops, and assume those draws are
// mutually independent — a cross-instruction property, unlike Task 12's
// MvNormal, which issues exactly one `rng` call and so never faces it. The
// assumption rests on distinct `stablehlo.rng` ops producing independent
// streams: RNG ops are conventionally excluded from CSE/DCE in HLO-family
// compilers precisely because they are stateful-by-design, and this
// XLA-seeded vertical threads no explicit key (the same property the
// pre-drawn `Z` vs `U` batches within one Gamma already lean on). That is
// DEFENSIBLE but not proven in-crate — it is verified numerically by the
// flatppl-testsuite JAX gate (Task 17), not derived here.

/// The rejection loop's fixed candidate-batch size — see the batch doc
/// comment for why 128 makes the all-reject tail bias negligible.
const MAXITER: u64 = 128;

/// Draw a `Gamma(shape, rate)` variate via Marsaglia–Tsang rejection (the
/// shared core every sampler in this batch reduces to). Dispatches on the
/// [`Emitter::batch_shape`] fan-out override: a scalar draw (`None`) takes the
/// unchanged [`draw_gamma_scalar`] path (one scalar `Value`, byte-identical to
/// before); a batched `iid(K, n)` draw (`Some([n])`) takes the masked-lane
/// [`draw_gamma_batched`] path (a `tensor<n×f32>` of iid draws). `shape`/`rate`
/// stay scalar (the same for every lane of an `iid(Gamma(...), n)`) and
/// broadcast over the `[n]` batch via [`Emitter::binary`]/[`Emitter::compare`]/
/// [`Emitter::select`]'s auto-broadcast.
fn draw_gamma(e: &mut Emitter, shape: &Value, rate: &Value) -> Value {
    draw_gamma_scaled(e, shape, rate, GammaScale::Value)
}

fn draw_gamma_scaled(e: &mut Emitter, shape: &Value, rate: &Value, scale: GammaScale) -> Value {
    match e.batch_shape() {
        Some(dims) if dims.len() == 1 => draw_gamma_batched(e, shape, rate, dims[0], scale),
        _ => draw_gamma_scalar(e, shape, rate, scale),
    }
}

/// The scalar Marsaglia–Tsang rejection draw — see the batch doc comment for
/// the `MAXITER`/pre-drawn-batch/boost design. Emits exactly one
/// `stablehlo.while`; the returned [`Value`] is a `Scalar`.
///
/// Marsaglia–Tsang for the boosted shape `a = alpha_boosted (>= 1)`: with
/// `d = a - 1/3` and `c = 1/sqrt(9 d)`, each candidate `(Z, U)` forms
/// `V = (1 + c Z)^3` and is accepted when both `V > 0` and
/// `log U < 1/2 Z^2 + d - d*V + d*log(V)`, returning `d*V` (a `Gamma(a, 1)`
/// variate). The loop carries `(i: i32 counter, accepted: i1, result: f32)`;
/// its condition is `!accepted && i < MAXITER`, and — since the body runs only
/// while `!accepted` — the body sets `accepted := accept_this` and
/// `result := candidate` unconditionally (so `result` holds the accepted
/// candidate on success, or the last candidate on the all-reject path). The
/// final `Gamma(shape, rate)` is `result * boost / rate`, with `boost` the
/// shape-`< 1` correction.
fn draw_gamma_scalar(e: &mut Emitter, shape: &Value, rate: &Value, scale: GammaScale) -> Value {
    let zero = e.scalar(0.0);
    let one = e.scalar(1.0);

    // boost setup: alpha_boosted = select(shape < 1, shape + 1, shape).
    let shape_lt_one = e.compare("LT", shape, &one);
    let shape_plus_one = e.add(shape, &one);
    let alpha_boosted = e.select(&shape_lt_one, &shape_plus_one, shape);

    // d = alpha_boosted - 1/3 ; c = 1 / sqrt(9 d).
    let third = e.scalar(1.0 / 3.0);
    let d = e.sub(&alpha_boosted, &third);
    let nine = e.scalar(9.0);
    let nine_d = e.mul(&nine, &d);
    let sqrt_nine_d = e.sqrt(&nine_d);
    let c = e.div(&one, &sqrt_nine_d);

    // Pre-draw the candidate batches OUTSIDE the loop (see the batch doc
    // comment): Z ~ Normal(0, 1), U ~ Uniform(0, 1), each length MAXITER.
    let batch_ty = MlirTy::Ranked(vec![Some(MAXITER)]);
    let z_batch = e.rng("NORMAL", &batch_ty);
    let u_batch = e.rng("UNIFORM", &batch_ty);

    let i0 = e.int_const(0);
    let acc0 = e.bool_const(false);
    let res0 = e.scalar(0.0);
    let float_ty = MlirTy::Scalar.render(e.dtype(), ElemKind::Real);
    let carried_tys = [
        "tensor<i32>".to_string(),
        "tensor<i1>".to_string(),
        float_ty,
    ];

    let results = e.while_loop(
        &[i0, acc0, res0],
        &carried_tys,
        // cond: !accepted && i < MAXITER
        |e, args| {
            let max = e.int_const(MAXITER as i64);
            let lt = e.int_compare("LT", &args[0], &max);
            let not_acc = e.not(&args[1]);
            e.and(&not_acc, &lt)
        },
        // do: draw candidate i, test acceptance, advance the counter
        |e, args| {
            let i = &args[0];
            let z = e.dynamic_slice_scalar(&z_batch, i);
            let u = e.dynamic_slice_scalar(&u_batch, i);

            // V = (1 + c Z)^3
            let cz = e.mul(&c, &z);
            let base = e.add(&one, &cz);
            let base_sq = e.mul(&base, &base);
            let v = e.mul(&base_sq, &base);

            // candidate = d V (the Gamma(alpha_boosted, 1) draw for this V)
            let candidate = e.mul(&d, &v);

            // accept: V > 0 && log U < 1/2 Z^2 + d - d V + d log V
            let half = e.scalar(0.5);
            let z_sq = e.mul(&z, &z);
            let half_z_sq = e.mul(&half, &z_sq);
            let d_v = e.mul(&d, &v);
            let neg_d_v = e.neg(&d_v);
            let log_v = e.log(&v);
            let d_log_v = e.mul(&d, &log_v);
            let rhs_a = e.add(&half_z_sq, &d);
            let rhs_b = e.add(&rhs_a, &neg_d_v);
            let rhs = e.add(&rhs_b, &d_log_v);
            let log_u = e.log(&u);
            let lt_test = e.compare("LT", &log_u, &rhs);
            let v_pos = e.compare("GT", &v, &zero);
            let accept_this = e.and(&lt_test, &v_pos);

            let one_i = e.int_const(1);
            let next_i = e.int_add(i, &one_i);
            vec![next_i, accept_this, candidate]
        },
    );
    let g0 = results[2].clone();

    finish_gamma(e, &g0, shape, &shape_lt_one, rate, scale)
}

/// Where a Gamma draw ends up: the variate, or its logarithm.
#[derive(Clone, Copy, PartialEq)]
enum GammaScale {
    Value,
    Log,
}

/// Apply the shape-`< 1` boost and the rate to the boosted-shape draw `g0`.
/// The boost is `U0^(1/shape)`, which for a shape well below one falls under the
/// smallest float32 for a visible share of draws. On the log scale it is
/// `log(U0) / shape` and stays finite, so normalizing draws (Beta, Dirichlet) keeps
/// cells that the value scale would round to exactly 0 or 1.
fn finish_gamma(
    e: &mut Emitter,
    g0: &Value,
    shape: &Value,
    shape_lt_one: &Value,
    rate: &Value,
    scale: GammaScale,
) -> Value {
    let one = e.scalar(1.0);
    let u0 = e.rng("UNIFORM", &MlirTy::Scalar);
    if scale == GammaScale::Log {
        let log_g0 = e.log(g0);
        let log_u0 = e.log(&u0);
        let log_boost = e.div(&log_u0, shape);
        let zero = e.scalar(0.0);
        let log_boost = e.select(shape_lt_one, &log_boost, &zero);
        let log_g = e.add(&log_g0, &log_boost);
        let log_rate = e.log(rate);
        return e.sub(&log_g, &log_rate);
    }
    // boost = select(shape < 1, U0^(1/shape), 1) ; result = g0 * boost / rate.
    let inv_shape = e.div(&one, shape);
    let boost_raw = e.pow(&u0, &inv_shape);
    let boost = e.select(shape_lt_one, &boost_raw, &one);
    let g = e.mul(g0, &boost);
    e.div(&g, rate)
}

/// The batched (Tier-2 fan-out) Marsaglia–Tsang draw: `n` iid
/// `Gamma(shape, rate)` variates as a `tensor<n×f32>`, one masked
/// `stablehlo.while`. Same maths as [`draw_gamma_scalar`]; the difference is
/// the rejection is done PER LANE with a `tensor<n×i1>` accept mask. Each
/// iteration keeps an already-accepted lane's value and takes the current
/// candidate for a not-yet-accepted lane (`result := select(accepted, result,
/// candidate)`, `accepted := accepted || accept_this`) — so a lane latches on
/// its FIRST accepted candidate, and an all-reject lane ends on the last
/// candidate exactly as [`draw_gamma_scalar`] does. The loop runs until
/// `all(accepted)` (or `MAXITER`). `shape`/`rate` may be scalar for an iid batch
/// or `[n]` parameters for distinct row laws.
///
/// The candidate batches are pre-drawn OUTSIDE the loop at `[MAXITER, n]` (via
/// a temporary `[MAXITER, n]` [`Emitter::batch_shape`], restored to `[n]` for
/// the trailing per-lane boost uniform) — the same fixed-key-advance discipline
/// [`draw_gamma_scalar`] uses (a `[n]` row read per iteration by
/// [`Emitter::dynamic_slice_row`]), so the whole draw stays reproducible.
fn draw_gamma_batched(
    e: &mut Emitter,
    shape: &Value,
    rate: &Value,
    n: u64,
    scale: GammaScale,
) -> Value {
    let zero = e.scalar(0.0);
    let one = e.scalar(1.0);

    // Boost each shape below one, including row-varying parameters.
    let shape_lt_one = e.compare("LT", shape, &one);
    let shape_plus_one = e.add(shape, &one);
    let alpha_boosted = e.select(&shape_lt_one, &shape_plus_one, shape);

    // d = alpha_boosted - 1/3 ; c = 1 / sqrt(9 d).
    let third = e.scalar(1.0 / 3.0);
    let d = e.sub(&alpha_boosted, &third);
    let nine = e.scalar(9.0);
    let nine_d = e.mul(&nine, &d);
    let sqrt_nine_d = e.sqrt(&nine_d);
    let c = e.div(&one, &sqrt_nine_d);

    // Pre-draw the [MAXITER, n] candidate batches OUTSIDE the loop (fixed key
    // advance → reproducible). Size them via a temporary [MAXITER, n] batch
    // shape, then restore the [n] fan-out shape for the trailing boost uniform.
    e.set_batch_shape(vec![MAXITER, n]);
    let z_batch = e.rng("NORMAL", &MlirTy::Scalar);
    let u_batch = e.rng("UNIFORM", &MlirTy::Scalar);
    e.set_batch_shape(vec![n]);

    let i0 = e.int_const(0);
    let acc0 = e.bool_batch_const(n, false);
    let res0 = e.constant(0.0, MlirTy::Ranked(vec![Some(n)]));
    // The `[n]×i1` accept-mask and `[n]×f32` result carried-variable types
    // (MlirTy carries no i1 element type — see `Emitter::bool_batch_const`).
    let batch_i1 = format!("tensor<{n}xi1>");
    let batch_f = MlirTy::Ranked(vec![Some(n)]).render(e.dtype(), ElemKind::Real);
    let carried_tys = ["tensor<i32>".to_string(), batch_i1, batch_f];

    let results = e.while_loop(
        &[i0, acc0, res0],
        &carried_tys,
        // cond: i < MAXITER && !all(accepted)
        |e, args| {
            let max = e.int_const(MAXITER as i64);
            let lt = e.int_compare("LT", &args[0], &max);
            let all_acc = e.reduce_all(&args[1]);
            let not_all = e.not(&all_acc);
            e.and(&lt, &not_all)
        },
        // do: draw the [n] candidate row i, test per lane, keep first accepts
        |e, args| {
            let i = &args[0];
            let accepted = &args[1];
            let result = &args[2];
            let z = e.dynamic_slice_row(&z_batch, i);
            let u = e.dynamic_slice_row(&u_batch, i);

            // V = (1 + c Z)^3  (c scalar broadcasts over the [n] row)
            let cz = e.mul(&c, &z);
            let base = e.add(&one, &cz);
            let base_sq = e.mul(&base, &base);
            let v = e.mul(&base_sq, &base);

            // candidate = d V (the Gamma(alpha_boosted, 1) draw for this V)
            let candidate = e.mul(&d, &v);

            // accept: V > 0 && log U < 1/2 Z^2 + d - d V + d log V  (per lane)
            let half = e.scalar(0.5);
            let z_sq = e.mul(&z, &z);
            let half_z_sq = e.mul(&half, &z_sq);
            let d_v = e.mul(&d, &v);
            let neg_d_v = e.neg(&d_v);
            let log_v = e.log(&v);
            let d_log_v = e.mul(&d, &log_v);
            let rhs_a = e.add(&half_z_sq, &d);
            let rhs_b = e.add(&rhs_a, &neg_d_v);
            let rhs = e.add(&rhs_b, &d_log_v);
            let log_u = e.log(&u);
            let lt_test = e.compare("LT", &log_u, &rhs);
            let v_pos = e.compare("GT", &v, &zero);
            let accept_this = e.and(&lt_test, &v_pos);

            // Per-lane latch (`accepted` is the OLD flag): a lane that has
            // already accepted keeps its FIRST accepted candidate; a lane not
            // yet accepted takes THIS iteration's candidate (so it tracks the
            // latest candidate until it accepts, and an all-reject lane ends on
            // the last candidate — matching `draw_gamma_scalar`'s fallback, not
            // a spurious 0). `accepted := accepted || accept_this`.
            let new_result = e.select(accepted, result, &candidate);
            let new_accepted = e.or(accepted, &accept_this);

            let one_i = e.int_const(1);
            let next_i = e.int_add(i, &one_i);
            vec![next_i, new_accepted, new_result]
        },
    );
    let g0 = results[2].clone();

    // U0 is now a [n] per-lane uniform (batch shape restored above); the scalar
    // `shape_lt_one` predicate and scalar `1` broadcast over the [n] boost.
    finish_gamma(e, &g0, shape, &shape_lt_one, rate, scale)
}

/// Independent `Gamma(shape, 1)` draws, one per cell of the static tensor
/// `shape`, in ONE masked rejection loop over all cells. The loop runs until
/// its slowest cell accepts, which beats one loop per cell.
fn draw_unit_gammas(e: &mut Emitter, shape: &Value) -> Value {
    draw_unit_gammas_scaled(e, shape, GammaScale::Value)
}

fn draw_unit_gammas_scaled(e: &mut Emitter, shape: &Value, scale: GammaScale) -> Value {
    let MlirTy::Ranked(dims) = &shape.ty else {
        panic!("draw_unit_gammas expects a ranked shape tensor");
    };
    let cells = dims
        .iter()
        .map(|d| d.expect("draw_unit_gammas needs static dims"))
        .product();
    let outer = e.batch_shape();
    let flat = e.reshape(shape, MlirTy::Ranked(vec![Some(cells)]));
    let one = e.scalar(1.0);
    let draws = draw_gamma_batched(e, &flat, &one, cells, scale);
    match outer {
        Some(dims) => e.set_batch_shape(dims),
        None => e.clear_batch_shape(),
    }
    e.reshape(&draws, shape.ty.clone())
}

/// A standard `dist` draw at the full shape `dims`, whatever fan-out shape
/// is active.
fn draw_standard(e: &mut Emitter, dist: &str, dims: &[u64]) -> Value {
    let outer = e.batch_shape();
    e.clear_batch_shape();
    let draw = e.rng(
        dist,
        &MlirTy::Ranked(dims.iter().map(|&d| Some(d)).collect()),
    );
    if let Some(dims) = outer {
        e.set_batch_shape(dims);
    }
    draw
}

/// §08 Gamma's sampler: [`draw_gamma`] on the `shape`/`rate` kwargs directly.
fn gamma_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let shape = p.get(e, "shape")?;
    let rate = p.get(e, "rate")?;
    Ok(draw_gamma(e, &shape, &rate))
}

/// §08 Beta's sampler, verbatim: `X / (X + Y)`, `X ~ Gamma(alpha, 1)`, `Y ~
/// Gamma(beta, 1)` — two independent [`draw_gamma`] draws (see the batch doc
/// comment's independence caveat).
fn beta_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let alpha = p.get(e, "alpha")?;
    let beta = p.get(e, "beta")?;
    let one = e.scalar(1.0);
    // X / (X + Y) = 1 / (1 + exp(log Y - log X)), on the log scale so that two
    // underflowing float32 Gammas give a ratio, not 0/0.
    let x = draw_gamma_scaled(e, &alpha, &one, GammaScale::Log);
    let y = draw_gamma_scaled(e, &beta, &one, GammaScale::Log);
    let gap = e.sub(&y, &x);
    let odds = e.exp(&gap);
    let denominator = e.add(&one, &odds);
    Ok(e.div(&one, &denominator))
}

/// Bartlett factor A has independent N(0,1) entries below the diagonal
/// and A[i,i]^2 ~ ChiSquared(nu - i) for zero-based i. With scale L Lᵀ,
/// the two laws are row Grams of L A and L A⁻ᵀ respectively.
fn wishart_sample(e: &mut Emitter, p: &Params, inverse: bool) -> Result<Value, EmitError> {
    let name = if inverse { "InverseWishart" } else { "Wishart" };
    let scale_id = p.field_id(e, "scale")?;
    let scale = e.lower_node(scale_id)?;
    let scale = e.convert(&scale, ElemKind::Real);
    let n = static_square_matrix_dim(e, scale_id, &scale, name, "scale")?;
    if n == 0 {
        return Err(EmitError::at(
            scale_id,
            format!("{name} needs a nonempty scale matrix"),
        ));
    }
    let l = e.wishart_sample_factor(scale_id, name, &scale)?;
    let nu = p.get(e, "nu")?;
    let nu = e.convert(&nu, ElemKind::Real);
    if e.cell_ty(&nu) != MlirTy::Scalar {
        return Err(EmitError::at(
            p.field_id(e, "nu")?,
            format!("{name} needs a scalar nu"),
        ));
    }
    if e.batch_rank(&nu) == 0
        && let Some(Scalar::Real(df)) = e.fixed_scalar_at(&nu, 0)
    {
        if !(df.is_finite() && df >= n as f64) {
            return Err(EmitError::at(
                p.field_id(e, "nu")?,
                format!("{name} requires finite nu >= {n}"),
            ));
        }
    } else {
        let minimum = e.scalar(n as f64);
        let infinity = e.scalar(f64::INFINITY);
        let finite = e.compare("LT", &nu, &infinity);
        let enough = e.compare("GE", &nu, &minimum);
        let valid = e.and(&finite, &enough);
        e.record_parameter_validity(&valid);
    }

    // One rejection loop for all diagonal entries across all samples.
    let (nu, l) = e.broadcast_batches(&nu, &l);
    let rank = e.batch_rank(&nu);
    let lanes = if rank == 0 {
        e.batch_shape().unwrap_or_default()
    } else {
        let MlirTy::Ranked(batch) = &nu.ty else {
            return Err(EmitError::at(
                scale_id,
                "Wishart requires ranked parameters",
            ));
        };
        batch[..rank]
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                EmitError::at(scale_id, "Wishart requires static broadcast dimensions")
            })?
    };
    let lead = lanes.len() as u64;
    let indices = e.index_vector(n, true);
    let offsets = e.convert(&indices, ElemKind::Real);
    let row_ty = MlirTy::Ranked(lanes.iter().copied().chain([n]).map(Some).collect());
    let nu = e.broadcast_in_dim(&nu, &(0..rank as u64).collect::<Vec<_>>(), row_ty.clone());
    let offsets = e.broadcast_in_dim(&offsets, &[lead], row_ty);
    let df = e.sub(&nu, &offsets);
    let half = e.scalar(0.5);
    let shapes = e.mul(&df, &half);
    let gamma = draw_unit_gammas(e, &shapes);
    let two = e.scalar(2.0);
    let squares = e.mul(&gamma, &two);
    let diag = e.sqrt(&squares);

    let mut dims = lanes;
    dims.extend([n, n]);
    let ty = MlirTy::Ranked(dims.iter().copied().map(Some).collect());
    let a = if n == 1 {
        e.reshape(&diag, ty)
    } else {
        let rows = e.broadcast_in_dim(&indices, &[lead], ty.clone());
        let cols = e.broadcast_in_dim(&indices, &[lead + 1], ty.clone());
        let lower = e.compare("GT", &rows, &cols);
        let diagonal = e.compare("EQ", &rows, &cols);
        // Threefry can lay out bits differently for different tensor ranks.
        // Use the same stream for an iid batch and an equal dotted batch.
        let normals = draw_standard(e, "NORMAL", &[dims.iter().product()]);
        let normals = e.reshape(&normals, ty.clone());
        let zero = e.scalar(0.0);
        let strict = e.select(&lower, &normals, &zero);
        let diag = e.broadcast_in_dim(&diag, &(0..=lead).collect::<Vec<_>>(), ty);
        e.select(&diagonal, &diag, &strict)
    };
    let a = e.axes_view(
        &a,
        Axes {
            batch: lead as usize,
            layers: vec![2],
        },
    );
    let factor = if inverse {
        let lt = crate::ops::adjoint_matrix(e, &l);
        let solved = e.tri_solve(&a, &lt);
        crate::ops::adjoint_matrix(e, &solved)
    } else {
        e.matmat(&l, &a)
    };
    Ok(crate::ops::row_gram(e, &factor))
}

/// §08: `LKJ(n, eta) = pushfwd(row_gram, LKJCholesky(n, eta))`.
/// The deterministic Gram preserves the Cholesky draw's RNG successor.
fn lkj_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let factor = lkj_cholesky_sample(e, p)?;
    let factor = e.axes_view(
        &factor,
        Axes {
            batch: usize::from(e.batch_shape().is_some()),
            layers: vec![2],
        },
    );
    Ok(crate::ops::row_gram(e, &factor))
}

/// Onion sampling (Lewandowski, Kurowicka and Joe 2009, §3.2): row `i` has
/// squared radius `Beta(i/2, eta + (n-i-1)/2)` and an independent uniform
/// direction on the `(i-1)`-sphere. All `2(n-1)` Gammas share one
/// [`draw_unit_gammas`] loop. One `[n, n]` normal draw, masked to its strictly
/// lower triangle, gives every row direction.
fn lkj_cholesky_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let n = literal_fixed_positive_int(e, p, "n", "LKJCholesky", "sample")?;
    let eta = p.get(e, "eta")?;
    let lanes = e.batch_shape().unwrap_or_default();
    let lead = lanes.len() as u64;
    let shape_of =
        |tail: &[u64]| MlirTy::Ranked(lanes.iter().chain(tail).map(|&d| Some(d)).collect());
    if n == 1 {
        return Ok(e.constant(1.0, shape_of(&[1, 1])));
    }
    let rows = n - 1;
    let row_ty = shape_of(&[rows]);
    let vector_ty = shape_of(&[n]);
    let matrix_ty = shape_of(&[n, n]);
    let lift = |e: &mut Emitter, v: &Value, dims: &[u64], ty: &MlirTy| {
        if &v.ty == ty {
            v.clone()
        } else {
            e.broadcast_in_dim(v, dims, ty.clone())
        }
    };

    // Rows i = 1..n-1: Beta(i/2, eta + (n-1-i)/2) as X / (X + Y).
    let index = e.index_vector(rows, false);
    let index = e.convert(&index, ElemKind::Real);
    let half = e.scalar(0.5);
    let alpha = e.mul(&index, &half);
    let top = e.scalar(rows as f64 / 2.0);
    let offset = e.sub(&top, &alpha);
    let alpha = lift(e, &alpha, &[lead], &row_ty);
    let offset = lift(e, &offset, &[lead], &row_ty);
    let eta_dims: Vec<u64> = match &eta.ty {
        MlirTy::Ranked(dims) => (0..dims.len() as u64).collect(),
        _ => Vec::new(),
    };
    let eta = lift(e, &eta, &eta_dims, &row_ty);
    let beta = e.add(&eta, &offset);
    let shapes = e.vector(&[alpha, beta]);
    let gammas = draw_unit_gammas(e, &shapes);
    let part = |e: &mut Emitter, j: u64| {
        let mut starts = vec![0; lead as usize + 2];
        starts[0] = j;
        let mut limits = vec![j + 1];
        limits.extend(&lanes);
        limits.push(rows);
        let strides = vec![1; starts.len()];
        let part = e.slice(&gammas, &starts, &limits, &strides);
        e.reshape(&part, row_ty.clone())
    };
    let x = part(e, 0);
    let y = part(e, 1);
    let total = e.add(&x, &y);
    let radius_squared = e.div(&x, &total);
    let diagonal_squared = e.div(&y, &total);
    let radius = e.sqrt(&radius_squared);
    let diagonal = e.sqrt(&diagonal_squared);
    // Row 0 is e_0: radius 0 and diagonal 1.
    let mut low = vec![0; lead as usize];
    low.push(1);
    let high = vec![0; low.len()];
    let radius = e.pad_zeros(&radius, &low, &high);
    let diagonal = e.pad_zeros(&diagonal, &low, &high);
    let positions = e.index_vector(n, true);
    let zero_index = e.int_value_const(0);
    let first = e.compare("EQ", &positions, &zero_index);
    let first = lift(e, &first, &[lead], &vector_ty);
    let one = e.scalar(1.0);
    let diagonal = e.select(&first, &one, &diagonal);

    let square = MlirTy::Ranked(vec![Some(n), Some(n)]);
    let row_index = e.broadcast_in_dim(&positions, &[0], square.clone());
    let column_index = e.broadcast_in_dim(&positions, &[1], square);
    let strictly_lower = e.compare("GT", &row_index, &column_index);
    let on_diagonal = e.compare("EQ", &row_index, &column_index);
    let first_column = e.compare("EQ", &column_index, &zero_index);
    let cell_dims = [lead, lead + 1];
    let strictly_lower = lift(e, &strictly_lower, &cell_dims, &matrix_ty);
    let on_diagonal = lift(e, &on_diagonal, &cell_dims, &matrix_ty);
    let first_column = lift(e, &first_column, &cell_dims, &matrix_ty);

    let mut normal_dims = lanes.clone();
    normal_dims.extend([n, n]);
    let normals = draw_standard(e, "NORMAL", &normal_dims);
    let zero = e.scalar(0.0);
    let normals = e.select(&strictly_lower, &normals, &zero);
    let squares = e.mul(&normals, &normals);
    let norm_squared = e.reduce_sum_last_axis(&squares);
    // A zero vector has probability zero under the continuous law. Give
    // that finite-precision case a valid direction without dividing by zero.
    // Row 0 always takes this path, and its zero radius keeps it zero.
    let nonzero = e.compare("GT", &norm_squared, &zero);
    let safe_norm_squared = e.select(&nonzero, &norm_squared, &one);
    let norm = e.sqrt(&safe_norm_squared);
    let scale = e.div(&radius, &norm);
    let row_dims: Vec<u64> = (0..=lead).collect();
    let scale = lift(e, &scale, &row_dims, &matrix_ty);
    let nonzero = lift(e, &nonzero, &row_dims, &matrix_ty);
    let radius = lift(e, &radius, &row_dims, &matrix_ty);
    let diagonal = lift(e, &diagonal, &row_dims, &matrix_ty);
    let directed = e.mul(&normals, &scale);
    let fallback = e.select(&first_column, &radius, &zero);
    let off_diagonal = e.select(&nonzero, &directed, &fallback);
    Ok(e.select(&on_diagonal, &diagonal, &off_diagonal))
}

/// §08 ChiSquared's sampler, verbatim: `Gamma(k/2, 1/2)` (the §08
/// equivalence — same reduction [`chi_squared_logpdf`] uses).
fn chi_squared_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let k = p.get(e, "k")?;
    let half = e.scalar(0.5);
    let half_k = e.mul(&half, &k);
    let rate = e.scalar(0.5);
    Ok(draw_gamma(e, &half_k, &rate))
}

/// §08 StudentT's sampler, verbatim: `Z / sqrt(V / nu)`, `Z ~ Normal(0, 1)`,
/// `V ~ ChiSquared(nu) = Gamma(nu/2, 1/2)`.
fn studentt_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let nu = p.get(e, "nu")?;
    let half = e.scalar(0.5);
    let half_nu = e.mul(&half, &nu);
    let rate = e.scalar(0.5);
    let v = draw_gamma(e, &half_nu, &rate);

    let z = e.rng("NORMAL", &MlirTy::Scalar);

    let v_over_nu = e.div(&v, &nu);
    let sqrt_term = e.sqrt(&v_over_nu);
    Ok(e.div(&z, &sqrt_term))
}

/// §08 InverseGamma's sampler, verbatim: `1 / Gamma(shape, rate = scale)`
/// (the §08 equivalence — `scale` is the underlying Gamma's RATE, mirroring
/// how [`inverse_gamma_logpdf`] treats it).
fn inverse_gamma_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let shape = p.get(e, "shape")?;
    let scale = p.get(e, "scale")?;
    let g = draw_gamma(e, &shape, &scale);
    let one = e.scalar(1.0);
    Ok(e.div(&one, &g))
}

/// §08 GeneralizedNormal's sampler, verbatim: `mean + alpha * sgn(U - 1/2) *
/// Gamma(1/beta, 1)^(1/beta)`, `U ~ Uniform(0, 1)`. `sgn(U - 1/2)` is composed
/// via [`Emitter::compare`]/[`Emitter::select`] (`+1` when `U - 1/2 >= 0`,
/// else `-1`), the same idiom [`laplace_sample`] uses; `1/beta` is computed
/// once and reused for both the Gamma shape and the trailing power.
fn generalized_normal_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let mean = p.get(e, "mean")?;
    let alpha = p.get(e, "alpha")?;
    let beta = p.get(e, "beta")?;

    let one = e.scalar(1.0);
    let inv_beta = e.div(&one, &beta);
    let g = draw_gamma(e, &inv_beta, &one);
    let g_pow = e.pow(&g, &inv_beta);

    let zero = e.scalar(0.0);
    let u = e.rng("UNIFORM", &MlirTy::Scalar);
    let half = e.scalar(0.5);
    let centered = e.sub(&u, &half);
    let is_nonneg = e.compare("GE", &centered, &zero);
    let pos_one = e.scalar(1.0);
    let neg_one = e.scalar(-1.0);
    let sgn = e.select(&is_nonneg, &pos_one, &neg_one);

    let alpha_sgn = e.mul(&alpha, &sgn);
    let term = e.mul(&alpha_sgn, &g_pow);
    Ok(e.add(&mean, &term))
}

/// §08 Dirichlet's sampler, verbatim: `g_i ~ Gamma(alpha_i, 1)`, return
/// `g / sum(g)`. The length `d` of `alpha` must be static, because the draw
/// tensor has a static shape. A fan-out `[m]` tiles `alpha` to `[m, d]`, so
/// all `m * d` Gammas share one [`draw_unit_gammas`] loop and each row
/// normalizes by its own sum.
fn dirichlet_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let alpha_id = p.field_id(e, "alpha")?;
    let alpha = e.lower_node(alpha_id)?;
    let d = match &alpha.ty {
        MlirTy::Ranked(dims) if dims.len() == 1 => dims[0].ok_or_else(|| {
            EmitError::at(
                alpha_id,
                "Dirichlet sample needs a statically-known vector length for 'alpha'",
            )
        })?,
        other => {
            return Err(EmitError::at(
                alpha_id,
                format!("Dirichlet sample: 'alpha' must be a rank-1 vector, got {other:?}"),
            ));
        }
    };

    let shape = match e.batch_shape() {
        None => alpha,
        Some(batch) => {
            let ty = MlirTy::Ranked(vec![Some(batch[0]), Some(d)]);
            e.broadcast_in_dim(&alpha, &[1], ty)
        }
    };
    // Normalize on the log scale (a softmax of log Gammas): cells whose float32
    // Gamma underflows keep their share of the total instead of becoming 0.
    let log_gammas = draw_unit_gammas_scaled(e, &shape, GammaScale::Log);
    let MlirTy::Ranked(dims) = &log_gammas.ty else {
        unreachable!("draw_unit_gammas keeps its ranked shape")
    };
    let kept: Vec<u64> = (0..dims.len() as u64 - 1).collect();
    let largest = e.reduce_max_last_axis(&log_gammas);
    let largest = e.broadcast_in_dim(&largest, &kept, log_gammas.ty.clone());
    let shifted = e.sub(&log_gammas, &largest);
    let weights = e.exp(&shifted);
    let total = e.reduce_sum_last_axis(&weights);
    let total = e.broadcast_in_dim(&total, &kept, weights.ty.clone());
    Ok(e.div(&weights, &total))
}

// ---- §08 discrete + Multinomial `@sample` batch (Task 16) -------------------
//
// The discrete distributions' samplers (Bernoulli/Geometric/Categorical/
// Categorical0/Binomial/Poisson/NegativeBinomial/NegativeBinomial2) plus
// Multinomial — the last `@sample` batch, completing the §08 sampler set. Every
// one counts in reals (a `Scalar`, or a length-`k` vector for Multinomial),
// which hold these integers exactly. [`lower_sample`] converts the draw to the
// variate's inferred integer type, because §08 gives every discrete
// distribution the domain `integers`.
//
// Three shapes of sampler here:
//
// - Straight-line (Bernoulli/Geometric/Categorical/Categorical0/Binomial): a
//   fixed op sequence, no loop. Bernoulli/Geometric are one `stablehlo.rng`
//   plus arithmetic; Categorical/Categorical0 unroll the `n - 1` inverse-CDF
//   prefix-sum comparisons at emit time (`n` the statically-known length of
//   `p`); Binomial draws a length-`n` uniform batch (`n` a FIXED literal) and
//   sums the `select`-ed Bernoulli indicators.
// - Poisson: waiting-time sampling below rate 10 and PTRS rejection above it
//   ([`draw_poisson`]), with fresh random bits and no count or retry cutoff.
// - Gamma–Poisson mixture (NegativeBinomial/NegativeBinomial2): a
//   [`draw_gamma`] (Task 15) feeding a [`draw_poisson`] — the standard NegBin
//   construction (§08 equivalence). Multinomial: a bounded `while` over `n`
//   Categorical(p) draws (`n` FIXED), each incremented into a length-`k` count
//   vector via a one-hot `compare`/`select` (`k` the statically-known length of
//   `p`).

/// §08 Bernoulli's sampler, verbatim: `select(U < p, 1, 0)`, `U ~ Uniform(0,
/// 1)` drawn at `p`'s own shape (mirrors [`normal_sample`]'s `&mu.ty`
/// convention). Returns a real `1.0`/`0.0` (see the batch doc comment).
fn bernoulli_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let prob = p.get(e, "p")?;
    let zero = e.scalar(0.0);
    let one = e.scalar(1.0);
    let u = e.rng("UNIFORM", &prob.ty);
    let lt = e.compare("LT", &u, &prob);
    Ok(e.select(&lt, &one, &zero))
}

/// §08 Geometric's sampler, verbatim: `floor(log(U) / log(1 - p))`, `U ~
/// Uniform(0, 1)` drawn at `p`'s own shape — the inverse-CDF of the 0-based
/// "number of failures before the first success" convention
/// [`geometric_logpdf`] scores (`k in nonnegintegers`). The only discrete
/// sampler needing [`Emitter::floor`].
fn geometric_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let prob = p.get(e, "p")?;
    let one = e.scalar(1.0);
    let u = e.rng("UNIFORM", &prob.ty);
    let log_u = e.log(&u);
    let one_minus_p = e.sub(&one, &prob);
    let log_one_minus_p = e.log(&one_minus_p);
    let ratio = e.div(&log_u, &log_one_minus_p);
    Ok(e.floor(&ratio))
}

/// The shared Categorical inverse-CDF index draw: `base + Σ_{j=1}^{n-1}
/// [cumsum(p)_j < U]`, `U ~ Uniform(0, 1)`, `n` the statically-known length of
/// the probability vector `p`. `base` is `1.0` for [`categorical_sample`]
/// (1-based) / `0.0` for [`categorical0_sample`] (0-based) — the only
/// difference between the two, exactly mirroring how [`categorical_logpdf`]/
/// [`categorical0_logpdf`] differ only by the `k - 1` vs `k` slice offset.
/// The `n - 1` prefix sums `cumsum(p)_1 .. cumsum(p)_{n-1}` are built with
/// running [`Emitter::add`]s (no cumsum op needed — the task brief) and each
/// compared to `U`, its indicator folded into the running count via
/// [`Emitter::select`] (`1.0`/`0.0`), so the returned index is a
/// real-valued count (batch doc comment). The count is clamped to
/// `[base, base + n - 1]` by construction (`n - 1` indicators), so even a `U`
/// rounding up to `1.0` lands in the last category — never out of range.
/// Refuses (never panics) a dynamic-length or non-rank-1 `p`, mirroring
/// [`dirichlet_sample`]'s discipline.
fn draw_categorical(e: &mut Emitter, p: &Params, base: f64) -> Result<Value, EmitError> {
    let (_, probs, n) = categorical_probabilities(e, p)?;
    let zero = e.scalar(0.0);
    let one = e.scalar(1.0);
    let u = e.rng("UNIFORM", &MlirTy::Scalar);

    let mut cum = e.scalar(0.0);
    let mut count = e.scalar(base);
    for j in 0..n.saturating_sub(1) {
        let p_j = vector_elem(e, &probs, j);
        cum = e.add(&cum, &p_j); // cumsum(p)_{j+1}
        let lt = e.compare("LT", &cum, &u);
        let inc = e.select(&lt, &one, &zero);
        count = e.add(&count, &inc);
    }

    // Fan-out (iid): this draw needs no new primitive — under a `[m]` fan-out
    // batch shape, `u` above is drawn `[m]` (`Emitter::rng` sizes by the batch
    // shape, ignoring the scalar `out_ty`), and the loop's auto-broadcasting
    // `compare`/`select`/`add` promote the running `count` to `[m]` at the first
    // category. The one exception is a single-category `p` (the loop runs zero
    // times): `count` is left the scalar `base`, so lift it to the `[m]` batch
    // here — a fanned draw must be `[m]`-shaped like every other count, and a
    // 1-category Categorical is a valid (if degenerate) draw of the constant
    // `base`. The scalar path (`batch_shape = None`) leaves `count` untouched.
    if let (Some(dims), MlirTy::Scalar) = (e.batch_shape(), &count.ty) {
        let batch_ty = MlirTy::Ranked(dims.iter().map(|d| Some(*d)).collect());
        count = e.broadcast_in_dim(&count, &[], batch_ty);
    }
    Ok(count)
}

/// `p` of a Categorical sampler, with its static length.
fn categorical_probabilities(
    e: &mut Emitter,
    p: &Params,
) -> Result<(NodeId, Value, u64), EmitError> {
    let probs_id = p.field_id(e, "p")?;
    let probs = e.lower_node(probs_id)?;
    let n = match &probs.ty {
        MlirTy::Ranked(dims) if dims.len() == 1 => dims[0].ok_or_else(|| {
            EmitError::at(
                probs_id,
                "Categorical sample needs a statically-known vector length for 'p'",
            )
        })?,
        other => {
            return Err(EmitError::at(
                probs_id,
                format!("Categorical sample: 'p' must be a rank-1 vector, got {other:?}"),
            ));
        }
    };
    Ok((probs_id, probs, n))
}

/// The Categorical sampler's own check of `p` (status 7). The sample path runs
/// it before the general parameter check, so a negative, non-finite or
/// zero-total `p` keeps code 7. That includes the weights a sampled `ksuperpose`
/// mixture normalizes into `p`, which the user did not write as a parameter.
fn check_categorical_sample(e: &mut Emitter, p: &Params) -> Result<(), EmitError> {
    let (probs_id, probs, n) = categorical_probabilities(e, p)?;
    check_categorical_probabilities(e, probs_id, &probs, n)
}

/// §08 draws only from `p` in `stdsimplex(n)`. The inverse CDF would turn a
/// negative, non-finite or zero-total `p` into a plausible index, so a runtime
/// `p` with any of these reports status 7. A constant `p` is checked here.
fn check_categorical_probabilities(
    e: &mut Emitter,
    id: NodeId,
    probs: &Value,
    n: u64,
) -> Result<(), EmitError> {
    if let Some(values) = e.constant_reals(probs) {
        let valid =
            values.iter().all(|p| p.is_finite() && *p >= 0.0) && values.iter().sum::<f64>() > 0.0;
        if !valid {
            return Err(EmitError::at(
                id,
                "Categorical sample: 'p' needs finite, nonnegative cells with a positive total",
            ));
        }
        return Ok(());
    }
    let zero = e.scalar(0.0);
    let infinity = e.scalar(f64::INFINITY);
    let mut total = e.scalar(0.0);
    let mut valid: Option<Value> = None;
    for j in 0..n {
        let p_j = vector_elem(e, probs, j);
        // NaN fails both comparisons.
        let nonnegative = e.compare("GE", &p_j, &zero);
        let finite = e.compare("LT", &p_j, &infinity);
        let cell = e.and(&nonnegative, &finite);
        valid = Some(match valid {
            Some(valid) => e.and(&valid, &cell),
            None => cell,
        });
        total = e.add(&total, &p_j);
    }
    let positive = e.compare("GT", &total, &zero);
    let valid = match valid {
        Some(valid) => e.and(&valid, &positive),
        None => positive,
    };
    e.record_runtime_error(&valid, 7);
    Ok(())
}

/// §08 Categorical's sampler (1-based): [`draw_categorical`] with `base = 1.0`
/// — the sampling mirror of [`categorical_logpdf`]'s 1-based `p_k` convention.
fn categorical_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    draw_categorical(e, p, 1.0)
}

/// §08 Categorical0's sampler (0-based): [`draw_categorical`] with `base = 0.0`
/// — the sampling mirror of [`categorical0_logpdf`]'s 0-based convention.
fn categorical0_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    draw_categorical(e, p, 0.0)
}

/// Binomial draws sum independent Bernoulli trials. The broadcast lowering
/// keeps row-specific trial counts out of the tensor shape. For scalar and
/// IID draws with fixed `n`, use a single uniform tensor and
/// `reduce_sum(select(U < p, 1, 0))` over a length-`n` uniform batch, exact
/// (not an approximation). `n` must be a FIXED-phase positive-integer literal
/// (read via [`literal_fixed_positive_int`], the same helper LKJ's `n` uses):
/// the uniform batch is a length-`n` `stablehlo.rng`, whose static shape needs
/// `n` known at EMIT time, not merely well-typed. `p` (a scalar probability) is
/// broadcast to the batch shape before the elementwise `compare` (StableHLO has
/// no implicit scalar broadcast — see the multivariate batch's doc comment).
///
/// Fan-out (iid): unlike the elementwise Tier-1 discrete samplers, Binomial's
/// scalar draw already OWNS an inner axis — its `n` Bernoulli trials, summed
/// away by [`Emitter::reduce_sum`]. So a fanned `iid(Binomial, m)` draw is a
/// rank-2 `[m, n]` batch (`m` independent variates, each an `n`-Bernoulli row),
/// reduced over the INNER count axis to `[m]` by [`Emitter::reduce_sum_last_axis`]
/// (not the scalar path's full `reduce_sum`, which would collapse the `m` lanes
/// too). The `[m]` outer fan-out must be part of the `rng` draw SHAPE — a
/// genuine `[m, n]` `rng_bit_generator` output whose rows are independent, NOT a
/// broadcast of one `[n]` draw — so the draw is sized to `[m, n]` here rather
/// than left to `Emitter::rng`'s default `[m]` fan-out (which sizes by the
/// caller's `[m]` batch shape alone, missing Binomial's own inner axis). The
/// batch shape is briefly extended to `[m, n]` over the `rng` call, then
/// restored to the `[m]` `lower_sample` set (so the recorded advanced key sees
/// the fan-out shape). The scalar path (`batch_shape = None`) is unchanged.
fn binomial_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    if p.sample_shape.is_some() {
        return binomial_row_sample(e, p);
    }
    let n = literal_fixed_positive_int(e, p, "n", "Binomial", "sample")?;
    let prob = p.get(e, "p")?;

    match e.batch_shape() {
        // Scalar draw: an internal length-`n` uniform batch summed to a scalar.
        None => {
            let batch_ty = MlirTy::Ranked(vec![Some(n)]);
            let u = e.rng("UNIFORM", &batch_ty);

            let p_bc = e.broadcast_in_dim(&prob, &[], batch_ty.clone());
            let lt = e.compare("LT", &u, &p_bc);
            let ones = e.constant(1.0, batch_ty.clone());
            let zeros = e.constant(0.0, batch_ty);
            let indicators = e.select(&lt, &ones, &zeros);
            Ok(e.reduce_sum(&indicators))
        }
        // Fanned draw: a rank-2 `[m, n]` uniform batch, reduced over the inner
        // count axis (last) to one Binomial count per outer fan-out lane → `[m]`.
        Some(m_dims) => {
            let mut draw_dims: Vec<Option<u64>> = m_dims.iter().map(|d| Some(*d)).collect();
            draw_dims.push(Some(n));
            let draw_ty = MlirTy::Ranked(draw_dims);

            // Extend the fan-out shape over the draw so `rng` sizes it to the
            // full `[m, n]` (m fan-out lanes × n Bernoulli trials), then restore
            // the outer `[m]` for the recorded advanced key and any later draw.
            let mut full = m_dims.clone();
            full.push(n);
            e.set_batch_shape(full);
            let u = e.rng("UNIFORM", &draw_ty);
            e.set_batch_shape(m_dims);

            let p_bc = e.broadcast_in_dim(&prob, &[], draw_ty.clone());
            let lt = e.compare("LT", &u, &p_bc);
            let ones = e.constant(1.0, draw_ty.clone());
            let zeros = e.constant(0.0, draw_ty);
            let indicators = e.select(&lt, &ones, &zeros);
            Ok(e.reduce_sum_last_axis(&indicators))
        }
    }
}

/// Take one Bernoulli trial in every unfinished row per iteration. Integer
/// loop values preserve both the trial count and the answer at ABI precision.
fn binomial_row_sample(e: &mut Emitter, params: &Params) -> Result<Value, EmitError> {
    let ty = sample_lane_type(e);
    let n = sample_param(e, params, "n", ElemKind::Int, &ty)?;
    let p = sample_param(e, params, "p", ElemKind::Real, &ty)?;
    let zero = e.int_value_const(0);
    let one = e.int_value_const(1);
    let real_zero = e.scalar(0.0);
    let real_one = e.scalar(1.0);
    let count_valid = e.compare("GT", &n, &zero);
    let nonnegative = e.compare("GE", &p, &real_zero);
    let at_most_one = e.compare("LE", &p, &real_one);
    let probability_valid = e.and(&nonnegative, &at_most_one);
    let valid = e.and(&count_valid, &probability_valid);
    e.record_parameter_validity(&valid);

    let certain = e.compare("EQ", &p, &real_one);
    let impossible = e.compare("EQ", &p, &real_zero);
    let deterministic = e.or(&certain, &impossible);
    let random = e.not(&deterministic);
    let active = e.and(&valid, &random);
    let remaining = e.select(&active, &n, &zero);
    let certain = e.and(&valid, &certain);
    let successes = e.select(&certain, &n, &zero);
    let int_ty = ty.render(e.dtype(), ElemKind::Int);
    let result = e.while_loop(
        &[remaining, successes, e.cur_key()],
        &[
            int_ty.clone(),
            int_ty,
            MlirTy::Key.render(e.dtype(), ElemKind::Real),
        ],
        |e, args| {
            let done = e.compare("EQ", &args[0], &zero);
            poisson_pending(e, &done)
        },
        |e, args| {
            e.set_cur_key(args[2].clone());
            let active = e.compare("GT", &args[0], &zero);
            let u = e.rng("UNIFORM", &ty);
            let success = e.compare("LT", &u, &p);
            let success = e.and(&active, &success);
            let increment = e.convert(&success, ElemKind::Int);
            let successes = e.add(&args[1], &increment);
            let remaining = e.sub(&args[0], &one);
            let remaining = e.max(&remaining, &zero);
            vec![remaining, successes, e.cur_key()]
        },
    );
    e.set_cur_key(result[2].clone());
    let invalid = e.int_value_const(-1);
    Ok(e.select(&valid, &result[1], &invalid))
}

/// Knuth's waiting-time sampler below rate 10, Hörmann's PTRS above it.
/// Both are exact sampling algorithms; neither truncates the count or retries.
/// The key is a loop-carried value, so rejected proposals consume fresh bits.
fn draw_poisson(e: &mut Emitter, rate: &Value) -> Value {
    let rate = match (&rate.ty, e.batch_shape()) {
        (MlirTy::Scalar, Some(dims)) => {
            let ty = MlirTy::Ranked(dims.iter().map(|n| Some(*n)).collect());
            e.broadcast_in_dim(rate, &[], ty)
        }
        _ => rate.clone(),
    };
    let zero = e.scalar(0.0);
    let ten = e.scalar(10.0);
    let infinity = e.inf(MlirTy::Scalar);
    let nonnegative = e.compare("GE", &rate, &zero);
    let finite = e.compare("LT", &rate, &infinity);
    let valid = e.and(&nonnegative, &finite);
    // Invalid inputs must not keep an unbounded rejection loop alive.
    let rate = e.select(&valid, &rate, &zero);
    let small = e.compare("LT", &rate, &ten);
    let small_rate = e.select(&small, &rate, &zero);
    let small_draw = poisson_knuth(e, &small_rate);
    let large = e.not(&small);
    let large_rate = e.select(&large, &rate, &ten);
    let large_draw = poisson_ptrs(e, &large_rate, &large);
    let result = e.select(&small, &small_draw, &large_draw);
    let invalid = e.scalar(-1.0);
    e.select(&valid, &result, &invalid)
}

fn sample_lane_type(e: &Emitter) -> MlirTy {
    e.batch_shape().map_or(MlirTy::Scalar, |dims| {
        MlirTy::Ranked(dims.into_iter().map(Some).collect())
    })
}

fn sample_param(
    e: &mut Emitter,
    params: &Params,
    name: &str,
    kind: ElemKind,
    ty: &MlirTy,
) -> Result<Value, EmitError> {
    let value = params.get(e, name)?;
    let value = e.convert(&value, kind);
    if value.ty == MlirTy::Scalar && *ty != MlirTy::Scalar {
        Ok(e.broadcast_in_dim(&value, &[], ty.clone()))
    } else {
        Ok(value)
    }
}

fn rejection_draw(
    e: &mut Emitter,
    done: Value,
    initial: Value,
    proposal: impl FnOnce(&mut Emitter, &Value) -> (Value, Value),
) -> Value {
    let types = [
        done.ty.render(e.dtype(), ElemKind::Bool),
        initial.ty.render(e.dtype(), ElemKind::Real),
        MlirTy::Key.render(e.dtype(), ElemKind::Real),
    ];
    let results = e.while_loop(
        &[done, initial, e.cur_key()],
        &types,
        |e, args| poisson_pending(e, &args[0]),
        |e, args| {
            e.set_cur_key(args[2].clone());
            let (draw, accepted) = proposal(e, &args[0]);
            let accepted_draw = e.select(&accepted, &draw, &args[1]);
            let draw = e.select(&args[0], &args[1], &accepted_draw);
            let done = e.or(&args[0], &accepted);
            vec![done, draw, e.cur_key()]
        },
    );
    e.set_cur_key(results[2].clone());
    results[1].clone()
}

fn poisson_pending(e: &mut Emitter, done: &Value) -> Value {
    let all = if matches!(done.ty, MlirTy::Scalar) {
        done.clone()
    } else {
        e.reduce_all(done)
    };
    e.not(&all)
}

/// Count arrivals before time `rate`; sums of -log(U) are arrival times.
/// An all-zero rate batch is deterministic and consumes no RNG state.
/// Zero lanes in a mixed batch share the key advances of its active lanes.
fn poisson_knuth(e: &mut Emitter, rate: &Value) -> Value {
    let zero = e.constant(0.0, rate.ty.clone());
    let one = e.scalar(1.0);
    let done = e.compare("EQ", rate, &zero);
    let minus_one = e.constant(-1.0, rate.ty.clone());
    let count = e.select(&done, &zero, &minus_one);
    let threshold = e.neg(rate);
    let float_ty = rate.ty.render(e.dtype(), ElemKind::Real);
    let types = [
        rate.ty.render(e.dtype(), ElemKind::Bool),
        float_ty.clone(),
        float_ty,
        MlirTy::Key.render(e.dtype(), ElemKind::Real),
    ];
    let results = e.while_loop(
        &[done, count, zero, e.cur_key()],
        &types,
        |e, args| poisson_pending(e, &args[0]),
        |e, args| {
            e.set_cur_key(args[3].clone());
            let uniform = e.rng("UNIFORM", &rate.ty);
            let log_uniform = e.log(&uniform);
            let log_product = e.add(&args[2], &log_uniform);
            let count = e.add(&args[1], &one);
            let count = e.select(&args[0], &args[1], &count);
            let accepted = e.compare("LE", &log_product, &threshold);
            let done = e.or(&args[0], &accepted);
            vec![done, count, log_product, e.cur_key()]
        },
    );
    e.set_cur_key(results[3].clone());
    results[1].clone()
}

/// Hörmann (1993), transformed rejection with a squeeze (PTRS), rate >= 10.
/// The proposal and squeeze match JAX's `_poisson_rejection`. The acceptance
/// test reuses the stable Poisson log mass, avoiding large-rate cancellation.
fn poisson_ptrs(e: &mut Emitter, rate: &Value, active: &Value) -> Value {
    let zero = e.constant(0.0, rate.ty.clone());
    let one = e.scalar(1.0);
    let half = e.scalar(0.5);
    let two = e.scalar(2.0);
    let sqrt_rate = e.sqrt(rate);
    let scale = e.scalar(2.53);
    let b = e.mul(&scale, &sqrt_rate);
    let shift = e.scalar(0.931);
    let b = e.add(&shift, &b);
    let scale = e.scalar(0.02483);
    let a = e.mul(&scale, &b);
    let shift = e.scalar(-0.059);
    let a = e.add(&shift, &a);
    let shift = e.scalar(3.4);
    let denominator = e.sub(&b, &shift);
    let numerator = e.scalar(1.1328);
    let inverse_alpha = e.div(&numerator, &denominator);
    let shift = e.scalar(1.1239);
    let inverse_alpha = e.add(&shift, &inverse_alpha);
    let denominator = e.sub(&b, &two);
    let numerator = e.scalar(3.6224);
    let tail = e.div(&numerator, &denominator);
    let shift = e.scalar(0.9277);
    let squeeze_bound = e.sub(&shift, &tail);
    let log_rate = e.log(rate);
    let done = e.not(active);
    let types = [
        rate.ty.render(e.dtype(), ElemKind::Bool),
        rate.ty.render(e.dtype(), ElemKind::Real),
        MlirTy::Key.render(e.dtype(), ElemKind::Real),
    ];
    let results = e.while_loop(
        &[done, zero.clone(), e.cur_key()],
        &types,
        |e, args| poisson_pending(e, &args[0]),
        |e, args| {
            e.set_cur_key(args[2].clone());
            let uniform = e.rng("UNIFORM", &rate.ty);
            let u = e.sub(&uniform, &half);
            let v = e.rng("UNIFORM", &rate.ty);
            let abs_u = e.abs(&u);
            let distance = e.sub(&half, &abs_u);
            let positive_distance = e.compare("GT", &distance, &zero);
            let safe_distance = e.select(&positive_distance, &distance, &one);
            let twice_a = e.mul(&two, &a);
            let scale = e.div(&twice_a, &safe_distance);
            let scale = e.add(&scale, &b);
            let offset = e.mul(&scale, &u);
            let candidate = e.add(rate, &offset);
            let rounding = e.scalar(0.43);
            let candidate = e.add(&candidate, &rounding);
            let candidate = e.floor(&candidate);

            let nonnegative = e.compare("GE", &candidate, &zero);
            let infinity = e.inf(MlirTy::Scalar);
            let finite = e.compare("LT", &candidate, &infinity);
            let supported = e.and(&nonnegative, &finite);
            let supported = e.and(&supported, &positive_distance);
            let safe = e.select(&supported, &candidate, &one);
            let cutoff = e.scalar(64.0);
            let large = e.compare("GE", &safe, &cutoff);
            let small_x = e.select(&large, &one, &safe);
            let product = e.mul(&small_x, &log_rate);
            let small_score = e.sub(&product, rate);
            let next_x = e.add(&small_x, &one);
            let factorial = e.lgamma(&next_x);
            let small_score = e.sub(&small_score, &factorial);
            let large_x = e.select(&large, &safe, &cutoff);
            let log_x = e.log(&large_x);
            let log_x_over_rate = log_ratio(e, &large_x, &log_x, rate, &log_rate);
            let large_score =
                poisson_large_logpdf(e, &large_x, rate, &log_x, &log_x_over_rate, false);
            let score = e.select(&large, &large_score, &small_score);

            let numerator = e.mul(&v, &inverse_alpha);
            let distance2 = e.mul(&safe_distance, &safe_distance);
            let denominator = e.div(&a, &distance2);
            let denominator = e.add(&denominator, &b);
            let ratio = e.div(&numerator, &denominator);
            let proposal = e.log(&ratio);
            let accept = e.compare("LE", &proposal, &score);
            let narrow = e.scalar(0.013);
            let narrow = e.compare("LT", &distance, &narrow);
            let outside = e.compare("GT", &v, &distance);
            let reject = e.and(&narrow, &outside);
            let not_reject = e.not(&reject);
            let accept = e.and(&accept, &not_reject);
            let middle = e.scalar(0.07);
            let middle = e.compare("GE", &distance, &middle);
            let squeezed = e.compare("LE", &v, &squeeze_bound);
            let squeezed = e.and(&middle, &squeezed);
            let accept = e.or(&squeezed, &accept);
            let accept = e.and(&supported, &accept);
            let pending = e.not(&args[0]);
            let accept = e.and(&pending, &accept);
            let result = e.select(&accept, &candidate, &args[1]);
            let done = e.or(&args[0], &accept);
            vec![done, result, e.cur_key()]
        },
    );
    e.set_cur_key(results[2].clone());
    results[1].clone()
}

/// §08 Poisson's sampler: [`draw_poisson`] on the `rate` kwarg directly.
fn poisson_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let rate = p.get(e, "rate")?;
    Ok(draw_poisson(e, &rate))
}

/// §08 NegativeBinomial's sampler, verbatim: the Gamma–Poisson mixture `lambda
/// ~ Gamma(shape = alpha, rate = beta)`, `k ~ Poisson(lambda)` — [`draw_gamma`]
/// (Task 15) feeding [`draw_poisson`]. The `(alpha, beta)` → `Gamma(alpha,
/// rate = beta)` mapping is exactly the mixture whose marginal is the
/// `nbinom(n = alpha, p = beta/(beta+1))` [`negative_binomial_logpdf`] scores.
fn negative_binomial_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let alpha = p.get(e, "alpha")?;
    let beta = p.get(e, "beta")?;
    let lambda = if let Ok(log_beta) = p.field_id(e, "log_beta") {
        // A tilt's rate may overflow or underflow while its sampled counts
        // remain representable. Scale a unit-rate Gamma draw in log space.
        let log_beta = e.lower_node(log_beta)?;
        let infinity = e.inf_like(&beta);
        let finite = e.compare("LT", &beta, &infinity);
        let zero = e.scalar(0.0);
        let positive = e.compare("GT", &beta, &zero);
        let finite = e.and(&finite, &positive);
        let one = e.scalar(1.0);
        let rate = e.select(&finite, &beta, &one);
        let gamma = draw_gamma(e, &alpha, &rate);
        let log_gamma = e.log(&gamma);
        let log_lambda = e.sub(&log_gamma, &log_beta);
        let scaled = e.exp(&log_lambda);
        e.select(&finite, &gamma, &scaled)
    } else {
        draw_gamma(e, &alpha, &beta)
    };
    Ok(draw_poisson(e, &lambda))
}

/// §08 NegativeBinomial2's sampler, verbatim: the Gamma–Poisson mixture `lambda
/// ~ Gamma(shape = psi, rate = psi/mu)`, `k ~ Poisson(lambda)`. `Gamma(psi,
/// rate = psi/mu)` has mean `psi / (psi/mu) = mu`, so `E[k] = mu` — the
/// mean-dispersion `(mu, psi)` parameterization [`negative_binomial2_logpdf`]
/// scores (`nbinom(n = psi, p = psi/(mu+psi))`).
fn negative_binomial2_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let mu = p.get(e, "mu")?;
    let psi = p.get(e, "psi")?;
    let rate = e.div(&psi, &mu); // rate = psi / mu
    let lambda = draw_gamma(e, &psi, &rate);
    Ok(draw_poisson(e, &lambda))
}

/// §08 Multinomial's sampler, verbatim: `n` independent Categorical(p) draws
/// accumulated into a length-`k` count vector, via a bounded `stablehlo.while`
/// over the `n` draws. `n` must be a FIXED-phase positive-integer literal (read
/// via [`literal_fixed_positive_int`], like Binomial's) — it is both the `while`
/// bound and the length of the pre-drawn uniform batch; `k` is the
/// statically-known length of `p` (the count-vector length). Refuses (never
/// panics) a dynamic-length or non-rank-1 `p`.
///
/// The `n` uniforms are pre-drawn OUTSIDE the loop (same XLA-seeded/stateless
/// reasoning as [`draw_gamma`]'s batches — an in-loop `rng` could repeat) and
/// indexed by the counter. The bin boundaries `lower[j] = b_j`, `upper[j] =
/// b_{j+1}` (`b_0 = 0`, `b_j = cumsum(p)_j`, `b_k = +inf`) are built ONCE before
/// the loop (they do not change across draws); each iteration one-hots the draw
/// into `[b_j, b_{j+1})` with an elementwise `compare`/`and`/`select` and adds
/// that indicator vector into the running counts. `b_k = +inf` (not `1.0`)
/// makes the last bin catch a `U` that floating-point rounding pushes to (or
/// past) the probability vector's imperfect sum, so every draw lands in exactly
/// one bin and the counts always sum to `n`.
///
/// The profile picks the form ([`crate::Target::serial_draw_counts`]). The GPU
/// profile one-hots all `n` trials at once and sums them, with the same draws.
fn multinomial_sample(e: &mut Emitter, p: &Params) -> Result<Value, EmitError> {
    let n = literal_fixed_positive_int(e, p, "n", "Multinomial", "sample")?;
    let probs_id = p.field_id(e, "p")?;
    let probs = e.lower_node(probs_id)?;
    let k = match &probs.ty {
        MlirTy::Ranked(dims) if dims.len() == 1 => dims[0].ok_or_else(|| {
            EmitError::at(
                probs_id,
                "Multinomial sample needs a statically-known vector length for 'p'",
            )
        })?,
        other => {
            return Err(EmitError::at(
                probs_id,
                format!("Multinomial sample: 'p' must be a rank-1 vector, got {other:?}"),
            ));
        }
    };

    // Pre-draw the n uniforms outside the loop (see the doc comment).
    let batch_ty = MlirTy::Ranked(vec![Some(n)]);
    let u_batch = e.rng("UNIFORM", &batch_ty);

    // Bin boundaries, built once: lower[j] = b_j, upper[j] = b_{j+1}, with
    // b_0 = 0, b_j = cumsum(p)_j (j = 1..k-1), b_k = +inf (robust last bin).
    let vec_ty = MlirTy::Ranked(vec![Some(k)]);
    let mut cum = e.scalar(0.0);
    let mut lowers: Vec<Value> = Vec::with_capacity(k as usize);
    let mut uppers: Vec<Value> = Vec::with_capacity(k as usize);
    for j in 0..k {
        lowers.push(cum.clone()); // b_j
        let p_j = vector_elem(e, &probs, j);
        cum = e.add(&cum, &p_j); // b_{j+1}
        if j + 1 < k {
            uppers.push(cum.clone()); // b_{j+1} for j = 0..k-2
        }
    }
    let inf = e.inf(MlirTy::Scalar);
    uppers.push(inf); // b_k = +inf
    let lower_vec = e.vector(&lowers);
    let upper_vec = e.vector(&uppers);

    if !e.target().serial_draw_counts() {
        // One [n, k] one-hot, one row per trial, summed over the trials.
        let trials_ty = MlirTy::Ranked(vec![Some(n), Some(k)]);
        let u = e.broadcast_in_dim(&u_batch, &[0], trials_ty.clone());
        let lower = e.broadcast_in_dim(&lower_vec, &[1], trials_ty.clone());
        let upper = e.broadcast_in_dim(&upper_vec, &[1], trials_ty);
        let ge_lower = e.compare("GE", &u, &lower);
        let lt_upper = e.compare("LT", &u, &upper);
        let in_bin = e.and(&ge_lower, &lt_upper);
        let one = e.scalar(1.0);
        let zero = e.scalar(0.0);
        let onehot = e.select(&in_bin, &one, &zero);
        let by_category = e.transpose(&onehot, &[1, 0]);
        return Ok(e.reduce_sum_last_axis(&by_category));
    }

    let ones_k = e.constant(1.0, vec_ty.clone());
    let zeros_k = e.constant(0.0, vec_ty.clone());
    let counts0 = e.constant(0.0, vec_ty.clone());
    let i0 = e.int_const(0);
    let float_vec_ty = vec_ty.render(e.dtype(), ElemKind::Real);
    let carried_tys = ["tensor<i32>".to_string(), float_vec_ty];

    let results = e.while_loop(
        &[i0, counts0],
        &carried_tys,
        // cond: i < n
        |e, args| {
            let max = e.int_const(n as i64);
            e.int_compare("LT", &args[0], &max)
        },
        // do: one-hot draw i into its bin, add to counts, advance i
        |e, args| {
            let i = &args[0];
            let counts = &args[1];
            let u_i = e.dynamic_slice_scalar(&u_batch, i);
            let u_bc = e.broadcast_in_dim(&u_i, &[], vec_ty.clone());
            let ge_lower = e.compare("GE", &u_bc, &lower_vec);
            let lt_upper = e.compare("LT", &u_bc, &upper_vec);
            let in_bin = e.and(&ge_lower, &lt_upper);
            let onehot = e.select(&in_bin, &ones_k, &zeros_k);
            let counts_next = e.add(counts, &onehot);

            let one_i = e.int_const(1);
            let next_i = e.int_add(i, &one_i);
            vec![next_i, counts_next]
        },
    );
    Ok(results[1].clone())
}

#[cfg(test)]
mod tests {
    use super::{Broadcast, lookup};

    fn route(ctor: &str) -> Option<&'static Broadcast> {
        lookup(ctor).map(|d| &d.broadcast)
    }

    #[test]
    fn univariate_arithmetic_densities_score_elementwise() {
        for d in [
            "Normal",
            "Cauchy",
            "Exponential",
            "Gamma",
            "Beta",
            "StudentT",
            "Bernoulli",
            "Poisson",
            "Binomial",
            "Geometric",
            "NegativeBinomial",
            "NegativeBinomial2",
            // Rank-agnostic because its density is masked to its support, and
            // the mask carries the variate's shape.
            "Uniform",
            // §09 particle-physics: arithmetic plus `lgamma` under that same
            // support mask.
            "ContinuedPoisson",
            // §09: arithmetic, with compare/select branches whose condition
            // carries the variate's shape.
            "DoubleSidedCrystalBall",
            "RelativisticBreitWigner",
            "BifurcatedNormal",
        ] {
            assert!(matches!(route(d), Some(Broadcast::Elementwise)), "{d}");
        }
    }

    #[test]
    fn structural_densities_score_through_their_own_route() {
        // Matrix and Cholesky, simplex reductions and gathers are not elementwise,
        // so each names its batched builder or its per-cell parameters.
        for d in ["Categorical", "Categorical0", "MvNormal"] {
            assert!(matches!(route(d), Some(Broadcast::Batched(_))), "{d}");
        }
        for d in [
            "Dirichlet",
            "Multinomial",
            "Wishart",
            "InverseWishart",
            "LKJ",
            "LKJCholesky",
        ] {
            assert!(matches!(route(d), Some(Broadcast::PerCell(_))), "{d}");
        }
        assert!(matches!(route("Dirac"), Some(Broadcast::Atom)));
        assert!(route("SomeFutureDistribution").is_none());
    }
}
