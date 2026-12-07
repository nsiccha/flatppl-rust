//! histfactory_dist -> broadcast/arithmetic effects + per-modifier auxiliary
//! likelihood terms (12-profiles.md; pyhf/ROOT-verified). Point-free (no `fn`).
use crate::auxiliary::{Constraint, Normal};
use crate::error::{Error, Result};
use crate::model::{Modifier, SampleData};
use flatppl_convert::Builder;
use flatppl_core::id::NodeId;

/// The sample's nominal data as a FlatPPL array node.
pub fn sample_nominal(b: &mut Builder, data: &SampleData) -> NodeId {
    let contents: &[f64] = match data {
        SampleData::Struct { contents, .. } => contents,
        SampleData::Flat(v) => v,
    };
    let elems: Vec<NodeId> = contents.iter().map(|x| b.lit_real(*x)).collect();
    b.array(&elems)
}

/// A JSON array (modifier.data) -> FlatPPL array node.
///
/// `what` names the field for the error message. Returns `Err(Unsupported)` if
/// `v` is not a JSON array or if any element is not a number — silently coercing
/// a non-numeric entry to `0.0` would emit a wrong-but-plausible model.
fn json_array(b: &mut Builder, v: &serde_json::Value, what: &str) -> Result<NodeId> {
    // Accept both the bare `[...]` form (pyhf) and the `{ "vals": [...] }`
    // object form (RooFit / HS3 high-level). Both are valid HS3; unwrap the
    // object to its inner array before the array check.
    let v = v.get("vals").unwrap_or(v);
    let arr = v
        .as_array()
        .ok_or_else(|| Error::Unsupported(format!("{what}: expected a JSON array of numbers")))?;
    let mut elems: Vec<NodeId> = Vec::with_capacity(arr.len());
    for (i, x) in arr.iter().enumerate() {
        let val = x
            .as_f64()
            .ok_or_else(|| Error::Unsupported(format!("{what}: element {i} is not a number")))?;
        elems.push(b.lit_real(val));
    }
    Ok(b.array(&elems))
}

/// A measurement config's override of one parameter's auxiliary measurement.
///
/// A pyhf `measurements[].config.parameters[]` entry may replace what the
/// modifier derived: `auxdata` is the value the constraint is observed at,
/// `sigmas` the Gaussian width, `factors` the Poisson rate factor
/// (`pyhf.parameters.utils.reduce_paramsets_requirements`). An empty vector
/// means the entry left that field alone.
#[derive(Debug, Clone, Default)]
pub struct AuxOverride {
    /// The value the constraint is observed at.
    pub auxdata: Vec<f64>,
    /// Gaussian constraint width.
    pub sigmas: Vec<f64>,
    /// Poisson rate factor.
    pub factors: Vec<f64>,
    /// An external centre, which replaces `auxdata` and the derived value.
    pub centre: Option<NodeId>,
}

/// The per-bin Poisson rate factor for a shapesys parameter:
/// `tau_b = (nominal_b / sigma_b)^2`, or 1.0 on a bin whose nominal or
/// uncertainty is not positive. pyhf fixes such a bin's gamma at 1 and gives it
/// a unit rate factor rather than the infinity the ratio would produce
/// (`pyhf.modifiers.shapesys.required_parset`).
pub fn shapesys_tau(nominal: &[f64], sigma: &[f64]) -> Vec<f64> {
    nominal
        .iter()
        .zip(sigma)
        .map(|(n, s)| {
            if *n > 0.0 && *s > 0.0 {
                (n / s).powi(2)
            } else {
                1.0
            }
        })
        .collect()
}

/// Whether every bin has a positive nominal and a positive uncertainty, so
/// `(nominal/sigma)^2` is finite on all of them.
fn shapesys_all_bins_valid(nominal: &[f64], sigma: &[f64]) -> bool {
    nominal.len() == sigma.len() && nominal.iter().zip(sigma).all(|(n, s)| *n > 0.0 && *s > 0.0)
}

/// tau = broadcast(pow, broadcast(divide, nom, sigma), 2)  [point-free].
fn tau(b: &mut Builder, nom: NodeId, sigma: NodeId) -> NodeId {
    let divide = b.call_head("divide");
    let div = b.call("broadcast", &[divide, nom, sigma]);
    let pow = b.call_head("pow");
    let two = b.lit_int(2);
    b.call("broadcast", &[pow, div, two])
}

/// Emit the **shapesys** auxiliary constraint for parameter `param`, returning its
/// constraint-likelihood term. Binds (parameter-keyed): `<param>_sigma`,
/// `<param>_tau` = `(nominal/sigma)^2`, `<param>_constraint` =
/// `functionof(ContinuedPoisson.(gamma * tau))`, `<param>_constraint_likelihood`.
/// `nominal` refs the sample's nominal-yield binding. The caller emits this once
/// per parameter (spec §06 / pyhf: one constraint per nuisance parameter).
pub fn emit_shapesys_constraint(
    b: &mut Builder,
    param: &str,
    nominal: NodeId,
    nominal_vals: &[f64],
    sigma_vals: &[f64],
    ov: &AuxOverride,
) -> Constraint {
    let sigma_elems: Vec<NodeId> = sigma_vals.iter().map(|&v| b.lit_real(v)).collect();
    let sigma_arr = b.array(&sigma_elems);
    let sigma_name = b.bind_unique_doc(
        &format!("{param}_sigma"),
        sigma_arr,
        "Absolute per-bin uncertainties (pyhf shapesys data).",
    );
    // The `(nominal/sigma)^2` expression reads better, but it cannot express a
    // measurement's `factors` override, and it is infinite on a bin with a
    // non-positive nominal or uncertainty. Pin the vector in either case.
    let t = if !ov.factors.is_empty() {
        let elems: Vec<NodeId> = ov.factors.iter().map(|&v| b.lit_real(v)).collect();
        b.array(&elems)
    } else if shapesys_all_bins_valid(nominal_vals, sigma_vals) {
        let sigma_ref = b.self_ref(&sigma_name);
        tau(b, nominal, sigma_ref)
    } else {
        let elems: Vec<NodeId> = shapesys_tau(nominal_vals, sigma_vals)
            .iter()
            .map(|&v| b.lit_real(v))
            .collect();
        b.array(&elems)
    };
    let tau_name = b.bind_unique_doc(
        &format!("{param}_tau"),
        t,
        "Effective event counts (nominal/sigma)^2: the Poisson constraint's rate factor.",
    );
    let gamma = b.self_ref(param);
    let tau_ref = b.self_ref(&tau_name);
    let mul = b.call_head("mul");
    let mean = b.call("broadcast", &[mul, gamma, tau_ref]);
    let cp = b.module_call("hepphys", "ContinuedPoisson");
    let dist = b.call("broadcast", &[cp, mean]);
    let kernel = b.functionof(dist);
    let constraint_name = b.bind_unique_doc(
        &format!("{param}_constraint"),
        kernel,
        "Auxiliary Poisson constraint on the nuisance parameter.",
    );
    let constraint_ref = b.self_ref(&constraint_name);
    // pyhf observes the default rate factors unless the measurement sets
    // `auxdata`. A `factors` override moves the rate only.
    let derived_obs = if ov.factors.is_empty() {
        b.self_ref(&tau_name)
    } else {
        let elems: Vec<NodeId> = shapesys_tau(nominal_vals, sigma_vals)
            .iter()
            .map(|&v| b.lit_real(v))
            .collect();
        b.array(&elems)
    };
    let obs = observed_aux(b, ov, derived_obs);
    let term = b.call("likelihoodof", &[constraint_ref, obs]);
    let term_name = b.bind_unique_doc(
        &format!("{param}_constraint_likelihood"),
        term,
        "shapesys constraint likelihood term.",
    );
    Constraint {
        likelihood: b.self_ref(&term_name),
        normal: None,
    }
}

/// The node the constraint is observed at: an external centre, else the
/// measurement's `auxdata` when it set one, else whatever the modifier derived.
fn observed_aux(b: &mut Builder, ov: &AuxOverride, derived: NodeId) -> NodeId {
    if let Some(centre) = ov.centre {
        return centre;
    }
    if ov.auxdata.is_empty() {
        return derived;
    }
    let elems: Vec<NodeId> = ov.auxdata.iter().map(|&v| b.lit_real(v)).collect();
    b.array(&elems)
}

/// Emit a **Normal(alpha, 1) observed at 0** constraint (normsys / histosys) for
/// parameter `param`, returning its constraint-likelihood term. Binds
/// `<param>_constraint` = `functionof(Normal(mu = alpha, sigma = 1.0))` and
/// `<param>_constraint_likelihood`. Caller emits once per parameter.
pub fn emit_normal01_constraint(b: &mut Builder, param: &str, ov: &AuxOverride) -> Constraint {
    let alpha = b.self_ref(param);
    let sigma_one = b.lit_real(1.0);
    let normal = b.call_kw("Normal", &[("mu", alpha), ("sigma", sigma_one)]);
    let kernel = b.functionof(normal);
    let constraint_name = b.bind_unique_doc(
        &format!("{param}_constraint"),
        kernel,
        "Auxiliary Gaussian constraint on the nuisance parameter.",
    );
    let constraint_ref = b.self_ref(&constraint_name);
    // Scalar parameter, so the measurement's `auxdata` is one number.
    let obs_zero = ov
        .centre
        .unwrap_or_else(|| b.lit_real(ov.auxdata.first().copied().unwrap_or(0.0)));
    let term = b.call("likelihoodof", &[constraint_ref, obs_zero]);
    let term_name = b.bind_unique_doc(
        &format!("{param}_constraint_likelihood"),
        term,
        "Constraint likelihood term (observed at 0).",
    );
    Constraint {
        likelihood: b.self_ref(&term_name),
        normal: Some(Normal {
            mean: b.array(&[alpha]),
            sigma: b.array(&[sigma_one]),
            observed: b.array(&[obs_zero]),
        }),
    }
}

/// Emit the **luminosity** constraint `Normal(lumi, sigma) observed at nom` for
/// parameter `param`, returning its constraint-likelihood term. An external
/// `centre` replaces `nom`.
pub fn emit_lumi_constraint(
    b: &mut Builder,
    param: &str,
    sigma: f64,
    nom: f64,
    centre: Option<NodeId>,
) -> Constraint {
    let lam = b.self_ref(param);
    let sigma_node = b.lit_real(sigma);
    let normal = b.call_kw("Normal", &[("mu", lam), ("sigma", sigma_node)]);
    let kernel = b.functionof(normal);
    let constraint_name = b.bind_unique_doc(
        &format!("{param}_constraint"),
        kernel,
        "Auxiliary luminosity constraint.",
    );
    let constraint_ref = b.self_ref(&constraint_name);
    let nom_node = centre.unwrap_or_else(|| b.lit_real(nom));
    let term = b.call("likelihoodof", &[constraint_ref, nom_node]);
    let term_name = b.bind_unique_doc(
        &format!("{param}_constraint_likelihood"),
        term,
        "Luminosity constraint likelihood term.",
    );
    Constraint {
        likelihood: b.self_ref(&term_name),
        normal: Some(Normal {
            mean: b.array(&[lam]),
            sigma: b.array(&[sigma_node]),
            observed: b.array(&[nom_node]),
        }),
    }
}

/// Emit the **staterror** (Barlow-Beeston) constraint for parameter `param`,
/// returning its constraint-likelihood term. `sum_nom`/`sum_sq` are the
/// channel-summed nominal and squared-error per bin.
///
/// - Gaussian: `<param>_delta` = `sqrt(sum_sq)/sum_nom`, constraint
///   `Normal.(gamma, delta)` observed at `[1, …]`.
/// - Poisson: `<param>_tau` = `sum_nom^2/sum_sq` (effective counts), constraint
///   `ContinuedPoisson.(gamma * tau)` observed at `tau`.
pub fn emit_staterror_constraint(
    b: &mut Builder,
    param: &str,
    sum_nom: &[f64],
    sum_sq: &[f64],
    gaussian: bool,
    ov: &AuxOverride,
) -> Constraint {
    let gamma = b.self_ref(param);
    if gaussian {
        let deltas: Vec<f64> = if ov.sigmas.is_empty() {
            staterror_delta(sum_nom, sum_sq)
        } else {
            ov.sigmas.clone()
        };
        let delta_elems: Vec<NodeId> = deltas.iter().map(|&v| b.lit_real(v)).collect();
        let delta_arr = b.array(&delta_elems);
        let delta_name = b.bind_unique_doc(
            &format!("{param}_delta"),
            delta_arr,
            "Relative per-bin MC-stat uncertainty (Gaussian constraint width).",
        );
        let delta_ref = b.self_ref(&delta_name);
        let normal = b.call_head("Normal");
        let model = b.call("broadcast", &[normal, gamma, delta_ref]);
        let kernel = b.functionof(model);
        let constraint_name = b.bind_unique_doc(
            &format!("{param}_constraint"),
            kernel,
            "Auxiliary Gaussian (MC-stat) constraint on the nuisance parameter.",
        );
        let ones: Vec<NodeId> = sum_nom.iter().map(|_| b.lit_real(1.0)).collect();
        let derived_obs = b.array(&ones);
        let obs = observed_aux(b, ov, derived_obs);
        let constraint_ref = b.self_ref(&constraint_name);
        let term = b.call("likelihoodof", &[constraint_ref, obs]);
        let term_name = b.bind_unique_doc(
            &format!("{param}_constraint_likelihood"),
            term,
            "staterror constraint likelihood term.",
        );
        return Constraint {
            likelihood: b.self_ref(&term_name),
            normal: Some(Normal {
                mean: gamma,
                sigma: delta_ref,
                observed: obs,
            }),
        };
    }
    // Poisson form: tau_b = sum_nom_b^2 / sum_sq_b (effective counts), computed
    // directly from the sums to match ROOT exactly.
    let taus: Vec<f64> = if ov.factors.is_empty() {
        sum_nom
            .iter()
            .zip(sum_sq.iter())
            .map(|(n, sq)| if *sq > 0.0 { n * n / sq } else { 0.0 })
            .collect()
    } else {
        ov.factors.clone()
    };
    let tau_elems: Vec<NodeId> = taus.iter().map(|&v| b.lit_real(v)).collect();
    let tau_arr = b.array(&tau_elems);
    let tau_name = b.bind_unique_doc(
        &format!("{param}_tau"),
        tau_arr,
        "Effective event counts: the Poisson constraint's observed aux data.",
    );
    let tau_ref = b.self_ref(&tau_name);
    let mul = b.call_head("mul");
    let mean = b.call("broadcast", &[mul, gamma, tau_ref]);
    let cp = b.module_call("hepphys", "ContinuedPoisson");
    let dist = b.call("broadcast", &[cp, mean]);
    let kernel = b.functionof(dist);
    let constraint_name = b.bind_unique_doc(
        &format!("{param}_constraint"),
        kernel,
        "Auxiliary Poisson (MC-stat) constraint on the nuisance parameter.",
    );
    let constraint_ref = b.self_ref(&constraint_name);
    let tau_ref2 = b.self_ref(&tau_name);
    let obs = observed_aux(b, ov, tau_ref2);
    let term = b.call("likelihoodof", &[constraint_ref, obs]);
    let term_name = b.bind_unique_doc(
        &format!("{param}_constraint_likelihood"),
        term,
        "staterror constraint likelihood term.",
    );
    Constraint {
        likelihood: b.self_ref(&term_name),
        normal: None,
    }
}

/// The per-bin Gaussian width of a staterror constraint:
/// `sqrt(sum_sq_b) / sum_nom_b`, the relative MC-stat uncertainty against the
/// channel-summed nominal. A bin with no nominal or no uncertainty gets 1.0:
/// pyhf fixes such a bin's gamma and substitutes a unit width for the zero that
/// would make the Normal degenerate (`pyhf.modifiers.staterror.staterror_builder`).
pub(crate) fn staterror_delta(sum_nom: &[f64], sum_sq: &[f64]) -> Vec<f64> {
    sum_nom
        .iter()
        .zip(sum_sq.iter())
        .map(|(n, sq)| {
            let d = if *n > 0.0 { sq.sqrt() / n } else { 0.0 };
            if d > 0.0 { d } else { 1.0 }
        })
        .collect()
}

// pyhf interpolation codes (the `interpolation` field on a modifier).
const INTERP_CODE_LIN: &str = "lin";
const INTERP_CODE_LOG: &str = "log";
const INTERP_CODE_PARABOLIC: &str = "parabolic";
const INTERP_CODE_POLY6: &str = "poly6";

// hepphys interpolation function names these codes map to.
const INTERP_PWLIN: &str = "interp_pwlin";
const INTERP_PWEXP: &str = "interp_pwexp";
const INTERP_POLY2_LIN: &str = "interp_poly2_lin";
const INTERP_POLY6_LIN: &str = "interp_poly6_lin";

/// normsys default interpolation function.
pub const INTERP_NORMSYS_DEFAULT: &str = "interp_poly6_exp";
/// histosys default interpolation function.
pub const INTERP_HISTOSYS_DEFAULT: &str = "interp_poly6_lin";

/// Map `modifier.interpolation` field (or None) to the hepphys interp function name.
///
/// `default` is the interp function used when the field is absent —
/// `INTERP_NORMSYS_DEFAULT` for normsys, `INTERP_HISTOSYS_DEFAULT` for histosys.
pub fn interp_fn(code: Option<&str>, default: &'static str) -> Result<&'static str> {
    match code {
        Some(INTERP_CODE_LIN) => Ok(INTERP_PWLIN),
        Some(INTERP_CODE_LOG) => Ok(INTERP_PWEXP),
        Some(INTERP_CODE_PARABOLIC) => Ok(INTERP_POLY2_LIN),
        Some(INTERP_CODE_POLY6) => Ok(INTERP_POLY6_LIN),
        None => Ok(default),
        Some(other) => Err(Error::Unsupported(format!(
            "unknown interpolation code `{other}`"
        ))),
    }
}

// HS3 staterror constraint types (the `constraint` / `constraint_type` field).
//
// The HS3 standard enumerates three: "The supported constraint distributions,
// also called constraint types, are Gauss […], Poisson […], or LogNormal"
// (HS3 §HistFactory). ROOT's reader accepts the same set spelled `Gauss`,
// `Poisson`, `Const` and `Lognormal`
// (`roofit/hs3/src/JSONFactories_HistFactory.cxx`,
// `isLegacyConstraintType`), and its writer emits `Gaussian` for the Gaussian
// family (`constraint_type_alias.rs`).
const CONSTRAINT_GAUSS: [&str; 2] = ["Gauss", "Gaussian"];
const CONSTRAINT_POISSON: [&str; 1] = ["Poisson"];
/// Constraint types HS3 or ROOT defines that this importer does not lower.
///
/// `Const` is ROOT's "hold the parameter fixed, emit no auxiliary term";
/// `LogNormal` / `Lognormal` is the unit log-normal penalty.
const CONSTRAINT_UNIMPLEMENTED: [&str; 3] = ["Const", "LogNormal", "Lognormal"];

/// Resolve a staterror modifier's constraint type to its auxiliary family.
/// `true` means Gaussian, `false` Poisson.
///
/// `default` applies when the field is absent — Gaussian for pyhf, Poisson for
/// native HS3 (§12 "HS³/RooFit measure algebra mapping").
///
/// The set is closed. An unlisted spelling used to fall through to the Poisson
/// family, so `Poison` silently changed the emitted auxiliary measurement.
pub fn staterror_gaussian(constraint: Option<&str>, default: bool) -> Result<bool> {
    match constraint {
        None => Ok(default),
        Some(c) if CONSTRAINT_GAUSS.contains(&c) => Ok(true),
        Some(c) if CONSTRAINT_POISSON.contains(&c) => Ok(false),
        Some(c) if CONSTRAINT_UNIMPLEMENTED.contains(&c) => Err(Error::Unimplemented(format!(
            "staterror constraint type `{c}`"
        ))),
        Some(c) => Err(Error::Unsupported(format!(
            "unknown staterror constraint type `{c}`"
        ))),
    }
}

/// pyhf's `paramset_type` for a modifier kind.
///
/// This is the FOREIGN tool's classification, used for one purpose: deciding
/// whether two same-named modifiers may share one nuisance parameter. It is not
/// a statement about the constraint form this importer emits (that is
/// `emit_*_constraint`'s business, and for `staterror` it is chosen from the
/// document's `constraint` field).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyhfParamset {
    /// pyhf `unconstrained`: no auxiliary measurement.
    Unconstrained,
    /// pyhf `constrained_by_normal`.
    Normal,
    /// pyhf `constrained_by_poisson`.
    Poisson,
}

/// The set a modifier's free parameter ranges over.
///
/// `PosRealsPow` is `cartpow(posreals, n_bins)` — one positive real per bin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamDomain {
    /// `reals` — normfactor scale + normsys/histosys alpha nuisance (spec §12:206).
    Reals,
    /// `posreals` — scalar lumi.
    PosReals,
    /// `cartpow(posreals, n_bins)` — per-bin gammas (shapesys/staterror/shapefactor).
    PosRealsPow,
}

/// Static description of one histfactory modifier kind. The single source of
/// truth for kind-dependent knowledge that `modifier_effect` (histfactory.rs) and
/// `declare_modifier_param` (pyhf.rs) both consume — adding a modifier is a
/// one-row edit to [`MOD_SPECS`].
#[derive(Debug, Clone, Copy)]
pub struct ModSpec {
    /// The pyhf modifier `type` string.
    pub kind: &'static str,
    /// The set the modifier's free parameter ranges over.
    pub param_domain: ParamDomain,
    /// Whether a `parameter` field is mandatory (all current kinds require one).
    pub requires_param: bool,
    /// histosys: applied in a first pass that replaces the sample nominal rather
    /// than multiplying into the running product.
    pub replaces_nominal: bool,
    /// lumi: needs the channel's `lumi` measurement-config entry and emits one
    /// channel-wide Normal aux term.
    pub channel_lumi: bool,
    /// staterror: nominals and squared errors are aggregated across samples into
    /// one Gaussian (BB-lite) aux term per bin, emitted channel-wide.
    pub channel_staterror: bool,
    /// pyhf's `paramset_type` for this kind — consulted only by the shared-name
    /// compatibility check (see [`PyhfParamset`]).
    pub pyhf_paramset: PyhfParamset,
    /// pyhf binds one paramset per channel for this kind, so a name shared across
    /// channels is a different parameter, not a shared one (pyhf `InvalidModel`:
    /// "Trying to add paramset … but other paramsets exist with the same name").
    pub per_channel: bool,
    /// Whether this kind's paramset defines `auxdata`, so a measurement config
    /// may override it. pyhf refuses an override of a field the paramset does
    /// not define ("<name> does not use the <field> attribute").
    pub uses_auxdata: bool,
    /// Whether this kind's paramset defines `sigmas` (the Gaussian width).
    pub uses_sigmas: bool,
    /// Whether this kind's paramset defines `factors` (the Poisson rate factor).
    pub uses_factors: bool,
}

/// The modifier-kind table. One row per supported histfactory modifier.
pub const MOD_SPECS: &[ModSpec] = &[
    // normfactor: `factor = elementof(reals)` per spec §12:206 (not constrained nonneg).
    ModSpec {
        kind: "normfactor",
        param_domain: ParamDomain::Reals,
        requires_param: true,
        replaces_nominal: false,
        channel_lumi: false,
        channel_staterror: false,
        pyhf_paramset: PyhfParamset::Unconstrained,
        per_channel: false,
        uses_auxdata: false,
        uses_sigmas: false,
        uses_factors: false,
    },
    ModSpec {
        kind: "shapesys",
        param_domain: ParamDomain::PosRealsPow,
        requires_param: true,
        replaces_nominal: false,
        channel_lumi: false,
        channel_staterror: false,
        pyhf_paramset: PyhfParamset::Poisson,
        per_channel: true,
        uses_auxdata: true,
        uses_sigmas: false,
        uses_factors: true,
    },
    ModSpec {
        kind: "normsys",
        param_domain: ParamDomain::Reals,
        requires_param: true,
        replaces_nominal: false,
        channel_lumi: false,
        channel_staterror: false,
        pyhf_paramset: PyhfParamset::Normal,
        per_channel: false,
        uses_auxdata: true,
        uses_sigmas: false,
        uses_factors: false,
    },
    ModSpec {
        kind: "histosys",
        param_domain: ParamDomain::Reals,
        requires_param: true,
        replaces_nominal: true,
        channel_lumi: false,
        channel_staterror: false,
        pyhf_paramset: PyhfParamset::Normal,
        per_channel: false,
        uses_auxdata: true,
        uses_sigmas: false,
        uses_factors: false,
    },
    ModSpec {
        kind: "lumi",
        param_domain: ParamDomain::PosReals,
        requires_param: true,
        replaces_nominal: false,
        channel_lumi: true,
        channel_staterror: false,
        pyhf_paramset: PyhfParamset::Normal,
        per_channel: false,
        uses_auxdata: true,
        uses_sigmas: true,
        uses_factors: false,
    },
    ModSpec {
        kind: "staterror",
        param_domain: ParamDomain::PosRealsPow,
        requires_param: true,
        replaces_nominal: false,
        channel_lumi: false,
        channel_staterror: true,
        pyhf_paramset: PyhfParamset::Normal,
        per_channel: false,
        uses_auxdata: true,
        uses_sigmas: true,
        uses_factors: false,
    },
    ModSpec {
        kind: "shapefactor",
        param_domain: ParamDomain::PosRealsPow,
        requires_param: true,
        replaces_nominal: false,
        channel_lumi: false,
        channel_staterror: false,
        pyhf_paramset: PyhfParamset::Unconstrained,
        per_channel: false,
        uses_auxdata: false,
        uses_sigmas: false,
        uses_factors: false,
    },
];

/// Look up the [`ModSpec`] for a modifier `kind`, or `None` if unsupported.
pub fn mod_spec(kind: &str) -> Option<&'static ModSpec> {
    MOD_SPECS.iter().find(|s| s.kind == kind)
}

/// The [`ModSpec`] for a modifier, or `Err(UnknownModifier)` if the kind is unsupported.
pub fn require_spec(m: &Modifier) -> Result<&'static ModSpec> {
    mod_spec(&m.kind).ok_or_else(|| Error::UnknownModifier(m.kind.clone()))
}

/// The parameter name a modifier binds, validated against its [`ModSpec`].
///
/// Returns `Err(UnknownModifier)` for an unsupported kind, or `Err(Unsupported)`
/// if the kind requires a `parameter` but none is present — a missing `parameter`
/// would otherwise emit a `self.""` ref or a broadcast with a missing operand.
/// Shared by `modifier_effect` (histfactory.rs) and `declare_modifier_param`
/// (pyhf.rs) so the two paths cannot disagree.
pub fn require_param(m: &Modifier, spec: &ModSpec) -> Result<String> {
    match m.effective_param() {
        Some(p) => Ok(p),
        None if spec.requires_param => Err(Error::Unsupported(format!(
            "{} modifier is missing its `parameter` (name of the free parameter it binds)",
            m.kind
        ))),
        // A kind that does not require a parameter but has none: caller decides.
        None => Ok(String::new()),
    }
}

/// The deterministic effect a modifier applies to a sample's expected yields.
pub enum Effect {
    /// Multiply the running expected by this factor (normfactor / shapefactor /
    /// lumi / staterror gamma / shapesys gamma / normsys interpolation factor).
    Multiply(Multiplier),
    /// Interpolate the original nominal. Keep axes available for tensor lowering.
    ReplaceNominal(Interpolation),
}

pub enum Multiplier {
    Value(NodeId),
    Interpolated(crate::normsys::Interpolation),
}

#[derive(Clone, Copy)]
pub struct Interpolation {
    pub function: &'static str,
    pub lo: NodeId,
    pub hi: NodeId,
    pub alpha: NodeId,
}

impl Interpolation {
    pub fn apply(&self, b: &mut Builder, nominal: NodeId) -> NodeId {
        b.module_user_call(
            "hepphys",
            self.function,
            &[self.lo, nominal, self.hi, self.alpha],
        )
    }
}

/// A constraint a modifier's parameter needs, emitted once per parameter by the
/// caller (deduped). staterror and lumi constraints are channel-level and emitted
/// directly by the assembler, so they are not described here (`None`).
pub enum PendingConstraint {
    /// shapesys: `ContinuedPoisson.(gamma * tau)`, `tau = (nominal/sigma)^2`. The
    /// caller supplies the sample's nominal ref to [`emit_shapesys_constraint`].
    /// `nominal` carries the same values, which the degenerate-bin rule needs.
    Shapesys { sigma: Vec<f64>, nominal: Vec<f64> },
    /// normsys / histosys: `Normal(alpha, 1)` observed at 0
    /// ([`emit_normal01_constraint`]).
    Normal01,
}

/// Map one `Modifier` to its deterministic [`Effect`] and the constraint its
/// parameter needs (if any). The caller applies the effect and emits the
/// constraint once per parameter. staterror/lumi report `None` — their
/// constraints are channel-level (assembler emits them from the channel-summed
/// uncertainties / measurement config).
///
/// `nom_vals` carries the sample's nominal values, for the per-bin array-length checks and
/// the shapesys degenerate-bin rule.
pub fn modifier_effect(
    b: &mut Builder,
    m: &Modifier,
    nom_vals: &[f64],
) -> Result<(Effect, Option<(String, PendingConstraint)>)> {
    let spec = require_spec(m)?;
    let param = require_param(m, spec)?;
    let nom_len = nom_vals.len();
    match spec.kind {
        // Free / channel-level-constrained: just a multiply here.
        "normfactor" | "shapefactor" | "lumi" | "staterror" => Ok((
            Effect::Multiply(Multiplier::Value(b.self_ref(&param))),
            None,
        )),

        "shapesys" => {
            let data = m.data.as_ref().ok_or_else(|| {
                Error::Unsupported(format!("shapesys `{param}` missing data (per-bin errors)"))
            })?;
            let sigma = f64_array(data, &format!("shapesys `{param}` data"))?;
            // One sigma per bin. A shorter array would emit a `cartpow(posreals,
            // nom_len)` gamma against a shorter sigma vector, which no later
            // stage rejects (pyhf: InvalidModifier).
            if sigma.len() != nom_len {
                return Err(Error::Unsupported(format!(
                    "shapesys `{param}` has {} per-bin errors but the sample has {nom_len} bins",
                    sigma.len()
                )));
            }
            let factor = b.self_ref(&param);
            Ok((
                Effect::Multiply(Multiplier::Value(factor)),
                Some((
                    param,
                    PendingConstraint::Shapesys {
                        sigma,
                        nominal: nom_vals.to_vec(),
                    },
                )),
            ))
        }

        "normsys" => {
            // data = {hi: <f64>, lo: <f64>}
            let (lo_val, hi_val) = parse_normsys_data(m)?;
            let fn_name = interp_fn(m.interpolation.as_deref(), INTERP_NORMSYS_DEFAULT)?;
            Ok((
                Effect::Multiply(Multiplier::Interpolated(crate::normsys::Interpolation {
                    function: fn_name,
                    lo: lo_val,
                    hi: hi_val,
                    param: b.sym(&param),
                })),
                Some((param, PendingConstraint::Normal01)),
            ))
        }

        "histosys" => {
            // data = {hi: {contents:[...]}, lo: {contents:[...]}}
            let (lo_arr, hi_arr) = parse_histosys_data(b, m, nom_len)?;
            let alpha = b.self_ref(&param);
            let fn_name = interp_fn(m.interpolation.as_deref(), INTERP_HISTOSYS_DEFAULT)?;
            Ok((
                Effect::ReplaceNominal(Interpolation {
                    function: fn_name,
                    lo: lo_arr,
                    hi: hi_arr,
                    alpha,
                }),
                Some((param, PendingConstraint::Normal01)),
            ))
        }

        // Unreachable: `require_spec` already rejected unknown kinds, and every
        // row in MOD_SPECS is handled above.
        other => unreachable!("MOD_SPECS row `{other}` has no Effect mapping"),
    }
}

/// Extract a bare numeric array (pyhf form) or a `{ "vals": [...] }` object
/// (RooFit / HS3 form) into `Vec<f64>`.
fn f64_array(v: &serde_json::Value, what: &str) -> Result<Vec<f64>> {
    let v = v.get("vals").unwrap_or(v);
    let arr = v
        .as_array()
        .ok_or_else(|| Error::Unsupported(format!("{what}: expected a JSON array of numbers")))?;
    arr.iter()
        .enumerate()
        .map(|(i, x)| {
            x.as_f64()
                .ok_or_else(|| Error::Unsupported(format!("{what}: element {i} is not a number")))
        })
        .collect()
}

/// Parse normsys modifier data `{hi: f64, lo: f64}`.
fn parse_normsys_data(m: &Modifier) -> Result<(f64, f64)> {
    let data = m.data.as_ref().ok_or_else(|| {
        Error::Unsupported(format!(
            "normsys modifier `{}` missing data",
            m.effective_param().unwrap_or_else(|| "?".into())
        ))
    })?;
    let lo = data["lo"].as_f64().ok_or_else(|| {
        Error::Unsupported(format!(
            "normsys `{}`: lo is not a number",
            m.effective_param().unwrap_or_else(|| "?".into())
        ))
    })?;
    let hi = data["hi"].as_f64().ok_or_else(|| {
        Error::Unsupported(format!(
            "normsys `{}`: hi is not a number",
            m.effective_param().unwrap_or_else(|| "?".into())
        ))
    })?;
    Ok((lo, hi))
}

/// Parse histosys modifier data `{hi: {contents:[...]}, lo: {contents:[...]}}`.
///
/// Validates that both `lo.contents` and `hi.contents` exist, are numeric arrays,
/// and have `nom_len` bins — a ragged or missing array would otherwise feed a
/// length-mismatched (or empty) array into the interpolation function.
fn parse_histosys_data(b: &mut Builder, m: &Modifier, nom_len: usize) -> Result<(NodeId, NodeId)> {
    let param = m.effective_param().unwrap_or_else(|| "?".into());
    let data = m
        .data
        .as_ref()
        .ok_or_else(|| Error::Unsupported(format!("histosys modifier `{param}` missing data")))?;
    let lo_arr = histosys_contents(b, data, "lo", &param, nom_len)?;
    let hi_arr = histosys_contents(b, data, "hi", &param, nom_len)?;
    Ok((lo_arr, hi_arr))
}

/// Parse and validate one of the `lo`/`hi` `contents` arrays of a histosys modifier.
fn histosys_contents(
    b: &mut Builder,
    data: &serde_json::Value,
    side: &str,
    param: &str,
    nom_len: usize,
) -> Result<NodeId> {
    // Two source shapes: pyhf workspaces use a flat `{side}_data` array
    // (`hi_data` / `lo_data`); native HS³ uses a binned `{side}: {contents}`.
    let pyhf_key = format!("{side}_data");
    let contents = if !data[&pyhf_key].is_null() {
        &data[&pyhf_key]
    } else {
        &data[side]["contents"]
    };
    if contents.is_null() {
        return Err(Error::Unsupported(format!(
            "histosys `{param}`: neither `{side}_data` (pyhf) nor `{side}.contents` (HS3) is present"
        )));
    }
    let what = format!("histosys `{param}` {side}.contents");
    let arr = contents
        .as_array()
        .ok_or_else(|| Error::Unsupported(format!("{what}: expected a JSON array of numbers")))?;
    if arr.len() != nom_len {
        return Err(Error::Unsupported(format!(
            "{what}: has {} bins but the sample nominal has {nom_len}",
            arr.len()
        )));
    }
    json_array(b, contents, &what)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flatppl_convert::Builder;
    use flatppl_syntax::{Syntax, print_with};

    #[test]
    fn interpolation_codes_are_closed() {
        assert_eq!(
            interp_fn(None, INTERP_NORMSYS_DEFAULT).unwrap(),
            INTERP_NORMSYS_DEFAULT
        );
        assert_eq!(
            interp_fn(Some("parabolic"), INTERP_NORMSYS_DEFAULT).unwrap(),
            INTERP_POLY2_LIN
        );
        let err = interp_fn(Some("parabolik"), INTERP_NORMSYS_DEFAULT).unwrap_err();
        assert!(err.to_string().contains("parabolik"), "got: {err}");
    }

    #[test]
    fn staterror_constraint_types_are_closed() {
        // The absent field takes the caller's dialect default, both ways.
        assert!(staterror_gaussian(None, true).unwrap());
        assert!(!staterror_gaussian(None, false).unwrap());

        for spelling in CONSTRAINT_GAUSS {
            assert!(
                staterror_gaussian(Some(spelling), false).unwrap(),
                "{spelling} must select the Gaussian family"
            );
        }
        for spelling in CONSTRAINT_POISSON {
            assert!(
                !staterror_gaussian(Some(spelling), true).unwrap(),
                "{spelling} must select the Poisson family"
            );
        }
        for spelling in CONSTRAINT_UNIMPLEMENTED {
            let err = staterror_gaussian(Some(spelling), false).unwrap_err();
            assert!(matches!(err, Error::Unimplemented(_)), "got: {err}");
            assert!(err.to_string().contains(spelling), "got: {err}");
        }

        let err = staterror_gaussian(Some("Poison"), false).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "got: {err}");
        assert!(err.to_string().contains("Poison"), "got: {err}");
    }

    #[test]
    fn parse_pyhf_channel_sample() {
        let json = serde_json::json!({
          "name": "singlechannel",
          "samples": [
            {"name":"signal","data":[12.0,11.0],
             "modifiers":[{"name":"mu","type":"normfactor"}]},
            {"name":"background","data":[50.0,52.0],
             "modifiers":[{"name":"uncorr_bkguncrt","type":"shapesys","data":[3.0,7.0]}]}
          ]
        });
        let ch: crate::model::PyhfChannel = serde_json::from_value(json).unwrap();
        assert_eq!(ch.samples.len(), 2);
        assert_eq!(ch.samples[1].modifiers[0].kind, "shapesys");
        // pyhf form names the parameter via `name`; the effective param resolves it.
        assert_eq!(
            ch.samples[1].modifiers[0].effective_param().as_deref(),
            Some("uncorr_bkguncrt")
        );
    }

    #[test]
    fn emit_shapesys_constraint_is_point_free_continued_poisson() {
        let mut m = flatppl_core::Module::new();
        {
            let mut b = Builder::new(&mut m);
            let nom = {
                let a = b.lit_real(50.0);
                let c = b.lit_real(52.0);
                b.array(&[a, c])
            };
            let _ = emit_shapesys_constraint(
                &mut b,
                "gamma",
                nom,
                &[50.0, 52.0],
                &[3.0, 7.0],
                &AuxOverride::default(),
            );
        }
        let text = print_with(&m, Syntax::Minimal);
        assert!(text.contains("ContinuedPoisson"), "got:\n{text}");
        assert!(text.contains("likelihoodof"), "got:\n{text}");
        assert!(text.contains("functionof"), "got:\n{text}");
        assert!(
            text.contains("gamma_tau") && text.contains("gamma_constraint_likelihood"),
            "parameter-keyed named bindings, got:\n{text}"
        );
        assert!(!text.contains("fn("), "MUST be point-free, got:\n{text}");
    }

    #[test]
    fn emit_normal01_constraint_emits_normal() {
        let mut m = flatppl_core::Module::new();
        {
            let mut b = Builder::new(&mut m);
            let _ = emit_normal01_constraint(&mut b, "alpha", &AuxOverride::default());
        }
        let text = print_with(&m, Syntax::Minimal);
        assert!(text.contains("Normal"), "got:\n{text}");
        assert!(text.contains("functionof"), "got:\n{text}");
        assert!(text.contains("alpha_constraint"), "got:\n{text}");
        assert!(!text.contains("fn("), "must be point-free, got:\n{text}");
    }

    #[test]
    fn emit_staterror_constraint_poisson_default() {
        // Poisson constraint via ContinuedPoisson, effective count
        // tau = sum_nom^2/sum_sq (exact): 100^2/25 = 400, 100^2/100 = 100.
        let mut m = flatppl_core::Module::new();
        {
            let mut b = Builder::new(&mut m);
            let _ = emit_staterror_constraint(
                &mut b,
                "gamma",
                &[100.0, 100.0],
                &[25.0, 100.0],
                false,
                &AuxOverride::default(),
            );
        }
        let text = print_with(&m, Syntax::Minimal);
        assert!(text.contains("ContinuedPoisson"), "got:\n{text}");
        assert!(
            !text.contains("Normal"),
            "Poisson default must not emit Normal, got:\n{text}"
        );
        assert!(
            text.contains("[400.0, 100.0]"),
            "exact tau = [400, 100], got:\n{text}"
        );
        assert!(!text.contains("fn("), "must be point-free, got:\n{text}");
    }

    #[test]
    fn emit_staterror_constraint_gaussian_option() {
        // `constraint: "Gauss"` → Normal(gamma, delta), delta = sqrt(sum_sq)/sum_nom
        // = [0.05, 0.1], observed at per-bin 1.0.
        let mut m = flatppl_core::Module::new();
        {
            let mut b = Builder::new(&mut m);
            let _ = emit_staterror_constraint(
                &mut b,
                "gamma",
                &[100.0, 100.0],
                &[25.0, 100.0],
                true,
                &AuxOverride::default(),
            );
        }
        let text = print_with(&m, Syntax::Minimal);
        assert!(text.contains("Normal"), "got:\n{text}");
        assert!(
            text.contains("[0.05, 0.1]"),
            "delta = [0.05, 0.1], got:\n{text}"
        );
        assert!(!text.contains("fn("), "must be point-free, got:\n{text}");
    }
}
