//! pyhf model / workspace JSON → FlatPPL module assembly.
//!
//! Implements the lift described in §12 "pyhf uncorrelated_background" of the
//! profiles doc: each channel → `broadcast(hepphys.ContinuedPoisson, expected)`
//! obs model, with modifier effects generating auxiliary likelihood terms as
//! needed.
use crate::error::check_binding_name;
use crate::error::{Error, Result};
use crate::histfactory::{
    AuxOverride, Effect, Multiplier, ParamDomain, PendingConstraint, PyhfParamset,
    emit_lumi_constraint, emit_normal01_constraint, emit_shapesys_constraint,
    emit_staterror_constraint, mod_spec, modifier_effect, require_param, require_spec,
    sample_nominal, staterror_gaussian,
};
use crate::model::{Modifier, PyhfDocument, PyhfParam, SampleData};
use flatppl_convert::Builder;
use flatppl_core::id::NodeId;
use flatppl_core::node::{Call, CallHead, Inputs, Node, Ref, RefNs};
use flatppl_core::{BuiltinId, Module, StdModule};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// How a pyhf document converts.
#[derive(Debug, Clone, Default)]
pub struct PyhfOptions {
    /// The measurement whose configuration the model uses. pyhf takes the first.
    pub measurement: Option<String>,
    /// Whether a workspace's observed counts are bound or left as externals.
    pub observations: Observations,
    /// Whether constraint centres are literals or fields of one record external.
    pub auxiliary: Auxiliary,
}

/// The form of each channel's observed counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Observations {
    /// A workspace's counts become literal arrays. A model has none to bind.
    #[default]
    Bound,
    /// Every channel's counts become an `external` input, supplied later.
    External,
}

/// The form of each auxiliary constraint's centre.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Auxiliary {
    /// Each centre is a literal: the measurement's `auxdata` or the modifier's.
    #[default]
    Bound,
    /// Each centre is a field of `pyhf_auxdata`, a record external keyed by
    /// parameter in pyhf's `auxdata_order`. The nominal values are the
    /// settings record's `auxdata`.
    External,
}

/// Convert a pyhf model or workspace document into a FlatPPL [`Module`].
#[cfg(test)]
pub fn pyhf_to_module(doc: PyhfDocument) -> Result<Module> {
    pyhf_to_module_with(doc, &PyhfOptions::default())
}

/// Convert a pyhf model or workspace document into a FlatPPL [`Module`], with a
/// chosen measurement, observation and centre form.
pub fn pyhf_to_module_with(mut doc: PyhfDocument, options: &PyhfOptions) -> Result<Module> {
    if let Some(name) = &options.measurement {
        doc.select_measurement(name).map_err(Error::Unsupported)?;
    }
    resolve_sample_modifiers(&mut doc)?;
    let names = crate::pyhf_names::rename_parameters(&mut doc);
    let original: HashMap<String, String> = names
        .iter()
        .map(|(source, target)| (target.clone(), source.clone()))
        .collect();
    let mut m = Module::new();
    {
        let mut b = Builder::new(&mut m);
        // `flatppl_compat` leads the generated module (spec §11).
        b.stamp_compat();
        let terms = emit_pyhf(&mut b, &doc, options)?;
        let emitted = crate::pyhf_measurement::Emitted {
            channels: &terms.channels,
            staterror: &terms.staterror_acc,
        };
        crate::pyhf_measurement::emit_records(
            &mut b,
            &doc,
            &emitted,
            terms.auxdata.as_deref(),
            &original,
        )?;
        crate::pyhf_names::emit_metadata(&mut b, &names);
    }
    Ok(m)
}

/// pyhf indexes each sample by (type, name): the last payload wins. Keep the
/// first slot so unrelated effects retain their order. Shapesys is not shareable
/// and must reach validation intact, including any invalid repeated occurrence.
fn resolve_sample_modifiers(doc: &mut PyhfDocument) -> Result<()> {
    let channels = match doc {
        PyhfDocument::Model(model) => &mut model.channels,
        PyhfDocument::Workspace(workspace) => &mut workspace.channels,
    };
    for sample in channels.iter_mut().flat_map(|channel| &mut channel.samples) {
        let mut slots = BTreeMap::new();
        let mut modifiers = Vec::with_capacity(sample.modifiers.len());
        for modifier in std::mem::take(&mut sample.modifiers) {
            if modifier.kind != "shapesys" {
                let key = (modifier.kind.clone(), modifier.effective_param());
                if let Some(&slot) = slots.get(&key) {
                    validate_replaced_modifier(&modifiers[slot])?;
                    modifiers[slot] = modifier;
                    continue;
                }
                slots.insert(key, modifiers.len());
            }
            modifiers.push(modifier);
        }
        sample.modifiers = modifiers;
    }
    Ok(())
}

/// Replacement must not hide malformed data. Array lengths belong to the
/// retained effect, but pyhf's schema checks every occurrence's value types.
fn validate_replaced_modifier(modifier: &Modifier) -> Result<()> {
    let numbers = |value: Option<&serde_json::Value>| {
        value
            .and_then(serde_json::Value::as_array)
            .is_some_and(|items| {
                !items.is_empty() && items.iter().all(serde_json::Value::is_number)
            })
    };
    let data = modifier.data.as_ref();
    let valid = match modifier.kind.as_str() {
        "normsys" => data.is_some_and(|data| {
            ["lo", "hi"]
                .iter()
                .all(|key| data.get(key).is_some_and(serde_json::Value::is_number))
        }),
        "histosys" => data.is_some_and(|data| {
            ["lo_data", "hi_data"]
                .iter()
                .all(|key| numbers(data.get(key)))
        }),
        "staterror" => numbers(data),
        _ => true,
    };
    if !valid {
        return Err(Error::Unsupported(format!(
            "{} `{}` has malformed data in a replaced occurrence",
            modifier.kind,
            modifier.effective_param().unwrap_or_default()
        )));
    }
    Ok(())
}

/// How one modifier occurrence declares its free parameter. Two same-named
/// modifiers denote ONE nuisance parameter only when their `ParamUse` match:
/// `paramset` decides which auxiliary measurement the parameter carries and
/// `domain` decides how many components it has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParamUse {
    paramset: PyhfParamset,
    domain: ParamDomain,
}

/// Where a parameter was first declared, for the conflict message.
struct FirstUse<'a> {
    use_: ParamUse,
    kind: &'a str,
    channel: &'a str,
    per_channel: bool,
    /// The channel's bin count, which is the parameter's component count for a
    /// per-bin domain. A measurement-config override must have that many values.
    n_bins: usize,
}

/// Reject a pyhf workspace that pyhf itself refuses, before any lowering.
///
/// Without this pass each of the three documents converts to exit 0 and writes a
/// model that is self-contradictory (two disagreeing declarations of one name),
/// dangling (a POI naming nothing), or length-mismatched (a gamma vector and a
/// sigma vector of different lengths). The oracle is pyhf 0.7.6 itself; each
/// check names the exception it mirrors.
///
/// The per-modifier shapes that only one reader can see (a `shapesys` array
/// shorter than the sample, a ragged `staterror` array) are checked where they
/// are read, not here.
fn validate_workspace(doc: &PyhfDocument) -> Result<BTreeMap<String, AuxOverride>> {
    let mut seen: BTreeMap<String, FirstUse<'_>> = BTreeMap::new();
    // A staterror parameter spans the channels that carry it, so its component
    // count is their total bin count, not one channel's. Counted here because
    // `collect_param_overrides` needs it to size a measurement's override, and
    // it runs before the layout pass.
    let mut staterror_total: BTreeMap<String, usize> = BTreeMap::new();
    let mut staterror_counted: HashSet<(String, String)> = HashSet::new();

    if doc.channels().is_empty() {
        // pyhf: InvalidSpecification ("[] should be non-empty").
        return Err(Error::Unsupported(
            "workspace has no channels, so there is no observation model to build".into(),
        ));
    }
    let mut channel_names: HashSet<&str> = HashSet::new();
    for channel in doc.channels() {
        // Two channels of one name each get their own bindings but share the one
        // observation entry, so the observed counts would enter the likelihood
        // twice. pyhf: InvalidModel.
        if !channel_names.insert(channel.name.as_str()) {
            return Err(Error::Unsupported(format!(
                "channel name `{}` appears twice; each channel needs its own name so it can \
                 have its own observation",
                channel.name
            )));
        }
        if channel.samples.is_empty() {
            // pyhf: InvalidSpecification ("[] should be non-empty").
            return Err(Error::Unsupported(format!(
                "channel `{}` has no samples, so it has no expected counts",
                channel.name
            )));
        }
        let mut sample_names: HashSet<&str> = HashSet::new();
        for sample in &channel.samples {
            // pyhf keys a channel's samples by name, so a repeat collides.
            if !sample_names.insert(sample.name.as_str()) {
                return Err(Error::Unsupported(format!(
                    "channel `{}` has two samples named `{}`; give each sample its own name",
                    channel.name, sample.name
                )));
            }
        }
        for sample in &channel.samples {
            for modifier in &sample.modifiers {
                let spec = require_spec(modifier)?;
                let param = require_param(modifier, spec)?;
                check_binding_name(&param, "pyhf modifier parameter")?;
                let use_ = ParamUse {
                    paramset: spec.pyhf_paramset,
                    domain: spec.param_domain,
                };
                let Some(first) = seen.get(&param) else {
                    if spec.channel_staterror
                        && staterror_counted.insert((param.clone(), channel.name.clone()))
                    {
                        *staterror_total.entry(param.clone()).or_default() += sample.data.len();
                    }
                    seen.insert(
                        param,
                        FirstUse {
                            use_,
                            kind: &modifier.kind,
                            channel: &channel.name,
                            per_channel: spec.per_channel,
                            n_bins: sample.data.len(),
                        },
                    );
                    continue;
                };
                if first.use_ != use_ {
                    // pyhf: InvalidNameReuse.
                    return Err(Error::Unsupported(format!(
                        "modifier name `{param}` is used by a `{}` modifier in channel `{}` and a \
                         `{}` modifier in channel `{}`; the two cannot share one nuisance \
                         parameter, so give them distinct names",
                        first.kind, first.channel, modifier.kind, channel.name
                    )));
                }
                if first.per_channel && first.channel != channel.name {
                    // pyhf: InvalidModel.
                    return Err(Error::Unsupported(format!(
                        "`{}` modifier `{param}` appears in channels `{}` and `{}`; a `{}` \
                         parameter is per-channel and cannot be shared, so give each channel's \
                         modifier a distinct name",
                        modifier.kind, first.channel, channel.name, modifier.kind
                    )));
                }
                if modifier.kind == "shapesys" {
                    return Err(Error::Unsupported(format!(
                        "`shapesys` modifier `{param}` repeats in channel `{}`; \
                         each shapesys name must identify one sample",
                        channel.name
                    )));
                }
                if first.channel != channel.name {
                    cross_channel_per_bin(&param, spec, first, &channel.name, sample.data.len())?;
                }
                if spec.channel_staterror
                    && staterror_counted.insert((param.clone(), channel.name.clone()))
                {
                    *staterror_total.entry(param.clone()).or_default() += sample.data.len();
                }
            }
        }
    }

    // A measurement's `poi` must name a parameter some modifier declares. pyhf
    // does not accept one declared only in `config.parameters` either: that block
    // configures an existing parameter, it does not create one.
    for meas in doc.measurements() {
        match &meas.config.poi {
            Some(poi) if !poi.is_empty() && !seen.contains_key(poi) => {
                // pyhf: InvalidModel.
                return Err(Error::Unsupported(format!(
                    "measurement `{}` names parameter of interest `{poi}`, which no modifier \
                     declares",
                    meas.name
                )));
            }
            _ => {}
        }
    }

    collect_param_overrides(doc, &seen, &staterror_total)
}

/// Check a per-bin parameter that appears in more than one channel.
///
/// A `cartpow(posreals, n)` parameter has one component per bin, so the two
/// channels must agree on the count. pyhf builds a model from a disagreement and
/// then reads past the end of its own paramset, taking components from whatever
/// parameter follows — so it produces numbers, but garbage ones.
///
/// `staterror` is exempt: it legitimately spans channels, with one parameter
/// over the union of their bins and each channel slicing its own part
/// ([`StaterrorLayout`]), so the per-channel counts need not agree.
fn cross_channel_per_bin(
    param: &str,
    spec: &crate::histfactory::ModSpec,
    first: &FirstUse<'_>,
    channel: &str,
    n_bins: usize,
) -> Result<()> {
    if spec.param_domain != ParamDomain::PosRealsPow {
        return Ok(());
    }
    if spec.channel_staterror {
        return Ok(());
    }
    if first.n_bins != n_bins {
        return Err(Error::Unsupported(format!(
            "`{}` modifier `{param}` has {} bins in channel `{}` and {n_bins} in channel \
             `{channel}`; a per-bin parameter has one component per bin, so the two counts must \
             agree",
            spec.kind, first.n_bins, first.channel
        )));
    }
    Ok(())
}

/// Read the first measurement's `parameters` block into per-parameter
/// auxiliary-measurement overrides.
///
/// An entry naming a parameter no modifier declares is ignored, as pyhf ignores
/// it: `reduce_paramsets_requirements` walks the paramsets the modifiers
/// required and only then looks up the user config. An entry that overrides a
/// field its paramset does not define, or supplies the wrong number of values,
/// is refused with the defect pyhf names.
fn collect_param_overrides(
    doc: &PyhfDocument,
    seen: &BTreeMap<String, FirstUse<'_>>,
    staterror_total: &BTreeMap<String, usize>,
) -> Result<BTreeMap<String, AuxOverride>> {
    let mut out: BTreeMap<String, AuxOverride> = BTreeMap::new();
    let mut configured = HashSet::new();
    for p in doc.parameters() {
        if !configured.insert(p.name.as_str()) {
            return Err(Error::Unsupported(format!(
                "parameter `{}` is configured more than once",
                p.name
            )));
        }
        let Some(first) = seen.get(&p.name) else {
            continue;
        };
        let spec = mod_spec(first.kind).expect("kind came from MOD_SPECS");
        let n_pars = match first.use_.domain {
            // A staterror parameter spans its channels, so an override
            // covers every one of their bins.
            ParamDomain::PosRealsPow => staterror_total
                .get(&p.name)
                .copied()
                .unwrap_or(first.n_bins),
            _ => 1,
        };
        for (field, values, used) in [
            ("auxdata", &p.auxdata, spec.uses_auxdata),
            ("sigmas", &p.sigmas, spec.uses_sigmas),
            ("factors", &p.factors, spec.uses_factors),
        ] {
            if values.is_empty() {
                continue;
            }
            if !used {
                // pyhf: InvalidModel.
                return Err(Error::Unsupported(format!(
                    "configuration sets `{field}` on parameter `{}`, but a `{}` \
                     modifier's parameter does not use `{field}`",
                    p.name, first.kind
                )));
            }
            if values.len() != n_pars {
                // pyhf: InvalidModel.
                return Err(Error::Unsupported(format!(
                    "configuration sets {} `{field}` value(s) on parameter `{}`, which \
                     has {n_pars}",
                    values.len(),
                    p.name
                )));
            }
        }
        out.insert(
            p.name.clone(),
            AuxOverride {
                auxdata: p.auxdata.clone(),
                sigmas: p.sigmas.clone(),
                factors: p.factors.clone(),
                centre: None,
            },
        );
    }
    Ok(out)
}

fn emit_pyhf(b: &mut Builder, doc: &PyhfDocument, options: &PyhfOptions) -> Result<Terms> {
    let param_overrides = validate_workspace(doc)?;

    // `hepphys = standard_module("particle-physics", "0.1")`
    emit_standard_module(b);

    // Keep valid parameter names, even when one names the helper module.
    let parameters: HashSet<_> = doc
        .channels()
        .iter()
        .flat_map(|c| &c.samples)
        .flat_map(|s| &s.modifiers)
        .filter_map(|m| m.effective_param())
        .collect();
    let mut helpers = "pyhf_helpers".to_owned();
    let mut suffix = 2;
    while parameters.contains(&helpers) {
        helpers = format!("pyhf_helpers_{suffix}");
        suffix += 1;
    }
    bind_standard_module(b, &helpers, StdModule::PyhfHelpers);
    // The centres' record is bound after the constraints that read it, so its
    // name must already avoid every parameter.
    let auxdata = (options.auxiliary == Auxiliary::External).then(|| {
        let mut name = "pyhf_auxdata".to_owned();
        let mut suffix = 2;
        while parameters.contains(&name) {
            name = format!("pyhf_auxdata_{suffix}");
            suffix += 1;
        }
        name
    });

    // Per channel: declare free params, build expected, obs model, and accumulate
    // observation + constraint likelihood terms.
    let mut terms = Terms {
        pyhf_helpers: Some(helpers),
        staterror_gaussian_default: true,
        param_overrides,
        auxdata,
        ..Terms::default()
    };
    // Every channel's staterror layout first: a shared name's component count
    // is the total over the channels that carry it, and the parameter is
    // declared while the first of them is assembled.
    let mut bins = BTreeMap::new();
    for channel in doc.channels() {
        let n_bins = channel.samples.first().map_or(0, |s| s.data.len());
        bins.insert(&channel.name, n_bins);
        let params: Vec<String> = channel
            .samples
            .iter()
            .flat_map(|s| s.modifiers.iter())
            .filter(|m| mod_spec(&m.kind).is_some_and(|spec| spec.channel_staterror))
            .filter_map(|m| m.effective_param())
            .collect();
        register_staterror_layout(&mut terms, &channel.name, n_bins, &params);
    }
    // pyhf indexes a shared staterror parameter in lexicographic channel
    // order. Keep the document order for emission and constraint collection.
    for layout in terms.staterror_layout.values_mut() {
        let mut start = 0;
        for (channel, offset) in &mut layout.offsets {
            *offset = start;
            start += bins[channel];
        }
    }
    for channel in doc.channels() {
        emit_channel(b, doc, channel, options.observations, &mut terms)?;
    }

    // The flat top-level `likelihood` = joint of every channel's observation term
    // and all constraint terms.
    bind_likelihood(b, &terms);
    Ok(terms)
}

/// Emit `alias = standard_module("<module>", "<version>")`.
pub fn bind_standard_module(b: &mut Builder, alias: &str, module: StdModule) {
    let name_arg = b.str_lit(module.name());
    let ver_arg = b.str_lit(module.version());
    let node = b.m.alloc(Node::Call(Call {
        head: CallHead::Builtin(BuiltinId::StandardModule),
        args: vec![name_arg, ver_arg].into(),
        named: Vec::new().into(),
        inputs: None,
    }));
    b.bind(alias, node);
}

/// Emit `hepphys = standard_module("particle-physics", "0.1")`.
pub fn emit_standard_module(b: &mut Builder) {
    bind_standard_module(b, "hepphys", StdModule::ParticlePhysics);
}

/// A channel's observed bin contents, resolved by whichever importer read them.
#[derive(Debug, Clone, Copy)]
pub struct Observed {
    /// Array node holding the per-bin counts.
    pub node: NodeId,
    /// Bin count, checked against the samples.
    pub n_bins: usize,
}

/// The lumi constraint's resolved config: the Normal `sigma` and the observed
/// point `nom` (pyhf `auxdata`, §12:208 "observed at lumi_nom").
#[derive(Debug, Clone, Copy)]
pub struct LumiConfig {
    /// Normal constraint width (lumi `sigmas[0]`).
    pub sigma: f64,
    /// Observed value the constraint is evaluated at (lumi `auxdata[0]`, default 1.0).
    pub nom: f64,
}

/// Find the lumi parameter config in the model or selected first measurement.
fn find_lumi_param(doc: &PyhfDocument) -> Option<&PyhfParam> {
    doc.parameters().iter().find(|p| p.name == "lumi")
}

fn emit_channel(
    b: &mut Builder,
    doc: &PyhfDocument,
    channel: &crate::model::PyhfChannel,
    observations: Observations,
    terms: &mut Terms,
) -> Result<()> {
    let channel_name = &channel.name;

    // Build the generic sample view: (name, nominal, modifiers).
    let samples: Vec<(&str, &[f64], &[crate::model::Modifier])> = channel
        .samples
        .iter()
        .map(|s| (s.name.as_str(), s.data.as_slice(), s.modifiers.as_slice()))
        .collect();

    // Resolve observation for this channel into an array node (and its bin count).
    let observed = find_obs(b, doc, channel, observations)?;

    // Resolve lumi config (sigma) if any sample carries a lumi modifier.
    let has_lumi = channel.samples.iter().any(|s| {
        s.modifiers
            .iter()
            .any(|m| mod_spec(&m.kind).is_some_and(|spec| spec.channel_lumi))
    });
    let lumi = if has_lumi {
        let lumi_cfg = find_lumi_param(doc).ok_or_else(|| {
            Error::Unsupported(
                "lumi modifier present but no `lumi` parameter entry found in parameter config \
                 (need `sigmas` and `auxdata`)"
                    .into(),
            )
        })?;
        let sigma = *lumi_cfg
            .sigmas
            .first()
            .ok_or_else(|| Error::Unsupported("lumi config `sigmas` array is empty".into()))?;
        // The constraint is observed at `lumi_nom` (§12:208); pyhf carries this in
        // the lumi parameter's `auxdata`. Default to 1.0 when the array is absent
        // (the pyhf convention), matching prior hardcoded behaviour.
        let nom = lumi_cfg.auxdata.first().copied().unwrap_or(1.0);
        Some(LumiConfig { sigma, nom })
    } else {
        None
    };

    assemble_channel(b, channel_name, &samples, observed, lumi, terms)
}

/// Accumulated likelihood terms across a workspace's channels: the per-channel
/// observation terms and the constraint (auxiliary-measurement) terms. The caller
/// binds the flat top-level `likelihood` from these via [`bind_likelihood`].
#[derive(Default)]
pub struct Terms {
    /// One observation likelihood term per channel.
    observation: Vec<Observation>,
    /// First-occurrence union of each channel's sorted parameter names.
    observation_params: Vec<String>,
    /// Constraint (auxiliary-measurement) likelihood terms.
    constraints: Vec<crate::auxiliary::Constraint>,
    /// Parameters whose constraint has already been emitted — a constraint
    /// belongs to its (possibly shared) parameter, so it is emitted exactly once
    /// (pyhf: one auxiliary measurement per constrained parameter).
    emitted_params: HashSet<String>,
    /// Parameters already declared as an `elementof` binding. Module-wide, not
    /// per-channel: a modifier name shared across channels is ONE nuisance
    /// parameter (§12 "HS³/RooFit measure algebra mapping"; pyhf gives it one
    /// paramset), so it must be declared once. `validate_workspace` has already
    /// established that every occurrence of a shared name agrees on the domain.
    declared_params: HashSet<String>,
    /// Shared deterministic normalization factors across samples and channels.
    normsys_factors: crate::normsys::Factors,
    /// Batched histosys shifts, valued once every channel names its parameters.
    histosys_shifts: Vec<crate::histosys::Pending>,
    /// pyhf's qualified helpers; native HS3 keeps its chosen interpolation codes.
    pyhf_helpers: Option<String>,
    /// ROOT's PiecewiseInterpolation floors each shifted template before scaling.
    pub clip_shapes: bool,
    /// The staterror constraint form to use when the modifier does not name one.
    ///
    /// pyhf's staterror paramset is always `constrained_by_normal` and its
    /// workspace schema forbids a `constraint` field on the modifier, so a pyhf
    /// staterror is always Gaussian. Native HS3 carries an explicit
    /// `constraint`/`constraint_type`, and ROOT's default there is Poisson.
    pub staterror_gaussian_default: bool,
    /// Per-parameter auxiliary-measurement overrides from the measurement
    /// config's `parameters` block, keyed by parameter name.
    pub param_overrides: BTreeMap<String, AuxOverride>,
    /// Per-staterror-parameter layout across the channels that carry it. Filled
    /// by [`register_staterror_layout`] for EVERY channel before any channel is
    /// assembled, because the component count spans channels.
    staterror_layout: BTreeMap<String, StaterrorLayout>,
    /// Channel-summed nominal and squared error per staterror parameter, over
    /// the full spanning vector. Each channel writes its own slice.
    pub(crate) staterror_acc: BTreeMap<String, (Vec<f64>, Vec<f64>)>,
    /// Resolved constraint family per staterror parameter (`true` means Gaussian).
    staterror_gaussian: BTreeMap<String, bool>,
    /// The record external that constraint centres read, when they are external.
    auxdata: Option<String>,
    /// Each channel's layout and binding names, in document order.
    pub(crate) channels: Vec<crate::pyhf_measurement::ChannelRecord>,
}

struct Observation {
    likelihood: NodeId,
    expected: NodeId,
    observed: NodeId,
}

/// One staterror parameter's layout across the channels that carry it.
///
/// pyhf gives a shared staterror name ONE paramset spanning every channel that
/// carries it, each channel masking its own slice, and the components are
/// independent (`pyhf.modifiers.staterror.staterror_builder.finalize`). `total`
/// is that component count and `offsets` maps a channel to the index of its
/// first component. A name used in one channel only has `total == n_bins` and a
/// single zero offset, which is the overwhelmingly common case and is emitted
/// exactly as it was before this existed.
#[derive(Debug, Default, Clone)]
struct StaterrorLayout {
    total: usize,
    /// Channel name -> index of that channel's first component.
    offsets: BTreeMap<String, usize>,
    /// Channels in document order, so the LAST one can emit the constraint.
    order: Vec<String>,
}

/// The spanning component count and this channel's offset within it.
///
/// A staterror parameter used in one channel only reports `(n_bins, 0)`, which
/// is what every path did before spanning existed.
fn staterror_slice(terms: &Terms, param: &str, channel: &str) -> (usize, usize) {
    match terms.staterror_layout.get(param) {
        Some(l) => (l.total, l.offsets.get(channel).copied().unwrap_or(0)),
        None => (0, 0),
    }
}

/// The multiplicative factor a staterror parameter contributes to one channel.
///
/// A parameter confined to this channel is the whole vector, so the factor is a
/// plain reference and nothing about the emission changes. A parameter spanning
/// several channels is longer than this channel's bin count, so the factor is
/// this channel's slice of it: pyhf masks the same slice, and the components
/// are independent.
fn staterror_factor(
    b: &mut Builder,
    param: &str,
    total: usize,
    offset: usize,
    n_bins: usize,
) -> NodeId {
    if total == n_bins {
        return b.self_ref(param);
    }
    let elems: Vec<NodeId> = (0..n_bins)
        .map(|i| {
            let whole = b.self_ref(param);
            let index = b.lit_int((offset + i + 1) as i64); // `get` is 1-based
            b.call("get", &[whole, index])
        })
        .collect();
    b.array(&elems)
}

/// Record that `channel` has `n_bins` bins and carries staterror parameters
/// `params`, in document order.
///
/// Every channel must be registered before any channel is assembled: a
/// staterror parameter's component count is the total over the channels that
/// carry it, and the parameter is declared while the first of them is assembled.
pub fn register_staterror_layout(
    terms: &mut Terms,
    channel: &str,
    n_bins: usize,
    params: &[String],
) {
    for param in params {
        let layout = terms.staterror_layout.entry(param.clone()).or_default();
        if layout.offsets.contains_key(channel) {
            continue; // several samples in one channel share the parameter
        }
        layout.offsets.insert(channel.to_string(), layout.total);
        layout.order.push(channel.to_string());
        layout.total += n_bins;
    }
}

impl Terms {
    /// The override for `param`, or the empty one when the measurement config
    /// says nothing about it, with the external centre when there is one.
    fn aux_override(&self, b: &mut Builder, param: &str) -> AuxOverride {
        let mut ov = self.param_overrides.get(param).cloned().unwrap_or_default();
        ov.centre = self.centre(b, param);
        ov
    }

    /// `get(<auxdata record>, "<param>")` when centres are external.
    fn centre(&self, b: &mut Builder, param: &str) -> Option<NodeId> {
        let record = self.auxdata.as_deref()?;
        let record = b.self_ref(record);
        let field = b.str_lit(param);
        Some(b.call("get", &[record, field]))
    }
}

/// Bind the flat top-level `likelihood` = `joint_likelihood(observation terms…,
/// constraint terms…)`. A single term is aliased directly; nothing is emitted
/// when there are no terms.
pub fn bind_likelihood(b: &mut Builder, terms: &Terms) {
    terms
        .normsys_factors
        .finish(b, terms.pyhf_helpers.as_deref());
    crate::histosys::finish(b, &terms.histosys_shifts);
    let mut all = Vec::new();
    // Both HS3 and pyhf use ContinuedPoisson. Batch the observations in
    // channel order so the reverse pass visits shared systematics only once.
    let rows = &terms.observation;
    if let [row] = rows.as_slice() {
        all.push(row.likelihood);
    } else if !rows.is_empty() {
        let expected = b.call(
            "cat",
            &rows.iter().map(|row| row.expected).collect::<Vec<_>>(),
        );
        let observed = b.call(
            "cat",
            &rows.iter().map(|row| row.observed).collect::<Vec<_>>(),
        );
        let distribution = b.module_call("hepphys", "ContinuedPoisson");
        let measures = b.call("broadcast", &[distribution, expected]);
        // A bare functionof would sort the merged inputs again. Use the full
        // original order, including earlier parameters retained by shared factors.
        let inputs = terms
            .observation_params
            .iter()
            .map(|name| {
                let name = b.m.intern(name);
                (
                    name,
                    Ref {
                        ns: RefNs::SelfMod,
                        name,
                    },
                )
            })
            .collect();
        let head = CallHead::Builtin(BuiltinId::Functionof);
        let kernel = b.m.alloc(Node::Call(Call {
            head,
            args: Box::new([measures]),
            named: Box::new([]),
            inputs: Some(Inputs::Spec(inputs)),
        }));
        all.push(b.call("likelihoodof", &[kernel, observed]));
    }
    all.extend(crate::auxiliary::likelihoods(b, &terms.constraints));
    let node = match all.len() {
        0 => return,
        1 => all[0],
        _ => b.call("joint_likelihood", &all),
    };
    b.bind_unique_doc(
        "likelihood",
        node,
        "Full likelihood: observation and constraint terms.",
    );
}

/// Assemble one channel into named, channel-scoped FlatPPL bindings, pushing its
/// observation term and constraint terms into `terms`. Shared by the pyhf and
/// native-HS3 `histfactory_dist` paths.
///
/// `samples` is `(name, nominal_bins, modifiers)`. Staterror errors are read from
/// each staterror modifier's `data` array; the native path injects the sample's
/// `errors` there before calling.
///
/// Emits `<channel>_observed`, `<channel>_<sample>_{nominal,expected}`,
/// `<channel>_expected`, `<channel>_model` (`functionof(broadcast(hepphys.ContinuedPoisson, …))` —
/// a kernel, as `likelihoodof` requires, spec §06), `<channel>_likelihood` (the
/// observation term), plus the auxiliary constraint terms (lumi, staterror,
/// per-sample shapesys/normsys/histosys).
pub fn assemble_channel(
    b: &mut Builder,
    channel_name: &str,
    samples: &[(&str, &[f64], &[crate::model::Modifier])],
    observed: Observed,
    lumi: Option<LumiConfig>,
    terms: &mut Terms,
) -> Result<()> {
    let Observed {
        node: observed,
        n_bins: n_observed,
    } = observed;
    // ---- Pass 0: validate channel shape ----
    //
    // Every sample must have the same number of bins, and that count must match
    // the observed-data length. A degenerate (empty / ragged) channel would emit a
    // `broadcast(hepphys.ContinuedPoisson, [])` or length-mismatched model that is silently wrong.
    let n_bins = samples
        .first()
        .map(|(_, nominal, _)| nominal.len())
        .ok_or_else(|| Error::Unsupported(format!("channel `{channel_name}` has no samples")))?;
    if n_bins == 0 {
        return Err(Error::Unsupported(format!(
            "channel `{channel_name}`: samples have zero bins"
        )));
    }
    for (name, nominal, _) in samples {
        if nominal.len() != n_bins {
            return Err(Error::Unsupported(format!(
                "channel `{channel_name}`: sample `{name}` has {} bins but expected {n_bins}",
                nominal.len()
            )));
        }
        // A non-finite nominal has no numeric lowering at all, so refuse it here. A
        // negative nominal is imported as written: spec §08 gives `Poisson(rate)` the
        // parameter domain `rate = elementof(nonnegreals)`, and the expected yield is a
        // sum over samples scaled by parameters, so only evaluation knows the rate. The
        // domain check there refuses a negative rate with the parameters in hand.
        if let Some((bin, value)) = nominal.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(Error::Unsupported(format!(
                "channel `{channel_name}`: sample `{name}` nominal yield at bin {bin} \
                 must be finite, got {value}"
            )));
        }
    }
    if n_observed != n_bins {
        return Err(Error::Unsupported(format!(
            "channel `{channel_name}`: observed data has {n_observed} bins but samples have {n_bins}"
        )));
    }

    // ---- Pass 1: aggregate staterror nominals and errors across samples ----
    //
    // Staterror is channel-shared: one gamma per named staterror param, one aux
    // per bin.  Only samples that carry a staterror modifier contribute to the
    // sum (nominals and squared errors) for that parameter.
    //
    // Key: staterror parameter name
    // Value: (sum_nom[b], sum_sq_err[b]) accumulated over staterror samples
    // The accumulator and the constraint-type map live on `terms`: a staterror
    // name may span channels, and then the constraint covers every channel's
    // bins, so it cannot be built from one channel alone.
    for (name, nominal, modifiers) in samples {
        for modifier in *modifiers {
            if mod_spec(&modifier.kind).is_some_and(|spec| spec.channel_staterror) {
                let param_name = modifier.effective_param().ok_or_else(|| {
                    Error::Unsupported(format!(
                        "channel `{channel_name}`: staterror modifier on sample `{name}` is \
                         missing its `parameter`"
                    ))
                })?;
                let param_name: &str = param_name.as_str();
                // Per-bin errors are required and must match the channel bin count;
                // a ragged array used to be silently truncated/zero-padded.
                let arr = modifier
                    .data
                    .as_ref()
                    .and_then(|d| d.as_array())
                    .ok_or_else(|| {
                        Error::Unsupported(format!(
                            "channel `{channel_name}`: staterror `{param_name}` on sample \
                             `{name}` is missing its per-bin error array"
                        ))
                    })?;
                if arr.len() != n_bins {
                    return Err(Error::Unsupported(format!(
                        "channel `{channel_name}`: staterror `{param_name}` on sample `{name}` \
                         has {} bins but the channel has {n_bins}",
                        arr.len()
                    )));
                }
                let mut errors: Vec<f64> = Vec::with_capacity(n_bins);
                for (i, v) in arr.iter().enumerate() {
                    let e = v.as_f64().ok_or_else(|| {
                        Error::Unsupported(format!(
                            "channel `{channel_name}`: staterror `{param_name}` error {i} on \
                             sample `{name}` is not a number"
                        ))
                    })?;
                    errors.push(e);
                }

                let gaussian = staterror_gaussian(
                    modifier.constraint.as_deref(),
                    terms.staterror_gaussian_default,
                )?;
                let first = terms
                    .staterror_gaussian
                    .entry(param_name.to_string())
                    .or_insert(gaussian);
                if *first != gaussian {
                    return Err(Error::Unsupported(format!(
                        "shared staterror `{param_name}` has incompatible Gaussian and Poisson \
                         auxiliary constraints (channel `{channel_name}`, sample `{name}`)"
                    )));
                }
                let (total, offset) = staterror_slice(terms, param_name, channel_name);
                let entry = terms
                    .staterror_acc
                    .entry(param_name.to_string())
                    .or_insert_with(|| (vec![0.0; total], vec![0.0; total]));
                for i in 0..n_bins {
                    entry.0[offset + i] += nominal[i]; // sum of nominals
                    entry.1[offset + i] += errors[i] * errors[i]; // sum of squared errors
                }
            }
        }
    }

    // ---- Pass 2: declare free params (idempotent by name) ----
    let mut new_params = BTreeSet::new();
    for (_name, _nominal, modifiers) in samples {
        for modifier in *modifiers {
            // `declare_modifier_param` validates the modifier kind and requires a
            // `parameter`; only dedupe once we know the name is present.
            // A staterror parameter spanning channels has more components than
            // this channel has bins, so it is declared over its total length.
            let mut n_components = n_bins;
            if let Some(spec) = mod_spec(&modifier.kind)
                && spec.channel_staterror
                && let Some(param) = modifier.effective_param()
                && let (total, _) = staterror_slice(terms, &param, channel_name)
                && total > 0
            {
                n_components = total;
            }
            let param_name =
                declare_modifier_param(b, modifier, n_components, &terms.declared_params)?;
            if terms.declared_params.insert(param_name.clone()) {
                new_params.insert(param_name);
            }
        }
    }
    terms.observation_params.extend(new_params);

    // ---- Observed counts for this channel ----
    let observed_name = b.bind_unique_doc(
        &format!("{channel_name}_observed"),
        observed,
        &format!("Observed event counts for channel \"{channel_name}\"."),
    );

    // ---- Per-sample expected yields: nominal template, then modifiers ----
    // Per-sample constraints are collected here and emitted *after* the
    // observation term, so the file reads observation-first then constraints
    // (each carries the sample nominal its `tau` needs).
    let mut pending: Vec<(String, PendingConstraint, NodeId)> = Vec::new();
    let mut nominal_names = Vec::new();
    let mut histosys = Vec::new();
    for (sname, nominal, modifiers) in samples {
        let data = SampleData::Flat(nominal.to_vec());
        let nom_arr = sample_nominal(b, &data);
        let nom_name = b.bind_unique(&format!("{channel_name}_{sname}_nominal"), nom_arr);
        // First: nominal-replacing modifiers (histosys). Each one interpolates
        // around the sample's ORIGINAL nominal, and the shifts ADD. Interpolating
        // the second modifier around the first one's output would use the wrong
        // nominal and, at a knot, discard the first shift entirely (pyhf sums the
        // per-modifier additive deltas onto the nominal, then applies the
        // multiplicative factors; ROOT's PiecewiseInterpolation sums them too).
        let mut shifted = Vec::new();
        for modifier in *modifiers {
            if mod_spec(&modifier.kind).is_some_and(|spec| spec.replaces_nominal) {
                let (effect, constraint) = modifier_effect(b, modifier, nominal)?;
                if let Effect::ReplaceNominal(new_nom) = effect {
                    shifted.push(new_nom);
                }
                if let Some((param, pc)) = constraint {
                    let base = b.self_ref(&nom_name);
                    pending.push((param, pc, base));
                }
            }
        }
        nominal_names.push(nom_name);
        histosys.push(shifted);
    }
    let mut shifted = crate::histosys::shifted_nominals(
        b,
        channel_name,
        &nominal_names,
        &histosys,
        terms.pyhf_helpers.as_deref(),
        &mut terms.histosys_shifts,
    );
    if terms.clip_shapes {
        for (sample, shifts) in shifted.iter_mut().zip(&histosys) {
            if !shifts.is_empty() {
                let max = b.call_head("max");
                let zero = b.lit_real(0.0);
                sample.template = b.call("broadcast", &[max, sample.template, zero]);
                sample.delta = None;
            }
        }
    }
    let mut multipliers = Vec::new();
    for ((_, nominal, modifiers), nom_name) in samples.iter().zip(&nominal_names) {
        let mut factors = Vec::new();
        for modifier in *modifiers {
            if mod_spec(&modifier.kind).is_some_and(|spec| spec.replaces_nominal) {
                continue;
            }
            let (effect, constraint) = modifier_effect(b, modifier, nominal)?;
            if let Effect::Multiply(factor) = effect {
                // A staterror parameter may span channels, in which case this
                // channel multiplies in only its own slice.
                let factor = match mod_spec(&modifier.kind) {
                    Some(spec) if spec.channel_staterror => {
                        let param = require_param(modifier, spec)?;
                        let (total, offset) = staterror_slice(terms, &param, channel_name);
                        Multiplier::Value(staterror_factor(b, &param, total, offset, n_bins))
                    }
                    _ => factor,
                };
                factors.push(factor);
            }
            // shapesys reads the sample's UNSHIFTED nominal for its tau (pyhf
            // takes `nom_data` from the sample's own `data`); other constraints
            // ignore it. Passing the post-histosys nominal would make the
            // constraint's observed aux data depend on the histosys alphas.
            if let Some((param, pc)) = constraint {
                let base = b.self_ref(nom_name);
                pending.push((param, pc, base));
            }
        }
        multipliers.push(factors);
    }
    let multipliers =
        terms
            .normsys_factors
            .multipliers(b, multipliers, terms.pyhf_helpers.as_deref());
    let runs = samples
        .iter()
        .zip(&multipliers)
        .flat_map(|((_, _, modifiers), factors)| {
            let kinds = modifiers.iter().filter_map(|modifier| {
                mod_spec(&modifier.kind).filter(|spec| !spec.replaces_nominal)
            });
            let mut runs = vec![Vec::new()];
            for (&factor, spec) in factors.iter().zip(kinds) {
                if spec.param_domain == ParamDomain::PosRealsPow {
                    runs.push(Vec::new());
                } else {
                    runs.last_mut().unwrap().push(factor);
                }
            }
            runs
        });
    let gathered = terms.normsys_factors.gathered_products(b, runs);
    let products = crate::normsys::products(b, channel_name, gathered.values().cloned());
    // Each sample's factors in multiplication order: per-bin factors keep their
    // place and each scalar run contributes its operands.
    let mut operands = Vec::new();
    for ((_, _, modifiers), factors) in samples.iter().zip(multipliers) {
        let kinds = modifiers
            .iter()
            .filter_map(|modifier| mod_spec(&modifier.kind).filter(|spec| !spec.replaces_nominal));
        let mut sample = Vec::new();
        let mut scalars = Vec::new();
        for (factor, spec) in factors.into_iter().zip(kinds) {
            if spec.param_domain == ParamDomain::PosRealsPow {
                sample.extend(scalar_operands(b, &gathered[&scalars], &products));
                scalars.clear();
                sample.push(Operand::PerBin(factor));
            } else {
                scalars.push(factor);
            }
        }
        sample.extend(scalar_operands(b, &gathered[&scalars], &products));
        operands.push(sample);
    }

    // ---- Total expected per bin (sum over samples) ----
    // The helper form needs each template as the nominal plus one delta.
    let helpers = terms.pyhf_helpers.clone().filter(|_| {
        shifted
            .iter()
            .all(|s| s.delta.is_some() || matches!(b.m.node(s.template), Node::Ref(_)))
    });
    let total = match helpers {
        Some(alias) => sample_yields(
            b,
            &alias,
            channel_name,
            &nominal_names,
            &shifted,
            &operands,
            n_bins,
        ),
        None => {
            let mut sample_expected = Vec::new();
            for (((sname, _, _), shifted), operands) in samples.iter().zip(shifted).zip(operands) {
                let acc = operands.into_iter().fold(shifted.template, |acc, operand| {
                    let mul = b.call_head("mul");
                    b.call("broadcast", &[mul, acc, operand.node()])
                });
                let exp_name = b.bind_unique(&format!("{channel_name}_{sname}_expected"), acc);
                sample_expected.push(b.self_ref(&exp_name));
            }
            match sample_expected.as_slice() {
                [] => b.array(&[]),
                [single] => *single,
                _ => {
                    let rows = b.array(&sample_expected);
                    let matrix = b.call("rowstack", &[rows]);
                    match terms.pyhf_helpers.as_deref() {
                        Some(alias) => b.module_user_call(alias, "expected_counts", &[matrix]),
                        None => b.column_sums(matrix),
                    }
                }
            }
        }
    };
    let expected_name = b.bind_unique_doc(
        &format!("{channel_name}_expected"),
        total,
        "Total expected counts per bin (sum over samples).",
    );
    terms.channels.push(crate::pyhf_measurement::ChannelRecord {
        name: channel_name.to_owned(),
        bins: n_bins,
        observed: observed_name.clone(),
        expected: expected_name.clone(),
    });

    // ---- Observation model + likelihood term ----
    // `functionof` reifies the parameter-dependent measure into a kernel, as
    // `likelihoodof` requires (spec §06).
    //
    // §08 gives `Poisson` the domain `integers`, but pyhf and ROOT score every
    // channel, integer or fractional (Asimov) counts alike, with the continuous
    // lgamma extension, which §09 `ContinuedPoisson` defines. It has no `rand`.
    let count_dist = b.module_call("hepphys", "ContinuedPoisson");
    let dist_doc = "Per-bin continued-Poisson observation model";
    let expected_ref = b.self_ref(&expected_name);
    let obs_measure = b.call("broadcast", &[count_dist, expected_ref]);
    let obs_kernel = b.functionof(obs_measure);
    let model_name = b.bind_unique_doc(
        &format!("{channel_name}_model"),
        obs_kernel,
        &format!("{dist_doc} for channel \"{channel_name}\"."),
    );
    let model_ref = b.self_ref(&model_name);
    let observed_ref = b.self_ref(&observed_name);
    let obs_term = b.call("likelihoodof", &[model_ref, observed_ref]);
    let obs_term_name = b.bind_unique_doc(
        &format!("{channel_name}_likelihood"),
        obs_term,
        &format!("Observation likelihood term for channel \"{channel_name}\"."),
    );
    terms.observation.push(Observation {
        likelihood: b.self_ref(&obs_term_name),
        expected: expected_ref,
        observed: observed_ref,
    });

    // ---- Per-sample constraint terms (parameter-keyed, once per parameter) ----
    for (param, pending_c, nominal) in pending {
        emit_pending_constraint(b, terms, param, pending_c, nominal);
    }

    // ---- lumi constraint (global; one Normal aux, deduped across channels) ----
    if let Some(LumiConfig { sigma, nom }) = lumi
        && terms.emitted_params.insert("lumi".to_string())
    {
        let centre = terms.centre(b, "lumi");
        let term = emit_lumi_constraint(b, "lumi", sigma, nom, centre);
        terms.constraints.push(term);
    }

    // ---- staterror constraints (channel-summed Barlow-Beeston, one per param) ----
    //
    // Emitted from the LAST channel that carries the parameter, not from a pass
    // after every channel: for the single-channel case that is this channel, so
    // the binding order is exactly what it was before spanning existed, and for
    // a spanning name the accumulator is complete by then.
    let ready: Vec<String> = terms
        .staterror_layout
        .iter()
        .filter(|(p, l)| {
            l.order.last().is_some_and(|c| c == channel_name)
                && terms.staterror_acc.contains_key(*p)
        })
        .map(|(p, _)| p.clone())
        .collect();
    for param_name in &ready {
        let (sum_nom, sum_sq) = terms.staterror_acc[param_name].clone();
        let (sum_nom, sum_sq) = (&sum_nom[..], &sum_sq[..]);
        if terms.emitted_params.insert(param_name.clone()) {
            let gaussian = terms
                .staterror_gaussian
                .get(param_name)
                .copied()
                .unwrap_or(terms.staterror_gaussian_default);
            let ov = terms.aux_override(b, param_name);
            let term = emit_staterror_constraint(b, param_name, sum_nom, sum_sq, gaussian, &ov);
            terms.constraints.push(term);
        }
    }

    Ok(())
}

/// A multiplication operand of a sample's yield chain.
#[derive(Clone, Copy)]
enum Operand {
    Scalar(NodeId),
    PerBin(NodeId),
}

impl Operand {
    fn node(self) -> NodeId {
        match self {
            Operand::Scalar(node) | Operand::PerBin(node) => node,
        }
    }
}

/// Retain a consecutive scalar factor axis instead of a deep multiply chain.
/// Vector modifiers stay outside the reduction and preserve their positions.
fn scalar_operands(
    b: &mut Builder,
    factors: &[NodeId],
    products: &BTreeMap<Vec<NodeId>, NodeId>,
) -> Vec<Operand> {
    // Short products cost less as fused pointwise operations than as a gathered
    // tensor plus reduction. Keep their original multiplication order.
    let factor = match products.get(factors) {
        Some(&product) => product,
        None if factors.len() < crate::normsys::PRODUCT_THRESHOLD => {
            return factors
                .iter()
                .map(|&factor| Operand::Scalar(factor))
                .collect();
        }
        None => {
            let factors = b.array(factors);
            b.call("prod", &[factors])
        }
    };
    vec![Operand::Scalar(factor)]
}

/// One channel's yields as `pyhf_helpers` calls. Each sample contributes its
/// summed additive shift and its factor rows in multiplication order: each
/// per-bin factor, and one row per run of scalar factors. Samples group into
/// width classes so unit pad rows stay within [`MAX_PADDING`] of the factor
/// block, and the channel sums all classes' rows in sample order.
///
/// [`MAX_PADDING`]: crate::normsys
fn sample_yields(
    b: &mut Builder,
    alias: &str,
    channel_name: &str,
    nominal_names: &[String],
    shifted: &[crate::histosys::Shifted],
    operands: &[Vec<Operand>],
    n_bins: usize,
) -> NodeId {
    let samples: Vec<_> = nominal_names
        .iter()
        .zip(shifted)
        .zip(operands)
        .map(|((name, shifted), operands)| {
            // Each run of scalars between per-bin factors folds into one row, so
            // the rows keep the chain's multiplication order.
            let mut factors = Vec::new();
            let mut run: Option<NodeId> = None;
            for operand in operands {
                match *operand {
                    Operand::Scalar(node) => {
                        run = Some(match run {
                            Some(acc) => b.call("mul", &[acc, node]),
                            None => node,
                        });
                    }
                    Operand::PerBin(node) => {
                        if let Some(scale) = run.take() {
                            factors.push(fill(b, scale, &[n_bins]));
                        }
                        factors.push(node);
                    }
                }
            }
            if let Some(scale) = run {
                factors.push(fill(b, scale, &[n_bins]));
            }
            (name.as_str(), shifted.delta, factors)
        })
        .collect();
    // Samples sorted by factor count, so each class pads to its first member.
    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by_key(|&s| std::cmp::Reverse(samples[s].2.len()));
    let floor: usize = samples.iter().map(|(_, _, factors)| factors.len()).sum();
    let ends = flatppl_core::width_classes::padded_classes(samples.len(), floor, |range| {
        range.len() * samples[order[range.start]].2.len()
    });
    let mut start = 0;
    let mut classes = Vec::new();
    // Where each sample's row sits: its class's yields and the row index.
    let mut places = vec![None; samples.len()];
    for end in ends {
        let mut members = order[start..end].to_vec();
        members.sort_unstable();
        start = end;
        let rows: Vec<_> = members.iter().map(|&s| b.self_ref(samples[s].0)).collect();
        let rows = b.array(&rows);
        let nominal = b.call("rowstack", &[rows]);
        let shifts = if members.iter().any(|&s| samples[s].1.is_some()) {
            let deltas: Vec<_> = members
                .iter()
                .map(|&s| samples[s].1.unwrap_or_else(|| fill_real(b, 0.0, &[n_bins])))
                .collect();
            block(b, deltas, [members.len(), 1, n_bins])
        } else {
            fill_real(b, 0.0, &[members.len(), 1, n_bins])
        };
        let factors: Vec<_> = members.iter().map(|&s| samples[s].2.as_slice()).collect();
        let factors = padded_block(b, &factors, 1.0, n_bins);
        let factors = b.bind_unique_doc(
            &format!("{channel_name}_factors"),
            factors,
            "Multiplicative factors: sample, factors in multiplication order, bin.",
        );
        let factors = b.self_ref(&factors);
        let yields = b.module_user_call(alias, "sample_yields", &[nominal, shifts, factors]);
        let yields = b.bind_unique_doc(
            &format!("{channel_name}_yields"),
            yields,
            "Expected yields: sample rows, bin columns.",
        );
        for (row, &s) in members.iter().enumerate() {
            places[s] = Some((classes.len(), row));
        }
        classes.push(yields);
    }
    // Several classes sum their rows in sample order, as one sum over the
    // channel's samples.
    let samples = match classes.as_slice() {
        [yields] => b.self_ref(yields),
        _ => {
            let rows: Vec<_> = places
                .into_iter()
                .map(|place| {
                    let (class, row) = place.expect("every sample has a class");
                    let yields = b.self_ref(&classes[class]);
                    let row = b.lit_int(row as i64 + 1);
                    let all = b.call_head("all");
                    b.call("get", &[yields, row, all])
                })
                .collect();
            let rows = b.array(&rows);
            b.call("rowstack", &[rows])
        }
    };
    b.module_user_call(alias, "expected_counts", &[samples])
}

/// The `[samples, width, bins]` block of each sample's rows, padded with
/// `pad`, or one uniform fill when no sample has a row.
fn padded_block(b: &mut Builder, samples: &[&[NodeId]], pad: f64, n_bins: usize) -> NodeId {
    let width = samples.iter().map(|rows| rows.len()).max().unwrap_or(0);
    if width == 0 {
        return fill_real(b, pad, &[samples.len(), 1, n_bins]);
    }
    let mut cells = Vec::with_capacity(samples.len() * width);
    for rows in samples {
        cells.extend_from_slice(rows);
        for _ in rows.len()..width {
            cells.push(fill_real(b, pad, &[n_bins]));
        }
    }
    block(b, cells, [samples.len(), width, n_bins])
}

/// `fill(value, shape)`, with a bare length for one axis.
fn fill(b: &mut Builder, value: NodeId, shape: &[usize]) -> NodeId {
    let size = match shape {
        [length] => b.lit_int(*length as i64),
        _ => {
            let size: Vec<_> = shape.iter().map(|&n| b.lit_int(n as i64)).collect();
            b.array(&size)
        }
    };
    b.call("fill", &[value, size])
}

fn fill_real(b: &mut Builder, value: f64, shape: &[usize]) -> NodeId {
    let value = b.lit_real(value);
    fill(b, value, shape)
}

/// A rank-3 array whose cells are the given bin vectors in row-major order.
fn block(b: &mut Builder, cells: Vec<NodeId>, shape: [usize; 3]) -> NodeId {
    let data = b.call("cat", &cells);
    let size: Vec<_> = shape.iter().map(|&n| b.lit_int(n as i64)).collect();
    let size = b.array(&size);
    let order: Vec<_> = (1..=3).map(|axis| b.lit_int(axis)).collect();
    let order = b.array(&order);
    b.call("array", &[data, size, order])
}

/// Validate a channel's observed bin contents.
///
/// Negative or non-finite counts are refused: `ContinuedPoisson` has no density
/// there. Fractional counts (Asimov data) are valid.
pub fn validate_observed_counts(channel_name: &str, values: &[f64]) -> Result<()> {
    if let Some((bin, value)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || **value < 0.0)
    {
        return Err(Error::Unsupported(format!(
            "channel `{channel_name}`: observed event count at bin {bin} must be \
             finite and nonnegative, got {value}"
        )));
    }
    Ok(())
}

/// Emit a per-parameter constraint once (deduped via `terms.emitted_params`) and
/// push its likelihood term. `nominal` is the sample's nominal-yield ref, used by
/// the shapesys constraint's `tau`; other constraints ignore it.
fn emit_pending_constraint(
    b: &mut Builder,
    terms: &mut Terms,
    param: String,
    pending: PendingConstraint,
    nominal: NodeId,
) {
    if !terms.emitted_params.insert(param.clone()) {
        return; // already emitted (shared parameter)
    }
    let ov = terms.aux_override(b, &param);
    let term = match pending {
        PendingConstraint::Shapesys {
            sigma,
            nominal: nominal_vals,
        } => emit_shapesys_constraint(b, &param, nominal, &nominal_vals, &sigma, &ov),
        PendingConstraint::Normal01 => emit_normal01_constraint(b, &param, &ov),
    };
    terms.constraints.push(term);
}

/// Validate a modifier and declare its free-parameter binding, returning the
/// parameter name. A modifier of a known kind that is missing its `parameter`, or
/// of an unknown kind, is rejected here rather than emitting a malformed binding.
/// If the parameter is already in `declared`, the binding is skipped (idempotent)
/// but the name is still returned and validated.
fn declare_modifier_param(
    b: &mut Builder,
    modifier: &crate::model::Modifier,
    n_bins: usize,
    declared: &HashSet<String>,
) -> Result<String> {
    // Kind validation + the `parameter` requirement are driven by the shared
    // MOD_SPECS table (histfactory.rs), so this path cannot disagree with
    // `modifier_effect` about which kinds are supported or need a parameter.
    let spec = require_spec(modifier)?;
    let param = require_param(modifier, spec)?;
    let param: &str = param.as_str();

    if !declared.contains(param) {
        let set = param_domain_set(b, spec.param_domain, n_bins);
        b.bind_set(param, set);
    }
    Ok(param.to_string())
}

/// Emit the FlatPPL set node a [`ParamDomain`] corresponds to.
fn param_domain_set(b: &mut Builder, domain: ParamDomain, n_bins: usize) -> NodeId {
    match domain {
        ParamDomain::Reals => b.call_head("reals"),
        ParamDomain::PosReals => b.call_head("posreals"),
        ParamDomain::PosRealsPow => {
            let posreals = b.call_head("posreals");
            let n_node = b.lit_int(n_bins as i64);
            b.call("cartpow", &[posreals, n_node])
        }
    }
}

/// Resolve workspace observations or declare a model's external data input.
///
/// New format: `doc.observations` list keyed by name.
/// Old format: `doc.data` map keyed by channel name.
///
fn find_obs(
    b: &mut Builder,
    doc: &PyhfDocument,
    channel: &crate::model::PyhfChannel,
    observations: Observations,
) -> Result<Observed> {
    let channel_name = channel.name.as_str();
    let workspace = match doc {
        PyhfDocument::Workspace(workspace) if observations == Observations::Bound => {
            Some(workspace)
        }
        _ => None,
    };
    let Some(doc) = workspace else {
        let n_bins = channel.samples.first().map_or(0, |s| s.data.len());
        let counts = b.call_head("nonnegreals");
        let size = b.lit_int(n_bins as i64);
        let domain = b.call("cartpow", &[counts, size]);
        return Ok(Observed {
            node: b.call("external", &[domain]),
            n_bins,
        });
    };
    let mut build = |data: &[f64]| -> Result<Observed> {
        validate_observed_counts(channel_name, data)?;
        let elems: Vec<NodeId> = data.iter().map(|x| b.lit_real(*x)).collect();
        Ok(Observed {
            node: b.array(&elems),
            n_bins: data.len(),
        })
    };
    if let Some(obs) = doc.observations.iter().find(|o| o.name == channel_name) {
        return build(&obs.data);
    }
    if let Some(map) = &doc.data
        && let Some(data) = map.get(channel_name)
    {
        return build(data);
    }
    Err(Error::NoObservation(channel_name.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Modifier;
    use crate::model::{
        PyhfChannel, PyhfMeasurement, PyhfMeasurementConfig, PyhfObservation, PyhfParam,
        PyhfSample, PyhfWorkspace,
    };
    use flatppl_syntax::{Syntax, print_with};

    fn make_uncorrelated_doc() -> PyhfWorkspace {
        PyhfWorkspace {
            version: None,
            channels: vec![PyhfChannel {
                name: "singlechannel".into(),
                samples: vec![
                    PyhfSample {
                        name: "signal".into(),
                        data: vec![12.0, 11.0],
                        modifiers: vec![Modifier {
                            kind: "normfactor".into(),
                            parameter: Some("mu".into()),
                            name: None,
                            parameters: vec![],
                            data: None,
                            constraint: None,
                            interpolation: None,
                        }],
                    },
                    PyhfSample {
                        name: "background".into(),
                        data: vec![50.0, 52.0],
                        modifiers: vec![Modifier {
                            kind: "shapesys".into(),
                            parameter: Some("uncorr_bkguncrt".into()),
                            name: None,
                            parameters: vec![],
                            data: Some(serde_json::json!([3.0, 7.0])),
                            constraint: None,
                            interpolation: None,
                        }],
                    },
                ],
            }],
            observations: vec![PyhfObservation {
                name: "singlechannel".into(),
                data: vec![51.0, 48.0],
            }],
            measurements: vec![PyhfMeasurement {
                name: "m".into(),
                config: PyhfMeasurementConfig {
                    poi: Some("mu".into()),
                    parameters: vec![],
                },
            }],
            data: None,
            toplvl: None,
            selected: 0,
        }
    }

    // JSON has no non-finite literal, so this branch is unreachable from a document
    // and needs a reader-input test.
    #[test]
    fn non_finite_nominal_is_refused() {
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let mut doc = make_uncorrelated_doc();
            doc.channels[0].samples[0].data[1] = bad;
            let err = pyhf_to_module(PyhfDocument::Workspace(doc))
                .expect_err("a non-finite nominal yield must be refused")
                .to_string();
            assert!(
                err.contains("nominal yield at bin 1 must be finite"),
                "got: {err}"
            );
        }
    }

    // A negative nominal is imported as written. Spec §08 `Poisson(rate)` has
    // `rate = elementof(nonnegreals)`, and the expected yield is a parameter-scaled
    // sum over samples, so only evaluation knows the rate and refuses it there.
    #[test]
    fn negative_nominal_is_imported() {
        let mut doc = make_uncorrelated_doc();
        doc.channels[0].samples[0].data[1] = -11.0;
        let m = pyhf_to_module(PyhfDocument::Workspace(doc))
            .expect("a negative nominal yield must import");
        let text = print_with(&m, Syntax::Minimal);
        assert!(text.contains("-11.0"), "got:\n{text}");
    }

    #[test]
    fn pyhf_module_contains_required_constructs() {
        let doc = make_uncorrelated_doc();
        let m = pyhf_to_module(PyhfDocument::Workspace(doc)).unwrap();
        let text = print_with(&m, Syntax::Minimal);
        assert!(
            text.contains("broadcast(hepphys.ContinuedPoisson"),
            "got:\n{text}"
        );
        assert!(text.contains("joint_likelihood("), "got:\n{text}");
        assert!(text.contains("likelihoodof("), "got:\n{text}");
        assert!(!text.contains("fn("), "must be point-free, got:\n{text}");
        assert!(
            text.contains("cartpow(posreals, 2)"),
            "expected integer size in cartpow, got:\n{text}"
        );
    }

    #[test]
    fn hepphys_standard_module_binding_present() {
        let doc = make_uncorrelated_doc();
        let m = pyhf_to_module(PyhfDocument::Workspace(doc)).unwrap();
        let text = print_with(&m, Syntax::Minimal);
        assert!(text.contains("standard_module"), "got:\n{text}");
        assert!(text.contains("particle-physics"), "got:\n{text}");
    }

    #[test]
    fn normsys_emits_normal_aux_and_interp() {
        // Single-channel doc with one normsys modifier
        let doc = PyhfWorkspace {
            version: None,
            channels: vec![PyhfChannel {
                name: "ch".into(),
                samples: vec![PyhfSample {
                    name: "sig".into(),
                    data: vec![10.0, 20.0],
                    modifiers: vec![Modifier {
                        kind: "normsys".into(),
                        parameter: Some("alpha1".into()),
                        name: None,
                        parameters: vec![],
                        data: Some(serde_json::json!({"hi": 1.1, "lo": 0.9})),
                        constraint: None,
                        interpolation: None,
                    }],
                }],
            }],
            observations: vec![PyhfObservation {
                name: "ch".into(),
                data: vec![12.0, 18.0],
            }],
            measurements: vec![],
            data: None,
            toplvl: None,
            selected: 0,
        };
        let m = pyhf_to_module(PyhfDocument::Workspace(doc)).unwrap();
        let text = print_with(&m, Syntax::Minimal);
        assert!(text.contains("Normal"), "missing Normal aux, got:\n{text}");
        assert!(
            text.contains("pyhf_helpers.normsys_factor"),
            "missing interp fn, got:\n{text}"
        );
        assert!(!text.contains("fn("), "must be point-free, got:\n{text}");
    }

    #[test]
    fn lumi_requires_config_param() {
        // lumi modifier with no measurement config → should return Err
        let doc = PyhfWorkspace {
            version: None,
            channels: vec![PyhfChannel {
                name: "ch".into(),
                samples: vec![PyhfSample {
                    name: "bg".into(),
                    data: vec![100.0],
                    modifiers: vec![Modifier {
                        kind: "lumi".into(),
                        parameter: Some("lumi".into()),
                        name: None,
                        parameters: vec![],
                        data: None,
                        constraint: None,
                        interpolation: None,
                    }],
                }],
            }],
            observations: vec![PyhfObservation {
                name: "ch".into(),
                data: vec![99.0],
            }],
            measurements: vec![],
            data: None,
            toplvl: None,
            selected: 0,
        };
        assert!(
            pyhf_to_module(PyhfDocument::Workspace(doc)).is_err(),
            "should fail without lumi config"
        );
    }

    #[test]
    fn lumi_with_config_converts() {
        // lumi modifier with proper config → converts OK, emits Normal aux
        let doc = PyhfWorkspace {
            version: None,
            channels: vec![PyhfChannel {
                name: "ch".into(),
                samples: vec![PyhfSample {
                    name: "bg".into(),
                    data: vec![100.0],
                    modifiers: vec![Modifier {
                        kind: "lumi".into(),
                        parameter: Some("lumi".into()),
                        name: None,
                        parameters: vec![],
                        data: None,
                        constraint: None,
                        interpolation: None,
                    }],
                }],
            }],
            observations: vec![PyhfObservation {
                name: "ch".into(),
                data: vec![99.0],
            }],
            measurements: vec![PyhfMeasurement {
                name: "m".into(),
                config: PyhfMeasurementConfig {
                    poi: None,
                    parameters: vec![PyhfParam {
                        name: "lumi".into(),
                        auxdata: vec![1.0],
                        sigmas: vec![0.1],
                        factors: vec![],
                        ..Default::default()
                    }],
                },
            }],
            data: None,
            toplvl: None,
            selected: 0,
        };
        let m = pyhf_to_module(PyhfDocument::Workspace(doc)).unwrap();
        let text = print_with(&m, Syntax::Minimal);
        assert!(text.contains("Normal"), "missing lumi Normal, got:\n{text}");
        assert!(!text.contains("fn("), "must be point-free, got:\n{text}");
    }
}
