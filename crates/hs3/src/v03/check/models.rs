//! Field schemas and parameter restrictions of model nodes.
use super::{Check, Slot, identifier};
use crate::expr::{parse_v03, v03_identifiers};
use crate::v03::{axes, factors, histfactory};
use flatppl_convert::Builder;
use flatppl_core::Module;
use serde_json::Value;

fn required_fields(group: &str, ty: &str) -> Option<&'static [(&'static str, Slot)]> {
    use Slot::*;
    Some(match (group, ty) {
        ("functions", "sum") => &[("summands", Operands)],
        ("functions", "product") => &[("factors", Operands)],
        ("functions", "polynomial") | ("distributions", "polynomial_dist" | "chebychev_dist") => {
            &[("x", Variable), ("coefficients", Operands)]
        }
        ("functions", "derivative") => &[
            ("function", Function),
            ("x", Variable),
            ("order", Number),
            ("eps", Number),
        ],
        ("functions", "integral") => &[("integrand", Function), ("variables", Vars)],
        ("functions", "truth_model_function") | ("distributions", "uniform_dist") => {
            &[("x", Variable)]
        }
        ("functions", "gauss_model_function")
        | ("distributions", "gaussian_dist" | "normal_dist") => {
            &[("x", Variable), ("mean", Operand), ("sigma", Operand)]
        }
        ("distributions", "generalized_normal_dist") => &[
            ("x", Variable),
            ("mean", Operand),
            ("alpha", Operand),
            ("beta", Operand),
        ],
        ("distributions", "lognormal_dist" | "landau_dist") => {
            &[("x", Variable), ("mu", Operand), ("sigma", Operand)]
        }
        ("distributions", "poisson_dist" | "poisson_continuous_dist") => {
            &[("x", Variable), ("mean", Operand)]
        }
        ("distributions", "exponential_dist") => &[("x", Variable), ("c", Operand)],
        ("distributions", "argus_dist") => &[
            ("mass", Variable),
            ("resonance", Operand),
            ("slope", Operand),
            ("power", Operand),
        ],
        ("distributions", "crystalball_dist") => &[
            ("m", Variable),
            ("m0", Operand),
            ("sigma", Operand),
            ("alpha", Operand),
            ("n", Operand),
        ],
        ("distributions", "crystalball_doublesided_dist") => &[
            ("m", Variable),
            ("m0", Operand),
            ("alpha_L", Operand),
            ("alpha_R", Operand),
            ("n_L", Operand),
            ("n_R", Operand),
        ],
        ("distributions", "relativistic_breit_wigner_dist") => {
            &[("mass", Variable), ("resonance", Operand)]
        }
        ("distributions", "decay_dist") => &[
            ("t", Variable),
            ("tau", Operand),
            ("decayType", Number),
            ("resolutionModel", Resolution),
        ],
        ("distributions", "multivariate_normal_dist") => &[("x", Operands), ("mean", Operands)],
        ("distributions", "product_dist") => &[("factors", Dists)],
        ("distributions", "mixture_model") => &[
            ("summands", Models),
            ("coefficients", Operands),
            ("extended", Bool),
        ],
        ("distributions", "mixture_dist") => &[
            ("summands", Dists),
            ("coefficients", Operands),
            ("extended", Bool),
        ],
        ("distributions", "efficiency_product_pdf_dist") => {
            &[("pdf", Distribution), ("eff", Function)]
        }
        ("distributions", "density_function_dist" | "log_density_function_dist") => {
            &[("function", Function)]
        }
        ("distributions", "rate_density_dist" | "bincounts_density_dist") => {
            &[("x", Variable), ("density", Function)]
        }
        ("distributions", "rate_extended_dist" | "bincounts_extended_dist") => {
            &[("rate", Operand), ("dist", Distribution)]
        }
        ("functions", "generic") | ("distributions", "generic_dist") => &[("expression", Str)],
        ("functions", "histfactory")
        | ("distributions", "histfactory_dist" | "combined_dist" | "array_dist") => &[],
        _ => return None,
    })
}

impl<'a> Check<'a> {
    pub(super) fn model(&mut self, group: &str, p: &str, v: &'a Value) {
        use Slot::*;
        let Some(ty) = v["type"].as_str() else {
            self.error(&format!("{p}/type"), "missing or invalid model type");
            return;
        };
        let Some(spec) = required_fields(group, ty) else {
            if group == "functions" && ty == "interpolation" {
                self.error(&format!("{p}/type"), "ROOT's standalone `interpolation` function is outside HS3 0.3. HS3 defines interpolation inside HistFactory modifiers");
                return;
            }
            self.error(
                &format!("{p}/type"),
                format!("unknown HS3 0.3 {group} type `{ty}`"),
            );
            return;
        };
        let extra: &[&str] = match ty {
            "derivative" => &["normalization"],
            "integral" => &["normalization", "domain"],
            "crystalball_doublesided_dist" => &["sigma", "sigma_L", "sigma_R"],
            "relativistic_breit_wigner_dist" => &["channels"],
            "multivariate_normal_dist" => &["covariances"],
            "mixture_dist" => &["x"],
            "bincounts_extended_dist" | "bincounts_density_dist" => &["axes"],
            "array_dist" => &["component_type", "components", "default_parameters"],
            "combined_dist" => &["columns", "components"],
            "histfactory" | "histfactory_dist" => &["axes", "samples", "default_interpolation"],
            _ => &[],
        };
        self.known(p, v, |key| {
            matches!(key, "name" | "type")
                || spec.iter().any(|(field, _)| *field == key)
                || extra.contains(&key)
        });
        let implicit = ty == "mixture_dist"
            && v["coefficients"]
                .as_array()
                .zip(v["summands"].as_array())
                .is_some_and(|(cs, ds)| cs.len() + 1 == ds.len());
        for &(key, slot) in spec {
            if !(key == "extended" && implicit && v.get(key).is_none()) {
                self.field(p, v, key, slot);
            }
        }
        let positive: &[&str] = match ty {
            "gaussian_dist"
            | "normal_dist"
            | "landau_dist"
            | "lognormal_dist"
            | "gauss_model_function" => &["sigma"],
            "generalized_normal_dist" => &["alpha", "beta"],
            "decay_dist" => &["tau"],
            "relativistic_breit_wigner_dist" => &["resonance"],
            _ => &[],
        };
        for &key in positive {
            if v[key].as_f64().is_some_and(|x| x <= 0.) {
                self.error(&format!("{p}/{key}"), "expected a positive parameter");
            }
        }
        let nonnegative = match ty {
            "poisson_dist" | "poisson_continuous_dist" => Some("mean"),
            "rate_extended_dist" | "bincounts_extended_dist" => Some("rate"),
            _ => None,
        };
        if let Some(key) = nonnegative
            && v[key].as_f64().is_some_and(|x| x < 0.)
        {
            self.error(&format!("{p}/{key}"), "expected a nonnegative parameter");
        }
        match ty {
            "derivative" => {
                self.optional(p, v, "normalization", Vars);
                if v["order"].is_number() && v["order"].as_u64().is_none_or(|n| n == 0) {
                    self.error(&format!("{p}/order"), "expected positive integer order");
                }
                if v["eps"].as_f64().is_some_and(|n| n <= 0.) {
                    self.error(&format!("{p}/eps"), "expected a positive derivative step");
                }
            }
            "integral" => {
                self.optional(p, v, "normalization", Vars);
                self.optional(p, v, "domain", Domain);
            }
            "generic" | "generic_dist" => {
                if let Some(s) = v["expression"].as_str() {
                    let path = format!("{p}/expression");
                    if s.contains("**") {
                        self.diagnostics.push(crate::Diagnostic::fallback(
                            &path,
                            "HS3 uses `^` for exponentiation. ROOT compatibility accepts `**`",
                        ));
                    }
                    let mut m = Module::new();
                    if self
                        .result(&path, parse_v03(&mut Builder::new(&mut m), s))
                        .is_some()
                        && let Ok(names) = v03_identifiers(s)
                    {
                        for n in names {
                            if !identifier(&n)
                                || self
                                    .names
                                    .get(n.as_str())
                                    .is_some_and(|g| *g != "functions")
                            {
                                self.error(
                                    &path,
                                    format!("`{n}` is not a parameter, variable or function"),
                                );
                            } else if let Some((&name, _)) = self.names.get_key_value(n.as_str())
                                && let Some(src) = self.source
                            {
                                self.edges
                                    .entry(src)
                                    .or_default()
                                    .push((name, path.clone()));
                            }
                        }
                    }
                }
            }
            "relativistic_breit_wigner_dist" => {
                let Some(channels) = v["channels"].as_array().filter(|a| !a.is_empty()) else {
                    self.error(
                        &format!("{p}/channels"),
                        "expected a nonempty array of decay channels",
                    );
                    return;
                };
                for (i, c) in channels.iter().enumerate() {
                    let cp = format!("{p}/channels/{i}");
                    self.keys(&cp, c, &["name", "Gamma", "m1", "m2", "R", "l"]);
                    self.field(&cp, c, "Gamma", Operand);
                    for k in ["m1", "m2", "R"] {
                        self.optional(&cp, c, k, Operand);
                    }
                    if c.get("l").is_some() && c["l"].as_u64().is_none() {
                        self.error(
                            &format!("{cp}/l"),
                            "expected nonnegative integer angular momentum",
                        );
                    }
                    for k in ["Gamma", "m1", "m2", "R"] {
                        if c[k].as_f64().is_some_and(|x| {
                            x < 0. || (x == 0. && (k == "R" || k == "Gamma" && i == 0))
                        }) {
                            self.error(&format!("{cp}/{k}"), "invalid channel parameter value");
                        }
                    }
                }
            }
            "multivariate_normal_dist" => self.covariance(p, v),
            "crystalball_doublesided_dist" => {
                if v.get("sigma").is_some() {
                    self.field(p, v, "sigma", Operand);
                    if v.get("sigma_L").is_some() || v.get("sigma_R").is_some() {
                        self.error(
                            &format!("{p}/sigma"),
                            "use either sigma or the two side widths",
                        );
                    }
                } else {
                    self.fields(p, v, &[("sigma_L", Operand), ("sigma_R", Operand)]);
                }
            }
            "decay_dist" => {
                if v["decayType"].is_number() && !matches!(v["decayType"].as_u64(), Some(0..=2)) {
                    self.error(&format!("{p}/decayType"), "expected 0, 1 or 2");
                }
            }
            "mixture_dist" | "mixture_model" => {
                self.optional(p, v, "x", Variable);
                if let (Some(a), Some(b)) = (v["summands"].as_array(), v["coefficients"].as_array())
                {
                    let implicit = a.len() == b.len() + 1;
                    let extended = v["extended"].as_bool().unwrap_or(false);
                    if a.is_empty() || !(a.len() == b.len() || !extended && implicit) {
                        self.error(
                            &format!("{p}/coefficients"),
                            "coefficient count is incompatible with summands and extended flag",
                        );
                    }
                    if b.iter().any(|c| c.as_f64().is_some_and(|x| x < 0.)) {
                        self.error(&format!("{p}/coefficients"), "negative mixture coefficient");
                    }
                    if !extended
                        && let Some(values) =
                            b.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()
                    {
                        let sum = values.iter().sum::<f64>();
                        let tolerance = 8. * f64::EPSILON * values.len().max(1) as f64;
                        if (implicit && sum > 1.)
                            || (!implicit && a.len() == b.len() && (sum - 1.).abs() > tolerance)
                        {
                            self.error(
                                &format!("{p}/coefficients"),
                                "invalid sum of mixture coefficients",
                            );
                        }
                    }
                }
            }
            "bincounts_extended_dist" | "bincounts_density_dist"
                if v.get("axes").is_some() || ty == "bincounts_density_dist" =>
            {
                self.result(&format!("{p}/axes"), axes::bin_count(v));
            }
            "bincounts_extended_dist" => {
                if let Some(target) = v["dist"].as_str().and_then(|n| self.models.get(n))
                    && !matches!(
                        target["type"].as_str(),
                        Some(
                            "histfactory_dist"
                                | "bincounts_extended_dist"
                                | "bincounts_density_dist"
                        )
                    )
                {
                    self.error(
                        &format!("{p}/axes"),
                        "binning cannot be inferred from the underlying distribution",
                    );
                }
            }
            "array_dist" => self.array_distribution(p, v),
            "combined_dist" => {
                self.result(p, factors::components(v));
                self.selections(p, v, "dist", Distribution);
            }
            "histfactory" | "histfactory_dist" => self.histfactory(p, v),
            _ => {}
        }
    }

    fn array_distribution(&mut self, p: &str, v: &'a Value) {
        if self.result(p, factors::array_components(v)).is_none() {
            return;
        }
        let mut parameters = |p: &str, v: &'a Value| {
            for (key, value) in v.as_object().into_iter().flatten() {
                let slot = match key.as_str() {
                    "x" => Slot::Variable,
                    "coefficients" => Slot::Operands,
                    _ => Slot::Operand,
                };
                self.node(&format!("{p}/{key}"), value, slot);
            }
        };
        for (i, c) in v["components"].as_array().into_iter().flatten().enumerate() {
            parameters(&format!("{p}/components/{i}"), c);
        }
        parameters(&format!("{p}/default_parameters"), &v["default_parameters"]);
    }

    fn histfactory(&mut self, p: &str, v: &'a Value) {
        if let Some(channel) = self.result(p, histfactory::Channel::parse(v))
            && let Some(name) = v["name"].as_str()
        {
            self.channels.insert(name, channel);
        }
        self.keys(
            &format!("{p}/default_interpolation"),
            &v["default_interpolation"],
            &["type", "in", "out"],
        );
        for (i, s) in v["samples"].as_array().into_iter().flatten().enumerate() {
            let sp = format!("{p}/samples/{i}");
            self.keys(&sp, s, &["name", "data", "modifiers"]);
            self.keys(&format!("{sp}/data"), &s["data"], &["contents", "errors"]);
            let mut labels = std::collections::BTreeMap::new();
            for (j, m) in s["modifiers"].as_array().into_iter().flatten().enumerate() {
                let path = format!("{sp}/modifiers/{j}");
                self.modifier(&path, m);
                let Some(label) = m.get("name") else { continue };
                let Some(label) = label.as_str() else {
                    self.error(&format!("{path}/name"), "modifier name must be a string");
                    continue;
                };
                let Some(first) = labels.insert(label, Some(m)) else {
                    continue;
                };
                let path = format!("{path}/name");
                // ROOT reuses a label for shape and normalization, or for a
                // normalization and its scale. Only parameter references link them.
                if let Some(first) = first
                    && match (first["type"].as_str(), m["type"].as_str()) {
                        (Some("normsys"), Some("histosys"))
                        | (Some("histosys"), Some("normsys")) => {
                            first["parameters"] == m["parameters"]
                                && first["constraints"] == m["constraints"]
                        }
                        (Some("normsys"), Some("normfactor"))
                        | (Some("normfactor"), Some("normsys")) => true,
                        _ => false,
                    }
                {
                    labels.insert(label, None);
                    self.diagnostics.push(crate::Diagnostic::fallback(path, format!(
                        "duplicate modifier name `{label}`. ROOT compatibility keeps both modifiers with their explicit parameter references"
                    )));
                } else {
                    self.error(&path, format!("duplicate modifier name `{label}`"));
                }
            }
        }
    }

    fn modifier(&mut self, p: &str, m: &'a Value) {
        self.keys(
            p,
            m,
            &[
                "type",
                "name",
                "parameters",
                "constraints",
                "data",
                "interpolation",
            ],
        );
        self.keys(
            &format!("{p}/interpolation"),
            &m["interpolation"],
            &["type", "in", "out"],
        );
        if matches!(m["type"].as_str(), Some("histosys" | "normsys")) {
            self.keys(&format!("{p}/data"), &m["data"], &["hi", "lo"]);
        }
        if m["type"] == "histosys" {
            for side in ["hi", "lo"] {
                self.keys(&format!("{p}/data/{side}"), &m["data"][side], &["contents"]);
            }
        }
        if m["type"] == "custom" {
            self.field(p, m, "name", Slot::Function);
            return;
        }
        self.field(p, m, "parameters", Slot::Vars);
        for (k, param) in m["parameters"].as_array().into_iter().flatten().enumerate() {
            if let Some(n) = param.as_str()
                && self.names.contains_key(n)
            {
                self.error(
                    &format!("{p}/parameters/{k}"),
                    format!("modifier parameter `{n}` names a global object"),
                );
            }
        }
        for (k, d) in m["constraints"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            if !d.is_null() {
                self.node(&format!("{p}/constraints/{k}"), d, Slot::Requirement);
            }
        }
    }

    fn covariance(&mut self, p: &str, v: &'a Value) {
        let Some(k) = v["x"].as_array().map(Vec::len) else {
            return;
        };
        if v["mean"].as_array().is_some_and(|a| a.len() != k) {
            self.error(&format!("{p}/mean"), "mean and x need the same length");
        }
        let Some(rows) = v["covariances"].as_array() else {
            self.error(
                &format!("{p}/covariances"),
                "expected a square covariance matrix",
            );
            return;
        };
        if rows.len() != k {
            self.error(&format!("{p}/covariances"), "matrix size must match x");
        }
        for (i, row) in rows.iter().enumerate() {
            let path = format!("{p}/covariances/{i}");
            self.node(&path, row, Slot::Operands);
            if row.as_array().is_some_and(|r| r.len() != k) {
                self.error(&path, "matrix row size must match x");
            }
        }
        let matrix: Option<Vec<Vec<f64>>> = rows
            .iter()
            .map(|r| r.as_array()?.iter().map(Value::as_f64).collect())
            .collect();
        if let Some(mut a) = matrix
            && a.len() == k
            && a.iter().all(|r| r.len() == k)
        {
            for i in 0..k {
                for j in 0..=i {
                    let v = a[i][j];
                    if v != a[j][i] {
                        self.error(
                            &format!("{p}/covariances/{i}/{j}"),
                            "covariance matrix is not symmetric",
                        );
                        return;
                    }
                    let pivot = v - (0..j).map(|h| a[i][h] * a[j][h]).sum::<f64>();
                    if i == j {
                        if !pivot.is_finite() || pivot <= 0.0 {
                            self.error(
                                &format!("{p}/covariances"),
                                "covariance matrix is not positive definite",
                            );
                            return;
                        }
                        a[i][j] = pivot.sqrt();
                    } else {
                        a[i][j] = pivot / a[j][j];
                    }
                }
            }
        }
    }
}
