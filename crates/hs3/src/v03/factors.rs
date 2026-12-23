//! Union composition is scoped to one array or combined distribution.
use super::{array, invalid, string, strings};
use crate::Result;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};

type Components = BTreeMap<Vec<String>, String>;

pub(super) fn components(obj: &Value) -> Result<Components> {
    if obj.get("extended").is_some() {
        return Err(invalid("combined_dist cannot have an extended field"));
    }
    Ok(keyed_components(obj, "dist")?.1)
}

pub(super) fn keyed_components(obj: &Value, target: &str) -> Result<(Vec<String>, Components)> {
    let columns = strings(obj, "columns")?;
    if columns.iter().collect::<BTreeSet<_>>().len() != columns.len() {
        return Err(invalid("duplicate selection column"));
    }
    let mut components = BTreeMap::new();
    for component in array(obj, "components")? {
        let key = strings(component, "key")?;
        if key.len() != columns.len() {
            return Err(invalid("selection key needs one label per column"));
        }
        let name = string(component, target)?;
        if components.insert(key, name.to_owned()).is_some() {
            return Err(invalid("duplicate selection key"));
        }
    }
    Ok((columns, components))
}

pub(super) fn array_components(obj: &Value) -> Result<Vec<Value>> {
    let kind = string(obj, "component_type")?;
    let fields: &[&str] = match kind {
        "gaussian_dist" | "normal_dist" => &["mean", "sigma"],
        "lognormal_dist" | "landau_dist" => &["mu", "sigma"],
        "poisson_dist" | "poisson_continuous_dist" => &["mean"],
        "generalized_normal_dist" => &["mean", "alpha", "beta"],
        "exponential_dist" => &["c"],
        "chebychev_dist" | "polynomial_dist" => &["coefficients"],
        "uniform_dist" => &[],
        _ => {
            return Err(invalid(format!(
                "invalid array_dist component_type `{kind}`"
            )));
        }
    };
    let components = array(obj, "components")?;
    let mut observables = BTreeSet::new();
    for component in components {
        let x = string(component, "x")?;
        if !observables.insert(x) {
            return Err(invalid(format!("array_dist repeats variate `{x}`")));
        }
    }
    let mut defaults = Map::new();
    if let Some(value) = obj.get("default_parameters") {
        let m = value
            .as_object()
            .ok_or_else(|| invalid("default_parameters must be an object"))?;
        for (key, value) in m {
            validate_parameter(fields, key, value)?;
            defaults.insert(key.clone(), value.clone());
        }
    }
    let mut result = Vec::with_capacity(components.len());
    for component in components {
        let mut factor = defaults.clone();
        let m = component.as_object().expect("component has a named x");
        for (key, value) in m {
            if key != "x" {
                validate_parameter(fields, key, value)?;
            }
            factor.insert(key.clone(), value.clone());
        }
        for &key in fields {
            let v = factor
                .get(key)
                .ok_or_else(|| invalid(format!("array_dist component lacks `{key}`")))?;
            let depends_on_variate =
                |v: &Value| v.as_str().is_some_and(|s| observables.contains(s));
            if v.as_array().map_or_else(
                || depends_on_variate(v),
                |a| a.iter().any(depends_on_variate),
            ) {
                return Err(invalid(format!(
                    "array_dist parameter `{key}` depends on a component variate"
                )));
            }
        }
        factor.insert("type".into(), Value::from(kind));
        result.push(Value::Object(factor));
    }
    Ok(result)
}

fn validate_parameter(fields: &[&str], key: &str, value: &Value) -> Result<()> {
    let operand = |v: &Value| v.is_string() || v.is_number();
    if !fields.contains(&key) {
        return Err(invalid(format!(
            "unknown array_dist component parameter `{key}`"
        )));
    }
    let valid = if key == "coefficients" {
        value.as_array().is_some_and(|a| a.iter().all(operand))
    } else {
        operand(value)
    };
    if !valid {
        return Err(invalid(format!("invalid array_dist parameter `{key}`")));
    }
    Ok(())
}

#[derive(PartialEq, Eq, Hash)]
pub(super) enum Identity {
    Binned(usize),
    Ordinary(Value),
}

/// Different axes imply different factors. Only compare full templates
/// within a group of matching axes, once for the whole workspace.
pub(super) fn binned_ids(distributions: &[Value]) -> Result<BTreeMap<&str, usize>> {
    let mut groups = HashMap::<Value, Vec<_>>::new();
    for obj in distributions {
        if let Some(axes) = obj.get("axes") {
            let mut key = axes.clone();
            canonical_numbers(&mut key);
            groups.entry(key).or_default().push(obj);
        }
    }
    let mut ids = BTreeMap::new();
    for group in groups.into_values() {
        let mut unique = HashMap::new();
        for obj in &group {
            let mut id = ids.len();
            if group.len() > 1 {
                id = *unique.entry(identity(obj)?).or_insert(id);
            }
            ids.insert(super::name(obj)?, id);
        }
    }
    Ok(ids)
}

#[derive(Default)]
pub(super) struct FactorSet {
    observations: HashMap<(Identity, Vec<String>), Option<Value>>,
    variates: BTreeSet<String>,
}

impl FactorSet {
    /// A structural walk may register a factor before any paired data is seen.
    /// Its first observation must still contribute to the union's likelihood.
    pub(super) fn insert(
        &mut self,
        identity: Identity,
        variates: &[String],
        mut observation: Option<Value>,
    ) -> Result<bool> {
        if let Some(data) = &mut observation {
            canonical_numbers(data);
        }
        match self.observations.entry((identity, variates.to_vec())) {
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                match (entry.get(), observation) {
                    (Some(first), Some(next)) if first != &next => {
                        Err(invalid("identical factors have different observations"))
                    }
                    (None, Some(next)) => {
                        entry.insert(Some(next));
                        Ok(true)
                    }
                    _ => Ok(false),
                }
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                if let Some(name) = variates.iter().find(|var| self.variates.contains(*var)) {
                    return Err(invalid(format!(
                        "distinct union factors share variate `{name}`"
                    )));
                }
                self.variates.extend(variates.iter().cloned());
                entry.insert(observation);
                Ok(true)
            }
        }
    }
}

/// Object labels do not establish factor identity. The type tag does.
pub(super) fn identity(obj: &Value) -> Result<Identity> {
    let mut id = obj.clone();
    id.as_object_mut()
        .ok_or_else(|| invalid("expected distribution object"))?
        .remove("name");
    canonical_numbers(&mut id);
    Ok(Identity::Ordinary(id))
}

/// HS3 numbers are compared exactly in the implementation's representation.
/// JSON integer and floating-point spellings of the same Real are identical.
fn canonical_numbers(v: &mut Value) {
    match v {
        Value::Number(n) => *v = Value::from(n.as_f64().expect("finite JSON number")),
        Value::Array(values) => values.iter_mut().for_each(canonical_numbers),
        Value::Object(entries) => entries.values_mut().for_each(canonical_numbers),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn union_projects_shared_array_factors_once() {
        let array = json!({
            "component_type":"gaussian_dist", "default_parameters":{"mean":"mu","sigma":1},
            "components":[{"x":"x"},{"x":"y","sigma":2}]
        });
        let parts = array_components(&array).unwrap();
        let same = json!({"name":"named", "type":"gaussian_dist", "x":"x","mean":"mu","sigma":1.0});
        let x = ["x".to_owned()];
        let y = ["y".to_owned()];
        let mut factors = FactorSet::default();
        let mut add =
            |factor: &Value, vars: &[String], data| factors.insert(identity(factor)?, vars, data);
        assert!(add(&parts[0], &x, None).unwrap());
        assert!(add(&parts[1], &y, Some(json!([3]))).unwrap());
        assert!(add(&same, &x, Some(json!([2]))).unwrap());
        assert!(!add(&parts[0], &x, Some(json!([2.0]))).unwrap());
        assert!(add(&same, &x, Some(json!([3]))).is_err());
        let different = json!({"type":"gaussian_dist","x":"x","mean":"mu","sigma":2});
        assert!(add(&different, &x, None).is_err());
    }

    #[test]
    fn array_rejects_dependencies_between_component_variates() {
        let mut array = json!({"component_type":"polynomial_dist", "default_parameters":{"coefficients":[1,"p"]},
            "components":[{"x":"x"},{"x":"y"}]});
        assert!(array_components(&array).is_ok());
        array["default_parameters"]["coefficients"][1] = json!("y");
        assert!(array_components(&array).is_err());
    }
}
