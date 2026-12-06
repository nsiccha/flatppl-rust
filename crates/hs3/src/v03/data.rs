//! Observations in the order and coordinate system declared by each data set.
use super::axes::{self, Axes, Axis, Usage};
use super::factors::keyed_components;
use super::{array, invalid, kind, name, number};
use crate::{Error, Result};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub(super) enum Dataset {
    Point {
        axes: Axes,
        value: Value,
    },
    Events {
        axes: Axes,
        entries: Vec<Vec<Value>>,
        weights: Option<Vec<f64>>,
    },
    Bins {
        axes: Axes,
        contents: Vec<f64>,
    },
    Combined {
        columns: Vec<String>,
        components: BTreeMap<Vec<String>, String>,
    },
}

/// The standard describes provisional data uncertainties but gives no rule
/// for scoring the affected observations.
pub(super) fn unsupported_observation(v: &Value) -> Option<Error> {
    let key = ["uncertainty", "entries_uncertainties"]
        .into_iter()
        .find(|k| v.get(k).is_some())?;
    Some(Error::Unsupported(format!(
        "data set `{}` has provisional `{key}` with no HS3 0.3 likelihood semantics",
        v["name"]
    )))
}

fn validate_uncertainties(v: &Value, ty: &str) -> Result<()> {
    for key in ["uncertainty", "entries_uncertainties"] {
        let Some(u) = v.get(key) else {
            continue;
        };
        let valid = match (ty, key) {
            ("point", "uncertainty") => u.as_f64().is_some_and(|x| x >= 0.),
            ("unbinned", "entries_uncertainties") => u
                .as_array()
                .zip(v["entries"].as_array())
                .is_some_and(|(us, es)| {
                    us.len() == es.len()
                        && us.iter().zip(es).all(|(u, e)| {
                            u.as_array().zip(e.as_array()).is_some_and(|(u, e)| {
                                u.len() == e.len()
                                    && u.iter().all(|x| x.as_f64().is_some_and(|n| n >= 0.))
                            })
                        })
                }),
            ("binned", "uncertainty") => {
                let n = v["contents"].as_array().map(Vec::len);
                u["type"] == "gaussian_uncertainty"
                    && u["sigma"].as_array().is_some_and(|s| {
                        Some(s.len()) == n && s.iter().all(|s| s.as_f64().is_some_and(|n| n >= 0.))
                    })
                    && u.get("correlation").is_none_or(|c| {
                        c.as_f64() == Some(0.)
                            || c.as_array().is_some_and(|a| {
                                Some(a.len()) == n
                                    && a.iter().all(|r| {
                                        r.as_array().is_some_and(|r| {
                                            Some(r.len()) == n && r.iter().all(Value::is_number)
                                        })
                                    })
                            })
                    })
            }
            _ => false,
        };
        if !valid {
            return Err(invalid(format!(
                "invalid `{key}` in data set {}",
                v["name"]
            )));
        }
    }
    Ok(())
}

impl Dataset {
    pub(super) fn parse(v: &Value) -> Result<Self> {
        let dataset = name(v)?;
        let ty = kind(v)?;
        validate_uncertainties(v, ty)?;
        let numbers = |key| {
            array(v, key)?
                .iter()
                .map(number)
                .collect::<Result<Vec<_>>>()
        };
        match ty {
            "point" => {
                let value = &v["value"];
                number(value)?;
                let axes = if v.get("axes").is_some() {
                    let axes = axes::axes(v, Usage::Events)?;
                    if !matches!(axes.as_slice(), [(_, Axis::Continuous { .. })]) {
                        return Err(invalid(format!(
                            "point data set `{dataset}` needs one continuous axis"
                        )));
                    }
                    if !axes[0].1.accepts(value) {
                        return Err(invalid(format!(
                            "point data set `{dataset}` lies outside its axis"
                        )));
                    }
                    axes
                } else {
                    Vec::new()
                };
                Ok(Self::Point {
                    axes,
                    value: value.clone(),
                })
            }
            "unbinned" => {
                let axes = axes::axes(v, Usage::Events)?;
                let rows = array(v, "entries")?;
                let mut entries = Vec::with_capacity(rows.len());
                for (i, row) in rows.iter().enumerate() {
                    let coordinates = row
                        .as_array()
                        .filter(|r| r.len() == axes.len())
                        .ok_or_else(|| {
                            invalid(format!(
                                "row {i} of `{dataset}` needs {} coordinates",
                                axes.len()
                            ))
                        })?;
                    for ((name, axis), value) in axes.iter().zip(coordinates) {
                        if !axis.accepts(value) {
                            return Err(invalid(format!(
                                "row {i} of `{dataset}` has invalid coordinate for axis `{name}`"
                            )));
                        }
                    }
                    entries.push(coordinates.clone());
                }
                let weights = v.get("weights").map(|_| numbers("weights")).transpose()?;
                if weights.as_ref().is_some_and(|w| w.len() != entries.len()) {
                    return Err(invalid(format!(
                        "data set `{dataset}` needs one weight per entry"
                    )));
                }
                Ok(Self::Events {
                    axes,
                    entries,
                    weights,
                })
            }
            "binned" => {
                let axes = axes::axes(v, Usage::Bins)?;
                let bins = axes::count(&axes)?;
                let contents = numbers("contents")?;
                if contents.len() != bins {
                    return Err(invalid(format!(
                        "data set `{dataset}` needs {bins} flattened bin contents"
                    )));
                }
                Ok(Self::Bins { axes, contents })
            }
            "combined" => {
                if v.get("axes").is_some() {
                    return Err(invalid(format!(
                        "combined data set `{dataset}` cannot have axes"
                    )));
                }
                let (columns, components) = keyed_components(v, "dataset")?;
                Ok(Self::Combined {
                    columns,
                    components,
                })
            }
            _ => Err(invalid(format!("unknown HS3 data type `{ty}`"))),
        }
    }

    pub(super) fn observation_key(&self, variates: &[String], used: &BTreeSet<String>) -> Value {
        use serde_json::json;
        let axis_key = |(name, axis): &(String, Axis)| match axis {
            Axis::Continuous { bins: Some(n), .. } => {
                json!([name, (0..=*n).map(|i| axis.edge(i)).collect::<Vec<_>>()])
            }
            Axis::Continuous { lo, hi, .. } => json!([name, lo, hi]),
            Axis::Categories(labels) => json!([name, labels]),
            Axis::Fixed(value) => json!([name, value]),
        };
        match self {
            Self::Point { axes, value } => {
                let axes: Vec<_> = if axes.is_empty() {
                    variates.iter().map(|n| json!([n, null, null])).collect()
                } else {
                    axes.iter().map(axis_key).collect()
                };
                json!({"axes":axes,"rows":[[value]],"weights":[1.0]})
            }
            Self::Events {
                axes,
                entries,
                weights,
            } => {
                let selected: BTreeMap<_, _> = axes
                    .iter()
                    .enumerate()
                    .filter(|(_, (n, _))| used.contains(n))
                    .map(|(i, a)| (&a.0, (i, a)))
                    .collect();
                let axes: Vec<_> = selected.values().map(|(_, a)| axis_key(a)).collect();
                let rows: Vec<_> = entries
                    .iter()
                    .map(|r| selected.values().map(|(i, _)| &r[*i]).collect::<Vec<_>>())
                    .collect();
                let weights: Vec<_> = (0..rows.len())
                    .map(|i| weights.as_ref().map_or(1., |w| w[i]))
                    .collect();
                json!({"axes":axes,"rows":rows,"weights":weights})
            }
            Self::Bins { axes, contents } => {
                json!({"axes":axes.iter().map(axis_key).collect::<Vec<_>>(),"contents":contents})
            }
            Self::Combined { .. } => {
                unreachable!("combined data must be projected to leaf factors")
            }
        }
    }

    pub(super) fn axes(&self) -> &[(String, Axis)] {
        match self {
            Self::Point { axes, .. } | Self::Events { axes, .. } | Self::Bins { axes, .. } => axes,
            Self::Combined { .. } => &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn events_match_their_named_numeric_and_categorical_axes() {
        let mut v = json!({"name":"events","type":"unbinned",
            "axes":[{"name":"region","categories":["SR","CR"]},{"name":"x","min":0,"max":5}],
            "entries":[["SR",5],["CR",0]], "weights":[0.5,-1]});
        let Dataset::Events {
            entries, weights, ..
        } = Dataset::parse(&v).unwrap()
        else {
            panic!()
        };
        assert_eq!(entries[0], [json!("SR"), json!(5)]);
        assert_eq!(weights.unwrap(), [0.5, -1.0]);
        v["entries"][1][0] = json!("VR");
        assert!(Dataset::parse(&v).is_err());
    }

    #[test]
    fn binned_data_uses_all_axes() {
        let mut v = json!({"name":"counts","type":"binned","axes":[
            {"name":"category","categories":["a","b"]},{"name":"x","edges":[1,2,4,8]}],
            "contents":[1,2,3,4,5,6]});
        let Dataset::Bins { contents, .. } = Dataset::parse(&v).unwrap() else {
            panic!()
        };
        assert_eq!(contents, [1., 2., 3., 4., 5., 6.]);
        v["contents"] = json!([1, 2]);
        assert!(Dataset::parse(&v).is_err());
    }
}
