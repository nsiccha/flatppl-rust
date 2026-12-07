use super::{array, invalid, name, number, strings};
use crate::Result;
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Usage {
    Domain,
    Events,
    Bins,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Axis {
    Continuous {
        lo: Option<f64>,
        hi: Option<f64>,
        bins: Option<usize>,
        edges: Vec<f64>,
    },
    Categories(Vec<String>),
    Fixed(f64),
}
pub(super) type Axes = Vec<(String, Axis)>;

impl Axis {
    pub(super) fn range(&self) -> Option<(f64, f64)> {
        match self {
            Self::Continuous { lo, hi, .. } => {
                Some((lo.unwrap_or(f64::NEG_INFINITY), hi.unwrap_or(f64::INFINITY)))
            }
            _ => None,
        }
    }

    pub(super) fn bins(&self) -> Option<usize> {
        match self {
            Self::Continuous { bins, .. } => *bins,
            Self::Categories(labels) => Some(labels.len()),
            Self::Fixed(_) => None,
        }
    }

    pub(super) fn edge(&self, i: usize) -> f64 {
        match self {
            Self::Continuous { edges, .. } if !edges.is_empty() => edges[i],
            Self::Continuous {
                lo: Some(lo),
                hi: Some(hi),
                bins: Some(n),
                ..
            } => {
                if i == *n {
                    *hi
                } else {
                    lo + (hi - lo) * (i as f64 / *n as f64)
                }
            }
            _ => unreachable!("only numerical binned axes have edges"),
        }
    }

    pub(super) fn same_range(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Categories(a), Self::Categories(b)) => {
                a.len() == b.len() && a.iter().all(|v| b.contains(v))
            }
            (Self::Fixed(a), Self::Fixed(b)) => a == b,
            _ => self.range().is_some() && self.range() == other.range(),
        }
    }

    pub(super) fn same_binning(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Categories(a), Self::Categories(b)) => a == b,
            (Self::Continuous { .. }, Self::Continuous { .. }) => self.bins().is_some_and(|n| {
                Some(n) == other.bins()
                    && self.same_range(other)
                    && (self == other || (0..=n).all(|i| self.edge(i) == other.edge(i)))
            }),
            _ => false,
        }
    }

    pub(super) fn accepts(&self, value: &Value) -> bool {
        match self {
            Self::Fixed(f) => value.as_f64() == Some(*f),
            Self::Categories(labels) => value
                .as_str()
                .is_some_and(|s| labels.iter().any(|label| label == s)),
            Self::Continuous { lo, hi, .. } => value
                .as_f64()
                .is_some_and(|v| lo.is_none_or(|x| v >= x) && hi.is_none_or(|x| v <= x)),
        }
    }
}

pub(super) fn parse_axis(v: &Value, usage: Usage) -> Result<(String, Axis)> {
    let n = name(v)?;
    let fields = v
        .as_object()
        .ok_or_else(|| invalid("an axis must be an object"))?;
    for k in fields.keys() {
        if !matches!(
            k.as_str(),
            "name" | "min" | "max" | "nbins" | "edges" | "categories" | "value"
        ) {
            return Err(invalid(format!("axis `{n}` has invalid field `{k}`")));
        }
    }
    let kind = if v.get("categories").is_some() {
        let c = strings(v, "categories")?;
        if fields.len() != 2 || c.is_empty() || c.iter().collect::<BTreeSet<_>>().len() != c.len() {
            return Err(invalid(format!(
                "categorical axis `{n}` needs distinct labels and no other fields"
            )));
        }
        Axis::Categories(c)
    } else if let Some(value) = v.get("value") {
        if usage != Usage::Domain || fields.len() != 2 {
            return Err(invalid(format!(
                "fixed axis `{n}` belongs only in a domain"
            )));
        }
        Axis::Fixed(number(value)?)
    } else {
        let mut lo = v.get("min").map(number).transpose()?;
        let mut hi = v.get("max").map(number).transpose()?;
        let mut bins = None;
        let mut edges = Vec::new();
        if let Some(count) = v.get("nbins") {
            bins = Some(
                count
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|n| *n > 0)
                    .ok_or_else(|| invalid(format!("invalid nbins on axis `{n}`")))?,
            );
            if lo.is_none() || hi.is_none() {
                return Err(invalid(format!("binned axis `{n}` needs min and max")));
            }
        }
        if v.get("edges").is_some() {
            if bins.is_some() || lo.is_some() || hi.is_some() {
                return Err(invalid(format!(
                    "edges on axis `{n}` exclude nbins, min and max"
                )));
            }
            edges = array(v, "edges")?
                .iter()
                .map(number)
                .collect::<Result<_>>()?;
            if edges.len() < 2 || edges.windows(2).any(|p| p[0] >= p[1]) {
                return Err(invalid(format!(
                    "axis `{n}` needs strictly increasing edges"
                )));
            }
            lo = edges.first().copied();
            hi = edges.last().copied();
            bins = Some(edges.len() - 1);
        }
        if lo.zip(hi).is_some_and(|(lo, hi)| lo >= hi)
            || (usage == Usage::Bins && bins.is_none())
            || (usage == Usage::Events && bins.is_some())
        {
            return Err(invalid(format!("invalid range or binning for axis `{n}`")));
        }
        Axis::Continuous {
            lo,
            hi,
            bins,
            edges,
        }
    };
    Ok((n.to_owned(), kind))
}

pub(super) fn axes(object: &Value, usage: Usage) -> Result<Axes> {
    let axes: Axes = array(object, "axes")?
        .iter()
        .map(|v| parse_axis(v, usage))
        .collect::<Result<_>>()?;
    let unique: BTreeSet<_> = axes.iter().map(|(n, _)| n).collect();
    if unique.len() != axes.len() {
        return Err(invalid("duplicate axis name"));
    }
    Ok(axes)
}

pub(super) fn count(axes: &Axes) -> Result<usize> {
    if axes.is_empty() {
        return Err(invalid("binning needs at least one axis"));
    }
    axes.iter().try_fold(1usize, |n, (_, a)| {
        n.checked_mul(a.bins().ok_or_else(|| invalid("missing binning"))?)
            .ok_or_else(|| invalid("bin count overflow"))
    })
}
pub(super) fn bin_count(object: &Value) -> Result<usize> {
    count(&axes(object, Usage::Bins)?)
}
