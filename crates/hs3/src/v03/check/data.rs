//! Additional row and axis diagnostics for malformed data sets.
use super::{Check, Slot, identifier};
use crate::v03::{
    axes::{self, Axis, Usage},
    data::Dataset,
};
use serde_json::Value;
use std::collections::BTreeSet;

impl<'a> Check<'a> {
    pub(super) fn axes(&mut self, p: &str, v: &'a Value, usage: Usage) {
        if let Some(list) = v["axes"].as_array() {
            let mut seen = BTreeSet::new();
            for (i, axis) in list.iter().enumerate() {
                let ap = format!("{p}/axes/{i}");
                if let Some((n, a)) = self.result(&ap, axes::parse_axis(axis, usage)) {
                    if !seen.insert(n.clone()) {
                        self.error(&format!("{ap}/name"), format!("duplicate axis `{n}`"));
                    }
                    if !matches!(a, Axis::Categories(_)) && !identifier(&n) {
                        self.error(&format!("{ap}/name"), "invalid variable identifier");
                    }
                }
            }
        } else {
            self.error(&format!("{p}/axes"), "expected an array of axes");
        }
    }

    pub(super) fn dataset(&mut self, p: &str, v: &'a Value) {
        let ty = v["type"].as_str().unwrap_or("");
        let fields: &[&str] = match ty {
            "point" => &["value", "axes", "uncertainty"],
            "unbinned" => &["entries", "axes", "weights", "entries_uncertainties"],
            "binned" => &["contents", "axes", "uncertainty"],
            "combined" => &["columns", "components"],
            _ => &[],
        };
        self.known(p, v, |k| {
            matches!(k, "type" | "name") || fields.contains(&k)
        });
        if ty == "binned"
            && let Some(u) = v.get("uncertainty")
        {
            self.keys(
                &format!("{p}/uncertainty"),
                u,
                &["type", "sigma", "correlation"],
            );
        }
        if ty == "combined" {
            self.selections(p, v, "dataset", Slot::Data);
        }
        let Err(error) = Dataset::parse(v) else {
            return;
        };
        // Conversion can stop at the first malformed datum. In check mode,
        // report independent bad columns, rows and weights at their locations.
        let before = self.diagnostics.len();
        match ty {
            "point" => {
                self.field(p, v, "value", Slot::Number);
                if v.get("axes").is_some() {
                    self.axes(p, v, Usage::Events);
                }
            }
            "unbinned" => {
                self.axes(p, v, Usage::Events);
                if let Some(rows) = v["entries"].as_array() {
                    let parsed = axes::axes(v, Usage::Events).ok();
                    for (i, row) in rows.iter().enumerate() {
                        let rp = format!("{p}/entries/{i}");
                        match (row.as_array(), parsed.as_ref()) {
                            (None, _) => self.error(&rp, "expected coordinates"),
                            (Some(r), Some(a)) if r.len() != a.len() => {
                                self.error(&rp, "row length must equal number of axes")
                            }
                            (Some(r), Some(a)) => {
                                for (j, (value, (_, axis))) in r.iter().zip(a).enumerate() {
                                    if !axis.accepts(value) {
                                        self.error(
                                            &format!("{rp}/{j}"),
                                            "invalid coordinate for axis",
                                        );
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some(weights) = v.get("weights") {
                        match weights.as_array() {
                            None => {
                                self.error(&format!("{p}/weights"), "expected an array of weights")
                            }
                            Some(w) => {
                                if w.len() != rows.len() {
                                    self.error(
                                        &format!("{p}/weights"),
                                        "one weight is required per row",
                                    );
                                }
                                for (i, val) in w.iter().enumerate() {
                                    self.node(&format!("{p}/weights/{i}"), val, Slot::Number);
                                }
                            }
                        }
                    }
                } else {
                    self.error(&format!("{p}/entries"), "expected an array of rows");
                }
            }
            "binned" => {
                self.axes(p, v, Usage::Bins);
                if let Some(contents) = v["contents"].as_array() {
                    if axes::bin_count(v).is_ok_and(|n| n != contents.len()) {
                        self.error(
                            &format!("{p}/contents"),
                            "wrong number of flattened bin contents",
                        );
                    }
                    for (i, x) in contents.iter().enumerate() {
                        self.node(&format!("{p}/contents/{i}"), x, Slot::Number);
                    }
                } else {
                    self.error(
                        &format!("{p}/contents"),
                        "expected an array of bin contents",
                    );
                }
            }
            "combined" => {}
            _ => self.error(&format!("{p}/type"), "unknown dataset type"),
        }
        if before == self.diagnostics.len() {
            self.error(p, error.to_string());
        }
    }
}
