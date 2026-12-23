//! Interpolate scalar normalization effects together without changing products.

use std::collections::{BTreeMap, BTreeSet};

use flatppl_core::width_classes::{class_width, width_classes};
use flatppl_core::{NodeId, Symbol};

use crate::histfactory::{INTERP_NORMSYS_DEFAULT, Multiplier};
use flatppl_convert::Builder;

pub(crate) const PRODUCT_THRESHOLD: usize = 96;

#[derive(Clone, Copy)]
pub(crate) struct Interpolation {
    pub function: &'static str,
    pub lo: f64,
    pub hi: f64,
    pub param: Symbol,
}

type Key = (&'static str, Symbol, u64, u64);

impl Interpolation {
    fn key(self) -> Key {
        (
            self.function,
            self.param,
            self.lo.to_bits(),
            self.hi.to_bits(),
        )
    }

    fn inputs(self, b: &mut Builder) -> [NodeId; 3] {
        let alpha = crate::alphas::param_ref(b, self.param);
        [b.lit_real(self.lo), b.lit_real(self.hi), alpha]
    }
}

/// One lane tensor and the positions of its rows.
struct Layout {
    lanes: Vec<Interpolation>,
    rows: usize,
    /// (first lane, width, rows) per class, rows in decreasing length.
    classes: Vec<(usize, usize, Vec<usize>)>,
}

/// Module-local reuse keeps shared nuisances out of repeated tensor lanes.
#[derive(Default)]
pub(crate) struct Factors {
    values: BTreeMap<Key, NodeId>,
    /// Interpolation behind each batched factor.
    batched: BTreeMap<NodeId, Interpolation>,
    /// One run-ordered lane tensor per interpolation function, for the whole model.
    lanes: BTreeMap<&'static str, Lanes>,
}

/// Rows of each width form one contiguous block, padded with unit lanes.
#[derive(Default)]
struct Lanes {
    /// Bindings of the lanes and the row products.
    names: Option<[String; 2]>,
    rows: Vec<Vec<Interpolation>>,
    index: BTreeMap<Vec<Key>, usize>,
}

impl Lanes {
    fn layout(&self) -> Layout {
        let mut order: Vec<usize> = (0..self.rows.len()).collect();
        order.sort_by_key(|&row| std::cmp::Reverse(self.rows[row].len()));
        let lengths: Vec<_> = order.iter().map(|&row| self.rows[row].len()).collect();
        let mut lanes = Vec::new();
        let mut classes = Vec::new();
        let mut start = 0;
        for end in width_classes(&lengths) {
            let members = &order[start..end];
            let width = class_width(self.rows[members[0]].len(), members.len());
            classes.push((lanes.len(), width, members.to_vec()));
            for &member in members {
                let row = &self.rows[member];
                lanes.extend(row);
                // The row's own parameter keeps alpha one input gather; a
                // literal lane would split it into one concatenate per lane.
                let unit = Interpolation {
                    lo: 1.0,
                    hi: 1.0,
                    ..row[0]
                };
                lanes.extend(std::iter::repeat_n(unit, width - row.len()));
            }
            start = end;
        }
        Layout {
            lanes,
            rows: self.rows.len(),
            classes,
        }
    }
}

impl Factors {
    /// Preserve occurrence and product order; batch only new distinct factors.
    pub(crate) fn multipliers(
        &mut self,
        b: &mut Builder,
        samples: Vec<Vec<Multiplier>>,
        pyhf_helpers: Option<&str>,
    ) -> Vec<Vec<NodeId>> {
        let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
        let mut pending = BTreeSet::new();
        for factor in samples.iter().flatten() {
            if let Multiplier::Interpolated(interpolation) = factor {
                let key = interpolation.key();
                if !self.values.contains_key(&key) && pending.insert(key) {
                    groups
                        .entry(interpolation.function)
                        .or_default()
                        .push(*interpolation);
                }
            }
        }

        let one = b.lit_real(1.0);
        for (function, rows) in groups {
            let helper = pyhf_helpers.filter(|_| function == INTERP_NORMSYS_DEFAULT);
            // A lone factor of its kind stays a scalar call. Batched factors are
            // scalar calls too, which `gathered_products` replaces by lanes of
            // the model-wide tensor.
            let batch = rows.len() > 1;
            for row in rows {
                let [lo, hi, alpha] = row.inputs(b);
                let factor = match helper {
                    Some(alias) => b.module_user_call(alias, "normsys_factor", &[lo, hi, alpha]),
                    None => b.module_user_call("hepphys", function, &[lo, one, hi, alpha]),
                };
                self.values.insert(row.key(), factor);
                if batch {
                    self.batched.insert(factor, row);
                }
            }
        }

        samples
            .into_iter()
            .map(|factors| {
                factors
                    .into_iter()
                    .map(|factor| match factor {
                        Multiplier::Value(value) => value,
                        Multiplier::Interpolated(interpolation) => {
                            self.values[&interpolation.key()]
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Replace the batched factors of each scalar run by one product row of a
    /// model-wide lane tensor.
    ///
    /// Per-channel vectors with gathered rows emit one gather per row, and the
    /// reverse pass one scatter per row, each its own GPU kernel. Here every run
    /// owns a contiguous row of interpolated lanes. The model shares one
    /// interpolation and each width class shares one `prod`. A unit lane is
    /// `normsys(1, 1, alpha) = 1` for every alpha, the identity of `prod`
    /// (§07), and a repeated factor repeats its lane. The product takes the
    /// place of the run's first batched factor, and the other factors keep
    /// their order around it.
    pub(crate) fn gathered_products(
        &mut self,
        b: &mut Builder,
        runs: impl IntoIterator<Item = Vec<NodeId>>,
    ) -> BTreeMap<Vec<NodeId>, Vec<NodeId>> {
        let runs: BTreeSet<Vec<NodeId>> = runs.into_iter().collect();
        runs.into_iter()
            .map(|run| {
                let mut rows = BTreeMap::<_, Vec<_>>::new();
                for factor in run.iter().filter_map(|f| self.batched.get(f)) {
                    rows.entry(factor.function).or_default().push(*factor);
                }
                let mut reduced = Vec::new();
                for &factor in &run {
                    if let Some(interp) = self.batched.get(&factor) {
                        if let Some(row) = rows.remove(interp.function) {
                            reduced.push(self.row(b, row));
                        }
                    } else {
                        reduced.push(factor);
                    }
                }
                (run, reduced)
            })
            .collect()
    }

    fn row(&mut self, b: &mut Builder, row: Vec<Interpolation>) -> NodeId {
        let lanes = self.lanes.entry(row[0].function).or_default();
        let [_, products_name] = lanes
            .names
            .get_or_insert_with(|| {
                ["lanes", "products"]
                    .map(|part| b.alloc_name(&format!("normsys_{}_{part}", row[0].function)))
            })
            .clone();
        let key: Vec<_> = row.iter().map(|r| r.key()).collect();
        let next = lanes.rows.len();
        let index = *lanes.index.entry(key).or_insert(next);
        if index == next {
            lanes.rows.push(row);
        }
        let values = b.self_ref(&products_name);
        let index = b.lit_int(index as i64 + 1);
        b.call("get", &[values, index])
    }

    /// Bind the lane tensors once every channel has requested its rows.
    pub(crate) fn finish(&self, b: &mut Builder, pyhf_helpers: Option<&str>) {
        let tensors: Vec<_> = self
            .lanes
            .iter()
            .filter_map(|(&function, lanes)| Some((function, lanes, lanes.names.as_ref()?)))
            .map(|(function, lanes, names)| (function, names, lanes.layout()))
            .collect();
        let params: Vec<_> = tensors
            .iter()
            .map(|(_, _, layout)| layout.lanes.iter().map(|lane| lane.param).collect())
            .collect();
        let alphas = crate::alphas::gathered(b, "normsys", &params);
        for ((function, names, layout), alpha) in tensors.into_iter().zip(alphas) {
            let [lanes_name, products_name] = names;
            let [lo, hi] = [
                |lane: &Interpolation| lane.lo,
                |lane: &Interpolation| lane.hi,
            ]
            .map(|value| {
                let values: Vec<_> = layout
                    .lanes
                    .iter()
                    .map(|lane| b.lit_real(value(lane)))
                    .collect();
                b.array(&values)
            });
            let factors = match pyhf_helpers.filter(|_| function == INTERP_NORMSYS_DEFAULT) {
                Some(alias) => {
                    let head = b.module_call(alias, "normsys_factor");
                    b.call("broadcast", &[head, lo, hi, alpha])
                }
                None => {
                    let head = b.module_call("hepphys", function);
                    let one = b.lit_real(1.0);
                    b.call("broadcast", &[head, lo, one, hi, alpha])
                }
            };
            b.bind_doc(
                lanes_name,
                factors,
                &["Normalization factors, one padded row per modifier run."],
            );
            let mut places = vec![None; layout.rows];
            for (first, width, members) in layout.classes {
                // One slice per class. Gathering each row separately would
                // scatter into the entire lane vector once per row in reverse.
                let values = b.self_ref(lanes_name);
                let count = members.len() * width;
                let block = if count == layout.lanes.len() {
                    values
                } else {
                    let indices: Vec<_> = (first + 1..=first + count)
                        .map(|i| b.lit_int(i as i64))
                        .collect();
                    let indices = b.array(&indices);
                    b.call("get", &[values, indices])
                };
                let shape = [members.len(), width].map(|n| b.lit_int(n as i64));
                let order = [1, 2].map(|i| b.lit_int(i));
                let shape = b.array(&shape);
                let order = b.array(&order);
                let rows = b.call("array", &[block, shape, order]);
                let products = b.row_products(rows);
                let class = b.bind_unique_doc(
                    &format!("{products_name}_{width}"),
                    products,
                    "Products of normalization factor rows of one width class.",
                );
                for (k, &member) in members.iter().enumerate() {
                    places[member] = Some((class.clone(), k));
                }
            }
            let products: Vec<_> = places
                .into_iter()
                .map(|place| {
                    let (class, k) = place.expect("every row has a class");
                    let values = b.self_ref(&class);
                    let index = b.lit_int(k as i64 + 1);
                    b.call("get", &[values, index])
                })
                .collect();
            let products = b.array(&products);
            b.bind_doc(
                products_name,
                products,
                &["Products of normalization factor rows, one per modifier run."],
            );
        }
    }
}

/// Reduce equal-length scalar runs together, retaining factor order and uses.
/// Small or unpaired runs keep the caller's original multiplication chain.
pub(crate) fn products(
    b: &mut Builder,
    channel: &str,
    runs: impl IntoIterator<Item = Vec<NodeId>>,
) -> BTreeMap<Vec<NodeId>, NodeId> {
    let mut groups: BTreeMap<usize, BTreeSet<Vec<NodeId>>> = BTreeMap::new();
    for run in runs
        .into_iter()
        .filter(|run| run.len() >= PRODUCT_THRESHOLD)
    {
        groups.entry(run.len()).or_default().insert(run);
    }
    let mut products = BTreeMap::new();
    for (length, rows) in groups {
        if rows.len() < 2 {
            continue;
        }
        let arrays: Vec<_> = rows.iter().map(|row| b.array(row)).collect();
        let arrays = b.array(&arrays);
        let matrix = b.call("rowstack", &[arrays]);
        let values = b.row_products(matrix);
        let name = b.bind_unique_doc(
            &format!("{channel}_scalar_products_{length}"),
            values,
            "Products of equal-length scalar modifier runs.",
        );
        let values = b.self_ref(&name);
        for (index, row) in rows.into_iter().enumerate() {
            let index = b.lit_int(index as i64 + 1);
            products.insert(row, b.call("get", &[values, index]));
        }
    }
    products
}
