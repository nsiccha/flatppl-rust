//! A target already orders its roots. A model orders its terminals using
//! their structure, refining equal labels with both uses and operands.
use crate::cbor::{self, Bytes};
use std::collections::BTreeMap;

#[derive(Default)]
pub(crate) struct Row {
    pub header: Bytes,
    pub children: Vec<usize>,
    pub port: Option<(String, String)>,
    pub field: Option<String>,
}

pub struct Encoding {
    pub bytes: Bytes,
    /// The importer and source of each input in traversal order. The host
    /// uses these to read data, never as part of the graph identity.
    pub ports: Vec<Port>,
}

pub struct Port {
    pub importer: String,
    pub source: String,
    pub columns: Vec<String>,
}

impl Encoding {
    pub fn digest(&self) -> String {
        digest_bytes(&self.bytes)
    }
}
pub fn digest_bytes(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    use std::fmt::Write;
    let mut result = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        write!(&mut result, "{b:02x}").unwrap();
    }
    result
}

fn encode(rows: &[Row], roots: &[usize], kind: &str) -> Encoding {
    let mut order = Vec::new();
    let mut indices = vec![usize::MAX; rows.len()];
    let mut stack: Vec<_> = roots.iter().copied().rev().collect();
    while let Some(node) = stack.pop() {
        if indices[node] != usize::MAX {
            continue;
        }
        indices[node] = order.len();
        order.push(node);
        stack.extend(rows[node].children.iter().rev());
    }
    let mut bytes = Bytes::new();
    cbor::array(&mut bytes, 6);
    cbor::text(&mut bytes, "flatppl-graph");
    cbor::index(&mut bytes, 1);
    cbor::text(&mut bytes, "0.1");
    cbor::text(&mut bytes, kind);
    cbor::array(&mut bytes, roots.len());
    for &root in roots {
        cbor::index(&mut bytes, indices[root]);
    }
    cbor::array(&mut bytes, order.len());
    let mut ports = Vec::new();
    let mut selections: BTreeMap<usize, Option<Vec<String>>> = BTreeMap::new();
    for &i in &order {
        for (slot, &child) in rows[i].children.iter().enumerate() {
            if rows[child].port.is_none() {
                continue;
            }
            let entry = selections.entry(child).or_insert_with(|| Some(Vec::new()));
            if let (0, Some(name)) = (slot, &rows[i].field) {
                if let Some(fields) = entry {
                    fields.push(name.clone());
                }
            } else {
                *entry = None;
            }
        }
    }
    for i in order {
        let row = &rows[i];
        bytes.extend(&row.header);
        for &child in &row.children {
            cbor::index(&mut bytes, indices[child]);
        }
        if let Some(port) = &row.port {
            let mut columns = selections.remove(&i).flatten().unwrap_or_default();
            if roots.contains(&i) {
                columns.clear();
            }
            columns.sort();
            columns.dedup();
            ports.push(Port {
                importer: port.0.clone(),
                source: port.1.clone(),
                columns,
            });
        }
    }
    Encoding { bytes, ports }
}

pub fn target(rows: &[Row], roots: &[usize]) -> Encoding {
    encode(rows, roots, "target")
}

fn classes<T: Ord>(keys: Vec<T>) -> Vec<usize> {
    let mut ranks: BTreeMap<_, usize> = keys.iter().map(|k| (k, 0)).collect();
    for (i, rank) in ranks.values_mut().enumerate() {
        *rank = i;
    }
    keys.iter().map(|k| ranks[k]).collect()
}

pub fn model(rows: &[Row]) -> Result<Encoding, String> {
    let mut uses = vec![Vec::new(); rows.len()];
    for (i, row) in rows.iter().enumerate() {
        for (slot, &child) in row.children.iter().enumerate() {
            uses[child].push((i, slot));
        }
    }
    let mut roots: Vec<_> = (0..rows.len()).filter(|&i| uses[i].is_empty()).collect();
    if roots.len() <= 1 {
        return Ok(encode(rows, &roots, "model"));
    }
    let mut colors = classes(rows.iter().map(|r| &r.header).collect());
    loop {
        let next = classes(
            rows.iter()
                .enumerate()
                .map(|(i, row)| {
                    let inputs: Vec<_> = row.children.iter().map(|&j| colors[j]).collect();
                    let mut parents: Vec<_> =
                        uses[i].iter().map(|&(j, s)| (colors[j], s)).collect();
                    parents.sort_unstable();
                    (colors[i], inputs, parents)
                })
                .collect(),
        );
        if next == colors {
            break;
        }
        colors = next;
    }
    roots.sort_by_key(|&i| colors[i]);
    // Distinct roots with identical children are interchangeable. Compare
    // complete traversals for the remaining interacting ties.
    let mut ties = Vec::new();
    let mut i = 0;
    while i < roots.len() {
        let end = i + roots[i..].partition_point(|&j| colors[j] == colors[roots[i]]);
        if end > i + 1
            && roots[i + 1..end]
                .iter()
                .any(|&j| rows[j].children != rows[roots[i]].children)
        {
            ties.extend((i..end - 1).map(|pos| (pos, end)));
        }
        i = end;
    }
    let mut best = encode(rows, &roots, "model");
    let mut choices = vec![0; ties.len()];
    // Never return an order-dependent answer for a graph too symmetric to
    // resolve in an interactive reader. Ordered targets remain available.
    let mut remaining = 1_000_000 / rows.len().max(1);
    loop {
        let mut advanced = false;
        for (k, &(i, end)) in ties.iter().enumerate().rev() {
            roots.swap(i, i + choices[k]);
            choices[k] += 1;
            if i + choices[k] < end {
                roots.swap(i, i + choices[k]);
                advanced = true;
                break;
            }
            choices[k] = 0;
        }
        if !advanced {
            break;
        }
        remaining = remaining
            .checked_sub(1)
            .ok_or("ambiguous model root order")?;
        let trial = encode(rows, &roots, "model");
        if trial.bytes < best.bytes {
            best = trial;
        }
    }
    Ok(best)
}
