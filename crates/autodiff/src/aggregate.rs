//! Local scalar differentiation inside finite indexed reductions.

use flatppl_core::BuiltinId;
use flatppl_core::ConstRef;
use flatppl_core::graph;
use flatppl_core::{Call, CallHead, Dim, Inputs, Ref, RefNs};

use crate::contract::{aggregate, axis_name, checked_axes, indexed};
use crate::{
    Emitter, Error, HashMap, HashSet, Key, Module, Node, NodeId, Plan, Step, Symbol,
    forward_values, real, rules::Rules, tensor,
};

// Recognize one row reduction over a rectangular real matrix. Treating
// the indexed expression as a scalar would lose its free column axis.
pub(super) fn row_maximum(module: &Module, args: &[NodeId]) -> Option<NodeId> {
    let [reducer, output, body] = *args else {
        return None;
    };
    if module.const_ref(reducer) != Some(ConstRef::Builtin(BuiltinId::Maximum)) {
        return None;
    }
    let [output] = *graph::expect_call(module, output, BuiltinId::Vector)?.args else {
        return None;
    };
    let element = graph::expect_call(module, body, BuiltinId::Get)?;
    let [matrix, row, column] = *element.args else {
        return None;
    };
    let row = axis_name(module, row)?;
    let column = axis_name(module, column)?;
    let [_, _] = tensor::real_shape(module, matrix)? else {
        return None;
    };
    (element.named.is_empty() && row != column && Some(row) == axis_name(module, output))
        .then_some(matrix)
}

pub(super) struct Scope<'a> {
    pub(super) plan: Plan<'a>,
    root: Key,
    reduction: NodeId,
    count: u64,
    product: Option<Product>,
    output_axes: Vec<NodeId>,
    sites: Vec<Site>,
}

struct Site {
    local: NodeId,
    primal: NodeId,
    axes: Vec<NodeId>,
}

struct Product {
    axis: NodeId,
    extent: u32,
    retained_shape: Vec<u32>,
    body: NodeId,
}

pub(super) fn visit<'a>(
    outer: &mut Plan<'a>,
    node: NodeId,
    args: &[NodeId],
    depth: usize,
) -> Result<Option<bool>, Error> {
    let Some(Aggregate {
        reduction,
        axes: output_axes,
        body,
        sites,
        count,
        product,
        empty,
    }) = read(outer.module, args)
    else {
        return Ok(None);
    };
    if empty {
        return Ok(Some(false));
    }
    let mut plan = Plan::new(outer.module, outer.query, outer.expansions);
    let root = outer.query.key(outer.module, body)?;
    let mut inputs = Vec::with_capacity(sites.len());
    let mut targets = Vec::with_capacity(sites.len());
    let mut active = false;
    let mut captures = Vec::with_capacity(sites.len());
    for site in sites {
        let local = outer.query.key(outer.module, site.local)?;
        if plan.activity.contains_key(&local) {
            continue;
        }
        let target = outer.query.key(outer.module, site.primal)?;
        let depends = tensor::real_shape(outer.module, site.primal).is_some()
            && outer.visit(target, depth + 1)?;
        plan.activity.insert(local, depends);
        active |= depends;
        targets.push(depends.then_some(target));
        inputs.push(site.primal);
        captures.push(site);
    }
    if active {
        plan.visit(root, depth + 1)?;
        outer.aggregates.insert(
            node,
            Scope {
                plan,
                root,
                reduction,
                count,
                product,
                output_axes,
                sites: captures,
            },
        );
        outer.steps.push(Step {
            node,
            operator: None,
            law: None,
            op: "scoped aggregate",
            args: inputs,
            targets,
            broadcast: false,
        });
    }
    Ok(Some(active))
}

impl<'a> Scope<'a> {
    pub(super) fn pullback(
        &self,
        emitter: &mut Emitter,
        rules: &Rules<'a>,
        slot: usize,
        bar: NodeId,
    ) -> Result<NodeId, Error> {
        let site = &self.sites[slot];
        let local = self.plan.query.key(self.plan.module, site.local)?;
        let one = real(&mut emitter.module, 1.0);
        let seed = HashMap::from([(local, one)]);
        let Some(partial) = self.differentiate(emitter, rules, seed)? else {
            return emitter.zero_like(site.primal);
        };
        let partial = self.weighted(emitter, partial);
        let m = &mut emitter.module;
        let bar = indexed(m, bar, &self.output_axes);
        let derivative = graph::call(m, BuiltinId::Mul, &[bar, partial]);
        let anchor = self.anchor_axes(emitter, derivative)?;
        let m = &mut emitter.module;
        let sum = m.intern("sum");
        let sum = m.alloc(Node::Const(sum));
        let numerator = aggregate(m, sum, &site.axes, anchor);
        if self.count == 1 {
            Ok(numerator)
        } else {
            let count = real(m, self.count as f64);
            Ok(tensor::broadcast(m, BuiltinId::Divide, &[numerator, count]))
        }
    }

    pub(super) fn pushforward(
        &self,
        emitter: &mut Emitter,
        rules: &Rules<'a>,
        step: &Step<'_>,
        tangents: &HashMap<Key, NodeId>,
    ) -> Result<NodeId, Error> {
        let mut seed = HashMap::new();
        for (site, &arg) in self.sites.iter().zip(&step.targets) {
            if let Some(&tangent) = arg.and_then(|key| tangents.get(&key)) {
                let local = self.plan.query.key(self.plan.module, site.local)?;
                let value = indexed(&mut emitter.module, tangent, &site.axes);
                seed.insert(local, value);
            }
        }
        let Some(tangent) = self.differentiate(emitter, rules, seed)? else {
            return emitter.zero_like(step.node);
        };
        let tangent = self.weighted(emitter, tangent);
        let tangent = self.anchor_axes(emitter, tangent)?;
        let m = &mut emitter.module;
        let reduction = if self.product.is_some() {
            let sum = m.intern("sum");
            m.alloc(Node::Const(sum))
        } else {
            self.reduction
        };
        Ok(aggregate(m, reduction, &self.output_axes, tangent))
    }

    fn weighted(&self, emitter: &mut Emitter, local: NodeId) -> NodeId {
        let Some(product) = &self.product else {
            return local;
        };
        if product.extent == 1 {
            return local;
        }
        let weight = product.exclusive_cell(emitter, &self.output_axes);
        graph::call(&mut emitter.module, BuiltinId::Mul, &[local, weight])
    }

    fn differentiate(
        &self,
        emitter: &mut Emitter,
        rules: &Rules<'a>,
        seed: HashMap<Key, NodeId>,
    ) -> Result<Option<NodeId>, Error> {
        // A binding containing a scoped index cannot be hoisted.
        let inline = std::mem::replace(&mut emitter.inline, true);
        let tangents = forward_values(emitter, &self.plan, rules, seed);
        emitter.inline = inline;
        Ok(tangents?.remove(&self.root))
    }

    fn anchor_axes(&self, emitter: &mut Emitter, mut body: NodeId) -> Result<NodeId, Error> {
        let mut used = axis_names(&emitter.module, body);
        for site in &self.sites {
            let mut added = false;
            for &axis in &site.axes {
                let name = axis_name(&emitter.module, axis).expect("validated axis");
                added |= used.insert(name);
            }
            if added {
                // The local derivative can remove an axis present in the primal.
                // Carry its extent so the same finite sum counts every cell.
                let one = real(&mut emitter.module, 1.0);
                let shape =
                    tensor::numeric_shape(self.plan.module, site.primal).ok_or_else(|| {
                        Error::new(Some(site.primal), "aggregate needs a fixed extent")
                    })?;
                let size = tensor::shape_arg(emitter, site.primal, shape)
                    .ok_or_else(|| Error::new(Some(site.primal), "missing aggregate axis size"))?;
                let m = &mut emitter.module;
                let ones = graph::call(m, BuiltinId::Fill, &[one, size]);
                let cell = indexed(m, ones, &site.axes);
                body = graph::call(m, BuiltinId::Mul, &[body, cell]);
            }
        }
        Ok(body)
    }
}

struct Aggregate {
    reduction: NodeId,
    axes: Vec<NodeId>,
    body: NodeId,
    sites: Vec<Site>,
    count: u64,
    product: Option<Product>,
    empty: bool,
}

/// Whether a closed scalar reads a whole real array. Only scalar references and
/// indexed cells are traced through the body, so the scalar itself is the capture.
fn reads_whole_array(module: &Module, root: NodeId) -> bool {
    let mut found = false;
    let mut pending = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        match module.node(node) {
            Node::Axis(_) => return false,
            Node::Ref(_) => {
                found |= module.type_of(node).is_some_and(|ty| {
                    !crate::record::is_passive(ty) && tensor::real_shape_of(ty) != Some(&[])
                });
            }
            _ => pending.extend(module.node(node).children()),
        }
    }
    found
}

fn read(module: &Module, args: &[NodeId]) -> Option<Aggregate> {
    let [reduction, axes, body] = *args else {
        return None;
    };
    let Node::Const(reducer) = module.node(reduction) else {
        return None;
    };
    let reducer = module.resolve(*reducer);
    if !matches!(reducer, "sum" | "mean" | "prod") {
        return None;
    }
    let axes = graph::expect_call(module, axes, BuiltinId::Vector)?
        .args
        .to_vec();
    checked_axes(module, &axes)?;
    let mut extents = HashMap::new();
    let mut sites = Vec::new();
    let mut pending = vec![body];
    let mut seen = HashSet::new();
    while let Some(node) = pending.pop() {
        if !seen.insert(node) {
            continue;
        }
        let get = graph::expect_call(module, node, BuiltinId::Get)
            .or_else(|| graph::expect_call(module, node, BuiltinId::Get0));
        if let Some(get) = get
            && let [primal, selectors @ ..] = get.args.as_ref()
            && selectors
                .iter()
                .any(|&s| matches!(module.node(s), Node::Axis(_)))
        {
            checked_axes(module, selectors)?;
            let shape = tensor::numeric_shape(module, *primal)?;
            if shape.len() != selectors.len() {
                return None;
            }
            for (&axis, &dim) in selectors.iter().zip(shape) {
                let name = axis_name(module, axis)?;
                if extents.insert(name, dim).is_some_and(|old| old != dim) {
                    return None;
                }
            }
            // Passive integer cells can be the only source of an axis extent.
            sites.push(Site {
                local: node,
                primal: *primal,
                axes: selectors.to_vec(),
            });
        } else if tensor::real_shape(module, node) == Some(&[])
            && (matches!(module.node(node), Node::Ref(_)) || reads_whole_array(module, node))
        {
            sites.push(Site {
                local: node,
                primal: node,
                axes: Vec::new(),
            });
        } else {
            if [BuiltinId::Aggregate, BuiltinId::Metricsum]
                .iter()
                .any(|&head| graph::expect_call(module, node, head).is_some())
            {
                return None;
            }
            pending.extend(module.node(node).children());
        }
    }
    if extents.is_empty()
        || !axes
            .iter()
            .all(|&axis| axis_name(module, axis).is_some_and(|name| extents.contains_key(&name)))
    {
        return None;
    }
    let empty = extents.values().any(|dim| *dim == Dim::Static(0));
    let product = if reducer == "prod" && !empty {
        if extents.len() != axes.len() + 1 {
            return None;
        }
        let retained: HashSet<_> = axes
            .iter()
            .filter_map(|&axis| axis_name(module, axis))
            .collect();
        let axis = sites
            .iter()
            .flat_map(|site| site.axes.iter().copied())
            .find(|&axis| axis_name(module, axis).is_some_and(|name| !retained.contains(&name)))?;
        let Dim::Static(extent) = extents[&axis_name(module, axis)?] else {
            return None;
        };
        if extent == 0 {
            return None;
        }
        let retained_shape = axes
            .iter()
            .map(|&axis| match extents[&axis_name(module, axis)?] {
                Dim::Static(size) => Some(size),
                Dim::Dynamic => None,
            })
            .collect::<Option<_>>()?;
        Some(Product {
            axis,
            extent,
            retained_shape,
            body,
        })
    } else {
        None
    };
    let count = if reducer == "mean" {
        for &axis in &axes {
            extents.remove(&axis_name(module, axis)?);
        }
        extents.values().try_fold(1u64, |count, dim| match dim {
            flatppl_core::Dim::Static(size) => count.checked_mul(u64::from(*size)),
            flatppl_core::Dim::Dynamic => None,
        })?
    } else {
        1
    };
    if count == 0 {
        return None;
    }
    Some(Aggregate {
        reduction,
        axes,
        body,
        sites,
        count,
        product,
        empty,
    })
}

impl Product {
    fn exclusive_cell(&self, emitter: &mut Emitter, output_axes: &[NodeId]) -> NodeId {
        let axes: Vec<_> = std::iter::once(self.axis)
            .chain(output_axes.iter().copied())
            .collect();
        // The two scans run over the omitted axis. Their carries contain
        // whole retained slices, including a leading singleton block axis.
        let m = &mut emitter.module;
        let sum = m.intern("sum");
        let sum = m.alloc(Node::Const(sum));
        let cells = aggregate(m, sum, &axes, self.body);
        let one = real(m, 1.0);
        let extent = tensor::int(m, i64::from(self.extent));
        let extent_cells = graph::call(m, BuiltinId::Fill, &[one, extent]);
        let indices = graph::call(m, BuiltinId::Indicesof, &[extent_cells]);
        let integer_one = tensor::int(m, 1);
        let before = tensor::broadcast(m, BuiltinId::Sub, &[indices, integer_one]);
        let reverse = graph::call(m, BuiltinId::Reverse, &[indices]);
        let after = tensor::broadcast(m, BuiltinId::Add, &[reverse, integer_one]);
        let init = if output_axes.is_empty() {
            one
        } else {
            let dims: Vec<_> = std::iter::once(integer_one)
                .chain(
                    self.retained_shape
                        .iter()
                        .map(|&size| tensor::int(m, i64::from(size))),
                )
                .collect();
            let dims = graph::call(m, BuiltinId::Vector, &dims);
            graph::call(m, BuiltinId::Fill, &[one, dims])
        };
        let callback = product_step(m, extent, !output_axes.is_empty());
        let prefix = graph::call(m, BuiltinId::Scan, &[callback, init, before, cells]);
        let suffix = graph::call(m, BuiltinId::Scan, &[callback, init, after, cells]);
        let suffix = graph::call(m, BuiltinId::Reverse, &[suffix]);
        let (prefix, suffix) = if output_axes.is_empty() {
            (prefix, suffix)
        } else {
            let zero = tensor::int(m, 0);
            let rank = tensor::int(m, output_axes.len() as i64);
            let prefix = graph::call(m, BuiltinId::Addaxes, &[prefix, zero, rank]);
            let suffix = graph::call(m, BuiltinId::Addaxes, &[suffix, zero, rank]);
            (
                graph::call(m, BuiltinId::Joinblocks, &[prefix]),
                graph::call(m, BuiltinId::Joinblocks, &[suffix]),
            )
        };
        let weights = tensor::broadcast(m, BuiltinId::Mul, &[prefix, suffix]);
        indexed(m, weights, &axes)
    }
}

fn product_step(module: &mut Module, extent: NodeId, block: bool) -> NodeId {
    let inputs = ["carry", "ordinal", "cells"].map(|label| {
        (
            module.intern(label),
            Ref {
                ns: RefNs::Local,
                name: module.intern(&format!("_ad_product_{label}_")),
            },
        )
    });
    let [carry, ordinal, cells] = inputs.map(|(_, reference)| module.alloc(Node::Ref(reference)));
    let one = tensor::int(module, 1);
    let below = graph::call(module, BuiltinId::Lt, &[ordinal, one]);
    let above = graph::call(module, BuiltinId::Gt, &[ordinal, extent]);
    let skip = graph::call(module, BuiltinId::Lor, &[below, above]);
    let index = graph::call(module, BuiltinId::Ifelse, &[skip, one, ordinal]);
    let value = graph::call(module, BuiltinId::Get, &[cells, index]);
    let unit = real(module, 1.0);
    let value = tensor::broadcast(module, BuiltinId::Ifelse, &[skip, unit, value]);
    let value = if block {
        let zero = tensor::int(module, 0);
        graph::call(module, BuiltinId::Addaxes, &[value, one, zero])
    } else {
        value
    };
    let body = tensor::broadcast(module, BuiltinId::Mul, &[carry, value]);
    let head = flatppl_core::BuiltinId::Functionof;
    module.alloc(Node::Call(Call {
        head: CallHead::Builtin(head),
        args: Box::new([body]),
        named: Box::new([]),
        inputs: Some(Inputs::Spec(Box::new(inputs))),
    }))
}

fn axis_names(module: &Module, body: NodeId) -> HashSet<Symbol> {
    let mut axes = HashSet::new();
    let mut visited = HashSet::new();
    let mut pending = vec![body];
    while let Some(node) = pending.pop() {
        if !visited.insert(node) {
            continue;
        }
        if let Some(axis) = axis_name(module, node) {
            axes.insert(axis);
        } else {
            pending.extend(module.node(node).children());
        }
    }
    axes
}
