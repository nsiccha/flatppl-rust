//! Canonical transports on the active paths of one derivative request.

use std::collections::{HashMap, HashSet};

use flatppl_core::graph;
use flatppl_core::member::members::SpecialFunctions;
use flatppl_core::{
    BuiltinId, Call, CallHead, ConstRef, DistId, Module, NamedArg, NamedKind, Node, NodeId, Scalar,
    Type,
};

use crate::{Boundary, Error, Key};

/// One draw's transport on the differentiated paths.
pub(super) struct Transport {
    /// The draw's value as a function of its parameters and reference.
    pub(super) value: NodeId,
    /// The value held fixed during the product.
    pub(super) reference: NodeId,
    /// Further nodes held fixed during the product.
    pub(super) held: Vec<NodeId>,
    /// For an implicit transport, the draw's own value, which replaces `reference`.
    pub(super) source: Option<NodeId>,
}

/// Keep draw identity in the primal graph; expose its transport only to AD.
/// The caller owns `transports` for the whole graph transformation so repeated
/// requests use the same reference variate for each original draw.
pub(super) fn prepare(
    module: &mut Module,
    roots: &[NodeId],
    boundary: &Boundary,
    derivatives: &HashMap<NodeId, NodeId>,
    transports: &mut HashMap<NodeId, Transport>,
) -> Result<HashMap<NodeId, NodeId>, Error> {
    enum Visit {
        Enter(Key),
        Finish(NodeId, Vec<Key>),
    }

    let selected: HashSet<_> = boundary.wrt.iter().map(|input| input.key).collect();
    if selected.is_empty() {
        return Ok(HashMap::new());
    }
    let mut activity = HashMap::new();
    let mut pending = HashSet::new();
    let mut draws = Vec::new();
    for &root in roots {
        let mut work = vec![Visit::Enter(boundary.key(module, root)?)];
        while let Some(visit) = work.pop() {
            match visit {
                Visit::Enter(key) => {
                    if activity.contains_key(&key) {
                        continue;
                    }
                    if selected.contains(&key) {
                        activity.insert(key, true);
                        continue;
                    }
                    let Key::Node(node) = key else {
                        activity.insert(key, false);
                        continue;
                    };
                    // A discrete draw stays visible, so a law without a transport refuses.
                    if boundary.passive.contains(&node)
                        || (module.type_of(node).is_some_and(crate::record::is_passive)
                            && !reads_draw(module, node))
                    {
                        activity.insert(key, false);
                        continue;
                    }
                    if !pending.insert(key) {
                        return Err(Error::new(Some(node), "cyclic derivative dependency"));
                    }
                    let children = derivatives.get(&node).map_or_else(
                        || value_children(module.node(node)),
                        |&replacement| vec![replacement],
                    );
                    let children = children
                        .iter()
                        .map(|&child| boundary.key(module, child))
                        .collect::<Result<Vec<_>, _>>()?;
                    let continuation = work.len();
                    work.extend(children.iter().rev().copied().map(Visit::Enter));
                    work.insert(continuation, Visit::Finish(node, children));
                }
                Visit::Finish(node, children) => {
                    let key = Key::Node(node);
                    let active = children.iter().any(|child| activity[child]);
                    if active && is_draw(module.node(node)) {
                        draws.push(node);
                    }
                    pending.remove(&key);
                    activity.insert(key, active);
                }
            }
        }
    }

    let mut expansions = HashMap::new();
    for draw in draws {
        let transport = match transports.entry(draw) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let (value, reference) = flatppl_determinizer::pathwise_transport(module, draw)
                    .map_err(|error| Error::new(Some(error.node), error.reason))?;
                let transport = implicit(module, draw, value).unwrap_or(Transport {
                    value,
                    reference,
                    held: Vec::new(),
                    source: None,
                });
                entry.insert(transport)
            }
        }
        .value;
        expansions.insert(draw, transport);
    }
    Ok(expansions)
}

/// Differentiate a quantile transport through its CDF. At a fixed reference
/// `u = F(theta, x)`, the implicit function theorem gives
/// `dx = -dF(theta, x) / f(theta, x)`. The surrogate `x - F(theta, x) / f` has
/// that derivative when `x` and the density `f` are held fixed. The draw keeps
/// its sampled value, which equals the quantile at its own reference variate.
fn implicit(module: &mut Module, draw: NodeId, value: NodeId) -> Option<Transport> {
    let sampled = graph::expect_call(module, draw, BuiltinId::BuiltinSample).is_some();
    let quantile = if sampled {
        *graph::expect_call(module, value, BuiltinId::Tuple)?
            .args
            .first()?
    } else {
        value
    };
    let call = graph::expect_call(module, quantile, BuiltinId::BuiltinFromuniform)?;
    let [kernel, parameters, _] = *call.args else {
        return None;
    };
    let Some(ConstRef::Builtin(BuiltinId::Dist(law))) = module.const_ref(kernel) else {
        return None;
    };
    if !matches!(
        law,
        DistId::Uniform
            | DistId::Laplace
            | DistId::Weibull
            | DistId::Rayleigh
            | DistId::Pareto
            | DistId::Gamma
            | DistId::ChiSquared
            | DistId::InverseGamma
            | DistId::Beta
            | DistId::StudentT
            | DistId::GeneralizedNormal
    ) {
        return None;
    }
    let fields: Vec<_> = graph::expect_call(module, parameters, BuiltinId::Record)?
        .named
        .iter()
        .map(|field| (field.name, field.value))
        .collect();
    let ty = match module.type_of(draw)? {
        Type::Tuple(items) if sampled => items.first()?.clone(),
        ty => ty.clone(),
    };
    let rank = match &ty {
        Type::Scalar(_) => 0,
        Type::Array { shape, .. } => shape.len(),
        _ => return None,
    };
    let source = if sampled {
        let index = module.alloc(Node::Lit(Scalar::Int(0)));
        graph::call(module, BuiltinId::Get0, &[draw, index])
    } else {
        draw
    };
    module.set_type(source, ty.clone());
    let x = graph::call(module, BuiltinId::Fixed, &[source]);
    module.set_type(x, ty);
    let mut ops = Ops {
        module,
        elementwise: rank > 0,
    };
    let field = |name: &str, ops: &Ops<'_>| {
        fields
            .iter()
            .find(|(label, _)| ops.module.resolve(*label) == name)
            .map(|&(_, value)| value)
    };
    let cdf = ops.cdf(law, x, &|name, ops| field(name, ops))?;
    let density = if law == DistId::Uniform {
        let [lo, hi] = interval(ops.module, field("support", &ops)?)?;
        let width = graph::call(ops.module, BuiltinId::Sub, &[hi, lo]);
        let one = ops.real(1.0);
        graph::call(ops.module, BuiltinId::Divide, &[one, width])
    } else {
        let log_density = if rank == 0 {
            graph::call(
                ops.module,
                BuiltinId::BuiltinLogdensityof,
                &[kernel, parameters, x],
            )
        } else {
            let cells = cell_parameters(ops.module, &fields, rank);
            let head = ops.module.intern("builtin_logdensityof");
            let head = ops.module.alloc(Node::Const(head));
            graph::call(ops.module, BuiltinId::Broadcast, &[head, kernel, cells, x])
        };
        ops.op(BuiltinId::Exp, &[log_density])
    };
    let step = ops.op(BuiltinId::Divide, &[cdf, density]);
    let surrogate = ops.op(BuiltinId::Sub, &[x, step]);
    let mut held = vec![density];
    let value = if sampled {
        let index = module.alloc(Node::Lit(Scalar::Int(1)));
        let state = graph::call(module, BuiltinId::Get0, &[draw, index]);
        held.push(state);
        graph::call(module, BuiltinId::Tuple, &[surrogate, state])
    } else {
        surrogate
    };
    Some(Transport {
        value,
        reference: x,
        held,
        source: Some(source),
    })
}

fn interval(module: &Module, set: NodeId) -> Option<[NodeId; 2]> {
    let set = graph::resolve_ref(module, set).0;
    graph::expect_call(module, set, BuiltinId::Interval)?
        .args
        .as_ref()
        .try_into()
        .ok()
}

/// `broadcast(record, name = [value], ...)`: one parameter record for every cell.
fn cell_parameters(
    module: &mut Module,
    fields: &[(flatppl_core::Symbol, NodeId)],
    rank: usize,
) -> NodeId {
    let named: Vec<_> = fields
        .iter()
        .map(|&(name, mut value)| {
            for _ in 0..rank {
                value = graph::call(module, BuiltinId::Vector, &[value]);
            }
            NamedArg {
                kind: NamedKind::Kwarg,
                name,
                value,
            }
        })
        .collect();
    let record = module.intern("record");
    let record = module.alloc(Node::Const(record));
    module.alloc(Node::Call(Call {
        head: CallHead::Builtin(BuiltinId::Broadcast),
        args: vec![record].into(),
        named: named.into(),
        inputs: None,
    }))
}

struct Ops<'m> {
    module: &'m mut Module,
    elementwise: bool,
}

impl Ops<'_> {
    fn op(&mut self, op: BuiltinId, args: &[NodeId]) -> NodeId {
        if self.elementwise {
            crate::tensor::broadcast(self.module, op, args)
        } else {
            graph::call(self.module, op, args)
        }
    }

    fn real(&mut self, value: f64) -> NodeId {
        crate::real(self.module, value)
    }

    fn special(&mut self, function: SpecialFunctions, args: Vec<NodeId>) -> NodeId {
        crate::rules::special_call(self.module, function, args, self.elementwise)
    }

    /// The CDF in the parameters and variate, from functions with derivative rules.
    fn cdf(
        &mut self,
        law: DistId,
        x: NodeId,
        field: &dyn Fn(&str, &Self) -> Option<NodeId>,
    ) -> Option<NodeId> {
        use BuiltinId::{Abs, Add, Divide, Expm1, Ifelse, Log, Lt, Mul, Neg, Pow, Sub};
        let half = self.real(0.5);
        let one = self.real(1.0);
        let zero = self.real(0.0);
        // 1 - exp(-t), accurate for small t.
        let tail = |ops: &mut Self, t: NodeId| {
            let t = ops.op(Neg, &[t]);
            let t = ops.op(Expm1, &[t]);
            ops.op(Neg, &[t])
        };
        // A symmetric law: half + sign(d) * h.
        let symmetric = |ops: &mut Self, d: NodeId, h: NodeId| {
            let below = ops.op(Lt, &[d, zero]);
            let low = ops.op(Sub, &[half, h]);
            let high = ops.op(Add, &[half, h]);
            ops.op(Ifelse, &[below, low, high])
        };
        Some(match law {
            DistId::Uniform => {
                let [lo, hi] = interval(self.module, field("support", self)?)?;
                let offset = self.op(Sub, &[x, lo]);
                let width = graph::call(self.module, Sub, &[hi, lo]);
                self.op(Divide, &[offset, width])
            }
            DistId::Laplace => {
                let d = self.op(Sub, &[x, field("location", self)?]);
                let z = self.op(Divide, &[d, field("scale", self)?]);
                let z = self.op(Abs, &[z]);
                let h = tail(self, z);
                let h = self.op(Mul, &[half, h]);
                symmetric(self, d, h)
            }
            DistId::Weibull => {
                let z = self.op(Divide, &[x, field("scale", self)?]);
                let t = self.op(Pow, &[z, field("shape", self)?]);
                tail(self, t)
            }
            DistId::Rayleigh => {
                let z = self.op(Divide, &[x, field("scale", self)?]);
                let t = self.op(Mul, &[z, z]);
                let t = self.op(Mul, &[half, t]);
                tail(self, t)
            }
            DistId::Pareto => {
                let ratio = self.op(Divide, &[field("scale", self)?, x]);
                let t = self.op(Log, &[ratio]);
                let t = self.op(Mul, &[field("shape", self)?, t]);
                let t = self.op(Neg, &[t]);
                tail(self, t)
            }
            DistId::Gamma => {
                let y = self.op(Mul, &[field("rate", self)?, x]);
                self.special(SpecialFunctions::Gammainc, vec![field("shape", self)?, y])
            }
            DistId::ChiSquared => {
                let a = graph::call(self.module, Mul, &[half, field("k", self)?]);
                let y = self.op(Mul, &[half, x]);
                self.special(SpecialFunctions::Gammainc, vec![a, y])
            }
            DistId::InverseGamma => {
                let y = self.op(Divide, &[field("scale", self)?, x]);
                self.special(SpecialFunctions::Gammaincc, vec![field("shape", self)?, y])
            }
            DistId::Beta => self.special(
                SpecialFunctions::Betainc,
                vec![field("alpha", self)?, field("beta", self)?, x],
            ),
            DistId::StudentT => {
                let nu = field("nu", self)?;
                let square = self.op(Mul, &[x, x]);
                let total = self.op(Add, &[nu, square]);
                let t = self.op(Divide, &[nu, total]);
                let a = graph::call(self.module, Mul, &[half, nu]);
                let h = self.special(SpecialFunctions::Betainc, vec![a, half, t]);
                let h = self.op(Mul, &[half, h]);
                let upper = self.op(Sub, &[one, h]);
                let below = self.op(Lt, &[x, zero]);
                self.op(Ifelse, &[below, h, upper])
            }
            DistId::GeneralizedNormal => {
                let d = self.op(Sub, &[x, field("mean", self)?]);
                let z = self.op(Divide, &[d, field("alpha", self)?]);
                let z = self.op(Abs, &[z]);
                let beta = field("beta", self)?;
                let t = self.op(Pow, &[z, beta]);
                let a = graph::call(self.module, Divide, &[one, beta]);
                let h = self.special(SpecialFunctions::Gammainc, vec![a, t]);
                let h = self.op(Mul, &[half, h]);
                symmetric(self, d, h)
            }
            _ => return None,
        })
    }
}

fn is_draw(node: &Node) -> bool {
    matches!(node, Node::Call(call)
        if matches!(call.head.builtin(), Some(BuiltinId::Draw | BuiltinId::BuiltinSample)))
}

fn reads_draw(module: &Module, node: NodeId) -> bool {
    is_draw(module.node(node))
        || matches!(module.node(node), Node::Call(call)
        if matches!(call.head.builtin(), Some(BuiltinId::Get | BuiltinId::Get0))
            && call.args.first().is_some_and(|&subject| {
                is_draw(module.node(graph::resolve_ref(module, subject).0))
            }))
}

fn value_children(node: &Node) -> Vec<NodeId> {
    let Node::Call(call) = node else {
        return Vec::new();
    };
    // Callback legalization exposes application bodies before this pass. A
    // remaining callable value owns a separate scope, rather than a value path.
    if call.is_reification() {
        return Vec::new();
    }
    match call.head.builtin() {
        Some(BuiltinId::Checked) => call.args.first().copied().into_iter().collect(),
        // RNG state and sample dimensions are fixed during the product.
        Some(BuiltinId::BuiltinSample) => call.args.get(2).copied().into_iter().collect(),
        Some(
            BuiltinId::Lengthof
            | BuiltinId::Sizeof
            | BuiltinId::Indicesof
            | BuiltinId::Indicesof0
            | BuiltinId::Bincounts,
        ) => Vec::new(),
        _ => node.children(),
    }
}

/// The value of a draw, read through the binding that realizes it when there is one.
pub(super) fn realized_value(
    module: &mut Module,
    draw: NodeId,
    realization: Option<flatppl_core::Symbol>,
) -> NodeId {
    let sampled = graph::expect_call(module, draw, BuiltinId::BuiltinSample).is_some();
    let draw = realization.map_or(draw, |name| {
        module.alloc(Node::Ref(flatppl_core::Ref {
            ns: flatppl_core::RefNs::SelfMod,
            name,
        }))
    });
    if sampled {
        let zero = module.alloc(Node::Lit(Scalar::Int(0)));
        graph::call(module, BuiltinId::Get0, &[draw, zero])
    } else {
        draw
    }
}

pub(super) fn source_reference(
    module: &mut Module,
    draw: NodeId,
    transport: NodeId,
    realization: Option<flatppl_core::Symbol>,
) -> Result<NodeId, Error> {
    let sampled = matches!(module.node(draw), Node::Call(call) if call.head.builtin() == Some(BuiltinId::BuiltinSample));
    let draw = realization.map_or(draw, |name| {
        module.alloc(Node::Ref(flatppl_core::Ref {
            ns: flatppl_core::RefNs::SelfMod,
            name,
        }))
    });
    let value = if sampled {
        let zero = module.alloc(Node::Lit(Scalar::Int(0)));
        graph::call(module, BuiltinId::Get0, &[draw, zero])
    } else {
        draw
    };
    let transport = if sampled {
        graph::expect_call(module, transport, BuiltinId::Tuple)
            .and_then(|call| call.args.first())
            .copied()
            .ok_or_else(|| {
                Error::new(
                    Some(draw),
                    "sample transport must retain its value and state",
                )
            })?
    } else {
        transport
    };
    let Node::Call(call) = module.node(transport).clone() else {
        return Err(Error::new(
            Some(draw),
            "expected a canonical draw transport",
        ));
    };
    let [kernel, parameters, _] = *call.args else {
        return Err(Error::new(
            Some(draw),
            "expected a canonical draw transport",
        ));
    };
    if matches!(
        module.const_ref(kernel),
        Some(ConstRef::Builtin(BuiltinId::Dist(
            DistId::Normal | DistId::LogNormal
        )))
    ) {
        let fields =
            graph::expect_call(module, parameters, BuiltinId::Record).ok_or_else(|| {
                Error::new(Some(draw), "normal transport parameters must be a record")
            })?;
        let field = |name| {
            fields
                .named
                .iter()
                .find(|field| module.resolve(field.name) == name)
                .map(|field| field.value)
        };
        let mu =
            field("mu").ok_or_else(|| Error::new(Some(draw), "normal transport requires mu"))?;
        let sigma = field("sigma")
            .ok_or_else(|| Error::new(Some(draw), "normal transport requires sigma"))?;
        let value = if module.const_ref(kernel)
            == Some(ConstRef::Builtin(BuiltinId::Dist(DistId::LogNormal)))
        {
            graph::call(module, BuiltinId::Log, &[value])
        } else {
            value
        };
        let residual = graph::call(module, BuiltinId::Sub, &[value, mu]);
        return Ok(graph::call(module, BuiltinId::Divide, &[residual, sigma]));
    }
    let inverse = match call.head.builtin() {
        Some(BuiltinId::BuiltinFromnormal) => BuiltinId::BuiltinTonormal,
        Some(BuiltinId::BuiltinFromuniform) => BuiltinId::BuiltinTouniform,
        _ => {
            return Err(Error::new(
                Some(draw),
                "expected an invertible canonical draw transport",
            ));
        }
    };
    Ok(graph::call(module, inverse, &[kernel, parameters, value]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Input;

    fn model(source: &str) -> Module {
        let mut module = flatppl_syntax::parse(source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut module);
        assert!(
            diagnostics
                .iter()
                .all(|diagnostic| diagnostic.severity != flatppl_infer::Severity::Error),
            "{diagnostics:?}"
        );
        module
    }

    fn rhs(module: &Module, name: &str) -> NodeId {
        module
            .bindings()
            .find(|(_, binding)| module.resolve(binding.name) == name)
            .unwrap()
            .1
            .rhs
    }

    fn boundary(module: &Module, name: &str) -> Boundary {
        let (binding, value) = module
            .bindings()
            .find(|(_, binding)| module.resolve(binding.name) == name)
            .unwrap();
        Boundary {
            inputs: HashSet::from([binding]),
            wrt: vec![Input {
                name: value.name,
                key: Key::Input(binding),
                reference: value.rhs,
            }],
            selected_nodes: HashMap::from([(value.rhs, binding)]),
            graph: true,
            ..Boundary::default()
        }
    }

    #[test]
    fn shared_draws_reuse_their_reference_across_requests() {
        let mut module =
            model("x = elementof(reals)\na ~ Normal(x, 1.0)\nb ~ Normal(x, 1.0)\ny = a + a + b\n");
        let selected = boundary(&module, "x");
        let roots = [rhs(&module, "y")];
        let a = rhs(&module, "a");
        let b = rhs(&module, "b");
        let mut transports = HashMap::new();
        let first = prepare(
            &mut module,
            &roots,
            &selected,
            &HashMap::new(),
            &mut transports,
        )
        .unwrap();
        assert_eq!(first.len(), 2);
        assert_ne!(transports[&a].reference, transports[&b].reference);
        let nodes = module.node_count();
        let second = prepare(
            &mut module,
            &roots,
            &selected,
            &HashMap::new(),
            &mut transports,
        )
        .unwrap();
        assert_eq!(first, second);
        assert_eq!(module.node_count(), nodes);
    }

    #[test]
    fn inactive_and_selected_draws_need_no_transport() {
        let mut module = model(
            "x = elementof(reals)\nz = elementof(reals)\na ~ Gamma(exp(x), 1.0)\ny = z + a\n",
        );
        let y = rhs(&module, "y");
        let a = rhs(&module, "a");
        let mut transports = HashMap::new();
        let selected = boundary(&module, "z");
        assert!(
            prepare(
                &mut module,
                &[y],
                &selected,
                &HashMap::new(),
                &mut transports
            )
            .unwrap()
            .is_empty()
        );
        let selected = Boundary {
            wrt: vec![Input {
                name: module.intern("a"),
                key: Key::Node(a),
                reference: a,
            }],
            graph: true,
            ..Boundary::default()
        };
        assert!(
            prepare(
                &mut module,
                &[a],
                &selected,
                &HashMap::new(),
                &mut transports
            )
            .unwrap()
            .is_empty()
        );
        assert!(transports.is_empty());
    }
}
