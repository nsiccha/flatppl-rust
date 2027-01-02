//! Move reductions and slow parameter blocks across the declared preparation boundary.

use super::{
    PREFIX, ProofCache, bind_summary, binding, data_only_cached, operation, resolve, summary_set,
};
use flatppl_core::{
    BuiltinId, Call, CallHead, Dim, Idx, Module, Node, NodeId, Phase, RefNs, Symbol, Type, graph,
    query,
};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Default)]
struct Dependencies {
    block: bool,
    reduction: bool,
    input: bool,
}

struct Cut<'a> {
    inputs: &'a HashSet<Symbol>,
    data: &'a HashSet<Symbol>,
    proofs: &'a mut ProofCache,
    dependencies: Vec<Option<Dependencies>>,
    rewritten: HashMap<(NodeId, Option<query::Component>), NodeId>,
    summaries: HashSet<Symbol>,
    common: super::common::CommonInputs,
    exported: HashMap<NodeId, NodeId>,
    gaussians: HashMap<NodeId, (NodeId, NodeId)>,
    serial: usize,
}

// The explicit split lets callers choose the lifetime of costly parameter
// blocks. Keep automatic preparation limited to its fixed-data policy.
fn block(m: &Module, call: &Call, explicit: bool) -> bool {
    if call.head == CallHead::Builtin(BuiltinId::Qr) {
        return true;
    }
    explicit && match call.head {
        CallHead::Builtin(BuiltinId::Mul) => call.args.len() == 2
            && call.args.iter().all(
                |&x| matches!(m.type_of(x), Some(Type::Array { shape, .. }) if shape.len() == 2),
            ),
        CallHead::Builtin(BuiltinId::BuiltinLogdensityof) => {
            matches!(call.args.first().map(|&k| m.node(k)), Some(Node::Const(name)) if m.resolve(*name) == "MvNormal")
        }
        CallHead::Builtin(
            BuiltinId::Inv
            | BuiltinId::LowerCholesky
            | BuiltinId::Linsolve
            | BuiltinId::Det
            | BuiltinId::Logabsdet
            | BuiltinId::Scatter
            | BuiltinId::Scatter0,
        ) => true,
        CallHead::User(callee) => matches!(
            graph::callee_member(m, callee),
            Some(flatppl_core::MemberId::ExtLinearAlgebra(_))
        ),
        _ => false,
    }
}

fn reduction(op: &str) -> bool {
    matches!(
        op,
        "sum"
            | "prod"
            | "mean"
            | "var"
            | "std"
            | "minimum"
            | "maximum"
            | "median"
            | "quantile"
            | "lall"
            | "lany"
            | "logsumexp"
            | "l1norm"
            | "l2norm"
            | "linfnorm"
            | "aggregate"
    )
}

// A callable, conditional, empty broadcast or projection can leave a producer unused.
fn evaluated_children(m: &Module, id: NodeId, call: &Call, explicit: bool) -> usize {
    if let CallHead::User(callee) = call.head
        && matches!(
            graph::callee_member(m, callee),
            Some(flatppl_core::MemberId::ExtLinearAlgebra(_))
        )
    {
        return 1 + call.args.len() + call.named.len();
    }
    let Some((op, _)) = operation(m, id) else {
        return 0;
    };
    let broadcast = call.head == CallHead::Builtin(BuiltinId::Broadcast);
    if broadcast
        && !matches!(m.type_of(id), Some(Type::Array { shape, .. })
            if shape.iter().all(|d| matches!(d, Dim::Static(n) if *n > 0)))
    {
        return 0;
    }
    let all = call.args.len() + call.named.len();
    match op {
        // Only the first operand is unconditional. A broadcast starts with its head.
        "ifelse" | "land" | "lor" => 1 + usize::from(broadcast),
        // Fixed observations let the emitter fold their normalizers. Pulling
        // them into a score argument repeats that work on every evaluation.
        "builtin_logdensityof" if !explicit => 0,
        "add"
        | "sub"
        | "mul"
        | "divide"
        | "pow"
        | "neg"
        | "max"
        | "min"
        | "abs"
        | "abs2"
        | "lt"
        | "le"
        | "gt"
        | "ge"
        | "equal"
        | "lnot"
        | "iszero"
        | "real"
        | "integer"
        | "exp"
        | "expm1"
        | "log"
        | "log1p"
        | "log1mexp"
        | "logaddexp"
        | "sqrt"
        | "softplus"
        | "invlogit"
        | "logit"
        | "tanh"
        | "sin"
        | "cos"
        | "transpose"
        | "record"
        | "tuple"
        | "table"
        | "vector"
        | "builtin_logdensityof"
        | "linsolve"
        | "det"
        | "logabsdet"
        | "inv"
        | "lower_cholesky" => all,
        // Aggregate binds its own axes. Only move a closed aggregate as a whole.
        op if op != "aggregate" && reduction(op) => all,
        _ => 0,
    }
}

impl Cut<'_> {
    fn available(&mut self, m: &Module, id: NodeId) -> bool {
        if self.data.is_empty() {
            m.phase_of(id) == Some(Phase::Fixed)
        } else {
            data_only_cached(m, id, self.data, self.inputs, self.proofs)
        }
    }

    fn dependencies(&mut self, m: &Module, id: NodeId) -> Dependencies {
        if let Some(result) = self.dependencies[id.index()] {
            return result;
        }
        let mut result = Dependencies::default();
        match m.node(id) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => {
                if self.inputs.contains(&r.name) {
                    result.input = !self.data.contains(&r.name);
                } else if let Some(bid) = m.binding_by_name(r.name) {
                    let b = m.binding(bid);
                    // A previous preparation may itself be split into design
                    // and response. Keep summaries already available intact.
                    if b.synthetic
                        && (m.resolve(b.name).starts_with(PREFIX)
                            || m.resolve(b.name).starts_with(super::regression::DESIGN))
                        && data_only_cached(m, b.rhs, self.data, self.inputs, self.proofs)
                    {
                        result.input = true;
                    } else {
                        result = self.dependencies(m, b.rhs);
                    }
                }
            }
            Node::Call(_) if let Some(selected) = super::selected_component(m, id, self.inputs) => {
                result = self.dependencies(m, selected);
            }
            Node::Call(call) => {
                result.block = block(m, call, !self.data.is_empty());
                result.reduction =
                    matches!(call.head, CallHead::Builtin(h) if reduction(m.resolve(h)));
                m.for_each_child(id, |child| {
                    let child = self.dependencies(m, child);
                    result.block |= child.block;
                    result.reduction |= child.reduction;
                    result.input |= child.input;
                });
                if matches!(
                    call.head,
                    CallHead::Builtin(
                        BuiltinId::Lengthof
                            | BuiltinId::Sizeof
                            | BuiltinId::Indicesof
                            | BuiltinId::Indicesof0
                    )
                ) {
                    result.block = false;
                    result.reduction = false;
                }
            }
            _ => {}
        }
        self.dependencies[id.index()] = Some(result);
        result
    }

    fn summary(&mut self, m: &mut Module, id: NodeId) -> NodeId {
        let key = self.common.representative(m, id);
        if let Some(&reference) = self.exported.get(&key) {
            return reference;
        }
        let (name, reference) = bind_summary(m, id, &mut self.serial);
        self.exported.insert(key, reference);
        self.summaries.insert(name);
        reference
    }

    // MvNormal hides the expensive block. Keep its own validation and
    // normalization by evaluating the density at its mean in preparation.
    // The only remaining term is -||L⁻¹(y - mu)||²/2, L Lᵀ = cov.
    fn gaussian(&mut self, m: &mut Module, id: NodeId) -> Option<NodeId> {
        use super::{Expr, call, map, materialize, multivariate::real_shape, num, op};
        use flatppl_core::{
            MemberId, Scalar, ScalarType, StdModule, member::members::ExtLinearAlgebra,
        };
        let [k, params, y] = *call(m, id, "builtin_logdensityof")?.args else {
            return None;
        };
        if !matches!(m.node(k),Node::Const(name) if m.resolve(*name)=="MvNormal") {
            return None;
        }
        let fields = &call(m, resolve(m, params, self.inputs), "record")?.named;
        let field = |key| {
            fields
                .iter()
                .find(|f| m.resolve(f.name) == key)
                .map(|f| (f.name, f.value))
        };
        let (mean_name, mu) = field("mu")?;
        let (cov_name, cov) = field("cov")?;
        let [n] = *real_shape(m.type_of(y)?)?.as_slice() else {
            return None;
        };
        if real_shape(m.type_of(mu)?)? != [n]
            || real_shape(m.type_of(cov)?)? != [n, n]
            || !self.available(m, cov)
        {
            return None;
        }
        let key = self.common.representative(m, resolve(m, cov, self.inputs));
        let (l, constant) = if let Some(&pair) = self.gaussians.get(&key) {
            pair
        } else {
            let zero = materialize(m, op("fill", [num(0.0), Expr::Integer(n as i64)]));
            let args = graph::build_record(m, &[(mean_name, zero), (cov_name, cov)]);
            let anchor = graph::call(m, BuiltinId::BuiltinLogdensityof, &[k, args, zero]);
            m.set_type(anchor, Type::Scalar(ScalarType::Real));
            let lower = graph::call(m, BuiltinId::LowerCholesky, &[cov]);
            m.set_type(lower, m.type_of(cov)?.clone());
            let pair = (self.summary(m, lower), self.summary(m, anchor));
            self.gaussians.insert(key, pair);
            pair
        };
        let alias = graph::standard_module_alias(m, StdModule::ExtLinearAlgebra, "__linalg");
        let solve = graph::member_ref(
            m,
            alias,
            MemberId::ExtLinearAlgebra(ExtLinearAlgebra::SolveTriangular),
        );
        let yes = m.alloc(Node::Lit(Scalar::Bool(true)));
        let no = m.alloc(Node::Lit(Scalar::Bool(false)));
        let residual = materialize(m, map("sub", [Expr::Node(y), Expr::Node(mu)]));
        let z = Expr::Node(m.alloc(Node::Call(Call {
            head: CallHead::User(solve),
            args: Box::new([l, residual, yes, no]),
            named: Box::default(),
            inputs: None,
        })));
        Some(materialize(
            m,
            op(
                "sub",
                [
                    Expr::Node(constant),
                    op("mul", [num(0.5), op("sum", [map("abs2", [z])])]),
                ],
            ),
        ))
    }

    fn rewrite(&mut self, m: &mut Module, id: NodeId) -> NodeId {
        let deps = self.dependencies(m, id);
        if !deps.block && !deps.reduction {
            return id;
        }
        // Reading the same field twice can produce distinct get nodes.
        let key = query::component(m, id).map_or((id, None), |(base, field)| {
            (resolve(m, base, self.inputs), Some(field))
        });
        if let Some(&result) = self.rewritten.get(&key) {
            return result;
        }
        let exportable = !deps.input
            && matches!(m.node(id), Node::Call(_))
            // A scalar statistic may feed an arbitrarily large broadcast.
            // Keep the expansion in the score and pass just the statistic.
            && (deps.block || matches!(m.type_of(id), Some(Type::Scalar(_))))
            // Both Q and transpose(Q) can feed the response. Pass Q once.
            && graph::expect_call(m, id, BuiltinId::Transpose).is_none()
            && self.available(m, id)
            && m.type_of(id)
                .cloned()
                .is_some_and(|ty| summary_set(m, &ty).is_some());
        if !exportable
            && !self.data.is_empty()
            && !m.is_guarded_likelihood(id)
            && let Some(score) = self.gaussian(m, id)
        {
            self.rewritten.insert(key, score);
            return score;
        }
        let result = match m.node(id) {
            // Rewrite this use. Another use of the same binding can belong to
            // a callable with its own inputs or to an untaken branch.
            Node::Ref(r) if r.ns == RefNs::SelfMod => {
                let rhs = m.binding(m.binding_by_name(r.name).unwrap()).rhs;
                let result = self.rewrite(m, rhs);
                if result == rhs { id } else { result }
            }
            Node::Call(_) if exportable => self.summary(m, id),
            Node::Call(_) if let Some(selected) = super::selected_component(m, id, self.inputs) => {
                let result = self.rewrite(m, selected);
                if result == selected { id } else { result }
            }
            Node::Call(call)
                if call.inputs.is_none()
                    && !m.is_guarded_likelihood(id)
                    && !m.is_sample_result(id)
                    && let count @ 1.. = evaluated_children(m, id, call, !self.data.is_empty()) =>
            {
                let children = m.node(id).children();
                let mut updated = children.clone();
                for child in updated.iter_mut().take(count) {
                    *child = self.rewrite(m, *child);
                }
                if updated == children {
                    id
                } else {
                    graph::rebuild_with_children(m, id, &updated)
                }
            }
            _ => id,
        };
        self.rewritten.insert(key, result);
        result
    }
}

pub(super) fn prepare(
    m: &mut Module,
    inputs: &HashSet<Symbol>,
    data: &HashSet<Symbol>,
    proofs: &mut ProofCache,
) -> HashSet<Symbol> {
    if !(0..m.node_count()).any(|i| {
        matches!(m.node(NodeId::from_usize(i)), Node::Call(call)
            if block(m,call,!data.is_empty()) || matches!(call.head, CallHead::Builtin(h) if reduction(m.resolve(h))))
    }) {
        return HashSet::new();
    }
    let output = binding(m, "outputs").expect("preparation requires an output");
    let mut cut = Cut {
        inputs,
        data,
        proofs,
        dependencies: vec![None; m.node_count()],
        rewritten: HashMap::new(),
        summaries: HashSet::new(),
        common: super::common::CommonInputs::default(),
        exported: HashMap::new(),
        gaussians: HashMap::new(),
        serial: 0,
    };
    let rewritten = cut.rewrite(m, output);
    if rewritten != output {
        let name = m.intern("outputs");
        m.set_binding_rhs(m.binding_by_name(name).unwrap(), rewritten);
    }
    cut.summaries
}
