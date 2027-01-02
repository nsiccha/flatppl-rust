//! Tensorized callable scopes. Physical axes are `[batch prefix][cell layers]`.
//! A distinct SSA view keeps a mapped input separate from the same captured
//! array. Nesting survives independently of MLIR's flattened tensor shape.

use super::*;
use flatppl_core::Idx;
use flatppl_core::member::members::SpecialFunctions;

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Axes {
    pub batch: usize,
    pub layers: Vec<usize>,
}

/// The callable inputs visible at one point of [`Emitter::can_tensorize_call`].
#[derive(Default)]
struct CallScope {
    /// Inputs of every enclosing callable.
    bound: Vec<Ref>,
    /// The type of each reference that reads one of them.
    inputs: HashMap<NodeId, Type>,
    /// Types inferred for the innermost body with those inputs.
    types: HashMap<NodeId, Type>,
}

/// The type of one item of a mapped or scanned collection. Other values stay whole.
fn item_type(ty: &Type) -> Type {
    match ty {
        Type::Array { elem, .. } | Type::TVector { elem, .. } => (**elem).clone(),
        Type::Table { columns, .. } => Type::Record(columns.clone()),
        ty => ty.clone(),
    }
}

pub(super) fn shape(ty: &MlirTy) -> &[Option<u64>] {
    match ty {
        MlirTy::Scalar => &[],
        MlirTy::Ranked(dims) => dims,
        _ => panic!("expected numeric tensor shape"),
    }
}

pub(super) fn tensor(dims: Vec<Option<u64>>) -> MlirTy {
    if dims.is_empty() {
        MlirTy::Scalar
    } else {
        MlirTy::Ranked(dims)
    }
}

impl Emitter<'_> {
    /// Whether reachable operations have a tensor lowering over host batch axes.
    /// Other programs retain their scalar lowering inside a device-side map.
    pub fn can_tensorize_call(&mut self, outputs: &[NodeId]) -> bool {
        let mut module = self.inference_module.take();
        let result = self.can_tensorize_nodes(outputs, &CallScope::default(), &mut module);
        self.inference_module = module;
        result
    }

    /// [`Emitter::can_tensorize_call`] for a callable body whose inputs have the types in
    /// `arguments`. A callable has no types of its own: each use types its body again.
    fn can_tensorize_body(
        &self,
        body: NodeId,
        entries: &[(Symbol, Ref)],
        arguments: &[Type],
        scope: &CallScope,
        module: &mut Option<Module>,
    ) -> bool {
        let mut inputs = scope.inputs.clone();
        for (node, index) in flatppl_core::graph::input_reads(self.m, body, entries) {
            inputs.insert(node, arguments[index].clone());
        }
        let seeds = inputs
            .iter()
            .map(|(&node, ty)| (node, ty.clone()))
            .collect::<Vec<_>>();
        let (types, _) = flatppl_infer::infer_expression(
            module.get_or_insert_with(|| self.m.clone()),
            body,
            &seeds,
        );
        let mut bound = scope.bound.clone();
        bound.extend(entries.iter().map(|(_, r)| *r));
        let scope = CallScope {
            bound,
            inputs,
            types,
        };
        self.can_tensorize_nodes(&[body], &scope, module)
    }

    fn can_tensorize_nodes(
        &self,
        outputs: &[NodeId],
        scope: &CallScope,
        module: &mut Option<Module>,
    ) -> bool {
        let type_of = |id| scope.types.get(&id).or_else(|| self.type_of(id));
        // A GPU can run one time loop across all host lanes. On CPU the
        // scalar loop can be faster, particularly for reverse scatters.
        let gpu = self.target == crate::Target::Gpu && !self.restrict_enzyme_compatible;
        let mut pending = outputs.to_vec();
        let mut seen = HashSet::new();
        while let Some(id) = pending.pop() {
            if self.memo.contains_key(&id) || !seen.insert(id) {
                continue;
            }
            match self.m.node(id) {
                Node::Ref(r) if scope.bound.contains(r) => {}
                Node::Ref(r) if r.ns == RefNs::SelfMod => {
                    let Some(binding) = self.m.binding_by_name(r.name) else {
                        return false;
                    };
                    pending.push(self.m.binding(binding).rhs);
                }
                Node::Call(call) => {
                    // The standard unary CHLO operations preserve every lane.
                    if gpu
                        && let CallHead::User(callee) = call.head
                        && matches!(
                            self.member(callee),
                            Some(MemberId::SpecialFunctions(
                                SpecialFunctions::Erf
                                    | SpecialFunctions::Erfc
                                    | SpecialFunctions::Digamma
                            ))
                        )
                    {
                        pending.extend(self.m.node(id).children());
                        continue;
                    }
                    let CallHead::Builtin(name) = call.head else {
                        return false;
                    };
                    let name = self.m.resolve(name);
                    if name == "scan" {
                        let [function, init, sequences @ ..] = call.args.as_ref() else {
                            return false;
                        };
                        let Ok((body, entries)) = self.callable_parts(*function) else {
                            return false;
                        };
                        if !call.named.is_empty()
                            || sequences.is_empty()
                            || entries.len() != 1 + sequences.len()
                        {
                            return false;
                        }
                        let Some(state) = type_of(id) else {
                            return false;
                        };
                        // The step reads an element of `xs`, then `p` whole.
                        let mut arguments = vec![item_type(state)];
                        for (i, sequence) in sequences.iter().enumerate() {
                            let Some(input) = type_of(*sequence) else {
                                return false;
                            };
                            arguments.push(if i == 0 {
                                item_type(input)
                            } else {
                                input.clone()
                            });
                        }
                        if !self.can_tensorize_body(body, &entries, &arguments, scope, module) {
                            return false;
                        }
                        pending.push(*init);
                        pending.extend(sequences.iter().copied());
                        continue;
                    }
                    // A mapped function reads one item of each argument. Without the
                    // argument types, its body is checked below as part of this scope.
                    if name == "broadcast"
                        && let [function, positional @ ..] = call.args.as_ref()
                        && let Ok((body, entries)) = self.callable_parts(*function)
                        && let Ok(operands) = self.broadcast_operands(id, &entries, positional)
                        && let Some(arguments) = operands
                            .iter()
                            .map(|&operand| type_of(operand).map(item_type))
                            .collect::<Option<Vec<_>>>()
                    {
                        if !self.can_tensorize_body(body, &entries, &arguments, scope, module) {
                            return false;
                        }
                        pending.extend(operands);
                        continue;
                    }
                    // `*` is elementwise when an operand is a scalar. The matrix and
                    // vector products keep the scalar lowering.
                    let is_scalar = |id| matches!(type_of(id), Some(Type::Scalar(_)));
                    if !gpu
                        && name == "mul"
                        && !is_scalar(id)
                        && !call.args.iter().any(|&operand| is_scalar(operand))
                    {
                        return false;
                    }
                    if !gpu
                        && name == "in"
                        && !call.args.first().is_some_and(|&point| is_scalar(point))
                    {
                        return false;
                    }
                    if !gpu
                        && matches!(name, "get" | "get0")
                        && !call
                            .args
                            .get(1)
                            .is_some_and(|&index| matches!(self.m.node(index), Node::Lit(_)))
                    {
                        return false;
                    }
                    // Cauchy's scalar transport is pointwise arithmetic plus
                    // atan. Keep normalized/truncated scalar densities on the
                    // same tensor path as their surrounding scan.
                    if name == "builtin_touniform"
                        && call.args.first().is_some_and(|&kernel| {
                            self.m.const_ref(kernel)
                                == Some(ConstRef::Builtin(BuiltinId::Dist(DistId::Cauchy)))
                        })
                    {
                        pending.extend(self.m.node(id).children());
                        continue;
                    }
                    if gpu
                        && matches!(
                            name,
                            "array"
                                | "table"
                                | "zeros"
                                | "ones"
                                | "fill"
                                | "linspace"
                                | "reverse"
                                | "cat"
                                | "joinblocks"
                                | "rowstack"
                                | "addaxes"
                                | "transpose"
                                | "scatter"
                                | "scatter0"
                                | "conv"
                                | "crosscorr"
                                | "cumsum"
                                | "std"
                                | "loggamma"
                                | "invprobit"
                                | "equal"
                                | "land"
                                | "lor"
                                | "lall"
                                | "lany"
                                | "ordered"
                                | "zerosum"
                                | "stdsimplex"
                                | "cartpow"
                        )
                    {
                        pending.extend(self.m.node(id).children());
                        continue;
                    }
                    if !matches!(
                        name,
                        "add"
                            | "sub"
                            | "mul"
                            | "divide"
                            | "pow"
                            | "neg"
                            | "log"
                            | "exp"
                            | "sqrt"
                            | "sin"
                            | "cos"
                            | "tanh"
                            | "invlogit"
                            | "logit"
                            | "log1p"
                            | "expm1"
                            | "log1mexp"
                            | "softplus"
                            | "logaddexp"
                            | "abs"
                            | "abs2"
                            | "real"
                            | "imag"
                            | "complex"
                            | "conj"
                            | "cis"
                            | "min"
                            | "max"
                            | "ifelse"
                            | "iszero"
                            | "isfinite"
                            | "in"
                            | "eq"
                            | "ne"
                            | "lt"
                            | "le"
                            | "gt"
                            | "ge"
                            | "and"
                            | "or"
                            | "not"
                            | "sum"
                            | "prod"
                            | "maximum"
                            | "minimum"
                            | "mean"
                            | "logsumexp"
                            | "vector"
                            | "record"
                            | "tuple"
                            | "interval"
                            | "get"
                            | "get0"
                            | "lengthof"
                            | "sizeof"
                            | "indicesof"
                            | "indicesof0"
                            | "identity"
                            | "broadcast"
                            | "functionof"
                            | "Normal"
                            | "Cauchy"
                            | "Bernoulli"
                            | "Uniform"
                            | "Exponential"
                            | "builtin_logdensityof"
                            | "inf"
                            | "pi"
                    ) {
                        return false;
                    }
                    pending.extend(self.m.node(id).children());
                }
                Node::Const(name)
                    if gpu
                        && matches!(
                            self.m.resolve(*name),
                            "reals"
                                | "posreals"
                                | "unitinterval"
                                | "all"
                                | "pi"
                                | "Beta"
                                | "Dirichlet"
                                | "LogNormal"
                                | "StudentT"
                                | "Poisson"
                                | "NegativeBinomial2"
                                | "land"
                                | "lor"
                                | "ifelse"
                                | "ge"
                                | "gt"
                                | "le"
                                | "lt"
                                | "max"
                                | "iszero"
                                | "isfinite"
                                | "isinf"
                                | "logit"
                                | "log1p"
                                | "loggamma"
                                | "invprobit"
                        ) => {}
                Node::Const(name)
                    if !matches!(
                        self.m.resolve(*name),
                        "add"
                            | "sub"
                            | "mul"
                            | "divide"
                            | "pow"
                            | "neg"
                            | "log"
                            | "exp"
                            | "sqrt"
                            | "sin"
                            | "cos"
                            | "invlogit"
                            | "abs"
                            | "abs2"
                            | "real"
                            | "imag"
                            | "complex"
                            | "conj"
                            | "cis"
                            | "im"
                            | "sum"
                            | "prod"
                            | "maximum"
                            | "minimum"
                            | "mean"
                            | "record"
                            | "builtin_logdensityof"
                            | "Normal"
                            | "Cauchy"
                            | "Bernoulli"
                            | "%density_bernoulli_logit"
                            | "Uniform"
                            | "Exponential"
                            | "inf"
                    ) =>
                {
                    return false;
                }
                Node::Hole | Node::Axis(_) => return false,
                Node::Lit(_) | Node::Const(_) | Node::Ref(_) | Node::Packed(_) => {}
            }
        }
        true
    }

    /// Give an ABI input its physical batch axes while retaining its cell type.
    /// Missing frame axes stay singleton so shared work need not be duplicated.
    pub fn batch_input(
        &mut self,
        value: &Value,
        batch: &crate::BatchSpec,
        axes: &[Option<usize>],
    ) -> Result<(Value, Value), EmitError> {
        let cell = shape(&value.ty)
            .iter()
            .copied()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| EmitError::whole("batching requires static input shapes"))?;
        let physical = batch.input_shape(&cell, axes)?;
        let input = Value {
            ty: tensor(physical.iter().copied().map(Some).collect()),
            ..value.clone()
        };
        let batch_rank = axes.iter().rposition(Option::is_some).map_or(0, |i| i + 1);
        let permutation = axes
            .iter()
            .flatten()
            .copied()
            .chain((0..physical.len()).filter(|axis| !axes.contains(&Some(*axis))))
            .map(|axis| axis as u64)
            .collect::<Vec<_>>();
        let ordered = if permutation.iter().copied().eq(0..physical.len() as u64) {
            input.clone()
        } else {
            self.transpose(&input, &permutation)
        };
        let mut dims = axes[..batch_rank]
            .iter()
            .enumerate()
            .map(|(axis, mapped)| {
                Some(if mapped.is_some() {
                    batch.shape[axis]
                } else {
                    1
                })
            })
            .collect::<Vec<_>>();
        dims.extend(cell.into_iter().map(Some));
        let axes = Axes {
            batch: batch_rank,
            layers: self.axes_of(value).layers,
        };
        let internal = self.reshape_axes(&ordered, tensor(dims), axes);
        self.call_frame = batch.shape.iter().copied().map(Some).collect();
        self.broadcast_frame = self.call_frame.clone();
        Ok((input, internal))
    }

    /// Restore invariant results and partial batch prefixes to the full ABI frame.
    pub fn batch_output(&mut self, value: &Value, batch: &crate::BatchSpec) -> Value {
        let frame = batch.shape.iter().copied().map(Some).collect::<Vec<_>>();
        self.finish_broadcast(value, &frame, 0)
    }

    pub(crate) fn batch_rank(&self, v: &Value) -> usize {
        self.axes.get(&v.ssa).map_or(0, |a| a.batch)
    }

    pub(crate) fn cell_ty(&self, v: &Value) -> MlirTy {
        tensor(shape(&v.ty)[self.batch_rank(v)..].to_vec())
    }

    pub(crate) fn constant_like(&mut self, x: f64, v: &Value) -> Value {
        let out = self.const_lit_like(&float_literal(self.dtype, x), v);
        self.remember_constant(&out.ssa, [Scalar::Real(x)]);
        // As in `constant`: finiteness predicates fold against a fixed infinity.
        if x.is_infinite() {
            self.constants
                .insert(out.ssa.clone(), flatppl_core::Packed::Real([x].into()));
        }
        out
    }

    pub(crate) fn inf_like(&mut self, v: &Value) -> Value {
        let out = self.const_lit_like(pos_inf_literal(self.dtype), v);
        self.constants.insert(
            out.ssa.clone(),
            flatppl_core::Packed::Real([f64::INFINITY].into()),
        );
        out
    }

    pub(crate) fn const_lit_like(&mut self, lit: &str, v: &Value) -> Value {
        if shape(&v.ty).contains(&None) {
            let scalar = self.const_lit(lit, MlirTy::Scalar);
            return self.broadcast_in_dim_like(&scalar, &[], v);
        }
        let ty = v.ty.render(self.dtype, ElemKind::Real);
        let ssa = self.pure_like(format!("stablehlo.constant dense<{lit}> : {ty}"), v);
        Value {
            ssa,
            ty: v.ty.clone(),
            elem: ElemKind::Real,
        }
    }

    pub(crate) fn fill_cell(&mut self, v: &Value, cell: MlirTy) -> Value {
        let batch = self.batch_rank(v);
        let mut dims = shape(&v.ty)[..batch].to_vec();
        dims.extend_from_slice(shape(&cell));
        let map = (0..batch as u64).collect::<Vec<_>>();
        let axes = Axes {
            batch,
            layers: vec![shape(&cell).len()],
        };
        self.expand_axes(v, &map, tensor(dims), axes)
    }

    /// Repeat an array cell over the leading axes of `ty`, as one more nesting
    /// layer outside its own. `None` when the cell does not end `ty`.
    pub(crate) fn fill_array(&mut self, v: &Value, ty: &MlirTy) -> Option<Value> {
        let cell = self.cell_ty(v);
        let (inner, total) = (shape(&cell), shape(ty));
        if inner.len() > total.len() || total[total.len() - inner.len()..] != *inner {
            return None;
        }
        let outer = total.len() - inner.len();
        let batch = self.batch_rank(v);
        let mut dims = shape(&v.ty)[..batch].to_vec();
        dims.extend_from_slice(total);
        let map = (0..batch)
            .chain(batch + outer..batch + total.len())
            .map(|d| d as u64)
            .collect::<Vec<_>>();
        let mut layers = vec![outer];
        layers.extend(self.axes_of(v).layers);
        Some(self.expand_axes(v, &map, tensor(dims), Axes { batch, layers }))
    }

    pub(crate) fn reshape_cell(&mut self, v: &Value, cell: MlirTy) -> Value {
        let mut dims = shape(&v.ty)[..self.batch_rank(v)].to_vec();
        dims.extend_from_slice(shape(&cell));
        self.reshape(v, tensor(dims))
    }

    /// Align only batch prefixes; matrix operands may have different cell shapes.
    pub(crate) fn broadcast_batches(&mut self, a: &Value, b: &Value) -> (Value, Value) {
        let rank = self.batch_rank(a).max(self.batch_rank(b));
        let mut frame = vec![Some(1); rank];
        for v in [a, b] {
            for (out, &dim) in frame.iter_mut().zip(&shape(&v.ty)[..self.batch_rank(v)]) {
                if *out == Some(1) {
                    *out = dim;
                } else {
                    assert!(dim == Some(1) || *out == dim, "incompatible batch extents");
                }
            }
        }
        let mut expand = |v: &Value| {
            let mut axes = self.axes_of(v);
            let mut dims = frame.clone();
            dims.extend_from_slice(&shape(&v.ty)[axes.batch..]);
            let map = (0..axes.batch as u64)
                .chain((rank..dims.len()).map(|i| i as u64))
                .collect::<Vec<_>>();
            axes.batch = rank;
            self.expand_axes(v, &map, tensor(dims), axes)
        };
        (expand(a), expand(b))
    }

    pub(crate) fn axes_of(&self, v: &Value) -> Axes {
        self.axes.get(&v.ssa).cloned().unwrap_or_else(|| Axes {
            batch: 0,
            layers: if shape(&v.ty).is_empty() {
                vec![]
            } else {
                vec![shape(&v.ty).len()]
            },
        })
    }

    pub(super) fn remember_axes(&mut self, ssa: &str, axes: Axes) {
        if axes.batch != 0 || axes.layers.len() > 1 {
            self.axes.insert(ssa.to_owned(), axes);
        }
    }

    pub(super) fn pure_axes(&mut self, rhs: String, axes: Axes) -> String {
        let special = (axes.batch != 0 || axes.layers.len() > 1).then_some(axes.clone());
        let key = (rhs, special);
        if let Some(ssa) = self.pure_ops.get(&key) {
            return ssa.clone();
        }
        let ssa = self.fresh();
        self.push(&format!("{ssa} = {}", key.0));
        self.remember_axes(&ssa, axes);
        self.pure_ops.insert(key, ssa.clone());
        ssa
    }

    pub(super) fn pure_like(&mut self, rhs: String, v: &Value) -> String {
        self.pure_axes(rhs, self.axes_of(v))
    }

    /// Give a tensor new logical axes without changing its shape or element order.
    pub(crate) fn axes_view(&mut self, v: &Value, axes: Axes) -> Value {
        if self.axes_of(v) == axes {
            return v.clone();
        }
        let dims = shape(&v.ty);
        if dims.contains(&None) {
            // An identity transpose keeps a distinct SSA value and can be
            // legalized by IREE for unbounded shapes.
            let permutation = (0..dims.len())
                .map(|axis| axis.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let ty = v.ty.render(self.dtype, v.elem);
            let ssa = self.pure_axes(
                format!(
                    "stablehlo.transpose {}, dims = [{permutation}] : ({ty}) -> {ty}",
                    v.ssa
                ),
                axes,
            );
            return Value { ssa, ..v.clone() };
        }
        let view = self.reshape_axes(v, v.ty.clone(), axes);
        if let Some(rows) = self.known_rows_of(v) {
            self.remember_rows(&view, rows);
        }
        view
    }

    pub(crate) fn typed_axes(&mut self, id: NodeId, v: Value) -> Value {
        if !matches!(v.ty, MlirTy::Scalar | MlirTy::Ranked(_)) {
            return v;
        }
        let mut ty = self.type_of(id);
        let mut layers = Vec::new();
        loop {
            match ty {
                Some(Type::Array { shape, elem }) => {
                    layers.push(shape.len());
                    ty = Some(elem);
                }
                Some(Type::TVector { elem, .. }) => {
                    layers.push(1);
                    ty = Some(elem);
                }
                _ => break,
            }
        }
        let batch = self.batch_rank(&v);
        if matches!(ty, Some(Type::Scalar(_)))
            && layers.iter().sum::<usize>() + batch == shape(&v.ty).len()
        {
            return self.axes_view(&v, Axes { batch, layers });
        }
        v
    }

    pub(crate) fn expand_axes(&mut self, v: &Value, dims: &[u64], ty: MlirTy, axes: Axes) -> Value {
        self.expand_axes_from(v, dims, ty, axes, &[])
    }

    pub(super) fn expand_axes_from(
        &mut self,
        v: &Value,
        dims: &[u64],
        ty: MlirTy,
        axes: Axes,
        sources: &[(&Value, &[u64])],
    ) -> Value {
        if v.ty == ty && dims.iter().copied().eq(0..shape(&ty).len() as u64) {
            return self.axes_view(v, axes);
        }
        let dynamic = shape(&ty).contains(&None);
        // The static expansion cache cannot distinguish equal type shapes
        // whose unknown extents come from different runtime values.
        if !dynamic && let Some(value) = self.expand_pointwise(v, dims, &ty, &axes) {
            return value;
        }
        if let Some(value) = self.map_complex_shape(v, |e, part| {
            e.expand_axes_from(part, dims, ty.clone(), axes.clone(), sources)
        }) {
            return value;
        }
        if dynamic
            && let Some(value) = self.dynamic_broadcast(v, dims, ty.clone(), axes.clone(), sources)
        {
            return value;
        }
        let from = v.ty.render(self.dtype, v.elem);
        let to = ty.render(self.dtype, v.elem);
        let map = dims
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let ssa = self.pure_axes(
            format!(
                "stablehlo.broadcast_in_dim {}, dims = [{map}] : ({from}) -> {to}",
                v.ssa
            ),
            axes,
        );
        let out = Value {
            ssa,
            ty,
            elem: v.elem,
        };
        if dims.windows(2).all(|pair| pair[0] < pair[1]) {
            self.copy_constant(v, &out);
        }
        self.remember_pointwise(
            &out.ssa,
            &out,
            Pointwise::Broadcast(v.clone(), dims.to_vec()),
        );
        out
    }

    /// Expand to a shape witnessed by an existing tensor.
    pub(crate) fn broadcast_in_dim_like(
        &mut self,
        v: &Value,
        dims: &[u64],
        target: &Value,
    ) -> Value {
        if !shape(&target.ty).contains(&None) {
            return self.broadcast_in_dim(v, dims, target.ty.clone());
        }
        let map = (0..shape(&target.ty).len() as u64).collect::<Vec<_>>();
        self.expand_axes_from(
            v,
            dims,
            target.ty.clone(),
            self.axes_of(target),
            &[(target, &map)],
        )
    }

    fn dynamic_broadcast(
        &mut self,
        v: &Value,
        dims: &[u64],
        ty: MlirTy,
        axes: Axes,
        sources: &[(&Value, &[u64])],
    ) -> Option<Value> {
        let output = shape(&ty);
        let mut extents = Vec::with_capacity(output.len());
        for (axis, extent) in output.iter().enumerate() {
            let component = if let Some(extent) = extent {
                self.pure(format!(
                    "stablehlo.constant dense<{extent}> : tensor<1xi64>"
                ))
            } else {
                let (source, input_axis) =
                    sources
                        .iter()
                        .copied()
                        .chain([(v, dims)])
                        .find_map(|(source, map)| {
                            let input_axis = map.iter().position(|&d| d == axis as u64)?;
                            shape(&source.ty)[input_axis]
                                .is_none()
                                .then_some((source, input_axis))
                        })?;
                let source_ty = source.ty.render(self.dtype, source.elem);
                let scalar = self.pure(format!(
                    "stablehlo.get_dimension_size {}, dim = {input_axis} : ({source_ty}) -> tensor<i32>",
                    source.ssa
                ));
                let wide = self.pure(format!(
                    "stablehlo.convert {scalar} : (tensor<i32>) -> tensor<i64>"
                ));
                self.pure(format!(
                    "stablehlo.reshape {wide} : (tensor<i64>) -> tensor<1xi64>"
                ))
            };
            extents.push(component);
        }
        let rank = output.len();
        let shape_ssa = if rank == 1 {
            extents.pop().unwrap()
        } else {
            let arguments = extents.join(", ");
            let types = vec!["tensor<1xi64>"; rank].join(", ");
            self.pure(format!(
                "stablehlo.concatenate {arguments}, dim = 0 : ({types}) -> tensor<{rank}xi64>"
            ))
        };
        let operand_ty = v.ty.render(self.dtype, v.elem);
        let result_ty = ty.render(self.dtype, v.elem);
        let attributes = if dims.is_empty() {
            "array<i64>".to_owned()
        } else {
            let map = dims
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("array<i64: {map}>")
        };
        let ssa = self.pure_axes(format!(
            "\"stablehlo.dynamic_broadcast_in_dim\"({}, {shape_ssa}) {{broadcast_dimensions = {attributes}}} : ({operand_ty}, tensor<{rank}xi64>) -> {result_ty}",
            v.ssa
        ), axes);
        Some(Value {
            ssa,
            ty,
            elem: v.elem,
        })
    }

    /// Align batch axes separately from cell axes. Missing batch levels never
    /// consume a cell axis, even when their sizes happen to be equal.
    pub(super) fn broadcast_batched_pair(&mut self, a: &Value, b: &Value) -> (Value, Value) {
        let aa = self.axes_of(a);
        let ba = self.axes_of(b);
        let ad = shape(&a.ty);
        let bd = shape(&b.ty);
        let batch = aa.batch.max(ba.batch);
        let ac = &ad[aa.batch..];
        let bc = &bd[ba.batch..];
        assert!(
            ac.is_empty() || bc.is_empty() || ac.len() == bc.len(),
            "incompatible cell ranks"
        );
        let common = |x, y| {
            if x == y {
                x
            } else if x == Some(1) {
                y
            } else if y == Some(1) {
                x
            } else {
                panic!("incompatible axis extents {x:?} and {y:?}")
            }
        };
        let mut dims = (0..batch)
            .map(|i| {
                common(
                    if i < aa.batch { ad[i] } else { Some(1) },
                    if i < ba.batch { bd[i] } else { Some(1) },
                )
            })
            .collect::<Vec<_>>();
        let cell = if ac.is_empty() {
            bc.to_vec()
        } else if bc.is_empty() {
            ac.to_vec()
        } else {
            ac.iter().zip(bc).map(|(&x, &y)| common(x, y)).collect()
        };
        dims.extend(cell);
        let layers = if ac.is_empty() {
            ba.layers.clone()
        } else {
            aa.layers.clone()
        };
        let axes = Axes { batch, layers };
        let ty = tensor(dims);
        let map = |n: usize, rank: usize| {
            (0..n as u64)
                .chain((batch..batch + rank - n).map(|i| i as u64))
                .collect::<Vec<_>>()
        };
        let a_map = map(aa.batch, ad.len());
        let b_map = map(ba.batch, bd.len());
        let sources = [(a, a_map.as_slice()), (b, b_map.as_slice())];
        let a = self.expand_axes_from(a, &a_map, ty.clone(), axes.clone(), &sources);
        let b = self.expand_axes_from(b, &b_map, ty, axes, &sources);
        (a, b)
    }

    /// Restore a callable's result into its caller's frame, including an
    /// invariant body that never used any iterated input.
    pub(super) fn finish_broadcast(
        &mut self,
        value: &Value,
        frame: &[Option<u64>],
        parent: usize,
    ) -> Value {
        self.finish_broadcast_from(value, frame, parent, &[])
    }

    pub(super) fn finish_broadcast_from(
        &mut self,
        value: &Value,
        frame: &[Option<u64>],
        parent: usize,
        operands: &[Value],
    ) -> Value {
        let mut axes = self.axes_of(value);
        let mut dims = frame.to_vec();
        dims.extend_from_slice(&shape(&value.ty)[axes.batch..]);
        let map = (0..axes.batch as u64)
            .chain((frame.len()..dims.len()).map(|i| i as u64))
            .collect::<Vec<_>>();
        let added = frame.len() - parent;
        axes.batch = parent;
        if added > 0 {
            axes.layers.insert(0, added);
        }
        let ty = tensor(dims);
        if !frame.contains(&None) || operands.is_empty() {
            return self.expand_axes(value, &map, ty, axes);
        }
        let frame_map = (0..frame.len() as u64).collect::<Vec<_>>();
        let sources = operands
            .iter()
            .map(|operand| (operand, &frame_map[..self.batch_rank(operand)]))
            .collect::<Vec<_>>();
        self.expand_axes_from(value, &map, ty, axes, &sources)
    }

    /// Consume exactly the outer collection layer. Captured values retain their
    /// original layout even if a callable argument names the same SSA value.
    pub(super) fn enter_broadcast(
        &mut self,
        id: NodeId,
        values: &mut [Value],
    ) -> Result<Vec<Option<u64>>, EmitError> {
        let parent = self.broadcast_frame.len();
        let mut outer: Option<Vec<Option<u64>>> = None;
        for v in values.iter() {
            let axes = self.axes_of(v);
            let Some(&rank) = axes.layers.first() else {
                continue;
            };
            let dims = &shape(&v.ty)[axes.batch..axes.batch + rank];
            if let Some(common) = &mut outer {
                if common.len() != rank {
                    return Err(EmitError::at(id, "broadcast: collection ranks differ"));
                }
                for (a, &b) in common.iter_mut().zip(dims) {
                    if *a == Some(1) {
                        *a = b;
                    } else if *a != b && b != Some(1) {
                        return Err(EmitError::at(id, "broadcast: collection extents differ"));
                    }
                }
            } else {
                outer = Some(dims.to_vec());
            }
        }
        let mut frame = self.broadcast_frame.clone();
        frame.extend(outer.unwrap_or_default());
        for v in values.iter_mut() {
            let mut axes = self.axes_of(v);
            if axes.layers.is_empty() {
                continue;
            }
            let rank = axes.layers.remove(0);
            // A singleton collection supplies the same cell at every point.
            // Keep that cell outside the new frame: eager expansion would
            // repeat parameter-only arithmetic inside the observation loop.
            let source = shape(&v.ty);
            if source[axes.batch..axes.batch + rank]
                .iter()
                .all(|&d| d == Some(1))
            {
                let mut dims = source[..axes.batch].to_vec();
                dims.extend_from_slice(&source[axes.batch + rank..]);
                *v = self.reshape_axes(v, tensor(dims), axes);
                continue;
            }
            // Missing parent axes stay invariant. Expanding them to the whole
            // frame here would repeat observation-only work for every point
            // and lose compact constant payloads before folding can use them.
            let mut dims = source[..axes.batch].to_vec();
            dims.resize(parent, Some(1));
            dims.extend_from_slice(&source[axes.batch..]);
            let map = (0..axes.batch as u64)
                .chain((parent..parent + rank).map(|i| i as u64))
                .chain((frame.len()..dims.len()).map(|i| i as u64))
                .collect::<Vec<_>>();
            axes.batch = frame.len();
            *v = self.expand_axes(v, &map, tensor(dims), axes);
        }
        Ok(std::mem::replace(&mut self.broadcast_frame, frame))
    }

    /// A collection reduction consumes one outer layer and reduces only the
    /// remaining cell axes. Restore the input's memo entry for other callers.
    pub(super) fn lower_broadcast_reduction(
        &mut self,
        id: NodeId,
        name: &str,
        args: &[NodeId],
    ) -> Result<Value, EmitError> {
        if matches!(
            name,
            "linsolve" | "quantile" | "conv" | "crosscorr" | "cross" | "quadform"
        ) {
            let [_, _] = crate::ops::args_exact(id, args)?;
        } else {
            let [_] = crate::ops::args_exact(id, args)?;
        }
        self.lower_broadcast_cells(id, args, |e, values| {
            if matches!(name, "sizeof" | "indicesof" | "indicesof0") {
                let axes = e.axes_of(&values[0]);
                let sizes = axes.layers.first().and_then(|&rank| {
                    shape(&values[0].ty)[axes.batch..axes.batch + rank]
                        .iter()
                        .copied()
                        .collect::<Option<Vec<_>>>()
                });
                sizes
                    .ok_or_else(|| {
                        EmitError::at(id, format!("{name} requires a statically-shaped array"))
                    })
                    .and_then(|sizes| {
                        if name != "sizeof" {
                            return match sizes.as_slice() {
                                &[length] => Ok(e.index_vector(length, name == "indicesof0")),
                                _ => Err(EmitError::at(
                                    id,
                                    "broadcast indicesof requires vector cells",
                                )),
                            };
                        }
                        let values = sizes
                            .iter()
                            .map(|&n| e.int_value_const(n as i64))
                            .collect::<Vec<_>>();
                        Ok(e.vector(&values))
                    })
            } else {
                crate::ops::lower_builtin(e, id, name, args)
            }
        })
    }

    /// Lower tensor operands in a callable frame, restoring their enclosing
    /// bindings even when the cell builder reports an error.
    pub(crate) fn lower_broadcast_cells(
        &mut self,
        id: NodeId,
        args: &[NodeId],
        build: impl FnOnce(&mut Self, &[Value]) -> Result<Value, EmitError>,
    ) -> Result<Value, EmitError> {
        let mut values = Vec::with_capacity(args.len());
        for &arg in args {
            let value = self.lower_node(arg)?;
            values.push(self.typed_axes(arg, value));
        }
        let parent = self.enter_broadcast(id, &mut values)?;
        let saved = args
            .iter()
            .zip(&values)
            .map(|(&arg, value)| {
                (
                    arg,
                    self.memo
                        .insert(arg, value.clone())
                        .expect("lowered broadcast operand"),
                )
            })
            .collect::<Vec<_>>();
        let result = build(self, &values).map(|value| {
            let frame = self.broadcast_frame.clone();
            self.finish_broadcast_from(&value, &frame, parent.len(), &values)
        });
        for (arg, value) in saved.into_iter().rev() {
            self.memo.insert(arg, value);
        }
        self.broadcast_frame = parent;
        result
    }

    pub(super) fn vector_batched(&mut self, elems: &[Value]) -> Value {
        let selection = self.static_selections(elems, false);
        if let Some((source, indices)) = &selection {
            let mut axes = self.axes_of(&elems[0]);
            axes.layers.insert(0, 1);
            if let Some(value) = self.assemble_selection(source, indices, axes) {
                return value;
            }
        }
        let mut target = elems[0].clone();
        for v in &elems[1..] {
            target = self.broadcast_batched_pair(&target, v).0;
        }
        let mut axes = self.axes_of(&target);
        let batch = axes.batch;
        axes.layers.insert(0, 1);
        let mut dims = shape(&target.ty).to_vec();
        dims.insert(batch, Some(1));
        let part_ty = tensor(dims.clone());
        let parts = elems
            .iter()
            .map(|v| {
                let aligned = self.broadcast_batched_pair(v, &target).0;
                self.reshape_axes(&aligned, part_ty.clone(), axes.clone())
            })
            .collect::<Vec<_>>();
        if parts.len() == 1 {
            return parts[0].clone();
        }
        dims[batch] = Some(parts.len() as u64);
        let ty = tensor(dims);
        let names = parts
            .iter()
            .map(|v| v.ssa.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let types = parts
            .iter()
            .map(|v| v.ty.render(self.dtype, v.elem))
            .collect::<Vec<_>>()
            .join(", ");
        let result = ty.render(self.dtype, target.elem);
        let ssa = self.pure_axes(
            format!("stablehlo.concatenate {names}, dim = {batch} : ({types}) -> {result}"),
            axes,
        );
        let value = Value {
            ssa,
            ty,
            elem: target.elem,
        };
        if let Some((source, indices)) = selection {
            self.remember_pointwise(
                &value.ssa,
                &value,
                Pointwise::Gather(source, batch, indices),
            );
        } else {
            self.remember_pointwise(&value.ssa, &value, Pointwise::Concat(parts, batch));
        }
        value
    }

    /// Keep gathered chunks intact. Inlining them into later fusions can cost
    /// more than referring to the existing selection.
    pub(super) fn coalesce_input_slices(&mut self, mut parts: &[Value], axes: &Axes) -> Vec<Value> {
        let mut output = Vec::with_capacity(parts.len());
        while let Some(first) = parts.first() {
            let is_slice = |v| matches!(self.selection_producer(v), Some(Pointwise::Slice(..)));
            let is_fill = |v: &Value| {
                v.ty == first.ty
                    && matches!(self.selection_producer(v), Some(Pointwise::Broadcast(..)))
            };
            let (len, block) = if is_slice(first) {
                let len = parts.iter().take_while(|v| is_slice(v)).count();
                let block =
                    self.static_selections(&parts[..len], true)
                        .and_then(|(source, indices)| {
                            self.assemble_selection(&source, &indices, axes.clone())
                        });
                (len, block)
            } else if self.target == crate::Target::Cpu
                && axes.batch == 0
                && shape(&first.ty).len() == 1
                && is_fill(first)
            {
                let len = parts.iter().take_while(|v| is_fill(v)).count();
                (len, self.repeated_slice(&parts[..len], axes))
            } else {
                (1, None)
            };
            if let Some(value) = block {
                output.push(value);
            } else {
                output.extend_from_slice(&parts[..len]);
            }
            parts = &parts[len..];
        }
        output
    }

    /// Avoid the CPU fusion of many piecewise concatenations. Equal runs of
    /// adjacent entries expand in a single broadcast along the new inner axis.
    fn repeated_slice(&mut self, parts: &[Value], axes: &Axes) -> Option<Value> {
        let scalars = parts
            .iter()
            .map(|part| match self.selection_producer(part)? {
                Pointwise::Broadcast(x, _) if x.ty == MlirTy::Scalar => Some(x.clone()),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let (source, indices) = self.static_selections(&scalars, false)?;
        if !indices.windows(2).all(|pair| pair[0] + 1 == pair[1]) {
            return None;
        }
        let count = parts.len() as u64;
        let width = shape(&parts[0].ty)[0]?;
        let start = indices[0];
        let section = self.slice(&source, &[start], &[start + count], &[1]);
        let block = self.broadcast_in_dim(
            &section,
            &[0],
            MlirTy::Ranked(vec![Some(count), Some(width)]),
        );
        Some(self.reshape_axes(
            &block,
            MlirTy::Ranked(vec![Some(count * width)]),
            axes.clone(),
        ))
    }

    fn selection_producer(&self, value: &Value) -> Option<&Pointwise> {
        let mut op = &self.pointwise.get(&value.ssa)?.op;
        while let Pointwise::Reshape(input) = op {
            op = &self.pointwise.get(&input.ssa)?.op;
        }
        Some(op)
    }

    /// Recover ordered singleton slices without expanding compact multi-cell slices.
    /// `cat` retains the selected axis; a vector constructor inserts it.
    pub(super) fn static_selections(
        &self,
        elems: &[Value],
        keep_axis: bool,
    ) -> Option<(Value, Vec<u64>)> {
        if elems.len() < 2 {
            return None;
        }
        let axes = self.axes_of(&elems[0]);
        let axis = axes.batch;
        let mut source: Option<Value> = None;
        let mut indices = Vec::with_capacity(elems.len());
        for value in elems {
            if (!keep_axis && value.ty != elems[0].ty) || self.axes_of(value) != axes {
                return None;
            }
            let Pointwise::Slice(base, starts, limits, strides) = self.selection_producer(value)?
            else {
                return None;
            };
            let index = *starts.get(axis)?;
            let dims = shape(&base.ty);
            let width = dims.get(axis).copied().flatten()?;
            let mut cell = dims.to_vec();
            if keep_axis {
                cell[axis] = Some(1);
            } else {
                cell.remove(axis);
            }
            if self.batch_rank(base) != axis
                || cell != shape(&value.ty)
                || limits.get(axis).copied() != index.checked_add(1)
                || strides.iter().any(|&s| s != 1)
                || dims.iter().enumerate().any(|(d, &n)| {
                    n.is_none() || (d != axis && (starts[d] != 0 || Some(limits[d]) != n))
                })
                || index >= width
                || i64::try_from(index).is_err()
                || (matches!(self.dtype, Dtype::F32) && i32::try_from(index).is_err())
                || source.as_ref().is_some_and(|s| s != base)
            {
                return None;
            }
            source.get_or_insert_with(|| base.clone());
            indices.push(index);
        }
        Some((source?, indices))
    }

    /// Identify a read of one cell of a real vector, including a scalar
    /// taken from a one-element gather.
    fn scalar_read(&self, value: &Value) -> Option<(&Value, u64, u64)> {
        let mut op = self.selection_producer(value)?;
        loop {
            let (base, index) = match op {
                Pointwise::Slice(base, start, end, strides)
                    if strides == &[1] && start[0].checked_add(1) == Some(end[0]) =>
                {
                    (base, start[0])
                }
                Pointwise::Gather(base, 0, indices) if indices.len() == 1 => (base, indices[0]),
                _ => return None,
            };
            let [Some(width)] = shape(&base.ty) else {
                return None;
            };
            if self.batch_rank(base) != 0 || index >= *width {
                return None;
            }
            if *width > 1 {
                return Some((base, index, *width));
            }
            op = self.selection_producer(base)?;
        }
    }

    /// Reading several short vectors cell by cell creates large GPU fusions.
    /// Join the sources once and gather in destination order. Keep any sums
    /// at repeated positions as computed scalars at the end of the pool.
    fn gather_point_reads(&mut self, values: &[Value]) -> Option<Value> {
        if self.target != crate::Target::Gpu {
            return None;
        }
        let mut offsets = HashMap::new();
        let mut parts = Vec::new();
        let mut indices = Vec::with_capacity(values.len());
        let mut extra = Vec::new();
        let mut size = 0u64;
        for v in values {
            if let Some((base, index, width)) = self.scalar_read(v) {
                let offset = *offsets.entry(&base.ssa).or_insert_with(|| {
                    parts.push(base.clone());
                    let start = size;
                    size += width;
                    start
                });
                indices.push(offset + index);
            } else {
                extra.push((indices.len(), v.clone()));
                indices.push(0);
            }
            // Skip scattered reads from large arrays and sparsely filled results.
            if size > 4 * values.len() as u64
                || extra.len() * 4 > values.len()
                || parts.len() * 4 > values.len()
            {
                return None;
            }
        }
        if matches!(self.dtype, Dtype::F32) && size + extra.len() as u64 > i32::MAX as u64 {
            return None;
        }
        if extra.is_empty() && parts.len() == 1 {
            return self.gather_selection(&parts[0], &indices);
        }
        if !extra.is_empty() {
            let mut cells = Vec::with_capacity(extra.len());
            for (position, cell) in extra {
                indices[position] = size;
                size += 1;
                cells.push(cell);
            }
            parts.push(self.vector(&cells));
        }
        let axes = Axes {
            batch: 0,
            layers: vec![1],
        };
        let pool = self.concatenate_parts(parts, 0, tensor(vec![Some(size)]), axes);
        self.gather_selection(&pool, &indices)
    }

    /// A dense scatter sum can read a different cell of the same computed
    /// tensor in each update. Gather those cells in destination order, keeping
    /// the final addition on the original side of each scalar expression.
    pub(crate) fn gather_point_sums(&mut self, values: &[Value]) -> Option<Value> {
        if let Some(joined) = self.gather_point_reads(values) {
            return Some(joined);
        }
        let mut left = Vec::with_capacity(values.len());
        let mut right = Vec::with_capacity(values.len());
        for v in values {
            let Pointwise::Binary(op, a, b) = &self.pointwise.get(&v.ssa)?.op else {
                return None;
            };
            if op != "stablehlo.add" {
                return None;
            }
            left.push(a.clone());
            right.push(b.clone());
        }
        if let Some((source, indices)) = self.static_selections(&right, false) {
            let b = self.gather_selection(&source, &indices)?;
            let a = self
                .gather_point_reads(&left)
                .unwrap_or_else(|| self.vector(&left));
            return Some(self.add(&a, &b));
        }
        let (source, indices) = self.static_selections(&left, false)?;
        let a = self.gather_selection(&source, &indices)?;
        let b = self
            .gather_point_reads(&right)
            .unwrap_or_else(|| self.vector(&right));
        Some(self.add(&a, &b))
    }

    /// Gather from inputs or long vectors of scalar views. Short computed
    /// selections keep their concat boundary for reduction packing.
    pub(super) fn assemble_selection(
        &mut self,
        source: &Value,
        indices: &[u64],
        axes: Axes,
    ) -> Option<Value> {
        let long_vector =
            !self.restrict_enzyme_compatible && axes.layers == [1] && indices.len() >= 16;
        if !long_vector && !self.is_input_view(source) {
            return None;
        }
        let gathered = self.gather_selection(source, indices)?;
        Some(self.axes_view(&gathered, axes))
    }

    fn is_input_view(&self, source: &Value) -> bool {
        let mut root = source;
        while let Some(pointwise::Producer {
            op: Pointwise::Reshape(input),
            ..
        }) = self.pointwise.get(&root.ssa)
        {
            if input.ty != root.ty {
                return false;
            }
            root = input;
        }
        // Mode builders reserve %argN for ABI inputs. Generated operations and
        // region arguments use numeric names, so bind() alone proves nothing.
        root.ssa
            .strip_prefix("%arg")
            .is_some_and(|suffix| !suffix.is_empty() && suffix.bytes().all(|c| c.is_ascii_digit()))
    }

    fn gather_selection(&mut self, source: &Value, indices: &[u64]) -> Option<Value> {
        let index = self.folded_constant(
            indices.iter().map(|&i| Scalar::Int(i as i64)).collect(),
            tensor(vec![Some(indices.len() as u64)]),
            Axes::default(),
        )?;
        Some(self.gather_axis(source, &index, 0, 0))
    }
}
