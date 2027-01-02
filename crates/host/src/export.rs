//! Explicit query ABI and host metadata, using the existing StableHLO builder.

use std::collections::{HashMap, HashSet};

use flatppl_core::query::{Component as Selector, component};
use flatppl_core::{
    Call, CallHead, Dim, Idx, Module, Node, NodeId, Phase, RefNs, Scalar, Symbol, Type,
};
use flatppl_stablehlo::{
    BatchSpec, Dtype, ElemKind, EmitError, EmitOptions, Emitter, Lowered, MlirTy, RulePolicy,
    Value, check_query_inputs_for_dtype, mlir_type_of, optimise_query_with_rules,
};
use serde::Serialize;

#[derive(Serialize)]
pub struct Export {
    pub stablehlo: String,
    pub entry_point: &'static str,
    pub inputs: Vec<Field>,
    pub output: Schema,
    pub multiple_outputs: bool,
    pub output_names: Vec<Option<String>>,
    /// Host batch dimensions precede every result's authored cell dimensions.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub batch_shape: Vec<u64>,
    /// Device-side error status, separate from the authored output structure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_status: Option<RuntimeStatus>,
    /// Run this zero-input query once per binding and check its runtime status.
    /// Pass its tensor results in order after the leaves of `inputs` on every
    /// score call. They are shared across any batch dimensions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preparation: Option<Box<Export>>,
}

#[derive(Serialize)]
pub struct RuntimeStatus {
    pub index: usize,
    pub dtype: &'static str,
    pub shape: Vec<u64>,
    /// Every nonzero code the status can report.
    pub codes: Vec<i64>,
}

#[derive(Serialize)]
pub struct Field {
    pub name: String,
    pub value: Schema,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Schema {
    Tensor {
        index: usize,
        dtype: &'static str,
        shape: Vec<u64>,
        value_type: String,
    },
    Record {
        fields: Vec<Field>,
    },
    Table {
        fields: Vec<Field>,
        rows: u64,
    },
    Tuple {
        items: Vec<Schema>,
    },
}

type InputPath = (Symbol, Vec<Selector>);

struct Leaf {
    node: NodeId,
    ty: MlirTy,
    elem: ElemKind,
}

pub fn emit_query(
    mut module: Module,
    source: Option<&Module>,
    options: &EmitOptions,
    batch: Option<&BatchSpec>,
    rules: &RulePolicy,
    chart_density: bool,
    summaries: &[String],
) -> Result<Export, EmitError> {
    let dtype = options.dtype;
    flatppl_determinizer::is_flatpdl_with_options(&module, &options.lowering_options()).map_err(
        |errors| {
            EmitError::whole(
                errors
                    .into_iter()
                    .map(|e| e.reason)
                    .collect::<Vec<_>>()
                    .join("; "),
            )
        },
    )?;
    // The emitter reads fixed operands through one ref hop (`Emitter::resolve_ref_one`).
    flatppl_determinizer::resolve_alias_chains(&mut module);
    let mut output_node = binding(&module, "outputs")
        .ok_or_else(|| EmitError::whole("declare at least one output"))?;
    let input_nodes = binding(&module, "inputs")
        .map(|id| signature(&module, id))
        .unwrap_or_default();
    let mut names = HashSet::new();
    // An alias and its target are one object (§04), so they share a position.
    let mut targets = HashSet::new();
    let mut declared = Vec::new();
    for node in input_nodes {
        let Node::Ref(r) = module.node(node) else {
            return Err(EmitError::at(node, "each input must name a binding"));
        };
        if r.ns != RefNs::SelfMod
            || !names.insert(r.name)
            || module
                .alias_target(r.name)
                .is_some_and(|t| !targets.insert(t))
        {
            return Err(EmitError::at(
                node,
                "each input must name a distinct local binding",
            ));
        }
        // An alias names its target's construct (§04); the input keeps its name.
        let rhs = module
            .binding(
                module
                    .alias_target(r.name)
                    .ok_or_else(|| EmitError::at(node, "input binding is absent"))?,
            )
            .rhs;
        if !builtin(&module, rhs, "elementof") && module.phase_of(rhs) != Some(Phase::Fixed) {
            return Err(EmitError::at(
                rhs,
                "an input must be an elementof leaf or a fixed value",
            ));
        }
        declared.push((module.resolve(r.name).to_string(), node));
    }
    // Source products append directions to the input signature. Keep the
    // prepared tensors last in the physical ABI, after all directions.
    if let Some(first) = summaries.first()
        && let Some(start) = declared.iter().position(|(name, _)| name == first)
        && start + summaries.len() < declared.len()
    {
        declared[start..].rotate_left(summaries.len());
    }
    check_query_inputs_for_dtype(&module, &[output_node], &names, &[], dtype)?;
    // Canonicalization may inline output bindings. Describe their authored names.
    let source = source.unwrap_or(&module);
    let declared_output = binding(source, "outputs")
        .ok_or_else(|| EmitError::whole("declare at least one output"))?;
    let multiple_outputs = builtin(source, declared_output, "tuple");
    let output_names = signature(source, declared_output)
        .iter()
        .map(|node| match source.node(*node) {
            Node::Ref(r) if r.ns == RefNs::SelfMod => Some(source.resolve(r.name).into()),
            _ => None,
        })
        .collect();
    let roots = input_roots(&module, &names);
    let mut arguments = Vec::new();
    let mut inputs = Vec::new();
    for (name, node) in &declared {
        let ty = inferred(&module, *node)?;
        let value = layout(&mut module, *node, ty, &roots, true, dtype, &mut arguments)?;
        inputs.push(Field {
            name: name.clone(),
            value,
        });
    }
    // A lookup varies only along axes of its own indices. Use the flattened
    // input positions, including any preceding record or tuple leaves.
    let mut batched;
    let extraction = if let Some(batch) = batch {
        batched = rules.clone();
        for field in &inputs {
            if let Schema::Tensor { index, .. } = field.value
                && arguments[index].elem == ElemKind::Int
                && let Some(axes) = batch.input_axes.get(index)
                && axes.iter().any(Option::is_some)
            {
                let shape = batch
                    .shape
                    .iter()
                    .zip(axes)
                    .map(|(&n, axis)| if axis.is_some() { n } else { 1 })
                    .collect();
                batched.set_input_batch(&field.name, shape);
            }
        }
        &batched
    } else {
        rules
    };
    if let Some((optimised, rhs)) = optimise_query_with_rules(&module, options, extraction) {
        module = optimised;
        output_node = rhs;
    }
    // Optimisation can rebuild portable annotations. Recover empty extents
    // on the final graph so the host schema and the emitter agree.
    if let Some(specialized) = flatppl_infer::specialize_empty_axes(&module) {
        module = specialized;
    }
    let output_type = inferred(&module, output_node)?;
    let mut results = Vec::new();
    let mut output = layout(
        &mut module,
        output_node,
        output_type,
        &roots,
        false,
        dtype,
        &mut results,
    )?;
    if results.is_empty() {
        return Err(EmitError::at(
            output_node,
            "the output has no tensor leaves",
        ));
    }

    let mut paths = HashMap::new();
    let mut values = HashMap::new();
    let mut args = Vec::new();
    for (index, leaf) in arguments.iter().enumerate() {
        let path = input_path(&module, leaf.node, &roots, &mut paths).ok_or_else(|| {
            EmitError::at(
                leaf.node,
                "cannot map an input leaf to its declared argument",
            )
        })?;
        let value = Value {
            ssa: format!("%arg{index}"),
            ty: leaf.ty.clone(),
            elem: leaf.elem,
        };
        args.push((value.ssa.clone(), value.ty.clone(), value.elem));
        values.insert(path, value);
    }
    let mut emitter = if batch.is_some_and(|batch| !batch.shape.is_empty()) {
        let mut emitter = Emitter::with_options_and_rules(&module, options, rules);
        emitter.lower_for_host_batch();
        emitter
    } else {
        Emitter::for_query_with_rules(&module, options, rules)
    };
    bind_inputs(
        &mut emitter,
        &module,
        &roots,
        &mut paths,
        &values,
        &declared,
        &inputs,
    );
    let result_nodes = results.iter().map(|leaf| leaf.node).collect::<Vec<_>>();
    let tensorize = batch.is_some_and(|b| !b.shape.is_empty())
        && arguments.iter().all(|leaf| !matches!(leaf.ty, MlirTy::Key))
        && emitter.can_tensorize_call(&result_nodes);
    let lower = |emitter: &mut Emitter<'_>,
                 node,
                 values: &HashMap<InputPath, Value>,
                 paths: &mut _,
                 chart_valid: &mut Option<Value>| {
        if !chart_density {
            return emitter.lower_node(node);
        }
        // The score is the first result. On rejected lanes all its
        // derivatives are zero, even if the safe score has a slope.
        if let Some(valid) = chart_valid.as_ref() {
            let value = emitter.lower_node(node)?;
            let zero = emitter.scalar(0.0);
            return Ok(emitter.select(valid, &value, &zero));
        }
        emitter.lower_chart_density(node, |e, valid| {
            *chart_valid = Some(valid.clone());
            // Select a finite free point before differentiating the chart.
            // Prepared summaries keep their original values.
            let mut safe_inputs = values.clone();
            let zero = e.scalar(0.0);
            for leaf in &arguments {
                let path = input_path(&module, leaf.node, &roots, paths).unwrap();
                if module.resolve(path.0) == declared[0].0 {
                    let value = safe_inputs.get_mut(&path).unwrap();
                    *value = e.select(valid, value, &zero);
                }
            }
            bind_inputs(e, &module, &roots, paths, &safe_inputs, &declared, &inputs);
        })
    };
    // A chart density binds its score's inputs to a finite point; the coupled
    // pass of an ODE output starts again from the declared arguments.
    let mut pass = 0;
    let returned = emitter.lower_outputs_with_ode_sensitivities(&result_nodes, |emitter| {
        if chart_density && pass > 0 {
            bind_inputs(
                emitter, &module, &roots, &mut paths, &values, &declared, &inputs,
            );
        }
        pass += 1;
        let mut chart_valid = None;
        results
            .iter()
            .map(|leaf| {
                let value = lower(emitter, leaf.node, &values, &mut paths, &mut chart_valid)?;
                if value.ty != leaf.ty || value.elem != leaf.elem {
                    return Err(EmitError::at(
                        leaf.node,
                        "emitted result type disagrees with the query schema",
                    ));
                }
                Ok(value)
            })
            .collect()
    })?;
    let runtime_status = emitter.runtime_status().map(|_| RuntimeStatus {
        index: returned.len(),
        dtype: match dtype {
            Dtype::F32 => "int32",
            Dtype::F64 => "int64",
        },
        shape: batch.map_or_else(Vec::new, |batch| batch.shape.clone()),
        codes: emitter.runtime_codes(),
    });
    let returned = returned.iter().collect::<Vec<_>>();
    let stablehlo = if let Some(batch) = batch {
        let primitives = emitter.tensorize_batched("main", &args, &returned, batch);
        // Validate and retain a complete scalar lowering before tensorizing.
        // Unsupported batch/cell combinations use the same scalar program.
        let mapped = emitter.finish_batched("main", &args, &returned, batch)?;
        let tensorized = if primitives.is_some() {
            primitives
        } else if tensorize {
            let mut e = Emitter::with_options_and_rules(&module, options, rules);
            e.lower_for_host_batch();
            e.set_runtime_batch_rank(batch.shape.len());
            let mut physical = Vec::new();
            let mut bound = HashMap::new();
            for (index, leaf) in arguments.iter().enumerate() {
                let path = input_path(&module, leaf.node, &roots, &mut paths).unwrap();
                let (input, internal) =
                    e.batch_input(&values[&path], batch, &batch.input_axes[index])?;
                physical.push((input.ssa, input.ty, input.elem));
                bound.insert(path, internal);
            }
            bind_inputs(
                &mut e, &module, &roots, &mut paths, &bound, &declared, &inputs,
            );
            let mut pass = 0;
            e.lower_outputs_with_ode_sensitivities(&result_nodes, |e| {
                if chart_density && pass > 0 {
                    bind_inputs(e, &module, &roots, &mut paths, &bound, &declared, &inputs);
                }
                pass += 1;
                let mut chart_valid = None;
                results
                    .iter()
                    .map(|leaf| lower(e, leaf.node, &bound, &mut paths, &mut chart_valid))
                    .collect()
            })
            .and_then(|values| {
                values
                    .iter()
                    .zip(&results)
                    .map(|(value, leaf)| {
                        let value = e.batch_output(value, batch);
                        let mut expected =
                            batch.shape.iter().copied().map(Some).collect::<Vec<_>>();
                        match &leaf.ty {
                            MlirTy::Scalar => {}
                            MlirTy::Ranked(dims) => expected.extend(dims),
                            _ => {
                                return Err(EmitError::at(
                                    leaf.node,
                                    "batched output requires a numeric tensor",
                                ));
                            }
                        }
                        if value.ty != MlirTy::Ranked(expected) || value.elem != leaf.elem {
                            return Err(EmitError::at(
                                leaf.node,
                                "batched result type disagrees with the query schema",
                            ));
                        }
                        Ok(value)
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .map(|values| e.finish("main", &physical, &values.iter().collect::<Vec<_>>()))
            .ok()
        } else {
            None
        };
        for field in &mut inputs {
            batch_schema(&mut field.value, batch, true)?;
        }
        batch_schema(&mut output, batch, false)?;
        tensorized.unwrap_or(mapped)
    } else {
        emitter.finish("main", &args, &returned)
    };
    Ok(Export {
        stablehlo,
        entry_point: "main",
        inputs,
        output,
        multiple_outputs,
        output_names,
        batch_shape: batch.map_or_else(Vec::new, |batch| batch.shape.clone()),
        runtime_status,
        preparation: None,
    })
}

pub(crate) fn emit_prepared(
    prepared: flatppl_determinizer::PreparedLikelihood,
    source: Option<&Module>,
    options: &EmitOptions,
    batch: Option<&BatchSpec>,
    rules: &RulePolicy,
    chart_density: bool,
) -> Result<Export, EmitError> {
    let once = rules.clone().with_evaluations(1);
    let preparation = emit_query(prepared.preparation, None, options, None, &once, false, &[])?;
    let outputs = match &preparation.output {
        Schema::Tuple { items } => items.as_slice(),
        single => std::slice::from_ref(single),
    };
    let summaries = &prepared.summaries;
    if !preparation.inputs.is_empty() || outputs.len() != summaries.len() {
        return Err(EmitError::whole("invalid fixed-data preparation signature"));
    }
    let mut score = emit_query(
        prepared.score,
        source,
        options,
        batch,
        rules,
        chart_density,
        summaries,
    )?;
    let declared = score
        .inputs
        .len()
        .checked_sub(summaries.len())
        .ok_or_else(|| EmitError::whole("the score lacks its summary inputs"))?;
    for ((field, name), output) in score.inputs[declared..].iter().zip(summaries).zip(outputs) {
        let (
            Schema::Tensor {
                index,
                dtype,
                shape,
                ..
            },
            Schema::Tensor {
                dtype: result_dtype,
                shape: result_shape,
                ..
            },
        ) = (&field.value, output)
        else {
            return Err(EmitError::whole("each prepared summary must be a tensor"));
        };
        if batch.is_some_and(|batch| batch.input_axes[*index].iter().any(Option::is_some)) {
            return Err(EmitError::whole(
                "prepared summaries must be unmapped across batch dimensions",
            ));
        }
        if field.name != *name || dtype != result_dtype || shape != result_shape {
            return Err(EmitError::whole(format!(
                "prepared summary {name} does not match its score argument"
            )));
        }
    }
    score.inputs.truncate(declared);
    score.preparation = Some(Box::new(preparation));
    Ok(score)
}

fn bind_inputs(
    emitter: &mut Emitter<'_>,
    module: &Module,
    roots: &Roots,
    paths: &mut HashMap<NodeId, Option<InputPath>>,
    values: &HashMap<InputPath, Value>,
    declared: &[(String, NodeId)],
    inputs: &[Field],
) {
    if declared.is_empty() {
        return;
    }
    // A declared aggregate has no tensor value. Bind its leaf projections,
    // including aliases and the output projections created by layout().
    for i in 0..module.node_count() {
        let node = NodeId::from_usize(i);
        if let Some(path) = input_path(module, node, roots, paths)
            && let Some(value) = values.get(&path)
        {
            emitter.bind(node, value.clone());
            if let Node::Call(call) = module.node(node)
                && matches!(call.head, CallHead::Builtin(head) if matches!(module.resolve(head), "get" | "get0"))
                && let [container, selector] = call.args.as_ref()
                && let Node::Lit(Scalar::Str(field)) = module.node(*selector)
            {
                emitter.bind_column(*container, field.to_string(), value.clone());
            }
        }
    }
    // A callable consumes a whole record or table, not only its projections.
    // Rebuild that structure from the declared schema once, retaining the
    // projection bindings above for callers that read individual leaves.
    for ((_, node), field) in declared.iter().zip(inputs) {
        let path = input_path(module, *node, roots, paths).expect("declared input path");
        if matches!(field.value, Schema::Tensor { .. }) {
            // Per-cell density builders resolve references before reading the tensor.
            let target = module.alias_target(path.0).expect("declared input binding");
            emitter.bind(module.binding(target).rhs, values[&path].clone());
        } else if matches!(field.value, Schema::Record { .. } | Schema::Table { .. }) {
            let Lowered::Record(fields) = input_value(&field.value, &path, values) else {
                unreachable!("record and table schemas lower to records")
            };
            for (name, value) in fields {
                emitter.bind_field(*node, name, value);
            }
        }
    }
}

fn input_value(schema: &Schema, path: &InputPath, values: &HashMap<InputPath, Value>) -> Lowered {
    match schema {
        Schema::Tensor { .. } => Lowered::Tensor(values[path].clone()),
        Schema::Record { fields } | Schema::Table { fields, .. } => Lowered::Record(
            fields
                .iter()
                .map(|field| {
                    let mut child = path.clone();
                    child.1.push(Selector::Field(field.name.clone()));
                    (
                        field.name.clone(),
                        input_value(&field.value, &child, values),
                    )
                })
                .collect(),
        ),
        Schema::Tuple { .. } => unreachable!("tuples cannot be record fields or table columns"),
    }
}

fn batch_schema(schema: &mut Schema, batch: &BatchSpec, input: bool) -> Result<(), EmitError> {
    match schema {
        Schema::Tensor { index, shape, .. } => {
            *shape = if input {
                batch.input_shape(shape, &batch.input_axes[*index])?
            } else {
                batch.shape.iter().chain(shape.iter()).copied().collect()
            };
        }
        Schema::Tuple { items } => {
            for item in items {
                batch_schema(item, batch, input)?;
            }
        }
        Schema::Record { fields } | Schema::Table { fields, .. } => {
            for field in fields {
                batch_schema(&mut field.value, batch, input)?;
            }
        }
    }
    Ok(())
}

fn binding(module: &Module, name: &str) -> Option<NodeId> {
    module
        .bindings()
        .find(|(_, b)| module.resolve(b.name) == name)
        .map(|(_, b)| b.rhs)
}

fn builtin(module: &Module, node: NodeId, name: &str) -> bool {
    matches!(module.node(node), Node::Call(c) if matches!(c.head, CallHead::Builtin(s) if module.resolve(s) == name))
}

fn signature(module: &Module, node: NodeId) -> Vec<NodeId> {
    if builtin(module, node, "tuple")
        && let Node::Call(c) = module.node(node)
    {
        c.args.to_vec()
    } else {
        vec![node]
    }
}

fn inferred(module: &Module, node: NodeId) -> Result<Type, EmitError> {
    module
        .type_of(node)
        .cloned()
        .ok_or_else(|| EmitError::at(node, "query value has no inferred type"))
}

fn dimension(node: NodeId, dim: Dim) -> Result<u64, EmitError> {
    match dim {
        Dim::Static(n) => Ok(n.into()),
        Dim::Dynamic => Err(EmitError::at(
            node,
            "the query interface requires a static input and output shape",
        )),
    }
}

fn layout(
    module: &mut Module,
    node: NodeId,
    ty: Type,
    roots: &Roots,
    input: bool,
    dtype: Dtype,
    leaves: &mut Vec<Leaf>,
) -> Result<Schema, EmitError> {
    match ty {
        Type::Record(fields) => {
            let mut result = Vec::new();
            for (name, ty) in fields.iter() {
                let name = module.resolve(*name).to_string();
                let child = project(
                    module,
                    node,
                    Selector::Field(name.clone()),
                    ty.clone(),
                    roots,
                    input,
                );
                result.push(Field {
                    name,
                    value: layout(module, child, ty.clone(), roots, input, dtype, leaves)?,
                });
            }
            Ok(Schema::Record { fields: result })
        }
        Type::Table { columns, nrows } => {
            let rows = dimension(node, nrows)?;
            let mut fields = Vec::new();
            for (name, ty) in columns.iter() {
                let name = module.resolve(*name).to_string();
                let column = match ty {
                    Type::Record(fields) => Type::Table {
                        columns: fields.clone(),
                        nrows,
                    },
                    ty => Type::Array {
                        shape: Box::new([nrows]),
                        elem: Box::new(ty.clone()),
                    },
                };
                let child = project(
                    module,
                    node,
                    Selector::Field(name.clone()),
                    column.clone(),
                    roots,
                    input,
                );
                fields.push(Field {
                    name,
                    value: layout(module, child, column, roots, input, dtype, leaves)?,
                });
            }
            Ok(Schema::Table { fields, rows })
        }
        Type::Tuple(items) => {
            let mut result = Vec::new();
            for (index, ty) in items.iter().enumerate() {
                let child = project(
                    module,
                    node,
                    Selector::Index(index),
                    ty.clone(),
                    roots,
                    input,
                );
                result.push(layout(
                    module,
                    child,
                    ty.clone(),
                    roots,
                    input,
                    dtype,
                    leaves,
                )?);
            }
            Ok(Schema::Tuple { items: result })
        }
        ty => {
            let (tensor, elem) = mlir_type_of(module, node, dtype)?;
            let shape = match &tensor {
                MlirTy::Scalar => Vec::new(),
                MlirTy::Key => vec![2],
                MlirTy::Ranked(dims) => dims
                    .iter()
                    .map(|d| {
                        d.ok_or_else(|| {
                            EmitError::at(node, "the query interface requires static tensor shapes")
                        })
                    })
                    .collect::<Result<_, _>>()?,
                MlirTy::Tuple(_) => {
                    return Err(EmitError::at(node, "tuple tensors must be flattened"));
                }
            };
            let kind = if tensor == MlirTy::Key {
                "uint64"
            } else {
                match (elem, dtype) {
                    (ElemKind::Bool, _) => "bool",
                    (ElemKind::Int, Dtype::F32) => "int32",
                    (ElemKind::Int, Dtype::F64) => "int64",
                    (ElemKind::Real, Dtype::F32) => "float32",
                    (ElemKind::Real, Dtype::F64) => "float64",
                    (ElemKind::Complex, Dtype::F32) => "complex64",
                    (ElemKind::Complex, Dtype::F64) => "complex128",
                }
            };
            let result = Schema::Tensor {
                index: leaves.len(),
                dtype: kind,
                shape,
                value_type: module.display_type(&ty),
            };
            leaves.push(Leaf {
                node,
                ty: tensor,
                elem,
            });
            Ok(result)
        }
    }
}

fn project(
    module: &mut Module,
    node: NodeId,
    selector: Selector,
    ty: Type,
    roots: &Roots,
    input: bool,
) -> NodeId {
    let mut node = node;
    while let Node::Ref(r) = module.node(node)
        && r.ns == RefNs::SelfMod
        && !roots.contains_key(&r.name)
        && let Some(binding) = module.binding_by_name(r.name)
    {
        node = module.binding(binding).rhs;
    }
    if !input && let Node::Call(c) = module.node(node) {
        match &selector {
            Selector::Field(name)
                if builtin(module, node, "record") || builtin(module, node, "table") =>
            {
                if let Some(field) = c.named.iter().find(|f| module.resolve(f.name) == name) {
                    return field.value;
                }
            }
            Selector::Index(index) if builtin(module, node, "tuple") => {
                if let Some(&value) = c.args.get(*index) {
                    return value;
                }
            }
            _ => {}
        }
    }
    let selector = module.alloc(Node::Lit(match selector {
        Selector::Field(name) => Scalar::Str(name.into()),
        Selector::Index(index) => Scalar::Int(index as i64 + 1),
    }));
    let get = flatppl_core::BuiltinId::Get;
    let child = module.alloc(Node::Call(Call {
        head: CallHead::Builtin(get),
        args: Box::new([node, selector]),
        named: Box::new([]),
        inputs: None,
    }));
    module.set_type(child, ty);
    if let Some(phase) = module.phase_of(node) {
        module.set_phase(child, phase);
    }
    child
}

/// Every name on a declared input's bare-name alias chain, mapped to the
/// declared name: an alias and its target are one object (§04), and the
/// argument keeps the name `inputs` lists.
type Roots = HashMap<Symbol, Symbol>;

fn input_roots(module: &Module, declared: &HashSet<Symbol>) -> Roots {
    declared
        .iter()
        .flat_map(|&root| {
            module
                .alias_chain(root)
                .into_iter()
                .map(move |name| (name, root))
        })
        .collect()
}

fn input_path(
    module: &Module,
    node: NodeId,
    roots: &Roots,
    memo: &mut HashMap<NodeId, Option<InputPath>>,
) -> Option<InputPath> {
    if let Some(path) = memo.get(&node) {
        return path.clone();
    }
    let path = match module.node(node) {
        Node::Ref(r) if r.ns == RefNs::SelfMod && roots.contains_key(&r.name) => {
            Some((roots[&r.name], Vec::new()))
        }
        Node::Ref(r) if r.ns == RefNs::SelfMod => module
            .binding_by_name(r.name)
            .and_then(|b| input_path(module, module.binding(b).rhs, roots, memo)),
        Node::Call(_) if builtin(module, node, "get") || builtin(module, node, "get0") => {
            component(module, node).and_then(|(base, selector)| {
                input_path(module, base, roots, memo).map(|(root, mut path)| {
                    path.push(selector);
                    (root, path)
                })
            })
        }
        _ => return None,
    };
    memo.insert(node, path.clone());
    path
}
