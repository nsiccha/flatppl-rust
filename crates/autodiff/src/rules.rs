use flatppl_core::BuiltinId;
use flatppl_core::graph;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

use egglog::ast::Literal;
use egglog::{CommandOutput, EGraph, Term, TermDag, TermId};
use flatppl_core::graph::special_functions_alias;
use flatppl_core::member::members::SpecialFunctions;
use flatppl_core::{Call, CallHead, Module, Node, NodeId};

use crate::{Emitter, Error, Step, affine_scan, contract, math, real, record, tensor};

pub(super) type RuleKey<'a> = (&'static str, &'a str, usize, usize);

pub(super) struct Rules<'a>(HashMap<RuleKey<'a>, Rc<Template>>);

type OwnedRuleKey = (&'static str, String, usize, usize);

thread_local! {
    // Templates depend only on the built-in rule and argument slot, across models.
    static TEMPLATES: RefCell<HashMap<OwnedRuleKey, Rc<Template>>> = RefCell::default();
}

/// Two templates can use the same coefficient for different directions.
#[derive(Eq, PartialEq, Hash)]
pub(super) struct NumericCall(BuiltinId, bool, Vec<Argument>);
#[derive(Eq, PartialEq, Hash)]
enum Argument {
    Node(NodeId),
    Binding(flatppl_core::Symbol),
    Real(u64),
    Integer(i64),
}

impl NumericCall {
    fn new(module: &Module, op: BuiltinId, mapped: bool, args: &[NodeId]) -> Self {
        let args = args
            .iter()
            .map(|&id| match module.node(id) {
                Node::Lit(flatppl_core::Scalar::Real(x)) => Argument::Real(x.to_bits()),
                Node::Lit(flatppl_core::Scalar::Int(x)) => Argument::Integer(*x),
                Node::Ref(r) if r.ns == flatppl_core::RefNs::SelfMod => Argument::Binding(r.name),
                _ => Argument::Node(id),
            })
            .collect();
        Self(op, mapped, args)
    }
}

pub(super) struct Template {
    dag: TermDag,
    root: TermId,
}

const PROGRAM: &str = concat!(
    include_str!("pullbacks.egg"),
    "\n",
    include_str!("transforms.egg"),
    "\n",
    include_str!("math.egg"),
    "\n",
    include_str!("array_math.egg"),
    "\n",
    include_str!("complex.egg"),
    "\n",
    include_str!("glm.egg"),
    "\n",
    include_str!("vector_scan.egg"),
    "\n",
    include_str!("spectral.egg")
);

/// Every key that a rewrite in the rule program defines, sorted.
///
/// A guard `:when ((R op arity))` over left-hand variables expands to one key
/// per ground fact of `R` in the program. Any other variable stays `None`.
pub(super) fn catalog() -> Result<Vec<crate::RuleKey>, Error> {
    use egglog::ast::{GenericAction, GenericCommand, GenericExpr, GenericFact, Parser};

    let commands = Parser::default()
        .get_program_from_string(Some("pullbacks.egg".into()), PROGRAM)
        .map_err(|e| Error::new(None, format!("egglog pullbacks: {e}")))?;
    let mut facts: HashMap<&str, Vec<&[GenericExpr<String, String>]>> = HashMap::new();
    for command in &commands {
        if let GenericCommand::Action(GenericAction::Expr(_, GenericExpr::Call(_, head, args))) =
            command
        {
            facts.entry(head.as_str()).or_default().push(args);
        }
    }
    let literal = |expr: &GenericExpr<String, String>| match expr {
        GenericExpr::Lit(_, Literal::String(value)) => Some(value.clone()),
        GenericExpr::Lit(_, Literal::Int(value)) => Some(value.to_string()),
        _ => None,
    };
    let mut keys = BTreeSet::new();
    for command in &commands {
        let GenericCommand::Rewrite(_, rewrite, _) = command else {
            continue;
        };
        let GenericExpr::Call(_, head, args) = &rewrite.lhs else {
            continue;
        };
        if matches!(&rewrite.rhs, GenericExpr::Call(_, rhs, _) if rhs == "Missing") {
            continue;
        }
        let (catalog, [op, arity, slot]) = (head.as_str(), args.as_slice()) else {
            continue;
        };
        let catalog = match catalog {
            "Pullback" => "Pullback",
            "Pushforward" => "Pushforward",
            _ => continue,
        };
        // Bind each guarded variable to the literals of one matching fact.
        let mut bindings = vec![HashMap::new()];
        for condition in &rewrite.conditions {
            let GenericFact::Fact(GenericExpr::Call(_, relation, pattern)) = condition else {
                continue;
            };
            let ground = facts.get(relation.as_str()).map_or(&[][..], Vec::as_slice);
            bindings = bindings
                .iter()
                .flat_map(|binding: &HashMap<&str, String>| {
                    ground.iter().filter_map(move |fact| {
                        let mut binding = binding.clone();
                        for (pattern, value) in pattern.iter().zip(fact.iter()) {
                            let value = literal(value)?;
                            match pattern {
                                GenericExpr::Var(_, name) => {
                                    if binding.get(name.as_str()).is_some_and(|v| *v != value) {
                                        return None;
                                    }
                                    binding.insert(name.as_str(), value);
                                }
                                _ if literal(pattern) == Some(value) => {}
                                _ => return None,
                            }
                        }
                        Some(binding)
                    })
                })
                .collect();
        }
        let resolve = |binding: &HashMap<&str, String>, expr| {
            literal(expr).or_else(|| match expr {
                GenericExpr::Var(_, name) => binding.get(name.as_str()).cloned(),
                _ => None,
            })
        };
        for binding in &bindings {
            let number = |expr| resolve(binding, expr).and_then(|value| value.parse().ok());
            keys.insert(crate::RuleKey {
                catalog,
                op: resolve(binding, op),
                arity: number(arity),
                slot: number(slot),
            });
        }
    }
    Ok(keys.into_iter().collect())
}

impl<'a> Rules<'a> {
    pub(super) fn load(keys: BTreeSet<RuleKey<'a>>) -> Result<Self, Error> {
        TEMPLATES.with_borrow_mut(|cache| {
            let mut rules = HashMap::new();
            let mut missing = BTreeSet::new();
            for key @ (catalog, op, arity, slot) in keys {
                if let Some(template) = cache.get(&(catalog, op.to_owned(), arity, slot)) {
                    rules.insert(key, Rc::clone(template));
                } else {
                    missing.insert(key);
                }
            }
            if !missing.is_empty() {
                for (key @ (catalog, op, arity, slot), template) in
                    missing.iter().copied().zip(Self::compile(&missing)?)
                {
                    let template = Rc::new(template);
                    if !template.is_missing() {
                        cache.insert((catalog, op.to_owned(), arity, slot), Rc::clone(&template));
                    }
                    rules.insert(key, template);
                }
            }
            Ok(Self(rules))
        })
    }

    fn compile(keys: &BTreeSet<RuleKey<'a>>) -> Result<Vec<Template>, Error> {
        let mut program = PROGRAM.to_owned();
        for (catalog, op, arity, slot) in keys {
            program.push_str(&format!("({catalog} {op:?} {arity} {slot})\n"));
        }
        if keys.iter().any(|(_, op, _, _)| {
            op.ends_with(" GLM log density")
                || op.starts_with("rowwise Categorical")
                || matches!(*op, "LKJ log density" | "LKJCholesky log density")
        }) {
            program.push_str("(run-schedule (saturate (run pullbacks)))\n");
        } else {
            program.push_str("(run pullbacks 4)\n");
        }
        for (catalog, op, arity, slot) in keys {
            program.push_str(&format!("(extract ({catalog} {op:?} {arity} {slot}))\n"));
        }
        let outputs = EGraph::default()
            .parse_and_run_program(Some("pullbacks.egg".into()), &program)
            .map_err(|e| Error::new(None, format!("egglog pullbacks: {e}")))?;
        let templates: Vec<_> = outputs
            .into_iter()
            .filter_map(|output| match output {
                CommandOutput::ExtractBest(dag, _, root) => Some(Template { dag, root }),
                _ => None,
            })
            .collect();
        if templates.len() != keys.len() {
            return Err(Error::new(
                None,
                "egglog returned an incomplete pullback table",
            ));
        }
        Ok(templates)
    }

    pub(super) fn get(&self, key: RuleKey<'a>) -> Option<&Template> {
        let template = self.0.get(&key)?;
        (!template.is_missing()).then_some(template.as_ref())
    }
}

impl Template {
    fn is_missing(&self) -> bool {
        matches!(self.dag.get(self.root), Term::App(head, _) if head == "Missing")
    }

    pub(super) fn instantiate(
        &self,
        emitter: &mut Emitter,
        step: &Step<'_>,
        bar: NodeId,
    ) -> Result<NodeId, Error> {
        if matches!(self.dag.get(self.root), Term::App(head, _) if head == "GammaShape") {
            return crate::gamma_shape::contribution(emitter, step, bar);
        }
        if let Some(guarded) = self.instantiate_in_support(emitter, step, bar)? {
            return Ok(guarded);
        }
        self.instantiate_plain(emitter, step, bar)
    }

    /// A log density is constant (-inf) outside the support of its variate, so its
    /// derivative there is 0. As jax.scipy.stats does, read the variate at an interior
    /// stand-in outside the support and select 0: the rule never sees log(x < 0).
    fn instantiate_in_support(
        &self,
        emitter: &mut Emitter,
        step: &Step<'_>,
        bar: NodeId,
    ) -> Result<Option<NodeId>, Error> {
        let Some(support) = step
            .law
            .and_then(flatppl_infer::distribution_scalar_support_of)
        else {
            return Ok(None);
        };
        let Some(&variate) = step.args.last() else {
            return Ok(None);
        };
        let same_shape = tensor::real_shape(&emitter.module, variate)
            .zip(tensor::real_shape(&emitter.module, step.node))
            .is_some_and(|(x, out)| x == out);
        if !same_shape {
            return Ok(None);
        }
        let elementwise =
            tensor::real_shape(&emitter.module, variate).is_some_and(|s| !s.is_empty());
        let call = if elementwise {
            tensor::broadcast
        } else {
            graph::call
        };
        let x = emitter.primal(variate);
        let m = &mut emitter.module;
        let zero = real(m, 0.0);
        let (inside, stand_in) = match support {
            flatppl_infer::ParamSet::PosReals => (call(m, BuiltinId::Gt, &[x, zero]), real(m, 1.0)),
            flatppl_infer::ParamSet::NonNegReals => {
                (call(m, BuiltinId::Ge, &[x, zero]), real(m, 1.0))
            }
            flatppl_infer::ParamSet::UnitInterval => {
                let one = real(m, 1.0);
                let low = call(m, BuiltinId::Ge, &[x, zero]);
                let high = call(m, BuiltinId::Le, &[x, one]);
                (call(m, BuiltinId::Land, &[low, high]), real(m, 0.5))
            }
            _ => return Ok(None),
        };
        let safe = call(m, BuiltinId::Ifelse, &[inside, x, stand_in]);
        let mut args = step.args.clone();
        *args.last_mut().unwrap() = safe;
        let guarded = Step {
            node: step.node,
            operator: step.operator,
            law: step.law,
            op: step.op,
            args,
            targets: step.targets.clone(),
            broadcast: step.broadcast,
        };
        // Every slot's contribution has the variate's cells here (same shape as the result).
        let contribution = self.instantiate_plain(emitter, &guarded, bar)?;
        let m = &mut emitter.module;
        let zero = real(m, 0.0);
        Ok(Some(call(
            m,
            BuiltinId::Ifelse,
            &[inside, contribution, zero],
        )))
    }

    fn instantiate_plain(
        &self,
        emitter: &mut Emitter,
        step: &Step<'_>,
        bar: NodeId,
    ) -> Result<NodeId, Error> {
        let mut values = Values {
            step,
            bar,
            pointwise: step.pointwise(&emitter.module),
            terms: HashMap::new(),
        };
        self.emit(self.root, emitter, &mut values).ok_or_else(|| {
            Error::new(
                Some(step.node),
                format!(
                    "cannot instantiate the `{}` pullback for these operands",
                    step.op
                ),
            )
        })
    }

    fn emit(&self, term: TermId, emitter: &mut Emitter, values: &mut Values<'_>) -> Option<NodeId> {
        if let Some(&node) = values.terms.get(&term) {
            return Some(node);
        }
        let Term::App(head, operands) = self.dag.get(term) else {
            return None;
        };
        let node = match (head.as_str(), operands.as_slice()) {
            ("WindowTranspose", [slot]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                crate::array_math::window_transpose(emitter, values.step, values.bar, slot)?
            }
            ("OrderPartial" | "GridWeight", [slot]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                if head == "OrderPartial" {
                    crate::array_math::order_partial(emitter, values.step, slot)?
                } else {
                    crate::array_math::grid_weight(emitter, values.step, slot)?
                }
            }
            ("BernsteinWeights" | "BernsteinSlope", []) => {
                crate::array_math::bernstein(emitter, values.step, head == "BernsteinSlope")?
            }
            ("StepMask", []) => crate::array_math::step_mask(emitter, values.step)?,
            ("DiagonalScatter", []) => {
                crate::array_math::diagonal_scatter(emitter, values.step, values.bar)?
            }
            ("Arg", [index]) => {
                let index = usize::try_from(self.int(*index)?).ok()?;
                emitter.primal(*values.step.args.get(index)?)
            }
            ("Out", []) => emitter.primal(values.step.node),
            ("ParticleScore", [index]) => {
                let index = usize::try_from(self.int(*index)?).ok()?;
                crate::particle::partial(emitter, values.step, index)?
            }
            ("Bar", []) => values.bar,
            ("ZeroOut", []) => emitter.zero_like(values.step.node).ok()?,
            ("Int", [value]) => tensor::int(&mut emitter.module, self.int(*value)?),
            ("Real", [value]) => {
                let Term::Lit(Literal::Float(value)) = self.dag.get(*value) else {
                    return None;
                };
                real(&mut emitter.module, value.0)
            }
            (
                "Unary" | "Binary" | "Ternary" | "MapUnary" | "MapBinary" | "MapTernary",
                [op, operands @ ..],
            ) => {
                let Term::Lit(Literal::String(op)) = self.dag.get(*op) else {
                    return None;
                };
                let op = egg_builtin(op)?;
                let children = operands
                    .iter()
                    .map(|id| self.emit(*id, emitter, values))
                    .collect::<Option<Vec<_>>>()?;
                let mapped = values.pointwise
                    || matches!(head.as_str(), "MapUnary" | "MapBinary" | "MapTernary");
                let key = emitter
                    .numeric_terms
                    .as_ref()
                    .map(|_| NumericCall::new(&emitter.module, op, mapped, &children));
                if let Some(node) = key
                    .as_ref()
                    .and_then(|k| emitter.numeric_terms.as_ref()?.get(k))
                {
                    *node
                } else {
                    let node = if mapped {
                        tensor::broadcast(&mut emitter.module, op, &children)
                    } else if let (BuiltinId::Rowstack | BuiltinId::Colstack, [value]) =
                        (op, children.as_slice())
                    {
                        tensor::restack(emitter, *value, op == BuiltinId::Colstack)
                    } else {
                        graph::call(&mut emitter.module, op, &children)
                    };
                    if let (Some(key), Some(terms)) = (key, &mut emitter.numeric_terms) {
                        terms.insert(key, node);
                    }
                    node
                }
            }
            ("SpecialUnary" | "SpecialBinary" | "MapSpecialUnary", [member, operands @ ..]) => {
                let Term::Lit(Literal::String(member)) = self.dag.get(*member) else {
                    return None;
                };
                let args = operands
                    .iter()
                    .map(|id| self.emit(*id, emitter, values))
                    .collect::<Option<Vec<_>>>()?;
                let broadcast = values.pointwise || head == "MapSpecialUnary";
                let module = flatppl_core::StdModule::SpecialFunctions;
                let flatppl_core::MemberId::SpecialFunctions(member) =
                    flatppl_core::MemberId::from_names(module.name(), module.version(), member)?
                else {
                    return None;
                };
                special_call(&mut emitter.module, member, args, broadcast)
            }
            ("Fill" | "MeanFill", [bar, slot]) => {
                let index = usize::try_from(self.int(*slot)?).ok()?;
                let primal = *values.step.args.get(index)?;
                let bar = self.emit(*bar, emitter, values)?;
                if head == "Fill" {
                    tensor::fill_like(emitter, bar, primal)?
                } else {
                    tensor::mean_pullback(emitter, bar, primal)?
                }
            }
            ("Pick", [bar, index]) => {
                let bar = self.emit(*bar, emitter, values)?;
                let index = tensor::int(&mut emitter.module, self.int(*index)?);
                graph::call(&mut emitter.module, BuiltinId::Get, &[bar, index])
            }
            ("RecordPick", [slot]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                record::pick(
                    emitter,
                    values.step.node,
                    values.bar,
                    slot,
                    values.step.operator?,
                )?
            }
            ("CatSlice" | "CatEmbed", [slot]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                if head == "CatSlice" {
                    tensor::cat_slice(emitter, values.bar, &values.step.args, slot)?
                } else {
                    tensor::cat_embed(emitter, values.bar, &values.step.args, slot)?
                }
            }
            ("StackPick", [index, columns]) => tensor::stack_pick(
                &mut emitter.module,
                values.bar,
                self.int(*index)?,
                self.int(*columns)? != 0,
            ),
            ("StackInsert", [slot, columns]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                let zero = emitter.zero_like(*values.step.args.get(slot)?).ok()?;
                tensor::stack_insert(
                    &mut emitter.module,
                    values.bar,
                    zero,
                    slot,
                    values.step.args.len(),
                    self.int(*columns)? != 0,
                )
            }
            ("Unstack", [columns]) => {
                let &[primal] = values.step.args.as_slice() else {
                    return None;
                };
                let (count, _) = tensor::nested_vector(&emitter.module, primal)?;
                tensor::unstack(emitter, values.bar, count, self.int(*columns)? != 0)
            }
            ("DropAxes", [bar]) => {
                let bar = self.emit(*bar, emitter, values)?;
                let [primal, leading, _] = *values.step.args.as_slice() else {
                    return None;
                };
                tensor::drop_added_axes(emitter, bar, primal, leading, values.step.node)?
            }
            ("PackRows", []) => {
                let (rows, _) = tensor::nested_vector(&emitter.module, values.step.node)?;
                crate::callbacks::pack_rows(&mut emitter.module, values.bar, rows)
            }
            ("PackColumn", [slot]) => {
                let matrix = tensor::restack(emitter, values.bar, false);
                tensor::stack_pick(&mut emitter.module, matrix, self.int(*slot)? + 1, true)
            }
            ("PackSeed", [slot]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                let primal = *values.step.args.get(slot)?;
                let zero = emitter.zero_like(primal).ok()?;
                let mut columns = vec![zero; values.step.args.len()];
                columns[slot] = values.bar;
                crate::callbacks::pack_vectors(&mut emitter.module, &columns)
            }
            ("ArrayPullback", [bar]) => {
                let bar = self.emit(*bar, emitter, values)?;
                tensor::array_pullback(emitter, bar, values.step)?
            }
            ("Scatter", [bar, base]) => {
                let bar = self.emit(*bar, emitter, values)?;
                let (&primal, selectors) = values.step.args.split_first()?;
                tensor::scatter(emitter, bar, primal, selectors, self.int(*base)?)?
            }
            ("ArrayShapePushforward", []) => {
                crate::array_transforms::pushforward(emitter, values.step, values.bar)?
            }
            ("ArrayShapePullback", [slot]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                crate::array_transforms::pullback(emitter, values.step, values.bar, slot)?
            }
            ("BetaShape", [slot]) => crate::beta_shape::contribution(
                emitter,
                values.step,
                values.bar,
                self.int(*slot)? == 1,
            )?,
            ("AirySlope", [argument]) => {
                let argument = self.emit(*argument, emitter, values)?;
                let module = &mut emitter.module;
                if values.pointwise {
                    let mut entries = Vec::new();
                    let x = crate::callbacks::callback_input(module, "airy_argument", &mut entries);
                    let body = crate::special::airy_slope(module, x);
                    let function = crate::callbacks::reify(module, body, entries);
                    graph::call(module, BuiltinId::Broadcast, &[function, argument])
                } else {
                    crate::special::airy_slope(module, argument)
                }
            }
            ("BesselOrder", [member, order, argument]) => {
                let Term::Lit(Literal::String(member)) = self.dag.get(*member) else {
                    return None;
                };
                let order = self.emit(*order, emitter, values)?;
                let argument = self.emit(*argument, emitter, values)?;
                crate::special::bessel_order(&mut emitter.module, order, argument, member)
            }
            ("BesselRealOrder", [member, order, argument]) => {
                let Term::Lit(Literal::String(member)) = self.dag.get(*member) else {
                    return None;
                };
                let order = self.emit(*order, emitter, values)?;
                let argument = self.emit(*argument, emitter, values)?;
                if values.pointwise {
                    return None;
                }
                let module = &mut emitter.module;
                if crate::bessel_range(module, values.step.args[1], 20.0, 64.0) {
                    crate::special::bessel_asymptotic_order(module, order, argument, member)
                } else if member == "bessel_y" {
                    crate::special::bessel_y_order(module, order, argument)
                } else {
                    crate::special::bessel_k_order(module, order, argument, member)
                }
            }
            ("CumulativeProduct", [forward]) => {
                let [input] = *values.step.args.as_slice() else {
                    return None;
                };
                crate::cumulative::product(emitter, input, values.bar, self.int(*forward)? != 0)?
            }
            ("CumulativeExtreme" | "CumulativeExtremeForward", [maximum]) => {
                let [input] = *values.step.args.as_slice() else {
                    return None;
                };
                tensor::cumulative_extreme(
                    emitter,
                    values.bar,
                    input,
                    values.step.node,
                    self.int(*maximum)? == 1,
                    head == "CumulativeExtremeForward",
                )?
            }
            ("LogSumExp", [forward]) => {
                let [input] = *values.step.args.as_slice() else {
                    return None;
                };
                tensor::logsumexp(
                    emitter,
                    input,
                    values.step.node,
                    values.bar,
                    self.int(*forward)? != 0,
                )?
            }
            ("ForwardCall", [name, slot]) => {
                let Term::Lit(Literal::String(name)) = self.dag.get(*name) else {
                    return None;
                };
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                let mut args: Vec<_> = values
                    .step
                    .args
                    .iter()
                    .map(|&id| emitter.primal(id))
                    .collect();
                *args.get_mut(slot)? = values.bar;
                graph::call(&mut emitter.module, egg_builtin(name)?, &args)
            }
            ("RowReduce", [op, matrix]) => {
                let Term::Lit(Literal::String(op)) = self.dag.get(*op) else {
                    return None;
                };
                let op = egg_builtin(op)?;
                let matrix = self.emit(*matrix, emitter, values)?;
                tensor::reduce_rows(&mut emitter.module, op, matrix)
            }
            ("FlattenRows" | "RestoreRows", [value, slot]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                let primal = *values.step.args.get(slot)?;
                let value = self.emit(*value, emitter, values)?;
                if let Some((rows, _)) = tensor::nested_vector(&emitter.module, primal) {
                    if head == "FlattenRows" {
                        tensor::restack(emitter, value, false)
                    } else {
                        crate::callbacks::pack_rows(&mut emitter.module, value, rows)
                    }
                } else {
                    value
                }
            }
            ("ProbabilityPropagation", [slot, forward, state, argument]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                let forward = self.int(*forward)? != 0;
                let state = self.emit(*state, emitter, values)?;
                let argument = self.emit(*argument, emitter, values)?;
                crate::probability_scan::propagate(
                    emitter,
                    values.step,
                    values.bar,
                    state,
                    argument,
                    slot,
                    forward,
                )?
            }
            ("MarkovScan", [slot, forward]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                if self.int(*forward)? == 0 {
                    crate::vector_scan::pullback(emitter, values.step, values.bar, slot)?
                } else {
                    crate::vector_scan::pushforward(emitter, values.step, values.bar, slot)?
                }
            }
            ("AffineScan", [initial, sequence, scale]) => {
                let initial = self.emit(*initial, emitter, values)?;
                let sequence = self.emit(*sequence, emitter, values)?;
                let scale = self.emit(*scale, emitter, values)?;
                affine_scan::scan(&mut emitter.module, initial, sequence, scale)
            }
            ("LaggedScan", [initial, states]) => {
                let shape = tensor::real_shape(&emitter.module, values.step.node)?;
                let &[flatppl_core::Dim::Static(length)] = shape else {
                    return None;
                };
                let initial = self.emit(*initial, emitter, values)?;
                let states = self.emit(*states, emitter, values)?;
                affine_scan::lag(&mut emitter.module, initial, states, length)
            }
            ("MathDot", [left, right]) => {
                let left = self.emit(*left, emitter, values)?;
                let right = self.emit(*right, emitter, values)?;
                math::dot(&mut emitter.module, left, right)
            }
            ("IndexedProduct", [slot, forward]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                let forward = self.int(*forward)? != 0;
                let call =
                    graph::expect_call(&emitter.module, values.step.node, BuiltinId::Aggregate)?;
                let contraction = contract::SumProduct::read(&emitter.module, &call.args)?;
                contraction.contribution(emitter, values.bar, slot, forward)?
            }
            ("PolynomialSlope", []) => {
                let [coefficients, x] = *values.step.args.as_slice() else {
                    return None;
                };
                math::polynomial_slope(emitter, coefficients, x)?
            }
            ("PolynomialBasis", []) => {
                let [coefficients, x] = *values.step.args.as_slice() else {
                    return None;
                };
                math::polynomial_basis(emitter, coefficients, x)?
            }
            ("SampleDegrees", []) => {
                let [primal] = *values.step.args.as_slice() else {
                    return None;
                };
                let degrees = math::sample_degrees(&emitter.module, primal)? as f64;
                real(&mut emitter.module, degrees)
            }
            ("ProductPartials", []) => {
                let [primal] = *values.step.args.as_slice() else {
                    return None;
                };
                math::product_partials(emitter, primal)?
            }
            ("IdentityLike", [slot]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                math::identity(emitter, *values.step.args.get(slot)?)?
            }
            ("ComplexExponentialPart", [slot, forward]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                let forward = self.int(*forward)? != 0;
                crate::linalg::complex_exponential_part(
                    emitter,
                    values.step,
                    values.bar,
                    slot,
                    forward,
                )?
            }
            ("EigenProjectionPart", [forward]) => {
                let forward = self.int(*forward)? != 0;
                crate::linalg::projection_part(emitter, values.step, values.bar, forward)?
            }
            ("SpectrumPart", [forward]) => {
                let forward = self.int(*forward)? != 0;
                crate::linalg::spectrum_part(emitter, values.step, values.bar, forward)?
            }
            ("FactorizationPart", [forward]) => {
                let forward = self.int(*forward)? != 0;
                crate::linalg::factorization_part(emitter, values.step, values.bar, forward)?
            }
            ("KronPart" | "FactorSolvePart", [slot, forward]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                let forward = self.int(*forward)? != 0;
                if head == "KronPart" {
                    crate::linalg::kron_part(emitter, values.step, values.bar, slot, forward)?
                } else {
                    crate::linalg::solve_part(emitter, values.step, values.bar, slot, forward)?
                }
            }
            ("MatrixExpFrechet", [base, direction]) => {
                let base = self.emit(*base, emitter, values)?;
                let direction = self.emit(*direction, emitter, values)?;
                math::matrix_exp_frechet(
                    emitter,
                    values.step.node,
                    values.step.args[0],
                    base,
                    direction,
                )?
            }
            ("SpectralProduct", [slot, forward]) => {
                let slot = usize::try_from(self.int(*slot)?).ok()?;
                let forward = self.int(*forward)? != 0;
                crate::spectral::product(emitter, values.step, values.bar, slot, forward)?
            }
            ("DetCofactors", []) => math::cofactors(emitter, values.step.args[0])?,
            ("TriangleHalf", [value]) => {
                let value = self.emit(*value, emitter, values)?;
                math::triangle_half(emitter, values.step.node, value)?
            }
            ("Symmetric", [value]) => {
                let value = self.emit(*value, emitter, values)?;
                math::symmetric(&mut emitter.module, value)
            }
            ("Insert", [index]) => {
                let index = self.int(*index)?;
                if emitter.module.type_of(values.step.node).is_some_and(|ty| {
                    tensor::nested_vector_type(ty).is_some()
                        || tensor::vector_of_arrays(ty).is_some()
                }) {
                    let slot = usize::try_from(index - 1).ok()?;
                    let zero = emitter.zero_like(*values.step.args.get(slot)?).ok()?;
                    tensor::insert_nested(
                        &mut emitter.module,
                        values.bar,
                        zero,
                        slot,
                        values.step.args.len(),
                    )
                } else {
                    let primal = *values.step.args.get(usize::try_from(index - 1).ok()?)?;
                    tensor::insert(emitter, values.bar, primal, index, values.step.args.len())?
                }
            }
            _ => return None,
        };
        values.terms.insert(term, node);
        Some(node)
    }

    fn int(&self, term: TermId) -> Option<i64> {
        match self.dag.get(term) {
            Term::Lit(Literal::Int(value)) => Some(*value),
            _ => None,
        }
    }
}

struct Values<'a> {
    step: &'a Step<'a>,
    bar: NodeId,
    pointwise: bool,
    terms: HashMap<TermId, NodeId>,
}

pub(super) fn special_call(
    module: &mut Module,
    member: SpecialFunctions,
    mut args: Vec<NodeId>,
    broadcast: bool,
) -> NodeId {
    let alias = special_functions_alias(module);
    let callee = flatppl_core::graph::member_ref(
        module,
        alias,
        flatppl_core::MemberId::SpecialFunctions(member),
    );
    if broadcast {
        args.insert(0, callee);
        return graph::call(module, BuiltinId::Broadcast, &args);
    }
    module.alloc(Node::Call(Call {
        head: CallHead::User(callee),
        args: args.into(),
        named: Vec::new().into(),
        inputs: None,
    }))
}

/// The built-in an op string in a rule names. A string that names no built-in
/// fails the rule, so the derivative refuses rather than build an unknown head.
fn egg_builtin(op: &str) -> Option<BuiltinId> {
    BuiltinId::from_name(op)
}
