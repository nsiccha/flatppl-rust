use flatppl_core::graph;
use flatppl_core::{BuiltinId, Dim};
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

use egglog::ast::Literal;
use egglog::{Term, TermDag, TermId};
use flatppl_core::graph::special_functions_alias;
use flatppl_core::member::members::SpecialFunctions;
use flatppl_core::{Call, CallHead, Module, Node, NodeId, Scalar};

use crate::{Emitter, Error, Step, affine_scan, contract, math, real, record, tensor};

use crate::rule_program;
pub(super) use crate::rule_program::{Key as RuleKey, Template};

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

static TABLE: &[(RuleKey<'static>, &str)] = include!(concat!(env!("OUT_DIR"), "/pullbacks.rs"));

// Preserve the full key in rule reports. Cache a single projection template
// when both arity and slot are variables in the egglog catalogue.
fn template_key(key: RuleKey<'_>) -> RuleKey<'_> {
    let generic = (key.0, key.1, 0, 0);
    if TABLE.binary_search_by(|(k, _)| k.cmp(&generic)).is_ok() {
        generic
    } else {
        key
    }
}

fn precompiled(key: RuleKey<'_>) -> Option<Template> {
    let index = TABLE
        .binary_search_by(|(candidate, _)| candidate.cmp(&key))
        .ok()?;
    let expr = egglog::ast::Parser::default()
        .get_expr_from_string(None, TABLE[index].1)
        .expect("generated derivative template");
    let mut dag = TermDag::default();
    let root = dag.expr_to_term(&expr);
    Some(Template { dag, root })
}

#[test]
fn cached_templates_match_egglog() {
    let keys = TABLE.iter().map(|(key, _)| *key).collect();
    let templates = rule_program::compile(&keys).unwrap();
    assert_eq!(templates.len(), TABLE.len());
    for (key, expected) in keys.into_iter().zip(templates) {
        let cached = precompiled(key).unwrap();
        assert_eq!(
            cached.dag.to_string(cached.root),
            expected.dag.to_string(expected.root),
            "{key:?}"
        );
    }
}

impl<'a> Rules<'a> {
    pub(super) fn load(keys: BTreeSet<RuleKey<'a>>) -> Result<Self, Error> {
        TEMPLATES.with_borrow_mut(|cache| {
            let mut rules = HashMap::new();
            let mut missing = BTreeSet::new();
            for key @ (catalog, op, arity, slot) in keys.into_iter().map(template_key) {
                if rules.contains_key(&key) {
                    continue;
                }
                let owned = (catalog, op.to_owned(), arity, slot);
                if let Some(template) = cache.get(&owned) {
                    rules.insert(key, Rc::clone(template));
                } else if let Some(template) = precompiled(key) {
                    let template = Rc::new(template);
                    cache.insert(owned, Rc::clone(&template));
                    rules.insert(key, template);
                } else {
                    missing.insert(key);
                }
            }
            if !missing.is_empty() {
                for (key @ (catalog, op, arity, slot), template) in missing
                    .iter()
                    .copied()
                    .zip(rule_program::compile(&missing).map_err(|e| Error::new(None, e))?)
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

    pub(super) fn get(&self, key: RuleKey<'a>) -> Option<&Template> {
        let template = self.0.get(&template_key(key))?;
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
        slot: usize,
        bar: NodeId,
    ) -> Result<NodeId, Error> {
        if let Some(guarded) = self.instantiate_in_support(emitter, step, slot, bar)? {
            return Ok(guarded);
        }
        self.instantiate_plain(emitter, step, slot, bar)
    }

    /// A log density is constant (-inf) outside the support of its variate, so its
    /// derivative there is 0. As jax.scipy.stats does, read the variate at an interior
    /// stand-in outside the support and select 0: the rule never sees log(x < 0).
    fn instantiate_in_support(
        &self,
        emitter: &mut Emitter,
        step: &Step<'_>,
        slot: usize,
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
        let Some(axes) = tensor::numeric_axes(&emitter.module, variate) else {
            return Ok(None);
        };
        // A shared observation can have fewer cells than its pointwise score.
        let elementwise = step.pointwise(&emitter.module);
        if !elementwise && tensor::real_axes(&emitter.module, step.node) != Some(axes) {
            return Ok(None);
        }
        let call = if elementwise || !axes.is_empty() {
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
                let low = if step.op == "Gamma log density" {
                    BuiltinId::Gt
                } else {
                    BuiltinId::Ge
                };
                (call(m, low, &[x, zero]), real(m, 1.0))
            }
            flatppl_infer::ParamSet::UnitInterval => {
                let one = real(m, 1.0);
                let (lo, hi) = if step.op == "Beta log density" {
                    (BuiltinId::Gt, BuiltinId::Lt)
                } else {
                    (BuiltinId::Ge, BuiltinId::Le)
                };
                let low = call(m, lo, &[x, zero]);
                let high = call(m, hi, &[x, one]);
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
        // Mask before reducing shared parameters back to their original shape.
        let contribution = self.instantiate_plain(emitter, &guarded, slot, bar)?;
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
        slot: usize,
        bar: NodeId,
    ) -> Result<NodeId, Error> {
        let mut values = Values {
            step,
            slot,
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
            ("ZeroArg", [index]) => {
                let index = usize::try_from(self.int(*index)?).ok()?;
                emitter.zero_like(*values.step.args.get(index)?).ok()?
            }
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
                if let Some(node) = fold(&mut emitter.module, op, mapped, &children) {
                    node
                } else if let Some(node) = (!mapped)
                    .then(|| emitter.bound_call(op, &children))
                    .flatten()
                {
                    node
                } else if let Some(node) = key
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
            (
                "SpecialUnary" | "SpecialBinary" | "SpecialTernary" | "MapSpecialUnary",
                [member, operands @ ..],
            ) => {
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
            ("VectorPick", []) => {
                let index = tensor::int(&mut emitter.module, values.slot as i64 + 1);
                graph::call(&mut emitter.module, BuiltinId::Get, &[values.bar, index])
            }
            ("RecordPick", []) => {
                let slot = values.slot;
                record::pick(
                    emitter,
                    values.step.node,
                    values.bar,
                    slot,
                    values.step.operator?,
                )?
            }
            ("CatSlice", []) => {
                let slot = values.slot;
                tensor::cat_slice(emitter, values.bar, &values.step.args, slot)?
            }
            ("StackPick", [columns]) => tensor::stack_pick(
                &mut emitter.module,
                values.bar,
                values.slot as i64 + 1,
                self.int(*columns)? != 0,
            ),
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
            ("PackColumn", []) => {
                let matrix = tensor::restack(emitter, values.bar, false);
                tensor::stack_pick(&mut emitter.module, matrix, values.slot as i64 + 1, true)
            }
            ("ArrayPullback", [bar]) => {
                let bar = self.emit(*bar, emitter, values)?;
                tensor::array_pullback(emitter, bar, values.step)?
            }
            ("CountAtLeast" | "InCategory", [base]) => {
                let &observed = values.step.args.last()?;
                let base = self.int(*base)?;
                let x = emitter.primal(observed);
                let m = &mut emitter.module;
                let lower = tensor::int(m, base);
                let mut inside = tensor::broadcast(m, BuiltinId::Ge, &[x, lower]);
                // A real observation must also be whole. Integer inputs need
                // no floating-point conversion, even for large counts.
                if tensor::real_axes(m, observed).is_some() {
                    let floor = tensor::broadcast(m, BuiltinId::Floor, &[x]);
                    let part = tensor::broadcast(m, BuiltinId::Sub, &[x, floor]);
                    let whole = tensor::broadcast(m, BuiltinId::Iszero, &[part]);
                    inside = tensor::broadcast(m, BuiltinId::Land, &[inside, whole]);
                }
                if head == "InCategory" {
                    let parameter = values.step.args[0];
                    let n = match tensor::real_shape(m, parameter) {
                        Some([Dim::Static(n)] | [_, Dim::Static(n)]) => *n,
                        _ => tensor::nested_vector(m, parameter)?.1,
                    };
                    let upper = tensor::int(m, base + i64::from(n));
                    let below = tensor::broadcast(m, BuiltinId::Lt, &[x, upper]);
                    inside = tensor::broadcast(m, BuiltinId::Land, &[inside, below]);
                }
                inside
            }
            ("CategoryIndex", [fallback, inside]) => {
                let observed = values.step.args[1];
                let x = emitter.primal(observed);
                let fallback = self.int(*fallback)?;
                let real = tensor::real_axes(&emitter.module, observed).is_some();
                // Row masks compare labels directly. Any outside integer
                // already compares unequal to every class.
                if fallback < 0 && !real {
                    x
                } else {
                    let inside = self.emit(*inside, emitter, values)?;
                    let m = &mut emitter.module;
                    let fallback = tensor::int(m, fallback);
                    let safe = tensor::broadcast(m, BuiltinId::Ifelse, &[inside, x, fallback]);
                    if real {
                        let floor = tensor::broadcast(m, BuiltinId::Floor, &[safe]);
                        tensor::broadcast(m, BuiltinId::Integer, &[floor])
                    } else {
                        safe
                    }
                }
            }
            ("Scatter", [bar, base]) => {
                let bar = self.emit(*bar, emitter, values)?;
                let (&primal, selectors) = values.step.args.split_first()?;
                tensor::scatter(emitter, bar, primal, selectors, self.int(*base)?)?
            }
            ("Gather", [bar, base]) => {
                let bar = self.emit(*bar, emitter, values)?;
                let op = if self.int(*base)? == 0 {
                    BuiltinId::Get0
                } else {
                    BuiltinId::Get
                };
                let args: Vec<_> = std::iter::once(bar)
                    .chain(
                        values
                            .step
                            .args
                            .get(2..)?
                            .iter()
                            .map(|&id| emitter.primal(id)),
                    )
                    .collect();
                graph::call(&mut emitter.module, op, &args)
            }
            ("ArrayShapePushforward", []) => {
                crate::array_transforms::pushforward(emitter, values.step, values.bar)?
            }
            ("ArrayShapePullback", []) => {
                let slot = values.slot;
                crate::array_transforms::pullback(emitter, values.step, values.bar, slot)?
            }
            ("GammaShape", []) => {
                crate::gamma_shape::contribution(emitter, values.step, values.bar)
            }
            ("BetaShape", [slot]) => crate::beta_shape::contribution(
                emitter,
                values.step,
                values.bar,
                self.int(*slot)? == 1,
            )?,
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
                let op = egg_builtin(name)?;
                literal_cell(&emitter.module, op, &args)
                    .unwrap_or_else(|| graph::call(&mut emitter.module, op, &args))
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
            ("SharedScan", [scan]) => emitter.scan_bar(values.step, values.bar, |emitter| {
                self.emit(*scan, emitter, values)
            })?,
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
            ("SpectralProduct", [forward]) => {
                let slot = values.slot;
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

/// Whether a value is real. A rule-built term has no type yet, so read its operands.
/// A complex or discrete operand keeps the identity, which the backend may fold
/// differently.
fn is_real(module: &Module, node: NodeId) -> bool {
    real_term(module, node, 0)
}

fn real_term(module: &Module, node: NodeId, depth: usize) -> bool {
    let (resolved, _) = graph::resolve_ref(module, node);
    if let Some(ty) = module.type_of(resolved) {
        return tensor::real_shape_of(ty).is_some();
    }
    let Node::Call(call) = module.node(resolved) else {
        return matches!(module.node(resolved), Node::Lit(Scalar::Real(_)));
    };
    if depth > 16 || !call.named.is_empty() {
        return false;
    }
    let (op, operands) = match (call.head.builtin(), call.args.as_ref()) {
        (Some(BuiltinId::Broadcast), [head, operands @ ..]) => match module.const_ref(*head) {
            Some(flatppl_core::ConstRef::Builtin(op)) => (op, operands),
            _ => return false,
        },
        (Some(op), operands) => (op, operands),
        _ => return false,
    };
    let operands = match op {
        BuiltinId::Add
        | BuiltinId::Sub
        | BuiltinId::Mul
        | BuiltinId::Divide
        | BuiltinId::Neg
        | BuiltinId::Exp
        | BuiltinId::Log
        | BuiltinId::Sqrt
        | BuiltinId::Sum
        | BuiltinId::Fill
        | BuiltinId::Vector => operands,
        BuiltinId::Ifelse => operands.get(1..).unwrap_or_default(),
        _ => return false,
    };
    operands.iter().all(|&operand| {
        (op == BuiltinId::Fill && matches!(module.node(operand), Node::Lit(Scalar::Int(_))))
            || real_term(module, operand, depth + 1)
    })
}

fn is_scalar_real(module: &Module, node: NodeId) -> bool {
    let (resolved, _) = graph::resolve_ref(module, node);
    matches!(module.node(resolved), Node::Lit(Scalar::Real(_)))
        || tensor::real_shape(module, resolved) == Some(&[])
}

fn literal(module: &Module, node: NodeId) -> Option<f64> {
    match module.node(node) {
        Node::Lit(Scalar::Real(value)) => Some(*value),
        _ => None,
    }
}

/// Fold identities whose operands are literals, so the derivative carries no
/// arithmetic with constant results. Derivatives are defined only at finite
/// values, so a zero factor removes its term.
fn fold(module: &mut Module, op: BuiltinId, mapped: bool, children: &[NodeId]) -> Option<NodeId> {
    let call = |module: &mut Module, op, args: &[NodeId]| {
        if mapped {
            tensor::broadcast(module, op, args)
        } else {
            graph::call(module, op, args)
        }
    };
    let number = |module: &Module, node| match module.node(node) {
        Node::Lit(Scalar::Real(value)) => Some((*value, true)),
        Node::Lit(Scalar::Int(value)) => Some((*value as f64, false)),
        _ => None,
    };
    match (op, children) {
        (BuiltinId::Mul, &[a, b]) => {
            for (unit, value) in [(a, b), (b, a)] {
                match literal(module, unit) {
                    Some(1.0) if is_real(module, value) => return Some(value),
                    Some(0.0) if is_scalar_real(module, value) => {
                        return Some(real(module, 0.0));
                    }
                    _ => {}
                }
            }
            None
        }
        (BuiltinId::Add, &[a, b]) => [(a, b), (b, a)]
            .into_iter()
            .find(|&(zero, value)| literal(module, zero) == Some(0.0) && is_real(module, value))
            .map(|(_, value)| value),
        (BuiltinId::Sub, &[a, b]) => {
            if literal(module, b) == Some(0.0) && is_real(module, a) {
                Some(a)
            } else if literal(module, a) == Some(0.0) && is_real(module, b) {
                Some(call(module, BuiltinId::Neg, &[b]))
            } else {
                None
            }
        }
        (BuiltinId::Divide, &[a, b]) => {
            (literal(module, b) == Some(1.0) && is_real(module, a)).then_some(a)
        }
        (BuiltinId::Neg, &[a]) => negated(module, a),
        (BuiltinId::Iszero, &[a]) => {
            let (value, _) = number(module, a)?;
            Some(module.alloc(Node::Lit(Scalar::Bool(value == 0.0))))
        }
        (BuiltinId::Ifelse, &[condition, yes, no]) => {
            let Node::Lit(Scalar::Bool(condition)) = *module.node(condition) else {
                return None;
            };
            // A broadcast keeps the shape of both branches.
            (!mapped || (literal(module, yes).is_some() && literal(module, no).is_some()))
                .then_some(if condition { yes } else { no })
        }
        _ => None,
    }
}

/// One cell of a vector literal at a literal index, such as a cell of a constant direction.
fn literal_cell(module: &Module, op: BuiltinId, args: &[NodeId]) -> Option<NodeId> {
    let (&[container, index], base) = (args, i64::from(op == BuiltinId::Get)) else {
        return None;
    };
    if !matches!(op, BuiltinId::Get | BuiltinId::Get0) {
        return None;
    }
    let Node::Lit(Scalar::Int(index)) = *module.node(index) else {
        return None;
    };
    let (container, _) = graph::resolve_ref(module, container);
    let vector = graph::expect_call(module, container, BuiltinId::Vector)?;
    if !vector.named.is_empty() {
        return None;
    }
    let cell = *vector.args.get(usize::try_from(index - base).ok()?)?;
    matches!(module.node(cell), Node::Lit(_)).then_some(cell)
}

/// The operand of a negation, scalar or broadcast.
fn negated(module: &Module, node: NodeId) -> Option<NodeId> {
    let Node::Call(call) = module.node(node) else {
        return None;
    };
    match (call.head.builtin()?, call.args.as_ref()) {
        (BuiltinId::Neg, &[value]) if call.named.is_empty() => Some(value),
        (BuiltinId::Broadcast, &[head, value])
            if call.named.is_empty()
                && module.const_ref(head)
                    == Some(flatppl_core::ConstRef::Builtin(BuiltinId::Neg)) =>
        {
            Some(value)
        }
        _ => None,
    }
}

struct Values<'a> {
    slot: usize,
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
