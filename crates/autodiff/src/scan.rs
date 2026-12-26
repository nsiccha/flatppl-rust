//! Differentiation through `scan`: the derivative of a scan is a scan of the same length.
//!
//! The forward product carries each state with its tangent. The reverse product runs a
//! scan over the reversed indices that reads the primal history as its tape. Both
//! differentiate the step body with the same rules, so the derivative size does not
//! depend on the number of steps.
//!
//! The derivative scans carry records. A tuple state enters them item by item, under
//! the internal field names `item1`, `item2`, …, and leaves them as a tuple: §03 keeps
//! a tuple out of a record.

use flatppl_core::BuiltinId;
use flatppl_core::graph;
use std::collections::{BTreeSet, HashMap, HashSet};

use flatppl_core::graph::build_record;
use flatppl_core::{
    BindingId, CallHead, Dim, Module, Node, NodeId, Ref, RefNs, Scalar, Symbol, Type,
};

use crate::{
    Boundary, Emitter, Error, Input, Key, Mode, Plan, Step, callbacks, record, recurrence, rules,
    tensor,
};

pub(super) const OP: &str = "scan";

/// Bring a recurrence into the form the scan step differentiates:
/// `reduce(f, xs, p)` is `scan(f, xs[1], xs[2:n], p)[n - 1]` (§04), and a broadcast field
/// projection of a table is the table's column.
pub(super) fn canonical(
    module: &mut Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
) -> Option<NodeId> {
    reduce_as_scan(module, inputs, node).or_else(|| table_column(module, inputs, node))
}

fn reduce_as_scan(
    module: &mut Module,
    inputs: &HashSet<BindingId>,
    node: NodeId,
) -> Option<NodeId> {
    let call = graph::expect_call(module, node, BuiltinId::Reduce)?;
    if !call.named.is_empty() {
        return None;
    }
    let [function, sequence, ref params @ ..] = *call.args else {
        return None;
    };
    let params = params.to_vec();
    let length = match module.type_of(sequence)? {
        Type::Array { shape, .. } => match **shape {
            [Dim::Static(n)] => n,
            _ => return None,
        },
        Type::Table {
            nrows: Dim::Static(n),
            ..
        } => *n,
        _ => return None,
    };
    let expected = module.type_of(node)?.clone();
    recurrence::callback(module, inputs, function)?;
    let mut staged = module.clone();
    let m = &mut staged;
    let one = tensor::int(m, 1);
    let first = at(m, sequence, one);
    let result = if length == 1 {
        first
    } else {
        let count = tensor::int(m, i64::from(length - 1));
        let zeros = graph::call(m, BuiltinId::Zeros, &[count]);
        let positions = graph::call(m, BuiltinId::Indicesof, &[zeros]);
        let rest = graph::call(m, BuiltinId::Get0, &[sequence, positions]);
        let args: Vec<_> = [function, first, rest].into_iter().chain(params).collect();
        let scan = graph::call(m, BuiltinId::Scan, &args);
        let last = tensor::int(m, i64::from(length - 1));
        at(m, scan, last)
    };
    typed(m, result, &expected)?;
    *module = staged;
    Some(result)
}

fn table_column(module: &mut Module, inputs: &HashSet<BindingId>, node: NodeId) -> Option<NodeId> {
    let call = graph::expect_call(module, node, BuiltinId::Broadcast)?;
    let [projection, table] = *call.args else {
        return None;
    };
    if !call.named.is_empty() {
        return None;
    }
    let Type::Table { columns, nrows } = module.type_of(table)? else {
        return None;
    };
    let (body, formals) = recurrence::callback(module, inputs, projection)?;
    let [formal] = *formals else {
        return None;
    };
    let [receiver, selector] = *graph::expect_call(module, body, BuiltinId::Get)?.args else {
        return None;
    };
    let (Node::Ref(receiver), Node::Lit(Scalar::Str(name))) =
        (module.node(receiver), module.node(selector))
    else {
        return None;
    };
    if *receiver != formal {
        return None;
    }
    let name = name.clone();
    let (_, cell) = columns
        .iter()
        .find(|(column, _)| module.resolve(*column) == name.as_ref())?;
    let ty = crate::table::column_type(cell, *nrows);
    if module.type_of(node) != Some(&ty) {
        return None;
    }
    let key = module.alloc(Node::Lit(Scalar::Str(name)));
    let column = at(module, table, key);
    module.set_type(column, ty);
    Some(column)
}

/// Infer the types of a new expression; it must have type `expected`.
fn typed(module: &mut Module, result: NodeId, expected: &Type) -> Option<()> {
    let (types, diagnostics) = flatppl_infer::infer_expression(module, result, &[]);
    if types.get(&result) != Some(expected)
        || diagnostics
            .iter()
            .any(|d| d.severity == flatppl_infer::Severity::Error)
    {
        return None;
    }
    for (node, ty) in types {
        if module.type_of(node).is_none() {
            module.set_type(node, ty);
        }
    }
    Some(())
}

/// The state of one scan step.
enum State {
    /// A scalar or fixed-shape tensor of real or complex values.
    Value(Type),
    /// A record of such values.
    Record(Vec<(Symbol, Type)>),
    /// A tuple of such values.
    Tuple(Vec<Type>),
}

pub(super) struct Scan {
    node: NodeId,
    body: NodeId,
    formals: Vec<Ref>,
    initial: NodeId,
    sequence: NodeId,
    /// The explicit parameters, then each captured query input.
    parameters: Vec<NodeId>,
    tuple_parameters: bool,
    /// How many of `parameters` the step's formals bind.
    formal_parameters: usize,
    /// The references through which the body captures the remaining parameters.
    captures: Vec<Ref>,
    state: State,
    element: Type,
    length: u32,
}

/// Whether a state of type `init` enters a scan whose steps return `state`.
///
/// The primal and type inference accept an integer initial state for a real step result
/// (`record(mean = 0)` for a real `mean`). AD follows them: the derivative scans carry
/// the promoted real state, and the integer initial value is its first entry.
fn init_promotes(init: &Type, state: &Type) -> bool {
    use flatppl_core::ScalarType::{Integer, Real};
    match (init, state) {
        (a, b) if a == b => true,
        (Type::Scalar(Integer), Type::Scalar(Real)) => true,
        (Type::Array { shape: a, elem: x }, Type::Array { shape: b, elem: y }) => {
            a == b && init_promotes(x, y)
        }
        (Type::Record(a), Type::Record(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|((n, x), (m, y))| n == m && init_promotes(x, y))
        }
        (Type::Tuple(a), Type::Tuple(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| init_promotes(x, y))
        }
        _ => false,
    }
}

fn scan_tensor(ty: &Type) -> bool {
    tensor::tangent_axes_of(ty).is_some_and(tensor::fixed)
}

impl Scan {
    pub(super) fn read(module: &Module, inputs: &HashSet<BindingId>, node: NodeId) -> Option<Self> {
        let call = graph::expect_call(module, node, BuiltinId::Scan)?;
        if !call.named.is_empty() {
            return None;
        }
        let [callback, initial, sequence, ref params @ ..] = *call.args else {
            return None;
        };
        if params.len() > 1 {
            return None;
        }
        let (length, state, row) = match module.type_of(node)? {
            Type::Table {
                columns,
                nrows: Dim::Static(length),
            } => (
                *length,
                State::Record(columns.to_vec()),
                Type::Record(columns.clone()),
            ),
            Type::Tuple(histories) => {
                let mut length = None;
                let mut items = Vec::with_capacity(histories.len());
                for history in histories.iter() {
                    let Type::Array { shape, elem } = history else {
                        return None;
                    };
                    let [Dim::Static(len)] = **shape else {
                        return None;
                    };
                    if length.replace(len).is_some_and(|other| other != len) {
                        return None;
                    }
                    items.push((**elem).clone());
                }
                (
                    length?,
                    State::Tuple(items.clone()),
                    Type::Tuple(items.into()),
                )
            }
            Type::Array { shape, elem } => {
                let [Dim::Static(length)] = **shape else {
                    return None;
                };
                (length, State::Value((**elem).clone()), (**elem).clone())
            }
            _ => return None,
        };
        let supported_state = match &state {
            State::Value(ty) => scan_tensor(ty),
            State::Record(fields) => fields.iter().all(|(_, ty)| scan_tensor(ty)),
            State::Tuple(items) => items.iter().all(scan_tensor),
        };
        let element = match module.type_of(sequence)? {
            Type::Array { shape, elem } if **shape == [Dim::Static(length)] => (**elem).clone(),
            Type::Table {
                columns,
                nrows: Dim::Static(rows),
            } if *rows == length => Type::Record(columns.clone()),
            _ => return None,
        };
        if length == 0 || !supported_state || !init_promotes(module.type_of(initial)?, &row) {
            return None;
        }
        let (body, formals) = recurrence::callback(module, inputs, callback)?;
        if formals.len() != 2 + params.len() || formals.iter().any(|arg| arg.ns != RefNs::Local) {
            return None;
        }
        let tuple = params.first().and_then(|&params| {
            callbacks::resolve_unpromoted(module, inputs, params)
                .and_then(|node| graph::expect_call(module, node, BuiltinId::Tuple))
        });
        let mut parameters = match tuple {
            Some(call) => call.args.to_vec(),
            None => params.to_vec(),
        };
        let formal_parameters = parameters.len();
        // A captured input is a parameter the body reads by name.
        let mut captures = Vec::new();
        for node in recurrence::captured_inputs(module, inputs, body) {
            let Node::Ref(reference) = module.node(node) else {
                return None;
            };
            captures.push(*reference);
            parameters.push(node);
        }
        if parameters.iter().any(|&p| {
            !module
                .type_of(p)
                .is_some_and(|ty| record::is_differentiable(ty) || record::is_passive(ty))
        }) {
            return None;
        }
        Some(Self {
            node,
            body,
            formals,
            initial,
            sequence,
            parameters,
            tuple_parameters: tuple.is_some(),
            formal_parameters,
            captures,
            state,
            element,
            length,
        })
    }

    pub(super) fn args(&self) -> Vec<NodeId> {
        [self.initial, self.sequence]
            .into_iter()
            .chain(self.parameters.iter().copied())
            .collect()
    }

    fn differentiable(&self, module: &Module, parameter: NodeId) -> bool {
        module
            .type_of(parameter)
            .is_some_and(|ty| !record::is_passive(ty) && record::is_differentiable(ty))
    }

    fn check_sequence(&self, active: bool) -> Result<(), Error> {
        if active && !scan_tensor(&self.element) {
            return Err(Error::new(
                Some(self.node),
                "a scan over table rows cannot differentiate its rows",
            ));
        }
        Ok(())
    }

    pub(super) fn pushforward(
        &self,
        emitter: &mut Emitter,
        step: &Step<'_>,
        tangents: &HashMap<Key, NodeId>,
    ) -> Result<NodeId, Error> {
        let tangent = |slot: usize| {
            step.targets[slot]
                .and_then(|key| tangents.get(&key))
                .copied()
        };
        let sequence_dot = tangent(1);
        self.check_sequence(sequence_dot.is_some())?;
        let starting_tangent = match tangent(0) {
            Some(node) => node,
            None => self.state_zero(&mut emitter.module),
        };
        let mut dots = Vec::new();
        for (i, &parameter) in self.parameters.iter().enumerate() {
            if self.differentiable(&emitter.module, parameter) {
                dots.push(match tangent(i + 2) {
                    Some(node) => node,
                    None => emitter.zero_like(parameter)?,
                });
            }
        }
        let m = &mut emitter.module;
        let starting_tangent = self.carried(m, starting_tangent);
        let initial = self.carried(m, self.initial);
        let symbols = Fields::new(m, self.parameters.len());
        let mut inputs = Vec::new();
        let carry = callbacks::callback_input(m, "ad_scan_forward_carry", &mut inputs);
        let item = callbacks::callback_input(m, "ad_scan_forward_item", &mut inputs);
        // Every parameter is differentiable or passive; the context exists with one.
        let context = (!self.parameters.is_empty())
            .then(|| callbacks::callback_input(m, "ad_scan_forward_context", &mut inputs));
        let differentiable = self.differentiable_symbols(m, &symbols);
        let mut context_fields = Vec::new();
        if context.is_some() {
            let params = named(m, &symbols.parameters, &self.parameters);
            context_fields.push((symbols.params, params));
        }
        if !differentiable.is_empty() {
            let param_tangents = named(m, &differentiable, &dots);
            context_fields.push((symbols.tangent, param_tangents));
        }
        let state = field(m, carry, symbols.state);
        let state_d = field(m, carry, symbols.tangent);
        let (time, time_d, sequence) = match sequence_dot {
            Some(dot) => {
                let time = field(m, item, symbols.time);
                let time_d = field(m, item, symbols.tangent);
                let both = record::build_named(
                    m,
                    BuiltinId::Table,
                    &[(symbols.time, self.sequence), (symbols.tangent, dot)],
                );
                (time, Some(time_d), both)
            }
            None => (item, None, self.sequence),
        };
        let mut args = Vec::new();
        let mut param_seeds = Vec::new();
        if let Some(context) = context {
            let params = field(m, context, symbols.params);
            args = fields(m, params, &symbols.parameters);
            if !differentiable.is_empty() {
                let param_tangents = field(m, context, symbols.tangent);
                param_seeds = fields(m, param_tangents, &differentiable);
            }
        }
        let mut seeds = self.spread(m, &[state_d]);
        seeds.extend(time_d);
        seeds.extend(param_seeds);
        let scope: Vec<_> = [carry, item].into_iter().chain(context).collect();
        let (primal, result, guard) = self.local_products(
            emitter,
            &[state, time],
            &args,
            &scope,
            sequence_dot.is_some(),
            Product::Forward(&seeds),
        )?;
        let m = &mut emitter.module;
        // The body was read into the carried record, so its one product is the tangent.
        let carried_tangent = result[0];
        let body = build_record(
            m,
            &[(symbols.state, primal), (symbols.tangent, carried_tangent)],
        );
        let body = if let Some(condition) = guard {
            let unchanged = build_record(m, &[(symbols.state, state), (symbols.tangent, state_d)]);
            graph::call(m, BuiltinId::Ifelse, &[condition, body, unchanged])
        } else {
            body
        };
        let function = callbacks::reify(m, body, inputs);
        let start = build_record(
            m,
            &[
                (symbols.state, initial),
                (symbols.tangent, starting_tangent),
            ],
        );
        let mut scan_args = vec![function, start, sequence];
        if context.is_some() {
            scan_args.push(build_record(m, &context_fields));
        }
        let scan = graph::call(m, BuiltinId::Scan, &scan_args);
        // The forward scan carries the primal state too: a bound primal scan reads it
        // there instead of running a second loop.
        let bound = m
            .bindings()
            .find_map(|(id, binding)| (binding.rhs == self.node).then_some(id));
        if !emitter.inline
            && let Some(binding) = bound
        {
            let states = field(m, scan, symbols.state);
            let states = match &self.state {
                State::Tuple(items) => {
                    let columns: Vec<_> = (1..=items.len())
                        .map(|i| {
                            let name = m.intern(&format!("item{i}"));
                            field(m, states, name)
                        })
                        .collect();
                    graph::call(m, BuiltinId::Tuple, &columns)
                }
                _ => states,
            };
            if let Some(ty) = m.type_of(self.node).cloned() {
                m.set_type(states, ty);
            }
            m.set_binding_rhs(binding, states);
        }
        let tangents = field(m, scan, symbols.tangent);
        Ok(match &self.state {
            State::Tuple(items) => {
                let columns: Vec<_> = (1..=items.len())
                    .map(|i| {
                        let name = m.intern(&format!("item{i}"));
                        field(m, tangents, name)
                    })
                    .collect();
                graph::call(m, BuiltinId::Tuple, &columns)
            }
            _ => tangents,
        })
    }

    /// Cotangents per argument slot: initial state, sequence, then each parameter.
    pub(super) fn pullback(
        &self,
        emitter: &mut Emitter,
        bar: NodeId,
        sequence_active: bool,
    ) -> Result<Vec<Option<NodeId>>, Error> {
        self.check_sequence(sequence_active)?;
        let state_zero = self.state_zero(&mut emitter.module);
        let mut parameter_zeros = Vec::new();
        for &parameter in &self.parameters {
            if self.differentiable(&emitter.module, parameter) {
                parameter_zeros.push(emitter.zero_like(parameter)?);
            }
        }
        let item_zero = if sequence_active {
            let m = &mut emitter.module;
            let one = tensor::int(m, 1);
            let first = at(m, self.sequence, one);
            emitter.module.set_type(first, self.element.clone());
            Some(emitter.zero_like(first)?)
        } else {
            None
        };
        let primal_scan = emitter.primal(self.node);
        let m = &mut emitter.module;
        let state_zero = self.carried(m, state_zero);
        let initial = self.carried(m, self.initial);
        let symbols = Fields::new(m, self.parameters.len());
        let differentiable = self.differentiable_symbols(m, &symbols);
        let mut inputs = Vec::new();
        let carry = callbacks::callback_input(m, "ad_scan_reverse_carry", &mut inputs);
        let tick = callbacks::callback_input(m, "ad_scan_reverse_index", &mut inputs);
        let context = callbacks::callback_input(m, "ad_scan_reverse_context", &mut inputs);

        let tape = self.history(m, primal_scan);
        let bars = self.history(m, bar);
        let times = match &self.element {
            Type::Record(columns) => history_columns(m, self.sequence, columns, None),
            _ => self.sequence,
        };
        let mut context_fields = Vec::new();
        if !self.parameters.is_empty() {
            let parameters = named(m, &symbols.parameters, &self.parameters);
            context_fields.push((symbols.params, parameters));
        }
        context_fields.extend([
            (symbols.tape, tape),
            (symbols.initial, initial),
            (symbols.times, times),
            (symbols.bar, bars),
        ]);
        let context_value = build_record(m, &context_fields);
        let context_tape = field(m, context, symbols.tape);
        let context_initial = field(m, context, symbols.initial);
        let context_times = field(m, context, symbols.times);
        let context_bar = field(m, context, symbols.bar);
        let context_params =
            (!self.parameters.is_empty()).then(|| field(m, context, symbols.params));
        let carry_state = field(m, carry, symbols.state);
        let carry_params = (!differentiable.is_empty()).then(|| field(m, carry, symbols.params));
        let one = tensor::int(m, 1);
        let previous = graph::call(m, BuiltinId::Sub, &[tick, one]);
        let safe = graph::call(m, BuiltinId::Max, &[previous, one]);
        let first = graph::call(m, BuiltinId::Equal, &[tick, one]);

        let mut previous_leaves = Vec::new();
        let mut incoming_leaves = Vec::new();
        for leaf in self.leaves(m) {
            let series = leaf.read(m, context_tape);
            let old = at(m, series, safe);
            let start = leaf.read(m, context_initial);
            previous_leaves.push(graph::call(m, BuiltinId::Ifelse, &[first, start, old]));
            let accumulated = leaf.read(m, carry_state);
            let cells = leaf.read(m, context_bar);
            let cell = at(m, cells, tick);
            incoming_leaves.push(graph::call(m, BuiltinId::Add, &[accumulated, cell]));
        }
        let state = self.assemble(m, &previous_leaves);
        let time = match &self.element {
            Type::Record(columns) => history_columns(m, context_times, columns, Some(tick)),
            _ => at(m, context_times, tick),
        };
        let args = match context_params {
            Some(params) => fields(m, params, &symbols.parameters),
            None => Vec::new(),
        };
        let incoming = self.assemble(m, &incoming_leaves);
        let (_, gradients, guard) = self.local_products(
            emitter,
            &[state, time],
            &args,
            &[carry, tick, context],
            sequence_active,
            Product::Reverse { seed: incoming },
        )?;
        let m = &mut emitter.module;
        let mut gradients = gradients.into_iter();
        let state_bar = gradients.next().ok_or_else(|| self.refused())?;
        let item_bar = if sequence_active {
            Some(gradients.next().ok_or_else(|| self.refused())?)
        } else {
            None
        };
        let types: Vec<_> = self
            .parameters
            .iter()
            .filter(|&&p| self.differentiable(m, p))
            .map(|&p| {
                m.type_of(p)
                    .and_then(record::tangent_type)
                    .ok_or_else(|| self.refused())
            })
            .collect::<Result<_, _>>()?;
        let mut body_fields = vec![(symbols.state, state_bar)];
        if let Some(carry_params) = carry_params {
            let mut params = Vec::new();
            for ((&name, adjoint), ty) in differentiable.iter().zip(gradients).zip(&types) {
                let accumulated = field(m, carry_params, name);
                params.push((name, add_like(m, ty, accumulated, adjoint)));
            }
            body_fields.push((symbols.params, build_record(m, &params)));
        }
        body_fields.extend(item_bar.map(|bar| (symbols.time, bar)));
        let body = build_record(m, &body_fields);
        let body = if let Some(condition) = guard {
            let mut unchanged = vec![(symbols.state, incoming)];
            unchanged.extend(carry_params.map(|params| (symbols.params, params)));
            if let Some(zero) = item_zero {
                unchanged.push((symbols.time, zero));
            }
            let unchanged = build_record(m, &unchanged);
            graph::call(m, BuiltinId::Ifelse, &[condition, body, unchanged])
        } else {
            body
        };
        let step = callbacks::reify(m, body, inputs);
        let zeros: Vec<_> = differentiable
            .iter()
            .copied()
            .zip(parameter_zeros)
            .collect();
        let mut start = vec![(symbols.state, state_zero)];
        if !zeros.is_empty() {
            start.push((symbols.params, build_record(m, &zeros)));
        }
        start.extend(item_zero.map(|zero| (symbols.time, zero)));
        let start = build_record(m, &start);
        let indices = graph::call(m, BuiltinId::Indicesof, &[self.sequence]);
        let reversed = graph::call(m, BuiltinId::Reverse, &[indices]);
        let scan = graph::call(m, BuiltinId::Scan, &[step, start, reversed, context_value]);
        let scan = emitter.primal(scan);
        let m = &mut emitter.module;
        let last = tensor::int(m, i64::from(self.length));
        // A terminal row needs only the carry, even for nested parameter
        // records. Sequence derivatives also read the full item history.
        let terminal = at(m, scan, last);
        let state = field(m, terminal, symbols.state);
        let mut result = vec![Some(self.returned(m, state))];
        result.push(if sequence_active {
            let items = field(m, scan, symbols.time);
            Some(graph::call(m, BuiltinId::Reverse, &[items]))
        } else {
            None
        });
        let params = if differentiable.is_empty() {
            None
        } else {
            Some(field(m, terminal, symbols.params))
        };
        let mut adjoints = differentiable.iter();
        for &parameter in &self.parameters {
            result.push(if self.differentiable(m, parameter) {
                adjoints
                    .next()
                    .zip(params)
                    .map(|(&name, params)| field(m, params, name))
            } else {
                None
            });
        }
        Ok(result)
    }

    /// A zero of the (promoted) state type, in the scan's own state form.
    fn state_zero(&self, module: &mut Module) -> NodeId {
        match &self.state {
            State::Value(ty) => zero_of(module, ty),
            State::Record(fields) => {
                let zeros: Vec<_> = fields
                    .iter()
                    .map(|(name, ty)| (*name, zero_of(module, ty)))
                    .collect();
                build_record(module, &zeros)
            }
            State::Tuple(items) => {
                let zeros: Vec<_> = items.iter().map(|ty| zero_of(module, ty)).collect();
                graph::call(module, BuiltinId::Tuple, &zeros)
            }
        }
    }

    fn refused(&self) -> Error {
        Error::new(
            Some(self.node),
            "cannot construct the local scan derivative",
        )
    }

    fn differentiable_symbols(&self, module: &Module, symbols: &Fields) -> Vec<Symbol> {
        self.parameters
            .iter()
            .zip(&symbols.parameters)
            .filter(|&(&parameter, _)| self.differentiable(module, parameter))
            .map(|(_, &name)| name)
            .collect()
    }

    /// The carried record's field names: the record state's own fields, or `item1`,
    /// `item2`, … for a tuple state. A value state has none.
    fn names(&self, module: &mut Module) -> Vec<Symbol> {
        match &self.state {
            State::Value(_) => Vec::new(),
            State::Record(fields) => fields.iter().map(|(name, _)| *name).collect(),
            State::Tuple(items) => (1..=items.len())
                .map(|i| module.intern(&format!("item{i}")))
                .collect(),
        }
    }

    fn leaves(&self, module: &mut Module) -> Vec<Leaf> {
        match &self.state {
            State::Value(_) => vec![Leaf(None)],
            _ => self
                .names(module)
                .into_iter()
                .map(|name| Leaf(Some(name)))
                .collect(),
        }
    }

    /// A carried state from its leaves.
    fn assemble(&self, module: &mut Module, leaves: &[NodeId]) -> NodeId {
        match &self.state {
            State::Value(_) => leaves[0],
            _ => {
                let names = self.names(module);
                let fields: Vec<_> = names.into_iter().zip(leaves.iter().copied()).collect();
                build_record(module, &fields)
            }
        }
    }

    /// A record state's scan history is a table. Only its numeric columns
    /// belong inside the record passed to the reverse step.
    fn history(&self, module: &mut Module, value: NodeId) -> NodeId {
        if let State::Record(columns) = &self.state {
            history_columns(module, value, columns, None)
        } else {
            self.carried(module, value)
        }
    }

    /// A state or cotangent as the derivative scans carry it: a tuple becomes
    /// a record of its items.
    fn carried(&self, module: &mut Module, value: NodeId) -> NodeId {
        let State::Tuple(items) = &self.state else {
            return value;
        };
        let fields: Vec<_> = (1..=items.len())
            .map(|i| {
                let name = module.intern(&format!("item{i}"));
                let index = tensor::int(module, i as i64);
                (name, item(module, value, index))
            })
            .collect();
        build_record(module, &fields)
    }

    /// A carried state in the scan's own state form.
    fn returned(&self, module: &mut Module, carried: NodeId) -> NodeId {
        if !matches!(self.state, State::Tuple(_)) {
            return carried;
        }
        let items: Vec<_> = self
            .names(module)
            .iter()
            .map(|&name| field(module, carried, name))
            .collect();
        graph::call(module, BuiltinId::Tuple, &items)
    }

    /// One argument per state item for a tuple state, else the state itself.
    fn spread(&self, module: &mut Module, values: &[NodeId]) -> Vec<NodeId> {
        let Some((&state, rest)) = values.split_first() else {
            return Vec::new();
        };
        let mut spread = match &self.state {
            State::Tuple(_) => self
                .names(module)
                .iter()
                .map(|&name| field(module, state, name))
                .collect(),
            _ => vec![state],
        };
        spread.extend(rest.iter().copied());
        spread
    }

    fn state_types(&self) -> Vec<Type> {
        match &self.state {
            State::Value(ty) => vec![ty.clone()],
            State::Record(fields) => vec![Type::Record(fields.clone().into())],
            State::Tuple(items) => items.clone(),
        }
    }

    /// The step body's primal and its product with respect to the state, the item when
    /// `item_active`, and each differentiable parameter, in that order.
    fn local_products(
        &self,
        emitter: &mut Emitter,
        state_time: &[NodeId; 2],
        parameters: &[NodeId],
        scope: &[NodeId],
        item_active: bool,
        product: Product<'_>,
    ) -> Result<(NodeId, Vec<NodeId>, Option<NodeId>), Error> {
        let refused = || self.refused();
        let mut module = emitter.module.clone();
        let originals: HashSet<_> = module.bindings().map(|(id, _)| id).collect();
        let state_types = self.state_types();
        let arity = state_types.len();
        let types: Vec<_> = state_types
            .iter()
            .cloned()
            .chain([self.element.clone()])
            .chain(
                self.parameters
                    .iter()
                    .map(|&p| module.type_of(p).cloned().ok_or_else(refused))
                    .collect::<Result<Vec<_>, _>>()?,
            )
            .collect();
        let first = tensor::int(&mut module, 1);
        // The state placeholder has the promoted state type: an integer initial value
        // would make the state passive inside the body.
        let zero = self.state_zero(&mut module);
        let states: Vec<_> = match &self.state {
            State::Tuple(items) => (1..=items.len())
                .map(|i| {
                    let index = tensor::int(&mut module, i as i64);
                    item(&mut module, zero, index)
                })
                .collect(),
            _ => vec![zero],
        };
        let base: Vec<_> = states
            .into_iter()
            .chain([at(&mut module, self.sequence, first)])
            .chain(self.parameters.iter().copied())
            .collect();
        let mut local = Vec::new();
        let mut boundary = Boundary::default();
        for ((i, ty), arg) in types.into_iter().enumerate().zip(base) {
            let wrt = if i < arity {
                true
            } else if i == arity {
                item_active
            } else {
                record::is_differentiable(&ty) && !record::is_passive(&ty)
            };
            let argument = graph::call(&mut module, BuiltinId::Identity, &[arg]);
            module.set_type(argument, ty);
            let value = recurrence::bind_value(&mut module, argument, "_ad_scan_argument")
                .ok_or_else(refused)?;
            let Node::Ref(reference) = module.node(value) else {
                return Err(refused());
            };
            let name = reference.name;
            let binding = module.binding_by_name(name).ok_or_else(refused)?;
            boundary.inputs.insert(binding);
            if wrt {
                boundary.wrt.push(Input {
                    name,
                    key: Key::Input(binding),
                    reference: value,
                });
            }
            local.push(value);
        }
        let state = match &self.state {
            State::Tuple(_) => graph::call(&mut module, BuiltinId::Tuple, &local[..arity]),
            _ => local[0],
        };
        let mut actuals = vec![state, local[arity]];
        let explicit = &local[arity + 1..arity + 1 + self.formal_parameters];
        if self.tuple_parameters {
            actuals.push(graph::call(&mut module, BuiltinId::Tuple, explicit));
        } else {
            actuals.extend(explicit.first());
        }
        let captured = &local[arity + 1 + self.formal_parameters..];
        let substitutions: Vec<_> = self
            .formals
            .iter()
            .copied()
            .zip(actuals)
            .chain(self.captures.iter().copied().zip(captured.iter().copied()))
            .collect();
        let body = recurrence::substitute(
            &mut module,
            &originals,
            self.body,
            &substitutions,
            &mut HashMap::new(),
            0,
        )
        .ok_or_else(refused)?;
        // A state-freezing branch must guard the complete local product. Masking
        // its seed still evaluates the inactive update (and can create 0 * NaN).
        let branches =
            graph::expect_call(&module, body, BuiltinId::Ifelse).map(|call| call.args.to_vec());
        let (body, guard) = match branches.as_deref() {
            Some(&[condition, update, unchanged]) if unchanged == state => {
                (update, Some(condition))
            }
            Some(&[condition, unchanged, update]) if unchanged == state => {
                let active = graph::call(&mut module, BuiltinId::Lnot, &[condition]);
                (update, Some(active))
            }
            _ => (body, None),
        };
        // The derivative scans carry a record, so a tuple step result is read item by
        // item into one.
        let body = if let State::Tuple(items) = &self.state {
            let fields: Vec<_> = (1..=items.len())
                .map(|i| {
                    let name = module.intern(&format!("item{i}"));
                    let index = tensor::int(&mut module, i as i64);
                    (name, item(&mut module, body, index))
                })
                .collect();
            build_record(&mut module, &fields)
        } else {
            body
        };
        // The body is a scoped graph root, including when it has no module binding.
        let (types, diagnostics) = flatppl_infer::infer_expression(&mut module, body, &[]);
        if let Some(diag) = diagnostics
            .into_iter()
            .find(|d| d.severity == flatppl_infer::Severity::Error)
        {
            return Err(Error::new(Some(self.node), diag.message));
        }
        for (node, ty) in types {
            module.set_type(node, ty);
        }
        let root = boundary.key(&module, body)?;
        let mut plan = Plan::new(&module, &boundary, None);
        plan.visit(root, 0)?;
        let mut inner = Emitter::new(&module, &boundary.inputs, None);
        inner.inline = true;
        let (mode, directions) = match product {
            Product::Forward(seeds) => (Mode::Jvp, seeds.to_vec()),
            Product::Reverse { seed } => (Mode::Vjp, vec![seed]),
        };
        let mut requests = BTreeSet::new();
        plan.collect_rules(mode, &mut requests);
        let rules = rules::Rules::load(requests)?;
        let derived = plan.product(&mut inner, &rules, &[root], &[body], &directions, mode)?;
        let actual: Vec<_> = self
            .spread(&mut inner.module, &state_time[..1])
            .into_iter()
            .chain([state_time[1]])
            .chain(parameters.iter().copied())
            .collect();
        let mut replacements: Vec<_> = local
            .iter()
            .zip(actual)
            .map(|(&arg, replacement)| {
                let Node::Ref(reference) = inner.module.node(arg) else {
                    unreachable!()
                };
                (*reference, replacement)
            })
            .collect();
        for &arg in scope {
            let Node::Ref(reference) = inner.module.node(arg) else {
                return Err(refused());
            };
            replacements.push((*reference, arg));
        }
        let mut shared = HashMap::new();
        let mut rewrite = |node| {
            recurrence::substitute(
                &mut inner.module,
                &originals,
                node,
                &replacements,
                &mut shared,
                0,
            )
            .ok_or_else(refused)
        };
        let primal = rewrite(body)?;
        let guard = guard.map(&mut rewrite).transpose()?;
        let mut derivative = derived
            .into_iter()
            .map(rewrite)
            .collect::<Result<Vec<_>, _>>()?;
        if matches!(product, Product::Reverse { .. }) && matches!(self.state, State::Tuple(_)) {
            // One adjoint per tuple item: gather them into the carried record.
            let items: Vec<_> = derivative.drain(..arity).collect();
            let names = self.names(&mut inner.module);
            let fields: Vec<_> = names.into_iter().zip(items).collect();
            derivative.insert(0, build_record(&mut inner.module, &fields));
        }
        let temporary: HashSet<_> = local
            .iter()
            .filter_map(|&arg| match module.node(arg) {
                Node::Ref(reference) => module.binding_by_name(reference.name),
                _ => None,
            })
            .collect();
        let retained = inner
            .module
            .bindings()
            .filter_map(|(id, _)| (!temporary.contains(&id)).then_some(id))
            .collect();
        inner.module.retain_bindings(&retained);
        emitter.module = inner.module;
        emitter.folded.extend(inner.folded);
        Ok((primal, derivative, guard))
    }
}

/// One state leaf: a field of a structured state, or the whole value state.
struct Leaf(Option<Symbol>);

impl Leaf {
    fn read(&self, module: &mut Module, value: NodeId) -> NodeId {
        match self.0 {
            Some(name) => field(module, value, name),
            None => value,
        }
    }
}

enum Product<'a> {
    Forward(&'a [NodeId]),
    Reverse { seed: NodeId },
}

struct Fields {
    state: Symbol,
    params: Symbol,
    tape: Symbol,
    initial: Symbol,
    times: Symbol,
    time: Symbol,
    bar: Symbol,
    tangent: Symbol,
    parameters: Vec<Symbol>,
}

impl Fields {
    fn new(module: &mut Module, arity: usize) -> Self {
        Self {
            state: module.intern("state"),
            params: module.intern("params"),
            tape: module.intern("tape"),
            initial: module.intern("initial"),
            times: module.intern("times"),
            time: module.intern("item"),
            bar: module.intern("bar"),
            tangent: module.intern("tangent"),
            parameters: (0..arity)
                .map(|i| module.intern(&format!("arg{i}")))
                .collect(),
        }
    }
}

fn named(module: &mut Module, names: &[Symbol], values: &[NodeId]) -> NodeId {
    let fields: Vec<_> = names.iter().copied().zip(values.iter().copied()).collect();
    build_record(module, &fields)
}

/// A zero with the type and axes of a scan cell.
fn zero_of(module: &mut Module, ty: &Type) -> NodeId {
    let zero = module.alloc(Node::Lit(Scalar::Real(0.0)));
    module.set_type(zero, Type::Scalar(flatppl_core::ScalarType::Real));
    if let Some(shape) = tensor::complex_axes_of(ty) {
        let value = graph::call(module, BuiltinId::Complex, &[zero, zero]);
        module.set_type(value, Type::Scalar(flatppl_core::ScalarType::Complex));
        if shape.is_empty() {
            return value;
        }
        let shape = shape
            .iter()
            .map(|dim| {
                let Dim::Static(n) = dim else {
                    unreachable!("fixed scan state")
                };
                tensor::int(module, i64::from(*n))
            })
            .collect::<Vec<_>>();
        let dims = graph::call(module, BuiltinId::Vector, &shape);
        return graph::call(module, BuiltinId::Fill, &[value, dims]);
    }
    let Some(shape) = tensor::real_shape_of(ty) else {
        return zero;
    };
    let dims: Vec<_> = shape
        .iter()
        .map(|dim| match dim {
            Dim::Static(n) => i64::from(*n),
            Dim::Dynamic => 0,
        })
        .collect();
    match dims.as_slice() {
        [] => zero,
        [n] => {
            let n = tensor::int(module, *n);
            graph::call(module, BuiltinId::Zeros, &[n])
        }
        _ => {
            let sizes: Vec<_> = dims.iter().map(|&n| tensor::int(module, n)).collect();
            let sizes = graph::call(module, BuiltinId::Vector, &sizes);
            graph::call(module, BuiltinId::Zeros, &[sizes])
        }
    }
}

/// `a + b` for two values of type `ty`, field by field for a record or tuple.
fn add_like(module: &mut Module, ty: &Type, a: NodeId, b: NodeId) -> NodeId {
    match ty {
        Type::Record(fields) => {
            let sums: Vec<_> = fields
                .iter()
                .map(|(name, ty)| {
                    let x = field(module, a, *name);
                    let y = field(module, b, *name);
                    (*name, add_like(module, ty, x, y))
                })
                .collect();
            build_record(module, &sums)
        }
        Type::Tuple(items) => {
            let sums: Vec<_> = items
                .iter()
                .enumerate()
                .map(|(i, ty)| {
                    let index = tensor::int(module, i as i64 + 1);
                    let x = item(module, a, index);
                    let y = item(module, b, index);
                    add_like(module, ty, x, y)
                })
                .collect();
            graph::call(module, BuiltinId::Tuple, &sums)
        }
        _ => graph::call(module, BuiltinId::Add, &[a, b]),
    }
}

fn fields(module: &mut Module, record: NodeId, names: &[Symbol]) -> Vec<NodeId> {
    names
        .iter()
        .map(|&name| field(module, record, name))
        .collect()
}

fn field(module: &mut Module, record: NodeId, name: Symbol) -> NodeId {
    let key = module.alloc(Node::Lit(Scalar::Str(module.resolve(name).into())));
    at(module, record, key)
}

/// Store a table's numeric columns in a record, or read one row of that record.
/// A nested table contributes a nested record in both directions (§03).
fn history_columns(
    module: &mut Module,
    history: NodeId,
    columns: &[(Symbol, Type)],
    row: Option<NodeId>,
) -> NodeId {
    let fields = columns
        .iter()
        .map(|(name, cell)| {
            let column = field(module, history, *name);
            let value = match cell {
                Type::Record(inner) => history_columns(module, column, inner, row),
                _ => row.map_or(column, |i| at(module, column, i)),
            };
            (*name, value)
        })
        .collect::<Vec<_>>();
    build_record(module, &fields)
}

fn at(module: &mut Module, container: NodeId, selector: NodeId) -> NodeId {
    graph::call(module, BuiltinId::Get, &[container, selector])
}

/// Item `index` of a tuple, reading a literal tuple's item directly.
fn item(module: &mut Module, value: NodeId, index: NodeId) -> NodeId {
    if let Node::Call(call) = module.node(value)
        && call.head == CallHead::Builtin(BuiltinId::Tuple)
        && let Node::Lit(Scalar::Int(i)) = module.node(index)
        && let Some(&item) = usize::try_from(*i - 1).ok().and_then(|i| call.args.get(i))
    {
        return item;
    }
    at(module, value, index)
}
