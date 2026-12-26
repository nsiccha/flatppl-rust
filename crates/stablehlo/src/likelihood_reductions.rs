//! Full IID log densities from fixed observations and shared scalar parameters.
//! Read constants after ABI binding, so a promoted fixed input stays live.

use super::*;
use flatppl_core::Call;

struct BinomialTotals {
    coefficients: Value,
    failures: Value,
    support: Option<Value>,
}

#[derive(Default)]
struct Sum {
    value: f64,
    correction: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let next = self.value + x;
        self.correction += if self.value.abs() >= x.abs() {
            (self.value - next) + x
        } else {
            (x - next) + self.value
        };
        self.value = next;
    }

    fn total(&self) -> f64 {
        self.value + self.correction
    }
}

/// The constructor, the parameters by name and the observations of a per-cell density.
pub(crate) type PerCellDensity = (String, Vec<(String, NodeId)>, NodeId);

impl Emitter<'_> {
    fn density_call(&self, mut id: NodeId, name: &str) -> Option<Call> {
        for _ in 0..64 {
            // A bound expression supplies its caller's value, not its source RHS.
            if self.memo.contains_key(&id) {
                return None;
            }
            match self.m.node(id) {
                Node::Ref(Ref {
                    ns: RefNs::SelfMod,
                    name,
                }) => {
                    id = self.m.binding(self.m.binding_by_name(*name)?).rhs;
                }
                Node::Call(call) if matches!(call.head, CallHead::Builtin(s) if self.m.resolve(s) == name) =>
                {
                    return Some(call.clone());
                }
                _ => return None,
            }
        }
        None
    }

    /// The kernel constructor, its parameters by name and the observations of a per-cell
    /// density `broadcast`, in either spelling the determinizer emits: the record of
    /// parameters as a broadcast operand (`broadcast(builtin_logdensityof, K,
    /// broadcast(record, p0 = a0, ..), obs)`), or, when every parameter is a scalar, a
    /// callee that takes the parameters and the observations as operands and builds the
    /// record itself (`broadcast(fn(builtin_logdensityof(K, record(p0 = _, ..), _)), a0,
    /// .., obs)`).
    pub(crate) fn per_cell_density(&self, args: &[NodeId]) -> Option<PerCellDensity> {
        if let [head, kernel, input, observed] = args
            && self.m.const_ref(*head) == Some(ConstRef::Builtin(BuiltinId::BuiltinLogdensityof))
        {
            let Node::Const(ctor) = self.m.node(*kernel) else {
                return None;
            };
            let input = self.density_call(*input, "broadcast")?;
            if !matches!(input.args.as_ref(), [head] if self.m.const_ref(*head) == Some(ConstRef::Builtin(BuiltinId::Record)))
            {
                return None;
            }
            let fields = input
                .named
                .iter()
                .filter(|field| field.kind == NamedKind::Kwarg)
                .map(|field| (self.resolve(field.name).to_string(), field.value))
                .collect();
            return Some((self.resolve(*ctor).to_string(), fields, *observed));
        }
        let (function, operands) = args.split_first()?;
        let Node::Call(callee) = self.m.node(*function) else {
            return None;
        };
        let (Some(flatppl_core::Inputs::Spec(inputs)), [body]) =
            (callee.inputs.as_ref(), callee.args.as_ref())
        else {
            return None;
        };
        if !matches!(callee.head, CallHead::Builtin(s) if self.resolve(s) == "functionof")
            || inputs.len() != operands.len()
        {
            return None;
        }
        let Node::Call(body) = self.m.node(*body) else {
            return None;
        };
        let [kernel, record, point] = body.args.as_ref() else {
            return None;
        };
        if !matches!(body.head, CallHead::Builtin(s) if self.resolve(s) == "builtin_logdensityof")
            || !body.named.is_empty()
        {
            return None;
        }
        let Node::Const(ctor) = self.m.node(*kernel) else {
            return None;
        };
        let operand_of = |node: NodeId| -> Option<NodeId> {
            let Node::Ref(reference) = self.m.node(node) else {
                return None;
            };
            let at = inputs.iter().position(|(_, input)| input == reference)?;
            operands.get(at).copied()
        };
        // The point is the last input, and its operand the observations.
        let observed = operand_of(*point).filter(|_| {
            matches!(self.m.node(*point), Node::Ref(r) if inputs.last().is_some_and(|(_, input)| input == r))
        })?;
        let Node::Call(record) = self.m.node(*record) else {
            return None;
        };
        if !matches!(record.head, CallHead::Builtin(s) if self.resolve(s) == "record")
            || !record.args.is_empty()
        {
            return None;
        }
        let fields = record
            .named
            .iter()
            .filter(|field| field.kind == NamedKind::Field)
            .map(|field| {
                Some((
                    self.resolve(field.name).to_string(),
                    operand_of(field.value)?,
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        (fields.len() + 1 == inputs.len())
            .then(|| (self.resolve(*ctor).to_string(), fields, observed))
    }

    fn density_scalar(&mut self, id: NodeId) -> Result<Option<Value>, EmitError> {
        let value = self.lower_node(id)?;
        let mut axes = self.axes_of(&value);
        let dims = shape(&value.ty);
        if dims[axes.batch..].iter().all(|&n| n == Some(1)) {
            let ty = batching::tensor(dims[..axes.batch].to_vec());
            axes.layers.clear();
            return Ok(Some(self.reshape_axes(&value, ty, axes)));
        }
        // A fixed splat is shared even when spelled as a full parameter vector.
        if axes.batch == 0
            && let Some(data) = self.constants.get(&value.ssa)
            && let Some(first) = data.get(0)
            && data.iter().all(|x| x == first)
        {
            return Ok(Some(match first.clone() {
                Scalar::Real(x) => self.scalar(x),
                Scalar::Int(x) => self.int_value_const(x),
                _ => return Ok(None),
            }));
        }
        Ok(None)
    }

    fn exact_count_limit(&self) -> u64 {
        match self.dtype {
            Dtype::F32 => 1_u64 << 24,
            Dtype::F64 => 1_u64 << 53,
        }
    }

    /// Sum over observations only. Trial counts may change both between
    /// observations and between calls in an enclosing broadcast.
    fn binomial_totals(
        &mut self,
        trials: &Value,
        data: &constants::Constant,
        count: usize,
    ) -> Option<BinomialTotals> {
        let batch = self.batch_rank(trials);
        let dims = shape(&trials.ty);
        let width = match &dims[batch..] {
            [] | [Some(1)] => 1,
            [Some(n)] if *n == count as u64 => count,
            _ => return None,
        };
        let ty = batching::tensor(dims[..batch].to_vec());
        let rows = constants::element_count(&ty)?;
        let pairs = data.len().max(width);
        if rows > 1 && rows.checked_mul(pairs)? > constants::MAX_FOLDED_ELEMENTS {
            return None;
        }
        let repeats = (count / pairs) as f64;
        let mut coefficients = Vec::with_capacity(rows);
        let mut failures = Vec::with_capacity(rows);
        let mut supported = Vec::with_capacity(rows);
        // Compare integer counts before converting them to the target precision.
        let integer = |v: &Scalar| match v {
            Scalar::Int(x) => Some(*x),
            Scalar::Real(x) if x.fract() == 0.0 && *x <= self.exact_count_limit() as f64 => {
                Some(*x as i64)
            }
            _ => None,
        };
        for row in 0..rows {
            let mut coefficient = Sum::default();
            let mut failed = Sum::default();
            let mut valid = true;
            for i in 0..pairs {
                let n = integer(&self.fixed_scalar_at(trials, row * width + i % width)?)?;
                let k = integer(&data.get(i % data.len())?)?;
                if n < 0 || n as u64 > self.exact_count_limit() {
                    return None;
                }
                if k > n {
                    valid = false;
                    break;
                }
                coefficient.add(constants::log_choose(n, k));
                failed.add((n - k) as f64);
            }
            coefficients.push(Scalar::Real(coefficient.total() * repeats));
            failures.push(Scalar::Real(failed.total() * repeats));
            supported.push(Scalar::Bool(valid));
        }
        let axes = Axes {
            batch,
            layers: vec![],
        };
        let support = if supported.contains(&Scalar::Bool(false)) {
            Some(self.folded_constant(supported, ty.clone(), axes.clone())?)
        } else {
            None
        };
        Some(BinomialTotals {
            coefficients: self.folded_constant(coefficients, ty.clone(), axes.clone())?,
            failures: self.folded_constant(failures, ty, axes)?,
            support,
        })
    }

    fn summary_scalar(&mut self, x: f64) -> Option<Value> {
        let rounded = match self.dtype {
            Dtype::F32 => (x as f32) as f64,
            Dtype::F64 => x,
        };
        (rounded.is_finite() && (x == 0.0 || rounded != 0.0)).then(|| self.scalar(rounded))
    }

    pub(crate) fn reduce_fixed_likelihood(
        &mut self,
        sum: NodeId,
        arg: NodeId,
    ) -> Result<Option<Value>, EmitError> {
        let Some(call) = self.density_call(arg, "broadcast") else {
            return Ok(None);
        };
        if !call.named.is_empty() {
            return Ok(None);
        }
        // The parameters of the kernel and the observations, from either spelling of the
        // per-cell density: `broadcast(builtin_logdensityof, K, broadcast(record, p0 = a0,
        // ..), obs)`, or `broadcast(fn(builtin_logdensityof(K, record(p0 = _, ..), _)),
        // a0, .., obs)` when every parameter is a scalar and the record is built per cell.
        let Some((ctor, fields, observed)) = self.per_cell_density(call.args.as_ref()) else {
            return Ok(None);
        };
        if let [(name, rows)] = fields.as_slice()
            && name == "p"
            && matches!(ctor.as_str(), "Categorical" | "Categorical0")
        {
            return self.selected_categorical(
                sum,
                arg,
                *rows,
                observed,
                i64::from(ctor == "Categorical"),
            );
        }
        if ctor == "Bernoulli"
            && let [(name, probability)] = fields.as_slice()
            && name == "p"
        {
            return Ok(self.reduce_binary_design(*probability, observed, false, None));
        }
        if ctor == flatppl_core::LinkDensity::BernoulliLogit.tag()
            && let [(name, eta)] = fields.as_slice()
            && name == "eta"
        {
            return Ok(self.reduce_binary_design(*eta, observed, true, None));
        }
        // A link density reduces as the law it scores.
        let base = flatppl_core::LinkDensity::from_tag(&ctor)
            .map_or(ctor.as_str(), |law| law.constructor())
            .to_owned();
        let names: &[&str] = match ctor.as_str() {
            "Normal" => &["mu", "sigma"],
            "Gamma" => &["shape", "rate"],
            "Beta" => &["alpha", "beta"],
            // The determiniser resolves `hepphys.ContinuedPoisson` to its member name, as
            // the registry keys it. §09 gives it §08 Poisson's log density, continued.
            "Exponential" | "Poisson" | "ContinuedPoisson" => &["rate"],
            "Binomial" => &["n", "p"],
            "%density_poisson_log" | "%density_continued_poisson_log" => &["eta"],
            "%density_binomial_logit" => &["n", "eta"],
            _ => return Ok(None),
        };
        if fields.len() != names.len() {
            return Ok(None);
        }
        let Some(fields) = names
            .iter()
            .map(|name| fields.iter().find_map(|(n, v)| (n == name).then_some(*v)))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(None);
        };
        if base == "Binomial"
            && let [n, parameter] = fields[..]
            && let Some(score) =
                self.reduce_binary_design(parameter, observed, ctor != base, Some(n))
        {
            self.check_summary_parameters(&base, &ctor, names, &fields)?;
            return Ok(Some(score));
        }
        let observations = self.lower_node(observed)?;
        // Continuous primitives can subtract/multiply integer operands before
        // widening them. Floating summaries would change that rounding order.
        if observations.elem != ElemKind::Real
            && matches!(ctor.as_str(), "Normal" | "Gamma" | "Exponential")
        {
            return Ok(None);
        }
        let [Some(count)] = shape(&observations.ty) else {
            return Ok(None);
        };
        if *count == 0 || self.batch_rank(&observations) != 0 {
            return Ok(None);
        }
        let Some(data) = self.constants.get(&observations.ssa).cloned() else {
            return Ok(None);
        };
        let count = *count as usize;
        if count as u64 > self.exact_count_limit() || (data.len() != 1 && data.len() != count) {
            return Ok(None);
        }
        let real = |x: Scalar| match x {
            Scalar::Real(x) => Some(x),
            Scalar::Int(x) => Some(x as f64),
            _ => None,
        };
        let values = || data.iter();
        let repetitions = (count / data.len()) as f64;
        let mut sum = Sum::default();
        let mut log_sum = Sum::default();
        let mut other_sum = Sum::default();
        for x in values() {
            let Some(x) = real(x).filter(|x| x.is_finite()) else {
                return Ok(None);
            };
            match base.as_str() {
                "Gamma" if x <= 0.0 => return Ok(None),
                "Beta" if !(0.0 < x && x < 1.0) => return Ok(None),
                "Exponential" if x < 0.0 => return Ok(None),
                "Poisson" if !(0.0..64.0).contains(&x) || x.fract() != 0.0 => return Ok(None),
                // §09 defines the density at every real x >= 0. The bound below 64 stays: the
                // summaries cancel to a result much smaller than each of them, and the bound
                // limits that cancellation in f32 whether or not x is an integer.
                "ContinuedPoisson" if !(0.0..64.0).contains(&x) => return Ok(None),
                "Binomial" if x < 0.0 || x.fract() != 0.0 => return Ok(None),
                _ => {}
            }
            sum.add(x);
            if matches!(ctor.as_str(), "Gamma" | "Beta") {
                log_sum.add(x.ln());
            }
            if ctor == "Beta" {
                other_sum.add((-x).ln_1p());
            } else if matches!(base.as_str(), "Poisson" | "ContinuedPoisson") {
                other_sum.add(libm::lgamma(x + 1.0));
            }
        }
        let mut params = Vec::with_capacity(fields.len());
        for (&field, &name) in fields.iter().zip(names) {
            if base == "Binomial" && name == "n" {
                params.push(self.lower_node(field)?);
                continue;
            }
            let Some(value) = self.density_scalar(field)? else {
                return Ok(None);
            };
            params.push(value);
        }
        let Some(n) = self.summary_scalar(count as f64) else {
            return Ok(None);
        };
        let sum = sum.total() * repetitions;
        let Some(total) = self.summary_scalar(sum) else {
            return Ok(None);
        };
        let result = match ctor.as_str() {
            "Normal" => {
                let center = real(data.get(0).unwrap()).unwrap();
                let mut offsets = Sum::default();
                for x in values() {
                    offsets.add(real(x).unwrap() - center);
                }
                let offset = offsets.total() / data.len() as f64;
                // Keep a representable center near the mean. A residual sum
                // corrects its rounding without adding a tiny offset to it in
                // runtime IR, where reassociation could round that offset away.
                let center = match self.dtype {
                    Dtype::F32 => ((center + offset) as f32) as f64,
                    Dtype::F64 => center + offset,
                };
                let mut residuals = Sum::default();
                let mut squares = Sum::default();
                for x in values() {
                    let residual = real(x).unwrap() - center;
                    let square = residual * residual;
                    if residual != 0.0 && square == 0.0 {
                        return Ok(None);
                    }
                    residuals.add(residual);
                    squares.add(square);
                }
                let (Some(center), Some(residual_sum), Some(spread)) = (
                    self.summary_scalar(center),
                    self.summary_scalar(residuals.total() * repetitions),
                    self.summary_scalar((squares.total() * repetitions).sqrt()),
                ) else {
                    return Ok(None);
                };
                let difference = self.sub(&center, &params[0]);
                let z = self.div(&difference, &params[1]);
                let z2 = self.mul(&z, &z);
                let mean_quad = self.mul(&n, &z2);
                let residual_sum = self.div(&residual_sum, &params[1]);
                let cross = self.mul(&z, &residual_sum);
                let two = self.scalar(2.0);
                let cross = self.mul(&two, &cross);
                let spread = self.div(&spread, &params[1]);
                let variance_quad = self.mul(&spread, &spread);
                let quad = self.add(&mean_quad, &cross);
                let quad = self.add(&quad, &variance_quad);
                let half = self.scalar(-0.5);
                let quad = self.mul(&half, &quad);
                let log_scale = self.log(&params[1]);
                let constant = self.scalar(0.5 * (2.0 * std::f64::consts::PI).ln());
                let normalizer = self.add(&log_scale, &constant);
                let normalizer = self.mul(&n, &normalizer);
                self.sub(&quad, &normalizer)
            }
            "Gamma" => {
                let Some(log_total) = self.summary_scalar(log_sum.total() * repetitions) else {
                    return Ok(None);
                };
                let log_rate = self.log(&params[1]);
                let shape_log_rate = self.mul(&params[0], &log_rate);
                let lgamma = self.lgamma(&params[0]);
                let normalizer = self.sub(&shape_log_rate, &lgamma);
                let normalizer = self.mul(&n, &normalizer);
                let one = self.scalar(1.0);
                let shape_minus_one = self.sub(&params[0], &one);
                let data_term = self.mul(&shape_minus_one, &log_total);
                let score = self.add(&normalizer, &data_term);
                let rate_sum = self.mul(&params[1], &total);
                self.sub(&score, &rate_sum)
            }
            "Beta" => {
                let (Some(log_total), Some(complement_total)) = (
                    self.summary_scalar(log_sum.total() * repetitions),
                    self.summary_scalar(other_sum.total() * repetitions),
                ) else {
                    return Ok(None);
                };
                let one = self.scalar(1.0);
                let a_minus_one = self.sub(&params[0], &one);
                let a_term = self.mul(&a_minus_one, &log_total);
                let b_minus_one = self.sub(&params[1], &one);
                let b_term = self.mul(&b_minus_one, &complement_total);
                let data_term = self.add(&a_term, &b_term);
                let a_gamma = self.lgamma(&params[0]);
                let b_gamma = self.lgamma(&params[1]);
                let both = self.add(&params[0], &params[1]);
                let both_gamma = self.lgamma(&both);
                let gamma_sum = self.add(&a_gamma, &b_gamma);
                let normalizer = self.sub(&gamma_sum, &both_gamma);
                let normalizer = self.mul(&n, &normalizer);
                self.sub(&data_term, &normalizer)
            }
            "Exponential" => {
                let log_rate = self.log(&params[0]);
                let normalizer = self.mul(&n, &log_rate);
                let rate_sum = self.mul(&params[0], &total);
                self.sub(&normalizer, &rate_sum)
            }
            "Poisson" | "ContinuedPoisson" => {
                let Some(factorials) = self.summary_scalar(other_sum.total() * repetitions) else {
                    return Ok(None);
                };
                let zero = self.scalar(0.0);
                let one = self.scalar(1.0);
                let zero_rate = self.compare("EQ", &params[0], &zero);
                let safe_rate = self.select(&zero_rate, &one, &params[0]);
                let log_rate = self.log(&safe_rate);
                let counts_term = self.mul(&total, &log_rate);
                let rate_sum = self.mul(&n, &params[0]);
                let score = self.sub(&counts_term, &rate_sum);
                let score = self.sub(&score, &factorials);
                if sum == 0.0 {
                    score
                } else {
                    let inf = self.inf_like(&score);
                    let outside = self.neg(&inf);
                    self.select(&zero_rate, &outside, &score)
                }
            }
            "%density_poisson_log" | "%density_continued_poisson_log" => {
                let Some(factorials) = self.summary_scalar(other_sum.total() * repetitions) else {
                    return Ok(None);
                };
                let eta = &params[0];
                let rate = self.exp(eta);
                let rate_sum = self.mul(&n, &rate);
                // The log rate is eta: no log of an overflowed or vanished rate. A zero
                // count total contributes nothing, also at eta = -inf.
                let neg_rate_sum = self.neg(&rate_sum);
                if sum == 0.0 {
                    self.sub(&neg_rate_sum, &factorials)
                } else {
                    let counts_term = self.mul(&total, eta);
                    let score = self.sub(&counts_term, &rate_sum);
                    let score = self.sub(&score, &factorials);
                    // At eta = +inf the log mass is -inf, the limit of -n*exp(eta).
                    // Test eta, not the rate: an overflowed rate at finite eta keeps
                    // the score live, so its exp has a nonzero cotangent.
                    let inf = self.inf_like(eta);
                    let infinite = self.compare("EQ", eta, &inf);
                    self.select(&infinite, &neg_rate_sum, &score)
                }
            }
            "Binomial" | "%density_binomial_logit" => {
                let Some(stats) = self.binomial_totals(&params[0], &data, count) else {
                    return Ok(None);
                };
                let logit = if ctor == flatppl_core::LinkDensity::BinomialLogit.tag() {
                    Some(params[1].clone())
                } else {
                    self.invlogit_operand(&params[1])
                };
                let score = if let Some(logit) = logit {
                    let term = crate::registry::binomial_logit_score(
                        self,
                        &logit,
                        &total,
                        &stats.failures,
                    );
                    self.add(&stats.coefficients, &term)
                } else {
                    crate::registry::binomial_probability_score(
                        self,
                        &params[1],
                        &total,
                        &stats.failures,
                        &stats.coefficients,
                        stats.support.as_ref(),
                    )
                };
                if let Some(valid) = stats.support {
                    let inf = self.inf_like(&score);
                    let outside = self.neg(&inf);
                    self.select(&valid, &score, &outside)
                } else {
                    score
                }
            }
            _ => unreachable!(),
        };
        self.check_summary_parameters(&base, &ctor, names, &fields)?;
        Ok(Some(result))
    }

    fn check_summary_parameters(
        &mut self,
        base: &str,
        ctor: &str,
        names: &[&str],
        fields: &[NodeId],
    ) -> Result<(), EmitError> {
        let sets = flatppl_infer::distribution_param_sets(base).unwrap_or_default();
        let declared = flatppl_infer::distribution_param_names(base).unwrap_or_default();
        let checks = names
            .iter()
            .zip(fields)
            .filter_map(|(name, field)| {
                let at = declared.iter().position(|d| d == name)?;
                Some((*name, *field, *sets.get(at)?))
            })
            .collect::<Vec<_>>();
        self.check_parameter_domains(ctor, &checks)
    }
}
