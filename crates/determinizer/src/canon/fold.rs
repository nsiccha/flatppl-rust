//! Pass 1: constant folding, trivial-alias ref resolution, and dead-binding
//! elimination — the canonicalization foundation.

use flatppl_core::BuiltinId;
use flatppl_core::graph;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};

use flatppl_core::{CallHead, Idx, Module, Node, NodeId, Ref, RefNs, Scalar};

use crate::driver::{map_tree, rebuild_with_children, referenced_binding_names};

/// Fold builtin arithmetic on literal operands. Two-phase: `map_tree`'s closure
/// only gets `&Module` (no `alloc`), so phase 1 walks each binding's RHS
/// bottom-up allocating the literal replacement for every foldable node;
/// phase 2 applies those replacements via a `map_tree` identity-by-id closure.
/// One sweep folds a whole literal subtree, sharing results across the DAG.
/// The driver's fixpoint re-runs this after alias resolution or other rewrites
/// may have exposed further literal operands.
pub(crate) fn const_fold(m: &mut Module) -> bool {
    let mut replacements: HashMap<NodeId, NodeId> = HashMap::new();
    let roots = m.bindings().map(|(_, b)| (b.rhs, false)).collect();
    fold_roots(m, roots, &mut replacements, None);
    if replacements.is_empty() {
        return false;
    }
    let mut changed = false;
    let pairs: Vec<(flatppl_core::BindingId, NodeId)> =
        m.bindings().map(|(bid, b)| (bid, b.rhs)).collect();
    for (bid, root) in pairs {
        if super::is_reserved_abi_binding(m, bid) {
            continue;
        }
        let new = map_tree(m, root, &mut |_m, id| replacements.get(&id).copied());
        if new != root {
            m.set_binding_rhs(bid, new);
            changed = true;
        }
    }
    changed
}

/// Read a constant expression without rewriting the surrounding bindings.
pub(crate) fn folded_scalar(m: &mut Module, root: NodeId) -> Option<Scalar> {
    fold_roots(
        m,
        vec![(root, false)],
        &mut HashMap::new(),
        Some(&mut HashMap::new()),
    )
    .remove(&root)?
}

pub(crate) enum FoldedWeight {
    Zero,
    Log(NodeId),
}

// Separate the signed coefficient from any exponential factor. Tiny weights
// often have a common scale. Subtract their coefficients before taking a
// logarithm, so e.g. three copies of a weight cancel exactly against 3*w.
// Sparse balanced decimal digits preserve both the round-trip spellings of
// literals and distant terms in (1 + w) - 1 without padding an exponent gap.
type Digits = BTreeMap<i64, i64>;

#[derive(Clone)]
struct Magnitude {
    digits: Digits,
    denominator: Digits,
    exponent: f64,
    restore: bool,
}

impl Default for Magnitude {
    fn default() -> Self {
        Self {
            digits: Digits::new(),
            denominator: Digits::from([(0, 1)]),
            exponent: 0.,
            restore: false,
        }
    }
}

impl Magnitude {
    // Each digit has nine decimal places. A product and a carry fit in i64.
    const BASE: i64 = 1_000_000_000;

    fn add_digit(digits: &mut Digits, mut place: i64, mut value: i64) {
        while value != 0 {
            value += digits.remove(&place).unwrap_or_default();
            let digit = (value + Self::BASE / 2).rem_euclid(Self::BASE) - Self::BASE / 2;
            if digit != 0 {
                digits.insert(place, digit);
            }
            value = (value - digit) / Self::BASE;
            place += 1;
        }
    }

    fn scalar(x: f64) -> Option<Self> {
        if !x.is_finite() {
            return None;
        }
        let mut result = Self::default();
        if x == 0. {
            return Some(result);
        }
        let text = format!("{x:e}");
        let (mantissa, power) = text.split_once('e')?;
        let fraction = mantissa.split_once('.').map_or(0, |(_, tail)| tail.len());
        let power = power.parse::<i64>().ok()? - fraction as i64;
        let coefficient = mantissa.replace('.', "").parse::<i64>().ok()?;
        let factor = 10_i64.pow(power.rem_euclid(9) as u32);
        let place = power.div_euclid(9);
        Self::add_digit(
            &mut result.digits,
            place,
            (coefficient % Self::BASE) * factor,
        );
        Self::add_digit(
            &mut result.digits,
            place + 1,
            (coefficient / Self::BASE) * factor,
        );
        Some(result)
    }

    fn exponential(exponent: f64) -> Option<Self> {
        if !exponent.is_finite() {
            return None;
        }
        let mut x = Self::scalar(1.)?;
        x.exponent = exponent;
        x.restore = exponent < f64::MIN_POSITIVE.ln() || exponent > f64::MAX.ln();
        Some(x)
    }

    fn sign(&self) -> Ordering {
        self.digits
            .last_key_value()
            .map_or(Ordering::Equal, |(_, d)| d.cmp(&0))
    }

    fn neg(mut self) -> Self {
        for digit in self.digits.values_mut() {
            *digit = -*digit;
        }
        self
    }

    fn abs(self) -> Self {
        if self.sign().is_lt() {
            self.neg()
        } else {
            self
        }
    }

    // Round only when extracting a significand for log or sqrt.
    fn leading(&self) -> Option<(i64, f64)> {
        let leading = |digits: &Digits| {
            let (&place, _) = digits.last_key_value()?;
            let value = digits
                .range(place.saturating_sub(2)..)
                .map(|(&p, &d)| d as f64 * (Self::BASE as f64).powi((p - place) as i32))
                .sum::<f64>();
            Some((place, value))
        };
        let (p, x) = leading(&self.digits)?;
        let (q, y) = leading(&self.denominator)?;
        Some((p.checked_sub(q)?, x / y))
    }

    fn log(&self) -> f64 {
        let Some((place, value)) = self.leading() else {
            return f64::NEG_INFINITY;
        };
        self.exponent + (place as f64 * 9. * std::f64::consts::LN_10 + value.abs().ln())
    }

    fn multiply(lhs: &Digits, rhs: &Digits) -> Option<Digits> {
        let mut out = Digits::new();
        for (&p, &x) in lhs {
            for (&q, &y) in rhs {
                Self::add_digit(&mut out, p.checked_add(q)?, x * y);
            }
        }
        Some(out)
    }

    fn product(&self, rhs: &Self) -> Option<Self> {
        if (self.digits.is_empty() && rhs.log() > f64::MAX.ln())
            || (rhs.digits.is_empty() && self.log() > f64::MAX.ln())
        {
            return None;
        }
        let exponent = self.exponent + rhs.exponent;
        if !exponent.is_finite() {
            return None;
        }
        Some(Self {
            digits: Self::multiply(&self.digits, &rhs.digits)?,
            denominator: Self::multiply(&self.denominator, &rhs.denominator)?,
            exponent,
            restore: self.restore || rhs.restore,
        })
    }

    fn quotient(&self, rhs: &Self) -> Option<Self> {
        if rhs.digits.is_empty() {
            return None;
        }
        if self.digits.is_empty() {
            return Some(Self::default());
        }
        // Keep a positive denominator instead of rounding the reciprocal.
        // For instance, mean([t, t, t]) - t must cancel even for tiny t.
        let mut reciprocal = rhs.clone().abs();
        std::mem::swap(&mut reciprocal.digits, &mut reciprocal.denominator);
        reciprocal.exponent = -rhs.exponent;
        if rhs.sign().is_lt() {
            reciprocal = reciprocal.neg();
        }
        self.product(&reciprocal)
    }

    fn add_digits(&mut self, rhs: &Self) {
        for (&place, &digit) in &rhs.digits {
            Self::add_digit(&mut self.digits, place, digit);
        }
        self.restore |= rhs.restore;
    }

    fn sum(mut self, mut rhs: Self) -> Option<Self> {
        if self.digits.is_empty() {
            return Some(rhs);
        }
        if rhs.digits.is_empty() {
            return Some(self);
        }
        // Overflowed operands cannot certify a zero difference.
        if self.sign() != rhs.sign() {
            if self.log().max(rhs.log()) > f64::MAX.ln() {
                return None;
            }
            self.restore = true;
        }
        if self.denominator != rhs.denominator {
            self.digits = Self::multiply(&self.digits, &rhs.denominator)?;
            rhs.digits = Self::multiply(&rhs.digits, &self.denominator)?;
            self.denominator = Self::multiply(&self.denominator, &rhs.denominator)?;
            rhs.denominator.clone_from(&self.denominator);
        }
        if self.exponent < rhs.exponent {
            std::mem::swap(&mut self, &mut rhs);
        }
        let delta = rhs.exponent - self.exponent;
        if delta != 0. {
            // Factor out the larger exponential. Near one, add the small
            // expm1 correction separately to preserve a cancelling unit.
            rhs.exponent = self.exponent;
            if delta >= -std::f64::consts::LN_2 {
                let correction = rhs.product(&Self::scalar(delta.exp_m1())?)?;
                self.add_digits(&rhs);
                self.add_digits(&correction);
                self.restore = true;
                return Some(self);
            }
            let step = 9. * std::f64::consts::LN_10;
            let places = (delta / step).ceil();
            if places < i32::MIN as f64 {
                return None;
            }
            let mut factor = Self::scalar((delta - places * step).exp())?;
            factor.digits = factor
                .digits
                .into_iter()
                .map(|(p, d)| (p + places as i64, d))
                .collect();
            rhs = rhs.product(&factor)?;
        }
        self.add_digits(&rhs);
        Some(self)
    }

    fn compare(&self, rhs: &Self) -> Option<Ordering> {
        Some(self.clone().sum(rhs.clone().neg())?.sign())
    }

    fn sqrt(&self) -> Option<Self> {
        let Some((place, mut value)) = self.leading() else {
            return Some(Self::default());
        };
        if place.rem_euclid(2) != 0 {
            value *= Self::BASE as f64;
        }
        let mut root = Self::scalar(value.sqrt())?;
        root.digits = root
            .digits
            .into_iter()
            .map(|(p, d)| (p + place.div_euclid(2), d))
            .collect();
        root.exponent = self.exponent / 2.;
        root.restore = self.restore;
        Some(root)
    }
}

fn weight_magnitude(
    m: &Module,
    id: NodeId,
    scalars: &HashMap<NodeId, Option<Scalar>>,
    weights: &HashMap<NodeId, Magnitude>,
    promoted: &HashSet<flatppl_core::Symbol>,
) -> Option<Magnitude> {
    use BuiltinId as B;
    let number = |x: &NodeId| match scalars.get(x)?.as_ref()? {
        Scalar::Real(v) if v.is_finite() => Some(*v),
        Scalar::Int(v) => Some(*v as f64),
        _ => None,
    };
    let get = |x: &NodeId| weights.get(x).cloned();
    if let Some(rhs) = self_ref_target(m, id, promoted) {
        return get(&rhs);
    }
    let Node::Call(call) = m.node(id) else {
        return Magnitude::scalar(number(&id)?);
    };
    let op = call.head.builtin()?;
    // Ordinary scalar arithmetic keeps its floating-point semantics. Retain
    // residuals across reductions and across operations that lose their scale.
    if let Some(value) = number(&id)
        && (value == 0. || !matches!(op, B::Sum | B::Mean))
        && !call
            .args
            .iter()
            .any(|x| weights.get(x).is_some_and(|v| v.restore))
    {
        return Magnitude::scalar(value);
    }
    let resolve = |x| constant_target(m, x, promoted);
    let vector = |x| graph::expect_call(m, resolve(x)?, B::Vector).map(|c| c.args.as_ref());
    let sum = |args: &[NodeId]| {
        let mut total = Magnitude::default();
        for x in args {
            total = total.sum(get(x)?)?;
        }
        Some(total)
    };
    match (op, call.args.as_ref()) {
        (B::Exp, [x]) if get(x)?.log() < f64::MIN_POSITIVE.ln() => {
            Magnitude::scalar(1.)?.sum(get(x)?)
        }
        (B::Exp, [x]) => Magnitude::exponential(number(x)?),
        (B::Softplus, [x]) => {
            let x = number(x)?;
            if x.exp() == 0. {
                Magnitude::exponential(x)
            } else {
                Magnitude::scalar(x.max(0.) + (-x.abs()).exp().ln_1p())
            }
        }
        (B::Tanh, [x]) if get(x)?.log() < f64::MIN_POSITIVE.ln() => get(x),
        (B::Invlogit | B::Tanh, [x]) => {
            let x = number(x)?;
            // Near zero the value itself is smaller than the distance.
            if op == B::Tanh && x.tanh().abs() <= 0.5 {
                return Magnitude::scalar(x.tanh());
            }
            // Represent the distance to the asymptote separately, so a
            // complement works in either operand order or a reduction.
            let (factor, t) = if op == B::Tanh {
                (2., 2. * x.abs())
            } else {
                (1., x.abs())
            };
            let mut tail = Magnitude::scalar(factor / (1. + (-t).exp()))?;
            tail.exponent = -t;
            if op == B::Invlogit && x < 0. {
                return Some(tail);
            }
            let mut distance = Magnitude::scalar(1.)?.sum(tail.neg())?;
            distance.restore |= (-t).exp() + 1. == 1.;
            Some(if x < 0. { distance.neg() } else { distance })
        }
        (B::Neg, [x]) => Some(get(x)?.neg()),
        (B::Abs, [x]) => Some(get(x)?.abs()),
        (B::Abs2, [x]) => get(x)?.product(&get(x)?),
        (B::Sqrt, [x]) => get(x)?.sqrt(),
        (B::Mul, [x, y]) => get(x)?.product(&get(y)?),
        (B::Divide, [x, y]) => get(x)?.quotient(&get(y)?),
        (B::Pow, [x, y]) => {
            let (a, p) = (get(x)?, number(y)?);
            if is_whole_small(p) {
                let one = Magnitude::scalar(1.)?;
                let mut out = one.clone();
                for _ in 0..p.abs() as usize {
                    out = out.product(&a)?;
                }
                return if p < 0. {
                    one.quotient(&out)
                } else {
                    Some(out)
                };
            }
            if a.sign().is_lt() && p.fract() != 0. {
                return None;
            }
            let result = Magnitude::exponential(a.log() * p)?;
            Some(if a.sign().is_lt() && p % 2. != 0. {
                result.neg()
            } else {
                result
            })
        }
        (B::Add | B::Sub, [x, y]) => {
            let (a, b) = (get(x)?, get(y)?);
            let scaled = a.restore || b.restore;
            let result = a.sum(if op == B::Add { b } else { b.neg() })?;
            // An inexact ordinary reduction can round away from its decimal
            // value. Leave that equality to the target arithmetic, just as
            // for (0.1 + 0.2) - 0.3. A lost scale requires the full result.
            if !scaled
                && result.digits.is_empty()
                && !m.structural_eq(*x, *y)
                && call.args.iter().any(|arg| {
                    let Some(id) = resolve(*arg) else { return false };
                    matches!(m.node(id), Node::Call(c) if matches!(c.head.builtin(), Some(B::Sum | B::Mean)))
                })
            {
                return None;
            }
            Some(result)
        }
        (B::Min | B::Max, [x, y]) => {
            let (a, b) = (get(x)?, get(y)?);
            Some(if a.compare(&b)?.is_lt() == (op == B::Min) {
                a
            } else {
                b
            })
        }
        (B::Ifelse, [cond, x, y]) => {
            let take = if let Some(Scalar::Bool(take)) = scalars.get(cond)?.as_ref() {
                *take
            } else {
                let Node::Call(test) = m.node(resolve(*cond)?) else {
                    return None;
                };
                let [a, b] = test.args.as_ref() else {
                    return None;
                };
                let cmp = get(a)?.compare(&get(b)?)?;
                match test.head.builtin()? {
                    B::Gt => cmp.is_gt(),
                    B::Ge => cmp.is_ge(),
                    B::Lt => cmp.is_lt(),
                    B::Le => cmp.is_le(),
                    B::Equal => cmp.is_eq(),
                    B::Unequal => cmp.is_ne(),
                    _ => return None,
                }
            };
            get(if take { x } else { y })
        }
        (B::Get | B::Get0, [xs, i]) => {
            let index = usize::try_from(match scalars.get(i)?.as_ref()? {
                Scalar::Int(i) => *i,
                _ => return None,
            })
            .ok()?
            .checked_sub(usize::from(op == B::Get))?;
            if let Some(prefix) = graph::expect_call(m, resolve(*xs)?, B::Cumsum) {
                return sum(vector(*prefix.args.first()?)?.get(..=index)?);
            }
            get(vector(*xs)?.get(index)?)
        }
        (B::Sum | B::Mean | B::Prod | B::L1norm | B::L2norm | B::Minimum | B::Maximum, [xs]) => {
            let args = vector(*xs)?;
            if matches!(op, B::Maximum | B::Minimum) {
                let (first, rest) = args.split_first()?;
                let mut best = get(first)?;
                for x in rest {
                    let next = get(x)?;
                    if next.compare(&best)?.is_gt() == (op == B::Maximum) {
                        best = next;
                    }
                }
                return Some(best);
            }
            if op == B::Prod {
                return args
                    .iter()
                    .try_fold(Magnitude::scalar(1.)?, |a, b| a.product(&get(b)?));
            }
            if matches!(op, B::L1norm | B::L2norm) {
                let mut total = Magnitude::default();
                for x in args {
                    let value = get(x)?;
                    let term = if op == B::L1norm {
                        value.abs()
                    } else {
                        value.product(&value)?
                    };
                    total = total.sum(term)?;
                }
                return if op == B::L2norm {
                    total.sqrt()
                } else {
                    Some(total)
                };
            }
            let mut total = sum(args)?;
            if op == B::Mean {
                total = total.quotient(&Magnitude::scalar(args.len() as f64)?)?;
            }
            let plain = args.iter().try_fold(0_f64, |s, x| Some(s + number(x)?));
            total.restore |= plain == Some(0.) && !total.digits.is_empty();
            Some(total)
        }
        // At scales below the least normal value the nonlinear correction
        // is smaller than one unit in the last place of the significand.
        (
            B::Expm1
            | B::Log1p
            | B::Sin
            | B::Sinh
            | B::Tan
            | B::Atan
            | B::Asin
            | B::Asinh
            | B::Atanh,
            [x],
        ) if get(x)?.log() < f64::MIN_POSITIVE.ln() => get(x),
        _ => None,
    }
}

fn fixed_weight(m: &mut Module, root: NodeId) -> Option<Magnitude> {
    let root = constant_target(m, root, &super::promoted_input_names(m))?;
    let root = super::inline_expression(m, root);
    let mut weights = HashMap::new();
    fold_roots(
        m,
        vec![(root, false)],
        &mut HashMap::new(),
        Some(&mut weights),
    );
    weights.remove(&root)
}

pub(crate) fn fixed_sign(m: &mut Module, root: NodeId) -> Option<Ordering> {
    Some(fixed_weight(m, root)?.sign())
}

pub(crate) fn fixed_cmp(m: &mut Module, left: NodeId, right: NodeId) -> Option<Ordering> {
    fixed_weight(m, left)?.compare(&fixed_weight(m, right)?)
}

pub(crate) fn nonzero_tiny(m: &mut Module, root: NodeId) -> bool {
    fixed_weight(m, root).is_some_and(|x| !x.sign().is_eq() && x.log().exp() == 0.)
}

pub(crate) fn positive_tiny(m: &mut Module, root: NodeId) -> bool {
    fixed_weight(m, root).is_some_and(|x| x.sign().is_gt() && x.log().exp() == 0.)
}

pub(crate) fn folded_weight(m: &mut Module, root: NodeId) -> Option<FoldedWeight> {
    let value = fixed_weight(m, root)?;
    if value.sign().is_eq() {
        return Some(FoldedWeight::Zero);
    }
    let log = value.log();
    let portable = (f64::from(f32::MIN_POSITIVE).ln()..=f64::from(f32::MAX).ln()).contains(&log);
    ((value.restore || !portable) && value.sign().is_gt())
        .then(|| FoldedWeight::Log(alloc_real_result(m, log)))
}

fn fold_roots(
    m: &mut Module,
    mut pending: Vec<(NodeId, bool)>,
    replacements: &mut HashMap<NodeId, NodeId>,
    mut weights: Option<&mut HashMap<NodeId, Magnitude>>,
) -> HashMap<NodeId, Option<Scalar>> {
    // This phase only allocates new nodes, so cached values stay valid until
    // replacements are applied below. Rewrites get a fresh cache next sweep.
    let read_constants = weights.is_some();
    let mut scalars = HashMap::new();
    // A weight proof can establish finiteness without rounding a value.
    // Track a magnitude bound and whether strict positivity is proved.
    let mut finite = HashMap::new();
    let promoted = super::promoted_input_names(m);
    pending.reverse();
    // Nodes pushed as `ready = true` and not yet finished. A node reached again
    // while still in this set is on a reference cycle.
    let mut open: HashSet<NodeId> = HashSet::new();
    while let Some((id, ready)) = pending.pop() {
        if scalars.contains_key(&id) {
            continue;
        }
        if ready {
            open.remove(&id);
            let value = match self_ref_target(m, id, &promoted) {
                // A reference carries its binding's folded value, so a chain of
                // literal bindings folds in one sweep rather than one link per
                // fixpoint round. The reference itself stays for alias
                // resolution.
                Some(rhs) => scalars.get(&rhs).cloned().flatten(),
                // A proof may read infinity. Do not rewrite it as a numeric literal.
                None if read_constants
                    && matches!(
                        m.const_ref(id),
                        Some(flatppl_core::ConstRef::Builtin(BuiltinId::Inf))
                    ) =>
                {
                    Some(Scalar::Real(f64::INFINITY))
                }
                None => fold_scalar(m, id, &scalars, replacements),
            };
            let value = if read_constants && value.is_none() {
                match self_ref_target(m, id, &promoted) {
                    Some(rhs) if finite.contains_key(&rhs) => {
                        finite.insert(id, finite[&rhs]);
                        None
                    }
                    _ => scalar_limit(m, id, &scalars, &mut finite, &promoted),
                }
            } else {
                value
            };
            scalars.insert(id, value);
            if let Some(weights) = weights.as_deref_mut()
                && let Some(mut w) = weight_magnitude(m, id, &scalars, weights, &promoted)
            {
                if w.sign().is_eq() {
                    if scalars[&id].is_none() {
                        scalars.insert(id, Some(Scalar::Real(0.)));
                    }
                } else {
                    let log = w.log();
                    w.restore |= log < f64::MIN_POSITIVE.ln() || log > f64::MAX.ln();
                    if w.restore && log.exp() == 0. {
                        finite.insert(id, (0., false));
                    }
                    // A quotient of overflowing products may be finite.
                    if matches!(scalars[&id], Some(Scalar::Real(v)) if v.is_nan()) {
                        scalars.insert(id, None);
                    }
                }
                weights.insert(id, w);
            }
        } else if open.contains(&id) {
            continue;
        } else {
            open.insert(id);
            pending.push((id, true));
            match self_ref_target(m, id, &promoted) {
                Some(rhs) => pending.push((rhs, false)),
                None => pending.extend(
                    m.node(id)
                        .children()
                        .into_iter()
                        .rev()
                        .map(|id| (id, false)),
                ),
            }
        }
    }
    scalars
}

// Keep roundoff as nonoverlapping partials until cancellation is complete.
// A single remaining component is exactly representable. Several components
// cannot be collapsed to a scalar for use in subsequent equality proofs.
fn sum_parts(values: &[f64]) -> Option<Vec<f64>> {
    let mut parts = Vec::<f64>::new();
    for &value in values {
        let mut x = value;
        let mut n = 0;
        for i in 0..parts.len() {
            let mut y = parts[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let sum = x + y;
            if !sum.is_finite() {
                return None;
            }
            let residual = y - (sum - x);
            if residual != 0. {
                parts[n] = residual;
                n += 1;
            }
            x = sum;
        }
        parts.truncate(n);
        if x != 0. {
            parts.push(x);
        }
    }
    Some(parts)
}

fn exact_sum(values: &[f64]) -> Option<f64> {
    match sum_parts(values)?.as_slice() {
        [] => Some(0.),
        [x] => Some(*x),
        _ => None,
    }
}

fn exact_reduction(op: BuiltinId, values: &[f64]) -> Option<f64> {
    use BuiltinId as B;
    match op {
        B::Maximum => values.iter().copied().reduce(f64::max),
        B::Minimum => values.iter().copied().reduce(f64::min),
        B::Sum => exact_sum(values),
        B::Mean if !values.is_empty() => {
            let total = exact_sum(values)?;
            let n = values.len() as f64;
            let mean = total / n;
            (mean.mul_add(n, -total) == 0.).then_some(mean)
        }
        B::Prod if values.contains(&0.) => Some(0.),
        B::Prod => values.iter().try_fold(1_f64, |p, &x| {
            let product = p * x;
            (product != 0. && p.mul_add(x, -product) == 0.).then_some(product)
        }),
        B::Var | B::Std if values.len() > 1 && values.iter().all(|&x| x == values[0]) => Some(0.),
        B::L1norm | B::L2norm if values.iter().all(|&x| x == 0.) => Some(0.),
        _ => None,
    }
}

// Only exact limits enter arithmetic. In particular, do not propagate a
// rounded exponential into a subtraction that could appear to cancel.
fn scalar_limit(
    m: &Module,
    id: NodeId,
    scalars: &HashMap<NodeId, Option<Scalar>>,
    finite: &mut HashMap<NodeId, (f64, bool)>,
    promoted: &HashSet<flatppl_core::Symbol>,
) -> Option<Scalar> {
    use BuiltinId as B;
    let Node::Call(c) = m.node(id) else {
        return None;
    };
    let number = |x: &NodeId| match scalars.get(x)?.as_ref()? {
        Scalar::Real(v) => Some(*v),
        Scalar::Int(v) => Some(*v as f64),
        _ => None,
    };
    let resolve = |v| constant_target(m, v, promoted);
    let vector = |v| graph::expect_call(m, resolve(v)?, B::Vector).map(|call| call.args.as_ref());
    let magnitude = |x: &NodeId| {
        number(x)
            .filter(|v| v.is_finite())
            .map(f64::abs)
            .or_else(|| finite.get(x).map(|p| p.0))
    };
    match (c.head.builtin(), c.args.as_ref()) {
        (
            Some(
                B::Sin
                | B::Sinh
                | B::Tan
                | B::Tanh
                | B::Asin
                | B::Asinh
                | B::Atan
                | B::Atanh
                | B::Log1p
                | B::Expm1,
            ),
            [x],
        ) if number(x)? == 0. => Some(Scalar::Real(number(x)?)),
        (Some(B::Cos | B::Cosh), [x]) if number(x)? == 0. => Some(Scalar::Real(1.)),
        (Some(B::Abs), [x]) => Some(Scalar::Real(number(x)?.abs())),
        (Some(B::Abs2), [x]) => {
            let x = number(x)?;
            let square = x * x;
            (square != 0. || x == 0.).then_some(Scalar::Real(square))
        }
        (Some(B::Round), [x]) => Some(Scalar::Real(number(x)?.round_ties_even())),
        (Some(B::Floor), [x]) => Some(Scalar::Real(number(x)?.floor())),
        (Some(B::Ceil), [x]) => Some(Scalar::Real(number(x)?.ceil())),
        (Some(op @ (B::Min | B::Max)), [x, y]) => {
            let (a, b) = (number(x)?, number(y)?);
            if a.is_nan() || b.is_nan() {
                return None;
            }
            Some(Scalar::Real(if op == B::Min { a.min(b) } else { a.max(b) }))
        }
        (
            Some(
                op @ (B::Sum
                | B::Mean
                | B::Prod
                | B::Maximum
                | B::Minimum
                | B::Std
                | B::Var
                | B::L1norm
                | B::L2norm),
            ),
            [xs],
        ) => {
            let items = vector(*xs)?;
            if op == B::Prod
                && items.iter().any(|x| number(x) == Some(0.))
                && items.iter().all(|x| magnitude(x).is_some())
            {
                return Some(Scalar::Real(0.));
            }
            if matches!(op, B::Sum | B::Mean)
                && let [x, y] = items
                && magnitude(x).is_some()
                && magnitude(y).is_some()
                && [(*x, *y), (*y, *x)].into_iter().any(|(a, b)| {
                    resolve(b)
                        .and_then(|b| graph::expect_call(m, b, B::Neg))
                        .is_some_and(|c| matches!(c.args.as_ref(), [t] if m.structural_eq(a, *t)))
                })
            {
                return Some(Scalar::Real(0.));
            }
            let values = items
                .iter()
                .map(|x| number(x).filter(|v| v.is_finite()))
                .collect::<Option<Vec<_>>>()?;
            exact_reduction(op, &values).map(Scalar::Real)
        }
        (Some(op @ (B::Get | B::Get0)), [xs, i]) => {
            let Scalar::Int(index) = scalars.get(i)?.as_ref()? else {
                return None;
            };
            let offset = usize::try_from(*index)
                .ok()?
                .checked_sub(usize::from(op == B::Get))?;
            if let Some(prefix) = graph::expect_call(m, resolve(*xs)?, B::Cumsum) {
                let items = vector(*prefix.args.first()?)?.get(..=offset)?;
                let values = items.iter().map(number).collect::<Option<Vec<_>>>()?;
                return exact_sum(&values).map(Scalar::Real);
            }
            scalars.get(vector(*xs)?.get(offset)?)?.clone()
        }
        (Some(B::Log), [x]) if finite.get(x).is_some_and(|p| p.1) => {
            // A positive finite input lies between the smallest
            // subnormal and the largest finite real.
            finite.insert(id, (-f64::from_bits(1).ln(), false));
            None
        }
        (Some(B::Log), [x]) => match number(x)? {
            0. => Some(Scalar::Real(f64::NEG_INFINITY)),
            1. => Some(Scalar::Real(0.)),
            v => {
                if v.is_finite() && v > 0. {
                    finite.insert(id, (v.ln().abs(), v > 1.));
                }
                None
            }
        },
        (Some(B::Softplus), [x]) => {
            let v = number(x)?;
            if v.is_finite() {
                finite.insert(id, (v.max(0.) + 1., v >= 0. || v.exp() > 0.));
            }
            None
        }
        (Some(B::Sub), [x, y])
            if magnitude(x).is_some()
                && magnitude(y).is_some()
                && m.structural_eq(resolve(*x)?, resolve(*y)?) =>
        {
            Some(Scalar::Real(0.))
        }
        (Some(B::Neg), [x]) => {
            let bound = magnitude(x)?;
            finite.insert(id, (bound, false));
            None
        }
        (Some(B::Mul), [x, y]) => {
            let bound = magnitude(x)? * magnitude(y)?;
            if number(x) == Some(0.) || number(y) == Some(0.) {
                return Some(Scalar::Real(0.));
            }
            if bound.is_finite() {
                finite.insert(id, (bound, false));
            }
            None
        }
        (Some(B::Add | B::Sub), [x, y]) => {
            let bound = magnitude(x)? + magnitude(y)?;
            if bound.is_finite() {
                finite.insert(id, (bound, false));
            }
            None
        }
        (Some(BuiltinId::Exp), [x]) => {
            let v = number(x)?;
            if v == f64::NEG_INFINITY || v == 0. {
                return Some(Scalar::Real(v.exp()));
            }
            let result = v.exp();
            if result.is_finite() {
                finite.insert(id, (result, result > 0.));
            }
            None
        }
        _ => None,
    }
}

fn constant_target(
    m: &Module,
    mut id: NodeId,
    promoted: &HashSet<flatppl_core::Symbol>,
) -> Option<NodeId> {
    for _ in 0..=m.node_count() {
        match self_ref_target(m, id, promoted) {
            Some(rhs) => id = rhs,
            None => return Some(id),
        }
    }
    None
}

/// The right-hand side a `(%ref self x)` node reads its value from, unless `x`
/// is missing or promoted to a function argument by the `inputs` ABI (whose
/// value is not the binding's own, see [`resolve_alias_refs`]).
fn self_ref_target(
    m: &Module,
    id: NodeId,
    promoted: &HashSet<flatppl_core::Symbol>,
) -> Option<NodeId> {
    let Node::Ref(Ref {
        ns: RefNs::SelfMod,
        name,
    }) = m.node(id)
    else {
        return None;
    };
    if promoted.contains(name) {
        return None;
    }
    Some(m.binding(m.binding_by_name(*name)?).rhs)
}

/// Fold one node after its children. `None` is cached too: shared nonconstant
/// subgraphs must not be walked again through each incoming edge.
fn fold_scalar(
    m: &mut Module,
    id: NodeId,
    scalars: &HashMap<NodeId, Option<Scalar>>,
    out: &mut HashMap<NodeId, NodeId>,
) -> Option<Scalar> {
    let children: Vec<NodeId> = m.node(id).children();
    let child_scalars: Vec<Option<Scalar>> = children.iter().map(|c| scalars[c].clone()).collect();

    let Node::Call(c) = m.node(id) else {
        if let Node::Lit(s) = m.node(id) {
            return Some(s.clone());
        }
        return None;
    };
    let CallHead::Builtin(sym) = c.head else {
        return None;
    };
    let op = m.resolve(sym).to_string();
    let nargs = c.args.len();
    if op == "checked" && nargs == 2 && child_scalars[1] == Some(Scalar::Bool(true)) {
        out.insert(id, c.args[0]);
        return child_scalars[0].clone();
    }
    // Binary arithmetic on two literal operands. IEEE-754-EXACT cases only, so
    // the folded literal is bit-identical to what the JS engine computes (the
    // det-js numeric equivalence gate):
    // * Int × Int for add/sub/mul → Int (exact integer arithmetic; `checked_*`
    //   leaves an overflowing fold un-done rather than falling back to an
    //   inexact `f64`).
    // * mixed Int/Real or Real × Real for add/sub/mul/divide → Real (all four are
    //   IEEE-754 correctly rounded; `divide` is real division, so an Int operand
    //   promotes to `f64` and the result is Real).
    // * `pow` ONLY with a small WHOLE exponent → `powi` (repeated multiplication,
    //   exact). A non-integer exponent stays UNFOLDED: general real
    //   exponentiation is transcendental, not rounding-mandated, and libm/JS can
    //   disagree in the last bit — folding it would break the bit-identical gate.
    if nargs == 2 && c.named.is_empty() {
        let (l, r) = (&child_scalars[0], &child_scalars[1]);
        // Int × Int add/sub/mul → exact Int; divide/pow on ints fall through to
        // the f64 path (divide is real division; pow uses `powi`).
        if let (Some(Scalar::Int(a)), Some(Scalar::Int(b))) = (l, r) {
            let folded = match op.as_str() {
                "add" => Some(a.checked_add(*b)),
                "sub" => Some(a.checked_sub(*b)),
                "mul" => Some(a.checked_mul(*b)),
                // Int^Int with a small NON-NEGATIVE exponent stays Int
                // (`checked_pow`; overflow leaves it unfolded), matching the
                // `Integer ⊔ Integer = Integer` promotion rule (`infer::promote2`)
                // that add/sub/mul also honor. A NEGATIVE exponent is real
                // (`2 ^ -1 = 0.5`) → fall through to the f64 path below.
                "pow" if *b >= 0 && *b <= 64 => {
                    Some(u32::try_from(*b).ok().and_then(|e| a.checked_pow(e)))
                }
                _ => None,
            };
            if let Some(checked) = folded {
                let v = checked?; // overflow → leave unfolded (no f64 fallback)
                // §11 "Literal values" forbids a signed atom; `i64::MIN` has
                // no positive counterpart (`checked_neg` fails), so leave that
                // one boundary value unfolded rather than lose the magnitude.
                let lit = alloc_int_result(m, v)?;
                out.insert(id, lit);
                return Some(Scalar::Int(v));
            }
        }
        // Promote Int→f64; fold mixed/real (and int divide/pow) to a Real literal.
        let as_f = |s: &Option<Scalar>| match s {
            Some(Scalar::Int(i)) => Some(*i as f64),
            Some(Scalar::Real(x)) => Some(*x),
            _ => None,
        };
        if let (Some(a), Some(b)) = (as_f(l), as_f(r)) {
            let rf = canonical_real(match op.as_str() {
                "add" => a + b,
                "sub" => a - b,
                "mul" => a * b,
                "divide" => a / b,
                "pow" if is_whole_small(b) => a.powi(b as i32),
                _ => return None,
            });
            // Keep a nonzero product or quotient available to log-density
            // lowering even if the corresponding real literal underflows.
            if rf == 0.
                && a != 0.
                && b != 0.
                && a.is_finite()
                && b.is_finite()
                && matches!(op.as_str(), "mul" | "divide" | "pow")
            {
                return None;
            }
            let lit = alloc_real_result(m, rf);
            out.insert(id, lit);
            return Some(Scalar::Real(rf));
        }
    }
    // Unary ops on one literal real. `neg` is exact (sign flip only, no
    // rounding); `sqrt` is IEEE-754-mandated correctly rounded, so it is also
    // bit-identical across conforming implementations. `log`/`exp` are
    // deliberately EXCLUDED for the same reason `pow` is above: they are not
    // rounding-mandated and can diverge in the last bit between Rust's libm and
    // the JS engine's Math.log/Math.exp — folding them here would risk breaking
    // the bit-identical det-js equivalence gate. Leaving `log`/`exp` unevaluated
    // also matches the "flatppl-rust is not a density engine" boundary: the
    // determiniser normalizes the IR, it does not pre-compute transcendental
    // function values that belong to the evaluating engine. `abs` is ALSO
    // deliberately excluded despite being exact: `log(abs(k))` is the
    // established canonical symbolic form for a pushfwd/locscale log-volume
    // term (see `pushfwd_golden.rs`/`density_golden.rs`, five existing goldens
    // pin `(abs <k>)` unevaluated as "logvol = log|k|") — folding it away would
    // erase that documented, human-legible structure for no numeric benefit.
    if nargs == 1
        && c.named.is_empty()
        && let Some(Scalar::Real(a)) = &child_scalars[0]
    {
        let r = canonical_real(match op.as_str() {
            "neg" => -a,
            "sqrt" => a.sqrt(),
            _ => return None,
        });
        // A negative `neg` result means `id` is already the canonical
        // `(neg <positive>)` shape (§11 "Literal values"): replacing it
        // here would just rebuild that same shape under a fresh id every
        // sweep, so leave the node unfolded and only propagate its value.
        // A parent combining it with another operand still sees `r` via
        // the returned `Scalar` and can fold on top of it as usual.
        if op == "neg" && r.is_sign_negative() {
            return Some(Scalar::Real(r));
        }
        let lit = alloc_real_result(m, r);
        out.insert(id, lit);
        return Some(Scalar::Real(r));
    }
    None
}

// Arithmetic can produce either sign of NaN. Use one NaN before caching the
// result or deciding whether its sign needs a negation in the graph.
fn canonical_real(value: f64) -> f64 {
    if value.is_nan() { f64::NAN } else { value }
}

/// Materialize a real fold result as canonical IR: §11 "Literal values"
/// forbids a signed atom, so a negative value becomes `neg(<positive Lit>)`
/// instead of `Lit(<negative>)`. This includes negative zero, whose sign
/// is observable through division and atan2.
fn alloc_real_result(m: &mut Module, v: f64) -> NodeId {
    if v.is_sign_negative() {
        let pos = m.alloc(Node::Lit(Scalar::Real(-v)));
        graph::call(m, BuiltinId::Neg, &[pos])
    } else {
        m.alloc(Node::Lit(Scalar::Real(v)))
    }
}

/// Materialize an int fold result as canonical IR, mirroring
/// [`alloc_real_result`]. `None` iff `v == i64::MIN`, whose magnitude has no
/// positive `i64` representation (`checked_neg` fails) — the caller leaves
/// that boundary value unfolded rather than lose it.
fn alloc_int_result(m: &mut Module, v: i64) -> Option<NodeId> {
    if v < 0 {
        let mag = v.checked_neg()?;
        let pos = m.alloc(Node::Lit(Scalar::Int(mag)));
        Some(graph::call(m, BuiltinId::Neg, &[pos]))
    } else {
        Some(m.alloc(Node::Lit(Scalar::Int(v))))
    }
}

/// A whole number in the small range where `f64::powi` (repeated multiplication)
/// is exact and cheap — the only `pow` exponents `fold_scalar` folds. Its
/// result is bit-identical to the JS engine's `Math.pow` (flatppl-js
/// `value-ops.ts`), whose V8 integer-exponent fast path coincides with `powi`
/// (verified across the ±64 range). A non-whole or large exponent is left for
/// the evaluating engine (transcendental / avoid a huge unrolled product).
fn is_whole_small(x: f64) -> bool {
    x.fract() == 0.0 && x.abs() <= 64.0
}

/// True iff `rhs` is the canonical `(neg <positive Lit>)` shape a negative
/// fold result takes under §11 "Literal values" (see `alloc_real_result` /
/// `alloc_int_result`). Treated as trivial for alias inlining alongside a
/// bare `Lit`: without this, a binding whose folded value happens to be
/// negative is no longer a `Lit` itself, so its references would stop being
/// inlined and a downstream `const_fold` could never fold back through it —
/// the exact regression this rule prevents.
fn is_canonical_neg_literal(m: &Module, rhs: NodeId) -> bool {
    let Node::Call(c) = m.node(rhs) else {
        return false;
    };
    let CallHead::Builtin(sym) = c.head else {
        return false;
    };
    c.args.len() == 1
        && c.named.is_empty()
        && sym == BuiltinId::Neg
        && matches!(m.node(c.args[0]), Node::Lit(_))
}

/// Binding name -> trivial replacement, for every binding [`resolve_alias_refs`]
/// inlines.
fn trivial_bindings(m: &Module) -> HashMap<flatppl_core::Symbol, NodeId> {
    // A binding the `inputs` ABI promotes to a function argument keeps its
    // references: substituting its value would bake the argument away (§13's
    // phase table replaces the computed value with the argument).
    let promoted = super::promoted_input_names(m);
    m.bindings()
        .filter(|(_, b)| {
            let is_trivial = matches!(m.node(b.rhs), Node::Lit(_) | Node::Const(_) | Node::Ref(_))
                || is_canonical_neg_literal(m, b.rhs);
            is_trivial && !promoted.contains(&b.name)
        })
        .map(|(_, b)| (b.name, b.rhs))
        .collect()
}

/// Whether [`resolve_alias_refs`] would rewrite anything: a binding other than
/// `inputs` reads a trivial binding. Read-only, so a canonical module costs one
/// walk and no copy.
pub(crate) fn has_alias_refs(m: &Module) -> bool {
    let trivial = trivial_bindings(m);
    if trivial.is_empty() {
        return false;
    }
    let mut seen = HashSet::new();
    m.bindings().any(|(bid, b)| {
        if super::is_reserved_abi_binding(m, bid) {
            return false;
        }
        let mut stack = vec![b.rhs];
        while let Some(id) = stack.pop() {
            if let Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) = m.node(id)
            {
                // A binding's own self-reference is the guarded no-op case.
                if trivial.contains_key(name) && !(id == b.rhs && *name == b.name) {
                    return true;
                }
            } else if seen.insert(id) {
                stack.extend(m.node(id).children());
            }
        }
        false
    })
}

/// Replace `(%ref self x)` where `x` binds a trivial value — another ref leaf,
/// a `Const`, a `Lit`, or the canonical `(neg <Lit>)` shape — with that value.
/// Non-trivial bindings are left (inlining them would duplicate shared
/// subterms; leave that to CSE / the rewriter).
pub(crate) fn resolve_alias_refs(m: &mut Module) -> bool {
    let trivial = trivial_bindings(m);
    if trivial.is_empty() {
        return false;
    }
    let mut changed = false;
    let pairs: Vec<(flatppl_core::BindingId, NodeId, flatppl_core::Symbol)> =
        m.bindings().map(|(bid, b)| (bid, b.rhs, b.name)).collect();
    // Original nodes and the replacement snapshot stay fixed during this sweep.
    // Cache only roots whose own name is absent from the replacement map, so
    // their self-name guard cannot change the result of a shared subtree.
    let mut mapped = vec![None; m.node_count()];
    let mut pending = Vec::new();
    for (bid, root, self_name) in pairs {
        if super::is_reserved_abi_binding(m, bid) {
            continue;
        }
        let mut replace = |m: &Module, id| {
            if let Node::Ref(Ref {
                ns: RefNs::SelfMod,
                name,
            }) = m.node(id)
            {
                // Do not rewrite a binding's own self-reference into itself
                // (a trivial binding whose RHS is literally `%ref self <name>`
                // referring to itself would otherwise loop forever across
                // sweeps; that shape shouldn't occur, but the guard is free).
                if *name != self_name {
                    return trivial.get(name).copied();
                }
            }
            None
        };
        let new = if trivial.contains_key(&self_name) {
            map_tree(m, root, &mut replace)
        } else {
            pending.push((root, false));
            while let Some((id, ready)) = pending.pop() {
                if mapped[id.index()].is_some() {
                    continue;
                }
                if ready {
                    let children = m.node(id).children();
                    let replacements: Vec<_> = children
                        .iter()
                        .map(|child| mapped[child.index()].expect("children precede parents"))
                        .collect();
                    mapped[id.index()] = Some(if replacements == children {
                        id
                    } else {
                        rebuild_with_children(m, id, &replacements)
                    });
                } else if let Some(replacement) = replace(m, id) {
                    // Return the snapshot's raw replacement, not its mapped
                    // result: alias chains advance only on the next sweep.
                    mapped[id.index()] = Some(replacement);
                } else {
                    pending.push((id, true));
                    pending.extend(
                        m.node(id)
                            .children()
                            .into_iter()
                            .rev()
                            .map(|id| (id, false)),
                    );
                }
            }
            mapped[root.index()].expect("binding root visited")
        };
        if new != root {
            m.set_binding_rhs(bid, new);
            changed = true;
        }
    }
    changed
}

/// Zero any unreferenced, engine-generated (`synthetic`) binding to a
/// fixpoint — a generalization of `driver::sweep_dead_measure_bindings`
/// (which only sweeps measure/likelihood-typed dead bindings during the
/// greedy legalizer loop) to ANY value-typed dead SYNTHETIC binding orphaned
/// by `const_fold`/`resolve_alias_refs`.
///
/// **Deliberately requires `synthetic`, not just `!public`.** `Binding::public`
/// is purely a name-shape convention ("does not start with `_`") — it says
/// nothing about whether a binding is a meaningful, externally-queryable
/// value. A scoring harness's `__score__` binding (the flatppl-testsuite/CLI
/// convention: append `__score__ = logdensityof(...)` and query it by name)
/// is `!public` under that convention yet is exactly the value an external
/// caller wants read back. An earlier cut of this sweep used `!public` alone
/// as the eligibility guard and silently zeroed `__score__` to `0.0` — caught
/// by the numeric det-js equivalence gate (canon vs. no-canon
/// scores diverged), not by any existing golden, because no prior test named
/// a binding with a leading underscore. `synthetic` (set only by the parser,
/// for a lifted anon / `%mlhs` split, and by determinizer-internal scaffolding
/// — never by a user-chosen or harness-chosen name) is the correct predicate:
/// no external caller can be depending on a name it never chose. Never
/// touches a `%public` binding either, for the same reason `sweep_dead_measure_bindings`
/// doesn't: a public name is part of the model's declared interface even if
/// nothing internal refers to it. Mirrors the existing sweep's convention of
/// zeroing the RHS to `Lit(Real(0.0))` rather than removing the binding:
/// `Module` has no binding-removal API, and downstream code / golden tests
/// already expect a swept binding to survive as `(%bind name 0.0)`.
pub(crate) fn sweep_dead_bindings(m: &mut Module) -> bool {
    let mut changed = false;
    loop {
        // `is_zeroed_sentinel` excludes a binding already swept: without it, a
        // zeroed synthetic/unreferenced binding is STILL synthetic and STILL
        // unreferenced (zeroing its RHS doesn't change either), so it would
        // match the filter again next iteration and get re-zeroed forever —
        // an infinite loop (unlike `driver::sweep_dead_measure_bindings`, whose
        // eligibility is keyed on the RHS being a combinator op or
        // Measure/Likelihood/Kernel-*typed*; a zeroed `Lit` fails that check on
        // its own, so that sweep's loop naturally drops it and terminates).
        let mut dead: Vec<flatppl_core::BindingId> = m
            .bindings()
            .filter(|(_, b)| !b.public && b.synthetic && !is_zeroed_sentinel(m, b.rhs))
            .map(|(bid, _)| bid)
            .collect();
        if dead.is_empty() {
            break;
        }
        let referenced = referenced_binding_names(m, false);
        dead.retain(|bid| !referenced.contains(&m.binding(*bid).name));
        if dead.is_empty() {
            break;
        }
        for bid in dead {
            let zero = m.alloc(Node::Lit(Scalar::Real(0.0)));
            m.set_binding_rhs(bid, zero);
        }
        changed = true;
    }
    changed
}

/// True iff `rhs` is already the sweep's own zero-literal sentinel
/// (`Lit(Real(0.0))`) — i.e. this binding was already swept (or happens to be
/// a source-level `= 0.0`, which is output-identical either way).
fn is_zeroed_sentinel(m: &Module, rhs: NodeId) -> bool {
    matches!(m.node(rhs), Node::Lit(Scalar::Real(z)) if *z == 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expression(expr: &str) -> (Module, NodeId) {
        let source = format!("t = 1.0e-200 * 1.0e-200\nw = {expr}");
        let mut m = flatppl_syntax::parse(&source).unwrap();
        let diagnostics = flatppl_infer::infer(&mut m);
        assert!(diagnostics.is_empty(), "{source}: {diagnostics:?}");
        let id = m
            .binding(m.binding_by_name(m.symbol("w").unwrap()).unwrap())
            .rhs;
        (m, id)
    }

    #[test]
    fn exact_cancellation_and_nearby_weights_keep_their_sign() {
        for expr in [
            "3.0*t - (t+t+t)",
            "t*143.0 - t*11.0*13.0",
            "abs2(sum([t, t, t]) - 3.0*t)",
            "max(0.0, 5.0*t - 3.0*t - 2.0*t)",
            "sum([t, t, -t, -t])",
            "0.0/t",
            "mean([t, t, t]) - t",
            "t/3.0*3.0 - t",
            "t/(-3.0)*3.0 + t",
            "sum([log(2.0), -log(2.0)])",
            "(1.0e-170 * 1.0e-170)*7.0 - 7.0e-170 * 1.0e-170",
            "exp(-1000.0) - exp(-500.0)*exp(-500.0)",
        ] {
            let (mut m, id) = expression(expr);
            assert!(
                matches!(folded_weight(&mut m, id), Some(FoldedWeight::Zero)),
                "{expr}"
            );
            assert!(!nonzero_tiny(&mut m, id));
        }
        for (expr, sign) in [
            ("-t", Ordering::Less),
            ("0.0 - t", Ordering::Less),
            ("3.0000000000000004*t - (t+t+t)", Ordering::Greater),
            ("3.0*t - (t+t+t) - 1.0e-250 * 1.0e-250", Ordering::Less),
        ] {
            let (mut m, id) = expression(expr);
            assert_eq!(fixed_sign(&mut m, id), Some(sign), "{expr}");
            assert!(nonzero_tiny(&mut m, id));
        }
    }

    #[test]
    fn logarithms_are_taken_after_reductions_and_scaling() {
        let log_t = -400. * std::f64::consts::LN_10;
        for (expr, expected) in [
            ("(1.0 + t) - 1.0", log_t),
            ("sum([1.0e16, 1.0, -1.0e16])", 0.),
            ("sum([1.0, 1.0e-30, -1.0])", 1.0e-30_f64.ln()),
            ("ifelse(2.0 > 1.0, t, 1.0)", log_t),
            ("maximum([t, 0.0])", log_t),
            ("l1norm([t, -t])", log_t + 2_f64.ln()),
            ("l2norm([3.0*t, 4.0*t])", log_t + 5_f64.ln()),
            ("cumsum([t, t])[2]", log_t + 2_f64.ln()),
            ("log1p(t)", log_t),
            ("1.0 - exp(-t)", log_t),
            ("tanh(t)", log_t),
            ("expm1(t)", log_t),
            ("sin(t)", log_t),
            ("sum([1.0, -tanh(400.0)])", 2_f64.ln() - 800.),
            ("tanh(-400.0) + 1.0", 2_f64.ln() - 800.),
            ("1.0 - invlogit(800.0)", -800.),
            ("1.0 / (1.0 + exp(800.0))", -800.),
            ("exp(-1000.0)*exp(990.0)", -10.),
            ("exp(800.0)/exp(800.0)", 0.),
            ("(1.0e200*1.0e200)/(1.0e200*1.0e200)", 0.),
            ("(t/3.0 + t/6.0)*2.0", log_t),
            ("sum([100.0, 1.0e-13]) - 100.0", 1.0e-13_f64.ln()),
        ] {
            let (mut m, id) = expression(expr);
            let Some(FoldedWeight::Log(log)) = folded_weight(&mut m, id) else {
                panic!("expected positive weight: {expr}");
            };
            let Some(Scalar::Real(value)) = folded_scalar(&mut m, log) else {
                panic!("expected fixed logarithm: {expr}");
            };
            assert!(
                (value - expected).abs() < 2e-12,
                "{expr}: {value} vs {expected}"
            );
        }
    }

    #[test]
    fn comparisons_retain_an_offset_below_the_linear_range() {
        let (mut m, hi) = expression("1.0 + t");
        let lo = m.alloc(Node::Lit(Scalar::Real(1.)));
        assert_eq!(fixed_cmp(&mut m, lo, hi), Some(Ordering::Less));
        assert_eq!(fixed_cmp(&mut m, hi, lo), Some(Ordering::Greater));
        for expr in [
            "0.0 * exp(1000.0)",
            "exp(800.0) - exp(800.0)",
            "0.0 / 0.0",
            "sum([0.1, 0.2]) - 0.3",
        ] {
            let (mut m, id) = expression(expr);
            assert_eq!(fixed_sign(&mut m, id), None, "{expr}");
        }
    }
}
