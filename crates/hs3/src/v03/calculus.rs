//! Integration and finite differences of scalar HS3 functions.
use super::{Axis, invalid, name, weighted};
use crate::Result;
use crate::expr::rewrite_self_ref;
use flatppl_convert::Builder;
use flatppl_core::id::Symbol;
use flatppl_core::node::{Node, RefNs};
use flatppl_core::{BuiltinId, Module, NodeId, Scalar};
use serde_json::Value;

/// Return the degree in one variable for sums, products and powers.
/// An unrecognized expression that is independent of the variable has degree zero.
fn degree(m: &Module, id: NodeId, axis: Symbol) -> Option<usize> {
    match m.node(id) {
        Node::Ref(r) => Some(usize::from(r.ns == RefNs::SelfMod && r.name == axis)),
        Node::Call(call) => {
            let degrees = call
                .args
                .iter()
                .map(|&v| degree(m, v, axis))
                .collect::<Option<Vec<_>>>()?;
            if !call.named.is_empty() {
                return None;
            }
            match (call.head.builtin(), degrees.as_slice()) {
                (_, ds) if ds.iter().all(|d| *d == 0) => Some(0),
                (Some(BuiltinId::Add | BuiltinId::Sub), [a, b]) => Some(*a.max(b)),
                (Some(BuiltinId::Mul), [a, b]) => a.checked_add(*b),
                (Some(BuiltinId::Neg), [d]) | (Some(BuiltinId::Divide), [d, 0]) => Some(*d),
                (Some(BuiltinId::Pow), [base, 0]) => {
                    let power = match m.node(call.args[1]) {
                        Node::Lit(Scalar::Int(n)) => usize::try_from(*n).ok()?,
                        Node::Lit(Scalar::Real(n)) if *n >= 0.0 && n.fract() == 0.0 => *n as usize,
                        _ => return None,
                    };
                    base.checked_mul(power)
                }
                (Some(BuiltinId::Polynomial), [0, d]) => match m.node(call.args[0]) {
                    Node::Call(c) if c.head.builtin() == Some(BuiltinId::Vector) => {
                        d.checked_mul(c.args.len().saturating_sub(1))
                    }
                    _ => None,
                },
                _ => None,
            }
        }
        _ => Some(0),
    }
}

/// Integrate the positive and negative parts separately because FlatPPL
/// weights must be nonnegative and HS3 integrands may be signed.
pub(crate) fn integral(
    b: &mut Builder,
    _obj: &Value,
    body: NodeId,
    axes: &[Axis],
) -> Result<NodeId> {
    if let [(axis, Some((lo, hi)))] = axes
        && lo.is_finite()
        && hi.is_finite()
    {
        let variable = b.sym(axis);
        if degree(b.m, body, variable).is_some_and(|d| d <= 3) {
            // Simpson's formula is exact on cubics, including signed
            // integrands and polynomials with fitted coefficients.
            let midpoint = b.lit_real(lo.midpoint(*hi));
            let center = rewrite_self_ref(b, body, variable, midpoint);
            let four = b.lit_real(4.0);
            let center = b.call("mul", &[four, center]);
            let lower = b.lit_real(*lo);
            let upper = b.lit_real(*hi);
            let left = rewrite_self_ref(b, body, variable, lower);
            let right = rewrite_self_ref(b, body, variable, upper);
            let endpoints = b.call("add", &[left, right]);
            let sum = b.call("add", &[endpoints, center]);
            let width = b.lit_real(hi / 6.0 - lo / 6.0);
            return Ok(b.call("mul", &[width, sum]));
        }
    }
    let zero = b.lit_real(0.0);
    let pos = b.call("max", &[zero, body]);
    let neg = b.call("neg", &[body]);
    let neg = b.call("max", &[zero, neg]);
    let pos = weighted(b, pos, axes, "weighted")?;
    let neg = weighted(b, neg, axes, "weighted")?;
    let pos = b.call("totalmass", &[pos]);
    let neg = b.call("totalmass", &[neg]);
    Ok(b.call("sub", &[pos, neg]))
}

pub(crate) fn derivative(b: &mut Builder, obj: &Value, body: NodeId) -> Result<NodeId> {
    let x = name(obj, "x")?;
    let order = obj["order"]
        .as_u64()
        .ok_or_else(|| invalid(obj, "derivative order must be a positive integer"))?;
    let eps = obj["eps"]
        .as_f64()
        .filter(|v| *v > 0.0)
        .ok_or_else(|| invalid(obj, "expected a positive finite eps"))?;
    let (weights, denom): (&[(i32, f64)], f64) = match order {
        1 => (&[(-1, -1.0), (1, 1.0)], 2.0),
        2 => (&[(-1, 1.0), (0, -2.0), (1, 1.0)], 1.0),
        3 => (&[(-2, -1.0), (-1, 2.0), (1, -2.0), (2, 1.0)], 2.0),
        _ => return Err(invalid(obj, "derivative order must be 1, 2 or 3")),
    };
    let sym = b.sym(x);
    let x = b.self_ref(x);
    let mut sum = None;
    for &(offset, weight) in weights {
        let sample = if offset == 0 {
            body
        } else {
            let delta = b.lit_real(eps * f64::from(offset));
            let shifted = b.call("add", &[x, delta]);
            rewrite_self_ref(b, body, sym, shifted)
        };
        let w = b.lit_real(weight);
        let term = b.call("mul", &[w, sample]);
        sum = Some(match sum {
            Some(acc) => b.call("add", &[acc, term]),
            None => term,
        });
    }
    let denominator = b.lit_real(denom * eps.powi(order as i32));
    Ok(b.call("divide", &[sum.unwrap(), denominator]))
}
