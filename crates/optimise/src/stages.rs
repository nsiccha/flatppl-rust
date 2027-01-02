//! Closed, finite computations that StableHLO can evaluate at setup.
//! All query inputs, including promoted defaults, remain per-evaluation.

use crate::Dtype;
use crate::engine::Term;

// StableHLO bounds expansions of constant views and reductions.
const MAX_FOLDED_ELEMENTS: u64 = 4096;

#[derive(Clone, Copy)]
pub(super) struct Bounds(pub f64, pub f64);

impl Bounds {
    pub fn literal(x: f64, dtype: Dtype) -> Option<Self> {
        let x = if dtype == Dtype::F32 {
            if x != 0.0 && x.abs() < f64::from(f32::MIN_POSITIVE) {
                return None;
            }
            f64::from(x as f32)
        } else {
            x
        };
        (x.is_normal() || x == 0.0).then_some(Self(x, x))
    }

    pub fn union(self, other: Self) -> Self {
        Self(self.0.min(other.0), self.1.max(other.1))
    }

    pub fn unary(self, op: &str, dtype: Dtype) -> Option<Self> {
        let (min, max) = match dtype {
            Dtype::F32 => (f32::MIN_POSITIVE as f64, f32::MAX as f64),
            Dtype::F64 => (f64::MIN_POSITIVE, f64::MAX),
        };
        let Self(a, b) = self;
        // Conservative output bounds for transcendental functions. The
        // emitter uses target math, which may round differently from the host.
        Some(match op {
            "neg" => Self(-b, -a),
            "abs" => Self(
                if a <= 0.0 && b >= 0.0 {
                    0.0
                } else {
                    a.abs().min(b.abs())
                },
                a.abs().max(b.abs()),
            ),
            "log" if a >= min => Self(min.ln().floor(), max.ln().ceil()),
            "log1p" if a > -1.0 => Self(min.ln().floor(), max.ln().ceil()),
            "exp" if a >= min.ln().ceil() && b <= max.ln().floor() => Self(min, max),
            "expm1" if b <= max.ln().floor() => Self(-1.0, max),
            "sqrt" if a >= 0.0 => Self(a.sqrt() * 0.5, b.sqrt() * 2.0),
            "loggamma" if a >= min && b <= max / max.ln().ceil() => Self(-1.0, max),
            _ => return None,
        })
    }

    fn binary(self, op: &str, rhs: Self, dtype: Dtype) -> Option<Self> {
        let Self(a, b) = self;
        let Self(c, d) = rhs;
        let eval = |x: f64, y: f64| {
            Self::literal(
                match op {
                    "add" => x + y,
                    "sub" => x - y,
                    "mul" => x * y,
                    "min" => x.min(y),
                    "max" => x.max(y),
                    "divide" if c > 0.0 || d < 0.0 => x / y,
                    _ => return None,
                },
                dtype,
            )
        };
        Some(
            eval(a, c)?
                .union(eval(a, d)?)
                .union(eval(b, c)?)
                .union(eval(b, d)?),
        )
    }

    /// The caller has already selected concrete witnesses for every child.
    pub fn of(
        term: &Term,
        known: &[Option<Self>],
        elements: &[u64],
        size: u64,
        dtype: Dtype,
    ) -> Option<Self> {
        match term {
            Term::Real(bits) => Self::literal(f64::from_bits(*bits as u64), dtype),
            Term::Integer(n) if (1..=MAX_FOLDED_ELEMENTS as i64).contains(n) => {
                Some(Self(*n as f64, *n as f64))
            }
            Term::Call(head, args) => {
                match (head.as_str(), args.as_slice()) {
                    ("vector", [first, rest @ ..]) => rest
                        .iter()
                        .try_fold(known[*first]?, |bounds, &x| Some(bounds.union(known[x]?))),
                    ("rowstack", [x]) => known[*x],
                    ("fill", [x, _]) if size <= MAX_FOLDED_ELEMENTS => known[*x],
                    ("reverse" | "transpose" | "adjoint" | "colstack", [x])
                        if size <= MAX_FOLDED_ELEMENTS =>
                    {
                        known[*x]
                    }
                    ("sum", [x]) if elements[*x] <= MAX_FOLDED_ELEMENTS => {
                        // Allow for rounding in a reduction of at most 4096
                        // normal values. A sum of nonnegative inputs stays nonnegative.
                        let Self(a, b) = known[*x]?;
                        let scale = 2.0 * elements[*x] as f64;
                        let lo = if a >= 0.0 { a } else { a * scale };
                        let hi = if b <= 0.0 { b } else { b * scale };
                        Some(Self::literal(lo, dtype)?.union(Self::literal(hi, dtype)?))
                    }
                    (_, [x]) => {
                        known[*x]?.unary(head.strip_prefix("table.").unwrap_or(head), dtype)
                    }
                    (_, [x, y])
                        if let Some(op) = head
                            .strip_prefix("table.")
                            .or_else(|| head.strip_prefix("broadcast.")) =>
                    {
                        known[*x]?.binary(op, known[*y]?, dtype)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}
