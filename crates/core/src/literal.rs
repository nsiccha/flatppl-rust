//! Numeric magnitudes shared by both readers after lexical validation.
use crate::{Scalar, decimal::parts};

impl Scalar {
    /// An unsigned integer, with separators and any hex prefix removed.
    pub fn integer_magnitude(digits: &str, hex: bool) -> Option<Self> {
        if let Ok(value) = i64::from_str_radix(digits, if hex { 16 } else { 10 }) {
            return Some(Self::Int(value));
        }
        if digits.is_empty() {
            return None;
        }
        if !hex {
            return digits
                .bytes()
                .all(|c| c.is_ascii_digit())
                .then(|| Self::BigInt(digits.trim_start_matches('0').into()));
        }
        // Convert only out-of-range hex atoms. Accumulate little-endian decimal
        // digits by multiplying by the radix and adding the next nibble.
        let mut decimal = Vec::<u8>::new();
        for digit in digits.chars() {
            let mut carry = digit.to_digit(16)? as u8;
            for d in &mut decimal {
                carry += *d * 16;
                *d = carry % 10;
                carry /= 10;
            }
            while carry != 0 {
                decimal.push(carry % 10);
                carry /= 10;
            }
        }
        Some(Self::BigInt(
            decimal.iter().rev().map(|d| char::from(b'0' + d)).collect(),
        ))
    }

    /// Keep a compact Real only if its shortest spelling denotes exactly
    /// the authored decimal. Equal binary64 bits alone cannot establish this.
    pub fn real_magnitude(text: &str) -> Option<Self> {
        let value = text.parse::<f64>().ok()?;
        if !text.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
            return None;
        }
        let exact = parts(text);
        if exact.0.is_empty() {
            return Some(Self::Real(0.0));
        }
        if value.is_finite() && value != 0.0 && parts(&value.to_string()) == exact {
            return Some(Self::Real(value));
        }
        let (mut digits, point) = exact;
        let canonical = match point {
            Some(p) if p <= 0 && !text.contains(['e', 'E']) => {
                format!("0.{}{digits}", "0".repeat((-p) as usize))
            }
            Some(p) if p > 0 && p <= digits.len() as i64 => {
                if p == digits.len() as i64 {
                    digits.push_str(".0");
                } else {
                    digits.insert(p as usize, '.');
                }
                digits
            }
            Some(p) => {
                if digits.len() > 1 {
                    digits.insert(1, '.');
                }
                format!("{digits}e{}", i128::from(p) - 1)
            }
            // An exponent beyond i64 cannot be expanded. Keep it verbatim
            // and normalize the mantissa to valid JSON number syntax.
            None => {
                let (mantissa, exponent) = text.split_once(['e', 'E'])?;
                let (integer, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
                let integer = integer.trim_start_matches('0');
                format!(
                    "{}.{}e{exponent}",
                    if integer.is_empty() { "0" } else { integer },
                    if fraction.is_empty() { "0" } else { fraction }
                )
            }
        };
        Some(Self::Decimal(canonical.into()))
    }
}
