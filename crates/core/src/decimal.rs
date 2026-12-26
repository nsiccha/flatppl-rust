//! Decimal magnitudes in source, exchange files and data.

/// Significant digits and decimal point position for a validated number.
/// An empty significand denotes zero. An unrepresentable exponent leaves
/// the position unknown without expanding the magnitude.
pub fn parts(text: &str) -> (String, Option<i64>) {
    let text = text.trim_start_matches(['+', '-']);
    let (mantissa, exp) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let point = mantissa.find('.').unwrap_or(mantissa.len());
    let digits = mantissa.replace('.', "");
    let significant = digits.trim_start_matches('0');
    let scale = exp
        .parse::<i64>()
        .ok()
        .and_then(|e| e.checked_add(point as i64 - (digits.len() - significant.len()) as i64));
    (significant.trim_end_matches('0').into(), scale)
}
