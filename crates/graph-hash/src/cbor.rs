//! The graph format uses definite arrays, text, integers and Booleans.
use flatppl_core::Scalar;
pub type Bytes = Vec<u8>;

fn head(out: &mut Bytes, major: u8, value: u64) {
    let kind = major << 5;
    let size: usize = match value {
        0..=23 => return out.push(kind | value as u8),
        24..=255 => 1,
        256..=65535 => 2,
        65536..=4294967295 => 4,
        _ => 8,
    };
    out.push(kind | (24 + size.trailing_zeros() as u8));
    out.extend_from_slice(&value.to_be_bytes()[8 - size..]);
}
pub fn array(out: &mut Bytes, count: usize) {
    head(out, 4, count as u64)
}
pub fn text(out: &mut Bytes, name: &str) {
    head(out, 3, name.len() as u64);
    out.extend_from_slice(name.as_bytes());
}
pub fn index(out: &mut Bytes, value: usize) {
    head(out, 0, value as u64)
}

fn integer(out: &mut Bytes, n: i64) {
    if n < 0 {
        head(out, 1, !n as u64)
    } else {
        head(out, 0, n as u64)
    }
}

// Convert the coefficient directly to an unsigned major-type 0 integer or
// a positive CBOR bignum. It never passes through a binary float.
fn coefficient(out: &mut Bytes, digits: &str) {
    if let Ok(value) = digits.parse::<u64>() {
        return head(out, 0, value);
    }
    let mut little = Bytes::new();
    for digit in digits.bytes() {
        let mut carry = u16::from(digit - b'0');
        for byte in &mut little {
            carry += u16::from(*byte) * 10;
            *byte = carry as u8;
            carry >>= 8;
        }
        if carry != 0 {
            little.push(carry as u8);
        }
    }
    out.push(0xc2);
    head(out, 2, little.len() as u64);
    out.extend(little.iter().rev());
}

fn decimal(out: &mut Bytes, token: &str) -> Result<(), String> {
    let clean = token.replace('_', "");
    let (main, exp) = clean.split_once(['e', 'E']).unwrap_or((&clean, "0"));
    let digits = main.replace('.', "");
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return Err("unavailable source magnitude".into());
    }
    let digits = digits.trim_start_matches('0');
    array(out, 3);
    text(out, "%real");
    if digits.is_empty() {
        out.extend([0, 0]);
        return Ok(());
    }
    let mantissa = digits.trim_end_matches('0');
    let fraction = main.split_once('.').map_or(0, |(_, r)| r.len());
    let offset = (digits.len() - mantissa.len()) as i64 - fraction as i64;
    let exponent = exp
        .parse::<i64>()
        .ok()
        .and_then(|n| n.checked_add(offset))
        .ok_or("decimal exponent out of range")?;
    coefficient(out, mantissa);
    integer(out, exponent);
    Ok(())
}

pub fn scalar(v: &Scalar, raw: Option<&str>) -> Result<Bytes, String> {
    let mut out = Bytes::new();
    if let Scalar::Decimal(token) = v {
        decimal(&mut out, token)?;
        return Ok(out);
    }
    if let Scalar::Real(value) = v {
        let raw = raw.unwrap_or("").trim();
        if raw
            .as_bytes()
            .first()
            .is_some_and(|c| c.is_ascii_digit() || *c == b'.')
        {
            decimal(&mut out, raw)?;
        } else if *value == 1.0 {
            // Generated unit step in a range.
            decimal(&mut out, "1")?;
        } else {
            return Err("missing exact decimal source".into());
        }
        return Ok(out);
    }
    array(&mut out, 2);
    match v {
        Scalar::Int(n) => {
            text(&mut out, "%int");
            integer(&mut out, *n);
        }
        Scalar::BigInt(digits) => {
            text(&mut out, "%int");
            coefficient(&mut out, digits);
        }
        Scalar::Bool(b) => {
            text(&mut out, "%bool");
            out.push(if *b { 0xf5 } else { 0xf4 });
        }
        Scalar::Str(s) => {
            text(&mut out, "%str");
            text(&mut out, s);
        }
        Scalar::Real(_) | Scalar::Decimal(_) => unreachable!(),
    }
    Ok(out)
}
