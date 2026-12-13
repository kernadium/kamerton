//! RFC 8785 canonical serialization for protocol-owned JSON values.

use core::cmp::Ordering;
use core::fmt;
use ryu_js::Buffer;

use super::ProtocolJsonValue;

/// Largest integer magnitude representable exactly in IEEE-754 binary64 JSON.
pub const MAXIMUM_SAFE_JSON_INTEGER: i64 = 9_007_199_254_740_991;

/// Syntax rejection while scanning an RFC 8259 / RFC 8785 JSON number lexeme.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JsonNumberSyntaxError {
    /// Leading integer part is absent or does not begin with a JSON digit.
    InvalidInteger,
    /// Integer part starts with a zero followed by another ASCII digit.
    LeadingZero,
    /// Fractional point is not followed by at least one ASCII digit.
    EmptyFraction,
    /// Exponent marker is not followed by at least one ASCII digit.
    EmptyExponent,
}

impl fmt::Display for JsonNumberSyntaxError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidInteger => "JSON number has invalid integer syntax",
            Self::LeadingZero => "JSON number has a leading zero",
            Self::EmptyFraction => "JSON number has an empty fraction",
            Self::EmptyExponent => "JSON number has an empty exponent",
        })
    }
}

impl std::error::Error for JsonNumberSyntaxError {}

/// A protocol JSON value cannot be represented in the frozen RFC 8785 domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProtocolJsonError {
    /// An object repeats a decoded member name.
    DuplicateObjectMember,
    /// A retained number lexeme is not finite JSON binary64.
    InvalidNumber,
    /// An integer lexeme exceeds the interoperable binary64 integer domain.
    UnsafeInteger,
}

impl fmt::Display for ProtocolJsonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::DuplicateObjectMember => "protocol JSON object member is duplicated",
            Self::InvalidNumber => "protocol JSON number is outside the finite binary64 domain",
            Self::UnsafeInteger => "protocol JSON integer is outside the safe binary64 domain",
        })
    }
}

impl std::error::Error for ProtocolJsonError {}

/// Serializes one owned protocol JSON value to exact RFC 8785 UTF-8 bytes.
pub fn canonicalize_protocol_json(value: &ProtocolJsonValue) -> Result<Vec<u8>, ProtocolJsonError> {
    let mut output = String::new();
    write_value(value, &mut output)?;
    Ok(output.into_bytes())
}

/// Formats one configuration-owned finite binary64 value as RFC 8785 text.
///
/// Unlike the protocol's raw-integer adapter, this adapter does not narrow an
/// already represented binary64 value to the protocol safe-integer domain.
/// Configuration admission retains responsibility for its bit/lexeme checks.
///
/// # Errors
/// Returns `InvalidNumber` for NaN or infinity.
pub fn format_configuration_binary64(value: f64) -> Result<String, ProtocolJsonError> {
    write_finite_number(value)
}

fn write_value(value: &ProtocolJsonValue, output: &mut String) -> Result<(), ProtocolJsonError> {
    match value {
        ProtocolJsonValue::Null => output.push_str("null"),
        ProtocolJsonValue::Boolean(value) => output.push_str(if *value { "true" } else { "false" }),
        ProtocolJsonValue::Number(value) => output.push_str(&canonical_number(value)?),
        ProtocolJsonValue::String(value) => write_string(value, output),
        ProtocolJsonValue::Array(values) => {
            output.push('[');
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                write_value(value, output)?;
            }
            output.push(']');
        }
        ProtocolJsonValue::Object(members) => write_object(members, output)?,
    }
    Ok(())
}

fn write_object(
    members: &[(Box<str>, ProtocolJsonValue)],
    output: &mut String,
) -> Result<(), ProtocolJsonError> {
    let mut ordered: Vec<_> = members.iter().collect();
    ordered.sort_by(|left, right| compare_utf16(&left.0, &right.0));
    if ordered.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(ProtocolJsonError::DuplicateObjectMember);
    }

    output.push('{');
    for (index, (name, value)) in ordered.into_iter().enumerate() {
        if index != 0 {
            output.push(',');
        }
        write_string(name, output);
        output.push(':');
        write_value(value, output)?;
    }
    output.push('}');
    Ok(())
}

fn compare_utf16(left: &str, right: &str) -> Ordering {
    left.encode_utf16().cmp(right.encode_utf16())
}

fn write_string(value: &str, output: &mut String) {
    output.push('"');
    for character in value.chars() {
        if let Some(escaped) = short_escape(character) {
            output.push_str(escaped);
        } else if character <= '\u{1f}' {
            use core::fmt::Write as _;
            let _ = write!(output, "\\u{:04x}", u32::from(character));
        } else {
            output.push(character);
        }
    }
    output.push('"');
}

fn short_escape(character: char) -> Option<&'static str> {
    match character {
        '"' => Some("\\\""),
        '\\' => Some("\\\\"),
        '\u{08}' => Some("\\b"),
        '\u{0c}' => Some("\\f"),
        '\n' => Some("\\n"),
        '\r' => Some("\\r"),
        '\t' => Some("\\t"),
        _ => None,
    }
}

fn canonical_number(raw: &str) -> Result<String, ProtocolJsonError> {
    if scan_json_number_lexeme(raw.as_bytes()) != Ok(raw.len()) {
        return Err(ProtocolJsonError::InvalidNumber);
    }
    if is_json_integer_lexeme(raw) {
        let integer = raw
            .parse::<i64>()
            .map_err(|_| ProtocolJsonError::UnsafeInteger)?;
        if !(-MAXIMUM_SAFE_JSON_INTEGER..=MAXIMUM_SAFE_JSON_INTEGER).contains(&integer) {
            return Err(ProtocolJsonError::UnsafeInteger);
        }
    }

    let value = raw
        .parse::<f64>()
        .map_err(|_| ProtocolJsonError::InvalidNumber)?;
    write_finite_number(value)
}

fn write_finite_number(value: f64) -> Result<String, ProtocolJsonError> {
    if !value.is_finite() {
        return Err(ProtocolJsonError::InvalidNumber);
    }
    if value == 0.0 {
        return Ok("0".to_owned());
    }

    let mut buffer = Buffer::new();
    Ok(buffer.format(value).to_owned())
}

/// Reports whether a valid JSON number lexeme has no fractional or exponent part.
#[must_use]
pub fn is_json_integer_lexeme(value: &str) -> bool {
    !value
        .as_bytes()
        .iter()
        .any(|byte| matches!(byte, b'.' | b'e' | b'E'))
}

/// Scans one RFC 8259 / RFC 8785 JSON number prefix from `bytes`, returning its byte length.
///
/// # Errors
/// Returns the exact syntax violation when `bytes` does not start with a valid JSON number.
pub fn scan_json_number_lexeme(bytes: &[u8]) -> Result<usize, JsonNumberSyntaxError> {
    let mut index = usize::from(bytes.first() == Some(&b'-'));
    consume_integer(bytes, &mut index)?;
    consume_fraction(bytes, &mut index)?;
    consume_exponent(bytes, &mut index)?;
    Ok(index)
}

fn consume_integer(bytes: &[u8], index: &mut usize) -> Result<(), JsonNumberSyntaxError> {
    let Some(first) = bytes.get(*index).copied() else {
        return Err(JsonNumberSyntaxError::InvalidInteger);
    };
    match first {
        b'0' => {
            *index += 1;
            if bytes.get(*index).is_some_and(u8::is_ascii_digit) {
                return Err(JsonNumberSyntaxError::LeadingZero);
            }
        }
        b'1'..=b'9' => {
            *index += 1;
            while bytes.get(*index).is_some_and(u8::is_ascii_digit) {
                *index += 1;
            }
        }
        _ => return Err(JsonNumberSyntaxError::InvalidInteger),
    }
    Ok(())
}

fn consume_fraction(bytes: &[u8], index: &mut usize) -> Result<(), JsonNumberSyntaxError> {
    if bytes.get(*index) == Some(&b'.') {
        *index += 1;
        let start = *index;
        while bytes.get(*index).is_some_and(u8::is_ascii_digit) {
            *index += 1;
        }
        if *index == start {
            return Err(JsonNumberSyntaxError::EmptyFraction);
        }
    }
    Ok(())
}

fn consume_exponent(bytes: &[u8], index: &mut usize) -> Result<(), JsonNumberSyntaxError> {
    if matches!(bytes.get(*index), Some(b'e' | b'E')) {
        *index += 1;
        if matches!(bytes.get(*index), Some(b'+' | b'-')) {
            *index += 1;
        }
        let start = *index;
        while bytes.get(*index).is_some_and(u8::is_ascii_digit) {
            *index += 1;
        }
        if *index == start {
            return Err(JsonNumberSyntaxError::EmptyExponent);
        }
    }
    Ok(())
}

#[cfg(test)]
mod when_protocol_json_is_canonicalized {
    use super::*;

    #[rstest::rstest]
    #[case::positive("9007199254740991", "9007199254740992")]
    #[case::negative("-9007199254740991", "-9007199254740992")]
    fn should_preserve_distinct_number_domains_at_adjacent_integer_boundary(
        #[case] safe: &str,
        #[case] unsafe_integer: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // Given: adjacent integer lexemes straddling the protocol-only bound.
        let safe_value = ProtocolJsonValue::Number(safe.into());
        let unsafe_value = ProtocolJsonValue::Number(unsafe_integer.into());
        let finite_value = unsafe_integer.parse::<f64>()?;
        let fractional_lexeme = ProtocolJsonValue::Number(format!("{unsafe_integer}.0").into());

        // When: raw protocol integers and represented configuration numbers adapt.
        let safe_bytes = canonicalize_protocol_json(&safe_value)?;
        let unsafe_bytes = canonicalize_protocol_json(&unsafe_value);
        let configuration_text = format_configuration_binary64(finite_value)?;
        let fractional_bytes = canonicalize_protocol_json(&fractional_lexeme)?;

        // Then: only raw integer admission narrows the otherwise identical writer.
        assert_eq!(safe_bytes, safe.as_bytes());
        assert_eq!(unsafe_bytes, Err(ProtocolJsonError::UnsafeInteger));
        assert_eq!(configuration_text, unsafe_integer);
        assert_eq!(fractional_bytes, unsafe_integer.as_bytes());
        assert_eq!(
            finite_value.to_bits(),
            configuration_text.parse::<f64>()?.to_bits()
        );
        Ok(())
    }

    #[rstest::rstest]
    #[case::nan(f64::NAN)]
    #[case::positive_infinity(f64::INFINITY)]
    #[case::negative_infinity(f64::NEG_INFINITY)]
    fn should_refuse_nonfinite_numbers_before_either_adapter_publishes_bytes(#[case] value: f64) {
        // Given: each nonfinite class outside both closed number domains.
        let protocol = ProtocolJsonValue::Number(value.to_string().into());
        // When: the represented configuration and raw protocol adapters execute.
        let configuration_text = format_configuration_binary64(value);
        let protocol_bytes = canonicalize_protocol_json(&protocol);
        // Then: neither adapter emits text for the forbidden value.
        assert_eq!(configuration_text, Err(ProtocolJsonError::InvalidNumber));
        assert_eq!(protocol_bytes, Err(ProtocolJsonError::InvalidNumber));
    }

    #[test]
    fn should_emit_rfc8785_bytes_when_objects_numbers_and_strings_are_noncanonical() {
        // Given: UTF-16-sensitive keys, noncanonical numbers, and escapable text.
        let value = ProtocolJsonValue::Object(
            vec![
                ("\u{e000}".into(), ProtocolJsonValue::Number("1e+21".into())),
                ("\u{10000}".into(), ProtocolJsonValue::String("€\n".into())),
                (
                    "minus_zero".into(),
                    ProtocolJsonValue::Number("-0.0".into()),
                ),
            ]
            .into_boxed_slice(),
        );

        // When: The generic protocol serializer canonicalizes the value.
        let bytes = canonicalize_protocol_json(&value);

        // Then: UTF-16 key order, ECMAScript numbers, and minimal escapes are exact.
        assert_eq!(
            bytes.as_deref(),
            Ok("{\"minus_zero\":0,\"𐀀\":\"€\\n\",\"\":1e+21}".as_bytes())
        );
    }

    #[test]
    fn should_refuse_value_when_object_member_or_number_is_outside_contract() {
        // Given: One duplicated object and one unsafe integer lexeme.
        let duplicate = ProtocolJsonValue::Object(
            vec![
                ("same".into(), ProtocolJsonValue::Null),
                ("same".into(), ProtocolJsonValue::Boolean(true)),
            ]
            .into_boxed_slice(),
        );
        let unsafe_integer = ProtocolJsonValue::Number("9007199254740992".into());

        // When: Each malformed value is serialized.
        let duplicate_error = canonicalize_protocol_json(&duplicate);
        let integer_error = canonicalize_protocol_json(&unsafe_integer);

        // Then: Neither ambiguous object nor unsafe integer publishes bytes.
        assert_eq!(
            duplicate_error,
            Err(ProtocolJsonError::DuplicateObjectMember)
        );
        assert_eq!(integer_error, Err(ProtocolJsonError::UnsafeInteger));
    }

    #[rstest::rstest]
    #[case::valid_prefix(b"-12.5e+2,next", Ok(8))]
    #[case::invalid_integer(b"+1", Err(JsonNumberSyntaxError::InvalidInteger))]
    #[case::leading_zero(b"01", Err(JsonNumberSyntaxError::LeadingZero))]
    #[case::empty_fraction(b"1.,", Err(JsonNumberSyntaxError::EmptyFraction))]
    #[case::empty_exponent(b"1e+", Err(JsonNumberSyntaxError::EmptyExponent))]
    fn should_classify_number_lexeme_prefix_when_json_bytes_are_scanned(
        #[case] input: &[u8],
        #[case] expected: Result<usize, JsonNumberSyntaxError>,
    ) {
        // Given: One byte prefix exercising valid or malformed RFC 8785 number syntax.

        // When: The shared JSON number scanner inspects the leading prefix.
        let observed = scan_json_number_lexeme(input);

        // Then: It returns either the exact lexeme byte length or the matching syntax error.
        assert_eq!(observed, expected);
    }
}
