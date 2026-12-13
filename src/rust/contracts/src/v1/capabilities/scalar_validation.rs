//! Primitive capability scalar validation shared by all typed records.

use core::fmt;

/// Stable contract-validation failure for a capability DTO or cross-field join.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CapabilityContractError {
    code: &'static str,
    message: &'static str,
}

impl CapabilityContractError {
    pub(crate) const fn new(code: &'static str, message: &'static str) -> Self {
        Self { code, message }
    }

    /// Returns the stable validation-failure identity.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        self.code
    }
}

impl fmt::Display for CapabilityContractError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message)
    }
}

impl std::error::Error for CapabilityContractError {}

pub(crate) fn require_identity(value: &str) -> Result<(), CapabilityContractError> {
    if value.trim().is_empty() {
        return Err(CapabilityContractError::new(
            "empty_identity",
            "capability identity must be nonempty",
        ));
    }
    Ok(())
}

pub(crate) fn require_dtype(value: &str) -> Result<(), CapabilityContractError> {
    if dtype_index(value).is_none() {
        return Err(CapabilityContractError::new(
            "invalid_dtype",
            "training capability dtype must be bf16 or fp32",
        ));
    }
    Ok(())
}

pub(crate) fn dtype_index(value: &str) -> Option<usize> {
    match value {
        "bf16" => Some(0),
        "fp32" => Some(1),
        _ => None,
    }
}

pub(crate) fn require_positive_u64(value: &str) -> Result<(), CapabilityContractError> {
    let parsed = value.parse::<u64>().map_err(|_| invalid_positive_u64())?;
    if parsed == 0 || parsed.to_string() != value {
        return Err(invalid_positive_u64());
    }
    Ok(())
}

fn invalid_positive_u64() -> CapabilityContractError {
    CapabilityContractError::new(
        "invalid_positive_u64",
        "capability integer must be canonical positive u64",
    )
}

pub(crate) fn require_sha256(value: &str) -> Result<(), CapabilityContractError> {
    if value.len() != 64
        || !value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    {
        return Err(CapabilityContractError::new(
            "invalid_sha256",
            "capability digest must be lowercase SHA-256",
        ));
    }
    Ok(())
}

pub(crate) fn require_evidence_path(value: &str) -> Result<(), CapabilityContractError> {
    require_identity(value)?;
    let mut segments = value.split('/');
    let first = segments.next().unwrap_or_default();
    let invalid_segment = core::iter::once(first)
        .chain(segments)
        .any(|segment| segment.is_empty() || matches!(segment, "." | ".."));
    if value.starts_with('/')
        || value.contains(['\\', '\0'])
        || first.contains(':')
        || invalid_segment
    {
        return Err(CapabilityContractError::new(
            "invalid_evidence_path",
            "capability evidence path must be canonical and relative",
        ));
    }
    Ok(())
}

pub(crate) fn require_json_pointer(value: &str) -> Result<(), CapabilityContractError> {
    if !value.is_empty() && !value.starts_with('/') {
        return Err(invalid_json_pointer());
    }
    let bytes = value.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'~' {
            if !matches!(bytes.get(index + 1), Some(b'0' | b'1')) {
                return Err(invalid_json_pointer());
            }
            index += 1;
        }
        index += 1;
    }
    Ok(())
}

fn invalid_json_pointer() -> CapabilityContractError {
    CapabilityContractError::new(
        "invalid_json_pointer",
        "capability evidence pointer must be RFC 6901 syntax",
    )
}

pub(crate) fn require_rfc3339_utc(value: &str) -> Result<(), CapabilityContractError> {
    let bytes = value.as_bytes();
    if !has_timestamp_syntax(bytes) || !has_timestamp_values(bytes) {
        return Err(CapabilityContractError::new(
            "invalid_rfc3339_utc",
            "capability expiry must be exact second-precision RFC 3339 UTC",
        ));
    }
    Ok(())
}

fn has_timestamp_syntax(bytes: &[u8]) -> bool {
    bytes.len() == 20
        && matches!(bytes[4], b'-')
        && matches!(bytes[7], b'-')
        && matches!(bytes[10], b'T')
        && matches!(bytes[13], b':')
        && matches!(bytes[16], b':')
        && matches!(bytes[19], b'Z')
        && bytes.iter().enumerate().all(|(index, byte)| {
            matches!(index, 4 | 7 | 10 | 13 | 16 | 19) || byte.is_ascii_digit()
        })
}

fn has_timestamp_values(bytes: &[u8]) -> bool {
    let year = parse_decimal(&bytes[0..4]);
    let month = parse_decimal(&bytes[5..7]);
    let day = parse_decimal(&bytes[8..10]);
    let hour = parse_decimal(&bytes[11..13]);
    let minute = parse_decimal(&bytes[14..16]);
    let second = parse_decimal(&bytes[17..19]);
    year != 0
        && day != 0
        && day <= month_day_count(year, month)
        && hour <= 23
        && minute <= 59
        && second <= 59
}

fn month_day_count(year: u32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)) => {
            29
        }
        2 => 28,
        _ => 0,
    }
}

fn parse_decimal(bytes: &[u8]) -> u32 {
    bytes
        .iter()
        .fold(0, |value, byte| value * 10 + u32::from(byte - b'0'))
}
