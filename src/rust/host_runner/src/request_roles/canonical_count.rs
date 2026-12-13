//! Canonical two-field RFC 8785 sequence work-control count decoder.

use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};

pub(super) enum CanonicalCountError {
    InvalidJson,
    NotObject,
    NonIntegerCount,
    OutOfDomain,
}

/// Decodes a canonical two-field `{"schema": <schema>, <count_field>: <usize>}` JSON payload.
pub(super) fn decode_canonical_count(
    bytes: &[u8],
    schema: &str,
    count_field: &str,
    minimum: usize,
    maximum: usize,
) -> Result<usize, CanonicalCountError> {
    let value = parse_json(bytes).map_err(|_| CanonicalCountError::InvalidJson)?;
    let fields = value
        .object_members()
        .ok_or(CanonicalCountError::NotObject)?;
    let count = fields
        .iter()
        .find(|(key, _)| key.as_ref() == count_field)
        .and_then(|(_, value)| match value {
            ProtocolJsonValue::Number(text) => text.parse::<usize>().ok(),
            _ => None,
        })
        .ok_or(CanonicalCountError::NonIntegerCount)?;
    let has_schema = fields
        .iter()
        .find(|(key, _)| key.as_ref() == "schema")
        .is_some_and(
            |(_, val)| matches!(val, ProtocolJsonValue::String(text) if text.as_ref() == schema),
        );
    if fields.len() != 2
        || !has_schema
        || !(minimum..=maximum).contains(&count)
        || canonicalize_protocol_json(&value).ok().as_deref() != Some(bytes)
    {
        return Err(CanonicalCountError::OutOfDomain);
    }
    Ok(count)
}
