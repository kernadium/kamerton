//! Exact backend-free protocol snapshot value projections.

use super::{ArtifactReference, ProtocolJsonError, ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_cryptography::sha256_hex;

/// Projects a display value as a protocol string.
pub fn string(value: impl ToString) -> ProtocolJsonValue {
    ProtocolJsonValue::String(value.to_string().into())
}

/// Projects named values without changing their order.
#[must_use]
pub fn object(fields: Vec<(&str, ProtocolJsonValue)>) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        fields
            .into_iter()
            .map(|(name, value)| (name.into(), value))
            .collect(),
    )
}

/// Projects values without changing their order.
pub fn array(values: impl IntoIterator<Item = ProtocolJsonValue>) -> ProtocolJsonValue {
    ProtocolJsonValue::Array(values.into_iter().collect())
}

/// Projects one artifact reference to its content identity by removing only its path.
#[must_use]
pub fn content(artifact: &ArtifactReference) -> ProtocolJsonValue {
    object(vec![
        ("name", string(artifact.name())),
        ("contract_id", string(artifact.contract_id())),
        ("media_type", string(artifact.media_type())),
        ("byte_count", string(artifact.byte_count())),
        ("sha256", string(artifact.sha256())),
    ])
}

/// Returns the SHA-256 of the exact canonical protocol JSON bytes of `value`.
///
/// # Errors
/// Refuses values outside the canonical protocol JSON domain.
pub fn digest(value: &ProtocolJsonValue) -> Result<String, ProtocolJsonError> {
    canonicalize_protocol_json(value).map(|bytes| sha256_hex(&bytes))
}

/// Returns an owned named member, or none if the value is not an object or the member is absent.
#[must_use]
pub fn field(value: &ProtocolJsonValue, name: &str) -> Option<ProtocolJsonValue> {
    value
        .object_members()
        .and_then(|fields| fields.iter().find(|(key, _)| key.as_ref() == name))
        .map(|(_, value)| value.clone())
}
