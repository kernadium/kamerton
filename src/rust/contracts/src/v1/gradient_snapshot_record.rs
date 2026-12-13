//! Backend-free gradient snapshot representation; report selection and authority remain local.

use super::snapshot_json::field;
use super::{ArtifactContentIdentity, ProtocolJsonValue, SuccessfulProducerReportDecodeError};
use kamerton_cryptography::is_lowercase_sha256_hex;

#[cfg(test)]
mod when_gradient_representation_is_decoded_tests;

/// Required data extracted from one consumer-selected gradient record. This value alone does not
/// authenticate a producer, configuration, parameter generation, inventory or artifact join.
#[derive(Clone, Debug, PartialEq)]
pub struct GradientSnapshotRecord {
    /// Complete original record for the consumer's closed projection comparison.
    pub record: ProtocolJsonValue,
    /// Original payload inventory; the consumer must reconstruct records from authenticated bytes.
    pub payload: ProtocolJsonValue,
    /// Producer's complete configuration identity.
    pub configuration_sha256: Box<str>,
    /// Opaque transaction generation, not a parameter fingerprint.
    pub parameter_generation_id: Box<str>,
    /// Independent parameter content fingerprint.
    pub parameter_fingerprint_sha256: Box<str>,
    /// Sole original input content, including its explicit logical role.
    pub input: ArtifactContentIdentity,
    /// Original target content before numerical rounding.
    pub target: ArtifactContentIdentity,
}

impl GradientSnapshotRecord {
    /// Parses required representation without selecting an allowed producer or adopting authority.
    ///
    /// # Errors
    /// Refuses absent/malformed fields, digests, or original content identities.
    pub fn decode(record: &ProtocolJsonValue) -> Result<Self, SuccessfulProducerReportDecodeError> {
        let malformed = SuccessfulProducerReportDecodeError::Malformed;
        let input = field(record, "input_artifact_identities")
            .and_then(|value| match value {
                ProtocolJsonValue::Array(items) if items.len() == 1 => {
                    ArtifactContentIdentity::decode(&items[0])
                }
                _ => None,
            })
            .ok_or(malformed("snapshot input identities are not one input"))?;
        let target = field(record, "target_artifact_identity")
            .and_then(|value| ArtifactContentIdentity::decode(&value))
            .ok_or(malformed("snapshot target identity is absent"))?;
        Ok(Self {
            record: record.clone(),
            payload: field(record, "payload_inventory_identity")
                .ok_or(malformed("snapshot payload inventory is absent"))?,
            configuration_sha256: digest(record, "configuration_sha256")?,
            parameter_generation_id: digest(record, "parameter_generation_id")?,
            parameter_fingerprint_sha256: digest(record, "parameter_fingerprint_sha256")?,
            input,
            target,
        })
    }
}

fn digest(
    record: &ProtocolJsonValue,
    name: &str,
) -> Result<Box<str>, SuccessfulProducerReportDecodeError> {
    match field(record, name) {
        Some(ProtocolJsonValue::String(value)) if is_lowercase_sha256_hex(&value) => Ok(value),
        _ => Err(SuccessfulProducerReportDecodeError::Malformed(
            "snapshot digest is absent or malformed",
        )),
    }
}
