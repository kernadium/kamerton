//! Closed snapshot header representation; allowed tuple and decision identity checks stay local.

use super::{
    ProtocolJsonValue, SuccessfulProducerReportDecodeError as Error,
    request_schema::parse_execution, snapshot_json::field,
};
use kamerton_cryptography::is_lowercase_sha256_hex;

/// Validates the fifteen-member ordinary snapshot header and its typed nested identity fields.
///
/// # Errors
/// Rejects malformed header/tuple/execution representation, without adopting any identity value.
pub fn validate_snapshot_header(value: &ProtocolJsonValue) -> Result<(), Error> {
    const DIGESTS: [&str; 4] = [
        "configuration_sha256",
        "parameter_inventory_sha256",
        "parameter_generation_id",
        "parameter_fingerprint_sha256",
    ];
    let names = DIGESTS.into_iter().chain([
        "spec_versions",
        "file_format_versions",
        "protocol_versions",
        "optimizer_state_identity",
        "prng_identity",
        "input_artifact_identities",
        "target_artifact_identity",
        "execution_identities",
        "producer_identity",
        "snapshot_identity",
        "payload_inventory_identity",
    ]);
    if value.object_members().map(<[_]>::len) != Some(15)
        || names.into_iter().any(|name| field(value, name).is_none())
    {
        return Err(Error::Malformed("snapshot header fields differ"));
    }
    for name in DIGESTS {
        if !matches!(field(value, name), Some(ProtocolJsonValue::String(digest)) if is_lowercase_sha256_hex(&digest))
        {
            return Err(Error::Malformed("snapshot header digest is malformed"));
        }
    }
    super::consumed_versions::validate_categories(value)
        .map_err(|_| Error::Malformed("snapshot semantic versions are malformed"))?;
    let execution = field(value, "execution_identities")
        .ok_or(Error::Malformed("snapshot execution absent"))?;
    if execution.object_members().map(<[_]>::len) != Some(2) {
        return Err(Error::Malformed(
            "snapshot execution identities are not closed",
        ));
    }
    for name in ["requested_execution", "resolved_execution"] {
        let value = field(&execution, name).ok_or(Error::Malformed("snapshot execution absent"))?;
        parse_execution(value).map_err(|_| Error::Malformed("snapshot execution is malformed"))?;
    }
    tuple(&field(value, "snapshot_identity").ok_or(Error::Malformed("snapshot tuple absent"))?)
}

fn tuple(value: &ProtocolJsonValue) -> Result<(), Error> {
    let names = ["producer_verb", "phase", "type", "payload_artifact_name"];
    if value.object_members().map(<[_]>::len) != Some(names.len())
        || names
            .into_iter()
            .any(|name| !matches!(field(value, name), Some(ProtocolJsonValue::String(_))))
    {
        return Err(Error::Malformed(
            "snapshot identity must be the closed string tuple",
        ));
    }
    Ok(())
}
