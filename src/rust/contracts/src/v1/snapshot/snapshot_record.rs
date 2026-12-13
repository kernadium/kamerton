//! The single closed ordinary snapshot record projection used by Rust engine adapters.
use super::snapshot_json::{content, digest, object, string};
use super::{
    ArtifactReference, ProtocolJsonError, ProtocolJsonValue, consumed_versions::ConsumedVersions,
};

/// Exact already-admitted values for one ordinary gradient or activation-cache snapshot.
pub struct SnapshotRecordValues<'a> {
    /// Actually consumed semantic, file-format and protocol version maps.
    pub versions: ConsumedVersions,
    /// Complete producing configuration identity.
    pub configuration_sha256: &'a str,
    /// Canonical configured parameter inventory identity.
    pub parameter_inventory_sha256: String,
    /// Opaque authenticated parameter generation.
    pub generation: &'a str,
    /// Exact parameter-byte fingerprint, distinct from generation.
    pub fingerprint: &'a str,
    /// Complete original input content identities.
    pub inputs: ProtocolJsonValue,
    /// Target content identity or null.
    pub target: ProtocolJsonValue,
    /// Exact admitted requested/resolved execution value.
    pub execution: ProtocolJsonValue,
    /// Actual engine/build/source producer facts.
    pub producer: ProtocolJsonValue,
    /// Producer verb, phase, snapshot type and payload role.
    pub tuple: (&'a str, &'a str, &'a str, &'a str),
    /// Complete published payload artifact reference.
    pub artifact: &'a ArtifactReference,
    /// Record inventory rederived from exact payload bytes.
    pub records: ProtocolJsonValue,
}

/// Projects the complete fifteen-member snapshot without numerical work or engine dispatch.
///
/// # Errors
/// Refuses a record inventory outside the canonical finite JSON domain.
pub fn project_snapshot_record(
    values: SnapshotRecordValues<'_>,
) -> Result<ProtocolJsonValue, ProtocolJsonError> {
    Ok(object(vec![
        ("protocol_versions", values.versions.protocol),
        ("file_format_versions", values.versions.formats),
        ("spec_versions", values.versions.spec),
        ("configuration_sha256", string(values.configuration_sha256)),
        (
            "parameter_inventory_sha256",
            string(values.parameter_inventory_sha256),
        ),
        ("parameter_generation_id", string(values.generation)),
        ("parameter_fingerprint_sha256", string(values.fingerprint)),
        ("optimizer_state_identity", ProtocolJsonValue::Null),
        ("prng_identity", ProtocolJsonValue::Null),
        ("input_artifact_identities", values.inputs),
        ("target_artifact_identity", values.target),
        (
            "execution_identities",
            object(vec![
                ("requested_execution", values.execution.clone()),
                ("resolved_execution", values.execution),
            ]),
        ),
        ("producer_identity", values.producer),
        (
            "snapshot_identity",
            object(vec![
                ("producer_verb", string(values.tuple.0)),
                ("phase", string(values.tuple.1)),
                ("type", string(values.tuple.2)),
                ("payload_artifact_name", string(values.tuple.3)),
            ]),
        ),
        (
            "payload_inventory_identity",
            object(vec![
                ("artifact", content(values.artifact)),
                ("records_sha256", string(digest(&values.records)?)),
                ("records", values.records),
            ]),
        ),
    ]))
}
