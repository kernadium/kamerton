//! The facts a consumer joins from an authenticated producer report, and nothing more.
//!
//! `apply-optimizer` joins its gradient snapshot to the backward report that produced it
//! (PROTOCOL-001 `snapshot_consumers`); graph consumers adopt a later training generation
//! from the optimizer update that produced their parameters (`producer_report`). Artifacts are
//! matched by all content members, only the relocatable path and an explicitly mapped role name
//! may differ, and every digest is taken from authenticated bytes.

use kamerton_contracts::v1::{
    ArtifactReference, ProtocolJsonValue, require_producer_sha256_member,
};

use super::producer_report::{ProducerReport, ProducerReportError};

/// Producer verbs that publish `gradient_snapshot_v1` (PROTOCOL-001 `snapshot_identity`).
const GRADIENT_PRODUCERS: [&str; 3] = ["backward", "backward-from-cache", "train-step"];

pub(super) use kamerton_contracts::v1::ArtifactContentIdentity as ContentIdentity;

/// What `apply-optimizer` joins from its gradient snapshot's backward producer report.
#[derive(Debug)]
pub(super) struct GradientSnapshotEvidence {
    /// The complete original record, validated against the current projection before adoption.
    pub(super) record: ProtocolJsonValue,
    /// The declared record list, rederived from authenticated bytes by the consumer.
    pub(super) payload: ProtocolJsonValue,
    pub(super) configuration_sha256: Box<str>,
    pub(super) parameter_generation_id: Box<str>,
    pub(super) parameter_fingerprint_sha256: Box<str>,
    pub(super) parameters: ContentIdentity,
    pub(super) input: ContentIdentity,
    pub(super) target: ContentIdentity,
}

/// Binds the consumer's gradient snapshot to exactly one `gradient_snapshot_v1` record.
pub(super) fn gradient_snapshot_evidence(
    report: &ProducerReport,
    snapshot: &ArtifactReference,
) -> Result<GradientSnapshotEvidence, ProducerReportError> {
    backward_snapshot_evidence(
        report,
        snapshot,
        "gradient_snapshot_v1",
        "gradient_snapshot",
    )
}

/// Binds an authenticated backward capture without granting authority to its asserted cache digest.
pub(super) fn backward_snapshot_evidence(
    report: &ProducerReport,
    snapshot: &ArtifactReference,
    snapshot_type: &str,
    role: &str,
) -> Result<GradientSnapshotEvidence, ProducerReportError> {
    let unbound = ProducerReportError::Unbound;
    if !GRADIENT_PRODUCERS.contains(&report.verb()) {
        return Err(unbound(
            "gradient snapshot report names no gradient producer",
        ));
    }
    let record = single_record(report, (report.verb(), "backward", snapshot_type, role))?;
    let published = report
        .output(role)
        .map(ContentIdentity::of)
        .ok_or(unbound("producer report publishes no gradient_snapshot"))?;
    let payload = record
        .object_member("payload_inventory_identity")
        .and_then(|identity| identity.object_member("artifact"))
        .and_then(ContentIdentity::decode)
        .ok_or(ProducerReportError::Malformed(
            "snapshot payload content identity is malformed",
        ))?;
    if payload != published || !published.same_content(&ContentIdentity::of(snapshot)) {
        return Err(unbound(
            "gradient snapshot differs from its producer's payload",
        ));
    }
    let inputs = record
        .object_member("input_artifact_identities")
        .and_then(|value| match value {
            ProtocolJsonValue::Array(items) if items.len() == 1 => {
                ContentIdentity::decode(&items[0])
            }
            _ => None,
        })
        .ok_or(ProducerReportError::Malformed(
            "snapshot input identities are not one input",
        ))?;
    Ok(GradientSnapshotEvidence {
        record: record.clone(),
        payload: record
            .object_member("payload_inventory_identity")
            .cloned()
            .ok_or(ProducerReportError::Malformed(
                "snapshot payload inventory is absent",
            ))?,
        configuration_sha256: require_producer_sha256_member(record, "configuration_sha256")?,
        parameter_generation_id: require_producer_sha256_member(record, "parameter_generation_id")?,
        parameter_fingerprint_sha256: require_producer_sha256_member(
            record,
            "parameter_fingerprint_sha256",
        )?,
        parameters: report
            .input("parameters")
            .map(ContentIdentity::of)
            .ok_or(unbound("gradient producer consumed no parameters"))?,
        input: inputs,
        target: record
            .object_member("target_artifact_identity")
            .and_then(ContentIdentity::decode)
            .ok_or(ProducerReportError::Malformed(
                "snapshot target identity is absent",
            ))?,
    })
}

/// Returns the one snapshot record of `snapshot_type` whose tuple is `(phase, snapshot_type,
/// payload)` under the report's own producer verb.
fn single_record<'report>(
    report: &'report ProducerReport,
    (producer_verb, phase, snapshot_type, payload): (&str, &str, &str, &str),
) -> Result<&'report ProtocolJsonValue, ProducerReportError> {
    let Some(ProtocolJsonValue::Array(snapshots)) = report.provenance("snapshots") else {
        return Err(ProducerReportError::Malformed("snapshots must be an array"));
    };
    for record in snapshots {
        snapshot_tuple(record)?;
    }
    let mut records = snapshots.iter().filter(|record| {
        record
            .object_member("snapshot_identity")
            .and_then(|identity| identity.string_member("type"))
            == Some(snapshot_type)
    });
    let (Some(record), None) = (records.next(), records.next()) else {
        return Err(ProducerReportError::Unbound(
            "producer report does not carry exactly one snapshot of the consumed type",
        ));
    };
    let identity =
        record
            .object_member("snapshot_identity")
            .ok_or(ProducerReportError::Malformed(
                "snapshot identity is absent",
            ))?;
    let expected = [
        ("producer_verb", producer_verb),
        ("phase", phase),
        ("type", snapshot_type),
        ("payload_artifact_name", payload),
    ];
    if expected
        .iter()
        .any(|(name, value)| identity.string_member(name) != Some(*value))
    {
        return Err(ProducerReportError::Unbound(
            "snapshot identity is not the allowed tuple for its producer",
        ));
    }
    Ok(record)
}

/// Validates tuple representation before any allowed-producer comparison.
fn snapshot_tuple(record: &ProtocolJsonValue) -> Result<(), ProducerReportError> {
    let malformed = ProducerReportError::Malformed;
    let identity = record
        .object_member("snapshot_identity")
        .ok_or(malformed("snapshot identity is absent"))?;
    let names = ["producer_verb", "phase", "type", "payload_artifact_name"];
    if identity.object_members().map(<[_]>::len) != Some(names.len())
        || names
            .iter()
            .any(|name| identity.string_member(name).is_none())
    {
        return Err(malformed(
            "snapshot identity must be the closed string tuple",
        ));
    }
    Ok(())
}

/// What `backward-from-cache` joins from its activation cache's forward producer report.
#[derive(Debug)]
pub(super) struct ActivationCacheEvidence {
    /// Exact original forward snapshot, preserved by immutable dump publication.
    pub(super) record: ProtocolJsonValue,
    pub(super) configuration_sha256: Box<str>,
    pub(super) parameter_generation_id: Box<str>,
    pub(super) parameter_fingerprint_sha256: Box<str>,
    /// The snapshot's exact `input_artifact_identities`: the forward's one source input.
    pub(super) inputs: ProtocolJsonValue,
    /// That source input's content identity.
    pub(super) input: ContentIdentity,
    pub(super) execution: ProtocolJsonValue,
    pub(super) producer: ProtocolJsonValue,
    /// The snapshot's `payload_inventory_identity`.
    pub(super) payload: ProtocolJsonValue,
}

/// Binds the consumer's cache to exactly one `activation_cache_v1` record of a forward report.
pub(super) fn activation_cache_evidence(
    report: &ProducerReport,
    cache: &ArtifactReference,
) -> Result<ActivationCacheEvidence, ProducerReportError> {
    let (unbound, malformed) = (ProducerReportError::Unbound, ProducerReportError::Malformed);
    if report.verb() != "forward" {
        return Err(unbound("activation cache report names no forward producer"));
    }
    let record = single_record(
        report,
        (
            "forward",
            "forward",
            "activation_cache_v1",
            "activation_cache",
        ),
    )?;
    let published = report
        .output("activation_cache")
        .map(ContentIdentity::of)
        .ok_or(unbound("producer report publishes no activation_cache"))?;
    let payload = record
        .object_member("payload_inventory_identity")
        .and_then(|identity| identity.object_member("artifact"))
        .and_then(ContentIdentity::decode)
        .ok_or(malformed("cache payload content identity is malformed"))?;
    if payload != published || !published.same_content(&ContentIdentity::of(cache)) {
        return Err(unbound(
            "activation cache differs from its producer's payload",
        ));
    }
    let null = [
        "target_artifact_identity",
        "optimizer_state_identity",
        "prng_identity",
    ];
    if null
        .iter()
        .any(|name| record.object_member(name) != Some(&ProtocolJsonValue::Null))
    {
        return Err(malformed(
            "activation cache snapshot names a target, state or PRNG",
        ));
    }
    let inputs = record
        .object_member("input_artifact_identities")
        .cloned()
        .ok_or(malformed("snapshot input identities are absent"))?;
    let input = match &inputs {
        ProtocolJsonValue::Array(items) if items.len() == 1 => ContentIdentity::decode(&items[0]),
        _ => None,
    }
    .ok_or(malformed("snapshot input identities are not one input"))?;
    let object = |name: &str| {
        record
            .object_member(name)
            .cloned()
            .ok_or(malformed("snapshot identity member is absent"))
    };
    Ok(ActivationCacheEvidence {
        record: record.clone(),
        configuration_sha256: require_producer_sha256_member(record, "configuration_sha256")?,
        parameter_generation_id: require_producer_sha256_member(record, "parameter_generation_id")?,
        parameter_fingerprint_sha256: require_producer_sha256_member(
            record,
            "parameter_fingerprint_sha256",
        )?,
        inputs,
        input,
        execution: object("execution_identities")?,
        producer: object("producer_identity")?,
        payload: object("payload_inventory_identity")?,
    })
}
