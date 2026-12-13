//! A backward report may bind both its gradient and capture; neither permits foreign siblings.
use super::{
    operation_failure::OperationFailure,
    producer_bindings::{ContentIdentity, GradientSnapshotEvidence},
    producer_report::ProducerReport,
    snapshot_json::{digest, string},
};
use kamerton_contracts::v1::ProtocolJsonValue;

pub(super) fn validate(
    report: &ProducerReport,
    evidence: &GradientSnapshotEvidence,
    snapshots: &[ProtocolJsonValue],
) -> Result<(), OperationFailure> {
    if snapshots.is_empty() || snapshots.len() > 2 {
        return Err(OperationFailure::usage(
            "inspect backward snapshot count differs",
        ));
    }
    let mut seen = Vec::new();
    for snapshot in snapshots {
        let tuple = snapshot
            .object_member("snapshot_identity")
            .ok_or_else(|| OperationFailure::io("backward snapshot tuple absent"))?;
        let Some(kind) = tuple.string_member("type") else {
            return Err(OperationFailure::io("backward snapshot type malformed"));
        };
        let role = match kind {
            "gradient_snapshot_v1" => "gradient_snapshot",
            "diagnostic_capture_v1" => "diagnostic_capture",
            _ => {
                return Err(OperationFailure::usage(
                    "inspect backward snapshot type foreign",
                ));
            }
        };
        if seen.contains(&role) {
            return Err(OperationFailure::usage(
                "inspect backward snapshot type duplicated",
            ));
        }
        seen.push(role);
        require_tuple(tuple, report.verb(), role)?;
        require_common(snapshot, &evidence.record)?;
        require_payload(report, snapshot, role)?;
    }
    Ok(())
}

fn require_tuple(
    tuple: &ProtocolJsonValue,
    verb: &str,
    role: &str,
) -> Result<(), OperationFailure> {
    for (name, expected) in [
        ("producer_verb", verb),
        ("phase", "backward"),
        ("payload_artifact_name", role),
    ] {
        if tuple.object_member(name) != Some(&string(expected)) {
            return Err(OperationFailure::usage(
                "inspect backward snapshot tuple foreign",
            ));
        }
    }
    Ok(())
}

fn require_common(
    snapshot: &ProtocolJsonValue,
    consumed: &ProtocolJsonValue,
) -> Result<(), OperationFailure> {
    let fields = consumed
        .object_members()
        .ok_or_else(|| OperationFailure::io("consumed snapshot object absent"))?;
    if snapshot.object_members().map(<[_]>::len) != Some(fields.len()) {
        return Err(OperationFailure::io(
            "inspect backward sibling record is not closed",
        ));
    }
    for (name, value) in fields {
        if matches!(
            name.as_ref(),
            "snapshot_identity" | "payload_inventory_identity"
        ) {
            continue;
        }
        if snapshot.object_member(name) != Some(value) {
            return Err(OperationFailure::usage(
                "inspect backward sibling identity differs",
            ));
        }
    }
    Ok(())
}

fn require_payload(
    report: &ProducerReport,
    snapshot: &ProtocolJsonValue,
    role: &str,
) -> Result<(), OperationFailure> {
    let payload = snapshot
        .object_member("payload_inventory_identity")
        .ok_or_else(|| OperationFailure::io("backward sibling payload absent"))?;
    let records = payload
        .object_member("records")
        .ok_or_else(|| OperationFailure::io("backward sibling records absent"))?;
    let artifact = payload
        .object_member("artifact")
        .and_then(ContentIdentity::decode)
        .ok_or_else(|| OperationFailure::io("backward sibling artifact malformed"))?;
    if payload.object_members().map(<[_]>::len) != Some(3)
        || !matches!(records, ProtocolJsonValue::Array(_))
        || payload.object_member("records_sha256") != Some(&string(&digest(records)?))
    {
        return Err(OperationFailure::io("backward sibling inventory malformed"));
    }
    if artifact.contract_id.as_ref() != kamerton_tensorpack::CONTRACT_ID
        || artifact.media_type.as_ref() != kamerton_tensorpack::MEDIA_TYPE
        || report.output(role).map(ContentIdentity::of).as_ref() != Some(&artifact)
    {
        return Err(OperationFailure::usage(
            "backward sibling payload differs from producer output",
        ));
    }
    super::inspect_record_inventory::validate(records, &artifact.byte_count, role)?;
    Ok(())
}
