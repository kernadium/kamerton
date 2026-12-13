//! rust_burn-owned original-source and complete snapshot joins, before numerical state adoption.

use super::super::{
    graph,
    parameter_authority::{Failure, classify},
    snapshot,
    training_state::input_bytes,
};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    ArtifactContentIdentity as Content, ArtifactReference, ElementDataType, EngineRequest,
    GradientSnapshotRecord, ProtocolJsonValue as Json, SuccessfulProducerReport as Report,
    canonicalize_protocol_json,
    snapshot_json::{digest, field, string},
    validate_snapshot_header, validate_update_provenance,
};
use kamerton_runner_support::AuthenticatedInputs;
use kamerton_tensorpack::snapshot_record_inventory;

pub(super) fn admit(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<GradientSnapshotRecord, Failure> {
    let report = Report::decode(input_bytes(authenticated, "gradient_snapshot_report")?)
        .map_err(classify)?;
    if !["backward", "backward-from-cache", "train-step"].contains(&report.verb())
        || report.requested_execution() != request.requested_execution()
        || report.resolved_execution() != request.requested_execution()
    {
        return Err((2, "gradient report producer or execution differs".into()));
    }
    let Some(Json::Array(records)) = report.provenance("snapshots") else {
        return Err((4, "gradient producer snapshots must be an array".into()));
    };
    let [record] = records.as_ref() else {
        return Err((
            2,
            "ordinary gradient consumption requires exactly one snapshot".into(),
        ));
    };
    validate_snapshot_header(record).map_err(classify)?;
    let parsed = GradientSnapshotRecord::decode(record).map_err(classify)?;
    require_sources(&report, &parsed, request)?;
    require_update(&report, &parsed)?;
    let artifact = graph::declared(request, "gradient_snapshot")?;
    let published = report
        .output("gradient_snapshot")
        .ok_or_else(|| (2, "producer gradient output absent".into()))?;
    let payload = field(&parsed.payload, "artifact")
        .and_then(|value| Content::decode(&value))
        .ok_or_else(|| (4, "snapshot payload artifact malformed".into()))?;
    if payload != Content::of(published) || !payload.same_content(&Content::of(artifact)) {
        return Err((
            2,
            "gradient snapshot differs from producer publication".into(),
        ));
    }
    let bytes = input_bytes(authenticated, "gradient_snapshot")?;
    require_inventory(&parsed.payload, bytes)?;
    require_projection(request, configuration, &report, &parsed, bytes)?;
    Ok(parsed)
}

fn require_projection(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    report: &Report,
    parsed: &GradientSnapshotRecord,
    bytes: &[u8],
) -> Result<(), Failure> {
    let producer = field(&parsed.record, "producer_identity")
        .ok_or_else(|| (4, "snapshot producer absent".into()))?;
    snapshot::validate_producer(&producer, request.requested_execution().backend_id())?;
    let expected = snapshot::project_gradient(
        request,
        configuration,
        snapshot::GradientBinding {
            identities: (
                &parsed.parameter_generation_id,
                &parsed.parameter_fingerprint_sha256,
            ),
            payload: bytes,
            artifact: graph::declared(request, "gradient_snapshot")?,
            input: &original(&parsed.input),
            target: &original(&parsed.target),
            verb: report.verb(),
            producer,
        },
    )?;
    if canonicalize_protocol_json(&parsed.record).map_err(malformed)?
        != canonicalize_protocol_json(&expected).map_err(malformed)?
    {
        return Err((
            2,
            "gradient snapshot differs from its complete current projection".into(),
        ));
    }
    Ok(())
}

fn require_sources(
    report: &Report,
    parsed: &GradientSnapshotRecord,
    request: &EngineRequest,
) -> Result<(), Failure> {
    if parsed.input.name.as_ref() != "input"
        || parsed.target.name.as_ref() != "target"
        || report.input("target").map(Content::of).as_ref() != Some(&parsed.target)
        || (report.verb() != "backward-from-cache"
            && report.input("input").map(Content::of).as_ref() != Some(&parsed.input))
        || !report.input("parameters").is_some_and(|parameters| {
            graph::declared(request, "parameters")
                .is_ok_and(|current| Content::of(current).same_content(&Content::of(parameters)))
        })
    {
        return Err((
            2,
            "snapshot original input, target or parameters differ".into(),
        ));
    }
    for source in [&parsed.input, &parsed.target] {
        if source.contract_id.as_ref() != kamerton_tensorpack::CONTRACT_ID
            || source.media_type.as_ref() != kamerton_tensorpack::MEDIA_TYPE
        {
            return Err((4, "snapshot graph artifact representation differs".into()));
        }
    }
    Ok(())
}

fn require_update(report: &Report, parsed: &GradientSnapshotRecord) -> Result<(), Failure> {
    if report.verb() == "train-step" {
        validate_update_provenance(report).map_err(classify)?;
        let before = report
            .provenance("update_evidence")
            .and_then(|value| field(value, "before"))
            .ok_or_else(|| (4, "training producer before state absent".into()))?;
        if field(&before, "parameter_generation_id")
            != Some(string(&parsed.parameter_generation_id))
        {
            return Err((
                2,
                "gradient generation differs from training before state".into(),
            ));
        }
    } else if report.provenance("update_evidence") != Some(&Json::Null)
        || report.provenance("source_state_configuration_sha256") != Some(&Json::Null)
        || report.provenance("train_steps") != Some(&Json::Array(Box::new([])))
    {
        return Err((4, "backward producer carries update provenance".into()));
    }
    Ok(())
}

fn require_inventory(payload: &Json, bytes: &[u8]) -> Result<(), Failure> {
    let actual =
        snapshot_record_inventory(bytes, &[ElementDataType::Binary32]).map_err(malformed)?;
    let records =
        field(payload, "records").ok_or_else(|| (4, "gradient record list absent".into()))?;
    if payload.object_members().map(<[_]>::len) != Some(3)
        || canonicalize_protocol_json(&records).map_err(malformed)?
            != canonicalize_protocol_json(&actual).map_err(malformed)?
        || field(payload, "records_sha256") != Some(string(digest(&actual).map_err(malformed)?))
    {
        return Err((
            4,
            "gradient snapshot misstates its authenticated records".into(),
        ));
    }
    Ok(())
}

pub(super) fn original(value: &Content) -> ArtifactReference {
    // Original graph content is lineage only; this path is never read by apply-optimizer.
    ArtifactReference::new(
        value.name.clone(),
        value.contract_id.clone(),
        value.media_type.clone(),
        "lineage-input".into(),
        value.byte_count.clone(),
        value.sha256.clone(),
    )
}

fn malformed(reason: impl core::fmt::Display) -> Failure {
    (4, reason.to_string())
}
