//! Complete authenticated original-forward authority, shared by cache restore and immutable dump.

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};

use super::apply_inputs::{self, Input};
use super::gradient_snapshot::{self, GradientSnapshotBinding, SnapshotKind, SnapshotSources};
use super::operation_failure::OperationFailure;
use super::producer_bindings::{
    ActivationCacheEvidence, ContentIdentity, activation_cache_evidence,
};
use super::producer_report::{ProducerReport, ProducerReportError};
use super::{snapshot_inventory, snapshot_json};

pub(super) fn admit(
    request: &EngineRequest,
    configuration: &AdmittedConfiguration,
    report_bytes: &[u8],
    cache: Input<'_>,
    producer: &ProtocolJsonValue,
) -> Result<ActivationCacheEvidence, OperationFailure> {
    let report = ProducerReport::decode(report_bytes).map_err(ProducerReportError::into_failure)?;
    report
        .require_execution(request.requested_execution())
        .map_err(ProducerReportError::into_failure)?;
    let evidence = activation_cache_evidence(&report, cache.reference)
        .map_err(ProducerReportError::into_failure)?;
    require_ordinary_provenance(&report)?;
    require_source_inputs(request, &report, &evidence)?;
    snapshot_inventory::require_payload_records(
        &evidence.payload,
        cache.bytes,
        "the cache snapshot misstates its payload records",
    )?;
    apply_inputs::require_snapshot_execution(&evidence.record)?;
    apply_inputs::require_snapshot_digests(&evidence.record)?;
    super::snapshot_producer::validate(
        &evidence.producer,
        request.requested_execution().backend_id(),
    )?;
    if snapshot_json::digest(&evidence.producer)? != snapshot_json::digest(producer)? {
        return Err(OperationFailure::usage(
            "the cache was produced by another implementation, build or route",
        ));
    }
    if request.verb() != "dump-activations"
        && evidence.configuration_sha256.as_ref() != configuration.configuration_sha256()
    {
        return Err(OperationFailure::usage(
            "the complete configuration differs from the cache producer's",
        ));
    }
    let mut expected = gradient_snapshot::project_record(
        request,
        configuration,
        (
            SnapshotKind::ActivationCache,
            GradientSnapshotBinding {
                generation: &evidence.parameter_generation_id,
                fingerprint: &evidence.parameter_fingerprint_sha256,
                payload: cache.bytes,
                artifact: cache.reference,
            },
            SnapshotSources {
                inputs: evidence.inputs.clone(),
                target: ProtocolJsonValue::Null,
            },
        ),
        producer.clone(),
    )?;
    if request.verb() == "dump-activations" {
        preserve_original_configuration(&mut expected, &evidence.configuration_sha256)?;
    }
    let execution = expected
        .object_member("execution_identities")
        .ok_or_else(|| OperationFailure::failed("projected execution absent"))?;
    if snapshot_json::digest(&evidence.execution)? != snapshot_json::digest(execution)? {
        return Err(OperationFailure::usage(
            "the cache was produced under another execution identity",
        ));
    }
    apply_inputs::require_projected_record(&evidence.record, expected, "forward")?;
    Ok(evidence)
}

/// Dump's null workload does not replace the original numerical phase's configuration identity.
fn preserve_original_configuration(
    expected: &mut ProtocolJsonValue,
    original: &str,
) -> Result<(), OperationFailure> {
    let ProtocolJsonValue::Object(fields) = expected else {
        return Err(OperationFailure::failed("projected cache object absent"));
    };
    let (_, value) = fields
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "configuration_sha256")
        .ok_or_else(|| OperationFailure::failed("projected cache configuration absent"))?;
    *value = snapshot_json::string(original);
    Ok(())
}

fn require_ordinary_provenance(report: &ProducerReport) -> Result<(), OperationFailure> {
    if !matches!(report.provenance("snapshots"), Some(ProtocolJsonValue::Array(rows)) if rows.len() == 1)
    {
        return Err(OperationFailure::usage(
            "one complete cache snapshot required",
        ));
    }
    if report.provenance("update_evidence") != Some(&ProtocolJsonValue::Null)
        || report.provenance("source_state_configuration_sha256") != Some(&ProtocolJsonValue::Null)
        || report.provenance("train_steps") != Some(&snapshot_json::array([]))
    {
        return Err(OperationFailure::io(
            "cache report carries unrelated training provenance",
        ));
    }
    Ok(())
}

fn require_source_inputs(
    request: &EngineRequest,
    report: &ProducerReport,
    evidence: &ActivationCacheEvidence,
) -> Result<(), OperationFailure> {
    if evidence.input.name.as_ref() != "input"
        || evidence.input.contract_id.as_ref() != kamerton_tensorpack::CONTRACT_ID
        || evidence.input.media_type.as_ref() != kamerton_tensorpack::MEDIA_TYPE
    {
        return Err(OperationFailure::io(
            "cache original input identity invalid",
        ));
    }
    if report.input("input").map(ContentIdentity::of).as_ref() != Some(&evidence.input) {
        return Err(OperationFailure::usage(
            "cache source input differs from original forward",
        ));
    }
    if matches!(request.verb(), "backward-from-cache" | "inspect") {
        let parameters = super::graph_tensors::declared(request, "parameters")?;
        if !report.input("parameters").is_some_and(|original| {
            ContentIdentity::of(original).same_content(&ContentIdentity::of(parameters))
        }) {
            return Err(OperationFailure::usage("cache producer parameters differ"));
        }
    }
    Ok(())
}
