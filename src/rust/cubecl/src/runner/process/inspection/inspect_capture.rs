//! Producer-bound supplied capture consumption; inactive until the governed schema activation.
use super::{
    apply_inputs,
    artifact_authentication::AuthenticatedInputs,
    gradient_snapshot::SnapshotKind,
    inspect_capture_inventory,
    operation_failure::OperationFailure,
    producer_bindings::{ContentIdentity, backward_snapshot_evidence},
    producer_report::{ProducerReport, ProducerReportError},
    snapshot_inventory,
};
use crate::runner::diagnostic_snapshot::OrdinaryEngineSnapshot;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_cryptography::sha256_hex;

pub(super) fn adopt(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    snapshot: &mut OrdinaryEngineSnapshot,
) -> Result<(), OperationFailure> {
    if !request
        .inputs()
        .iter()
        .any(|input| input.name() == "diagnostic_capture")
    {
        return Ok(());
    }
    let input = |role| apply_inputs::authenticated_input(request, authenticated, role);
    let capture = input("diagnostic_capture")?;
    let report = ProducerReport::decode(input("diagnostic_capture_report")?.bytes)
        .map_err(ProducerReportError::into_failure)?;
    report
        .require_execution(request.requested_execution())
        .map_err(ProducerReportError::into_failure)?;
    let evidence = backward_snapshot_evidence(
        &report,
        capture.reference,
        "diagnostic_capture_v1",
        "diagnostic_capture",
    )
    .map_err(ProducerReportError::into_failure)?;
    if evidence.configuration_sha256.as_ref() != configuration.configuration_sha256()
        || !evidence
            .parameters
            .same_content(&ContentIdentity::of(input("parameters")?.reference))
    {
        return Err(OperationFailure::usage(
            "capture configuration or parameters differ",
        ));
    }
    let decoded = inspect_capture_inventory::decode(
        configuration,
        capture,
        &evidence.parameter_generation_id,
        &evidence.input.sha256,
    )?;
    snapshot_inventory::require_payload_records(
        &evidence.payload,
        capture.bytes,
        "capture payload inventory differs from authenticated bytes",
    )?;
    apply_inputs::require_backward_record(
        request,
        configuration,
        &report,
        &evidence,
        capture,
        SnapshotKind::DiagnosticCapture,
    )?;
    require_selection(&report, &decoded.selection)?;
    if report.verb() == "backward-from-cache" {
        let original = report
            .input("activation_cache")
            .ok_or_else(|| OperationFailure::usage("capture producer cache input absent"))?;
        if original.contract_id() != kamerton_tensorpack::CONTRACT_ID
            || original.media_type() != kamerton_tensorpack::MEDIA_TYPE
            || original.sha256() != decoded.signals.cache_digest
        {
            return Err(OperationFailure::usage(
                "capture digest differs from producer cache input",
            ));
        }
    }
    snapshot
        .adopt_backward(
            decoded.signals,
            capture.reference.sha256(),
            &evidence.parameter_generation_id,
            &evidence.parameter_fingerprint_sha256,
        )
        .map_err(super::inspect_application::capture_failure)
}

fn require_selection(report: &ProducerReport, bytes: &[u8]) -> Result<(), OperationFailure> {
    let selection = report
        .input("diagnostic_capture_selection")
        .ok_or_else(|| OperationFailure::usage("capture producer selection absent"))?;
    if selection.contract_id() != kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID
        || selection.media_type() != "application/json"
        || selection.byte_count() != bytes.len().to_string()
        || selection.sha256() != sha256_hex(bytes)
    {
        return Err(OperationFailure::io(
            "capture inventory differs from authenticated selection",
        ));
    }
    Ok(())
}
