//! Exact RFC 8785 projection of a typed engine report.

use super::{CapabilityRefusal, EngineReport, ProtocolError};
use crate::v1::canonical_json::{ProtocolJsonError, canonicalize_protocol_json};
use crate::v1::capabilities::serialization::{array, capabilities_to_json, number, object, string};
use crate::v1::{ArtifactReference, ExecutionConfiguration, ProtocolJsonValue};

/// Serializes one report to exact RFC 8785 UTF-8 bytes.
pub fn serialize_report(report: &EngineReport) -> Result<Vec<u8>, ProtocolJsonError> {
    canonicalize_protocol_json(&report_to_json(report))
}

fn report_to_json(report: &EngineReport) -> ProtocolJsonValue {
    object([
        ("contract_id", string(report.contract_id())),
        ("request_id", string(report.request_id())),
        ("request_sha256", string(report.request_sha256())),
        ("verb", string(report.verb())),
        ("status", string(report.status())),
        ("exit_code", number(report.exit_code().to_string())),
        (
            "requested_execution",
            execution_to_json(report.requested_execution()),
        ),
        (
            "resolved_execution",
            execution_to_json(report.resolved_execution()),
        ),
        (
            "inputs",
            array(report.inputs().iter().map(artifact_to_json)),
        ),
        (
            "outputs",
            array(report.outputs().iter().map(artifact_to_json)),
        ),
        (
            "refusal",
            report
                .refusal()
                .map_or(ProtocolJsonValue::Null, refusal_to_json),
        ),
        (
            "error",
            report
                .error()
                .map_or(ProtocolJsonValue::Null, error_to_json),
        ),
        (
            "capabilities",
            report
                .capabilities()
                .map_or(ProtocolJsonValue::Null, capabilities_to_json),
        ),
        ("provenance", report.provenance().clone()),
    ])
}

pub(crate) fn execution_to_json(execution: &ExecutionConfiguration) -> ProtocolJsonValue {
    object([
        ("engine_id", string(execution.engine_id())),
        ("backend_id", string(execution.backend_id())),
        ("provider_id", string(execution.provider_id())),
        ("configuration_id", string(execution.configuration_id())),
        ("target_id", string(execution.target_id())),
        ("device_id", string(execution.device_id())),
        ("master_dtype", string(execution.master_dtype())),
        ("compute_dtype", string(execution.compute_dtype())),
        ("accumulation_dtype", string(execution.accumulation_dtype())),
        ("storage_dtype", string(execution.storage_dtype())),
        (
            "materialization_permission",
            string(execution.materialization_permission()),
        ),
    ])
}

fn artifact_to_json(reference: &ArtifactReference) -> ProtocolJsonValue {
    object([
        ("name", string(reference.name())),
        ("contract_id", string(reference.contract_id())),
        ("media_type", string(reference.media_type())),
        ("path", string(reference.path())),
        ("byte_count", string(reference.byte_count())),
        ("sha256", string(reference.sha256())),
    ])
}

fn refusal_to_json(refusal: &CapabilityRefusal) -> ProtocolJsonValue {
    object([
        ("reason_code", string(refusal.reason_code())),
        ("explanation", string(refusal.explanation())),
        (
            "capability_predicate_id",
            string(refusal.capability_predicate_id()),
        ),
        (
            "predicate_value",
            ProtocolJsonValue::Boolean(refusal.predicate_value()),
        ),
    ])
}

fn error_to_json(error: &ProtocolError) -> ProtocolJsonValue {
    let mut fields = vec![
        ("reason_code", string(error.reason_code())),
        ("message", string(error.message())),
    ];
    if let Some(route) = error.reached_route() {
        fields.push(("reached_route", string(route)));
    }
    object(fields)
}
