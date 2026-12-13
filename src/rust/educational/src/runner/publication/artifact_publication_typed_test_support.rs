//! Fixed protocol fixtures for typed artifact-publication tests.

use std::error::Error;

use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineReport, EngineReportValues,
    EngineRequest, EngineRequestValues, ExecutionConfiguration, OutputDeclaration, ProtocolError,
    ProtocolJsonValue,
};
use kamerton_contracts::v1::{
    CacheHierarchy, CacheLevel, CapabilitiesResult, CapabilityContractError, CapabilityDeviceKey,
    CapabilityDeviceRow, CapabilityEvidenceReference, CapabilityEvidenceValues, CapabilityFactSlot,
    CapabilityPredicateRegistration, CapabilityPredicateRegistrationValues, CapabilityPredicateRow,
    CapabilityRegistry, CapabilityTopology, DtypeCapabilityRow, TargetIdentity,
};
use kamerton_cryptography::sha256_hex;
pub(in crate::runner) use kamerton_runner_support::artifact_publication_typed_test_support::TestDirectory;

use super::super::protocol::dispatch_test_support::{empty_object, exact_execution};
use crate::kernels::EducationalExecutionProfile;

pub(in crate::runner) const REQUEST_SHA256: &str =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const ROUTE: &str = "rust_educational.cpu_scalar.project_owned_scalar";
const PRODUCER_SHA256: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const PREDICATE_KINDS: [(&str, &str); 3] = [
    ("type_present", "dtype_not_present"),
    ("library_accelerated", "library_acceleration_not_supported"),
    (
        "native_matrix_core_on_this_device",
        "native_matrix_core_not_supported_on_this_device",
    ),
];

pub(in crate::runner) fn given_request(
    verb: &str,
    expected_outputs: Vec<OutputDeclaration>,
) -> EngineRequest {
    EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "request-1".into(),
        verb: verb.into(),
        output_directory: "outputs".into(),
        requested_execution: given_execution(),
        allow_substitution: false,
        configuration: empty_object(),
        inputs: Box::new([]),
        expected_outputs: expected_outputs.into_boxed_slice(),
    })
}

pub(in crate::runner) fn given_execution() -> ExecutionConfiguration {
    exact_execution(EducationalExecutionProfile::Binary32Diagnostic)
}

pub(in crate::runner) fn given_output(
    name: &str,
    contract_id: &str,
    media_type: &str,
    path: &str,
) -> OutputDeclaration {
    OutputDeclaration::new(
        name.into(),
        contract_id.into(),
        media_type.into(),
        path.into(),
    )
}

pub(in crate::runner) fn given_reference(
    declaration: &OutputDeclaration,
    bytes: &[u8],
) -> ArtifactReference {
    ArtifactReference::new(
        declaration.name().into(),
        declaration.contract_id().into(),
        declaration.media_type().into(),
        declaration.path().into(),
        bytes.len().to_string().into_boxed_str(),
        sha256_hex(bytes).into_boxed_str(),
    )
}

pub(in crate::runner) fn given_success_report(
    request: &EngineRequest,
    outputs: Vec<ArtifactReference>,
    capabilities: Option<CapabilitiesResult>,
) -> EngineReport {
    EngineReport::new(given_success_values(request, outputs, capabilities))
}

pub(in crate::runner) fn given_status_mismatched_report(request: &EngineRequest) -> EngineReport {
    let mut values = given_success_values(request, Vec::new(), None);
    values.exit_code = kamerton_contracts::v1::FAILED_EXIT_CODE;
    EngineReport::new(values)
}

pub(in crate::runner) fn given_request_mismatched_report(request: &EngineRequest) -> EngineReport {
    let mut values = given_success_values(request, Vec::new(), None);
    values.request_id = "foreign-request".into();
    EngineReport::new(values)
}

pub(in crate::runner) fn given_resolved_mismatched_report(request: &EngineRequest) -> EngineReport {
    let mut values = given_success_values(request, Vec::new(), None);
    values.resolved_execution = exact_execution(EducationalExecutionProfile::BFloat16Conformance);
    EngineReport::new(values)
}

fn given_success_values(
    request: &EngineRequest,
    outputs: Vec<ArtifactReference>,
    capabilities: Option<CapabilitiesResult>,
) -> EngineReportValues {
    EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request.request_id().into(),
        request_sha256: REQUEST_SHA256.into(),
        verb: request.verb().into(),
        status: kamerton_contracts::v1::SUCCESS_STATUS.into(),
        exit_code: kamerton_contracts::v1::SUCCESS_EXIT_CODE,
        requested_execution: request.requested_execution().clone(),
        resolved_execution: given_execution(),
        inputs: request.inputs().into(),
        outputs: outputs.into_boxed_slice(),
        refusal: None,
        error: None,
        capabilities,
        provenance: given_provenance(),
    }
}

pub(in crate::runner) fn given_failed_report(
    request: &EngineRequest,
) -> Result<EngineReport, kamerton_contracts::v1::ReportContractError> {
    Ok(EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request.request_id().into(),
        request_sha256: REQUEST_SHA256.into(),
        verb: request.verb().into(),
        status: kamerton_contracts::v1::FAILED_STATUS.into(),
        exit_code: kamerton_contracts::v1::FAILED_EXIT_CODE,
        requested_execution: request.requested_execution().clone(),
        resolved_execution: given_execution(),
        inputs: request.inputs().into(),
        outputs: Box::new([]),
        refusal: None,
        error: Some(ProtocolError::new(
            "operation_failed",
            "operation failed",
            None,
        )?),
        capabilities: None,
        provenance: given_provenance(),
    }))
}

pub(in crate::runner) fn given_capabilities(
    evidence_path: &str,
    evidence_byte_count: &str,
    evidence_sha256: &str,
) -> Result<CapabilitiesResult, Box<dyn Error>> {
    let registry = given_registry()?;
    let device = given_device()?;
    let dtype_rows = vec![
        DtypeCapabilityRow::new("bf16", false, false, false)?,
        DtypeCapabilityRow::new("fp32", true, false, false)?,
    ];
    let device_row = CapabilityDeviceRow::new(
        device.clone(),
        given_topology(&device, evidence_path, evidence_byte_count, evidence_sha256)?,
        dtype_rows,
        Vec::new(),
    );
    let mut predicate_rows = Vec::with_capacity(registry.registrations().len());
    for registration in registry.registrations() {
        let value =
            registration.dtype() == Some("fp32") && registration.predicate_kind() == "type_present";
        let evidence = given_runtime_evidence(
            &device,
            registration.predicate_id(),
            evidence_path,
            evidence_byte_count,
            evidence_sha256,
        )?;
        predicate_rows.push(CapabilityPredicateRow::new(
            device.clone(),
            registration.predicate_id(),
            value,
            evidence,
            &registry,
        )?);
    }
    Ok(CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        evidence_sha256,
        vec![device_row],
        predicate_rows,
        super::super::capability::training_state_residency::declared()?,
        &registry,
    )?)
}

fn given_registry() -> Result<CapabilityRegistry, CapabilityContractError> {
    let mut registrations = Vec::new();
    for dtype in ["bf16", "fp32"] {
        for (kind, reason) in PREDICATE_KINDS {
            registrations.push(CapabilityPredicateRegistration::new(
                CapabilityPredicateRegistrationValues {
                    provider_route_id: ROUTE.into(),
                    dtype: Some(dtype.into()),
                    predicate_kind: kind.into(),
                    predicate_id: format!("{ROUTE}.{dtype}.{kind}").into_boxed_str(),
                    evaluation_classification: "runtime_query".into(),
                    unsupported_reason_code: reason.into(),
                },
            )?);
        }
    }
    CapabilityRegistry::new(registrations)
}

fn given_device() -> Result<CapabilityDeviceKey, CapabilityContractError> {
    let target = TargetIdentity::new("rust_target_triple", "x86_64-unknown-linux-gnu")?;
    CapabilityDeviceKey::new(
        "rust_educational",
        "cpu_scalar",
        "project_owned_scalar",
        "host_cpu",
        target,
    )
}

fn given_topology(
    device: &CapabilityDeviceKey,
    evidence_path: &str,
    evidence_byte_count: &str,
    evidence_sha256: &str,
) -> Result<CapabilityTopology, CapabilityContractError> {
    CapabilityTopology::new(
        given_not_exposed_string(device, evidence_path, evidence_byte_count, evidence_sha256)?,
        given_not_exposed_string(device, evidence_path, evidence_byte_count, evidence_sha256)?,
        CacheHierarchy::new(
            given_cache_level(device, evidence_path, evidence_byte_count, evidence_sha256)?,
            given_cache_level(device, evidence_path, evidence_byte_count, evidence_sha256)?,
            given_cache_level(device, evidence_path, evidence_byte_count, evidence_sha256)?,
        ),
        given_not_exposed_string(device, evidence_path, evidence_byte_count, evidence_sha256)?,
    )
}

fn given_cache_level(
    device: &CapabilityDeviceKey,
    path: &str,
    byte_count: &str,
    sha256: &str,
) -> Result<CacheLevel, CapabilityContractError> {
    CacheLevel::new(
        CapabilityFactSlot::not_exposed(
            "not_exposed",
            given_runtime_evidence(device, "cache_capacity", path, byte_count, sha256)?,
        )?,
        given_not_exposed_string(device, path, byte_count, sha256)?,
    )
}

fn given_not_exposed_string(
    device: &CapabilityDeviceKey,
    path: &str,
    byte_count: &str,
    sha256: &str,
) -> Result<CapabilityFactSlot<Box<str>>, CapabilityContractError> {
    CapabilityFactSlot::not_exposed(
        "not_exposed",
        given_runtime_evidence(device, "topology", path, byte_count, sha256)?,
    )
}

fn given_runtime_evidence(
    device: &CapabilityDeviceKey,
    query_id: &str,
    path: &str,
    byte_count: &str,
    sha256: &str,
) -> Result<CapabilityEvidenceReference, CapabilityContractError> {
    CapabilityEvidenceReference::runtime_query(
        CapabilityEvidenceValues {
            evidence_path: path.into(),
            evidence_media_type: "application/json".into(),
            evidence_byte_count: byte_count.into(),
            evidence_sha256: sha256.into(),
            evidence_json_pointer: "/predicate_value".into(),
            producer_argv: vec!["capability-probe".into()].into_boxed_slice(),
            producer_identity_sha256: PRODUCER_SHA256.into(),
        },
        query_id,
        device.clone(),
    )
}

fn given_provenance() -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        vec![(
            "implementation_status".into(),
            ProtocolJsonValue::String("test".into()),
        )]
        .into_boxed_slice(),
    )
}
