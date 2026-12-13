//! Closed non-result error and capability-refusal report envelopes for rust_cubecl.

use std::error::Error;

use kamerton_contracts::v1::{
    CapabilityRefusal, ExecutionConfiguration, ExecutionConfigurationValues, ProtocolError,
    ProtocolJsonValue,
};

use super::capability_registry::{self, TARGET_IDENTITY};
use super::outcome_report::{
    ErrorOutcome, empty_provenance, error_report, error_report_for_reporter,
    error_report_with_provenance, failure_provenance, refusal_report_with_source,
};
use super::parse_request;
use super::request_test_support::{
    RequestFixture, SINGLE_BLOCK_MODEL, TENSORPACK, WORKLOAD, build_request,
};
use crate::engine::CubeClRuntimeRoute;

fn sample_request() -> Result<kamerton_contracts::v1::EngineRequest, Box<dyn Error>> {
    let text = build_request(
        RequestFixture {
            verb: "forward",
            request_id: "outcome-1",
            model: SINGLE_BLOCK_MODEL,
            optimizer: "null",
            workload: WORKLOAD,
        },
        &[("parameters", TENSORPACK), ("input", TENSORPACK)],
        &[("output", TENSORPACK)],
    );
    Ok(parse_request(text.as_bytes())?)
}

fn alternate_execution() -> ExecutionConfiguration {
    ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: "rust_cubecl".into(),
        backend_id: "cubecl_hip".into(),
        provider_id: "project_owned_cubecl".into(),
        configuration_id: "rust_cubecl_cubecl_hip_bf16".into(),
        target_id: "hip".into(),
        device_id: "hip_device_0".into(),
        master_dtype: "fp32".into(),
        compute_dtype: "bf16".into(),
        accumulation_dtype: "fp32".into(),
        storage_dtype: "bf16".into(),
        materialization_permission: "forbid".into(),
    })
}

#[test]
fn should_compose_closed_error_reports_preserving_request_provenance_and_reporter_execution()
-> Result<(), Box<dyn Error>> {
    // Given: one parsed request, a source configuration digest, and a distinct reporter identity.
    let request = sample_request()?;
    let request_sha = "a".repeat(64);
    let source_cfg = "b".repeat(64);
    let reporter = alternate_execution();
    // When: construct ordinary, source-bound, and reporter-bound error reports.
    let plain = error_report(
        &request,
        &request_sha,
        ErrorOutcome {
            status: "usage_or_configuration_error",
            exit_code: 2,
            error: ProtocolError::new("usage_error", "invalid role", None)?,
            inputs: Box::new([]),
        },
    );
    let with_source = error_report_with_provenance(
        &request,
        &request_sha,
        ErrorOutcome {
            status: "failed",
            exit_code: 1,
            error: ProtocolError::new("operation_failed", "step failed", None)?,
            inputs: request.inputs().to_vec().into(),
        },
        failure_provenance(Some(&source_cfg)),
    );
    let for_reporter = error_report_for_reporter(
        &request,
        &request_sha,
        ErrorOutcome {
            status: "usage_or_configuration_error",
            exit_code: 2,
            error: ProtocolError::new("unsupported_execution", "unknown config", None)?,
            inputs: Box::new([]),
        },
        reporter.clone(),
    );
    // Then: every report has empty outputs, exact provenance fields, and expected execution binding.
    assert_eq!(plain.exit_code(), 2);
    assert!(plain.outputs().is_empty());
    assert_eq!(plain.provenance(), &empty_provenance());
    assert_eq!(plain.resolved_execution(), request.requested_execution());
    assert_eq!(
        with_source
            .provenance()
            .object_member("source_state_configuration_sha256"),
        Some(&ProtocolJsonValue::String(source_cfg.into()))
    );
    assert_eq!(with_source.inputs().len(), request.inputs().len());
    assert_eq!(for_reporter.resolved_execution(), &reporter);
    assert_eq!(
        for_reporter.requested_execution(),
        request.requested_execution()
    );
    Ok(())
}

#[test]
fn should_compose_exit_five_capability_refusal_report_with_optional_source_configuration()
-> Result<(), Box<dyn Error>> {
    // Given: one registered CubeCL capability refusal and a source configuration digest.
    let request = sample_request()?;
    let request_sha = "c".repeat(64);
    let source_cfg = "d".repeat(64);
    let registry = capability_registry::registry()?;
    let predicate = capability_registry::predicate_id(
        CubeClRuntimeRoute::HipAccelerator,
        None,
        TARGET_IDENTITY,
    );
    let registration = registry.require(&predicate)?;
    let refusal = CapabilityRefusal::new(
        registration.unsupported_reason_code(),
        "HIP target unavailable",
        predicate,
        false,
        &registry,
    )?;
    // When: compose a capability-refusal report carrying the consumed state configuration digest.
    let report = refusal_report_with_source(&request, &request_sha, refusal, Some(&source_cfg));
    // Then: exit code is 5 with refusal populated, no error/outputs, and retained source digest.
    assert_eq!(report.exit_code(), 5);
    assert_eq!(report.status(), "capability_refused");
    assert!(report.refusal().is_some());
    assert!(report.error().is_none());
    assert!(report.outputs().is_empty());
    assert_eq!(
        report
            .provenance()
            .object_member("source_state_configuration_sha256"),
        Some(&ProtocolJsonValue::String(source_cfg.into()))
    );
    Ok(())
}
