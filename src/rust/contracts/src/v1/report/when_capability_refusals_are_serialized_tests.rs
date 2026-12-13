//! Serialization of a capability-refused engine report.

use super::*;
use crate::v1::{
    CapabilityPredicateRegistration, CapabilityPredicateRegistrationValues, CapabilityRegistry,
    ENGINE_PROTOCOL_CONTRACT_ID, ExecutionConfigurationValues, ProtocolJsonValue,
};
use std::error::Error;

const ROUTE: &str = "rust_educational.cpu_scalar.project_owned_scalar";

fn execution() -> ExecutionConfiguration {
    ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: "rust_educational".into(),
        backend_id: "cpu_scalar".into(),
        provider_id: "project_owned_scalar".into(),
        configuration_id: "rust_educational_cpu_scalar_bf16".into(),

        target_id: "cpu".into(),
        device_id: "host_cpu".into(),
        master_dtype: "fp32".into(),
        compute_dtype: "bf16".into(),
        accumulation_dtype: "fp32".into(),
        storage_dtype: "bf16".into(),
        materialization_permission: "forbid".into(),
    })
}

#[test]
fn should_serialize_the_refusal_members_when_a_report_refuses_a_false_capability_predicate()
-> Result<(), Box<dyn Error>> {
    // Given: one registered bf16 predicate that evaluated false and its capability refusal.
    let predicate_id = format!("{ROUTE}.bf16.type_present");
    let registry = CapabilityRegistry::new(vec![CapabilityPredicateRegistration::new(
        CapabilityPredicateRegistrationValues {
            provider_route_id: ROUTE.into(),
            dtype: Some("bf16".into()),
            predicate_kind: "type_present".into(),
            predicate_id: predicate_id.clone().into_boxed_str(),
            evaluation_classification: "runtime_query".into(),
            unsupported_reason_code: "dtype_not_present".into(),
        },
    )?])?;
    let refusal = CapabilityRefusal::new(
        "dtype_not_present",
        "bf16 storage is not present on this device",
        predicate_id.as_str(),
        false,
        &registry,
    )?;
    let report = EngineReport::new(EngineReportValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "request-1".into(),
        request_sha256: "0".repeat(64).into_boxed_str(),
        verb: "forward".into(),
        status: CAPABILITY_REFUSED_STATUS.into(),
        exit_code: CAPABILITY_REFUSED_EXIT_CODE,
        requested_execution: execution(),
        resolved_execution: execution(),
        inputs: Box::new([]),
        outputs: Box::new([]),
        refusal: Some(refusal),
        error: None,
        capabilities: None,
        provenance: ProtocolJsonValue::Null,
    });

    // When: the report serializer emits its exact protocol bytes.
    let serialized = serialize_report(&report)?;
    let json = std::str::from_utf8(&serialized)?;

    // Then: the refusal object carries exactly its four canonical members in RFC 8785 order.
    let expected = format!(
        "\"refusal\":{{\"capability_predicate_id\":\"{predicate_id}\",\"explanation\":\"bf16 storage is not present on this device\",\"predicate_value\":false,\"reason_code\":\"dtype_not_present\"}}"
    );
    assert!(json.contains(&expected), "{json}");
    assert!(json.contains("\"exit_code\":5"));
    assert!(json.contains("\"error\":null"));
    Ok(())
}
