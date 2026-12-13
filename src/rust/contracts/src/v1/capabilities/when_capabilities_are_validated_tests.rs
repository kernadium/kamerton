//! Behavior tests for the projection-neutral capability contract.

use super::CapabilityContractError;
use super::model::*;
use super::registry::*;
use super::serialization::capabilities_to_json;
use crate::v1::{ENGINE_PROTOCOL_CONTRACT_ID, canonicalize_protocol_json};
use std::error::Error;

mod when_dtype_answers_are_not_claimed_tests;

const ROUTE: &str = "rust_educational.cpu_scalar.project_owned_scalar";
const ZERO_SHA: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const KINDS: [(&str, &str); 3] = [
    ("type_present", "dtype_not_present"),
    ("library_accelerated", "library_acceleration_not_supported"),
    (
        "native_matrix_core_on_this_device",
        "native_matrix_core_not_supported_on_this_device",
    ),
];

mod when_device_predicates_are_joined_tests;
mod when_evidence_fields_are_admitted_tests;
mod when_evidence_provenance_is_joined_tests;
mod when_repeatability_is_projected_tests;
mod when_resident_observations_are_joined_tests;

#[test]
fn should_publish_complete_result_when_registry_and_cross_field_joins_match()
-> Result<(), Box<dyn Error>> {
    // Given: One exact device, both dtype rows, and every registered predicate row.
    let registry = registry()?;
    let result = result(&registry, ROUTE, None)?;

    // When: The validated result is projected into canonical capability JSON.
    let bytes = canonicalize_protocol_json(&capabilities_to_json(&result))?;
    let json = std::str::from_utf8(&bytes)?;

    // Then: The result retains its denominator and complete evidence-bearing rows.
    assert_eq!(result.dtype_denominator_id(), ENGINE_PROTOCOL_CONTRACT_ID);
    assert_eq!(result.selftest_fixture_roster_sha256(), ZERO_SHA);
    assert!(json.contains(&format!(
        "\"selftest_fixture_roster_sha256\":\"{ZERO_SHA}\""
    )));
    assert_eq!(result.device_rows().len(), 1);
    assert_eq!(result.predicate_rows().len(), 6);
    assert!(json.starts_with("{\"device_rows\":[{"));
    assert!(json.contains("\"dtype_denominator_id\":\"kamerton:engine_protocol:1.0\""));
    assert!(json.contains("\"evidence_reference\":{"));
    assert!(!json.contains("\"missing_proof\":"));
    assert!(
        result
            .predicate_rows()
            .iter()
            .all(|row| row.evidence_reference().is_some() && row.missing_proof().is_none())
    );
    Ok(())
}

#[test]
fn should_refuse_missing_or_noncanonical_declared_roster_digest() -> Result<(), Box<dyn Error>> {
    // Given: a complete valid result and malformed build-owned roster identities.
    let registry = registry()?;
    let valid = result(&registry, ROUTE, None)?;

    // When: each malformed identity is supplied to the required typed field.
    for digest in [
        "",
        "abc",
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    ] {
        let observed = CapabilitiesResult::new(
            valid.dtype_denominator_id(),
            digest,
            valid.device_rows().to_vec(),
            valid.predicate_rows().to_vec(),
            valid.training_state_residency().clone(),
            &registry,
        );

        // Then: no omitted or noncanonical roster can project as a successful result.
        assert_eq!(error_code(&observed), Some("invalid_sha256"));
    }
    Ok(())
}

#[test]
fn should_refuse_result_when_device_route_is_foreign_to_supplied_registry()
-> Result<(), Box<dyn Error>> {
    // Given: A complete device shape naming a route absent from the immutable registry.
    let registry = registry()?;

    // When: Complete-result validation reaches the dtype predicate join.
    let observed = result(&registry, "rust_foreign.cpu_scalar.other", None);

    // Then: The foreign route cannot borrow another engine's predicate registrations.
    assert_eq!(
        error_code(&observed),
        Some("unregistered_capability_predicate")
    );
    Ok(())
}

#[test]
fn should_refuse_result_when_dtype_value_disagrees_with_predicate_evidence()
-> Result<(), Box<dyn Error>> {
    // Given: One complete result whose fp32 type-present predicate is forged false.
    let registry = registry()?;

    // When: The complete result authenticates dtype fields against predicate rows.
    let observed = result(
        &registry,
        ROUTE,
        Some("rust_educational.cpu_scalar.project_owned_scalar.fp32.type_present"),
    );

    // Then: Cross-field disagreement is rejected before publication.
    assert_eq!(error_code(&observed), Some("dtype_predicate_mismatch"));
    Ok(())
}

#[test]
fn should_refuse_fact_when_positive_integer_or_false_reason_is_noncanonical()
-> Result<(), Box<dyn Error>> {
    // Given: One zero-valued reported topology fact and one false predicate reference.
    let registry = registry()?;
    let device = device_key(ROUTE)?;
    let evidence = runtime_evidence(&device, "query")?;
    let zero = CapabilityFactSlot::reported("0".into(), evidence);
    let predicate_id = format!("{ROUTE}.bf16.type_present");
    let reference = CapabilityPredicateReference::new(predicate_id, false, &registry)?;

    // When: Topology and not-applicable variants validate their local contracts.
    let topology_error = CapabilityTopology::new(
        zero,
        CapabilityFactSlot::not_exposed("not_exposed", runtime_evidence(&device, "query")?)?,
        cache_hierarchy(&device)?,
        CapabilityFactSlot::not_exposed("not_exposed", runtime_evidence(&device, "query")?)?,
    );
    let reason_error =
        CapabilityFactSlot::<Box<str>>::not_applicable("wrong_reason", reference, &registry);

    // Then: Both noncanonical u64 and registry-disagreeing reason are rejected.
    assert_eq!(error_code(&topology_error), Some("invalid_positive_u64"));
    assert_eq!(
        error_code(&reason_error),
        Some("unsupported_reason_mismatch")
    );
    Ok(())
}

fn registry() -> Result<CapabilityRegistry, CapabilityContractError> {
    let mut registrations = Vec::new();
    for dtype in ["bf16", "fp32"] {
        for (kind, reason) in KINDS {
            let predicate_id = format!("{ROUTE}.{dtype}.{kind}");
            registrations.push(CapabilityPredicateRegistration::new(
                CapabilityPredicateRegistrationValues {
                    provider_route_id: ROUTE.into(),
                    dtype: Some(dtype.into()),
                    predicate_kind: kind.into(),
                    predicate_id: predicate_id.into_boxed_str(),
                    evaluation_classification: "runtime_query".into(),
                    unsupported_reason_code: reason.into(),
                },
            )?);
        }
    }
    CapabilityRegistry::new(registrations)
}

fn result(
    registry: &CapabilityRegistry,
    route: &str,
    flipped_predicate: Option<&str>,
) -> Result<CapabilitiesResult, CapabilityContractError> {
    let device = device_key(route)?;
    let dtype_rows = vec![
        DtypeCapabilityRow::new("bf16", false, false, false)?,
        DtypeCapabilityRow::new("fp32", true, false, false)?,
    ];
    let device_row =
        CapabilityDeviceRow::new(device.clone(), topology(&device)?, dtype_rows, Vec::new());
    let mut predicates = Vec::new();
    if route == ROUTE {
        for registration in registry.registrations() {
            let mut value = registration.dtype() == Some("fp32")
                && registration.predicate_kind() == "type_present";
            if flipped_predicate == Some(registration.predicate_id()) {
                value = !value;
            }
            predicates.push(CapabilityPredicateRow::new(
                device.clone(),
                registration.predicate_id(),
                value,
                runtime_evidence(&device, registration.predicate_id())?,
                registry,
            )?);
        }
    }
    CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        ZERO_SHA,
        vec![device_row],
        predicates,
        super::TrainingStateResidencyInventory::new(&[], vec![])?,
        registry,
    )
}

fn device_key(route: &str) -> Result<CapabilityDeviceKey, CapabilityContractError> {
    let mut parts = route.split('.');
    CapabilityDeviceKey::new(
        parts.next().unwrap_or_default(),
        parts.next().unwrap_or_default(),
        parts.next().unwrap_or_default(),
        "host_cpu",
        TargetIdentity::new("rust_target_triple", "x86_64-unknown-linux-gnu")?,
    )
}

fn runtime_evidence(
    device: &CapabilityDeviceKey,
    query_id: &str,
) -> Result<CapabilityEvidenceReference, CapabilityContractError> {
    CapabilityEvidenceReference::runtime_query(evidence_values(), query_id, device.clone())
}

fn evidence_values() -> CapabilityEvidenceValues {
    CapabilityEvidenceValues {
        evidence_path: "outputs/capability.json".into(),
        evidence_media_type: "application/json".into(),
        evidence_byte_count: "1".into(),
        evidence_sha256: ZERO_SHA.into(),
        evidence_json_pointer: "/predicate_value".into(),
        producer_argv: vec!["capability-probe".into()].into_boxed_slice(),
        producer_identity_sha256: ZERO_SHA.into(),
    }
}

fn admit_rows(
    registry: &CapabilityRegistry,
    devices: Vec<CapabilityDeviceRow>,
    predicates: Vec<CapabilityPredicateRow>,
) -> Result<CapabilitiesResult, CapabilityContractError> {
    CapabilitiesResult::new(
        ENGINE_PROTOCOL_CONTRACT_ID,
        ZERO_SHA,
        devices,
        predicates,
        super::TrainingStateResidencyInventory::new(&[], vec![])?,
        registry,
    )
}

fn topology(device: &CapabilityDeviceKey) -> Result<CapabilityTopology, CapabilityContractError> {
    CapabilityTopology::new(
        not_exposed_string(device)?,
        not_exposed_string(device)?,
        cache_hierarchy(device)?,
        not_exposed_string(device)?,
    )
}

fn cache_hierarchy(
    device: &CapabilityDeviceKey,
) -> Result<CacheHierarchy, CapabilityContractError> {
    Ok(CacheHierarchy::new(
        cache_level(device)?,
        cache_level(device)?,
        cache_level(device)?,
    ))
}

fn cache_level(device: &CapabilityDeviceKey) -> Result<CacheLevel, CapabilityContractError> {
    CacheLevel::new(
        CapabilityFactSlot::not_exposed("not_exposed", runtime_evidence(device, "cache")?)?,
        not_exposed_string(device)?,
    )
}

fn not_exposed_string(
    device: &CapabilityDeviceKey,
) -> Result<CapabilityFactSlot<Box<str>>, CapabilityContractError> {
    CapabilityFactSlot::not_exposed("not_exposed", runtime_evidence(device, "topology")?)
}

fn error_code<T>(result: &Result<T, CapabilityContractError>) -> Option<&'static str> {
    result.as_ref().err().map(CapabilityContractError::code)
}
