//! Optional resident-forward observation joins, reusing the exact existing route/status representation.

use super::*;
use crate::v1::{
    ExecutionConfiguration, ExecutionConfigurationValues, ProtocolJsonValue,
    TrainingStateResidencyInventory, TrainingStateResidencyRow, TrainingStateResidencyStatus,
    snapshot_json::{array, object},
};

#[test]
fn should_refuse_changed_status_when_a_nonempty_executed_roster_is_joined()
-> Result<(), Box<dyn Error>> {
    // Given: the full exact execution denominator and an actual advertised implemented row.
    let route = route("bf16");
    let result = populated_result(&route)?.with_resident_forward_sequence(inventory(
        &route,
        TrainingStateResidencyStatus::Implemented,
    )?)?;
    let matching = object(vec![(
        "resident_forward_sequence",
        inventory(&route, TrainingStateResidencyStatus::Implemented)?.to_protocol_json(),
    )]);
    result.require_resident_forward_observation(&matching)?;
    // When: captured evidence changes only the status of that same exact execution.
    let changed = object(vec![(
        "resident_forward_sequence",
        inventory(&route, TrainingStateResidencyStatus::NotStarted)?.to_protocol_json(),
    )]);
    // Then: a static or independently changed support claim cannot borrow unchanged evidence.
    assert_eq!(
        result
            .require_resident_forward_observation(&changed)
            .err()
            .map(|e| e.code()),
        Some("resident_forward_observation_mismatch")
    );
    Ok(())
}

#[test]
fn should_refuse_foreign_execution_when_resident_inventory_uses_a_different_denominator()
-> Result<(), Box<dyn Error>> {
    // Given: a nonempty BF16 build-owned roster and otherwise valid FP32 resident rows.
    let result = populated_result(&route("bf16"))?;
    let foreign = inventory(&route("fp32"), TrainingStateResidencyStatus::Implemented)?;
    // When: optional support is attached through the actual denominator-validation method.
    let observed = result.with_resident_forward_sequence(foreign);
    // Then: full execution equality, not a shared partial device key, governs admission.
    assert_eq!(
        observed.err().map(|e| e.code()),
        Some("residency_denominator_mismatch")
    );
    Ok(())
}

fn populated_result(route: &ExecutionConfiguration) -> Result<CapabilitiesResult, Box<dyn Error>> {
    let registry = registry()?;
    let base = result(&registry, ROUTE, None)?;
    Ok(CapabilitiesResult::new(
        base.dtype_denominator_id(),
        base.selftest_fixture_roster_sha256(),
        base.device_rows().to_vec(),
        base.predicate_rows().to_vec(),
        inventory(route, TrainingStateResidencyStatus::Implemented)?,
        &registry,
    )?)
}

fn inventory(
    route: &ExecutionConfiguration,
    status: TrainingStateResidencyStatus,
) -> Result<TrainingStateResidencyInventory, CapabilityContractError> {
    TrainingStateResidencyInventory::new(
        std::slice::from_ref(route),
        vec![TrainingStateResidencyRow::new(route.clone(), status)],
    )
}

fn route(dtype: &str) -> ExecutionConfiguration {
    ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: "rust_educational".into(),
        backend_id: "cpu_scalar".into(),
        provider_id: "project_owned_scalar".into(),
        configuration_id: format!("rust_educational_cpu_scalar_{dtype}").into(),

        target_id: "cpu".into(),
        device_id: "host_cpu".into(),
        master_dtype: "fp32".into(),
        compute_dtype: dtype.into(),
        accumulation_dtype: "fp32".into(),
        storage_dtype: dtype.into(),
        materialization_permission: "forbid".into(),
    })
}

#[test]
fn should_preserve_optional_absence_when_no_resident_observation_exists()
-> Result<(), Box<dyn Error>> {
    // Given: an otherwise complete producer without the optional observation surface.
    let registry = registry()?;
    let result = result(&registry, ROUTE, None)?;
    // When: its current closed result is serialized and joined to ordinary evidence.
    let document = capabilities_to_json(&result);
    result.require_resident_forward_observation(&object(vec![]))?;
    // Then: absence remains nonaffirmative and no compatibility or fabricated rows appear.
    assert!(result.resident_forward_sequence().is_none());
    assert!(
        document
            .object_members()
            .ok_or("object")?
            .iter()
            .all(|(name, _)| name.as_ref() != "resident_forward_sequence")
    );
    Ok(())
}

#[test]
fn should_refuse_changed_evidence_when_resident_observation_is_advertised()
-> Result<(), Box<dyn Error>> {
    // Given: one explicit exact empty build roster, sufficient to isolate the evidence join.
    let registry = registry()?;
    let observed = TrainingStateResidencyInventory::new(&[], vec![])?;
    let result = result(&registry, ROUTE, None)?.with_resident_forward_sequence(observed)?;
    let evidence = object(vec![("resident_forward_sequence", array([]))]);
    // When: the matching evidence is checked, followed by adjacent missing/tampered fields.
    result.require_resident_forward_observation(&evidence)?;
    for changed in [
        object(vec![]),
        object(vec![("resident_forward_sequence", ProtocolJsonValue::Null)]),
        object(vec![(
            "resident_forward_sequence",
            array([ProtocolJsonValue::Null]),
        )]),
    ] {
        let failure = result.require_resident_forward_observation(&changed);
        // Then: a parsed/advertised array alone cannot substitute for its exact captured observation.
        assert_eq!(
            failure.err().map(|error| error.code()),
            Some("resident_forward_observation_mismatch")
        );
    }
    Ok(())
}
