//! A proven predicate still requires its exact runtime device and retained reference.

use super::*;

#[test]
fn should_reject_runtime_provenance_when_executed_device_is_foreign() -> TestResult {
    // Given: a runtime predicate reference naming a different device with every common field intact.
    let product = given_product()?;
    let registry = require_ok(capability_result::registry(), "production registry")?;
    let row = require_some(
        product
            .result
            .predicate_rows()
            .iter()
            .find(|row| row.predicate_id().ends_with(".bf16.type_present")),
        "runtime predicate",
    )?;
    let reference = row.evidence_reference().ok_or("proven evidence absent")?;
    let foreign_device = require_ok(
        CapabilityDeviceKey::new(
            row.device_key().engine_id(),
            row.device_key().backend_id(),
            row.device_key().provider_id(),
            "foreign_cpu",
            row.device_key().target_identity().clone(),
        ),
        "foreign device mutation",
    )?;
    let altered = require_ok(
        CapabilityEvidenceReference::runtime_query(
            evidence_values(reference, reference.evidence_json_pointer()),
            require_some(reference.query_id(), "runtime query identity")?,
            foreign_device,
        ),
        "runtime provenance mutation",
    )?;
    let registration = require_ok(registry.require(row.predicate_id()), "runtime registration")?;

    // When: the provenance join is independently replayed against the result row.
    let accepted = predicate_provenance_matches(&altered, row, registration, None);

    // Then: a foreign executed device cannot resolve the runtime predicate.
    assert!(!accepted);
    Ok(())
}
