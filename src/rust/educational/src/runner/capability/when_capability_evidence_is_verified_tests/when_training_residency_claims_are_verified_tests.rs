//! The runner rejects a structurally valid but source-inconsistent residency declaration.

use super::*;
use kamerton_contracts::v1::{
    TrainingStateResidencyInventory, TrainingStateResidencyRow, TrainingStateResidencyStatus,
};

#[test]
fn should_refuse_omitted_routes_and_changed_status_when_the_hardware_evidence_is_unchanged()
-> TestResult {
    // Given: a real clean production CPU capability product with untouched authenticated evidence.
    let product = given_product()?;
    let routes = super::super::super::protocol::execution_resolution::admitted_executions();
    let forged = TrainingStateResidencyInventory::new(
        &routes,
        routes
            .iter()
            .cloned()
            .map(|route| {
                TrainingStateResidencyRow::new(route, TrainingStateResidencyStatus::NotStarted)
            })
            .collect(),
    )?;
    // When: only the separately typed source/build property is omitted or substituted.
    for inventory in [TrainingStateResidencyInventory::new(&[], vec![])?, forged] {
        let changed = CapabilitiesResult::new(
            product.result.dtype_denominator_id(),
            product.result.selftest_fixture_roster_sha256(),
            product.result.device_rows().to_vec(),
            product.result.predicate_rows().to_vec(),
            inventory,
            &capability_result::registry()?,
        )?;
        // Then: hardware evidence cannot authenticate a foreign implementation property.
        assert!(!verify_evidence(
            &product.evidence_bytes,
            &product.evidence_reference,
            &changed
        ));
    }
    Ok(())
}
