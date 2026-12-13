//! rust_educational-owned build property, never a hardware predicate or numerical qualification.

use kamerton_contracts::v1::{
    CapabilityContractError, TrainingStateResidencyInventory, TrainingStateResidencyRow,
    TrainingStateResidencyStatus,
};

pub(in crate::runner) fn declared()
-> Result<TrainingStateResidencyInventory, CapabilityContractError> {
    let routes = super::super::protocol::execution_resolution::admitted_executions();
    // The loop advances native RAM owners using typed validation/live-state identity. Actual
    // parameter and optimizer codec receipts in trajectory controls observe only final publication;
    // no intermediate state artifacts or state reloads occur. This is not numerical admission.
    let rows = routes
        .iter()
        .cloned()
        .map(|route| {
            TrainingStateResidencyRow::new(route, TrainingStateResidencyStatus::Implemented)
        })
        .collect();
    TrainingStateResidencyInventory::new(&routes, rows)
}

#[cfg(test)]
mod when_resident_training_is_declared_tests {
    use super::*;

    #[test]
    fn should_declare_each_actual_cpu_route_without_hardware_or_selftest_claims()
    -> Result<(), Box<dyn std::error::Error>> {
        // Given: the same closed offering used by the build-owned fixture roster.
        let routes = super::super::super::protocol::execution_resolution::admitted_executions();
        // When: the engine supplies its source-bound implementation property.
        let inventory = declared()?;
        // Then: both complete CPU identities retain the independently verified source property.
        inventory.require_denominator(&routes)?;
        assert_eq!(inventory.rows().len(), 2);
        assert!(
            inventory
                .rows()
                .iter()
                .all(|row| row.status() == TrainingStateResidencyStatus::Implemented)
        );
        assert_eq!(
            TrainingStateResidencyInventory::decode(&inventory.to_protocol_json(), &routes)?,
            inventory
        );
        Ok(())
    }
}
