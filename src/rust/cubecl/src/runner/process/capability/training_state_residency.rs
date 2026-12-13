//! rust_cubecl-owned resident train implementation declaration, not observed device qualification.

use kamerton_contracts::v1::{
    CapabilityContractError, TrainingStateResidencyInventory, TrainingStateResidencyRow,
    TrainingStateResidencyStatus,
};

pub(super) fn declared() -> Result<TrainingStateResidencyInventory, CapabilityContractError> {
    let routes = super::execution_resolution::admitted_executions();
    // train_application uses resident forward/reverse/update and dumps only the final owner.
    // The existing transfer-count controls cover the CPU implementation; HIP acceptance is separate.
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
    fn should_retain_the_whole_build_offering_independently_of_the_queried_device()
    -> Result<(), Box<dyn std::error::Error>> {
        // Given: the exact offering compiled into this CPU-only or HIP-enabled executable.
        let routes = super::super::execution_resolution::admitted_executions();
        // When: the source property is projected without probing hardware.
        let inventory = declared()?;
        // Then: no offered route is dropped or inferred from the single executed capability query.
        inventory.require_denominator(&routes)?;
        assert_eq!(
            inventory.rows().len(),
            if cfg!(feature = "hip") { 2 } else { 0 }
        );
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
