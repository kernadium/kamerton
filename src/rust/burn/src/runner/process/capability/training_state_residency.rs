//! rust_burn-owned source declaration; device controls and acceptance remain explicit prerequisites.

use kamerton_contracts::v1::{
    CapabilityContractError, TrainingStateResidencyInventory, TrainingStateResidencyRow,
    TrainingStateResidencyStatus,
};

pub(super) fn declared() -> Result<TrainingStateResidencyInventory, CapabilityContractError> {
    let routes = super::execution::offerings();
    // This source implements resident candidates for each compiled finite route. CPU
    // developer controls and separate ROCm runs have distinct scopes; the GPU
    // route still requires fresh acceptance. This is not numerical/device qualification.
    TrainingStateResidencyInventory::new(
        &routes,
        routes
            .iter()
            .cloned()
            .map(|route| {
                TrainingStateResidencyRow::new(route, TrainingStateResidencyStatus::Implemented)
            })
            .collect(),
    )
}

#[cfg(test)]
#[path = "training_state_residency/when_burn_training_residency_is_declared_tests.rs"]
mod when_burn_training_residency_is_declared_tests;
