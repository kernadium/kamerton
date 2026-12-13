//! Projection-neutral protocol capability records and cross-field validation.

mod answer;
pub use answer::CapabilityAnswer;
mod model;
mod observed_target;
pub use observed_target::observed_target_suffix;
pub use serialization::device_key_to_json as project_capability_device_key;
mod registry;
mod scalar_validation;
pub(super) mod serialization;
mod training_state_residency;
mod validation;

pub use model::{
    CacheCapacity, CacheHierarchy, CacheLevel, CapabilitiesResult, CapabilityDeviceKey,
    CapabilityDeviceRow, CapabilityEvidenceReference, CapabilityEvidenceValues, CapabilityFactSlot,
    CapabilityPredicateReference, CapabilityPredicateRow, CapabilityTopology, DtypeCapabilityRow,
    InstructionRoute, NativeMatrixTileShape, TargetIdentity,
};
pub use registry::{
    CapabilityPredicateRegistration, CapabilityPredicateRegistrationValues, CapabilityRegistry,
};
pub use scalar_validation::CapabilityContractError;
pub(super) use scalar_validation::require_sha256;
pub use training_state_residency::{
    TrainingStateResidencyInventory, TrainingStateResidencyRow, TrainingStateResidencyStatus,
};

#[cfg(test)]
mod when_capabilities_are_validated_tests;
