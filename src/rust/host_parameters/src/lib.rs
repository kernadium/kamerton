//! Shared canonical host parameter generations, initialization, and ordinary state bytes.
//!
//! Graph execution, route decisions, cache invalidation, and adoption stay engine-owned;
//! optimizer parameter-port adapters and paired adoption stay runner-owned.

pub use kamerton_configuration as configuration;
pub use kamerton_cryptography as cryptography;
pub use kamerton_determinism as random_number_generation;
pub use kamerton_tensorpack as tensorpack;

mod error;
mod initialization;
#[cfg(any(test, feature = "test-support"))]
pub mod persistence_observation;
mod registry;
mod reset_weights;
mod state;
#[cfg(test)]
mod when_neuron_reset_weights_are_materialized_tests;
#[cfg(test)]
mod when_parameter_initialization_provider_is_admitted_tests;
#[cfg(test)]
mod when_parameter_state_is_admitted_tests;

pub use error::ParameterInitializationError;
pub use initialization::{
    effective_scale, initialize_parameters, materialize_parameter_entries_with_math, multiply32,
    validate_normal_math_identity,
};
pub use registry::{
    ParameterGenerationId, ParameterGenerationIdError, ParameterRegistry, ParameterRegistryEntry,
    parameter_entries_fingerprint_sha256, tensor_dimensions,
};
pub use reset_weights::{NeuronResetWeights, materialize_neuron_reset_weights};
pub use state::{
    EngineStateArtifact, EngineStateDump, EngineStateError, ParameterStateDump,
    admit_parameter_entries, binary32_values, capture_parameter_entries, capture_parameter_state,
    decode_admitted_parameter_entries, dump_parameter_state, encode_parameter_entries,
    host_parameters_from_records, load_parameter_state, parameter_resource_budget,
    require_parameter_inventory, require_registry_inventory,
};

#[cfg(test)]
mod test_support {
    pub(crate) use kamerton_configuration::test_support::model_configuration;
}
