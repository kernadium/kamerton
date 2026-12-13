//! Shared backend-free authenticated canonical configuration values and their closed wire codec.

mod admission;
mod canonical_json;
mod error;
mod execution;
#[path = "initialization/initialization_input.rs"]
mod initialization_input;
#[path = "initialization/initialization_record.rs"]
mod initialization_record;
#[path = "initialization/initialization_record_codec.rs"]
mod initialization_record_codec;
mod model;
mod model_identity;
mod optimizer;
mod optimizer_state_artifact;
pub use optimizer_state_artifact::{
    MAXIMUM_OPTIMIZER_STATE_ARTIFACT_BYTE_COUNT, OptimizerStateArtifact,
    OptimizerStateArtifactError, OptimizerStatePayloadIdentity, decode_optimizer_state_artifact,
    encode_optimizer_state_artifact,
};
mod optimizer_state_compatibility;
mod parameter_shape;
mod parser;
mod record;
mod request_admission;
pub use request_admission::{
    ResetMaterialAuthorityError, admit_request_configuration, authenticate_reset_material_request,
};
mod serialization;
mod snapshot_inventory;
mod workload;
pub use snapshot_inventory::parameter_snapshot_inventory;

pub use admission::{
    AdmittedConfiguration, ParsedConfiguration, configuration_sha256, parse_configuration,
    validate_configuration,
};
pub use error::ConfigurationError;
pub use execution::{ExecutionConfiguration, ExecutionConfigurationValues, NumericDataType};
pub use initialization_input::AuthenticatedInitializationInput;
pub use initialization_record::{INITIALIZATION_CONTRACT_ID, InitializationRecord};
pub use kamerton_contracts::v1::consumed_versions::neuron_reset_prng_identity;
pub use model::{ModelConfiguration, ModelConfigurationValues};
pub use model_identity::{model_identity_bytes, model_sha256};
pub use optimizer::{OptimizerConfiguration, OptimizerVariant};
pub use optimizer_state_compatibility::{
    MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT, OptimizerStateCompatibility,
};
pub use parameter_shape::{
    GraphParameterRole, ParameterKind, ParameterShapeDescriptor, ParameterShapePlan,
    plan_parameter_shapes,
};
pub use record::ConfigurationRecord;
pub use serialization::{format_canonical_number, serialize_configuration};
pub use workload::{LossIdentity, WorkloadConfiguration};
/// Exact configuration contract identity.
pub const CONTRACT_ID: &str = "kamerton:configuration:1.0";

#[cfg(test)]
mod when_configuration_contract_is_exercised_tests;
#[cfg(test)]
mod when_golden_configuration_is_admitted_tests;
#[cfg(test)]
#[path = "initialization/when_initialization_lineage_is_admitted_tests.rs"]
mod when_initialization_lineage_is_admitted_tests;
#[cfg(test)]
mod when_mode_free_routes_are_declared_tests;
#[cfg(test)]
mod when_parameter_shape_boundaries_are_checked_tests;

#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
