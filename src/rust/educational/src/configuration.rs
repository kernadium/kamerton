//! rust_educational facade over the existing backend-free Rust-family configuration leaf.

pub use kamerton_configuration::{
    AdmittedConfiguration, AuthenticatedInitializationInput, CONTRACT_ID, ConfigurationError,
    ConfigurationRecord, ExecutionConfiguration, ExecutionConfigurationValues, GraphParameterRole,
    INITIALIZATION_CONTRACT_ID, InitializationRecord, LossIdentity,
    MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT, ModelConfiguration, ModelConfigurationValues,
    NumericDataType, OptimizerConfiguration, OptimizerStateCompatibility, OptimizerVariant,
    ParameterKind, ParameterShapeDescriptor, ParameterShapePlan, ParsedConfiguration,
    WorkloadConfiguration, configuration_sha256, model_identity_bytes, model_sha256,
    neuron_reset_prng_identity, parse_configuration, serialize_configuration,
    validate_configuration,
};
