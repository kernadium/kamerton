//! host_optimizer owns rust_educational/rust_optimized's single OPT-STATE implementation; equations live in adamw_update.

pub use kamerton_host_optimizer::{
    MAXIMUM_NEURON_RESET_GENERATION, NativeOptimizerDiagnosticSnapshot,
    NativeOptimizerParameterSnapshot, NeuronResetGenerationEntry, NeuronResetGenerationLedger,
    OptimizerFreezeSelection, OptimizerGradientDescriptor, OptimizerGradientSource,
    OptimizerGradientSourceError, OptimizerMomentKind, OptimizerMomentStorage,
    OptimizerMomentStorageKind, OptimizerParameterDescriptor, OptimizerParameterMomentState,
    OptimizerParameterSource, OptimizerParameterUpdateError, OptimizerParameterUpdateTransaction,
    OptimizerResetAuthorityValues, OptimizerResetCandidate, OptimizerResetCoordinate,
    OptimizerResetError, OptimizerResetEvent, OptimizerResetEventSlice,
    OptimizerResetMaterialProvider, OptimizerResetMaterialRequest, OptimizerResetMaterialResult,
    OptimizerResetRequest, OptimizerResetSelection, OptimizerResetSliceMaterial,
    OptimizerResetTensorAxis, OptimizerResetTensorMaterial, OptimizerState,
    OptimizerStateAndLedger, OptimizerStateArtifact, OptimizerStateArtifactPayloads,
    OptimizerStateBindings, OptimizerStateCodecError, OptimizerStateError, OptimizerStepCandidate,
    OptimizerStepError, OptimizerStepRequest, ParameterSourceError, PayloadIdentity,
    RESET_CONFIGURATION_IDENTITY, RESET_MATERIAL_PROVIDER_IDENTITY, RESET_MATERIAL_ROUTE_IDENTITY,
    UpdateCohortAgeState, apply_step, authenticate_reset_history, capture_native_diagnostics,
    configuration, create_state, data_type, decode_q8_moment_block, decode_reset_event, dump_state,
    dump_state_tensorpack, encode_q8_moment_block, live_state_fingerprint, load_state,
    neuron_reset_prng_identity, require_live_state, reset_state,
};

#[cfg(test)]
pub use kamerton_host_optimizer::persistence_observation;
