//! Shared optimizer-owned OPT-STATE-001 construction, updates, reset, and persistence.

pub use kamerton_configuration as configuration;
pub use kamerton_dtypes as data_type;

#[cfg(test)]
mod test_support {
    pub(crate) use kamerton_configuration::test_support::{
        TRAINING, TRAINING_SHA256, initialization_record, model_configuration,
    };
}

mod adamw_update;
#[path = "step/age_transition.rs"]
mod age_transition;
#[path = "state/allocation.rs"]
mod allocation;
#[path = "state/authentication.rs"]
mod authentication;
#[path = "step/cohort_layout.rs"]
mod cohort_layout;
mod diagnostic_capture;
#[cfg(any(test, feature = "test-support"))]
pub mod elementary_observation;
mod error;
#[path = "step/freeze_selection.rs"]
mod freeze_selection;
#[path = "step/gradient_source.rs"]
mod gradient_source;
#[path = "state/live_identity.rs"]
mod live_identity;
#[path = "reset/neuron_reset_ledger_codec.rs"]
mod neuron_reset_ledger_codec;
mod parallel_step;
#[path = "step/parameter_source.rs"]
mod parameter_source;
#[path = "step/parameter_update.rs"]
mod parameter_update;
mod q8_codebook;
mod q8_moment_codec;
#[cfg(any(test, feature = "q8-test-support"))]
#[path = "q8_moment_codec/test_cases.rs"]
pub mod q8_test_cases;
pub mod reset;
mod reset_contract;
#[path = "reset/reset_error.rs"]
mod reset_error;
#[path = "reset/reset_event_codec.rs"]
mod reset_event_codec;
#[path = "reset/reset_history.rs"]
mod reset_history;
#[path = "reset/reset_state.rs"]
mod reset_state;
#[path = "reset/reset_transition.rs"]
mod reset_transition;
pub mod resident;
#[path = "state/state.rs"]
mod state;
#[path = "state/state_artifact.rs"]
mod state_artifact;
#[path = "state/state_bindings.rs"]
mod state_bindings;
#[path = "state/state_codec.rs"]
mod state_codec;
#[path = "state/state_codec_error.rs"]
mod state_codec_error;
#[path = "state/state_factory.rs"]
mod state_factory;
#[path = "state/state_layout.rs"]
mod state_layout;
#[path = "state/state_payloads.rs"]
mod state_payloads;
#[path = "state/state_records.rs"]
mod state_records;
#[path = "state/state_resource_budget.rs"]
mod state_resource_budget;
#[path = "state/state_validation.rs"]
mod state_validation;

#[path = "step/step.rs"]
mod step;
#[path = "step/step_contract.rs"]
mod step_contract;
#[path = "step/step_error.rs"]
mod step_error;
mod step_range;
#[path = "step/step_transition.rs"]
mod step_transition;
#[cfg(test)]
#[path = "state/when_compatible_state_is_resumed_tests.rs"]
mod when_compatible_state_is_resumed_tests;
#[cfg(test)]
#[path = "state_authority_tests/when_live_state_authority_is_checked_tests.rs"]
mod when_live_state_authority_is_checked_tests;
#[cfg(test)]
#[path = "state/when_resumed_state_is_mutated_tests.rs"]
mod when_resumed_state_is_mutated_tests;
#[cfg(test)]
#[path = "state/when_state_compatibility_is_admitted_tests.rs"]
mod when_state_compatibility_is_admitted_tests;

pub use diagnostic_capture::{
    NativeOptimizerDiagnosticSnapshot, NativeOptimizerParameterSnapshot, capture_native_diagnostics,
};
pub use error::{OptimizerStateError, ParameterSourceError};
pub use freeze_selection::OptimizerFreezeSelection;
pub use gradient_source::{
    OptimizerGradientDescriptor, OptimizerGradientSource, OptimizerGradientSourceError,
};
pub use kamerton_contracts::v1::OptimizerResetEventSlice;
pub use kamerton_contracts::v1::{
    MAXIMUM_NEURON_RESET_GENERATION, NeuronResetGenerationEntry, NeuronResetGenerationLedger,
    NeuronResetGenerationLedgerError,
};
pub use kamerton_contracts::v1::{
    OptimizerResetMaterialRequest, OptimizerResetMaterialResult, OptimizerResetSliceMaterial,
    OptimizerResetTensorAxis, OptimizerResetTensorMaterial,
};
pub use live_identity::live_state_fingerprint;
pub use parallel_step::{
    OptimizerParallelJob, ParallelOptimizerStepInputs, ParallelOptimizerStepOutput,
    apply_step_parallel,
};
pub use parameter_source::{OptimizerParameterDescriptor, OptimizerParameterSource};
pub use parameter_update::{OptimizerParameterUpdateError, OptimizerParameterUpdateTransaction};
pub use q8_codebook::authenticated_q8_codebook;
pub use q8_moment_codec::{decode_q8_moment_block, encode_q8_moment_block};
pub use reset::OptimizerResetEvent;
pub use reset_contract::{
    OptimizerResetAuthorityValues, OptimizerResetCandidate, OptimizerResetCoordinate,
    OptimizerResetMaterialProvider, OptimizerResetRequest, OptimizerResetSelection,
    RESET_CONFIGURATION_IDENTITY, RESET_EVENT_SCHEMA, RESET_MATERIAL_PROVIDER_IDENTITY,
    RESET_MATERIAL_ROUTE_IDENTITY, neuron_reset_prng_identity,
};
pub use reset_error::OptimizerResetError;
pub use reset_event_codec::decode_reset_event;
pub use reset_history::authenticate_reset_history;
pub use reset_state::reset_state;
pub use state::{
    OptimizerMomentKind, OptimizerMomentStorage, OptimizerMomentStorageKind,
    OptimizerParameterMomentState, OptimizerState, UpdateCohortAgeState,
};
pub use state_artifact::{OptimizerStateArtifact, PayloadIdentity};
pub use state_codec::dump_state_tensorpack;
#[cfg(any(test, feature = "test-support"))]
pub use state_codec::persistence_observation;
pub use state_codec::{OptimizerStateBindings, dump_state, load_state};
pub use state_codec::{require_live_state, require_live_state_authority};
pub use state_codec_error::OptimizerStateCodecError;
pub use state_factory::create_state;
pub use state_payloads::{OptimizerStateAndLedger, OptimizerStateArtifactPayloads};
pub use state_resource_budget::state_resource_budget;
pub use step::apply_step;
pub use step_contract::{OptimizerStepCandidate, OptimizerStepRequest};
pub use step_error::OptimizerStepError;

#[cfg(test)]
#[path = "state/persistence_test_support.rs"]
mod persistence_test_support;
#[cfg(test)]
#[path = "reset/reset_event_test_support.rs"]
mod reset_event_test_support;
#[cfg(test)]
#[path = "reset/reset_moment_test_support.rs"]
mod reset_moment_test_support;
#[cfg(test)]
#[path = "reset/reset_test_support.rs"]
mod reset_test_support;
#[cfg(test)]
#[path = "step/step_test_support.rs"]
mod step_test_support;
#[cfg(test)]
#[path = "reset/when_fresh_reset_generation_is_bound_tests.rs"]
mod when_fresh_reset_generation_is_bound_tests;
#[cfg(test)]
#[path = "q8_moment_codec/when_hard_q8_cases_are_transcoded_tests.rs"]
mod when_hard_q8_cases_are_transcoded_tests;
#[cfg(test)]
#[path = "reset/when_neuron_reset_ledger_is_persisted_tests.rs"]
mod when_neuron_reset_ledger_is_persisted_tests;
#[cfg(test)]
mod when_optimizer_errors_are_reported_tests;
#[cfg(test)]
#[path = "state/when_optimizer_state_is_created_tests.rs"]
mod when_optimizer_state_is_created_tests;
#[cfg(test)]
#[path = "state/when_optimizer_state_is_persisted_tests.rs"]
mod when_optimizer_state_is_persisted_tests;
#[cfg(test)]
#[path = "reset/when_optimizer_state_is_reset_tests.rs"]
mod when_optimizer_state_is_reset_tests;
#[cfg(test)]
#[path = "step/when_optimizer_step_is_applied_tests.rs"]
mod when_optimizer_step_is_applied_tests;
#[cfg(test)]
#[path = "step/when_optimizer_step_refusal_keeps_its_cause_tests.rs"]
mod when_optimizer_step_refusal_keeps_its_cause_tests;
#[cfg(test)]
mod when_q8_moment_blocks_are_transcoded_tests;
#[cfg(test)]
#[path = "reset/when_saved_reset_event_is_decoded_tests.rs"]
mod when_saved_reset_event_is_decoded_tests;
#[cfg(test)]
#[path = "reset/when_saved_reset_history_is_joined_tests.rs"]
mod when_saved_reset_history_is_joined_tests;
#[cfg(test)]
#[path = "step/when_step_generation_is_validated_tests.rs"]
mod when_step_generation_is_validated_tests;
