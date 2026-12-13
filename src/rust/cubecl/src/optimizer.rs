//! rust_cubecl optimizer state ownership over backend-neutral consumer ports.
//!
//! This facade deliberately has no CubeCL or vendor-runtime dependency. The sibling backend
//! adapter implements its parameter-observation and allocation ports for one live rust_cubecl context.

mod allocation;
mod authentication;
pub(crate) mod device_bindings;
pub(crate) mod device_codec_program;
pub(crate) mod device_program;
pub(crate) mod device_reset_program;
pub(crate) mod device_status_program;
pub(crate) use kamerton_host_optimizer::resident::CohortLayout;
mod dump_error;
mod dump_state;
mod error;
mod freeze_selection;
mod gradient_source;
mod inspect_state;
pub(crate) use inspect_state::{InspectedMoment, InspectedOptimizerState, inspect_state};
#[path = "optimizer/load/load_artifact.rs"]
mod load_artifact;
#[path = "optimizer/load/load_error.rs"]
mod load_error;
#[path = "optimizer/load/load_layout.rs"]
mod load_layout;
#[path = "optimizer/load/load_ledger.rs"]
mod load_ledger;
#[path = "optimizer/load/load_state.rs"]
mod load_state;
#[cfg(test)]
#[path = "optimizer/load/load_test_support.rs"]
pub(crate) mod load_test_support;
#[path = "optimizer/load/load_validation.rs"]
mod load_validation;
mod parameter_source;
#[path = "optimizer/reset/reset_error.rs"]
mod reset_error;
#[path = "optimizer/reset/reset_event_codec.rs"]
mod reset_event_codec;
#[path = "optimizer/reset/reset_lineage.rs"]
mod reset_lineage;
#[path = "optimizer/reset/reset_plan.rs"]
mod reset_plan;
#[path = "optimizer/resident/resident_codebooks.rs"]
mod resident_codebooks;
#[path = "optimizer/resident/resident_device_port.rs"]
pub(crate) mod resident_device_port;
#[path = "optimizer/resident/resident_reset.rs"]
pub(crate) mod resident_reset;
#[path = "optimizer/resident/resident_reset_parameters.rs"]
mod resident_reset_parameters;
#[path = "optimizer/resident/resident_step.rs"]
pub(crate) mod resident_step;
#[path = "optimizer/resident/resident_step_parameters.rs"]
mod resident_step_parameters;
#[path = "optimizer/resident/resident_storage.rs"]
mod resident_storage;
mod state;
mod state_factory;
mod step_error;
mod step_validation;
pub(crate) mod transition_scalars;

pub use allocation::{
    OptimizerStateAllocationError, OptimizerStateAllocationPort, OptimizerStateDumpPort,
    OptimizerStateInitialValue, OptimizerStateLoadPort, OptimizerStateTensorDescriptor,
};
pub use dump_error::OptimizerStateDumpError;
pub(crate) use dump_state::dump_state_with_update_count;
pub use dump_state::{dump_state, dump_state_tensorpack};
pub use error::{OptimizerParameterSourceError, OptimizerStateError};
pub use freeze_selection::OptimizerFreezeSelection;
pub use gradient_source::OptimizerGradientSourceError;
pub use kamerton_contracts::v1::OptimizerResetAuthorityValues;
pub use kamerton_host_optimizer::reset::ResidentResetRequest as OptimizerResetRequest;
pub use kamerton_host_optimizer::resident::OptimizerStateDump;
pub use kamerton_host_optimizer::{OptimizerResetCoordinate, OptimizerResetSelection};
pub use kamerton_host_optimizer::{OptimizerResetEvent, OptimizerResetEventSlice};
pub use kamerton_host_optimizer::{
    OptimizerResetMaterialRequest, OptimizerResetMaterialResult, OptimizerResetSliceMaterial,
    OptimizerResetTensorAxis, OptimizerResetTensorMaterial,
};
pub use load_artifact::OptimizerStateLoadArtifacts;
pub use load_error::OptimizerStateLoadError;
pub use load_ledger::{
    MAXIMUM_NEURON_RESET_GENERATION, OptimizerNeuronResetGenerationEntry,
    OptimizerNeuronResetGenerationLedger,
};
pub use load_state::{OptimizerStateLoadCandidate, load_state};
pub use parameter_source::{OptimizerParameterDescriptor, OptimizerParameterSource};
/// Consumer-owned provider of exact ephemeral PRNG-001 reset slices.
pub trait OptimizerResetMaterialProvider {
    /// Materializes one complete request without receiving writable engine or optimizer state.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal before any resident candidate allocation is observable.
    fn materialize(
        &self,
        request: &OptimizerResetMaterialRequest,
    ) -> Result<OptimizerResetMaterialResult, OptimizerResetMaterialProviderError>;
}
/// Complete optimizer-owned continuity and event publication candidate.
pub type OptimizerResetPublication =
    kamerton_host_optimizer::reset::OptimizerResetPublication<OptimizerNeuronResetGenerationLedger>;
pub use reset_error::{OptimizerResetError, OptimizerResetMaterialProviderError};
pub use reset_event_codec::decode_reset_event;
pub use state::{
    OptimizerBlockwiseQ8MomentState, OptimizerCohortAgeState, OptimizerMomentKind,
    OptimizerMomentState, OptimizerMomentStorageKind, OptimizerParameterMomentState,
    OptimizerState, OptimizerStateTensor,
};
pub use state_factory::create_state;
pub use step_error::OptimizerStepError;

pub(crate) use gradient_source::{OptimizerGradientDescriptor, OptimizerGradientSource};
#[cfg(test)]
pub(crate) use kamerton_host_optimizer::RESET_CONFIGURATION_IDENTITY;
pub use kamerton_host_optimizer::neuron_reset_prng_identity;
pub(crate) use kamerton_host_optimizer::{
    RESET_MATERIAL_PROVIDER_IDENTITY, RESET_MATERIAL_ROUTE_IDENTITY,
};
pub(crate) use load_ledger::encode_ledger;
pub(crate) use reset_lineage::{ResetLineage, bind_last_reset_event};
pub(crate) use reset_plan::{OptimizerResetPlan, authenticate_reset};
pub(crate) use step_validation::{OptimizerStepPlan, authenticate_step};

#[cfg(test)]
mod when_optimizer_is_exercised_tests;
#[cfg(test)]
mod when_reset_event_codec_is_exercised_tests;
