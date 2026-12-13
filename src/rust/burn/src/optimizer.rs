//! rust_burn optimizer state ownership over backend-neutral consumer ports.
//!
//! This facade has no Burn, CubeCL, or vendor-runtime import. The sibling backend adapter owns
//! allocation and synchronization for one live rust_burn context; later update formulas belong only to
//! the separately governed optimizer device-program source.

mod allocation;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod codebook;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod device_port;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) mod device_program;
mod error;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod freeze_selection;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use freeze_selection::OptimizerFreezeSelection;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod gradient_source;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod load_error;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod load_state;
mod parameter_source;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "optimizer/reset/reset_device_port.rs"]
pub(crate) mod reset_device_port;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "optimizer/reset/reset_error.rs"]
mod reset_error;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "optimizer/reset/reset_lineage.rs"]
mod reset_lineage;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "optimizer/reset/reset_plan.rs"]
mod reset_plan;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "optimizer/reset/resident_reset.rs"]
mod resident_reset;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use reset_lineage::require_reset_lineage;
mod state;
mod state_factory;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod step;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod step_cohort;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod step_error;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod step_plan;

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use allocation::OptimizerStateLoadPort;
pub use allocation::{
    OptimizerStateAllocationAuthority, OptimizerStateAllocationError, OptimizerStateAllocationPort,
    OptimizerStateInitialValue, OptimizerStateTensorDescriptor,
};
pub use error::OptimizerStateError;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use kamerton_contracts::v1::{
    OptimizerResetAuthorityValues, OptimizerResetCoordinate, OptimizerResetEventSlice,
    OptimizerResetSelection,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use kamerton_host_optimizer::OptimizerResetEvent;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use kamerton_host_optimizer::reset::ResidentResetRequest as OptimizerResetRequest;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use kamerton_host_optimizer::{
    OptimizerResetMaterialRequest, OptimizerResetMaterialResult, OptimizerResetSliceMaterial,
    OptimizerResetTensorAxis, OptimizerResetTensorMaterial,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use load_error::OptimizerStateLoadError;
pub use parameter_source::{
    OptimizerParameterDescriptor, OptimizerParameterSource, OptimizerParameterSourceError,
};
/// Consumer-owned provider of exact ephemeral PRNG-001 reset slices.
#[cfg(any(feature = "cpu", feature = "rocm"))]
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
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use reset_error::{OptimizerResetError, OptimizerResetMaterialProviderError};
#[cfg(any(feature = "cpu", feature = "rocm"))]
/// Complete optimizer-owned continuity and event publication candidate.
pub type OptimizerResetPublication = kamerton_host_optimizer::reset::OptimizerResetPublication<
    kamerton_contracts::v1::NeuronResetGenerationLedger,
>;
pub use state::{
    OptimizerBlockwiseQ8MomentState, OptimizerCohortAgeState, OptimizerMomentState,
    OptimizerMomentStorageKind, OptimizerParameterMomentState, OptimizerState,
    OptimizerStateTensor,
};
pub use state_factory::create_state;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use step::{OptimizerParameterStepCandidate, OptimizerStepCandidate};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub use step_error::OptimizerStepError;

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use codebook::authenticated_codebook;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use device_port::{
    OptimizerAgeTransitionReceipt, OptimizerAgeTransitionRequest,
    OptimizerBinary32TransitionReceipt, OptimizerBinary32TransitionRequest,
    OptimizerQ8TransitionReceipt, OptimizerQ8TransitionRequest, OptimizerStepDevicePort,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use gradient_source::{
    OptimizerGradientDescriptor, OptimizerGradientSource, OptimizerGradientSourceError,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use kamerton_host_optimizer::reset::ResetParameterMaterial;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use load_state::{
    authenticate_optimizer_state_records, load_optimizer_state_candidate,
    optimizer_state_tensorpack_budget,
};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use reset_plan::{OptimizerResetPlan, authenticate_reset};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use resident_reset::OptimizerResetCandidate;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use resident_reset::execute_reset;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use step::apply_step as apply_resident_step;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use step_cohort::{OptimizerCohortBroadcast, OptimizerCohortSlice, cohort_slice};
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(crate) use step_plan::{
    OptimizerStepPlan, OptimizerStepScalars, authenticate_state, authenticate_step,
};

#[cfg(test)]
mod when_optimizer_state_is_created_tests;
