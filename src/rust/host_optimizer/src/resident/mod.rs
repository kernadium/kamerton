//! Shared resident optimizer types, layout helpers, and checkpoint payloads.

mod allocation;
mod dump;
mod error;
mod factory;
mod layout;
mod state;
mod validation;
#[cfg(test)]
mod when_optimizer_state_dump_is_packaged_tests;

pub use allocation::{OptimizerStateInitialValue, OptimizerStateTensorDescriptor};
pub use dump::{OptimizerStateDump, OptimizerStateDumpParts, OptimizerStateLoadArtifacts};
pub use factory::{
    create_resident_cohort_ages, create_resident_parameter_states, preflight_resident_state,
};
pub use layout::{
    BLOCKWISE_Q8_BLOCK_SIZE, BlockwiseQ8MomentLayout, CohortLayout, FIRST_BETA_PRODUCT,
    ResidentLayoutError, SECOND_BETA_PRODUCT, UPDATE_COUNT, cohort_count, joined_name,
    moment_suffix, scale_count, uses_blockwise_q8, uses_weight_decay,
};
pub use state::{
    OptimizerBlockwiseQ8MomentState, OptimizerMomentState, OptimizerMomentStorageKind,
    OptimizerParameterMomentState, OptimizerStateTensor, ResidentCohortAgeState,
    ResidentOptimizerState,
};
pub use validation::{ResidentStateValidationError, validate_resident_state};
