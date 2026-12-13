//! Shared optimizer reset material, mapping, and refusal helpers.

mod error;
mod event;
mod mapping;
mod material;
mod plan;
mod request_assembly;
#[cfg(any(test, feature = "test-support"))]
pub mod resident_test_support;

pub use error::ResetFailureKind;
pub use event::{
    OptimizerResetEvent, OptimizerResetMetadata, OptimizerResetPublication, ResetEvidencePlan,
    build_reset_slices, publish_reset_event, require_parameter_generation,
};
pub use mapping::{ResetParameterMaterial, parameter_material, replacement_value};
pub use material::{AuthenticatedResetSlice, authenticate_material};
pub use plan::{
    ResidentResetRequest, advance_ledger_selections, authenticate_reset_authorities,
    check_ascending_coordinates, find_recorded_generation, selected_cohorts,
    upsert_ledger_coordinate, verify_event_slices,
};
pub use request_assembly::{
    ResetActionSelection, ResetContinuitySnapshot, ResetStateSnapshot, ResolvedResetAuthority,
};
