//! Exact read-only proof of one completed OPT-AGE-001 reset transaction.

mod cohort_postconditions;
mod event_authentication;
mod material_authentication;
mod optimizer_postconditions;
mod parameter_postconditions;
mod payload;
mod ports;
mod primitives;
mod rule;
mod snapshot;
mod snapshot_authentication;
mod validation;

pub use payload::{CompletedResetBinary32Payload, CompletedResetBytePayload};
pub use ports::{
    CompletedResetMaterialReplay, CompletedResetMaterialReplayRequest, CompletedResetMaterialSlice,
    CompletedResetMomentKind, CompletedResetQ8Replay, CompletedResetQ8ReplayRequest,
    CompletedResetSnapshotSource,
};
pub use rule::CompletedResetValidationRule;
pub use snapshot::{
    CompletedResetCohortSnapshot, CompletedResetEventFields, CompletedResetEventSliceSnapshot,
    CompletedResetEventSnapshot, CompletedResetLedgerEntrySnapshot, CompletedResetLedgerSnapshot,
    CompletedResetMomentSnapshot, CompletedResetParameterSnapshot, CompletedResetStateFields,
    CompletedResetStateSnapshot,
};
pub(crate) use validation::validate_completed_reset;
pub use validation::{CompletedResetValidation, CompletedResetValidationRequest};
