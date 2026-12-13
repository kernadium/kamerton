//! Closed `train` admission delegating directly to the shared Rust-family train role law.

use kamerton_contracts::v1::EngineRequest;
pub(super) use kamerton_contracts::v1::train_step_role as step_role;
pub(super) use kamerton_host_runner::request_roles::{
    RequestDispatchError,
    train_request::{SHARED_INPUTS, TrainAdmission, TrainInputPair as TrainPair},
    train_sequence::{self, TrainAdmissionSurface},
};

/// Admits a one-shot train request (forbidding `train_sequence_control`).
pub(super) fn admit(request: &EngineRequest) -> Result<TrainAdmission<'_>, RequestDispatchError> {
    admit_for_surface(request, TrainAdmissionSurface::OneShot)
}

/// Admits either a non-cyclic or cyclic `--ordinary-session` train request.
pub(super) fn admit_session(
    request: &EngineRequest,
) -> Result<TrainAdmission<'_>, RequestDispatchError> {
    admit_for_surface(request, TrainAdmissionSurface::Session)
}

/// Admits a train request for `surface` through the single shared host-runner role check.
pub(super) fn admit_for_surface(
    request: &EngineRequest,
    surface: TrainAdmissionSurface,
) -> Result<TrainAdmission<'_>, RequestDispatchError> {
    train_sequence::admit_for_surface(request, surface)
}
