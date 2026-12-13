//! Bounded cyclic ordinary session training roles and control admission.

use super::{
    RequestDispatchError,
    canonical_count::{CanonicalCountError, decode_canonical_count},
    forward_sequence,
    train_request::{self, TrainAdmission},
};
use crate::{operation_error::OperationFailure, training_state::reference};
use kamerton_contracts::v1::{
    EngineRequest, MAXIMUM_CYCLIC_TRAIN_PAIRS, TRAIN_SEQUENCE_CONTROL_ROLE,
    TRAIN_SEQUENCE_CONTROL_SCHEMA, decode_cyclic_train_input_pairs,
};
use kamerton_runner_support::{
    AuthenticatedInputs,
    ordinary_session::{MAXIMUM_SESSION_WORK, SessionWorkMode},
};
use std::path::Path;

mod progress;
pub(super) mod step_budget;
#[cfg(any(test, feature = "test-support"))]
pub mod test_fixtures;

pub use progress::{CycleDriverError, FinalStepRecord, StepIdentity, TrainCycleDriver};

/// Protocol-owned JSON work-control role for cyclic ordinary session training.
pub const CONTROL_ROLE: &str = TRAIN_SEQUENCE_CONTROL_ROLE;
const CONTROL_SCHEMA: &str = TRAIN_SEQUENCE_CONTROL_SCHEMA;

/// Whether train role admission evaluates a one-shot request or a framed session request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrainAdmissionSurface {
    /// One-shot `train --request`: forbids `train_sequence_control`.
    OneShot,
    /// Framed `train --session`: admits `train_sequence_control` when present.
    Session,
}

/// Admitted scalar training work allowance; never allocates or sizes buffers by `limit`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TrainWork {
    limit: usize,
    mode: SessionWorkMode,
}

impl TrainWork {
    /// Constructs an exact-count work plan for non-cyclic ordinary or session training.
    #[must_use]
    pub const fn exact(pair_count: usize) -> Self {
        Self {
            limit: pair_count,
            mode: SessionWorkMode::Exact,
        }
    }

    fn decode_cyclic(bytes: &[u8], pair_count: usize) -> Result<Self, RequestDispatchError> {
        Ok(Self {
            limit: step_count(bytes, pair_count)?,
            mode: SessionWorkMode::PositivePrefix,
        })
    }

    /// Builds the admitted [`TrainWork`] for a framed session from already-authenticated inputs.
    ///
    /// # Errors
    /// Refuses missing authenticated control bytes (I/O) or invalid cyclic control payload (usage).
    pub fn for_session(
        request: &EngineRequest,
        authenticated: &AuthenticatedInputs,
        pair_count: usize,
    ) -> Result<Self, OperationFailure> {
        if !is_cyclic(request) {
            return Ok(Self::exact(pair_count));
        }
        let control = authenticated
            .bytes(CONTROL_ROLE)
            .ok_or_else(|| OperationFailure::io("train sequence control was not authenticated"))?;
        Self::decode_cyclic(control, pair_count).map_err(OperationFailure::usage)
    }

    const fn limit(self) -> usize {
        self.limit
    }

    const fn is_cyclic(self) -> bool {
        self.mode.is_positive_prefix()
    }

    fn permits_finish(self, completed: usize) -> bool {
        self.mode.permits_finish(completed, self.limit)
    }

    const fn step_index(self, ordinal: usize, pair_count: usize) -> usize {
        if self.mode.is_positive_prefix() {
            ordinal % pair_count
        } else {
            ordinal
        }
    }
}

/// Returns whether the request declares `train_sequence_control`.
#[must_use]
pub(crate) fn is_cyclic(request: &EngineRequest) -> bool {
    request
        .inputs()
        .iter()
        .any(|input| input.name() == CONTROL_ROLE)
}

fn admit(request: &EngineRequest) -> Result<TrainAdmission<'_>, RequestDispatchError> {
    let admitted = train_request::admit_roles(request, TrainAdmissionSurface::Session)?;
    decode_cyclic_train_input_pairs(request.inputs()).map_err(invalid)?;
    step_budget::require_exact_step_extents(request, &admitted.configuration)?;
    Ok(admitted)
}

/// Admits a train request for `surface`, allowing `train_sequence_control` only on sessions.
///
/// # Errors
/// Refuses invalid configuration, missing or foreign roles, noncontiguous/duplicate/excess pairs,
/// `train_sequence_control` on a one-shot request, non-exact step byte counts, or invalid outputs.
pub fn admit_for_surface(
    request: &EngineRequest,
    surface: TrainAdmissionSurface,
) -> Result<TrainAdmission<'_>, RequestDispatchError> {
    if surface == TrainAdmissionSurface::Session && is_cyclic(request) {
        admit(request)
    } else {
        train_request::admit(request)
    }
}

fn step_count(bytes: &[u8], pair_count: usize) -> Result<usize, RequestDispatchError> {
    if !(1..=MAXIMUM_CYCLIC_TRAIN_PAIRS).contains(&pair_count) {
        return Err(invalid(
            "train control requires canonical schema and K <= step_count <= 2147483647",
        ));
    }
    decode_canonical_count(
        bytes,
        CONTROL_SCHEMA,
        "step_count",
        pair_count,
        MAXIMUM_SESSION_WORK,
    )
    .map_err(|error| {
        invalid(match error {
            CanonicalCountError::InvalidJson => "invalid train sequence control JSON",
            CanonicalCountError::NotObject => "train sequence control must be an object",
            CanonicalCountError::NonIntegerCount => "train step_count must be an integer",
            CanonicalCountError::OutOfDomain => {
                "train control requires canonical schema and K <= step_count <= 2147483647"
            }
        })
    })
}

fn authenticate_session_control(
    request_path: &Path,
    request: &EngineRequest,
) -> Result<usize, OperationFailure> {
    let admitted = admit(request).map_err(OperationFailure::usage)?;
    let declared = reference(request, CONTROL_ROLE)?;
    let control = kamerton_runner_support::authenticate_input(request_path, declared)
        .map_err(|_| OperationFailure::io("train control authentication failed"))?;
    step_count(&control, admitted.steps.len()).map_err(OperationFailure::usage)
}

/// Authenticates the declared session work count for `forward` or `train` and requires exact
/// equality with `OPEN.session_work_limit` before loading model weights or step tensors.
///
/// # Errors
/// Refuses invalid roles, missing sequence control, or limit mismatch as usage (exit 2), and
/// control file authentication failures as I/O (exit 4).
pub fn admit_open_work_limit(
    request_path: &Path,
    request: &EngineRequest,
    open_work_limit: usize,
) -> Result<(), OperationFailure> {
    let count = if request.verb() == "train" {
        if is_cyclic(request) {
            authenticate_session_control(request_path, request)?
        } else {
            train_request::admit(request)
                .map_err(OperationFailure::usage)?
                .steps
                .len()
        }
    } else {
        forward_sequence::authenticate_session_control(request_path, request)?
            .ok_or_else(|| OperationFailure::usage("session sequence required"))?
    };
    if count != open_work_limit {
        return Err(OperationFailure::usage(
            "OPEN work limit differs from authenticated request",
        ));
    }
    Ok(())
}

fn invalid(message: &'static str) -> RequestDispatchError {
    RequestDispatchError::InvalidTrainingRequest(message)
}

#[cfg(test)]
mod when_cyclic_train_inventory_is_admitted_tests;
#[cfg(test)]
mod when_train_sequence_is_admitted_tests;
