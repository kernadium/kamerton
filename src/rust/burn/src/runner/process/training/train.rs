//! Atomic ordinary multi-step training over one fully loaded native owner.

use super::outcome;
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_runner::request_roles::{
    train_request::TrainAdmission,
    train_sequence::{self, TrainAdmissionSurface},
};
use kamerton_runner_support::{ArtifactPublicationPlan, RunnerInvocation};

#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "train/native.rs"]
mod native;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) use native::PreparedTrain;
#[cfg(all(test, feature = "cpu"))]
pub(in crate::process) use native::when_prepared_train_runs_tests as train_test_fixtures;
#[cfg(test)]
#[path = "train/when_train_is_admitted_tests.rs"]
pub(in crate::process) mod when_train_is_admitted_tests;

pub(super) fn execute(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Result<u8, u8> {
    let admission = outcome::admitted_configuration(request, digest, plan, admit(request))?;
    let authenticated = super::application::capture_declared_inputs(invocation, request)?;
    execute_native_phase!(
        request,
        digest,
        plan,
        "Burn ROCm train sequence panicked",
        [&authenticated, &admission.configuration, &admission.steps],
        |source| native::prepare(
            request,
            &authenticated,
            admission.configuration,
            &admission.steps,
            source,
        ),
    )
}

pub(super) fn admit(request: &EngineRequest) -> Result<TrainAdmission<'_>, String> {
    train_sequence::admit_for_surface(request, TrainAdmissionSurface::OneShot)
        .map_err(|error| error.to_string())
}

pub(super) fn admit_session(request: &EngineRequest) -> Result<TrainAdmission<'_>, String> {
    train_sequence::admit_for_surface(request, TrainAdmissionSurface::Session)
        .map_err(|error| error.to_string())
}
