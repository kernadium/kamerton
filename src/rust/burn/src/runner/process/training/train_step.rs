//! One ordinary training transaction over the actual loaded native owner.

use super::{admission as process_admission, application};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::{ArtifactPublicationPlan, RunnerInvocation};

#[path = "train_step/admission.rs"]
mod admission;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "train_step/native.rs"]
mod native;
#[cfg(test)]
#[path = "train_step/when_training_is_admitted_tests.rs"]
pub(in crate::process) mod when_training_is_admitted_tests;

pub(super) fn execute(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Result<u8, u8> {
    let (configuration, authenticated) = application::admit_without_diagnostic_capture(
        invocation,
        request,
        digest,
        plan,
        admit(request),
        "Burn train-step diagnostic capture is not implemented yet",
    )?;
    execute_native_phase!(
        request,
        digest,
        plan,
        "Burn ROCm training panicked",
        [invocation, &authenticated, &configuration],
        |source| native::prepare(invocation, request, &authenticated, configuration, source),
    )
}

fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, &'static str> {
    let configuration = process_admission::admit_optimizer_workload_configuration(
        request,
        "train-step requires an optimizer, workload and loss",
    )?;
    admission::roles(request)?;
    Ok(configuration)
}
