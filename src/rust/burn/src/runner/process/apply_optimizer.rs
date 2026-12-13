//! Ordinary loss-free optimizer application; originating workload is lineage, not execution.

use super::application;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::{ArtifactPublicationPlan, RunnerInvocation};

pub(super) mod admission;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod native;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod snapshot_authority;
#[cfg(test)]
pub(super) mod when_snapshot_update_is_admitted_tests;

pub(super) fn execute(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Result<u8, u8> {
    let (configuration, authenticated) =
        application::admit_and_capture(invocation, request, digest, plan, admit(request))?;
    execute_native_phase!(
        request,
        digest,
        plan,
        "Burn ROCm snapshot update panicked",
        [&authenticated, &configuration],
        |source| native::prepare(request, &authenticated, configuration, source),
    )
}

fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, &'static str> {
    let configuration = super::admission::admit_optimizer_workload_configuration(
        request,
        "apply-optimizer requires its originating optimizer, workload and loss",
    )?;
    admission::roles(request)?;
    Ok(configuration)
}
