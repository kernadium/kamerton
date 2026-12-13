//! Ordinary reset admission followed by the real loaded-state production transaction.

use super::{application, initialization, outcome, parameter_authority::Failure};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    EngineRequest, OptimizerResetCoordinate, ResetSelectionDecodeError, decode_reset_coordinates,
};
use kamerton_runner_support::{ArtifactPublicationPlan, RunnerInvocation};

mod admission;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod material;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod native;
#[cfg(test)]
pub(in crate::process) mod when_reset_is_admitted_tests;

pub(super) fn execute(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Result<u8, u8> {
    let (configuration, authenticated) =
        application::admit_and_capture(invocation, request, digest, plan, admit(request))?;
    let bytes = authenticated.bytes("reset_selection").ok_or(4_u8)?;
    let coordinates = match selection(bytes, &configuration) {
        Ok(coordinates) => coordinates,
        Err((code, reason)) => {
            return outcome::reached_failure(request, digest, plan, code, &reason);
        }
    };
    execute_native_phase!(
        request,
        digest,
        plan,
        "Burn ROCm reset panicked",
        [&authenticated, &configuration, &coordinates],
        |source| {
            native::prepare(
                request,
                &authenticated,
                configuration,
                &coordinates,
                digest,
                source,
            )
        }
    )
}

fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, &'static str> {
    let configuration = initialization::configuration(request)?;
    if configuration.optimizer_configuration().is_none()
        || configuration.workload_configuration().is_some()
    {
        return Err("reset-neurons requires an optimizer and null workload");
    }
    admission::roles(request)?;
    Ok(configuration)
}

fn selection(
    bytes: &[u8],
    configuration: &AdmittedConfiguration,
) -> Result<Vec<OptimizerResetCoordinate>, Failure> {
    let coordinates = decode_reset_coordinates(bytes).map_err(|error| {
        let code = match error {
            ResetSelectionDecodeError::Encoding => 4,
            ResetSelectionDecodeError::Selection => 2,
        };
        (code, format!("reset selection: {error:?}"))
    })?;
    let model = configuration.model_configuration();
    if coordinates.iter().any(|coordinate| {
        coordinate.block_number() >= model.block_count() as u64
            || coordinate.intermediate_index() >= model.intermediate_width() as u64
    }) {
        return Err((2, "reset coordinate is outside the model".into()));
    }
    Ok(coordinates)
}
