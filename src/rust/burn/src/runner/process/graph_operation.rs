//! Shared ordinary forward/backward admission, authority, and report transaction.

use super::{backward, forward, outcome, parameter_authority};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::{ArtifactPublicationPlan, AuthenticatedInputs, RunnerInvocation};

pub(super) fn execute(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    digest: &str,
    plan: &ArtifactPublicationPlan,
) -> Result<u8, u8> {
    let configuration = outcome::admitted_configuration(request, digest, plan, admit(request))?;
    if request.verb() == "forward"
        && let Err((code, reason)) = forward::control(invocation, request)
    {
        return outcome::reached_failure(request, digest, plan, code, &reason);
    }
    let authenticated = super::application::capture_declared_inputs(invocation, request)?;
    let generation = match parameter_authority::adopt(request, &authenticated) {
        Ok(value) => value,
        Err((code, reason)) => {
            return outcome::reached_failure(request, digest, plan, code, &reason);
        }
    };
    if backward::diagnostic_capture_requested(request) {
        return outcome::failure(
            request,
            digest,
            plan,
            false,
            "Burn backward diagnostic capture is not implemented yet",
        );
    }
    execute_native(GraphOperation {
        invocation,
        request,
        digest,
        plan,
        authenticated: &authenticated,
        configuration: &configuration,
        generation,
    })
}

fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, &'static str> {
    match request.verb() {
        "forward" => forward::admit(request),
        "backward" => backward::admit(request),
        _ => Err("request does not select an ordinary graph operation"),
    }
}

struct GraphOperation<'a> {
    invocation: &'a RunnerInvocation,
    request: &'a EngineRequest,
    digest: &'a str,
    plan: &'a ArtifactPublicationPlan,
    authenticated: &'a AuthenticatedInputs,
    configuration: &'a AdmittedConfiguration,
    generation: Option<crate::engine::BurnParameterGenerationId>,
}

fn execute_native(operation: GraphOperation<'_>) -> Result<u8, u8> {
    let GraphOperation {
        invocation,
        request,
        digest,
        plan,
        authenticated,
        configuration,
        generation,
    } = operation;
    let message = if request.verb() == "forward" {
        "Burn ROCm forward panicked"
    } else {
        "Burn ROCm backward panicked"
    };
    execute_native_phase!(
        request,
        digest,
        plan,
        message,
        [invocation, authenticated, configuration, generation],
        |_source| {
            if request.verb() == "forward" {
                forward::prepare(
                    invocation,
                    request,
                    authenticated,
                    configuration,
                    generation,
                )
            } else {
                backward::prepare(
                    invocation,
                    request,
                    authenticated,
                    configuration,
                    generation,
                )
            }
        }
    )
}
