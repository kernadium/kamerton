//! Ordinary forward admission and composition; no host graph substitution.

use super::{initialization, parameter_authority};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};
use kamerton_runner_support::RunnerInvocation;
#[cfg(test)]
pub(super) mod when_forward_is_admitted_tests;

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) fn prepare(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    inputs: &kamerton_runner_support::AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    generation: Option<crate::engine::BurnParameterGenerationId>,
) -> Result<super::PublishedPhase, parameter_authority::Failure> {
    if kamerton_host_runner::request_roles::forward_sequence::is_sequence(request) {
        super::forward_sequence::prepare(request, inputs, configuration, generation)
    } else {
        super::graph::forward_products(invocation, request, inputs, configuration, generation)
    }
}

pub(super) fn control(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
) -> Result<(), parameter_authority::Failure> {
    authenticate_control(invocation, request).map(|_| ())
}

pub(super) fn authenticate_control(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
) -> Result<Option<usize>, parameter_authority::Failure> {
    kamerton_host_runner::request_roles::forward_sequence::authenticate_control(
        invocation.request_path(),
        request,
    )
    .map_err(control_failure)
}

fn control_failure(
    failure: kamerton_host_runner::operation_error::OperationFailure,
) -> parameter_authority::Failure {
    use kamerton_host_runner::operation_error::OperationFailureClass;
    let code = if matches!(failure.class, OperationFailureClass::Io) {
        4
    } else {
        2
    };
    (code, failure.message)
}

pub(super) fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, &'static str> {
    if kamerton_host_runner::request_roles::forward_sequence::is_sequence(request) {
        use kamerton_host_runner::request_roles::forward_request::{self, ForwardAdmission};
        return match forward_request::admit(request)
            .map_err(|_| "closed resident forward sequence request differs")?
        {
            ForwardAdmission::Sequence(configuration) => Ok(configuration),
            ForwardAdmission::Single(_) => Err("resident sequence admitted as single forward"),
        };
    }
    let configuration = initialization::configuration(request)?;
    let workload = configuration
        .workload_configuration()
        .ok_or("forward requires workload_configuration")?;
    let has_loss = has_output(request, "loss");
    if has_input(request, "target") != has_loss || workload.loss_identity().is_some() != has_loss {
        return Err("target, configured loss and scalar loss output must be present together");
    }
    admit_inputs(request)?;
    admit_outputs(request)?;
    Ok(configuration)
}

fn admit_inputs(request: &EngineRequest) -> Result<(), &'static str> {
    if !["parameters", "input"]
        .iter()
        .all(|role| has_input(request, role))
        || (has_input(request, "last_reset_event") && !has_input(request, "parameter_state_report"))
    {
        return Err("forward inputs are absent or reset event has no producer report");
    }
    for input in request.inputs() {
        let (contract, media) = match input.name() {
            "parameters" | "input" | "target" => (
                kamerton_tensorpack::CONTRACT_ID,
                kamerton_tensorpack::MEDIA_TYPE,
            ),
            "parameter_state_report" | "last_reset_event" => {
                (ENGINE_PROTOCOL_CONTRACT_ID, "application/json")
            }
            _ => return Err("unknown forward input role"),
        };
        if input.contract_id() != contract || input.media_type() != media {
            return Err("forward input representation differs");
        }
    }
    Ok(())
}

fn admit_outputs(request: &EngineRequest) -> Result<(), &'static str> {
    if !has_output(request, "output")
        || request.expected_outputs().iter().any(|output| {
            !["output", "loss", "activation_cache"].contains(&output.name())
                || output.contract_id() != kamerton_tensorpack::CONTRACT_ID
                || output.media_type() != kamerton_tensorpack::MEDIA_TYPE
        })
    {
        return Err("forward output inventory differs");
    }
    Ok(())
}

fn has_input(request: &EngineRequest, role: &str) -> bool {
    request.inputs().iter().any(|value| value.name() == role)
}
fn has_output(request: &EngineRequest, role: &str) -> bool {
    request
        .expected_outputs()
        .iter()
        .any(|value| value.name() == role)
}
