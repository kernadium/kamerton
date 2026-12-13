//! Ordinary backward composition over the actual resident Burn autodiff graph.

use super::initialization;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod native;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(in crate::process) use native::prepare;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) use native::{backward_output, gradients};
#[cfg(test)]
pub(in crate::process) mod when_backward_is_admitted_tests;

pub(super) fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, &'static str> {
    let configuration = initialization::configuration(request)?;
    if configuration
        .workload_configuration()
        .and_then(|workload| workload.loss_identity())
        .is_none()
    {
        return Err("backward requires a nonnull workload and loss");
    }
    admit_inputs(request)?;
    admit_outputs(request)?;
    let selected = diagnostic_capture_requested(request);
    let published = request
        .expected_outputs()
        .iter()
        .any(|output| output.name() == "diagnostic_capture");
    if selected != published {
        return Err("diagnostic selection and output must be paired");
    }
    Ok(configuration)
}

pub(super) fn diagnostic_capture_requested(request: &EngineRequest) -> bool {
    request.verb() == "backward"
        && request
            .inputs()
            .iter()
            .any(|input| input.name() == "diagnostic_capture_selection")
}

fn admit_inputs(request: &EngineRequest) -> Result<(), &'static str> {
    let has = |role| request.inputs().iter().any(|input| input.name() == role);
    if !["parameters", "input", "target"].into_iter().all(has) {
        return Err("backward input absent");
    }
    if has("last_reset_event") && !has("parameter_state_report") {
        return Err("backward reset event requires producer report");
    }
    for input in request.inputs() {
        let (contract, media) = match input.name() {
            "parameters" | "input" | "target" => (
                kamerton_tensorpack::CONTRACT_ID,
                kamerton_tensorpack::MEDIA_TYPE,
            ),
            "parameter_state_report" | "last_reset_event" | "diagnostic_capture_selection" => (
                kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID,
                "application/json",
            ),
            _ => return Err("unknown backward input role"),
        };
        if input.contract_id() != contract || input.media_type() != media {
            return Err("backward input representation differs");
        }
    }
    Ok(())
}

fn admit_outputs(request: &EngineRequest) -> Result<(), &'static str> {
    for output in request.expected_outputs() {
        if !["backward_output", "gradient_snapshot", "diagnostic_capture"].contains(&output.name())
            || output.contract_id() != kamerton_tensorpack::CONTRACT_ID
            || output.media_type() != kamerton_tensorpack::MEDIA_TYPE
        {
            return Err("backward output inventory differs");
        }
    }
    if !["backward_output", "gradient_snapshot"]
        .into_iter()
        .all(|role| {
            request
                .expected_outputs()
                .iter()
                .any(|output| output.name() == role)
        })
    {
        return Err("mandatory backward output absent");
    }
    Ok(())
}
