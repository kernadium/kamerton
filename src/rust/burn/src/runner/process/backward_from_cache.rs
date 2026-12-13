//! Ordinary cached backward admission, without forward replay or public capture-policy expansion.

use super::{admission, application, initialization};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::{ArtifactPublicationPlan, RunnerInvocation};

#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) mod native;
#[cfg(test)]
pub(super) mod when_cached_backward_is_admitted_tests;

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
        "Burn cached backward diagnostic capture is not implemented yet",
    )?;
    execute_native_phase!(
        request,
        digest,
        plan,
        "Burn cached backward panicked",
        [invocation, &authenticated, &configuration],
        |_source| native::prepare(invocation, request, &authenticated, &configuration),
    )
}

fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, &'static str> {
    let configuration = initialization::configuration(request)?;
    if configuration
        .workload_configuration()
        .and_then(|workload| workload.loss_identity())
        .is_none()
    {
        return Err("cached backward requires configured workload and loss");
    }
    admit_inputs(request)?;
    admit_outputs(request)?;
    Ok(configuration)
}

fn admit_inputs(request: &EngineRequest) -> Result<(), &'static str> {
    for input in request.inputs() {
        let expected = match input.name() {
            "activation_cache" | "parameters" | "target" => admission::TENSORPACK,
            "activation_cache_report" | "diagnostic_capture_selection" => admission::PROTOCOL,
            _ => return Err("unknown cached backward input role"),
        };
        if (input.contract_id(), input.media_type()) != expected {
            return Err("cached backward input representation differs");
        }
    }
    if [
        "activation_cache",
        "activation_cache_report",
        "parameters",
        "target",
    ]
    .into_iter()
    .any(|name| !request.inputs().iter().any(|input| input.name() == name))
    {
        return Err("cached backward input absent");
    }
    Ok(())
}

fn admit_outputs(request: &EngineRequest) -> Result<(), &'static str> {
    let selected = request
        .inputs()
        .iter()
        .any(|input| input.name() == "diagnostic_capture_selection");
    let mut expected = vec![
        ("backward_output", admission::TENSORPACK),
        ("gradient_snapshot", admission::TENSORPACK),
    ];
    if selected {
        expected.push(("diagnostic_capture", admission::TENSORPACK));
    }
    admission::admit_exact_outputs(
        request,
        &expected,
        "cached backward output inventory differs",
    )
}
