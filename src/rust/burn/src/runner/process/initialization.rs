//! Ordinary initialization authority, independent of any native runtime binding.

use kamerton_configuration::{AdmittedConfiguration, INITIALIZATION_CONTRACT_ID};
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};

#[cfg(any(feature = "cpu", feature = "rocm"))]
mod native;

pub(super) fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, &'static str> {
    let inputs = request.inputs();
    if inputs.len() != 1
        || inputs[0].name() != "initialization_input"
        || inputs[0].contract_id() != ENGINE_PROTOCOL_CONTRACT_ID
        || inputs[0].media_type() != "application/json"
    {
        return Err("init requires exactly one initialization_input JSON artifact");
    }
    let configuration = configuration(request)?;
    if configuration.workload_configuration().is_some() {
        return Err("init requires null workload_configuration");
    }
    let required = output_roles(configuration.optimizer_configuration().is_some());
    if request.expected_outputs().len() != required.len()
        || !required.iter().all(|(name, contract, media)| {
            request.expected_outputs().iter().any(|output| {
                output.name() == *name
                    && output.contract_id() == *contract
                    && output.media_type() == *media
            })
        })
    {
        return Err("init output inventory differs from the configured optimizer lineage");
    }
    Ok(configuration)
}

pub(super) fn configuration(
    request: &EngineRequest,
) -> Result<AdmittedConfiguration, &'static str> {
    kamerton_configuration::admit_request_configuration(request)
}

fn output_roles(training: bool) -> Vec<(&'static str, &'static str, &'static str)> {
    let mut roles = vec![
        (
            "initial_parameters",
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        ),
        (
            "initialization_record",
            INITIALIZATION_CONTRACT_ID,
            "application/json",
        ),
    ];
    if training {
        roles.extend([
            (
                "initial_optimizer_state_tensorpack",
                kamerton_tensorpack::CONTRACT_ID,
                kamerton_tensorpack::MEDIA_TYPE,
            ),
            (
                "initial_neuron_reset_ledger",
                "kamerton:optimizer_state:1.0",
                "application/json",
            ),
            (
                "initial_optimizer_state",
                "kamerton:optimizer_state:1.0",
                "application/json",
            ),
        ]);
    }
    roles
}

pub(super) fn execute(
    request: &EngineRequest,
    digest: &str,
    plan: &kamerton_runner_support::ArtifactPublicationPlan,
    authenticated: &kamerton_runner_support::AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<u8, u8> {
    let reference = &request.inputs()[0];
    let bytes = authenticated.bytes("initialization_input").ok_or(4_u8)?;
    let input = match kamerton_configuration::AuthenticatedInitializationInput::admit(
        bytes,
        reference.byte_count().parse().map_err(|_| 4_u8)?,
        reference.sha256(),
    ) {
        Ok(value) => value,
        Err(error) => {
            return super::outcome::reached_failure(request, digest, plan, 4, &error.to_string());
        }
    };
    #[cfg(any(feature = "cpu", feature = "rocm"))]
    {
        if let Err((code, message)) =
            super::ordinary_capability::require(configuration.execution_configuration())
        {
            return super::outcome::reached_failure(request, digest, plan, code, &message);
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            native::prepare(request, configuration, &input)
        }));
        match result {
            Ok(Ok(products)) => super::outcome::success(request, digest, plan, products),
            Ok(Err((code, message))) => {
                super::outcome::reached_failure(request, digest, plan, code, &message)
            }
            Err(_) => super::outcome::reached_failure(
                request,
                digest,
                plan,
                1,
                "Burn ROCm initialization panicked",
            ),
        }
    }
    #[cfg(not(any(feature = "cpu", feature = "rocm")))]
    {
        let _ = (configuration, input);
        super::outcome::unavailable_runtime(request, digest, plan)
    }
}
