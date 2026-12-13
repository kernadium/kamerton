//! Frozen capability/init/selftest artifact shapes; engine offerings remain local.

use super::RequestDispatchError;
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};

/// Admits the frozen empty ordinary selftest request.
///
/// # Errors
/// Refuses any supplied configuration or artifact role.
pub fn validate_selftest(
    request: &EngineRequest,
    configuration_is_empty: bool,
) -> Result<(), RequestDispatchError> {
    if configuration_is_empty
        && request.inputs().is_empty()
        && request.expected_outputs().is_empty()
    {
        Ok(())
    } else {
        Err(RequestDispatchError::InvalidSelftestRequest)
    }
}

/// Admits the exact ordinary initialization input and complete optional optimizer outputs.
///
/// # Errors
/// Refuses a batch, missing/extra roles, or foreign contract/media declarations.
pub fn validate_initialize(
    request: &EngineRequest,
    configuration_is_empty: bool,
) -> Result<(), RequestDispatchError> {
    let inputs = request.inputs();
    if configuration_is_empty
        || inputs.len() != 1
        || !input_shape(
            &inputs[0],
            "initialization_input",
            ENGINE_PROTOCOL_CONTRACT_ID,
        )
    {
        return Err(RequestDispatchError::InvalidInitializeRequest);
    }
    let configuration = kamerton_configuration::admit_request_configuration(request)
        .map_err(|_| RequestDispatchError::InvalidInitializeRequest)?;
    let mut required = vec![
        (
            "initial_parameters",
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        ),
        (
            "initialization_record",
            kamerton_configuration::INITIALIZATION_CONTRACT_ID,
            "application/json",
        ),
    ];
    if configuration.optimizer_configuration().is_some() {
        required.extend([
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
    let outputs = request.expected_outputs();
    if configuration.workload_configuration().is_some()
        || outputs.len() != required.len()
        || !required.iter().all(|(name, contract, media)| {
            outputs
                .iter()
                .any(|output| output_shape(output, name, contract, media))
        })
    {
        return Err(RequestDispatchError::InvalidInitializeRequest);
    }
    Ok(())
}

fn input_shape(
    input: &kamerton_contracts::v1::ArtifactReference,
    name: &str,
    contract_id: &str,
) -> bool {
    input.name() == name
        && input.contract_id() == contract_id
        && input.media_type() == "application/json"
}

fn output_shape(
    output: &kamerton_contracts::v1::OutputDeclaration,
    name: &str,
    contract_id: &str,
    media_type: &str,
) -> bool {
    output.name() == name
        && output.contract_id() == contract_id
        && output.media_type() == media_type
}

/// Admits the exact empty-input one-evidence-output capability request.
///
/// # Errors
/// Refuses any configuration/input or a foreign/missing/extra evidence declaration.
pub fn validate_capabilities(
    request: &EngineRequest,
    configuration_is_empty: bool,
) -> Result<(), RequestDispatchError> {
    let outputs = request.expected_outputs();
    if configuration_is_empty
        && request.inputs().is_empty()
        && outputs.len() == 1
        && outputs[0].name() == "capability_evidence"
        && outputs[0].contract_id() == ENGINE_PROTOCOL_CONTRACT_ID
        && outputs[0].media_type() == "application/json"
    {
        Ok(())
    } else {
        Err(RequestDispatchError::InvalidCapabilitiesRequest)
    }
}
