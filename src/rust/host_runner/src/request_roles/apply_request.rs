//! Closed phase-isolated optimizer input/output roles; workload is lineage, never execution.

use super::RequestDispatchError;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};

/// Exact ordinary protocol role denominator.
pub const INPUTS: [&str; 8] = [
    "parameters",
    "optimizer_state",
    "optimizer_state_tensorpack",
    "neuron_reset_ledger",
    "initialization_record",
    "gradient_snapshot",
    "gradient_snapshot_report",
    "freeze_selection",
];
/// Exact ordinary protocol role denominator.
pub const OUTPUTS: [&str; 4] = [
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
];

/// Admits the complete ordinary role/configuration inventory without executing any operator.
///
/// # Errors
/// Refuses missing, foreign, or contradictory declared roles/configuration.
pub fn admit(request: &EngineRequest) -> Result<AdmittedConfiguration, RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidApplyRequest;
    let configuration =
        kamerton_configuration::admit_request_configuration(request).map_err(invalid)?;
    if configuration.optimizer_configuration().is_none()
        || configuration.workload_configuration().is_none()
    {
        return Err(invalid("optimizer and originating workload required"));
    }
    for role in INPUTS {
        if !request
            .inputs()
            .iter()
            .any(|artifact| artifact.name() == role)
        {
            return Err(invalid("mandatory apply input absent"));
        }
    }
    for artifact in request.inputs() {
        let (contract, media) =
            input_role(artifact.name()).ok_or(invalid("unknown apply input"))?;
        if artifact.contract_id() != contract || artifact.media_type() != media {
            return Err(invalid("apply input contract/media differs"));
        }
    }
    validate_outputs(request)?;
    Ok(configuration)
}

fn validate_outputs(request: &EngineRequest) -> Result<(), RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidApplyRequest;
    if request.expected_outputs().len() != OUTPUTS.len() {
        return Err(invalid("complete four-output state required"));
    }
    for artifact in request.expected_outputs() {
        if !OUTPUTS.contains(&artifact.name()) {
            return Err(invalid("unknown apply output"));
        }
        let (contract, media) = super::train_step_request::output_role(artifact.name())
            .ok_or(invalid("unknown output contract"))?;
        if artifact.contract_id() != contract || artifact.media_type() != media {
            return Err(invalid("apply output contract/media differs"));
        }
    }
    Ok(())
}

/// Returns the exact ordinary contract/media binding for this role.
pub fn input_role(role: &str) -> Option<(&'static str, &'static str)> {
    match role {
        "gradient_snapshot" => Some((
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        )),
        "gradient_snapshot_report" | "last_reset_event" => {
            Some((ENGINE_PROTOCOL_CONTRACT_ID, "application/json"))
        }
        _ if INPUTS.contains(&role) => super::train_step_request::input_role(role)
            .map(|(contract, media, _)| (contract, media)),
        _ => None,
    }
}
