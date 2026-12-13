//! Current reset-neurons envelope: one state join, one selection and five atomic output members.

use super::RequestDispatchError;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};

/// Exact ordinary protocol role denominator.
pub const INPUTS: [&str; 6] = [
    "parameters",
    "optimizer_state",
    "optimizer_state_tensorpack",
    "neuron_reset_ledger",
    "initialization_record",
    "reset_selection",
];
/// Exact ordinary protocol role denominator.
pub const OUTPUTS: [&str; 5] = [
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
    "neuron_reset_event",
];

/// Complete immutable result of ordinary role admission.
pub struct ResetAdmission {
    /// Exact authenticated current configuration.
    pub configuration: AdmittedConfiguration,
}

/// Admits the complete ordinary role/configuration inventory without executing any operator.
///
/// # Errors
/// Refuses missing, foreign, or contradictory declared roles/configuration.
pub fn admit(request: &EngineRequest) -> Result<ResetAdmission, RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidResetRequest;
    let configuration =
        kamerton_configuration::admit_request_configuration(request).map_err(invalid)?;
    // Reset carries no batch. This applies NAMESPACE's own workload null rule, not apply-optimizer's rule.
    if configuration.optimizer_configuration().is_none()
        || configuration.workload_configuration().is_some()
    {
        return Err(invalid(
            "reset requires optimizer configuration and has no batch",
        ));
    }
    for role in INPUTS {
        if !request.inputs().iter().any(|value| value.name() == role) {
            return Err(invalid("mandatory reset input absent"));
        }
    }
    for role in OUTPUTS {
        if !request
            .expected_outputs()
            .iter()
            .any(|value| value.name() == role)
        {
            return Err(invalid("mandatory reset output absent"));
        }
    }
    validate_roles(request)?;
    Ok(ResetAdmission { configuration })
}

fn validate_roles(request: &EngineRequest) -> Result<(), RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidResetRequest;
    for artifact in request.inputs() {
        let (contract, media) =
            input_role(artifact.name()).ok_or(invalid("unknown reset input role"))?;
        if artifact.contract_id() != contract || artifact.media_type() != media {
            return Err(invalid("reset input contract/media differs"));
        }
    }
    for artifact in request.expected_outputs() {
        let (contract, media) =
            output_role(artifact.name()).ok_or(invalid("unknown reset output role"))?;
        if artifact.contract_id() != contract || artifact.media_type() != media {
            return Err(invalid("reset output contract/media differs"));
        }
    }
    Ok(())
}

/// Returns the exact ordinary contract/media binding for this role.
pub fn input_role(role: &str) -> Option<(&'static str, &'static str)> {
    match role {
        "reset_selection" | "last_reset_event" | "parameter_state_report" => {
            Some((ENGINE_PROTOCOL_CONTRACT_ID, "application/json"))
        }
        "parameters"
        | "optimizer_state"
        | "optimizer_state_tensorpack"
        | "neuron_reset_ledger"
        | "initialization_record" => super::train_step_request::input_role(role)
            .map(|(contract, media, _)| (contract, media)),
        _ => None,
    }
}

/// Returns the exact ordinary contract/media binding for this role.
pub fn output_role(role: &str) -> Option<(&'static str, &'static str)> {
    match role {
        "neuron_reset_event" => Some((ENGINE_PROTOCOL_CONTRACT_ID, "application/json")),
        "next_parameters"
        | "next_optimizer_state"
        | "next_optimizer_state_tensorpack"
        | "next_neuron_reset_ledger" => super::train_step_request::output_role(role),
        _ => None,
    }
}
