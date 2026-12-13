//! Closed ordinary train-step role admission; deferred variants remain explicit.

use super::RequestDispatchError;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};

/// Complete immutable result of ordinary role admission.
pub struct TrainingAdmission {
    /// Exact authenticated current configuration.
    pub configuration: AdmittedConfiguration,
    /// Whether an optional diagnostic variant was selected.
    pub unactivated_variant: bool,
}

/// Exact ordinary protocol role denominator.
pub const REQUIRED_INPUTS: [&str; 8] = [
    "parameters",
    "optimizer_state",
    "optimizer_state_tensorpack",
    "neuron_reset_ledger",
    "initialization_record",
    "input",
    "target",
    "freeze_selection",
];
/// Exact ordinary protocol role denominator.
pub const REQUIRED_OUTPUTS: [&str; 7] = [
    "output",
    "backward_output",
    "gradient_snapshot",
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
];

/// Admits the complete ordinary role/configuration inventory without executing any operator.
///
/// # Errors
/// Refuses missing, foreign, or contradictory declared roles/configuration.
pub fn admit(request: &EngineRequest) -> Result<TrainingAdmission, RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidTrainingRequest;
    let configuration = configuration(request)?;
    for role in REQUIRED_INPUTS {
        if !request
            .inputs()
            .iter()
            .any(|artifact| artifact.name() == role)
        {
            return Err(invalid("mandatory training input absent"));
        }
    }
    for role in REQUIRED_OUTPUTS {
        if !request
            .expected_outputs()
            .iter()
            .any(|artifact| artifact.name() == role)
        {
            return Err(invalid("mandatory train-step output absent"));
        }
    }
    let unactivated_variant = validate_roles(request)?;
    Ok(TrainingAdmission {
        configuration,
        unactivated_variant,
    })
}

/// Admits training configuration with optimizer and workload/loss present.
///
/// # Errors
/// Refuses absent optimizer/workload/loss authority.
pub fn configuration(
    request: &EngineRequest,
) -> Result<AdmittedConfiguration, RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidTrainingRequest;
    let configuration =
        kamerton_configuration::admit_request_configuration(request).map_err(invalid)?;
    if configuration.optimizer_configuration().is_none()
        || configuration
            .workload_configuration()
            .and_then(|workload| workload.loss_identity())
            .is_none()
    {
        return Err(invalid(
            "training requires optimizer and workload/loss configuration",
        ));
    }
    Ok(configuration)
}

fn validate_roles(request: &EngineRequest) -> Result<bool, RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidTrainingRequest;
    let mut deferred = false;
    for artifact in request.inputs() {
        let (contract, media, optional) =
            input_role(artifact.name()).ok_or(invalid("unknown training input role"))?;
        if artifact.contract_id() != contract || artifact.media_type() != media {
            return Err(invalid("training input contract/media differs"));
        }
        deferred |= optional;
    }
    for artifact in request.expected_outputs() {
        let (contract, media) =
            output_role(artifact.name()).ok_or(invalid("unknown train-step output role"))?;
        if artifact.contract_id() != contract || artifact.media_type() != media {
            return Err(invalid("train-step output contract/media differs"));
        }
        deferred |= artifact.name() == "diagnostic_capture";
    }
    let selected = request
        .inputs()
        .iter()
        .any(|artifact| artifact.name() == "diagnostic_capture_selection");
    let captured = request
        .expected_outputs()
        .iter()
        .any(|artifact| artifact.name() == "diagnostic_capture");
    if selected != captured {
        return Err(invalid("diagnostic selection and output must be paired"));
    }
    Ok(deferred)
}

/// Returns the exact ordinary contract/media binding for this role.
pub fn input_role(role: &str) -> Option<(&'static str, &'static str, bool)> {
    let (contract, media, deferred) = match role {
        "parameters" | "input" | "target" | "optimizer_state_tensorpack" => (
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
            false,
        ),
        "optimizer_state" | "neuron_reset_ledger" => {
            ("kamerton:optimizer_state:1.0", "application/json", false)
        }
        "initialization_record" => (
            kamerton_configuration::INITIALIZATION_CONTRACT_ID,
            "application/json",
            false,
        ),
        "freeze_selection" => (ENGINE_PROTOCOL_CONTRACT_ID, "application/json", false),
        "parameter_state_report" | "last_reset_event" => {
            (ENGINE_PROTOCOL_CONTRACT_ID, "application/json", false)
        }
        "diagnostic_capture_selection" => (ENGINE_PROTOCOL_CONTRACT_ID, "application/json", true),
        _ => return None,
    };
    Some((contract, media, deferred))
}

/// Returns the exact ordinary contract/media binding for this role.
pub fn output_role(role: &str) -> Option<(&'static str, &'static str)> {
    match role {
        "next_optimizer_state" | "next_neuron_reset_ledger" => {
            Some(("kamerton:optimizer_state:1.0", "application/json"))
        }
        "output"
        | "backward_output"
        | "gradient_snapshot"
        | "next_parameters"
        | "next_optimizer_state_tensorpack"
        | "diagnostic_capture" => Some((
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        )),
        _ => None,
    }
}
