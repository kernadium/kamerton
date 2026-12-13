//! Closed ordinary graph-only backward admission; no cache or later-state authority is inferred.

use super::RequestDispatchError;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};

/// Complete immutable result of ordinary role admission.
pub struct BackwardAdmission {
    /// Exact authenticated current configuration.
    pub configuration: AdmittedConfiguration,
    /// Whether an optional diagnostic variant was selected.
    pub unactivated_variant: bool,
}

/// Admits the complete ordinary role/configuration inventory without executing any operator.
///
/// # Errors
/// Refuses missing, foreign, or contradictory declared roles/configuration.
pub fn admit(request: &EngineRequest) -> Result<BackwardAdmission, RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidBackwardRequest;
    let configuration =
        kamerton_configuration::admit_request_configuration(request).map_err(invalid)?;
    if configuration
        .workload_configuration()
        .and_then(|workload| workload.loss_identity())
        .is_none()
    {
        return Err(invalid("backward requires a nonnull workload and loss"));
    }
    inputs(request)?;
    outputs(request)?;
    let selection = request
        .inputs()
        .iter()
        .any(|input| input.name() == "diagnostic_capture_selection");
    let diagnostic = request
        .expected_outputs()
        .iter()
        .any(|output| output.name() == "diagnostic_capture");
    if selection != diagnostic {
        return Err(invalid("diagnostic selection and output must be paired"));
    }
    Ok(BackwardAdmission {
        configuration,
        unactivated_variant: selection,
    })
}

/// Admits a `dump-activations` request: null workload, exact cache/report inputs, and one cache output.
///
/// # Errors
/// Refuses nonnull workload or any missing, foreign, or misformatted input/output role.
pub fn admit_dump_activations(
    request: &EngineRequest,
) -> Result<AdmittedConfiguration, RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidBackwardRequest;
    let configuration =
        kamerton_configuration::admit_request_configuration(request).map_err(invalid)?;
    if configuration.workload_configuration().is_some()
        || request.inputs().len() != 2
        || request.expected_outputs().len() != 1
    {
        return Err(invalid(
            "dump requires a null workload, cache/report inputs and one cache output",
        ));
    }
    let expected = [
        (
            "activation_cache",
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        ),
        (
            "activation_cache_report",
            ENGINE_PROTOCOL_CONTRACT_ID,
            "application/json",
        ),
    ];
    if expected.iter().any(|(name, contract, media)| {
        !request.inputs().iter().any(|input| {
            input.name() == *name
                && input.contract_id() == *contract
                && input.media_type() == *media
        })
    }) {
        return Err(invalid("dump input role or format differs"));
    }
    let output = &request.expected_outputs()[0];
    if output.name() != "activation_cache"
        || output.contract_id() != kamerton_tensorpack::CONTRACT_ID
        || output.media_type() != kamerton_tensorpack::MEDIA_TYPE
    {
        return Err(invalid("dump output role or format differs"));
    }
    Ok(configuration)
}

fn inputs(request: &EngineRequest) -> Result<(), RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidBackwardRequest;
    for artifact in request.inputs() {
        let (contract, media) = if request.verb() == "backward-from-cache" {
            cached_contract(artifact.name())?
        } else {
            input_contract(artifact.name())?
        };
        if artifact.contract_id() != contract || artifact.media_type() != media {
            return Err(invalid("backward input contract or media type differs"));
        }
    }
    let present = |role| request.inputs().iter().any(|input| input.name() == role);
    let required: &[&str] = if request.verb() == "backward-from-cache" {
        &[
            "parameters",
            "activation_cache",
            "activation_cache_report",
            "target",
        ]
    } else {
        &["parameters", "input", "target"]
    };
    for role in required {
        if !present(*role) {
            return Err(invalid("mandatory backward input absent"));
        }
    }
    if !super::forward_request::parameter_authority_complete(present) {
        return Err(invalid("backward reset event requires its producer report"));
    }
    Ok(())
}

fn cached_contract(role: &str) -> Result<(&'static str, &'static str), RequestDispatchError> {
    match role {
        "parameters" | "activation_cache" | "target" => Ok((
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        )),
        "activation_cache_report" | "diagnostic_capture_selection" => {
            Ok((ENGINE_PROTOCOL_CONTRACT_ID, "application/json"))
        }
        _ => Err(RequestDispatchError::InvalidBackwardRequest(
            "unknown cached backward input role",
        )),
    }
}

fn input_contract(role: &str) -> Result<(&'static str, &'static str), RequestDispatchError> {
    match role {
        "parameters" | "input" | "target" => Ok((
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        )),
        "parameter_state_report" | "last_reset_event" | "diagnostic_capture_selection" => {
            Ok((ENGINE_PROTOCOL_CONTRACT_ID, "application/json"))
        }
        _ => Err(RequestDispatchError::InvalidBackwardRequest(
            "unknown backward input role",
        )),
    }
}

fn outputs(request: &EngineRequest) -> Result<(), RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidBackwardRequest;
    for artifact in request.expected_outputs() {
        if !matches!(
            artifact.name(),
            "backward_output" | "gradient_snapshot" | "diagnostic_capture"
        ) {
            return Err(invalid("unknown backward output role"));
        }
        if artifact.contract_id() != kamerton_tensorpack::CONTRACT_ID
            || artifact.media_type() != kamerton_tensorpack::MEDIA_TYPE
        {
            return Err(invalid("backward output contract or media type differs"));
        }
    }
    for role in ["backward_output", "gradient_snapshot"] {
        if !request
            .expected_outputs()
            .iter()
            .any(|artifact| artifact.name() == role)
        {
            return Err(invalid("mandatory backward output absent"));
        }
    }
    Ok(())
}
