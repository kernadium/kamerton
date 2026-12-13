//! Adopt historical parameter authority without confusing generation and current byte fingerprint.

use super::operation_error::OperationFailure;
use super::producer_report::{artifacts, find};
use super::report_value::{array, closed, digest, field, text};
use super::training_state::{bytes, extent, reference};
use crate::configuration::{AdmittedConfiguration, ParameterShapePlan};
use kamerton_contracts::v1::{
    ArtifactReference, EngineRequest, ProtocolJsonValue, canonicalize_protocol_json,
};
use kamerton_host_optimizer as optimizer;
use kamerton_host_parameters as engine;
use kamerton_runner_support::AuthenticatedInputs;

/// Captures exact canonical masters and optionally authenticates their historical producer generation.
pub fn capture(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<engine::ParameterRegistry, OperationFailure> {
    let parameters = reference(request, "parameters")?;
    let payload = bytes(authenticated, "parameters")?;
    let owner = engine::capture_parameter_state(
        configuration.model_configuration(),
        payload,
        extent(parameters)?,
        parameters.sha256(),
    )?;
    if !request
        .inputs()
        .iter()
        .any(|input| input.name() == "parameter_state_report")
    {
        return Ok(owner);
    }
    let generation = generation(request, authenticated, configuration)?;
    Ok(owner.with_generation(
        engine::ParameterGenerationId::parse(&generation).map_err(OperationFailure::io)?,
    ))
}

fn generation(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<String, OperationFailure> {
    let payload = bytes(authenticated, "parameter_state_report")?;
    let report = kamerton_contracts::v1::parse_json(payload).map_err(OperationFailure::io)?;
    if canonicalize_protocol_json(&report).map_err(OperationFailure::io)? != payload {
        return Err(OperationFailure::io(
            "parameter producer report is not canonical",
        ));
    }
    // A historical state producer need not have this graph request's configuration or execution.
    super::producer_report::report_envelope(&report, None)?;
    let verb = text(field(&report, "verb")?)?;
    if !["apply-optimizer", "train-step", "train", "reset-neurons"].contains(&verb) {
        return Err(OperationFailure::usage(
            "parameter state producer verb is not allowed",
        ));
    }
    let inputs = artifacts(field(&report, "inputs")?)?;
    let outputs = artifacts(field(&report, "outputs")?)?;
    let state_consumer = require_produced_content(request, &outputs)?;
    let provenance = field(&report, "provenance")?;
    closed(
        provenance,
        &[
            "snapshots",
            "train_steps",
            "selftest",
            "update_evidence",
            "source_state_configuration_sha256",
        ],
    )?;
    array(field(provenance, "snapshots")?)?;
    if field(provenance, "selftest")? != &ProtocolJsonValue::Null {
        return Err(OperationFailure::io(
            "state producer carries selftest evidence",
        ));
    }
    digest(field(provenance, "source_state_configuration_sha256")?)?;
    let reset = request
        .inputs()
        .iter()
        .any(|input| input.name() == "last_reset_event");
    if (verb == "reset-neurons" && !reset)
        || (!state_consumer && reset != (verb == "reset-neurons"))
    {
        return Err(OperationFailure::usage(
            "graph reset event and reset producer must be paired",
        ));
    }
    if verb == "reset-neurons" {
        return reset_generation(request, authenticated, configuration, provenance, &outputs);
    }
    super::producer_report::validate_update(provenance, verb, &inputs, &outputs)?;
    Ok(digest(field(
        field(field(provenance, "update_evidence")?, "after")?,
        "parameter_generation_id",
    )?)?
    .to_owned())
}

fn require_produced_content(
    request: &EngineRequest,
    outputs: &[ArtifactReference],
) -> Result<bool, OperationFailure> {
    require_produced_artifact_content(
        reference(request, "parameters")?,
        find(outputs, "next_parameters")?,
    )?;
    let state_consumer = matches!(request.verb(), "train-step" | "train" | "reset-neurons");
    if state_consumer {
        for role in [
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
        ] {
            require_produced_artifact_content(
                reference(request, role)?,
                find(outputs, &format!("next_{role}"))?,
            )?;
        }
    }
    Ok(state_consumer)
}

fn require_produced_artifact_content(
    actual: &ArtifactReference,
    produced: &ArtifactReference,
) -> Result<(), OperationFailure> {
    if !super::report_value::same_payload(actual, produced) {
        return Err(OperationFailure::usage(
            "artifact content differs from authenticated producer output",
        ));
    }
    Ok(())
}

/// Requires a current authenticated reset event and exact produced post-ledger content join.
pub fn reset_generation(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    provenance: &ProtocolJsonValue,
    outputs: &[ArtifactReference],
) -> Result<String, OperationFailure> {
    if field(provenance, "update_evidence")? != &ProtocolJsonValue::Null
        || !array(field(provenance, "train_steps")?)?.is_empty()
        || !array(field(provenance, "snapshots")?)?.is_empty()
    {
        return Err(OperationFailure::io(
            "reset producer carries foreign evidence",
        ));
    }
    let supplied = reference(request, "last_reset_event")?;
    require_produced_artifact_content(supplied, find(outputs, "neuron_reset_event")?)?;
    let identity = optimizer::PayloadIdentity::new(extent(supplied)?, supplied.sha256())?;
    let event = optimizer::decode_reset_event(
        &ParameterShapePlan::new(configuration.model_configuration()),
        bytes(authenticated, "last_reset_event")?,
        &identity,
    )?;
    if event.post_generation_ledger_sha256() != find(outputs, "next_neuron_reset_ledger")?.sha256()
    {
        return Err(OperationFailure::usage(
            "reset producer post-ledger identity differs",
        ));
    }
    Ok(event.post_parameter_generation_id().to_owned())
}
