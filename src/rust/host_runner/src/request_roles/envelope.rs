//! Frozen ordinary envelope/reference laws, independent of engine execution selection.

use super::RequestDispatchError;
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest};
use kamerton_cryptography::is_lowercase_sha256_hex;
use kamerton_runner_support::{self as artifact_publication_plan, self as artifact_report_binding};
use std::collections::HashSet;

/// Admits the complete generic protocol envelope without choosing an engine route.
///
/// # Errors
/// Refuses protocol version, request-id grammar, output path or configuration representation.
pub fn validate_envelope(request: &EngineRequest) -> Result<(), RequestDispatchError> {
    if request.contract_id() != ENGINE_PROTOCOL_CONTRACT_ID {
        return Err(RequestDispatchError::UnsupportedProtocol);
    }
    if !is_request_id(request.request_id()) {
        return Err(RequestDispatchError::NoncanonicalRequestId);
    }
    if !artifact_publication_plan::is_declared_path(request.output_directory()) {
        return Err(RequestDispatchError::EmptyOutputDirectory);
    }
    if request.configuration().object_members().is_none() {
        return Err(RequestDispatchError::ConfigurationMustBeObject);
    }
    Ok(())
}

/// Admits all input reference identities and their unique canonical role names.
///
/// # Errors
/// Refuses noncanonical identities or duplicate roles.
pub fn validate_inputs(request: &EngineRequest) -> Result<(), RequestDispatchError> {
    let mut names = HashSet::with_capacity(request.inputs().len());
    for input in request.inputs() {
        if !artifact_publication_plan::is_artifact_name(input.name()) {
            return Err(RequestDispatchError::NoncanonicalInputName);
        }
        if !input_identity_is_canonical(input) {
            return Err(RequestDispatchError::NoncanonicalInputArtifact);
        }
        if !names.insert(input.name()) {
            return Err(RequestDispatchError::DuplicateInputName);
        }
    }
    Ok(())
}

fn input_identity_is_canonical(input: &kamerton_contracts::v1::ArtifactReference) -> bool {
    artifact_publication_plan::is_contract_id(input.contract_id())
        && artifact_publication_plan::is_media_type(input.media_type())
        && artifact_publication_plan::is_declared_path(input.path())
        && artifact_report_binding::parse_byte_count(input.byte_count())
            .is_some_and(|count| count > 0)
        && is_lowercase_sha256_hex(input.sha256())
}

/// Admits all output declarations and their unique canonical role names.
///
/// # Errors
/// Refuses noncanonical identities or duplicate roles.
pub fn validate_outputs(request: &EngineRequest) -> Result<(), RequestDispatchError> {
    let mut names = HashSet::with_capacity(request.expected_outputs().len());
    for output in request.expected_outputs() {
        if !output_identity_is_canonical(output) {
            return Err(RequestDispatchError::NoncanonicalOutputArtifact);
        }
        if !names.insert(output.name()) {
            return Err(RequestDispatchError::DuplicateOutputName);
        }
    }
    Ok(())
}

fn output_identity_is_canonical(output: &kamerton_contracts::v1::OutputDeclaration) -> bool {
    artifact_publication_plan::is_artifact_name(output.name())
        && artifact_publication_plan::is_contract_id(output.contract_id())
        && artifact_publication_plan::is_media_type(output.media_type())
        && artifact_publication_plan::is_declared_path(output.path())
}

fn is_request_id(value: &str) -> bool {
    let bytes = value.as_bytes();
    (1..=128).contains(&bytes.len())
        && is_lower_ascii_or_digit(bytes[0])
        && bytes[1..]
            .iter()
            .all(|byte| is_lower_ascii_or_digit(*byte) || matches!(byte, b'.' | b'_' | b'-'))
}

const fn is_lower_ascii_or_digit(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte.is_ascii_digit()
}

/// Verifies that an admitted configuration provides both optimizer and workload loss identities.
///
/// # Errors
/// Returns `missing_optimizer` when optimizer configuration is absent or `missing_workload` when
/// the workload loss identity is absent.
pub fn require_optimizer_workload_loss(
    configuration: &crate::configuration::AdmittedConfiguration,
    missing_optimizer: &'static str,
    missing_workload: &'static str,
) -> Result<(), &'static str> {
    if configuration.optimizer_configuration().is_none() {
        return Err(missing_optimizer);
    }
    if configuration
        .workload_configuration()
        .and_then(|workload| workload.loss_identity())
        .is_none()
    {
        return Err(missing_workload);
    }
    Ok(())
}

/// Admits that the request's expected outputs exactly match the declared `(role, (contract, media))` inventory.
///
/// # Errors
/// Returns `reason` if the expected output count or any `(role, contract_id, media_type)` tuple differs.
pub fn admit_exact_outputs(
    request: &EngineRequest,
    expected: &[(&str, (&str, &str))],
    reason: &'static str,
) -> Result<(), &'static str> {
    let outputs = request.expected_outputs();
    if outputs.len() != expected.len()
        || !expected.iter().all(|(role, identity)| {
            outputs.iter().any(|output| {
                output.name() == *role && (output.contract_id(), output.media_type()) == *identity
            })
        })
    {
        return Err(reason);
    }
    Ok(())
}

#[cfg(test)]
mod when_envelope_rules_are_checked_tests;
