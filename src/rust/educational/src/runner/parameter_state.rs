//! rust_educational consumes shared historical generation authentication; native adoption stays engine-owned.

use super::artifact_authentication::AuthenticatedInputs;
use super::operation_error::OperationFailure;
use super::training::training_state::extent;
use crate::configuration::AdmittedConfiguration;
use crate::engine;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest};

#[cfg(test)]
mod when_superseded_reset_authority_is_refused_tests;
#[cfg(test)]
use kamerton_host_runner::parameter_state::reset_generation;

pub(super) fn capture(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<engine::InitializedEngine, OperationFailure> {
    let registry =
        kamerton_host_runner::parameter_state::capture(request, authenticated, configuration)?;
    Ok(engine::InitializedEngine::from_parameter_registry(
        *configuration.model_configuration(),
        registry,
    ))
}

pub(super) fn adopt(
    owner: &mut engine::InitializedEngine,
    configuration: &AdmittedConfiguration,
    payload: &[u8],
    parameters: &ArtifactReference,
    generation: &str,
    fingerprint: &str,
) -> Result<(), OperationFailure> {
    if owner.parameter_registry().parameter_fingerprint_sha256() != fingerprint {
        return Err(OperationFailure::usage(
            "snapshot fingerprint differs from actual parameters",
        ));
    }
    let identity = engine::EngineStateArtifact::new(
        extent(parameters)?,
        parameters.sha256(),
        engine::ParameterGenerationId::parse(generation).map_err(OperationFailure::io)?,
        fingerprint,
    )?;
    engine::load_state(
        owner,
        configuration.model_configuration(),
        payload,
        &identity,
    )?;
    Ok(())
}
