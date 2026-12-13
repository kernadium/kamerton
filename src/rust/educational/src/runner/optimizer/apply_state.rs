//! Load complete compatible state using the authenticated gradient generation, never a new fingerprint generation.

use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::operation_error::OperationFailure;
use super::super::training::training_state::{TrainingState, bytes, extent, reference};
use super::apply_snapshot::GradientAuthority;
use crate::configuration::AdmittedConfiguration;
use crate::engine;
use kamerton_contracts::v1::EngineRequest;

pub(in crate::runner) fn load(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    authority: &GradientAuthority,
) -> Result<TrainingState, OperationFailure> {
    let initialization = super::super::training::training_state::initialization(
        request,
        authenticated,
        configuration,
    )?;
    let parameters = reference(request, "parameters")?;
    let payload = bytes(authenticated, "parameters")?;
    let engine = engine::capture_parameters(
        configuration.model_configuration(),
        payload,
        extent(parameters)?,
        parameters.sha256(),
    )?;
    if engine.parameter_registry().parameter_fingerprint_sha256() != authority.fingerprint {
        return Err(OperationFailure::usage(
            "gradient parameter fingerprint differs from actual parameters",
        ));
    }
    let generation = engine::ParameterGenerationId::parse(&authority.generation)
        .map_err(OperationFailure::io)?;
    let engine = engine.with_authenticated_generation(generation);
    super::super::training::training_state::load_optimizer(
        request,
        authenticated,
        configuration,
        engine,
        initialization,
    )
}
