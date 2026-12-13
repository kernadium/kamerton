//! Optimizer evidence joins established graph authority; it never creates generation.
use super::{
    apply_failure, apply_inputs, artifact_authentication::AuthenticatedInputs,
    operation_failure::OperationFailure,
};
use crate::runner::diagnostic_snapshot::{OrdinaryEngineSnapshot, OrdinaryOptimizerSnapshot};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_diagnostics::ReadOnlyDiagnosticEngineSnapshot;

pub(super) fn capture(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    engine: &OrdinaryEngineSnapshot,
) -> Result<Option<OrdinaryOptimizerSnapshot>, OperationFailure> {
    if !request
        .inputs()
        .iter()
        .any(|input| input.name() == "optimizer_state")
    {
        return Ok(None);
    }
    let descriptor = apply_inputs::authenticated_input(request, authenticated, "optimizer_state")?;
    let state =
        apply_inputs::authenticated_input(request, authenticated, "optimizer_state_tensorpack")?;
    let generation = engine.parameter_generation_id();
    let captured = crate::optimizer::inspect_state(
        configuration,
        descriptor.artifact(),
        state.bytes,
        generation,
        engine.has_snapshot_authority(),
    )
    .map_err(apply_failure::load)?;
    OrdinaryOptimizerSnapshot::capture(
        configuration,
        captured,
        generation,
        descriptor.reference.sha256(),
        state.reference.sha256(),
    )
    .map(Some)
    .map_err(super::inspect_application::capture_failure)
}
