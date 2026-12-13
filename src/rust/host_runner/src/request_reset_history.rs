//! Composition of authenticated request event bytes with native reset-history admission.

use super::operation_error::OperationFailure;
use crate::configuration::{AdmittedConfiguration, ParameterShapePlan};
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_optimizer::{self as optimizer, OptimizerStateAndLedger, PayloadIdentity};
use kamerton_runner_support::AuthenticatedInputs;

/// Authenticates the current request's last-reset event against the actual native lineage ledger.
pub fn authenticate(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    state: &OptimizerStateAndLedger,
    initialization: &crate::configuration::InitializationRecord,
) -> Result<(), OperationFailure> {
    let reference = request
        .inputs()
        .iter()
        .find(|value| value.name() == "last_reset_event");
    let identity = reference
        .map(|value| {
            PayloadIdentity::new(super::training_state::extent(value)?, value.sha256())
                .map_err(OperationFailure::from)
        })
        .transpose()?;
    let event = identity
        .as_ref()
        .map(|identity| {
            super::training_state::bytes(authenticated, "last_reset_event")
                .map(|bytes| (bytes, identity))
        })
        .transpose()?;
    optimizer::authenticate_reset_history(
        &ParameterShapePlan::new(configuration.model_configuration()),
        configuration
            .optimizer_configuration()
            .ok_or_else(|| OperationFailure::usage("reset requires optimizer"))?
            .optimizer_variant(),
        initialization,
        state.neuron_reset_generation_ledger(),
        event,
    )?;
    Ok(())
}
