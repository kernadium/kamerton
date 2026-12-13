//! rust_educational constructs only its graph owner around authenticated family host state components.

use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::operation_error::OperationFailure;
use crate::configuration::{AdmittedConfiguration, InitializationRecord};
use crate::{engine, optimizer};
use kamerton_contracts::v1::EngineRequest;
pub(in crate::runner) use kamerton_host_runner::training_state::{
    bytes, extent, initialization, reference,
};

pub(in crate::runner) struct TrainingState {
    pub(in crate::runner) engine: engine::InitializedEngine,
    pub(in crate::runner) optimizer: optimizer::OptimizerStateAndLedger,
    pub(in crate::runner) initialization: InitializationRecord,
}

impl TrainingState {
    pub(in crate::runner) fn source_configuration(&self) -> Result<&str, OperationFailure> {
        self.optimizer
            .optimizer_state()
            .source_state_configuration_sha256()
            .ok_or_else(|| OperationFailure::usage("source descriptor configuration absent"))
    }
}

pub(in crate::runner) fn load(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<TrainingState, OperationFailure> {
    let state = kamerton_host_runner::training_state::load(request, authenticated, configuration)?;
    Ok(TrainingState {
        engine: engine::InitializedEngine::from_parameter_registry(
            *configuration.model_configuration(),
            state.parameters,
        ),
        optimizer: state.optimizer,
        initialization: state.initialization,
    })
}

pub(in crate::runner) fn load_optimizer(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    engine: engine::InitializedEngine,
    initialization: InitializationRecord,
) -> Result<TrainingState, OperationFailure> {
    let optimizer = kamerton_host_runner::training_state::load_optimizer(
        request,
        authenticated,
        configuration,
        engine.parameter_registry(),
        &initialization,
    )?;
    Ok(TrainingState {
        engine,
        optimizer,
        initialization,
    })
}
