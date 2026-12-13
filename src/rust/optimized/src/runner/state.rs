//! Shared authenticated registry/state captures followed by native engine construction.

use crate::engine::{Engine, Parameters};
use kamerton_configuration::{AdmittedConfiguration, InitializationRecord};
use kamerton_contracts::v1::EngineRequest;
use kamerton_host_optimizer::OptimizerStateAndLedger;
use kamerton_host_runner::operation_error::OperationFailure;
use kamerton_runner_support::AuthenticatedInputs;

pub(super) struct TrainingState {
    pub(super) engine: Engine,
    pub(super) optimizer: OptimizerStateAndLedger,
    pub(super) initialization: InitializationRecord,
    pub(super) source_configuration: String,
}

pub(super) fn graph(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    configuration: AdmittedConfiguration,
) -> Result<Engine, OperationFailure> {
    let registry = kamerton_host_runner::parameter_state::capture(request, inputs, &configuration)?;
    construct(registry, configuration)
}

pub(super) fn training(
    request: &EngineRequest,
    inputs: &AuthenticatedInputs,
    configuration: AdmittedConfiguration,
) -> Result<TrainingState, OperationFailure> {
    let state = kamerton_host_runner::training_state::load(request, inputs, &configuration)?;
    let source_configuration = state.source_configuration()?.to_owned();
    Ok(TrainingState {
        engine: construct(state.parameters, configuration)?,
        optimizer: state.optimizer,
        initialization: state.initialization,
        source_configuration,
    })
}

/// Returns the physical-core worker count used by `rust_optimized` (`1` on `wasm32`).
pub(super) fn resolved_worker_count() -> Result<usize, OperationFailure> {
    if cfg!(target_arch = "wasm32") {
        return Ok(1);
    }
    Ok(kamerton_host_runner::worker_count::physical_core_workers()
        .map_err(OperationFailure::failed)?
        .get())
}

fn construct(
    registry: kamerton_host_parameters::ParameterRegistry,
    configuration: AdmittedConfiguration,
) -> Result<Engine, OperationFailure> {
    let parameters = Parameters::from_registry(*configuration.model_configuration(), registry)?;
    if cfg!(target_arch = "wasm32")
        && crate::engine::offered_executions()?.contains(configuration.execution_configuration())
    {
        return super::compose_engine(parameters, configuration, 1).map_err(Into::into);
    }
    // One worker per physical core this process may use: the hardware threads of one core share
    // its arithmetic units. Output bits do not depend on the count, as each output element belongs
    // to one disjoint tile that sums its contraction in ascending order.
    let workers = resolved_worker_count()?;
    super::compose_engine(parameters, configuration, workers).map_err(Into::into)
}
