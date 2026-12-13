//! Portable composition: architecture-selected lanes with the owned worker pool.

use crate::backend_adapter::PortableOutputLanes;
use crate::engine::{Engine, EngineError, Parameters, offered_executions};
use crate::kernels::MatrixProductExecution;
use kamerton_configuration::AdmittedConfiguration;
use std::sync::Arc;

/// Shipping work threshold per worker passed by `compose_engine` to `portable_execution`.
pub const DEFAULT_MINIMUM_WORK_PER_WORKER: usize = crate::engine::MINIMUM_WORK_PER_WORKER;

/// Composes the portable kernel with its owned scheduler. One-worker hosts stay thread-free;
/// otherwise the existing partition plan runs small jobs inline and large jobs on the pool.
/// Splitting whole output rows changes no output's ascending contraction order.
///
/// # Errors
/// Refuses invalid geometry or failure to start all owned workers.
pub fn portable_execution(
    workers: usize,
    minimum_work_per_worker: usize,
) -> Result<MatrixProductExecution, EngineError> {
    if workers == 0 || minimum_work_per_worker == 0 {
        return Err(crate::kernels::KernelError::InvalidExecution.into());
    }
    let mut execution = if workers == 1 {
        MatrixProductExecution {
            workers,
            minimum_work_per_worker,
            executor: None,
            output_lanes: None,
            completed_products: None,
        }
    } else {
        super::persistent_execution(workers, minimum_work_per_worker)?
    };
    execution.output_lanes = Some(Arc::new(PortableOutputLanes::new()));
    Ok(execution)
}

/// Resolves the exact supplied source configuration without defaults or substitution.
/// Unregistered configurations refuse rather than selecting the portable route implicitly.
///
/// # Errors
/// Refuses foreign execution identity or existing engine/construction failures.
pub fn compose_engine(
    parameters: Parameters,
    configuration: AdmittedConfiguration,
    workers: usize,
) -> Result<Engine, EngineError> {
    if !offered_executions()?.contains(configuration.execution_configuration()) {
        return Err(EngineError::Execution);
    }
    let execution = portable_execution(workers, crate::engine::MINIMUM_WORK_PER_WORKER)?;
    Engine::new_with_execution(parameters, configuration, execution)
}

#[cfg(test)]
mod when_portable_lanes_share_the_pool_tests;
