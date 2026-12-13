//! Ordinary explicit scheduler composition; no configuration registration or ISA admission.

use crate::backend_adapter::PersistentWorkerPool;
use crate::kernels::{KernelError, MatrixProductExecution};
use std::sync::Arc;

/// Composes one reusable pool with explicit existing output-partition geometry.
/// This does not attest SIMD, select an execution identity or qualify a numerical route.
///
/// # Errors
/// Refuses zero geometry, allocation or failure to start and own the requested workers.
pub fn persistent_execution(
    workers: usize,
    minimum_work_per_worker: usize,
) -> Result<MatrixProductExecution, KernelError> {
    if minimum_work_per_worker == 0 {
        return Err(KernelError::InvalidExecution);
    }
    Ok(MatrixProductExecution {
        workers,
        minimum_work_per_worker,
        executor: Some(Arc::new(PersistentWorkerPool::new(workers)?)),
        output_lanes: None,
        completed_products: None,
    })
}
