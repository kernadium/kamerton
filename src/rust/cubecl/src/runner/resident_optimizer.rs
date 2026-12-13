//! Runner binding of concrete optimizer ports and complete engine candidate owners.

#[cfg(test)]
mod failure_control_port;
mod reset;
mod reset_fingerprint;
mod step;
#[cfg(test)]
mod when_early_adoption_is_refused_tests;
use cubecl::std::tensor::TensorHandle;
use kamerton_configuration::ParameterShapeDescriptor;

use crate::backend_adapter::CubeClOptimizerAllocation;
use crate::engine::CubeClParameterRegistryEntry;
use crate::optimizer::{OptimizerState, OptimizerStepError};

pub use reset::{CubeClOptimizerResetCandidate, reset_state};
pub use step::{CubeClOptimizerStepCandidate, apply_step};

/// Complete optimizer-owned rust_cubecl state using its selected adapter's raw allocations.
pub type CubeClOptimizerState = OptimizerState<CubeClOptimizerAllocation>;

fn collect_buffers<'input, Buffer: 'input>(
    values: impl ExactSizeIterator<Item = &'input Buffer>,
) -> Result<Vec<&'input Buffer>, OptimizerStepError> {
    let mut buffers = Vec::new();
    buffers
        .try_reserve_exact(values.len())
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    buffers.extend(values);
    Ok(buffers)
}

fn collect_entries(
    values: Vec<(ParameterShapeDescriptor, TensorHandle)>,
) -> Result<Vec<CubeClParameterRegistryEntry>, OptimizerStepError> {
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(values.len())
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    entries.extend(
        values
            .into_iter()
            .map(|(descriptor, buffer)| CubeClParameterRegistryEntry::new(descriptor, buffer)),
    );
    Ok(entries)
}
