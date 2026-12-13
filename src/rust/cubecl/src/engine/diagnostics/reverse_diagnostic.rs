//! Opt-in ownership of the actual production reverse buffers, without readback.

use super::CubeClGraphBackwardError;
use super::forward_state::ResidentTensor;

pub(super) struct ReverseDiagnosticState {
    pub(super) neurons: Vec<Option<ResidentTensor>>,
    pub(super) layers: Vec<Option<ResidentTensor>>,
    pub(super) output_gradient: Option<ResidentTensor>,
    pub(super) per_sample_losses: Option<ResidentTensor>,
}

impl ReverseDiagnosticState {
    pub(super) fn new(block_count: usize) -> Result<Self, CubeClGraphBackwardError> {
        let layer_count = block_count
            .checked_add(1)
            .ok_or(CubeClGraphBackwardError::AllocationFailed)?;
        Ok(Self {
            neurons: slots(block_count)?,
            layers: slots(layer_count)?,
            output_gradient: None,
            per_sample_losses: None,
        })
    }
}

fn slots(count: usize) -> Result<Vec<Option<ResidentTensor>>, CubeClGraphBackwardError> {
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(count)
        .map_err(|_| CubeClGraphBackwardError::AllocationFailed)?;
    slots.resize_with(count, || None);
    Ok(slots)
}

pub(super) fn retain(tensor: &ResidentTensor) -> ResidentTensor {
    ResidentTensor::new(
        tensor.shape().clone(),
        tensor.tensor().clone(),
        tensor.storage_data_type(),
    )
}
