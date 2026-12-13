//! Batched diagnostic row means through the same fixed-tree production loss owner.

use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;

use crate::graph_support::{PassStatus, empty_tensor, reduction};
use crate::host_boundary::RankTwoHostShape;
use crate::{CubeClGraphError, CubeClGraphStage};

/// Launches the per-row mean losses; their finite check is read when `status`'s pass is.
pub(crate) fn retain_row_losses(
    client: &Client,
    status: &PassStatus,
    shape: RankTwoHostShape<'_>,
    squared_difference: &TensorHandle,
) -> Result<TensorHandle, CubeClGraphError> {
    let stage = CubeClGraphStage::MeanSquaredErrorLoss;
    let batch = shape.batch_size();
    let width = shape.feature_width();
    let losses = empty_tensor(client, stage, &[batch])?;
    let row_sums = reduction::mean_rows(
        client,
        stage,
        [batch, width],
        squared_difference,
        &losses,
        "mean-squared-error loss flush",
    )?;
    status.check_finite(client, &losses, stage)?;
    // The row sums are owned until the check above is read.
    status.retain(row_sums);
    Ok(losses)
}
