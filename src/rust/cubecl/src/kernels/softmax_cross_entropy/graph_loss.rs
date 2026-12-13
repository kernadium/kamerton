//! Graph-pass softmax cross-entropy loss and logits-gradient launch.

use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;

use super::execution::{
    SoftmaxBackwardInputs, SoftmaxInputs, execute_logits_gradient, execute_probability,
    launch_loss_tensor,
};
use super::{SoftmaxDimensions, kernel};
use crate::graph_support::PassStatus;
use crate::host_boundary::RankTwoHostShape;
use crate::{CubeClGraphError, CubeClGraphStage};

pub(crate) struct SoftmaxDeferredGraphLoss {
    #[cfg(test)]
    pub(crate) probability: TensorHandle,
    pub(crate) loss_tensor: TensorHandle,
    pub(crate) logits_gradient: TensorHandle,
    pub(crate) row_losses: TensorHandle,
}

/// Launches cross-entropy loss and logits gradient while keeping the scalar loss on device;
/// every finite check enters `status` in launch order with zero mid-pass host readback.
pub(crate) fn execute_graph_loss_deferred(
    client: &Client,
    status: &PassStatus,
    shape: RankTwoHostShape<'_>,
    logits: &TensorHandle,
    class_index: &[u32],
) -> Result<SoftmaxDeferredGraphLoss, CubeClGraphError> {
    let dimensions = SoftmaxDimensions::from_shape(shape);
    let selected_logit =
        kernel::gather_selected_logit(client, status, dimensions, logits, class_index)?;
    let inputs = SoftmaxInputs {
        logits: logits.clone(),
        selected_logit,
    };
    let probability = execute_probability(client, status, dimensions, &inputs)?;
    let launched = launch_loss_tensor(client, status, dimensions, &inputs, &probability)?;
    status.retain(launched.loss_sums);
    status.check_finite(
        client,
        &launched.loss_tensor,
        CubeClGraphStage::SoftmaxCrossEntropyLoss,
    )?;
    #[cfg(test)]
    let retained_probability = probability.probability.clone();
    let backward_inputs = SoftmaxBackwardInputs::from_probability(
        client,
        dimensions,
        probability.probability,
        class_index,
    )?;
    let logits_gradient =
        execute_logits_gradient(client, status, dimensions, &backward_inputs, 1.0)?;
    Ok(SoftmaxDeferredGraphLoss {
        #[cfg(test)]
        probability: retained_probability,
        loss_tensor: launched.loss_tensor,
        logits_gradient,
        row_losses: launched.row_loss,
    })
}
