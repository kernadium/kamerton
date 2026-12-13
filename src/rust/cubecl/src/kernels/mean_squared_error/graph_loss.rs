//! Graph-pass mean-squared-error loss and prediction-gradient launch.

use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;

use super::{MseInputs, execute_prediction_gradient, launch_loss_tensor};
use crate::graph_support::PassStatus;
use crate::host_boundary::HostTensorShape;
use crate::{CubeClGraphError, CubeClGraphStage};

pub(crate) struct MeanSquaredErrorDeferredGraphLoss {
    pub(crate) loss_tensor: TensorHandle,
    pub(crate) prediction_gradient: TensorHandle,
    pub(crate) squared_difference: TensorHandle,
}

/// Launches the MSE loss and prediction gradient while keeping the scalar loss on device;
/// every finite check enters `status` in launch order with zero mid-pass host readback.
pub(crate) fn execute_graph_loss_deferred(
    client: &Client,
    status: &PassStatus,
    shape: HostTensorShape<'_>,
    prediction: &TensorHandle,
    target: &TensorHandle,
) -> Result<MeanSquaredErrorDeferredGraphLoss, CubeClGraphError> {
    let inputs = MseInputs {
        prediction: prediction.clone(),
        target: target.clone(),
    };
    let launched = launch_loss_tensor(client, status, shape, &inputs)?;
    status.retain(launched.loss_sums);
    status.check_finite(
        client,
        &launched.loss_tensor,
        CubeClGraphStage::MeanSquaredErrorLoss,
    )?;
    let prediction_gradient =
        execute_prediction_gradient(client, status, shape, &launched.difference, 1.0)?;
    status.check_finite(
        client,
        &prediction_gradient,
        CubeClGraphStage::MeanSquaredErrorPredictionGradient,
    )?;
    Ok(MeanSquaredErrorDeferredGraphLoss {
        loss_tensor: launched.loss_tensor,
        prediction_gradient,
        squared_difference: launched.squared_difference,
    })
}
