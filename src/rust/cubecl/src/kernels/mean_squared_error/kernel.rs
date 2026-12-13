//! Project-owned CubeCL kernels for mean-squared-error forward and backward.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::graph_support::reduction;
use crate::graph_support::{GraphDispatchGeometry, flush};
use crate::{CubeClGraphError, CubeClGraphStage};

#[cube(launch)]
fn mse_difference_kernel(
    prediction: &Tensor<f32>,
    target: &Tensor<f32>,
    difference: &mut Tensor<f32>,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= difference.len() {
        terminate!();
    }
    difference[element_index] = prediction[element_index] - target[element_index];
}

#[cube(launch)]
fn mse_square_kernel(difference: &Tensor<f32>, squared_difference: &mut Tensor<f32>) {
    let element_index = ABSOLUTE_POS;
    if element_index >= squared_difference.len() {
        terminate!();
    }
    let value = difference[element_index];
    squared_difference[element_index] = value * value;
}

#[cube(launch)]
fn mse_local_gradient_kernel(
    difference: &Tensor<f32>,
    local_gradient: &mut Tensor<f32>,
    #[comptime] element_count: usize,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= local_gradient.len() {
        terminate!();
    }
    local_gradient[element_index] = (2.0_f32 * difference[element_index]) / element_count as f32;
}

#[cube(launch)]
fn mse_prediction_gradient_kernel(
    local_gradient: &Tensor<f32>,
    prediction_gradient: &mut Tensor<f32>,
    loss_gradient: f32,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= prediction_gradient.len() {
        terminate!();
    }
    prediction_gradient[element_index] = local_gradient[element_index] * loss_gradient;
}

pub(super) fn launch_difference(
    client: &Client,
    element_count: usize,
    prediction: &TensorHandle,
    target: &TensorHandle,
    difference: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let stage = CubeClGraphStage::MeanSquaredErrorDifference;
    let geometry = GraphDispatchGeometry::for_stage(client, stage, element_count)?;
    mse_difference_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        prediction.clone().into_arg(),
        target.clone().into_arg(),
        difference.clone().into_arg(),
    );
    flush(client, "mean-squared-error difference flush")
}

pub(super) fn launch_square(
    client: &Client,
    element_count: usize,
    difference: &TensorHandle,
    squared_difference: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let stage = CubeClGraphStage::MeanSquaredErrorSquaredDifference;
    let geometry = GraphDispatchGeometry::for_stage(client, stage, element_count)?;
    mse_square_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        difference.clone().into_arg(),
        squared_difference.clone().into_arg(),
    );
    flush(client, "mean-squared-error square flush")
}

pub(super) fn launch_loss(
    client: &Client,
    element_count: usize,
    squared_difference: &TensorHandle,
    loss: &TensorHandle,
) -> Result<TensorHandle, CubeClGraphError> {
    let stage = CubeClGraphStage::MeanSquaredErrorLoss;
    reduction::mean_rows(
        client,
        stage,
        [1, element_count],
        squared_difference,
        loss,
        "mean-squared-error loss flush",
    )
}

pub(super) fn launch_local_gradient(
    client: &Client,
    element_count: usize,
    difference: &TensorHandle,
    local_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let stage = CubeClGraphStage::MeanSquaredErrorLocalPredictionGradient;
    let geometry = GraphDispatchGeometry::for_stage(client, stage, element_count)?;
    mse_local_gradient_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        difference.clone().into_arg(),
        local_gradient.clone().into_arg(),
        element_count,
    );
    flush(client, "mean-squared-error local-gradient flush")
}

pub(super) fn launch_prediction_gradient(
    client: &Client,
    element_count: usize,
    loss_gradient: f32,
    local_gradient: &TensorHandle,
    prediction_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let stage = CubeClGraphStage::MeanSquaredErrorPredictionGradient;
    let geometry = GraphDispatchGeometry::for_stage(client, stage, element_count)?;
    mse_prediction_gradient_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        local_gradient.clone().into_arg(),
        prediction_gradient.clone().into_arg(),
        loss_gradient,
    );
    flush(client, "mean-squared-error prediction-gradient flush")
}
