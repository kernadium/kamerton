//! Ordered fp32 softmax-cross-entropy backward kernels.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use super::super::SoftmaxDimensions;
use crate::graph_support::{GraphDispatchGeometry, flush};
use crate::{CubeClGraphError, CubeClGraphStage};

#[cube(launch)]
fn centered_probability_kernel(
    softmax_probability: &Tensor<f32>,
    selected_indicator: &Tensor<f32>,
    centered_probability: &mut Tensor<f32>,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= centered_probability.len() {
        terminate!();
    }
    centered_probability[element_index] =
        softmax_probability[element_index] - selected_indicator[element_index];
}

#[cube(launch)]
fn mean_gradient_kernel(
    centered_probability: &Tensor<f32>,
    mean_gradient: &mut Tensor<f32>,
    #[comptime] batch_size: usize,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= mean_gradient.len() {
        terminate!();
    }
    mean_gradient[element_index] = centered_probability[element_index] / batch_size as f32;
}

#[cube(launch)]
fn logits_gradient_kernel(
    mean_gradient: &Tensor<f32>,
    logits_gradient: &mut Tensor<f32>,
    loss_gradient: f32,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= logits_gradient.len() {
        terminate!();
    }
    logits_gradient[element_index] = mean_gradient[element_index] * loss_gradient;
}

pub(in crate::softmax_cross_entropy) fn launch_centered_probability(
    client: &Client,
    dimensions: SoftmaxDimensions,
    softmax_probability: &TensorHandle,
    selected_indicator: &TensorHandle,
    centered_probability: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxCenteredProbability,
        dimensions.element_count,
    )?;
    centered_probability_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        softmax_probability.clone().into_arg(),
        selected_indicator.clone().into_arg(),
        centered_probability.clone().into_arg(),
    );
    flush(client, "softmax centered-probability flush")
}

pub(in crate::softmax_cross_entropy) fn launch_mean_gradient(
    client: &Client,
    dimensions: SoftmaxDimensions,
    centered_probability: &TensorHandle,
    mean_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxMeanGradient,
        dimensions.element_count,
    )?;
    mean_gradient_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        centered_probability.clone().into_arg(),
        mean_gradient.clone().into_arg(),
        dimensions.batch_size,
    );
    flush(client, "softmax mean-gradient flush")
}

pub(in crate::softmax_cross_entropy) fn launch_logits_gradient(
    client: &Client,
    dimensions: SoftmaxDimensions,
    mean_gradient: &TensorHandle,
    logits_gradient: &TensorHandle,
    loss_gradient: f32,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::SoftmaxLogitsGradient,
        dimensions.element_count,
    )?;
    logits_gradient_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        mean_gradient.clone().into_arg(),
        logits_gradient.clone().into_arg(),
        loss_gradient,
    );
    flush(client, "softmax logits-gradient flush")
}

fn geometry(
    client: &Client,
    stage: CubeClGraphStage,
    element_count: usize,
) -> Result<GraphDispatchGeometry, CubeClGraphError> {
    GraphDispatchGeometry::for_stage(client, stage, element_count)
}
