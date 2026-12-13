//! Project-owned CubeCL kernels for the three dense-backward gradients.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use super::DenseBackwardHostDimensions;
use crate::graph_support::{GraphDispatchGeometry, flush};
use crate::{CubeClGraphError, CubeClGraphStage};

#[cube(launch)]
fn dense_input_gradient_kernel<Compute: Float>(
    weight: &Tensor<Compute>,
    result_gradient: &Tensor<Compute>,
    input_gradient: &mut Tensor<Compute>,
    #[comptime] input_width: usize,
    #[comptime] output_width: usize,
) {
    let input_index = ABSOLUTE_POS;
    if input_index >= input_gradient.len() {
        terminate!();
    }
    let batch_index = input_index / input_width;
    let input_feature = input_index % input_width;
    let result_base = batch_index * output_width;
    let mut accumulator = 0.0_f32;
    for output_feature in 0..output_width {
        let gradient = f32::cast_from(result_gradient[result_base + output_feature]);
        let weight_value = f32::cast_from(weight[output_feature * input_width + input_feature]);
        let product = gradient * weight_value;
        accumulator += product;
    }
    input_gradient[input_index] = Compute::cast_from(accumulator);
}

#[cube(launch)]
fn dense_weight_gradient_kernel<Compute: Float>(
    input: &Tensor<Compute>,
    result_gradient: &Tensor<Compute>,
    weight_gradient: &mut Tensor<f32>,
    #[comptime] batch_size: usize,
    #[comptime] input_width: usize,
    #[comptime] output_width: usize,
) {
    let weight_index = ABSOLUTE_POS;
    if weight_index >= weight_gradient.len() {
        terminate!();
    }
    let output_feature = weight_index / input_width;
    let input_feature = weight_index % input_width;
    let mut accumulator = 0.0_f32;
    for batch_index in 0..batch_size {
        let gradient = f32::cast_from(result_gradient[batch_index * output_width + output_feature]);
        let input_value = f32::cast_from(input[batch_index * input_width + input_feature]);
        let product = gradient * input_value;
        accumulator += product;
    }
    weight_gradient[weight_index] = accumulator;
}

#[cube(launch)]
fn dense_bias_gradient_kernel<Compute: Float>(
    result_gradient: &Tensor<Compute>,
    bias_gradient: &mut Tensor<f32>,
    #[comptime] batch_size: usize,
    #[comptime] output_width: usize,
) {
    let output_feature = ABSOLUTE_POS;
    if output_feature >= bias_gradient.len() {
        terminate!();
    }
    let mut accumulator = 0.0_f32;
    for batch_index in 0..batch_size {
        let gradient = f32::cast_from(result_gradient[batch_index * output_width + output_feature]);
        accumulator += gradient;
    }
    bias_gradient[output_feature] = accumulator;
}

pub(crate) fn launch_input_gradient(
    client: &Client,
    dimensions: DenseBackwardHostDimensions,
    weight: &TensorHandle,
    result_gradient: &TensorHandle,
    input_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    launch_input_gradient_for::<f32>(client, dimensions, weight, result_gradient, input_gradient)
}

fn launch_input_gradient_for<Compute>(
    client: &Client,
    dimensions: DenseBackwardHostDimensions,
    weight: &TensorHandle,
    result_gradient: &TensorHandle,
    input_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError>
where
    Compute: Float + CubeElement,
{
    let stage = CubeClGraphStage::DenseInputGradient;
    let geometry = GraphDispatchGeometry::for_stage(client, stage, dimensions.input_count)?;
    dense_input_gradient_kernel::launch::<Compute>(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        weight.clone().into_arg(),
        result_gradient.clone().into_arg(),
        input_gradient.clone().into_arg(),
        dimensions.input[1],
        dimensions.weight[0],
    );
    flush(client, "dense input-gradient flush")
}

pub(crate) fn launch_weight_gradient(
    client: &Client,
    dimensions: DenseBackwardHostDimensions,
    input: &TensorHandle,
    result_gradient: &TensorHandle,
    weight_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    launch_weight_gradient_for::<f32>(client, dimensions, input, result_gradient, weight_gradient)
}

fn launch_weight_gradient_for<Compute>(
    client: &Client,
    dimensions: DenseBackwardHostDimensions,
    input: &TensorHandle,
    result_gradient: &TensorHandle,
    weight_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError>
where
    Compute: Float + CubeElement,
{
    let stage = CubeClGraphStage::DenseWeightGradient;
    let geometry = GraphDispatchGeometry::for_stage(client, stage, dimensions.weight_count)?;
    dense_weight_gradient_kernel::launch::<Compute>(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        input.clone().into_arg(),
        result_gradient.clone().into_arg(),
        weight_gradient.clone().into_arg(),
        dimensions.input[0],
        dimensions.input[1],
        dimensions.weight[0],
    );
    flush(client, "dense weight-gradient flush")
}

pub(crate) fn launch_bias_gradient(
    client: &Client,
    dimensions: DenseBackwardHostDimensions,
    result_gradient: &TensorHandle,
    bias_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    launch_bias_gradient_for::<f32>(client, dimensions, result_gradient, bias_gradient)
}

fn launch_bias_gradient_for<Compute>(
    client: &Client,
    dimensions: DenseBackwardHostDimensions,
    result_gradient: &TensorHandle,
    bias_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError>
where
    Compute: Float + CubeElement,
{
    let stage = CubeClGraphStage::DenseBiasGradient;
    let geometry = GraphDispatchGeometry::for_stage(client, stage, dimensions.bias_count)?;
    dense_bias_gradient_kernel::launch::<Compute>(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        result_gradient.clone().into_arg(),
        bias_gradient.clone().into_arg(),
        dimensions.input[0],
        dimensions.weight[0],
    );
    flush(client, "dense bias-gradient flush")
}
