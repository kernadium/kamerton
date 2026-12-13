//! Project-owned manual CubeCL kernels for RMSNorm forward and backward.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::graph_support::{GraphDispatchGeometry, flush};
use crate::host_boundary::RankTwoHostShape;
use crate::{CubeClGraphError, CubeClGraphStage};

#[path = "reduction.rs"]
mod reduction;
pub(crate) use reduction::{launch_projection, launch_scale_gradient, launch_statistics};

pub(crate) struct RmsBackwardInputs<'storage> {
    residual_stream: &'storage TensorHandle,
    normalization_scale: &'storage TensorHandle,
    result_gradient: &'storage TensorHandle,
    inverse_root_mean_square: &'storage TensorHandle,
}

impl<'storage> RmsBackwardInputs<'storage> {
    pub(crate) const fn new(
        residual_stream: &'storage TensorHandle,
        normalization_scale: &'storage TensorHandle,
        result_gradient: &'storage TensorHandle,
        inverse_root_mean_square: &'storage TensorHandle,
    ) -> Self {
        Self {
            residual_stream,
            normalization_scale,
            result_gradient,
            inverse_root_mean_square,
        }
    }
}

#[cube(launch)]
fn rms_normalize_kernel<Compute: Float>(
    residual_stream: &Tensor<Compute>,
    normalization_scale: &Tensor<Compute>,
    inverse_root_mean_square: &Tensor<f32>,
    normalized: &mut Tensor<Compute>,
    #[comptime] feature_width: usize,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= normalized.len() {
        terminate!();
    }
    let batch_index = element_index / feature_width;
    let feature_index = element_index % feature_width;
    let residual = f32::cast_from(residual_stream[element_index]);
    let scale = f32::cast_from(normalization_scale[feature_index]);
    // Original spec §4: normalized = (residual * inverse_rms) * scale, then one storage cast.
    normalized[element_index] =
        Compute::cast_from((residual * inverse_root_mean_square[batch_index]) * scale);
}

#[cube(launch)]
fn rms_inverse_cubed_kernel(
    inverse_root_mean_square: &Tensor<f32>,
    inverse_root_mean_square_cubed: &mut Tensor<f32>,
) {
    let batch_index = ABSOLUTE_POS;
    if batch_index >= inverse_root_mean_square_cubed.len() {
        terminate!();
    }
    let inverse = inverse_root_mean_square[batch_index];
    // Preserve the declared association of inverse_rms^3 for the residual-gradient correction.
    inverse_root_mean_square_cubed[batch_index] = (inverse * inverse) * inverse;
}

#[cube(launch)]
fn rms_residual_gradient_kernel<Compute: Float>(
    residual_stream: &Tensor<Compute>,
    normalization_scale: &Tensor<Compute>,
    result_gradient: &Tensor<Compute>,
    inverse_root_mean_square: &Tensor<f32>,
    projection: &Tensor<f32>,
    inverse_root_mean_square_cubed: &Tensor<f32>,
    residual_stream_gradient: &mut Tensor<Compute>,
    #[comptime] feature_width: usize,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= residual_stream_gradient.len() {
        terminate!();
    }
    let batch_index = element_index / feature_width;
    let feature_index = element_index % feature_width;
    let result_gradient = f32::cast_from(result_gradient[element_index]);
    let scale = f32::cast_from(normalization_scale[feature_index]);
    let residual = f32::cast_from(residual_stream[element_index]);
    let scaled_gradient = result_gradient * scale;
    // Original spec §4 reverse: d_residual = d_normalized * scale * inverse_rms
    // - residual * inverse_rms^3 * projection; parentheses below retain actual evaluation order.
    let projected_residual =
        (residual * inverse_root_mean_square_cubed[batch_index]) * projection[batch_index];
    residual_stream_gradient[element_index] = Compute::cast_from(
        (scaled_gradient * inverse_root_mean_square[batch_index]) - projected_residual,
    );
}

pub(crate) fn launch_normalize<Compute>(
    client: &Client,
    element_count: usize,
    feature_width: usize,
    residual_stream: &TensorHandle,
    normalization_scale: &TensorHandle,
    inverse_root_mean_square: &TensorHandle,
    normalized: &TensorHandle,
) -> Result<(), CubeClGraphError>
where
    Compute: Float + CubeElement,
{
    let geometry = geometry(client, CubeClGraphStage::RmsNormalized, element_count)?;
    rms_normalize_kernel::launch::<Compute>(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        residual_stream.clone().into_arg(),
        normalization_scale.clone().into_arg(),
        inverse_root_mean_square.clone().into_arg(),
        normalized.clone().into_arg(),
        feature_width,
    );
    flush(client, "RMSNorm normalize flush")
}

pub(crate) fn launch_inverse_cubed(
    client: &Client,
    batch_size: usize,
    inverse: &TensorHandle,
    inverse_cubed: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let stage = CubeClGraphStage::RmsInverseRootMeanSquareCubed;
    let geometry = geometry(client, stage, batch_size)?;
    rms_inverse_cubed_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        inverse.clone().into_arg(),
        inverse_cubed.clone().into_arg(),
    );
    flush(client, "RMSNorm inverse-cubed flush")
}

pub(crate) fn launch_residual_gradient<Compute>(
    client: &Client,
    shape: RankTwoHostShape<'_>,
    inputs: &RmsBackwardInputs<'_>,
    projection: &TensorHandle,
    inverse_cubed: &TensorHandle,
    gradient: &TensorHandle,
) -> Result<(), CubeClGraphError>
where
    Compute: Float + CubeElement,
{
    let stage = CubeClGraphStage::RmsResidualStreamGradient;
    let geometry = geometry(client, stage, shape.element_count())?;
    rms_residual_gradient_kernel::launch::<Compute>(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        inputs.residual_stream.clone().into_arg(),
        inputs.normalization_scale.clone().into_arg(),
        inputs.result_gradient.clone().into_arg(),
        inputs.inverse_root_mean_square.clone().into_arg(),
        projection.clone().into_arg(),
        inverse_cubed.clone().into_arg(),
        gradient.clone().into_arg(),
        shape.feature_width(),
    );
    flush(client, "RMSNorm residual-gradient flush")
}

fn geometry(
    client: &Client,
    stage: CubeClGraphStage,
    element_count: usize,
) -> Result<GraphDispatchGeometry, CubeClGraphError> {
    GraphDispatchGeometry::for_stage(client, stage, element_count)
}
