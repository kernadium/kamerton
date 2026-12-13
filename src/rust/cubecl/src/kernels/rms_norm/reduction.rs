//! Explicit RMS fp32 terms and the shared fixed-tree sums, without changing declared stores.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use super::{RmsBackwardInputs, geometry};
use crate::graph_support::{empty_tensor, flush, reduction};
use crate::host_boundary::RankTwoHostShape;
use crate::{CubeClGraphError, CubeClGraphStage};

#[cube(launch)]
fn square_terms_kernel<Compute: Float>(residual_stream: &Tensor<Compute>, terms: &mut Tensor<f32>) {
    let index = ABSOLUTE_POS;
    if index >= terms.len() {
        terminate!();
    }
    let residual = f32::cast_from(residual_stream[index]);
    terms[index] = residual * residual;
}

#[cube(launch)]
fn statistics_from_sum_kernel(
    square_sum: &Tensor<f32>,
    mean_square: &mut Tensor<f32>,
    root_argument: &mut Tensor<f32>,
    inverse_root_mean_square: &mut Tensor<f32>,
    rms_epsilon: f32,
    #[comptime] feature_width: usize,
) {
    let row = ABSOLUTE_POS;
    if row >= mean_square.len() {
        terminate!();
    }
    let mean = square_sum[row] / feature_width as f32;
    let root_value = mean + rms_epsilon;
    // These declared statistics are stored once in binary32, also for BF16 activations.
    mean_square[row] = mean;
    root_argument[row] = root_value;
    inverse_root_mean_square[row] = 1.0_f32 / root_value.sqrt();
}

#[cube(launch)]
fn projection_terms_kernel<Compute: Float>(
    residual_stream: &Tensor<Compute>,
    normalization_scale: &Tensor<Compute>,
    result_gradient: &Tensor<Compute>,
    terms: &mut Tensor<f32>,
    #[comptime] feature_width: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= terms.len() {
        terminate!();
    }
    let gradient = f32::cast_from(result_gradient[index]);
    let scale = f32::cast_from(normalization_scale[index % feature_width]);
    let residual = f32::cast_from(residual_stream[index]);
    let scaled_gradient = gradient * scale;
    terms[index] = scaled_gradient * residual;
}

#[cube(launch)]
fn scale_terms_kernel<Compute: Float>(
    residual_stream: &Tensor<Compute>,
    result_gradient: &Tensor<Compute>,
    inverse_root_mean_square: &Tensor<f32>,
    terms: &mut Tensor<f32>,
    #[comptime] feature_width: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= terms.len() {
        terminate!();
    }
    let gradient = f32::cast_from(result_gradient[index]);
    let residual = f32::cast_from(residual_stream[index]);
    terms[index] = (gradient * residual) * inverse_root_mean_square[index / feature_width];
}

/// Returns (square terms, row sums), owned until all three original statistics checks complete.
pub(crate) fn launch_statistics<Compute>(
    client: &Client,
    shape: RankTwoHostShape<'_>,
    rms_epsilon: f32,
    residual_stream: &TensorHandle,
    mean_square: &TensorHandle,
    root_argument: &TensorHandle,
    inverse_root_mean_square: &TensorHandle,
) -> Result<(TensorHandle, TensorHandle), CubeClGraphError>
where
    Compute: Float + CubeElement,
{
    let stage = CubeClGraphStage::RmsMeanSquare;
    let terms = empty_tensor(client, stage, &shape.matrix_dimensions())?;
    let sums = empty_tensor(client, stage, &[shape.batch_size()])?;
    let term_geometry = geometry(client, stage, shape.element_count())?;
    square_terms_kernel::launch::<Compute>(
        client,
        term_geometry.cube_count(),
        term_geometry.cube_dimension(),
        residual_stream.clone().into_arg(),
        terms.clone().into_arg(),
    );
    reduction::sum_rows(client, stage, shape.matrix_dimensions(), &terms, &sums)?;
    let row_geometry = geometry(client, stage, shape.batch_size())?;
    statistics_from_sum_kernel::launch(
        client,
        row_geometry.cube_count(),
        row_geometry.cube_dimension(),
        sums.clone().into_arg(),
        mean_square.clone().into_arg(),
        root_argument.clone().into_arg(),
        inverse_root_mean_square.clone().into_arg(),
        rms_epsilon,
        shape.feature_width(),
    );
    flush(client, "RMSNorm statistics flush")?;
    Ok((terms, sums))
}

/// Returns (projection terms, row sums), owned until the original projection check completes.
pub(crate) fn launch_projection<Compute>(
    client: &Client,
    shape: RankTwoHostShape<'_>,
    inputs: &RmsBackwardInputs<'_>,
    projection: &TensorHandle,
) -> Result<(TensorHandle, TensorHandle), CubeClGraphError>
where
    Compute: Float + CubeElement,
{
    let stage = CubeClGraphStage::RmsNormalizedGradientProjection;
    let terms = empty_tensor(client, stage, &shape.matrix_dimensions())?;
    let term_geometry = geometry(client, stage, shape.element_count())?;
    projection_terms_kernel::launch::<Compute>(
        client,
        term_geometry.cube_count(),
        term_geometry.cube_dimension(),
        inputs.residual_stream.clone().into_arg(),
        inputs.normalization_scale.clone().into_arg(),
        inputs.result_gradient.clone().into_arg(),
        terms.clone().into_arg(),
        shape.feature_width(),
    );
    let sums = reduction::mean_rows(
        client,
        stage,
        shape.matrix_dimensions(),
        &terms,
        projection,
        "RMSNorm projection flush",
    )?;
    Ok((terms, sums))
}

/// Returns term storage, owned until the original scale-gradient check completes.
pub(crate) fn launch_scale_gradient<Compute>(
    client: &Client,
    shape: RankTwoHostShape<'_>,
    inputs: &RmsBackwardInputs<'_>,
    gradient: &TensorHandle,
) -> Result<TensorHandle, CubeClGraphError>
where
    Compute: Float + CubeElement,
{
    let stage = CubeClGraphStage::RmsNormalizationScaleGradient;
    let terms = empty_tensor(client, stage, &shape.matrix_dimensions())?;
    let term_geometry = geometry(client, stage, shape.element_count())?;
    scale_terms_kernel::launch::<Compute>(
        client,
        term_geometry.cube_count(),
        term_geometry.cube_dimension(),
        inputs.residual_stream.clone().into_arg(),
        inputs.result_gradient.clone().into_arg(),
        inputs.inverse_root_mean_square.clone().into_arg(),
        terms.clone().into_arg(),
        shape.feature_width(),
    );
    reduction::sum_columns(client, stage, shape.matrix_dimensions(), &terms, gradient)?;
    flush(client, "RMSNorm scale-gradient flush")?;
    Ok(terms)
}
