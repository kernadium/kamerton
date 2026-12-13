//! Manual arithmetic-unattested CubeCL RMSNorm forward and backward orchestration.

#[path = "rms_norm/kernel.rs"]
pub(crate) mod kernel;

#[cfg(test)]
#[path = "rms_norm/when_rms_norm_is_exercised_tests.rs"]
mod when_rms_norm_is_exercised_tests;

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::TensorShape;

use crate::graph_support::{
    CheckedTensor, empty_tensor, read_check_and_reload, read_checked, upload_tensor,
};
use crate::host_boundary::{RankTwoHostShape, require_count, validate_host_values};
use crate::{CubeClGraphError, CubeClGraphStage, CubeClGraphTensorRole};

/// Exact borrowed host inputs for one fp32 CubeCL RMSNorm operator probe.
///
/// This DTO is an ephemeral host-ingress boundary. It neither owns storage nor defines a future
/// device-resident graph, activation-cache, or optimizer-state seam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RmsNormHostRequest<'storage> {
    shape: RankTwoHostShape<'storage>,
    residual_stream: &'storage [f32],
    normalization_scale: &'storage [f32],
    rms_epsilon: f32,
    result_gradient: &'storage [f32],
}

impl<'storage> RmsNormHostRequest<'storage> {
    /// Validates rank, exact extents, epsilon, and every borrowed finite value.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClGraphError`] before CubeCL receives storage when a boundary is invalid.
    pub fn new(
        shape: &'storage TensorShape,
        residual_stream: &'storage [f32],
        normalization_scale: &'storage [f32],
        rms_epsilon: f32,
        result_gradient: &'storage [f32],
    ) -> Result<Self, CubeClGraphError> {
        let shape = RankTwoHostShape::new(shape, CubeClGraphTensorRole::ResidualStream)?;
        require_count(
            CubeClGraphTensorRole::ResidualStream,
            shape.element_count(),
            residual_stream.len(),
        )?;
        require_count(
            CubeClGraphTensorRole::NormalizationScale,
            shape.feature_width(),
            normalization_scale.len(),
        )?;
        require_count(
            CubeClGraphTensorRole::ResultGradient,
            shape.element_count(),
            result_gradient.len(),
        )?;
        if !rms_epsilon.is_finite() || rms_epsilon <= 0.0 {
            return Err(CubeClGraphError::InvalidRmsEpsilon {
                value_bits: rms_epsilon.to_bits(),
            });
        }
        validate_host_values(CubeClGraphTensorRole::ResidualStream, residual_stream)?;
        validate_host_values(
            CubeClGraphTensorRole::NormalizationScale,
            normalization_scale,
        )?;
        validate_host_values(CubeClGraphTensorRole::ResultGradient, result_gradient)?;
        Ok(Self {
            shape,
            residual_stream,
            normalization_scale,
            rms_epsilon,
            result_gradient,
        })
    }

    /// Returns the shared backend-free tensor shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.shape.shared()
    }

    /// Returns the validated borrowed residual stream.
    #[must_use]
    pub const fn residual_stream(&self) -> &[f32] {
        self.residual_stream
    }

    /// Returns the validated borrowed learned scale.
    #[must_use]
    pub const fn normalization_scale(&self) -> &[f32] {
        self.normalization_scale
    }

    /// Returns the validated positive binary32 epsilon.
    #[must_use]
    pub const fn rms_epsilon(&self) -> f32 {
        self.rms_epsilon
    }

    /// Returns the validated arbitrary upstream derivative.
    #[must_use]
    pub const fn result_gradient(&self) -> &[f32] {
        self.result_gradient
    }
}

/// Fresh host results from one manual CubeCL RMSNorm forward and backward probe.
#[derive(Clone, Debug, PartialEq)]
pub struct RmsNormResult {
    shape: TensorShape,
    normalized: Vec<f32>,
    mean_square: Vec<f32>,
    inverse_root_mean_square: Vec<f32>,
    residual_stream_gradient: Vec<f32>,
    normalization_scale_gradient: Vec<f32>,
}

impl RmsNormResult {
    /// Returns the shared shape cloned into this fresh result.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the fresh normalized activation.
    #[must_use]
    pub fn normalized(&self) -> &[f32] {
        &self.normalized
    }

    /// Returns the fresh per-row mean-square statistic.
    #[must_use]
    pub fn mean_square(&self) -> &[f32] {
        &self.mean_square
    }

    /// Returns the fresh per-row reciprocal root-mean-square statistic.
    #[must_use]
    pub fn inverse_root_mean_square(&self) -> &[f32] {
        &self.inverse_root_mean_square
    }

    /// Returns the fresh residual-stream gradient.
    #[must_use]
    pub fn residual_stream_gradient(&self) -> &[f32] {
        &self.residual_stream_gradient
    }

    /// Returns the fresh learned-scale gradient.
    #[must_use]
    pub fn normalization_scale_gradient(&self) -> &[f32] {
        &self.normalization_scale_gradient
    }
}

/// Executes gain-only fp32 RMSNorm and its manual backward pass through CubeCL.
///
/// One work unit performs each row or learned-scale reduction in ascending logical order without
/// atomics. Every declared stored stage is synchronized, downloaded, and checked; intermediates
/// consumed by later launches are reuploaded from checked bytes. This host-probe route is untuned,
/// arithmetic-unattested, nonresident, and not admitted as a conformance-eligible route. It makes no square
/// root, subnormal, threading, or emitted-ISA qualification claim. Executed contraction and
/// denormal modes remain unobserved here, not certified by frontend IR.
///
/// # Errors
///
/// Returns [`CubeClGraphError`] for a nonfinite stored stage, invalid allocation or launch extent,
/// synchronization failure, or malformed readback.
pub fn execute_rms_norm_unattested(
    device: &cubecl::Device,
    request: RmsNormHostRequest<'_>,
) -> Result<RmsNormResult, CubeClGraphError> {
    let client = device.client();
    let inputs = RmsInputs::upload(&client, request)?;
    let forward = execute_forward(&client, request, &inputs)?;
    let backward = execute_backward(&client, request, &inputs, &forward.inverse.tensor)?;
    Ok(RmsNormResult {
        shape: request.shape.shared().clone(),
        normalized: forward.normalized,
        mean_square: forward.mean_square,
        inverse_root_mean_square: forward.inverse.values,
        residual_stream_gradient: backward.residual_stream_gradient,
        normalization_scale_gradient: backward.normalization_scale_gradient,
    })
}

struct RmsInputs {
    residual_stream: TensorHandle,
    normalization_scale: TensorHandle,
    result_gradient: TensorHandle,
}

impl RmsInputs {
    fn upload(client: &Client, request: RmsNormHostRequest<'_>) -> Result<Self, CubeClGraphError> {
        let matrix_dimensions = request.shape.matrix_dimensions();
        let vector_dimensions = [request.shape.feature_width()];
        Ok(Self {
            residual_stream: upload_tensor(client, &matrix_dimensions, request.residual_stream)?,
            normalization_scale: upload_tensor(
                client,
                &vector_dimensions,
                request.normalization_scale,
            )?,
            result_gradient: upload_tensor(client, &matrix_dimensions, request.result_gradient)?,
        })
    }
}

struct RmsForwardState {
    normalized: Vec<f32>,
    mean_square: Vec<f32>,
    inverse: CheckedTensor,
}

fn execute_forward(
    client: &Client,
    request: RmsNormHostRequest<'_>,
    inputs: &RmsInputs,
) -> Result<RmsForwardState, CubeClGraphError> {
    let row_dimensions = [request.shape.batch_size()];
    let mean_square = empty_tensor(client, CubeClGraphStage::RmsMeanSquare, &row_dimensions)?;
    let root_argument = empty_tensor(client, CubeClGraphStage::RmsRootArgument, &row_dimensions)?;
    let inverse = empty_tensor(
        client,
        CubeClGraphStage::RmsInverseRootMeanSquare,
        &row_dimensions,
    )?;
    let statistics_scratch = kernel::launch_statistics::<f32>(
        client,
        request.shape,
        request.rms_epsilon,
        &inputs.residual_stream,
        &mean_square,
        &root_argument,
        &inverse,
    )?;
    let mean_square = read_checked(
        client,
        mean_square,
        CubeClGraphStage::RmsMeanSquare,
        request.shape.batch_size(),
    )?;
    read_checked(
        client,
        root_argument,
        CubeClGraphStage::RmsRootArgument,
        request.shape.batch_size(),
    )?;
    let inverse = read_check_and_reload(
        client,
        inverse,
        CubeClGraphStage::RmsInverseRootMeanSquare,
        &row_dimensions,
    )?;
    drop(statistics_scratch);
    let normalized = execute_normalize(client, request, inputs, &inverse.tensor)?;
    Ok(RmsForwardState {
        normalized,
        mean_square,
        inverse,
    })
}

fn execute_normalize(
    client: &Client,
    request: RmsNormHostRequest<'_>,
    inputs: &RmsInputs,
    inverse: &TensorHandle,
) -> Result<Vec<f32>, CubeClGraphError> {
    let dimensions = request.shape.matrix_dimensions();
    let normalized = empty_tensor(client, CubeClGraphStage::RmsNormalized, &dimensions)?;
    kernel::launch_normalize::<f32>(
        client,
        request.shape.element_count(),
        request.shape.feature_width(),
        &inputs.residual_stream,
        &inputs.normalization_scale,
        inverse,
        &normalized,
    )?;
    read_checked(
        client,
        normalized,
        CubeClGraphStage::RmsNormalized,
        request.shape.element_count(),
    )
}

struct RmsBackwardState {
    residual_stream_gradient: Vec<f32>,
    normalization_scale_gradient: Vec<f32>,
}

fn execute_backward(
    client: &Client,
    request: RmsNormHostRequest<'_>,
    inputs: &RmsInputs,
    inverse: &TensorHandle,
) -> Result<RmsBackwardState, CubeClGraphError> {
    let kernel_inputs = kernel::RmsBackwardInputs::new(
        &inputs.residual_stream,
        &inputs.normalization_scale,
        &inputs.result_gradient,
        inverse,
    );
    let projection = execute_projection(client, request, &kernel_inputs)?;
    let inverse_cubed = execute_inverse_cubed(client, request, inverse)?;
    let residual_stream_gradient = execute_residual_gradient(
        client,
        request,
        &kernel_inputs,
        &projection.tensor,
        &inverse_cubed.tensor,
    )?;
    let normalization_scale_gradient = execute_scale_gradient(client, request, &kernel_inputs)?;
    Ok(RmsBackwardState {
        residual_stream_gradient,
        normalization_scale_gradient,
    })
}

fn execute_projection(
    client: &Client,
    request: RmsNormHostRequest<'_>,
    inputs: &kernel::RmsBackwardInputs<'_>,
) -> Result<CheckedTensor, CubeClGraphError> {
    let dimensions = [request.shape.batch_size()];
    let stage = CubeClGraphStage::RmsNormalizedGradientProjection;
    let projection = empty_tensor(client, stage, &dimensions)?;
    let projection_scratch =
        kernel::launch_projection::<f32>(client, request.shape, inputs, &projection)?;
    let result = read_check_and_reload(client, projection, stage, &dimensions)?;
    drop(projection_scratch);
    Ok(result)
}

fn execute_inverse_cubed(
    client: &Client,
    request: RmsNormHostRequest<'_>,
    inverse: &TensorHandle,
) -> Result<CheckedTensor, CubeClGraphError> {
    let dimensions = [request.shape.batch_size()];
    let stage = CubeClGraphStage::RmsInverseRootMeanSquareCubed;
    let inverse_cubed = empty_tensor(client, stage, &dimensions)?;
    kernel::launch_inverse_cubed(client, request.shape.batch_size(), inverse, &inverse_cubed)?;
    read_check_and_reload(client, inverse_cubed, stage, &dimensions)
}

fn execute_residual_gradient(
    client: &Client,
    request: RmsNormHostRequest<'_>,
    inputs: &kernel::RmsBackwardInputs<'_>,
    projection: &TensorHandle,
    inverse_cubed: &TensorHandle,
) -> Result<Vec<f32>, CubeClGraphError> {
    let dimensions = request.shape.matrix_dimensions();
    let stage = CubeClGraphStage::RmsResidualStreamGradient;
    let gradient = empty_tensor(client, stage, &dimensions)?;
    kernel::launch_residual_gradient::<f32>(
        client,
        request.shape,
        inputs,
        projection,
        inverse_cubed,
        &gradient,
    )?;
    read_checked(client, gradient, stage, request.shape.element_count())
}

fn execute_scale_gradient(
    client: &Client,
    request: RmsNormHostRequest<'_>,
    inputs: &kernel::RmsBackwardInputs<'_>,
) -> Result<Vec<f32>, CubeClGraphError> {
    let dimensions = [request.shape.feature_width()];
    let stage = CubeClGraphStage::RmsNormalizationScaleGradient;
    let gradient = empty_tensor(client, stage, &dimensions)?;
    let scale_terms =
        kernel::launch_scale_gradient::<f32>(client, request.shape, inputs, &gradient)?;
    let result = read_checked(client, gradient, stage, request.shape.feature_width())?;
    drop(scale_terms);
    Ok(result)
}
