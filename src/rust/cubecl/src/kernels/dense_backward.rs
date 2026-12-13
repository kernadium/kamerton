//! Manual arithmetic-unattested CubeCL dense-backward probe.

#[path = "dense_backward/kernel.rs"]
pub(crate) mod kernel;

#[cfg(test)]
#[path = "dense_backward/when_dense_backward_is_exercised_tests.rs"]
mod when_dense_backward_is_exercised_tests;

use kamerton_contracts::v1::DenseProjectionShape;

use crate::graph_support::{empty_tensor, read_checked, upload_tensor};
use crate::host_boundary::{host_dimension, require_count, validate_host_values};
use crate::{CubeClGraphError, CubeClGraphStage, CubeClGraphTensorRole};

/// Exact borrowed contiguous fp32 inputs for one dense-backward host probe.
///
/// This DTO is an ephemeral ingress boundary. It is not a tensor-view, resident graph, cache, or
/// optimizer-state seam. The shared dense shape retains `[output,input]` weight orientation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenseBackwardHostRequest<'storage> {
    shape: &'storage DenseProjectionShape,
    dimensions: DenseBackwardHostDimensions,
    input: &'storage [f32],
    weight: &'storage [f32],
    result_gradient: &'storage [f32],
}

impl<'storage> DenseBackwardHostRequest<'storage> {
    /// Validates host-representable dimensions, exact extents, and finite values.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClGraphError`] before CubeCL receives storage when a boundary is invalid.
    pub fn new(
        shape: &'storage DenseProjectionShape,
        input: &'storage [f32],
        weight: &'storage [f32],
        result_gradient: &'storage [f32],
    ) -> Result<Self, CubeClGraphError> {
        let dimensions = DenseBackwardHostDimensions::new(shape)?;
        require_count(
            CubeClGraphTensorRole::DenseInput,
            dimensions.input_count,
            input.len(),
        )?;
        require_count(
            CubeClGraphTensorRole::DenseWeight,
            dimensions.weight_count,
            weight.len(),
        )?;
        require_count(
            CubeClGraphTensorRole::ResultGradient,
            dimensions.result_count,
            result_gradient.len(),
        )?;
        validate_host_values(CubeClGraphTensorRole::DenseInput, input)?;
        validate_host_values(CubeClGraphTensorRole::DenseWeight, weight)?;
        validate_host_values(CubeClGraphTensorRole::ResultGradient, result_gradient)?;
        Ok(Self {
            shape,
            dimensions,
            input,
            weight,
            result_gradient,
        })
    }

    /// Returns the borrowed coupled dense shape.
    #[must_use]
    pub const fn shape(&self) -> &DenseProjectionShape {
        self.shape
    }

    /// Returns the validated borrowed dense input.
    #[must_use]
    pub const fn input(&self) -> &[f32] {
        self.input
    }

    /// Returns the validated borrowed `[output,input]` weight.
    #[must_use]
    pub const fn weight(&self) -> &[f32] {
        self.weight
    }

    /// Returns the validated borrowed upstream result gradient.
    #[must_use]
    pub const fn result_gradient(&self) -> &[f32] {
        self.result_gradient
    }
}

/// Three fresh canonical row-major host gradients from one dense-backward probe.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseBackwardResult {
    shape: DenseProjectionShape,
    input_gradient: Vec<f32>,
    weight_gradient: Vec<f32>,
    bias_gradient: Vec<f32>,
}

impl DenseBackwardResult {
    /// Returns the independently owned coupled gradient shape.
    #[must_use]
    pub const fn shape(&self) -> &DenseProjectionShape {
        &self.shape
    }

    /// Returns fresh `[batch,input]` input-gradient values.
    #[must_use]
    pub fn input_gradient(&self) -> &[f32] {
        &self.input_gradient
    }

    /// Returns fresh `[output,input]` weight-gradient values.
    #[must_use]
    pub fn weight_gradient(&self) -> &[f32] {
        &self.weight_gradient
    }

    /// Returns fresh `[output]` bias-gradient values.
    #[must_use]
    pub fn bias_gradient(&self) -> &[f32] {
        &self.bias_gradient
    }
}

/// Executes the three dense-backward equations through project-owned fp32 CubeCL kernels.
///
/// One work unit owns each output element. Input-gradient reduction visits output features in
/// ascending order; weight- and bias-gradient reductions visit the batch in ascending order. The
/// three outputs use distinct allocations and are synchronized and finite-checked before any
/// result is published. This direct contiguous host route performs no autodiff, tensor-view
/// materialization, cache, residency, registration, or capability admission. It remains untuned,
/// arithmetic-unattested, and ineligible for conformance claims.
///
/// # Errors
///
/// Returns [`CubeClGraphError`] for invalid allocation or launch extents, synchronization failure,
/// malformed readback, or a nonfinite stored gradient.
pub fn execute_dense_backward_unattested(
    device: &cubecl::Device,
    request: DenseBackwardHostRequest<'_>,
) -> Result<DenseBackwardResult, CubeClGraphError> {
    let client = device.client();
    let dimensions = request.dimensions;
    let input = upload_tensor(&client, &dimensions.input, request.input)?;
    let weight = upload_tensor(&client, &dimensions.weight, request.weight)?;
    let result_gradient = upload_tensor(&client, &dimensions.result, request.result_gradient)?;

    let input_stage = CubeClGraphStage::DenseInputGradient;
    let weight_stage = CubeClGraphStage::DenseWeightGradient;
    let bias_stage = CubeClGraphStage::DenseBiasGradient;
    let input_gradient = empty_tensor(&client, input_stage, &dimensions.input)?;
    let weight_gradient = empty_tensor(&client, weight_stage, &dimensions.weight)?;
    let bias_gradient = empty_tensor(&client, bias_stage, &dimensions.bias)?;
    kernel::launch_input_gradient(
        &client,
        dimensions,
        &weight,
        &result_gradient,
        &input_gradient,
    )?;
    kernel::launch_weight_gradient(
        &client,
        dimensions,
        &input,
        &result_gradient,
        &weight_gradient,
    )?;
    kernel::launch_bias_gradient(&client, dimensions, &result_gradient, &bias_gradient)?;

    let input_gradient =
        read_checked(&client, input_gradient, input_stage, dimensions.input_count)?;
    let weight_gradient = read_checked(
        &client,
        weight_gradient,
        weight_stage,
        dimensions.weight_count,
    )?;
    let bias_gradient = read_checked(&client, bias_gradient, bias_stage, dimensions.bias_count)?;
    Ok(DenseBackwardResult {
        shape: request.shape.clone(),
        input_gradient,
        weight_gradient,
        bias_gradient,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct DenseBackwardHostDimensions {
    input: [usize; 2],
    weight: [usize; 2],
    result: [usize; 2],
    bias: [usize; 1],
    input_count: usize,
    weight_count: usize,
    result_count: usize,
    bias_count: usize,
}

impl DenseBackwardHostDimensions {
    pub(crate) fn new(shape: &DenseProjectionShape) -> Result<Self, CubeClGraphError> {
        let batch_size = host_dimension(CubeClGraphTensorRole::DenseInput, shape.batch_size())?;
        let input_width = host_dimension(CubeClGraphTensorRole::DenseInput, shape.input_width())?;
        let output_width =
            host_dimension(CubeClGraphTensorRole::DenseWeight, shape.output_width())?;
        let input = [batch_size, input_width];
        let weight = [output_width, input_width];
        let result = [batch_size, output_width];
        let bias = [output_width];
        Ok(Self {
            input,
            weight,
            result,
            bias,
            input_count: checked_count(CubeClGraphTensorRole::DenseInput, shape.input())?,
            weight_count: checked_count(CubeClGraphTensorRole::DenseWeight, shape.weight())?,
            result_count: checked_count(CubeClGraphTensorRole::ResultGradient, shape.result())?,
            bias_count: checked_count(CubeClGraphTensorRole::DenseBias, shape.bias())?,
        })
    }
}

fn checked_count(
    role: CubeClGraphTensorRole,
    shape: &kamerton_contracts::v1::TensorShape,
) -> Result<usize, CubeClGraphError> {
    usize::try_from(shape.element_count()).map_err(|_error| {
        CubeClGraphError::HostElementCountOutOfRange {
            role,
            element_count: shape.element_count(),
        }
    })
}
