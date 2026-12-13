//! Manual arithmetic-unattested CubeCL residual forward and backward orchestration.

#[path = "residual/kernel.rs"]
pub(crate) mod kernel;

#[cfg(test)]
#[path = "residual/when_residual_is_exercised_tests.rs"]
mod when_residual_is_exercised_tests;

use kamerton_contracts::v1::TensorShape;

use crate::graph_support::{empty_tensor, read_checked, upload_tensor};
use crate::host_boundary::{RankTwoHostShape, require_count, validate_host_values};
use crate::{CubeClGraphError, CubeClGraphStage, CubeClGraphTensorRole};

/// Exact borrowed host inputs for one fp32 residual-forward probe.
///
/// This DTO is an ephemeral host-ingress boundary, not a device-resident graph or optimizer seam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualForwardHostRequest<'storage> {
    shape: RankTwoHostShape<'storage>,
    residual_stream: &'storage [f32],
    down_projection: &'storage [f32],
}

impl<'storage> ResidualForwardHostRequest<'storage> {
    /// Validates rank, exact extents, and every borrowed finite value.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClGraphError`] before CubeCL receives storage when a boundary is invalid.
    pub fn new(
        shape: &'storage TensorShape,
        residual_stream: &'storage [f32],
        down_projection: &'storage [f32],
    ) -> Result<Self, CubeClGraphError> {
        let shape = RankTwoHostShape::new(shape, CubeClGraphTensorRole::ResidualStream)?;
        require_count(
            CubeClGraphTensorRole::ResidualStream,
            shape.element_count(),
            residual_stream.len(),
        )?;
        require_count(
            CubeClGraphTensorRole::DownProjection,
            shape.element_count(),
            down_projection.len(),
        )?;
        validate_host_values(CubeClGraphTensorRole::ResidualStream, residual_stream)?;
        validate_host_values(CubeClGraphTensorRole::DownProjection, down_projection)?;
        Ok(Self {
            shape,
            residual_stream,
            down_projection,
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

    /// Returns the validated borrowed block delta.
    #[must_use]
    pub const fn down_projection(&self) -> &[f32] {
        self.down_projection
    }
}

/// Fresh host result from one CubeCL residual-forward probe.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualForwardResult {
    shape: TensorShape,
    next_residual_stream: Vec<f32>,
}

impl ResidualForwardResult {
    /// Returns the shared shape cloned into this fresh result.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the fresh next residual stream.
    #[must_use]
    pub fn next_residual_stream(&self) -> &[f32] {
        &self.next_residual_stream
    }
}

/// Exact borrowed host input for one fp32 residual-backward probe.
///
/// The arbitrary upstream derivative remains borrowed until the synchronous call uploads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualBackwardHostRequest<'storage> {
    shape: RankTwoHostShape<'storage>,
    result_gradient: &'storage [f32],
}

impl<'storage> ResidualBackwardHostRequest<'storage> {
    /// Validates rank, exact extent, and every borrowed finite value.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClGraphError`] before CubeCL receives storage when a boundary is invalid.
    pub fn new(
        shape: &'storage TensorShape,
        result_gradient: &'storage [f32],
    ) -> Result<Self, CubeClGraphError> {
        let shape = RankTwoHostShape::new(shape, CubeClGraphTensorRole::ResultGradient)?;
        require_count(
            CubeClGraphTensorRole::ResultGradient,
            shape.element_count(),
            result_gradient.len(),
        )?;
        validate_host_values(CubeClGraphTensorRole::ResultGradient, result_gradient)?;
        Ok(Self {
            shape,
            result_gradient,
        })
    }

    /// Returns the shared backend-free tensor shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.shape.shared()
    }

    /// Returns the validated arbitrary upstream derivative.
    #[must_use]
    pub const fn result_gradient(&self) -> &[f32] {
        self.result_gradient
    }
}

/// Two fresh mutually nonaliasing host gradients from residual backward.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualBackwardResult {
    shape: TensorShape,
    residual_stream_gradient: Vec<f32>,
    down_projection_gradient: Vec<f32>,
}

impl ResidualBackwardResult {
    /// Returns the shared shape cloned into this fresh result.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the fresh gradient for the residual identity edge.
    #[must_use]
    pub fn residual_stream_gradient(&self) -> &[f32] {
        &self.residual_stream_gradient
    }

    /// Returns the fresh gradient for the block down-projection edge.
    #[must_use]
    pub fn down_projection_gradient(&self) -> &[f32] {
        &self.down_projection_gradient
    }
}

/// Executes fp32 residual addition through one CubeCL launch.
///
/// The output allocation is synchronized and finite-checked before publication. This host-probe
/// route is untuned, arithmetic-unattested, nonresident, and not conformance-eligible.
///
/// # Errors
///
/// Returns [`CubeClGraphError`] for an invalid allocation or launch extent, synchronization
/// failure, malformed readback, or nonfinite stored result.
pub fn execute_residual_forward_unattested(
    device: &cubecl::Device,
    request: ResidualForwardHostRequest<'_>,
) -> Result<ResidualForwardResult, CubeClGraphError> {
    let client = device.client();
    let dimensions = request.shape.matrix_dimensions();
    let residual_stream = upload_tensor(&client, &dimensions, request.residual_stream)?;
    let down_projection = upload_tensor(&client, &dimensions, request.down_projection)?;
    let stage = CubeClGraphStage::NextResidualStream;
    let result = empty_tensor(&client, stage, &dimensions)?;
    kernel::launch_forward(
        &client,
        request.shape.element_count(),
        &residual_stream,
        &down_projection,
        &result,
    )?;
    Ok(ResidualForwardResult {
        shape: request.shape.shared().clone(),
        next_residual_stream: read_checked(&client, result, stage, request.shape.element_count())?,
    })
}

/// Executes residual reverse copy semantics through one CubeCL launch.
///
/// Both outputs use distinct fresh allocations and are synchronized and finite-checked before
/// either is published. This host-probe route is untuned, arithmetic-unattested, nonresident, and
/// not conformance-eligible.
///
/// # Errors
///
/// Returns [`CubeClGraphError`] for an invalid allocation or launch extent, synchronization
/// failure, malformed readback, or nonfinite stored gradient.
pub fn execute_residual_backward_unattested(
    device: &cubecl::Device,
    request: ResidualBackwardHostRequest<'_>,
) -> Result<ResidualBackwardResult, CubeClGraphError> {
    let client = device.client();
    let dimensions = request.shape.matrix_dimensions();
    let result_gradient = upload_tensor(&client, &dimensions, request.result_gradient)?;
    let residual_stage = CubeClGraphStage::ResidualStreamGradient;
    let down_stage = CubeClGraphStage::DownProjectionGradient;
    let residual_gradient = empty_tensor(&client, residual_stage, &dimensions)?;
    let down_gradient = empty_tensor(&client, down_stage, &dimensions)?;
    kernel::launch_backward(
        &client,
        request.shape.element_count(),
        &result_gradient,
        &residual_gradient,
        &down_gradient,
    )?;
    Ok(ResidualBackwardResult {
        shape: request.shape.shared().clone(),
        residual_stream_gradient: read_checked(
            &client,
            residual_gradient,
            residual_stage,
            request.shape.element_count(),
        )?,
        down_projection_gradient: read_checked(
            &client,
            down_gradient,
            down_stage,
            request.shape.element_count(),
        )?,
    })
}
