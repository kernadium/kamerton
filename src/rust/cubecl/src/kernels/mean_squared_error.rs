//! Manual arithmetic-unattested CubeCL mean-squared-error operator probes.

#[path = "mean_squared_error/graph_loss.rs"]
mod graph_loss;
#[path = "mean_squared_error/kernel.rs"]
mod kernel;
#[path = "mean_squared_error/row_loss.rs"]
mod row_loss;
pub(crate) use graph_loss::execute_graph_loss_deferred;
pub(crate) use row_loss::retain_row_losses;

#[cfg(test)]
#[path = "mean_squared_error/when_mean_squared_error_is_exercised_tests.rs"]
mod when_mean_squared_error_is_exercised_tests;

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::TensorShape;

use crate::graph_support::{PassStatus, empty_tensor, read_checked, upload_tensor};
use crate::host_boundary::{HostTensorShape, require_count, validate_host_values};
use crate::{CubeClGraphError, CubeClGraphStage, CubeClGraphTensorRole};

/// Exact borrowed host inputs for one fp32 mean-squared-error forward probe.
///
/// One shared shape binds prediction and target to the same complete rank-zero-through-eight
/// semantic shape. This DTO is an ephemeral host-ingress boundary, not a device-resident graph or
/// cache seam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanSquaredErrorForwardHostRequest<'storage> {
    shape: HostTensorShape<'storage>,
    prediction: &'storage [f32],
    target: &'storage [f32],
}

impl<'storage> MeanSquaredErrorForwardHostRequest<'storage> {
    /// Validates host-representable shape, exact extents, and every borrowed finite value.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClGraphError`] before CubeCL receives storage when a boundary is invalid.
    pub fn new(
        shape: &'storage TensorShape,
        prediction: &'storage [f32],
        target: &'storage [f32],
    ) -> Result<Self, CubeClGraphError> {
        let shape = HostTensorShape::new(shape, CubeClGraphTensorRole::Prediction)?;
        let expected_count = shape.element_count();
        let pairs = [
            (CubeClGraphTensorRole::Prediction, prediction),
            (CubeClGraphTensorRole::Target, target),
        ];
        for (role, values) in pairs {
            require_count(role, expected_count, values.len())?;
        }
        for (role, values) in pairs {
            validate_host_values(role, values)?;
        }
        Ok(Self {
            shape,
            prediction,
            target,
        })
    }

    /// Returns the shared backend-free tensor shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.shape.shared()
    }

    /// Returns the validated borrowed prediction.
    #[must_use]
    pub const fn prediction(&self) -> &[f32] {
        self.prediction
    }

    /// Returns the validated borrowed target.
    #[must_use]
    pub const fn target(&self) -> &[f32] {
        self.target
    }
}

/// Fresh rank-zero host loss from one mean-squared-error forward probe.
#[derive(Clone, Debug, PartialEq)]
pub struct MeanSquaredErrorForwardResult {
    input_shape: TensorShape,
    loss: f32,
}

impl MeanSquaredErrorForwardResult {
    /// Returns the input shape cloned into this fresh result.
    #[must_use]
    pub const fn input_shape(&self) -> &TensorShape {
        &self.input_shape
    }

    /// Returns the owned rank-zero fp32 loss value.
    #[must_use]
    pub const fn loss(&self) -> f32 {
        self.loss
    }
}

/// Exact borrowed host inputs for one fp32 mean-squared-error backward probe.
///
/// Prediction and target are supplied again because this isolated host probe does not implement or
/// impersonate the final graph-owned, authenticated, one-use forward cache.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanSquaredErrorBackwardHostRequest<'storage> {
    forward: MeanSquaredErrorForwardHostRequest<'storage>,
    loss_gradient: f32,
}

impl<'storage> MeanSquaredErrorBackwardHostRequest<'storage> {
    /// Validates host-representable shape, exact extents, and all finite input values.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClGraphError`] before CubeCL receives storage when a boundary is invalid.
    pub fn new(
        shape: &'storage TensorShape,
        prediction: &'storage [f32],
        target: &'storage [f32],
        loss_gradient: f32,
    ) -> Result<Self, CubeClGraphError> {
        let forward = MeanSquaredErrorForwardHostRequest::new(shape, prediction, target)?;
        validate_host_values(
            CubeClGraphTensorRole::LossGradient,
            core::slice::from_ref(&loss_gradient),
        )?;
        Ok(Self {
            forward,
            loss_gradient,
        })
    }

    /// Returns the shared backend-free tensor shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.forward.shape()
    }

    /// Returns the validated borrowed prediction.
    #[must_use]
    pub const fn prediction(&self) -> &[f32] {
        self.forward.prediction()
    }

    /// Returns the validated borrowed target.
    #[must_use]
    pub const fn target(&self) -> &[f32] {
        self.forward.target()
    }

    /// Returns the validated arbitrary rank-zero upstream derivative.
    #[must_use]
    pub const fn loss_gradient(&self) -> f32 {
        self.loss_gradient
    }
}

/// Fresh host prediction gradient from one mean-squared-error backward probe.
#[derive(Clone, Debug, PartialEq)]
pub struct MeanSquaredErrorBackwardResult {
    shape: TensorShape,
    prediction_gradient: Vec<f32>,
}

impl MeanSquaredErrorBackwardResult {
    /// Returns the shared shape cloned into this fresh result.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the fresh prediction gradient.
    #[must_use]
    pub fn prediction_gradient(&self) -> &[f32] {
        &self.prediction_gradient
    }
}

/// Executes all-element fp32 mean-squared-error forward through CubeCL.
///
/// Difference and squared-difference stores remain device-resident and pass deterministic
/// device-side finite-status checks, read together with one wait for the device before the
/// fixed-tree fp32 sum and explicit division are read. The denominator is the complete prediction
/// element count. This host-probe route is untuned, arithmetic-unattested, unregistered, and not
/// conformance-eligible. It records no graph cache entry and reads back only the public scalar
/// loss.
///
/// # Errors
///
/// Returns [`CubeClGraphError`] for invalid allocation or launch extents, synchronization failure,
/// malformed readback, or any nonfinite stored stage.
pub fn execute_mean_squared_error_forward_unattested(
    device: &cubecl::Device,
    request: MeanSquaredErrorForwardHostRequest<'_>,
) -> Result<MeanSquaredErrorForwardResult, CubeClGraphError> {
    let client = device.client();
    let inputs = MseInputs::upload(&client, request.shape, request.prediction, request.target)?;
    let status = PassStatus::default();
    let loss = execute_loss(&client, &status, request.shape, &inputs);
    status.finish(&client)?;
    Ok(MeanSquaredErrorForwardResult {
        input_shape: request.shape.shared().clone(),
        loss: loss?,
    })
}

/// Executes the fp32 mean-squared-error prediction derivative through CubeCL.
///
/// The derivative is `loss_gradient * ((2 * (prediction - target)) / element_count)`. Difference
/// and local-gradient stores remain device-resident and pass deterministic device-side
/// finite-status checks, read together with one wait for the device before the derivative is read.
/// Backward uploads explicit prediction and target values; it does not claim the final graph-owned
/// authenticated one-use cache lifecycle. This route remains arithmetic-unattested, untuned,
/// unregistered, and not conformance-eligible.
///
/// # Errors
///
/// Returns [`CubeClGraphError`] for invalid allocation or launch extents, synchronization failure,
/// malformed readback, or any nonfinite stored stage.
pub fn execute_mean_squared_error_backward_unattested(
    device: &cubecl::Device,
    request: MeanSquaredErrorBackwardHostRequest<'_>,
) -> Result<MeanSquaredErrorBackwardResult, CubeClGraphError> {
    let client = device.client();
    let forward = request.forward;
    let inputs = MseInputs::upload(&client, forward.shape, forward.prediction, forward.target)?;
    let status = PassStatus::default();
    let gradient = execute_backward(
        &client,
        &status,
        forward.shape,
        &inputs,
        request.loss_gradient,
    );
    status.finish(&client)?;
    let stage = CubeClGraphStage::MeanSquaredErrorPredictionGradient;
    let element_count = forward.shape.element_count();
    Ok(MeanSquaredErrorBackwardResult {
        shape: forward.shape.shared().clone(),
        prediction_gradient: read_checked(&client, gradient?, stage, element_count)?,
    })
}

struct MseInputs {
    prediction: TensorHandle,
    target: TensorHandle,
}

impl MseInputs {
    fn upload(
        client: &Client,
        shape: HostTensorShape<'_>,
        prediction: &[f32],
        target: &[f32],
    ) -> Result<Self, CubeClGraphError> {
        Ok(Self {
            prediction: upload_tensor(client, shape.dimensions(), prediction)?,
            target: upload_tensor(client, shape.dimensions(), target)?,
        })
    }
}

struct LaunchedMseLoss {
    loss_tensor: TensorHandle,
    loss_sums: TensorHandle,
    difference: TensorHandle,
    squared_difference: TensorHandle,
}

fn launch_loss_tensor(
    client: &Client,
    status: &PassStatus,
    shape: HostTensorShape<'_>,
    inputs: &MseInputs,
) -> Result<LaunchedMseLoss, CubeClGraphError> {
    let difference = execute_difference(client, status, shape, inputs)?;
    let squared_difference = execute_square(client, status, shape, &difference)?;
    let loss_tensor = empty_tensor(client, CubeClGraphStage::MeanSquaredErrorLoss, &[])?;
    let loss_sums = kernel::launch_loss(
        client,
        shape.element_count(),
        &squared_difference,
        &loss_tensor,
    )?;
    Ok(LaunchedMseLoss {
        loss_tensor,
        loss_sums,
        difference,
        squared_difference,
    })
}

/// Launches the difference, its square and the fixed-tree loss, then reads the checks launched so
/// far and the scalar loss. The checks come first, as they were launched first.
fn execute_loss(
    client: &Client,
    status: &PassStatus,
    shape: HostTensorShape<'_>,
    inputs: &MseInputs,
) -> Result<f32, CubeClGraphError> {
    let launched = launch_loss_tensor(client, status, shape, inputs)?;
    status.read_launched(client)?;
    Ok(read_checked(
        client,
        launched.loss_tensor,
        CubeClGraphStage::MeanSquaredErrorLoss,
        1,
    )?[0])
}

fn execute_difference(
    client: &Client,
    status: &PassStatus,
    shape: HostTensorShape<'_>,
    inputs: &MseInputs,
) -> Result<TensorHandle, CubeClGraphError> {
    let stage = CubeClGraphStage::MeanSquaredErrorDifference;
    let difference = empty_tensor(client, stage, shape.dimensions())?;
    kernel::launch_difference(
        client,
        shape.element_count(),
        &inputs.prediction,
        &inputs.target,
        &difference,
    )?;
    status.check_finite(client, &difference, stage)?;
    Ok(difference)
}

fn execute_square(
    client: &Client,
    status: &PassStatus,
    shape: HostTensorShape<'_>,
    difference: &TensorHandle,
) -> Result<TensorHandle, CubeClGraphError> {
    let stage = CubeClGraphStage::MeanSquaredErrorSquaredDifference;
    let squared = empty_tensor(client, stage, shape.dimensions())?;
    kernel::launch_square(client, shape.element_count(), difference, &squared)?;
    status.check_finite(client, &squared, stage)?;
    Ok(squared)
}

/// Launches the checked difference and, from it, the prediction gradient of the backward probe.
fn execute_backward(
    client: &Client,
    status: &PassStatus,
    shape: HostTensorShape<'_>,
    inputs: &MseInputs,
    loss_gradient: f32,
) -> Result<TensorHandle, CubeClGraphError> {
    let difference = execute_difference(client, status, shape, inputs)?;
    execute_prediction_gradient(client, status, shape, &difference, loss_gradient)
}

/// Launches the checked local gradient of `difference`, then its product with `loss_gradient`,
/// whose check is the caller's.
fn execute_prediction_gradient(
    client: &Client,
    status: &PassStatus,
    shape: HostTensorShape<'_>,
    difference: &TensorHandle,
    loss_gradient: f32,
) -> Result<TensorHandle, CubeClGraphError> {
    let stage = CubeClGraphStage::MeanSquaredErrorLocalPredictionGradient;
    let local_gradient = empty_tensor(client, stage, shape.dimensions())?;
    kernel::launch_local_gradient(client, shape.element_count(), difference, &local_gradient)?;
    status.check_finite(client, &local_gradient, stage)?;
    let stage = CubeClGraphStage::MeanSquaredErrorPredictionGradient;
    let prediction_gradient = empty_tensor(client, stage, shape.dimensions())?;
    kernel::launch_prediction_gradient(
        client,
        shape.element_count(),
        loss_gradient,
        &local_gradient,
        &prediction_gradient,
    )?;
    Ok(prediction_gradient)
}
