//! Manual arithmetic-unattested CubeCL SiLU/SwiGLU forward and backward orchestration.

#[path = "silu_swiglu/kernel.rs"]
pub(crate) mod kernel;

#[cfg(test)]
#[path = "silu_swiglu/when_silu_swiglu_is_exercised_tests.rs"]
mod when_silu_swiglu_is_exercised_tests;

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::TensorShape;

use crate::graph_support::{
    CheckedTensor, empty_tensor, read_check_and_reload, read_checked, upload_tensor,
};
use crate::host_boundary::{RankTwoHostShape, require_count, validate_host_values};
use crate::{CubeClGraphError, CubeClGraphStage, CubeClGraphTensorRole};

/// Exact borrowed host inputs for one composed fp32 CubeCL SiLU/SwiGLU operator probe.
///
/// This DTO is an ephemeral host-ingress boundary. It neither owns storage nor defines a future
/// device-resident graph, activation-cache, or optimizer-state seam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SiluSwiGluHostRequest<'storage> {
    shape: RankTwoHostShape<'storage>,
    up_projection: &'storage [f32],
    gate_projection: &'storage [f32],
    result_gradient: &'storage [f32],
}

impl<'storage> SiluSwiGluHostRequest<'storage> {
    /// Validates rank, exact extents, and every borrowed finite value.
    ///
    /// # Errors
    ///
    /// Returns [`CubeClGraphError`] before CubeCL receives storage when a boundary is invalid.
    pub fn new(
        shape: &'storage TensorShape,
        up_projection: &'storage [f32],
        gate_projection: &'storage [f32],
        result_gradient: &'storage [f32],
    ) -> Result<Self, CubeClGraphError> {
        let shape = RankTwoHostShape::new(shape, CubeClGraphTensorRole::UpProjection)?;
        require_count(
            CubeClGraphTensorRole::UpProjection,
            shape.element_count(),
            up_projection.len(),
        )?;
        require_count(
            CubeClGraphTensorRole::GateProjection,
            shape.element_count(),
            gate_projection.len(),
        )?;
        require_count(
            CubeClGraphTensorRole::ResultGradient,
            shape.element_count(),
            result_gradient.len(),
        )?;
        validate_host_values(CubeClGraphTensorRole::UpProjection, up_projection)?;
        validate_host_values(CubeClGraphTensorRole::GateProjection, gate_projection)?;
        validate_host_values(CubeClGraphTensorRole::ResultGradient, result_gradient)?;
        Ok(Self {
            shape,
            up_projection,
            gate_projection,
            result_gradient,
        })
    }

    /// Returns the shared backend-free tensor shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        self.shape.shared()
    }

    /// Returns the validated borrowed up-projection branch.
    #[must_use]
    pub const fn up_projection(&self) -> &[f32] {
        self.up_projection
    }

    /// Returns the validated borrowed gate projection.
    #[must_use]
    pub const fn gate_projection(&self) -> &[f32] {
        self.gate_projection
    }

    /// Returns the validated arbitrary upstream derivative.
    #[must_use]
    pub const fn result_gradient(&self) -> &[f32] {
        self.result_gradient
    }
}

/// Fresh host results from one composed CubeCL SiLU/SwiGLU forward and backward probe.
#[derive(Clone, Debug, PartialEq)]
pub struct SiluSwiGluResult {
    shape: TensorShape,
    silu_gate: Vec<f32>,
    gated_activation: Vec<f32>,
    up_projection_gradient: Vec<f32>,
    silu_gate_gradient: Vec<f32>,
    gate_projection_gradient: Vec<f32>,
}

impl SiluSwiGluResult {
    /// Returns the shared shape cloned into this fresh result.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the freshly stored SiLU gate.
    #[must_use]
    pub fn silu_gate(&self) -> &[f32] {
        &self.silu_gate
    }

    /// Returns the fresh SwiGLU gated activation.
    #[must_use]
    pub fn gated_activation(&self) -> &[f32] {
        &self.gated_activation
    }

    /// Returns the fresh up-projection gradient.
    #[must_use]
    pub fn up_projection_gradient(&self) -> &[f32] {
        &self.up_projection_gradient
    }

    /// Returns the fresh gradient crossing the SwiGLU-to-SiLU operation boundary.
    #[must_use]
    pub fn silu_gate_gradient(&self) -> &[f32] {
        &self.silu_gate_gradient
    }

    /// Returns the fresh composed gate-projection gradient.
    #[must_use]
    pub fn gate_projection_gradient(&self) -> &[f32] {
        &self.gate_projection_gradient
    }
}

/// Executes fp32 SiLU, SwiGLU, and their manual backward pass through CubeCL.
///
/// SiLU and SwiGLU are separate launches. Their checked SiLU result and SwiGLU-to-SiLU gradient
/// are reuploaded before the downstream operation consumes them. Every declared stored stage is
/// synchronized and downloaded before publication. This host-probe route is untuned,
/// arithmetic-unattested, nonresident, and not admitted as a conformance-eligible route. It makes no
/// exponential, subnormal, threading, or emitted-ISA qualification claim. Executed contraction
/// and denormal modes remain unobserved here, not certified by frontend IR.
///
/// # Errors
///
/// Returns [`CubeClGraphError`] for a nonfinite stored stage, invalid allocation or launch extent,
/// synchronization failure, or malformed readback.
pub fn execute_silu_swiglu_unattested(
    device: &cubecl::Device,
    request: SiluSwiGluHostRequest<'_>,
) -> Result<SiluSwiGluResult, CubeClGraphError> {
    let client = device.client();
    let inputs = GatedInputs::upload(&client, request)?;
    let silu = execute_silu_forward(&client, request, &inputs.gate_projection)?;
    let gated_activation = execute_swiglu_forward(&client, request, &inputs, &silu.tensor)?;
    let branch_gradients = execute_swiglu_backward(&client, request, &inputs, &silu.tensor)?;
    let gate_projection_gradient = execute_silu_backward(
        &client,
        request,
        &inputs.gate_projection,
        &branch_gradients.silu_gate_gradient.tensor,
    )?;
    Ok(SiluSwiGluResult {
        shape: request.shape.shared().clone(),
        silu_gate: silu.values,
        gated_activation,
        up_projection_gradient: branch_gradients.up_projection_gradient,
        silu_gate_gradient: branch_gradients.silu_gate_gradient.values,
        gate_projection_gradient,
    })
}

struct GatedInputs {
    up_projection: TensorHandle,
    gate_projection: TensorHandle,
    result_gradient: TensorHandle,
}

impl GatedInputs {
    fn upload(
        client: &Client,
        request: SiluSwiGluHostRequest<'_>,
    ) -> Result<Self, CubeClGraphError> {
        let dimensions = request.shape.matrix_dimensions();
        Ok(Self {
            up_projection: upload_tensor(client, &dimensions, request.up_projection)?,
            gate_projection: upload_tensor(client, &dimensions, request.gate_projection)?,
            result_gradient: upload_tensor(client, &dimensions, request.result_gradient)?,
        })
    }
}

fn execute_silu_forward(
    client: &Client,
    request: SiluSwiGluHostRequest<'_>,
    gate_projection: &TensorHandle,
) -> Result<CheckedTensor, CubeClGraphError> {
    let dimensions = request.shape.matrix_dimensions();
    let sigmoid = empty_tensor(client, CubeClGraphStage::SigmoidGate, &dimensions)?;
    let silu = empty_tensor(client, CubeClGraphStage::SiluGate, &dimensions)?;
    kernel::launch_silu_forward(
        client,
        request.shape.element_count(),
        gate_projection,
        &sigmoid,
        &silu,
    )?;
    read_checked(
        client,
        sigmoid,
        CubeClGraphStage::SigmoidGate,
        request.shape.element_count(),
    )?;
    read_check_and_reload(client, silu, CubeClGraphStage::SiluGate, &dimensions)
}

fn execute_swiglu_forward(
    client: &Client,
    request: SiluSwiGluHostRequest<'_>,
    inputs: &GatedInputs,
    silu_gate: &TensorHandle,
) -> Result<Vec<f32>, CubeClGraphError> {
    let dimensions = request.shape.matrix_dimensions();
    let gated = empty_tensor(client, CubeClGraphStage::GatedActivation, &dimensions)?;
    kernel::launch_swiglu_forward(
        client,
        request.shape.element_count(),
        &inputs.up_projection,
        silu_gate,
        &gated,
    )?;
    read_checked(
        client,
        gated,
        CubeClGraphStage::GatedActivation,
        request.shape.element_count(),
    )
}

struct BranchGradients {
    up_projection_gradient: Vec<f32>,
    silu_gate_gradient: CheckedTensor,
}

fn execute_swiglu_backward(
    client: &Client,
    request: SiluSwiGluHostRequest<'_>,
    inputs: &GatedInputs,
    silu_gate: &TensorHandle,
) -> Result<BranchGradients, CubeClGraphError> {
    let dimensions = request.shape.matrix_dimensions();
    let up_gradient = empty_tensor(client, CubeClGraphStage::UpProjectionGradient, &dimensions)?;
    let silu_gradient = empty_tensor(client, CubeClGraphStage::SiluGateGradient, &dimensions)?;
    kernel::launch_swiglu_backward(
        client,
        request.shape.element_count(),
        &inputs.up_projection,
        silu_gate,
        &inputs.result_gradient,
        &up_gradient,
        &silu_gradient,
    )?;
    let up_projection_gradient = read_checked(
        client,
        up_gradient,
        CubeClGraphStage::UpProjectionGradient,
        request.shape.element_count(),
    )?;
    let silu_gate_gradient = read_check_and_reload(
        client,
        silu_gradient,
        CubeClGraphStage::SiluGateGradient,
        &dimensions,
    )?;
    Ok(BranchGradients {
        up_projection_gradient,
        silu_gate_gradient,
    })
}

fn execute_silu_backward(
    client: &Client,
    request: SiluSwiGluHostRequest<'_>,
    gate_projection: &TensorHandle,
    silu_gate_gradient: &TensorHandle,
) -> Result<Vec<f32>, CubeClGraphError> {
    let dimensions = request.shape.matrix_dimensions();
    let gradient = empty_tensor(
        client,
        CubeClGraphStage::GateProjectionGradient,
        &dimensions,
    )?;
    kernel::launch_silu_backward(
        client,
        request.shape.element_count(),
        gate_projection,
        silu_gate_gradient,
        &gradient,
    )?;
    read_checked(
        client,
        gradient,
        CubeClGraphStage::GateProjectionGradient,
        request.shape.element_count(),
    )
}
