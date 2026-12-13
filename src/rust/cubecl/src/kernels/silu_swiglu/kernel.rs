//! Project-owned manual CubeCL kernels for SiLU/SwiGLU forward and backward.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::graph_support::{GraphDispatchGeometry, flush};
use crate::{CubeClGraphError, CubeClGraphStage};

#[cube]
fn stable_sigmoid(value: f32) -> f32 {
    // Original spec §4: sigmoid(x) = 1 / (1 + exp(-x)); the negative arm avoids exp overflow.
    if value >= 0.0_f32 {
        1.0_f32 / (1.0_f32 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0_f32 + exponential)
    }
}

#[cube(launch)]
fn silu_forward_kernel<Storage: Float>(
    gate_projection: &Tensor<Storage>,
    sigmoid_gate: &mut Tensor<Storage>,
    silu_gate: &mut Tensor<Storage>,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= silu_gate.len() {
        terminate!();
    }
    let gate = f32::cast_from(gate_projection[element_index]);
    let sigmoid = stable_sigmoid(gate);
    // Original spec §4: SiLU(gate) = gate * sigmoid(gate), then the declared storage cast.
    sigmoid_gate[element_index] = Storage::cast_from(sigmoid);
    silu_gate[element_index] = Storage::cast_from(gate * sigmoid);
}

#[cube(launch)]
fn swiglu_forward_kernel<Storage: Float>(
    up_projection: &Tensor<Storage>,
    silu_gate: &Tensor<Storage>,
    gated_activation: &mut Tensor<Storage>,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= gated_activation.len() {
        terminate!();
    }
    let up = f32::cast_from(up_projection[element_index]);
    let silu = f32::cast_from(silu_gate[element_index]);
    // Original spec §4: gated = up * SiLU(gate); no intervening arithmetic reassociation.
    gated_activation[element_index] = Storage::cast_from(up * silu);
}

#[cube(launch)]
fn swiglu_backward_kernel(
    up_projection: &Tensor<f32>,
    silu_gate: &Tensor<f32>,
    result_gradient: &Tensor<f32>,
    up_projection_gradient: &mut Tensor<f32>,
    silu_gate_gradient: &mut Tensor<f32>,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= up_projection_gradient.len() {
        terminate!();
    }
    let gradient = result_gradient[element_index];
    // Original spec §4 reverse: d_up = d_gated * SiLU(gate), d_silu = d_gated * up.
    up_projection_gradient[element_index] = gradient * silu_gate[element_index];
    silu_gate_gradient[element_index] = gradient * up_projection[element_index];
}

#[cube(launch)]
fn silu_backward_kernel(
    gate_projection: &Tensor<f32>,
    silu_gate_gradient: &Tensor<f32>,
    gate_projection_gradient: &mut Tensor<f32>,
) {
    let element_index = ABSOLUTE_POS;
    if element_index >= gate_projection_gradient.len() {
        terminate!();
    }
    let gate = gate_projection[element_index];
    let sigmoid = stable_sigmoid(gate);
    // Original spec §4 reverse: SiLU'(gate) = sigmoid + gate * sigmoid * (1 - sigmoid).
    let derivative = sigmoid + (gate * sigmoid) * (1.0_f32 - sigmoid);
    gate_projection_gradient[element_index] = silu_gate_gradient[element_index] * derivative;
}

pub(crate) fn launch_silu_forward(
    client: &Client,
    element_count: usize,
    gate_projection: &TensorHandle,
    sigmoid_gate: &TensorHandle,
    silu_gate: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(client, CubeClGraphStage::SiluGate, element_count)?;
    silu_forward_kernel::launch::<f32>(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        gate_projection.clone().into_arg(),
        sigmoid_gate.clone().into_arg(),
        silu_gate.clone().into_arg(),
    );
    flush(client, "SiLU forward flush")
}

pub(crate) fn launch_swiglu_forward(
    client: &Client,
    element_count: usize,
    up_projection: &TensorHandle,
    silu_gate: &TensorHandle,
    gated_activation: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(client, CubeClGraphStage::GatedActivation, element_count)?;
    swiglu_forward_kernel::launch::<f32>(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        up_projection.clone().into_arg(),
        silu_gate.clone().into_arg(),
        gated_activation.clone().into_arg(),
    );
    flush(client, "SwiGLU forward flush")
}

pub(crate) fn launch_swiglu_backward(
    client: &Client,
    element_count: usize,
    up_projection: &TensorHandle,
    silu_gate: &TensorHandle,
    result_gradient: &TensorHandle,
    up_projection_gradient: &TensorHandle,
    silu_gate_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::UpProjectionGradient,
        element_count,
    )?;
    swiglu_backward_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        up_projection.clone().into_arg(),
        silu_gate.clone().into_arg(),
        result_gradient.clone().into_arg(),
        up_projection_gradient.clone().into_arg(),
        silu_gate_gradient.clone().into_arg(),
    );
    flush(client, "SwiGLU backward flush")
}

pub(crate) fn launch_silu_backward(
    client: &Client,
    element_count: usize,
    gate_projection: &TensorHandle,
    silu_gate_gradient: &TensorHandle,
    gate_projection_gradient: &TensorHandle,
) -> Result<(), CubeClGraphError> {
    let geometry = geometry(
        client,
        CubeClGraphStage::GateProjectionGradient,
        element_count,
    )?;
    silu_backward_kernel::launch(
        client,
        geometry.cube_count(),
        geometry.cube_dimension(),
        gate_projection.clone().into_arg(),
        silu_gate_gradient.clone().into_arg(),
        gate_projection_gradient.clone().into_arg(),
    );
    flush(client, "SiLU backward flush")
}

fn geometry(
    client: &Client,
    stage: CubeClGraphStage,
    element_count: usize,
) -> Result<GraphDispatchGeometry, CubeClGraphError> {
    GraphDispatchGeometry::for_stage(client, stage, element_count)
}
