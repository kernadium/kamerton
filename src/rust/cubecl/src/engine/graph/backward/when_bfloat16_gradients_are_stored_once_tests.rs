//! NUMERICS-001 single-store discriminator for the bf16 SwiGLU reverse.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use half::bf16;
use kamerton_contracts::v1::TensorShape;

use super::super::forward_state::ResidentTensor;
use super::super::graph_storage_assertions::{
    read_bfloat16 as read, upload_bfloat16_scalar as stored,
};
use super::operations::gated_backward;
use crate::CubeClGraphStage;
use crate::graph_support::{PassStatus, empty_tensor, upload_tensor};
use crate::silu_swiglu::kernel as gated_kernel;

#[test]
fn should_store_each_gated_gradient_once_when_bfloat16_block_reverses() -> Result<(), Box<dyn Error>>
{
    // Given: stored operands for which storing upstream*up before the derivative changes bits.
    let client = cubecl::Device::Cpu(CpuDevice).client();
    let (up, gate, upstream) = (-3.9375_f32, -4.0_f32, -3.6875_f32);
    let sigmoid = {
        let exponential = gate.exp();
        exponential / (1.0 + exponential)
    };
    let wide_silu = gate * sigmoid;
    let derivative = sigmoid + (gate * sigmoid) * (1.0 - sigmoid);
    let one_store = bf16::from_f32((upstream * up) * derivative);
    let premature_store = bf16::from_f32(f32::from(bf16::from_f32(upstream * up)) * derivative);
    assert_ne!(one_store, premature_store);
    let wide_gate = upload_tensor(&client, &[1, 1], &[gate])?;
    let silu = empty_tensor(&client, CubeClGraphStage::SiluGate, &[1, 1])?;
    let sigmoid_gate = empty_tensor(&client, CubeClGraphStage::SigmoidGate, &[1, 1])?;
    gated_kernel::launch_silu_forward(&client, 1, &wide_gate, &sigmoid_gate, &silu)?;
    let silu = ResidentTensor::binary32(TensorShape::new(&[1, 1])?, silu);

    // When: the reverse evaluates both gradients wide and stores each once.
    let status = PassStatus::default();
    let gradients = gated_backward(
        &client,
        &status,
        &stored(&client, up)?,
        &stored(&client, gate)?,
        &silu,
        &stored(&client, upstream)?,
    )?;
    status.finish(&client)?;

    // Then: the gate gradient is the one-store encoding and the up gradient uses the wide SiLU.
    assert_eq!(
        read(&client, gradients.gate_projection.tensor())?,
        [one_store]
    );
    assert_eq!(
        read(&client, gradients.up_projection.tensor())?,
        [bf16::from_f32(upstream * wide_silu)]
    );
    Ok(())
}
