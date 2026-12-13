//! NUMERICS-001 single-store discriminators for the bf16 forward operators.

use std::error::Error;

use cubecl::cpu::CpuDevice;
use half::bf16;
use kamerton_contracts::v1::DenseProjectionShape;

use super::super::graph_storage::GraphStorageDataType;
use super::super::graph_storage_assertions::{
    read_bfloat16 as read, upload_bfloat16_scalar as stored,
};
use super::operations::{add_bias, silu, swiglu};
use crate::CubeClGraphStage;
use crate::graph_support::{PassStatus, empty_tensor, upload_tensor};
use crate::library_matmul::{self, MatrixOperand};

#[test]
fn should_add_the_bias_to_the_wide_projection_before_its_one_store_when_bfloat16_head_executes()
-> Result<(), Box<dyn Error>> {
    // Given: operands for which rounding the pre-bias projection changes the stored prediction.
    let client = cubecl::Device::Cpu(CpuDevice).client();
    let (input, weight, bias) = (bits(0x3E07), bits(0x3E4D), bits(0x3E8F));
    let one_store = bf16::from_f32((input * weight) + bias);
    let two_stores = bf16::from_f32(f32::from(bf16::from_f32(input * weight)) + bias);
    assert_ne!(one_store, two_stores);
    let shape = DenseProjectionShape::new(1, 1, 1)?;
    let wide = empty_tensor(&client, CubeClGraphStage::OutputProjection, &[1, 1])?;
    // The graph's own projection route computes the wide value input x weight^T.
    library_matmul::multiply(
        &client,
        MatrixOperand::Stored(&upload_tensor(&client, &[1, 1], &[input])?),
        MatrixOperand::Transposed(&upload_tensor(&client, &[1, 1], &[weight])?),
        &wide,
    )?;

    // When: the head adds the rounded-in bias to the wide dot product and stores the prediction.
    let prediction = add_bias(
        &client,
        &shape,
        &wide,
        &upload_tensor(&client, &[1], &[bias])?,
        GraphStorageDataType::BFloat16,
    )?;

    // Then: exactly the one-store encoding is retained, not the two-store one.
    assert_eq!(
        prediction.storage_data_type(),
        GraphStorageDataType::BFloat16
    );
    assert_eq!(read(&client, prediction.tensor())?, [one_store]);
    Ok(())
}

#[test]
fn should_store_the_gated_activation_once_when_bfloat16_swiglu_executes()
-> Result<(), Box<dyn Error>> {
    // Given: stored up and gate values for which a rounded SiLU handoff changes the result.
    let client = cubecl::Device::Cpu(CpuDevice).client();
    let (up, gate) = (bits(0x3F81), bits(0xBF87));
    let wide_silu = gate * kamerton_device_support::test_support::stable_sigmoid(gate);
    let one_store = bf16::from_f32(up * wide_silu);
    let rounded_handoff = bf16::from_f32(up * f32::from(bf16::from_f32(wide_silu)));
    assert_ne!(one_store, rounded_handoff);
    let up = stored(&client, up)?;
    let gate = stored(&client, gate)?;

    // When: SiLU is evaluated from the stored gate and SwiGLU stores its product.
    let status = PassStatus::default();
    let silu_gate = silu(&client, &status, &gate)?;
    let gated = swiglu(&client, &status, &up, &silu_gate)?;
    status.finish(&client)?;

    // Then: SiLU stays wide binary32 and the gated activation is the one-store encoding.
    assert_eq!(
        silu_gate.storage_data_type(),
        GraphStorageDataType::Binary32
    );
    assert_eq!(read(&client, gated.tensor())?, [one_store]);
    Ok(())
}

fn bits(encoding: u16) -> f32 {
    f32::from(bf16::from_bits(encoding))
}
