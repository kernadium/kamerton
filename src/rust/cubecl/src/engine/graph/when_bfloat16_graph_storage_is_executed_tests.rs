//! Declared bf16 graph stores and the final loss boundary through the CubeCL host runtime.

use super::bfloat16_graph_assertions::*;

use crate::golden;

use std::error::Error;

use cubecl::cpu::CpuDevice;
use cubecl::prelude::Scalar;
use kamerton_configuration::LossIdentity;
use kamerton_contracts::v1::TensorShape;

use super::forward_state::OutputForwardState;
use super::graph_storage::GraphStorageDataType;
use super::test_support::bfloat16_configuration_with_loss;
use super::{CubeClGraphTarget, backward, capture_parameters, forward, initialize};
use crate::{CubeClGraphStage, TensorPackResourceBudget, TensorRecord, read_tensor_pack};

#[test]
fn should_store_input_projection_forward_and_reverse_as_bfloat16_on_the_host()
-> Result<(), Box<dyn Error>> {
    // Given: a bf16 graph request and one value that lies exactly halfway between bf16 values.
    let configuration =
        bfloat16_configuration_with_loss(1, 1, 1, 1, 1, true, LossIdentity::MeanSquaredError)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let shape = TensorShape::new(&[1, 1])?;
    let input = 1.0_f32 + 1.0_f32 / 256.0_f32;
    let master_weight = read_binary32(
        engine
            .parameter_registry()
            .get("input_projection.weight")
            .ok_or("missing input-projection master")?
            .tensor(),
        &engine,
    )?[0];

    // When: the complete graph runs forward and then reverses the same authority once.
    let forward_result = forward(&mut engine, workload, &shape, &[input], "bf16-boundary")?;
    assert_bfloat16_forward_storage(&engine, &forward_result.state, input, master_weight)?;
    let reverse = backward(
        &mut engine,
        &forward_result,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &shape,
            values: &[0.0],
        },
        "bf16-boundary",
    )?;

    // Then: the activation gradient is bf16 while every master and parameter gradient is fp32.
    assert_bfloat16_reverse_storage(&engine, &reverse)?;
    assert!(
        reverse
            .gradient_registry()
            .get("output_projection.bias")
            .is_some()
    );
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[test]
fn should_execute_multiblock_bfloat16_residual_path_on_the_host() -> Result<(), Box<dyn Error>> {
    // Given: a nontrivial two-block bf16 graph with a biased output head.
    let configuration =
        bfloat16_configuration_with_loss(2, 3, 4, 2, 2, true, LossIdentity::MeanSquaredError)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let input_shape = TensorShape::new(&[1, 2])?;
    let target_shape = TensorShape::new(&[1, 2])?;

    // When: the composed graph executes through both residual blocks and reverses once.
    let forward_result = forward(
        &mut engine,
        workload,
        &input_shape,
        &[0.25, -0.75],
        "bf16-multiblock",
    )?;
    assert_eq!(forward_result.state.blocks.len(), 2);
    for block in &forward_result.state.blocks {
        assert_bfloat16_block_storage(block);
    }
    let reverse = backward(
        &mut engine,
        &forward_result,
        &CubeClGraphTarget::MeanSquaredError {
            shape: &target_shape,
            values: &[0.5, -0.25],
        },
        "bf16-multiblock",
    )?;

    // Then: public values are finite and bf16-exact, gradients are fp32, the authority is spent.
    for value in forward_result
        .output_values()
        .iter()
        .chain(reverse.input_gradient_values())
    {
        assert!(value.is_finite());
        assert_eq!(value.to_bits() & 0xFFFF, 0);
    }
    assert!(
        reverse
            .gradient_registry()
            .entries()
            .iter()
            .all(|entry| entry.tensor().dtype == f32::elem_type_native())
    );
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[test]
fn should_store_biasless_head_and_final_gradient_when_bfloat16_cross_entropy_executes()
-> Result<(), Box<dyn Error>> {
    // Given: a bf16 graph with a biasless two-class head and cross-entropy loss.
    let configuration =
        bfloat16_configuration_with_loss(2, 3, 4, 2, 2, false, LossIdentity::SoftmaxCrossEntropy)?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;
    let mut engine = initialize(
        &cubecl::Device::Cpu(CpuDevice),
        &crate::engine::test_support::initialization_configuration(&configuration)?,
        &crate::engine::test_support::initialization_input(0)?,
    )?;
    let input_shape = TensorShape::new(&[1, 2])?;
    let class_shape = TensorShape::new(&[1])?;

    // When: the final head and fp32 loss boundary execute before one bf16 gradient store.
    let forward_result = forward(
        &mut engine,
        workload,
        &input_shape,
        &[0.25, -0.75],
        "bf16-cross-entropy",
    )?;
    let OutputForwardState::Biasless {
        compute_weight,
        prediction,
    } = &forward_result.state.output
    else {
        return Err("expected biasless output head".into());
    };
    assert_eq!(
        compute_weight.storage_data_type(),
        GraphStorageDataType::BFloat16
    );
    assert_eq!(
        prediction.storage_data_type(),
        GraphStorageDataType::BFloat16
    );
    let reverse = backward(
        &mut engine,
        &forward_result,
        &CubeClGraphTarget::SoftmaxCrossEntropy {
            shape: &class_shape,
            class_index: &[0],
        },
        "bf16-cross-entropy",
    )?;

    // Then: public values are finite, the input gradient is stored bf16, and no bias exists.
    assert!(
        forward_result
            .output_values()
            .iter()
            .all(|value| value.is_finite())
    );
    assert!(reverse.loss().is_finite());
    assert_bfloat16_reverse_storage(&engine, &reverse)?;
    assert!(
        reverse
            .gradient_registry()
            .get("output_projection.bias")
            .is_none()
    );
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[test]
fn should_store_the_golden_effective_input_encodings_when_bfloat16_forward_stores_the_logical_input()
-> Result<(), Box<dyn Error>> {
    // Given: the golden parameters, the complete logical fp32 input and its bit-defined bf16
    // effective input; one forward authority per batch row, as each forward is one-use.
    let configuration =
        bfloat16_configuration_with_loss(64, 64, 170, 2, 64, true, LossIdentity::MeanSquaredError)?;
    let parameters = golden::read_current_golden_artifact(
        std::path::Path::new(crate::TEST_REPOSITORY_ROOT),
        "1a",
        "bf16",
        "initial_parameters",
    )?;
    let logical = binary32(&golden_record("logical_input")?);
    let effective = golden_record("effective_input")?;
    let workload = *configuration.workload_configuration().ok_or("workload")?;

    // When: forward performs the input's first declared store for each of the four batch rows.
    let mut stored = Vec::with_capacity(effective.payload().len());
    for (index, row) in logical.as_chunks::<64>().0.iter().enumerate() {
        let mut engine = capture_parameters(
            &cubecl::Device::Cpu(CpuDevice),
            &configuration,
            &parameters,
            u64::try_from(parameters.len())?,
            &kamerton_cryptography::sha256_hex(&parameters),
        )?;
        let shape = TensorShape::new(&[1, 64])?;
        let result = forward(&mut engine, workload, &shape, row, &format!("row-{index}"))?;
        let bytes = engine
            .client()
            .read_one(result.state.input.tensor().handle.clone())?;
        stored.extend_from_slice(&bytes[..]);
    }

    // Then: all 256 stored encodings equal the golden effective input byte for byte.
    assert_eq!(logical.len(), 256);
    assert_eq!(&stored[..], effective.payload());
    Ok(())
}

#[test]
fn should_store_the_golden_effective_target_encodings_when_the_mse_target_is_stored_as_bfloat16()
-> Result<(), Box<dyn Error>> {
    // Given: the golden logical fp32 MSE target and its bit-defined bf16 effective target.
    let client = cubecl::Device::Cpu(CpuDevice).client();
    let logical = golden_record("logical_target")?;
    let effective = golden_record("effective_target")?;

    // When: the loss boundary's bf16 store rounds the complete target once.
    let stored = GraphStorageDataType::BFloat16.upload(
        &client,
        &[4, 64],
        &binary32(&logical),
        CubeClGraphStage::MeanSquaredErrorDifference,
    )?;

    // Then: the stored bytes equal the golden effective-target encodings byte for byte.
    let bytes = client.read_one(stored.handle)?;
    assert_eq!(&bytes[..], effective.payload());
    Ok(())
}

fn golden_record(role: &str) -> Result<TensorRecord, Box<dyn Error>> {
    let bytes = golden::read_current_golden_artifact(
        std::path::Path::new(crate::TEST_REPOSITORY_ROOT),
        "1a",
        "bf16",
        role,
    )?;
    let extent = u64::try_from(bytes.len())?;
    let budget = TensorPackResourceBudget::new(extent, 4, extent);
    let mut records = read_tensor_pack(&bytes, &kamerton_cryptography::sha256_hex(&bytes), budget)?;
    Ok(records.pop().ok_or("golden record is absent")?)
}

fn binary32(record: &TensorRecord) -> Vec<f32> {
    record
        .payload()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}
