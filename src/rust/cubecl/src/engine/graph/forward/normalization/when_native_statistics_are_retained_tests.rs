//! Actual resident fp32 statistics for a BF16 graph, with non-BF16-exact values.

use super::super::super::graph_storage::GraphStorageDataType;
use super::*;
use cubecl::frontend::Scalar;
use std::error::Error;

#[test]
fn should_keep_native_statistics_binary32_when_bfloat16_operands_require_nonexact_statistics()
-> Result<(), Box<dyn Error>> {
    // Given: actual BF16 stores, not a binary32 route relabelled as BF16.
    let client = cubecl::Device::Cpu(cubecl::cpu::CpuDevice).client();
    let residual_shape = TensorShape::new(&[1, 3])?;
    let storage = GraphStorageDataType::BFloat16;
    let residual = ResidentTensor::new(
        residual_shape,
        storage.upload(
            &client,
            &[1, 3],
            &[1.0, 0.375, 0.625],
            CubeClGraphStage::RmsNormalized,
        )?,
        storage,
    );
    let scale = crate::graph_support::upload_tensor(&client, &[3], &[1.0; 3])?;
    let logits_shape = TensorShape::new(&[1, 2])?;
    let logits = storage.upload(
        &client,
        &[1, 2],
        &[0.0, -0.375],
        CubeClGraphStage::SoftmaxProbability,
    )?;
    let wide_logits = storage.widen_to_binary32(
        &client,
        &logits,
        &[1, 2],
        CubeClGraphStage::SoftmaxProbability,
    )?;
    // When: the actual graph loss and RMS producers make their stored statistics.
    let status = PassStatus::default();
    let probability = crate::softmax_cross_entropy::execute_graph_loss_deferred(
        &client,
        &status,
        RankTwoHostShape::new(&logits_shape, CubeClGraphTensorRole::Logits)?,
        &wide_logits,
        &[0],
    )?
    .probability;
    status.finish(&client)?;
    let norm = rms_norm(&client, &residual, &scale, 0.00001)?;
    assert_eq!(
        norm.mean_square.storage_data_type(),
        GraphStorageDataType::Binary32
    );
    assert_eq!(
        norm.inverse_root_mean_square.storage_data_type(),
        GraphStorageDataType::Binary32
    );
    // Then: dtype AND actual low bits discriminate against a forbidden BF16 statistics store.
    for tensor in [
        &probability,
        norm.mean_square.tensor(),
        norm.inverse_root_mean_square.tensor(),
    ] {
        assert_eq!(tensor.dtype, f32::elem_type_native());
        let bytes = client.read_one(tensor.handle.clone())?;
        assert!(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .all(|word| f32::from_le_bytes(*word).to_bits() & 0xffff != 0)
        );
    }
    Ok(())
}
