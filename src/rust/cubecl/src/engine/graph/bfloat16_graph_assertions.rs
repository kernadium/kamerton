//! Exact retained bf16 forward/reverse storage assertions on the host runtime.

use super::forward_state::OutputForwardState;
use super::graph_storage::GraphStorageDataType;
use super::{CubeClGraphBackwardResult, InitializedCubeClEngine};
use cubecl::prelude::Scalar;
use cubecl::{CubeElement, std::tensor::TensorHandle};
use half::bf16;
use std::error::Error;

/// Asserts the declared stores of a 1x1 bf16 graph and its exact first-boundary bits.
pub(super) fn assert_bfloat16_forward_storage(
    engine: &InitializedCubeClEngine,
    state: &super::forward_state::ForwardState,
    input: f32,
    master_weight: f32,
) -> Result<(), Box<dyn Error>> {
    for tensor in [
        &state.input,
        &state.input_projection_compute_weight,
        &state.input_projection,
        &state.final_normalization.normalized,
    ] {
        assert_eq!(tensor.storage_data_type(), GraphStorageDataType::BFloat16);
    }
    let stored_input = read_bfloat16(state.input.tensor(), engine)?;
    let stored_weight = read_bfloat16(state.input_projection_compute_weight.tensor(), engine)?;
    let stored_projection = read_bfloat16(state.input_projection.tensor(), engine)?;
    let expected_input = bf16::from_f32(input);
    let expected_weight = bf16::from_f32(master_weight);
    let expected_projection =
        bf16::from_f32(f32::from(expected_input) * f32::from(expected_weight));
    assert_eq!(stored_input, [expected_input]);
    assert_eq!(stored_weight, [expected_weight]);
    assert_eq!(stored_projection, [expected_projection]);
    assert_bfloat16_block_storage(&state.blocks[0]);
    let OutputForwardState::Biased {
        compute_weight,
        projection,
        prediction,
    } = &state.output
    else {
        return Err("expected biased output head".into());
    };
    assert_eq!(
        compute_weight.storage_data_type(),
        GraphStorageDataType::BFloat16
    );
    assert_eq!(
        projection.storage_data_type(),
        GraphStorageDataType::Binary32
    );
    assert_eq!(
        prediction.storage_data_type(),
        GraphStorageDataType::BFloat16
    );
    Ok(())
}

/// Asserts every declared block store in bf16, SiLU as wide scratch and binary32 statistics.
pub(super) fn assert_bfloat16_block_storage(block: &super::forward_state::BlockForwardState) {
    for tensor in [
        &block.normalization.normalization_scale,
        &block.normalization.normalized,
        &block.up_projection_compute_weight,
        &block.up_projection,
        &block.gate_projection_compute_weight,
        &block.gate_projection,
        &block.gated_activation,
        &block.down_projection_compute_weight,
        &block.down_projection,
        &block.next_residual_stream,
    ] {
        assert_eq!(tensor.storage_data_type(), GraphStorageDataType::BFloat16);
    }
    for tensor in [
        &block.silu_gate,
        &block.normalization.mean_square,
        &block.normalization.inverse_root_mean_square,
    ] {
        assert_eq!(tensor.storage_data_type(), GraphStorageDataType::Binary32);
    }
}

/// Asserts the bf16 input-gradient store and binary32 parameters and parameter gradients.
pub(super) fn assert_bfloat16_reverse_storage(
    engine: &InitializedCubeClEngine,
    reverse: &CubeClGraphBackwardResult,
) -> Result<(), Box<dyn Error>> {
    let stored_input_gradient = read_bfloat16(reverse.input_gradient_tensor(), engine)?;
    assert_eq!(
        stored_input_gradient.len(),
        reverse.input_gradient_values().len()
    );
    for (stored, published) in stored_input_gradient
        .iter()
        .zip(reverse.input_gradient_values())
    {
        assert_eq!(f32::from(*stored).to_bits(), published.to_bits());
    }
    assert!(
        engine
            .parameter_registry()
            .entries()
            .iter()
            .all(|entry| entry.tensor().dtype == f32::elem_type_native())
    );
    assert!(
        reverse
            .gradient_registry()
            .entries()
            .iter()
            .all(|entry| entry.tensor().dtype == f32::elem_type_native())
    );
    Ok(())
}

/// Reads the exact 16-bit encodings of one stored bf16 tensor.
pub(super) fn read_bfloat16(
    tensor: &TensorHandle,
    engine: &InitializedCubeClEngine,
) -> Result<Vec<bf16>, Box<dyn Error>> {
    let bytes = engine.client().read_one(tensor.handle.clone())?;
    Ok(bf16::from_bytes(&bytes).to_vec())
}

pub(super) fn read_binary32(
    tensor: &TensorHandle,
    engine: &InitializedCubeClEngine,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = engine.client().read_one(tensor.handle.clone())?;
    Ok(f32::from_bytes(&bytes).to_vec())
}
