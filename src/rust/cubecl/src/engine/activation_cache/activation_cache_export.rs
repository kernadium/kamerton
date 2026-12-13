//! rust_cubecl's persisted activation cache, export half: the retained forward state of one live
//! unconsumed authority read as TensorPack records, each in its own storage (bf16 as exact
//! encodings), with the metadata records.

use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, ElementDataType};
use kamerton_tensorpack::TensorRecord;
use std::sync::Arc;

use super::activation_cache_codec::{
    device_dimensions, expected_slots, numeric_mode, record, storage,
};
use super::activation_cache_inventory::{METADATA, SCHEMA, SNAPSHOT_TYPE, Slot};
use super::forward_state::{ForwardState, OutputForwardState, ResidentTensor, RmsForwardState};
use super::graph_storage::GraphStorageDataType;
use super::{CubeClActivationCacheError, CubeClGraphForwardResult, InitializedCubeClEngine};
use crate::CubeClGraphStage;

type CacheError = CubeClActivationCacheError;

/// Exports the live unconsumed forward authority `forward` of `engine` as rust_cubecl's complete cache
/// records, bound to the admitted configuration `configuration_sha256`.
///
/// # Errors
///
/// Refuses without a matching unconsumed authority, on a retained-state mismatch, or when a device
/// readback or record encoding fails.
pub fn export_activation_cache(
    engine: &InitializedCubeClEngine,
    forward: &CubeClGraphForwardResult,
    configuration_sha256: &str,
) -> Result<Vec<TensorRecord>, CacheError> {
    let state = engine
        .forward_state
        .as_ref()
        .filter(|state| Arc::ptr_eq(state, &forward.state))
        .ok_or(CacheError::ForwardAuthority)?;
    let cache = engine
        .activation_cache
        .as_ref()
        .filter(|cache| cache.remaining() == cache.len())
        .ok_or(CacheError::ForwardAuthority)?;
    let slots = expected_slots(engine, state.workload)?;
    let residents = residents(state);
    if residents.len() != slots.len() {
        return Err(CacheError::Inventory);
    }
    let mut records = Vec::with_capacity(slots.len() + METADATA.len());
    for (slot, resident) in slots.iter().zip(residents) {
        records.push(export_tensor(engine, slot, resident)?);
    }
    let text = [
        state.batch_identity.clone(),
        SCHEMA.to_owned(),
        configuration_sha256.to_owned(),
        cache.invocation_identities().join("\n"),
        numeric_mode(engine.graph_storage).to_owned(),
        state.parameter_generation_id.as_str().to_owned(),
        ENGINE_PROTOCOL_CONTRACT_ID.to_owned(),
        SNAPSHOT_TYPE.to_owned(),
    ];
    for (name, value) in METADATA.iter().zip(text) {
        let length = u64::try_from(value.len()).map_err(|_| CacheError::Metadata)?;
        records.push(record(
            name,
            ElementDataType::Unsigned8,
            vec![length],
            value.into_bytes(),
        )?);
    }
    Ok(records)
}

fn normalization(rms: &RmsForwardState) -> [&ResidentTensor; 4] {
    [
        &rms.normalization_scale,
        &rms.mean_square,
        &rms.inverse_root_mean_square,
        &rms.normalized,
    ]
}

/// Every retained tensor of `state`, in inventory order.
fn residents(state: &ForwardState) -> Vec<&ResidentTensor> {
    let mut all = vec![
        &state.input,
        &state.input_projection_compute_weight,
        &state.input_projection,
    ];
    for block in &state.blocks {
        all.extend(normalization(&block.normalization));
        all.extend([
            &block.up_projection_compute_weight,
            &block.up_projection,
            &block.gate_projection_compute_weight,
            &block.gate_projection,
            &block.silu_gate,
            &block.gated_activation,
            &block.down_projection_compute_weight,
            &block.down_projection,
            &block.next_residual_stream,
        ]);
    }
    all.extend(normalization(&state.final_normalization));
    match &state.output {
        OutputForwardState::Biasless {
            compute_weight,
            prediction,
        } => {
            all.extend([compute_weight, prediction]);
        }
        OutputForwardState::Biased {
            compute_weight,
            projection,
            prediction,
        } => {
            all.extend([compute_weight, projection, prediction]);
        }
    }
    all
}

fn export_tensor(
    engine: &InitializedCubeClEngine,
    slot: &Slot,
    resident: &ResidentTensor,
) -> Result<TensorRecord, CacheError> {
    let storage = storage(engine.graph_storage, slot);
    if resident.storage_data_type() != storage || resident.shape().dimensions() != slot.dimensions {
        return Err(CacheError::Inventory);
    }
    let dimensions = device_dimensions(&slot.dimensions)?;
    let values = storage
        .read_as_binary32(
            &engine.client,
            resident.tensor(),
            &dimensions,
            CubeClGraphStage::Prediction,
        )
        .map_err(|error| CacheError::Forward(error.into()))?;
    let (data_type, payload) = match storage {
        GraphStorageDataType::Binary32 => (
            ElementDataType::Binary32,
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        GraphStorageDataType::BFloat16 => (ElementDataType::BFloat16, bfloat16_bytes(&values)?),
    };
    record(&slot.name, data_type, slot.dimensions.clone(), payload)
}

/// The exact bf16 encodings of widened bf16 values; any other value is a retained-state mismatch.
fn bfloat16_bytes(values: &[f32]) -> Result<Vec<u8>, CacheError> {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for value in values {
        let [low, next, upper, top] = value.to_le_bytes();
        if low != 0 || next != 0 {
            return Err(CacheError::Inventory);
        }
        bytes.extend([upper, top]);
    }
    Ok(bytes)
}
