//! rust_cubecl's persisted activation cache (PROTOCOL-001 `activation_cache_v1`), restored into a fresh
//! forward authority for exactly one backward; the export half is `activation_cache_export`.
//!
//! Restoration validates the complete inventory and every metadata value against
//! the restoring engine, uploads each tensor unchanged (a stored bf16 value widened and stored again
//! is itself), rebuilds the forward state and its invocation authority, and never runs forward.

use kamerton_configuration::WorkloadConfiguration;
use kamerton_contracts::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, ElementDataType, TensorShape, is_valid_execution_identifier,
};
use kamerton_tensorpack::{TensorName, TensorRecord};
use std::collections::BTreeMap;
use std::sync::Arc;

use super::activation_cache_inventory::{
    self as inventory, METADATA, SCHEMA, SNAPSHOT_TYPE, Slot, Storage,
};
use super::forward_state::{
    BlockForwardState, ForwardState, OutputForwardState, ResidentTensor, RmsForwardState,
};
use super::graph_storage::GraphStorageDataType;
use super::{
    CubeClActivationCache, CubeClActivationCacheError, CubeClGraphForwardResult,
    InitializedCubeClEngine,
};
use crate::CubeClGraphStage;

type CacheError = CubeClActivationCacheError;

/// Restores rust_cubecl's cache `records` into a fresh forward authority of `engine` for `workload` under
/// `configuration_sha256`, returning the authority and its batch identity.
///
/// # Errors
///
/// Refuses on an outstanding authority, a missing, extra or mistyped record, other metadata, another
/// configuration or generation, or a device upload or retained-state refusal; nothing is installed.
pub fn restore_activation_cache(
    engine: &mut InitializedCubeClEngine,
    workload: WorkloadConfiguration,
    configuration_sha256: &str,
    records: Vec<TensorRecord>,
) -> Result<(CubeClGraphForwardResult, String), CacheError> {
    if engine.forward_state.is_some() || engine.activation_cache.is_some() {
        return Err(CacheError::ForwardAuthority);
    }
    let mut named = BTreeMap::new();
    for record in records {
        if named
            .insert(record.name().as_str().to_owned(), record)
            .is_some()
        {
            return Err(CacheError::Inventory);
        }
    }
    let (batch, expected) = validate_metadata(engine, configuration_sha256, &mut named)?;
    let slots = expected_slots(engine, workload)?;
    let mut restored = Vec::with_capacity(slots.len());
    for slot in &slots {
        let record = named.remove(&slot.name).ok_or(CacheError::Inventory)?;
        restored.push(restore_tensor(engine, slot, &record)?);
    }
    if !named.is_empty() {
        return Err(CacheError::Inventory);
    }
    let state = assemble(engine, (workload, &batch), restored)?;
    state.validate()?;
    let cache =
        CubeClActivationCache::restored(state.parameter_generation_id.as_str(), &batch, expected);
    if state.expected_cache_record_count() != Some(cache.len()) {
        return Err(CacheError::Inventory);
    }
    let values = super::forward::publish_prediction(
        &engine.client,
        engine.completion(),
        state.prediction(),
    )?;
    let state = Arc::new(state);
    engine.activation_cache = Some(cache);
    engine.forward_state = Some(state.clone());
    Ok((CubeClGraphForwardResult { state, values }, batch))
}

/// Removes and validates the eight metadata records; returns the batch identity and the
/// invocation identities.
fn validate_metadata(
    engine: &InitializedCubeClEngine,
    configuration_sha256: &str,
    named: &mut BTreeMap<String, TensorRecord>,
) -> Result<(String, Vec<String>), CacheError> {
    let [
        batch,
        schema,
        configuration,
        identities,
        mode,
        generation,
        protocol,
        snapshot,
    ] = METADATA.map(|name| text(named.remove(name)));
    let fixed = [
        Some(SCHEMA),
        Some(numeric_mode(engine.graph_storage)),
        Some(ENGINE_PROTOCOL_CONTRACT_ID),
        Some(SNAPSHOT_TYPE),
    ]
    .map(|value| value.map(str::to_owned));
    if [schema, mode, protocol, snapshot] != fixed {
        return Err(CacheError::Metadata);
    }
    if configuration.as_deref() != Some(configuration_sha256)
        || generation.as_deref() != Some(engine.parameter_registry.generation_id().as_str())
    {
        return Err(CacheError::Binding);
    }
    let batch = batch
        .filter(|batch| is_valid_execution_identifier(batch))
        .ok_or(CacheError::Metadata)?;
    let expected = inventory::invocation_identities(&engine.model_configuration);
    let identities = identities.ok_or(CacheError::Metadata)?;
    if identities
        .split('\n')
        .ne(expected.iter().map(String::as_str))
    {
        return Err(CacheError::Metadata);
    }
    Ok((batch, expected))
}

pub(super) fn expected_slots(
    engine: &InitializedCubeClEngine,
    workload: WorkloadConfiguration,
) -> Result<Vec<Slot>, CacheError> {
    Ok(inventory::slots(
        &engine.model_configuration,
        workload,
        |name| {
            engine
                .parameter_registry
                .get(name)
                .map(|entry| entry.shape().dimensions().to_vec())
        },
    )?)
}

pub(super) fn storage(graph: GraphStorageDataType, slot: &Slot) -> GraphStorageDataType {
    match slot.storage {
        Storage::Graph => graph,
        Storage::Binary32 => GraphStorageDataType::Binary32,
    }
}

/// One restored tensor in its exact declared device storage.
struct Restored {
    resident: ResidentTensor,
}

fn restore_tensor(
    engine: &InitializedCubeClEngine,
    slot: &Slot,
    record: &TensorRecord,
) -> Result<Restored, CacheError> {
    let storage = storage(engine.graph_storage, slot);
    let data_type = match storage {
        GraphStorageDataType::Binary32 => ElementDataType::Binary32,
        GraphStorageDataType::BFloat16 => ElementDataType::BFloat16,
    };
    if record.data_type() != data_type || record.dimensions() != slot.dimensions {
        return Err(CacheError::Inventory);
    }
    let values = match storage {
        GraphStorageDataType::Binary32 => record
            .payload()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect::<Vec<_>>(),
        GraphStorageDataType::BFloat16 => record
            .payload()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[upper, top]| f32::from_le_bytes([0, 0, *upper, *top]))
            .collect(),
    };
    let dimensions = device_dimensions(&slot.dimensions)?;
    let tensor = storage
        .upload(
            &engine.client,
            &dimensions,
            &values,
            CubeClGraphStage::Prediction,
        )
        .map_err(|error| CacheError::Forward(error.into()))?;
    let shape = TensorShape::new(&slot.dimensions).map_err(|_| CacheError::Inventory)?;
    Ok(Restored {
        resident: ResidentTensor::new(shape, tensor, storage),
    })
}

/// Rebuilds the forward state from the restored tensors, consumed in inventory order.
fn assemble(
    engine: &InitializedCubeClEngine,
    (workload, batch): (WorkloadConfiguration, &str),
    restored: Vec<Restored>,
) -> Result<ForwardState, CacheError> {
    let mut next = restored.into_iter();
    let mut take = || next.next().ok_or(CacheError::Inventory);
    let (input, input_projection_compute_weight, input_projection) =
        (take()?.resident, take()?.resident, take()?.resident);
    let block_count = usize::try_from(engine.model_configuration.block_count())
        .map_err(|_| CacheError::Inventory)?;
    let mut blocks = Vec::with_capacity(block_count);
    for block_number in 0..block_count {
        let normalization = rms(&mut take)?;
        let mut resident = || take().map(|tensor| tensor.resident);
        blocks.push(BlockForwardState {
            block_number,
            normalization,
            up_projection_compute_weight: resident()?,
            up_projection: resident()?,
            gate_projection_compute_weight: resident()?,
            gate_projection: resident()?,
            silu_gate: resident()?,
            gated_activation: resident()?,
            down_projection_compute_weight: resident()?,
            down_projection: resident()?,
            next_residual_stream: resident()?,
        });
    }
    let final_normalization = rms(&mut take)?;
    let compute_weight = take()?.resident;
    let output = if engine.model_configuration.output_bias() {
        let projection = take()?.resident;
        OutputForwardState::Biased {
            compute_weight,
            projection,
            prediction: take()?.resident,
        }
    } else {
        OutputForwardState::Biasless {
            compute_weight,
            prediction: take()?.resident,
        }
    };
    Ok(ForwardState {
        workload,
        parameter_generation_id: engine.parameter_registry.generation_id().clone(),
        batch_identity: batch.to_owned(),
        input,
        input_projection_compute_weight,
        input_projection,
        blocks: blocks.into_boxed_slice(),
        final_normalization,
        output,
    })
}

fn rms(
    take: &mut impl FnMut() -> Result<Restored, CacheError>,
) -> Result<RmsForwardState, CacheError> {
    Ok(RmsForwardState {
        normalization_scale: take()?.resident,
        mean_square: take()?.resident,
        inverse_root_mean_square: take()?.resident,
        normalized: take()?.resident,
    })
}

pub(super) fn device_dimensions(dimensions: &[u64]) -> Result<Vec<usize>, CacheError> {
    dimensions
        .iter()
        .map(|dimension| usize::try_from(*dimension).map_err(|_| CacheError::Inventory))
        .collect()
}

pub(super) fn numeric_mode(storage: GraphStorageDataType) -> &'static str {
    match storage {
        GraphStorageDataType::Binary32 => "fp32",
        GraphStorageDataType::BFloat16 => "bf16",
    }
}

pub(super) fn record(
    name: &str,
    data_type: ElementDataType,
    dimensions: Vec<u64>,
    payload: Vec<u8>,
) -> Result<TensorRecord, CacheError> {
    let name = TensorName::parse(name).map_err(|_| CacheError::Inventory)?;
    TensorRecord::new(name, data_type, dimensions, payload).map_err(|_| CacheError::Inventory)
}

fn text(record: Option<TensorRecord>) -> Option<String> {
    let record = record?;
    if record.data_type() != ElementDataType::Unsigned8 || record.dimensions().len() != 1 {
        return None;
    }
    String::from_utf8(record.payload().to_vec()).ok()
}
