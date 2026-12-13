//! Exact TensorPack export and closed primitive-inventory decoding for rust_burn native cache state.
use std::collections::BTreeMap;

use burn::tensor::{DType, Device, Tensor, TensorData, Transaction, bf16};
use kamerton_contracts::v1::{
    ENGINE_PROTOCOL_CONTRACT_ID, ElementDataType, is_valid_execution_identifier,
};
use kamerton_tensorpack::{TensorName, TensorRecord};

use super::retained::RankedTensor;
use super::{BurnGraphForwardResult, InitializedBurnEngine};
#[path = "cache_codec/inventory.rs"]
mod inventory;
#[cfg(test)]
#[path = "cache_codec/when_native_cache_inventory_is_admitted_tests.rs"]
mod when_native_cache_inventory_is_admitted_tests;

pub(super) const SCHEMA: &str = "kamerton:rust_burn:activation-cache:1";
pub(super) const METADATA: [&str; 8] = [
    "metadata.batch_identity",
    "metadata.cache_schema",
    "metadata.configuration_sha256",
    "metadata.invocation_identities",
    "metadata.numeric_mode",
    "metadata.parameter_generation_id",
    "metadata.protocol_contract_id",
    "metadata.snapshot_type",
];

/// Typed refusal returned when exporting or validating a Burn native activation cache.
#[derive(Debug)]
pub enum ActivationCacheError {
    /// Required cache metadata record is missing or malformed.
    Metadata,
    /// Cached tensor inventory does not match the admitted model configuration.
    Inventory,
    /// Cache configuration or generation binding does not match the active engine.
    Binding,
    /// Engine holds no matching unconsumed forward cache authority.
    Authority,
    /// Materialized cache tensor contains a nonfinite element.
    NonFinite,
    /// Underlying device readback or TensorPack boundary failed.
    Boundary(String),
}

impl core::fmt::Display for ActivationCacheError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Metadata => formatter.write_str("activation cache metadata is malformed"),
            Self::Inventory => formatter.write_str("activation cache native inventory differs"),
            Self::Binding => {
                formatter.write_str("activation cache configuration or generation differs")
            }
            Self::Authority => {
                formatter.write_str("activation cache has no matching unconsumed authority")
            }
            Self::NonFinite => formatter.write_str("activation cache contains a nonfinite value"),
            Self::Boundary(detail) => {
                write!(formatter, "activation cache boundary failed: {detail}")
            }
        }
    }
}

impl std::error::Error for ActivationCacheError {}

/// Exports and validates the retained activation-cache records for `forward`.
///
/// # Errors
///
/// Returns an [`ActivationCacheError`] when no matching cache authority is retained, device
/// readback fails, or any cached tensor is nonfinite or fails inventory validation.
pub fn export_activation_cache(
    engine: &InitializedBurnEngine,
    forward: &BurnGraphForwardResult,
) -> Result<Vec<TensorRecord>, ActivationCacheError> {
    let state = engine
        .forward_state
        .as_ref()
        .filter(|state| state.matches_publication(forward))
        .ok_or(ActivationCacheError::Authority)?;
    let tape = state.cache_tape().ok_or(ActivationCacheError::Inventory)?;
    let mut transaction = Transaction::default();
    for (_, tensor) in &tape.records {
        transaction = tensor.register(transaction);
    }
    let values = transaction
        .try_execute()
        .map_err(|error| ActivationCacheError::Boundary(format!("{error:?}")))?;
    if values.len() != tape.records.len() {
        return Err(ActivationCacheError::Inventory);
    }
    let mut records = Vec::with_capacity(values.len() + METADATA.len());
    for ((name, tensor), value) in tape.records.iter().zip(values) {
        records.push(export_tensor(name, tensor, value)?);
    }
    let text = [
        forward.batch_identity().to_owned(),
        SCHEMA.to_owned(),
        engine.configuration_sha256().to_owned(),
        invocation_identities(&engine.model_configuration).join("\n"),
        numeric_mode(&engine.execution_configuration).0.to_owned(),
        engine.parameter_generation_id().as_str().to_owned(),
        ENGINE_PROTOCOL_CONTRACT_ID.to_owned(),
        "activation_cache_v1".to_owned(),
    ];
    for (name, value) in METADATA.into_iter().zip(text) {
        records.push(record(
            name,
            ElementDataType::Unsigned8,
            vec![value.len() as u64],
            value.into_bytes(),
        )?);
    }
    validate_activation_cache_records(
        &engine.model_configuration,
        engine.configuration_sha256(),
        engine.parameter_generation_id().as_str(),
        &engine.execution_configuration,
        records.clone(),
    )?;
    Ok(records)
}

fn export_tensor(
    name: &str,
    tensor: &RankedTensor,
    data: TensorData,
) -> Result<TensorRecord, ActivationCacheError> {
    let (dtype, payload) = match tensor.data_type() {
        DType::BF16 => (
            ElementDataType::BFloat16,
            data.try_to_vec::<bf16>()
                .map_err(|_| ActivationCacheError::Inventory)?
                .iter()
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect(),
        ),
        DType::F32 => (
            ElementDataType::Binary32,
            data.try_to_vec::<f32>()
                .map_err(|_| ActivationCacheError::Inventory)?
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        ),
        _ => return Err(ActivationCacheError::Inventory),
    };
    record(
        name,
        dtype,
        tensor
            .dimensions()
            .into_iter()
            .map(|value| value as u64)
            .collect(),
        payload,
    )
}

fn record(
    name: &str,
    dtype: ElementDataType,
    dimensions: Vec<u64>,
    payload: Vec<u8>,
) -> Result<TensorRecord, ActivationCacheError> {
    TensorRecord::new(
        TensorName::parse(name).map_err(|_| ActivationCacheError::Inventory)?,
        dtype,
        dimensions,
        payload,
    )
    .map_err(|_| ActivationCacheError::Inventory)
}

pub(super) fn numeric_mode(
    execution: &kamerton_configuration::ExecutionConfiguration,
) -> (&'static str, ElementDataType) {
    let bf16 = execution.storage_data_type() == kamerton_configuration::NumericDataType::Bfloat16;
    let fusion = cfg!(feature = "fusion") && execution.backend_id() == "burn_rocm";
    match (bf16, fusion) {
        (true, true) => ("bf16_fusion", ElementDataType::BFloat16),
        (true, false) => ("bf16", ElementDataType::BFloat16),
        (false, true) => ("fp32_fusion", ElementDataType::Binary32),
        (false, false) => ("fp32", ElementDataType::Binary32),
    }
}

pub(super) fn invocation_identities(
    model: &kamerton_configuration::ModelConfiguration,
) -> Vec<String> {
    let mut identities = Vec::new();
    for block in 0..model.block_count() {
        for suffix in ["normalization", "silu", "swiglu"] {
            identities.push(format!("blocks.{block:08}.{suffix}"));
        }
    }
    identities.push("final_normalization".to_owned());
    if model.output_bias() {
        identities.push("output_projection".to_owned());
    }
    identities
}

pub(super) struct CacheRecords {
    records: BTreeMap<String, TensorRecord>,
}

impl CacheRecords {
    pub(super) fn prediction_values(
        &self,
        output_bias: bool,
    ) -> Result<Vec<f32>, ActivationCacheError> {
        let name = if output_bias {
            "output"
        } else {
            "output_projection"
        };
        let record = self
            .records
            .get(name)
            .ok_or(ActivationCacheError::Inventory)?;
        match record.data_type() {
            ElementDataType::BFloat16 => Ok(record
                .payload()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|word| bf16::from_bits(u16::from_le_bytes(*word)).to_f32())
                .collect()),
            ElementDataType::Binary32 => Ok(record
                .payload()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect()),
            _ => Err(ActivationCacheError::Inventory),
        }
    }

    pub(super) fn admit(
        engine: &InitializedBurnEngine,
        records: Vec<TensorRecord>,
    ) -> Result<(Self, String), ActivationCacheError> {
        let (records, batch, batch_size) = Self::admit_identity(
            &engine.model_configuration,
            engine.configuration_sha256(),
            engine.parameter_generation_id().as_str(),
            numeric_mode(&engine.execution_configuration),
            records,
        )?;
        if engine
            .require_workload()
            .map_err(|_| ActivationCacheError::Binding)?
            .batch_size() as u64
            != batch_size
        {
            return Err(ActivationCacheError::Binding);
        }
        Ok((records, batch))
    }

    pub(super) fn admit_identity(
        model: &kamerton_configuration::ModelConfiguration,
        configuration_sha256: &str,
        generation: &str,
        numeric: (&str, ElementDataType),
        records: Vec<TensorRecord>,
    ) -> Result<(Self, String, u64), ActivationCacheError> {
        let count = records.len();
        if inventory::record_count(model) != count.checked_sub(METADATA.len()) {
            return Err(ActivationCacheError::Inventory);
        }
        let mut records = records
            .into_iter()
            .map(|record| (record.name().as_str().to_owned(), record))
            .collect::<BTreeMap<_, _>>();
        if records.len() != count {
            return Err(ActivationCacheError::Inventory);
        }
        let batch = admit_metadata(
            &mut records,
            model,
            configuration_sha256,
            generation,
            numeric.0,
        )?;
        let batch_size = records
            .get("input_tensor")
            .filter(|record| record.dimensions().len() == 2)
            .map(|record| record.dimensions()[0])
            .filter(|value| *value > 0 && *value <= i32::MAX as u64)
            .ok_or(ActivationCacheError::Inventory)?;
        let slots = inventory::slots(model, batch_size, numeric.1);
        if slots.len() != records.len()
            || slots.iter().any(|slot| {
                records.get(&slot.name).is_none_or(|record| {
                    record.data_type() != slot.dtype || record.dimensions() != slot.shape
                })
            })
        {
            return Err(ActivationCacheError::Inventory);
        }
        if records.values().any(|record| !finite(record)) {
            return Err(ActivationCacheError::NonFinite);
        }
        Ok((Self { records }, batch, batch_size))
    }

    pub(super) fn take<const RANK: usize>(
        &mut self,
        name: &str,
        shape: [usize; RANK],
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor<RANK>, ActivationCacheError> {
        let record = self
            .records
            .remove(name)
            .ok_or(ActivationCacheError::Inventory)?;
        let expected = match dtype {
            DType::BF16 => ElementDataType::BFloat16,
            DType::F32 => ElementDataType::Binary32,
            _ => return Err(ActivationCacheError::Inventory),
        };
        if record.data_type() != expected
            || record
                .dimensions()
                .iter()
                .copied()
                .ne(shape.map(|value| value as u64))
        {
            return Err(ActivationCacheError::Inventory);
        }
        let data = match dtype {
            DType::BF16 => {
                let values: Vec<_> = record
                    .payload()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|word| bf16::from_bits(u16::from_le_bytes(*word)))
                    .collect();
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(ActivationCacheError::NonFinite);
                }
                TensorData::new(values, shape)
            }
            _ => {
                let values: Vec<_> = record
                    .payload()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect();
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(ActivationCacheError::NonFinite);
                }
                TensorData::new(values, shape)
            }
        };
        // from_data defaults to the device's float dtype even for BF16 TensorData. The
        // authenticated stored dtype must be explicit to avoid an extra FP32 widening/store.
        #[cfg(test)]
        crate::transfer_observation::host_upload();
        Ok(Tensor::from_data(data, (device, dtype)))
    }

    pub(super) fn require_empty(self) -> Result<(), ActivationCacheError> {
        if self.records.is_empty() {
            Ok(())
        } else {
            Err(ActivationCacheError::Inventory)
        }
    }
}

pub(crate) fn validate_activation_cache_records(
    model: &kamerton_configuration::ModelConfiguration,
    configuration_sha256: &str,
    generation: &str,
    execution: &kamerton_configuration::ExecutionConfiguration,
    records: Vec<TensorRecord>,
) -> Result<(), ActivationCacheError> {
    CacheRecords::admit_identity(
        model,
        configuration_sha256,
        generation,
        numeric_mode(execution),
        records,
    )
    .map(|_| ())
}

fn finite(record: &TensorRecord) -> bool {
    match record.data_type() {
        ElementDataType::Binary32 => record
            .payload()
            .as_chunks::<4>()
            .0
            .iter()
            .all(|word| f32::from_le_bytes(*word).is_finite()),
        ElementDataType::BFloat16 => record
            .payload()
            .as_chunks::<2>()
            .0
            .iter()
            .all(|word| bf16::from_bits(u16::from_le_bytes(*word)).is_finite()),
        _ => false,
    }
}

fn text(record: Option<TensorRecord>) -> Result<Option<String>, ActivationCacheError> {
    let Some(record) = record else {
        return Ok(None);
    };
    if record.data_type() != ElementDataType::Unsigned8
        || record.dimensions() != [record.payload().len() as u64]
    {
        return Err(ActivationCacheError::Metadata);
    }
    String::from_utf8(record.payload().to_vec())
        .map(Some)
        .map_err(|_| ActivationCacheError::Metadata)
}
fn admit_metadata(
    records: &mut BTreeMap<String, TensorRecord>,
    model: &kamerton_configuration::ModelConfiguration,
    configuration_sha256: &str,
    generation: &str,
    expected_mode: &str,
) -> Result<String, ActivationCacheError> {
    let text = METADATA.map(|name| text(records.remove(name)));
    let [
        batch,
        schema,
        configuration,
        invocations,
        mode,
        source_generation,
        protocol,
        snapshot,
    ] = text;
    let batch = batch?
        .filter(|value| is_valid_execution_identifier(value))
        .ok_or(ActivationCacheError::Metadata)?;
    if schema?.as_deref() != Some(SCHEMA)
        || mode?.as_deref() != Some(expected_mode)
        || protocol?.as_deref() != Some(ENGINE_PROTOCOL_CONTRACT_ID)
        || snapshot?.as_deref() != Some("activation_cache_v1")
        || invocations?.as_deref() != Some(invocation_identities(model).join("\n").as_str())
    {
        return Err(ActivationCacheError::Metadata);
    }
    if configuration?.as_deref() != Some(configuration_sha256)
        || source_generation?.as_deref() != Some(generation)
    {
        return Err(ActivationCacheError::Binding);
    }
    Ok(batch)
}
