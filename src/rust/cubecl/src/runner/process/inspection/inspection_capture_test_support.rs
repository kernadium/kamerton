//! Explicit synthetic raw-capture decoder fixtures, not proof of an ordinary capture producer.
use super::{
    apply_inputs::Input,
    inspect_capture_inventory::{self, CapturedSignals},
    operation_failure::OperationFailure,
};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ArtifactReference, ElementDataType};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack};
use std::error::Error;

pub(super) const BATCH: &str = "inspect-batch";
pub(super) const GROUPS: [&str; 4] = [
    "gated_activation_gradients",
    "layer_activation_gradients",
    "output_gradient",
    "per_sample_losses",
];

pub(super) fn reference(role: &str, bytes: &[u8]) -> ArtifactReference {
    ArtifactReference::new(
        role.into(),
        kamerton_tensorpack::CONTRACT_ID.into(),
        kamerton_tensorpack::MEDIA_TYPE.into(),
        format!("{role}.tpk").into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    )
}

pub(super) fn decode(
    configuration: &AdmittedConfiguration,
    records: Vec<TensorRecord>,
    generation: &str,
) -> Result<CapturedSignals, OperationFailure> {
    let bytes = encode_tensorpack(records).map_err(OperationFailure::io)?;
    let artifact = reference("diagnostic_capture", &bytes);
    inspect_capture_inventory::decode(
        configuration,
        Input {
            bytes: &bytes,
            reference: &artifact,
        },
        generation,
        BATCH,
    )
}

pub(super) fn record(
    name: &str,
    dtype: ElementDataType,
    dimensions: &[u64],
    payload: &[u8],
) -> Result<TensorRecord, Box<dyn Error>> {
    Ok(TensorRecord::new(
        TensorName::parse(name)?,
        dtype,
        dimensions.to_vec(),
        payload.to_vec(),
    )?)
}

pub(super) fn records(
    configuration: &AdmittedConfiguration,
    generation: &str,
    cache: &str,
    mask: u8,
) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    let model = configuration.model_configuration();
    let batch = configuration
        .workload_configuration()
        .ok_or("workload")?
        .batch_size() as u64;
    let mode = if super::graph_tensors::stores_bfloat16(configuration) {
        "bf16"
    } else {
        "fp32"
    };
    let mut records = Vec::new();
    for (name, text) in [
        ("metadata.batch_identity", BATCH),
        ("metadata.numeric_mode", mode),
        ("metadata.parameter_generation_id", generation),
        ("metadata.cache_integrity_digest", cache),
        (
            "metadata.protocol_contract_id",
            kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID,
        ),
        ("metadata.snapshot_type", "diagnostic_capture_v1"),
    ] {
        records.push(record(
            name,
            ElementDataType::Unsigned8,
            &[text.len() as u64],
            text.as_bytes(),
        )?);
    }
    records.push(record(
        "metadata.capture_numeric_trace",
        ElementDataType::Unsigned8,
        &[],
        &[0],
    )?);
    for block in 0..model.block_count() {
        if mask & 1 != 0 {
            records.push(numeric(
                &format!("blocks.{block:08}.gated_activation_gradient"),
                &[batch, model.intermediate_width() as u64],
                mode,
                2.25,
            )?);
        }
    }
    for layer in 0..=model.block_count() {
        if mask & 2 != 0 {
            records.push(numeric(
                &format!("layers.{layer:08}.activation_gradient"),
                &[batch, model.model_width() as u64],
                mode,
                7.0,
            )?);
        }
    }
    if mask & 4 != 0 {
        records.push(numeric(
            "output_gradient",
            &[batch, model.output_width() as u64],
            mode,
            3.0,
        )?);
    }
    if mask & 8 != 0 {
        records.push(numeric("per_sample_loss", &[batch], "fp32", 1.5)?);
    }
    Ok(records)
}

fn numeric(
    name: &str,
    dimensions: &[u64],
    mode: &str,
    value: f32,
) -> Result<TensorRecord, Box<dyn Error>> {
    Ok(kamerton_tensorpack::test_support::filled_numeric_record(
        name, dimensions, mode, value,
    )?)
}

pub(super) fn replace(
    records: &[TensorRecord],
    name: &str,
    dtype: ElementDataType,
    dimensions: &[u64],
    payload: &[u8],
) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    let mut copy = records.to_vec();
    let index = copy
        .iter()
        .position(|record| record.name().as_str() == name)
        .ok_or("record")?;
    copy[index] = record(name, dtype, dimensions, payload)?;
    Ok(copy)
}
