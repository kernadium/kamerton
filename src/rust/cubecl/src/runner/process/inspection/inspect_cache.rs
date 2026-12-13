//! Complete native cache decoding for inspection; reuse rust_cubecl's inventory without device uploads.
use super::{
    apply_inputs::Input,
    operation_failure::{OperationFailure, OperationFailureClass},
};
use crate::engine::activation_cache_inventory::{self as inventory, Storage};
use crate::runner::diagnostic_snapshot::OrdinaryGraphSignals;
use kamerton_configuration::{AdmittedConfiguration, ParameterShapePlan};
use kamerton_contracts::v1::{ENGINE_PROTOCOL_CONTRACT_ID, ElementDataType};
use kamerton_diagnostics::DiagnosticNumericMatrix;
use kamerton_tensorpack::{TensorPackResourceBudget, TensorRecord, decode_tensorpack};
use std::collections::BTreeMap;

pub(super) fn decode_named_records(
    input: Input<'_>,
) -> Result<BTreeMap<String, TensorRecord>, OperationFailure> {
    let records = decode_tensorpack(
        input.bytes,
        input.reference.sha256(),
        TensorPackResourceBudget::new(input.bytes.len() as u64, u32::MAX, input.bytes.len() as u64),
    )
    .map_err(OperationFailure::io)?;
    Ok(records
        .into_iter()
        .map(|record| (record.name().as_str().to_owned(), record))
        .collect())
}

pub(super) fn capture(
    configuration: &AdmittedConfiguration,
    input: Input<'_>,
    generation: &str,
    batch: &str,
) -> Result<OrdinaryGraphSignals, OperationFailure> {
    let named = decode_named_records(input)?;
    validate(configuration, &named, generation, batch)?;
    let take = |name: &str| {
        matrix(
            named
                .get(name)
                .ok_or_else(|| OperationFailure::io("cache signal absent"))?,
        )
    };
    let mut neurons = Vec::new();
    let mut layers = Vec::new();
    for block in 0..configuration.model_configuration().block_count() {
        neurons.push((
            take(&format!("blocks.{block:08}.gated_activation"))?,
            take(&format!("blocks.{block:08}.gate_projection"))?,
        ));
        layers.push(take(&format!("blocks.{block:08}.next_residual_stream"))?);
    }
    layers.push(take("final_normalized")?);
    Ok(OrdinaryGraphSignals {
        neurons,
        layers,
        batch: batch.to_owned(),
    })
}

fn validate(
    configuration: &AdmittedConfiguration,
    named: &BTreeMap<String, TensorRecord>,
    generation: &str,
    batch: &str,
) -> Result<(), OperationFailure> {
    let model = configuration.model_configuration();
    let plan = ParameterShapePlan::new(model);
    let workload = configuration
        .workload_configuration()
        .ok_or_else(|| OperationFailure::usage("cache inspect requires the producer workload"))?;
    let slots = inventory::slots(model, *workload, |name| {
        (0..plan.parameter_count()).find_map(|index| {
            plan.descriptor(index)
                .ok()
                .filter(|descriptor| descriptor.canonical_name() == name)
                .map(|descriptor| descriptor.shape().dimensions().to_vec())
        })
    })
    .map_err(OperationFailure::usage)?;
    if named.len() != inventory::METADATA.len() + slots.len() {
        return Err(OperationFailure::io("cache inventory differs"));
    }
    let mode = if super::graph_tensors::stores_bfloat16(configuration) {
        "bf16"
    } else {
        "fp32"
    };
    metadata(configuration, named, generation, batch, mode)?;
    for slot in slots {
        let record = named
            .get(&slot.name)
            .ok_or_else(|| OperationFailure::io("cache tensor absent"))?;
        let dtype = match (slot.storage, mode) {
            (Storage::Graph, "bf16") => ElementDataType::BFloat16,
            _ => ElementDataType::Binary32,
        };
        if record.data_type() != dtype || record.dimensions() != slot.dimensions {
            return Err(OperationFailure::io(format!(
                "cache {} shape or dtype differs",
                slot.name
            )));
        }
        values(record)?;
    }
    Ok(())
}

fn metadata(
    configuration: &AdmittedConfiguration,
    named: &BTreeMap<String, TensorRecord>,
    generation: &str,
    batch: &str,
    mode: &str,
) -> Result<(), OperationFailure> {
    let identities =
        inventory::invocation_identities(configuration.model_configuration()).join("\n");
    for (name, expected) in [
        ("metadata.batch_identity", batch),
        ("metadata.cache_schema", inventory::SCHEMA),
        (
            "metadata.configuration_sha256",
            configuration.configuration_sha256(),
        ),
        ("metadata.invocation_identities", identities.as_str()),
        ("metadata.numeric_mode", mode),
        ("metadata.parameter_generation_id", generation),
        ("metadata.protocol_contract_id", ENGINE_PROTOCOL_CONTRACT_ID),
        ("metadata.snapshot_type", inventory::SNAPSHOT_TYPE),
    ] {
        let record = named
            .get(name)
            .ok_or_else(|| OperationFailure::io("cache metadata absent"))?;
        if record.data_type() != ElementDataType::Unsigned8
            || record.dimensions() != [expected.len() as u64]
            || record.payload() != expected.as_bytes()
        {
            return Err(OperationFailure::io(format!("cache {name} differs")));
        }
    }
    Ok(())
}

pub(super) fn values(record: &TensorRecord) -> Result<Vec<f64>, OperationFailure> {
    let values = match record.data_type() {
        ElementDataType::Binary32 => record
            .payload()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f64::from(f32::from_le_bytes(*word)))
            .collect::<Vec<_>>(),
        ElementDataType::BFloat16 => record
            .payload()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(*word)) << 16)))
            .collect(),
        _ => return Err(OperationFailure::io("cache numeric dtype differs")),
    };
    if values.iter().any(|value| !value.is_finite()) {
        return Err(OperationFailure::classified(
            OperationFailureClass::NonFinite,
            "cache numeric value is not finite",
        ));
    }
    Ok(values)
}

pub(super) fn matrix(record: &TensorRecord) -> Result<DiagnosticNumericMatrix, OperationFailure> {
    let [rows, columns] = record.dimensions() else {
        return Err(OperationFailure::io("cache matrix rank differs"));
    };
    let rows = usize::try_from(*rows).map_err(OperationFailure::io)?;
    let columns = usize::try_from(*columns).map_err(OperationFailure::io)?;
    DiagnosticNumericMatrix::new(rows, columns, &values(record)?).map_err(OperationFailure::io)
}
