//! Closed supplied-capture decoding only: no capture producer, graph execution or cache synthesis.
use super::{apply_inputs::Input, inspect_cache, operation_failure::OperationFailure};
use crate::runner::diagnostic_snapshot::OrdinaryBackwardSignals;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ElementDataType, ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_cryptography::is_lowercase_sha256_hex;
use kamerton_diagnostics::DiagnosticNumericSeries;
use kamerton_tensorpack::TensorRecord;
use std::collections::BTreeMap;

const GROUPS: [&str; 4] = [
    "gated_activation_gradients",
    "layer_activation_gradients",
    "output_gradient",
    "per_sample_losses",
];

pub(super) struct CapturedSignals {
    pub(super) signals: OrdinaryBackwardSignals,
    pub(super) selection: Vec<u8>,
}

pub(super) fn decode(
    configuration: &AdmittedConfiguration,
    input: Input<'_>,
    generation: &str,
    batch: &str,
) -> Result<CapturedSignals, OperationFailure> {
    let named = inspect_cache::decode_named_records(input)?;
    let groups = selected_groups(&named);
    if groups.is_empty() {
        return Err(OperationFailure::io("capture selection is empty"));
    }
    let mode = if super::graph_tensors::stores_bfloat16(configuration) {
        "bf16"
    } else {
        "fp32"
    };
    let cache_digest = metadata(&named, generation, batch, mode)?;
    let expected = inventory(configuration, &groups, mode)?;
    if named.len() != 7 + expected.len() {
        return Err(OperationFailure::io("capture record inventory differs"));
    }
    for (name, dtype, dimensions) in &expected {
        let record = named
            .get(name)
            .ok_or_else(|| OperationFailure::io("selected capture record absent"))?;
        if record.data_type() != *dtype || record.dimensions() != dimensions {
            return Err(OperationFailure::io(
                "capture signal shape or dtype differs",
            ));
        }
        inspect_cache::values(record)?;
    }
    let signals = signals(configuration, &named, &groups, batch, cache_digest)?;
    let selection = canonicalize_protocol_json(&ProtocolJsonValue::Object(
        vec![(
            "signal_groups".into(),
            ProtocolJsonValue::Array(
                groups
                    .iter()
                    .map(|group| ProtocolJsonValue::String((*group).into()))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
        )]
        .into_boxed_slice(),
    ))
    .map_err(OperationFailure::failed)?;
    Ok(CapturedSignals { signals, selection })
}

fn selected_groups(named: &BTreeMap<String, TensorRecord>) -> Vec<&'static str> {
    GROUPS
        .into_iter()
        .filter(|group| match *group {
            "gated_activation_gradients" => named.keys().any(|name| name.starts_with("blocks.")),
            "layer_activation_gradients" => named.keys().any(|name| name.starts_with("layers.")),
            "output_gradient" => named.contains_key("output_gradient"),
            "per_sample_losses" => named.contains_key("per_sample_loss"),
            _ => false,
        })
        .collect()
}

type Slot = (String, ElementDataType, Vec<u64>);
fn inventory(
    configuration: &AdmittedConfiguration,
    groups: &[&str],
    mode: &str,
) -> Result<Vec<Slot>, OperationFailure> {
    let model = configuration.model_configuration();
    let workload = configuration
        .workload_configuration()
        .ok_or_else(|| OperationFailure::usage("capture inspect requires producer workload"))?;
    let extent = |value| u64::try_from(value).map_err(OperationFailure::usage);
    let (batch, width, hidden, output) = (
        extent(workload.batch_size())?,
        extent(model.model_width())?,
        extent(model.intermediate_width())?,
        extent(model.output_width())?,
    );
    let dtype = if mode == "bf16" {
        ElementDataType::BFloat16
    } else {
        ElementDataType::Binary32
    };
    let mut slots = Vec::new();
    for group in groups {
        slots.extend(group_slots(
            group,
            model.block_count(),
            dtype,
            (batch, width, hidden, output),
        )?);
    }
    Ok(slots)
}

fn group_slots(
    group: &str,
    block_count: i32,
    dtype: ElementDataType,
    (batch, width, hidden, output): (u64, u64, u64, u64),
) -> Result<Vec<Slot>, OperationFailure> {
    let mut slots = Vec::new();
    match group {
        "gated_activation_gradients" => {
            for index in 0..block_count {
                slots.push((
                    format!("blocks.{index:08}.gated_activation_gradient"),
                    dtype,
                    vec![batch, hidden],
                ));
            }
        }
        "layer_activation_gradients" => {
            for index in 0..=block_count {
                slots.push((
                    format!("layers.{index:08}.activation_gradient"),
                    dtype,
                    vec![batch, width],
                ));
            }
        }
        "output_gradient" => slots.push(("output_gradient".into(), dtype, vec![batch, output])),
        "per_sample_losses" => slots.push((
            "per_sample_loss".into(),
            ElementDataType::Binary32,
            vec![batch],
        )),
        _ => return Err(OperationFailure::failed("unknown internal capture group")),
    }
    Ok(slots)
}

fn metadata(
    named: &BTreeMap<String, TensorRecord>,
    generation: &str,
    batch: &str,
    mode: &str,
) -> Result<String, OperationFailure> {
    for (name, expected) in [
        ("metadata.batch_identity", batch),
        ("metadata.numeric_mode", mode),
        ("metadata.parameter_generation_id", generation),
        (
            "metadata.protocol_contract_id",
            kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID,
        ),
        ("metadata.snapshot_type", "diagnostic_capture_v1"),
    ] {
        let text = text_metadata(named, name)?;
        if text != expected {
            return Err(OperationFailure::usage("capture metadata identity differs"));
        }
    }
    let trace = named
        .get("metadata.capture_numeric_trace")
        .ok_or_else(|| OperationFailure::io("capture trace metadata absent"))?;
    if trace.data_type() != ElementDataType::Unsigned8
        || !trace.dimensions().is_empty()
        || !matches!(trace.payload(), [0] | [1])
    {
        return Err(OperationFailure::io("capture trace metadata differs"));
    }
    let digest = text_metadata(named, "metadata.cache_integrity_digest")?;
    if !is_lowercase_sha256_hex(&digest) {
        return Err(OperationFailure::io("capture cache digest is malformed"));
    }
    Ok(digest)
}

fn text_metadata(
    named: &BTreeMap<String, TensorRecord>,
    name: &str,
) -> Result<String, OperationFailure> {
    let record = named
        .get(name)
        .ok_or_else(|| OperationFailure::io("capture metadata absent"))?;
    if record.data_type() != ElementDataType::Unsigned8
        || record.dimensions() != [record.payload().len() as u64]
        || record.payload().is_empty()
        || !record.payload().is_ascii()
    {
        return Err(OperationFailure::io(
            "capture text metadata shape or dtype differs",
        ));
    }
    String::from_utf8(record.payload().to_vec()).map_err(OperationFailure::io)
}

fn signals(
    configuration: &AdmittedConfiguration,
    named: &BTreeMap<String, TensorRecord>,
    groups: &[&str],
    batch: &str,
    cache_digest: String,
) -> Result<OrdinaryBackwardSignals, OperationFailure> {
    let block_count = usize::try_from(configuration.model_configuration().block_count())
        .map_err(OperationFailure::usage)?;
    let matrix = |name: &str| {
        inspect_cache::matrix(
            named
                .get(name)
                .ok_or_else(|| OperationFailure::io("capture matrix absent"))?,
        )
    };
    let neurons = groups
        .contains(&"gated_activation_gradients")
        .then(|| {
            (0..block_count)
                .map(|index| matrix(&format!("blocks.{index:08}.gated_activation_gradient")))
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    let layers = groups
        .contains(&"layer_activation_gradients")
        .then(|| {
            (0..=block_count)
                .map(|index| matrix(&format!("layers.{index:08}.activation_gradient")))
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    let output = groups
        .contains(&"output_gradient")
        .then(|| matrix("output_gradient"))
        .transpose()?;
    let losses = named
        .get("per_sample_loss")
        .map(|record| {
            DiagnosticNumericSeries::new(&inspect_cache::values(record)?)
                .map_err(OperationFailure::io)
        })
        .transpose()?;
    Ok(OrdinaryBackwardSignals {
        neurons,
        layers,
        output,
        losses,
        batch: batch.to_owned(),
        cache_digest,
        block_count,
    })
}
