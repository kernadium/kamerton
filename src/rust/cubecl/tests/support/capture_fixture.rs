//! Synthetic supplied-capture contract fixtures attached to real process-produced lineage.
//! These prove a consumer, never an ordinary capture producer or captured numerical accuracy.
use super::{
    inspection_cases::member,
    training_chain::{PROTOCOL, TENSORPACK, TrainingChain},
};
use kamerton_contracts::v1::{
    ElementDataType, ProtocolJsonValue, canonicalize_protocol_json, parse_json,
};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorName, TensorRecord, encode_tensorpack, snapshot_record_inventory};
use std::error::Error;

pub(super) const SELECTION: &[u8] = b"{\"signal_groups\":[\"gated_activation_gradients\",\"layer_activation_gradients\",\"output_gradient\",\"per_sample_losses\"]}";

pub(super) fn pack(chain: &TrainingChain) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    let report = parse_json(&chain.read("outputs/backward-1-report.json")?)?;
    let record = gradient_record(&report)?;
    let generation = member(&record, "parameter_generation_id")?;
    let ProtocolJsonValue::String(generation) = generation else {
        return Err("generation".into());
    };
    let batch = sha256_hex(&chain.read("input.bin")?);
    let mode = if chain.execution.contains("\"compute_dtype\":\"bf16\"") {
        "bf16"
    } else {
        "fp32"
    };
    let mut records = Vec::new();
    for (name, text) in [
        ("metadata.batch_identity", batch.as_str()),
        ("metadata.numeric_mode", mode),
        ("metadata.parameter_generation_id", generation.as_ref()),
        ("metadata.cache_integrity_digest", &"a".repeat(64)),
        ("metadata.protocol_contract_id", PROTOCOL.0),
        ("metadata.snapshot_type", "diagnostic_capture_v1"),
    ] {
        records.push(record_bytes(
            name,
            ElementDataType::Unsigned8,
            &[text.len() as u64],
            text.as_bytes(),
        )?);
    }
    records.push(record_bytes(
        "metadata.capture_numeric_trace",
        ElementDataType::Unsigned8,
        &[],
        &[0],
    )?);
    for block in 0..2 {
        records.push(numeric(
            &format!("blocks.{block:08}.gated_activation_gradient"),
            &[1, 3],
            mode,
            2.25,
        )?);
    }
    for layer in 0..=2 {
        records.push(numeric(
            &format!("layers.{layer:08}.activation_gradient"),
            &[1, 2],
            mode,
            7.0,
        )?);
    }
    records.push(numeric("output_gradient", &[1, 2], mode, 3.0)?);
    records.push(numeric("per_sample_loss", &[1], "fp32", 1.5)?);
    Ok(records)
}

pub(super) fn record_bytes(
    name: &str,
    dtype: ElementDataType,
    shape: &[u64],
    bytes: &[u8],
) -> Result<TensorRecord, Box<dyn Error>> {
    Ok(TensorRecord::new(
        TensorName::parse(name)?,
        dtype,
        shape.to_vec(),
        bytes.to_vec(),
    )?)
}

fn numeric(
    name: &str,
    shape: &[u64],
    mode: &str,
    value: f32,
) -> Result<TensorRecord, Box<dyn Error>> {
    Ok(kamerton_tensorpack::test_support::filled_numeric_record(
        name, shape, mode, value,
    )?)
}

pub(super) fn bound_report(
    chain: &TrainingChain,
    bytes: &[u8],
) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    let mut report = parse_json(&chain.read("outputs/backward-1-report.json")?)?;
    let mut record = gradient_record(&report)?;
    let published = artifact("diagnostic_capture", TENSORPACK, "capture.tpk", bytes);
    let mut tuple = member(&record, "snapshot_identity")?;
    set(
        &mut tuple,
        "type",
        ProtocolJsonValue::String("diagnostic_capture_v1".into()),
    )?;
    set(
        &mut tuple,
        "payload_artifact_name",
        ProtocolJsonValue::String("diagnostic_capture".into()),
    )?;
    set(&mut record, "snapshot_identity", tuple)?;
    let records = snapshot_record_inventory(
        bytes,
        &[
            ElementDataType::Unsigned8,
            ElementDataType::Binary32,
            ElementDataType::BFloat16,
        ],
    )?;
    let mut content = published.clone();
    remove(&mut content, "path")?;
    let payload = ProtocolJsonValue::Object(
        vec![
            ("artifact".into(), content),
            (
                "records_sha256".into(),
                ProtocolJsonValue::String(
                    sha256_hex(&canonicalize_protocol_json(&records)?).into(),
                ),
            ),
            ("records".into(), records),
        ]
        .into_boxed_slice(),
    );
    set(&mut record, "payload_inventory_identity", payload)?;
    let mut provenance = member(&report, "provenance")?;
    let ProtocolJsonValue::Array(mut snapshots) = member(&provenance, "snapshots")? else {
        return Err("snapshots".into());
    };
    let mut rows = snapshots.to_vec();
    rows.push(record);
    snapshots = rows.into_boxed_slice();
    set(
        &mut provenance,
        "snapshots",
        ProtocolJsonValue::Array(snapshots),
    )?;
    set(&mut report, "provenance", provenance)?;
    append(&mut report, "outputs", published)?;
    append(
        &mut report,
        "inputs",
        artifact(
            "diagnostic_capture_selection",
            PROTOCOL,
            "selection.json",
            SELECTION,
        ),
    )?;
    Ok(report)
}

fn gradient_record(report: &ProtocolJsonValue) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    let provenance = member(report, "provenance")?;
    let ProtocolJsonValue::Array(records) = member(&provenance, "snapshots")? else {
        return Err("snapshots".into());
    };
    records
        .first()
        .cloned()
        .ok_or_else(|| "gradient record".into())
}

fn artifact(
    role: &str,
    (contract, media): (&str, &str),
    path: &str,
    bytes: &[u8],
) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        vec![
            ("name".into(), ProtocolJsonValue::String(role.into())),
            (
                "contract_id".into(),
                ProtocolJsonValue::String(contract.into()),
            ),
            ("media_type".into(), ProtocolJsonValue::String(media.into())),
            ("path".into(), ProtocolJsonValue::String(path.into())),
            (
                "byte_count".into(),
                ProtocolJsonValue::String(bytes.len().to_string().into()),
            ),
            (
                "sha256".into(),
                ProtocolJsonValue::String(sha256_hex(bytes).into()),
            ),
        ]
        .into_boxed_slice(),
    )
}

pub(super) fn set(
    object: &mut ProtocolJsonValue,
    key: &str,
    value: ProtocolJsonValue,
) -> Result<(), Box<dyn Error>> {
    let ProtocolJsonValue::Object(fields) = object else {
        return Err("object".into());
    };
    let (_, field) = fields
        .iter_mut()
        .find(|(name, _)| name.as_ref() == key)
        .ok_or("member")?;
    *field = value;
    Ok(())
}

fn remove(object: &mut ProtocolJsonValue, key: &str) -> Result<(), Box<dyn Error>> {
    let ProtocolJsonValue::Object(fields) = object else {
        return Err("object".into());
    };
    *fields = fields
        .iter()
        .filter(|(name, _)| name.as_ref() != key)
        .cloned()
        .collect::<Vec<_>>()
        .into_boxed_slice();
    Ok(())
}

fn append(
    object: &mut ProtocolJsonValue,
    key: &str,
    value: ProtocolJsonValue,
) -> Result<(), Box<dyn Error>> {
    let ProtocolJsonValue::Array(fields) = member(object, key)? else {
        return Err("array".into());
    };
    let mut fields = fields.to_vec();
    fields.push(value);
    set(
        object,
        key,
        ProtocolJsonValue::Array(fields.into_boxed_slice()),
    )
}

pub(super) fn publish(
    chain: &TrainingChain,
    records: Vec<TensorRecord>,
    report: Option<ProtocolJsonValue>,
) -> Result<(), Box<dyn Error>> {
    let bytes = encode_tensorpack(records)?;
    let report = report.map_or_else(|| bound_report(chain, &bytes), Ok)?;
    chain.directory.write("capture.tpk", &bytes)?;
    chain
        .directory
        .write("capture-report.json", &canonicalize_protocol_json(&report)?)?;
    Ok(())
}

pub(super) fn cache_producer(
    mut report: ProtocolJsonValue,
) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    set(
        &mut report,
        "verb",
        ProtocolJsonValue::String("backward-from-cache".into()),
    )?;
    let mut provenance = member(&report, "provenance")?;
    let ProtocolJsonValue::Array(mut snapshots) = member(&provenance, "snapshots")? else {
        return Err("snapshots".into());
    };
    for snapshot in snapshots.iter_mut() {
        let mut tuple = member(snapshot, "snapshot_identity")?;
        set(
            &mut tuple,
            "producer_verb",
            ProtocolJsonValue::String("backward-from-cache".into()),
        )?;
        set(snapshot, "snapshot_identity", tuple)?;
    }
    set(
        &mut provenance,
        "snapshots",
        ProtocolJsonValue::Array(snapshots),
    )?;
    set(&mut report, "provenance", provenance)?;
    let ProtocolJsonValue::Array(inputs) = member(&report, "inputs")? else {
        return Err("inputs".into());
    };
    let mut inputs = inputs.to_vec();
    let source = inputs
        .iter_mut()
        .find(|input| member(input, "name").ok() == Some(ProtocolJsonValue::String("input".into())))
        .ok_or("input")?;
    set(
        source,
        "name",
        ProtocolJsonValue::String("activation_cache".into()),
    )?;
    set(
        &mut report,
        "inputs",
        ProtocolJsonValue::Array(inputs.into_boxed_slice()),
    )?;
    Ok(report)
}
