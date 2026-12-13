//! TensorPack encoding, projection, and mutation helpers for Rust stored-answer suites.

use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};

use super::{GoldenCaseManifest, RoleDisposition, RoleOutcome};

/// Engine-specific source-record naming convention mapped onto expected forward roles.
pub(crate) struct ForwardNameConvention<'a> {
    pub(crate) output_role: &'a str,
    pub(crate) output_source: &'a str,
    pub(crate) final_normalization_source: &'a str,
    pub(crate) normalized_suffix: &'a str,
    pub(crate) residual_suffix: &'a str,
}

/// Decodes a TensorPack payload using its exact SHA-256 and byte length budget.
pub(crate) fn decode_tensorpack_bytes(bytes: &[u8]) -> Result<Vec<TensorRecord>, String> {
    let byte_length = bytes.len() as u64;
    let count = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    decode_tensorpack(
        bytes,
        &sha256_hex(bytes),
        TensorPackResourceBudget::new(byte_length, count, byte_length),
    )
    .map_err(|error| error.to_string())
}

/// Builds a named TensorRecord for binary32 scalar or dense values.
pub(crate) fn fp32_record(
    name: &str,
    dimensions: &[u64],
    values: &[f32],
) -> Result<TensorRecord, String> {
    TensorRecord::new(
        TensorName::parse(name).map_err(|error| error.to_string())?,
        ElementDataType::Binary32,
        dimensions.to_vec(),
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
    .map_err(|error| error.to_string())
}

/// Corrupts the first binary32 scalar of `record_name` with `replacement`.
pub(crate) fn mutate_tensorpack_fp32_first(
    tensorpack_bytes: &[u8],
    record_name: &str,
    replacement: f32,
) -> Result<Vec<u8>, String> {
    rewrite_record(tensorpack_bytes, record_name, |record| {
        let mut payload = record.payload().to_vec();
        if payload.len() < 4 {
            return Err("fp32 payload shorter than four bytes".into());
        }
        payload[..4].copy_from_slice(&replacement.to_le_bytes());
        TensorRecord::new(
            record.name().clone(),
            record.data_type(),
            record.dimensions().to_vec(),
            payload,
        )
        .map_err(|error| error.to_string())
    })
}

/// Bumps `flat_indices` BF16 elements of `record_name` by `code_delta`.
pub(crate) fn mutate_tensorpack_bf16_codes(
    tensorpack_bytes: &[u8],
    record_name: &str,
    flat_indices: &[usize],
    code_delta: u16,
) -> Result<Vec<u8>, String> {
    rewrite_record(tensorpack_bytes, record_name, |record| {
        let mut payload = record.payload().to_vec();
        for &index in flat_indices {
            let offset = index * 2;
            let raw = u16::from_le_bytes([payload[offset], payload[offset + 1]]);
            payload[offset..offset + 2]
                .copy_from_slice(&raw.wrapping_add(code_delta).to_le_bytes());
        }
        TensorRecord::new(
            record.name().clone(),
            record.data_type(),
            record.dimensions().to_vec(),
            payload,
        )
        .map_err(|error| error.to_string())
    })
}

/// Reverses the recorded dimensions of `record_name` without altering payload bytes.
pub(crate) fn transpose_tensorpack_record(
    tensorpack_bytes: &[u8],
    record_name: &str,
) -> Result<Vec<u8>, String> {
    rewrite_record(tensorpack_bytes, record_name, |record| {
        let mut dimensions = record.dimensions().to_vec();
        dimensions.reverse();
        TensorRecord::new(
            record.name().clone(),
            record.data_type(),
            dimensions,
            record.payload().to_vec(),
        )
        .map_err(|error| error.to_string())
    })
}

/// Changes the stored dtype tag of `record_name` while keeping dimensions and payload bytes.
pub(crate) fn retype_tensorpack_record(
    tensorpack_bytes: &[u8],
    record_name: &str,
    replacement_type: ElementDataType,
) -> Result<Vec<u8>, String> {
    rewrite_record(tensorpack_bytes, record_name, |record| {
        TensorRecord::new(
            record.name().clone(),
            replacement_type,
            record.dimensions().to_vec(),
            record.payload().to_vec(),
        )
        .map_err(|error| error.to_string())
    })
}

/// Replaces `members[2]` (`state_tensorpack`) and updates its bound SHA-256 in `members[1]`.
pub(crate) fn replace_optimizer_state_tensorpack(
    members: &[Vec<u8>; 4],
    mutated_state_tensorpack: Vec<u8>,
) -> Result<[Vec<u8>; 4], String> {
    if mutated_state_tensorpack.len() != members[2].len() {
        return Err("in-place optimizer state mutation must preserve byte count".into());
    }
    let old_digest = sha256_hex(&members[2]);
    let new_digest = sha256_hex(&mutated_state_tensorpack);
    if old_digest == new_digest {
        return Err("optimizer state mutation left digest unchanged".into());
    }
    let descriptor_text =
        String::from_utf8(members[1].clone()).map_err(|error| error.to_string())?;
    let match_count = descriptor_text.matches(&old_digest).count();
    if match_count != 1 {
        return Err(format!(
            "expected exactly one optimizer state digest occurrence, found {match_count}"
        ));
    }
    let descriptor = descriptor_text
        .replacen(&old_digest, &new_digest, 1)
        .into_bytes();
    Ok([
        members[0].clone(),
        descriptor,
        mutated_state_tensorpack,
        members[3].clone(),
    ])
}

/// Locates one non-square backward `NoEvidence` role in `outcomes` and `backward_tensorpack`.
pub(crate) fn find_non_square_control_gap_role(
    outcomes: &[RoleOutcome],
    backward_tensorpack: &[u8],
) -> Result<String, String> {
    let records = decode_tensorpack_bytes(backward_tensorpack)?;
    outcomes
        .iter()
        .filter(|outcome| matches!(outcome.disposition, RoleDisposition::NoEvidence { .. }))
        .find_map(|outcome| {
            records
                .iter()
                .find(|record| {
                    record.name().as_str() == outcome.key.role
                        && record.dimensions().len() == 2
                        && record.dimensions()[0] != record.dimensions()[1]
                })
                .map(|record| record.name().as_str().to_owned())
        })
        .ok_or_else(|| "no non-square backward control-gap role in phase".to_owned())
}

/// Encodes a backward TensorPack from `input_gradient`, scalar `loss`, and mapped parameter gradients.
pub(crate) fn encode_backward_tensorpack<TEntry>(
    input_gradient: TensorRecord,
    loss: f32,
    parameter_gradients: impl IntoIterator<Item = TEntry>,
    mut to_record: impl FnMut(TEntry) -> Result<TensorRecord, String>,
) -> Result<Vec<u8>, String> {
    let mut records = vec![input_gradient, fp32_record("loss", &[], &[loss])?];
    for entry in parameter_gradients {
        records.push(to_record(entry)?);
    }
    encode_tensorpack(records).map_err(|error| error.to_string())
}

/// Projects `observed_records` onto the forward TensorPack roles of `{phase_id}_expected_forward`.
pub(crate) fn project_forward_tensorpack(
    case: &GoldenCaseManifest,
    phase_id: &str,
    observed_records: &[TensorRecord],
    convention: &ForwardNameConvention<'_>,
) -> Result<Vec<u8>, String> {
    let expected_artifact = case.load_artifact(&format!("{phase_id}_expected_forward"))?;
    let expected_records = decode_tensorpack_bytes(&expected_artifact.bytes)?;
    let mut projected = Vec::with_capacity(expected_records.len());
    for expected in &expected_records {
        let target_name = expected.name().as_str();
        let source_name = if target_name == convention.output_role {
            convention.output_source.to_owned()
        } else if target_name == "final_normalization" {
            convention.final_normalization_source.to_owned()
        } else if let Some(prefix) = target_name.strip_suffix(".normalized") {
            format!("{prefix}{}", convention.normalized_suffix)
        } else if let Some(prefix) = target_name.strip_suffix(".next_residual_stream") {
            format!("{prefix}{}", convention.residual_suffix)
        } else {
            target_name.to_owned()
        };
        let record = observed_records
            .iter()
            .find(|item| item.name().as_str() == source_name)
            .ok_or_else(|| {
                format!("observed forward record {source_name} absent for {target_name}")
            })?;
        projected.push(
            TensorRecord::new(
                TensorName::parse(target_name).map_err(|error| error.to_string())?,
                record.data_type(),
                record.dimensions().to_vec(),
                record.payload().to_vec(),
            )
            .map_err(|error| error.to_string())?,
        );
    }
    encode_tensorpack(projected).map_err(|error| error.to_string())
}

fn rewrite_record(
    tensorpack_bytes: &[u8],
    record_name: &str,
    transform: impl FnOnce(&TensorRecord) -> Result<TensorRecord, String>,
) -> Result<Vec<u8>, String> {
    let records = decode_tensorpack_bytes(tensorpack_bytes)?;
    let mut updated = Vec::with_capacity(records.len());
    let mut transform = Some(transform);
    for record in records {
        if record.name().as_str() == record_name {
            let apply = transform.take().ok_or("record matched twice")?;
            updated.push(apply(&record)?);
        } else {
            updated.push(record);
        }
    }
    if transform.is_some() {
        return Err(format!("tensorpack record {record_name} absent"));
    }
    encode_tensorpack(updated).map_err(|error| error.to_string())
}
