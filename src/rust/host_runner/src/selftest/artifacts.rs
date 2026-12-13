//! Exact retained manifest role interpretation and shared TensorPack physical inventory.

use super::fixtures::{FixtureInventory, array, field, golden_bytes_for_document, json, text};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    ArtifactReference, ElementDataType, ExecutionConfiguration, ProtocolJsonValue,
    canonicalize_protocol_json,
};
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
    snapshot_record_inventory,
};

/// One exact authenticated golden-suite artifact, never a regenerated expected answer.
pub struct RetainedArtifact {
    /// Exact independently retained bytes.
    pub bytes: Vec<u8>,
    /// Original complete retained reference with the selected role.
    pub reference: ArtifactReference,
}

impl RetainedArtifact {
    /// Loads one exact role from the authenticated golden manifest.
    ///
    /// # Errors
    /// Refuses missing/duplicate roles or a retained reference/byte mismatch.
    pub fn load(
        inventory: &FixtureInventory,
        manifest: &ProtocolJsonValue,
        role: &str,
    ) -> Result<Self, String> {
        Self::load_for_document(&inventory.document, manifest, role)
    }

    /// Loads one exact role from the authenticated golden manifest using an explicit inventory document.
    ///
    /// # Errors
    /// Refuses missing/duplicate roles, suite root mismatches, or a retained byte mismatch.
    pub fn load_for_document(
        document: &ProtocolJsonValue,
        manifest: &ProtocolJsonValue,
        role: &str,
    ) -> Result<Self, String> {
        let reference = artifact(manifest, role)?;
        let member = |name| text(field(reference, name)?).map(Into::into);
        Ok(Self {
            bytes: golden_bytes_for_document(document, reference)?,
            reference: ArtifactReference::new(
                role.into(),
                member("contract_id")?,
                member("media_type")?,
                member("path")?,
                member("byte_count")?,
                member("sha256")?,
            ),
        })
    }
}

/// Borrows the unique exact role declaration.
///
/// # Errors
/// Refuses absent or duplicated retained roles.
pub fn artifact<'a>(
    manifest: &'a ProtocolJsonValue,
    role: &str,
) -> Result<&'a ProtocolJsonValue, String> {
    let matches = array(field(manifest, "artifacts")?)?
        .iter()
        .filter(|value| {
            field(value, "role")
                .and_then(text)
                .is_ok_and(|value| value == role)
        })
        .collect::<Vec<_>>();
    if matches.len() != 1 {
        return Err("retained source role is absent or duplicated".into());
    }
    Ok(matches[0])
}

/// Admits a retained case configuration and rebinds only its `execution_configuration` field.
///
/// # Errors
/// Refuses numeric-mode mismatches, golden-source tampering, or invalid configurations.
pub fn rebind_execution_configuration(
    document: &ProtocolJsonValue,
    manifest: &ProtocolJsonValue,
    execution: &ExecutionConfiguration,
) -> Result<AdmittedConfiguration, String> {
    if text(field(manifest, "numeric_mode")?)? != execution.compute_dtype() {
        return Err("retained case numeric-mode binding differs".into());
    }
    let retained = golden_bytes_for_document(document, artifact(manifest, "configuration")?)?;
    let original = AdmittedConfiguration::admit(
        &retained,
        u64::try_from(retained.len()).map_err(|error| error.to_string())?,
        &sha256_hex(&retained),
    )
    .map_err(|error| error.to_string())?;
    let value = json(&original.serialize().map_err(|error| error.to_string())?)?;
    let mut members = value
        .object_members()
        .ok_or("retained configuration is not an object")?
        .to_vec();
    for (name, value) in &mut members {
        if name.as_ref() == "execution_configuration" {
            *value = execution.to_protocol_json();
        }
    }
    let bytes = canonicalize_protocol_json(&ProtocolJsonValue::Object(members.into()))
        .map_err(|error| error.to_string())?;
    AdmittedConfiguration::admit(
        &bytes,
        u64::try_from(bytes.len()).map_err(|error| error.to_string())?,
        &sha256_hex(&bytes),
    )
    .map_err(|error| error.to_string())
}

/// Decodes complete authenticated TensorPack records without evaluating values.
///
/// # Errors
/// Refuses malformed wire bytes or their physical closure.
pub fn records(bytes: &[u8]) -> Result<Vec<TensorRecord>, String> {
    records_with_digest(bytes, &sha256_hex(bytes))
}

/// Decodes complete authenticated TensorPack records against an explicit expected SHA-256 digest.
///
/// # Errors
/// Refuses digest mismatches, malformed wire bytes, or exceeding decoded record budgets.
pub fn records_with_digest(bytes: &[u8], digest: &str) -> Result<Vec<TensorRecord>, String> {
    let extent = u64::try_from(bytes.len()).map_err(|error| error.to_string())?;
    let count = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    decode_tensorpack(
        bytes,
        digest,
        TensorPackResourceBudget::new(extent, count, extent),
    )
    .map_err(|error| error.to_string())
}

/// Loads a retained single-tensor TensorPack artifact for the named manifest role.
///
/// # Errors
/// Refuses missing roles, digest mismatches, malformed packs, or non-singleton tensor packs.
pub fn single_tensor(
    document: &ProtocolJsonValue,
    manifest: &ProtocolJsonValue,
    role: &str,
) -> Result<TensorRecord, String> {
    let reference = artifact(manifest, role)?;
    let bytes = golden_bytes_for_document(document, reference)?;
    let mut decoded = records_with_digest(&bytes, text(field(reference, "sha256")?)?)?;
    decoded
        .pop()
        .filter(|_| decoded.is_empty())
        .ok_or_else(|| "retained logical source must contain exactly one tensor".into())
}

/// Decodes little-endian binary32 values from a retained `Binary32` tensor record.
///
/// # Errors
/// Refuses non-`Binary32` tensor records or invalid binary32 payloads.
pub fn binary32_values(record: &TensorRecord) -> Result<Vec<f32>, String> {
    if record.data_type() != ElementDataType::Binary32 {
        return Err("retained logical source must contain FP32 values".into());
    }
    kamerton_tensorpack::decode_binary32_payload(record.payload())
        .map_err(|error| error.to_string())
}

/// Requires exact retained name/dtype/shape/offset inventory without judging tensor values.
///
/// # Errors
/// Refuses an unrepresentable or different physical inventory.
pub fn require_inventory(expected: &[u8], observed: &[u8]) -> Result<(), String> {
    let allowed = records(expected)?
        .iter()
        .map(TensorRecord::data_type)
        .collect::<Vec<_>>();
    let expected =
        snapshot_record_inventory(expected, &allowed).map_err(|error| error.to_string())?;
    let observed =
        snapshot_record_inventory(observed, &allowed).map_err(|error| error.to_string())?;
    if expected != observed {
        return Err("observation physical inventory differs".into());
    }
    Ok(())
}
/// Projects the exact retained forward comparison pack from actual stored cache tensors.
///
/// # Errors
/// Refuses missing real stores or malformed TensorPack representation.
pub fn forward_records(cache: &[u8], blocks: i32, output_name: &str) -> Result<Vec<u8>, String> {
    let records = records(cache)?;
    let names = (0..blocks)
        .map(|block| {
            (
                format!("blocks.{block:08}.residual"),
                format!("blocks.{block:08}.next_residual_stream"),
            )
        })
        .chain(std::iter::once(("output".into(), output_name.into())));
    let mut observed = Vec::new();
    for (source, destination) in names {
        let record = records
            .iter()
            .find(|record| record.name().as_str() == source)
            .ok_or("actual forward store absent")?;
        observed.push(
            TensorRecord::new(
                TensorName::parse(&destination).map_err(|error| error.to_string())?,
                record.data_type(),
                record.dimensions().to_vec(),
                record.payload().to_vec(),
            )
            .map_err(|error| error.to_string())?,
        );
    }
    encode_tensorpack(observed).map_err(|error| error.to_string())
}

#[cfg(test)]
mod when_retained_artifacts_are_loaded_tests;
