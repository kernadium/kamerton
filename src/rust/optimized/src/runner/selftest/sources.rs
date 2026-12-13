//! Retained source interpretation and explicit request-route adaptation.

use kamerton_configuration::{AdmittedConfiguration, ConfigurationRecord, serialize_configuration};
use kamerton_contracts::v1::{
    ArtifactReference, ElementDataType, ExecutionConfiguration, ProtocolJsonValue,
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::selftest::{
    artifacts::{RetainedArtifact, records},
    fixtures::{FixtureInventory, array, field, json, text},
};

pub(super) fn manifests(
    inventory: &FixtureInventory,
    declaration: &ProtocolJsonValue,
    expected_count: usize,
) -> Result<Vec<ProtocolJsonValue>, String> {
    let source = json(inventory.bytes(text(field(declaration, "input_sha256")?)?)?)?;
    let manifests = array(field(&source, "source_case_manifests")?)?;
    if manifests.len() != expected_count {
        return Err("retained source manifest count differs".into());
    }
    manifests
        .iter()
        .map(|reference| json(inventory.reference_bytes(reference)?))
        .collect()
}

pub(super) fn configuration(
    inventory: &FixtureInventory,
    manifest: &ProtocolJsonValue,
    execution: &ExecutionConfiguration,
) -> Result<AdmittedConfiguration, String> {
    let original = RetainedArtifact::load(inventory, manifest, "configuration")?;
    let original = AdmittedConfiguration::admit(
        &original.bytes,
        original.bytes.len() as u64,
        original.reference.sha256(),
    )
    .map_err(|error| error.to_string())?;
    if text(field(manifest, "numeric_mode")?)? != execution.compute_dtype()
        || original
            .execution_configuration()
            .to_protocol_execution()
            .compute_dtype()
            != execution.compute_dtype()
    {
        return Err("retained source numerical mode differs".into());
    }
    let route = crate::engine::offered_executions()
        .map_err(|error| error.to_string())?
        .into_iter()
        .find(|route| route.to_protocol_execution() == *execution)
        .ok_or("retained execution is not this rust_optimized route")?;
    let record = ConfigurationRecord::new(
        *original.model_configuration(),
        original.optimizer_configuration().copied(),
        route,
        original.workload_configuration().copied(),
    );
    let bytes = serialize_configuration(&record).map_err(|error| error.to_string())?;
    AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &sha256_hex(&bytes))
        .map_err(|error| error.to_string())
}

pub(super) fn binary32(
    artifact: &RetainedArtifact,
    name: &str,
    shape: &[u64],
) -> Result<Vec<f32>, String> {
    let mut rows = records(&artifact.bytes)?;
    let row = rows
        .pop()
        .filter(|_| rows.is_empty())
        .ok_or("one raw retained tensor required")?;
    if row.data_type() != ElementDataType::Binary32
        || row.name().as_str() != name
        || row.dimensions() != shape
    {
        return Err("retained raw tensor representation differs".into());
    }
    let values: Vec<_> = row
        .payload()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    if values.iter().any(|value| !value.is_finite()) {
        return Err("retained raw tensor is not finite".into());
    }
    Ok(values)
}

pub(super) fn role(artifact: &RetainedArtifact, name: &str) -> ArtifactReference {
    let original = &artifact.reference;
    ArtifactReference::new(
        name.into(),
        original.contract_id().into(),
        original.media_type().into(),
        original.path().into(),
        original.byte_count().into(),
        original.sha256().into(),
    )
}
