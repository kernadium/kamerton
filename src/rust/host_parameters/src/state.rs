//! Authenticated inverse projection of the engine-owned parameter registry.

mod artifact;
mod error;

pub use artifact::{EngineStateArtifact, EngineStateDump, ParameterStateDump};
pub use error::EngineStateError;

use kamerton_contracts::v1::{ElementDataType, TensorShape};
use kamerton_tensorpack::{
    FILE_HEADER_BYTE_COUNT, PAYLOAD_ALIGNMENT_BYTE_COUNT, TENSOR_RECORD_HEADER_BYTE_COUNT,
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
    tensorpack_sha256,
};

use crate::configuration::{ModelConfiguration, ParameterShapePlan};

use super::{ParameterInitializationError, ParameterRegistry, ParameterRegistryEntry};

/// Authenticates a complete canonical inventory before encoding parameter state.
///
/// # Errors
/// Returns an inventory, allocation, finite-value, or codec refusal.
pub fn dump_parameter_state(
    configuration: &ModelConfiguration,
    parameters: &ParameterRegistry,
) -> Result<EngineStateDump, EngineStateError> {
    #[cfg(any(test, feature = "test-support"))]
    super::persistence_observation::record_dump();
    let plan = ParameterShapePlan::new(configuration);
    let _ = parameter_resource_budget(&plan)?;
    require_registry_inventory(&plan, parameters)?;
    let records = encode_parameter_entries(parameters.entries())?;
    let bytes = encode_tensorpack(records)?;
    let byte_count =
        u64::try_from(bytes.len()).map_err(|_| EngineStateError::ResourceBudgetOverflow)?;
    let artifact = EngineStateArtifact::new(
        byte_count,
        tensorpack_sha256(&bytes),
        parameters.generation_identity().clone(),
        parameters.parameter_fingerprint_sha256(),
    )?;
    Ok(EngineStateDump::new(bytes, artifact))
}

/// Captures bytes and verifies the externally authenticated complete-state fingerprint.
///
/// # Errors
/// Returns an extent, digest, inventory, fingerprint, or codec refusal.
pub fn load_parameter_state(
    configuration: &ModelConfiguration,
    bytes: &[u8],
    artifact: &EngineStateArtifact,
) -> Result<ParameterRegistry, EngineStateError> {
    let candidate =
        capture_parameter_state(configuration, bytes, artifact.byte_count, &artifact.sha256)?;
    if candidate.parameter_fingerprint_sha256() != artifact.parameter_fingerprint_sha256 {
        return Err(EngineStateError::ParameterFingerprintMismatch);
    }
    Ok(candidate.with_generation(artifact.parameter_generation_id.clone()))
}

/// Captures graph-only parameters under exact byte-count and digest authorities.
///
/// # Errors
/// Returns an extent, digest, finite-value, inventory, or codec refusal.
pub fn capture_parameter_state(
    configuration: &ModelConfiguration,
    bytes: &[u8],
    byte_count: u64,
    sha256: &str,
) -> Result<ParameterRegistry, EngineStateError> {
    #[cfg(any(test, feature = "test-support"))]
    super::persistence_observation::record_load();
    Ok(ParameterRegistry::new(capture_parameter_entries(
        configuration,
        bytes,
        byte_count,
        sha256,
    )?))
}

/// Decodes and checks finite parameter entries against a captured extent and canonical model plan.
///
/// # Errors
/// Returns an extent, digest, finite-value, inventory, or codec refusal.
pub fn capture_parameter_entries(
    configuration: &ModelConfiguration,
    bytes: &[u8],
    byte_count: u64,
    sha256: &str,
) -> Result<Vec<ParameterRegistryEntry>, EngineStateError> {
    let actual = checked_byte_count(bytes, byte_count)?;
    let plan = ParameterShapePlan::new(configuration);
    let possible_headers = actual / TENSOR_RECORD_HEADER_BYTE_COUNT as u64;
    let tensor_count = u32::try_from(possible_headers).unwrap_or(u32::MAX);
    let budget = TensorPackResourceBudget::new(actual, tensor_count, actual);
    let records = decode_tensorpack(bytes, sha256, budget)?;
    host_parameters_from_records(&plan, &records)
}

/// Decodes and checks finite parameter entries under `byte_count` and the plan resource budget.
///
/// # Errors
/// Returns an extent, digest, budget, inventory, or codec refusal.
pub fn decode_admitted_parameter_entries(
    plan: &ParameterShapePlan,
    bytes: &[u8],
    declared_byte_count: u64,
    sha256: &str,
) -> Result<Vec<ParameterRegistryEntry>, EngineStateError> {
    checked_byte_count(bytes, declared_byte_count)?;
    admit_parameter_entries(plan, bytes, sha256)
}

/// Decodes and checks finite parameter entries under the plan's canonical resource budget.
///
/// # Errors
/// Returns a budget, digest, inventory, or codec refusal.
pub fn admit_parameter_entries(
    plan: &ParameterShapePlan,
    bytes: &[u8],
    sha256: &str,
) -> Result<Vec<ParameterRegistryEntry>, EngineStateError> {
    let records = decode_tensorpack(bytes, sha256, parameter_resource_budget(plan)?)?;
    host_parameters_from_records(plan, &records)
}

fn checked_byte_count(bytes: &[u8], declared: u64) -> Result<u64, EngineStateError> {
    let actual =
        u64::try_from(bytes.len()).map_err(|_| EngineStateError::ResourceBudgetOverflow)?;
    if actual != declared {
        return Err(EngineStateError::ArtifactByteCountMismatch { declared, actual });
    }
    Ok(actual)
}

/// Encodes finite host parameter entries into canonical binary32 TensorPack records.
///
/// # Errors
/// Returns an extent overflow, allocation failure, or TensorPack metadata refusal.
pub fn encode_parameter_entries(
    entries: &[ParameterRegistryEntry],
) -> Result<Vec<TensorRecord>, EngineStateError> {
    let mut records = Vec::new();
    records.try_reserve_exact(entries.len()).map_err(|_| {
        EngineStateError::ParameterMaterialization(ParameterInitializationError::AllocationFailed)
    })?;
    for entry in entries {
        let payload =
            kamerton_tensorpack::encode_binary32_payload(entry.values()).map_err(|error| {
                match error {
                    kamerton_tensorpack::Binary32PayloadEncodeError::ByteCountOverflow => {
                        EngineStateError::ResourceBudgetOverflow
                    }
                    kamerton_tensorpack::Binary32PayloadEncodeError::AllocationFailed => {
                        EngineStateError::ParameterMaterialization(
                            ParameterInitializationError::AllocationFailed,
                        )
                    }
                }
            })?;
        records.push(TensorRecord::new(
            TensorName::parse(entry.canonical_name())?,
            ElementDataType::Binary32,
            entry.shape().dimensions().to_vec(),
            payload,
        )?);
    }
    Ok(records)
}

/// Converts decoded binary32 TensorPack records into checked finite entries in canonical plan order.
///
/// # Errors
/// Returns an extent, inventory, allocation, or nonfinite-value refusal.
pub fn host_parameters_from_records(
    plan: &ParameterShapePlan,
    records: &[TensorRecord],
) -> Result<Vec<ParameterRegistryEntry>, EngineStateError> {
    let expected_count = usize::try_from(plan.parameter_count())
        .map_err(|_| EngineStateError::ResourceBudgetOverflow)?;
    if records.len() != expected_count {
        return Err(EngineStateError::ParameterInventoryMismatch);
    }
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(expected_count)
        .map_err(|_| ParameterInitializationError::AllocationFailed)?;
    for parameter_index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(parameter_index)?;
        let record = record_for_descriptor(records, &descriptor)?;
        let values = binary32_values(record)?;
        entries.push(ParameterRegistryEntry::new(descriptor, values)?);
    }
    Ok(entries)
}

fn record_for_descriptor<'record>(
    records: &'record [TensorRecord],
    descriptor: &crate::configuration::ParameterShapeDescriptor,
) -> Result<&'record TensorRecord, EngineStateError> {
    let index = records
        .binary_search_by(|record| record.name().as_str().cmp(descriptor.canonical_name()))
        .map_err(|_| EngineStateError::ParameterInventoryMismatch)?;
    let record = &records[index];
    if record.data_type() != ElementDataType::Binary32
        || record.dimensions() != descriptor.shape().dimensions()
    {
        return Err(EngineStateError::ParameterInventoryMismatch);
    }
    Ok(record)
}

/// Decodes little-endian binary32 values from one TensorPack record payload.
///
/// # Errors
/// Returns an extent, allocation, or byte-alignment refusal.
pub fn binary32_values(record: &TensorRecord) -> Result<Vec<f32>, EngineStateError> {
    kamerton_tensorpack::decode_binary32_payload(record.payload()).map_err(|error| match error {
        kamerton_tensorpack::Binary32PayloadDecodeError::UnalignedByteCount => {
            EngineStateError::ParameterInventoryMismatch
        }
        kamerton_tensorpack::Binary32PayloadDecodeError::AllocationFailed => {
            EngineStateError::ParameterMaterialization(
                ParameterInitializationError::AllocationFailed,
            )
        }
    })
}

/// Checks an ordered `(canonical_name, shape)` sequence against the complete canonical model plan.
///
/// # Errors
/// Refuses a missing, foreign, reordered, or differently shaped parameter descriptor.
pub fn require_parameter_inventory<'descriptor, Descriptors>(
    plan: &ParameterShapePlan,
    descriptors: Descriptors,
) -> Result<(), EngineStateError>
where
    Descriptors: ExactSizeIterator<Item = (&'descriptor str, &'descriptor TensorShape)>,
{
    let actual_count =
        u64::try_from(descriptors.len()).map_err(|_| EngineStateError::ResourceBudgetOverflow)?;
    if actual_count != plan.parameter_count() {
        return Err(EngineStateError::ParameterInventoryMismatch);
    }
    for (parameter_index, (canonical_name, shape)) in descriptors.enumerate() {
        let descriptor = plan.descriptor(
            u64::try_from(parameter_index).map_err(|_| EngineStateError::ResourceBudgetOverflow)?,
        )?;
        if canonical_name != descriptor.canonical_name() || shape != descriptor.shape() {
            return Err(EngineStateError::ParameterInventoryMismatch);
        }
    }
    Ok(())
}

/// Checks a privately owned finite registry against the complete canonical model plan.
/// This validates only inventory; it does not authenticate an external producer or generation.
///
/// # Errors
/// Refuses a missing, foreign, reordered, or differently shaped parameter descriptor.
pub fn require_registry_inventory(
    plan: &ParameterShapePlan,
    parameters: &ParameterRegistry,
) -> Result<(), EngineStateError> {
    require_parameter_inventory(
        plan,
        parameters
            .entries()
            .iter()
            .map(|entry| (entry.canonical_name(), entry.shape())),
    )
}

/// Returns the existing checked FP32-master container bound for one admitted parameter plan.
/// Alignment charges its maximum padding, so this is a budget, not an asserted wire length.
/// # Errors
/// Refuses configuration descriptors or any file, payload or tensor-count overflow.
pub fn parameter_resource_budget(
    plan: &ParameterShapePlan,
) -> Result<TensorPackResourceBudget, EngineStateError> {
    let tensor_count = u32::try_from(plan.parameter_count())
        .map_err(|_| EngineStateError::ResourceBudgetOverflow)?;
    let mut file_bytes = u64::try_from(FILE_HEADER_BYTE_COUNT)
        .map_err(|_| EngineStateError::ResourceBudgetOverflow)?;
    let mut payload_bytes = 0_u64;
    for parameter_index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(parameter_index)?;
        let payload = descriptor
            .shape()
            .element_count()
            .checked_mul(ElementDataType::Binary32.byte_count())
            .ok_or(EngineStateError::ResourceBudgetOverflow)?;
        payload_bytes = payload_bytes
            .checked_add(payload)
            .ok_or(EngineStateError::ResourceBudgetOverflow)?;
        file_bytes = checked_record_budget(file_bytes, &descriptor, payload)?;
    }
    Ok(TensorPackResourceBudget::new(
        file_bytes,
        tensor_count,
        payload_bytes,
    ))
}

fn checked_record_budget(
    file_bytes: u64,
    descriptor: &crate::configuration::ParameterShapeDescriptor,
    payload_bytes: u64,
) -> Result<u64, EngineStateError> {
    let header = u64::try_from(TENSOR_RECORD_HEADER_BYTE_COUNT)
        .map_err(|_| EngineStateError::ResourceBudgetOverflow)?;
    let rank = u64::try_from(descriptor.shape().dimensions().len())
        .map_err(|_| EngineStateError::ResourceBudgetOverflow)?;
    let name = u64::try_from(descriptor.canonical_name().len())
        .map_err(|_| EngineStateError::ResourceBudgetOverflow)?;
    let alignment = u64::from(PAYLOAD_ALIGNMENT_BYTE_COUNT);
    let dimension_byte_count =
        u64::try_from(size_of::<u64>()).map_err(|_| EngineStateError::ResourceBudgetOverflow)?;
    file_bytes
        .checked_add(header)
        .and_then(|value| value.checked_add(rank.checked_mul(dimension_byte_count)?))
        .and_then(|value| value.checked_add(name))
        .and_then(|value| value.checked_add(alignment - 1))
        .and_then(|value| value.checked_add(payload_bytes))
        .ok_or(EngineStateError::ResourceBudgetOverflow)
}
