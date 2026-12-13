//! Authenticated checkpoint projection for the rust_cubecl resident parameter registry.

use cubecl::prelude::Client;
use kamerton_configuration::{ModelConfiguration, ParameterShapePlan};
use kamerton_contracts::v1::ElementDataType;
use kamerton_host_parameters::{
    ParameterStateDump, binary32_values, capture_parameter_entries,
    decode_admitted_parameter_entries, host_parameters_from_records, parameter_resource_budget,
    require_parameter_inventory,
};
use kamerton_tensorpack::{TensorName, TensorRecord, decode_tensorpack, tensorpack_sha256};

use super::registry::{HostParameter, fingerprint};
use super::state_error::CubeClEngineStateError;
use super::{
    CubeClParameterGenerationId, CubeClParameterInitializationError, CubeClParameterRegistry,
    CubeClParameterRegistryEntry, InitializedCubeClEngine,
};
use crate::write_tensor_pack;

kamerton_host_parameters::define_engine_state_artifact!(
    /// Authenticated identity of one canonical rust_cubecl engine-parameter checkpoint.
    ///
    /// The checkpoint binds its bytes to both the freshness generation it adopts on load and the
    /// content fingerprint that load recomputes; the two coincide only for an initial capture.
    CubeClEngineStateArtifact,
    generation: CubeClParameterGenerationId,
    error: CubeClEngineStateError,
    fingerprint_doc: "Returns the declared content fingerprint of the checkpoint parameters."
);

/// One complete in-memory rust_cubecl state projection and its authenticated identity.
pub type CubeClEngineStateDump = ParameterStateDump<CubeClEngineStateArtifact>;

pub(super) fn dump_parameter_state(
    engine: &InitializedCubeClEngine,
) -> Result<CubeClEngineStateDump, CubeClEngineStateError> {
    let plan = ParameterShapePlan::new(&engine.model_configuration);
    let budget = parameter_resource_budget(&plan)?;
    require_registry_inventory(&plan, &engine.parameter_registry)?;
    let records = records_from_registry(&engine.client, &engine.parameter_registry)?;
    let bytes = write_tensor_pack(records)?;
    let byte_count =
        u64::try_from(bytes.len()).map_err(|_| CubeClEngineStateError::ResourceBudgetOverflow)?;
    let sha256 = tensorpack_sha256(&bytes);

    // A returned dump is publication. Perform the TENSORPACK-001 full reread before exposing it.
    let reread = decode_tensorpack(&bytes, &sha256, budget)?;
    let host_parameters = host_parameters_from_records(&plan, &reread)?;
    let content = fingerprint(&host_parameters);
    if engine
        .parameter_registry
        .parameter_fingerprint()
        .is_some_and(|known| known != &content)
    {
        return Err(CubeClEngineStateError::ParameterGenerationMismatch);
    }
    let artifact = CubeClEngineStateArtifact::new(
        byte_count,
        sha256,
        engine.parameter_registry.generation_id().clone(),
        content,
    )?;
    Ok(CubeClEngineStateDump::new(bytes, artifact))
}

pub(crate) fn materialize_diagnostic_parameters(
    engine: &InitializedCubeClEngine,
) -> Result<Vec<Vec<f32>>, CubeClEngineStateError> {
    let plan = ParameterShapePlan::new(&engine.model_configuration);
    require_registry_inventory(&plan, &engine.parameter_registry)?;
    let records = records_from_registry(&engine.client, &engine.parameter_registry)?;
    let mut parameters = Vec::new();
    parameters.try_reserve_exact(records.len()).map_err(|_| {
        CubeClEngineStateError::ParameterMaterialization(
            CubeClParameterInitializationError::AllocationFailed,
        )
    })?;
    for record in &records {
        parameters.push(binary32_values(record)?);
    }
    Ok(parameters)
}

pub(super) fn load_parameter_state(
    engine: &mut InitializedCubeClEngine,
    bytes: &[u8],
    artifact: &CubeClEngineStateArtifact,
) -> Result<(), CubeClEngineStateError> {
    let plan = ParameterShapePlan::new(&engine.model_configuration);
    let host_parameters =
        decode_admitted_parameter_entries(&plan, bytes, artifact.byte_count(), artifact.sha256())?;
    if fingerprint(&host_parameters) != *artifact.parameter_fingerprint() {
        return Err(CubeClEngineStateError::ParameterGenerationMismatch);
    }
    // A native checkpoint adopts its saved generation unchanged (PROTOCOL-001 scope rule).
    let candidate = CubeClParameterRegistry::upload_with_generation(
        &engine.client,
        host_parameters,
        artifact.parameter_generation_id().clone(),
    )?;
    engine
        .client
        .flush()
        .map_err(|error| CubeClEngineStateError::Runtime {
            operation: "candidate upload synchronization",
            detail: error.to_string(),
        })?;

    engine.adopt_parameter_registry(candidate);
    Ok(())
}

/// Captures one complete authenticated parameter TensorPack as a fresh synchronized registry.
///
/// The container is decoded against its own captured extent before model semantics apply, so an
/// extra or larger tensor is an inventory mismatch rather than a malformed-container refusal.
/// Without an adopted generation the registry generation is the decoded content fingerprint, the
/// graph-only convention; with one, the caller has authenticated that generation for these bytes.
pub(super) fn capture_parameter_state(
    client: &Client,
    model: &ModelConfiguration,
    artifact: (&[u8], u64, &str),
    adopted: Option<CubeClParameterGenerationId>,
) -> Result<CubeClParameterRegistry, CubeClEngineStateError> {
    let host_parameters = decode_parameter_tensorpack(model, artifact)?;
    let registry = match adopted {
        Some(generation) => {
            CubeClParameterRegistry::upload_with_generation(client, host_parameters, generation)?
        }
        None => CubeClParameterRegistry::upload(client, host_parameters)?,
    };
    client
        .flush()
        .map_err(|error| CubeClEngineStateError::Runtime {
            operation: "captured upload synchronization",
            detail: error.to_string(),
        })?;
    Ok(registry)
}

/// Decodes one complete authenticated TensorPack whose records follow the model's parameter plan.
///
/// Parameters and their gradient snapshot share this shape: one finite binary32 record per
/// canonical parameter name. The container is decoded against its own captured extent first.
pub(crate) fn decode_parameter_tensorpack(
    model: &ModelConfiguration,
    (bytes, byte_count, sha256): (&[u8], u64, &str),
) -> Result<Vec<HostParameter>, CubeClEngineStateError> {
    Ok(capture_parameter_entries(model, bytes, byte_count, sha256)?)
}

fn records_from_registry(
    client: &Client,
    parameters: &CubeClParameterRegistry,
) -> Result<Vec<TensorRecord>, CubeClEngineStateError> {
    let mut records = Vec::new();
    records.try_reserve_exact(parameters.len()).map_err(|_| {
        CubeClEngineStateError::ParameterMaterialization(
            CubeClParameterInitializationError::AllocationFailed,
        )
    })?;
    for entry in parameters.entries() {
        records.push(record_from_entry(client, entry)?);
    }
    Ok(records)
}

fn record_from_entry(
    client: &Client,
    entry: &CubeClParameterRegistryEntry,
) -> Result<TensorRecord, CubeClEngineStateError> {
    #[cfg(test)]
    crate::transfer_observation::parameter();
    let runtime_bytes = client
        .read_one(entry.tensor().handle.clone())
        .map_err(|error| CubeClEngineStateError::Runtime {
            operation: "parameter readback",
            detail: error.to_string(),
        })?;
    let element_count = usize::try_from(entry.shape().element_count())
        .map_err(|_| CubeClEngineStateError::ResourceBudgetOverflow)?;
    let expected = element_count
        .checked_mul(size_of::<f32>())
        .ok_or(CubeClEngineStateError::ResourceBudgetOverflow)?;
    if runtime_bytes.len() != expected {
        return Err(CubeClEngineStateError::ReadbackByteCountMismatch {
            canonical_name: entry.canonical_name().to_owned(),
            expected,
            actual: runtime_bytes.len(),
        });
    }
    let mut payload = Vec::new();
    payload.try_reserve_exact(expected).map_err(|_| {
        CubeClEngineStateError::ParameterMaterialization(
            CubeClParameterInitializationError::AllocationFailed,
        )
    })?;
    let (chunks, remainder) = runtime_bytes.as_chunks::<4>();
    debug_assert!(remainder.is_empty());
    for (index, bytes) in chunks.iter().enumerate() {
        let value = f32::from_ne_bytes(*bytes);
        if !value.is_finite() {
            return Err(CubeClEngineStateError::NonFiniteMaterialized {
                canonical_name: entry.canonical_name().to_owned(),
                index,
            });
        }
        payload.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    Ok(TensorRecord::new(
        TensorName::parse(entry.canonical_name())?,
        ElementDataType::Binary32,
        entry.shape().dimensions().to_vec(),
        payload,
    )?)
}

fn require_registry_inventory(
    plan: &ParameterShapePlan,
    parameters: &CubeClParameterRegistry,
) -> Result<(), CubeClEngineStateError> {
    Ok(require_parameter_inventory(
        plan,
        parameters
            .entries()
            .iter()
            .map(|entry| (entry.canonical_name(), entry.shape())),
    )?)
}
