//! Authenticated checkpoint projection and adoption for the rust_burn Burn parameter registry.

/// Captures authenticated graph parameters without synthesizing an initialization seed.
///
/// # Errors
///
/// Returns a typed byte-count, digest, canonical-format, inventory, route, or upload refusal.
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub fn capture_parameters(
    configuration: &AdmittedConfiguration,
    bytes: &[u8],
    sha256: &str,
    generation: Option<BurnParameterGenerationId>,
) -> Result<(InitializedBurnEngine, BurnParameterGenerationId), BurnEngineStateError> {
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let parameters = admit_parameters(&plan, bytes, sha256)?;
    let fingerprint = fingerprint(&parameters);
    let generation = generation.unwrap_or_else(|| fingerprint.clone());
    let (device, route) = super::runtime::select(configuration)?;
    let registry = upload_parameters(&device, &plan, parameters, generation, &fingerprint)?;
    let engine = super::from_registry(configuration, registry, &device, route)?;
    Ok((engine, fingerprint))
}

use burn::tensor::{TensorData, Transaction};
#[cfg(any(feature = "cpu", feature = "rocm"))]
use kamerton_configuration::AdmittedConfiguration;
use kamerton_configuration::ParameterShapePlan;
use kamerton_contracts::v1::ElementDataType;
use kamerton_host_parameters::{
    ParameterStateDump, decode_admitted_parameter_entries, host_parameters_from_records,
    parameter_resource_budget, require_parameter_inventory,
};
use kamerton_tensorpack::{
    TensorName, TensorRecord, decode_tensorpack, encode_tensorpack, tensorpack_sha256,
};

use super::parameter_readback::{BurnParameterReadbackError, binary32_payload};
use super::registry::{HostParameter, fingerprint};
use super::{
    BurnEngineStateError, BurnParameterGenerationId, BurnParameterInitializationError,
    BurnParameterRegistry, InitializedBurnEngine, copy_text,
};
pub(super) use kamerton_host_parameters::admit_parameter_entries as admit_parameters;

kamerton_host_parameters::define_engine_state_artifact!(
    /// Authenticated identity of one canonical rust_burn engine-parameter checkpoint.
    ///
    /// The transaction generation is preserved independently of the exact materialized content
    /// fingerprint. Loading recomputes the latter before adopting the former unchanged.
    BurnEngineStateArtifact,
    generation: BurnParameterGenerationId,
    error: BurnEngineStateError,
    fingerprint_doc: "Returns the content fingerprint independently recomputed from decoded parameters."
);

/// One complete in-memory rust_burn state projection and its authenticated identity.
pub type BurnEngineStateDump = ParameterStateDump<BurnEngineStateArtifact>;

pub(super) fn dump_parameter_state(
    engine: &InitializedBurnEngine,
) -> Result<BurnEngineStateDump, BurnEngineStateError> {
    let plan = ParameterShapePlan::new(&engine.model_configuration);
    let budget = parameter_resource_budget(&plan)?;
    require_registry_inventory(&plan, &engine.parameter_registry)?;
    let records = records_from_registry(&engine.parameter_registry)?;
    let bytes = encode_tensorpack(records)?;
    let byte_count =
        u64::try_from(bytes.len()).map_err(|_| BurnEngineStateError::ResourceBudgetOverflow)?;
    let sha256 = tensorpack_sha256(&bytes);

    // Returning bytes crosses an explicit checkpoint boundary, so authenticate a complete reread.
    let reread = decode_tensorpack(&bytes, &sha256, budget)?;
    let host_parameters = host_parameters_from_records(&plan, &reread)?;
    let content_generation = fingerprint(&host_parameters);
    let artifact = BurnEngineStateArtifact::new(
        byte_count,
        sha256,
        engine.parameter_generation_id().clone(),
        content_generation,
    )?;
    Ok(BurnEngineStateDump::new(bytes, artifact))
}

pub(super) fn load_parameter_state(
    engine: &mut InitializedBurnEngine,
    bytes: &[u8],
    artifact: &BurnEngineStateArtifact,
) -> Result<(), BurnEngineStateError> {
    let candidate = parameter_state_candidate(engine, bytes, artifact)?;
    engine.adopt_parameter_registry(candidate);
    Ok(())
}

pub(super) fn parameter_state_candidate(
    engine: &InitializedBurnEngine,
    bytes: &[u8],
    artifact: &BurnEngineStateArtifact,
) -> Result<BurnParameterRegistry, BurnEngineStateError> {
    let plan = ParameterShapePlan::new(&engine.model_configuration);
    let host_parameters =
        decode_admitted_parameter_entries(&plan, bytes, artifact.byte_count(), artifact.sha256())?;
    if fingerprint(&host_parameters) != *artifact.parameter_fingerprint() {
        return Err(BurnEngineStateError::ParameterGenerationMismatch);
    }

    upload_parameters(
        engine.device(),
        &plan,
        host_parameters,
        artifact.parameter_generation_id().clone(),
        artifact.parameter_fingerprint(),
    )
}

pub(super) fn upload_parameters(
    device: &burn::tensor::Device,
    plan: &ParameterShapePlan,
    parameters: Vec<HostParameter>,
    generation: BurnParameterGenerationId,
    fingerprint_expected: &BurnParameterGenerationId,
) -> Result<BurnParameterRegistry, BurnEngineStateError> {
    let candidate = BurnParameterRegistry::upload_with_generation(device, parameters, generation)?;
    require_registry_inventory(plan, &candidate)?;
    let mut candidate_records = records_from_registry(&candidate)?;
    candidate_records
        .sort_unstable_by(|left, right| left.name().as_bytes().cmp(right.name().as_bytes()));
    let candidate_host_parameters = host_parameters_from_records(plan, &candidate_records)?;
    if fingerprint(&candidate_host_parameters) != *fingerprint_expected {
        return Err(BurnEngineStateError::ParameterGenerationMismatch);
    }
    Ok(candidate)
}

fn records_from_registry(
    parameters: &BurnParameterRegistry,
) -> Result<Vec<TensorRecord>, BurnEngineStateError> {
    #[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
    crate::transfer_observation::parameter();
    let mut transaction = Transaction::default();
    for parameter in parameters.entries() {
        transaction = parameter.register_readback(transaction);
    }
    let data = transaction
        .try_execute()
        .map_err(|error| BurnEngineStateError::Runtime {
            detail: format!("{error:?}"),
        })?;
    if data.len() != parameters.len() {
        return Err(BurnEngineStateError::ParameterInventoryMismatch);
    }
    records_from_data(parameters, data)
}

fn records_from_data(
    parameters: &BurnParameterRegistry,
    data: Vec<TensorData>,
) -> Result<Vec<TensorRecord>, BurnEngineStateError> {
    let mut records = Vec::new();
    records.try_reserve_exact(parameters.len()).map_err(|_| {
        BurnEngineStateError::ParameterMaterialization(
            BurnParameterInitializationError::AllocationFailed,
        )
    })?;
    for (parameter, data) in parameters.entries().iter().zip(data) {
        let payload = parameter_payload(parameter, &data)?;
        records.push(TensorRecord::new(
            TensorName::parse(parameter.canonical_name())?,
            ElementDataType::Binary32,
            parameter.shape().dimensions().to_vec(),
            payload,
        )?);
    }
    Ok(records)
}

fn parameter_payload(
    parameter: &super::BurnParameterRegistryEntry,
    data: &TensorData,
) -> Result<Vec<u8>, BurnEngineStateError> {
    match binary32_payload(parameter.shape().dimensions(), data) {
        Ok(payload) => Ok(payload),
        Err(BurnParameterReadbackError::AllocationFailed) => {
            Err(BurnParameterInitializationError::AllocationFailed.into())
        }
        Err(BurnParameterReadbackError::ShapeOrDataTypeMismatch) => {
            Err(BurnEngineStateError::InvalidDeviceTensor {
                canonical_name: copy_text(parameter.canonical_name())?,
            })
        }
        Err(BurnParameterReadbackError::NonFiniteValue { index }) => {
            Err(BurnEngineStateError::NonFiniteMaterialized {
                canonical_name: copy_text(parameter.canonical_name())?,
                index,
            })
        }
    }
}

fn require_registry_inventory(
    plan: &ParameterShapePlan,
    parameters: &BurnParameterRegistry,
) -> Result<(), BurnEngineStateError> {
    Ok(require_parameter_inventory(
        plan,
        parameters
            .entries()
            .iter()
            .map(|entry| (entry.canonical_name(), entry.shape())),
    )?)
}
