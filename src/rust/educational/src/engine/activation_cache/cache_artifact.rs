//! Immutable engine-owned activation-cache TensorPack boundary over actual retained native stores.

use super::super::graph_execution::graph_state::RetainedForwardState;
use super::super::{GraphForwardResult, InitializedEngine};
use super::cache_error::CacheArtifactError;
use super::cache_tensor::require_metadata;
use crate::configuration::{AdmittedConfiguration, NumericDataType};
use crate::data_type::BFloat16;
use crate::kernels::{EducationalExecutionProfile, OperatorError};
use kamerton_tensorpack::{
    TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
};
use std::{collections::BTreeMap, sync::Arc};

/// Serializes the current forward authority's stored tensors without executing a graph operator.
///
/// # Errors
/// Refuses stale authority, configuration mismatch, or an unrepresentable TensorPack.
pub fn dump_activation_cache(
    engine: &InitializedEngine,
    forward: &GraphForwardResult,
    configuration: &AdmittedConfiguration,
) -> Result<Vec<u8>, CacheArtifactError> {
    super::super::graph::require_authority(engine, forward, forward.batch_identity())?;
    let state = engine
        .forward_state
        .as_ref()
        .ok_or(OperatorError::StaleOrMissingCache)?;
    if engine.model_configuration() != *configuration.model_configuration()
        || configuration.workload_configuration() != Some(&state.workload())
        || !matches_profile(configuration, state.profile())
    {
        return Err(CacheArtifactError::IdentityMismatch);
    }
    let fingerprint = engine.parameter_registry().parameter_fingerprint_sha256();
    let records = match state {
        RetainedForwardState::Binary32(state) => {
            super::cache_records::encode(state, configuration.configuration_sha256(), fingerprint)?
        }
        RetainedForwardState::BFloat16(state) => {
            super::cache_records::encode(state, configuration.configuration_sha256(), fingerprint)?
        }
    };
    encode_tensorpack(records).map_err(CacheArtifactError::format)
}

/// Restores fresh one-use authority exclusively from authenticated stored cache tensors.
///
/// The caller authenticates the original producer report/build and adopts the bound generation.
/// This boundary checks actual parameter fingerprint, complete configuration, batch and every record.
/// No source input is accepted, and no forward numerical operation is called.
///
/// # Errors
/// Refuses occupied native authority, malformed cache, identity mismatch or nonfinite stores.
pub fn restore_activation_cache(
    engine: &mut InitializedEngine,
    configuration: &AdmittedConfiguration,
    payload: &[u8],
    sha256: &str,
    batch: &str,
    profile: EducationalExecutionProfile,
) -> Result<GraphForwardResult, CacheArtifactError> {
    if engine.forward_state.is_some() || engine.activation_cache.is_some() {
        return Err(OperatorError::StaleOrMissingCache.into());
    }
    if engine.model_configuration() != *configuration.model_configuration()
        || !matches_profile(configuration, profile)
    {
        return Err(CacheArtifactError::IdentityMismatch);
    }
    let workload = *configuration
        .workload_configuration()
        .ok_or(CacheArtifactError::IdentityMismatch)?;
    let count = u32::try_from(configuration.model_configuration().block_count())
        .map_err(CacheArtifactError::format)?
        .checked_mul(7)
        .and_then(|count| count.checked_add(11))
        .ok_or_else(|| CacheArtifactError::format("record count overflow"))?;
    let records = decode_tensorpack(
        payload,
        sha256,
        TensorPackResourceBudget::new(payload.len() as u64, count, payload.len() as u64),
    )
    .map_err(CacheArtifactError::format)?;
    let mut records = records
        .into_iter()
        .map(|record| (record.name().as_str().to_owned(), record))
        .collect();
    require_identities(&mut records, engine, configuration, batch)?;
    let bias = configuration.model_configuration().output_bias();
    let (state, authority) = match profile {
        EducationalExecutionProfile::Binary32Diagnostic => {
            let state = Arc::new(super::cache_restore::restore::<f32>(
                engine,
                workload,
                batch,
                &mut records,
            )?);
            let authority =
                super::cache_authority::bind(engine.parameter_registry(), &state, bias)?;
            (RetainedForwardState::Binary32(state), authority)
        }
        EducationalExecutionProfile::BFloat16Conformance => {
            let state = Arc::new(super::cache_restore::restore::<BFloat16>(
                engine,
                workload,
                batch,
                &mut records,
            )?);
            let authority =
                super::cache_authority::bind(engine.parameter_registry(), &state, bias)?;
            (RetainedForwardState::BFloat16(state), authority)
        }
    };
    let result = GraphForwardResult::restored(state.clone());
    engine.forward_state = Some(state);
    engine.activation_cache = Some(authority);
    Ok(result)
}

fn matches_profile(
    configuration: &AdmittedConfiguration,
    profile: EducationalExecutionProfile,
) -> bool {
    let dtype = match profile {
        EducationalExecutionProfile::Binary32Diagnostic => NumericDataType::Float32,
        EducationalExecutionProfile::BFloat16Conformance => NumericDataType::Bfloat16,
    };
    let execution = configuration.execution_configuration();
    execution.compute_data_type() == dtype && execution.storage_data_type() == dtype
}

fn require_identities(
    records: &mut BTreeMap<String, TensorRecord>,
    engine: &InitializedEngine,
    configuration: &AdmittedConfiguration,
    batch: &str,
) -> Result<(), CacheArtifactError> {
    for (name, value) in [
        ("metadata.snapshot_type", "activation_cache_v1"),
        (
            "metadata.configuration_sha256",
            configuration.configuration_sha256(),
        ),
        (
            "metadata.parameter_generation_id",
            engine.parameter_generation_id(),
        ),
        (
            "metadata.parameter_fingerprint_sha256",
            engine.parameter_registry().parameter_fingerprint_sha256(),
        ),
        ("metadata.batch_identity", batch),
    ] {
        require_metadata(records, name, value.as_bytes())?;
    }
    Ok(())
}
