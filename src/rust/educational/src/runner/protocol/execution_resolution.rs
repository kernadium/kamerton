//! Private exact mapping from protocol execution identity to an educational profile.

use kamerton_contracts::v1::{ExecutionConfiguration, ExecutionConfigurationValues};

use crate::kernels::EducationalExecutionProfile;

use super::super::{ExecutionIdentityField, RequestDispatchError};

const ENGINE_ID: &str = "rust_educational";
const BACKEND_ID: &str = "cpu_scalar";
const PROVIDER_ID: &str = "project_owned_scalar";
const BINARY32_CONFIGURATION_ID: &str = "rust_educational_cpu_scalar_fp32";
const BFLOAT16_CONFIGURATION_ID: &str = "rust_educational_cpu_scalar_bf16";

#[cfg(test)]
mod when_mode_free_routes_are_resolved_tests;

pub(in crate::runner) fn admitted_executions() -> [ExecutionConfiguration; 2] {
    [
        (BFLOAT16_CONFIGURATION_ID, "bf16"),
        (BINARY32_CONFIGURATION_ID, "fp32"),
    ]
    .map(|(configuration_id, dtype)| {
        ExecutionConfiguration::new(ExecutionConfigurationValues {
            engine_id: ENGINE_ID.into(),
            backend_id: BACKEND_ID.into(),
            provider_id: PROVIDER_ID.into(),
            configuration_id: configuration_id.into(),

            target_id: "cpu".into(),
            device_id: "host_cpu".into(),
            master_dtype: "fp32".into(),
            compute_dtype: dtype.into(),
            accumulation_dtype: "fp32".into(),
            storage_dtype: dtype.into(),
            materialization_permission: "forbid".into(),
        })
    })
}

pub(in crate::runner) fn resolve_execution(
    requested: &ExecutionConfiguration,
) -> Result<EducationalExecutionProfile, RequestDispatchError> {
    if requested.requests_fp16() {
        return Err(RequestDispatchError::Fp16NotInTrainingRecipe);
    }
    let (profile, compute_data_type, storage_data_type) = match requested.configuration_id() {
        BINARY32_CONFIGURATION_ID => (
            EducationalExecutionProfile::Binary32Diagnostic,
            "fp32",
            "fp32",
        ),
        BFLOAT16_CONFIGURATION_ID => (
            EducationalExecutionProfile::BFloat16Conformance,
            "bf16",
            "bf16",
        ),
        _ => return unsupported(ExecutionIdentityField::ConfigurationId),
    };

    require(
        requested.engine_id(),
        ENGINE_ID,
        ExecutionIdentityField::EngineId,
    )?;
    require(
        requested.backend_id(),
        BACKEND_ID,
        ExecutionIdentityField::BackendId,
    )?;
    require(
        requested.provider_id(),
        PROVIDER_ID,
        ExecutionIdentityField::ProviderId,
    )?;
    require(
        requested.target_id(),
        "cpu",
        ExecutionIdentityField::TargetId,
    )?;
    require(
        requested.device_id(),
        "host_cpu",
        ExecutionIdentityField::DeviceId,
    )?;
    require(
        requested.master_dtype(),
        "fp32",
        ExecutionIdentityField::MasterDataType,
    )?;
    require(
        requested.compute_dtype(),
        compute_data_type,
        ExecutionIdentityField::ComputeDataType,
    )?;
    require(
        requested.accumulation_dtype(),
        "fp32",
        ExecutionIdentityField::AccumulationDataType,
    )?;
    require(
        requested.storage_dtype(),
        storage_data_type,
        ExecutionIdentityField::StorageDataType,
    )?;
    require(
        requested.materialization_permission(),
        "forbid",
        ExecutionIdentityField::MaterializationPermission,
    )?;
    Ok(profile)
}

fn require(
    observed: &str,
    expected: &str,
    field: ExecutionIdentityField,
) -> Result<(), RequestDispatchError> {
    if observed == expected {
        Ok(())
    } else {
        unsupported(field)
    }
}

fn unsupported<TValue>(field: ExecutionIdentityField) -> Result<TValue, RequestDispatchError> {
    Err(RequestDispatchError::UnsupportedExecutionIdentity(field))
}
