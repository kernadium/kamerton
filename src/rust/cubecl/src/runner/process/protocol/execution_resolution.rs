//! Private exact mapping from a protocol execution identity to one offered rust_cubecl runtime route.
//!
//! The identities below are this executable's closed offer; engine registration later binds them
//! to the shared registries. A configuration outside the offer is a usage refusal, never a
//! substitution.

use kamerton_contracts::v1::{ExecutionConfiguration, ExecutionConfigurationValues};

use crate::engine::CubeClRuntimeRoute;

use super::{ExecutionIdentityField, RequestDispatchError};

/// rust_cubecl engine identity used by requests and reports.
const ENGINE_ID: &str = "rust_cubecl";
/// Numerics, including matrix products, come solely from project-owned CubeCL kernels.
const PROVIDER_ID: &str = "project_owned_cubecl";

struct OfferedRoute {
    configuration_id: &'static str,
    backend_id: &'static str,
    target_id: &'static str,
    device_id: &'static str,
    /// Compute and storage dtype; accumulation and master stay fp32 on every route.
    activation_dtype: &'static str,
    route: CubeClRuntimeRoute,
}

const OFFERED_ROUTES: &[OfferedRoute] = &[
    // GPU-only first-scope offers; source presence is not numerical admission.
    #[cfg(feature = "hip")]
    OfferedRoute {
        configuration_id: "rust_cubecl_cubecl_hip_fp32",
        backend_id: "cubecl_hip",
        target_id: "hip",
        device_id: "hip_device_0",
        activation_dtype: "fp32",
        route: CubeClRuntimeRoute::HipAccelerator,
    },
    #[cfg(feature = "hip")]
    OfferedRoute {
        configuration_id: "rust_cubecl_cubecl_hip_bf16",
        backend_id: "cubecl_hip",
        target_id: "hip",
        device_id: "hip_device_0",
        activation_dtype: "bf16",
        route: CubeClRuntimeRoute::HipAccelerator,
    },
];

pub(super) fn admitted_executions() -> Vec<ExecutionConfiguration> {
    OFFERED_ROUTES
        .iter()
        .map(|route| {
            ExecutionConfiguration::new(ExecutionConfigurationValues {
                engine_id: ENGINE_ID.into(),
                backend_id: route.backend_id.into(),
                provider_id: PROVIDER_ID.into(),
                configuration_id: route.configuration_id.into(),

                target_id: route.target_id.into(),
                device_id: route.device_id.into(),
                master_dtype: "fp32".into(),
                compute_dtype: route.activation_dtype.into(),
                accumulation_dtype: "fp32".into(),
                storage_dtype: route.activation_dtype.into(),
                materialization_permission: "forbid".into(),
            })
        })
        .collect()
}

pub(super) fn resolve_execution(
    requested: &ExecutionConfiguration,
) -> Result<CubeClRuntimeRoute, RequestDispatchError> {
    if requested.requests_fp16() {
        return Err(RequestDispatchError::Fp16NotInTrainingRecipe);
    }
    let offered = OFFERED_ROUTES
        .iter()
        .find(|offered| offered.configuration_id == requested.configuration_id())
        .ok_or(RequestDispatchError::UnsupportedExecutionIdentity(
            ExecutionIdentityField::ConfigurationId,
        ))?;
    let expectations = [
        (
            requested.engine_id(),
            ENGINE_ID,
            ExecutionIdentityField::EngineId,
        ),
        (
            requested.backend_id(),
            offered.backend_id,
            ExecutionIdentityField::BackendId,
        ),
        (
            requested.provider_id(),
            PROVIDER_ID,
            ExecutionIdentityField::ProviderId,
        ),
        (
            requested.target_id(),
            offered.target_id,
            ExecutionIdentityField::TargetId,
        ),
        (
            requested.device_id(),
            offered.device_id,
            ExecutionIdentityField::DeviceId,
        ),
        (
            requested.master_dtype(),
            "fp32",
            ExecutionIdentityField::MasterDataType,
        ),
        (
            requested.compute_dtype(),
            offered.activation_dtype,
            ExecutionIdentityField::ComputeDataType,
        ),
        (
            requested.accumulation_dtype(),
            "fp32",
            ExecutionIdentityField::AccumulationDataType,
        ),
        (
            requested.storage_dtype(),
            offered.activation_dtype,
            ExecutionIdentityField::StorageDataType,
        ),
        (
            requested.materialization_permission(),
            "forbid",
            ExecutionIdentityField::MaterializationPermission,
        ),
    ];
    expectations
        .into_iter()
        .find(|(observed, expected, _)| observed != expected)
        .map_or(Ok(offered.route), |(_, _, field)| {
            Err(RequestDispatchError::UnsupportedExecutionIdentity(field))
        })
}
