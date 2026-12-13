//! Exact candidate execution identity for the implemented Burn numerical mechanism.

use kamerton_contracts::v1::{ExecutionConfiguration, ExecutionConfigurationValues};

pub(super) const ENGINE: &str = "rust_burn";

/// Explicit CPU/GPU identities for the same model, without a mode selector or automatic fallback.
pub(super) fn offered(execution: &ExecutionConfiguration) -> bool {
    offerings().iter().any(|route| route == execution)
}

pub(super) fn offerings() -> Vec<ExecutionConfiguration> {
    let mut routes = Vec::new();
    if cfg!(feature = "rocm") {
        routes.push(admitted_execution());
    }
    if cfg!(feature = "cpu") {
        routes.extend([
            admitted_cpu_execution("bf16"),
            admitted_cpu_execution("fp32"),
        ]);
    }
    routes
}

pub(crate) fn admitted_cpu_execution(dtype: &str) -> ExecutionConfiguration {
    ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: ENGINE.into(),
        backend_id: "burn_flex".into(),
        provider_id: "burn".into(),
        configuration_id: format!("rust_burn_flex_{dtype}").into(),

        target_id: "cpu".into(),
        device_id: "cpu_host".into(),
        master_dtype: "fp32".into(),
        compute_dtype: dtype.into(),
        accumulation_dtype: "fp32".into(),
        storage_dtype: dtype.into(),
        materialization_permission: "forbid".into(),
    })
}

pub(crate) fn admitted_execution() -> ExecutionConfiguration {
    ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: ENGINE.into(),
        backend_id: "burn_rocm".into(),
        provider_id: "burn".into(),
        configuration_id: "rust_burn_rocm_bf16".into(),

        target_id: "hip".into(),
        device_id: "hip_device_0".into(),
        master_dtype: "fp32".into(),
        compute_dtype: "bf16".into(),
        accumulation_dtype: "fp32".into(),
        storage_dtype: "bf16".into(),
        materialization_permission: "forbid".into(),
    })
}
