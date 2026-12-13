//! One portable route that selects its instruction level at runtime; no silent substitution.

use super::{ComputeProfile, EngineError};
use crate::kernels::{MatrixProductExecution, OutputLaneMechanism};
use kamerton_configuration::{
    ExecutionConfiguration, ExecutionConfigurationValues, NumericDataType,
};

pub(super) fn resolve(execution: &ExecutionConfiguration) -> Result<ComputeProfile, EngineError> {
    let profile = match execution.compute_data_type() {
        NumericDataType::Bfloat16 => ComputeProfile::BFloat16,
        NumericDataType::Float32 => ComputeProfile::Binary32,
        _ => return Err(EngineError::Execution),
    };
    if !offered_executions()?.contains(execution) {
        return Err(EngineError::Execution);
    }
    Ok(profile)
}

pub(super) fn require_mechanism(
    admitted: &ExecutionConfiguration,
    execution: &MatrixProductExecution,
) -> Result<(), EngineError> {
    // resolve() already authenticated every route field. Bind that exact offering
    // to actual arithmetic and scheduling, not merely to an occupied trait-object slot.
    // Portable lanes run small jobs inline and partitioned jobs on the retained worker pool.
    let actual = execution
        .output_lanes
        .as_ref()
        .map(|lanes| lanes.mechanism());
    if admitted.provider_id() != "project_owned_portable"
        || actual != Some(OutputLaneMechanism::Portable)
        || (execution.workers > 1 && execution.executor.is_none())
    {
        return Err(EngineError::Execution);
    }
    Ok(())
}

fn route(
    configuration_id: &str,
    dtype: NumericDataType,
    provider: &str,
) -> Result<ExecutionConfiguration, EngineError> {
    Ok(ExecutionConfiguration::new(ExecutionConfigurationValues {
        engine_id: "rust_optimized".into(),
        backend_id: "cpu_native".into(),
        provider_id: provider.into(),
        configuration_id: configuration_id.into(),

        target_id: "cpu".into(),
        device_id: "host_cpu".into(),
        master_data_type: NumericDataType::Float32,
        compute_data_type: dtype,
        accumulation_data_type: NumericDataType::Float32,
        storage_data_type: dtype,
        materialization_permission: "forbid".into(),
    })?)
}

/// Checks exact equality against this engine's closed proposed source offering.
/// This performs no capability attestation, preview registration, or numerical qualification.
#[must_use]
pub fn admits_protocol(execution: &kamerton_contracts::v1::ExecutionConfiguration) -> bool {
    offered_executions().is_ok_and(|routes| {
        routes
            .iter()
            .any(|route| &route.to_protocol_execution() == execution)
    })
}

/// Complete implemented configuration denominator: one architecture-selected kernel with
/// automatic inline/pool scheduling, in BF16 and FP32. Scalar selection stays observable.
pub fn offered_executions() -> Result<[ExecutionConfiguration; 2], EngineError> {
    Ok([
        route(
            "rust_optimized_cpu_portable_bf16",
            NumericDataType::Bfloat16,
            "project_owned_portable",
        )?,
        route(
            "rust_optimized_cpu_portable_fp32",
            NumericDataType::Float32,
            "project_owned_portable",
        )?,
    ])
}
