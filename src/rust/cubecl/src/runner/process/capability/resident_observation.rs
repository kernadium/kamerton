//! Executed resident cycles on each compiled and present rust_cubecl offering; no CPU availability fiction.

use super::operation_failure::OperationFailure;
use kamerton_contracts::v1::{
    TrainingStateResidencyInventory, TrainingStateResidencyRow, TrainingStateResidencyStatus,
};

#[cfg(test)]
thread_local! {
    static OBSERVED_PRODUCTS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub(super) fn observe() -> Result<TrainingStateResidencyInventory, OperationFailure> {
    let routes = super::execution_resolution::admitted_executions();
    let mut rows = Vec::new();
    for route in &routes {
        let status = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| probe(route)))
            .map_err(|_| OperationFailure::failed("CubeCL resident capability probe panicked"))??;
        rows.push(TrainingStateResidencyRow::new(route.clone(), status));
    }
    TrainingStateResidencyInventory::new(&routes, rows).map_err(OperationFailure::failed)
}

fn probe(
    route: &kamerton_contracts::v1::ExecutionConfiguration,
) -> Result<TrainingStateResidencyStatus, OperationFailure> {
    let runtime_route = super::execution_resolution::resolve_execution(route)
        .map_err(|_| OperationFailure::failed("resident inventory names an unoffered route"))?;
    let Some(device) = super::runtime_adapter::probe_resident_device(runtime_route)? else {
        return Ok(TrainingStateResidencyStatus::NotStarted);
    };
    execute(&device, &configuration(route)?)?;
    Ok(TrainingStateResidencyStatus::Implemented)
}

fn execute(
    device: &cubecl::Device,
    configuration: &kamerton_configuration::AdmittedConfiguration,
) -> Result<(), OperationFailure> {
    use kamerton_configuration::{
        AdmittedConfiguration, AuthenticatedInitializationInput, ConfigurationRecord,
        serialize_configuration,
    };
    let initialization_configuration = ConfigurationRecord::new(
        *configuration.model_configuration(),
        None,
        configuration.execution_configuration().clone(),
        None,
    );
    let initialization_bytes =
        serialize_configuration(&initialization_configuration).map_err(OperationFailure::failed)?;
    let initialization_configuration = AdmittedConfiguration::admit(
        &initialization_bytes,
        initialization_bytes.len() as u64,
        &kamerton_cryptography::sha256_hex(&initialization_bytes),
    )
    .map_err(OperationFailure::failed)?;
    let bytes = br#"{"parameter_seed":"0x0000000000000007"}"#;
    let initialization = AuthenticatedInitializationInput::admit(
        bytes,
        bytes.len() as u64,
        &kamerton_cryptography::sha256_hex(bytes),
    )
    .map_err(OperationFailure::failed)?;
    let engine = crate::initialize(device, &initialization_configuration, &initialization)
        .map_err(crate::CubeClEngineStateError::from)
        .map_err(OperationFailure::from)?;
    let workload = *configuration
        .workload_configuration()
        .ok_or_else(|| OperationFailure::failed("resident workload absent"))?;
    let mut owner = crate::CubeClResidentPredictionOwner::new(engine, workload)?;
    let shape =
        kamerton_contracts::v1::TensorShape::new(&[2, 2]).map_err(OperationFailure::failed)?;
    kamerton_host_runner::request_roles::forward_sequence::run_cycles(
        &mut owner,
        &[[0.25, -0.5, 0.75, 1.0], [-0.5, 0.75, 1.0, -0.25]],
        4,
        |owner, input| {
            owner
                .predict(&shape, input, "resident-capability-cycle")
                .map_err(kamerton_host_runner::operation_error::OperationFailure::failed)
        },
        crate::CubeClResidentPredictionOwner::completed_forward_count,
    )
    .map_err(OperationFailure::failed)?;
    #[cfg(test)]
    OBSERVED_PRODUCTS.with(|value| value.set(owner.completed_projection_count()));
    Ok(())
}

fn configuration(
    route: &kamerton_contracts::v1::ExecutionConfiguration,
) -> Result<kamerton_configuration::AdmittedConfiguration, OperationFailure> {
    use kamerton_contracts::v1::{canonicalize_protocol_json, parse_json, snapshot_json::object};
    let bytes = canonicalize_protocol_json(&object(vec![
        ("contract_id", kamerton_contracts::v1::snapshot_json::string("kamerton:configuration:1.0")),
        ("execution_configuration", route.to_protocol_json()),
        ("model_configuration", parse_json(br#"{"block_count":1,"input_width":2,"intermediate_width":2,"model_width":2,"output_bias":true,"output_width":2,"rms_epsilon":0.25}"#).map_err(OperationFailure::failed)?),
        ("optimizer_configuration", kamerton_contracts::v1::ProtocolJsonValue::Null),
        ("workload_configuration", parse_json(br#"{"batch_size":2,"loss_identity":null}"#).map_err(OperationFailure::failed)?),
    ])).map_err(OperationFailure::failed)?;
    kamerton_configuration::AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &kamerton_cryptography::sha256_hex(&bytes),
    )
    .map_err(OperationFailure::failed)
}

#[cfg(test)]
#[path = "when_resident_capabilities_are_executed_tests.rs"]
mod when_resident_capabilities_are_executed_tests;
