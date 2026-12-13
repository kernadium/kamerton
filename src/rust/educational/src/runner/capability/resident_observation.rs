//! Resident-prediction capability: an actual short resident run on each offered CPU route, not a
//! declared support flag.

use super::super::operation_error::OperationFailure;
use super::super::protocol::execution_resolution;
use crate::configuration::{
    AdmittedConfiguration, AuthenticatedInitializationInput, WorkloadConfiguration,
};
use crate::data_type::Tensor;
use crate::engine::{ResidentPredictionOwner, initialize};
use kamerton_contracts::v1::{
    ExecutionConfiguration, TensorShape, TrainingStateResidencyInventory,
    TrainingStateResidencyRow, TrainingStateResidencyStatus, canonicalize_protocol_json,
};
use kamerton_cryptography::sha256_hex;
use kamerton_host_runner::request_roles::forward_sequence;

/// Forwards per probe: two distinct inputs, each predicted twice.
const PROBE_FORWARD_COUNT: usize = 4;

#[cfg(test)]
thread_local! {
    /// Each probe's (completed forwards, completed projections, block count), for the tests.
    static COMPLETED_PROBES: std::cell::RefCell<Vec<(u64, u64, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs the resident probe on every offered route and records each one that completed.
pub(in crate::runner) fn observe() -> Result<TrainingStateResidencyInventory, OperationFailure> {
    let routes = execution_resolution::admitted_executions();
    let mut rows = Vec::new();
    for route in &routes {
        std::panic::catch_unwind(|| run_probe(route)).map_err(|_| {
            OperationFailure::failed("educational resident capability probe panicked")
        })??;
        rows.push(TrainingStateResidencyRow::new(
            route.clone(),
            TrainingStateResidencyStatus::Implemented,
        ));
    }
    TrainingStateResidencyInventory::new(&routes, rows).map_err(OperationFailure::failed)
}

fn run_probe(route: &ExecutionConfiguration) -> Result<(), OperationFailure> {
    let configuration = probe_configuration(route)?;
    let seed = br#"{"parameter_seed":"0x0000000000000007"}"#;
    let seed = AuthenticatedInitializationInput::admit(seed, seed.len() as u64, &sha256_hex(seed))
        .map_err(OperationFailure::failed)?;
    let profile =
        execution_resolution::resolve_execution(route).map_err(OperationFailure::failed)?;
    let engine = initialize(&configuration, &seed).map_err(OperationFailure::failed)?;
    let mut owner = ResidentPredictionOwner::new(
        engine,
        WorkloadConfiguration::new(1, None).map_err(OperationFailure::failed)?,
        profile,
    )
    .map_err(OperationFailure::failed)?;
    let shape = TensorShape::new(&[1, 2]).map_err(OperationFailure::failed)?;
    let bound_inputs = [vec![0.25, -0.5], vec![-0.5, 0.75]]
        .into_iter()
        .map(|values| {
            let input = Tensor::new(values, shape.clone()).map_err(OperationFailure::failed)?;
            owner
                .bind_input(&input.view().map_err(OperationFailure::failed)?)
                .map_err(OperationFailure::failed)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let _last_prediction = forward_sequence::run_cycles(
        &mut owner,
        &bound_inputs,
        PROBE_FORWARD_COUNT,
        |owner, input| owner.predict(input).map_err(OperationFailure::failed),
        ResidentPredictionOwner::completed_forward_count,
    )?;
    #[cfg(test)]
    COMPLETED_PROBES.with(|probes| {
        probes.borrow_mut().push((
            owner.completed_forward_count(),
            owner.completed_projection_count(),
            configuration.model_configuration().block_count() as u64,
        ));
    });
    Ok(())
}

fn probe_configuration(
    route: &ExecutionConfiguration,
) -> Result<AdmittedConfiguration, OperationFailure> {
    // Derived: the smallest biased one-block graph, two wide; a support probe only, never an
    // accuracy or speed claim. The workload is set when the owner is created.
    let execution = String::from_utf8(canonicalize_protocol_json(&route.to_protocol_json())?)
        .map_err(OperationFailure::failed)?;
    let bytes = format!(
        r#"{{"contract_id":"{contract}","execution_configuration":{execution},"model_configuration":{{"block_count":1,"input_width":2,"intermediate_width":2,"model_width":2,"output_bias":true,"output_width":2,"rms_epsilon":0.25}},"optimizer_configuration":null,"workload_configuration":null}}"#,
        contract = kamerton_configuration::CONTRACT_ID,
    );
    AdmittedConfiguration::admit(
        bytes.as_bytes(),
        bytes.len() as u64,
        &sha256_hex(bytes.as_bytes()),
    )
    .map_err(OperationFailure::failed)
}

#[cfg(test)]
mod when_resident_capabilities_are_executed_tests;
