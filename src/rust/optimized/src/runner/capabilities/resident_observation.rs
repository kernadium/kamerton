//! Executed minimal resident cycles over every exact admitted route, not a static support flag.

use crate::engine::{EngineError, Parameters, ResidentPredictionOwner};
use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationRecord, ModelConfiguration, ModelConfigurationValues,
    WorkloadConfiguration, serialize_configuration,
};
use kamerton_contracts::v1::{
    TrainingStateResidencyInventory, TrainingStateResidencyRow, TrainingStateResidencyStatus,
};
use kamerton_host_runner::operation_error::OperationFailure;

#[cfg(test)]
thread_local! {
    static PROJECTION_WITNESSES: std::cell::RefCell<Vec<std::sync::Arc<std::sync::atomic::AtomicU64>>>
        = const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn observe() -> Result<TrainingStateResidencyInventory, OperationFailure> {
    let routes = crate::engine::offered_executions()?;
    let mut rows = Vec::new();
    for execution in &routes {
        let protocol = execution.to_protocol_execution();
        let mut owner = owner(execution)?;
        let batches = [vec![0.25], vec![-0.5]]
            .into_iter()
            .map(|input| owner.bind_input(input, 1))
            .collect::<Result<Vec<_>, _>>()?;
        let _output = kamerton_host_runner::request_roles::forward_sequence::run_cycles(
            &mut owner,
            &batches,
            4,
            ResidentPredictionOwner::predict,
            ResidentPredictionOwner::completed_forward_count,
        )?;
        rows.push(TrainingStateResidencyRow::new(
            protocol,
            TrainingStateResidencyStatus::Implemented,
        ));
    }
    let routes = routes.map(|execution| execution.to_protocol_execution());
    TrainingStateResidencyInventory::new(&routes, rows).map_err(OperationFailure::failed)
}

fn owner(
    execution: &kamerton_configuration::ExecutionConfiguration,
) -> Result<ResidentPredictionOwner, OperationFailure> {
    // Derived support-only tiny one-block fixture; never accuracy or performance evidence.
    let model = ModelConfiguration::new(ModelConfigurationValues {
        input_width: 1,
        model_width: 1,
        intermediate_width: 1,
        block_count: 1,
        output_width: 1,
        output_bias: false,
        rms_epsilon: 0.25,
    })
    .map_err(EngineError::from)?;
    let record = ConfigurationRecord::new(
        model,
        None,
        execution.clone(),
        Some(WorkloadConfiguration::new(1, None).map_err(EngineError::from)?),
    );
    let bytes = serialize_configuration(&record).map_err(EngineError::from)?;
    let configuration = AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &kamerton_cryptography::sha256_hex(&bytes),
    )
    .map_err(EngineError::from)?;
    let engine = super::super::compose_engine(Parameters::initialize(model, 7)?, configuration, 1)?;
    let owner = ResidentPredictionOwner::new(engine)?;
    #[cfg(test)]
    PROJECTION_WITNESSES.with(|witnesses| {
        witnesses
            .borrow_mut()
            .push(owner.completed_projection_witness());
    });
    Ok(owner)
}

#[cfg(test)]
mod when_resident_observations_are_executed_tests;
