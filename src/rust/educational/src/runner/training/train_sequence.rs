//! Private ordered train composition, reusing the exact single native step owner.

use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::forward::forward_tensors::ForwardTarget;
use super::super::operation_error::OperationFailure;
use super::train_request::TrainInputPair;
use super::training_state::TrainingState;
use super::training_step::{FinalStateIdentity, StateIdentity, TrainingStep, TrainingTransition};
use crate::configuration::AdmittedConfiguration;
use crate::data_type::Tensor;
use crate::optimizer::OptimizerFreezeSelection;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};
use kamerton_host_runner::request_roles::train_sequence::{
    StepIdentity, TrainCycleDriver, TrainWork,
};

pub(in crate::runner) struct PreparedStep {
    pub(in crate::runner) identity: StepIdentity,
    pub(in crate::runner) input: Tensor<f32>,
    pub(in crate::runner) target: ForwardTarget,
}

pub(in crate::runner) struct TrainResult {
    pub(in crate::runner) final_step: TrainingStep,
    pub(in crate::runner) before: StateIdentity,
    pub(in crate::runner) source_configuration_sha256: String,
    pub(in crate::runner) steps: Vec<ProtocolJsonValue>,
}

/// Scalar/lineage progress backed by the family's shared [`TrainCycleDriver`].
pub(in crate::runner) struct TrainProgress {
    before: StateIdentity,
    source_configuration_sha256: String,
    driver: TrainCycleDriver<ProtocolJsonValue, TrainingTransition>,
}

impl TrainProgress {
    pub(in crate::runner) fn for_work(
        state: &TrainingState,
        source_configuration_sha256: String,
        work: TrainWork,
        pair_count: usize,
    ) -> Self {
        let before = StateIdentity::capture(state);
        let driver = TrainCycleDriver::new(work, pair_count, before.update_count);
        Self {
            before,
            source_configuration_sha256,
            driver,
        }
    }

    pub(in crate::runner) const fn work_limit(&self) -> usize {
        self.driver.work_limit()
    }

    pub(in crate::runner) fn source_configuration(&self) -> &str {
        &self.source_configuration_sha256
    }

    pub(in crate::runner) fn run_prefix(
        &mut self,
        owner: &mut Option<TrainingState>,
        count: usize,
        configuration: &AdmittedConfiguration,
        steps: &[PreparedStep],
        freeze: &OptimizerFreezeSelection,
    ) -> Result<u64, OperationFailure> {
        self.driver.run_prefix(
            owner,
            count,
            |state, step_index| {
                let pair = &steps[step_index];
                let step = execute_pair(state, configuration, pair, freeze)?;
                pair.identity.transition_json(
                    step.loss,
                    &step.before.generation,
                    &step.after.generation,
                )
            },
            |state, step_index| execute_pair(state, configuration, &steps[step_index], freeze),
            |state| {
                state
                    .optimizer
                    .optimizer_state()
                    .cohort_ages()
                    .update_count()
            },
            OperationFailure::from,
        )
    }

    pub(in crate::runner) fn finish(
        self,
        owner: &mut Option<TrainingState>,
        configuration: &AdmittedConfiguration,
        steps: &[PreparedStep],
    ) -> Result<(TrainingState, TrainResult), OperationFailure> {
        let (state, _completed, rows) = self.driver.finish(
            owner,
            OperationFailure::from,
            |_state, index, transition| {
                steps[index].identity.transition_json(
                    transition.loss,
                    &transition.before.generation,
                    &transition.after.generation,
                )
            },
        )?;
        let identity = FinalStateIdentity {
            before: self.before.clone(),
            after: StateIdentity::capture(&state),
            source_configuration_sha256: self.source_configuration_sha256.clone(),
        };
        let result = TrainResult {
            final_step: super::training_step::capture_final(&state, configuration, identity)?,
            before: self.before,
            source_configuration_sha256: self.source_configuration_sha256,
            steps: rows,
        };
        Ok((state, result))
    }
}

fn execute_pair(
    state: &mut TrainingState,
    configuration: &AdmittedConfiguration,
    pair: &PreparedStep,
    freeze: &OptimizerFreezeSelection,
) -> Result<TrainingTransition, OperationFailure> {
    super::training_step::advance(
        state,
        configuration,
        &pair.input.view().map_err(OperationFailure::usage)?,
        &pair.target.view()?,
        freeze,
    )
}

pub(in crate::runner) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    pairs: Vec<TrainInputPair<'_>>,
) -> Result<Vec<PreparedStep>, OperationFailure> {
    pairs
        .into_iter()
        .map(|references| {
            let input = super::super::forward::forward_tensors::input_role(
                request,
                authenticated,
                configuration,
                references.input.name(),
            )?;
            let target = super::super::forward::forward_tensors::target_role(
                request,
                authenticated,
                configuration,
                references.target.name(),
            )?;
            crate::engine::validate_graph_target(
                *configuration.model_configuration(),
                *configuration
                    .workload_configuration()
                    .ok_or_else(|| OperationFailure::usage("train workload absent"))?,
                &target.view()?,
            )
            .map_err(crate::engine::GraphExecutionError::from)?;
            Ok(PreparedStep {
                identity: StepIdentity::new(
                    references.ordinal,
                    references.input,
                    references.target,
                ),
                input,
                target,
            })
        })
        .collect()
}

#[cfg(test)]
pub(in crate::runner) fn execute(
    state: TrainingState,
    configuration: &AdmittedConfiguration,
    prepared: &[PreparedStep],
    freeze: &OptimizerFreezeSelection,
) -> Result<(TrainingState, TrainResult), OperationFailure> {
    let mut progress = TrainProgress::for_work(
        &state,
        state.source_configuration()?.to_owned(),
        TrainWork::exact(prepared.len()),
        prepared.len(),
    );
    let mut owner = Some(state);
    progress.run_prefix(&mut owner, prepared.len(), configuration, prepared, freeze)?;
    progress.finish(&mut owner, configuration, prepared)
}
