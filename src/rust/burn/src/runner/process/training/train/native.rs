//! Each ordered or cyclic batch advances the same private resumed owner; only final state publishes.

use super::super::{
    PublishedPhase, graph, parameter_authority::Failure, training_state, update_publication,
};
use crate::{
    engine::BurnResidentLoss, optimizer::OptimizerFreezeSelection, runner::BurnTrainingState,
};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue, snapshot_json::array};
use kamerton_host_runner::{
    ordinary_session::PreparedSession,
    request_roles::{
        train_request::TrainInputPair,
        train_sequence::{FinalStepRecord, StepIdentity, TrainCycleDriver, TrainWork},
    },
};
use kamerton_runner_support::AuthenticatedInputs;

struct PreparedPair {
    identity: StepIdentity,
    batch: graph::RequiredGraphSources,
}

/// One admitted native owner; no state snapshot or artifact is captured between RUNs.
pub(in crate::process) struct PreparedTrain {
    request: EngineRequest,
    state: Option<BurnTrainingState>,
    freeze: OptimizerFreezeSelection,
    before: training_state::BeforeIdentity,
    pairs: Vec<PreparedPair>,
    driver: TrainCycleDriver<ProtocolJsonValue, FinalStepRecord<BurnResidentLoss>>,
}

pub(super) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: AdmittedConfiguration,
    pairs: &[TrainInputPair<'_>],
    source: &mut Option<String>,
) -> Result<PublishedPhase, Failure> {
    let mut prepared = PreparedTrain::new(request, authenticated, configuration, pairs, source)?;
    prepared.run(prepared.work_limit())?;
    prepared.finish()
}

impl PreparedTrain {
    pub(in crate::process) fn new(
        request: &EngineRequest,
        authenticated: &AuthenticatedInputs,
        configuration: AdmittedConfiguration,
        pairs: &[TrainInputPair<'_>],
        admitted_source: &mut Option<String>,
    ) -> Result<Self, Failure> {
        Self::new_session(
            request,
            authenticated,
            configuration,
            pairs,
            TrainWork::exact(pairs.len()),
            admitted_source,
        )
    }

    pub(in crate::process) fn new_session(
        request: &EngineRequest,
        authenticated: &AuthenticatedInputs,
        configuration: AdmittedConfiguration,
        pairs: &[TrainInputPair<'_>],
        work: TrainWork,
        admitted_source: &mut Option<String>,
    ) -> Result<Self, Failure> {
        let freeze = training_state::freeze(request, authenticated, &configuration)?;
        let (state, _) = training_state::load(request, authenticated, configuration)?;
        let before = training_state::before_identity(&state, admitted_source);
        let prepared_pairs = pairs
            .iter()
            .map(|pair| {
                Ok(PreparedPair {
                    identity: StepIdentity::new(pair.ordinal.clone(), pair.input, pair.target),
                    batch: graph::required_sources_named(
                        request,
                        authenticated,
                        state.configuration(),
                        (pair.input.name(), pair.target.name()),
                    )?,
                })
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        super::super::ordinary_capability::require(
            state.configuration().execution_configuration(),
        )?;
        let driver = TrainCycleDriver::new(work, prepared_pairs.len(), before.update_count);
        Ok(Self {
            request: request.clone(),
            state: Some(state),
            freeze,
            before,
            pairs: prepared_pairs,
            driver,
        })
    }

    pub(in crate::process) fn source_configuration(&self) -> &str {
        &self.before.source_configuration
    }

    pub(in crate::process) const fn work_limit(&self) -> usize {
        self.driver.work_limit()
    }

    #[cfg(test)]
    pub(in crate::process) fn set_completion_primitive(
        &mut self,
        primitive: std::sync::Arc<dyn crate::engine::completion::BurnCompletionPrimitive>,
    ) {
        if let Some(state) = &mut self.state {
            state.set_completion_primitive(primitive);
        }
    }

    fn run_prefix(&mut self, count: usize) -> Result<u64, Failure> {
        let pairs = &self.pairs;
        let freeze = &self.freeze;
        self.driver.run_prefix(
            &mut self.state,
            count,
            |state, step_index| {
                let prepared = &pairs[step_index];
                let record = execute_step(state, &prepared.batch, freeze)?;
                prepared
                    .identity
                    .record_json(&record)
                    .map_err(super::super::outcome::operation_failure)
            },
            |state, step_index| execute_deferred_step(state, &pairs[step_index].batch, freeze),
            |state| state.optimizer_state().cohort_ages().update_count_value(),
            |error| super::super::outcome::operation_failure(error.into()),
        )
    }

    fn final_products(mut self) -> Result<PublishedPhase, Failure> {
        let pairs = self.pairs;
        let (state, _completed, records) = self.driver.finish(
            &mut self.state,
            |error| super::super::outcome::operation_failure(error.into()),
            |_state, index, record| {
                let loss = record
                    .loss
                    .read()
                    .map_err(super::super::outcome::execution_failure)?;
                pairs[index]
                    .identity
                    .transition_json(
                        loss,
                        &record.incoming_generation,
                        &record.outgoing_generation,
                    )
                    .map_err(super::super::outcome::operation_failure)
            },
        )?;
        let products = update_publication::state_products(&state)?;
        let provenance = update_publication::provenance_with_steps(
            &self.request,
            &products,
            (array([]), array(records)),
            &self.before.source_configuration,
            (&self.before.parameter_generation, self.before.update_count),
            (
                state.engine().parameter_generation_id().as_str(),
                state.optimizer_state().cohort_ages().update_count_value(),
            ),
        )?;
        Ok((products, provenance))
    }
}

impl PreparedSession for PreparedTrain {
    type Product = PublishedPhase;
    type Failure = Failure;

    fn run(&mut self, count: usize) -> Result<u64, Failure> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_prefix(count)))
            .unwrap_or_else(|_| Err((1, "Burn ROCm train sequence panicked".into())))
    }

    fn finish(self) -> Result<PublishedPhase, Failure> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.final_products()))
            .unwrap_or_else(|_| Err((1, "Burn ROCm train sequence panicked".into())))
    }
}

fn run_step_with<Loss>(
    state: &mut BurnTrainingState,
    batch: &graph::RequiredGraphSources,
    complete: impl FnOnce(
        &mut BurnTrainingState,
        &crate::engine::BurnResidentForwardResult,
        &crate::engine::BurnGraphTarget<'_>,
    ) -> Result<Loss, Failure>,
) -> Result<FinalStepRecord<Loss>, Failure> {
    let incoming_generation = state.engine().parameter_generation_id().as_str().to_owned();
    let prediction = state
        .forward_resident(&batch.shape, &batch.values, &batch.batch_identity)
        .map_err(super::super::outcome::execution_failure)?;
    let loss = complete(state, &prediction, &batch.target.view())?;
    let outgoing_generation = state.engine().parameter_generation_id().as_str().to_owned();
    Ok(FinalStepRecord {
        incoming_generation,
        outgoing_generation,
        loss,
    })
}

fn execute_deferred_step(
    state: &mut BurnTrainingState,
    batch: &graph::RequiredGraphSources,
    freeze: &OptimizerFreezeSelection,
) -> Result<FinalStepRecord<BurnResidentLoss>, Failure> {
    run_step_with(state, batch, |state, prediction, target| {
        let candidate = state
            .prepare_resident_training_step_deferred(
                prediction,
                target,
                &batch.batch_identity,
                freeze,
            )
            .map_err(super::super::outcome::execution_failure)?;
        state
            .adopt_deferred_training_step(candidate)
            .map_err(super::super::outcome::execution_failure)
    })
}

fn execute_step(
    state: &mut BurnTrainingState,
    batch: &graph::RequiredGraphSources,
    freeze: &OptimizerFreezeSelection,
) -> Result<FinalStepRecord<f32>, Failure> {
    run_step_with(state, batch, |state, prediction, target| {
        let candidate = state
            .prepare_resident_training_step(prediction, target, &batch.batch_identity, freeze)
            .map_err(super::super::outcome::execution_failure)?;
        let loss = candidate.loss();
        state
            .adopt_training_step(candidate)
            .map_err(super::super::outcome::execution_failure)?;
        Ok(loss)
    })
}

#[cfg(all(test, feature = "cpu"))]
#[path = "native/when_prepared_train_runs_tests.rs"]
pub(in crate::process) mod when_prepared_train_runs_tests;
