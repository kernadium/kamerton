//! One real training state across contiguous or cyclic pairs, with final-only publication.

use super::{
    apply_failure,
    graph_tensors::{HostTensor, TargetTensor},
    operation_failure::OperationFailure,
    optimizer_transaction::{self, Before, BeforeIdentity},
    phase_authority::{self, TransactionIdentity},
    runtime_adapter,
    train_application::TrainInputs,
    update_evidence,
    verb_publication::PreparedOutcome,
};
use crate::engine::{CubeClResidentLoss, CubeClRuntimeRoute};
use crate::{CubeClTrainingState, optimizer::OptimizerFreezeSelection};
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};
use kamerton_host_runner::{
    ordinary_session::PreparedSession,
    request_roles::train_sequence::{FinalStepRecord, StepIdentity, TrainCycleDriver, TrainWork},
};

struct PreparedStep {
    identity: StepIdentity,
    input: HostTensor<f32>,
    target: TargetTensor,
    batch_identity: String,
}

pub(super) struct PreparedTrain {
    route: CubeClRuntimeRoute,
    training: Option<CubeClTrainingState>,
    request: EngineRequest,
    before: BeforeIdentity,
    freeze: OptimizerFreezeSelection,
    frozen_ordinals: Vec<u64>,
    steps: Vec<PreparedStep>,
    driver: TrainCycleDriver<ProtocolJsonValue, FinalStepRecord<CubeClResidentLoss>>,
}

pub(super) struct TrainCaptureContext<'a> {
    pub(super) route: CubeClRuntimeRoute,
    pub(super) request: &'a EngineRequest,
    pub(super) authenticated: &'a super::artifact_authentication::AuthenticatedInputs,
}

impl PreparedTrain {
    pub(super) fn capture(
        device: &cubecl::Device,
        context: TrainCaptureContext<'_>,
        configuration: kamerton_configuration::AdmittedConfiguration,
        inputs: TrainInputs<'_>,
        work: TrainWork,
        admitted_source: &mut Option<String>,
    ) -> Result<Self, OperationFailure> {
        let freeze = OptimizerFreezeSelection::new(
            configuration.model_configuration(),
            &inputs.frozen_ordinals,
        )
        .map_err(apply_failure::step)?;
        let training = optimizer_transaction::load_consumed_training(
            device,
            configuration,
            inputs.initialization,
            (context.request, context.authenticated),
            inputs.parameters,
            inputs.state,
        )?;
        let initial_generation = training
            .engine()
            .parameter_generation_id()
            .as_str()
            .to_owned();
        let before = BeforeIdentity::capture(&Before {
            parameters: inputs.parameters.reference,
            source: inputs.state,
            generation: &initial_generation,
            freeze: inputs.freeze.reference,
            updates: 0,
        })?;
        *admitted_source = Some(before.source_configuration().to_owned());
        let steps = inputs
            .steps
            .into_iter()
            .map(|(pair, batch)| PreparedStep {
                identity: StepIdentity::new(pair.ordinal, pair.input, pair.target),
                input: batch.input,
                target: batch.target,
                batch_identity: batch.batch_identity.to_owned(),
            })
            .collect::<Vec<_>>();
        let driver = TrainCycleDriver::new(work, steps.len(), before.update_count());
        Ok(Self {
            route: context.route,
            training: Some(training),
            request: context.request.clone(),
            before,
            freeze,
            frozen_ordinals: inputs.frozen_ordinals,
            steps,
            driver,
        })
    }

    pub(super) const fn work_limit(&self) -> usize {
        self.driver.work_limit()
    }

    #[cfg(test)]
    pub(super) fn set_completion_primitive(
        &mut self,
        primitive: std::sync::Arc<dyn crate::engine::completion::CubeClCompletionPrimitive>,
    ) {
        if let Some(training) = &mut self.training {
            training.set_completion_primitive(primitive);
        }
    }

    /// Classifies only cached authenticated metadata, never backend state or external files.
    pub(super) fn failure(&self, mut failure: OperationFailure) -> OperationFailure {
        failure.source_configuration = Some(self.before.source_configuration().to_owned());
        failure
    }

    fn run_prefix(&mut self, count: usize) -> Result<u64, OperationFailure> {
        let steps = &self.steps;
        let frozen_ordinals = &self.frozen_ordinals;
        let freeze = &self.freeze;
        self.driver.run_prefix(
            &mut self.training,
            count,
            |training, step_index| {
                let prepared = &steps[step_index];
                let record = execute_step(training, prepared, frozen_ordinals, freeze)?;
                prepared
                    .identity
                    .record_json(&record)
                    .map_err(OperationFailure::from_host)
            },
            |training, step_index| {
                execute_deferred_step(training, &steps[step_index], frozen_ordinals, freeze)
            },
            |training| training.optimizer_state().update_count_value(),
            |error| OperationFailure::from_host(error.into()),
        )
    }

    fn final_products(mut self) -> PreparedOutcome {
        let steps = self.steps;
        let (training, completed, records) = self.driver.finish(
            &mut self.training,
            |error| OperationFailure::from_host(error.into()),
            |training, index, record| {
                let loss = record.loss.read(training.engine().client())?;
                steps[index]
                    .identity
                    .transition_json(
                        loss,
                        &record.incoming_generation,
                        &record.outgoing_generation,
                    )
                    .map_err(OperationFailure::from_host)
            },
        )?;
        let generation = training.engine().parameter_generation_id().clone();
        let next = optimizer_transaction::dump_next(&training, generation)?;
        let published = optimizer_transaction::publication_from_identity(
            &self.request,
            &self.before,
            completed as u64,
            next,
        )?;
        Ok((
            published.members,
            update_evidence::train_provenance(
                (Vec::new(), records),
                published.evidence,
                &published.source_configuration,
            ),
        ))
    }
}

impl PreparedSession for PreparedTrain {
    type Product = (super::verb_publication::PublishedMembers, ProtocolJsonValue);
    type Failure = OperationFailure;

    fn run(&mut self, count: usize) -> Result<u64, OperationFailure> {
        let route = self.route;
        runtime_adapter::contain_runtime_panic(route, "the operation", || self.run_prefix(count))
            .map_err(|failure| self.failure(failure))
    }

    fn finish(self) -> PreparedOutcome {
        let route = self.route;
        let source = self.before.source_configuration().to_owned();
        runtime_adapter::contain_runtime_panic(route, "the operation", || self.final_products())
            .map_err(|mut failure| {
                failure.source_configuration = Some(source);
                failure
            })
    }
}

fn run_step_with<Loss>(
    training: &mut CubeClTrainingState,
    batch: &PreparedStep,
    frozen_ordinals: &[u64],
    complete: impl FnOnce(
        &mut CubeClTrainingState,
        &crate::CubeClGraphForwardResult<()>,
        &crate::CubeClGraphTarget<'_>,
        &crate::CubeClParameterGenerationId,
    ) -> Result<Loss, OperationFailure>,
) -> Result<FinalStepRecord<Loss>, OperationFailure> {
    let (incoming_generation, next_generation) =
        step_generations(training, batch, frozen_ordinals)?;
    let prediction = training.forward_resident(
        &batch.input.shape,
        &batch.input.values,
        &batch.batch_identity,
    )?;
    let loss = complete(
        training,
        &prediction,
        &batch.target.view(),
        &next_generation,
    )?;
    Ok(FinalStepRecord {
        incoming_generation,
        outgoing_generation: next_generation.as_str().to_owned(),
        loss,
    })
}

/// Cyclic session step keeps both gradients and scalar loss resident on device during RUN.
fn execute_deferred_step(
    training: &mut CubeClTrainingState,
    batch: &PreparedStep,
    frozen_ordinals: &[u64],
    freeze: &OptimizerFreezeSelection,
) -> Result<FinalStepRecord<CubeClResidentLoss>, OperationFailure> {
    run_step_with(
        training,
        batch,
        frozen_ordinals,
        |training, prediction, target, next_generation| {
            let result =
                training.backward_resident_deferred(prediction, target, &batch.batch_identity)?;
            optimizer_transaction::adopt_update(
                training,
                result.gradient_registry(),
                freeze,
                next_generation,
            )?;
            Ok(result.into_loss())
        },
    )
}

/// The existing generation, forward, backward and optimizer update arithmetic is unchanged.
fn execute_step(
    training: &mut CubeClTrainingState,
    batch: &PreparedStep,
    frozen_ordinals: &[u64],
    freeze: &OptimizerFreezeSelection,
) -> Result<FinalStepRecord<f32>, OperationFailure> {
    run_step_with(
        training,
        batch,
        frozen_ordinals,
        |training, prediction, target, next_generation| {
            let result = training.backward_resident(prediction, target, &batch.batch_identity)?;
            let loss = result.loss();
            optimizer_transaction::adopt_update(
                training,
                result.gradient_registry(),
                freeze,
                next_generation,
            )?;
            Ok(loss)
        },
    )
}

fn step_generations(
    training: &CubeClTrainingState,
    batch: &PreparedStep,
    frozen_ordinals: &[u64],
) -> Result<(String, crate::CubeClParameterGenerationId), OperationFailure> {
    let incoming = training
        .engine()
        .parameter_generation_id()
        .as_str()
        .to_owned();
    let next_generation = phase_authority::next_generation(&TransactionIdentity {
        configuration_sha256: training.configuration().configuration_sha256(),
        source_generation: &incoming,
        input: (
            batch.identity.input.byte_count(),
            batch.identity.input.sha256(),
        ),
        target: (
            batch.identity.target.byte_count(),
            batch.identity.target.sha256(),
        ),
        frozen_ordinals,
    })?;
    Ok((incoming, next_generation))
}

#[cfg(test)]
#[path = "resident_sequence/when_prepared_train_runs_tests.rs"]
pub(super) mod when_prepared_train_runs_tests;
