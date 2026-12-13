//! One finite or cyclic ordinary train owner, reused whole or by session prefixes.

use super::super::{
    publication::{Product, provenance},
    snapshots, state, tensors,
};
use super::{StateIdentity, add_update, final_members, freeze, identity};
use crate::engine::PreparedTrainingInput;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue, snapshot_json::array};
use kamerton_host_optimizer::OptimizerFreezeSelection;
use kamerton_host_runner::{
    operation_error::OperationFailure,
    ordinary_session::PreparedSession,
    request_roles::{
        train_request::{self, TrainAdmission},
        train_sequence::{
            self, FinalStepRecord, StepIdentity, TrainAdmissionSurface, TrainCycleDriver, TrainWork,
        },
    },
};
use kamerton_runner_support::AuthenticatedInputs;

pub(in crate::runner) struct PreparedTrain {
    request: EngineRequest,
    state: Option<state::TrainingState>,
    inputs: Vec<PreparedTrainingInput>,
    targets: Vec<tensors::TargetValues>,
    pairs: Vec<StepIdentity>,
    freeze: OptimizerFreezeSelection,
    before: StateIdentity,
    driver: TrainCycleDriver<ProtocolJsonValue, FinalStepRecord<f32>>,
}

impl PreparedTrain {
    pub(in crate::runner) fn new(
        request: &EngineRequest,
        inputs: &AuthenticatedInputs,
    ) -> Result<Self, OperationFailure> {
        let admission = train_request::admit(request).map_err(OperationFailure::usage)?;
        let work = TrainWork::exact(admission.steps.len());
        Self::from_admission(request, inputs, admission, work)
    }

    pub(in crate::runner) fn new_session(
        request: &EngineRequest,
        inputs: &AuthenticatedInputs,
    ) -> Result<Self, OperationFailure> {
        let admission = train_sequence::admit_for_surface(request, TrainAdmissionSurface::Session)
            .map_err(OperationFailure::usage)?;
        let work = TrainWork::for_session(request, inputs, admission.steps.len())?;
        Self::from_admission(request, inputs, admission, work)
    }

    fn from_admission(
        request: &EngineRequest,
        inputs: &AuthenticatedInputs,
        admission: TrainAdmission<'_>,
        work: TrainWork,
    ) -> Result<Self, OperationFailure> {
        let input_values = admission
            .steps
            .iter()
            .map(|pair| {
                tensors::input(request, inputs, &admission.configuration, pair.input.name())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let targets = admission
            .steps
            .iter()
            .map(|pair| {
                tensors::target(
                    request,
                    inputs,
                    &admission.configuration,
                    pair.target.name(),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let batch_size = tensors::workload_batch(&admission.configuration)?;
        let state = state::training(request, inputs, admission.configuration)?;
        let bound_inputs = input_values
            .into_iter()
            .map(|values| state.engine.bind_training_input(values, batch_size))
            .collect::<Result<Vec<_>, _>>()?;
        let freeze = freeze(inputs, &state.engine)?;
        let before = identity(&state);
        let pairs = admission
            .steps
            .into_iter()
            .map(|pair| StepIdentity::new(pair.ordinal, pair.input, pair.target))
            .collect::<Vec<_>>();
        let driver = TrainCycleDriver::new(work, pairs.len(), before.update_count);
        Ok(Self {
            request: request.clone(),
            state: Some(state),
            inputs: bound_inputs,
            targets,
            pairs,
            freeze,
            before,
            driver,
        })
    }

    pub(in crate::runner) const fn work_limit(&self) -> usize {
        self.driver.work_limit()
    }
}

#[cfg(test)]
pub(crate) struct NativeStopOutcome {
    pub(crate) prefix_completed: u64,
    pub(crate) run_refusal: OperationFailure,
    pub(crate) later_run_refusal: OperationFailure,
    pub(crate) finish_refusal: OperationFailure,
}

#[cfg(test)]
fn build_native_stop_prepared_train(
    state: state::TrainingState,
    freeze: OptimizerFreezeSelection,
    inputs: Vec<PreparedTrainingInput>,
    targets: Vec<Vec<f32>>,
) -> PreparedTrain {
    use kamerton_contracts::v1::{ArtifactReference, EngineRequestValues};
    let before = identity(&state);
    let step_count = targets.len();
    let make_ref = |name: String| {
        ArtifactReference::new(
            name.clone().into(),
            kamerton_tensorpack::CONTRACT_ID.into(),
            kamerton_tensorpack::MEDIA_TYPE.into(),
            name.into(),
            "16".into(),
            "0".repeat(64).into(),
        )
    };
    let pairs = (0..step_count)
        .map(|ordinal| {
            let text = format!("{ordinal:08}");
            let input_ref = make_ref(format!("step_{text}_input"));
            let target_ref = make_ref(format!("step_{text}_target"));
            StepIdentity::new(text, &input_ref, &target_ref)
        })
        .collect::<Vec<_>>();
    let targets = targets
        .into_iter()
        .map(tensors::TargetValues::Mse)
        .collect::<Vec<_>>();
    let request = EngineRequest::new(EngineRequestValues {
        contract_id: kamerton_contracts::v1::ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "native-stop-test".into(),
        verb: "train".into(),
        output_directory: "outputs".into(),
        requested_execution: state
            .engine
            .configuration()
            .execution_configuration()
            .to_protocol_execution(),
        allow_substitution: false,
        configuration: ProtocolJsonValue::Object(Box::new([])),
        inputs: Box::new([]),
        expected_outputs: Box::new([]),
    });
    let driver = TrainCycleDriver::new(
        TrainWork::exact(step_count),
        step_count,
        before.update_count,
    );
    PreparedTrain {
        request,
        state: Some(state),
        inputs,
        targets,
        pairs,
        freeze,
        before,
        driver,
    }
}

#[cfg(test)]
pub(crate) fn execute_native_stop_sequence(
    engine: crate::engine::Engine,
    optimizer: kamerton_host_optimizer::OptimizerStateAndLedger,
    initialization: kamerton_configuration::InitializationRecord,
    freeze: OptimizerFreezeSelection,
    inputs: Vec<PreparedTrainingInput>,
    targets: Vec<Vec<f32>>,
) -> Result<NativeStopOutcome, OperationFailure> {
    let state = state::TrainingState {
        source_configuration: engine.configuration().configuration_sha256().to_owned(),
        engine,
        optimizer,
        initialization,
    };
    let mut prepared = build_native_stop_prepared_train(state, freeze, inputs, targets);
    let prefix_completed = prepared.run(1)?;
    let run_refusal = prepared
        .run(2)
        .err()
        .ok_or_else(|| OperationFailure::failed("nonfinite multi-step run must refuse"))?;
    let later_run_refusal = prepared
        .run(1)
        .err()
        .ok_or_else(|| OperationFailure::failed("retired owner must stop later RUN work"))?;
    let finish_refusal = prepared
        .finish()
        .err()
        .ok_or_else(|| OperationFailure::failed("retired owner must refuse FINISH"))?;
    Ok(NativeStopOutcome {
        prefix_completed,
        run_refusal,
        later_run_refusal,
        finish_refusal,
    })
}

impl PreparedSession for PreparedTrain {
    type Product = Product;
    type Failure = OperationFailure;

    fn run(&mut self, count: usize) -> Result<u64, OperationFailure> {
        let inputs = &self.inputs;
        let targets = &self.targets;
        let pairs = &self.pairs;
        let freeze = &self.freeze;
        let execute = |state: &mut state::TrainingState, step_index: usize| {
            execute_borrowed_step(
                state,
                &inputs[step_index],
                &targets[step_index],
                &pairs[step_index],
                freeze,
            )
        };
        self.driver.run_prefix(
            &mut self.state,
            count,
            |state, step_index| {
                let record = execute(state, step_index)?;
                pairs[step_index].record_json(&record)
            },
            execute,
            |state| identity(state).update_count,
            OperationFailure::from,
        )
    }

    fn finish(mut self) -> Result<Product, OperationFailure> {
        let pairs = self.pairs;
        let (state, _completed, rows) = self.driver.finish(
            &mut self.state,
            OperationFailure::from,
            |_state, index, record| pairs[index].record_json(&record),
        )?;
        // No intermediate state artifacts are captured by RUN. These are the unchanged
        // ordinary four-state capture and provenance builders, invoked exactly once.
        let members = final_members(&state)?;
        let mut evidence = provenance();
        snapshots::set(&mut evidence, "train_steps", array(rows))?;
        add_update(&self.request, &state, &self.before, &members, &mut evidence)?;
        Ok(Product::ordinary(members, evidence))
    }
}

fn execute_borrowed_step(
    state: &mut state::TrainingState,
    input: &PreparedTrainingInput,
    target: &tensors::TargetValues,
    pair: &StepIdentity,
    freeze: &OptimizerFreezeSelection,
) -> Result<FinalStepRecord<f32>, OperationFailure> {
    let incoming_generation = identity(state).generation;
    let backward = state
        .engine
        .train_step_borrowed(
            &mut state.optimizer,
            input,
            &pair.ordinal,
            target.target(),
            freeze,
            &state.initialization,
        )
        .map_err(OperationFailure::from)?;
    let outgoing_generation = identity(state).generation;
    Ok(FinalStepRecord {
        incoming_generation,
        outgoing_generation,
        loss: backward.loss(),
    })
}
