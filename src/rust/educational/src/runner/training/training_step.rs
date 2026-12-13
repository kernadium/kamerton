//! One reusable private native forward/backward/update composition and exact artifact capture.

use super::super::operation_error::OperationFailure;
use super::training_state::TrainingState;
use crate::configuration::AdmittedConfiguration;
use crate::data_type::TensorView;
use crate::engine::{self, GraphTarget};
use crate::optimizer::{OptimizerFreezeSelection, OptimizerStateArtifactPayloads};

#[derive(Clone)]
pub(in crate::runner) struct StateIdentity {
    pub(in crate::runner) generation: String,
    pub(in crate::runner) fingerprint: String,
    pub(in crate::runner) update_count: u64,
}

impl StateIdentity {
    pub(in crate::runner) fn capture(state: &TrainingState) -> Self {
        Self {
            generation: state.engine.parameter_generation_id().to_owned(),
            fingerprint: state
                .engine
                .parameter_registry()
                .parameter_fingerprint_sha256()
                .to_owned(),
            update_count: state
                .optimizer
                .optimizer_state()
                .cohort_ages()
                .update_count(),
        }
    }
}

pub(in crate::runner) struct TrainingStep {
    pub(in crate::runner) output: Vec<u8>,
    pub(in crate::runner) backward_output: Vec<u8>,
    pub(in crate::runner) gradient_snapshot: Vec<u8>,
    pub(in crate::runner) parameters: Vec<u8>,
    pub(in crate::runner) optimizer: OptimizerStateArtifactPayloads,
    pub(in crate::runner) before: StateIdentity,
    pub(in crate::runner) after: StateIdentity,
    pub(in crate::runner) source_configuration_sha256: String,
}

#[derive(Clone)]
pub(in crate::runner) struct TrainingTransition {
    pub(in crate::runner) loss: f32,
    pub(in crate::runner) before: StateIdentity,
    pub(in crate::runner) after: StateIdentity,
    pub(in crate::runner) source_configuration_sha256: String,
}

pub(in crate::runner) struct FinalStateIdentity {
    pub(in crate::runner) before: StateIdentity,
    pub(in crate::runner) after: StateIdentity,
    pub(in crate::runner) source_configuration_sha256: String,
}

impl TrainingTransition {
    pub(in crate::runner) fn into_final_identity(self) -> FinalStateIdentity {
        FinalStateIdentity {
            before: self.before,
            after: self.after,
            source_configuration_sha256: self.source_configuration_sha256,
        }
    }
}

impl TrainingStep {
    pub(in crate::runner) fn into_final_members(self) -> Vec<(&'static str, Vec<u8>)> {
        let (descriptor, tensorpack, ledger) = self.optimizer.into_parts();
        vec![
            ("next_parameters", self.parameters),
            ("next_optimizer_state", descriptor),
            ("next_optimizer_state_tensorpack", tensorpack),
            ("next_neuron_reset_ledger", ledger),
        ]
    }

    pub(in crate::runner) fn member(&self, name: &str) -> Option<&[u8]> {
        match name {
            "output" => Some(&self.output),
            "backward_output" => Some(&self.backward_output),
            "gradient_snapshot" => Some(&self.gradient_snapshot),
            "next_parameters" => Some(&self.parameters),
            "next_optimizer_state" => Some(self.optimizer.descriptor_bytes()),
            "next_optimizer_state_tensorpack" => Some(self.optimizer.state_tensorpack_bytes()),
            "next_neuron_reset_ledger" => {
                Some(self.optimizer.neuron_reset_generation_ledger_bytes())
            }
            _ => None,
        }
    }

    pub(in crate::runner) fn into_members(self) -> Vec<(&'static str, Vec<u8>)> {
        let (descriptor, tensorpack, ledger) = self.optimizer.into_parts();
        vec![
            ("output", self.output),
            ("backward_output", self.backward_output),
            ("gradient_snapshot", self.gradient_snapshot),
            ("next_parameters", self.parameters),
            ("next_optimizer_state", descriptor),
            ("next_optimizer_state_tensorpack", tensorpack),
            ("next_neuron_reset_ledger", ledger),
        ]
    }
}

pub(in crate::runner) fn execute(
    state: &mut TrainingState,
    configuration: &AdmittedConfiguration,
    input: &TensorView<'_, f32>,
    target: &GraphTarget<'_>,
    freeze: &OptimizerFreezeSelection,
) -> Result<TrainingStep, OperationFailure> {
    let before = StateIdentity::capture(state);
    let source_configuration_sha256 = state.source_configuration()?.to_owned();
    let (forward, gradients) =
        super::super::optimizer::native_optimizer_gradients::evaluate_optimizer_phase(
            &mut state.engine,
            configuration,
            input,
            target,
        )?;
    let output = super::super::forward::forward_tensors::output(forward.output()?)?;
    let backward_output =
        super::super::backward::backward_artifacts::backward_output(gradients.result())?;
    let gradient_snapshot =
        super::super::backward::backward_artifacts::gradient_snapshot(gradients.result())?;
    drop(forward);
    super::super::apply_native_optimizer(
        &mut state.engine,
        &mut state.optimizer,
        configuration,
        &gradients,
        freeze,
        &state.initialization,
    )?;
    let after = StateIdentity::capture(state);
    let mut result = capture_final(
        state,
        configuration,
        FinalStateIdentity {
            before,
            after,
            source_configuration_sha256,
        },
    )?;
    result.output = output;
    result.backward_output = backward_output;
    result.gradient_snapshot = gradient_snapshot;
    Ok(result)
}

/// Advances the same native owners without constructing any intermediate artifact bytes.
pub(in crate::runner) fn advance(
    state: &mut TrainingState,
    configuration: &AdmittedConfiguration,
    input: &TensorView<'_, f32>,
    target: &GraphTarget<'_>,
    freeze: &OptimizerFreezeSelection,
) -> Result<TrainingTransition, OperationFailure> {
    let before = StateIdentity::capture(state);
    let source_configuration_sha256 = state.source_configuration()?.to_owned();
    let gradients =
        super::super::optimizer::native_optimizer_gradients::evaluate_optimizer_gradients(
            &mut state.engine,
            configuration,
            input,
            target,
        )?;
    let loss = gradients.result().loss().values()[0];
    super::super::apply_native_optimizer(
        &mut state.engine,
        &mut state.optimizer,
        configuration,
        &gradients,
        freeze,
        &state.initialization,
    )?;
    Ok(TrainingTransition {
        loss,
        before,
        after: StateIdentity::capture(state),
        source_configuration_sha256,
    })
}

/// Captures the four required final-state artifacts once, after every ordinary update completes.
pub(in crate::runner) fn capture_final(
    state: &TrainingState,
    configuration: &AdmittedConfiguration,
    identity: FinalStateIdentity,
) -> Result<TrainingStep, OperationFailure> {
    #[cfg(test)]
    capture_observation::record();
    let parameters = engine::dump_state(&state.engine, configuration.model_configuration())?
        .into_parts()
        .0;
    let optimizer = super::super::optimizer::native_optimizer::dump_optimizer(
        state.engine.parameter_registry(),
        &state.optimizer,
        configuration,
        &state.initialization,
    )?;
    Ok(TrainingStep {
        output: Vec::new(),
        backward_output: Vec::new(),
        gradient_snapshot: Vec::new(),
        parameters,
        optimizer,
        before: identity.before,
        after: identity.after,
        source_configuration_sha256: identity.source_configuration_sha256,
    })
}

#[cfg(test)]
pub(in crate::runner) mod capture_observation {
    std::thread_local! { static CAPTURES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
    pub(super) fn record() {
        CAPTURES.with(|count| count.set(count.get() + 1));
    }
    pub(crate) fn take() -> usize {
        CAPTURES.with(|count| count.replace(0))
    }
}
