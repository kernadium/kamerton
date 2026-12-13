//! Retains admitted typed training owners across browser calls; never imports unproven state.

use super::forward::forward_tensors::{self, ForwardTarget};
use super::operation_error::OperationFailure;
use super::training::{training_freeze, training_request, training_state, training_step};
use kamerton_runner_support::memory::{MemoryRefusal, memory_refusal};

/// An initialized, engine-owned training session over one authenticated fixed batch.
pub struct MemoryTrainingSession {
    state: training_state::TrainingState,
    configuration: crate::configuration::AdmittedConfiguration,
    input: crate::data_type::Tensor<f32>,
    target: ForwardTarget,
    freeze: crate::optimizer::OptimizerFreezeSelection,
    last: Option<training_step::TrainingTransition>,
    completed_steps: u64,
}

impl MemoryTrainingSession {
    /// Admits one ordinary initial train-step request without executing it.
    ///
    /// # Errors
    /// Preserves ordinary request, initial-state, input and freeze-selection admission.
    pub fn from_envelope(bytes: &[u8]) -> Result<Self, MemoryRefusal> {
        kamerton_runner_support::memory::session_request(bytes, |request, supplied| {
            super::request_semantics::validate_envelope(request)
                .map_err(|_| memory_refusal(2, "invalid session envelope"))?;
            let selection = super::dispatch(request, |selection| selection)
                .map_err(|error| memory_refusal(2, error.to_string()))?;
            if selection.route() != super::DispatchRoute::TrainStep {
                return Err(memory_refusal(
                    2,
                    "session requires an initial train-step request",
                ));
            }
            let roles = super::application::captured_roles(request, selection);
            let inputs =
                kamerton_runner_support::memory::session_inputs(request, supplied, &roles)?;
            let admission = training_request::admit(request)
                .map_err(OperationFailure::usage)
                .map_err(refuse)?;
            if admission.unactivated_variant {
                return Err(memory_refusal(1, "session diagnostic variant not offered"));
            }
            let configuration = admission.configuration;
            let plan =
                crate::configuration::ParameterShapePlan::new(configuration.model_configuration());
            let freeze = training_freeze::admit(
                training_state::bytes(&inputs, "freeze_selection").map_err(refuse)?,
                &plan,
            )
            .map_err(refuse)?;
            let state = training_state::load(request, &inputs, &configuration).map_err(refuse)?;
            let input = forward_tensors::input(request, &inputs, &configuration).map_err(refuse)?;
            let target =
                forward_tensors::target(request, &inputs, &configuration).map_err(refuse)?;
            Ok(Self {
                state,
                configuration,
                input,
                target,
                freeze,
                last: None,
                completed_steps: 0,
            })
        })
    }

    /// Advances the existing owners without serializing, replaying or loading state between steps.
    ///
    /// # Errors
    /// Refuses an invalid chunk or the first ordinary atomic step failure; no later step executes.
    pub fn advance(&mut self, steps: usize) -> Result<f32, MemoryRefusal> {
        self.advance_with(steps, None)
    }

    fn advance_with(
        &mut self,
        steps: usize,
        fresh: Option<(&crate::data_type::Tensor<f32>, &ForwardTarget)>,
    ) -> Result<f32, MemoryRefusal> {
        if !(1..=64).contains(&steps) {
            return Err(memory_refusal(2, "session chunk must contain 1..64 steps"));
        }
        let (input, target) = fresh.unwrap_or((&self.input, &self.target));
        for _ in 0..steps {
            let transition = training_step::advance(
                &mut self.state,
                &self.configuration,
                &input
                    .view()
                    .map_err(OperationFailure::usage)
                    .map_err(refuse)?,
                &target.view().map_err(refuse)?,
                &self.freeze,
            )
            .map_err(refuse)?;
            self.last = Some(transition);
            self.completed_steps += 1;
        }
        self.last
            .as_ref()
            .map(|transition| transition.loss)
            .ok_or_else(|| memory_refusal(1, "session transition absent"))
    }

    /// Executes one fresh MSE batch, leaving the original fixed-batch samples intact.
    ///
    /// # Errors
    /// Rejects mismatched shapes, nonfinite values, or an invalid session envelope.
    pub fn step_batch(&mut self, bytes: &[u8]) -> Result<f32, MemoryRefusal> {
        let cfg = &self.configuration;
        let (input, target) = kamerton_host_runner::memory_batch::decode(bytes, cfg, |r, a| {
            Ok((
                forward_tensors::input(r, a, cfg).map_err(refuse)?,
                forward_tensors::target(r, a, cfg).map_err(refuse)?,
            ))
        })?;
        let ForwardTarget::MeanSquaredError(values) = &target else {
            return Err(memory_refusal(2, "fresh batch requires MSE"));
        };
        if !input
            .values()
            .iter()
            .chain(values.values())
            .all(|v| v.is_finite())
        {
            return Err(memory_refusal(3, "nonfinite fresh batch"));
        }
        self.advance_with(1, Some((&input, &target)))
    }

    /// Returns the actual successful prefix, including steps before a later chunk failure.
    #[must_use]
    pub const fn completed_steps(&self) -> u64 {
        self.completed_steps
    }

    /// Captures final artifacts on explicit save, not between training calls.
    ///
    /// # Errors
    /// Refuses a session with no completed step, or an ordinary state-capture failure.
    pub fn snapshot(&self) -> Result<Vec<(&'static str, Vec<u8>)>, MemoryRefusal> {
        let transition = self
            .last
            .clone()
            .ok_or_else(|| memory_refusal(2, "session has no completed step"))?;
        Ok(training_step::capture_final(
            &self.state,
            &self.configuration,
            transition.into_final_identity(),
        )
        .map_err(refuse)?
        .into_final_members())
    }
}

fn refuse(failure: OperationFailure) -> MemoryRefusal {
    super::memory_execution::operation_refusal_for_session(failure)
}
