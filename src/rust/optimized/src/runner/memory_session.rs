//! Owned portable training session; no cross-engine core or forged producer authority.

use super::{state, tensors};
use kamerton_runner_support::memory::{MemoryRefusal, memory_refusal};

/// One admitted fixed-batch session, retaining the actual optimized engine and optimizer.
pub struct MemoryTrainingSession {
    state: state::TrainingState,
    input: crate::engine::PreparedTrainingInput,
    target: tensors::TargetValues,
    freeze: kamerton_host_optimizer::OptimizerFreezeSelection,
    completed_steps: u64,
}

impl MemoryTrainingSession {
    /// Admits an ordinary initial portable train-step request without executing it.
    ///
    /// # Errors
    /// Uses the ordinary initial-state and artifact guards; arbitrary resumed bytes still refuse.
    pub fn from_envelope(bytes: &[u8]) -> Result<Self, MemoryRefusal> {
        kamerton_runner_support::memory::session_request(bytes, |request, supplied| {
            super::admission::admit(request).map_err(super::memory::refuse)?;
            if request.verb() != "train-step"
                || request.requested_execution().provider_id() != "project_owned_portable"
            {
                return Err(memory_refusal(
                    2,
                    "session requires an initial portable train-step request",
                ));
            }
            let roles = request
                .inputs()
                .iter()
                .map(|input| input.name())
                .collect::<Vec<_>>();
            let inputs =
                kamerton_runner_support::memory::session_inputs(request, supplied, &roles)?;
            let admission = kamerton_host_runner::request_roles::train_step_request::admit(request)
                .map_err(|error| memory_refusal(2, error.to_string()))?;
            if admission.unactivated_variant {
                return Err(memory_refusal(1, "session diagnostic variant not offered"));
            }
            let input = tensors::input(request, &inputs, &admission.configuration, "input")
                .map_err(super::memory::refuse)?;
            let target = tensors::target(request, &inputs, &admission.configuration, "target")
                .map_err(super::memory::refuse)?;
            let batch_size =
                tensors::workload_batch(&admission.configuration).map_err(super::memory::refuse)?;
            let state = state::training(request, &inputs, admission.configuration)
                .map_err(super::memory::refuse)?;
            let input = state
                .engine
                .bind_training_input(input, batch_size)
                .map_err(kamerton_host_runner::operation_error::OperationFailure::from)
                .map_err(super::memory::refuse)?;
            let freeze =
                super::training::freeze(&inputs, &state.engine).map_err(super::memory::refuse)?;
            Ok(Self {
                state,
                input,
                target,
                freeze,
                completed_steps: 0,
            })
        })
    }

    /// Advances the same optimized owners; no per-step serialization or external reload occurs.
    ///
    /// # Errors
    /// Refuses invalid chunk counts or the first ordinary atomic step failure.
    pub fn advance(&mut self, steps: usize) -> Result<f32, MemoryRefusal> {
        self.advance_with(steps, None)
    }

    fn advance_with(
        &mut self,
        steps: usize,
        fresh: Option<(
            &crate::engine::PreparedTrainingInput,
            &tensors::TargetValues,
        )>,
    ) -> Result<f32, MemoryRefusal> {
        if !(1..=64).contains(&steps) {
            return Err(memory_refusal(2, "session chunk must contain 1..64 steps"));
        }
        let mut loss = 0.0;
        let (input, target) = fresh.unwrap_or((&self.input, &self.target));
        for _ in 0..steps {
            let result = self
                .state
                .engine
                .train_step_borrowed(
                    &mut self.state.optimizer,
                    input,
                    "memory_session",
                    target.target(),
                    &self.freeze,
                    &self.state.initialization,
                )
                .map_err(kamerton_host_runner::operation_error::OperationFailure::from)
                .map_err(super::memory::refuse)?;
            loss = result.loss();
            self.completed_steps += 1;
        }
        Ok(loss)
    }

    /// Executes one fresh MSE batch, preserving the input used by fixed-batch advances.
    ///
    /// # Errors
    /// Refuses a malformed batch before changing either training owner.
    pub fn step_batch(&mut self, bytes: &[u8]) -> Result<f32, MemoryRefusal> {
        let cfg = self.state.engine.configuration();
        let (input, target) = kamerton_host_runner::memory_batch::decode(bytes, cfg, |r, a| {
            Ok((
                tensors::input(r, a, cfg, "input").map_err(super::memory::refuse)?,
                tensors::target(r, a, cfg, "target").map_err(super::memory::refuse)?,
            ))
        })?;
        let batch = tensors::workload_batch(cfg).map_err(super::memory::refuse)?;
        let prepared = self
            .state
            .engine
            .bind_training_input(input, batch)
            .map_err(kamerton_host_runner::operation_error::OperationFailure::from)
            .map_err(super::memory::refuse)?;
        self.advance_with(1, Some((&prepared, &target)))
    }

    /// Returns the actual successful prefix, including steps before a later chunk failure.
    #[must_use]
    pub const fn completed_steps(&self) -> u64 {
        self.completed_steps
    }

    /// Serializes final artifacts only for an explicit session save.
    ///
    /// # Errors
    /// Preserves ordinary optimizer/parameter persistence failures.
    pub fn snapshot(&self) -> Result<Vec<(&'static str, Vec<u8>)>, MemoryRefusal> {
        super::training::final_members(&self.state).map_err(super::memory::refuse)
    }
}
