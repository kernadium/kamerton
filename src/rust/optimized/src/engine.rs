//! Engine-owned optimized graph, typed compute stores, and generation-bound host adoption.

mod backward;
mod cache;
mod cache_codec;
mod cache_restore;
mod content_identity;
mod error;
mod execution;
mod forward;
mod gradient_artifact;
mod gradients;
mod graph_state;
mod logical_tensor;
mod loss;
mod normalization;
mod parameters;
mod prediction;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod when_native_gradients_are_captured_tests;
#[cfg(test)]
mod when_native_graph_is_executed_tests;
#[cfg(test)]
mod when_native_route_is_admitted_tests;
#[cfg(test)]
mod when_native_state_is_adopted_tests;
#[cfg(test)]
mod when_native_training_is_composed_tests;
#[cfg(test)]
mod when_persistent_workers_execute_graphs_tests;
#[cfg(test)]
mod when_portable_graph_is_executed_tests;
#[cfg(test)]
mod when_resident_training_is_executed_tests;

pub use cache::CacheAuthority;
pub use error::EngineError;
pub use execution::admits_protocol;
pub use execution::offered_executions;
pub use gradient_artifact::GradientAuthority;
pub use gradients::{BackwardResult, Gradients};
pub use graph_state::{ForwardState, PreparedTrainingInput};
pub use logical_tensor::{ComputeProfile, LogicalTensor, ProjectionContractionRoute};
pub use loss::Target;
pub use parameters::Parameters;
pub(crate) use parameters::PreparedCompute;
pub use prediction::{PreparedPredictionInput, ResidentPredictionOwner};

use crate::kernels::{MatrixProductExecution, PackedBFloat16Panel};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_configuration::ModelConfiguration;

// derived: retain the CPU scheduling threshold, not a host query or measured optimum.
// Changing it changes partition count/pool scheduling for the same arithmetic,
// and requires a same-work harness comparison; it never changes contraction order.
pub(crate) const MINIMUM_WORK_PER_WORKER: usize = 1 << 15;

/// One native optimized graph owner with immutable masters and one-use activation authority.
pub struct Engine {
    pub(crate) configuration: AdmittedConfiguration,
    pub(crate) parameters: Parameters,
    pub(crate) compute_parameters: Vec<LogicalTensor>,
    pub(crate) packed_weights: Vec<Option<PackedBFloat16Panel>>,
    pub(crate) compute_bias: Option<Vec<f32>>,
    pub(crate) profile: ComputeProfile,
    pub(crate) execution: MatrixProductExecution,
    pub(crate) forward: Option<ForwardState>,
}

impl Engine {
    /// Creates the numerical engine with explicitly composed partition scheduling.
    /// The runner composes the portable scheduling (`runner::compose_engine`); the engine never
    /// reaches back into the runner.
    /// The kernel-owned executor port changes no dtype, arithmetic or route admission.
    ///
    /// # Errors
    /// Refuses invalid worker geometry, inconsistent executor capacity or existing engine inputs.
    pub fn new_with_execution(
        parameters: Parameters,
        configuration: AdmittedConfiguration,
        execution: MatrixProductExecution,
    ) -> Result<Self, EngineError> {
        let workers = execution.workers;
        if workers == 0 {
            return Err(EngineError::Execution);
        }
        if execution.minimum_work_per_worker == 0
            || execution
                .executor
                .as_ref()
                .is_some_and(|executor| executor.workers() != workers)
        {
            return Err(EngineError::Execution);
        }
        if parameters.model != *configuration.model_configuration() {
            return Err(EngineError::Authority);
        }
        let profile = execution::resolve(configuration.execution_configuration())?;
        execution::require_mechanism(configuration.execution_configuration(), &execution)?;
        let PreparedCompute {
            parameters: compute_parameters,
            packed_weights,
            bias: compute_bias,
        } = PreparedCompute::new(&parameters, profile, &execution)?;
        Ok(Self {
            configuration,
            parameters,
            compute_parameters,
            packed_weights,
            compute_bias,
            profile,
            execution,
            forward: None,
        })
    }

    /// Borrows the immutable current binary32 master generation.
    #[must_use]
    pub const fn parameters(&self) -> &Parameters {
        &self.parameters
    }

    /// Returns the authenticated model owning this graph.
    #[must_use]
    pub const fn model(&self) -> ModelConfiguration {
        self.parameters.model
    }

    /// Borrows the complete authenticated configuration owning this execution.
    #[must_use]
    pub const fn configuration(&self) -> &AdmittedConfiguration {
        &self.configuration
    }

    /// Borrows the current one-use activation authority, if a forward succeeded.
    #[must_use]
    pub const fn forward_state(&self) -> Option<&ForwardState> {
        self.forward.as_ref()
    }

    /// Runs the complete optimized graph and replaces activation authority only on success.
    ///
    /// # Errors
    /// Refuses input shape, batch identity, finite arithmetic, or an operator failure.
    pub fn forward(
        &mut self,
        input: Vec<f32>,
        batch_size: usize,
        batch_identity: &str,
    ) -> Result<&ForwardState, EngineError> {
        if batch_identity.is_empty() {
            return Err(EngineError::Authority);
        }
        if self
            .configuration
            .workload_configuration()
            .is_some_and(|workload| workload.batch_size() as usize != batch_size)
        {
            return Err(EngineError::Shape);
        }
        let candidate = forward::evaluate(self, input, batch_size, batch_identity)?;
        self.forward = Some(candidate);
        self.forward.as_ref().ok_or(EngineError::ForwardState)
    }

    /// Consumes matching activation authority only after complete backward succeeds.
    ///
    /// # Errors
    /// Refuses stale/missing state, target shape/class/domain, or numerical failure.
    pub fn backward(
        &mut self,
        target: Target<'_>,
        batch_identity: &str,
    ) -> Result<BackwardResult, EngineError> {
        let state = self.forward.as_ref().ok_or(EngineError::ForwardState)?;
        if state.generation != self.parameters.registry.generation_id()
            || state.batch_identity != batch_identity
        {
            return Err(EngineError::Authority);
        }
        let result = backward::evaluate(self, state, target)?;
        self.forward = None;
        Ok(result)
    }

    /// Evaluates the configured mean loss without consuming or replacing activation authority.
    ///
    /// # Errors
    /// Refuses stale/missing activation authority, wrong loss target, or nonfinite arithmetic.
    pub fn loss(&self, target: Target<'_>) -> Result<f32, EngineError> {
        let state = self.forward.as_ref().ok_or(EngineError::ForwardState)?;
        if state.generation != self.parameters.registry.generation_id() {
            return Err(EngineError::Authority);
        }
        loss::require_configured_target(&self.configuration, target)?;
        loss::evaluate(&state.output, target, self.profile, &self.execution)
            .map(|(value, _gradient)| value)
    }

    /// Authenticates complete parameter state before adoption and always invalidates old activations.
    ///
    /// # Errors
    /// Refuses a different model, artifact authority, inventory, or compute-conversion failure.
    pub fn load_parameters(
        &mut self,
        model: &ModelConfiguration,
        bytes: &[u8],
        artifact: &kamerton_host_parameters::EngineStateArtifact,
    ) -> Result<(), EngineError> {
        if model != &self.model() {
            return Err(EngineError::Authority);
        }
        let registry = kamerton_host_parameters::load_parameter_state(model, bytes, artifact)?;
        let parameters = Parameters::from_registry(*model, registry)?;
        let prepared = PreparedCompute::new(&parameters, self.profile, &self.execution)?;
        self.adopt_prepared(parameters, prepared);
        Ok(())
    }

    pub(crate) fn adopt_prepared(&mut self, parameters: Parameters, prepared: PreparedCompute) {
        self.parameters = parameters;
        self.compute_parameters = prepared.parameters;
        self.packed_weights = prepared.packed_weights;
        self.compute_bias = prepared.bias;
        self.forward = None;
    }

    /// Validates and rounds one training input once for repeated borrowed-input steps.
    ///
    /// # Errors
    /// Refuses a mismatched batch size, invalid input extent, or nonfinite producing store.
    pub fn bind_training_input(
        &self,
        input: Vec<f32>,
        batch_size: usize,
    ) -> Result<PreparedTrainingInput, EngineError> {
        if self
            .configuration
            .workload_configuration()
            .is_none_or(|workload| workload.batch_size() as usize != batch_size)
        {
            return Err(EngineError::Shape);
        }
        let width = self.model().input_width() as usize;
        let identity = content_identity::input(&input, batch_size, width)?;
        let tensor = LogicalTensor::store(input, batch_size, width, self.profile)?;
        Ok(PreparedTrainingInput {
            tensor,
            identity,
            profile: self.profile,
        })
    }

    /// Evaluates the pure graph candidate using a borrowed, already-bound training input.
    ///
    /// # Errors
    /// Refuses mismatched profile/batch/authority, invalid target, or nonfinite graph computation.
    pub(crate) fn prepare_borrowed_training_step(
        &self,
        input: &PreparedTrainingInput,
        batch_identity: &str,
        target: Target<'_>,
    ) -> Result<BackwardResult, EngineError> {
        let (batch_size, width) = input.tensor.shape();
        if batch_identity.is_empty()
            || input.profile != self.profile
            || width != self.model().input_width() as usize
            || self
                .configuration
                .workload_configuration()
                .is_none_or(|workload| workload.batch_size() as usize != batch_size)
        {
            return Err(EngineError::Authority);
        }
        let activations = forward::evaluate_activations(self, &input.tensor)?;
        let state = graph_state::BorrowedForwardState {
            input_identity: &input.identity,
            generation: self.parameters.registry.generation_id(),
            batch_identity,
            input: &input.tensor,
            streams: &activations.streams,
            blocks: &activations.blocks,
            final_normalized: &activations.final_normalized,
            final_reciprocal: &activations.final_reciprocal,
            output: &activations.output,
        };
        backward::evaluate_borrowed(self, state, target)
    }
}
