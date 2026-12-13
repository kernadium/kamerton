//! Public weights-only lifetime with actual matrix-completion checks, independent of a runner.

use super::{Engine, EngineError, LogicalTensor};
use kamerton_host_parameters::{EngineStateArtifact, ParameterGenerationId};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
mod workspace;
use workspace::PredictionWorkspace;

/// One loaded model and its prepared compute weights/scheduling resources; no optimizer or cache.
pub struct ResidentPredictionOwner {
    engine: Engine,
    generation: ParameterGenerationId,
    fingerprint: String,
    completed_products: Arc<AtomicU64>,
    completed_forwards: u64,
    workspace: PredictionWorkspace,
}

/// An owned, validated and once-rounded input, reusable across forwards and weight generations.
pub struct PreparedPredictionInput {
    tensor: LogicalTensor,
    profile: super::ComputeProfile,
}

impl ResidentPredictionOwner {
    #[cfg(test)]
    pub(crate) fn completed_projection_witness(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.completed_products)
    }
    /// Takes exclusive ownership of a prepared, weights-only ordinary graph.
    ///
    /// # Errors
    /// Refuses optimizer/loss configuration or retained activation authority.
    pub fn new(mut engine: Engine) -> Result<Self, EngineError> {
        if engine.configuration.optimizer_configuration().is_some()
            || engine
                .configuration
                .workload_configuration()
                .is_none_or(|workload| workload.loss_identity().is_some())
            || engine.forward.is_some()
        {
            return Err(EngineError::Authority);
        }
        let generation = engine.parameters.registry.generation_identity().clone();
        let fingerprint = engine.parameters.verified_fingerprint_sha256()?.to_owned();
        let completed_products = Arc::new(AtomicU64::new(0));
        let workspace = PredictionWorkspace::new(&engine)?;
        engine.execution.completed_products = Some(Arc::clone(&completed_products));
        Ok(Self {
            engine,
            generation,
            fingerprint,
            completed_products,
            completed_forwards: 0,
            workspace,
        })
    }

    /// Validates and converts one input before any repeated-forward loop.
    /// FP32 adopts the supplied allocation; BF16 rounds directly into its two-byte store.
    ///
    /// # Errors
    /// Refuses a different configured batch, wrong extent or nonfinite producing store.
    pub fn bind_input(
        &self,
        values: Vec<f32>,
        batch_size: usize,
    ) -> Result<PreparedPredictionInput, EngineError> {
        if self
            .engine
            .configuration
            .workload_configuration()
            .is_none_or(|workload| workload.batch_size() as usize != batch_size)
        {
            return Err(EngineError::Shape);
        }
        Ok(PreparedPredictionInput {
            tensor: LogicalTensor::store(
                values,
                batch_size,
                self.engine.model().input_width() as usize,
                self.engine.profile,
            )?,
            profile: self.engine.profile,
        })
    }

    /// Executes freshly through the real projection kernels using a borrowed, already-bound input.
    ///
    /// # Errors
    /// Refuses stale generation, wrong batch, numerical failure or cached/skipped matrix work.
    pub fn predict(
        &mut self,
        input: &PreparedPredictionInput,
    ) -> Result<LogicalTensor, EngineError> {
        self.require_input(input)?;
        let mut output = self.allocate_output()?;
        self.predict_into(input, &mut output)?;
        Ok(output)
    }

    /// Allocates an independent, correctly shaped caller destination outside repeated work.
    ///
    /// # Errors
    /// Refuses a checked extent or allocation that cannot be represented on this target.
    pub fn allocate_output(&self) -> Result<LogicalTensor, EngineError> {
        let (rows, columns) = self.workspace.output.shape();
        LogicalTensor::zeros(rows, columns, self.engine.profile)
    }

    /// Executes the ordinary graph with reusable private scratch, then atomically copies its result.
    /// No workspace borrow escapes; every failure leaves destination and completed count unchanged.
    ///
    /// # Errors
    /// Refuses stale state, wrong input/destination, failed numerical work or missing completions.
    pub fn predict_into(
        &mut self,
        input: &PreparedPredictionInput,
        destination: &mut LogicalTensor,
    ) -> Result<(), EngineError> {
        self.execute(input, destination, PredictionWorkspace::evaluate)
    }

    fn execute(
        &mut self,
        input: &PreparedPredictionInput,
        destination: &mut LogicalTensor,
        evaluate: fn(&Engine, &LogicalTensor, &mut PredictionWorkspace) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.require_input(input)?;
        let (rows, columns) = self.workspace.output.shape();
        destination.require_destination(rows, columns, self.engine.profile)?;
        let before = self.completed_products.load(Ordering::Relaxed);
        evaluate(&self.engine, &input.tensor, &mut self.workspace)?;
        // GRAPH-001: input/head projections plus up/gate/down for each residual block.
        let expected = 2 + 3 * self.engine.model().block_count() as u64;
        if self
            .completed_products
            .load(Ordering::Relaxed)
            .checked_sub(before)
            != Some(expected)
        {
            return Err(EngineError::ExecutionInvariant);
        }
        let completed = self
            .completed_forwards
            .checked_add(1)
            .ok_or(EngineError::ExecutionInvariant)?;
        destination.copy_store_from(&self.workspace.output)?;
        self.completed_forwards = completed;
        Ok(())
    }

    fn require_input(&self, input: &PreparedPredictionInput) -> Result<(), EngineError> {
        if self.engine.parameters.registry.generation_identity() != &self.generation
            || self.engine.parameters.verified_fingerprint_sha256()? != self.fingerprint
        {
            return Err(EngineError::ExecutionInvariant);
        }
        if input.profile != self.engine.profile
            || self
                .engine
                .configuration
                .workload_configuration()
                .is_none_or(|workload| workload.batch_size() as usize != input.tensor.shape().0)
            || input.tensor.shape().1 != self.engine.model().input_width() as usize
        {
            return Err(EngineError::Shape);
        }
        Ok(())
    }

    /// Counts completed authenticated calls, not intended work or equal-output observations.
    #[must_use]
    pub const fn completed_forward_count(&self) -> u64 {
        self.completed_forwards
    }

    /// Atomically authenticates an external generation and refreshes only value-dependent weights.
    ///
    /// # Errors
    /// Refuses malformed/stale state without altering the current prepared generation.
    pub fn adopt_parameters(
        &mut self,
        bytes: &[u8],
        authority: &EngineStateArtifact,
    ) -> Result<(), EngineError> {
        if authority.parameter_generation_id() == &self.generation {
            return Err(EngineError::Authority);
        }
        self.engine
            .load_parameters(&self.engine.model(), bytes, authority)?;
        self.generation = self
            .engine
            .parameters
            .registry
            .generation_identity()
            .clone();
        self.fingerprint = self
            .engine
            .parameters
            .verified_fingerprint_sha256()?
            .to_owned();
        Ok(())
    }
}

#[cfg(test)]
mod when_prediction_workspace_is_reused_tests;
#[cfg(test)]
mod when_resident_prediction_is_executed_tests;
