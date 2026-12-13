//! Weights-only prediction lifetime; no optimizer or backward authority escapes this owner.

use super::forward::parameters::PreparedParameters;
use super::{CubeClGraphForwardError, InitializedCubeClEngine};
use kamerton_configuration::WorkloadConfiguration;
use kamerton_contracts::v1::TensorShape;

/// One immutable loaded generation with compute weights, scales and wide bias prepared once.
/// Predictions retain ordinary input upload, activation allocations and final-output readback.
pub struct CubeClResidentPredictionOwner {
    engine: InitializedCubeClEngine,
    workload: WorkloadConfiguration,
    prepared: PreparedParameters,
    completed: u64,
}

/// Synchronized prediction bytes and shape; no retained graph or backward authority.
pub struct CubeClResidentPredictionResult {
    shape: TensorShape,
    values: Box<[f32]>,
}

impl CubeClResidentPredictionResult {
    /// Returns the prediction's canonical shape.
    #[must_use]
    pub const fn output_shape(&self) -> &TensorShape {
        &self.shape
    }
    /// Returns the finite stored output widened exactly to binary32.
    #[must_use]
    pub fn output_values(&self) -> &[f32] {
        &self.values
    }
}

impl CubeClResidentPredictionOwner {
    /// Consumes a graph-only loaded engine; any outstanding backward authority refuses.
    ///
    /// # Errors
    /// Refuses loss-bearing workloads, outstanding authority or unsuccessful operand preparation.
    pub fn new(
        engine: InitializedCubeClEngine,
        workload: WorkloadConfiguration,
    ) -> Result<Self, CubeClGraphForwardError> {
        if workload.loss_identity().is_some()
            || engine.forward_state.is_some()
            || engine.activation_cache.is_some()
        {
            return Err(CubeClGraphForwardError::RetainedStateMismatch);
        }
        let prepared = PreparedParameters::prepare(
            &engine.client,
            &engine.parameter_registry,
            engine.graph_storage,
        )?;
        Ok(Self {
            engine,
            workload,
            prepared,
            completed: 0,
        })
    }

    /// Prepares a replacement completely before replacing this model's immutable generation.
    ///
    /// # Errors
    /// Refuses changed model/storage or any invalid replacement, preserving the current owner.
    pub fn adopt(
        &mut self,
        engine: InitializedCubeClEngine,
    ) -> Result<(), CubeClGraphForwardError> {
        if engine.model_configuration != self.engine.model_configuration
            || engine.graph_storage != self.engine.graph_storage
        {
            return Err(CubeClGraphForwardError::RetainedStateMismatch);
        }
        let mut candidate = Self::new(engine, self.workload)?;
        candidate.completed = self.completed;
        *self = candidate;
        Ok(())
    }

    /// Executes the ordinary forward operators with generation-owned parameter operands.
    ///
    /// # Errors
    /// Refuses invalid inputs, failed native execution or a missing actual projection completion.
    pub fn predict(
        &mut self,
        shape: &TensorShape,
        values: &[f32],
        batch_identity: &str,
    ) -> Result<CubeClResidentPredictionResult, CubeClGraphForwardError> {
        let before = self.prepared.completed_projections();
        let result = super::forward::predict_prepared(
            &self.engine,
            &self.prepared,
            self.workload,
            shape,
            values,
            batch_identity,
        )?;
        let expected = u64::try_from(self.engine.model_configuration.block_count())
            .ok()
            .and_then(|blocks| blocks.checked_mul(3))
            .and_then(|count| count.checked_add(2))
            .ok_or(CubeClGraphForwardError::RetainedStateMismatch)?;
        if self.prepared.completed_projections().checked_sub(before) != Some(expected) {
            return Err(CubeClGraphForwardError::RetainedStateMismatch);
        }
        self.completed = self
            .completed
            .checked_add(1)
            .ok_or(CubeClGraphForwardError::RetainedStateMismatch)?;
        Ok(CubeClResidentPredictionResult {
            shape: result.output_shape().clone(),
            values: result.values,
        })
    }

    /// Returns complete forwards verified against actual native projection completions.
    #[must_use]
    pub const fn completed_forward_count(&self) -> u64 {
        self.completed
    }

    #[cfg(test)]
    pub(crate) fn set_completion_primitive(
        &mut self,
        primitive: std::sync::Arc<dyn super::completion::CubeClCompletionPrimitive>,
    ) {
        self.engine.set_completion_primitive(primitive);
    }

    /// Returns the number of generation-owned parameter operands prepared at adoption.
    #[must_use]
    pub fn prepared_parameter_count(&self) -> usize {
        self.prepared.len()
    }

    /// Returns projections whose ordinary native launch finished with its finite-status check
    /// launched; a successful prediction has read every such check when its pass finished.
    #[must_use]
    pub fn completed_projection_count(&self) -> u64 {
        self.prepared.completed_projections()
    }

    /// Returns the immutable loaded parameter generation, independent of its content fingerprint.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &super::CubeClParameterGenerationId {
        self.engine.parameter_generation_id()
    }
}

#[cfg(test)]
#[path = "resident_prediction/when_loaded_predictions_are_executed_tests.rs"]
mod when_loaded_predictions_are_executed_tests;
