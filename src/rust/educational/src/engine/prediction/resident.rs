//! Resident prediction: load a trained network once, then predict many batches with it.
//!
//! Ordinary prediction converts every weight to the compute type (FP32, or BF16 rounded once)
//! on each call. A resident owner does that conversion once, when it is created, and keeps the
//! converted weights for every later prediction. Input batches are converted once too, when they
//! are bound. Each prediction then runs the same kernels in the same order as ordinary
//! prediction, so its output bits are the same. Only the final output survives a prediction:
//! the owner keeps no activation cache and offers no backward pass or training step.

use super::{GraphExecutionError, GraphPrediction, InitializedEngine, PredictionStorage};
use crate::configuration::{ModelConfiguration, WorkloadConfiguration};
use crate::data_type::{BFloat16, Tensor, TensorView};
use crate::engine::graph_execution::{graph_forward, graph_state::ComputeParameterRegistry};
use crate::kernels::{EducationalExecutionProfile, KernelStorage, OperatorError};

/// The network's weights, scales and bias, already converted to the compute type.
enum PreparedParameters {
    Binary32(ComputeParameterRegistry<f32>),
    BFloat16(ComputeParameterRegistry<BFloat16>),
}

/// One input batch, already converted to its owner's compute type.
pub struct ResidentPredictionInput {
    storage: PredictionStorage,
}

/// Owns one loaded network for prediction only; it cannot train or run a backward pass.
pub struct ResidentPredictionOwner {
    engine: InitializedEngine,
    parameters: PreparedParameters,
    workload: WorkloadConfiguration,
    profile: EducationalExecutionProfile,
    completed_forwards: u64,
    completed_projections: u64,
}

impl ResidentPredictionOwner {
    /// Converts the network's weights, scales and bias to the compute type, once.
    ///
    /// # Errors
    /// Refuses a workload with a loss (prediction has no target), an engine that still holds a
    /// forward pass waiting for its backward pass, or weights that cannot be converted.
    pub fn new(
        engine: InitializedEngine,
        workload: WorkloadConfiguration,
        profile: EducationalExecutionProfile,
    ) -> Result<Self, GraphExecutionError> {
        if workload.loss_identity().is_some()
            || engine.activation_cache.is_some()
            || engine.forward_state.is_some()
        {
            return Err(OperatorError::UnsupportedViewOrDType.into());
        }
        let parameters = match profile {
            EducationalExecutionProfile::Binary32Diagnostic => PreparedParameters::Binary32(
                ComputeParameterRegistry::materialize(&engine.parameter_registry)?,
            ),
            EducationalExecutionProfile::BFloat16Conformance => PreparedParameters::BFloat16(
                ComputeParameterRegistry::materialize(&engine.parameter_registry)?,
            ),
        };
        Ok(Self {
            engine,
            parameters,
            workload,
            profile,
            completed_forwards: 0,
            completed_projections: 0,
        })
    }

    /// Converts one input batch to this owner's compute type, once, for any number of predictions.
    ///
    /// # Errors
    /// Refuses a batch of the wrong shape, invalid addressing or a value that is not finite.
    pub fn bind_input(
        &self,
        input: &TensorView<'_, f32>,
    ) -> Result<ResidentPredictionInput, GraphExecutionError> {
        let model = self.engine.model_configuration;
        let storage = match self.profile {
            EducationalExecutionProfile::Binary32Diagnostic => PredictionStorage::Binary32(
                graph_forward::convert_source(model, self.workload, input)?,
            ),
            EducationalExecutionProfile::BFloat16Conformance => PredictionStorage::BFloat16(
                graph_forward::convert_source(model, self.workload, input)?,
            ),
        };
        Ok(ResidentPredictionInput { storage })
    }

    /// Predicts one bound batch with the prepared weights.
    ///
    /// Activations are computed fresh for every prediction and dropped afterwards; only the
    /// output is returned. Each projection kernel counts itself when it completes, and the
    /// prediction counts only if every projection of the graph really ran.
    ///
    /// # Errors
    /// Refuses a batch bound by an owner of the other compute type, a kernel failure, a
    /// prediction in which a projection did not run, or a counter overflow.
    pub fn predict(
        &mut self,
        input: &ResidentPredictionInput,
    ) -> Result<GraphPrediction, GraphExecutionError> {
        let projections_per_forward = projections_per_forward(self.engine.model_configuration);
        let completed_forwards = self
            .completed_forwards
            .checked_add(1)
            .ok_or(OperatorError::ExtentOverflow)?;
        let completed_projections = self
            .completed_projections
            .checked_add(projections_per_forward)
            .ok_or(OperatorError::ExtentOverflow)?;
        let (output, projections_run) = match (&self.parameters, &input.storage) {
            (PreparedParameters::Binary32(parameters), PredictionStorage::Binary32(input)) => {
                let (output, projections_run) = self.run_graph(parameters, input)?;
                (PredictionStorage::Binary32(output), projections_run)
            }
            (PreparedParameters::BFloat16(parameters), PredictionStorage::BFloat16(input)) => {
                let (output, projections_run) = self.run_graph(parameters, input)?;
                (PredictionStorage::BFloat16(output), projections_run)
            }
            // The batch was bound by an owner of the other compute type.
            _ => return Err(OperatorError::UnsupportedViewOrDType.into()),
        };
        if projections_run != projections_per_forward {
            return Err(OperatorError::UnsupportedViewOrDType.into());
        }
        self.completed_forwards = completed_forwards;
        self.completed_projections = completed_projections;
        Ok(GraphPrediction { output, loss: None })
    }

    /// Replaces the loaded network with a newer one of the same shape.
    ///
    /// The replacement is fully prepared before it takes the old network's place, so a refused
    /// replacement leaves the old network, its prepared bias and its counters unchanged.
    ///
    /// # Errors
    /// Refuses a different model shape, weights that cannot be converted, or an engine that still
    /// holds a forward pass waiting for its backward pass.
    pub fn adopt(&mut self, engine: InitializedEngine) -> Result<(), GraphExecutionError> {
        if engine.model_configuration != self.engine.model_configuration {
            return Err(OperatorError::DimensionMismatch.into());
        }
        let mut replacement = Self::new(engine, self.workload, self.profile)?;
        replacement.completed_forwards = self.completed_forwards;
        replacement.completed_projections = self.completed_projections;
        *self = replacement;
        Ok(())
    }

    /// Returns the generation of the loaded network.
    #[must_use]
    pub fn parameter_generation_id(&self) -> &str {
        self.engine.parameter_generation_id()
    }

    /// Returns how many predictions completed over this owner's lifetime.
    #[must_use]
    pub const fn completed_forward_count(&self) -> u64 {
        self.completed_forwards
    }

    /// Returns how many projections completed inside those predictions.
    #[must_use]
    pub const fn completed_projection_count(&self) -> u64 {
        self.completed_projections
    }

    fn run_graph<Element: KernelStorage>(
        &self,
        parameters: &ComputeParameterRegistry<Element>,
        input: &Tensor<Element>,
    ) -> Result<(Tensor<Element>, u64), OperatorError> {
        graph_forward::predict_prepared(
            self.engine.model_configuration,
            self.workload,
            parameters,
            input,
            self.profile,
        )
    }
}

/// GRAPH-001: the input and output projections, plus the up, gate and down projections of
/// every residual block.
fn projections_per_forward(model: ModelConfiguration) -> u64 {
    2 + 3 * model.block_count() as u64
}

#[cfg(test)]
mod when_loaded_predictions_are_executed_tests;
