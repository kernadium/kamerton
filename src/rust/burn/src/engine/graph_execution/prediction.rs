//! Engine-owned prepared prediction weights and fresh execution, without runner or optimizer state.

#[path = "prediction/prepared.rs"]
mod prepared;
pub(super) use prepared::PreparedPredictionParameters;

use super::{
    BurnEngineStateArtifact, BurnEngineStateError, BurnGraphForwardError, BurnGraphForwardResult,
    BurnParameterInitializationError, InitializedBurnEngine,
};
use kamerton_contracts::v1::TensorShape;

/// Typed input, state, numerical or execution failure from a loaded prediction owner.
#[derive(Debug)]
pub enum BurnResidentPredictionError {
    /// A weights-only lifetime cannot inherit configured loss or retained backward authority.
    TrainingAuthority,
    /// The live owner unexpectedly lost its prepared compute state.
    MissingPreparation,
    /// Master weights changed without an authenticated preparation transaction.
    StaleGeneration,
    /// An adoption attempted to reuse the already-loaded generation.
    RepeatedGeneration,
    /// The completed backend projection count differed from the graph's required work.
    ProjectionWitness {
        /// Required completed projections for one full graph.
        expected: u64,
        /// Observed delta, or absent if the actual counter moved backwards.
        observed: Option<u64>,
    },
    /// A graph extent or completion count cannot be represented.
    CountOverflow,
    /// A parameter is neither a canonical vector nor a matrix.
    ParameterRank {
        /// Canonical name of the unsupported parameter.
        name: String,
    },
    /// The preparation transaction returned a different number of finite-value statuses.
    BoundaryStatusCount {
        /// Required finite-value observations for the complete preparation.
        expected: usize,
        /// Actual number of returned statuses.
        observed: usize,
    },
    /// Preparing a compute parameter failed its existing finite-value contract.
    Preparation(BurnParameterInitializationError),
    /// Authenticated external parameter adoption failed without replacing the current owner.
    State(BurnEngineStateError),
    /// The existing forward/transport path failed with its original typed cause.
    Graph(BurnGraphForwardError),
}

impl std::fmt::Display for BurnResidentPredictionError {
    // source-exception: rules=SOURCE_COMPLEXITY; reason=One closed readable match preserves every named resident error and its inner cause at complexity 12 rather than splitting the error taxonomy; owner=Rust family
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TrainingAuthority => {
                formatter.write_str("resident prediction requires weights-only authority")
            }
            Self::MissingPreparation => {
                formatter.write_str("resident prediction preparation is missing")
            }
            Self::StaleGeneration => {
                formatter.write_str("resident prediction preparation belongs to another generation")
            }
            Self::RepeatedGeneration => {
                formatter.write_str("resident prediction generation is already loaded")
            }
            Self::ProjectionWitness { expected, observed } => write!(
                formatter,
                "resident prediction expected {expected} completed projections, observed {observed:?}"
            ),
            Self::CountOverflow => {
                formatter.write_str("resident prediction completion count overflow")
            }
            Self::ParameterRank { name } => write!(
                formatter,
                "resident prediction parameter {name} has an unsupported rank"
            ),
            Self::BoundaryStatusCount { expected, observed } => write!(
                formatter,
                "resident preparation expected {expected} boundary statuses, observed {observed}"
            ),
            Self::Preparation(source) => {
                write!(formatter, "resident parameter preparation failed: {source}")
            }
            Self::State(source) => {
                write!(formatter, "resident parameter adoption failed: {source}")
            }
            Self::Graph(source) => write!(formatter, "resident graph execution failed: {source}"),
        }
    }
}

impl std::error::Error for BurnResidentPredictionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Preparation(source) => Some(source),
            Self::State(source) => Some(source),
            Self::Graph(source) => Some(source),
            _ => None,
        }
    }
}

impl From<BurnGraphForwardError> for BurnResidentPredictionError {
    fn from(source: BurnGraphForwardError) -> Self {
        Self::Graph(source)
    }
}

/// One loaded weights-only model with once-rounded resident parameters and no backward authority.
pub struct BurnResidentPredictionOwner {
    engine: InitializedBurnEngine,
    completed_forward_count: u64,
}

impl BurnResidentPredictionOwner {
    /// Prepares compute weights/normalization scales/bias once on the engine's existing device.
    ///
    /// # Errors
    /// Refuses retained backward state, configured loss, invalid compute values or runtime failure.
    pub fn new(mut engine: InitializedBurnEngine) -> Result<Self, BurnResidentPredictionError> {
        if engine
            .require_workload()
            .map_err(BurnGraphForwardError::from)?
            .loss_identity()
            .is_some()
            || engine.forward_state.is_some()
        {
            return Err(BurnResidentPredictionError::TrainingAuthority);
        }
        let prepared = PreparedPredictionParameters::new(
            &engine.parameter_registry,
            engine.compute_dtype(),
            engine.projection_context(),
            !engine.uses_rocm_runtime(),
        )?;
        engine.prediction_parameters = Some(prepared);
        Ok(Self {
            engine,
            completed_forward_count: 0,
        })
    }

    /// Runs one complete fresh graph and waits for actual prediction publication on CPU or GPU.
    ///
    /// # Errors
    /// Preserves the existing graph causes and refuses stale or skipped/cached execution.
    pub fn predict(
        &mut self,
        input_shape: &TensorShape,
        values: &[f32],
        batch_identity: &str,
    ) -> Result<BurnGraphForwardResult, BurnResidentPredictionError> {
        self.execute(
            input_shape,
            values,
            batch_identity,
            |engine, shape, values, identity| {
                super::graph_forward::forward_without_retention(
                    engine, shape, values, identity, None,
                )
                .map(|(result, _loss)| result)
            },
        )
    }

    fn execute(
        &mut self,
        shape: &TensorShape,
        values: &[f32],
        identity: &str,
        evaluate: impl FnOnce(
            &mut InitializedBurnEngine,
            &TensorShape,
            &[f32],
            &str,
        ) -> Result<BurnGraphForwardResult, BurnGraphForwardError>,
    ) -> Result<BurnGraphForwardResult, BurnResidentPredictionError> {
        let prepared = self
            .engine
            .prediction_parameters
            .as_mut()
            .ok_or(BurnResidentPredictionError::MissingPreparation)?;
        if prepared.generation != *self.engine.parameter_registry.generation_id() {
            return Err(BurnResidentPredictionError::StaleGeneration);
        }
        prepared.projection_context = prepared.projection_context.next_call();
        let before = prepared.projection_context.completed();
        let result = evaluate(&mut self.engine, shape, values, identity)?;
        let prepared = self
            .engine
            .prediction_parameters
            .as_ref()
            .ok_or(BurnResidentPredictionError::MissingPreparation)?;
        // GRAPH-001: two boundary projections plus up/gate/down per block. The
        // prediction transaction already waited for real backend completion.
        let blocks = u64::try_from(self.engine.model_configuration.block_count())
            .map_err(|_| BurnResidentPredictionError::CountOverflow)?;
        let expected = 2 + 3 * blocks;
        let observed = prepared.projection_context.completed().checked_sub(before);
        if observed != Some(expected) {
            return Err(BurnResidentPredictionError::ProjectionWitness { expected, observed });
        }
        self.completed_forward_count = self
            .completed_forward_count
            .checked_add(1)
            .ok_or(BurnResidentPredictionError::CountOverflow)?;
        Ok(result)
    }

    /// Returns completed real forwards, never the requested count or equal-output observations.
    #[must_use]
    pub const fn completed_forward_count(&self) -> u64 {
        self.completed_forward_count
    }

    #[cfg(all(test, feature = "cpu"))]
    pub(crate) fn actual_projection_counter(&self) -> Box<dyn Fn() -> u64> {
        let context = self.engine.projection_context();
        Box::new(move || context.completed())
    }

    #[cfg(test)]
    pub(crate) fn set_completion_primitive(
        &mut self,
        primitive: std::sync::Arc<dyn super::completion::BurnCompletionPrimitive>,
    ) {
        self.engine.set_completion_primitive(primitive);
    }

    /// Authenticates and prepares a new external generation before atomically replacing weights.
    ///
    /// # Errors
    /// A stale/malformed generation or compute-preparation failure keeps the old owner intact.
    pub fn adopt_parameters(
        &mut self,
        bytes: &[u8],
        artifact: &BurnEngineStateArtifact,
    ) -> Result<(), BurnResidentPredictionError> {
        if artifact.parameter_generation_id() == self.engine.parameter_generation_id() {
            return Err(BurnResidentPredictionError::RepeatedGeneration);
        }
        let registry = super::state::parameter_state_candidate(&self.engine, bytes, artifact)
            .map_err(BurnResidentPredictionError::State)?;
        let prepared = PreparedPredictionParameters::new(
            &registry,
            self.engine.compute_dtype(),
            self.engine.projection_context(),
            !self.engine.uses_rocm_runtime(),
        )?;
        self.engine.adopt_parameter_registry(registry);
        self.engine.prediction_parameters = Some(prepared);
        Ok(())
    }
}

#[cfg(all(test, feature = "cpu"))]
#[path = "prediction/when_prediction_parameters_are_adopted_tests.rs"]
mod when_prediction_parameters_are_adopted_tests;
#[cfg(all(test, feature = "cpu"))]
#[path = "prediction/when_resident_prediction_is_executed_tests.rs"]
mod when_resident_prediction_is_executed_tests;
