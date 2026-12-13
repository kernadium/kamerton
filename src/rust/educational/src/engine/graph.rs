//! Public one-use GRAPH-001 forward and backward engine operations.

use crate::configuration::WorkloadConfiguration;
use core::fmt;
use std::sync::Arc;

use crate::data_type::{BFloat16, Tensor, TensorView};
use crate::kernels::{EducationalExecutionProfile, OperatorError};

use super::diagnostics::reverse_diagnostic::RetainedReverseDiagnosticSignals;
use super::graph_execution::graph_backward::GenericBackwardResult;
use super::graph_execution::graph_loss::validate_target;
use super::graph_execution::graph_state::{ForwardSourceIdentity, RetainedForwardState};
use super::{ActivationCache, ActivationCacheError, GradientRegistry, InitializedEngine};

pub use super::graph_execution::graph_loss::GraphTarget;

/// One typed refusal from graph orchestration or activation-cache admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GraphExecutionError {
    /// A graph operator refused its input or numerical result.
    Operator(OperatorError),
    /// The batch identity could not bind a new activation-cache generation.
    ActivationCache(ActivationCacheError),
}

impl From<OperatorError> for GraphExecutionError {
    fn from(value: OperatorError) -> Self {
        Self::Operator(value)
    }
}

impl From<ActivationCacheError> for GraphExecutionError {
    fn from(value: ActivationCacheError) -> Self {
        Self::ActivationCache(value)
    }
}

impl fmt::Display for GraphExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Operator(error) => write!(formatter, "graph operator refused: {error}"),
            Self::ActivationCache(error) => {
                write!(formatter, "activation cache refused: {error}")
            }
        }
    }
}

impl std::error::Error for GraphExecutionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Operator(error) => Some(error),
            Self::ActivationCache(error) => Some(error),
        }
    }
}

/// One immutable graph output with its resolved compute storage represented in the type.
#[derive(Clone, Debug)]
pub enum GraphOutputView<'storage> {
    /// Strict binary32 compute storage.
    Binary32(TensorView<'storage, f32>),
    /// Bfloat16 compute storage.
    BFloat16(TensorView<'storage, BFloat16>),
}

/// One successful prediction and the exact private forward state it authenticates.
#[derive(Clone, Debug)]
pub struct GraphForwardResult {
    pub(super) state: RetainedForwardState,
}

impl GraphForwardResult {
    pub(super) const fn restored(state: RetainedForwardState) -> Self {
        Self { state }
    }

    /// Borrows the graph prediction in its resolved compute representation.
    ///
    /// # Errors
    ///
    /// Returns a typed view refusal if retained owned storage cannot be re-admitted.
    pub fn output(&self) -> Result<GraphOutputView<'_>, GraphExecutionError> {
        match &self.state {
            RetainedForwardState::Binary32(state) => {
                Ok(GraphOutputView::Binary32(state.output_view()?))
            }
            RetainedForwardState::BFloat16(state) => {
                Ok(GraphOutputView::BFloat16(state.output_view()?))
            }
        }
    }

    /// Returns the resolved numerical profile used for this prediction.
    #[must_use]
    pub const fn execution_profile(&self) -> EducationalExecutionProfile {
        self.state.profile()
    }

    /// Returns the exact input-batch identity authenticated by this prediction.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        self.state.batch_identity()
    }

    /// Evaluates only the configured loss from this stored output, without consuming cache authority.
    ///
    /// # Errors
    /// Refuses a stale result, incompatible target, or nonfinite loss calculation.
    pub fn loss(
        &self,
        engine: &InitializedEngine,
        target: &GraphTarget<'_>,
    ) -> Result<Tensor<f32>, GraphExecutionError> {
        require_authority(engine, self, self.batch_identity())?;
        validate_target(engine.model_configuration(), self.state.workload(), target)?;
        Ok(match self.output()? {
            GraphOutputView::Binary32(output) => super::graph_execution::graph_loss::loss_forward(
                &output,
                target,
                self.execution_profile(),
            )?,
            GraphOutputView::BFloat16(output) => super::graph_execution::graph_loss::loss_forward(
                &output,
                target,
                self.execution_profile(),
            )?,
        })
    }
}

/// One owned graph input gradient with its resolved compute storage represented in the type.
#[derive(Debug)]
pub enum GraphInputGradient {
    /// Strict binary32 compute storage.
    Binary32(Tensor<f32>),
    /// Bfloat16 compute storage.
    BFloat16(Tensor<BFloat16>),
}

/// One complete loss, input gradient, and canonical parameter-gradient generation.
#[derive(Debug)]
pub struct GraphBackwardResult {
    loss: Tensor<f32>,
    input_gradient: GraphInputGradient,
    gradient_registry: GradientRegistry,
    pub(super) source_forward_identity: ForwardSourceIdentity,
    pub(super) diagnostic_signals: Option<RetainedReverseDiagnosticSignals>,
}

impl GraphBackwardResult {
    /// Returns the rank-zero binary32 loss.
    #[must_use]
    pub const fn loss(&self) -> &Tensor<f32> {
        &self.loss
    }

    /// Returns the input gradient in its resolved compute representation.
    #[must_use]
    pub const fn input_gradient(&self) -> &GraphInputGradient {
        &self.input_gradient
    }

    /// Returns every binary32 parameter gradient in canonical parameter order.
    #[must_use]
    pub const fn gradient_registry(&self) -> &GradientRegistry {
        &self.gradient_registry
    }
}

/// Evaluates one complete graph and publishes one exact one-use backward authority.
///
/// # Errors
///
/// Returns a typed input, profile, numerical, allocation, cache, or outstanding-authority
/// refusal without replacing the engine's previous state or publishing a partial result.
pub fn forward(
    engine: &mut InitializedEngine,
    workload: WorkloadConfiguration,
    input: &TensorView<'_, f32>,
    batch_identity: &str,
    profile: EducationalExecutionProfile,
) -> Result<GraphForwardResult, GraphExecutionError> {
    if engine.forward_state.is_some() || engine.activation_cache.is_some() {
        return Err(OperatorError::StaleOrMissingCache.into());
    }
    let mut activation_cache = ActivationCache::new(&engine.parameter_registry, batch_identity)?;
    let model = engine.model_configuration;
    let state = match profile {
        EducationalExecutionProfile::Binary32Diagnostic => {
            let state = super::graph_execution::graph_forward::execute::<f32>(
                model,
                workload,
                &engine.parameter_registry,
                input,
                batch_identity,
                profile,
                &mut activation_cache,
            )?;
            RetainedForwardState::Binary32(Arc::new(state))
        }
        EducationalExecutionProfile::BFloat16Conformance => {
            let state = super::graph_execution::graph_forward::execute::<BFloat16>(
                model,
                workload,
                &engine.parameter_registry,
                input,
                batch_identity,
                profile,
                &mut activation_cache,
            )?;
            RetainedForwardState::BFloat16(Arc::new(state))
        }
    };
    engine.activation_cache = Some(activation_cache);
    engine.forward_state = Some(state.clone());
    Ok(GraphForwardResult { state })
}

/// Evaluates the configured loss and consumes one exact matching forward authority once.
///
/// Structural target and authority checks occur before consumption. Once numerical reverse
/// evaluation starts, the authority remains consumed whether evaluation succeeds or refuses.
///
/// # Errors
///
/// Returns a typed target, cache-authentication, numerical, allocation, or gradient-inventory
/// refusal without publishing a partial backward result.
pub fn backward(
    engine: &mut InitializedEngine,
    forward_result: &GraphForwardResult,
    target: &GraphTarget<'_>,
    batch_identity: &str,
) -> Result<GraphBackwardResult, GraphExecutionError> {
    execute_backward(engine, forward_result, target, batch_identity, false)
}

/// Executes the ordinary one-use reverse while explicitly retaining its actual intermediate gradients.
///
/// No gradient is recomputed; only already-computed stores are copied. Ordinary backward and
/// resident training do not select this retention and keep no additional gradient payloads.
///
/// # Errors
/// Returns the same authority, target, numerical and allocation refusals as ordinary backward.
pub fn backward_with_diagnostic_retention(
    engine: &mut InitializedEngine,
    forward_result: &GraphForwardResult,
    target: &GraphTarget<'_>,
    batch_identity: &str,
) -> Result<GraphBackwardResult, GraphExecutionError> {
    execute_backward(engine, forward_result, target, batch_identity, true)
}

fn execute_backward(
    engine: &mut InitializedEngine,
    forward_result: &GraphForwardResult,
    target: &GraphTarget<'_>,
    batch_identity: &str,
    retain_diagnostics: bool,
) -> Result<GraphBackwardResult, GraphExecutionError> {
    validate_target(
        engine.model_configuration,
        forward_result.state.workload(),
        target,
    )?;
    require_authority(engine, forward_result, batch_identity)?;
    let state = engine
        .forward_state
        .take()
        .ok_or(OperatorError::StaleOrMissingCache)?;
    let mut activation_cache = engine
        .activation_cache
        .take()
        .ok_or(OperatorError::StaleOrMissingCache)?;
    let result = match state {
        RetainedForwardState::Binary32(state) => {
            let result = super::graph_execution::graph_backward::execute(
                engine.model_configuration,
                &engine.parameter_registry,
                &state,
                target,
                &mut activation_cache,
                retain_diagnostics,
            )?;
            wrap_binary32(
                result,
                ForwardSourceIdentity::from_state(&forward_result.state),
            )
        }
        RetainedForwardState::BFloat16(state) => {
            let result = super::graph_execution::graph_backward::execute(
                engine.model_configuration,
                &engine.parameter_registry,
                &state,
                target,
                &mut activation_cache,
                retain_diagnostics,
            )?;
            wrap_bfloat16(
                result,
                ForwardSourceIdentity::from_state(&forward_result.state),
            )
        }
    };
    Ok(result)
}

pub(super) fn require_authority(
    engine: &InitializedEngine,
    result: &GraphForwardResult,
    batch_identity: &str,
) -> Result<(), OperatorError> {
    let Some(state) = engine.forward_state.as_ref() else {
        return Err(OperatorError::StaleOrMissingCache);
    };
    let Some(cache) = engine.activation_cache.as_ref() else {
        return Err(OperatorError::StaleOrMissingCache);
    };
    if !state.same_allocation(&result.state)
        || state.batch_identity() != batch_identity
        || state.parameter_generation_id() != engine.parameter_registry.generation_id()
        || cache.batch_identity() != batch_identity
        || cache.parameter_generation_id() != engine.parameter_registry.generation_id()
    {
        return Err(OperatorError::StaleOrMissingCache);
    }
    Ok(())
}

fn wrap_binary32(
    result: GenericBackwardResult<f32>,
    source_forward_identity: ForwardSourceIdentity,
) -> GraphBackwardResult {
    GraphBackwardResult {
        loss: result.loss,
        input_gradient: GraphInputGradient::Binary32(result.input_gradient),
        gradient_registry: result.gradient_registry,
        source_forward_identity,
        diagnostic_signals: result
            .diagnostic_signals
            .map(RetainedReverseDiagnosticSignals::Binary32),
    }
}

fn wrap_bfloat16(
    result: GenericBackwardResult<BFloat16>,
    source_forward_identity: ForwardSourceIdentity,
) -> GraphBackwardResult {
    GraphBackwardResult {
        loss: result.loss,
        input_gradient: GraphInputGradient::BFloat16(result.input_gradient),
        gradient_registry: result.gradient_registry,
        source_forward_identity,
        diagnostic_signals: result
            .diagnostic_signals
            .map(RetainedReverseDiagnosticSignals::BFloat16),
    }
}
