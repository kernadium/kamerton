//! Exact descending GRAPH-001 reversal over one authenticated rust_cubecl forward authority.

use std::sync::{Arc, Weak};

use cubecl::prelude::Client;
use kamerton_configuration::LossIdentity;
use kamerton_contracts::v1::TensorShape;

use crate::graph_support::PassStatus;
use crate::host_boundary::{HostTensorShape, require_count, validate_host_values};
use crate::{CubeClGraphStage, CubeClGraphTensorRole};

use super::forward_state::{PublishedTensor, ResidentTensor};
use super::{
    CubeClGradientRegistry, CubeClGraphBackwardError, CubeClGraphForwardResult,
    InitializedCubeClEngine,
};

#[path = "backward/loss.rs"]
mod loss;
#[path = "backward/operations.rs"]
mod operations;
#[path = "backward/retained_projection.rs"]
mod retained_projection;
#[path = "backward/reversal.rs"]
mod reversal;
#[path = "backward/reversal_input.rs"]
mod reversal_input;
#[path = "backward/rms.rs"]
mod rms;
#[path = "backward/shapes.rs"]
mod shapes;
#[cfg(test)]
#[path = "backward/when_bfloat16_gradients_are_stored_once_tests.rs"]
mod when_bfloat16_gradients_are_stored_once_tests;

/// One configuration-typed target over immutable caller-owned storage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CubeClGraphTarget<'storage> {
    /// A finite fp32 target for all-element mean squared error.
    MeanSquaredError {
        /// Exact target shape, which must equal the prediction shape.
        shape: &'storage TensorShape,
        /// Exact finite target values in canonical row-major order.
        values: &'storage [f32],
    },
    /// A rank-one selected-class target for softmax cross entropy.
    SoftmaxCrossEntropy {
        /// Exact rank-one class-index shape.
        shape: &'storage TensorShape,
        /// One in-range selected class per prediction row.
        class_index: &'storage [u32],
    },
}

/// One complete loss, input gradient, and canonical parameter-gradient generation.
pub struct CubeClGraphBackwardResult<Values = Box<[f32]>, Loss = f32> {
    loss: Loss,
    input_gradient: PublishedTensor<Values>,
    gradient_registry: CubeClGradientRegistry<Values>,
    source_forward_state: Weak<super::forward_state::ForwardState>,
    pub(super) diagnostics: Option<super::reverse_diagnostic::ReverseDiagnosticState>,
}

impl<Values> CubeClGraphBackwardResult<Values> {
    /// Returns the fresh finite rank-zero fp32 loss.
    #[must_use]
    pub const fn loss(&self) -> f32 {
        self.loss
    }
}

impl<Values, Loss> CubeClGraphBackwardResult<Values, Loss> {
    /// Returns the exact fresh input-gradient shape.
    #[must_use]
    pub const fn input_gradient_shape(&self) -> &TensorShape {
        self.input_gradient.shape()
    }

    /// Returns every synchronized fp32 parameter gradient in canonical parameter order.
    #[must_use]
    pub const fn gradient_registry(&self) -> &CubeClGradientRegistry<Values> {
        &self.gradient_registry
    }

    pub(crate) fn matches_forward(&self, forward: &CubeClGraphForwardResult) -> bool {
        Weak::ptr_eq(&self.source_forward_state, &Arc::downgrade(&forward.state))
    }

    #[cfg(test)]
    pub(super) const fn input_gradient_tensor(&self) -> &cubecl::std::tensor::TensorHandle {
        self.input_gradient.tensor()
    }
}

impl CubeClGraphBackwardResult {
    /// Returns synchronized finite input-gradient values in canonical row-major order.
    #[must_use]
    pub fn input_gradient_values(&self) -> &[f32] {
        self.input_gradient.values()
    }
}

/// Evaluates the configured loss and consumes one exact matching rust_cubecl forward authority once.
///
/// Target structure and the complete generation/batch/allocation authority are authenticated before
/// consumption. Once reverse numerical execution starts, the authority remains consumed on either
/// success or refusal. Every gradient uses fresh device storage and deterministic device-side
/// finite validation; complete result gradients are read only at their public boundary. Neither a
/// partial gradient registry nor a partial result is published.
///
/// A bf16 compute/storage request evaluates either loss in fp32 from the stored bf16 prediction,
/// keeps cross-entropy probability, one-hot subtraction and batch division in fp32, then stores the
/// prediction gradient once. Every activation gradient is evaluated in binary32 from widened stored
/// operands and stored once as an exact bf16 encoding; the SiLU gradient stays wide scratch, and
/// parameter gradients and RMS reductions are binary32 (NUMERICS-001). The route
/// remains untuned, arithmetic-unattested and unregistered.
///
/// # Errors
///
/// Returns a typed target, authority, retained-state, inventory, allocation, launch,
/// synchronization, readback, or nonfinite refusal without publishing a partial result.
pub fn backward(
    engine: &mut InitializedCubeClEngine,
    forward_result: &CubeClGraphForwardResult,
    target: &CubeClGraphTarget<'_>,
    batch_identity: &str,
) -> Result<CubeClGraphBackwardResult, CubeClGraphBackwardError> {
    backward_with(
        engine,
        forward_result,
        target,
        batch_identity,
        false,
        operations::publish_gradient,
    )
}

/// Executes the same public reverse while retaining actual diagnostic device buffers.
pub(crate) fn backward_with_diagnostics(
    engine: &mut InitializedCubeClEngine,
    forward_result: &CubeClGraphForwardResult,
    target: &CubeClGraphTarget<'_>,
    batch_identity: &str,
) -> Result<CubeClGraphBackwardResult, CubeClGraphBackwardError> {
    backward_with(
        engine,
        forward_result,
        target,
        batch_identity,
        true,
        operations::publish_gradient,
    )
}

pub(crate) use loss::CubeClResidentLoss;

/// One consumed resident reverse whose scalar loss remains on device until cyclic FINISH.
pub(crate) struct CubeClDeferredBackward {
    loss: CubeClResidentLoss,
    gradient_registry: CubeClGradientRegistry<()>,
}

impl CubeClDeferredBackward {
    pub(crate) fn into_loss(self) -> CubeClResidentLoss {
        self.loss
    }

    pub(crate) const fn gradient_registry(&self) -> &CubeClGradientRegistry<()> {
        &self.gradient_registry
    }
}

/// Consumes the same authority and executes the same stores without publishing gradient payloads.
pub(crate) fn backward_resident(
    engine: &mut InitializedCubeClEngine,
    forward_result: &CubeClGraphForwardResult<()>,
    target: &CubeClGraphTarget<'_>,
    batch_identity: &str,
) -> Result<CubeClGraphBackwardResult<()>, CubeClGraphBackwardError> {
    backward_with(
        engine,
        forward_result,
        target,
        batch_identity,
        false,
        |client, status, tensor, stage| {
            status.check_finite(client, tensor.tensor(), stage)?;
            Ok(())
        },
    )
}

/// Executes the same resident reverse while keeping the scalar loss on device for cyclic RUN.
pub(crate) fn backward_resident_deferred(
    engine: &mut InitializedCubeClEngine,
    forward_result: &CubeClGraphForwardResult<()>,
    target: &CubeClGraphTarget<'_>,
    batch_identity: &str,
) -> Result<CubeClDeferredBackward, CubeClGraphBackwardError> {
    let result = backward_inner(
        engine,
        forward_result,
        target,
        batch_identity,
        false,
        |client, status, tensor, stage| {
            status.check_finite(client, tensor.tensor(), stage)?;
            Ok(())
        },
    )?;
    Ok(CubeClDeferredBackward {
        loss: result.loss,
        gradient_registry: result.gradient_registry,
    })
}

fn backward_with<ForwardValues, Values>(
    engine: &mut InitializedCubeClEngine,
    forward_result: &CubeClGraphForwardResult<ForwardValues>,
    target: &CubeClGraphTarget<'_>,
    batch_identity: &str,
    retain_diagnostics: bool,
    publish: impl Fn(
        &Client,
        &PassStatus,
        &ResidentTensor,
        CubeClGraphStage,
    ) -> Result<Values, CubeClGraphBackwardError>,
) -> Result<CubeClGraphBackwardResult<Values>, CubeClGraphBackwardError> {
    let deferred = backward_inner(
        engine,
        forward_result,
        target,
        batch_identity,
        retain_diagnostics,
        publish,
    )?;
    let loss = deferred.loss.read(&engine.client)?;
    Ok(CubeClGraphBackwardResult {
        loss,
        input_gradient: deferred.input_gradient,
        gradient_registry: deferred.gradient_registry,
        source_forward_state: deferred.source_forward_state,
        diagnostics: deferred.diagnostics,
    })
}

fn backward_inner<ForwardValues, Values>(
    engine: &mut InitializedCubeClEngine,
    forward_result: &CubeClGraphForwardResult<ForwardValues>,
    target: &CubeClGraphTarget<'_>,
    batch_identity: &str,
    retain_diagnostics: bool,
    publish: impl Fn(
        &Client,
        &PassStatus,
        &ResidentTensor,
        CubeClGraphStage,
    ) -> Result<Values, CubeClGraphBackwardError>,
) -> Result<CubeClGraphBackwardResult<Values, CubeClResidentLoss>, CubeClGraphBackwardError> {
    validate_target(forward_result, target)?;
    require_authority(engine, forward_result, batch_identity)?;
    let state = engine
        .forward_state
        .take()
        .ok_or(CubeClGraphBackwardError::StaleOrMissingForwardAuthority)?;
    let mut cache = engine
        .activation_cache
        .take()
        .ok_or(CubeClGraphBackwardError::StaleOrMissingForwardAuthority)?;
    let status = PassStatus::default();
    let device = reversal::ReversalDevice {
        client: &engine.client,
        status: &status,
    };
    let reversed = loss::execute_in_pass(
        &engine.client,
        &status,
        state.prediction(),
        target,
        retain_diagnostics,
    )
    .and_then(|loss_result| {
        reversal::execute(
            device,
            &engine.parameter_registry,
            engine.model_configuration,
            &state,
            loss_result,
            (&mut cache, retain_diagnostics),
            |client, tensor, stage| publish(client, &status, tensor, stage),
        )
    });
    // A failed check is reported before any later refusal of the same pass, as it happened first.
    status.finish(&engine.client)?;
    reversed
}

/// Evaluates the configured loss over one live forward authority without consuming it.
///
/// Target validation, the authority check, and the wide loss arithmetic are exactly those of
/// [`backward`], so a matching backward reports the same loss bit for bit. The retained forward
/// state and activation cache stay unconsumed.
///
/// # Errors
///
/// Returns a typed target, authority, retained-state, allocation, launch, synchronization,
/// readback, or nonfinite refusal.
pub fn evaluate_loss(
    engine: &InitializedCubeClEngine,
    forward_result: &CubeClGraphForwardResult,
    target: &CubeClGraphTarget<'_>,
    batch_identity: &str,
) -> Result<f32, CubeClGraphBackwardError> {
    validate_target(forward_result, target)?;
    require_authority(engine, forward_result, batch_identity)?;
    Ok(loss::execute(&engine.client, forward_result.state.prediction(), target)?.loss)
}

fn validate_target<Values>(
    result: &CubeClGraphForwardResult<Values>,
    target: &CubeClGraphTarget<'_>,
) -> Result<(), CubeClGraphBackwardError> {
    let prediction = result.state.prediction();
    match (result.state.workload.loss_identity(), target) {
        (
            Some(LossIdentity::MeanSquaredError),
            CubeClGraphTarget::MeanSquaredError { shape, values },
        ) => {
            if prediction.shape() != *shape {
                return Err(CubeClGraphBackwardError::TargetShapeMismatch);
            }
            let host = HostTensorShape::new(prediction.shape(), CubeClGraphTensorRole::Prediction)?;
            require_count(
                CubeClGraphTensorRole::Target,
                host.element_count(),
                values.len(),
            )?;
            validate_host_values(CubeClGraphTensorRole::Target, values)?;
            Ok(())
        }
        (
            Some(LossIdentity::SoftmaxCrossEntropy),
            CubeClGraphTarget::SoftmaxCrossEntropy { shape, class_index },
        ) => {
            crate::softmax_cross_entropy::validate_target(prediction.shape(), shape, class_index)?;
            Ok(())
        }
        _ => Err(CubeClGraphBackwardError::TargetLossMismatch),
    }
}

fn require_authority<Values>(
    engine: &InitializedCubeClEngine,
    result: &CubeClGraphForwardResult<Values>,
    batch_identity: &str,
) -> Result<(), CubeClGraphBackwardError> {
    let Some(state) = engine.forward_state.as_ref() else {
        return Err(CubeClGraphBackwardError::StaleOrMissingForwardAuthority);
    };
    let Some(cache) = engine.activation_cache.as_ref() else {
        return Err(CubeClGraphBackwardError::StaleOrMissingForwardAuthority);
    };
    let expected_records = state
        .expected_cache_record_count()
        .ok_or(CubeClGraphBackwardError::RetainedStateMismatch)?;
    if !Arc::ptr_eq(state, &result.state)
        || state.parameter_generation_id != *engine.parameter_registry.generation_id()
        || state.batch_identity != batch_identity
        || cache.parameter_generation_id() != engine.parameter_registry.generation_id().as_str()
        || cache.batch_identity() != batch_identity
        || cache.len() != expected_records
    {
        return Err(CubeClGraphBackwardError::StaleOrMissingForwardAuthority);
    }
    state
        .validate()
        .map_err(|_| CubeClGraphBackwardError::RetainedStateMismatch)
}
