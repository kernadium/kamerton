//! Complete one-use loss and reverse pass over rust_burn's retained shared Burn graph.

use kamerton_configuration::LossIdentity;
use kamerton_contracts::v1::TensorShape;

use self::loss::validate_class_indices;
use crate::host_boundary::{
    HostTensorShape, RankTwoHostShape, require_count, validate_host_values,
};
use crate::{BurnGraphTensorRole, engine::graph_forward::BurnGraphForwardError};

use super::InitializedBurnEngine;
use super::graph_forward::{BurnGraphForwardResult, ForwardAuthority, graph::GraphDimensions};
use super::rms_norm_training::{require_execution_data_types, require_selected_runtime_route};

#[path = "graph_backward/error.rs"]
mod error;
#[path = "graph_backward/imported.rs"]
mod imported;
#[path = "graph_backward/loss.rs"]
mod loss;
#[path = "graph_backward/resident.rs"]
mod resident;
#[path = "graph_backward/result.rs"]
mod result;
#[path = "graph_backward/terminal.rs"]
mod terminal;

pub use error::BurnGraphBackwardError;
pub use imported::import_gradients;
pub(crate) use resident::{BurnResidentLoss, backward_resident, backward_resident_deferred};
pub use result::{BurnGradientRegistry, BurnGradientRegistryEntry, BurnGraphBackwardResult};
pub(crate) use terminal::{BurnGradientSourceError, BurnResidentGradientSource};

/// One configuration-typed target over immutable caller-owned storage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BurnGraphTarget<'storage> {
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

/// Evaluates the configured loss and consumes rust_burn's latest matching forward authority once.
///
/// This operation follows rust_burn's existing owned-cache rule: target, route, dtype, generation, batch,
/// publication identity, and complete retained-state structure are authenticated before the engine
/// gives up its tape. Those prevalidation refusals preserve the latest authority. Once loss/reverse
/// execution starts, ownership of that tape has been consumed and any numerical, setup, terminal,
/// or publication refusal is non-retryable. No refusal publishes a partial gradient registry or
/// mutates the immutable parameter generation.
///
/// Burn-native autodiff uses the implicit scalar seed one. MSE rounds the target once to the
/// selected compute dtype
/// before its fp32 difference and all-element mean. Cross entropy keeps log-softmax probability,
/// selected-class subtraction, and batch division fp32; the prediction gradient crosses one final
/// selected-dtype store. Input gradients retain that dtype, while every parameter gradient is retained and
/// synchronized as fp32 in exact canonical parameter order.
///
/// Registration does not imply numerical qualification. This operation makes no optimizer,
/// runner, artifact-publication, backend-admission, or accumulation-precision claim.
///
/// # Errors
///
/// Returns a typed target, route, authority, retained-state, missing-gradient, fixed-matmul setup,
/// transaction, dtype, shape, or nonfinite refusal without partial public output.
pub fn backward(
    engine: &mut InitializedBurnEngine,
    forward_result: &BurnGraphForwardResult,
    target: &BurnGraphTarget<'_>,
    batch_identity: &str,
) -> Result<BurnGraphBackwardResult, BurnGraphBackwardError> {
    let resident = take_resident_reverse(engine, forward_result, target, batch_identity)?;
    let mut result =
        terminal::publish_inspection(resident.loss_graph, resident.terminal, resident.dimensions)?;
    result.source_forward_publication =
        Some(std::sync::Arc::downgrade(&forward_result.publication));
    Ok(result)
}

/// Evaluates the same loss graph on the just-built prediction without requiring an autodiff tape.
pub(in crate::engine) fn evaluate_unretained_loss(
    engine: &InitializedBurnEngine,
    forward_result: &BurnGraphForwardResult,
    prediction: &burn::tensor::Tensor<2>,
    target: &BurnGraphTarget<'_>,
    dimensions: GraphDimensions,
) -> Result<f32, BurnGraphBackwardError> {
    let configured = engine
        .require_workload()?
        .loss_identity()
        .ok_or(BurnGraphBackwardError::TargetLossMismatch)?;
    validate_target(configured, forward_result, target, dimensions)?;
    require_selected_runtime_route(engine)?;
    require_execution_data_types(engine)?;
    let loss = loss::build_prediction(prediction, target, dimensions)?;
    let values = burn::tensor::Transaction::default()
        .register(loss.loss.without_autodiff())
        .try_execute()
        .map_err(|error| BurnGraphBackwardError::BoundaryTransaction {
            detail: format!("{error:?}"),
        })?;
    let actual = values.len();
    let [value] = <[burn::tensor::TensorData; 1]>::try_from(values).map_err(|_| {
        BurnGraphBackwardError::BoundaryTensorCountMismatch {
            expected: 1,
            actual,
        }
    })?;
    Ok(terminal::read_binary32(value, loss.identity, 1)?[0])
}

fn take_resident_reverse(
    engine: &mut InitializedBurnEngine,
    forward_result: &impl ForwardAuthority,
    target: &BurnGraphTarget<'_>,
    batch_identity: &str,
) -> Result<ResidentGraphBackward, BurnGraphBackwardError> {
    let dimensions = GraphDimensions::new(engine)
        .map_err(|_source| BurnGraphBackwardError::RetainedStateMismatch)?;
    validate_target(
        engine
            .require_workload()?
            .loss_identity()
            .ok_or(BurnGraphBackwardError::TargetLossMismatch)?,
        forward_result,
        target,
        dimensions,
    )?;
    require_selected_runtime_route(engine)?;
    require_execution_data_types(engine)?;
    require_authority(engine, forward_result, batch_identity, dimensions)?;
    let state = engine
        .forward_state
        .take()
        .ok_or(BurnGraphBackwardError::StaleOrMissingForwardAuthority)?;
    let graph = state.into_graph();
    execute_resident_reverse(engine, graph, target, dimensions, batch_identity)
}

pub(in crate::engine) struct ResidentGraphBackward {
    loss_graph: loss::LossGraph,
    terminal: terminal::ResidentBackwardTerminal,
    dimensions: GraphDimensions,
}

pub(in crate::engine) fn execute_resident_reverse(
    engine: &InitializedBurnEngine,
    graph: super::graph_forward::retained::RetainedGraph,
    target: &BurnGraphTarget<'_>,
    dimensions: GraphDimensions,
    batch_identity: &str,
) -> Result<ResidentGraphBackward, BurnGraphBackwardError> {
    let loss_graph = loss::build(&graph, target, dimensions)?;
    let gradients = loss_graph.loss.backward();
    let pass_finite = loss::pass_is_finite(&loss_graph.loss, graph.finite_rows());
    let mut terminal = terminal::retain(engine, graph, &gradients, dimensions, batch_identity)?;
    // Public inspection and resident training carry the same device flag of the forward pass.
    // The existing host loss check remains at its declared observation boundary.
    terminal.gradient_registry.pass_finite = Some(pass_finite);
    Ok(ResidentGraphBackward {
        loss_graph,
        terminal,
        dimensions,
    })
}

fn validate_target(
    configured_loss: LossIdentity,
    forward_result: &impl ForwardAuthority,
    target: &BurnGraphTarget<'_>,
    dimensions: GraphDimensions,
) -> Result<(), BurnGraphBackwardError> {
    if configured_loss != loss::configured_identity(target) {
        return Err(BurnGraphBackwardError::TargetLossMismatch);
    }
    match target {
        BurnGraphTarget::MeanSquaredError { shape, values } => {
            let shape = RankTwoHostShape::new(shape, BurnGraphTensorRole::Target)?;
            let expected = [dimensions.batch_size, dimensions.output_width];
            let actual = [shape.batch_size(), shape.feature_width()];
            require_shape(expected.as_slice(), actual.as_slice())?;
            require_shape(
                forward_result.output_shape().dimensions(),
                shape.shared().dimensions(),
            )?;
            require_count(
                BurnGraphTensorRole::Target,
                shape.element_count(),
                values.len(),
            )?;
            validate_host_values(BurnGraphTensorRole::Target, values)?;
        }
        BurnGraphTarget::SoftmaxCrossEntropy { shape, class_index } => {
            let shape = HostTensorShape::new(shape, BurnGraphTensorRole::ClassIndex)?;
            if shape.shared().rank() != 1 {
                return Err(crate::BurnGraphError::InvalidRank {
                    role: BurnGraphTensorRole::ClassIndex,
                    expected: 1,
                    actual: shape.shared().rank(),
                }
                .into());
            }
            require_shape(&[dimensions.batch_size], &[shape.dimensions()[0]])?;
            require_count(
                BurnGraphTensorRole::ClassIndex,
                shape.element_count(),
                class_index.len(),
            )?;
            validate_class_indices(
                class_index,
                u64::try_from(dimensions.output_width)
                    .map_err(|_error| BurnGraphBackwardError::RetainedStateMismatch)?,
            )?;
        }
    }
    Ok(())
}

fn require_authority(
    engine: &InitializedBurnEngine,
    result: &impl ForwardAuthority,
    batch_identity: &str,
    dimensions: GraphDimensions,
) -> Result<(), BurnGraphBackwardError> {
    let Some(state) = engine.forward_state.as_ref() else {
        return Err(BurnGraphBackwardError::StaleOrMissingForwardAuthority);
    };
    map_retained_validation(state.validate(
        &engine.parameter_registry,
        dimensions,
        engine.model_configuration.output_bias(),
    ))?;
    if !state.matches_publication(result)
        || state.cache().batch_identity() != batch_identity
        || state.cache().parameter_generation_id() != engine.parameter_registry.generation_id()
    {
        return Err(BurnGraphBackwardError::StaleOrMissingForwardAuthority);
    }
    Ok(())
}

fn map_retained_validation(
    result: Result<(), BurnGraphForwardError>,
) -> Result<(), BurnGraphBackwardError> {
    match result {
        Ok(()) => Ok(()),
        Err(BurnGraphForwardError::MatmulSetup { detail }) => {
            Err(BurnGraphBackwardError::MatmulSetup { detail })
        }
        Err(_source) => Err(BurnGraphBackwardError::RetainedStateMismatch),
    }
}

fn require_shape(
    expected: &[impl Copy + TryInto<usize>],
    actual: &[impl Copy + TryInto<usize>],
) -> Result<(), BurnGraphBackwardError> {
    let expected = dimensions_to_usize(expected)?;
    let actual = dimensions_to_usize(actual)?;
    if actual == expected {
        Ok(())
    } else {
        Err(BurnGraphBackwardError::TargetShapeMismatch { expected, actual })
    }
}

fn dimensions_to_usize<Dimension: Copy + TryInto<usize>>(
    dimensions: &[Dimension],
) -> Result<Vec<usize>, BurnGraphBackwardError> {
    dimensions
        .iter()
        .copied()
        .map(|dimension| {
            dimension
                .try_into()
                .map_err(|_error| BurnGraphBackwardError::RetainedStateMismatch)
        })
        .collect()
}
