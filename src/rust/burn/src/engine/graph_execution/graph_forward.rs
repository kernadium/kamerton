//! Complete generation-bound selected-store graph forward on rust_burn's shared Burn model.

use burn::tensor::{TensorData, Transaction};
use kamerton_contracts::v1::{TensorShape, is_valid_execution_identifier};

use crate::graph_support::fusion_is_enabled;
use crate::host_boundary::{RankTwoHostShape, require_count, validate_host_values};
use crate::{BurnGraphStage, BurnGraphTensorRole};

use super::InitializedBurnEngine;
use super::rms_norm_training::{
    read_bfloat16_values, read_binary32_values, require_execution_data_types, require_finite_rows,
    require_selected_runtime_route,
};

#[path = "graph_forward/error.rs"]
mod error;
#[path = "graph_forward/inference.rs"]
mod inference;
pub(crate) use inference::forward_without_retention;
#[path = "graph_forward/cache_codec.rs"]
mod cache_codec;
#[path = "graph_forward/cache_restore.rs"]
mod cache_restore;
#[path = "graph_forward/graph.rs"]
pub(in crate::engine) mod graph;
#[path = "graph_forward/result.rs"]
pub(in crate::engine) mod result;
#[path = "graph_forward/retained.rs"]
pub(in crate::engine) mod retained;
#[cfg(all(test, feature = "rocm"))]
#[path = "graph_forward/when_persisted_cache_is_reversed_tests.rs"]
mod when_persisted_cache_is_reversed_tests;
#[cfg(all(test, any(feature = "cpu", feature = "rocm")))]
#[path = "graph_forward/when_row_statistics_overflow_tests.rs"]
pub(in crate::engine) mod when_row_statistics_overflow_tests;
pub(crate) use cache_codec::validate_activation_cache_records;
pub use cache_codec::{ActivationCacheError, export_activation_cache};
pub(crate) use cache_restore::restore_activation_cache;

pub use error::BurnGraphForwardError;
pub(super) use result::RetainedForwardState;
pub use result::{BurnActivationCache, BurnGraphForwardResult};
pub(crate) use result::{
    BurnForwardSnapshotAuthority, BurnResidentForwardResult, ForwardAuthority,
};

/// The prediction and, for each of its rows, whether the statistics of that row are finite.
const PREDICTION_BOUNDARY_TENSOR_COUNT: usize = 2;

struct PreparedGraph {
    graph: graph::GraphCandidate,
    dimensions: graph::GraphDimensions,
    batch_identity: String,
}

struct PreparedForward {
    graph: graph::GraphCandidate,
    result: BurnGraphForwardResult,
    dimensions: graph::GraphDimensions,
}

/// Executes the complete configured trunk and output head on one selected Burn tape.
///
/// The input is rounded once into the selected storage dtype. Input projection, every configured
/// Pre-RMSNorm SwiGLU residual block, final RMSNorm, and the selected biasless or biased output
/// head execute in GRAPH-001 order. Stored activations use the selected dtype; RMS statistics
/// and immutable parameter masters remain FP32. A biased head retains its wide projection,
/// adds the widened selected-store bias, then stores once. Each projection uses its resolved
/// Burn route; source selection alone does not attest emitted GPU instructions or qualification.
///
/// Only the final prediction and one truth value for each row cross one terminal transaction. A
/// row is refused there when its RMSNorm statistics are not finite: the squares of a finite row can
/// overflow, and the normalization would then return zeros. The complete tape, parameter
/// leaves, generation, caller-authenticated input-plus-target batch identity, and logical cache
/// roster are adopted atomically after that boundary succeeds. A later successful forward
/// supersedes the prior one-use authority, while a failed replacement preserves it. The configured
/// loss and reverse pass belong to the separate `engine.backward` operation.
///
/// Registration does not imply numerical qualification. This operation alone makes no optimizer,
/// training, conformance, or backend-instruction attestation claim.
///
/// # Errors
///
/// Returns a typed identity, route, dtype, shape, parameter, setup, transaction, or nonfinite
/// refusal without replacing the engine's retained state or publishing a partial prediction.
pub fn forward(
    engine: &mut InitializedBurnEngine,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
) -> Result<BurnGraphForwardResult, BurnGraphForwardError> {
    forward_selected(
        engine,
        input_shape,
        input_values,
        batch_identity,
        false,
        false,
    )
}

/// Executes the same graph with opt-in resident handles for read-only diagnostic activation capture.
/// No diagnostic value crosses the host boundary here, and no extra arithmetic or graph store is added.
///
/// # Errors
/// Returns the existing forward refusal without changing the prior one-use authority.
pub fn forward_with_diagnostic_retention(
    engine: &mut InitializedBurnEngine,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
) -> Result<BurnGraphForwardResult, BurnGraphForwardError> {
    forward_selected(
        engine,
        input_shape,
        input_values,
        batch_identity,
        true,
        false,
    )
}

/// Retains the exact producer-specific primitive inventory for authenticated cache export.
/// This adds handles only; every forward operation and storage boundary is unchanged.
///
/// # Errors
///
/// Returns a typed shape, parameter, finite-value, or runtime refusal without mutating live state.
pub fn forward_with_cache_retention(
    engine: &mut InitializedBurnEngine,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
) -> Result<BurnGraphForwardResult, BurnGraphForwardError> {
    forward_selected(
        engine,
        input_shape,
        input_values,
        batch_identity,
        false,
        true,
    )
}

pub(crate) fn evaluate_retained_loss(
    engine: &InitializedBurnEngine,
    forward: &BurnGraphForwardResult,
    target: &super::graph_backward::BurnGraphTarget<'_>,
) -> Result<f32, super::graph_backward::BurnGraphBackwardError> {
    let state = engine
        .forward_state
        .as_ref()
        .filter(|state| state.matches_publication(forward))
        .ok_or(super::graph_backward::BurnGraphBackwardError::StaleOrMissingForwardAuthority)?;
    let dimensions = graph::GraphDimensions::new(engine)
        .map_err(|_| super::graph_backward::BurnGraphBackwardError::RetainedStateMismatch)?;
    super::graph_backward::evaluate_unretained_loss(
        engine,
        forward,
        state.prediction(),
        target,
        dimensions,
    )
}

fn forward_selected(
    engine: &mut InitializedBurnEngine,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
    retain_diagnostics: bool,
    retain_cache: bool,
) -> Result<BurnGraphForwardResult, BurnGraphForwardError> {
    let PreparedForward {
        graph,
        result,
        dimensions,
    } = prepare(
        engine,
        input_shape,
        input_values,
        batch_identity,
        true,
        retain_diagnostics,
        retain_cache,
    )?;
    let graph::GraphCandidate {
        retained,
        cache_invocations,
        ..
    } = graph;
    let cache = result::activation_cache(result.publication.clone(), cache_invocations);
    let state = RetainedForwardState::new(retained, cache);
    state.validate(
        &engine.parameter_registry,
        dimensions,
        engine.model_configuration.output_bias(),
    )?;
    engine.forward_state = Some(state);
    Ok(result)
}

fn prepare(
    engine: &InitializedBurnEngine,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
    retain_autodiff: bool,
    retain_diagnostics: bool,
    retain_cache: bool,
) -> Result<PreparedForward, BurnGraphForwardError> {
    let PreparedGraph {
        graph,
        dimensions,
        batch_identity,
    } = prepare_graph(
        engine,
        input_shape,
        input_values,
        batch_identity,
        retain_autodiff,
        retain_diagnostics,
        retain_cache,
    )?;
    let transaction = Transaction::default()
        .register(graph.prediction().clone().without_autodiff())
        .register(graph.finite_rows.clone());
    let boundary = engine.complete_transaction(transaction);
    #[cfg(test)]
    crate::transfer_observation::prediction();
    if let Some(detail) = graph.matmul_failures().detail() {
        return Err(BurnGraphForwardError::MatmulSetup { detail });
    }
    let boundary = boundary.map_err(|error| BurnGraphForwardError::BoundaryTransaction {
        detail: format!("{error:?}"),
    })?;
    let boundary_count = boundary.len();
    let [prediction, finite_rows] =
        <[TensorData; PREDICTION_BOUNDARY_TENSOR_COUNT]>::try_from(boundary).map_err(
            |_boundary| BurnGraphForwardError::BoundaryTensorCountMismatch {
                expected: PREDICTION_BOUNDARY_TENSOR_COUNT,
                actual: boundary_count,
            },
        )?;
    require_finite_rows(
        &finite_rows,
        BurnGraphStage::RmsRootArgument,
        dimensions.batch_size,
    )?;
    let (output_values, storage_data_type) =
        prediction_values(&prediction, dimensions.output_count()?)?;
    let publication = result::publication(
        engine.parameter_registry.generation_id().clone(),
        batch_identity,
        dimensions.output_shape()?,
        fusion_is_enabled(engine.uses_rocm_runtime()),
    );
    Ok(PreparedForward {
        graph,
        result: BurnGraphForwardResult {
            publication,
            output_values,
            storage_data_type,
        },
        dimensions,
    })
}

fn prediction_values(
    prediction: &TensorData,
    count: usize,
) -> Result<(Vec<f32>, kamerton_contracts::v1::ElementDataType), BurnGraphForwardError> {
    Ok(if prediction.dtype() == burn::tensor::DType::BF16 {
        (
            read_bfloat16_values(prediction, BurnGraphStage::Prediction, count, None)?
                .into_iter()
                .map(burn::tensor::bf16::to_f32)
                .collect(),
            kamerton_contracts::v1::ElementDataType::BFloat16,
        )
    } else {
        (
            read_binary32_values(prediction, BurnGraphStage::Prediction, count, None)?,
            kamerton_contracts::v1::ElementDataType::Binary32,
        )
    })
}

fn prepare_graph(
    engine: &InitializedBurnEngine,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
    retain_autodiff: bool,
    retain_diagnostics: bool,
    retain_cache: bool,
) -> Result<PreparedGraph, BurnGraphForwardError> {
    if !is_valid_execution_identifier(batch_identity) {
        return Err(BurnGraphForwardError::InvalidBatchIdentity);
    }
    require_selected_runtime_route(engine)?;
    require_execution_data_types(engine)?;
    let dimensions = graph::GraphDimensions::new(engine)?;
    validate_input(input_shape, input_values, dimensions)?;
    let batch_identity = copy_text(batch_identity)?;
    let graph = graph::build(
        engine,
        input_values,
        dimensions,
        retain_autodiff,
        retain_diagnostics,
        retain_cache,
    )?;
    graph.validate(
        &engine.parameter_registry,
        dimensions,
        engine.model_configuration.output_bias(),
    )?;
    Ok(PreparedGraph {
        graph,
        dimensions,
        batch_identity,
    })
}

/// Executes the same graph and retains its one-use tape without prediction-vector readback.
pub(crate) fn forward_resident(
    engine: &mut InitializedBurnEngine,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
) -> Result<BurnResidentForwardResult, BurnGraphForwardError> {
    let PreparedGraph {
        graph,
        dimensions,
        batch_identity,
    } = prepare_graph(
        engine,
        input_shape,
        input_values,
        batch_identity,
        true,
        false,
        false,
    )?;
    let publication = result::publication(
        engine.parameter_registry.generation_id().clone(),
        batch_identity,
        dimensions.output_shape()?,
        fusion_is_enabled(engine.uses_rocm_runtime()),
    );
    let graph::GraphCandidate {
        retained,
        cache_invocations,
        ..
    } = graph;
    let cache = result::activation_cache(publication.clone(), cache_invocations);
    let state = RetainedForwardState::new(retained, cache);
    state.validate(
        &engine.parameter_registry,
        dimensions,
        engine.model_configuration.output_bias(),
    )?;
    engine.forward_state = Some(state);
    Ok(BurnResidentForwardResult { publication })
}

fn validate_input(
    input_shape: &TensorShape,
    input_values: &[f32],
    dimensions: graph::GraphDimensions,
) -> Result<(), BurnGraphForwardError> {
    let shape = RankTwoHostShape::new(input_shape, BurnGraphTensorRole::DenseInput)?;
    let actual = [shape.batch_size(), shape.feature_width()];
    let expected = [dimensions.batch_size, dimensions.input_width];
    if actual != expected {
        return Err(BurnGraphForwardError::InputShapeMismatch { expected, actual });
    }
    require_count(
        BurnGraphTensorRole::DenseInput,
        dimensions.input_count()?,
        input_values.len(),
    )?;
    validate_host_values(BurnGraphTensorRole::DenseInput, input_values)?;
    Ok(())
}

fn copy_text(value: &str) -> Result<String, BurnGraphForwardError> {
    let mut result = String::new();
    result
        .try_reserve_exact(value.len())
        .map_err(|_error| BurnGraphForwardError::AllocationFailed)?;
    result.push_str(value);
    Ok(result)
}
