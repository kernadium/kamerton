//! Prediction-only forward: no autodiff leaves/tape and no retained backward authority.

use super::{
    BurnGraphForwardError, BurnGraphForwardResult, InitializedBurnEngine, PreparedForward, prepare,
};
use crate::engine::graph_backward::{BurnGraphTarget, evaluate_unretained_loss};
use kamerton_contracts::v1::TensorShape;

#[cfg(all(test, feature = "rocm"))]
#[path = "inference/tests.rs"]
mod when_inference_retention_is_selected_tests;

pub(crate) fn forward_without_retention(
    engine: &mut InitializedBurnEngine,
    input_shape: &TensorShape,
    input_values: &[f32],
    batch_identity: &str,
    target: Option<&BurnGraphTarget<'_>>,
) -> Result<(BurnGraphForwardResult, Option<f32>), BurnGraphForwardError> {
    let PreparedForward {
        graph,
        result,
        dimensions,
    } = prepare(
        engine,
        input_shape,
        input_values,
        batch_identity,
        false,
        false,
        false,
    )?;
    let loss = target
        .map(|target| {
            evaluate_unretained_loss(engine, &result, graph.prediction(), target, dimensions)
        })
        .transpose()
        .map_err(|source| BurnGraphForwardError::Loss { source })?;
    // A successful no-cache forward supersedes any prior one-use authority; failures above do not.
    engine.invalidate_activation_cache();
    Ok((result, loss))
}
