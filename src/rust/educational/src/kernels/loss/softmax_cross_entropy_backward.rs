//! GRAPH-001 softmax-cross-entropy reverse evaluation from cached probabilities.

use crate::data_type::{Tensor, TensorView};

use super::super::tensor_mechanics::{
    load_at, require_profile, require_rank, reserve_result, store,
};
use super::super::{
    ActivationCacheInvocation, ActivationCachePort, EducationalExecutionProfile, KernelStorage,
    OperatorError,
};
use super::softmax_cross_entropy_contract::{require_softmax_inputs, validate_class_indices};

/// Produces the fresh compute-mode logits gradient from one matching probability cache entry.
///
/// GRAPH-001: logits_gradient = ((probability-one_hot(class))/batch_size)*loss_gradient.
///
/// Each element executes one-hot subtraction, division by batch size, and multiplication by the
/// fp32 upstream scalar in that exact order before its resolved compute-mode store.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing a result if rank, dimensions, class range, resolved
/// storage, logical addressing, finite arithmetic, allocation, or cache authentication fails.
pub fn softmax_cross_entropy_backward<Element: KernelStorage, Cache: ActivationCachePort>(
    softmax_probability: &TensorView<'_, f32>,
    class_index: &TensorView<'_, u32>,
    loss_gradient: &TensorView<'_, f32>,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    let result = softmax_cross_entropy_backward_raw(
        softmax_probability,
        class_index,
        loss_gradient,
        execution_profile,
    )?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.consume_softmax_cross_entropy(
        generation_id,
        batch_identity,
        invocation_identity,
        softmax_probability,
    )?;
    Ok(result)
}

pub(crate) fn softmax_cross_entropy_backward_raw<Element: KernelStorage>(
    softmax_probability: &TensorView<'_, f32>,
    class_index: &TensorView<'_, u32>,
    loss_gradient: &TensorView<'_, f32>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    let [batch_size, output_width] = require_softmax_inputs(softmax_probability, class_index)?;
    require_rank(loss_gradient, 0)?;
    let upstream_gradient = load_at(loss_gradient, &[])?;
    let validated_class_indices = validate_class_indices(class_index, output_width)?;
    require_profile::<Element>(execution_profile)?;

    let mut logits_gradient = reserve_result(softmax_probability.shape())?;
    let mut probability_position = [0_u64; 2];
    let batch_size_binary32 = batch_size as f32;
    for batch_index in 0..batch_size {
        probability_position[0] = batch_index;
        let native_batch_index =
            usize::try_from(batch_index).map_err(|_| OperatorError::ExtentOverflow)?;
        let selected_class = u64::from(validated_class_indices[native_batch_index]);
        for output_index in 0..output_width {
            probability_position[1] = output_index;
            let probability = load_at(softmax_probability, &probability_position)?;
            let selected_indicator = if output_index == selected_class {
                1.0_f32
            } else {
                0.0_f32
            };
            let centered_probability = store::<f32>(probability - selected_indicator)?;
            let mean_gradient = store::<f32>(centered_probability / batch_size_binary32)?;
            let scaled_gradient = store::<f32>(mean_gradient * upstream_gradient)?;
            logits_gradient.push(store(scaled_gradient)?);
        }
    }
    Tensor::new(logits_gradient, softmax_probability.shape().clone())
        .map_err(|_| OperatorError::ExtentOverflow)
}
