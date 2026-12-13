//! GRAPH-001 row-stabilized softmax-cross-entropy forward evaluation.

use crate::data_type::{Tensor, TensorView};
use kamerton_contracts::v1::TensorShape;

use super::super::tensor_mechanics::{load_at, require_profile, reserve_result, store};
use super::super::{
    ActivationCacheInvocation, ActivationCachePort, EducationalExecutionProfile, KernelStorage,
    OperatorError,
};
use super::softmax_cross_entropy_contract::{require_softmax_inputs, validate_class_indices};

/// One fp32 scalar loss and fp32 probability statistic from matching logits.
#[derive(Clone, Debug)]
pub struct SoftmaxCrossEntropyForwardResult {
    loss: Tensor<f32>,
    softmax_probability: Tensor<f32>,
}

impl SoftmaxCrossEntropyForwardResult {
    /// Returns the fresh rank-zero fp32 batch-mean loss.
    #[must_use]
    pub const fn loss(&self) -> &Tensor<f32> {
        &self.loss
    }

    /// Returns the fresh fp32 row-normalized probability statistic (NUMERICS-001).
    #[must_use]
    pub const fn softmax_probability(&self) -> &Tensor<f32> {
        &self.softmax_probability
    }

    pub(crate) fn into_parts(self) -> (Tensor<f32>, Tensor<f32>) {
        (self.loss, self.softmax_probability)
    }
}

/// Evaluates row-maximum-subtracted softmax and batch-mean cross entropy in binary32.
///
/// Each row locates its first maximum logit, sums the remaining shifted exponentials in ascending
/// column order, normalizes probabilities by `1.0 + non_maximum_sum`, and evaluates
/// `non_maximum_sum.ln_1p()` in binary32 to avoid near-zero `ln(1 + x)` cancellation. The
/// probability tensor stores once into the fp32 statistic representation; the loss stores once
/// into fp32. Only the newly produced probability is retained for the matching reverse invocation.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing either output if rank, dimensions, class range,
/// resolved storage, logical addressing, finite arithmetic, allocation, or cache recording fails.
pub fn softmax_cross_entropy_forward<Element: KernelStorage, Cache: ActivationCachePort>(
    logits: &TensorView<'_, Element>,
    class_index: &TensorView<'_, u32>,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<SoftmaxCrossEntropyForwardResult, OperatorError> {
    let result = softmax_cross_entropy_forward_raw(logits, class_index, execution_profile)?;
    let softmax_probability = result
        .softmax_probability()
        .view()
        .map_err(|_| OperatorError::UnsupportedViewOrDType)?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.record_softmax_cross_entropy(
        generation_id,
        batch_identity,
        invocation_identity,
        &softmax_probability,
    )?;
    Ok(result)
}

pub(crate) fn softmax_cross_entropy_forward_raw<Element: KernelStorage>(
    logits: &TensorView<'_, Element>,
    class_index: &TensorView<'_, u32>,
    execution_profile: EducationalExecutionProfile,
) -> Result<SoftmaxCrossEntropyForwardResult, OperatorError> {
    let [batch_size, output_width] = require_softmax_inputs(logits, class_index)?;
    let validated_class_indices = validate_class_indices(class_index, output_width)?;
    require_profile::<Element>(execution_profile)?;

    let output_width_native =
        usize::try_from(output_width).map_err(|_| OperatorError::ExtentOverflow)?;
    let mut row_exponentials = Vec::new();
    row_exponentials
        .try_reserve_exact(output_width_native)
        .map_err(|_| OperatorError::ExtentOverflow)?;
    row_exponentials.resize(output_width_native, 0.0_f32);
    let mut softmax_probability = reserve_result(logits.shape())?;
    let mut loss_sum = 0.0_f32;
    let mut logit_position = [0_u64; 2];
    for batch_index in 0..batch_size {
        logit_position[0] = batch_index;
        logit_position[1] = 0;
        let mut row_maximum = load_at(logits, &logit_position)?;
        let mut maximum_index = 0_u64;
        for output_index in 1..output_width {
            logit_position[1] = output_index;
            let value = load_at(logits, &logit_position)?;
            if value > row_maximum {
                row_maximum = value;
                maximum_index = output_index;
            }
        }

        let mut non_maximum_sum = 0.0_f32;
        for output_index in 0..output_width {
            let native_output_index =
                usize::try_from(output_index).map_err(|_| OperatorError::ExtentOverflow)?;
            if output_index == maximum_index {
                row_exponentials[native_output_index] = 1.0_f32;
                continue;
            }
            logit_position[1] = output_index;
            let logit = load_at(logits, &logit_position)?;
            let shifted_logit = store::<f32>(logit - row_maximum)?;
            let exponential = store::<f32>(shifted_logit.exp())?;
            row_exponentials[native_output_index] = exponential;
            non_maximum_sum = store::<f32>(non_maximum_sum + exponential)?;
        }
        let softmax_denominator = store::<f32>(1.0_f32 + non_maximum_sum)?;
        if softmax_denominator <= 0.0_f32 {
            return Err(OperatorError::NonFiniteValue);
        }
        for exponential in &row_exponentials {
            let probability = store::<f32>(*exponential / softmax_denominator)?;
            softmax_probability.push(probability);
        }

        let native_batch_index =
            usize::try_from(batch_index).map_err(|_| OperatorError::ExtentOverflow)?;
        logit_position[1] = u64::from(validated_class_indices[native_batch_index]);
        let selected_logit = load_at(logits, &logit_position)?;
        let log_denominator = store::<f32>(non_maximum_sum.ln_1p())?;
        let selected_logit_delta = store::<f32>(row_maximum - selected_logit)?;
        let loss_row = store::<f32>(log_denominator + selected_logit_delta)?;
        loss_sum = store::<f32>(loss_sum + loss_row)?;
    }

    let loss = store::<f32>(loss_sum / (batch_size as f32))?;
    let scalar_shape = TensorShape::new(&[]).map_err(|_| OperatorError::ExtentOverflow)?;
    Ok(SoftmaxCrossEntropyForwardResult {
        loss: Tensor::new(vec![loss], scalar_shape).map_err(|_| OperatorError::ExtentOverflow)?,
        softmax_probability: Tensor::new(softmax_probability, logits.shape().clone())
            .map_err(|_| OperatorError::ExtentOverflow)?,
    })
}
