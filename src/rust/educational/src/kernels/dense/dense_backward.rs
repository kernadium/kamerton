//! Bias-bearing GRAPH-001 output-head reverse projection.

use crate::data_type::{Tensor, TensorView};

use super::super::tensor_mechanics::{
    index_2d, load_at, require_profile, require_rank, reserve_result, store,
};
use super::super::{
    ActivationCacheInvocation, ActivationCachePort, EducationalExecutionProfile, KernelStorage,
    OperatorError,
};

/// Fresh input, weight, and bias gradients from affine reverse evaluation.
#[derive(Clone, Debug)]
pub struct DenseBackwardResult<Element: KernelStorage> {
    input_gradient: Tensor<Element>,
    weight_gradient: Tensor<f32>,
    bias_gradient: Tensor<f32>,
}

impl<Element: KernelStorage> DenseBackwardResult<Element> {
    /// Returns the fresh compute-mode input gradient.
    #[must_use]
    pub const fn input_gradient(&self) -> &Tensor<Element> {
        &self.input_gradient
    }

    /// Returns the fresh binary32 weight gradient.
    #[must_use]
    pub const fn weight_gradient(&self) -> &Tensor<f32> {
        &self.weight_gradient
    }

    /// Returns the fresh binary32 bias gradient.
    #[must_use]
    pub const fn bias_gradient(&self) -> &Tensor<f32> {
        &self.bias_gradient
    }

    pub(crate) fn into_parts(self) -> (Tensor<Element>, Tensor<f32>, Tensor<f32>) {
        (
            self.input_gradient,
            self.weight_gradient,
            self.bias_gradient,
        )
    }
}

/// Computes affine input, weight, and row-reduced bias gradients.
///
/// GRAPH-001: input_gradient = result_gradient*weight;
/// weight_gradient = result_gradient^T*input; bias_gradient = sum_batch(result_gradient).
///
/// Input gradients store in the resolved compute representation. Weight and bias reductions
/// traverse the batch axis in ascending order and retain binary32 parameter-gradient storage.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing any result if ranks, coupled dimensions, profile,
/// tensor addressing, finite-value validation, or complete-result allocation is unsupported, or
/// if the exact matching forward cache entry is stale, missing, or already consumed.
pub fn dense_backward<Element: KernelStorage, Cache: ActivationCachePort>(
    input: &TensorView<'_, Element>,
    weight: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<DenseBackwardResult<Element>, OperatorError> {
    let result = dense_backward_raw(input, weight, result_gradient, execution_profile)?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.consume_dense(generation_id, batch_identity, invocation_identity, input)?;
    Ok(result)
}

pub(crate) fn dense_backward_raw<Element: KernelStorage>(
    input: &TensorView<'_, Element>,
    weight: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<DenseBackwardResult<Element>, OperatorError> {
    let [batch_size, input_width, output_width] = require_shapes(input, weight, result_gradient)?;
    require_profile::<Element>(execution_profile)?;

    let input_gradient = compute_input_gradient(
        weight,
        result_gradient,
        batch_size,
        input_width,
        output_width,
    )?;
    let weight_gradient = compute_weight_gradient(
        input,
        result_gradient,
        batch_size,
        input_width,
        output_width,
    )?;
    let bias_gradient = compute_bias_gradient(result_gradient, batch_size, output_width)?;

    Ok(DenseBackwardResult {
        input_gradient: Tensor::new(input_gradient, input.shape().clone())
            .map_err(|_| OperatorError::ExtentOverflow)?,
        weight_gradient: Tensor::new(weight_gradient, weight.shape().clone())
            .map_err(|_| OperatorError::ExtentOverflow)?,
        bias_gradient: Tensor::new(
            bias_gradient,
            kamerton_contracts::v1::TensorShape::new(&[output_width])
                .map_err(|_| OperatorError::ExtentOverflow)?,
        )
        .map_err(|_| OperatorError::ExtentOverflow)?,
    })
}

pub(in crate::kernels) fn compute_input_gradient<Element: KernelStorage>(
    weight: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    batch_size: u64,
    input_width: u64,
    output_width: u64,
) -> Result<Vec<Element>, OperatorError> {
    let input_shape = kamerton_contracts::v1::TensorShape::new(&[batch_size, input_width])
        .map_err(|_| OperatorError::ExtentOverflow)?;
    let mut input_gradient = reserve_result(&input_shape)?;
    let mut weight_index = [0_u64; 2];
    let mut result_gradient_index = [0_u64; 2];
    for batch_index in 0..batch_size {
        result_gradient_index[0] = batch_index;
        for input_feature in 0..input_width {
            weight_index[1] = input_feature;
            let mut input_gradient_sum = 0.0_f32;
            for output_feature in 0..output_width {
                weight_index[0] = output_feature;
                result_gradient_index[1] = output_feature;
                let result_gradient_value = load_at(result_gradient, &result_gradient_index)?;
                let weight_value = load_at(weight, &weight_index)?;
                input_gradient_sum += result_gradient_value * weight_value;
            }
            let destination_index = index_2d(batch_index, input_feature, input_width)?;
            debug_assert_eq!(destination_index, input_gradient.len());
            input_gradient.push(store(input_gradient_sum)?);
        }
    }
    Ok(input_gradient)
}

pub(in crate::kernels) fn compute_weight_gradient<Element: KernelStorage>(
    input: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    batch_size: u64,
    input_width: u64,
    output_width: u64,
) -> Result<Vec<f32>, OperatorError> {
    let weight_shape = kamerton_contracts::v1::TensorShape::new(&[output_width, input_width])
        .map_err(|_| OperatorError::ExtentOverflow)?;
    let mut weight_gradient = reserve_result(&weight_shape)?;
    let mut input_index = [0_u64; 2];
    let mut result_gradient_index = [0_u64; 2];
    for output_feature in 0..output_width {
        result_gradient_index[1] = output_feature;
        for input_feature in 0..input_width {
            input_index[1] = input_feature;
            let mut weight_gradient_sum = 0.0_f32;
            for batch_index in 0..batch_size {
                input_index[0] = batch_index;
                result_gradient_index[0] = batch_index;
                let result_gradient_value = load_at(result_gradient, &result_gradient_index)?;
                let input_value = load_at(input, &input_index)?;
                weight_gradient_sum += result_gradient_value * input_value;
            }
            weight_gradient.push(store(weight_gradient_sum)?);
        }
    }
    Ok(weight_gradient)
}

fn compute_bias_gradient<Element: KernelStorage>(
    result_gradient: &TensorView<'_, Element>,
    batch_size: u64,
    output_width: u64,
) -> Result<Vec<f32>, OperatorError> {
    let bias_shape = kamerton_contracts::v1::TensorShape::new(&[output_width])
        .map_err(|_| OperatorError::ExtentOverflow)?;
    let mut bias_gradient = reserve_result(&bias_shape)?;
    let mut result_gradient_index = [0_u64; 2];
    for output_feature in 0..output_width {
        result_gradient_index[1] = output_feature;
        let mut bias_gradient_sum = 0.0_f32;
        for batch_index in 0..batch_size {
            result_gradient_index[0] = batch_index;
            bias_gradient_sum += load_at(result_gradient, &result_gradient_index)?;
        }
        bias_gradient.push(store(bias_gradient_sum)?);
    }
    Ok(bias_gradient)
}

pub(in crate::kernels) fn require_shapes<Element: KernelStorage>(
    input: &TensorView<'_, Element>,
    weight: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
) -> Result<[u64; 3], OperatorError> {
    require_rank(input, 2)?;
    require_rank(weight, 2)?;
    require_rank(result_gradient, 2)?;
    let [batch_size, input_width] = input.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    let [output_width, weight_input_width] = weight.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    let [gradient_batch_size, gradient_output_width] = result_gradient.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    if batch_size != gradient_batch_size
        || input_width != weight_input_width
        || output_width != gradient_output_width
    {
        return Err(OperatorError::DimensionMismatch);
    }
    Ok([*batch_size, *input_width, *output_width])
}
