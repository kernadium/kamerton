//! Bias-bearing GRAPH-001 output-head forward projection.

use crate::data_type::{Tensor, TensorView};

use super::super::matrix_multiplication::{checked_result_storage, dot_product};
use super::super::tensor_mechanics::{
    index_2d, load_at, require_profile, require_rank, reserve_result, store,
};
use super::super::{
    ActivationCacheInvocation, ActivationCachePort, EducationalExecutionProfile, KernelStorage,
    OperatorError,
};

/// One complete affine result and its fixed direct-execution observation.
#[derive(Clone, Debug)]
pub struct DenseForwardResult<Element: KernelStorage> {
    result: Tensor<Element>,
}

impl<Element: KernelStorage> DenseForwardResult<Element> {
    pub(crate) const fn restore(result: Tensor<Element>) -> Self {
        Self { result }
    }

    pub(crate) fn into_result(self) -> Tensor<Element> {
        self.result
    }

    /// Returns the fresh canonical row-major affine result.
    #[must_use]
    pub const fn result(&self) -> &Tensor<Element> {
        &self.result
    }

    /// Returns the number of materialization records emitted by the direct route.
    #[must_use]
    pub const fn materialization_record_count(&self) -> usize {
        0
    }
}

/// Computes a row-broadcast affine output using `[output,input]` weight orientation.
///
/// GRAPH-001 keeps the dot product internal. The native binary32 accumulator
/// receives the output bias before the sole resolved compute-mode store.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing a result if ranks, coupled dimensions, profile,
/// tensor addressing, finite-value validation, result extent, final store, or authenticated
/// cache recording is unsupported.
pub fn dense_forward<Element: KernelStorage, Cache: ActivationCachePort>(
    input: &TensorView<'_, Element>,
    weight: &TensorView<'_, Element>,
    bias: &TensorView<'_, Element>,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<DenseForwardResult<Element>, OperatorError> {
    let result = dense_forward_raw(input, weight, bias, execution_profile)?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.record_dense(generation_id, batch_identity, invocation_identity, input)?;
    Ok(result)
}

pub(crate) fn dense_forward_raw<Element: KernelStorage>(
    input: &TensorView<'_, Element>,
    weight: &TensorView<'_, Element>,
    bias: &TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<DenseForwardResult<Element>, OperatorError> {
    let [batch_size, output_width] = require_shapes(input, weight, bias)?;
    require_profile::<Element>(execution_profile)?;

    let transposed_weight = weight
        .transpose_rank_two()
        .map_err(|_| OperatorError::UnsupportedViewOrDType)?;
    let (result_shape, _) = checked_result_storage(batch_size, output_width)?;
    let mut result = reserve_result(&result_shape)?;
    let mut output_bias_index = [0_u64; 1];
    for batch_index in 0..batch_size {
        for output_feature in 0..output_width {
            output_bias_index[0] = output_feature;
            let projection_value = dot_product(
                input,
                &transposed_weight,
                batch_index,
                output_feature,
                input.shape().dimensions()[1],
            )?;
            let output_bias_value = load_at(bias, &output_bias_index)?;
            let destination_index = index_2d(batch_index, output_feature, output_width)?;
            debug_assert_eq!(destination_index, result.len());
            result.push(store(projection_value + output_bias_value)?);
        }
    }

    Ok(DenseForwardResult {
        result: Tensor::new(result, result_shape).map_err(|_| OperatorError::ExtentOverflow)?,
    })
}

fn require_shapes<Element: KernelStorage>(
    input: &TensorView<'_, Element>,
    weight: &TensorView<'_, Element>,
    bias: &TensorView<'_, Element>,
) -> Result<[u64; 2], OperatorError> {
    require_rank(input, 2)?;
    require_rank(weight, 2)?;
    require_rank(bias, 1)?;
    let [batch_size, input_width] = input.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    let [output_width, weight_input_width] = weight.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    let [bias_width] = bias.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    if input_width != weight_input_width || output_width != bias_width {
        return Err(OperatorError::DimensionMismatch);
    }
    Ok([*batch_size, *output_width])
}
