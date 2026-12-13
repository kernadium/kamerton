//! Bias-free GRAPH-001 matrix reverse evaluation.

use crate::data_type::{Tensor, TensorView};

use super::super::dense::dense_backward::{
    compute_input_gradient, compute_weight_gradient, require_shapes,
};
use super::super::tensor_mechanics::require_profile;
use super::super::{EducationalExecutionProfile, KernelStorage, OperatorError};

/// Fresh compute-mode input and binary32 weight gradients for a bias-free projection.
pub(crate) struct MatrixBackwardResult<Element: KernelStorage> {
    input_gradient: Tensor<Element>,
    weight_gradient: Tensor<f32>,
}

impl<Element: KernelStorage> MatrixBackwardResult<Element> {
    pub(crate) fn into_parts(self) -> (Tensor<Element>, Tensor<f32>) {
        (self.input_gradient, self.weight_gradient)
    }
}

/// Evaluates the reverse of one bias-free projection through the dense reverse helpers.
///
/// GRAPH-001: input_gradient = result_gradient*weight and
/// weight_gradient = result_gradient^T*input, the dense reverse without its bias reduction. Each
/// sum accumulates in binary32 in ascending output-feature or batch order; the input gradient
/// stores once in the resolved compute representation and the weight gradient stays binary32.
pub(crate) fn matrix_backward<Element: KernelStorage>(
    input: &TensorView<'_, Element>,
    weight: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<MatrixBackwardResult<Element>, OperatorError> {
    let [batch_size, input_width, output_width] = require_shapes(input, weight, result_gradient)?;
    require_profile::<Element>(execution_profile)?;
    let input_gradient_values = compute_input_gradient(
        weight,
        result_gradient,
        batch_size,
        input_width,
        output_width,
    )?;
    let weight_gradient_values = compute_weight_gradient(
        input,
        result_gradient,
        batch_size,
        input_width,
        output_width,
    )?;
    let input_gradient = Tensor::new(input_gradient_values, input.shape().clone())
        .map_err(|_| OperatorError::ExtentOverflow)?;
    let weight_gradient = Tensor::new(weight_gradient_values, weight.shape().clone())
        .map_err(|_| OperatorError::ExtentOverflow)?;
    Ok(MatrixBackwardResult {
        input_gradient,
        weight_gradient,
    })
}
