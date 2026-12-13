//! Configuration-selected graph loss and target admission.

use crate::configuration::{LossIdentity, ModelConfiguration, WorkloadConfiguration};
use crate::data_type::{Tensor, TensorView};
use crate::kernels::{
    KernelStorage, OperatorError, mean_squared_error_backward_raw, mean_squared_error_forward_raw,
    softmax_cross_entropy_backward_raw, softmax_cross_entropy_forward_raw,
};
use kamerton_contracts::v1::TensorShape;

use super::graph_forward::view;
use super::graph_state::ForwardState;

/// One configuration-typed graph target over immutable caller-owned storage.
#[derive(Clone, Debug)]
pub enum GraphTarget<'storage> {
    /// A rank-two fp32 target for all-element mean squared error.
    MeanSquaredError(TensorView<'storage, f32>),
    /// A rank-one unsigned class index for softmax cross entropy.
    SoftmaxCrossEntropy(TensorView<'storage, u32>),
}

pub(crate) fn validate_target(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    target: &GraphTarget<'_>,
) -> Result<(), OperatorError> {
    match (workload.loss_identity(), target) {
        (Some(LossIdentity::MeanSquaredError), GraphTarget::MeanSquaredError(target)) => {
            validate_mse_target(model, workload, target)
        }
        (
            Some(LossIdentity::SoftmaxCrossEntropy),
            GraphTarget::SoftmaxCrossEntropy(class_index),
        ) => validate_class_target(model, workload, class_index),
        _ => Err(OperatorError::UnsupportedViewOrDType),
    }
}

pub(in crate::engine) fn loss_backward<Element: KernelStorage>(
    model: ModelConfiguration,
    state: &ForwardState<Element>,
    target: &GraphTarget<'_>,
) -> Result<(Tensor<f32>, Tensor<Element>), OperatorError> {
    validate_target(model, state.workload, target)?;
    let output = state.output_view()?;
    let loss_gradient = Tensor::new(
        vec![1.0_f32],
        TensorShape::new(&[]).map_err(|_| OperatorError::ExtentOverflow)?,
    )
    .map_err(|_| OperatorError::ExtentOverflow)?;
    let loss_gradient_view = view(&loss_gradient)?;
    match target {
        GraphTarget::MeanSquaredError(target) => {
            let compute_target = convert_mse_target::<Element>(target)?;
            let compute_target_view = view(&compute_target)?;
            let loss =
                mean_squared_error_forward_raw(&output, &compute_target_view, state.profile)?;
            let output_gradient = mean_squared_error_backward_raw(
                &output,
                &compute_target_view,
                &loss_gradient_view,
                state.profile,
            )?;
            Ok((loss, output_gradient))
        }
        GraphTarget::SoftmaxCrossEntropy(class_index) => {
            let forward = softmax_cross_entropy_forward_raw(&output, class_index, state.profile)?;
            let (loss, probability) = forward.into_parts();
            let output_gradient = softmax_cross_entropy_backward_raw(
                &view(&probability)?,
                class_index,
                &loss_gradient_view,
                state.profile,
            )?;
            Ok((loss, output_gradient))
        }
    }
}

pub(in crate::engine) fn loss_forward<Element: KernelStorage>(
    output: &TensorView<'_, Element>,
    target: &GraphTarget<'_>,
    profile: crate::kernels::EducationalExecutionProfile,
) -> Result<Tensor<f32>, OperatorError> {
    match target {
        GraphTarget::MeanSquaredError(target) => {
            let target = convert_mse_target::<Element>(target)?;
            mean_squared_error_forward_raw(output, &view(&target)?, profile)
        }
        GraphTarget::SoftmaxCrossEntropy(target) => {
            Ok(softmax_cross_entropy_forward_raw(output, target, profile)?
                .into_parts()
                .0)
        }
    }
}

fn validate_mse_target(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    target: &TensorView<'_, f32>,
) -> Result<(), OperatorError> {
    let [batch_size, output_width] = target.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    if *batch_size != workload.batch_size() as u64 || *output_width != model.output_width() as u64 {
        return Err(OperatorError::ShapeMismatch);
    }
    for row in 0..*batch_size {
        for column in 0..*output_width {
            let value = target
                .value_at(&[row, column])
                .map_err(|_| OperatorError::UnsupportedViewOrDType)?;
            if !value.is_finite() {
                return Err(OperatorError::NonFiniteValue);
            }
        }
    }
    Ok(())
}

fn validate_class_target(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    class_index: &TensorView<'_, u32>,
) -> Result<(), OperatorError> {
    let [batch_size] = class_index.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    if *batch_size != workload.batch_size() as u64 {
        return Err(OperatorError::DimensionMismatch);
    }
    for row in 0..*batch_size {
        let selected = class_index
            .value_at(&[row])
            .map_err(|_| OperatorError::UnsupportedViewOrDType)?;
        if u64::from(*selected) >= model.output_width() as u64 {
            return Err(OperatorError::ClassIndexOutOfRange);
        }
    }
    Ok(())
}

fn convert_mse_target<Element: KernelStorage>(
    target: &TensorView<'_, f32>,
) -> Result<Tensor<Element>, OperatorError> {
    let [batch_size, output_width] = target.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    let count = usize::try_from(target.shape().element_count())
        .map_err(|_| OperatorError::ExtentOverflow)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| OperatorError::ExtentOverflow)?;
    for row in 0..*batch_size {
        for column in 0..*output_width {
            let source = target
                .value_at(&[row, column])
                .map_err(|_| OperatorError::UnsupportedViewOrDType)?;
            values.push(Element::store(*source).map_err(|_| OperatorError::NonFiniteValue)?);
        }
    }
    Tensor::new(values, target.shape().clone()).map_err(|_| OperatorError::ExtentOverflow)
}

pub(in crate::engine) fn diagnostic_per_sample_losses<Element: KernelStorage>(
    state: &ForwardState<Element>,
    target: &GraphTarget<'_>,
) -> Result<Vec<f32>, OperatorError> {
    // Diagnostic-only scheduling of the exact existing production loss primitive for each row.
    // The ordinary full-batch reduction and reverse arithmetic remain untouched.
    let output = state.output_view()?;
    let batch_size = state.workload.batch_size() as u64;
    let mut losses = Vec::new();
    losses
        .try_reserve_exact(batch_size as usize)
        .map_err(|_| OperatorError::ExtentOverflow)?;
    match target {
        GraphTarget::MeanSquaredError(target) => {
            let target = convert_mse_target::<Element>(target)?;
            let target_view = view(&target)?;
            for row in 0..batch_size {
                let output = copy_row(&output, row)?;
                let target = copy_row(&target_view, row)?;
                let loss = mean_squared_error_forward_raw(
                    &view(&output)?,
                    &view(&target)?,
                    state.profile,
                )?;
                losses.push(loss.values()[0]);
            }
        }
        GraphTarget::SoftmaxCrossEntropy(target) => {
            for row in 0..batch_size {
                let output = copy_row(&output, row)?;
                let class_index = *target
                    .value_at(&[row])
                    .map_err(|_| OperatorError::UnsupportedViewOrDType)?;
                let class = Tensor::new(
                    vec![class_index],
                    TensorShape::new(&[1]).map_err(|_| OperatorError::ExtentOverflow)?,
                )
                .map_err(|_| OperatorError::ExtentOverflow)?;
                let loss = softmax_cross_entropy_forward_raw(
                    &view(&output)?,
                    &view(&class)?,
                    state.profile,
                )?;
                losses.push(loss.loss().values()[0]);
            }
        }
    }
    Ok(losses)
}

fn copy_row<Element: KernelStorage>(
    tensor: &TensorView<'_, Element>,
    row: u64,
) -> Result<Tensor<Element>, OperatorError> {
    let [_, width] = tensor.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    let mut values = Vec::new();
    values
        .try_reserve_exact(*width as usize)
        .map_err(|_| OperatorError::ExtentOverflow)?;
    for column in 0..*width {
        values.push(
            *tensor
                .value_at(&[row, column])
                .map_err(|_| OperatorError::UnsupportedViewOrDType)?,
        );
    }
    Tensor::new(
        values,
        TensorShape::new(&[1, *width]).map_err(|_| OperatorError::ExtentOverflow)?,
    )
    .map_err(|_| OperatorError::ExtentOverflow)
}
