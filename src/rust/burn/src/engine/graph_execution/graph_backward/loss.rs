//! Configuration-selected wide loss on rust_burn's retained bfloat16 prediction tape.

use burn::tensor::{Bool, DType, Device, FloatDType, Int, Tensor, TensorData};
use kamerton_configuration::LossIdentity;

use super::super::graph_forward::graph::GraphDimensions;
use super::super::graph_forward::retained::RetainedGraph;
use super::{BurnGraphBackwardError, BurnGraphTarget};
use crate::BurnGraphError;

#[cfg(test)]
#[path = "loss/when_loss_tracking_is_disabled_tests.rs"]
mod when_loss_tracking_is_disabled_tests;

fn upload_class_indices(class_index: &[u32], batch_size: usize, device: &Device) -> Tensor<1, Int> {
    #[cfg(test)]
    crate::transfer_observation::host_upload();
    let values: Vec<i64> = class_index.iter().copied().map(i64::from).collect();
    Tensor::from_data(TensorData::new(values, [batch_size]), (device, DType::I64))
}

pub(super) fn validate_class_indices(
    class_index: &[u32],
    output_width: u64,
) -> Result<(), BurnGraphError> {
    if let Some((batch_index, class_index)) = class_index
        .iter()
        .copied()
        .enumerate()
        .find(|(_batch_index, class_index)| u64::from(*class_index) >= output_width)
    {
        return Err(BurnGraphError::ClassIndexOutOfRange {
            batch_index,
            class_index,
            output_width,
        });
    }
    Ok(())
}

pub(super) struct LossGraph {
    pub(super) loss: Tensor<1>,
    pub(super) identity: &'static str,
}

// Computes fp32 log-probabilities without binary32 ln(1 + small) cancellation while
// preserving the exact softmax derivative d(log_sum_exp)/dz = softmax(z) through autodiff.
fn log_probability(prediction: Tensor<2>) -> Tensor<2> {
    let [batch_size, output_width] = prediction.dims();
    let device = prediction.device();
    let row_maximum = prediction.clone().detach().max_dim(1);
    let shifted = prediction - row_maximum;
    // Subtract 1.0 solely at the first maximum column: its forward value exp(0) - 1 = 0.0
    // drops the leading 1.0 out of the binary32 sum while keeping d(exp(z - m) - 1)/dz = 1.0.
    let first_maximum_index = shifted.clone().detach().argmax(1);
    let column_indices = Tensor::<1, Int>::arange(0..output_width as i64, &device)
        .unsqueeze_dim::<2>(0)
        .repeat_dim(0, batch_size);
    let is_first_maximum = column_indices.equal(first_maximum_index);
    let first_maximum_offset =
        Tensor::<2>::zeros([batch_size, output_width], (&device, DType::F32))
            .mask_fill(is_first_maximum, 1.0);
    let non_maximum_sum = shifted.clone().exp().sub(first_maximum_offset).sum_dim(1);
    let log_denominator = compensated_log1p_nonnegative(non_maximum_sum);
    shifted.sub(log_denominator)
}

fn compensated_log1p_nonnegative(non_maximum_sum: Tensor<2>) -> Tensor<2> {
    // For s in [0, 0.5), u = fl(1 + s) lies in [1, 1.5], so (u - 1) is exact by Sterbenz's
    // lemma and residual = s - (u - 1) recovers the lost low bits: ln(1 + s) = ln(u) + residual/u.
    // Keeping u detached yields exact autodiff derivative d/ds = 1 / u = 1 / fl(1 + s).
    // For s >= 0.5, (1 + s).ln() has no cancellation and exact derivative 1 / (1 + s).
    let is_large = non_maximum_sum.clone().detach().greater_equal_elem(0.5);
    let small_sum = non_maximum_sum.clone().mask_fill(is_large.clone(), 0.0);
    let rounded_one_plus_small = small_sum.clone().detach().add_scalar(1.0);
    let rounded_excess = rounded_one_plus_small.clone().sub_scalar(1.0);
    let small_log1p = rounded_one_plus_small
        .clone()
        .log()
        .add(small_sum.sub(rounded_excess).div(rounded_one_plus_small));
    let large_sum = non_maximum_sum.mask_fill(is_large.clone().bool_not(), 1.0);
    let large_log1p = large_sum.add_scalar(1.0).log();
    small_log1p.mask_where(is_large, large_log1p)
}

pub(super) fn build(
    graph: &RetainedGraph,
    target: &BurnGraphTarget<'_>,
    dimensions: GraphDimensions,
) -> Result<LossGraph, BurnGraphBackwardError> {
    build_prediction(graph.prediction(), target, dimensions)
}

pub(super) fn build_prediction(
    prediction: &Tensor<2>,
    target: &BurnGraphTarget<'_>,
    dimensions: GraphDimensions,
) -> Result<LossGraph, BurnGraphBackwardError> {
    let storage_dtype = if prediction.dtype() == DType::BF16 {
        FloatDType::BF16
    } else {
        FloatDType::F32
    };
    let prediction = prediction.clone().cast(FloatDType::F32);
    let device = prediction.device();
    let (loss, identity) = match target {
        BurnGraphTarget::MeanSquaredError { values, .. } => {
            #[cfg(test)]
            crate::transfer_observation::host_upload();
            // Target uses the selected model store once before the wide loss interior.
            let target = Tensor::<2>::from_data(
                TensorData::new(
                    values.to_vec(),
                    [dimensions.batch_size, dimensions.output_width],
                ),
                (&device, DType::F32),
            )
            .cast(storage_dtype)
            .cast(FloatDType::F32);
            (
                (prediction - target).square().mean(),
                "mean_squared_error_loss",
            )
        }
        BurnGraphTarget::SoftmaxCrossEntropy { class_index, .. } => {
            // Probability stays fp32 through the compensated log-probability graph, selected-class
            // gathering, and batch mean. Backward crosses the prediction cast only once, so its
            // terminal gradient is stored once to bfloat16.
            let class_index = upload_class_indices(class_index, dimensions.batch_size, &device)
                .reshape([dimensions.batch_size, 1]);
            (
                log_probability(prediction)
                    .gather(1, class_index)
                    .mean()
                    .neg(),
                "softmax_cross_entropy_loss",
            )
        }
    };
    if loss.dtype() != DType::F32 {
        return Err(BurnGraphBackwardError::GradientDataTypeMismatch {
            identity: identity.to_owned(),
            observed: format!("{:?}", loss.dtype()),
            expected: "fp32",
        });
    }
    Ok(LossGraph { loss, identity })
}

/// Decides on the device whether the loss and the statistics of every row are finite.
///
/// The rows need a decision of their own: a row that the normalizations turned into zeros gives an
/// ordinary loss.
pub(super) fn pass_is_finite(
    loss: &Tensor<1>,
    finite_rows: Option<&Tensor<2, Bool>>,
) -> Tensor<1, Bool> {
    let finite_loss = loss.clone().without_autodiff().is_finite();
    match finite_rows {
        Some(rows) => {
            // CubeCL reduces one axis at a time, so the rows are reduced as a vector.
            let row_count = rows.dims()[0];
            finite_loss.bool_and(rows.clone().reshape([row_count]).all())
        }
        None => finite_loss,
    }
}

pub(super) const fn configured_identity(target: &BurnGraphTarget<'_>) -> LossIdentity {
    match target {
        BurnGraphTarget::MeanSquaredError { .. } => LossIdentity::MeanSquaredError,
        BurnGraphTarget::SoftmaxCrossEntropy { .. } => LossIdentity::SoftmaxCrossEntropy,
    }
}
