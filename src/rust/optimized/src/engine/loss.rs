//! Merged loss-target admission and binary32 mean-loss/reverse seed construction.

use super::{ComputeProfile, EngineError, LogicalTensor};
use crate::kernels::MatrixProductExecution;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

#[cfg(test)]
mod when_native_statistics_are_retained_tests;

/// The two configured GRAPH-001 loss targets.
#[derive(Clone, Copy)]
pub enum Target<'values> {
    /// Dense binary32 values; each is converted to the declared compute representation.
    MeanSquaredError(&'values [f32]),
    /// One exact unsigned class index per sample.
    SoftmaxCrossEntropy(&'values [u32]),
}

pub(super) fn require_configured_target(
    configuration: &kamerton_configuration::AdmittedConfiguration,
    target: Target<'_>,
) -> Result<(), EngineError> {
    use kamerton_configuration::LossIdentity;
    let identity = configuration
        .workload_configuration()
        .and_then(|workload| workload.loss_identity())
        .ok_or(EngineError::Target)?;
    if matches!(
        (identity, target),
        (LossIdentity::MeanSquaredError, Target::MeanSquaredError(_))
            | (
                LossIdentity::SoftmaxCrossEntropy,
                Target::SoftmaxCrossEntropy(_)
            )
    ) {
        Ok(())
    } else {
        Err(EngineError::Target)
    }
}

pub(super) fn evaluate(
    output: &LogicalTensor,
    target: Target<'_>,
    profile: ComputeProfile,
    execution: &MatrixProductExecution,
) -> Result<(f32, LogicalTensor), EngineError> {
    match target {
        Target::MeanSquaredError(values) => mse(output, values, profile, execution),
        Target::SoftmaxCrossEntropy(labels) => cross_entropy(output, labels, profile, execution),
    }
}

fn allocate_atomic_u32s(count: usize) -> Result<Vec<AtomicU32>, EngineError> {
    count
        .checked_mul(size_of::<AtomicU32>())
        .ok_or(EngineError::Shape)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| EngineError::Allocation)?;
    values.resize_with(count, || AtomicU32::new(0));
    Ok(values)
}

fn mse(
    output: &LogicalTensor,
    target: &[f32],
    profile: ComputeProfile,
    execution: &MatrixProductExecution,
) -> Result<(f32, LogicalTensor), EngineError> {
    let (rows, columns) = output.shape();
    let total = rows.checked_mul(columns).ok_or(EngineError::Shape)?;
    if target.len() != total {
        return Err(EngineError::Target);
    }
    let target =
        LogicalTensor::store_slice_with_execution(target, rows, columns, profile, execution)?;
    let count = total as f32;
    let mut gradient = super::logical_tensor::allocate_values(total, 0.0_f32)?;
    let mut loss = 0.0_f32;
    for (index, grad_slot) in gradient.iter_mut().enumerate() {
        // GRAPH-001: mean loss = sum((prediction-target)^2)/count;
        // its reverse seed is 2*(prediction-target)/count before the compute store.
        let difference = output.load(index) - target.load(index);
        loss += difference * difference;
        *grad_slot = 2.0 * difference / count;
    }
    finish(loss / count, gradient, rows, columns, profile, execution)
}

fn cross_entropy(
    output: &LogicalTensor,
    labels: &[u32],
    profile: ComputeProfile,
    execution: &MatrixProductExecution,
) -> Result<(f32, LogicalTensor), EngineError> {
    let (rows, columns) = output.shape();
    if labels.len() != rows || labels.iter().any(|label| *label as u64 >= columns as u64) {
        return Err(EngineError::Target);
    }
    let total = rows.checked_mul(columns).ok_or(EngineError::Shape)?;
    let plan = super::logical_tensor::elementwise_row_plan(rows, columns, execution)?;
    let mut gradient = super::logical_tensor::allocate_values(total, 0.0_f32)?;
    let loss = if plan.partition_count() <= 1 {
        let mut softmax_probability = super::logical_tensor::allocate_values(columns, 0.0_f32)?;
        let mut sum = 0.0_f32;
        for (row, grad_row) in gradient.chunks_mut(columns).enumerate() {
            sum += evaluate_cross_entropy_row(
                output,
                row,
                labels[row] as usize,
                rows,
                &mut softmax_probability,
                grad_row,
            );
        }
        sum
    } else {
        let row_losses = allocate_atomic_u32s(rows)?;
        let allocation_failed = AtomicBool::new(false);
        execution.for_each(plan, &mut gradient, |partition, grad_slice| {
            let Ok(mut softmax_probability) =
                super::logical_tensor::allocate_values(columns, 0.0_f32)
            else {
                allocation_failed.store(true, Ordering::Relaxed);
                return;
            };
            for (local_row, grad_row) in grad_slice.chunks_mut(columns).enumerate() {
                let row = partition.first_row + local_row;
                let row_loss = evaluate_cross_entropy_row(
                    output,
                    row,
                    labels[row] as usize,
                    rows,
                    &mut softmax_probability,
                    grad_row,
                );
                row_losses[row].store(row_loss.to_bits(), Ordering::Relaxed);
            }
        })?;
        if allocation_failed.load(Ordering::Relaxed) {
            return Err(EngineError::Allocation);
        }
        let mut sum = 0.0_f32;
        for bits in &row_losses {
            sum += f32::from_bits(bits.load(Ordering::Relaxed));
        }
        sum
    };
    finish(
        loss / rows as f32,
        gradient,
        rows,
        columns,
        profile,
        execution,
    )
}

fn evaluate_cross_entropy_row(
    output: &LogicalTensor,
    row: usize,
    label: usize,
    rows: usize,
    softmax_probability: &mut [f32],
    grad_row: &mut [f32],
) -> f32 {
    let (_, columns) = output.shape();
    let (maximum, non_maximum_sum) = softmax_row(output, row, softmax_probability);
    // GRAPH-001: stable loss = ln(1 + sum_{j != argmax} exp(logit_j - maximum)) + (maximum - selected_logit).
    // Computing ln_1p on the non-maximum sum in binary32 avoids cancellation against 1.0.
    let row_loss = non_maximum_sum.ln_1p() + (maximum - output.load(row * columns + label));
    for (column, (grad_slot, probability)) in grad_row
        .iter_mut()
        .zip(softmax_probability.iter())
        .enumerate()
    {
        let indicator = if column == label { 1.0_f32 } else { 0.0_f32 };
        // NUMERICS-001: reverse reads the stored fp32 statistic, not a BF16 narrowing.
        // GRAPH-001: logits_gradient=(softmax_probability-one_hot(label))/batch_size.
        *grad_slot = (*probability - indicator) / rows as f32;
    }
    row_loss
}

fn softmax_row(output: &LogicalTensor, row: usize, probability: &mut [f32]) -> (f32, f32) {
    let (_, columns) = output.shape();
    let mut maximum = f32::NEG_INFINITY;
    let mut maximum_index = 0_usize;
    for column in 0..columns {
        let logit = output.load(row * columns + column);
        if logit > maximum {
            maximum = logit;
            maximum_index = column;
        }
    }
    // Denominator summation order separates the first maximum term (exact 1.0) from
    // non_maximum_sum so binary32 ln_1p preserves sub-ULP mass; total = 1.0 + non_maximum_sum.
    let mut non_maximum_sum = 0.0_f32;
    for (column, value) in probability.iter_mut().enumerate() {
        if column == maximum_index {
            *value = 1.0_f32;
        } else {
            let shifted = (output.load(row * columns + column) - maximum).exp();
            *value = shifted;
            non_maximum_sum += shifted;
        }
    }
    let total = 1.0_f32 + non_maximum_sum;
    // NUMERICS-001 native_statistics: p=exp(logit-maximum)/sum(exp(logit-maximum))
    // stores once in this fp32 slice; there is no compute-dtype store inside the operator.
    for value in probability {
        *value /= total;
    }
    (maximum, non_maximum_sum)
}

fn finish(
    loss: f32,
    gradient: Vec<f32>,
    rows: usize,
    columns: usize,
    profile: ComputeProfile,
    execution: &MatrixProductExecution,
) -> Result<(f32, LogicalTensor), EngineError> {
    if !loss.is_finite() {
        return Err(EngineError::NonFinite);
    }
    Ok((
        loss,
        LogicalTensor::store_with_execution(gradient, rows, columns, profile, false, execution)?,
    ))
}
