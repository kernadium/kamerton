//! Optimized row-owned RMS normalization; inverse statistics retain binary32 values.

use super::{ComputeProfile, EngineError, LogicalTensor};
use crate::kernels::{MatrixProductExecution, RowPartitionPlan, column_sums};

pub(super) struct ForwardNormalization {
    pub(super) normalized: LogicalTensor,
    pub(super) mean_square: Vec<f32>,
    pub(super) reciprocal: Vec<f32>,
}

pub(super) struct ForwardStatistics {
    paired: Vec<[f32; 2]>,
    mean_square: Vec<f32>,
    reciprocal: Vec<f32>,
}

impl ForwardStatistics {
    pub(super) fn new(rows: usize) -> Result<Self, EngineError> {
        Ok(Self {
            paired: super::logical_tensor::allocate_values(rows, [0.0; 2])?,
            mean_square: super::logical_tensor::allocate_values(rows, 0.0)?,
            reciprocal: super::logical_tensor::allocate_values(rows, 0.0)?,
        })
    }

    #[cfg(test)]
    pub(super) fn backing_stores(&self) -> [usize; 3] {
        [
            self.paired.as_ptr() as usize,
            self.mean_square.as_ptr() as usize,
            self.reciprocal.as_ptr() as usize,
        ]
    }
}

pub(super) fn forward(
    input: &LogicalTensor,
    scale: &LogicalTensor,
    epsilon: f64,
    profile: ComputeProfile,
    execution: MatrixProductExecution,
) -> Result<ForwardNormalization, EngineError> {
    let epsilon = require_forward(input, scale, epsilon)?;
    let (rows, columns) = input.shape();
    let mut statistics = ForwardStatistics::new(rows)?;
    evaluate_statistics(input, epsilon, execution.clone(), &mut statistics)?;
    let mut result = super::logical_tensor::allocate_values(rows * columns, 0.0)?;
    normalize_values(
        input,
        scale,
        &statistics.reciprocal,
        &execution,
        &mut result,
    )?;
    Ok(ForwardNormalization {
        normalized: LogicalTensor::store_with_execution(
            result, rows, columns, profile, false, &execution,
        )?,
        mean_square: statistics.mean_square,
        reciprocal: statistics.reciprocal,
    })
}

/// Reuses private storage; any numerical refusal leaves its public publication to the caller.
pub(super) fn forward_into(
    input: &LogicalTensor,
    scale: &LogicalTensor,
    epsilon: f64,
    execution: MatrixProductExecution,
    statistics: &mut ForwardStatistics,
    values: &mut [f32],
    normalized: &mut LogicalTensor,
) -> Result<(), EngineError> {
    let epsilon = require_forward(input, scale, epsilon)?;
    if values.len() != input.shape().0 * input.shape().1 {
        return Err(EngineError::Shape);
    }
    evaluate_statistics(input, epsilon, execution.clone(), statistics)?;
    normalize_values(input, scale, &statistics.reciprocal, &execution, values)?;
    normalized.store_values_with_execution(values, false, &execution)
}

fn require_forward(
    input: &LogicalTensor,
    scale: &LogicalTensor,
    epsilon: f64,
) -> Result<f32, EngineError> {
    let (_, columns) = input.shape();
    if scale.shape() != (1, columns) {
        return Err(EngineError::Shape);
    }
    let epsilon = epsilon as f32;
    if !epsilon.is_finite() {
        return Err(EngineError::NonFinite);
    }
    if epsilon <= 0.0 {
        return Err(crate::configuration::ConfigurationError::Semantic(
            "rms_epsilon must be finite and greater than zero",
        )
        .into());
    }
    Ok(epsilon)
}

fn evaluate_statistics(
    input: &LogicalTensor,
    epsilon: f32,
    execution: MatrixProductExecution,
    statistics: &mut ForwardStatistics,
) -> Result<(), EngineError> {
    let (rows, columns) = input.shape();
    if statistics.paired.len() != rows
        || statistics.mean_square.len() != rows
        || statistics.reciprocal.len() != rows
    {
        return Err(EngineError::Shape);
    }
    let plan = RowPartitionPlan::new(crate::kernels::RowPartitionValues {
        rows,
        columns: 1,
        workers: execution.workers,
        total_work: rows.checked_mul(columns).ok_or(EngineError::Shape)?,
        minimum_work: execution
            .minimum_work_per_worker
            .min(super::logical_tensor::ELEMENTWISE_MINIMUM_WORK_PER_WORKER),
        row_alignment: 1,
    })?;
    execution.for_each(plan, &mut statistics.paired, |partition, destinations| {
        for (local_row, destination) in destinations.iter_mut().enumerate() {
            let row = partition.first_row + local_row;
            let mut sum = 0.0_f32;
            for column in 0..columns {
                let value = input.load(row * columns + column);
                sum += value * value;
            }
            // GRAPH-001 RMSNorm: m = sum_j(x_j²)/D, r = 1/sqrt(m+epsilon).
            // NUMERICS-001: both statistics are stored once in binary32, not compute dtype.
            let mean_square = sum / columns as f32;
            *destination = [mean_square, 1.0 / (mean_square + epsilon).sqrt()];
        }
    })?;
    for (row, [mean, inverse]) in statistics.paired.iter().copied().enumerate() {
        // Finite inputs can overflow the square/sum. Refuse while producing the
        // retained statistics, before consuming them; do not rescan later.
        kamerton_dtypes::validate_binary32_finite(mean).map_err(|_| EngineError::NonFinite)?;
        kamerton_dtypes::validate_binary32_finite(inverse).map_err(|_| EngineError::NonFinite)?;
        statistics.mean_square[row] = mean;
        statistics.reciprocal[row] = inverse;
    }
    Ok(())
}

fn normalize_values(
    input: &LogicalTensor,
    scale: &LogicalTensor,
    reciprocal: &[f32],
    execution: &MatrixProductExecution,
    result: &mut [f32],
) -> Result<(), EngineError> {
    let (rows, columns) = input.shape();
    let rows_plan = super::logical_tensor::elementwise_row_plan(rows, columns, execution)?;
    execution.for_each(rows_plan, result, |partition, output| {
        for (local_row, destination) in output.chunks_mut(columns).enumerate() {
            let row = partition.first_row + local_row;
            for (column, value) in destination.iter_mut().enumerate() {
                *value = input.load(row * columns + column) * reciprocal[row] * scale.load(column);
            }
        }
    })?;
    Ok(())
}

pub(super) struct BackwardInputs<'input> {
    pub(super) input: &'input LogicalTensor,
    pub(super) scale: &'input LogicalTensor,
    pub(super) reciprocal: &'input [f32],
    pub(super) gradient: &'input LogicalTensor,
}

pub(super) struct BackwardNormalization {
    pub(super) input_gradient: LogicalTensor,
    pub(super) scale_gradient: Vec<f32>,
}

pub(super) fn backward(
    sources: BackwardInputs<'_>,
    profile: ComputeProfile,
    execution: MatrixProductExecution,
) -> Result<BackwardNormalization, EngineError> {
    let BackwardInputs {
        input,
        scale,
        reciprocal,
        gradient,
    } = sources;
    let (rows, columns) = input.shape();
    if scale.shape() != (1, columns)
        || gradient.shape() != input.shape()
        || reciprocal.len() != rows
    {
        return Err(EngineError::Shape);
    }
    let work = rows.checked_mul(columns).ok_or(EngineError::Shape)?;
    let mut result = vec![0.0_f32; work];
    let row_plan = super::logical_tensor::elementwise_row_plan(rows, columns, &execution)?;
    execution.for_each(row_plan, &mut result, |partition, destinations| {
        for (local_row, destination) in destinations.chunks_mut(columns).enumerate() {
            let row = partition.first_row + local_row;
            let mut weighted_sum = 0.0_f32;
            for column in 0..columns {
                weighted_sum += gradient.load(row * columns + column)
                    * scale.load(column)
                    * input.load(row * columns + column);
            }
            // dX_j = r*g_j*dY_j - X_j*r³*mean_k(dY_k*g_k*X_k).
            let inverse = reciprocal[row];
            let coupling = inverse * inverse * inverse * (weighted_sum / columns as f32);
            for (column, value) in destination.iter_mut().enumerate() {
                *value = inverse * scale.load(column) * gradient.load(row * columns + column)
                    - input.load(row * columns + column) * coupling;
            }
        }
    })?;
    // dGain_j = sum_rows(dY_j * X_j * r); master gradients remain binary32.
    let gain = column_sums(rows, columns, &execution, |row, column| {
        gradient.load(row * columns + column) * input.load(row * columns + column) * reciprocal[row]
    })?;
    // The complete backward owner checks all parameter gradients before update.
    Ok(BackwardNormalization {
        input_gradient: LogicalTensor::store_with_execution(
            result, rows, columns, profile, false, &execution,
        )?,
        scale_gradient: gain,
    })
}
