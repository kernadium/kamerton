//! Frozen manual sequential binary64 diagnostic reductions.

use super::{
    DiagnosticError, DiagnosticFieldDefinition, DiagnosticNumericMatrix, DiagnosticNumericSeries,
    DiagnosticRawNumbers, DiagnosticRawValue,
};

pub(crate) const ZERO_ABSOLUTE: f64 = 1.0e-8;
pub(crate) const NEAR_ZERO_ABSOLUTE: f64 = 1.0e-4;
pub(crate) const DEAD_ZERO_FRACTION: f64 = 0.99;
pub(crate) const HIGH_ERROR_CORRELATION: f64 = 0.5;
pub(crate) const SATURATED_OPEN_MEAN: f64 = 0.99;
pub(crate) const SATURATED_CLOSED_MEAN: f64 = 0.01;
pub(crate) const WEIGHT_RATIO_EPSILON: f64 = 1.0e-12;

pub(crate) fn column(
    matrix: &DiagnosticNumericMatrix,
    column_index: usize,
) -> Result<DiagnosticNumericSeries, DiagnosticError> {
    if column_index >= matrix.column_count() {
        return Err(DiagnosticError::SnapshotShapeMismatch("neuron signal"));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(matrix.row_count())
        .map_err(|_| DiagnosticError::AllocationFailed)?;
    for row_index in 0..matrix.row_count() {
        values.push(matrix.value(row_index, column_index)?);
    }
    DiagnosticNumericSeries::new(&values)
}

pub(crate) fn activation_statistics(
    field: &DiagnosticFieldDefinition,
    values: &DiagnosticNumericSeries,
) -> Result<DiagnosticRawNumbers, DiagnosticError> {
    let distribution = distribution(values);
    DiagnosticRawNumbers::new(
        field,
        &[
            DiagnosticRawValue::finite(distribution.mean)?,
            DiagnosticRawValue::finite(distribution.standard_deviation)?,
            DiagnosticRawValue::finite(distribution.minimum)?,
            DiagnosticRawValue::finite(distribution.maximum)?,
        ],
    )
}

pub(crate) fn gradient_statistics(
    field: &DiagnosticFieldDefinition,
    values: &DiagnosticNumericSeries,
) -> Result<DiagnosticRawNumbers, DiagnosticError> {
    let distribution = distribution(values);
    DiagnosticRawNumbers::new(
        field,
        &[
            DiagnosticRawValue::finite(distribution.mean)?,
            DiagnosticRawValue::finite(distribution.standard_deviation)?,
            DiagnosticRawValue::finite(distribution.square_sum.sqrt())?,
        ],
    )
}

pub(crate) fn root_mean_square(values: &DiagnosticNumericSeries) -> Result<f64, DiagnosticError> {
    Ok((sum_of_squares(values, 0, values.len())? / values.len() as f64).sqrt())
}

pub(crate) fn l2_norm(
    values: &DiagnosticNumericSeries,
    start: usize,
    count: usize,
) -> Result<f64, DiagnosticError> {
    Ok(sum_of_squares(values, start, count)?.sqrt())
}

pub(crate) fn absolute_mean(
    values: &DiagnosticNumericSeries,
    start: usize,
    count: usize,
) -> Result<f64, DiagnosticError> {
    let end = require_range(values, start, count)?;
    let mut absolute_sum = 0.0;
    for value_index in start..end {
        absolute_sum += values.value(value_index)?.abs();
    }
    Ok(absolute_sum / count as f64)
}

pub(crate) fn absolute_maximum(
    values: &DiagnosticNumericSeries,
    start: usize,
    count: usize,
) -> Result<f64, DiagnosticError> {
    let end = require_range(values, start, count)?;
    let mut maximum = 0.0_f64;
    for value_index in start..end {
        maximum = maximum.max(values.value(value_index)?.abs());
    }
    Ok(maximum)
}

pub(crate) fn error_correlation(
    activation: &DiagnosticNumericSeries,
    per_sample_loss: &DiagnosticNumericSeries,
) -> Result<f64, DiagnosticError> {
    if activation.len() != per_sample_loss.len() {
        return Err(DiagnosticError::SnapshotShapeMismatch("paired series"));
    }
    let activation_mean = mean(activation);
    let loss_mean = mean(per_sample_loss);
    let mut activation_square_sum = 0.0;
    let mut loss_centered_square_sum = 0.0;
    let mut covariance = 0.0;
    for value_index in 0..activation.len() {
        let activation_value = activation.value(value_index)?;
        let centered_loss = per_sample_loss.value(value_index)? - loss_mean;
        activation_square_sum += activation_value * activation_value;
        loss_centered_square_sum += centered_loss * centered_loss;
        covariance += (activation_value - activation_mean) * centered_loss;
    }
    let count = activation.len() as f64;
    let activation_deviation = ((activation_square_sum / count)
        - (activation_mean * activation_mean))
        .max(0.0)
        .sqrt();
    let loss_deviation = (loss_centered_square_sum / count).sqrt();
    covariance /= count;
    let denominator = activation_deviation * loss_deviation;
    Ok(if denominator == 0.0 {
        0.0
    } else {
        (covariance / denominator).abs()
    })
}

pub(crate) fn gate_rates(values: &DiagnosticNumericSeries) -> Result<(f64, f64), DiagnosticError> {
    let mut open_count = 0_u64;
    let mut sigmoid_sum = 0.0;
    for value_index in 0..values.len() {
        let value = values.value(value_index)?;
        open_count += u64::from(value > 0.0);
        sigmoid_sum += sigmoid(value);
    }
    let count = values.len() as f64;
    Ok((open_count as f64 / count, sigmoid_sum / count))
}

pub(crate) fn mean_absolute(values: &DiagnosticNumericSeries) -> Result<f64, DiagnosticError> {
    absolute_mean(values, 0, values.len())
}

pub(crate) fn strict_absolute_fraction(
    values: &DiagnosticNumericSeries,
    threshold: f64,
) -> Result<f64, DiagnosticError> {
    let mut selected_count = 0_u64;
    for value_index in 0..values.len() {
        selected_count += u64::from(values.value(value_index)?.abs() < threshold);
    }
    Ok(selected_count as f64 / values.len() as f64)
}

pub(crate) fn sum_of_squares(
    values: &DiagnosticNumericSeries,
    start: usize,
    count: usize,
) -> Result<f64, DiagnosticError> {
    let end = require_range(values, start, count)?;
    let mut square_sum = 0.0;
    for value_index in start..end {
        let value = values.value(value_index)?;
        square_sum += value * value;
    }
    Ok(square_sum)
}

struct Distribution {
    mean: f64,
    standard_deviation: f64,
    square_sum: f64,
    minimum: f64,
    maximum: f64,
}

fn distribution(values: &DiagnosticNumericSeries) -> Distribution {
    let mut sum = 0.0;
    let mut square_sum = 0.0;
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    for value in values.values() {
        sum += *value;
        square_sum += *value * *value;
        minimum = minimum.min(*value);
        maximum = maximum.max(*value);
    }
    let count = values.len() as f64;
    let mean = sum / count;
    let variance = ((square_sum / count) - (mean * mean)).max(0.0);
    Distribution {
        mean,
        standard_deviation: variance.sqrt(),
        square_sum,
        minimum,
        maximum,
    }
}

fn mean(values: &DiagnosticNumericSeries) -> f64 {
    let mut sum = 0.0;
    for value in values.values() {
        sum += *value;
    }
    sum / values.len() as f64
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

fn require_range(
    values: &DiagnosticNumericSeries,
    start: usize,
    count: usize,
) -> Result<usize, DiagnosticError> {
    let end = start
        .checked_add(count)
        .ok_or(DiagnosticError::SnapshotShapeMismatch("reduction range"))?;
    if count == 0 || end > values.len() {
        return Err(DiagnosticError::SnapshotShapeMismatch("reduction range"));
    }
    Ok(end)
}
