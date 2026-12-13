"""Python-family diagnostic reductions over immutable binary64 snapshots."""

from __future__ import annotations

import math
from typing import Final

from .contracts import DiagnosticFieldDefinition, DiagnosticRawNumbers, DiagnosticRawValue
from .errors import DiagnosticError
from .snapshots import DiagnosticNumericMatrix, DiagnosticNumericSeries

# Contract: retained raw-diagnostic field policy (not a numerical acceptance
# tolerance). Changing these thresholds changes zero/dead/error/saturation flags.
ZERO_ABSOLUTE: Final = 1.0e-8
NEAR_ZERO_ABSOLUTE: Final = 1.0e-4
DEAD_ZERO_FRACTION: Final = 0.99
HIGH_ERROR_CORRELATION: Final = 0.5
SATURATED_OPEN_MEAN: Final = 0.99
SATURATED_CLOSED_MEAN: Final = 0.01
# Contract: retained update-to-weight diagnostic denominator floor; changing it
# changes reported ratios near zero, never engine arithmetic or judge limits.
WEIGHT_RATIO_EPSILON: Final = 1.0e-12


def column(matrix: DiagnosticNumericMatrix, column_index: int) -> DiagnosticNumericSeries:
    """Extract one logical column without changing observation order."""

    if type(matrix) is not DiagnosticNumericMatrix or not 0 <= column_index < matrix.column_count:
        raise DiagnosticError("diagnostic neuron is outside its signal matrix")
    return DiagnosticNumericSeries(
        tuple(matrix.at(row, column_index) for row in range(matrix.row_count))
    )


def root_mean_square(values: DiagnosticNumericSeries) -> float:
    """Return the population root-mean-square in snapshot traversal order."""

    _require_range(values, 0, len(values))
    return ordered_root_mean_square(values.values)


def sum_of_squares(values: DiagnosticNumericSeries, start: int, count: int) -> float:
    """Apply family series admission before the single ordered numerical body."""

    _require_range(values, start, count)
    return ordered_sum_of_squares(values.values, start, count)


def l2_norm(values: DiagnosticNumericSeries, start: int, count: int) -> float:
    """Return the Euclidean norm of one selected range."""

    _require_range(values, start, count)
    return ordered_l2_norm(values.values, start, count)


def absolute_mean(values: DiagnosticNumericSeries, start: int, count: int) -> float:
    """Apply family series admission before the single ordered numerical body."""

    _require_range(values, start, count)
    return ordered_absolute_mean(values.values, start, count)


def absolute_maximum(values: DiagnosticNumericSeries, start: int, count: int) -> float:
    """Apply family series admission before the single ordered numerical body."""

    _require_range(values, start, count)
    return ordered_absolute_maximum(values.values, start, count)


def strict_absolute_fraction(values: DiagnosticNumericSeries, threshold: float) -> float:
    """Apply family series admission before the single ordered numerical body."""

    _require_series(values)
    return ordered_strict_absolute_fraction(values.values, threshold)


def error_correlation(
    activation: DiagnosticNumericSeries,
    per_sample_loss: DiagnosticNumericSeries,
) -> float:
    """Apply family series admission before the single ordered numerical body."""

    _require_series(activation)
    _require_series(per_sample_loss)
    if len(activation) != len(per_sample_loss):
        raise DiagnosticError("diagnostic paired series have different extents")
    return ordered_error_correlation(activation.values, per_sample_loss.values)


def gate_rates(gate: DiagnosticNumericSeries) -> tuple[float, float]:
    """Apply family series admission before the single ordered numerical body."""

    _require_series(gate)
    return ordered_gate_rates(gate.values)


def _require_series(values: DiagnosticNumericSeries) -> None:
    if type(values) is not DiagnosticNumericSeries:
        raise DiagnosticError("diagnostic reduction requires an exact immutable series")


def _require_range(values: DiagnosticNumericSeries, start: int, count: int) -> None:
    _require_series(values)
    if type(start) is not int or type(count) is not int or start < 0 or count <= 0:
        raise DiagnosticError("diagnostic reduction range is invalid")
    if start > len(values) - count:
        raise DiagnosticError("diagnostic reduction range is outside its snapshot")


def ordered_distribution(values: tuple[float, ...]) -> tuple[float, float, float, float, float]:
    """Compute mean, population deviation, squared norm, minimum, and maximum."""

    total = 0.0
    squares = 0.0
    smallest = values[0]
    largest = values[0]
    for value in values:
        total = total + value
        squares = squares + value * value
        smallest = min(smallest, value)
        largest = max(largest, value)
    mean = total / len(values)
    variance = max(0.0, squares / len(values) - mean * mean)
    return mean, math.sqrt(variance), squares, smallest, largest


def ordered_sum_of_squares(values: tuple[float, ...], start: int, count: int) -> float:
    """Accumulate one valid nonempty range in binary64 order."""

    total = 0.0
    for index in range(start, start + count):
        item = values[index]
        total = total + item * item
    return total


def ordered_root_mean_square(values: tuple[float, ...]) -> float:
    return math.sqrt(ordered_sum_of_squares(values, 0, len(values)) / len(values))


def ordered_l2_norm(values: tuple[float, ...], start: int, count: int) -> float:
    return math.sqrt(ordered_sum_of_squares(values, start, count))


def activation_statistic_values(values: tuple[float, ...]) -> tuple[float, ...]:
    mean, deviation, _squares, smallest, largest = ordered_distribution(values)
    return mean, deviation, smallest, largest


def gradient_statistic_values(values: tuple[float, ...]) -> tuple[float, ...]:
    mean, deviation, squares, _smallest, _largest = ordered_distribution(values)
    return mean, deviation, math.sqrt(squares)


def ordered_absolute_mean(values: tuple[float, ...], start: int, count: int) -> float:
    """Return the ordered mean magnitude over one selected range."""

    total = 0.0
    for index in range(start, start + count):
        total = total + abs(values[index])
    return total / count


def ordered_absolute_maximum(values: tuple[float, ...], start: int, count: int) -> float:
    """Return the greatest magnitude over one selected range."""

    greatest = 0.0
    for index in range(start, start + count):
        magnitude = abs(values[index])
        greatest = max(greatest, magnitude)
    return greatest


def ordered_strict_absolute_fraction(values: tuple[float, ...], threshold: float) -> float:
    """Count strict magnitude comparisons and normalize by exact extent."""

    selected = 0
    for value in values:
        if abs(value) < threshold:
            selected += 1
    return selected / len(values)


def ordered_error_correlation(
    activation: tuple[float, ...],
    per_sample_loss: tuple[float, ...],
) -> float:
    """Return absolute population correlation, with zero for a zero denominator."""

    activation_mean = ordered_mean(activation)
    loss_mean = ordered_mean(per_sample_loss)
    activation_squares = 0.0
    loss_squares = 0.0
    covariance = 0.0
    for activation_value, loss_value in zip(
        activation,
        per_sample_loss,
        strict=True,
    ):
        centered_loss = loss_value - loss_mean
        activation_squares = activation_squares + activation_value * activation_value
        loss_squares = loss_squares + centered_loss * centered_loss
        covariance = covariance + (activation_value - activation_mean) * centered_loss
    count = len(activation)
    activation_deviation = math.sqrt(
        max(0.0, activation_squares / count - activation_mean * activation_mean)
    )
    loss_deviation = math.sqrt(loss_squares / count)
    denominator = activation_deviation * loss_deviation
    return 0.0 if denominator == 0.0 else abs((covariance / count) / denominator)


def ordered_gate_rates(gate: tuple[float, ...]) -> tuple[float, float]:
    """Return positive-preactivation fraction and stable mean sigmoid."""

    opened = 0
    sigmoid_total = 0.0
    for value in gate:
        if value > 0.0:
            opened += 1
        if value >= 0.0:
            sigmoid = 1.0 / (1.0 + math.exp(-value))
        else:
            exponential = math.exp(value)
            sigmoid = exponential / (1.0 + exponential)
        sigmoid_total = sigmoid_total + sigmoid
    return opened / len(gate), sigmoid_total / len(gate)


def ordered_mean(values: tuple[float, ...]) -> float:
    total = 0.0
    for value in values:
        total = total + value
    return total / len(values)


def activation_statistics(
    field: DiagnosticFieldDefinition, values: DiagnosticNumericSeries
) -> DiagnosticRawNumbers:
    _require_series(values)
    return DiagnosticRawNumbers.bind(
        field, tuple(map(DiagnosticRawValue.finite, activation_statistic_values(values.values)))
    )


def gradient_statistics(
    field: DiagnosticFieldDefinition, values: DiagnosticNumericSeries
) -> DiagnosticRawNumbers:
    _require_series(values)
    return DiagnosticRawNumbers.bind(
        field, tuple(map(DiagnosticRawValue.finite, gradient_statistic_values(values.values)))
    )


def mean_absolute(values: DiagnosticNumericSeries) -> float:
    return absolute_mean(values, 0, len(values))
