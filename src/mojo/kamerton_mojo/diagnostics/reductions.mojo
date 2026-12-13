"""Exact raw-v1 binary64 operations and ordered diagnostic reductions."""

from std.collections import List
from std.ffi import external_call
from std.math import abs, sqrt
from kamerton_mojo.diagnostics.errors import DiagnosticError
from kamerton_mojo.diagnostics.numeric_storage import (
    DiagnosticNumericMatrix,
    DiagnosticNumericSeries,
)


@no_inline
def _add64(left: Float64, right: Float64) -> Float64:
    return left + right


@no_inline
def _subtract64(left: Float64, right: Float64) -> Float64:
    return left - right


@no_inline
def _multiply64(left: Float64, right: Float64) -> Float64:
    return left * right


@no_inline
def _divide64(numerator: Float64, denominator: Float64) -> Float64:
    return numerator / denominator


@no_inline
def _sqrt64(value: Float64) -> Float64:
    return sqrt(value)


def _column(
    matrix: DiagnosticNumericMatrix, column_index: UInt64
) raises DiagnosticError -> DiagnosticNumericSeries:
    if column_index >= matrix.column_count():
        raise DiagnosticError.invalid_snapshot_shape
    var values = List[Float64](capacity=Int(matrix.row_count()))
    for row_index in range(Int(matrix.row_count())):
        values.append(matrix.value_at(UInt64(row_index), column_index))
    return DiagnosticNumericSeries(values)


def _sum_of_squares(
    values: DiagnosticNumericSeries, start: UInt64, count: UInt64
) raises DiagnosticError -> Float64:
    if count == 0 or start > values.count() or count > values.count() - start:
        raise DiagnosticError.invalid_snapshot_shape
    var result = Float64(0)
    for index in range(Int(start), Int(start + count)):
        var value = values.value_at(UInt64(index))
        result = _add64(result, _multiply64(value, value))
    return result


def _absolute_mean(
    values: DiagnosticNumericSeries, start: UInt64, count: UInt64
) raises DiagnosticError -> Float64:
    if count == 0 or start > values.count() or count > values.count() - start:
        raise DiagnosticError.invalid_snapshot_shape
    var total = Float64(0)
    for index in range(Int(start), Int(start + count)):
        total = _add64(total, abs(values.value_at(UInt64(index))))
    return _divide64(total, Float64(count))


def _absolute_maximum(
    values: DiagnosticNumericSeries, start: UInt64, count: UInt64
) raises DiagnosticError -> Float64:
    if count == 0 or start > values.count() or count > values.count() - start:
        raise DiagnosticError.invalid_snapshot_shape
    var maximum = Float64(0)
    for index in range(Int(start), Int(start + count)):
        var candidate = abs(values.value_at(UInt64(index)))
        if candidate > maximum:
            maximum = candidate
    return maximum


def _distribution(
    values: DiagnosticNumericSeries,
) raises DiagnosticError -> Tuple[Float64, Float64, Float64, Float64, Float64]:
    """Return ordered mean, population standard deviation, square sum, and extrema."""

    var sum = Float64(0)
    var square_sum = Float64(0)
    var minimum = values.value_at(0)
    var maximum = minimum
    for index in range(Int(values.count())):
        var value = values.value_at(UInt64(index))
        sum = _add64(sum, value)
        square_sum = _add64(square_sum, _multiply64(value, value))
        if value < minimum:
            minimum = value
        if value > maximum:
            maximum = value
    var count = Float64(values.count())
    var mean = _divide64(sum, count)
    var mean_square = _divide64(square_sum, count)
    var variance = _subtract64(mean_square, _multiply64(mean, mean))
    if variance < 0.0:
        variance = 0.0
    return (mean, _sqrt64(variance), square_sum, minimum, maximum)


def _root_mean_square(
    values: DiagnosticNumericSeries,
) raises DiagnosticError -> Float64:
    return _sqrt64(
        _divide64(
            _sum_of_squares(values, 0, values.count()), Float64(values.count())
        )
    )


def _l2_norm(
    values: DiagnosticNumericSeries, start: UInt64, count: UInt64
) raises DiagnosticError -> Float64:
    return _sqrt64(_sum_of_squares(values, start, count))


def _strict_absolute_fraction(
    values: DiagnosticNumericSeries, threshold: Float64
) raises DiagnosticError -> Float64:
    var selected = UInt64(0)
    for index in range(Int(values.count())):
        if abs(values.value_at(UInt64(index))) < threshold:
            selected += 1
    return _divide64(Float64(selected), Float64(values.count()))


def _mean(values: DiagnosticNumericSeries) raises DiagnosticError -> Float64:
    var total = Float64(0)
    for index in range(Int(values.count())):
        total = _add64(total, values.value_at(UInt64(index)))
    return _divide64(total, Float64(values.count()))


def _error_correlation(
    activation: DiagnosticNumericSeries, losses: DiagnosticNumericSeries
) raises DiagnosticError -> Float64:
    """Return `abs(covariance(activation, loss)/(std_activation*std_loss))`."""

    if activation.count() != losses.count():
        raise DiagnosticError.invalid_snapshot_shape
    var activation_mean = _mean(activation)
    var loss_mean = _mean(losses)
    var activation_square_sum = Float64(0)
    var loss_centered_square_sum = Float64(0)
    var covariance = Float64(0)
    for index in range(Int(activation.count())):
        var activation_value = activation.value_at(UInt64(index))
        var centered_loss = _subtract64(
            losses.value_at(UInt64(index)), loss_mean
        )
        activation_square_sum = _add64(
            activation_square_sum,
            _multiply64(activation_value, activation_value),
        )
        loss_centered_square_sum = _add64(
            loss_centered_square_sum,
            _multiply64(centered_loss, centered_loss),
        )
        covariance = _add64(
            covariance,
            _multiply64(
                _subtract64(activation_value, activation_mean), centered_loss
            ),
        )
    var count = Float64(activation.count())
    var activation_variance = _subtract64(
        _divide64(activation_square_sum, count),
        _multiply64(activation_mean, activation_mean),
    )
    if activation_variance < 0.0:
        activation_variance = 0.0
    var activation_std = _sqrt64(activation_variance)
    var loss_std = _sqrt64(_divide64(loss_centered_square_sum, count))
    covariance = _divide64(covariance, count)
    var denominator = _multiply64(activation_std, loss_std)
    if denominator == 0.0:
        return 0.0
    return abs(_divide64(covariance, denominator))


def _stable_sigmoid(value: Float64) -> Float64:
    # Raw-v1 requires host scalar binary64 `exp`.
    # Mojo's vector-oriented intrinsic does not match its KAT.
    if value >= 0.0:
        return _divide64(
            1.0, _add64(1.0, external_call["exp", Float64](-value))
        )
    var exponential = external_call["exp", Float64](value)
    return _divide64(exponential, _add64(1.0, exponential))


def _gate_rates(
    gate: DiagnosticNumericSeries,
) raises DiagnosticError -> Tuple[Float64, Float64]:
    """Return strict-positive open fraction and mean stable sigmoid."""

    var open_count = UInt64(0)
    var sigmoid_sum = Float64(0)
    for index in range(Int(gate.count())):
        var value = gate.value_at(UInt64(index))
        if value > 0.0:
            open_count += 1
        sigmoid_sum = _add64(sigmoid_sum, _stable_sigmoid(value))
    var count = Float64(gate.count())
    return (
        _divide64(Float64(open_count), count),
        _divide64(sigmoid_sum, count),
    )
