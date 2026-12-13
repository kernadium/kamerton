const _DIAGNOSTIC_ZERO_ABSOLUTE = 1.0e-8
const _DIAGNOSTIC_NEAR_ZERO_ABSOLUTE = 1.0e-4
const _DIAGNOSTIC_DEAD_ZERO_FRACTION = 0.99
const _DIAGNOSTIC_HIGH_ERROR_CORRELATION = 0.5
const _DIAGNOSTIC_SATURATED_OPEN_MEAN = 0.99
const _DIAGNOSTIC_SATURATED_CLOSED_MEAN = 0.01
const _DIAGNOSTIC_WEIGHT_RATIO_EPSILON = 1.0e-12

Base.@noinline _diagnostic_add(left::Float64, right::Float64) = left + right
Base.@noinline _diagnostic_subtract(left::Float64, right::Float64) = left - right
Base.@noinline _diagnostic_multiply(left::Float64, right::Float64) = left * right
Base.@noinline _diagnostic_divide(left::Float64, right::Float64) = left / right

function _diagnostic_column(matrix::DiagnosticNumericMatrix, column::Int)
    1 <= column <= matrix.column_count || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic neuron is outside its signal matrix",
        ),
    )
    return DiagnosticNumericSeries([
        _diagnostic_matrix_value(matrix, row, column) for row = 1:matrix.row_count
    ])
end

function _diagnostic_distribution(values::DiagnosticNumericSeries)
    total = 0.0
    square_sum = 0.0
    minimum = Inf
    maximum = -Inf
    for value in values
        total = _diagnostic_add(total, value)
        square_sum = _diagnostic_add(square_sum, _diagnostic_multiply(value, value))
        minimum = min(minimum, value)
        maximum = max(maximum, value)
    end
    count = Float64(length(values))
    mean = _diagnostic_divide(total, count)
    mean_square = _diagnostic_multiply(mean, mean)
    variance =
        max(0.0, _diagnostic_subtract(_diagnostic_divide(square_sum, count), mean_square))
    return mean, sqrt(variance), square_sum, minimum, maximum
end

function _require_diagnostic_reduction_range(
    values::DiagnosticNumericSeries,
    start::Int,
    count::Int,
)
    1 <= start && count > 0 && start <= length(values) - count + 1 || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic reduction range is outside its snapshot",
        ),
    )
    return start + count - 1
end

function _diagnostic_sum_squares(values::DiagnosticNumericSeries, start::Int, count::Int)
    stop = _require_diagnostic_reduction_range(values, start, count)
    total = 0.0
    for index = start:stop
        total = _diagnostic_add(total, _diagnostic_multiply(values[index], values[index]))
    end
    return total
end

_diagnostic_l2(values, start, count) = sqrt(_diagnostic_sum_squares(values, start, count))
_diagnostic_rms(values) = sqrt(
    _diagnostic_divide(
        _diagnostic_sum_squares(values, 1, length(values)),
        Float64(length(values)),
    ),
)

function _diagnostic_absolute_mean(values, start, count)
    stop = _require_diagnostic_reduction_range(values, start, count)
    total = 0.0
    for index = start:stop
        total = _diagnostic_add(total, abs(values[index]))
    end
    return _diagnostic_divide(total, Float64(count))
end

function _diagnostic_absolute_maximum(values, start, count)
    stop = _require_diagnostic_reduction_range(values, start, count)
    maximum = 0.0
    for index = start:stop
        maximum = max(maximum, abs(values[index]))
    end
    return maximum
end

function _diagnostic_fraction(values, threshold)
    selected = UInt64(0)
    for value in values
        selected += abs(value) < threshold
    end
    return _diagnostic_divide(Float64(selected), Float64(length(values)))
end

function _diagnostic_error_correlation(activation, losses)
    length(activation) == length(losses) || throw(
        DiagnosticError(
            :invalid_snapshot,
            "diagnostic paired series have different extents",
        ),
    )
    activation_mean = _diagnostic_distribution(activation)[1]
    loss_mean = _diagnostic_distribution(losses)[1]
    activation_square_sum = 0.0
    loss_centered_square_sum = 0.0
    covariance = 0.0
    for index in eachindex(activation.values)
        activation_value = activation[index]
        centered_loss = _diagnostic_subtract(losses[index], loss_mean)
        activation_square_sum = _diagnostic_add(
            activation_square_sum,
            _diagnostic_multiply(activation_value, activation_value),
        )
        loss_centered_square_sum = _diagnostic_add(
            loss_centered_square_sum,
            _diagnostic_multiply(centered_loss, centered_loss),
        )
        covariance = _diagnostic_add(
            covariance,
            _diagnostic_multiply(
                _diagnostic_subtract(activation_value, activation_mean),
                centered_loss,
            ),
        )
    end
    count = Float64(length(activation))
    activation_std = sqrt(
        max(
            0.0,
            _diagnostic_subtract(
                _diagnostic_divide(activation_square_sum, count),
                _diagnostic_multiply(activation_mean, activation_mean),
            ),
        ),
    )
    loss_std = sqrt(_diagnostic_divide(loss_centered_square_sum, count))
    covariance = _diagnostic_divide(covariance, count)
    denominator = _diagnostic_multiply(activation_std, loss_std)
    return denominator == 0.0 ? 0.0 : abs(_diagnostic_divide(covariance, denominator))
end

function _diagnostic_gate_rates(values)
    open_count = UInt64(0)
    sigmoid_sum = 0.0
    for value in values
        open_count += value > 0.0
        sigmoid = if value >= 0.0
            _diagnostic_divide(1.0, _diagnostic_add(1.0, exp(-value)))
        else
            exponential = exp(value)
            _diagnostic_divide(exponential, _diagnostic_add(1.0, exponential))
        end
        sigmoid_sum = _diagnostic_add(sigmoid_sum, sigmoid)
    end
    count = Float64(length(values))
    return _diagnostic_divide(Float64(open_count), count),
    _diagnostic_divide(sigmoid_sum, count)
end
