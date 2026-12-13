"""Device-neutral GRAPH-001 elementwise bodies, before declared output stores."""

from kamerton_mojo.kernels.stable_sigmoid import _stable_sigmoid
from std.math import sqrt, exp, log1p


from kamerton_mojo.data_type.ordered_fp32 import (
    _multiply32 as _ordered_multiply,
    _subtract32 as _ordered_subtract,
    _add32 as _ordered_add,
    _divide32 as _ordered_divide,
)


def _prediction_error(prediction: Float32, target: Float32) -> Float32:
    return _ordered_subtract(prediction, target)


def _squared_error(error: Float32) -> Float32:
    return _ordered_multiply(error, error)


def _shifted_exponential(shifted_logit: Float32) -> Float32:
    return Float32(exp(Float64(shifted_logit)))


def _log1p_denominator(non_maximum_sum: Float32) -> Float32:
    return log1p(non_maximum_sum)


def _rms_square_sum(accumulator: Float32, residual: Float32) -> Float32:
    return _ordered_add(accumulator, _ordered_multiply(residual, residual))


def _rms_inverse(root_argument: Float32) -> Float32:
    return _ordered_divide(Float32(1), sqrt(root_argument))


def _rms_normalized(
    residual: Float32,
    inverse: Float32,
    scale: Float32,
) -> Float32:
    # normalized = residual * inverse_rms * scale, with the two FP32 products kept ordered.
    return _ordered_multiply(_ordered_multiply(residual, inverse), scale)


def _rms_projection_contribution(
    gradient: Float32,
    scale: Float32,
    residual: Float32,
) -> Float32:
    return _ordered_multiply(_ordered_multiply(gradient, scale), residual)


def _rms_inverse_cubed(inverse: Float32) -> Float32:
    return _ordered_multiply(_ordered_multiply(inverse, inverse), inverse)


def _rms_input_gradient(
    gradient: Float32,
    scale: Float32,
    residual: Float32,
    inverse: Float32,
    inverse_cubed: Float32,
    projection: Float32,
) -> Float32:
    # dx = gradient*scale*inverse - residual*inverse³*mean(gradient*scale*residual).
    var scaled_gradient = _ordered_multiply(gradient, scale)
    var projected_residual = _ordered_multiply(residual, inverse_cubed)
    projected_residual = _ordered_multiply(projected_residual, projection)
    return _ordered_subtract(
        _ordered_multiply(scaled_gradient, inverse), projected_residual
    )


def _rms_scale_contribution(
    gradient: Float32,
    residual: Float32,
    inverse: Float32,
) -> Float32:
    return _ordered_multiply(_ordered_multiply(gradient, residual), inverse)


def _mean_squared_error_reverse(
    prediction: Float32,
    target: Float32,
    denominator: Float32,
    upstream: Float32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    # d_prediction = upstream * (2*(prediction-target)/denominator).
    var error = _prediction_error(prediction, target)
    var doubled = _ordered_multiply(Float32(2), error)
    var local = _ordered_divide(doubled, denominator)
    return error, doubled, local, _ordered_multiply(local, upstream)


def _cross_entropy_reverse(
    probability: Float32,
    selected: Float32,
    denominator: Float32,
    upstream: Float32,
) -> Tuple[Float32, Float32, Float32]:
    # d_logit = upstream * (probability-one_hot)/denominator.
    var centered = _ordered_subtract(probability, selected)
    var mean = _ordered_divide(centered, denominator)
    return centered, mean, _ordered_multiply(mean, upstream)


def _silu_value(gate: Float32) -> Float32:
    return gate * _stable_sigmoid(gate)


def _swiglu_value(up: Float32, gate: Float32) -> Float32:
    var silu = _silu_value(gate)
    return up * silu


def _residual_value(residual: Float32, projection: Float32) -> Float32:
    return residual + projection


def _silu_derivative_from_sigmoid(gate: Float32, sigmoid: Float32) -> Float32:
    # SiLU'(gate) = sigmoid + gate*sigmoid*(1-sigmoid), preserving each FP32 intermediate.
    var silu = _ordered_multiply(gate, sigmoid)
    var complement = _ordered_subtract(Float32(1), sigmoid)
    var correction = _ordered_multiply(silu, complement)
    return _ordered_add(sigmoid, correction)


def _silu_derivative(gate: Float32) -> Float32:
    return _silu_derivative_from_sigmoid(gate, _stable_sigmoid(gate))


def _swiglu_reverse(
    up: Float32,
    gate: Float32,
    upstream: Float32,
) -> Tuple[Float32, Float32]:
    # d_up = upstream*SiLU(gate); d_gate = (upstream*up)*SiLU'(gate).
    var sigmoid = _stable_sigmoid(gate)
    var silu = _ordered_multiply(gate, sigmoid)
    var up_gradient = _ordered_multiply(upstream, silu)
    var upstream_times_up = _ordered_multiply(upstream, up)
    var gate_gradient = _ordered_multiply(
        upstream_times_up, _silu_derivative_from_sigmoid(gate, sigmoid)
    )
    return (up_gradient, gate_gradient)
