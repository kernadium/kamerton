"""Shared ordered AdamW32 scalar law; callers own stores and finite admission."""

from std.math import isfinite
from kamerton_mojo.data_type.ordered_fp32 import (
    _add32,
    _divide32,
    _multiply32,
    _square_root32,
    _subtract32,
)


def _finite4(
    first: Float32, second: Float32, third: Float32, fourth: Float32
) -> Bool:
    return (
        isfinite(first)
        and isfinite(second)
        and isfinite(third)
        and isfinite(fourth)
    )


@fieldwise_init
struct _AdamW32Element(ImplicitlyCopyable):
    """One persisted parameter element and its next cohort products."""

    var parameter: Float32
    var gradient: Float32
    var first_moment: Float32
    var second_moment: Float32
    var next_first_product: Float32
    var next_second_product: Float32


@fieldwise_init
struct _AdamW32Hyperparameters(ImplicitlyCopyable):
    """The resolved scalar configuration; no arithmetic or admission here."""

    var beta_one: Float32
    var beta_two: Float32
    var learning_rate: Float32
    var epsilon: Float32
    var weight_decay: Float32
    var decay_enabled: Bool


@fieldwise_init
struct _AdamW32Moments(ImplicitlyCopyable):
    var first: Float32
    var second: Float32
    var all_intermediates_finite: Bool


@fieldwise_init
struct _AdamW32Direction(ImplicitlyCopyable):
    var value: Float32
    var all_intermediates_finite: Bool


@fieldwise_init
struct _AdamW32Values(Copyable, Movable):
    var parameter: Float32
    var first: Float32
    var second: Float32
    var all_intermediates_finite: Bool


def _adamw32_moments(
    gradient: Float32,
    first: Float32,
    second: Float32,
    beta_one: Float32,
    beta_two: Float32,
) -> _AdamW32Moments:
    # first' = beta1*first + (1-beta1)*gradient; second' = beta2*second + (1-beta2)*gradient².
    var complement_one = _subtract32(Float32(1), beta_one)
    var first_term = _multiply32(beta_one, first)
    var first_gradient = _multiply32(complement_one, gradient)
    var next_first = _add32(first_term, first_gradient)
    var square = _multiply32(gradient, gradient)
    var complement_two = _subtract32(Float32(1), beta_two)
    var second_term = _multiply32(beta_two, second)
    var second_gradient = _multiply32(complement_two, square)
    var next_second = _add32(second_term, second_gradient)
    var valid = _finite4(complement_one, first_term, first_gradient, next_first)
    valid = valid and _finite4(
        square, complement_two, second_term, second_gradient
    )
    return _AdamW32Moments(
        next_first, next_second, valid and isfinite(next_second)
    )


def _adamw32_direction(
    first: Float32,
    second: Float32,
    first_product: Float32,
    second_product: Float32,
    epsilon: Float32,
) -> _AdamW32Direction:
    # direction = (first'/(1-product1)) / (sqrt(second'/(1-product2)) + epsilon).
    var first_correction = _subtract32(Float32(1), first_product)
    var second_correction = _subtract32(Float32(1), second_product)
    var corrected_first = _divide32(first, first_correction)
    var corrected_second = _divide32(second, second_correction)
    var root = _square_root32(corrected_second)
    var denominator = _add32(root, epsilon)
    var direction = _divide32(corrected_first, denominator)
    var valid = _finite4(
        first_correction, second_correction, corrected_first, corrected_second
    )
    return _AdamW32Direction(
        direction, valid and _finite4(root, denominator, direction, direction)
    )


def _adamw32_values(
    element: _AdamW32Element,
    hyperparameters: _AdamW32Hyperparameters,
) -> _AdamW32Values:
    var moments = _adamw32_moments(
        element.gradient,
        element.first_moment,
        element.second_moment,
        hyperparameters.beta_one,
        hyperparameters.beta_two,
    )
    var direction = _adamw32_direction(
        moments.first,
        moments.second,
        element.next_first_product,
        element.next_second_product,
        hyperparameters.epsilon,
    )
    # parameter' = parameter*(1-learning_rate*weight_decay) - learning_rate*direction.
    var fraction = _multiply32(
        hyperparameters.learning_rate, hyperparameters.weight_decay
    )
    var multiplier = _subtract32(
        Float32(1), fraction
    ) if hyperparameters.decay_enabled else Float32(1)
    var decayed = _multiply32(element.parameter, multiplier)
    var delta = _multiply32(hyperparameters.learning_rate, direction.value)
    var next_parameter = _subtract32(decayed, delta)
    var valid = (
        moments.all_intermediates_finite
        and direction.all_intermediates_finite
        and _finite4(fraction, multiplier, decayed, delta)
    )
    return _AdamW32Values(
        next_parameter,
        moments.first,
        moments.second,
        valid and isfinite(next_parameter),
    )
