"""Small fp32 error-propagation primitives for generated optimizer tolerances."""

from typing import Final

import numpy as np

from ...data_type import Float64Tensor, FloatTensor, immutable_float64_tensor
from ...diagnostics.norm2 import upper_bound_norm2
from ...errors import CanonicalReferenceError

_ORDER_DIVERGENCE_FACTOR: Final = 2.0


def immutable_floor(value: np.ndarray[tuple[int, ...], np.dtype[np.float64]]) -> Float64Tensor:
    """Own one finite nonnegative per-coordinate absolute floor."""

    if value.size == 0 or not bool(np.isfinite(value).all()) or bool((value < 0.0).any()):
        raise CanonicalReferenceError("absolute floors must be nonempty, finite, and nonnegative")
    return immutable_float64_tensor(value)


def validate_floor(value: object, shape: tuple[int, ...], role: str) -> Float64Tensor:
    """Validate and own one externally supplied binary64 absolute floor."""

    if not isinstance(value, np.ndarray) or value.dtype != np.dtype(np.float64):
        raise CanonicalReferenceError(f"{role} floor must use binary64")
    if value.shape != shape:
        raise CanonicalReferenceError(f"{role} floor shape does not match")
    return immutable_floor(value)


def floor_norm(value: Float64Tensor) -> float:
    """Return a finite l2 norm for one validated absolute-floor tensor."""

    return upper_bound_norm2(value, "optimizer absolute floor")


def fp32_quantums(value: FloatTensor) -> Float64Tensor:
    """Return the largest finite adjacent fp32 result quantum per coordinate."""

    upward = np.nextafter(value, np.float32(np.inf), dtype=np.float32)
    downward = np.nextafter(value, np.float32(-np.inf), dtype=np.float32)
    value_f64 = value.astype(np.float64)
    upward_distance = np.where(np.isfinite(upward), upward.astype(np.float64) - value_f64, 0.0)
    downward_distance = np.where(
        np.isfinite(downward), value_f64 - downward.astype(np.float64), 0.0
    )
    return immutable_floor(np.maximum(upward_distance, downward_distance))


def _with_rounding(value: FloatTensor, propagated: Float64Tensor) -> Float64Tensor:
    quantums = fp32_quantums(value)
    return immutable_floor(propagated + _ORDER_DIVERGENCE_FACTOR * quantums)


def scale_with_floor(
    value: FloatTensor, floor: Float64Tensor, scalar: np.float32
) -> tuple[FloatTensor, Float64Tensor]:
    """Propagate one scalar multiplication and its fp32 order-divergence quantum."""

    result = np.asarray(value * scalar, dtype=np.float32)
    propagated = np.asarray(abs(float(scalar)) * floor, dtype=np.float64)
    return result, _with_rounding(result, propagated)


def sum_with_floor(
    left: FloatTensor,
    left_floor: Float64Tensor,
    right: FloatTensor,
    right_floor: Float64Tensor,
    *,
    subtract: bool = False,
) -> tuple[FloatTensor, Float64Tensor]:
    """Propagate one addition or subtraction and its fp32 result quantum."""

    result = np.asarray(left - right if subtract else left + right, dtype=np.float32)
    return result, _with_rounding(result, left_floor + right_floor)


def square_with_floor(
    value: FloatTensor, floor: Float64Tensor
) -> tuple[FloatTensor, Float64Tensor]:
    """Propagate squaring with the exact |2*a*delta+delta^2| bound."""

    result = np.asarray(value * value, dtype=np.float32)
    propagated = (2.0 * np.abs(value.astype(np.float64)) + floor) * floor
    return result, _with_rounding(result, propagated)


def divide_with_floor(
    numerator: FloatTensor,
    numerator_floor: Float64Tensor,
    denominator: FloatTensor,
    denominator_floor: Float64Tensor,
    *,
    candidate_denominator_lower_bound: np.float32 | None = None,
) -> tuple[FloatTensor, Float64Tensor]:
    """Propagate division using an interval or an authenticated structural lower bound."""

    denominator_f64 = np.abs(denominator.astype(np.float64))
    lower_denominator = denominator_f64 - denominator_floor
    if candidate_denominator_lower_bound is not None:
        if (
            type(candidate_denominator_lower_bound) is not np.float32
            or not np.isfinite(candidate_denominator_lower_bound)
            or candidate_denominator_lower_bound <= np.float32(0.0)
        ):
            raise CanonicalReferenceError(
                "candidate denominator lower bound must be finite positive binary32"
            )
        lower_denominator = np.maximum(
            lower_denominator,
            float(candidate_denominator_lower_bound),
        )
    if bool((lower_denominator <= 0.0).any()):
        raise CanonicalReferenceError("optimizer denominator uncertainty reaches zero")
    propagated = numerator_floor / lower_denominator + (
        np.abs(numerator.astype(np.float64))
        * denominator_floor
        / (denominator_f64 * lower_denominator)
    )
    result = np.asarray(numerator / denominator, dtype=np.float32)
    return result, _with_rounding(result, propagated)


def sqrt_with_floor(value: FloatTensor, floor: Float64Tensor) -> tuple[FloatTensor, Float64Tensor]:
    """Propagate square root by its finite canonical interval, including zero."""

    value_f64 = value.astype(np.float64)
    if bool((value_f64 < 0.0).any()):
        raise CanonicalReferenceError("sqrt input must be nonnegative")
    result = np.asarray(np.sqrt(value), dtype=np.float32)
    lower = np.sqrt(np.maximum(value_f64 - floor, 0.0))
    upper = np.sqrt(value_f64 + floor)
    propagated = np.maximum(np.sqrt(value_f64) - lower, upper - np.sqrt(value_f64))
    return result, _with_rounding(result, propagated)
