"""Portable directed binary64 bounds for finite tensor L2 norms."""

import math

import numpy as np

from ..data_type import Float64Tensor
from ..errors import CanonicalReferenceError


def _finite_nonnegative(value: object, role: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanonicalReferenceError(f"{role} must be finite and nonnegative")
    checked = float(value)
    if not math.isfinite(checked) or checked < 0.0:
        raise CanonicalReferenceError(f"{role} must be finite and nonnegative")
    return checked


def _ratio_is_covered(candidate: float, numerator: int, denominator: int) -> bool:
    candidate_numerator, candidate_denominator = candidate.as_integer_ratio()
    return candidate_numerator * denominator >= numerator * candidate_denominator


def upper_bound_product(left: object, right: object, role: str) -> float:
    """Multiply two nonnegative binary64 values with directed-up rounding."""

    checked_left = _finite_nonnegative(left, role)
    checked_right = _finite_nonnegative(right, role)
    if checked_left == 0.0 or checked_right == 0.0:
        return 0.0
    left_numerator, left_denominator = checked_left.as_integer_ratio()
    right_numerator, right_denominator = checked_right.as_integer_ratio()
    exact_numerator = left_numerator * right_numerator
    exact_denominator = left_denominator * right_denominator
    candidate = checked_left * checked_right
    if not math.isfinite(candidate):
        raise CanonicalReferenceError(f"{role} must remain finite")
    while not _ratio_is_covered(candidate, exact_numerator, exact_denominator):
        candidate = math.nextafter(candidate, math.inf)
    return candidate


def upper_bound_sum(left: object, right: object, role: str) -> float:
    """Add two nonnegative binary64 values with directed-up rounding."""

    checked_left = _finite_nonnegative(left, role)
    checked_right = _finite_nonnegative(right, role)
    left_numerator, left_denominator = checked_left.as_integer_ratio()
    right_numerator, right_denominator = checked_right.as_integer_ratio()
    exact_numerator = left_numerator * right_denominator + right_numerator * left_denominator
    exact_denominator = left_denominator * right_denominator
    candidate = checked_left + checked_right
    if not math.isfinite(candidate):
        raise CanonicalReferenceError(f"{role} must remain finite")
    while not _ratio_is_covered(candidate, exact_numerator, exact_denominator):
        candidate = math.nextafter(candidate, math.inf)
    return candidate


def _exact_squared_norm(value: Float64Tensor) -> tuple[int, int]:
    total = 0
    total_exponent = 0
    for item in value.reshape(-1):
        numerator, denominator = float(item).as_integer_ratio()
        if numerator == 0:
            continue
        exponent = -2 * (denominator.bit_length() - 1)
        squared = numerator * numerator
        if total == 0:
            total = squared
            total_exponent = exponent
        elif exponent < total_exponent:
            total = (total << (total_exponent - exponent)) + squared
            total_exponent = exponent
        else:
            total += squared << (exponent - total_exponent)
    return total, total_exponent


def _square_covers(candidate: float, exact_squared: tuple[int, int]) -> bool:
    exact_integer, exact_exponent = exact_squared
    if exact_integer == 0:
        return True
    numerator, denominator = candidate.as_integer_ratio()
    candidate_integer = numerator * numerator
    candidate_exponent = -2 * (denominator.bit_length() - 1)
    if candidate_exponent >= exact_exponent:
        return candidate_integer << (candidate_exponent - exact_exponent) >= exact_integer
    return candidate_integer >= exact_integer << (exact_exponent - candidate_exponent)


def _scaled_integer_covers(
    left_integer: int,
    left_exponent: int,
    right_integer: int,
    right_exponent: int,
) -> bool:
    if left_exponent >= right_exponent:
        return left_integer << (left_exponent - right_exponent) >= right_integer
    return left_integer >= right_integer << (right_exponent - left_exponent)


def _norm_ratio_covers(
    candidate: float,
    numerator_squared: tuple[int, int],
    denominator_squared: tuple[int, int],
) -> bool:
    numerator_integer, numerator_exponent = numerator_squared
    denominator_integer, denominator_exponent = denominator_squared
    candidate_numerator, candidate_denominator = candidate.as_integer_ratio()
    candidate_integer = candidate_numerator * candidate_numerator * denominator_integer
    candidate_exponent = -2 * (candidate_denominator.bit_length() - 1) + denominator_exponent
    return _scaled_integer_covers(
        candidate_integer,
        candidate_exponent,
        numerator_integer,
        numerator_exponent,
    )


def _validated(value: object, role: str) -> Float64Tensor:
    if (
        type(value) is not np.ndarray
        or value.dtype != np.dtype(np.float64)
        or value.size == 0
        or not bool(np.isfinite(value).all())
    ):
        raise CanonicalReferenceError(f"{role} must be a nonempty finite binary64 tensor")
    return value


def require_empirical_center_consistency(canonical: object, baseline: object, role: str) -> bool:
    """Refuse C/H zero-site disagreement before calibration; return C's zero law."""
    canonical_tensor = _validated(canonical, f"{role} canonical")
    baseline_tensor = _validated(baseline, f"{role} baseline")
    if canonical_tensor.shape != baseline_tensor.shape:
        raise CanonicalReferenceError(f"{role} canonical/baseline shapes must agree")
    canonical_zero = not bool(np.any(canonical_tensor))
    if canonical_zero != (not bool(np.any(baseline_tensor))):
        raise CanonicalReferenceError(f"{role} canonical/baseline zero sites disagree")
    return canonical_zero


def _ordered_bf16_code(raw: int) -> int:
    magnitude = raw & 0x7FFF
    return 0x8000 - magnitude if raw & 0x8000 else 0x8000 + magnitude


def maximum_finite_relative_error(reference: Float64Tensor, error: Float64Tensor) -> float:
    nonzero = reference != 0.0
    if not bool(np.any(nonzero)):
        return 0.0
    ratios = error[nonzero] / np.abs(reference[nonzero])
    finite = ratios[np.isfinite(ratios)]
    return 0.0 if finite.size == 0 else float(np.max(finite))


def scaled_rms_norm(value: object, role: str) -> float:
    """Evaluate selected empirical RMS in logical order, without directed allowance."""
    tensor = _validated(value, role)
    scale = max(abs(float(item)) for item in tensor.reshape(-1))
    if scale == 0.0:
        return 0.0
    # Contract: TOL-001 freezes binary64 scaled squares in logical row-major order.
    square_sum = math.fsum((float(item) / scale) ** 2 for item in tensor.reshape(-1))
    result = scale * math.sqrt(square_sum / tensor.size)
    if not math.isfinite(result):
        raise CanonicalReferenceError(f"{role} RMS must remain finite")
    return result


def upper_bound_norm2(value: object, role: str) -> float:
    """Return a binary64 L2 norm rounded upward against exact dyadic squares."""

    tensor = _validated(value, role)
    exact_squared = _exact_squared_norm(tensor)
    candidate = math.hypot(*(float(item) for item in tensor.reshape(-1)))
    if not math.isfinite(candidate):
        raise CanonicalReferenceError(f"{role} L2 norm must remain finite")
    while not _square_covers(candidate, exact_squared):
        candidate = math.nextafter(candidate, math.inf)
        if not math.isfinite(candidate):
            raise CanonicalReferenceError(f"{role} L2 norm must remain finite")
    return candidate


def upper_bound_norm2_ratio(numerator: object, denominator: object, role: str) -> float:
    """Return an upward-rounded ratio of two exact dyadic tensor L2 norms."""

    numerator_tensor = _validated(numerator, f"{role} numerator")
    denominator_tensor = _validated(denominator, f"{role} denominator")
    numerator_squared = _exact_squared_norm(numerator_tensor)
    denominator_squared = _exact_squared_norm(denominator_tensor)
    if denominator_squared[0] == 0:
        raise CanonicalReferenceError(f"{role} denominator norm must be positive")
    if numerator_squared[0] == 0:
        return 0.0
    candidate = upper_bound_norm2(numerator_tensor, f"{role} numerator") / upper_bound_norm2(
        denominator_tensor, f"{role} denominator"
    )
    if candidate == 0.0:
        candidate = math.nextafter(0.0, math.inf)
    if not math.isfinite(candidate):
        raise CanonicalReferenceError(f"{role} must remain finite")
    while not _norm_ratio_covers(candidate, numerator_squared, denominator_squared):
        candidate = math.nextafter(candidate, math.inf)
        if not math.isfinite(candidate):
            raise CanonicalReferenceError(f"{role} must remain finite")
    return candidate


def norm2_is_covered(limit: object, value: object, role: str) -> bool:
    """Return whether a finite nonnegative binary64 scalar covers the exact L2 norm."""

    if isinstance(limit, bool) or not isinstance(limit, (int, float)):
        raise CanonicalReferenceError(f"{role} limit must be finite and nonnegative")
    checked_limit = float(limit)
    if not math.isfinite(checked_limit) or checked_limit < 0.0:
        raise CanonicalReferenceError(f"{role} limit must be finite and nonnegative")
    tensor = _validated(value, role)
    return _square_covers(checked_limit, _exact_squared_norm(tensor))


__all__ = [
    "norm2_is_covered",
    "upper_bound_norm2",
    "upper_bound_norm2_ratio",
    "upper_bound_product",
    "upper_bound_sum",
]
