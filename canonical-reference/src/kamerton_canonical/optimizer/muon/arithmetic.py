"""Explicit binary32 stores for the specified reference Muon operation sequence."""

import math
import struct
from typing import Final, cast

import numpy as np

from ...data_type import FloatTensor
from ...data_type.binary32 import (
    _round_ratio_to_binary32_bits,
    binary32_from_bits,
    stable_operation_bits,
)
from ..ports import OptimizerError

_MATRIX_RANK: Final = 2


def round_binary32(value: float | int) -> float:
    """Materialize one primitive, preserving IEEE signed zero and refusing overflow."""
    if not math.isfinite(value):
        raise OptimizerError("Muon intermediate must be finite binary32")
    numerator, denominator = value.as_integer_ratio()
    return _rounded_ratio(numerator, denominator, negative_zero=math.copysign(1.0, value) < 0.0)


def _rounded_ratio(numerator: int, denominator: int, *, negative_zero: bool = False) -> float:
    # Reuse the canonical binary32 leaf's exact integer RNE, independent of host fenv.
    value = binary32_from_bits(
        _round_ratio_to_binary32_bits(numerator, denominator, negative_zero=negative_zero)
    )
    if not math.isfinite(value):
        raise OptimizerError("Muon intermediate does not fit finite binary32")
    return value


def add(left: float, right: float) -> float:
    # NUMERICS-001 Muon: separate primitive and R32; never an unrounded reduction.
    left_numerator, left_denominator = left.as_integer_ratio()
    right_numerator, right_denominator = right.as_integer_ratio()
    return _rounded_ratio(
        left_numerator * right_denominator + right_numerator * left_denominator,
        left_denominator * right_denominator,
        negative_zero=math.copysign(1.0, left) < 0.0 and math.copysign(1.0, right) < 0.0,
    )


def subtract(left: float, right: float) -> float:
    return add(left, -right)


def multiply(left: float, right: float) -> float:
    left_numerator, left_denominator = left.as_integer_ratio()
    right_numerator, right_denominator = right.as_integer_ratio()
    return _rounded_ratio(
        left_numerator * right_numerator,
        left_denominator * right_denominator,
        negative_zero=math.copysign(1.0, left) != math.copysign(1.0, right),
    )


def _bits(value: float) -> int:
    return cast(int, struct.unpack("<I", struct.pack("<f", value))[0])


def divide(numerator: float, denominator: float) -> float:
    if denominator == 0.0:
        raise OptimizerError("Muon division denominator must be nonzero")
    left_numerator, left_denominator = numerator.as_integer_ratio()
    right_numerator, right_denominator = denominator.as_integer_ratio()
    return _rounded_ratio(
        left_numerator * right_denominator,
        left_denominator * right_numerator,
        negative_zero=math.copysign(1.0, numerator) != math.copysign(1.0, denominator),
    )


def square_root(value: float) -> float:
    if value < 0.0:
        raise OptimizerError("Muon square-root operand must be nonnegative")
    return round_binary32(binary32_from_bits(stable_operation_bits("square_root", (_bits(value),))))


def require_matrix(value: FloatTensor, role: str) -> FloatTensor:
    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.dtype(np.float32)
        or value.ndim != _MATRIX_RANK
        or min(value.shape) <= 0
        or not bool(np.isfinite(value).all())
    ):
        raise OptimizerError(f"{role} must be a nonempty finite binary32 matrix")
    return np.array(value, dtype=np.float32, order="C", copy=True)
