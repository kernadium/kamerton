"""Fixed A/P/F binary32 reductions and T (H2 GEMM tie) profile for tolerance evidence only."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..data_type import Float64Tensor, immutable_float64_tensor
from ..data_type.binary32 import fused_multiply_add_binary32_bits
from ..errors import CanonicalReferenceError

type ToleranceProfile = Literal["A", "P", "F", "T"]
type _Binary32Tensor = NDArray[np.float32]

TOLERANCE_PROFILES: tuple[ToleranceProfile, ...] = ("A", "P", "F", "T")
_MATRIX_RANK = 2


@dataclass(frozen=True, slots=True)
class ToleranceRmsForward:
    """Wide reference carriers whose values already passed the specified FP32 stores."""

    squares: Float64Tensor
    square_sum: Float64Tensor
    mean_square: Float64Tensor
    root_argument: Float64Tensor
    root: Float64Tensor
    inverse: Float64Tensor
    normalized: Float64Tensor


def require_tolerance_profile(value: str) -> ToleranceProfile:
    """Refuse an open-ended recipe or an implicit default."""
    if type(value) is not str or value not in TOLERANCE_PROFILES:
        raise CanonicalReferenceError("tolerance profile must be exactly A, P, F or T")
    return value


def _require_binary32_profile(profile: ToleranceProfile) -> None:
    if profile == "T":
        raise CanonicalReferenceError(
            "tolerance profile T uses binary64 H2 arithmetic, not binary32 reductions"
        )


def _binary32(value: Float64Tensor) -> _Binary32Tensor:
    result = np.asarray(value, dtype=np.float32)
    if not np.all(np.isfinite(result)):
        raise CanonicalReferenceError("tolerance binary32 arithmetic requires finite operands")
    return result


def _reduction(terms: _Binary32Tensor, profile: ToleranceProfile) -> _Binary32Tensor:
    """Reduce leading logical terms; F deliberately retains A's non-FMA RMS order."""
    if profile != "P":
        result = np.zeros(terms.shape[1:], dtype=np.float32)
        for term in terms:
            result = np.add(result, term, dtype=np.float32)
        return result
    current = terms
    while current.shape[0] > 1:
        paired_count = current.shape[0] // 2
        paired = np.add(
            current[: 2 * paired_count : 2],
            current[1 : 2 * paired_count : 2],
            dtype=np.float32,
        )
        current = np.concatenate((paired, current[-1:]), axis=0) if current.shape[0] % 2 else paired
    return np.array(current[0], dtype=np.float32, copy=True)


def _fused_dot(left: _Binary32Tensor, right: _Binary32Tensor) -> _Binary32Tensor:
    """One exact fused MAC per logical contraction index, in ascending order."""
    left_words, right_words = left.view(np.uint32), right.view(np.uint32)
    output = np.zeros((left.shape[0], right.shape[1]), dtype=np.uint32)
    for row in range(left.shape[0]):
        for column in range(right.shape[1]):
            accumulator = 0
            for index in range(left.shape[1]):
                accumulator = fused_multiply_add_binary32_bits(
                    int(left_words[row, index]), int(right_words[index, column]), accumulator
                )
            output[row, column] = accumulator
    return output.view(np.float32)


def tolerance_dot(
    left: Float64Tensor, right: Float64Tensor, profile: ToleranceProfile
) -> Float64Tensor:
    """Evaluate the frozen GEMM recipe without a vendor reduction or hidden FMA."""
    _require_binary32_profile(profile)
    lhs, rhs = _binary32(left), _binary32(right)
    if lhs.ndim != _MATRIX_RANK or rhs.ndim != _MATRIX_RANK or lhs.shape[1] != rhs.shape[0]:
        raise CanonicalReferenceError("tolerance dot requires matching rank-two operands")
    if any(dimension <= 0 for dimension in (*lhs.shape, *rhs.shape)):
        raise CanonicalReferenceError("tolerance dot dimensions must be positive")
    if profile == "F":
        return immutable_float64_tensor(_fused_dot(lhs, rhs).astype(np.float64))
    if profile == "A":
        output = np.zeros((lhs.shape[0], rhs.shape[1]), dtype=np.float32)
        for index in range(lhs.shape[1]):
            product = np.multiply(lhs[:, index, None], rhs[None, index, :], dtype=np.float32)
            output = np.add(output, product, dtype=np.float32)
    else:
        terms = np.multiply(np.transpose(lhs)[:, :, None], rhs[:, None, :], dtype=np.float32)
        output = _reduction(terms, profile)
    return immutable_float64_tensor(output.astype(np.float64))


def tolerance_rms_forward(
    residual: Float64Tensor, scale: Float64Tensor, epsilon: float, profile: ToleranceProfile
) -> ToleranceRmsForward:
    """Return wide carriers of the selected exact FP32 statistic and output values."""
    _require_binary32_profile(profile)
    source, factor = _binary32(residual), _binary32(scale)
    if source.ndim != _MATRIX_RANK or factor.shape != (source.shape[1],) or source.shape[1] <= 0:
        raise CanonicalReferenceError("tolerance RMS forward shapes differ")
    squares = np.multiply(source, source, dtype=np.float32)
    square_sum = _reduction(np.transpose(squares), profile)
    mean = np.divide(square_sum, np.float32(source.shape[1]), dtype=np.float32)
    argument = np.add(mean, np.float32(epsilon), dtype=np.float32)
    root = np.sqrt(argument, dtype=np.float32)
    inverse = np.divide(np.float32(1), root, dtype=np.float32)
    normalized = np.multiply(source, inverse[:, None], dtype=np.float32)
    normalized = np.multiply(normalized, factor[None, :], dtype=np.float32)
    return ToleranceRmsForward(
        *(
            immutable_float64_tensor(value.astype(np.float64))
            for value in (squares, square_sum, mean, argument, root, inverse, normalized)
        )
    )


def tolerance_rms_backward(
    residual: Float64Tensor,
    scale: Float64Tensor,
    gradient: Float64Tensor,
    inverse: Float64Tensor,
    profile: ToleranceProfile,
) -> tuple[Float64Tensor, Float64Tensor]:
    """Evaluate the pilot-parenthesized RMS reverse, changing only the fixed order."""
    _require_binary32_profile(profile)
    source, factor, adjoint, retained = (
        _binary32(value) for value in (residual, scale, gradient, inverse)
    )
    if (
        source.ndim != _MATRIX_RANK
        or source.shape != adjoint.shape
        or factor.shape != (source.shape[1],)
        or retained.shape != (source.shape[0],)
        or source.shape[1] <= 0
    ):
        raise CanonicalReferenceError("tolerance RMS backward shapes differ")
    scaled = np.multiply(adjoint, factor[None, :], dtype=np.float32)
    terms = np.multiply(scaled, source, dtype=np.float32)
    projection = np.divide(
        _reduction(np.transpose(terms), profile), np.float32(source.shape[1]), dtype=np.float32
    )
    cube = np.multiply(retained, retained, dtype=np.float32)
    cube = np.multiply(cube, retained, dtype=np.float32)
    projected = np.multiply(source, cube[:, None], dtype=np.float32)
    projected = np.multiply(projected, projection[:, None], dtype=np.float32)
    inputs = np.subtract(
        np.multiply(scaled, retained[:, None], dtype=np.float32), projected, dtype=np.float32
    )
    scale_terms = np.multiply(adjoint, source, dtype=np.float32)
    scale_terms = np.multiply(scale_terms, retained[:, None], dtype=np.float32)
    scales = _reduction(scale_terms, profile)
    return (
        immutable_float64_tensor(inputs.astype(np.float64)),
        immutable_float64_tensor(scales.astype(np.float64)),
    )
