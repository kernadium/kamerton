"""Canonical-only TOL-001 accumulation and bf16 bound arithmetic."""

import math
from typing import Final

import numpy as np

from ..data_type import Float64Tensor, immutable_float64_tensor
from ..errors import CanonicalReferenceError
from ..kernels.operators import ReductionTrace
from .norm2 import upper_bound_norm2, upper_bound_norm2_ratio, upper_bound_product, upper_bound_sum
from .tolerance_checks import (
    _ABSOLUTE_NEAR_ZERO_REASON_ID,
    _ORDER_DIVERGENCE_FACTOR,
    _REDUCTION_ACCUMULATION_REASON_ID,
    AbsoluteLimit,
    AbsoluteLimitDependency,
    Bfloat16DiscreteGate,
    NamedAbsoluteFloor,
    ReductionTolerance,
    _positive_integer,
    _reason_id,
    compose_absolute_limit,
    derive_bfloat16_discrete_gate,
)

_BINARY64_UNIT_ROUNDOFF: Final = 2.0**-53
_BINARY32_UNIT_ROUNDOFF: Final = 2.0**-24


def _validated_reduction_trace(
    trace: ReductionTrace,
) -> tuple[Float64Tensor, Float64Tensor, int]:
    if type(trace) is not ReductionTrace:
        raise CanonicalReferenceError("trace must be an exact ReductionTrace")
    _reason_id(trace.site, "trace site")
    _reason_id(trace.operation_family, "trace operation family")
    signed_result = trace.signed_result
    absolute_term_sum = trace.absolute_term_sum
    valid_arrays = (
        type(signed_result) is np.ndarray
        and type(absolute_term_sum) is np.ndarray
        and signed_result.dtype == np.dtype(np.float64)
        and absolute_term_sum.dtype == np.dtype(np.float64)
        and signed_result.shape == absolute_term_sum.shape
        and signed_result.size > 0
        and not signed_result.flags.writeable
        and not absolute_term_sum.flags.writeable
    )
    if not valid_arrays:
        raise CanonicalReferenceError(
            "reduction trace tensors must be immutable same-shape nonempty binary64 arrays"
        )
    if not bool(np.isfinite(signed_result).all()) or not bool(np.isfinite(absolute_term_sum).all()):
        raise CanonicalReferenceError("reduction trace tensors must be finite")
    if bool(np.any(absolute_term_sum < 0.0)):
        raise CanonicalReferenceError("absolute_term_sum must be nonnegative")
    if bool(np.any(absolute_term_sum < np.abs(signed_result))):
        raise CanonicalReferenceError("absolute_term_sum must bound the absolute signed result")
    return (
        signed_result,
        absolute_term_sum,
        _positive_integer(trace.reduction_extent, "reduction_extent"),
    )


def _absolute_accumulation_bounds(
    absolute_term_sum: Float64Tensor,
    absolute_term_sum_norm: float,
    reduction_extent: int,
    reference_depth: int,
) -> tuple[float, Float64Tensor]:
    accumulation_scale = upper_bound_sum(
        upper_bound_product(
            _BINARY64_UNIT_ROUNDOFF,
            reference_depth,
            "reference accumulation scale",
        ),
        upper_bound_product(
            _BINARY32_UNIT_ROUNDOFF,
            reduction_extent,
            "engine accumulation scale",
        ),
        "combined accumulation scale",
    )
    absolute_factor = upper_bound_product(
        _ORDER_DIVERGENCE_FACTOR,
        accumulation_scale,
        "absolute accumulation factor",
    )
    near_zero_guard = upper_bound_product(
        absolute_term_sum_norm,
        absolute_factor,
        "absolute near-zero guard",
    )
    coordinate_limits = absolute_term_sum * absolute_factor
    coordinate_limits = np.where(
        (absolute_term_sum == 0.0) | (absolute_factor == 0.0),
        0.0,
        np.nextafter(coordinate_limits, np.inf),
    )
    if not bool(np.isfinite(coordinate_limits).all()):
        raise CanonicalReferenceError("coordinate accumulation limits must remain finite")
    return near_zero_guard, immutable_float64_tensor(coordinate_limits)


def _relative_accumulation_bounds(
    tensor_kappa2: float | None,
    reference_depth: int,
    reduction_extent: int,
) -> tuple[float | None, float | None, float | None]:
    if tensor_kappa2 is None:
        return None, None, None
    reference_relative = upper_bound_product(
        upper_bound_product(
            tensor_kappa2,
            _BINARY64_UNIT_ROUNDOFF,
            "reference relative accumulation",
        ),
        reference_depth,
        "reference relative accumulation",
    )
    engine_relative = upper_bound_product(
        upper_bound_product(
            tensor_kappa2,
            _BINARY32_UNIT_ROUNDOFF,
            "engine relative accumulation",
        ),
        reduction_extent,
        "engine relative accumulation",
    )
    relative_limit = upper_bound_product(
        _ORDER_DIVERGENCE_FACTOR,
        upper_bound_sum(
            reference_relative,
            engine_relative,
            "combined relative accumulation",
        ),
        "relative accumulation limit",
    )
    return reference_relative, engine_relative, relative_limit


def derive_reduction_tolerance(trace: ReductionTrace) -> ReductionTolerance:
    """Derive TOL-001 reduction limits solely from one validated canonical trace."""

    signed_result, absolute_term_sum, reduction_extent = _validated_reduction_trace(trace)
    signed_result_norm = upper_bound_norm2(signed_result, "signed_result")
    absolute_term_sum_norm = upper_bound_norm2(absolute_term_sum, "absolute_term_sum")
    reference_depth = (reduction_extent - 1).bit_length()
    absolute_near_zero_guard, per_coordinate_absolute_limits = _absolute_accumulation_bounds(
        absolute_term_sum,
        absolute_term_sum_norm,
        reduction_extent,
        reference_depth,
    )
    exact_zero_reduction = signed_result_norm == 0.0 and absolute_term_sum_norm == 0.0
    tensor_kappa2 = (
        None
        if signed_result_norm == 0.0
        else upper_bound_norm2_ratio(
            absolute_term_sum,
            signed_result,
            "tensor kappa2",
        )
    )
    reference_relative, engine_relative, relative_accumulation_limit = (
        _relative_accumulation_bounds(tensor_kappa2, reference_depth, reduction_extent)
    )
    derived_values = (
        absolute_near_zero_guard,
        *(() if tensor_kappa2 is None else (tensor_kappa2,)),
        *(() if reference_relative is None else (reference_relative,)),
        *(() if engine_relative is None else (engine_relative,)),
        *(() if relative_accumulation_limit is None else (relative_accumulation_limit,)),
    )
    if not all(math.isfinite(value) and value >= 0.0 for value in derived_values):
        raise CanonicalReferenceError(
            "reduction tolerance derivation must remain finite and nonnegative"
        )
    return ReductionTolerance(
        site=trace.site,
        operation_family=trace.operation_family,
        signed_result_norm=signed_result_norm,
        absolute_term_sum_norm=absolute_term_sum_norm,
        reduction_extent=reduction_extent,
        reference_depth=reference_depth,
        tensor_kappa2=tensor_kappa2,
        exact_zero_reduction=exact_zero_reduction,
        binary64_unit_roundoff=_BINARY64_UNIT_ROUNDOFF,
        binary32_unit_roundoff=_BINARY32_UNIT_ROUNDOFF,
        order_divergence_factor=_ORDER_DIVERGENCE_FACTOR,
        reference_relative=reference_relative,
        engine_relative=engine_relative,
        relative_accumulation_limit=relative_accumulation_limit,
        absolute_near_zero_guard=absolute_near_zero_guard,
        per_coordinate_absolute_limits=per_coordinate_absolute_limits,
        physical_reason_ids=(
            _REDUCTION_ACCUMULATION_REASON_ID,
            _ABSOLUTE_NEAR_ZERO_REASON_ID,
        ),
    )


__all__ = [
    "AbsoluteLimit",
    "AbsoluteLimitDependency",
    "Bfloat16DiscreteGate",
    "NamedAbsoluteFloor",
    "ReductionTolerance",
    "compose_absolute_limit",
    "derive_bfloat16_discrete_gate",
    "derive_reduction_tolerance",
]
