"""Shared canonical judge records and bound validation, without graph execution."""

import math
from dataclasses import dataclass
from typing import Final, final

from ..configuration.json_fields import require_nonnegative_finite
from ..data_type import Float64Tensor
from ..errors import CanonicalReferenceError
from .norm2 import upper_bound_product, upper_bound_sum

_ORDER_DIVERGENCE_FACTOR: Final = 2
_BF16_CODE_COUNT: Final = 1 << 16
_DISCRIMINATING_CAP_DENOMINATOR: Final = 8
_MAXIMUM_DISCRIMINATING_FRACTION: Final = 1.0 / _DISCRIMINATING_CAP_DENOMINATOR
_MAXIMUM_NON_EXEMPT_CODE_DISTANCE: Final = 2
_ABSOLUTE_FLOOR_ITEM_COUNT: Final = 2
_DEPENDENCY_ITEM_COUNT: Final = 3

_REDUCTION_ACCUMULATION_REASON_ID: Final = "reduction_accumulation"
_ABSOLUTE_NEAR_ZERO_REASON_ID: Final = "absolute_near_zero_guard"
_BF16_MISMATCH_REASON_ID: Final = "bf16_any_mismatch_fraction"
_BF16_CODE_DISTANCE_REASON_ID: Final = "bf16_non_exempt_code_distance"

type NamedAbsoluteFloor = tuple[str, float]
type AbsoluteLimitDependency = tuple[str, float, float]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ReductionTolerance:
    """Retain every canonical input and derived accumulation limit for one reduction."""

    site: str
    operation_family: str
    signed_result_norm: float
    absolute_term_sum_norm: float
    reduction_extent: int
    reference_depth: int
    tensor_kappa2: float | None
    exact_zero_reduction: bool
    binary64_unit_roundoff: float
    binary32_unit_roundoff: float
    order_divergence_factor: int
    reference_relative: float | None
    engine_relative: float | None
    relative_accumulation_limit: float | None
    absolute_near_zero_guard: float
    per_coordinate_absolute_limits: Float64Tensor
    physical_reason_ids: tuple[str, ...]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class AbsoluteLimit:
    """Retain one additive equation bound and all of its canonical-only inputs."""

    near_zero_guard: float
    named_absolute_floors: tuple[NamedAbsoluteFloor, ...]
    dependencies: tuple[AbsoluteLimitDependency, ...]
    dependency_absolute_limits: tuple[float, ...]
    physical_reason_ids: tuple[str, ...]
    absolute_limit: float


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class Bfloat16DiscreteGate:
    """Retain the discriminating bf16 mismatch gate and its derivation inputs."""

    tensor_kappa2: float | None
    exact_zero_reduction: bool
    reduction_extent: int
    element_count: int
    allowed_fraction: float
    allowed_fraction_numerator: int
    allowed_fraction_denominator: int
    maximum_discriminating_fraction: float
    permitted_count: int
    maximum_non_exempt_code_distance: int
    physical_reason_ids: tuple[str, ...]


def _positive_integer(value: object, role: str) -> int:
    if type(value) is not int or value <= 0:
        raise CanonicalReferenceError(f"{role} must be a positive non-boolean integer")
    return value


def _finite_nonnegative(value: object, role: str) -> float:
    return require_nonnegative_finite(value, role, message="must be a finite nonnegative number")


def _reason_id(value: object, role: str) -> str:
    if type(value) is not str or value == "":
        raise CanonicalReferenceError(f"{role} must be a nonempty reason identifier")
    return value


def compose_absolute_limit(
    near_zero_guard: float,
    *,
    absolute_floors: tuple[NamedAbsoluteFloor, ...],
    dependencies: tuple[AbsoluteLimitDependency, ...],
) -> AbsoluteLimit:
    """Add distinct canonical error contributions into one equation bound."""

    checked_near_zero_guard = _finite_nonnegative(near_zero_guard, "near_zero_guard")
    if type(absolute_floors) is not tuple or type(dependencies) is not tuple:
        raise CanonicalReferenceError("absolute floors and dependencies must be exact tuples")
    checked_floors: list[NamedAbsoluteFloor] = []
    for floor in absolute_floors:
        if type(floor) is not tuple or len(floor) != _ABSOLUTE_FLOOR_ITEM_COUNT:
            raise CanonicalReferenceError("each absolute floor must be a reason and value pair")
        checked_floors.append(
            (
                _reason_id(floor[0], "absolute floor reason"),
                _finite_nonnegative(floor[1], "absolute floor"),
            )
        )
    checked_dependencies: list[AbsoluteLimitDependency] = []
    dependency_absolute_limits: list[float] = []
    for dependency in dependencies:
        if type(dependency) is not tuple or len(dependency) != _DEPENDENCY_ITEM_COUNT:
            raise CanonicalReferenceError(
                "each dependency must carry source ID, absolute limit, and amplification factor"
            )
        source_comparison_id = _reason_id(dependency[0], "dependency source comparison ID")
        source_absolute_limit = _finite_nonnegative(
            dependency[1], "dependency source absolute limit"
        )
        amplification_factor = _finite_nonnegative(dependency[2], "dependency amplification factor")
        dependency_absolute_limit = upper_bound_product(
            source_absolute_limit,
            amplification_factor,
            "propagated dependency absolute limit",
        )
        checked_dependencies.append(
            (source_comparison_id, source_absolute_limit, amplification_factor)
        )
        dependency_absolute_limits.append(dependency_absolute_limit)
    contributions = (
        checked_near_zero_guard,
        *(value for _reason, value in checked_floors),
        *dependency_absolute_limits,
    )
    absolute_limit = 0.0
    for contribution in contributions:
        absolute_limit = upper_bound_sum(
            absolute_limit,
            contribution,
            "composed absolute equation bound",
        )
    return AbsoluteLimit(
        near_zero_guard=checked_near_zero_guard,
        named_absolute_floors=tuple(checked_floors),
        dependencies=tuple(checked_dependencies),
        dependency_absolute_limits=tuple(dependency_absolute_limits),
        physical_reason_ids=(
            _ABSOLUTE_NEAR_ZERO_REASON_ID,
            *(reason for reason, _value in checked_floors),
        ),
        absolute_limit=absolute_limit,
    )


def derive_bfloat16_discrete_gate(
    *,
    tensor_kappa2: float | None,
    exact_zero_reduction: bool,
    reduction_extent: int,
    element_count: int,
) -> Bfloat16DiscreteGate:
    """Derive the bf16 mismatch allowance or refuse a nondiscriminating extent."""

    if type(exact_zero_reduction) is not bool:
        raise CanonicalReferenceError("exact_zero_reduction must be a boolean")
    if exact_zero_reduction:
        if tensor_kappa2 is not None:
            raise CanonicalReferenceError(
                "exact-zero reduction must retain unresolved tensor_kappa2"
            )
        checked_kappa2 = None
    else:
        if tensor_kappa2 is None:
            raise CanonicalReferenceError("bf16 discrete gate requires finite tensor_kappa2")
        checked_kappa2 = _finite_nonnegative(tensor_kappa2, "tensor_kappa2")
        if checked_kappa2 == 0.0:
            raise CanonicalReferenceError("zero bf16 allowance requires exact_zero_reduction")
    checked_extent = _positive_integer(reduction_extent, "reduction_extent")
    checked_element_count = _positive_integer(element_count, "element_count")
    kappa_numerator, kappa_denominator = (
        (0, 1) if checked_kappa2 is None else checked_kappa2.as_integer_ratio()
    )
    allowed_fraction_numerator = _ORDER_DIVERGENCE_FACTOR * kappa_numerator * checked_extent
    allowed_fraction_denominator = kappa_denominator * _BF16_CODE_COUNT
    common_factor = math.gcd(allowed_fraction_numerator, allowed_fraction_denominator)
    allowed_fraction_numerator //= common_factor
    allowed_fraction_denominator //= common_factor
    if allowed_fraction_numerator * _DISCRIMINATING_CAP_DENOMINATOR > allowed_fraction_denominator:
        raise CanonicalReferenceError("bf16_nondiscriminating_at_extent")
    allowed_fraction = allowed_fraction_numerator / allowed_fraction_denominator
    mismatch_numerator = allowed_fraction_numerator * checked_element_count
    permitted_count = (
        mismatch_numerator + allowed_fraction_denominator - 1
    ) // allowed_fraction_denominator
    return Bfloat16DiscreteGate(
        tensor_kappa2=checked_kappa2,
        exact_zero_reduction=exact_zero_reduction,
        reduction_extent=checked_extent,
        element_count=checked_element_count,
        allowed_fraction=allowed_fraction,
        allowed_fraction_numerator=allowed_fraction_numerator,
        allowed_fraction_denominator=allowed_fraction_denominator,
        maximum_discriminating_fraction=_MAXIMUM_DISCRIMINATING_FRACTION,
        permitted_count=permitted_count,
        maximum_non_exempt_code_distance=_MAXIMUM_NON_EXEMPT_CODE_DISTANCE,
        physical_reason_ids=(
            _BF16_MISMATCH_REASON_ID,
            _BF16_CODE_DISTANCE_REASON_ID,
        ),
    )
