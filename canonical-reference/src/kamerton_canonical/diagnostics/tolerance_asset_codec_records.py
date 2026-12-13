"""Closed typed-row reconstruction for graph TOL-001 JSON assets."""

import re
from typing import Any, cast

import numpy as np

from ..configuration.json_fields import (
    require_closed_fields,
    require_nonempty_string,
    require_nonnegative_finite,
)
from ..data_type import Float64Tensor, immutable_float64_tensor, require_numeric_mode
from ..errors import CanonicalReferenceError
from .elementary_envelope import (
    ElementaryEvaluationDtype,
    ElementaryFunctionFamily,
    ElementaryRouteEnvelopeRequirement,
    ElementaryUlpCoefficient,
)
from .tolerance_asset_records import (
    ComparisonToleranceAsset,
    DependencyToleranceRow,
    GenerationRouteContribution,
    IntrinsicReductionFloor,
    StoreFloor,
    TolerancePhase,
)
from .tolerance_checks import Bfloat16DiscreteGate, ReductionTolerance

_CANONICAL_DECIMAL = re.compile(r"(?:0|[1-9][0-9]*)\Z", flags=re.ASCII)
_UINT64_MAXIMUM = 0xFFFF_FFFF_FFFF_FFFF


closed_record = require_closed_fields
string_value = require_nonempty_string


def _integer(value: object, role: str, *, positive: bool = False) -> int:
    if type(value) is not int or (positive and value <= 0) or (not positive and value < 0):
        qualifier = "positive" if positive else "nonnegative"
        raise CanonicalReferenceError(f"{role} must be a {qualifier} non-boolean integer")
    return value


def _decimal(
    value: object, role: str, *, positive: bool = False, maximum: int | None = None
) -> int:
    if type(value) is not str or _CANONICAL_DECIMAL.fullmatch(value) is None:
        raise CanonicalReferenceError(f"{role} must be canonical unsigned decimal text")
    result = int(value)
    if (positive and result == 0) or (maximum is not None and result > maximum):
        raise CanonicalReferenceError(f"{role} is outside its unsigned range")
    return result


def _number(value: object, role: str, *, optional: bool = False) -> float | None:
    if value is None and optional:
        return None
    return require_nonnegative_finite(value, role, message="must be a finite nonnegative number")


def _string_tuple(value: object, role: str) -> tuple[str, ...]:
    if type(value) is not list:
        raise CanonicalReferenceError(f"{role} must be an array")
    result = tuple(string_value(item, role) for item in value)
    if len(set(result)) != len(result):
        raise CanonicalReferenceError(f"{role} must not contain duplicates")
    return result


def _shape(value: object, role: str = "comparison shape") -> tuple[int, ...]:
    if type(value) is not list:
        raise CanonicalReferenceError(f"{role} must be an integer array")
    return tuple(_integer(item, f"{role} dimension", positive=True) for item in value)


def _tensor(
    value: object,
    shape: tuple[int, ...],
    role: str,
    *,
    nonnegative: bool = True,
) -> Float64Tensor:
    if isinstance(value, bool) or not isinstance(value, (list, int, float)):
        raise CanonicalReferenceError(f"{role} must be a finite numeric tensor")
    try:
        tensor = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise CanonicalReferenceError(f"{role} must be a finite numeric tensor") from error
    if (
        tensor.shape != shape
        or not bool(np.isfinite(tensor).all())
        or (nonnegative and bool(np.any(tensor < 0.0)))
    ):
        raise CanonicalReferenceError(f"{role} has an invalid shape or value")
    return immutable_float64_tensor(tensor)


def _boolean(value: object, role: str) -> bool:
    if type(value) is not bool:
        raise CanonicalReferenceError(f"{role} must be a boolean")
    return value


def _reduction(value: object, shape: tuple[int, ...]) -> ReductionTolerance:
    document = closed_record(value, ReductionTolerance, "local_reduction")
    return ReductionTolerance(
        site=string_value(document["site"], "reduction site"),
        operation_family=string_value(document["operation_family"], "reduction operation family"),
        signed_result_norm=cast(float, _number(document["signed_result_norm"], "signed norm")),
        absolute_term_sum_norm=cast(
            float, _number(document["absolute_term_sum_norm"], "absolute sum norm")
        ),
        reduction_extent=_integer(document["reduction_extent"], "reduction extent", positive=True),
        reference_depth=_integer(document["reference_depth"], "reference depth"),
        tensor_kappa2=_number(document["tensor_kappa2"], "tensor kappa2", optional=True),
        exact_zero_reduction=_boolean(document["exact_zero_reduction"], "exact zero reduction"),
        binary64_unit_roundoff=cast(
            float, _number(document["binary64_unit_roundoff"], "binary64 unit roundoff")
        ),
        binary32_unit_roundoff=cast(
            float, _number(document["binary32_unit_roundoff"], "binary32 unit roundoff")
        ),
        order_divergence_factor=_integer(
            document["order_divergence_factor"], "order divergence factor", positive=True
        ),
        reference_relative=_number(
            document["reference_relative"], "reference relative", optional=True
        ),
        engine_relative=_number(document["engine_relative"], "engine relative", optional=True),
        relative_accumulation_limit=_number(
            document["relative_accumulation_limit"], "relative accumulation limit", optional=True
        ),
        absolute_near_zero_guard=cast(
            float, _number(document["absolute_near_zero_guard"], "near-zero guard")
        ),
        per_coordinate_absolute_limits=cast(
            Any, _tensor(document["per_coordinate_absolute_limits"], shape, "coordinate limits")
        ),
        physical_reason_ids=_string_tuple(document["physical_reason_ids"], "reduction reasons"),
    )


def _gate(value: object) -> Bfloat16DiscreteGate | None:
    if value is None:
        return None
    document = closed_record(value, Bfloat16DiscreteGate, "bfloat16_discrete_gate")
    return Bfloat16DiscreteGate(
        tensor_kappa2=_number(document["tensor_kappa2"], "gate kappa2", optional=True),
        exact_zero_reduction=_boolean(document["exact_zero_reduction"], "gate exact zero"),
        reduction_extent=_integer(document["reduction_extent"], "gate extent", positive=True),
        element_count=_decimal(
            document["element_count"], "gate element count", positive=True, maximum=_UINT64_MAXIMUM
        ),
        allowed_fraction=cast(float, _number(document["allowed_fraction"], "allowed fraction")),
        allowed_fraction_numerator=_decimal(
            document["allowed_fraction_numerator"], "allowed numerator"
        ),
        allowed_fraction_denominator=_decimal(
            document["allowed_fraction_denominator"], "allowed denominator", positive=True
        ),
        maximum_discriminating_fraction=cast(
            float, _number(document["maximum_discriminating_fraction"], "discriminating fraction")
        ),
        permitted_count=_decimal(
            document["permitted_count"], "permitted count", maximum=_UINT64_MAXIMUM
        ),
        maximum_non_exempt_code_distance=_integer(
            document["maximum_non_exempt_code_distance"], "code distance", positive=True
        ),
        physical_reason_ids=_string_tuple(document["physical_reason_ids"], "gate reasons"),
    )


def _dependency(value: object) -> DependencyToleranceRow:
    document = closed_record(value, DependencyToleranceRow, "dependency")
    return DependencyToleranceRow(
        source_comparison_id=string_value(document["source_comparison_id"], "dependency source"),
        source_absolute_floor=cast(
            float, _number(document["source_absolute_floor"], "dependency source floor")
        ),
        amplification_factor=cast(
            float, _number(document["amplification_factor"], "dependency amplification")
        ),
        propagated_absolute_floor=cast(
            float, _number(document["propagated_absolute_floor"], "dependency propagated floor")
        ),
        physical_reason_id=string_value(document["physical_reason_id"], "dependency reason"),
    )


def _intrinsic(value: object) -> IntrinsicReductionFloor:
    document = closed_record(value, IntrinsicReductionFloor, "intrinsic reduction floor")
    reduction_document = closed_record(
        document["reduction_tolerance"], ReductionTolerance, "intrinsic reduction tolerance"
    )
    reduction_shape = np.asarray(reduction_document["per_coordinate_absolute_limits"]).shape
    return IntrinsicReductionFloor(
        reduction_site=string_value(document["reduction_site"], "intrinsic reduction site"),
        reduction_tolerance=_reduction(document["reduction_tolerance"], reduction_shape),
        amplification_factor=cast(
            float, _number(document["amplification_factor"], "intrinsic amplification")
        ),
        propagated_absolute_floor=cast(
            float, _number(document["propagated_absolute_floor"], "intrinsic floor")
        ),
        physical_reason_id=string_value(document["physical_reason_id"], "intrinsic reason"),
    )


def comparison_from_json(value: object) -> ComparisonToleranceAsset:
    """Reconstruct one closed graph comparison row."""

    document = closed_record(value, ComparisonToleranceAsset, "comparison")
    shape = _shape(document["shape"])
    floor_document = closed_record(document["store_floor"], StoreFloor, "store_floor")
    for field_name in (
        "dependencies",
        "intrinsic_reduction_floors",
        "cancellation_exempt_flat_indices",
    ):
        if type(document[field_name]) is not list:
            raise CanonicalReferenceError(f"comparison {field_name} must be an array")
    floor = StoreFloor(
        store_site=string_value(floor_document["store_site"], "store site"),
        numeric_mode=require_numeric_mode(floor_document["numeric_mode"]),
        per_coordinate_absolute_quantums=cast(
            Any, _tensor(floor_document["per_coordinate_absolute_quantums"], shape, "quantums")
        ),
        absolute_quantum_norm=cast(
            float, _number(floor_document["absolute_quantum_norm"], "quantum norm")
        ),
        physical_reason_id=string_value(floor_document["physical_reason_id"], "store reason"),
    )
    return ComparisonToleranceAsset(
        comparison_id=string_value(document["comparison_id"], "comparison ID"),
        shape=shape,
        numeric_mode=require_numeric_mode(document["numeric_mode"]),
        local_reduction=_reduction(document["local_reduction"], shape),
        store_floor=floor,
        intrinsic_reduction_floors=tuple(
            _intrinsic(item) for item in cast(list[object], document["intrinsic_reduction_floors"])
        ),
        dependencies=tuple(
            _dependency(item) for item in cast(list[object], document["dependencies"])
        ),
        relative_accumulation_limit=_number(
            document["relative_accumulation_limit"], "relative limit", optional=True
        ),
        concrete_absolute_floor=cast(
            float, _number(document["concrete_absolute_floor"], "absolute floor")
        ),
        per_coordinate_concrete_absolute_floors=cast(
            Any,
            _tensor(
                document["per_coordinate_concrete_absolute_floors"],
                shape,
                "coordinate concrete floors",
            ),
        ),
        bfloat16_discrete_gate=_gate(document["bfloat16_discrete_gate"]),
        cancellation_exempt_flat_indices=tuple(
            _decimal(item, "cancellation exemption", maximum=_UINT64_MAXIMUM)
            for item in cast(list[object], document["cancellation_exempt_flat_indices"])
        ),
        physical_reason_ids=_string_tuple(document["physical_reason_ids"], "comparison reasons"),
    )


def _family(value: object) -> ElementaryFunctionFamily:
    if value not in ("division", "exp", "log", "reciprocal", "sqrt"):
        raise CanonicalReferenceError("elementary function family is unsupported")
    return value


def _dtype(value: object) -> ElementaryEvaluationDtype:
    if value not in ("binary32", "binary64"):
        raise CanonicalReferenceError("elementary evaluation dtype is unsupported")
    return value


def _coefficient(value: object) -> ElementaryUlpCoefficient:
    document = closed_record(value, ElementaryUlpCoefficient, "elementary ULP coefficient")
    return ElementaryUlpCoefficient(
        evaluation_dtype=_dtype(document["evaluation_dtype"]),
        result_quantum_norm=cast(
            float, _number(document["result_quantum_norm"], "route result quantum")
        ),
        propagation_coefficient=cast(
            float, _number(document["propagation_coefficient"], "route propagation coefficient")
        ),
        absolute_contribution_per_ulp=cast(
            float, _number(document["absolute_contribution_per_ulp"], "route contribution per ULP")
        ),
    )


def route_requirement_from_json(value: object) -> ElementaryRouteEnvelopeRequirement:
    """Reconstruct one complete open candidate-route function."""

    document = closed_record(value, ElementaryRouteEnvelopeRequirement, "route requirement")
    coefficients = document["ulp_coefficients"]
    if type(coefficients) is not list:
        raise CanonicalReferenceError("route ULP coefficients must be an array")
    overlap = document["base_floor_overlap_reason_id"]
    return ElementaryRouteEnvelopeRequirement(
        requirement_id=string_value(document["requirement_id"], "route requirement ID"),
        route_id=string_value(document["route_id"], "route ID"),
        function_family=_family(document["function_family"]),
        target_comparison_id=string_value(document["target_comparison_id"], "route target"),
        ulp_coefficients=tuple(_coefficient(item) for item in coefficients),
        catalog_series_id=string_value(document["catalog_series_id"], "route catalog series"),
        physical_reason_id=string_value(document["physical_reason_id"], "route reason"),
        base_floor_overlap_reason_id=(
            None if overlap is None else string_value(overlap, "route base overlap reason")
        ),
    )


def generation_contribution_from_json(value: object) -> GenerationRouteContribution:
    """Reconstruct one fully resolved canonical-side elementary witness contribution."""

    document = closed_record(value, GenerationRouteContribution, "generation route contribution")
    shape = _shape(document["shape"], "generation route shape")
    return GenerationRouteContribution(
        contribution_id=string_value(document["contribution_id"], "generation contribution ID"),
        route_id=string_value(document["route_id"], "generation route ID"),
        function_family=_family(document["function_family"]),
        target_comparison_id=string_value(document["target_comparison_id"], "generation target"),
        witness_implementation_identity=string_value(
            document["witness_implementation_identity"], "generation witness identity"
        ),
        evaluation_dtype=_dtype(document["evaluation_dtype"]),
        shape=shape,
        correctly_rounded_result=_tensor(
            document["correctly_rounded_result"],
            shape,
            "correctly rounded result",
            nonnegative=False,
        ),
        observed_absolute_error=_tensor(
            document["observed_absolute_error"], shape, "observed absolute error"
        ),
        correct_rounding_half_ulp=_tensor(
            document["correct_rounding_half_ulp"], shape, "correct-rounding half ULP"
        ),
        absolute_error_bound_norm=cast(
            float, _number(document["absolute_error_bound_norm"], "generation error norm")
        ),
        propagation_coefficient=cast(
            float,
            _number(document["propagation_coefficient"], "generation propagation coefficient"),
        ),
        propagated_absolute_floor=cast(
            float, _number(document["propagated_absolute_floor"], "generation propagated floor")
        ),
        physical_reason_id=string_value(document["physical_reason_id"], "generation reason"),
    )


def phase_from_json(value: object) -> TolerancePhase:
    if value not in ("canonical_forward_v1", "canonical_backward_v1"):
        raise CanonicalReferenceError("tolerance asset phase is unknown")
    return value


__all__ = [
    "closed_record",
    "comparison_from_json",
    "generation_contribution_from_json",
    "phase_from_json",
    "route_requirement_from_json",
    "string_value",
]
