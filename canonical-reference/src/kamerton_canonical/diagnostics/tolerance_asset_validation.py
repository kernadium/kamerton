"""Structural validation for decoded graph-phase tolerance assets."""

import math

import numpy as np

from ..data_type import Float64Tensor, immutable_float64_tensor
from ..errors import CanonicalReferenceError
from .elementary_envelope import validate_elementary_route_requirement
from .norm2 import norm2_is_covered, upper_bound_norm2, upper_bound_product
from .tolerance_asset_records import (
    STRICT_GRAPH_MATH_IDENTITY,
    ComparisonToleranceAsset,
    GenerationRouteContribution,
    GraphPhaseToleranceAsset,
)
from .tolerance_checks import compose_absolute_limit, derive_bfloat16_discrete_gate


def _directed_add(left: Float64Tensor, right: Float64Tensor) -> Float64Tensor:
    result = left + right
    return immutable_float64_tensor(
        np.where(
            (left == 0.0) & (right == 0.0),
            0.0,
            np.nextafter(result, np.inf),
        )
    )


def _comparison_ids(asset: GraphPhaseToleranceAsset) -> tuple[str, ...]:
    if asset.asset_version != "tol001_graph_phase_asset_v1":
        raise CanonicalReferenceError("tolerance asset version is unsupported")
    if asset.tolerance_decision_id != "TOL-001":
        raise CanonicalReferenceError("tolerance asset decision binding is invalid")
    comparison_ids = tuple(item.comparison_id for item in asset.comparisons)
    if not comparison_ids or len(set(comparison_ids)) != len(comparison_ids):
        raise CanonicalReferenceError("tolerance asset comparison IDs must be unique and nonempty")
    return comparison_ids


def _generation_routes(
    asset: GraphPhaseToleranceAsset, comparison_ids: tuple[str, ...]
) -> dict[str, list[GenerationRouteContribution]]:
    generation_ids: set[str] = set()
    generation_by_target: dict[str, list[GenerationRouteContribution]] = {}
    for contribution in asset.generation_route_contributions:
        if type(contribution) is not GenerationRouteContribution:
            raise CanonicalReferenceError("generation route contribution has the wrong type")
        arrays = (
            contribution.correctly_rounded_result,
            contribution.observed_absolute_error,
            contribution.correct_rounding_half_ulp,
        )
        if (
            contribution.contribution_id in generation_ids
            or not contribution.contribution_id.startswith(f"{asset.phase}:")
            or contribution.target_comparison_id not in comparison_ids
            or contribution.function_family not in ("division", "exp", "log", "reciprocal", "sqrt")
            or contribution.witness_implementation_identity != STRICT_GRAPH_MATH_IDENTITY
            or contribution.evaluation_dtype != "binary64"
            or contribution.physical_reason_id != "canonical_generation_elementary_witness"
            or any(array.shape != contribution.shape for array in arrays)
            or any(not bool(np.isfinite(array).all()) for array in arrays)
            or bool(np.any(contribution.observed_absolute_error < 0.0))
            or bool(np.any(contribution.correct_rounding_half_ulp < 0.0))
        ):
            raise CanonicalReferenceError("generation route contribution is invalid")
        error_coordinates = _directed_add(
            contribution.observed_absolute_error,
            contribution.correct_rounding_half_ulp,
        )
        if contribution.absolute_error_bound_norm != upper_bound_norm2(
            error_coordinates, "generation route absolute error"
        ) or contribution.propagated_absolute_floor != upper_bound_product(
            contribution.absolute_error_bound_norm,
            contribution.propagation_coefficient,
            "generation route propagated floor",
        ):
            raise CanonicalReferenceError(
                "generation route contribution arithmetic is inconsistent"
            )
        generation_ids.add(contribution.contribution_id)
        generation_by_target.setdefault(contribution.target_comparison_id, []).append(contribution)
    return generation_by_target


def _validate_comparison_identity(item: ComparisonToleranceAsset) -> None:
    if item.store_floor.store_site != item.comparison_id:
        raise CanonicalReferenceError("comparison and store-floor sites disagree")
    if item.numeric_mode != item.store_floor.numeric_mode:
        raise CanonicalReferenceError("comparison and store-floor modes disagree")
    if item.local_reduction.site != item.comparison_id:
        raise CanonicalReferenceError("comparison and local reduction sites disagree")
    if not norm2_is_covered(
        item.store_floor.absolute_quantum_norm,
        item.store_floor.per_coordinate_absolute_quantums,
        "store coordinate quantums",
    ):
        raise CanonicalReferenceError("store quantum norm underbounds its coordinate quantums")
    if not norm2_is_covered(
        item.concrete_absolute_floor,
        item.per_coordinate_concrete_absolute_floors,
        "comparison coordinate floors",
    ):
        raise CanonicalReferenceError("comparison floor underbounds its coordinate L2 floor")


def _validate_intrinsic_floors(item: ComparisonToleranceAsset) -> None:
    intrinsic_sites: set[str] = set()
    for intrinsic in item.intrinsic_reduction_floors:
        if (
            intrinsic.reduction_site in intrinsic_sites
            or intrinsic.reduction_tolerance.site != intrinsic.reduction_site
            or intrinsic.propagated_absolute_floor
            != upper_bound_product(
                intrinsic.reduction_tolerance.absolute_near_zero_guard,
                intrinsic.amplification_factor,
                "intrinsic reduction propagated floor",
            )
        ):
            raise CanonicalReferenceError("intrinsic reduction floor is duplicate or inconsistent")
        intrinsic_sites.add(intrinsic.reduction_site)


def _validate_dependencies(item: ComparisonToleranceAsset, resolved: dict[str, float]) -> None:
    dependency_sites: set[str] = set()
    for dependency in item.dependencies:
        source_floor = resolved.get(dependency.source_comparison_id)
        if (
            dependency.source_comparison_id in dependency_sites
            or source_floor is None
            or not math.isclose(
                dependency.source_absolute_floor, source_floor, rel_tol=0.0, abs_tol=0.0
            )
            or dependency.propagated_absolute_floor
            != upper_bound_product(
                dependency.source_absolute_floor,
                dependency.amplification_factor,
                "dependency propagated floor",
            )
        ):
            raise CanonicalReferenceError("comparison dependency is unresolved or inconsistent")
        dependency_sites.add(dependency.source_comparison_id)


def _validate_comparison_equation(
    item: ComparisonToleranceAsset,
    generations: list[GenerationRouteContribution],
) -> None:
    composed = compose_absolute_limit(
        item.local_reduction.absolute_near_zero_guard,
        absolute_floors=(
            (item.store_floor.physical_reason_id, item.store_floor.absolute_quantum_norm),
            *(
                (row.physical_reason_id, row.propagated_absolute_floor)
                for row in item.intrinsic_reduction_floors
            ),
            *((row.physical_reason_id, row.propagated_absolute_floor) for row in generations),
        ),
        dependencies=tuple(
            (
                row.source_comparison_id,
                row.source_absolute_floor,
                row.amplification_factor,
            )
            for row in item.dependencies
        ),
    )
    expected_coordinates = _directed_add(
        item.local_reduction.per_coordinate_absolute_limits,
        item.store_floor.per_coordinate_absolute_quantums,
    )
    for propagated in (
        *(row.propagated_absolute_floor for row in item.dependencies),
        *(row.propagated_absolute_floor for row in item.intrinsic_reduction_floors),
        *(row.propagated_absolute_floor for row in generations),
    ):
        expected_coordinates = _directed_add(
            expected_coordinates,
            immutable_float64_tensor(np.full(item.shape, propagated, dtype=np.float64)),
        )
    if not np.array_equal(item.per_coordinate_concrete_absolute_floors, expected_coordinates):
        raise CanonicalReferenceError("comparison coordinate equation bound is inconsistent")
    expected_concrete = max(
        composed.absolute_limit,
        upper_bound_norm2(expected_coordinates, "comparison coordinate equation bound"),
    )
    if item.concrete_absolute_floor != expected_concrete:
        raise CanonicalReferenceError("comparison scalar equation bound is inconsistent")


def _validate_comparison_gate(item: ComparisonToleranceAsset) -> None:
    if item.numeric_mode == "bf16":
        expected_gate = derive_bfloat16_discrete_gate(
            tensor_kappa2=item.local_reduction.tensor_kappa2,
            exact_zero_reduction=item.local_reduction.exact_zero_reduction,
            reduction_extent=item.local_reduction.reduction_extent,
            element_count=math.prod(item.shape),
        )
        if item.bfloat16_discrete_gate != expected_gate:
            raise CanonicalReferenceError("bf16 comparison has an inconsistent discrete gate")
        expected_exemptions = tuple(
            int(index)
            for index in np.flatnonzero(
                (
                    item.per_coordinate_concrete_absolute_floors
                    > 2.0 * item.store_floor.per_coordinate_absolute_quantums
                ).reshape(-1)
            )
        )
        if item.cancellation_exempt_flat_indices != expected_exemptions:
            raise CanonicalReferenceError("bf16 cancellation exemptions are inconsistent")
    elif item.bfloat16_discrete_gate is not None or item.cancellation_exempt_flat_indices:
        raise CanonicalReferenceError("fp32 comparison cannot carry a bf16 gate or exemption")
    if any(index >= math.prod(item.shape) for index in item.cancellation_exempt_flat_indices):
        raise CanonicalReferenceError("cancellation exemption is outside the tensor")


def _validated_comparisons(
    asset: GraphPhaseToleranceAsset,
    generation_by_target: dict[str, list[GenerationRouteContribution]],
) -> dict[str, float]:
    resolved: dict[str, float] = {}
    for item in asset.comparisons:
        _validate_comparison_identity(item)
        _validate_intrinsic_floors(item)
        _validate_dependencies(item, resolved)
        _validate_comparison_equation(item, generation_by_target.get(item.comparison_id, []))
        _validate_comparison_gate(item)
        resolved[item.comparison_id] = item.concrete_absolute_floor
    return resolved


def _validate_route_inventory(asset: GraphPhaseToleranceAsset, resolved: dict[str, float]) -> None:
    route_ids: set[str] = set()
    route_keys: set[tuple[str, str, str]] = set()
    for route in asset.route_envelope_requirements:
        validate_elementary_route_requirement(route)
        key = (route.route_id, route.target_comparison_id, route.function_family)
        if (
            key in route_keys
            or route.requirement_id in route_ids
            or not route.requirement_id.startswith(f"{asset.phase}:")
            or route.target_comparison_id not in resolved
            or tuple(item.evaluation_dtype for item in route.ulp_coefficients)
            != ("binary32", "binary64")
            or route.base_floor_overlap_reason_id is not None
        ):
            raise CanonicalReferenceError("route envelope requirement is duplicate or invalid")
        route_keys.add(key)
        route_ids.add(route.requirement_id)
    generation_keys = {
        (item.route_id, item.target_comparison_id, item.function_family)
        for item in asset.generation_route_contributions
    }
    if route_keys != generation_keys:
        raise CanonicalReferenceError(
            "candidate and generation elementary route inventories disagree"
        )


def validate_tolerance_asset(asset: GraphPhaseToleranceAsset) -> None:
    """Validate identities, closure relationships, and derived arithmetic after decoding."""

    comparison_ids = _comparison_ids(asset)
    generation_by_target = _generation_routes(asset, comparison_ids)
    resolved = _validated_comparisons(asset, generation_by_target)
    _validate_route_inventory(asset, resolved)
