"""Canonical-side witnesses and open candidate terms for graph elementary routes."""

from typing import Final

import numpy as np

from ...data_type import Float64Tensor, immutable_float64_tensor
from ...diagnostics.elementary_envelope import (
    ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
    ELEMENTARY_ROUTE_REASON_ID,
    ElementaryRouteEnvelopeRequirement,
    derive_elementary_ulp_coefficient,
)
from ...diagnostics.norm2 import upper_bound_norm2, upper_bound_product
from ...diagnostics.tolerance_asset_records import GenerationRouteContribution
from ...diagnostics.tolerance_trace import TolerancePhase
from ...errors import CanonicalReferenceError
from ...kernels.numeric_trace import AnalyticDependencyTrace, ElementaryFunctionTrace
from .graph_math import STRICT_GRAPH_MATH_IDENTITY, correctly_rounded_graph_trace

_GENERATION_REASON_ID: Final = "canonical_generation_elementary_witness"
_ROUTE_REQUIREMENT: Final = "engine_admitted_finite_ulp_envelope"


def _directed_distance(left: Float64Tensor, right: Float64Tensor) -> Float64Tensor:
    distance = np.abs(left - right)
    bounded = np.where(distance == 0.0, 0.0, np.nextafter(distance, np.inf))
    return immutable_float64_tensor(bounded)


def _binary64_quantums(value: Float64Tensor) -> Float64Tensor:
    upward = np.nextafter(value, np.inf)
    downward = np.nextafter(value, -np.inf)
    up_distance = np.where(np.isfinite(upward), upward - value, 0.0)
    down_distance = np.where(np.isfinite(downward), value - downward, 0.0)
    return immutable_float64_tensor(np.maximum(up_distance, down_distance))


def _binary32_quantums(value: Float64Tensor) -> Float64Tensor:
    rounded = np.asarray(value, dtype=np.float32)
    if not bool(np.isfinite(rounded).all()):
        raise CanonicalReferenceError("graph route result does not fit finite binary32")
    upward = np.nextafter(rounded, np.float32(np.inf), dtype=np.float32)
    downward = np.nextafter(rounded, np.float32(-np.inf), dtype=np.float32)
    rounded64 = rounded.astype(np.float64)
    up_distance = np.where(np.isfinite(upward), upward.astype(np.float64) - rounded64, 0.0)
    down_distance = np.where(np.isfinite(downward), rounded64 - downward.astype(np.float64), 0.0)
    return immutable_float64_tensor(np.maximum(up_distance, down_distance))


def _half_quantums(quantums: Float64Tensor) -> Float64Tensor:
    values = np.fromiter(
        (
            upper_bound_product(float(value), 0.5, "binary64 correct-rounding half ULP")
            for value in quantums.reshape(-1)
        ),
        dtype=np.float64,
        count=quantums.size,
    ).reshape(quantums.shape)
    return immutable_float64_tensor(values)


def _directed_add(left: Float64Tensor, right: Float64Tensor) -> Float64Tensor:
    result = left + right
    result = np.where(
        (left == 0.0) & (right == 0.0),
        0.0,
        np.nextafter(result, np.inf),
    )
    if not bool(np.isfinite(result).all()):
        raise CanonicalReferenceError("generation route error bound must remain finite")
    return immutable_float64_tensor(result)


def _generation_contribution(
    phase: TolerancePhase,
    route: ElementaryFunctionTrace,
    dependency: AnalyticDependencyTrace,
    witness: Float64Tensor,
) -> GenerationRouteContribution:
    observed = _directed_distance(route.result, witness)
    half_ulp = _half_quantums(_binary64_quantums(witness))
    absolute_error = _directed_add(observed, half_ulp)
    error_norm = upper_bound_norm2(absolute_error, "generation route absolute error")
    propagation = float(dependency.amplification_factor)
    floor = upper_bound_product(
        error_norm,
        propagation,
        "generation route propagated floor",
    )
    return GenerationRouteContribution(
        contribution_id=(
            f"{phase}:{route.site}:{dependency.target_comparison_id}:canonical_generation"
        ),
        route_id=route.site,
        function_family=route.function_family,
        target_comparison_id=dependency.target_comparison_id,
        witness_implementation_identity=STRICT_GRAPH_MATH_IDENTITY,
        evaluation_dtype="binary64",
        shape=route.result.shape,
        correctly_rounded_result=witness,
        observed_absolute_error=observed,
        correct_rounding_half_ulp=half_ulp,
        absolute_error_bound_norm=error_norm,
        propagation_coefficient=propagation,
        propagated_absolute_floor=floor,
        physical_reason_id=_GENERATION_REASON_ID,
    )


def _candidate_requirement(
    phase: TolerancePhase,
    route: ElementaryFunctionTrace,
    dependency: AnalyticDependencyTrace,
    witness64: Float64Tensor,
    witness32: Float64Tensor,
) -> ElementaryRouteEnvelopeRequirement:
    propagation = float(dependency.amplification_factor)
    coefficients = tuple(
        sorted(
            (
                derive_elementary_ulp_coefficient(
                    "binary32",
                    upper_bound_norm2(
                        _binary32_quantums(witness32), "binary32 route result quantum"
                    ),
                    propagation,
                ),
                derive_elementary_ulp_coefficient(
                    "binary64",
                    upper_bound_norm2(
                        _binary64_quantums(witness64), "binary64 route result quantum"
                    ),
                    propagation,
                ),
            ),
            key=lambda item: item.evaluation_dtype.encode(),
        )
    )
    return ElementaryRouteEnvelopeRequirement(
        requirement_id=(
            f"{phase}:{route.site}:{dependency.target_comparison_id}:{_ROUTE_REQUIREMENT}"
        ),
        route_id=route.site,
        function_family=route.function_family,
        target_comparison_id=dependency.target_comparison_id,
        ulp_coefficients=coefficients,
        catalog_series_id=ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
        physical_reason_id=ELEMENTARY_ROUTE_REASON_ID,
        base_floor_overlap_reason_id=None,
    )


def derive_graph_route_rows(
    phase: TolerancePhase,
    elementary: dict[str, ElementaryFunctionTrace],
    dependencies: tuple[AnalyticDependencyTrace, ...],
) -> tuple[
    tuple[GenerationRouteContribution, ...],
    tuple[ElementaryRouteEnvelopeRequirement, ...],
]:
    """Resolve canonical route errors and freeze open candidate functions."""

    generation: list[GenerationRouteContribution] = []
    candidate: list[ElementaryRouteEnvelopeRequirement] = []
    witnesses: dict[str, tuple[Float64Tensor, Float64Tensor]] = {}
    for dependency in dependencies:
        route = elementary.get(dependency.source_comparison_id)
        if route is None:
            continue
        witness = witnesses.get(route.site)
        if witness is None:
            witness = correctly_rounded_graph_trace(route)
            witnesses[route.site] = witness
        witness64, witness32 = witness
        generation.append(_generation_contribution(phase, route, dependency, witness64))
        candidate.append(_candidate_requirement(phase, route, dependency, witness64, witness32))
    generation.sort(key=lambda item: item.contribution_id.encode())
    candidate.sort(key=lambda item: item.requirement_id.encode())
    if len({item.contribution_id for item in generation}) != len(generation):
        raise CanonicalReferenceError("generation route contribution IDs must be unique")
    if len({item.requirement_id for item in candidate}) != len(candidate):
        raise CanonicalReferenceError("candidate route requirement IDs must be unique")
    return tuple(generation), tuple(candidate)


__all__ = ["GenerationRouteContribution", "derive_graph_route_rows"]
