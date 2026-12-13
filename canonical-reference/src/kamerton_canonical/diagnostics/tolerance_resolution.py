"""Mechanical TOL-001 binding of open elementary-route functions."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, final

from ..errors import CanonicalReferenceError
from .elementary_envelope import (
    AdmittedElementaryRoute,
    ElementaryEnvelopeCatalog,
    ElementaryEvaluationDtype,
    ElementaryRouteEnvelopeRequirement,
    validate_elementary_envelope_catalog,
    validate_elementary_route_requirement,
)
from .norm2 import upper_bound_product, upper_bound_sum

UNRESOLVED_ENVELOPE_REASON = "unresolved_elementary_function_envelope"


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ElementaryRouteBinding:
    """Supply one reviewed catalog route ID for one generated open slot."""

    requirement_id: str
    catalog_route_id: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ResolvedRouteContribution:
    """Retain the exact catalog input and directed-up absolute contribution used."""

    requirement_id: str
    target_comparison_id: str
    catalog_route_id: str
    evaluation_dtype: ElementaryEvaluationDtype
    maximum_error_ulps: float
    absolute_contribution: float
    base_floor_overlap_reason_id: str | None


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ResolvedEffectiveBounds:
    """Carry effective floors after every open term was lawfully resolved."""

    status: Literal["resolved"]
    effective_absolute_floors: Mapping[str, float]
    route_absolute_subtotals: Mapping[str, float]
    route_contributions: tuple[ResolvedRouteContribution, ...]
    conservative_overlap_reason_ids: tuple[str, ...]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NoEvidence:
    """Refuse comparison while any generated elementary-route input is unresolved."""

    status: Literal["no_evidence"]
    reason_id: str
    unresolved_requirement_ids: tuple[str, ...]


type EffectiveBoundsResolution = ResolvedEffectiveBounds | NoEvidence
type _RouteSelection = tuple[
    ElementaryRouteEnvelopeRequirement,
    str,
    ElementaryEvaluationDtype,
    float,
    float,
]


def _nonempty(value: object, role: str) -> str:
    if type(value) is not str or value == "":
        raise CanonicalReferenceError(f"{role} must be a nonempty string")
    return value


def _floor(value: object, role: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanonicalReferenceError(f"{role} must be finite and nonnegative")
    checked = float(value)
    if not math.isfinite(checked) or checked < 0.0:
        raise CanonicalReferenceError(f"{role} must be finite and nonnegative")
    return checked


def _base_floors(value: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(value, Mapping) or not value:
        raise CanonicalReferenceError("base absolute floors must be a nonempty mapping")
    checked: dict[str, float] = {}
    for comparison_id, floor in value.items():
        identifier = _nonempty(comparison_id, "base comparison ID")
        checked[identifier] = _floor(floor, "base absolute floor")
    return dict(sorted(checked.items(), key=lambda item: item[0].encode()))


def _binding_map(
    bindings: tuple[ElementaryRouteBinding, ...],
    requirement_ids: frozenset[str],
) -> dict[str, str]:
    if type(bindings) is not tuple:
        raise CanonicalReferenceError("elementary route bindings must be a tuple")
    captured: dict[str, str] = {}
    for binding in bindings:
        if type(binding) is not ElementaryRouteBinding:
            raise CanonicalReferenceError("elementary route binding must use its exact record type")
        requirement_id = _nonempty(binding.requirement_id, "route binding requirement ID")
        catalog_route_id = _nonempty(binding.catalog_route_id, "bound catalog route ID")
        if requirement_id in captured:
            raise CanonicalReferenceError("elementary route bindings must be unique")
        captured[requirement_id] = catalog_route_id
    if not frozenset(captured).issubset(requirement_ids):
        raise CanonicalReferenceError("elementary route binding names an unknown requirement")
    return captured


def _route_map(catalog: ElementaryEnvelopeCatalog) -> dict[str, AdmittedElementaryRoute]:
    return {route.catalog_route_id: route for route in catalog.routes}


def _ordered_requirements(
    requirements: tuple[ElementaryRouteEnvelopeRequirement, ...],
    base: Mapping[str, float],
) -> tuple[ElementaryRouteEnvelopeRequirement, ...]:
    if type(requirements) is not tuple:
        raise CanonicalReferenceError("elementary route requirements must be a tuple")
    for requirement in requirements:
        validate_elementary_route_requirement(requirement)
        if requirement.target_comparison_id not in base:
            raise CanonicalReferenceError("elementary route target has no concrete base floor")
    ordered = tuple(sorted(requirements, key=lambda item: item.requirement_id.encode()))
    requirement_ids = tuple(item.requirement_id for item in ordered)
    if len(requirement_ids) != len(set(requirement_ids)):
        raise CanonicalReferenceError("elementary route requirement IDs must be unique")
    return ordered


def _route_selection(
    requirement: ElementaryRouteEnvelopeRequirement,
    bound: Mapping[str, str],
    admitted: Mapping[str, AdmittedElementaryRoute],
) -> _RouteSelection | None:
    catalog_route_id = bound.get(requirement.requirement_id)
    route = None if catalog_route_id is None else admitted.get(catalog_route_id)
    envelope = (
        None
        if route is None
        else next(
            (
                item
                for item in route.function_envelopes
                if item.function_family == requirement.function_family
            ),
            None,
        )
    )
    coefficient = (
        None
        if envelope is None
        else next(
            (
                item
                for item in requirement.ulp_coefficients
                if item.evaluation_dtype == envelope.evaluation_dtype
            ),
            None,
        )
    )
    if catalog_route_id is None or envelope is None or coefficient is None:
        return None
    contribution = upper_bound_product(
        coefficient.absolute_contribution_per_ulp,
        envelope.maximum_error_ulps,
        "resolved elementary route floor",
    )
    return (
        requirement,
        catalog_route_id,
        envelope.evaluation_dtype,
        envelope.maximum_error_ulps,
        contribution,
    )


def _selected_routes(
    ordered: tuple[ElementaryRouteEnvelopeRequirement, ...],
    bound: Mapping[str, str],
    admitted: Mapping[str, AdmittedElementaryRoute],
) -> tuple[tuple[_RouteSelection, ...], tuple[str, ...]]:
    unresolved: list[str] = []
    selected: list[_RouteSelection] = []
    for requirement in ordered:
        selection = _route_selection(requirement, bound, admitted)
        if selection is None:
            unresolved.append(requirement.requirement_id)
        else:
            selected.append(selection)
    return tuple(selected), tuple(unresolved)


def _resolved_bounds(
    base: dict[str, float], selected: tuple[_RouteSelection, ...]
) -> ResolvedEffectiveBounds:
    effective = dict(base)
    subtotals = dict.fromkeys(base, 0.0)
    contributions: list[ResolvedRouteContribution] = []
    overlaps: list[str] = []
    for requirement, catalog_route_id, dtype, maximum_ulps, contribution in selected:
        target = requirement.target_comparison_id
        subtotals[target] = upper_bound_sum(
            subtotals[target], contribution, "elementary route subtotal"
        )
        effective[target] = upper_bound_sum(
            effective[target], contribution, "effective absolute floor"
        )
        overlap = requirement.base_floor_overlap_reason_id
        if overlap is not None:
            overlaps.append(overlap)
        contributions.append(
            ResolvedRouteContribution(
                requirement_id=requirement.requirement_id,
                target_comparison_id=target,
                catalog_route_id=catalog_route_id,
                evaluation_dtype=dtype,
                maximum_error_ulps=maximum_ulps,
                absolute_contribution=contribution,
                base_floor_overlap_reason_id=overlap,
            )
        )
    return ResolvedEffectiveBounds(
        status="resolved",
        effective_absolute_floors=MappingProxyType(effective),
        route_absolute_subtotals=MappingProxyType(subtotals),
        route_contributions=tuple(contributions),
        conservative_overlap_reason_ids=tuple(sorted(set(overlaps), key=str.encode)),
    )


def resolve_effective_absolute_bounds(
    *,
    concrete_absolute_floors: Mapping[str, float],
    requirements: tuple[ElementaryRouteEnvelopeRequirement, ...],
    bindings: tuple[ElementaryRouteBinding, ...],
    catalog: ElementaryEnvelopeCatalog,
) -> EffectiveBoundsResolution:
    """Add every resolved route floor directed-up to its target's structural floor."""

    validate_elementary_envelope_catalog(catalog)
    base = _base_floors(concrete_absolute_floors)
    ordered = _ordered_requirements(requirements, base)
    requirement_ids = tuple(item.requirement_id for item in ordered)
    bound = _binding_map(bindings, frozenset(requirement_ids))
    admitted = _route_map(catalog)
    selected, unresolved = _selected_routes(ordered, bound, admitted)
    if unresolved:
        return NoEvidence(
            status="no_evidence",
            reason_id=UNRESOLVED_ENVELOPE_REASON,
            unresolved_requirement_ids=tuple(unresolved),
        )
    return _resolved_bounds(base, selected)


__all__ = [
    "UNRESOLVED_ENVELOPE_REASON",
    "EffectiveBoundsResolution",
    "ElementaryRouteBinding",
    "NoEvidence",
    "ResolvedEffectiveBounds",
    "ResolvedRouteContribution",
    "resolve_effective_absolute_bounds",
]
