"""Project authenticated whole-selftest route bindings onto exact existing judge assets."""

import hashlib
from dataclasses import dataclass

from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_resolution import ElementaryRouteBinding
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import (
    decode_optimizer_tolerance_asset,
)
from kamerton_python_shared.selftest.case_sources import RetainedCaseSources


@dataclass(frozen=True, slots=True)
class SelftestRouteBindings:
    graph: tuple[ElementaryRouteBinding, ...]
    optimizer: tuple[ElementaryRouteBinding, ...]


def require_selftest_route_bindings(
    bindings: tuple[ElementaryRouteBinding, ...], required: frozenset[str]
) -> tuple[ElementaryRouteBinding, ...]:
    """Validate the complete supplied denominator before any checking subset is selected."""
    if type(bindings) is not tuple or any(
        type(row) is not ElementaryRouteBinding for row in bindings
    ):
        raise CanonicalReferenceError("elementary route bindings must be an exact record tuple")
    actual = tuple(row.requirement_id for row in bindings)
    if len(set(actual)) != len(actual) or not set(actual).issubset(required):
        raise CanonicalReferenceError("selftest binding repeats or names an unknown requirement")
    return bindings


def optimizer_requirement_ids(fixtures: RetainedCaseSources, numeric_mode: str) -> frozenset[str]:
    required: set[str] = set()
    for roster_id in ("2a", "3"):
        case = fixtures.case(roster_id, numeric_mode)
        for ordinal in (1, 2, 3, 4):
            payload = fixtures.case_artifact(case, f"apply{ordinal:02d}_optimizer_tolerance")
            asset = decode_optimizer_tolerance_asset(
                payload,
                expected_byte_count=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )
            required.update(row.requirement_id for row in asset.route_envelope_requirements)
    return frozenset(required)


def project_selftest_route_bindings(
    fixtures: RetainedCaseSources, numeric_mode: str, bindings: tuple[ElementaryRouteBinding, ...]
) -> SelftestRouteBindings:
    """No runtime-selected denominator: requirements come solely from retained original assets."""
    case = fixtures.case("1a", numeric_mode)
    graph: set[str] = set()
    for phase in ("forward", "backward"):
        payload = fixtures.case_artifact(case, "phase01_" + phase + "_tolerance")
        asset = decode_tolerance_asset(
            payload,
            expected_byte_count=len(payload),
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )
        graph.update(row.requirement_id for row in asset.route_envelope_requirements)
    optimizer = optimizer_requirement_ids(fixtures, numeric_mode)
    require_selftest_route_bindings(bindings, frozenset(graph) | optimizer)
    return SelftestRouteBindings(
        tuple(row for row in bindings if row.requirement_id in graph),
        tuple(row for row in bindings if row.requirement_id in optimizer),
    )
