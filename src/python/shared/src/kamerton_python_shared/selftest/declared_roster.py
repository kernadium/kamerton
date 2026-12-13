"""Bind the build's fixture meanings and expand its two templates per admitted route."""

from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path

from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.selftest.case_sources import (
    DecodedSelftestInventory,
    decoded_selftest_inventory,
)
from kamerton_python_shared.source_identity import require_fixture_generation_versions

type RosterExpander = Callable[[Mapping[str, object], tuple[Mapping[str, object], ...]], bytes]


def declared_fixture_roster(
    source_root: Path,
    source_roots: tuple[str, ...],
    inventory: bytes | DecodedSelftestInventory,
    routes: tuple[RequestedExecution, ...],
    *,
    expand: RosterExpander,
) -> bytes:
    """Describe one engine's fixtures without running them or claiming a device is present."""
    if not routes or any(route.engine_id != routes[0].engine_id for route in routes):
        raise ValueError("a fixture roster requires the routes of one engine")
    document = decoded_selftest_inventory(inventory).document
    require_fixture_generation_versions(
        source_root, routes[0].engine_id, source_roots, document["generation_identity"]
    )
    return expand(document, tuple(asdict(route) for route in routes))
