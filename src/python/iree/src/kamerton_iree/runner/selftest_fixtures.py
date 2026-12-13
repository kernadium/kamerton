"""Authenticate the retained developer inventory before python_iree private selftest execution.

The current closed inventory retains its generator and consumed semantic meanings.
Reading its private inputs is not public capability evidence.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, cast

import rfc8785
from kamerton_canonical.runner.selftest.selftest_fixture_records import (
    expand_authenticated_selftest_inventory,
)
from kamerton_python_shared.selftest.case_sources import (
    DecodedSelftestInventory,
    RetainedInventorySources,
    read_selftest_inventory,
    retained_bytes,
)
from kamerton_python_shared.source_identity import require_fixture_generation_versions

from ..configuration import ExecutionConfiguration

_INVENTORY_ROOT: Final = "tests/conformance/selftest-fixtures"
_SOURCE_ROOTS: Final = ("canonical-reference/src", "src/python/iree/src", "src/python/shared/src")


@dataclass(frozen=True, slots=True, init=False)
class PrivateSelftestFixtures(RetainedInventorySources):
    """Retain authenticated inventory/roster bytes, never mutable caller declarations."""

    roster_bytes: bytes

    def __init__(
        self,
        source_root: Path,
        inventory_bytes: bytes | DecodedSelftestInventory,
        roster_bytes: bytes,
    ) -> None:
        RetainedInventorySources.__init__(self, source_root, inventory_bytes)
        object.__setattr__(self, "roster_bytes", roster_bytes)
        if type(self.roster_bytes) is not bytes or rfc8785.dumps(self.roster) != self.roster_bytes:
            raise ValueError("private selftest roster must retain exact canonical bytes")
        routes = {}
        for row in self.roster:
            if row["comparison"]["kind"] == "numerical":
                route = row["comparison"]["admitted_route"]
                routes[rfc8785.dumps(route)] = route
        expected = expand_authenticated_selftest_inventory(self.inventory, tuple(routes.values()))
        if expected != self.roster_bytes:
            raise ValueError(
                "private selftest roster differs from its complete authenticated expansion"
            )

    @property
    def roster_sha256(self) -> str:
        return hashlib.sha256(self.roster_bytes).hexdigest()

    @property
    def roster(self) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], json.loads(self.roster_bytes))

    def artifact(self, digest: str) -> bytes:
        """Resolve exactly one inventory reference, never a request-relative resource."""
        references = [row for row in self.inventory["artifacts"] if row["sha256"] == digest]
        if len(references) != 1:
            raise OSError("selftest input/answer is outside the authenticated fixture inventory")
        return retained_bytes(self.source_root / _INVENTORY_ROOT, references[0])


def prepare_private_selftest_fixtures(
    source_root: Path, execution_routes: tuple[ExecutionConfiguration, ...]
) -> PrivateSelftestFixtures:
    """Authenticate current bytes, consumed meanings and the complete route-expanded denominator."""
    payload = read_selftest_inventory(source_root)
    inventory = payload.document
    require_fixture_generation_versions(
        source_root, "python_iree", _SOURCE_ROOTS, inventory["generation_identity"]
    )
    roster = expand_authenticated_selftest_inventory(
        inventory, tuple(asdict(route) for route in execution_routes)
    )
    if rfc8785.dumps(json.loads(roster)) != roster:
        raise OSError("selftest roster is not exact canonical array bytes")
    return PrivateSelftestFixtures(source_root, payload, roster)
