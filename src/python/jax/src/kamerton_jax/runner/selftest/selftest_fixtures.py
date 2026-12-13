"""Build-owned retained selftest inputs; requests never select fixtures or expected bytes."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from kamerton_canonical.runner.protocol.protocol_records import (
    expand_authenticated_selftest_inventory,
    read_authenticated_file,
)
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.selftest.case_sources import (
    DecodedSelftestInventory,
    RetainedInventorySources,
    read_selftest_inventory,
)

_INVENTORY_DIRECTORY = "tests/conformance/selftest-fixtures"


@dataclass(frozen=True, slots=True, init=False)
class BuildSelftestFixtures(RetainedInventorySources):
    """Authenticated developer inventory; not an installed route/roster advertisement."""

    execution: RequestedExecution

    def __init__(
        self,
        source_root: Path,
        inventory_bytes: bytes | DecodedSelftestInventory,
        execution: RequestedExecution,
    ) -> None:
        RetainedInventorySources.__init__(self, source_root, inventory_bytes)
        object.__setattr__(self, "execution", execution)

    @property
    def roster_bytes(self) -> bytes:
        return expand_authenticated_selftest_inventory(self.inventory, (asdict(self.execution),))

    @property
    def roster(self) -> list[dict[str, Any]]:
        return cast(list[dict[str, Any]], json.loads(self.roster_bytes))

    def artifact(self, digest: str) -> bytes:
        """Resolve only an authenticated inventory member under the build-owned CAS root."""
        references = tuple(
            value for value in self.inventory["artifacts"] if value["sha256"] == digest
        )
        if len(references) != 1:
            raise OSError("selftest payload is not one unique authenticated inventory member")
        reference = references[0]
        root = self.source_root / _INVENTORY_DIRECTORY
        path = root / reference["path"]
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise OSError("selftest payload escapes its build-owned resource directory")
        return read_authenticated_file(path, int(reference["byte_count"]), reference["sha256"])


def load_build_selftest_fixtures(
    source_root: Path, execution: RequestedExecution
) -> BuildSelftestFixtures:
    """Authenticate retained bytes before the route-specific full roster projection."""
    payload = read_selftest_inventory(source_root)
    fixtures = BuildSelftestFixtures(source_root, payload, execution)
    _ = fixtures.roster_bytes  # Authenticate the complete expansion, not common rows alone.
    return fixtures
