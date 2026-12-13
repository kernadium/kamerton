"""Exact current retained configuration fixtures; no compatibility codec or regenerated goldens."""

import hashlib
from pathlib import Path
from typing import Any

from kamerton_python_shared.selftest.case_sources import (
    RetainedInventorySources,
    read_selftest_inventory,
    retained_bytes,
)

from kamerton_iree.configuration import (
    ConfigurationRecord,
    parse_configuration,
    validate_configuration,
)

_ROOT = Path(__file__).resolve().parents[5]
_INVENTORY_ROOT = "tests/conformance/selftest-fixtures"
_GRAPH_CASE = ("1a", "bf16")
# SCEN-001 normative_value.three_block_training_coverage selects current 2a.
# Its third block changes the workload; this is not old two-block numerical evidence.
_TRAINING_CASE = ("2a", "fp32")


class _RetainedFixtureSources(RetainedInventorySources):
    @property
    def roster(self) -> list[dict[str, Any]]:
        return []

    def artifact(self, digest: str) -> bytes:
        references = [row for row in self.inventory["artifacts"] if row["sha256"] == digest]
        if len(references) != 1:
            raise OSError("selftest artifact is outside the authenticated fixture inventory")
        return retained_bytes(self.source_root / _INVENTORY_ROOT, references[0])


def _retained(case_identity: tuple[str, str]) -> bytes:
    """Follow the current generated suite's authenticated role, not a duplicated file pin."""
    fixtures = _RetainedFixtureSources(_ROOT, read_selftest_inventory(_ROOT))
    case = fixtures.case(*case_identity)
    return fixtures.case_artifact(case, "configuration")


def _parsed(payload: bytes) -> object:
    return parse_configuration(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )


def _record(case_identity: tuple[str, str]) -> ConfigurationRecord:
    return validate_configuration(_parsed(_retained(case_identity)))
