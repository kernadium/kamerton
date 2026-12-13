"""Build-owned python_triton declaration expansion; this neither executes nor blesses selftests.

The shared immutable inventory supplies every common answer and numerical template.
Only python_triton's finite admitted-route identities are added here. The designated canonical
format reader authenticates the inventory before this engine-owned projection.
"""

import hashlib
import json
from pathlib import Path
from typing import Final

from kamerton_canonical.runner.protocol.protocol_records import (
    expand_authenticated_selftest_inventory,
)
from kamerton_python_shared.selftest.case_sources import (
    SELFTEST_INVENTORY_PATH,
    DecodedSelftestInventory,
    read_selftest_inventory,
)
from kamerton_python_shared.selftest.declared_roster import declared_fixture_roster
from kamerton_python_shared.source_identity import committed_sources

from ._ordinary_errors import ForwardRequestError
from ._registered_routes import REGISTERED_EXECUTION_ROUTES

__all__ = [
    "SELFTEST_INVENTORY_PATH",
    "build_selftest_roster_sha256",
    "declared_selftest_roster",
]

_CALIBRATED_POLICY_REVISION: Final = 1
_SOURCE_ROOTS: Final = ("canonical-reference/src", "src/python/shared/src", "src/python/triton/src")


def require_current_tolerance_policy() -> None:
    """Verify the active tolerance policy directly from committed decision bytes."""
    root = Path(__file__).resolve().parents[6]
    path = "spec/decisions/TOL-001.json"
    _revision, payloads = committed_sources(root, (path,))
    decision = json.loads(payloads[path])
    if decision["decision_id"] != "TOL-001" or type(decision["revision"]) is not int:
        raise ValueError("selftest judging decision is not TOL-001")
    if decision["revision"] != _CALIBRATED_POLICY_REVISION:
        raise ValueError("selftest judging policy is unsupported")


def declared_selftest_roster(payload: bytes | DecodedSelftestInventory) -> bytes:
    """Expand exactly two retained rows per registered complete route and retain all common rows."""

    return declared_fixture_roster(
        Path(__file__).resolve().parents[6],
        _SOURCE_ROOTS,
        payload,
        REGISTERED_EXECUTION_ROUTES,
        expand=expand_authenticated_selftest_inventory,
    )


def build_selftest_roster_sha256() -> str:
    """Bind the JIT source's generated inventory, never the request directory or cwd."""

    root = Path(__file__).resolve().parents[6]
    try:
        payload = read_selftest_inventory(root)
        return hashlib.sha256(declared_selftest_roster(payload)).hexdigest()
    except (OSError, ValueError) as error:
        # PROTOCOL-001 uses exit4 for missing/malformed retained fixture bytes. Their
        # build ownership does not turn this resource failure into a numerical mismatch.
        raise ForwardRequestError(
            "io_or_format_error", 4, "build-owned selftest inventory is unavailable or invalid"
        ) from error
