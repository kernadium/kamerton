"""Collect ordinary forward acknowledgements, without producing a measurement bundle."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

from ..jsonio import JsonObject, require_integer
from ..measurement.measurement_inference_inputs import MAXIMUM_SESSION_FORWARD_COUNT


class ReadyForwardSession(Protocol):
    """The caller has loaded the network and owns cleanup if an exchange fails."""

    def run(self, work_count: int, /) -> JsonObject: ...

    def finish(self) -> JsonObject: ...


def collect_forward_diagnostic(
    session: ReadyForwardSession,
    *,
    seconds: int,
    declared_work_limit: int,
    clock_ns: Callable[[], int] = time.monotonic_ns,
) -> JsonObject:
    """Start after READY; never launch new work after the budget or declaration is spent."""
    budget = require_integer(seconds, 1, 60, "diagnostic budget in seconds")
    limit = require_integer(declared_work_limit, 1, MAXIMUM_SESSION_FORWARD_COUNT, "work limit")
    deadline = clock_ns() + budget * 1_000_000_000
    completed = 0
    while completed < limit and (completed == 0 or clock_ns() < deadline):
        session.run(1)
        completed += 1
    session.finish()
    return {
        "kind": "forward_diagnostic",
        "publication_eligible": False,
        "completed_forwards": completed,
        "stop": "work_limit" if completed == limit else "time_budget",
        "budget_seconds": budget,
    }
