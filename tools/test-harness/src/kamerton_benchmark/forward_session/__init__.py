"""Completed-work forward measurement, reusing the ordinary session transport."""

from __future__ import annotations

from copy import deepcopy

from ..jsonio import BenchmarkError, JsonObject, require_object, require_string


def plan_identity(route_plan_id: str, profile_id: str | None) -> str:
    """The plan and cell id of one forward route, optionally bound to a workload profile."""
    return route_plan_id if profile_id is None else f"{route_plan_id}-{profile_id}"


def derive_correctness_plan_document(timed_plan: JsonObject) -> JsonObject:
    """Derive a report_kind=correctness plan document, requiring state_retention."""
    correctness = deepcopy(timed_plan)
    plan_id = require_string(timed_plan.get("plan_id"), "plan_id")
    correctness.update(plan_id=f"{plan_id}-correctness", report_kind="correctness")
    parameters = require_object(correctness.get("measurement_parameters"), "measurement_parameters")
    if "state_retention" not in parameters:
        raise BenchmarkError(
            "BENCH_PLAN_PARAMETERS",
            "timed plan measurement_parameters lacks required state_retention",
        )
    parameters.pop("state_retention")
    return correctness


__all__ = ["derive_correctness_plan_document", "plan_identity"]
