"""Training step timing for every registered route, beside the forward-session timing."""

from __future__ import annotations

TRAIN_SESSION_LABEL = (
    "ordinary train session completed work, development diagnostic, not for publication"
)
INDEX_NAME = "training-plans.json"
INDEX_SCHEMA = "kamerton.training-plans/v1"
ADMITTED = "admitted"
NOT_ADMITTED = "not_admitted"
NOT_SELECTED = "not_selected"
NOT_ATTEMPTED_AT_THIS_SIZE = "not_attempted_at_this_size"


def plan_prefix(route_id: str) -> str:
    """What every training plan id of one route starts with."""
    return f"{route_id}-training"


def plan_identity(route_id: str, point_id: str) -> str:
    """The plan and cell id of one route at one training point."""
    return f"{plan_prefix(route_id)}-{point_id}"


__all__ = [
    "ADMITTED",
    "INDEX_NAME",
    "INDEX_SCHEMA",
    "NOT_ADMITTED",
    "NOT_ATTEMPTED_AT_THIS_SIZE",
    "NOT_SELECTED",
    "TRAIN_SESSION_LABEL",
    "plan_identity",
    "plan_prefix",
]
