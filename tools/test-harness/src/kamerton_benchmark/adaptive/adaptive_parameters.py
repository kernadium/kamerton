"""Bounded-count declarations; unchanged bundle ceilings are hard limits."""

from __future__ import annotations

from pathlib import Path

from ..forward_session.parameters import is_session, session_settings
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
)

MAXIMUM_EVIDENCE_FILES = 4096
MAXIMUM_EVIDENCE_BYTES = 128 << 20
MAXIMUM_ORDINARY_TRAIN_STEPS = (MAXIMUM_EVIDENCE_FILES - 6) // 2
SCORED = "scored"
UNMEASURABLE = "unmeasurable_within_plan_limits"
SCORED_OUTSIDE_LIMITS = "scored_outside_plan_limits"
FAILED_ATTEMPT = "failed_ordinary_attempt"
_TRAIN_SESSION_BASIS = "ordinary_train_session_completed_work_v1"


def _is_train_session(parameters: JsonObject) -> bool:
    return parameters.get("measurement_basis") == _TRAIN_SESSION_BASIS


def adaptive_integer(value: JsonValue) -> int:
    return require_integer(value, 0, (1 << 63) - 1, "retained adaptive integer")


def measurement_bounds(parameters: JsonObject) -> JsonObject | None:
    """Return the declared time-budget bounds for session parameters."""
    if _is_train_session(parameters):
        return require_object(parameters["session_time_budget"], "train session time budget")
    return session_settings(parameters) if is_session(parameters) else None


def measurement_metadata(raw: JsonObject) -> JsonObject:
    if "train_session" in raw:
        return require_object(raw["train_session"], "train session metadata")
    return require_object(raw["forward_session"], "measurement metadata")


def retained_counts(raw: JsonObject) -> JsonValue:
    """The counts an attempt records: frozen, else its calibration start."""
    metadata = measurement_metadata(raw)
    frozen = metadata["frozen"]
    if "train_session" in raw:
        return frozen
    return (
        require_object(frozen, "frozen")["counts"]
        if frozen is not None
        else metadata["calibration_counts"]
    )


def calibration_history_exclusion(context: JsonObject | None) -> str | None:
    """Each side calibrates from history preceding its current comparison."""
    if context is None or context["stage"] != "calibration":
        return None
    return str(require_object(context["declaration"], "declaration")["comparison_id"])


def is_excluded_comparison(context: JsonValue, identifier: str | None) -> bool:
    if identifier is None or context is None:
        return False
    declaration = require_object(
        require_object(context, "comparison")["declaration"], "declaration"
    )
    return declaration["comparison_id"] == identifier


def evidence_store_root(bundle: Path, original: str) -> Path:
    """Relative artifact custody survives moving the complete store; its old inode is not law."""
    if bundle.parent.name == "work":
        return bundle.parent.parent.resolve()
    if (
        len(bundle.parents) >= len(("store", "results", "job", "cell"))
        and bundle.parents[2].name == "results"
    ):
        return bundle.parents[3].resolve()
    return Path(original)


def validate_stated_change(change: JsonObject) -> None:
    require_exact_fields(change, frozenset({"kind", "description"}), "stated change")
    if change["kind"] not in {"engine", "machine_setup", "plan"}:
        raise BenchmarkError("BENCH_SCHEMA_TYPE", "unknown stated-change kind")
    require_string(change["description"], "stated-change description")


def maximum_workload_steps(parameters: JsonObject) -> int:
    if _is_train_session(parameters):
        return MAXIMUM_ORDINARY_TRAIN_STEPS
    if is_session(parameters):
        # Contract: the single-request forward limit. Pilot sessions cycle their K inputs, but
        # the post-timing memory run is an ordinary ordered request of at most 4096 forwards,
        # so that many profile rows are authenticated and checked as the declared cycle.
        return 4096
    return adaptive_integer(parameters["workload_steps"])


def point_counts(raw: JsonObject) -> JsonObject:
    if "train_session" in raw:
        metadata = require_object(raw["train_session"], "train session")
        calibration = metadata["calibration"]
        return {
            "starting": None
            if calibration is None
            else require_object(calibration, "calibration")["counts"],
            "frozen": metadata["frozen"],
            "calibrations": []
            if calibration is None
            else [require_object(calibration, "calibration")["counts"]],
        }
    if "forward_session" in raw:
        metadata = require_object(raw["forward_session"], "forward session")
        frozen = metadata["frozen"]
        calibration = metadata["calibration"]
        return {
            "starting": metadata["calibration_counts"],
            "frozen": None if frozen is None else require_object(frozen, "frozen")["counts"],
            "calibrations": []
            if calibration is None
            else [require_object(calibration, "calibration")["counts"]],
        }
    if "tuning" in raw:
        context = require_object(require_object(raw["tuning"], "tuning")["context"], "context")
        declaration = require_object(context["declaration"], "declaration")
        tuning = require_object(declaration["tuning"], "tuning declaration")
        counts: JsonObject = {
            "fixed_work_count": tuning["fixed_work_count"],
            "warm_work_count": context["warm_work_count"],
            "memory_work_count": context["memory_work_count"],
        }
        return {"starting": counts, "frozen": counts, "calibrations": []}
    raise BenchmarkError("BENCH_MEAS_PARAMETERS", "unknown measurement point count metadata")
