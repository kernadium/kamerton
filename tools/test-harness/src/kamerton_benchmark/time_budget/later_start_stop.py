"""Closed custody and replay helpers for partial points stopped by a later-start failure."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
)
from ..measurement.measurement_state_records import state_file_records
from ..results.point_retries import ExitEvidence, is_engine_exit_crash
from ..results.report import derived_sample_id
from .time_budget_core import (
    LATER_START_CRASHED_REASON,
    LATER_START_FAILURE_REASONS,
    LATER_START_HUNG_REASON,
    LATER_START_OOM_REASON,
    BaseTimeBudget,
)

if TYPE_CHECKING:
    from ..measurement.measurement_replay import ReplayContext

_OOM_ERROR_CODES = frozenset({"BENCH_ENGINE_OUT_OF_MEMORY"})
_HANG_ERROR_CODES = frozenset(
    {
        "BENCH_SESSION_TIMEOUT",
        "BENCH_ENGINE_TIMEOUT",
        "BENCH_WORKER_TIMEOUT",
        "BENCH_SESSION_CLEANUP_TIMEOUT",
    }
)
# Narrow Clause-9 crash evidence only: process exit codes where the engine died by signal
# or exited with status 1 without a valid canonical failure report. Protocol, framing, and
# I/O errors are deliberately excluded and keep prior whole-point failure behavior.
_NARROW_CRASH_CODES = frozenset(
    {
        "BENCH_ENGINE_EXIT",
        "BENCH_SESSION_ENGINE_EXIT",
        "BENCH_SESSION_EOF",
        "BENCH_WORKER_CRASH",
        "BENCH_WORKER_EXIT",
    }
)
_ALLOWED_CODES_BY_REASON: dict[str, frozenset[str]] = {
    LATER_START_CRASHED_REASON: _NARROW_CRASH_CODES,
    LATER_START_HUNG_REASON: _HANG_ERROR_CODES,
    LATER_START_OOM_REASON: _OOM_ERROR_CODES,
}
_STOP_FIELDS = frozenset(
    {"stage", "ordinal", "sample_id", "reason", "error_code", "artifact_files"}
)

__all__ = [
    "LATER_START_CRASHED_REASON",
    "LATER_START_FAILURE_REASONS",
    "LATER_START_HUNG_REASON",
    "LATER_START_OOM_REASON",
    "build_later_start_stop_record",
    "classify_later_start_error",
    "verify_later_start_stop",
    "verify_later_start_stop_metadata",
]


def classify_later_start_error(error: BenchmarkError) -> tuple[str, str] | None:
    """Classify narrow Clause-9 crash, hang, or OOM on a later scored start; never protocol/IO."""
    code = error.code
    if code in _OOM_ERROR_CODES:
        return LATER_START_OOM_REASON, code
    if code in _HANG_ERROR_CODES:
        return LATER_START_HUNG_REASON, code
    if code in _NARROW_CRASH_CODES and is_engine_exit_crash(
        ExitEvidence(
            exit_status=error.exit_status,
            has_valid_failed_report=error.has_valid_failed_report,
        )
    ):
        return LATER_START_CRASHED_REASON, code
    return None


def build_later_start_stop_record(
    bundle: Path,
    scope: JsonObject,
    *,
    ordinal: int,
    reason: str,
    error_code: str,
) -> JsonObject:
    """Build closed later_start_stop metadata binding any retained interrupted-sample files."""
    sample_id = derived_sample_id(scope, {"stage": "score", "ordinal": ordinal})
    sample_dir = bundle / "samples" / sample_id
    return {
        "stage": "score",
        "ordinal": ordinal,
        "sample_id": sample_id,
        "reason": reason,
        "error_code": error_code,
        "artifact_files": state_file_records(bundle, sample_dir) if sample_dir.is_dir() else [],
    }


def verify_later_start_stop_metadata(metadata: JsonObject, budget: BaseTimeBudget) -> JsonObject:
    """Verify later_start_stop progression, closed reason, and error_code consistency on replay."""
    stop = require_object(metadata["later_start_stop"], "later_start_stop")
    require_exact_fields(stop, _STOP_FIELDS, "later_start_stop")
    if stop["stage"] != "score":
        raise BenchmarkError("BENCH_SESSION_REPLAY", "later_start_stop stage must be score")
    intervals = require_array(metadata.get("intervals"), "intervals")
    ordinal = require_integer(
        stop["ordinal"], 1, budget.starts_per_point - 1, "later_start_stop.ordinal"
    )
    if ordinal != len(intervals):
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "later_start_stop ordinal contradicts completed starts"
        )
    require_string(stop["sample_id"], "later_start_stop.sample_id")
    reason = require_string(stop["reason"], "later_start_stop.reason")
    error_code = require_string(stop["error_code"], "later_start_stop.error_code")
    allowed_codes = _ALLOWED_CODES_BY_REASON.get(reason)
    if (
        allowed_codes is None
        or reason != metadata.get("limit_reason")
        or error_code not in allowed_codes
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "later_start_stop reason or code differs")
    if metadata.get("outcome") != "scored_outside_plan_limits":
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "later_start_stop requires scored_outside_plan_limits outcome"
        )
    return stop


def verify_later_start_stop(context: ReplayContext, metadata: JsonObject) -> None:
    """Account for any retained failed later-start sample files against the bundle inventory."""
    if metadata.get("limit_reason") not in LATER_START_FAILURE_REASONS:
        return
    stop = require_object(metadata["later_start_stop"], "later_start_stop")
    position: JsonObject = {"stage": stop["stage"], "ordinal": stop["ordinal"]}
    sample_id = require_string(stop["sample_id"], "later_start_stop.sample_id")
    if sample_id != derived_sample_id(context.raw, position):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "later_start_stop sample_id differs")
    relative = Path("samples") / sample_id
    memory_path = f"harness-memory/{sample_id}.json"
    for item in require_array(stop["artifact_files"], "later_start_stop.artifact_files"):
        file_rec = require_object(item, "later_start_stop artifact")
        path = require_string(file_rec["path"], "later_start_stop artifact path")
        if (
            path in context.seen
            or not (path.startswith(relative.as_posix() + "/") or path == memory_path)
            or context.inventory.get(path) != file_rec
        ):
            raise BenchmarkError(
                "BENCH_SESSION_REPLAY", "later_start_stop artifact custody differs"
            )
        context.seen.add(path)
