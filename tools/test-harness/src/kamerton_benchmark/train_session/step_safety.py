"""Step-safety stop evidence and stopped-sample custody replay verification."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
)
from ..measurement.measurement_parameters import records_only
from ..measurement.measurement_state_records import state_file_records
from ..measurement.measurement_state_replay import (
    verify_point_wall_sample_record,
    verify_step_safety_sample_record,
)
from ..results.report import derived_sample_id
from ..storage.artifacts import file_record
from ..time_budget.duration_schedule import MAXIMUM_STARTS_PER_POINT
from ..time_budget.time_budget_core import (
    MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS,
    POINT_WALL_TIME_LIMIT_REASON,
    BaseTimeBudget,
)
from .errors import PointWallStopError, StepSafetyLimitError
from .parameters import (
    MAXIMUM_STEP_SAFETY_LIMIT_SECONDS,
    STEP_SAFETY_LIMIT_REASON,
    TrainTimeBudget,
)
from .step_safety_common import (
    POINT_WALL_TERMINAL_CODES,
    STOP_STAGES,
    TIMEOUT_TERMINAL_CODES,
    LiveTerminalPolicy,
    verify_live_terminal_cleanup,
    verify_stop_progression,
    verify_terminal_document,
)

if TYPE_CHECKING:
    from ..measurement.measurement_execution import MeasurementContext
    from ..measurement.measurement_replay import ReplayContext

_STOP_FIELDS = frozenset(
    {
        "stage",
        "ordinal",
        "sample_id",
        "limit_seconds",
        "reason",
        "terminal_record",
        "artifact_files",
    }
)
_STOP_OUTCOMES = frozenset({"scored_outside_plan_limits", "unmeasurable_within_plan_limits"})

__all__ = [
    "build_point_wall_stop_record",
    "build_step_safety_stop_record",
    "raise_point_wall_stop",
    "raise_step_safety_limit",
    "verify_point_wall_stop",
    "verify_point_wall_stop_metadata",
    "verify_step_safety_stop",
    "verify_step_safety_stop_metadata",
]


def raise_point_wall_stop(
    context: MeasurementContext,
    directory: Path,
    invocation: JsonObject,
    limit_seconds: int,
    cause: BenchmarkError,
) -> NoReturn:
    """Verify worker cleanup proof when launched, then raise PointWallStopError for custody."""
    terminal_path = directory / "session-terminal.json"
    if terminal_path.is_symlink() or terminal_path.exists():
        policy = LiveTerminalPolicy(
            label="point wall limit", allowed_codes=POINT_WALL_TERMINAL_CODES
        )
        stage, ordinal, verified_path = verify_live_terminal_cleanup(
            directory, invocation, cause, policy
        )
        terminal_record: JsonObject | None = file_record(context.bundle, verified_path)
    else:
        response_path = directory / "worker-response.json"
        if response_path.is_symlink() or response_path.exists():
            raise cause
        stage = require_string(invocation["stage"], "session stage")
        if stage not in STOP_STAGES:
            raise cause
        ordinal = require_integer(
            invocation["ordinal"], 0, MAXIMUM_STARTS_PER_POINT - 1, "session ordinal"
        )
        terminal_record = None
    raise PointWallStopError(
        position=(stage, ordinal),
        sample_id=directory.name,
        limit_seconds=limit_seconds,
        terminal_record=terminal_record,
    ) from cause


def build_point_wall_stop_record(bundle: Path, stopped: PointWallStopError) -> JsonObject:
    """Build closed point_wall_stop metadata capturing retained interrupted-sample files."""
    sample_dir = bundle / "samples" / stopped.sample_id
    return {
        "stage": stopped.stage,
        "ordinal": stopped.ordinal,
        "sample_id": stopped.sample_id,
        "limit_seconds": stopped.limit_seconds,
        "reason": POINT_WALL_TIME_LIMIT_REASON,
        "terminal_record": stopped.terminal_record,
        "artifact_files": state_file_records(bundle, sample_dir),
    }


def verify_point_wall_stop_metadata(
    root: Path, metadata: JsonObject, budget: BaseTimeBudget
) -> JsonObject:
    """Verify point_wall_stop fields and optional terminal record once per replay."""
    stop = require_object(metadata["point_wall_stop"], "point_wall_stop")
    require_exact_fields(stop, _STOP_FIELDS, "point_wall_stop")
    stage = require_string(stop["stage"], "point_wall_stop.stage")
    if stage not in STOP_STAGES:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "point_wall_stop stage is unsupported")
    ordinal = require_integer(
        stop["ordinal"], 0, budget.starts_per_point - 1, "point_wall_stop.ordinal"
    )
    verify_stop_progression(stage, ordinal, metadata, label="point_wall_stop")
    sample_id = require_string(stop["sample_id"], "point_wall_stop.sample_id")
    limit_seconds = require_integer(
        stop["limit_seconds"], 1, MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS, "point_wall_stop.limit"
    )
    if limit_seconds != budget.point_wall_time_limit_seconds:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "point_wall_stop limit_seconds differs from plan budget"
        )
    if stop["reason"] != POINT_WALL_TIME_LIMIT_REASON:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "point_wall_stop reason differs")
    if metadata.get("outcome") not in _STOP_OUTCOMES:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "point_wall_stop outcome is invalid")
    if stop["terminal_record"] is not None:
        verify_terminal_document(
            root,
            stop,
            sample_id,
            label="point_wall_stop",
            allowed_codes=POINT_WALL_TERMINAL_CODES,
        )
    else:
        sample_dir = root / "samples" / sample_id
        for filename in ("session-terminal.json", "worker-response.json"):
            candidate = sample_dir / filename
            if candidate.is_symlink() or candidate.exists():
                raise BenchmarkError(
                    "BENCH_SESSION_REPLAY",
                    f"point_wall_stop omits terminal_record despite {filename}",
                )
    return stop


def raise_step_safety_limit(
    context: MeasurementContext,
    directory: Path,
    invocation: JsonObject,
    limit_seconds: int,
    cause: BenchmarkError,
) -> NoReturn:
    """Verify worker session-terminal cleanup proof and stop or fail cleanly on timeout."""
    policy = LiveTerminalPolicy(label="step safety limit", allowed_codes=TIMEOUT_TERMINAL_CODES)
    stage, ordinal, terminal_path = verify_live_terminal_cleanup(
        directory, invocation, cause, policy
    )
    raise StepSafetyLimitError(
        position=(stage, ordinal),
        sample_id=directory.name,
        limit_seconds=limit_seconds,
        reason=STEP_SAFETY_LIMIT_REASON,
        terminal_record=file_record(context.bundle, terminal_path),
    ) from cause


def build_step_safety_stop_record(bundle: Path, stopped: StepSafetyLimitError) -> JsonObject:
    """Build closed trainSessionStepSafetyStop metadata capturing retained stopped-sample files."""
    sample_dir = bundle / "samples" / stopped.sample_id
    return {
        "stage": stopped.stage,
        "ordinal": stopped.ordinal,
        "sample_id": stopped.sample_id,
        "limit_seconds": stopped.limit_seconds,
        "reason": STEP_SAFETY_LIMIT_REASON,
        "terminal_record": stopped.terminal_record,
        "artifact_files": state_file_records(bundle, sample_dir),
    }


def verify_step_safety_stop_metadata(
    root: Path, metadata: JsonObject, budget: TrainTimeBudget
) -> JsonObject:
    """Verify step_safety_stop fields and terminal record once per replay."""
    stop = require_object(metadata["step_safety_stop"], "step_safety_stop")
    require_exact_fields(stop, _STOP_FIELDS, "step_safety_stop")
    stage = require_string(stop["stage"], "step_safety_stop.stage")
    if stage not in STOP_STAGES:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "step_safety_stop stage is unsupported")
    ordinal = require_integer(
        stop["ordinal"], 0, budget.starts_per_point - 1, "step_safety_stop.ordinal"
    )
    verify_stop_progression(stage, ordinal, metadata)
    sample_id = require_string(stop["sample_id"], "step_safety_stop.sample_id")
    limit_seconds = require_integer(
        stop["limit_seconds"], 1, MAXIMUM_STEP_SAFETY_LIMIT_SECONDS, "step_safety_stop.limit"
    )
    if limit_seconds != budget.step_safety_limit_seconds:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "step_safety_stop limit_seconds differs from plan budget"
        )
    if stop["reason"] != STEP_SAFETY_LIMIT_REASON:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "step_safety_stop reason differs")
    if metadata.get("outcome") not in _STOP_OUTCOMES:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "step_safety_stop outcome is invalid")
    verify_terminal_document(root, stop, sample_id)
    return stop


def _verify_stopped_sample_custody(
    context: ReplayContext,
    stop: JsonObject,
    parameters: JsonObject,
    *,
    label: str,
    allow_cancelled: bool = False,
) -> None:
    position: JsonObject = {"stage": stop["stage"], "ordinal": stop["ordinal"]}
    sample_id = require_string(stop["sample_id"], f"{label}.sample_id")
    if sample_id != derived_sample_id(context.raw, position):
        raise BenchmarkError("BENCH_SESSION_REPLAY", f"{label} sample_id differs")
    relative = Path("samples") / sample_id
    memory_path = f"harness-memory/{sample_id}.json"
    raw_terminal = stop["terminal_record"]
    terminal_ref = (
        None if raw_terminal is None else require_object(raw_terminal, f"{label}.terminal_record")
    )
    terminal_seen = terminal_ref is None
    for item in require_array(stop["artifact_files"], f"{label}.artifact_files"):
        file = require_object(item, f"{label} artifact")
        path = require_string(file["path"], f"{label} artifact path")
        if (
            path in context.seen
            or not (path.startswith(relative.as_posix() + "/") or path == memory_path)
            or context.inventory.get(path) != file
        ):
            raise BenchmarkError("BENCH_SESSION_REPLAY", f"{label} artifact custody differs")
        if terminal_ref is not None and file == terminal_ref:
            terminal_seen = True
        context.seen.add(path)
    if not terminal_seen:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", f"{label} artifact_files omits terminal_record"
        )
    directory = context.root / relative
    if records_only(parameters):
        state_record = load_json(directory / "state-record.json", "state record", canonical=True)
        if state_record["status"] != "interrupted" or state_record["position"] != position:
            raise BenchmarkError(
                "BENCH_STATE_RECORD", f"{label} state record status or position differs"
            )
        if state_record["cleanup"] != "eligible_after_record":
            raise BenchmarkError(
                "BENCH_STATE_RECORD", f"{label} state record lacks completed cleanup"
            )
        request = load_json(directory / "request.json", "stopped request", canonical=True)
        verifier = (
            verify_point_wall_sample_record if allow_cancelled else verify_step_safety_sample_record
        )
        verifier(context.root, directory, request, context.initial, context.profile)


def verify_step_safety_stop(context: ReplayContext) -> None:
    """Verify stopped-sample custody, manifest membership, and records-only state cleanup."""
    parameters = require_object(context.raw["measurement_parameters"], "parameters")
    metadata = require_object(context.raw["train_session"], "train_session")
    if metadata.get("limit_reason") == "step_safety_limit":
        stop = require_object(metadata["step_safety_stop"], "step_safety_stop")
        _verify_stopped_sample_custody(context, stop, parameters, label="step_safety_stop")


def verify_point_wall_stop(context: ReplayContext, metadata: JsonObject) -> None:
    """Verify optional interrupted-sample custody when point_wall_time_limit_seconds stopped run."""
    parameters = require_object(context.raw["measurement_parameters"], "parameters")
    if metadata.get("limit_reason") == POINT_WALL_TIME_LIMIT_REASON and (
        "point_wall_stop" in metadata
    ):
        stop = require_object(metadata["point_wall_stop"], "point_wall_stop")
        _verify_stopped_sample_custody(
            context, stop, parameters, label="point_wall_stop", allow_cancelled=True
        )
