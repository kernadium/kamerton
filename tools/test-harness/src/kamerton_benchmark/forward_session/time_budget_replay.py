"""Replay forward time-budget points and their recorded procedure labels."""

from pathlib import Path

from ..adaptive.adaptive_budget import verify_actual_budget
from ..adaptive.adaptive_checkpoints import verify_checkpoints
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
)
from ..measurement.session_measurement import SESSION_TIMING_SCOPE
from ..publication.wall_observation import verify_session_load_sample
from ..repeatability.assessment import MINIMUM_INDEPENDENT_EXECUTIONS
from ..runtime.source_binding import source_projection
from ..time_budget.duration_schedule import session_interval_durations_ns
from ..time_budget.later_start_stop import verify_later_start_stop_metadata
from ..time_budget.time_budget_core import (
    LATER_START_FAILURE_REASONS,
    POINT_WALL_TIME_LIMIT_REASON,
)
from ..time_budget.time_budget_shared import verify_point_time_limits
from ..train_session.step_safety import verify_point_wall_stop_metadata
from .parameters import (
    SESSION_BASIS,
    is_single_start_slow_calibration,
    session_observations,
)
from .replay import verify_fresh_session, verify_history_chain
from .scaling_check import verify_scaling_check
from .thread_use import interval_thread_use
from .time_budget import (
    CORRECTNESS_TIMING_SCOPE,
    SESSION_FORWARD_SAFETY_BOUND,
    TIME_BUDGET_POLICY,
    TimeBudget,
    scored_allowance,
    scored_forward_start_counts,
)
from .time_budget_collection import CALIBRATION_COUNTS, correctness_allowance, point_outcome
from .time_budget_session import verify_time_budget_trace

_CONTEXT_FIELDS = frozenset(
    {
        "kind",
        "policy",
        "stage",
        "ordinal",
        "source",
        "session_work_limit",
        "warm_round_work_count",
        "measured_work_count",
        "point_started_ns",
        "prior_scored_run_ns",
        "evidence_reserve",
    }
)
_METADATA_FIELDS = frozenset(
    {
        "policy",
        "outcome",
        "limit_reason",
        "calibration_counts",
        "calibration",
        "frozen",
        "intervals",
        "scored_set_started",
        "scope_sha256",
        "change_identities",
        "prior_measurements",
        "machine_setup",
        "initial_boundary",
        "attempt_id",
        "queue_revision",
        "history_head",
        "history_store_root",
        "started_ns",
        "completed_ns",
        "comparison",
        "scaling_check",
    }
)
_POINT_LIMITS = (
    frozenset(
        {
            "scored_run_budget_seconds",
            POINT_WALL_TIME_LIMIT_REASON,
            "retained_evidence",
            "work_allowance",
        }
    )
    | LATER_START_FAILURE_REASONS
)
_LARGEST = (1 << 63) - 1
_SINGLE_START_SLOW_RUN_COUNT = 2


def _require_context(
    context: JsonValue,
    raw: JsonObject,
    position: tuple[str, int],
    counts: JsonObject,
    *,
    prior_scored_run_ns: int,
) -> None:
    """Every retained session context names this policy, stage, source, counts, and prior budget."""
    stage, ordinal = position
    document = require_object(context, "time-budget session context")
    expected_fields = (
        _CONTEXT_FIELDS | {"measured_interval_count"}
        if "measured_interval_count" in counts
        else _CONTEXT_FIELDS
    )
    require_exact_fields(document, expected_fields, "time-budget session context")
    reserve = require_object(document["evidence_reserve"], "evidence reserve")
    require_exact_fields(reserve, frozenset({"file_count", "byte_count"}), "evidence reserve")
    for name in ("file_count", "byte_count"):
        require_integer(reserve[name], 0, _LARGEST, "evidence reserve")
    require_integer(document["point_started_ns"], 1, _LARGEST, "point start")
    require_integer(document["prior_scored_run_ns"], 0, _LARGEST, "prior scored run")
    expected = {
        "kind": SESSION_BASIS,
        "policy": TIME_BUDGET_POLICY,
        "stage": stage,
        "ordinal": ordinal,
        "source": source_projection(require_object(raw["binding"], "binding")),
        "prior_scored_run_ns": prior_scored_run_ns,
        **counts,
    }
    if any(document[name] != value for name, value in expected.items()):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "time-budget session context differs")


def time_budget_positions(raw: JsonObject) -> list[tuple[JsonValue, JsonObject, int]]:
    """Each retained sample with its identity position and the work its request declared."""
    metadata = require_object(raw["forward_session"], "forward session")
    if raw["warmup"] or raw["pairs"] or raw["ipc_diagnostics"]:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "session result has unexpected observations")
    if metadata.get("policy") != TIME_BUDGET_POLICY:
        raise BenchmarkError("BENCH_SESSION_POLICY", "result lacks its sampling policy")
    if raw["report_kind"] == "correctness":
        return _correctness_positions(raw, metadata)
    if raw["correctness_samples"]:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "timed session includes correctness samples")
    started = metadata["started_ns"]
    result: list[tuple[JsonValue, JsonObject, int]] = []
    if metadata["calibration"] is not None:
        record = _observation(
            metadata["calibration"],
            {"stage": "calibration", "ordinal": 0},
            CALIBRATION_COUNTS,
        )
        sample = require_object(record["sample"], "sample")
        _require_context(
            sample["session_context"],
            raw,
            ("calibration", 0),
            CALIBRATION_COUNTS,
            prior_scored_run_ns=0,
        )
        _require_start(sample, started)
        result.append(
            (sample, require_object(record["position"], "position"), SESSION_FORWARD_SAFETY_BOUND)
        )
    frozen = metadata["frozen"]
    intervals = require_array(metadata["intervals"], "intervals")
    if intervals and frozen is None:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "scored intervals lack frozen counts")
    parameters = require_object(raw["measurement_parameters"], "parameters")
    budget = TimeBudget.from_parameters(parameters)
    cycle = int(str(parameters["inference_cycle_length"]))
    prior_scored_run_ns = 0
    for ordinal, value in enumerate(intervals):
        counts = scored_forward_start_counts(
            require_object(frozen, "frozen"), budget, cycle, ordinal
        )
        record = _observation(value, {"stage": "score", "ordinal": ordinal}, counts)
        sample = require_object(record["sample"], "sample")
        _require_context(
            sample["session_context"],
            raw,
            ("score", ordinal),
            counts,
            prior_scored_run_ns=prior_scored_run_ns,
        )
        _require_start(sample, started)
        session_record = require_object(sample["session_time_budget"], "session record")
        prior_scored_run_ns += sum(session_interval_durations_ns(session_record))
        position = require_object(record["position"], "position")
        result.append((sample, position, int(str(counts["session_work_limit"]))))
    return result


def _observation(value: JsonValue, position: JsonObject, counts: JsonObject) -> JsonObject:
    record = require_object(value, "session observation")
    require_exact_fields(
        record,
        frozenset({"position", "counts", "sample", "before", "after"}),
        "session observation",
    )
    if record["position"] != position or record["counts"] != counts:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "session observation position differs")
    return record


def _require_start(sample: JsonObject, started: JsonValue) -> None:
    context = require_object(sample["session_context"], "context")
    if context["point_started_ns"] != started:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "session names another point start")


def _correctness_positions(
    raw: JsonObject, metadata: JsonObject
) -> list[tuple[JsonValue, JsonObject, int]]:
    if metadata != {
        "policy": TIME_BUDGET_POLICY,
        "outcome": "correctness",
        "work_count": 1,
    }:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "correctness session record differs")
    samples = require_array(raw["correctness_samples"], "correctness samples")
    if len(samples) != MINIMUM_INDEPENDENT_EXECUTIONS:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "two correctness transactions are required")
    allowance = correctness_allowance(require_object(raw["measurement_parameters"], "parameters"))
    counts: JsonObject = {
        "session_work_limit": allowance,
        "warm_round_work_count": None,
        "measured_work_count": None,
    }
    result: list[tuple[JsonValue, JsonObject, int]] = []
    for ordinal, value in enumerate(samples):
        sample = require_object(value, "sample")
        _require_context(
            sample["session_context"], raw, ("correctness", ordinal), counts, prior_scored_run_ns=0
        )
        result.append((sample, {"stage": "correctness", "ordinal": ordinal}, allowance))
    return result


def verify_time_budget_sample(
    directory: Path, raw: JsonObject, sample: JsonObject, response: JsonObject
) -> None:
    """Rebuild the session record from its retained trace and require every copy to match."""
    parameters = require_object(raw["measurement_parameters"], "parameters")
    trace = load_json(directory / "session-trace.json", "ordinary session trace", canonical=True)
    record = verify_time_budget_trace(directory, trace, parameters)
    measured = raw["report_kind"] == "benchmark"
    exchanges = require_array(trace["exchanges"], "exchanges")
    ready = require_object(exchanges[0], "READY")
    verify_session_load_sample(ready, sample, response)
    if (
        sample["session_time_budget"] != record
        or response["session_time_budget"] != record
        or sample["session_context"] != trace["context"]
        or sample["session_empty"] != exchanges[1]
        or sample["preparation_to_ready"] != ready["preparation_wall_observation"]
        or sample["timing_scope"]
        != (SESSION_TIMING_SCOPE if measured else CORRECTNESS_TIMING_SCOPE)
        or response["duration_ns"] != (record["measured_duration_ns"] if measured else None)
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "time-budget session record differs")
    threads = interval_thread_use(exchanges, record, response.get("child_affinity_observation"))
    if sample.get("engine_thread_use") != threads or response.get("engine_thread_use") != threads:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "engine thread use differs from its trace")


def verify_time_budget_metadata(root: Path, raw: JsonObject, profile: JsonObject) -> None:
    """The point's selection, limits, history custody, boundaries and checkpoints."""
    if raw["report_kind"] != "benchmark":
        return
    parameters = require_object(raw["measurement_parameters"], "parameters")
    budget = TimeBudget.from_parameters(parameters)
    metadata = require_object(raw["forward_session"], "forward session")
    limit_reason = metadata.get("limit_reason")
    expected_fields = (
        _METADATA_FIELDS | {"later_start_stop"}
        if limit_reason in LATER_START_FAILURE_REASONS
        else (
            _METADATA_FIELDS | {"point_wall_stop"}
            if limit_reason == POINT_WALL_TIME_LIMIT_REASON and "point_wall_stop" in metadata
            else _METADATA_FIELDS
        )
    )
    require_exact_fields(metadata, expected_fields, "time-budget point")
    if limit_reason in LATER_START_FAILURE_REASONS:
        verify_later_start_stop_metadata(metadata, budget)
    elif "point_wall_stop" in metadata:
        verify_point_wall_stop_metadata(root, metadata, budget)
    verify_scaling_check(metadata, parameters)
    if metadata["calibration_counts"] != CALIBRATION_COUNTS:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "calibration declaration differs")
    verify_actual_budget(root, parameters, metadata)
    store_root = verify_history_chain(root, raw, profile, metadata)
    started = require_integer(metadata["started_ns"], 1, _LARGEST, "point start")
    completed = require_integer(metadata["completed_ns"], started, _LARGEST, "point completion")
    _verify_selection(
        metadata,
        budget,
        int(str(parameters["inference_cycle_length"])),
        elapsed_ns=completed - started,
    )
    _verify_boundaries(root, metadata, (started, completed))
    if raw["warmup_stability_observed"] is not (metadata["outcome"] == "scored"):
        raise BenchmarkError("BENCH_SESSION_WARM", "warmup observation differs")
    verify_checkpoints(root, raw, store_root=store_root)


def _session_record(value: JsonValue) -> JsonObject:
    sample = require_object(require_object(value, "observation")["sample"], "sample")
    return require_object(sample["session_time_budget"], "session record")


def _verify_single_start_slow(
    metadata: JsonObject,
    record: JsonObject,
    budget: TimeBudget,
    intervals: list[JsonValue],
) -> None:
    runs = require_array(record["runs"], "calibration runs")
    if len(runs) != _SINGLE_START_SLOW_RUN_COUNT:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "single-start slow session run count differs")
    first = require_object(runs[0], "first run")
    second = require_object(runs[1], "second run")
    if (
        first["phase"] != "ramp"
        or first["work_count"] != 1
        or int(str(first["duration_ns"])) <= budget.scored_run_budget_ns
        or second["phase"] != "measured"
        or second["work_count"] != 1
        or record["warm_end"] != "scored_run_budget_seconds"
    ):
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "single-start slow calibration contradicts scored budget rule"
        )
    if (
        metadata["scored_set_started"] is not False
        or intervals
        or metadata["limit_reason"] != "scored_run_budget_seconds"
    ):
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "single-start slow point must stop after its single start"
        )


def _verify_selection(
    metadata: JsonObject, budget: TimeBudget, cycle_length: int, *, elapsed_ns: int
) -> None:
    """Frozen counts follow from calibration; limits and outcome follow from what was retained."""
    reason = metadata["limit_reason"]
    calibration = metadata["calibration"]
    expected_frozen: JsonObject | None = None
    single_start_slow = calibration is not None and is_single_start_slow_calibration(calibration)
    if calibration is None:
        if reason not in _POINT_LIMITS:
            raise BenchmarkError("BENCH_SESSION_REPLAY", "missing calibration lacks its limit")
    else:
        record = _session_record(calibration)
        if record["calibrated_work_count"] is None:
            stop = str(record["stop"])
            if reason != (stop if stop != "policy_complete" else "calibration_incomplete"):
                raise BenchmarkError("BENCH_SESSION_REPLAY", "incomplete calibration reason")
        else:
            expected_frozen = _expected_frozen(record, budget, cycle_length)
    if metadata["frozen"] != expected_frozen:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "frozen counts differ from calibration")
    intervals = require_array(metadata["intervals"], "intervals")
    if single_start_slow:
        _verify_single_start_slow(metadata, _session_record(calibration), budget, intervals)
    else:
        if metadata["scored_set_started"] is not (expected_frozen is not None) or (
            len(intervals) > budget.starts_per_point
        ):
            raise BenchmarkError("BENCH_SESSION_REPLAY", "scored set differs from calibration")
        if expected_frozen is not None:
            scored_records = [_session_record(item) for item in intervals]
            verify_point_time_limits(
                budget,
                reason,
                scored_records,
                elapsed_ns=elapsed_ns,
                allowed_limits=_POINT_LIMITS,
            )
    if metadata["outcome"] != point_outcome(metadata, budget.interval_count):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "point outcome differs from its sessions")


def _expected_frozen(record: JsonObject, budget: TimeBudget, cycle_length: int) -> JsonObject:
    round_work = int(str(record["warm_round_work_count"]))
    measured = int(str(record["calibrated_work_count"]))
    allowance = scored_allowance(
        (round_work, measured, cycle_length), int(str(record["fastest_round_ns"])), budget
    )
    return {
        "counts": {
            "session_work_limit": allowance["session_work_limit"],
            "warm_round_work_count": round_work,
            "measured_work_count": measured,
        },
        "fastest_round_ns": record["fastest_round_ns"],
        "allowance": allowance,
        "calibration_warm_end": record["warm_end"],
    }


def _verify_boundaries(root: Path, metadata: JsonObject, window: tuple[int, int]) -> None:
    """Fresh nonces, and preparation before each OPEN, all inside the point's window."""
    nonces: set[str] = set()
    for value in session_observations(metadata):
        sample = require_object(require_object(value, "observation")["sample"], "sample")
        verify_fresh_session(root, sample, nonces, window)
