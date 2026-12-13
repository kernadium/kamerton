"""Shared live evidence room and session collection helpers for time-budget policies."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from ..adaptive.adaptive_budget import (
    final_document_reservation,
    preflight_tuning_budget,
    retained_usage,
)
from ..comparison.identity import PYTORCH_ENGINE_ID
from ..jsonio import BenchmarkError, JsonObject, JsonValue, require_object
from ..measurement.measurement_parameters import records_only
from ..ordinary.ordinary_requests import configuration
from ..storage.training_extents import admitted_shape_configuration, fp32_parameter_extent
from ..supervision.session_evidence import (
    EXCHANGE_INDEX,
    RECEIVED_STREAM,
    SENT_STREAM,
    SESSION_EVIDENCE_FILES,
    STDERR_STREAM,
)
from ..train_session.errors import PointWallStopError
from ..train_session.parameters import TrainTimeBudget
from ..train_session.step_safety import build_point_wall_stop_record
from .duration_schedule import session_interval_durations_ns
from .later_start_stop import build_later_start_stop_record, classify_later_start_error
from .time_budget_core import POINT_WALL_TIME_LIMIT_REASON, BaseTimeBudget, completed_ns

if TYPE_CHECKING:
    from ..adaptive.adaptive_checkpoints import CheckpointWriter
    from ..forward_session.collection import ExecuteSample, ObserveBoundary
    from ..measurement.measurement_execution import MeasurementContext
    from ..models import BenchmarkCell, BenchmarkPlan

SAMPLE_FILES = 13
POINT_FILES = 8
EXCHANGE_BYTES_FLOOR = 16 << 10
CORRECTNESS_ALLOWANCE = 2
_NANOSECONDS = 1_000_000_000
_TWO = 2
_EVIDENCE_FILES = (SENT_STREAM, RECEIVED_STREAM, STDERR_STREAM, EXCHANGE_INDEX)
_SESSION_LIMIT_STOPS = frozenset(
    {
        "scored_run_budget_seconds",
        POINT_WALL_TIME_LIMIT_REASON,
        "retained_evidence",
        "work_allowance",
    }
)

__all__ = [
    "CORRECTNESS_ALLOWANCE",
    "EXCHANGE_BYTES_FLOOR",
    "POINT_FILES",
    "SAMPLE_FILES",
    "BudgetedObservationRequest",
    "CorrectnessSessionSpec",
    "ObservedSessionRequest",
    "SessionEvidenceMixin",
    "SessionEvidenceRoom",
    "SessionObserver",
    "collect_scored_intervals",
    "collect_two_correctness_sessions",
    "completed_ns",
    "has_room_for_session",
    "is_point_wall_limit_error",
    "minimal_session_budget",
    "preflight_session_protocol",
    "preflight_train_session",
    "run_observed_session",
    "session_evidence_reserve",
    "verify_point_time_limits",
]


@dataclass(slots=True)
class SessionEvidenceRoom:
    """Live-only room for the next exchanges, preserving later sessions' reserved minimum."""

    context: MeasurementContext
    invocation: JsonObject
    directory: Path
    largest_exchange_bytes: int = 0
    retained_bytes: int = 0

    def observe(self) -> None:
        retained = sum((self.directory / name).stat().st_size for name in _EVIDENCE_FILES)
        self.largest_exchange_bytes = max(
            self.largest_exchange_bytes, retained - self.retained_bytes
        )
        self.retained_bytes = retained

    def allows(self, exchanges: int) -> bool:
        parameters = require_object(self.context.plan.measurement_parameters, "parameters")
        settings = require_object(parameters["session_time_budget"], "session time budget")
        reserve = require_object(self.invocation["evidence_reserve"], "evidence reserve")
        usage = retained_usage(
            self.context.bundle,
            parameters,
            active_forward_sample=self.directory,
        )
        files = int(str(usage["file_count"])) + int(str(reserve["file_count"]))
        size = (
            int(str(usage["byte_count"]))
            + _TWO * self.largest_exchange_bytes * exchanges
            + int(str(reserve["byte_count"]))
        )
        return files <= int(str(settings["evidence_file_limit"])) and size <= int(
            str(settings["evidence_byte_limit"])
        )


def minimal_session_budget(
    cycle_files: int, sample_bytes: int, stable_last: int, largest_exchange_bytes: int
) -> tuple[int, int]:
    """Files and bytes of one minimal legal scored session."""
    exchanges = stable_last + 4
    files = SESSION_EVIDENCE_FILES + cycle_files + SAMPLE_FILES
    return files, exchanges * largest_exchange_bytes + sample_bytes


def session_evidence_reserve(
    cycle_files: int,
    sample_bytes: int,
    stable_last: int,
    largest_exchange_bytes: int,
    later_sessions: int,
) -> JsonObject:
    """Files and bytes a running session must reserve for itself, later sessions, and reports."""
    files, size = minimal_session_budget(
        cycle_files, sample_bytes, stable_last, largest_exchange_bytes
    )
    own_files = cycle_files + SAMPLE_FILES
    return {
        "file_count": own_files + later_sessions * files + POINT_FILES,
        "byte_count": sample_bytes + later_sessions * size + final_document_reservation(),
    }


def has_room_for_session(
    bundle: Path,
    parameters: JsonObject,
    *,
    minimal: tuple[int, int],
    reserve: JsonObject,
) -> bool:
    """Return whether bundle usage plus minimal session and reserve fit inside budget limits."""
    settings = require_object(parameters["session_time_budget"], "session time budget")
    usage = retained_usage(bundle, parameters)
    files, size = minimal
    return int(str(usage["file_count"])) + files + int(str(reserve["file_count"])) <= int(
        str(settings["evidence_file_limit"])
    ) and int(str(usage["byte_count"])) + size + int(str(reserve["byte_count"])) <= int(
        str(settings["evidence_byte_limit"])
    )


@dataclass(frozen=True, slots=True)
class BudgetedObservationRequest:
    """Parameters for one budgeted session observation on SessionEvidenceMixin."""

    stage: str
    ordinal: int
    counts: JsonObject
    invocation: JsonObject
    completed_observations: list[JsonValue]


class SessionEvidenceMixin[BudgetT: BaseTimeBudget]:
    """Shared session evidence budget checks for time-budget collectors."""

    context: MeasurementContext
    scope: JsonObject
    execute: ExecuteSample
    boundary: ObserveBoundary
    lock: JsonObject
    parameters: JsonObject
    budget: BudgetT
    started: int
    checkpoints: CheckpointWriter
    largest_exchange_bytes: int
    intervals: list[JsonValue]
    metadata: JsonObject
    point_deadline_ns: int
    scored_run_ns: int
    _observer: SessionObserver

    def _init_budgeted_collector(
        self,
        observer: SessionObserver,
        budget: BudgetT,
        custody: tuple[int, CheckpointWriter],
    ) -> None:
        self._observer = observer
        self.context, self.scope = observer.context, observer.scope
        self.execute, self.boundary, self.lock = (
            observer.execute,
            observer.boundary,
            observer.lock,
        )
        self.parameters = require_object(observer.context.plan.measurement_parameters, "parameters")
        self.budget = budget
        self.started, self.checkpoints = custody
        self.point_deadline_ns = self.started + self.budget.point_wall_time_limit_ns
        self.scored_run_ns = 0
        self.largest_exchange_bytes = EXCHANGE_BYTES_FLOOR
        self.intervals = []

    def _cycle_files(self) -> int:
        raise NotImplementedError

    def _sample_bytes(self) -> int:
        raise NotImplementedError

    def _minimal_session(self) -> tuple[int, int]:
        return minimal_session_budget(
            self._cycle_files(),
            self._sample_bytes(),
            self.budget.stable_last,
            self.largest_exchange_bytes,
        )

    def _reserve(self, later_sessions: int) -> JsonObject:
        return session_evidence_reserve(
            self._cycle_files(),
            self._sample_bytes(),
            self.budget.stable_last,
            self.largest_exchange_bytes,
            later_sessions,
        )

    def _room_for_session(self, later_sessions: int) -> bool:
        return has_room_for_session(
            self.context.bundle,
            self.parameters,
            minimal=self._minimal_session(),
            reserve=self._reserve(later_sessions),
        )

    def _preflight_session_limits(self, stage: str, later_sessions: int) -> bool:
        """Check point wall-time, scored-RUN budget, and retained-evidence limits before launch."""
        if self.metadata["limit_reason"] is not None:
            return False
        if time.perf_counter_ns() >= self.point_deadline_ns:
            self.metadata["limit_reason"] = POINT_WALL_TIME_LIMIT_REASON
            return False
        if stage == "score" and self.scored_run_ns >= self.budget.scored_run_budget_ns:
            self.metadata["limit_reason"] = "scored_run_budget_seconds"
            return False
        if not self._room_for_session(later_sessions):
            self.metadata["limit_reason"] = "retained_evidence"
            return False
        return True

    def _has_completed_scored_interval(self, observations: list[JsonValue]) -> bool:
        for item in observations:
            sample = require_object(require_object(item, "completed session")["sample"], "sample")
            record = require_object(sample["session_time_budget"], "session record")
            if session_interval_durations_ns(record):
                return True
        return False

    def _observe_budgeted_session(self, request: BudgetedObservationRequest) -> JsonObject | None:
        """Execute one budgeted session and record outer wall-limit stops and scored durations."""
        observed_request = ObservedSessionRequest(
            stage=request.stage,
            ordinal=request.ordinal,
            counts=request.counts,
            invocation=request.invocation,
            deadline_ns=self.point_deadline_ns,
            completed_samples=[
                require_object(item, "completed session")["sample"]
                for item in request.completed_observations
            ],
        )
        try:
            observation = run_observed_session(self._observer, observed_request)
        except PointWallStopError as stopped:
            self.metadata["limit_reason"] = POINT_WALL_TIME_LIMIT_REASON
            self.metadata["point_wall_stop"] = build_point_wall_stop_record(
                self.context.bundle, stopped
            )
            return None
        except BenchmarkError as error:
            if is_point_wall_limit_error(error, self.point_deadline_ns):
                self.metadata["limit_reason"] = POINT_WALL_TIME_LIMIT_REASON
                return None
            if (
                request.stage == "score"
                and request.ordinal >= 1
                and self._has_completed_scored_interval(self.intervals)
            ):
                classified = classify_later_start_error(error)
                if classified is not None:
                    reason, error_code = classified
                    self.metadata["limit_reason"] = reason
                    self.metadata["later_start_stop"] = build_later_start_stop_record(
                        self.context.bundle,
                        self.scope,
                        ordinal=request.ordinal,
                        reason=reason,
                        error_code=error_code,
                    )
                    return None
            raise
        record = require_object(
            require_object(observation["sample"], "sample")["session_time_budget"],
            "session record",
        )
        if request.stage == "score":
            self.scored_run_ns += sum(session_interval_durations_ns(record))
        stop = str(record["stop"])
        if stop in _SESSION_LIMIT_STOPS and self.metadata["limit_reason"] is None:
            self.metadata["limit_reason"] = stop
        return observation


def preflight_session_protocol(
    parameters: JsonObject,
    profile: JsonObject,
    references: list[JsonObject],
    *,
    sessions: int,
    limit_messages: tuple[str, str],
) -> None:
    """Verify minimal session protocol files and final documents fit inside budget limits."""
    protocol_files = sessions * SESSION_EVIDENCE_FILES
    preflight_tuning_budget(
        parameters,
        profile,
        references,
        [1] * sessions,
        protocol=(protocol_files, final_document_reservation()),
    )
    settings = require_object(parameters["session_time_budget"], "session time budget")
    file_limit_error, byte_limit_error = limit_messages
    if protocol_files + len(references) + POINT_FILES > int(str(settings["evidence_file_limit"])):
        raise BenchmarkError("BENCH_ARTIFACT_BUDGET", file_limit_error)
    if final_document_reservation() > int(str(settings["evidence_byte_limit"])):
        raise BenchmarkError("BENCH_ARTIFACT_BUDGET", byte_limit_error)


def _preflight_comparison_trained_weights(
    parameters: JsonObject,
    profile: JsonObject,
    cell: BenchmarkCell,
    *,
    sessions: int,
) -> None:
    """Refuse non-records-only comparison training before launch if raw trained weights cannot fit.

    Weights-only comparison replay requires raw ``outputs/next_parameters`` TensorPack bytes for
    layout proof; under the 128 MiB evidence cap this fits network-1 correctness runs (two
    33,896,832-byte packs plus final-document reservation) and refuses larger models such as
    network-2 (302,152,064 bytes per pack) before any engine launches.
    """
    settings = require_object(parameters["session_time_budget"], "session time budget")
    byte_limit = int(str(settings["evidence_byte_limit"]))
    model = admitted_shape_configuration(
        configuration(profile, cell.requested_execution, training=True)
    ).model_configuration
    weights_bytes = fp32_parameter_extent(model)[0]
    if sessions * weights_bytes + final_document_reservation() > byte_limit:
        raise BenchmarkError(
            "BENCH_ARTIFACT_BUDGET",
            "comparison trained weights exceed evidence byte limit before launch",
        )


def preflight_train_session(
    work: tuple[BenchmarkPlan, BenchmarkCell],
    profile: JsonObject,
    references: list[JsonObject],
    adaptive_context: JsonObject | None,
) -> list[JsonValue]:
    """Refuse a training session plan whose evidence bounds cannot hold its minimal sequence."""
    plan, cell = work
    parameters = require_object(plan.measurement_parameters, "parameters")
    if adaptive_context is not None:
        raise BenchmarkError(
            "BENCH_SESSION_SCOPE", "train session baseline is not a tuning invocation"
        )
    budget = TrainTimeBudget.from_parameters(parameters)
    measured = plan.report_kind == "benchmark"
    sessions = _TWO + budget.starts_per_point if measured else _TWO
    preflight_session_protocol(
        parameters,
        profile,
        references,
        sessions=sessions,
        limit_messages=(
            "train session protocol exceeds evidence file limit",
            "train session final documents exceed evidence byte limit",
        ),
    )
    if cell.engine_id == PYTORCH_ENGINE_ID and not (records_only(parameters) and measured):
        _preflight_comparison_trained_weights(parameters, profile, cell, sessions=sessions)
    return []


@dataclass(frozen=True, slots=True)
class SessionObserver:
    """Bound execution callbacks and shared lock for boundary-bracketed session collection."""

    context: MeasurementContext
    scope: JsonObject
    execute: ExecuteSample
    boundary: ObserveBoundary
    lock: JsonObject
    on_error: Callable[[BenchmarkError, list[JsonValue]], NoReturn]


@dataclass(frozen=True, slots=True)
class ObservedSessionRequest:
    """Closed parameters for running one boundary-bracketed session observation."""

    stage: str
    ordinal: int
    counts: JsonObject
    invocation: JsonObject
    deadline_ns: int | None
    completed_samples: list[JsonValue]


def run_observed_session(observer: SessionObserver, request: ObservedSessionRequest) -> JsonObject:
    """Execute one boundary-bracketed session sample, enriching errors with completed loads."""
    context = observer.context
    position: JsonObject = {"stage": request.stage, "ordinal": request.ordinal}
    requested = context.cell.requested_execution
    before = observer.boundary(requested, context.binding, observer.lock)
    try:
        sample = observer.execute(
            replace(context, deadline_ns=request.deadline_ns, adaptive_context=request.invocation),
            observer.scope,
            position,
            int(str(request.counts["session_work_limit"])),
        )
    except BenchmarkError as error:
        observer.on_error(error, request.completed_samples)
    after = observer.boundary(requested, context.binding, observer.lock)
    return {
        "position": position,
        "counts": request.counts,
        "sample": sample,
        "before": before,
        "after": after,
    }


def collect_scored_intervals(
    checkpoints: CheckpointWriter,
    *,
    interval_count: int,
    counts: JsonObject,
    intervals: list[JsonValue],
    observe: Callable[[int], JsonObject | None],
) -> None:
    """Checkpoint and execute up to interval_count fresh independent scored sessions."""
    checkpoints.write("score-started", {"counts": counts, "intervals": []})
    for ordinal in range(interval_count):
        observation = observe(ordinal)
        if observation is None:
            break
        intervals.append(observation)
    checkpoints.write("score-finished", {"counts": counts, "intervals": intervals})


@dataclass(frozen=True, slots=True)
class CorrectnessSessionSpec:
    """Allowance and callbacks for two untimed correctness sessions."""

    allowance: int
    build_invocation: Callable[[int, int], JsonObject]
    on_error: Callable[[BenchmarkError, list[JsonValue]], NoReturn]


_WALL_TIMEOUT_ERROR_CODES = frozenset(
    {"BENCH_SESSION_TIMEOUT", "BENCH_WORKER_TIMEOUT", "BENCH_ENGINE_TIMEOUT"}
)


def is_point_wall_limit_error(error: BenchmarkError, deadline_ns: int) -> bool:
    """True when a session raised the point wall-time sentinel or timed out past the outer cap."""
    return error.code == "BENCH_POINT_WALL_LIMIT" or (
        error.code in _WALL_TIMEOUT_ERROR_CODES and time.perf_counter_ns() >= deadline_ns
    )


def verify_point_time_limits(
    budget: BaseTimeBudget,
    reason: JsonValue,
    scored_records: list[JsonObject],
    *,
    elapsed_ns: int,
    allowed_limits: frozenset[str],
) -> None:
    """Verify scored-RUN and whole-point wall-time stop consistency against retained timings."""
    timed_intervals = sum(len(session_interval_durations_ns(rec)) for rec in scored_records)
    total_scored_run_ns = sum(sum(session_interval_durations_ns(rec)) for rec in scored_records)
    if timed_intervals < budget.interval_count and reason not in allowed_limits:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "short scored set lacks its limit")
    if reason == "scored_run_budget_seconds" and (
        total_scored_run_ns < budget.scored_run_budget_ns
        or timed_intervals >= budget.interval_count
    ):
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "scored-run budget limit contradicts retained durations"
        )
    if reason == POINT_WALL_TIME_LIMIT_REASON and (
        elapsed_ns < budget.point_wall_time_limit_ns or timed_intervals >= budget.interval_count
    ):
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "point wall-time limit contradicts retained point duration"
        )
    for stop_limit in ("scored_run_budget_seconds", POINT_WALL_TIME_LIMIT_REASON):
        if any(rec["stop"] == stop_limit for rec in scored_records) and reason != stop_limit:
            raise BenchmarkError(
                "BENCH_SESSION_REPLAY", f"{stop_limit} stop lacks point limit_reason"
            )


def collect_two_correctness_sessions(
    context: MeasurementContext,
    scope: JsonObject,
    execute: ExecuteSample,
    spec: CorrectnessSessionSpec,
) -> list[JsonValue]:
    """Run two untimed correctness sessions sharing the same work allowance."""
    deadline = time.perf_counter_ns() + context.cell.timeout_seconds * _NANOSECONDS
    samples: list[JsonValue] = []
    for ordinal in range(_TWO):
        invocation = spec.build_invocation(ordinal, time.perf_counter_ns())
        try:
            sample = execute(
                replace(context, adaptive_context=invocation, deadline_ns=deadline),
                scope,
                {"stage": "correctness", "ordinal": ordinal},
                spec.allowance,
            )
        except BenchmarkError as error:
            spec.on_error(error, samples)
        samples.append(sample)
    return samples
