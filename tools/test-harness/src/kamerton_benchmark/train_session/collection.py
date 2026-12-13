"""Training completed-work collection: calibration, optional FINISH reference, and scored starts."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ..adaptive.adaptive_budget import final_document_reservation, state_bytes
from ..adaptive.adaptive_history import scope_identity
from ..comparison.trained_weights import comparison_training_engine
from ..forward_session.collection import (
    ExecuteSample,
    ObserveBoundary,
    open_session_custody,
    raise_with_completed_loads,
)
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_object,
)
from ..machine.steady_step_memory import aggregate_session_memory
from ..measurement.measurement_admission import authenticated_route_repeatability
from ..measurement.measurement_parameters import records_only
from ..runtime.source_binding import source_projection
from ..supervision.session_evidence import SESSION_EVIDENCE_FILES
from ..time_budget.time_budget_shared import (
    CORRECTNESS_ALLOWANCE,
    POINT_FILES,
    SAMPLE_FILES,
    BudgetedObservationRequest,
    CorrectnessSessionSpec,
    SessionEvidenceMixin,
    SessionObserver,
    collect_scored_intervals,
    collect_two_correctness_sessions,
    preflight_train_session,
)
from ..time_budget.train_sequence_inputs import train_cycle_steps, training_input_summary
from .errors import StepSafetyLimitError
from .parameters import (
    TRAIN_SESSION_BASIS,
    TRAIN_SESSION_POLICY,
    TRAIN_SESSION_SAFETY_BOUND,
    TrainTimeBudget,
    scored_start_counts,
    train_session_observations,
)
from .policy import (
    assess_train_repeatability,
    check_finish_growth,
    freeze_calibration,
    train_point_outcome,
)
from .session import is_gpu_execution
from .step_safety import build_step_safety_stop_record

if TYPE_CHECKING:
    from ..measurement.measurement_execution import MeasurementContext

CALIBRATION_COUNTS: JsonObject = {
    "session_work_limit": TRAIN_SESSION_SAFETY_BOUND,
    "warm_round_work_count": None,
    "warm_round_count": None,
    "measured_work_count": None,
}

__all__ = [
    "CALIBRATION_COUNTS",
    "TrainSessionCollector",
    "collect_train_session_correctness",
    "preflight_train_session",
    "train_session_invocation",
]


def train_session_invocation(
    context: MeasurementContext, stage: str, ordinal: int, counts: JsonObject
) -> JsonObject:
    """Build closed trainSessionContext for one training session."""
    return {
        "kind": TRAIN_SESSION_BASIS,
        "policy": TRAIN_SESSION_POLICY,
        "stage": stage,
        "ordinal": ordinal,
        "source": source_projection(context.binding),
        **counts,
    }


def _collect_scored_memories(intervals: list[JsonValue]) -> list[JsonObject]:
    memories: list[JsonObject] = []
    for item in intervals:
        sample = require_object(require_object(item, "interval")["sample"], "sample")
        record = require_object(sample["session_time_budget"], "session record")
        if type(record["measured_duration_ns"]) is not int:
            continue
        if "external_memory" not in sample:
            raise BenchmarkError(
                "BENCH_MEMORY_RECORD", "timed scored train interval missing external_memory"
            )
        memories.append(require_object(sample["external_memory"], "external_memory"))
    return memories


class TrainSessionCollector(SessionEvidenceMixin[TrainTimeBudget]):
    """Collect calibration, optional FINISH reference, and fresh independent scored starts."""

    def __init__(
        self,
        context: MeasurementContext,
        scope: JsonObject,
        execute: ExecuteSample,
        boundary: ObserveBoundary,
    ) -> None:
        parameters = require_object(context.plan.measurement_parameters, "parameters")
        self.declared_repeatable = authenticated_route_repeatability(
            context.bundle, context.cell.requested_execution, context.binding
        )
        self.weights_only = (
            comparison_training_engine(context.cell.engine_id, context.binding) is not None
        )
        custody = open_session_custody(context, boundary)
        self._init_budgeted_collector(
            SessionObserver(
                context,
                scope,
                execute,
                boundary,
                custody.lock,
                lambda err, done: raise_with_completed_loads(context, err, done),
            ),
            TrainTimeBudget.from_parameters(parameters),
            (custody.started, custody.checkpoints),
        )
        self.metadata = {
            "policy": TRAIN_SESSION_POLICY,
            "outcome": "unmeasurable_within_plan_limits",
            "limit_reason": None,
            "training_inputs": training_input_summary(context.profile),
            "calibration": None,
            "finish_reference": None,
            "frozen": None,
            "intervals": self.intervals,
            "finish_growth_check": check_finish_growth(None, None, []),
            "repeatability_observation": assess_train_repeatability(
                [], declared_repeatable=self.declared_repeatable, weights_only=self.weights_only
            ),
            "scored_set_started": False,
            "scope_sha256": scope_identity(
                context.cell.requested_execution, context.profile, self.parameters
            ),
            "started_ns": self.started,
            "completed_ns": None,
        }

    def _sample_bytes(self) -> int:
        inputs = sum(
            int(str(require_object(require_object(step, "step")["input"], "input")["byte_count"]))
            + int(
                str(require_object(require_object(step, "step")["target"], "target")["byte_count"])
            )
            for step in train_cycle_steps(self.context.profile)
        )
        return inputs + (0 if records_only(self.parameters) else state_bytes(self.context.bundle))

    def _cycle_files(self) -> int:
        return 2 * self.budget.cycle_length

    def _reserve(self, later_sessions: int) -> JsonObject:
        """Reserve active post-RUN records plus retained JSON records for later sessions.

        Under records_only_diagnostic_v1 the active session's 2*K cyclic input files and
        sample_bytes are accounted once by _minimal_session() before launch and by retained_usage()
        while staged on disk, and deleted before the next session starts.
        """
        if not records_only(self.parameters):
            return super()._reserve(later_sessions)
        retained_files = SESSION_EVIDENCE_FILES + SAMPLE_FILES
        retained_bytes = (self.budget.stable_last + 4) * self.largest_exchange_bytes
        return {
            "file_count": SAMPLE_FILES + later_sessions * retained_files + POINT_FILES,
            "byte_count": later_sessions * retained_bytes + final_document_reservation(),
        }

    def _observe(self, stage: str, ordinal: int, counts: JsonObject) -> JsonObject | None:
        later = (
            self.budget.starts_per_point - (ordinal + 1)
            if stage == "score"
            else self.budget.starts_per_point + (0 if stage == "finish_reference" else 1)
        )
        if not self._preflight_session_limits(stage, later):
            return None
        invocation = train_session_invocation(
            self.context,
            stage,
            ordinal,
            {
                **counts,
                "point_started_ns": self.started,
                "prior_scored_run_ns": self.scored_run_ns if stage == "score" else 0,
                "evidence_reserve": self._reserve(later),
            },
        )
        try:
            return self._observe_budgeted_session(
                BudgetedObservationRequest(
                    stage=stage,
                    ordinal=ordinal,
                    counts=counts,
                    invocation=invocation,
                    completed_observations=train_session_observations(self.metadata),
                )
            )
        except StepSafetyLimitError as stopped:
            self.metadata["limit_reason"] = "step_safety_limit"
            self.metadata["step_safety_stop"] = build_step_safety_stop_record(
                self.context.bundle, stopped
            )
            return None

    def calibrate(self) -> JsonObject | None:
        self.checkpoints.write("calibration-started", {"counts": CALIBRATION_COUNTS})
        observation = self._observe("calibration", 0, CALIBRATION_COUNTS)
        if observation is None:
            return None
        self.metadata["calibration"] = observation
        self.checkpoints.write("calibration-finished", observation)
        record = require_object(
            require_object(observation["sample"], "sample")["session_time_budget"], "record"
        )
        frozen = freeze_calibration(record, self.budget.cycle_length)
        if frozen is None:
            stop = str(record["stop"])
            self.metadata["limit_reason"] = (
                stop if stop != "policy_complete" else "calibration_incomplete"
            )
            return None
        self.metadata["frozen"] = frozen
        return frozen

    def collect_finish_reference(self, frozen: JsonObject) -> None:
        if int(str(frozen["N"])) <= 1:
            return
        counts: JsonObject = {
            "session_work_limit": max(self.budget.cycle_length, 1),
            "warm_round_work_count": None,
            "warm_round_count": None,
            "measured_work_count": 1,
        }
        observation = self._observe("finish_reference", 0, counts)
        if observation is not None:
            self.metadata["finish_reference"] = observation

    def score(self, frozen: JsonObject) -> None:
        base: JsonObject = {
            "session_work_limit": frozen["L"],
            "warm_round_work_count": frozen["W"],
            "warm_round_count": frozen["R_warm"],
            "measured_work_count": frozen["N"],
        }
        self.metadata["scored_set_started"] = True
        collect_scored_intervals(
            self.checkpoints,
            interval_count=self.budget.starts_per_point,
            counts=base,
            intervals=self.intervals,
            observe=lambda ordinal: self._observe(
                "score",
                ordinal,
                scored_start_counts(frozen, self.budget, ordinal),
            ),
        )

    def collect(self) -> JsonObject:
        frozen = self.calibrate()
        if frozen is not None:
            self.collect_finish_reference(frozen)
            if int(str(frozen["N"])) <= 1 or self.metadata["finish_reference"] is not None:
                self.score(frozen)
        self.metadata["completed_ns"] = time.perf_counter_ns()
        scored_records = [
            require_object(
                require_object(require_object(item, "interval")["sample"], "sample")[
                    "session_time_budget"
                ],
                "session record",
            )
            for item in self.intervals
        ]
        raw_ref = self.metadata["finish_reference"]
        finish_ref = require_object(raw_ref, "finish_reference") if raw_ref is not None else None
        finish_growth = check_finish_growth(
            require_object(frozen, "frozen") if frozen is not None else None,
            finish_ref,
            scored_records,
        )
        repeatability = assess_train_repeatability(
            scored_records,
            declared_repeatable=self.declared_repeatable,
            weights_only=self.weights_only,
        )
        self.metadata["finish_growth_check"] = finish_growth
        self.metadata["repeatability_observation"] = repeatability
        self.metadata["outcome"] = train_point_outcome(
            self.metadata, finish_growth, repeatability, self.budget.interval_count
        )
        gpu_route = is_gpu_execution(self.context.cell.requested_execution)
        external_memory = aggregate_session_memory(
            _collect_scored_memories(self.intervals), is_gpu_route=gpu_route
        )
        return {
            "warmup": [],
            "pairs": [],
            "correctness_samples": [],
            "ipc_diagnostics": [],
            "train_session": self.metadata,
            "external_memory": external_memory,
            "session_start": self.context.session_start,
            "warmup_stability_observed": self.metadata["outcome"] == "scored",
        }


def collect_train_session_correctness(
    context: MeasurementContext, scope: JsonObject, execute: ExecuteSample
) -> JsonObject:
    """Two untimed correctness training sessions, each executing RUN(1) and FINISH."""
    parameters = require_object(context.plan.measurement_parameters, "parameters")
    budget = TrainTimeBudget.from_parameters(parameters)
    allowance = max(CORRECTNESS_ALLOWANCE, budget.cycle_length)
    declared_repeatable = authenticated_route_repeatability(
        context.bundle, context.cell.requested_execution, context.binding
    )
    samples = collect_two_correctness_sessions(
        context,
        scope,
        execute,
        CorrectnessSessionSpec(
            allowance=allowance,
            build_invocation=lambda ordinal, started: train_session_invocation(
                context,
                "correctness",
                ordinal,
                {
                    "session_work_limit": allowance,
                    "warm_round_work_count": None,
                    "warm_round_count": None,
                    "measured_work_count": None,
                    "point_started_ns": started,
                    "prior_scored_run_ns": 0,
                    "evidence_reserve": {"file_count": 0, "byte_count": 0},
                },
            ),
            on_error=lambda err, done: raise_with_completed_loads(context, err, done),
        ),
    )
    return {
        "warmup": [],
        "pairs": [],
        "ipc_diagnostics": [],
        "correctness_samples": samples,
        "train_session": {
            "policy": TRAIN_SESSION_POLICY,
            "outcome": "unmeasurable_within_plan_limits",
            "limit_reason": None,
            "training_inputs": training_input_summary(context.profile),
            "calibration": None,
            "finish_reference": None,
            "frozen": None,
            "intervals": [],
            "finish_growth_check": check_finish_growth(None, None, []),
            "repeatability_observation": assess_train_repeatability(
                [],
                declared_repeatable=declared_repeatable,
                weights_only=comparison_training_engine(context.cell.engine_id, context.binding)
                is not None,
            ),
            "scored_set_started": False,
            "scope_sha256": scope_identity(
                context.cell.requested_execution, context.profile, parameters
            ),
            "started_ns": time.perf_counter_ns(),
            "completed_ns": time.perf_counter_ns(),
        },
        "external_memory": aggregate_session_memory(
            [], is_gpu_route=is_gpu_execution(context.cell.requested_execution)
        ),
    }
