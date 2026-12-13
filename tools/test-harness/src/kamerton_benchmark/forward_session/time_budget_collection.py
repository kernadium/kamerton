"""Forward time-budget points: one calibration session, then fresh scored sessions.

The calibration session finds the warm round W by a doubling ramp, warms until stable after the
minimum time (or records that it was not stable at the maximum), then calibrates the measured
count N on warm steps. Scored sessions warm with rounds of W under the same rule and time one RUN
of N. Every session is retained; nothing is trimmed, replaced or retried.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ..adaptive.adaptive_budget import (
    inference_loss_bytes,
    state_bytes,
)
from ..adaptive.adaptive_history import preflight_history, scope_identity
from ..jsonio import BenchmarkError, JsonObject, JsonValue, require_object
from ..measurement.measurement_inference_inputs import inference_cycle_steps
from ..measurement.measurement_parameters import records_only
from ..runtime.source_binding import source_projection
from ..time_budget.duration_schedule import session_interval_durations_ns
from ..time_budget.time_budget_shared import (
    CORRECTNESS_ALLOWANCE,
    BudgetedObservationRequest,
    CorrectnessSessionSpec,
    SessionEvidenceMixin,
    SessionObserver,
    collect_scored_intervals,
    collect_two_correctness_sessions,
    preflight_session_protocol,
)
from .collection import (
    ExecuteSample,
    ObserveBoundary,
    open_session_custody,
    raise_with_completed_loads,
)
from .parameters import (
    SESSION_BASIS,
    is_single_start_slow_calibration,
    session_observations,
    timed_forward_observations,
)
from .scaling_check import scaling_check
from .time_budget import (
    SESSION_FORWARD_SAFETY_BOUND,
    TIME_BUDGET_POLICY,
    TimeBudget,
    scored_allowance,
    scored_forward_start_counts,
)

if TYPE_CHECKING:
    from ..measurement.measurement_execution import MeasurementContext
    from ..models import BenchmarkCell, BenchmarkPlan
    from ..storage.store import FileStore

# The calibration session knows no step time yet, so it alone declares the safety bound.
CALIBRATION_COUNTS: JsonObject = {
    "session_work_limit": SESSION_FORWARD_SAFETY_BOUND,
    "warm_round_work_count": None,
    "measured_work_count": None,
}


def preflight_time_budget(
    work: tuple[BenchmarkPlan, BenchmarkCell],
    profile: JsonObject,
    references: list[JsonObject],
    store: FileStore | None,
    adaptive_context: JsonObject | None,
) -> list[JsonValue]:
    """Refuse a plan whose limits cannot hold every session's minimal legal sequence.

    Time alone bounds no exchange count, so the worst case is not preflighted: running sessions
    check room before each exchange and record retained_evidence when it runs out.
    """
    plan, cell = work
    parameters = require_object(plan.measurement_parameters, "parameters")
    if adaptive_context is not None:
        raise BenchmarkError(
            "BENCH_SESSION_SCOPE", "forward-session baseline is not a tuning/comparison invocation"
        )
    budget = TimeBudget.from_parameters(parameters)
    measured = plan.report_kind == "benchmark"
    sessions = 1 + budget.starts_per_point if measured else 2
    preflight_session_protocol(
        parameters,
        profile,
        references,
        sessions=sessions,
        limit_messages=(
            "session protocol cannot fit declared file limit",
            "final documents cannot fit declared byte limit",
        ),
    )
    if not measured:
        return []
    return preflight_history(
        parameters,
        scope_identity(cell.requested_execution, profile, parameters),
        store,
        adaptive_context,
    )


def session_invocation(
    context: MeasurementContext, stage: str, ordinal: int, counts: JsonObject
) -> JsonObject:
    """The retained context of one session; replay recomputes every decision from it."""
    return {
        "kind": SESSION_BASIS,
        "policy": TIME_BUDGET_POLICY,
        "stage": stage,
        "ordinal": ordinal,
        "source": source_projection(context.binding),
        **counts,
    }


class TimeBudgetCollector(SessionEvidenceMixin[TimeBudget]):
    """One forward time-budget point, checkpointed before every phase."""

    def __init__(
        self,
        context: MeasurementContext,
        scope: JsonObject,
        execute: ExecuteSample,
        boundary: ObserveBoundary,
    ) -> None:
        parameters = require_object(context.plan.measurement_parameters, "parameters")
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
            TimeBudget.from_parameters(parameters),
            (custody.started, custody.checkpoints),
        )
        self.metadata = {
            "policy": TIME_BUDGET_POLICY,
            "outcome": "unmeasurable_within_plan_limits",
            "limit_reason": None,
            "calibration_counts": CALIBRATION_COUNTS,
            "calibration": None,
            "frozen": None,
            "intervals": self.intervals,
            "scored_set_started": False,
            **custody.metadata,
        }

    def _sample_bytes(self) -> int:
        inputs = sum(
            int(str(require_object(require_object(step, "step")["input"], "input")["byte_count"]))
            for step in inference_cycle_steps(self.context.profile)
        )
        return (
            inputs
            + (0 if records_only(self.parameters) else state_bytes(self.context.bundle))
            + inference_loss_bytes(self.context.profile, 1)
        )

    def _cycle_files(self) -> int:
        return int(str(self.parameters["inference_cycle_length"]))

    def _observe(self, stage: str, ordinal: int, counts: JsonObject) -> JsonObject | None:
        """Run one session after point wall-time, scored-RUN, and evidence checks."""
        later = self.budget.starts_per_point - (ordinal + 1 if stage == "score" else 0)
        if not self._preflight_session_limits(stage, later):
            return None
        invocation = session_invocation(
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
        return self._observe_budgeted_session(
            BudgetedObservationRequest(
                stage=stage,
                ordinal=ordinal,
                counts=counts,
                invocation=invocation,
                completed_observations=session_observations(self.metadata),
            )
        )

    def calibrate(self) -> JsonObject | None:
        """The calibration session's W, N and fastest round, or None with the reason recorded."""
        self.checkpoints.write("calibration-started", {"counts": CALIBRATION_COUNTS})
        observation = self._observe("calibration", 0, CALIBRATION_COUNTS)
        if observation is None:
            return None
        self.metadata["calibration"] = observation
        self.checkpoints.write("calibration-finished", observation)
        record = require_object(
            require_object(observation["sample"], "sample")["session_time_budget"], "record"
        )
        if record["calibrated_work_count"] is None:
            stop = str(record["stop"])
            self.metadata["limit_reason"] = (
                stop if stop != "policy_complete" else "calibration_incomplete"
            )
            return None
        round_work = int(str(record["warm_round_work_count"]))
        measured = int(str(record["calibrated_work_count"]))
        cycle = int(str(self.parameters["inference_cycle_length"]))
        allowance = scored_allowance(
            (round_work, measured, cycle), int(str(record["fastest_round_ns"])), self.budget
        )
        frozen: JsonObject = {
            "counts": {
                "session_work_limit": allowance["session_work_limit"],
                "warm_round_work_count": round_work,
                "measured_work_count": measured,
            },
            "fastest_round_ns": record["fastest_round_ns"],
            "allowance": allowance,
            "calibration_warm_end": record["warm_end"],
        }
        self.metadata["frozen"] = frozen
        if is_single_start_slow_calibration(observation):
            self.metadata["limit_reason"] = "scored_run_budget_seconds"
            self.scored_run_ns += sum(session_interval_durations_ns(record))
        return frozen

    def score(self, frozen: JsonObject) -> None:
        counts = require_object(frozen["counts"], "frozen counts")
        cycle = int(str(self.parameters["inference_cycle_length"]))
        self.metadata["scored_set_started"] = True
        collect_scored_intervals(
            self.checkpoints,
            interval_count=self.budget.starts_per_point,
            counts=counts,
            intervals=self.intervals,
            observe=lambda ordinal: self._observe(
                "score",
                ordinal,
                scored_forward_start_counts(frozen, self.budget, cycle, ordinal),
            ),
        )

    def collect(self) -> JsonObject:
        frozen = self.calibrate()
        if frozen is not None and self.metadata["limit_reason"] is None:
            self.score(frozen)
        self.metadata["completed_ns"] = time.perf_counter_ns()
        self.metadata["outcome"] = point_outcome(self.metadata, self.budget.interval_count)
        # Twice the forwards take about twice the time, read from calibration.
        self.metadata["scaling_check"] = scaling_check(self.metadata, self.parameters)
        return {
            "warmup": [],
            "pairs": [],
            "correctness_samples": [],
            "ipc_diagnostics": [],
            "forward_session": self.metadata,
            "session_start": self.context.session_start,
            "warmup_stability_observed": self.metadata["outcome"] == "scored",
        }


def correctness_allowance(parameters: JsonObject) -> int:
    return max(CORRECTNESS_ALLOWANCE, int(str(parameters["inference_cycle_length"])))


def point_outcome(metadata: JsonObject, interval_count: int) -> str:
    """scored only when calibration and every start warmed stably and all intervals finished."""
    frozen = metadata["frozen"]
    if frozen is None:
        return "unmeasurable_within_plan_limits"
    calibration = require_object(
        require_object(require_object(metadata["calibration"], "calibration")["sample"], "sample")[
            "session_time_budget"
        ],
        "calibration record",
    )
    records = [
        require_object(
            require_object(require_object(value, "interval")["sample"], "sample")[
                "session_time_budget"
            ],
            "record",
        )
        for value in timed_forward_observations(metadata)
    ]
    timed_count = sum(len(session_interval_durations_ns(record)) for record in records)
    if timed_count == 0:
        return "unmeasurable_within_plan_limits"
    overrun = any(record["over_time_budget"] is not None for record in [calibration, *records])
    if timed_count < interval_count or metadata["limit_reason"] is not None or overrun:
        return "scored_outside_plan_limits"
    stable = require_object(frozen, "frozen")["calibration_warm_end"] == "stable" and all(
        record["warm_end"] == "stable" for record in records
    )
    return "scored" if stable else "scored_unqualified"


def collect_time_budget_correctness(
    context: MeasurementContext, scope: JsonObject, execute: ExecuteSample
) -> JsonObject:
    """Two correctness sessions, each finishing one forward of at least two declared."""
    allowance = correctness_allowance(
        require_object(context.plan.measurement_parameters, "parameters")
    )
    samples = collect_two_correctness_sessions(
        context,
        scope,
        execute,
        CorrectnessSessionSpec(
            allowance=allowance,
            build_invocation=lambda ordinal, started: session_invocation(
                context,
                "correctness",
                ordinal,
                {
                    "session_work_limit": allowance,
                    "warm_round_work_count": None,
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
        "forward_session": {
            "policy": TIME_BUDGET_POLICY,
            "outcome": "correctness",
            "work_count": 1,
        },
    }
