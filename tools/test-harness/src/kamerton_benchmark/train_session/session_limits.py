"""Step-safety timeout dispatch and FINISH handling for cyclic training sessions."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..jsonio import BenchmarkError, JsonObject
from ..supervision.session_client import OrdinarySessionClient
from ..time_budget.time_budget_core import (
    TRAIN_MULTI_STEP_COMMAND_TIMEOUT_SECONDS,
    remaining_point_ms,
)
from .policy import TrainExchange, TrainSessionPlan
from .step_safety import raise_step_safety_limit

if TYPE_CHECKING:
    from ..measurement.measurement_execution import MeasurementContext

_NANOSECONDS = 1_000_000_000
_TRAIN_MULTI_STEP_COMMAND_TIMEOUT_MS = TRAIN_MULTI_STEP_COMMAND_TIMEOUT_SECONDS * 1000


@dataclass(frozen=True, slots=True)
class StepDispatchSpec:
    """Parameters describing one RUN command to dispatch inside a training session."""

    phase: str
    work: int


@dataclass(frozen=True, slots=True)
class FinishSessionSpec:
    """Parameters describing how to finish a training session after its policy loop."""

    history: list[TrainExchange]
    stop: str
    deadline_ns: int | None = None


def run_one_step(
    context: MeasurementContext,
    session: OrdinarySessionClient,
    plan: TrainSessionPlan,
    target: tuple[Path, JsonObject, bool],
    spec: StepDispatchSpec,
) -> JsonObject:
    """Execute one RUN, bounding single-step work by step_safety_limit and outer wall deadline."""
    directory, invocation, gpu_route = target
    observe_mem = plan.stage == "score" and spec.phase == "measured"
    rem_ms = remaining_point_ms(context.deadline_ns)
    if spec.work != 1:
        if rem_ms is not None:
            return session.run_with_timeout_ms(
                spec.work,
                min(_TRAIN_MULTI_STEP_COMMAND_TIMEOUT_MS, rem_ms),
                observe_steady_memory=observe_mem,
                observe_gpu_memory=observe_mem and gpu_route,
                allow_session_overrun=False,
            )
        return session.run(
            spec.work,
            observe_steady_memory=observe_mem,
            observe_gpu_memory=observe_mem and gpu_route,
            timeout_seconds=TRAIN_MULTI_STEP_COMMAND_TIMEOUT_SECONDS,
            allow_session_overrun=False,
        )
    cap_seconds = plan.budget.step_safety_limit_seconds
    cap_ms = cap_seconds * 1000
    step_deadline_ns = time.perf_counter_ns() + cap_seconds * _NANOSECONDS
    wall_clamped = rem_ms is not None and rem_ms < cap_ms
    try:
        if wall_clamped and rem_ms is not None:
            return session.run_with_timeout_ms(
                spec.work,
                rem_ms,
                observe_steady_memory=observe_mem,
                observe_gpu_memory=observe_mem and gpu_route,
                allow_session_overrun=True,
            )
        return session.run(
            spec.work,
            observe_steady_memory=observe_mem,
            observe_gpu_memory=observe_mem and gpu_route,
            timeout_seconds=cap_seconds,
            allow_session_overrun=True,
        )
    except BenchmarkError as error:
        if error.code == "BENCH_SESSION_TIMEOUT":
            now_ns = time.perf_counter_ns()
            if context.deadline_ns is not None and (
                now_ns >= context.deadline_ns or (wall_clamped and now_ns < step_deadline_ns)
            ):
                raise BenchmarkError(
                    "BENCH_POINT_WALL_LIMIT", "point wall-time limit reached"
                ) from error
            raise_step_safety_limit(context, directory, invocation, cap_seconds, error)
        raise


def finish_or_stop_session(
    session: OrdinarySessionClient,
    plan: TrainSessionPlan,
    spec: FinishSessionSpec,
) -> JsonObject:
    """Finish a training session after completed work under answer_wait and point limits."""
    if not spec.history:
        raise BenchmarkError("BENCH_SESSION_WORK", f"train session stopped early: {spec.stop}")
    rem_ms = remaining_point_ms(spec.deadline_ns)
    if rem_ms is not None:
        finish_ms = min(plan.budget.answer_wait_limit_seconds * 1000, rem_ms)
        return session.finish(
            timeout_milliseconds=finish_ms,
            allow_session_overrun=True,
        )
    return session.finish(
        timeout_seconds=plan.budget.answer_wait_limit_seconds,
        allow_session_overrun=True,
    )
