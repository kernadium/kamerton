"""One forward time-budget session: policy RUNs, limits, actual-prefix FINISH and exact replay.

Every command is chosen from retained values only, so replay recomputes it. The one decision
replay cannot recompute is the live evidence-room check; it can only end warm-up early, is
recorded, and replay still requires that the policy had not finished at that point.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_integer,
    require_object,
)
from ..measurement.session_measurement import (
    SESSION_TIMING_SCOPE,
    declared_source,
    replay_exchange,
    replay_session_opening,
    session_timeout,
)
from ..runtime.source_binding import SOURCE_BINDING_ARTIFACT_PATH
from ..storage.artifacts import file_record
from ..supervision.session_client import SessionDeclaration
from ..supervision.session_io import MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS
from ..time_budget.duration_schedule import (
    MAXIMUM_STARTS_PER_POINT,
    measured_interval_record_fields,
)
from ..time_budget.time_budget_core import POINT_WALL_TIME_LIMIT_REASON, remaining_point_ms
from ..time_budget.time_budget_shared import SessionEvidenceRoom, is_point_wall_limit_error
from ..train_session.step_safety import raise_point_wall_stop
from .thread_use import interval_thread_use
from .time_budget import (
    CALIBRATION_DOUBLING_PAIR_RUNS,
    CORRECTNESS_TIMING_SCOPE,
    SESSION_FORWARD_SAFETY_BOUND,
    TIME_BUDGET_POLICY,
    Exchange,
    Phase,
    SessionPlan,
    TimeBudget,
    is_single_start_slow_forward,
    ramp_round_work,
    settling_round,
    warm_rounds,
    warm_slowdown,
    warm_stop,
)

if TYPE_CHECKING:
    from ..measurement.measurement_execution import MeasurementContext

# READY, EMPTY, at least one RUN and FINISH: a session that FINISHes has completed work.
_MINIMUM_EXCHANGES = 4
_LARGEST = (1 << 63) - 1
_EvidenceRoom = SessionEvidenceRoom
type Step = tuple[Phase, int] | str


def session_plan(invocation: JsonObject, budget: TimeBudget) -> SessionPlan:
    stage = invocation["stage"]
    if stage == "calibration":
        return SessionPlan("calibration", budget)
    if stage == "correctness":
        return SessionPlan("correctness", budget)
    if stage != "score":
        raise BenchmarkError("BENCH_SESSION_POLICY", "unknown time-budget session stage")
    measured_intervals = (
        require_integer(
            invocation["measured_interval_count"], 1, MAXIMUM_STARTS_PER_POINT, "measured intervals"
        )
        if "measured_interval_count" in invocation
        and invocation["measured_interval_count"] is not None
        else 1
    )
    return SessionPlan(
        "score",
        budget,
        require_integer(invocation["warm_round_work_count"], 1, SESSION_FORWARD_SAFETY_BOUND, "W"),
        require_integer(invocation["measured_work_count"], 1, SESSION_FORWARD_SAFETY_BOUND, "N"),
        measured_intervals=measured_intervals,
    )


@dataclass(frozen=True, slots=True)
class SessionLimits:
    """Retained allowance and cumulative scored-RUN nanoseconds from earlier starts."""

    allowance: int
    prior_scored_run_ns: int


def policy_step(plan: SessionPlan, history: list[Exchange], limits: SessionLimits) -> Step:
    """The policy RUN after scored-RUN budget and allowance limits, or the stop reason."""
    proposal = plan.next_run(history)
    if proposal is None:
        return "policy_complete"
    phase, work = proposal
    session_scored_ns = sum(item.duration_ns for item in history if item.phase == "measured")
    if (
        plan.stage == "score"
        and phase == "measured"
        and limits.prior_scored_run_ns + session_scored_ns >= plan.budget.scored_run_budget_ns
    ):
        return "scored_run_budget_seconds"
    completed = sum(exchange.work for exchange in history)
    reserve = (
        plan.measured_work * plan.measured_intervals
        if plan.stage == "score" and phase == "warm" and plan.measured_work is not None
        else None
    )
    if completed + work + (reserve or 0) <= limits.allowance:
        return proposal
    if reserve is not None and completed + reserve <= limits.allowance:
        if limits.prior_scored_run_ns + session_scored_ns >= plan.budget.scored_run_budget_ns:
            return "scored_run_budget_seconds"
        return ("measured", require_integer(plan.measured_work, 1, _LARGEST, "N"))
    return "work_allowance"


def session_overrun(stop: str) -> str | None:
    """Only a session halted by the scored-RUN budget or point wall limit records an overrun."""
    return stop if stop in {"scored_run_budget_seconds", POINT_WALL_TIME_LIMIT_REASON} else None


def _limits(invocation: JsonObject) -> SessionLimits:
    if "prior_scored_run_ns" not in invocation:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "forward session context missing prior_scored_run_ns"
        )
    return SessionLimits(
        require_integer(invocation["session_work_limit"], 1, SESSION_FORWARD_SAFETY_BOUND, "A"),
        require_integer(invocation["prior_scored_run_ns"], 0, _LARGEST, "prior scored run"),
    )


def _exchanges_needed(plan: SessionPlan, phase: Phase) -> int:
    # This RUN, the measured RUN(s) that follow a scored warm round, and FINISH.
    return 2 + (plan.measured_intervals if plan.stage == "score" and phase == "warm" else 0)


def _forward_declaration(
    context: MeasurementContext,
    relative: Path,
    plan: SessionPlan,
    limit: int,
    binding: tuple[JsonObject, JsonObject],
) -> SessionDeclaration:
    source, reference = binding
    load_compile = plan.budget.load_compile_budget_seconds
    answer_wait = max(MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS, load_compile)
    return SessionDeclaration(
        relative.as_posix(),
        "forward",
        session_timeout(context),
        limit,
        source,
        reference,
        positive_prefix=True,
        open_timeout_seconds=load_compile,
        answer_wait_limit_seconds=answer_wait,
        point_deadline_ns=context.deadline_ns,
    )


def _execute_forward_session(
    context: MeasurementContext,
    declaration: SessionDeclaration,
    plan: SessionPlan,
    room: SessionEvidenceRoom,
    limits: SessionLimits,
) -> tuple[list[JsonValue], str, int | None]:
    trace: list[JsonValue] = []
    history: list[Exchange] = []
    forced: int | None = None
    with context.worker.ordinary_session(declaration) as session:
        trace.append(session.ready)
        room.observe()
        trace.append(session.empty())
        room.observe()
        while True:
            step = policy_step(plan, history, limits)
            if isinstance(step, str):
                stop = step
                break
            rem_ms = remaining_point_ms(context.deadline_ns)
            if not room.allows(_exchanges_needed(plan, step[0])):
                measured = plan.measured_work
                if (
                    step[0] != "warm"
                    or plan.stage != "score"
                    or measured is None
                    or not room.allows(_exchanges_needed(plan, "measured"))
                ):
                    stop = "retained_evidence"
                    break
                step, forced = ("measured", measured), len(history)
            cap_seconds = min(
                context.cell.timeout_seconds, MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS
            )
            if rem_ms is not None and rem_ms < cap_seconds * 1000:
                record = session.run_with_timeout_ms(step[1], rem_ms, allow_session_overrun=True)
            else:
                record = session.run(
                    step[1], timeout_seconds=cap_seconds, allow_session_overrun=True
                )
            trace.append(record)
            room.observe()
            history.append(Exchange(step[0], step[1], int(str(record["duration_ns"]))))
        if not history:
            raise BenchmarkError("BENCH_SESSION_WORK", f"session stopped before any work: {stop}")
        finish_rem_ms = remaining_point_ms(context.deadline_ns)
        if finish_rem_ms is not None:
            finish_ms = min(declaration.answer_wait_limit_seconds * 1000, finish_rem_ms)
            trace.append(session.finish(timeout_milliseconds=finish_ms, allow_session_overrun=True))
        else:
            trace.append(session.finish(allow_session_overrun=True))
    return trace, stop, forced


def run_time_budget_sample(
    context: MeasurementContext, relative: Path, directory: Path, *, measure: bool
) -> JsonObject:
    """Run one fresh session to its policy stop or a recorded limit; FINISH the actual prefix."""
    invocation = require_object(context.adaptive_context, "time-budget session context")
    parameters = require_object(context.plan.measurement_parameters, "parameters")
    plan = session_plan(invocation, TimeBudget.from_parameters(parameters))
    source = declared_source(invocation)
    context.store.create_once_json(directory / SOURCE_BINDING_ARTIFACT_PATH, source)
    reference = file_record(directory, directory / SOURCE_BINDING_ARTIFACT_PATH)
    limit = require_integer(invocation["session_work_limit"], 1, SESSION_FORWARD_SAFETY_BOUND, "A")
    room = SessionEvidenceRoom(context, invocation, directory)
    try:
        declaration = _forward_declaration(context, relative, plan, limit, (source, reference))
        trace, stop, forced = _execute_forward_session(
            context, declaration, plan, room, _limits(invocation)
        )
    except BenchmarkError as error:
        if context.deadline_ns is not None and is_point_wall_limit_error(
            error, context.deadline_ns
        ):
            raise_point_wall_stop(
                context, directory, invocation, plan.budget.point_wall_time_limit_seconds, error
            )
        raise
    document: JsonObject = {
        "context": invocation,
        "exchanges": trace,
        "source_binding_reference": reference,
        "stop": stop,
        "evidence_forced_measured": forced,
    }
    context.store.create_once_json(directory / "session-trace.json", document)
    record = verify_time_budget_trace(directory, document, parameters)
    finished = require_object(trace[-1], "FINISH")
    ready = require_object(trace[0], "READY")
    completion = require_object(finished["ordinary_completion"], "ordinary completion")
    threads = interval_thread_use(trace, record, completion.get("child_affinity_observation"))
    return {
        **completion,
        "duration_ns": record["measured_duration_ns"] if measure else None,
        "timing_scope": SESSION_TIMING_SCOPE if measure else CORRECTNESS_TIMING_SCOPE,
        "session_trace": file_record(context.bundle, directory / "session-trace.json"),
        "session_time_budget": record,
        "session_empty": trace[1],
        "session_context": invocation,
        "preparation_to_ready": ready["preparation_wall_observation"],
        "load_to_ready": ready["load_wall_observation"],
        **({"engine_thread_use": threads} if threads is not None else {}),
    }


def verify_time_budget_trace(
    directory: Path, document: JsonObject, parameters: JsonObject
) -> JsonObject:
    """Replay exact retained bytes and recompute every policy decision and the session record."""
    invocation = require_object(document["context"], "context")
    if invocation.get("policy") != TIME_BUDGET_POLICY:
        raise BenchmarkError("BENCH_SESSION_POLICY", "trace is not a time-budget session")
    plan = session_plan(invocation, TimeBudget.from_parameters(parameters))
    records = require_array(document["exchanges"], "session exchanges")
    if len(records) < _MINIMUM_EXCHANGES:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "time-budget session lacks a RUN")
    evidence, state = replay_session_opening(
        directory,
        document,
        invocation,
        (
            require_integer(
                invocation["session_work_limit"], 1, SESSION_FORWARD_SAFETY_BOUND, "allowance"
            ),
            True,
        ),
    )
    replay_exchange(evidence, state, require_object(records[1], "EMPTY"), ("empty", None))
    limits = _limits(invocation)
    forced = document["evidence_forced_measured"]
    history: list[Exchange] = []
    for index, value in enumerate(records[2:-1]):
        step = policy_step(plan, history, limits)
        if index == forced and step == ("warm", plan.round_work):
            step = ("measured", require_integer(plan.measured_work, 1, _LARGEST, "N"))
        if isinstance(step, str):
            raise BenchmarkError("BENCH_SESSION_REPLAY", "RUN retained after the policy stopped")
        duration = replay_exchange(evidence, state, require_object(value, "RUN"), ("run", step[1]))
        history.append(Exchange(step[0], step[1], duration))
    _verify_stop(document, plan, history, limits)
    replay_exchange(evidence, state, require_object(records[-1], "FINISH"), ("finish", None))
    completion = load_json(
        directory / "session-completion.json", "ordinary completion", canonical=True
    )
    if require_object(records[-1], "FINISH")["ordinary_completion"] != completion:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "FINISH ordinary completion differs")
    preparation = require_object(records[0], "READY").get("preparation_wall_observation")
    return derive_session_record(
        plan,
        history,
        (
            str(document["stop"]),
            forced is not None,
            session_overrun(str(document["stop"])),
        ),
        (
            limits.allowance,
            None
            if preparation is None
            else int(str(require_object(preparation, "preparation")["duration_ns"])),
        ),
    )


def _verify_stop(
    document: JsonObject,
    plan: SessionPlan,
    history: list[Exchange],
    limits: SessionLimits,
) -> None:
    """A recomputable stop must match; an evidence stop must precede the policy's own end."""
    final = policy_step(plan, history, limits)
    stop = document["stop"]
    forced = document["evidence_forced_measured"]
    if forced is not None and (
        type(forced) is not int
        or not 0 <= forced < len(history)
        or history[forced].phase != "measured"
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "evidence-forced measured RUN differs")
    if stop in {"retained_evidence", POINT_WALL_TIME_LIMIT_REASON} and isinstance(final, tuple):
        return
    if stop != final:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "session stop differs from its policy")


def derive_session_record(
    plan: SessionPlan,
    history: list[Exchange],
    ending: tuple[str, bool, str | None],
    bounds: tuple[int, int | None],
) -> JsonObject:
    """The session's derived facts; replay rebuilds this record from the retained trace."""
    stop, forced, overrun = ending
    allowance, preparation_ns = bounds
    budget = plan.budget
    single_start_slow = plan.stage == "calibration" and is_single_start_slow_forward(
        history, budget
    )
    rounds = (
        [history[0].duration_ns]
        if single_start_slow
        else warm_rounds(history, budget.round_target_ns)
    )
    warm_time = sum(item.duration_ns for item in history if item.phase in ("ramp", "warm"))
    settled = settling_round(rounds, budget)
    measured = [item for item in history if item.phase == "measured"]
    calibration = [item for item in history if item.phase == "calibration"]
    round_work = 1 if single_start_slow else _round_work(plan, history)
    pair_satisfied = round_work == 1 or len(calibration) >= CALIBRATION_DOUBLING_PAIR_RUNS
    reached = (
        calibration[-1]
        if calibration
        and calibration[-1].duration_ns >= budget.target_duration_ns
        and pair_satisfied
        else None
    )
    warm_end = _warm_end(plan, history, (stop, forced), warm_time)
    single_op_calibrated = (
        plan.stage == "calibration"
        and round_work == 1
        and bool(rounds)
        and (
            (single_start_slow and bool(measured))
            or (
                not single_start_slow
                and rounds[-1] >= budget.target_duration_ns
                and warm_stop(rounds, warm_time, budget) is not None
            )
        )
    )
    calibrated_work = reached.work if reached is not None else (1 if single_op_calibrated else None)
    return {
        "policy": TIME_BUDGET_POLICY,
        "stage": plan.stage,
        "session_work_limit": allowance,
        "completed_total_work": sum(item.work for item in history),
        "warm_round_work_count": round_work,
        "warm_rounds_ns": list(rounds),
        "warm_time_ns": warm_time,
        "warm_end": warm_end,
        "warm_stable": (warm_end == "stable") if plan.stage in ("calibration", "score") else None,
        "settling_round": settled,
        "time_to_full_speed_ns": None
        if settled is None or preparation_ns is None
        else preparation_ns + _warm_time_through(history, settled, budget.round_target_ns),
        "warm_slowdown": warm_slowdown(rounds, budget) if warm_end == "stable" else None,
        "fastest_round_ns": min(rounds) if rounds else None,
        "calibrated_work_count": calibrated_work,
        "measured_work_count": measured[0].work if measured else None,
        "measured_duration_ns": measured[0].duration_ns if measured else None,
        **measured_interval_record_fields([item.duration_ns for item in measured]),
        "stop": stop,
        "over_time_budget": overrun,
        "evidence_forced_measured": forced,
        "runs": [
            {"phase": item.phase, "work_count": item.work, "duration_ns": item.duration_ns}
            for item in history
        ],
    }


def _warm_end(
    plan: SessionPlan, history: list[Exchange], ending: tuple[str, bool], warm_time: int
) -> str | None:
    """Why warm-up ended: stable, warm_time_cap, not_stable_at_maximum, or a limiting stop."""
    stop, forced = ending
    if plan.stage == "correctness":
        return None
    if plan.stage == "calibration" and is_single_start_slow_forward(history, plan.budget):
        return (
            "scored_run_budget_seconds"
            if any(item.phase == "measured" for item in history)
            else stop
        )
    after = next((item for item in history if item.phase in ("calibration", "measured")), None)
    if after is None and stop != "policy_complete":
        return stop
    if forced:
        return "retained_evidence"
    rounds = warm_rounds(
        [item for item in history if item.phase in ("ramp", "warm")], plan.budget.round_target_ns
    )
    return warm_stop(rounds, warm_time, plan.budget) or "work_allowance"


def _round_work(plan: SessionPlan, history: list[Exchange]) -> int | None:
    if plan.round_work is not None:
        return plan.round_work
    return ramp_round_work(history, plan.budget.round_target_ns)


def _warm_time_through(history: list[Exchange], settled: int, round_target_ns: int) -> int:
    """Ramp and warm time up to and including the settling round."""
    total = 0
    rounds = 0
    for item in history:
        if item.phase not in ("ramp", "warm"):
            break
        total += item.duration_ns
        if item.phase == "warm" or item.duration_ns >= round_target_ns:
            rounds += 1
        if rounds == settled:
            break
    return total
