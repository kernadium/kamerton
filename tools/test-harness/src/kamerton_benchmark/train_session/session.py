"""One cyclic training session: policy RUNs, steady-step memory, FINISH duration, exact replay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..comparison.trained_weights import (
    TRAINED_WEIGHTS_LABEL,
    TrainedWeightsProof,
    comparison_training_engine,
)
from ..forward_session.thread_use import interval_thread_use
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..machine.steady_step_memory import aggregate_session_memory
from ..measurement.session_measurement import (
    SESSION_TIMING_SCOPE,
    declared_source,
    replay_exchange,
    replay_session_opening,
)
from ..ordinary.ordinary_session import SessionState, verify_finished_report
from ..runtime.routes import admitted_julia_route
from ..runtime.source_binding import SOURCE_BINDING_ARTIFACT_PATH
from ..statistics import warmup_is_stable
from ..storage.artifacts import file_record
from ..supervision.session_client import SessionDeclaration
from ..supervision.session_io import MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS
from ..time_budget.duration_schedule import (
    MAXIMUM_STARTS_PER_POINT,
    measured_interval_record_fields,
)
from ..time_budget.time_budget_core import (
    POINT_WALL_TIME_LIMIT_REASON,
    WARM_END_REPLAYED_CALIBRATION,
    remaining_point_ms,
)
from ..time_budget.time_budget_shared import SessionEvidenceRoom, is_point_wall_limit_error
from ..time_budget.train_sequence_inputs import verify_cyclic_train_work
from .parameters import (
    MAXIMUM_WARM_ROUNDS,
    TRAIN_CORRECTNESS_TIMING_SCOPE,
    TRAIN_SESSION_POLICY,
    TRAIN_SESSION_SAFETY_BOUND,
    TrainTimeBudget,
)
from .policy import (
    TrainExchange,
    TrainSessionLimits,
    TrainSessionPlan,
    train_policy_step,
    train_session_overrun,
    warm_rounds,
    warm_slowdown,
    warm_stop,
)
from .session_limits import (
    FinishSessionSpec,
    StepDispatchSpec,
    finish_or_stop_session,
    run_one_step,
)
from .step_safety import raise_point_wall_stop

if TYPE_CHECKING:
    from ..measurement.measurement_execution import MeasurementContext

_MINIMUM_EXCHANGES = 4
_LARGEST = (1 << 63) - 1
_FINAL_STATE_ROLES = (
    "next_parameters",
    "next_optimizer_state_tensorpack",
    "next_optimizer_state",
    "next_neuron_reset_ledger",
)


@dataclass(frozen=True, slots=True)
class TrainSessionOutcome:
    """Verified completion metadata for deriving a closed trainSessionRecord."""

    stop: str
    overrun: str | None
    allowance: int
    load_to_ready_ns: int
    finish_duration_ns: int
    result_digest: str
    weights_only: bool = False


@dataclass(frozen=True, slots=True)
class _SessionRunConfig:
    invocation: JsonObject
    gpu_route: bool
    directory: Path


def is_gpu_execution(execution: JsonObject) -> bool:
    """Return whether requested_execution targets a GPU device rather than host CPU."""
    if "target_id" not in execution or "device_id" not in execution:
        raise BenchmarkError(
            "BENCH_EXECUTION_TARGET", "requested_execution must declare target_id and device_id"
        )
    target = require_string(execution["target_id"], "execution target_id").lower()
    device = require_string(execution["device_id"], "execution device_id").lower()
    if execution.get("engine_id") == "julia":
        return not admitted_julia_route("julia", execution).runs_on_host_cpu
    return target != "cpu" and device != "host_cpu"


def final_state_digest(report: JsonObject) -> str:
    """Hash the four authenticated final-state output identities from outputs/report.json."""
    by_name = {
        require_string(require_object(item, "output")["name"], "output name"): require_object(
            item, "output"
        )
        for item in require_array(report["outputs"], "outputs")
    }
    identities: JsonObject = {}
    for role in _FINAL_STATE_ROLES:
        if role not in by_name:
            raise BenchmarkError("BENCH_TRAIN_STATE", f"missing final state output {role}")
        ref = by_name[role]
        identities[role] = {
            key: require_string(ref[key], key)
            for key in ("contract_id", "media_type", "byte_count", "sha256")
        }
    return sha256_bytes(canonical_json_bytes(identities))


def train_session_plan(invocation: JsonObject, budget: TrainTimeBudget) -> TrainSessionPlan:
    stage = invocation["stage"]
    if stage == "calibration":
        return TrainSessionPlan("calibration", budget)
    if stage == "correctness":
        return TrainSessionPlan("correctness", budget)
    if stage == "finish_reference":
        count = require_integer(
            invocation["measured_work_count"], 1, TRAIN_SESSION_SAFETY_BOUND, "reference work"
        )
        return TrainSessionPlan("finish_reference", budget, measured_work=count)
    if stage != "score":
        raise BenchmarkError("BENCH_SESSION_POLICY", "unknown train session stage")
    measured_intervals = (
        require_integer(
            invocation["measured_interval_count"], 1, MAXIMUM_STARTS_PER_POINT, "measured intervals"
        )
        if "measured_interval_count" in invocation
        and invocation["measured_interval_count"] is not None
        else 1
    )
    return TrainSessionPlan(
        "score",
        budget,
        require_integer(invocation["warm_round_work_count"], 1, TRAIN_SESSION_SAFETY_BOUND, "W"),
        require_integer(invocation["warm_round_count"], 1, MAXIMUM_WARM_ROUNDS, "R_warm"),
        require_integer(invocation["measured_work_count"], 1, TRAIN_SESSION_SAFETY_BOUND, "N"),
        measured_intervals=measured_intervals,
    )


def _load_duration_ns(ready: JsonValue) -> int:
    load = require_object(require_object(ready, "READY")["load_wall_observation"], "load wall")
    return require_integer(load["duration_ns"], 1, _LARGEST, "load_to_ready duration")


def _session_limits(invocation: JsonObject) -> TrainSessionLimits:
    if "prior_scored_run_ns" not in invocation:
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "train session context missing prior_scored_run_ns"
        )
    return TrainSessionLimits(
        require_integer(invocation["session_work_limit"], 1, TRAIN_SESSION_SAFETY_BOUND, "L"),
        require_integer(invocation["prior_scored_run_ns"], 0, _LARGEST, "prior scored run"),
    )


def trace_steady_memory(trace: JsonObject, record: JsonObject) -> JsonObject | None:
    """Return the aggregated steady_step_memory across every measured RUN in a verified trace."""
    exchanges = require_array(trace["exchanges"], "session exchanges")
    runs = require_array(record["runs"], "runs")
    observed: list[JsonObject] = []
    for run_item, raw_record in zip(runs, exchanges[2:-1], strict=True):
        if require_object(run_item, "run")["phase"] == "measured":
            exchange = require_object(raw_record, "measured RUN")
            if "steady_step_memory" in exchange:
                observed.append(
                    require_object(exchange["steady_step_memory"], "steady_step_memory")
                )
    if not observed:
        return None
    if len(observed) == 1:
        return observed[0]
    return aggregate_session_memory(
        observed, is_gpu_route=observed[0].get("gpu_memory") is not None
    )


def _command_timeout(
    budget: TrainTimeBudget, *, deadline_ns: int | None = None
) -> tuple[int, int, int]:
    remaining_point_ms(deadline_ns)
    open_timeout = budget.load_compile_budget_seconds
    session_seconds = MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS
    answer_wait = max(budget.answer_wait_limit_seconds, open_timeout)
    return (session_seconds, open_timeout, answer_wait)


def run_train_session_sample(
    context: MeasurementContext,
    relative: Path,
    directory: Path,
    *,
    measure: bool,
) -> JsonObject:
    """Run one fresh cyclic training session, observe steady-step memory, and verify replay."""
    invocation = require_object(context.adaptive_context, "train session context")
    parameters = require_object(context.plan.measurement_parameters, "parameters")
    budget = TrainTimeBudget.from_parameters(parameters)
    plan = train_session_plan(invocation, budget)
    source = declared_source(invocation)
    context.store.create_once_json(directory / SOURCE_BINDING_ARTIFACT_PATH, source)
    reference = file_record(directory, directory / SOURCE_BINDING_ARTIFACT_PATH)
    limit = require_integer(invocation["session_work_limit"], 1, TRAIN_SESSION_SAFETY_BOUND, "L")
    config = _SessionRunConfig(
        invocation, is_gpu_execution(context.cell.requested_execution), directory
    )
    try:
        session_seconds, open_timeout_seconds, answer_wait_seconds = _command_timeout(
            budget, deadline_ns=context.deadline_ns
        )
        declaration = SessionDeclaration(
            relative.as_posix(),
            "train",
            session_seconds,
            limit,
            source,
            reference,
            positive_prefix=True,
            open_timeout_seconds=open_timeout_seconds,
            answer_wait_limit_seconds=answer_wait_seconds,
            point_deadline_ns=context.deadline_ns,
        )
        trace, stop = _execute_session_loop(
            context, declaration, plan, SessionEvidenceRoom(context, invocation, directory), config
        )
    except BenchmarkError as error:
        if context.deadline_ns is not None and is_point_wall_limit_error(
            error, context.deadline_ns
        ):
            raise_point_wall_stop(
                context, directory, invocation, budget.point_wall_time_limit_seconds, error
            )
        raise
    document: JsonObject = {
        "context": invocation,
        "exchanges": trace,
        "source_binding_reference": reference,
        "stop": stop,
    }
    context.store.create_once_json(directory / "session-trace.json", document)
    return _build_train_session_sample_record(
        context, directory, document, (parameters, plan), measure=measure
    )


def _build_train_session_sample_record(
    context: MeasurementContext,
    directory: Path,
    document: JsonObject,
    spec: tuple[JsonObject, TrainSessionPlan],
    *,
    measure: bool,
) -> JsonObject:
    parameters, plan = spec
    record, _ = verify_train_session_trace(
        directory,
        document,
        parameters,
        selected_engine=comparison_training_engine(context.cell.engine_id, context.binding),
    )
    trace = require_array(document["exchanges"], "exchanges")
    invocation = require_object(document["context"], "context")
    finished = require_object(trace[-1], "FINISH")
    ready = require_object(trace[0], "READY")
    completion = require_object(finished["ordinary_completion"], "ordinary completion")
    threads = interval_thread_use(trace, record, completion.get("child_affinity_observation"))
    steady_memory = trace_steady_memory(document, record)
    if (
        plan.stage == "score"
        and type(record["measured_duration_ns"]) is int
        and steady_memory is None
    ):
        raise BenchmarkError(
            "BENCH_SESSION_REPLAY", "timed scored train session lacks steady_step_memory"
        )
    return {
        **completion,
        "duration_ns": record["measured_duration_ns"] if measure else None,
        "timing_scope": SESSION_TIMING_SCOPE if measure else TRAIN_CORRECTNESS_TIMING_SCOPE,
        "session_trace": file_record(context.bundle, directory / "session-trace.json"),
        "session_time_budget": record,
        "session_empty": trace[1],
        "session_context": invocation,
        "preparation_to_ready": ready["preparation_wall_observation"],
        "load_to_ready": ready["load_wall_observation"],
        "finish_duration_ns": record["finish_duration_ns"],
        **({"external_memory": steady_memory} if steady_memory is not None else {}),
        **({"engine_thread_use": threads} if threads is not None else {}),
    }


def _execute_session_loop(
    context: MeasurementContext,
    declaration: SessionDeclaration,
    plan: TrainSessionPlan,
    room: SessionEvidenceRoom,
    config: _SessionRunConfig,
) -> tuple[list[JsonValue], str]:
    trace: list[JsonValue] = []
    history: list[TrainExchange] = []
    with context.worker.ordinary_session(declaration) as session:
        trace.append(session.ready)
        room.observe()
        trace.append(session.empty())
        room.observe()
        limits = _session_limits(config.invocation)
        while True:
            step = train_policy_step(plan, history, limits)
            if isinstance(step, str):
                stop = step
                break
            remaining_point_ms(context.deadline_ns)
            if not room.allows(2):
                stop = "retained_evidence"
                break
            phase, work = step
            ack = run_one_step(
                context,
                session,
                plan,
                (config.directory, config.invocation, config.gpu_route),
                StepDispatchSpec(phase=phase, work=work),
            )
            trace.append(ack)
            room.observe()
            history.append(TrainExchange(phase, work, int(str(ack["duration_ns"]))))
        trace.append(
            finish_or_stop_session(
                session,
                plan,
                FinishSessionSpec(
                    history=history,
                    stop=stop,
                    deadline_ns=context.deadline_ns,
                ),
            )
        )
    return trace, stop


def _verify_finished_session_outputs(
    directory: Path,
    finish: JsonObject,
    completed_work: int,
    selected_engine: str | None,
    state: SessionState,
) -> tuple[str, TrainedWeightsProof | None]:
    completion = load_json(
        directory / "session-completion.json", "ordinary completion", canonical=True
    )
    if finish["ordinary_completion"] != completion:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "FINISH ordinary completion differs")
    report = load_json(directory / "outputs/report.json", "ordinary report", canonical=True)
    report_inputs = {
        require_string(require_object(item, "input")["name"], "input name"): require_object(
            item, "input"
        )
        for item in require_array(report["inputs"], "report inputs")
    }
    proof = TrainedWeightsProof.for_finished_session(selected_engine, "train", state)
    if proof is None:
        verify_cyclic_train_work(report_inputs, report, expected_completed=completed_work)
        digest = final_state_digest(report)
    else:
        request = load_json(directory / "request.json", "ordinary request", canonical=True)
        digest = proof.verified_weights_digest(request, report_inputs, report)
    verify_finished_report(
        require_object(finish["acknowledgement"], "FINISH acknowledgement"),
        canonical_json_bytes(report),
    )
    return digest, proof


def verify_train_session_trace(
    directory: Path,
    document: JsonObject,
    parameters: JsonObject,
    *,
    selected_engine: str | None = None,
) -> tuple[JsonObject, TrainedWeightsProof | None]:
    """Replay retained bytes without hardware and recompute every policy step and record."""
    invocation = require_object(document["context"], "context")
    if invocation.get("policy") != TRAIN_SESSION_POLICY:
        raise BenchmarkError("BENCH_SESSION_POLICY", "trace is not a train time-budget session")
    budget = TrainTimeBudget.from_parameters(parameters)
    plan = train_session_plan(invocation, budget)
    records = require_array(document["exchanges"], "session exchanges")
    if len(records) < _MINIMUM_EXCHANGES:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train session lacks a RUN")
    work_limit = require_integer(
        invocation["session_work_limit"], 1, TRAIN_SESSION_SAFETY_BOUND, "L"
    )
    evidence, state = replay_session_opening(directory, document, invocation, (work_limit, True))
    replay_exchange(evidence, state, require_object(records[1], "EMPTY"), ("empty", None))
    limits = _session_limits(invocation)
    history: list[TrainExchange] = []
    for value in records[2:-1]:
        step = train_policy_step(plan, history, limits)
        if isinstance(step, str):
            raise BenchmarkError("BENCH_SESSION_REPLAY", "RUN retained after policy stopped")
        duration = replay_exchange(evidence, state, require_object(value, "RUN"), ("run", step[1]))
        history.append(TrainExchange(step[0], step[1], duration))
    expected_stop = train_policy_step(plan, history, limits)
    stop = document["stop"]
    if not (
        stop in {"retained_evidence", POINT_WALL_TIME_LIMIT_REASON}
        and isinstance(expected_stop, tuple)
    ) and (stop != expected_stop):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "train session stop differs from policy")
    finish = require_object(records[-1], "FINISH")
    finish_ns = replay_exchange(evidence, state, finish, ("finish", None))
    digest, proof = _verify_finished_session_outputs(
        directory, finish, state.completed_work, selected_engine, state
    )
    outcome = TrainSessionOutcome(
        stop=str(stop),
        overrun=train_session_overrun(str(stop)),
        allowance=limits.allowance,
        load_to_ready_ns=_load_duration_ns(records[0]),
        finish_duration_ns=finish_ns,
        result_digest=digest,
        weights_only=proof is not None,
    )
    return derive_train_session_record(plan, history, outcome), proof


def derive_train_session_record(
    plan: TrainSessionPlan, history: list[TrainExchange], outcome: TrainSessionOutcome
) -> JsonObject:
    """Derive closed trainSessionRecord from verified history and retained timings."""
    budget = plan.budget
    rounds = warm_rounds(history, budget.round_target_ns)
    warm_time = sum(item.duration_ns for item in history if item.phase in ("ramp", "warm"))
    measured = [item for item in history if item.phase == "measured"]
    calibration = [item for item in history if item.phase == "calibration"]
    reached = (
        calibration[-1]
        if calibration and calibration[-1].duration_ns >= budget.target_duration_ns
        else None
    )
    round_work = _round_work(plan, history)
    warm_end, warm_stable = _warm_quality(plan, history, rounds, warm_time, outcome.stop)
    single_step_calibrated = (
        plan.stage == "calibration"
        and round_work == 1
        and bool(rounds)
        and rounds[-1] >= budget.target_duration_ns
        and warm_stop(rounds, warm_time, budget) is not None
    )
    calibrated_work = (
        reached.work if reached is not None else (1 if single_step_calibrated else None)
    )
    slow_single = (
        round_work == 1 and (measured[0].work if measured else calibrated_work or 1) == 1
    ) and (bool(rounds) and rounds[-1] >= budget.target_duration_ns)
    return {
        "policy": TRAIN_SESSION_POLICY,
        "stage": plan.stage,
        "session_work_limit": outcome.allowance,
        "completed_total_work": sum(item.work for item in history),
        "warm_round_work_count": round_work,
        "warm_round_count": len(rounds) if plan.stage in ("calibration", "score") else None,
        "warm_rounds_ns": cast(list[JsonValue], list(rounds)),
        "warm_time_ns": warm_time,
        "warm_end": warm_end,
        "warm_stable": warm_stable,
        "warm_slowdown": warm_slowdown(rounds, budget)
        if plan.stage in ("calibration", "score")
        else None,
        "calibrated_work_count": calibrated_work,
        "measured_work_count": measured[0].work if measured else None,
        "measured_duration_ns": measured[0].duration_ns if measured else None,
        **measured_interval_record_fields([item.duration_ns for item in measured]),
        "load_to_ready_ns": outcome.load_to_ready_ns,
        "finish_duration_ns": outcome.finish_duration_ns,
        **(
            {
                "trained_weights_digest": outcome.result_digest,
                "training_proof_scope": TRAINED_WEIGHTS_LABEL,
            }
            if outcome.weights_only
            else {"final_state_digest": outcome.result_digest}
        ),
        "slow_single_step_mode": slow_single,
        "stop": outcome.stop,
        "over_time_budget": outcome.overrun,
        "runs": [
            {"phase": item.phase, "work_count": item.work, "duration_ns": item.duration_ns}
            for item in history
        ],
    }


def _round_work(plan: TrainSessionPlan, history: list[TrainExchange]) -> int | None:
    if plan.round_work is not None:
        return plan.round_work
    if plan.stage != "calibration":
        return None
    reached = next(
        (
            item
            for item in history
            if item.phase == "ramp" and item.duration_ns >= plan.budget.round_target_ns
        ),
        None,
    )
    return None if reached is None else reached.work


def _warm_quality(
    plan: TrainSessionPlan,
    history: list[TrainExchange],
    rounds: list[int],
    warm_time: int,
    stop: str,
) -> tuple[str | None, bool | None]:
    if plan.stage in ("correctness", "finish_reference"):
        return None, None
    stable = warmup_is_stable(rounds, plan.budget.stable_last, plan.budget.stable_ratio)
    if plan.stage == "score":
        warm_done = sum(1 for item in history if item.phase == "warm")
        if plan.warm_round_count is not None and warm_done < plan.warm_round_count:
            if warm_time >= plan.budget.warm_time_cap_ns:
                return "warm_time_cap", False
            return stop, False
        return WARM_END_REPLAYED_CALIBRATION, stable
    after = next((item for item in history if item.phase == "calibration"), None)
    if after is None and stop != "policy_complete":
        return stop, stable
    return warm_stop(rounds, warm_time, plan.budget) or "work_allowance", stable
