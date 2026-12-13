"""Existing ordinary sample custody with a retained, externally timed session."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..forward_session.parameters import SESSION_BASIS, is_session
from ..forward_session.time_budget import is_time_budget
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_array,
    require_integer,
    require_object,
)
from ..models import TRAIN_SCOPE
from ..ordinary.ordinary_session import SessionState, decode_body, encode_frame, open_body
from ..publication.wall_observation import verify_session_load, verify_session_load_sample
from ..runtime.source_binding import SOURCE_BINDING_ARTIFACT_PATH
from ..statistics import warmup_is_stable
from ..storage.artifacts import file_record
from ..supervision.session_client import SessionDeclaration
from ..supervision.session_evidence import RetainedExchange, read_session_evidence
from ..time_budget.time_budget_core import remaining_point_ms
from ..tuning.tuning_parameters import context_total_work, context_work_count, tuning_context

if TYPE_CHECKING:
    from .measurement_execution import MeasurementContext

SESSION_TIMING_SCOPE = "ordinary_session_completed_work_batch_external_ack"
_TRAIN_SESSION_BASIS = "ordinary_train_session_completed_work_v1"
_MINIMUM_FRAME_BYTES = 5
_MINIMUM_EXCHANGES = 4


def session_configuration(invocation: JsonObject) -> JsonObject:
    return require_object(
        require_object(invocation["declaration"], "comparison declaration")["tuning"], "tuning"
    )


def declared_source(invocation: JsonObject) -> JsonObject:
    """Reuse the authenticated source projection; do not hash a second identity."""
    if invocation.get("kind") in {SESSION_BASIS, _TRAIN_SESSION_BASIS}:
        return require_object(invocation["source"], "baseline source")
    arms = require_object(require_object(invocation["declaration"], "declaration")["arms"], "arms")
    return require_object(require_object(arms[str(invocation["label"])], "arm")["source"], "source")


def run_session_sample(
    context: MeasurementContext, relative: Path, directory: Path, *, measure: bool = True
) -> JsonObject:
    invocation = session_context(require_object(context.adaptive_context, "session context"))
    config = session_configuration(invocation)
    warmup = require_object(config["warmup"], "warmup")
    count = session_total_work(invocation)
    batch = require_integer(warmup["batch_work_count"], 1, count, "warm batch")
    warm = (
        count
        if invocation["stage"] == "warm_calibration"
        else require_integer(invocation["warm_work_count"], 1, count, "frozen common warm work")
    )
    if warm % batch:
        raise BenchmarkError("BENCH_SESSION_WARM", "common warm count is not complete batches")
    timeout = session_timeout(context)
    source = declared_source(invocation)
    context.store.create_once_json(directory / SOURCE_BINDING_ARTIFACT_PATH, source)
    source_reference = file_record(directory, directory / SOURCE_BINDING_ARTIFACT_PATH)
    trace: list[JsonValue] = []
    with context.worker.ordinary_session(
        SessionDeclaration(
            relative.as_posix(), context.cell.operation, timeout, count, source, source_reference
        )
    ) as session:
        trace.extend((session.ready, session.empty()))
        trace.extend(session.run(batch) for _offset in range(0, warm, batch))
        if invocation["stage"] != "warm_calibration":
            if measure:
                _require_stable_warm(trace, context.plan.measurement_parameters)
            trace.append(session.run(session_work_count(invocation)))
        finished = session.finish()
        trace.append(finished)
    document: JsonObject = {
        "context": invocation,
        "exchanges": trace,
        "source_binding_reference": source_reference,
    }
    context.store.create_once_json(directory / "session-trace.json", document)
    result = require_object(finished["ordinary_completion"], "ordinary completion")
    duration, stability = verify_session_trace(
        directory, document, context.plan.measurement_parameters
    )
    return {
        **result,
        "duration_ns": duration if measure else None,
        "timing_scope": SESSION_TIMING_SCOPE if measure else "untimed_functional_protocol_smoke",
        "session_trace": file_record(context.bundle, directory / "session-trace.json"),
        "session_stability": stability,
        "session_empty": trace[1],
        "load_to_ready": require_object(trace[0], "READY")["load_wall_observation"],
    }


def session_context(value: JsonObject) -> JsonObject:
    if value.get("kind") in {SESSION_BASIS, _TRAIN_SESSION_BASIS}:
        return value
    return require_object(tuning_context(value), "tuning session context")


def session_total_work(invocation: JsonObject) -> int:
    return context_total_work(invocation)


def session_work_count(invocation: JsonObject) -> int:
    return context_work_count(invocation)


def _require_stable_warm(trace: list[JsonValue], parameters_value: JsonValue) -> None:
    parameters = require_object(parameters_value, "parameters")
    sampling = require_object(parameters["sampling"], "sampling")
    durations = [
        require_integer(
            require_object(row, "warm RUN")["duration_ns"], 1, (1 << 63) - 1, "warm ACK duration"
        )
        for row in trace[2:]
    ]
    if not warmup_is_stable(
        durations,
        require_integer(sampling["stable_last"], 1, 10000, "stable window"),
        str(sampling["stable_ratio_max"]),
    ):
        raise BenchmarkError(
            "BENCH_TUNING_BUDGET",
            "fresh session is unstable at frozen common W before scoring",
        )


def session_timeout(context: MeasurementContext) -> int:
    parameters = require_object(context.plan.measurement_parameters, "parameters")
    if is_time_budget(parameters):
        remaining_point_ms(context.deadline_ns)
        return context.cell.timeout_seconds
    baseline = is_session(parameters)
    if context.deadline_ns is None:
        raise BenchmarkError("BENCH_SESSION_BUDGET", "session lacks its declared deadline")
    remaining = (context.deadline_ns - time.perf_counter_ns()) // 1_000_000_000
    if remaining < 1:
        raise BenchmarkError(
            "BENCH_SESSION_WALL" if baseline else "BENCH_TUNING_WALL",
            "session wall budget exhausted" if baseline else "comparison wall budget exhausted",
        )
    return min(context.cell.timeout_seconds, remaining)


def received_frame(retained: RetainedExchange) -> JsonObject:
    payload = retained.channels.received
    if (
        len(payload) < _MINIMUM_FRAME_BYTES
        or int.from_bytes(payload[:4], "big") != len(payload) - 4
    ):
        raise BenchmarkError("BENCH_SESSION_FRAME", "retained frame length differs")
    return decode_body(payload[4:])


def verify_session_trace(
    directory: Path,
    document: JsonObject,
    parameters_value: JsonValue,
) -> tuple[int, JsonObject]:
    """Replay exact retained commands/ACKs; timing never comes from an engine field."""
    invocation = session_context(require_object(document["context"], "context"))
    records = require_array(document["exchanges"], "session exchanges")
    evidence, state = replay_session_opening(
        directory, document, invocation, (session_total_work(invocation), False)
    )
    counts = session_run_counts(invocation)
    if len(records) != len(counts) + 3:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "unexpected empty/work/final exchange count")
    replay_exchange(evidence, state, require_object(records[1], "EMPTY"), ("empty", None))
    batches = [
        replay_exchange(evidence, state, require_object(value, "RUN"), ("run", count))
        for value, count in zip(records[2:-1], counts, strict=True)
    ]
    replay_exchange(evidence, state, require_object(records[-1], "FINISH"), ("finish", None))
    duration, stability = session_stability(invocation, batches, parameters_value)
    completion = load_json(
        directory / "session-completion.json", "ordinary completion", canonical=True
    )
    if require_object(records[-1], "FINISH")["ordinary_completion"] != completion:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "FINISH ordinary completion differs")
    return duration, stability


def replay_session_opening(
    directory: Path, document: JsonObject, invocation: JsonObject, opening: tuple[int, bool]
) -> tuple[list[RetainedExchange], SessionState]:
    """Authenticate the retained source, every evidence slice, OPEN and READY.

    The opening is the declared work limit and whether the session FINISHes a positive prefix.
    The sealed evidence must hold exactly one indexed exchange per trace record.
    """
    work_limit, positive_prefix = opening
    records = require_array(document["exchanges"], "session exchanges")
    source_path = directory / SOURCE_BINDING_ARTIFACT_PATH
    if document["source_binding_reference"] != file_record(
        directory, source_path
    ) or read_regular_file(source_path) != canonical_json_bytes(declared_source(invocation)):
        raise BenchmarkError("BENCH_ENGINE_SOURCE", "retained warm source binding artifact differs")
    evidence = read_session_evidence(directory)
    if len(evidence) != len(records):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "retained exchange count differs from trace")
    first = require_object(records[0], "READY exchange")
    binding = require_object(first["session_binding"], "session binding")
    request = read_regular_file(directory / "request.json")
    state = SessionState.for_request(
        request,
        str(binding["session_id"]),
        declared_source(invocation),
        work_limit,
        positive_prefix=positive_prefix,
    )
    if evidence[0].channels.sent != encode_frame(
        open_body(request, state.session_id, state.work_limit)
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "retained OPEN request bytes differ")
    ready = received_frame(evidence[0])
    state.accept_ready(ready)
    verify_bound_record(evidence[0], state, first)
    if first["acknowledgement"] != ready:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "READY record differs")
    verify_session_load(first)
    return evidence, state


def verify_bound_record(
    retained: RetainedExchange, state: SessionState, record: JsonObject
) -> None:
    expected: JsonObject = {
        "session_id": state.session_id,
        "initial_request_sha256": state.request_sha256,
        **({"source_binding": state.source_binding} if state.sequence == 0 else {}),
    }
    projection = {key: value for key, value in record.items() if key != "ordinary_completion"}
    if (
        record["session_binding"] != expected
        or record["completed_total_work"] != state.completed_work
        or projection != retained.record
        or (state.sequence != 0 and "load_wall_observation" in record)
        or (state.sequence != 0 and "compile_cache_isolation" in record)
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "worker acknowledgement record differs")


def replay_exchange(
    evidence: list[RetainedExchange],
    state: SessionState,
    record: JsonObject,
    command: tuple[str, int | None],
) -> int:
    kind, count = command
    sent = state.command(kind, count)
    retained = evidence[state.sequence]
    if retained.channels.sent != sent:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "retained command differs")
    ack = require_object(record["acknowledgement"], "acknowledgement")
    if received_frame(retained) != ack:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "acknowledgement binding differs")
    state.acknowledge(ack)
    verify_bound_record(retained, state, record)
    return require_integer(record["duration_ns"], 1, (1 << 63) - 1, "external ACK duration")


def verify_session_sample(
    directory: Path, raw: JsonObject, sample: JsonObject, response: JsonObject
) -> None:
    if sample["timing_scope"] == TRAIN_SCOPE:
        return
    measured = raw["report_kind"] == "benchmark"
    expected_scope = SESSION_TIMING_SCOPE if measured else "untimed_functional_protocol_smoke"
    if "tuning" not in raw or sample["timing_scope"] != expected_scope:
        raise BenchmarkError("BENCH_MEAS_SCOPE", "noninclusive timing")
    trace = load_json(directory / "session-trace.json", "ordinary session trace", canonical=True)
    metadata = require_object(raw["tuning"], "tuning")
    duration, stability = verify_session_trace(directory, trace, raw["measurement_parameters"])
    if (
        (duration if measured else None) != response["duration_ns"]
        or trace["context"] != metadata["context"]
        or stability != sample["session_stability"]
    ):
        raise BenchmarkError("BENCH_SESSION_REPLAY", "warm external duration or context differs")
    if sample["session_empty"] != require_array(trace["exchanges"], "exchanges")[1]:
        raise BenchmarkError("BENCH_SESSION_REPLAY", "native empty roundtrip differs")
    ready = require_object(require_array(trace["exchanges"], "exchanges")[0], "READY")
    verify_session_load_sample(ready, sample, response)
    if (
        measured
        and require_object(metadata["context"], "context")["stage"] != "warm_calibration"
        and stability["stable_at_frozen_warm"] is not True
    ):
        raise BenchmarkError(
            "BENCH_TUNING_BUDGET",
            "fresh score is unstable at frozen common W",
        )


def session_run_counts(invocation: JsonObject) -> list[int]:
    config = session_configuration(invocation)
    warmup = require_object(config["warmup"], "warmup")
    batch = require_integer(warmup["batch_work_count"], 1, (1 << 53) - 1, "batch")
    warm = (
        session_total_work(invocation)
        if invocation["stage"] == "warm_calibration"
        else require_integer(invocation["warm_work_count"], 1, (1 << 53) - 1, "common warm work")
    )
    return [batch] * (warm // batch) + (
        [] if invocation["stage"] == "warm_calibration" else [session_work_count(invocation)]
    )


def session_stability(
    invocation: JsonObject,
    batches: list[int],
    parameters_value: JsonValue,
) -> tuple[int, JsonObject]:
    config = session_configuration(invocation)
    warmup = require_object(config["warmup"], "warmup")
    sampling = require_object(
        require_object(parameters_value, "parameters")["sampling"], "sampling"
    )
    batch = require_integer(warmup["batch_work_count"], 1, (1 << 53) - 1, "batch")
    calibration = invocation["stage"] == "warm_calibration"
    warm_batches = batches if calibration else batches[:-1]
    first_stable: int | None = None
    stable_counts: list[JsonValue] = []
    stable_last = require_integer(sampling["stable_last"], 1, 10000, "stable window")
    ratio = str(sampling["stable_ratio_max"])
    for end in range(1, len(warm_batches) + 1):
        if warmup_is_stable(warm_batches[:end], stable_last, ratio):
            stable_counts.append(end * batch)
            if first_stable is None:
                first_stable = end * batch
    stable = warmup_is_stable(warm_batches, stable_last, ratio)
    return (sum(batches) if calibration else batches[-1]), {
        "first_stable_work": first_stable,
        "stable_work_counts": stable_counts,
        "stable_at_frozen_warm": stable,
        "warm_batch_durations_ns": cast(list[JsonValue], warm_batches),
        "batch_work_count": batch,
        "full_calibration_prefix_completed": calibration,
    }


def session_sample_fields(response: JsonObject) -> JsonObject:
    """Preserve optional session observations without manufacturing absent fields."""
    return {
        name: response[name]
        for name in (
            "session_stability",
            "session_time_budget",
            "session_empty",
            "session_context",
            "preparation_to_ready",
            "load_to_ready",
            "finish_duration_ns",
            "external_memory",
            "engine_thread_use",
        )
        if name in response
    }
