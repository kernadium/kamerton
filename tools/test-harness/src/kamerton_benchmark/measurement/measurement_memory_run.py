"""One separate ordinary untimed memory run, after the point's timed samples."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from ..forward_session.parameters import is_session, supplemental_work
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_exact_fields,
    require_integer,
    require_object,
)
from ..machine.measurement_memory import MEMORY_POSITION, ORDINARY_MEMORY_FAILURE_CODES
from ..results.report import derived_request_id, derived_sample_id
from ..tuning.tuning_one_step import one_step_identity
from .measurement_parameters import records_only
from .measurement_samples import run_measurement_sample, sample_scope
from .measurement_state_records import state_file_records
from .measurement_state_replay import verify_sample_record
from .measurement_timeouts import explicit_timeout_seconds

if TYPE_CHECKING:
    from .measurement_execution import MeasurementContext
    from .measurement_replay import ReplayContext


def verify_memory_run(
    context: ReplayContext,
    verify_sample: Callable[[JsonObject, JsonObject, int], None],
    verify_request: Callable[[JsonObject, Path], None],
) -> None:
    raw = context.raw
    if not records_only(require_object(raw["measurement_parameters"], "parameters")):
        raise BenchmarkError("BENCH_MEMORY_RECORD", "memory run requires records-only custody")
    run = require_object(raw["memory_run"], "memory run")
    require_exact_fields(
        run,
        frozenset({"position", "step_count", "status", "sample", "error", "memory"}),
        "memory run",
    )
    count = memory_work_count(require_object(raw["measurement_parameters"], "parameters"), raw)
    if "tuning" in raw:
        count = tuning_memory_count(raw)
        metadata = require_object(raw["tuning"], "tuning")
        if metadata["one_step_identity"] is not None and metadata[
            "one_step_identity"
        ] != one_step_identity(context.root, run):
            raise BenchmarkError(
                "BENCH_TUNING_ONE_STEP", "one-update identity differs from existing attempt"
            )
    if run["position"] != MEMORY_POSITION or run["step_count"] != count:
        raise BenchmarkError("BENCH_MEMORY_RECORD", "untimed memory position or count differs")
    if run["status"] == "succeeded" and run["error"] is None:
        sample = require_object(run["sample"], "untimed memory sample")
        if "memory" in sample:
            raise BenchmarkError("BENCH_MEMORY_RECORD", "untimed sample duplicated memory")
        verify_sample({**sample, "memory": run["memory"]}, MEMORY_POSITION, count)
    elif run["status"] == "failed":
        verify_failed_memory_run(context, run)
        sample_id = derived_sample_id(raw, MEMORY_POSITION)
        directory = context.root / "samples" / sample_id
        if (directory / "request.json").exists():
            verify_request({"request_id": derived_request_id(raw, sample_id)}, directory)
    else:
        raise BenchmarkError("BENCH_MEMORY_RECORD", "untimed memory outcome differs")


def collect_memory_run(context: MeasurementContext, observations: JsonObject) -> None:
    """Every newly collected point gets one attempt; offline replay never calls this."""
    parameters = require_object(context.plan.measurement_parameters, "parameters")
    count = (
        tuning_memory_count(observations)
        if "tuning" in observations
        else memory_work_count(parameters, observations)
    )
    scope = sample_scope(context)
    run: JsonObject = {"position": dict(MEMORY_POSITION), "step_count": count}
    if "tuning" in observations:
        sample_context = context
    elif "timeouts" in parameters:
        timeout_seconds = explicit_timeout_seconds(parameters, "memory_run_timeout_seconds")
        sample_context = replace(
            context,
            cell=replace(context.cell, timeout_seconds=timeout_seconds),
            deadline_ns=None,
        )
    else:
        sample_context = replace(context, deadline_ns=None)
    try:
        sample = run_measurement_sample(
            sample_context,
            scope,
            dict(MEMORY_POSITION),
            count,
            measure=False,
        )
        run.update(
            status="succeeded",
            sample={key: value for key, value in sample.items() if key != "memory"},
            error=None,
            memory=sample["memory"],
        )
    except BenchmarkError as error:
        if error.code in {"BENCH_CANCELLED", "BENCH_DESCENDANT_CLEANUP"}:
            raise  # Cancellation and stuck-descendant halts stay fatal; records stay durable.
        if "tuning" in observations and error.code not in ORDINARY_MEMORY_FAILURE_CODES:
            # Machine/identity/provenance failures are not ordinary memory unavailability.
            raise
        # A failed observer run never replaces or rescues the completed timed samples.
        terminal = load_json(
            context.bundle
            / "samples"
            / derived_sample_id(scope, MEMORY_POSITION)
            / "state-record.json",
            "failed memory terminal",
            canonical=True,
        )
        run.update(
            status="failed",
            sample=None,
            error={"code": error.code, "message": str(error)},
            memory=terminal["memory"],
        )
    observations["memory_run"] = run
    if "tuning" in observations:
        metadata = require_object(observations["tuning"], "tuning")
        invocation = require_object(metadata["context"], "context")
        config = require_object(
            require_object(invocation["declaration"], "declaration")["tuning"], "tuning"
        )
        if config["one_step_check"] is True and invocation["ordinal"] in (0, 1):
            metadata["one_step_identity"] = one_step_identity(context.bundle, run)


def memory_work_count(parameters: JsonObject, observations: JsonObject) -> int:
    if "tuning" in observations:
        return tuning_memory_count(observations)
    if is_session(parameters):
        return supplemental_work(parameters, observations)
    raise BenchmarkError("BENCH_MEMORY_RECORD", "memory work count requires tuning or session")


def tuning_memory_count(observations: JsonObject) -> int:
    metadata = require_object(observations["tuning"], "tuning observations")
    invocation = require_object(metadata["context"], "tuning invocation")
    return require_integer(invocation["memory_work_count"], 1, (1 << 53) - 1, "memory work")


def verify_failed_memory_run(context: ReplayContext, run: JsonObject) -> None:
    """Join retained failed invocation custody using the same existing state reader."""
    sample = context.root / "samples" / derived_sample_id(context.raw, MEMORY_POSITION)
    request = (
        load_json(sample / "request.json", "memory request", canonical=True)
        if (sample / "request.json").exists()
        else None
    )
    record = load_json(sample / "state-record.json", "memory terminal", canonical=True)
    if run["memory"] != record["memory"]:
        raise BenchmarkError(
            "BENCH_MEMORY_RECORD", "failed memory observation differs from terminal"
        )
    if record["status"] not in {"failed", "interrupted"} or record["position"] != MEMORY_POSITION:
        raise BenchmarkError("BENCH_MEMORY_RECORD", "failed memory run has no failed terminal")
    if record["step_count"] != run["step_count"] or run["sample"] is not None:
        raise BenchmarkError("BENCH_MEMORY_RECORD", "failed memory count or sample differs")
    checks = require_object(record["checks"], "memory checks")
    error = require_object(run["error"], "memory error")
    require_exact_fields(error, frozenset({"code", "message"}), "memory error")
    response = record["worker_response"]
    if isinstance(response, dict) and (
        response["duration_ns"] is not None
        or response["timing_scope"] != "untimed_functional_protocol_smoke"
    ):
        raise BenchmarkError("BENCH_MEMORY_RECORD", "failed memory run contains a timing claim")
    if checks["reason"] != error["message"]:
        raise BenchmarkError("BENCH_MEMORY_RECORD", "memory failure differs from terminal")
    verify_sample_record(context.root, sample, request, context.initial, context.profile)
    for value in state_file_records(context.root, sample):
        row = require_object(value, "memory file")
        path = str(row["path"])
        if path in context.seen or context.inventory.get(path) != row:
            raise BenchmarkError("BENCH_MEMORY_RECORD", "memory failure file inventory differs")
        context.seen.add(path)
