"""Authenticate harness memory sidecars and compact scope-qualified projections."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    document_json_bytes,
    load_json,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
)
from ..models import WORKER_RESPONSE_SCHEMA
from ..storage.artifacts import file_record
from ..storage.store_io import write_owned_bytes
from .measurement_fitness import physical_target
from .measurement_memory_observer import (
    GPU_SCOPE,
    HIGH_WATER_SCOPE,
    INTERVAL_NS,
    MAIN_SCOPE,
    MAXIMUM_COUNTER,
    MAXIMUM_DEVICES,
    MEMORY_SCHEMA,
)

MEMORY_DIRECTORY = "harness-memory"
MEMORY_POSITION: JsonObject = {"arm": "memory", "pair_index": None, "ordinal": 0}
ORDINARY_MEMORY_FAILURE_CODES = frozenset({"BENCH_ENGINE_EXIT", "BENCH_ENGINE_TIMEOUT"})
MEMORY_RUN_FAILURE_CAUSES: Mapping[str, str] = {
    "BENCH_ENGINE_OUT_OF_MEMORY": "engine ran out of memory",
    "BENCH_ENGINE_TIMEOUT": "memory run timed out",
    "BENCH_ENGINE_EXIT": "engine exited before completing the memory run",
    "BENCH_ENGINE_UNSUPPORTED": "route does not support the memory run",
    "BENCH_WORKER_CRASH": "measurement worker crashed",
    "BENCH_WORKER_EXIT": "measurement worker exited unexpectedly",
    "BENCH_WORKER_TIMEOUT": "measurement worker timed out",
    "BENCH_WORKER_IO": "measurement worker communication failed",
    "BENCH_WORKER_PROTOCOL": "measurement worker protocol error",
    "BENCH_ENGINE_OUTPUT": "engine output exceeded the capture limit",
}


def memory_run_failure_code(raw: JsonObject) -> str | None:
    """Return a closed public failure code when raw.memory_run recorded a known failed run."""
    run = raw.get("memory_run")
    if not isinstance(run, dict) or run.get("status") != "failed":
        return None
    error = run.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    if isinstance(code, str) and code in MEMORY_RUN_FAILURE_CAUSES:
        return code
    return None


_READING_FIELDS = frozenset(
    {
        "status",
        "value_bytes",
        "sample_count",
        "attempt_count",
        "failure_count",
        "scope",
        "reason",
    }
)


def _validate_reading(reading: JsonObject, scope: str, *, baseline: bool = False) -> None:
    require_exact_fields(
        reading,
        _READING_FIELDS | ({"baseline_bytes", "maximum_delta_bytes"} if baseline else set()),
        "memory reading",
    )
    if reading["scope"] != scope or (
        reading["reason"] is not None and not isinstance(reading["reason"], str)
    ):
        raise BenchmarkError("BENCH_MEMORY_RECORD", "memory scope or reason differs")
    count = require_integer(reading["sample_count"], 0, MAXIMUM_COUNTER, "memory sample count")
    attempts = require_integer(reading["attempt_count"], 0, MAXIMUM_COUNTER, "memory attempts")
    failures = require_integer(reading["failure_count"], 0, MAXIMUM_COUNTER, "memory failures")
    if count + failures != attempts or (failures and not reading["reason"]):
        raise BenchmarkError("BENCH_MEMORY_RECORD", "memory coverage differs")
    value: int | None = None
    if reading["status"] == "observed":
        value = require_integer(reading["value_bytes"], 0, MAXIMUM_COUNTER, "memory bytes")
        if count == 0:
            raise BenchmarkError("BENCH_MEMORY_RECORD", "observed memory lacks samples")
    elif reading["status"] != "unknown" or reading["value_bytes"] is not None or count != 0:
        raise BenchmarkError("BENCH_MEMORY_RECORD", "unknown memory fabricated a value")
    elif not reading["reason"]:
        raise BenchmarkError("BENCH_MEMORY_RECORD", "unknown memory lacks a reason")
    if baseline:
        initial = reading["baseline_bytes"]
        if initial is not None:
            require_integer(initial, 0, MAXIMUM_COUNTER, "prelaunch memory baseline")
        expected = value - initial if value is not None and isinstance(initial, int) else None
        if reading["maximum_delta_bytes"] != expected or (
            reading["status"] == "observed" and initial is None
        ):
            raise BenchmarkError("BENCH_MEMORY_RECORD", "device memory baseline delta differs")


_UNAVAILABLE_REASONS = frozenset(
    {"invocation_not_started", "external_memory_observation_not_available"}
)


def validate_external_unavailable(reading: JsonObject) -> None:
    """Validate one compact unavailable external memory record."""
    require_exact_fields(reading, frozenset({"status", "reason"}), "unavailable memory reading")
    if reading["status"] != "unknown" or reading["reason"] not in _UNAVAILABLE_REASONS:
        raise BenchmarkError("BENCH_MEMORY_RECORD", "unavailable memory reading is malformed")


def validate_external_reading(reading: JsonObject, scope: str, *, baseline: bool = False) -> None:
    """Validate one external OS memory counter reading or unavailable placeholder."""
    if set(reading) == {"status", "reason"}:
        validate_external_unavailable(reading)
        return
    _validate_reading(reading, scope, baseline=baseline)


def _validate_graphics(graphics: JsonObject) -> None:
    require_exact_fields(
        graphics,
        frozenset(
            {
                "status",
                "scope",
                "reason",
                "devices",
                "attempt_count",
                "failure_count",
            }
        ),
        "graphics",
    )
    attempts = require_integer(graphics["attempt_count"], 0, MAXIMUM_COUNTER, "graphics attempts")
    failures = require_integer(graphics["failure_count"], 0, attempts, "graphics failures")
    devices = require_array(graphics["devices"], "graphics devices")
    if graphics["scope"] != GPU_SCOPE or len(devices) > MAXIMUM_DEVICES:
        raise BenchmarkError("BENCH_MEMORY_RECORD", "graphics memory scope differs")
    identities: set[str] = set()
    complete = bool(devices)
    for value in devices:
        device = require_object(value, "graphics device")
        require_exact_fields(device, frozenset({"device_identity", "vram", "gtt"}), "device")
        identity = device["device_identity"]
        if not isinstance(identity, str) or not identity.startswith("/") or identity in identities:
            raise BenchmarkError("BENCH_MEMORY_RECORD", "graphics memory identity differs")
        identities.add(identity)
        for pool in ("vram", "gtt"):
            reading = require_object(device[pool], "graphics pool")
            _validate_reading(reading, GPU_SCOPE, baseline=True)
            complete &= reading["status"] == "observed"
    if graphics["status"] != ("observed" if complete else "unknown") or (
        (not complete or failures) and not isinstance(graphics["reason"], str)
    ):
        raise BenchmarkError("BENCH_MEMORY_RECORD", "graphics memory availability differs")


def validate_external_graphics(graphics: JsonObject) -> None:
    """Validate one external graphics memory record or unavailable placeholder."""
    if set(graphics) == {"status", "reason"}:
        validate_external_unavailable(graphics)
        return
    _validate_graphics(graphics)


def validate_memory(document: JsonObject) -> None:
    """Replay domains/scopes/coverage, never make a fresh hardware observation."""
    require_exact_fields(
        document,
        frozenset(
            {
                "schema",
                "basis",
                "interval_ns",
                "final_poll_attempted",
                "observer_counter_read_cpu_ns",
                "main_memory",
                "process_high_water",
                "graphics_memory",
                "perturbation",
            }
        ),
        "memory",
    )
    if (
        document["schema"] != MEMORY_SCHEMA
        or document["basis"] != "largest_sampled_value_not_allocation_peak"
        or document["interval_ns"] != INTERVAL_NS
        or not isinstance(document["final_poll_attempted"], bool)
        or document["perturbation"] != "in_window_observer_unqualified_no_subtraction"
    ):
        raise BenchmarkError("BENCH_MEMORY_RECORD", "memory observation basis differs")
    require_integer(
        document["observer_counter_read_cpu_ns"],
        0,
        MAXIMUM_COUNTER,
        "observer counter-read CPU time",
    )
    _validate_reading(require_object(document["main_memory"], "main memory"), MAIN_SCOPE)
    _validate_reading(
        require_object(document["process_high_water"], "process HWM"), HIGH_WATER_SCOPE
    )
    _validate_graphics(require_object(document["graphics_memory"], "graphics memory"))


def memory_path(bundle: Path, sample: Path) -> Path:
    """Not in the engine's cwd: only the controller writes worker-returned evidence."""
    return bundle / MEMORY_DIRECTORY / (sample.name + ".json")


def publish_memory_response(bundle: Path, relative: str, response: JsonObject) -> None:
    """Controller-only publication after worker STOP and owned engine cleanup."""
    observation = require_object(response["memory_observation"], "worker memory observation")
    validate_memory(observation)
    sample = bundle / relative
    # bundle can be FileStore's already-authenticated /proc/self/fd root alias.
    # Reuse that held authority spelling, rather than re-admitting it as user input.
    descriptor = os.open(bundle, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        write_owned_bytes(
            descriptor, bundle, memory_path(bundle, sample), document_json_bytes(observation)
        )
        if response["kind"] == "error":
            write_owned_bytes(
                descriptor, bundle, sample / "worker-response.json", document_json_bytes(response)
            )
    finally:
        os.close(descriptor)


def memory_record(bundle: Path, sample: Path) -> JsonObject | None:
    """Historical missing observations stay missing; no live probe during replay."""
    path = memory_path(bundle, sample)
    if not path.exists() and not path.is_symlink():
        return None
    document = load_json(path, "external memory", canonical=True)
    validate_memory(document)
    response = load_json(sample / "worker-response.json", "memory worker response", canonical=True)
    if (
        response.get("schema") != WORKER_RESPONSE_SCHEMA
        or response.get("memory_observation") != document
    ):
        raise BenchmarkError("BENCH_MEMORY_RECORD", "memory differs from worker observation")
    return {"observation": document, "artifact": file_record(bundle, path)}


def verify_memory_record(
    bundle: Path,
    sample: Path,
    record: JsonValue,
    *,
    unavailable: JsonObject | None = None,
) -> None:
    expected = memory_record(bundle, sample)
    if expected is None and unavailable is not None and record == unavailable:
        return
    if expected is None or record != expected:
        raise BenchmarkError("BENCH_MEMORY_RECORD", "memory sidecar identity or readings differ")


def unavailable_memory_record(launch_status: JsonValue) -> JsonObject:
    return {
        "status": "unknown",
        "reason": "invocation_not_started"
        if launch_status == "not_started"
        else "external_memory_observation_not_available",
    }


def sample_memory(bundle: Path, sample: Path, launch_status: JsonValue) -> JsonObject:
    observed = memory_record(bundle, sample)
    return observed if observed is not None else unavailable_memory_record(launch_status)


def verify_sample_memory(bundle: Path, sample: Path, record: JsonObject) -> None:
    response = record.get("worker_response")
    unavailable = record.get("status") != "succeeded" and not (
        isinstance(response, dict) and "memory_observation" in response
    )
    verify_memory_record(
        bundle,
        sample,
        record["memory"],
        unavailable=unavailable_memory_record(record["launch_status"]) if unavailable else None,
    )


def apply_memory_projection(report: JsonObject, raw: JsonObject) -> None:
    if "memory_run" not in raw:
        return
    run = require_object(raw["memory_run"], "memory run")
    memory = require_object(run["memory"], "memory")
    reading = memory
    artifact: JsonValue = None
    route = require_object(raw["requested_execution"], "execution")
    gpu = (
        physical_target(
            route, require_object(require_object(raw["binding"], "binding")["route"], "route")
        )
        == "gpu"
    )
    if "observation" in memory:
        observed = require_object(memory["observation"], "observation")
        reading = require_object(
            observed["graphics_memory" if gpu else "process_high_water"], "reading"
        )
        artifact = memory["artifact"]
    report["memory_observations"] = {
        "per_sample": "authenticated_external_observations_in_sample_records",
        "run_status": run["status"],
        "step_count": run["step_count"],
        "route_reading": "graphics_memory" if gpu else "process_high_water",
        "basis": "largest_sampled_value_not_allocation_peak"
        if gpu
        else "kernel_process_high_water_not_concurrent_tree_peak",
        "reading": reading,
        "artifact": artifact,
        "timed_samples_replaced": False,
        "attribution": "visible_device_wide_not_engine_attributed" if gpu else HIGH_WATER_SCOPE,
    }


def observer_qualification_failures(raw: JsonObject, *, energy_required: bool = True) -> list[str]:
    # The authenticated measurement policy owns independent metric qualification.
    if "memory_run" not in raw:
        return ["records_only_diagnostic_observers_implementation_missing"]
    failures = ["energy_observer_implementation_missing"] if energy_required else []
    if require_object(raw["memory_run"], "memory run")["status"] == "failed":
        failures.append("untimed_memory_run_failed")
    return failures
