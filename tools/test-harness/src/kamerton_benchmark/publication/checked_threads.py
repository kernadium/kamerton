"""Checked-launch receipts and actual capabilities queries, never producer-field guesses."""

from __future__ import annotations

import os
import time
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    read_regular_file,
    require_array,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
)
from ..measurement.measurement_admission import verified_capabilities
from ..ordinary.ordinary_requests import capability_request
from ..runtime.registered_runtime import reported_blas_setting, reports_blas_setting
from ..storage.capability_payloads import capability_payload_paths
from ..storage.store import FileStore
from ..supervision.worker import LaunchBinding, WorkerClient
from .child_observation import observed_cpus
from .same_computation import declared_tuning_roots, execution_settings, same_computation

_POSITIONS = tuple(
    f"run{ordinal}/{phase}" for ordinal in (1, 2) for phase in ("forward", "backward")
)
_THREAD_FILES = (
    "capabilities/request.json",
    "capabilities/worker-response.json",
    "capabilities/outputs/report.json",
    "capabilities/outputs/capability.json",
    "blas-setting.json",
)
_MILLISECONDS_PER_SECOND = 1000


def _environment(process: JsonObject) -> dict[str, str]:
    captured: dict[str, str] = {}
    for name, value in require_object(process["environment"], "child environment").items():
        if not isinstance(value, str):
            raise BenchmarkError(
                "BENCH_SAME_COMPUTATION", "child environment value is not a string"
            )
        captured[name] = value  # An explicitly empty environment value is not absence.
    return captured


def _launch_prefix(process: JsonObject, verb: str) -> tuple[str, ...]:
    argv = tuple(
        require_string(value, "checked argv") for value in require_array(process["argv"], "argv")
    )
    suffix = (verb, "--request", "request.json", "--report", "outputs/report.json")
    if argv[-len(suffix) :] != suffix or not argv[: -len(suffix)]:
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION", "checked launch lacks its ordinary CLI suffix"
        )
    return argv[: -len(suffix)]


def _thread_binding(directory: Path) -> JsonObject:
    ordinary = load_json(directory / "outputs/report.json", "checked graph report", canonical=True)
    snapshots = require_array(
        require_object(ordinary["provenance"], "provenance")["snapshots"], "snapshots"
    )
    if len(snapshots) != 1:
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "checked graph lacks one producer")
    producer = require_object(
        require_object(snapshots[0], "snapshot")["producer_identity"], "producer"
    )
    return {"producer_identity_sha256": sha256_bytes(canonical_json_bytes(producer))}


def _query_with_store(
    directory: Path, execution: JsonObject, process: JsonObject, store: FileStore
) -> None:
    request = load_json(directory / "request.json", "checked graph request", canonical=True)
    binding = {"engine_id": execution["engine_id"], **_thread_binding(directory)}
    prefix = _launch_prefix(process, require_string(request["verb"], "ordinary verb"))
    environment = _environment(process)
    timeout = require_integer(process["timeout_milliseconds"], 1, 3_600_000, "checked timeout")
    target = directory / "checked-thread-probe"
    store.create_directory(Path("capabilities/outputs"))
    query = capability_request("request-" + sha256_bytes(canonical_json_bytes(binding)), execution)
    store.create_once_json(store.root / "capabilities/request.json", query)
    descriptor = os.open(prefix[0], os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        with WorkerClient.for_route(
            descriptor,
            descriptor_identity(descriptor)[1],
            target,
            LaunchBinding(require_string(execution["engine_id"], "engine"), prefix, environment),
        ) as worker:
            worker.disable_utilization_for_qualification()
            deadline = time.perf_counter_ns() + timeout * 1_000_000
            response = worker.execute(
                "capabilities",
                (timeout + _MILLISECONDS_PER_SECOND - 1) // _MILLISECONDS_PER_SECOND,
                "capabilities",
                measure=False,
                deadline_ns=deadline,
            )
        store.create_once_json(store.root / "capabilities/worker-response.json", response)
    finally:
        os.close(descriptor)
    threads = _verify_query(directory, execution, process, check_copy=False)
    store.create_once_json(
        store.root / "blas-setting.json", require_object(threads, "reported threads")
    )


def _query(directory: Path, execution: JsonObject, process: JsonObject) -> None:
    target = directory / "checked-thread-probe"
    target.mkdir()
    store = FileStore(target)
    try:
        _query_with_store(directory, execution, process, store)
    finally:
        store.close()


def _verify_query(
    directory: Path, execution: JsonObject, process: JsonObject, *, check_copy: bool = True
) -> JsonObject | None:
    if not reports_blas_setting(execution):
        return None
    target = directory / "checked-thread-probe"
    binding = {"engine_id": execution["engine_id"], **_thread_binding(directory)}
    response = load_json(
        target / "capabilities/worker-response.json", "checked thread response", canonical=True
    )
    if observed_cpus(response.get("child_affinity_observation")) != process["child_affinity"]:
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "checked graph/probe CPU sets differ")
    verified_capabilities(target, execution, binding)
    evidence = load_json(
        target / "capabilities/outputs/capability.json",
        "checked capability",
        canonical=True,
    )
    threads = reported_blas_setting(
        execution, require_string(evidence["executed_runtime_identity"], "executed runtime")
    )
    if (
        check_copy
        and load_json(target / "blas-setting.json", "checked threads", canonical=True) != threads
    ):
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION", "checked thread copy differs from actual evidence"
        )
    return threads


def _launch(directory: Path) -> tuple[JsonObject, dict[str, str], list[str], list[int]]:
    process = load_json(directory / "process.json", "checked child launch", canonical=True)
    require_integer(process["process_id"], 1, (1 << 31) - 1, "checked child PID")
    environment = _environment(process)
    argv = [require_string(value, "argv") for value in require_array(process["argv"], "argv")]
    cpus = [
        require_integer(value, 0, (1 << 20) - 1, "child CPU")
        for value in require_array(process.get("child_affinity"), "actual child CPU set")
    ]
    return process, environment, argv, cpus


def capture_settings(root: Path, directory: Path, execution: JsonObject) -> JsonObject | None:
    if not all((directory / position / "process.json").is_file() for position in _POSITIONS):
        return None
    computations = []
    for position in _POSITIONS:
        child = directory / position
        process, environment, argv, cpus = _launch(child)
        if reports_blas_setting(execution):
            _query(child, execution, process)
        threads = _verify_query(child, execution, process)
        computations.append(
            same_computation(
                environment, argv, cpus, threads, declared_tuning_roots(root, execution)
            )
        )
    if not all(item == computations[0] for item in computations):
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "checked launch settings differ")
    return computations[0]


def launch_receipts(directory: Path) -> list[JsonValue]:
    records: list[JsonValue] = []
    for position in _POSITIONS:
        paths = [directory / position / "process.json"]
        probe = directory / position / "checked-thread-probe"
        if probe.exists():
            paths.extend(probe / name for name in _THREAD_FILES)
            paths.extend(sorted((probe / "capabilities").glob("stream-*.bin")))
            paths.extend(capability_payload_paths(probe / "capabilities/outputs"))
        files: list[JsonValue] = []
        for path in paths:
            payload = read_regular_file(path)
            files.append(
                {
                    "path": path.relative_to(directory).as_posix(),
                    "byte_count": str(len(payload)),
                    "sha256": sha256_bytes(payload),
                }
            )
        records.append({"position": position, "files": files})
    return records


def verify_checked_settings(
    directory: Path, execution: JsonObject, computation: JsonObject, receipts: JsonValue
) -> None:
    if receipts != launch_receipts(directory):
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "checked launch receipt bytes differ")
    for position in _POSITIONS:
        process, environment, argv, cpus = _launch(directory / position)
        threads = _verify_query(directory / position, execution, process)
        if (
            execution_settings(environment, argv, cpus, threads)
            != computation["execution_settings"]
        ):
            raise BenchmarkError(
                "BENCH_SAME_COMPUTATION", "checked settings do not replay from actual launches"
            )
