"""Synthetic initial-state and stub-build helpers for isolated harness tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from benchmark_measurement_support import synthetic_fitness
from benchmark_source_support import committed_synthetic_source_identity
from benchmark_support import write_stream_in_directory
from kamerton_benchmark.comparison import comparison_inputs
from kamerton_benchmark.jsonio import (
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.machine import measurement_cpu, measurement_fitness
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_build import BuildRunOptions
from kamerton_benchmark.ordinary.ordinary_requests import artifact_reference
from kamerton_benchmark.ordinary.ordinary_train import INITIAL_ROLES
from kamerton_benchmark.results.execution import run_job
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.storage.store import FileStore
from supervision.test_benchmark_processor_use import producer_windows


def bind_synthetic_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_identity, "source_identity", committed_synthetic_source_identity)
    monkeypatch.setattr(comparison_inputs, "source_identity", committed_synthetic_source_identity)
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    monkeypatch.setattr(measurement_fitness, "observe_fitness", synthetic_fitness)
    monkeypatch.setattr(
        measurement_cpu, "_observe_window", lambda _proc_root: dict(producer_windows([1])[0])
    )


def create_initial_states(store: FileStore, bundle: Path) -> list[JsonValue]:
    """Create explicit synthetic state identities for lease and cleanup controls."""
    initial: list[JsonValue] = []
    for role in INITIAL_ROLES.values():
        payload = ("TEST_ONLY_" + role).encode()
        store.create_once_bytes(bundle / "preparation/outputs" / role, payload)
        initial.append(
            artifact_reference(
                role,
                "outputs/" + role,
                payload,
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
            )
        )
    store.create_once_json(bundle / "preparation/outputs/report.json", {"outputs": initial})
    return initial


def stub_build(
    root: Path,
    engine_id: str,
    _environment: dict[str, str],
    log_root: Path,
    *,
    options: BuildRunOptions,
) -> list[JsonValue]:
    timeout_seconds, standalone_cpu = options.timeout_seconds, options.standalone_cpu
    log_root.mkdir(parents=True)
    (log_root / "TEST_ONLY_FAKE_BUILD.stdout").write_bytes(b"no compiler or build executed\n")
    registry = load_json(root / "spec/quality-gates.json", "fake registry")
    row = next(
        require_object(value, "row")
        for value in require_array(registry["components"], "components")
        if require_object(value, "row")["component_id"] == engine_id
    )
    commands = (
        require_array(
            require_object(
                require_object(row["development"], "development")["standalone_cpu_gates"],
                "standalone_cpu_gates",
            )["build"],
            "commands",
        )
        if standalone_cpu
        else require_array(require_object(row["gates"], "gates")["build"], "commands")
    )
    for ordinal, argv in enumerate(commands):
        directory = log_root / f"{ordinal:04d}"
        directory.mkdir()
        (directory / "command.json").write_bytes(
            canonical_json_bytes(
                {
                    "argv": argv,
                    "cwd": str(root),
                    "environment": dict(_environment),
                    "launcher_sha256": "c" * 64,
                    "timeout_seconds": timeout_seconds,
                }
            )
        )
        (directory / "worker-response.json").write_bytes(
            canonical_json_bytes(
                {
                    "status": "succeeded",
                    "exit_code": 0,
                    "duration_ns": None,
                    "descendant_cleanup_status": "linux_subreaper_procfs_no_survivor_observed",
                    "stdout": write_stream_in_directory(
                        directory, b"TEST_ONLY_FAKE_BUILD; no compiler executed\n"
                    ),
                    "stderr": write_stream_in_directory(directory, b""),
                }
            )
        )
    return commands


def run_queued_job(root: Path, store: FileStore) -> dict[str, JsonValue]:
    job = next(iter(store.jobs()))
    attempt = store.begin_attempt(
        str(job["job_id"]),
        expected_revision=1,
        client_request_id="generic-run",
        retry_abandoned=False,
    )
    return run_job(root, store, job, attempt, retry_abandoned=False)
