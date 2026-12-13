"""Small authenticated fake dotnet_educational repository for benchmark-harness tests."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from benchmark_fake_engine import fake_engine_source
from benchmark_source_support import _git_executable, declare_synthetic_inputs, stage_fixture_git
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_parameters import train_session_parameters
from kamerton_benchmark.models import BenchmarkCell
from kamerton_benchmark.results.verify import find_complete_result
from kamerton_benchmark.runtime.dotnet_adapters import dotnet_adapter
from kamerton_benchmark.streams import write_stream_record
from kamerton_quality.architecture_edges.architecture_edges_fixtures import (
    fixture_engine_row as engine_registry_row,
)
from meas_policy_test_support import install_synthetic_meas_policy

# Load-safe ceiling (180 s) for test subprocess completions and readiness waits under
# concurrent train load; intentional short timeout-expiry tests use explicit small values.
LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS = 180
_PROCESS_TIMEOUT_SECONDS = LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
_BLOCK_WAIT_SECONDS = 120

_EXECUTION: JsonObject = {
    "accumulation_dtype": "fp32",
    "backend_id": "cpu_scalar",
    "compute_dtype": "fp32",
    "configuration_id": "dotnet_educational_cpu_scalar_fp32",
    "device_id": "host_cpu",
    "engine_id": "dotnet_educational",
    "master_dtype": "fp32",
    "materialization_permission": "forbid",
    "provider_id": "project_owned_scalar",
    "storage_dtype": "fp32",
    "target_id": "cpu",
}


@dataclass(frozen=True, slots=True)
class FakeRepository:
    """Paths exposed by one isolated fake repository."""

    root: Path
    plan: Path
    log: Path
    sentinel: Path


def create_fake_repository(
    tmp_path: Path,
    cell_ids: tuple[str, ...],
    *,
    engine_id: str = "dotnet_educational",
    source: str | None = None,
) -> FakeRepository:
    """Create and commit the minimum registry/build/plan surface for development tests."""

    root = tmp_path / "repository"
    root.mkdir(parents=True)
    source_root = Path(__file__).resolve().parents[3]
    (root / "spec/decisions").mkdir(parents=True, exist_ok=True)
    install_synthetic_meas_policy(root)
    _copy_decision(source_root, root, "SCEN-001.json")
    shutil.copytree(source_root / "benchmarks/schemas", root / "benchmarks/schemas")
    shutil.copy2(
        source_root / "benchmarks/tuning-choice-roots.json",
        root / "benchmarks/tuning-choice-roots.json",
    )
    adapter = dotnet_adapter(engine_id)
    project_name = adapter.assembly_name.removesuffix(".dll") + ".Runner"
    project = root / "src/dotnet" / project_name
    project.mkdir(parents=True)
    (project / (project_name + ".csproj")).write_text("<Project />\n", encoding="utf-8")
    (root / "Directory.Build.props").write_text("<Project />\n", encoding="utf-8")
    (root / "Directory.Packages.props").write_text("<Project />\n", encoding="utf-8")
    (root / "global.json").write_text("{}\n", encoding="utf-8")
    (root / ".gitignore").write_text("/build/\n", encoding="utf-8")
    _write_registry_files(root, source_root, engine_id)
    shutil.copytree(source_root / "benchmarks/profiles", root / "benchmarks/profiles")
    executable = (
        root / "build/dotnet/bin" / project_name / "Release/net11.0" / adapter.executable_name
    )
    executable.parent.mkdir(parents=True)
    executable.write_text(fake_engine_source() if source is None else source, encoding="utf-8")
    executable.chmod(0o755)
    (executable.parent / adapter.assembly_name).write_bytes(b"fake-assembly\n")
    plan_path = _write_plan(root, cell_ids, engine_id=engine_id, executable=executable)
    declare_synthetic_inputs(
        root, engine_id, ("Directory.Build.props", "Directory.Packages.props", "global.json")
    )
    run_git(root, "init", "--quiet")
    stage_fixture_git(root)
    run_git(root, "config", "user.email", "benchmark-test@example.invalid")
    run_git(root, "config", "user.name", "Benchmark Test")
    run_git(root, "add", ".")
    run_git(root, "commit", "--quiet", "-m", "fake dotnet_educational repository")
    return FakeRepository(root, plan_path, tmp_path / "calls.log", tmp_path / "blocked")


def command_environment(
    fake: FakeRepository, *, block_second: bool, fail_after_block: bool = False
) -> dict[str, str]:
    """Return the inherited environment plus fake-engine controls."""

    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(Path(__file__).resolve().parents[3] / "canonical-reference/src"),
            str(Path(__file__).resolve().parents[1] / "src"),
            environment.get("PYTHONPATH", ""),
        ]
    ).rstrip(os.pathsep)
    git_directory = _git_executable().parent.as_posix()
    environment["PATH"] = os.pathsep.join([git_directory, environment.get("PATH", "")]).rstrip(
        os.pathsep
    )
    environment["FAKE_BENCH_LOG"] = os.fspath(fake.log)
    environment["FAKE_BENCH_SENTINEL"] = os.fspath(fake.sentinel)
    environment["FAKE_BENCH_BLOCK"] = "1" if block_second else "0"
    environment["FAKE_BENCH_FAIL_AFTER_BLOCK"] = "1" if fail_after_block else "0"
    environment["KAMERTON_BENCHMARK_MACHINE_LOCK"] = os.fspath(fake.root / "build/machine.lock")
    return environment


def benchmark_command(fake: FakeRepository, *arguments: str) -> list[str]:
    """Build one module-mode public command for the fake repository."""

    return [
        sys.executable,
        "-m",
        "kamerton_benchmark",
        *arguments,
        *(
            ["--actor", "operator"]
            if "--actor" not in arguments
            and (
                arguments[0] == "run"
                or (len(arguments) > 1 and arguments[0] == "queue" and arguments[1] != "list")
            )
            else []
        ),
        "--repository-root",
        os.fspath(fake.root),
        "--json",
    ]


def run_benchmark_command(
    command: list[str],
    cwd: Path,
    environment: dict[str, str],
    *,
    timeout_seconds: int = _PROCESS_TIMEOUT_SECONDS,
) -> JsonObject:
    """Run one successful benchmark command and return its JSON envelope."""

    completed = subprocess.run(
        command,
        cwd=cwd,
        env=environment,
        check=False,
        capture_output=True,
        timeout=timeout_seconds,
    )
    assert completed.returncode == 0, (completed.stderr or completed.stdout).decode(
        "utf-8", errors="replace"
    )
    return require_object(json.loads(completed.stdout), "command envelope")


def queue_fake_job(
    fake: FakeRepository,
    environment: dict[str, str],
    client_request_id: str,
) -> str:
    """Queue live scenarios through the generic measurement pipeline."""

    # Lazy fixture composition avoids the support/measurement-support import cycle.
    if not (fake.root / "benchmarks/profiles/fake-real-workload.json").is_file():
        import_module("benchmark_measurement_support").create_measurement_repository(
            fake.root.parent, fake=fake, environment=environment
        )

    envelope = run_benchmark_command(
        benchmark_command(
            fake,
            "queue",
            "add",
            "--plan",
            os.fspath(fake.plan),
            "--expected-revision",
            "0",
            "--client-request-id",
            client_request_id,
        ),
        fake.root,
        environment,
    )
    return str(require_object(envelope["data"], "queue data")["job_id"])


def wait_for_path(path: Path, process: subprocess.Popen[bytes]) -> None:
    """Wait for a fake-engine block sentinel while proving the child stays alive."""

    deadline = time.monotonic() + _BLOCK_WAIT_SECONDS
    while time.monotonic() < deadline:
        if path.exists():
            return
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            raise AssertionError(f"run exited before block: {stdout!r} {stderr!r}")
        time.sleep(0.02)
    os.killpg(process.pid, signal.SIGKILL)
    process.communicate(timeout=_PROCESS_TIMEOUT_SECONDS)
    raise AssertionError("fake second cell did not reach its blocking point")


def complete_bundle(root: Path, job_id: str, cell_id: str) -> Path:
    """Resolve the one independently verified complete cell result."""

    bundle = find_complete_result(root / "build/benchmark/results" / job_id / cell_id)
    assert bundle is not None
    return bundle


def queue_revision(root: Path) -> int:
    """Read the current queue CAS revision from canonical state."""

    revision = load_json(root / "build/benchmark/queue-state.json", "queue state", canonical=True)[
        "revision"
    ]
    assert isinstance(revision, int) and not isinstance(revision, bool)
    return revision


def queue_cell_attempt(root: Path, job_id: str, cell_id: str) -> str:
    """Read the attempt currently bound to one mutable queue cell."""

    queue = load_json(root / "build/benchmark/queue-state.json", "queue state", canonical=True)
    for job_value in require_array(queue["jobs"], "jobs"):
        job = require_object(job_value, "job")
        if job["job_id"] != job_id:
            continue
        for cell_value in require_array(job["cells"], "cells"):
            cell = require_object(cell_value, "cell")
            if cell["cell_id"] == cell_id:
                attempt_id = cell["attempt_id"]
                assert isinstance(attempt_id, str)
                return attempt_id
    raise AssertionError("queue cell attempt was not bound")


def _copy_decision(source_root: Path, root: Path, name: str) -> None:
    destination = root / "spec/decisions" / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_root / "spec/decisions" / name, destination)


def _write_registry_files(root: Path, source_root: Path, engine_id: str) -> None:
    spec = root / "spec"
    readme = root / "README.md"
    if not readme.exists():
        readme.write_text("Fixture engine documentation.\n", encoding="utf-8")
    _write_json(spec / "engines.json", {"engines": [engine_registry_row(engine_id)]})
    layout = load_json(source_root / "spec/dotnet-package-layout.json", "actual v2 layout")
    _write_json(spec / "dotnet-package-layout.json", layout)
    _write_json(
        spec / "quality-gates.json",
        {
            "components": [
                {
                    "component_id": engine_id,
                    "gates": {"build": [["true"]]},
                }
            ]
        },
    )


def _file_reference(root: Path, relative: str) -> JsonObject:
    payload = (root / relative).read_bytes()
    return {
        "path": relative,
        "byte_count": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _fake_route_binding(root: Path, adapter_assembly: str, executable: Path) -> JsonObject:
    assembly_rel = (executable.parent / adapter_assembly).relative_to(root).as_posix()
    executable_rel = executable.relative_to(root).as_posix()
    return {
        "argv": [str(executable)],
        "environment": {},
        "runtime_inputs": [
            _file_reference(root, rel)
            for rel in ("global.json", "Directory.Build.props", "Directory.Packages.props")
        ],
        "build_outputs": [
            _file_reference(root, executable_rel),
            _file_reference(root, assembly_rel),
        ],
        "producer_identity_sha256": hashlib.sha256(b"fake-assembly\n").hexdigest(),
        "qualification": None,
        "gpu_device_path": None,
    }


def _fake_profile_reference(root: Path) -> JsonObject:
    tiny_profile = "benchmarks/profiles/dotnet_educational-tiny-ordinary-train.json"
    scenario_path = "benchmarks/profiles/fake-scenario.json"
    _write_json(
        root / scenario_path,
        {
            "TEST_ONLY_FAKE_SCENARIO": True,
            "source_profile": _file_reference(root, tiny_profile),
        },
    )
    workload_path = "benchmarks/profiles/fake-workload.json"
    _write_json(
        root / workload_path,
        {
            "schema": "kamerton.benchmark-workload/v1",
            "scenario_manifest": _file_reference(root, scenario_path),
        },
    )
    return _file_reference(root, workload_path)


def _write_plan(root: Path, cell_ids: tuple[str, ...], *, engine_id: str, executable: Path) -> Path:
    adapter = dotnet_adapter(engine_id)
    execution: JsonObject = {
        **_EXECUTION,
        "engine_id": engine_id,
        "backend_id": adapter.backend_id,
        "provider_id": adapter.provider_id,
        "configuration_id": f"{engine_id}_{adapter.backend_id}_fp32",
    }
    meas_normative = require_object(
        load_json(root / "spec/decisions/MEAS-001.json", "MEAS-001")["normative_value"],
        "MEAS-001 normative_value",
    )
    parameters = train_session_parameters(meas_normative, train_cycle_length=1, change=None)
    parameters.pop("state_retention", None)
    require_object(parameters["fitness"], "fitness")["power_profile"] = "performance"
    parameters["lock_identity"] = str(root / "build/machine.lock")
    route_binding = _fake_route_binding(root, adapter.assembly_name, executable)
    profile_ref = _fake_profile_reference(root)
    cells: list[JsonValue] = [
        {
            "backend_id": adapter.backend_id,
            "cell_id": cell_id,
            "engine_id": engine_id,
            "estimated_memory_bytes": 1024,
            "iteration_batch_size": 1,
            "operation": "train",
            "phase_id": "ordinary_train_session_completed_work_v1",
            "profile_id": "tiny_education",
            "requested_execution": execution,
            "route_binding": route_binding,
            "timeout_seconds": 30,
            "training_profile": profile_ref,
        }
        for cell_id in cell_ids
    ]
    plan: JsonObject = {
        "cells": cells,
        "decision_digests": {
            "MEAS-001": file_digest(root / "spec/decisions/MEAS-001.json"),
            "SCEN-001": file_digest(root / "spec/decisions/SCEN-001.json"),
        },
        "measurement_parameters": parameters,
        "plan_id": "fake-two-cell-v1",
        "publication_eligible": False,
        "report_kind": "correctness",
        "run_mode": "development",
        "schema": "kamerton.benchmark-plan/v1",
    }
    path = root / "benchmarks/plans/fake.json"
    _write_json(path, plan)
    return path


def _write_json(path: Path, value: JsonValue) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value))


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tiny_dotnet_cell(root: Path, engine_id: str = "dotnet_educational") -> BenchmarkCell:
    """Build one tiny-profile .NET train cell referencing the committed tiny profile."""
    adapter = dotnet_adapter(engine_id)
    profile_rel = "benchmarks/profiles/dotnet_educational-tiny-ordinary-train.json"
    execution: JsonObject = {
        **_EXECUTION,
        "engine_id": engine_id,
        "backend_id": adapter.backend_id,
        "provider_id": adapter.provider_id,
        "configuration_id": f"{engine_id}_{adapter.backend_id}_fp32",
    }
    return BenchmarkCell(
        cell_id=f"{engine_id}-ordinary-train",
        engine_id=engine_id,
        backend_id=adapter.backend_id,
        profile_id="tiny_education",
        phase_id="ordinary_train_session_completed_work_v1",
        operation="train",
        requested_execution=execution,
        estimated_memory_bytes=67_108_864,
        timeout_seconds=30,
        iteration_batch_size=1,
        training_profile=_file_reference(root, profile_rel),
    )


def write_stream_in_directory(directory: Path, serialized: bytes) -> JsonObject:
    """Open a test directory descriptor and persist one checksum-named diagnostic stream."""
    descriptor = os.open(directory, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        return write_stream_record(descriptor, serialized)
    finally:
        os.close(descriptor)


def run_git(root: Path, *arguments: str) -> None:
    subprocess.run([_git_executable(), *arguments], cwd=root, check=True, capture_output=True)


__all__ = [
    "FakeRepository",
    "_git_executable",
    "benchmark_command",
    "command_environment",
    "complete_bundle",
    "create_fake_repository",
    "engine_registry_row",
    "queue_cell_attempt",
    "queue_fake_job",
    "queue_revision",
    "run_benchmark_command",
    "stage_fixture_git",
    "tiny_dotnet_cell",
    "wait_for_path",
    "write_stream_in_directory",
]
