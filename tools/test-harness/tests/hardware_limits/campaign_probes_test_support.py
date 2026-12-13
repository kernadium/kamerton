"""Shared offline test fixtures for campaign hardware-limit probe tests."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from benchmark_source_support import _git_executable, stage_fixture_git
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.hardware_limits.campaign_probes import (
    AcquireFn,
    CampaignProbeHooks,
    CommandRunner,
)
from kamerton_benchmark.hardware_limits.errors import AcquisitionError
from kamerton_benchmark.hardware_limits.work_model.ladder import MeasuredRung
from kamerton_benchmark.hardware_limits.work_model.model_types import MatrixFormat
from kamerton_benchmark.jsonio import JsonObject
from kamerton_benchmark.supervision.process_supervision import CLEAN_DESCENDANTS_STATUS

_GIT = str(_git_executable())
_REPO_ROOT = Path(__file__).resolve().parents[4]


def copy_envelope_schema(repo_root: Path) -> None:
    """Copy benchmarks/schemas into a temporary fixture repository for schema validation."""
    shutil.copytree(
        _REPO_ROOT / "benchmarks/schemas",
        repo_root / "benchmarks/schemas",
        dirs_exist_ok=True,
    )


def add_discovery_files(sys_root: Path, gpu_device: Path, tmp_path: Path) -> Path:
    """Populate fake sysfs CPU/hwmon/GPU uevent files plus an OpenBLAS stub."""
    for path, text in (
        (sys_root / "devices/system/cpu/online", "0-31\n"),
        (sys_root / "class/hwmon/hwmon0/name", "k10temp\n"),
        (sys_root / "class/hwmon/hwmon0/temp1_input", "42000\n"),
        (gpu_device / "uevent", "PCI_ID=1002:1586\nPCI_SLOT_NAME=0000:c3:00.0\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="ascii")
    blas = tmp_path / "libopenblaso.so.0"
    blas.write_bytes(b"openblas")
    return blas


def build_verified_receipt(
    repo_root: Path,
    executable_path: Path,
    report_path: Path,
    binding_source: JsonObject,
    ctx: JsonObject,
) -> JsonObject:
    """Build a canonical acquisition receipt matching load_acquired_rung checks."""
    return {
        "exit_code": 0,
        "status": "success",
        "cleanup": CLEAN_DESCENDANTS_STATUS,
        "publication_eligible": False,
        **binding_source,
        "context": ctx,
        "argv": [
            str(executable_path),
            "--repository-root",
            str(repo_root),
            "--report",
            str(report_path),
        ],
    }


def init_git_repo(repo_root: Path) -> str:
    """Create a minimal Git repo with one committed file and return HEAD."""
    repo_root.mkdir(parents=True, exist_ok=True)
    subprocess.run((_GIT, "-C", str(repo_root), "init", "-q"), check=True, capture_output=True)
    stage_fixture_git(repo_root)
    return advance_git_commit(repo_root, "README.txt")


def advance_git_commit(repo_root: Path, filename: str) -> str:
    """Commit one file into repo_root and return the new HEAD commit SHA."""
    (repo_root / filename).write_text(f"content:{filename}\n", encoding="ascii")
    subprocess.run((_GIT, "-C", str(repo_root), "add", filename), check=True, capture_output=True)
    subprocess.run(
        (
            _GIT,
            "-C",
            str(repo_root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@invalid",
            "commit",
            "-qm",
            f"commit {filename}",
        ),
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        (_GIT, "-C", str(repo_root), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def make_fake_gnu_cxx(tmp_path: Path) -> Path:
    """Create a fake executable named g++ for offline compiler-pinning tests."""
    compiler = tmp_path / "bin/g++"
    compiler.parent.mkdir(parents=True, exist_ok=True)
    compiler.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
    compiler.chmod(0o755)
    return compiler


def make_fake_builder(
    repo_root: Path,
    commands: list[tuple[str, ...]],
    *,
    fail_targets: frozenset[str] = frozenset(),
) -> CommandRunner:
    """Build stub executable binaries inside repo_root while recording CMake commands."""

    def _runner(argv: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        assert cwd == repo_root.resolve()
        cmd = tuple(argv)
        commands.append(cmd)
        if "--build" in cmd:
            build_dir = Path(cmd[cmd.index("--build") + 1])
            target = "cpu" if build_dir.name.startswith("cpu-") else "gpu"
            if target in fail_targets:
                return subprocess.CompletedProcess(cmd, 1, "", f"{target} compile failed")
            binary_name = "cpu-roof-probe" if target == "cpu" else "rocm-roof-probe"
            build_dir.mkdir(parents=True, exist_ok=True)
            binary = build_dir / binary_name
            binary.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
            binary.chmod(0o755)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return _runner


def stage_host_sys(tmp_path: Path) -> tuple[Path, Path]:
    """Create a minimal fake /sys tree plus an OpenBLAS library stub."""
    sys_root = tmp_path / "sys"
    for rel, text in (
        ("devices/system/cpu/online", "0-31\n"),
        ("class/hwmon/hwmon0/name", "k10temp\n"),
        ("class/hwmon/hwmon0/temp1_input", "43000\n"),
        ("class/drm/card1/device/uevent", "PCI_ID=1002:1586\nPCI_SLOT_NAME=0000:c3:00.0\n"),
    ):
        target = sys_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="ascii")
    blas = tmp_path / "libopenblaso.so.0"
    blas.write_bytes(b"fake-openblas")
    return sys_root, blas


def make_fake_acquire(
    recorded: list[tuple[Acquisition, Path | None]],
    *,
    fail_sessions: set[str] | None = None,
) -> AcquireFn:
    """Record acquisition calls and emit stub reports or synthetic AcquisitionErrors."""

    def _acquire(plan: Acquisition, gpu_lock: Path | None) -> JsonObject:
        recorded.append((plan, gpu_lock))
        session_flag = "--session" if plan.target == "cpu" else "--session-id"
        session = plan.native_arguments[plan.native_arguments.index(session_flag) + 1]
        if fail_sessions is not None and session in fail_sessions:
            raise AcquisitionError(
                f"synthetic failure for {session}",
                receipt={
                    "status": "failed",
                    "exit_code": 1,
                    "reason_code": "synthetic_rung_failure",
                    "publication_eligible": False,
                },
            )
        plan.report.parent.mkdir(parents=True, exist_ok=True)
        plan.report.write_text(
            json.dumps({"session": session, "target": plan.target}), encoding="utf-8"
        )
        return {"status": "success", "exit_code": 0, "publication_eligible": False}

    return _acquire


def noop_verify(_target: Literal["cpu", "gpu"], report: Path, receipt: Path, _root: Path) -> object:
    """Stub verifier asserting report and receipt files exist."""
    assert report.is_file() and receipt.is_file()
    return {"verified": True}


def make_gpu_memory_envelope(
    *,
    alloc_bytes: int = 3072 << 20,
    before: int | None = 64 << 20,
    after: int | None = (64 << 20) + (3072 << 20),
    delta: int = 3072 << 20,
    verified: bool = True,
) -> JsonObject:
    """Build a command-envelope.schema.json-valid probe-gpu-memory payload for offline tests."""
    return {
        "schema": "kamerton.benchmark-command-envelope/v1",
        "command": "probe-gpu-memory",
        "status": "success",
        "data": {
            "kind": "gpu_memory_probe",
            "pid": 12345,
            "expected_allocation_bytes": alloc_bytes,
            "minimum_rise_ratio": "0.8500",
            "maximum_rise_ratio": "1.2500",
            "lower_bound_bytes": int(alloc_bytes * 0.85),
            "upper_bound_bytes": int(alloc_bytes * 1.25),
            "gpu_before_bytes": before,
            "gpu_after_bytes": after,
            "gpu_delta_bytes": delta,
            "gpu_vram_delta_bytes": delta,
            "gpu_gtt_delta_bytes": 0,
            "gpu_counter_verified": verified,
            "gpu_reason": None if verified else "gpu_delta_below_expected",
            "clear_refs_reset_applied": True,
            "clear_refs_reason": None,
            "main_before_bytes": 100 << 20,
            "main_after_bytes": 100 << 20,
            "main_delta_bytes": 0,
            "main_memory_moved": False,
            "main_reason": None,
        },
        "errors": [],
    }


def make_cpu_measured_rung(size: int, copy_bytes: int) -> MeasuredRung:
    """Build a valid MeasuredRung stub with the given square CPU matrix shape."""
    return MeasuredRung(
        context_sha256="a" * 64,
        provider="openblas",
        report_sha256="b" * 64,
        matrix_format=MatrixFormat("fp32", "fp32", "fp32"),
        matrix_shape=(size, size, size),
        operations_per_second=1.0,
        memory_bytes_per_second=1.0,
        memory_working_set_bytes=2 * copy_bytes,
        device="CPU",
        power_profile="performance",
        power_policy_sha256="c" * 64,
    )


def default_probe_hooks(
    repo_root: Path,
    blas: Path,
    calls: list[tuple[Acquisition, Path | None]],
    *,
    commands: list[tuple[str, ...]] | None = None,
    fail_sessions: set[str] | None = None,
) -> CampaignProbeHooks:
    """Build standard offline probe hooks with GNU compiler stub and noop verifier."""
    return CampaignProbeHooks(
        command_runner=make_fake_builder(repo_root, commands if commands is not None else []),
        acquire_fn=make_fake_acquire(calls, fail_sessions=fail_sessions),
        verify_rung_fn=noop_verify,
        blas_search_paths=(blas,),
        gnu_cxx_compiler=make_fake_gnu_cxx(repo_root.parent),
        cpu_runtime_verifier=lambda _build, _bin: None,
    )
