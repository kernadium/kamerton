"""Adversarial controls for stops, crash adoption, retry slots, timeouts, and GNU/libgomp."""

from __future__ import annotations

import json
import os
import signal
import sys
from pathlib import Path

import pytest
from kamerton_benchmark.hardware_limits import acquisition as acquisition_module
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.hardware_limits.campaign_probe_build import (
    CPU_ACQUIRE_BUILD_DIR,
    ProbeBuildHooks,
    default_verify_cpu_gnu_libgomp,
    ensure_probe_binaries,
)
from kamerton_benchmark.hardware_limits.campaign_probe_state import (
    atomic_write_canonical_json,
    write_receipt_once,
)
from kamerton_benchmark.hardware_limits.campaign_probes import (
    CampaignProbeHooks,
    CampaignProbeOptions,
    retry_failed_probes,
    run_or_resume_campaign_probes,
    run_or_reuse_gpu_memory_probe,
)
from kamerton_benchmark.hardware_limits.errors import AcquisitionError
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject

from hardware_limits.campaign_probes_test_support import (
    copy_envelope_schema,
    default_probe_hooks,
    init_git_repo,
    make_fake_builder,
    make_fake_gnu_cxx,
    noop_verify,
    stage_host_sys,
)

_EXPECTED_CPU_RUNGS = 3
_EXPECTED_FAILED_RECEIPTS = 2
_TIMEOUT_EXIT_CODE = 124


def test_should_stop_immediately_and_resume_when_operator_sends_sigterm(tmp_path: Path) -> None:
    # Given: a CPU probe campaign whose first rung receives SIGTERM during acquisition.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    state_root = repo_root / "build/state-sigterm"
    options = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )
    started_sessions: list[str] = []

    def _sigterm_on_first(plan: Acquisition, _gpu_lock: Path | None) -> JsonObject:
        session = plan.native_arguments[plan.native_arguments.index("--session") + 1]
        started_sessions.append(session)
        with acquisition_module._native_stop_flag() as stopped:
            os.kill(os.getpid(), signal.SIGTERM)
            assert stopped()
            raise AcquisitionError(
                "native probe cancelled by SIGTERM",
                receipt={
                    "status": "failed",
                    "outcome": "cancelled",
                    "guard_failure": None,
                    "exit_code": -int(signal.SIGTERM),
                    "publication_eligible": False,
                },
            )

    # When: running the SIGTERM-interrupted pass and resuming the campaign.
    stopped_outcome = run_or_resume_campaign_probes(
        repo_root,
        state_root,
        options,
        hooks=CampaignProbeHooks(
            command_runner=make_fake_builder(repo_root, []),
            acquire_fn=_sigterm_on_first,
            verify_rung_fn=noop_verify,
            blas_search_paths=(blas,),
            gnu_cxx_compiler=make_fake_gnu_cxx(tmp_path),
            cpu_runtime_verifier=lambda _build, _bin: None,
        ),
    )
    # Then: dispatch stops after rung 1 and resuming completes all CPU rungs.
    assert stopped_outcome.stopped_by_operator is True
    assert started_sessions == ["final-cpu-fp32-1024"]
    assert stopped_outcome.interrupted_rungs == ("cpu-fp32-1024",)
    assert stopped_outcome.failed_rungs == ()

    # Resuming cleanly runs all 3 CPU rungs including the previously interrupted 1024
    resumed_calls: list[tuple[Acquisition, Path | None]] = []
    resumed = run_or_resume_campaign_probes(
        repo_root,
        state_root,
        options,
        hooks=default_probe_hooks(repo_root, blas, resumed_calls),
    )
    assert resumed.stopped_by_operator is False
    assert len(resumed_calls) == _EXPECTED_CPU_RUNGS
    assert len(resumed.succeeded_rungs) == _EXPECTED_CPU_RUNGS


def test_should_continue_remaining_rungs_when_fitness_guard_cancels_one(tmp_path: Path) -> None:
    # Given: a CPU probe campaign where a fitness guard cancels only the 1024 rung.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    seen: list[str] = []

    def _guard_fail_on_1024(plan: Acquisition, _gpu_lock: Path | None) -> JsonObject:
        session = plan.native_arguments[plan.native_arguments.index("--session") + 1]
        seen.append(session)
        if session == "final-cpu-fp32-1024":
            raise AcquisitionError(
                "fitness guard cancelled 1024",
                receipt={
                    "status": "failed",
                    "outcome": "cancelled",
                    "guard_failure": "live RAM guard refused",
                    "exit_code": 1,
                    "publication_eligible": False,
                },
            )
        plan.report.parent.mkdir(parents=True, exist_ok=True)
        plan.report.write_text(json.dumps({"session": session}), encoding="utf-8")
        return {"status": "success", "exit_code": 0, "publication_eligible": False}

    # When: executing all selected CPU probe rungs.
    outcome = run_or_resume_campaign_probes(
        repo_root,
        repo_root / "build/state-guard",
        CampaignProbeOptions(
            selected_devices=frozenset({"cpu"}),
            common_lock=tmp_path / "common.lock",
            sys_root=sys_root,
        ),
        hooks=CampaignProbeHooks(
            command_runner=make_fake_builder(repo_root, []),
            acquire_fn=_guard_fail_on_1024,
            verify_rung_fn=noop_verify,
            blas_search_paths=(blas,),
            gnu_cxx_compiler=make_fake_gnu_cxx(tmp_path),
            cpu_runtime_verifier=lambda _build, _bin: None,
        ),
    )
    # Then: operator stop stays false, 1024 fails, and remaining rungs succeed.
    assert outcome.stopped_by_operator is False
    assert len(seen) == _EXPECTED_CPU_RUNGS
    assert outcome.failed_rungs == ("cpu-fp32-1024",)
    assert outcome.succeeded_rungs == ("cpu-fp32-2048", "cpu-fp32-4096")


def test_should_adopt_completed_artifacts_when_running_rung_crashed_post_write(
    tmp_path: Path,
) -> None:
    # Given: a running rung whose completed report and success receipt already exist on disk.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    state_root = repo_root / "build/state-crash-adopt"
    options = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )
    first = run_or_resume_campaign_probes(
        repo_root, state_root, options, hooks=default_probe_hooks(repo_root, blas, [])
    )

    state_doc = json.loads(first.state_path.read_text(encoding="utf-8"))
    active_report = first.probe_workspace / "reports/probe-cpu-fp32-1024-crash.json"
    active_receipt = first.probe_workspace / "receipts/probe-cpu-fp32-1024-crash.json"
    active_report.write_text(json.dumps({"session": "final-cpu-fp32-1024"}), encoding="utf-8")
    write_receipt_once(
        active_receipt, {"status": "success", "exit_code": 0, "publication_eligible": False}
    )
    state_doc["rungs"]["cpu-fp32-1024"] = {
        "rung_id": "cpu-fp32-1024",
        "device": "CPU",
        "target": "cpu",
        "tag": "fp32-1024",
        "status": "running",
        "attempts": 1,
        "retry_count": 0,
        "active_is_retry": False,
        "active_report_path": str(active_report),
        "active_receipt_path": str(active_receipt),
    }
    atomic_write_canonical_json(first.state_path, state_doc)

    adopt_cmds: list[tuple[str, ...]] = []
    adopt_calls: list[tuple[Acquisition, Path | None]] = []
    # When: resuming campaign probes against that crash-window state.
    adopted = run_or_resume_campaign_probes(
        repo_root,
        state_root,
        options,
        hooks=default_probe_hooks(repo_root, blas, adopt_calls, commands=adopt_cmds),
    )
    # Then: the completed rung is adopted without invoking CMake or native acquisition.
    assert adopted.adopted_rungs == ("cpu-fp32-1024",)
    assert adopt_cmds == [] and adopt_calls == []


def test_should_consume_same_retry_slot_when_cut_off_retry_resumes(tmp_path: Path) -> None:
    # Given: a max_retries=1 probe state cut off mid-retry with active_is_retry=True.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    state_root = repo_root / "build/state-retry-slot"
    options = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
        max_retries=1,
    )
    first = run_or_resume_campaign_probes(
        repo_root,
        state_root,
        options,
        hooks=default_probe_hooks(repo_root, blas, [], fail_sessions={"final-cpu-fp32-4096"}),
    )

    state_doc = json.loads(first.state_path.read_text(encoding="utf-8"))
    rec_4096 = state_doc["rungs"]["cpu-fp32-4096"]
    rec_4096.update(
        status="running",
        attempts=2,
        retry_count=0,
        active_is_retry=True,
        active_report_path=str(
            first.probe_workspace / "reports/probe-cpu-fp32-4096-attempt-2.json"
        ),
        active_receipt_path=str(
            first.probe_workspace / "receipts/probe-cpu-fp32-4096-attempt-2.json"
        ),
    )
    atomic_write_canonical_json(first.state_path, state_doc)

    resumed_retry_calls: list[tuple[Acquisition, Path | None]] = []
    # When: resuming the failed retry and invoking retry_failed_probes a second time.
    resumed_retry = retry_failed_probes(
        repo_root,
        state_root,
        options,
        hooks=default_probe_hooks(
            repo_root, blas, resumed_retry_calls, fail_sessions={"final-cpu-fp32-4096"}
        ),
    )
    # Then: the interrupted retry restarts in the same slot and exhausts the retry budget.
    assert len(resumed_retry_calls) == 1
    after = json.loads(resumed_retry.state_path.read_text(encoding="utf-8"))["rungs"][
        "cpu-fp32-4096"
    ]
    assert after["retry_count"] == 1
    assert len(after["failed_receipt_paths"]) == _EXPECTED_FAILED_RECEIPTS

    extra_calls: list[tuple[Acquisition, Path | None]] = []
    retry_again = retry_failed_probes(
        repo_root, state_root, options, hooks=default_probe_hooks(repo_root, blas, extra_calls)
    )
    assert extra_calls == []
    assert retry_again.failed_rungs == ("cpu-fp32-4096",)


def test_should_enforce_timeout_cleanup_and_reject_bad_cache_when_probing_gpu_memory(
    tmp_path: Path,
) -> None:
    # Given: a stub kamerton binary that spawns a sleeping grandchild process.
    repo_root = tmp_path / "repo"
    head = init_git_repo(repo_root)
    copy_envelope_schema(repo_root)
    pid_file = tmp_path / "grandchild.pid"
    kamerton_stub = repo_root / "kamerton"
    kamerton_stub.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid), encoding='ascii')\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    kamerton_stub.chmod(0o755)
    state_root = repo_root / "build/state-timeout"

    # When: timing out the GPU memory probe and reloading contradictory cached receipts.
    timed_out = run_or_reuse_gpu_memory_probe(
        repo_root, state_root, frozenset({"gpu"}), timeout_seconds=0.3
    )
    # Then: timeout kills descendants and contradictory or incomplete receipts fail closed.
    assert timed_out.status == "failed"
    assert timed_out.exit_code == _TIMEOUT_EXIT_CODE
    assert timed_out.reason is not None and "timed_out" in timed_out.reason
    assert pid_file.is_file()
    grandchild_pid = int(pid_file.read_text(encoding="ascii").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(grandchild_pid, 0)

    # Contradictory cached receipt (status=passed with exit_code=1 and missing bytes) fails closed
    assert timed_out.receipt_path is not None
    atomic_write_canonical_json(
        timed_out.receipt_path,
        {
            "schema": "kamerton.campaign-gpu-memory-probe/v1",
            "source_commit": head,
            "status": "passed",
            "exit_code": 1,
            "reason": None,
            "envelope": {
                "schema": "kamerton.benchmark-command-envelope/v1",
                "command": "probe-gpu-memory",
                "status": "success",
                "data": {"kind": "gpu_memory_probe", "gpu_counter_verified": True},
                "errors": [],
            },
        },
    )
    with pytest.raises(BenchmarkError, match="non-zero or missing exit_code"):
        run_or_reuse_gpu_memory_probe(repo_root, state_root, frozenset({"gpu"}))

    # Cached receipt with exit_code=0 but incomplete envelope missing measured bytes fails closed
    atomic_write_canonical_json(
        timed_out.receipt_path,
        {
            "schema": "kamerton.campaign-gpu-memory-probe/v1",
            "source_commit": head,
            "status": "passed",
            "exit_code": 0,
            "reason": None,
            "envelope": {
                "schema": "kamerton.benchmark-command-envelope/v1",
                "command": "probe-gpu-memory",
                "status": "success",
                "data": {"kind": "gpu_memory_probe", "gpu_counter_verified": True},
                "errors": [],
            },
        },
    )
    with pytest.raises(BenchmarkError, match="failed verification"):
        run_or_reuse_gpu_memory_probe(repo_root, state_root, frozenset({"gpu"}))


def test_should_reject_clang_and_libomp_when_building_cpu_probe_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a CPU probe build directory with Clang cache files and a fake binary.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    gxx = make_fake_gnu_cxx(tmp_path)
    build_dir = repo_root / CPU_ACQUIRE_BUILD_DIR
    build_dir.mkdir(parents=True, exist_ok=True)
    cache_path = build_dir / "CMakeCache.txt"

    # Pre-existing Clang configure MUST fail closed before running CMake
    cmake_ver_dir = build_dir / "CMakeFiles/4.3.0"
    cmake_ver_dir.mkdir(parents=True, exist_ok=True)
    compiler_cmake = cmake_ver_dir / "CMakeCXXCompiler.cmake"
    compiler_cmake.write_text('set(CMAKE_CXX_COMPILER_ID "Clang")\n', encoding="ascii")
    cache_path.write_text(
        "CMAKE_CACHE_MAJOR_VERSION:INTERNAL=4\n"
        "CMAKE_CACHE_MINOR_VERSION:INTERNAL=3\n"
        "CMAKE_CACHE_PATCH_VERSION:INTERNAL=0\n"
        "CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/clang++\n",
        encoding="ascii",
    )
    cmds: list[tuple[str, ...]] = []
    # When: checking Clang CMake cache refusal and post-build OpenMP runtime linkage.
    refused = ensure_probe_binaries(
        repo_root,
        frozenset({"cpu"}),
        hooks=ProbeBuildHooks(
            command_runner=make_fake_builder(repo_root, cmds),
            gnu_cxx_compiler=gxx,
            cpu_runtime_verifier=lambda _build, _bin: None,
        ),
    )
    # Then: Clang and libomp fail closed while GNU with libgomp passes verification.
    assert refused["cpu"].status == "failed"
    assert refused["cpu"].reason is not None and "Clang" in refused["cpu"].reason
    assert cmds == []

    # Post-build verifier reads real CMakeCXXCompiler.cmake + checks libgomp.so linkage
    fake_bin = build_dir / "cpu-roof-probe"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
    fake_bin.chmod(0o755)
    assert default_verify_cpu_gnu_libgomp(build_dir, fake_bin) is not None

    compiler_cmake.write_text('set(CMAKE_CXX_COMPILER_ID "GNU")\n', encoding="ascii")
    cache_path.write_text(
        "CMAKE_CACHE_MAJOR_VERSION:INTERNAL=4\n"
        "CMAKE_CACHE_MINOR_VERSION:INTERNAL=3\n"
        "CMAKE_CACHE_PATCH_VERSION:INTERNAL=0\n"
        f"CMAKE_CXX_COMPILER:FILEPATH={gxx}\n",
        encoding="ascii",
    )
    # Empty PATH refuses without mocking shutil.which or run_bounded_command.
    with monkeypatch.context() as closed:
        closed.setenv("PATH", "")
        assert default_verify_cpu_gnu_libgomp(build_dir, fake_bin) == (
            "readelf is unavailable to verify CPU probe libgomp linkage"
        )

    # Temporary PATH holding an executable fake readelf exercises real PATH lookup and exec.
    bin_dir = tmp_path / "readelf-bin"
    bin_dir.mkdir()
    canned_output = tmp_path / "readelf-output.txt"
    fake_readelf = bin_dir / "readelf"
    fake_readelf.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        f"assert sys.argv[1:] == ['-d', {str(fake_bin)!r}], sys.argv\n"
        f"sys.stdout.write(pathlib.Path({str(canned_output)!r}).read_text(encoding='ascii'))\n",
        encoding="utf-8",
    )
    fake_readelf.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))

    canned_output.write_text(
        " 0x0000000000000001 (NEEDED) Shared library: [libomp.so.5]\n", encoding="ascii"
    )
    libomp_err = default_verify_cpu_gnu_libgomp(build_dir, fake_bin)
    assert libomp_err is not None and "forbidden OpenMP runtime" in libomp_err

    canned_output.write_text(
        " 0x0000000000000001 (NEEDED) Shared library: [libgomp.so.1]\n", encoding="ascii"
    )
    assert default_verify_cpu_gnu_libgomp(build_dir, fake_bin) is None
