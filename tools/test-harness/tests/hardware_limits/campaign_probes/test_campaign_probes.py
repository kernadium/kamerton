"""Unit tests for campaign hardware-limit probe orchestration, resume, retry, and plan binding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.hardware_limits.campaign_probe_state import (
    PROBES_STATE_FILENAME,
    TIMING_MARKER_FILENAME,
    atomic_write_canonical_json,
)
from kamerton_benchmark.hardware_limits.campaign_probes import (
    COPY_BYTES,
    CPU_ACQUIRE_BUILD_DIR,
    CPU_LADDER,
    GPU_FORMATS,
    GPU_LADDER,
    ROCM_ACQUIRE_BUILD_DIR,
    ROCM_TOOLCHAIN_RELATIVE_PATH,
    CampaignProbeHooks,
    CampaignProbeOptions,
    retry_failed_probes,
    run_or_resume_campaign_probes,
)
from kamerton_benchmark.jsonio import BenchmarkError, require_array, require_object

from hardware_limits.campaign_probes_test_support import (
    advance_git_commit,
    default_probe_hooks,
    init_git_repo,
    make_fake_acquire,
    make_fake_builder,
    make_fake_gnu_cxx,
    noop_verify,
    stage_host_sys,
)

_CPU_RUNG_COUNT = len(CPU_LADDER)
_GPU_RUNG_COUNT = len(GPU_FORMATS) * len(GPU_LADDER)
_CMAKE_PHASES = 2
_RETRIED_RUNGS = 2
_DEFAULT_PROBE_MAX_RETRIES = 2


def test_should_generate_ladders_and_cmake_args_when_probing_cpu_or_gpu(tmp_path: Path) -> None:
    # Given: a fixture git repository, staged host sysfs, BLAS library, and fake GNU compiler.
    repo_root = tmp_path / "repo"
    head = init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    gpu_lock, common_lock = tmp_path / "gpu.lock", tmp_path / "common.lock"
    gxx = make_fake_gnu_cxx(tmp_path)

    cpu_cmds: list[tuple[str, ...]] = []
    cpu_calls: list[tuple[Acquisition, Path | None]] = []
    cpu_opts = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=common_lock,
        gpu_lock=gpu_lock,
        sys_root=sys_root,
    )
    assert cpu_opts.max_retries == _DEFAULT_PROBE_MAX_RETRIES
    # When: running campaign probes for CPU-only and then for both CPU and GPU.
    cpu_outcome = run_or_resume_campaign_probes(
        repo_root,
        repo_root / "build/state-cpu",
        cpu_opts,
        hooks=default_probe_hooks(repo_root, blas, cpu_calls, commands=cpu_cmds),
    )
    # Then: expected CMake arguments, locks, and probe rung ladders are produced.
    assert cpu_outcome.source_commit == head
    assert cpu_outcome.builds["cpu"].status == "built"
    assert cpu_outcome.builds["gpu"].status == "skipped"
    assert len(cpu_cmds) == _CMAKE_PHASES
    assert str(repo_root / CPU_ACQUIRE_BUILD_DIR) in cpu_cmds[0]
    assert f"-DCMAKE_CXX_COMPILER={gxx.resolve()}" in cpu_cmds[0]
    assert not any("rocm_toolchain.cmake" in arg for arg in cpu_cmds[0])
    assert len(cpu_calls) == _CPU_RUNG_COUNT
    for size, (plan, lock) in zip(CPU_LADDER, cpu_calls, strict=True):
        assert plan.target == "cpu" and lock is None and plan.gpu_pci_bus_id is None
        assert plan.timing_marker == cpu_outcome.probe_workspace / TIMING_MARKER_FILENAME
        assert not plan.timing_marker.exists()
        args = plan.native_arguments
        assert args[args.index("--matrix-rows") + 1] == str(size)
        assert args[args.index("--buffer-bytes") + 1] == COPY_BYTES
        assert args[args.index("--operand-format") + 1] == "fp32"
        assert args[args.index("--warmup") + 1] == "3"
        assert args[args.index("--samples") + 1] == "16"
        assert args[args.index("--compute-iterations") + 1] == "4"
        assert args[args.index("--bandwidth-iterations") + 1] == "8"

    both_cmds: list[tuple[str, ...]] = []
    both_calls: list[tuple[Acquisition, Path | None]] = []
    both_outcome = run_or_resume_campaign_probes(
        repo_root,
        repo_root / "build/state-both",
        CampaignProbeOptions(
            selected_devices=frozenset({"cpu", "gpu"}),
            common_lock=common_lock,
            gpu_lock=gpu_lock,
            sys_root=sys_root,
        ),
        hooks=default_probe_hooks(repo_root, blas, both_calls, commands=both_cmds),
    )
    assert len(both_outcome.succeeded_rungs) == _CPU_RUNG_COUNT + _GPU_RUNG_COUNT
    gpu_cfg = next(cmd for cmd in both_cmds if str(repo_root / ROCM_ACQUIRE_BUILD_DIR) in cmd)
    assert f"-DCMAKE_TOOLCHAIN_FILE={repo_root / ROCM_TOOLCHAIN_RELATIVE_PATH}" in gpu_cfg
    gpu_plans = [(plan, lock) for plan, lock in both_calls if plan.target == "gpu"]
    assert len(gpu_plans) == _GPU_RUNG_COUNT
    expected_gpu = [
        (tag, operand, output, size) for tag, operand, output in GPU_FORMATS for size in GPU_LADDER
    ]
    for (tag, operand, output, size), (plan, lock) in zip(expected_gpu, gpu_plans, strict=True):
        assert lock == gpu_lock and plan.gpu_pci_bus_id == "0000:c3:00.0"
        args = plan.native_arguments
        assert args[args.index("--session-id") + 1] == f"final-gpu-{tag}-{size}"
        assert args[args.index("--compute-rows") + 1] == str(size)
        assert args[args.index("--bandwidth-bytes") + 1] == COPY_BYTES
        assert args[args.index("--operand-format") + 1] == operand
        assert args[args.index("--output-format") + 1] == output
        assert args[args.index("--bandwidth-iterations") + 1] == "16"


def test_should_bound_retries_and_keep_receipts_when_probe_rungs_fail(tmp_path: Path) -> None:
    # Given: a CPU probe campaign configured with max_retries=1 and two failing rungs.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    state_root = repo_root / "build/state-retry"
    options = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
        max_retries=1,
    )

    calls: list[tuple[Acquisition, Path | None]] = []
    # When: running initial probes and invoking retry_failed_probes twice.
    first = run_or_resume_campaign_probes(
        repo_root,
        state_root,
        options,
        hooks=default_probe_hooks(
            repo_root, blas, calls, fail_sessions={"final-cpu-fp32-2048", "final-cpu-fp32-4096"}
        ),
    )
    # Then: failed receipts are retained, selection updates, and retry budget caps reruns.
    assert first.succeeded_rungs == ("cpu-fp32-1024",)
    assert first.failed_rungs == ("cpu-fp32-2048", "cpu-fp32-4096")
    assert first.selection_path is not None
    assert len(json.loads(first.selection_path.read_text(encoding="utf-8"))["devices"]["CPU"]) == 1

    calls.clear()
    retry1 = retry_failed_probes(
        repo_root,
        state_root,
        options,
        hooks=default_probe_hooks(repo_root, blas, calls, fail_sessions={"final-cpu-fp32-4096"}),
    )
    assert len(calls) == _RETRIED_RUNGS
    assert retry1.succeeded_rungs == ("cpu-fp32-1024", "cpu-fp32-2048")
    assert retry1.failed_rungs == ("cpu-fp32-4096",)
    assert retry1.reused_rungs == ("cpu-fp32-1024",)
    state_after = json.loads(retry1.state_path.read_text(encoding="utf-8"))
    assert len(state_after["rungs"]["cpu-fp32-4096"]["failed_receipt_paths"]) == _RETRIED_RUNGS
    assert len(state_after["rungs"]["cpu-fp32-2048"]["failed_receipt_paths"]) == 1

    calls.clear()
    cmds_after: list[tuple[str, ...]] = []
    retry2 = retry_failed_probes(
        repo_root,
        state_root,
        options,
        hooks=default_probe_hooks(repo_root, blas, calls, commands=cmds_after),
    )
    assert calls == [] and cmds_after == []
    assert retry2.failed_rungs == ("cpu-fp32-4096",)


def test_should_resume_recover_and_merge_when_probing_across_device_splits(tmp_path: Path) -> None:
    # Given: a fixture repository and external campaign state directory for split-device probes.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    external_state = tmp_path / "outside-campaign-state"
    cpu_opts = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )

    calls: list[tuple[Acquisition, Path | None]] = []
    # When: running CPU probes, resuming, recovering an interrupted rung, and adding GPU probes.
    pass1 = run_or_resume_campaign_probes(
        repo_root, external_state, cpu_opts, hooks=default_probe_hooks(repo_root, blas, calls)
    )
    # Then: CMake and cached rungs reuse cleanly, interrupted runs recover, and devices merge.
    assert pass1.probe_workspace.is_relative_to(repo_root / "build/hardware-limits/campaigns")
    assert len(calls) == _CPU_RUNG_COUNT

    calls.clear()
    resume_cmds: list[tuple[str, ...]] = []
    resumed = run_or_resume_campaign_probes(
        repo_root,
        external_state,
        cpu_opts,
        hooks=default_probe_hooks(repo_root, blas, calls, commands=resume_cmds),
    )
    assert calls == [] and resume_cmds == []
    assert resumed.builds["cpu"].status == "reused"
    assert resumed.reused_rungs == pass1.succeeded_rungs

    state_doc = json.loads(
        (pass1.probe_workspace / PROBES_STATE_FILENAME).read_text(encoding="utf-8")
    )
    partial_report = pass1.probe_workspace / "reports/probe-cpu-fp32-4096-attempt-2.json"
    partial_report.write_text("partial", encoding="ascii")
    state_doc["rungs"]["cpu-fp32-4096"] = {
        "rung_id": "cpu-fp32-4096",
        "device": "CPU",
        "target": "cpu",
        "tag": "fp32-4096",
        "status": "running",
        "attempts": 1,
        "retry_count": 0,
        "active_is_retry": False,
        "active_report_path": str(partial_report),
        "active_receipt_path": str(
            pass1.probe_workspace / "receipts/probe-cpu-fp32-4096-attempt-2.json"
        ),
    }
    atomic_write_canonical_json(pass1.state_path, state_doc)

    calls.clear()
    recovered = run_or_resume_campaign_probes(
        repo_root, external_state, cpu_opts, hooks=default_probe_hooks(repo_root, blas, calls)
    )
    assert len(calls) == 1 and calls[0][0].report != partial_report
    assert recovered.interrupted_recovered_rungs == ("cpu-fp32-4096",)
    rec_4096 = require_object(
        json.loads(pass1.state_path.read_text(encoding="utf-8"))["rungs"]["cpu-fp32-4096"], "4096"
    )
    assert rec_4096["retry_count"] == 0
    assert len(require_array(rec_4096["interrupted_attempts"], "interrupted")) == 1

    calls.clear()
    gpu_opts = CampaignProbeOptions(
        selected_devices=frozenset({"gpu"}),
        common_lock=tmp_path / "common.lock",
        gpu_lock=tmp_path / "gpu.lock",
        sys_root=sys_root,
    )
    merged = run_or_resume_campaign_probes(
        repo_root, external_state, gpu_opts, hooks=default_probe_hooks(repo_root, blas, calls)
    )
    assert len(calls) == _GPU_RUNG_COUNT
    assert merged.reused_rungs == ("cpu-fp32-1024", "cpu-fp32-2048", "cpu-fp32-4096")
    assert merged.selection_path is not None
    merged_sel = json.loads(merged.selection_path.read_text(encoding="utf-8"))
    assert len(merged_sel["devices"]["CPU"]) == _CPU_RUNG_COUNT
    assert len(merged_sel["devices"]["GPU"]) == _GPU_RUNG_COUNT


def test_should_fail_closed_when_probe_repo_plan_artifacts_or_commit_drift(tmp_path: Path) -> None:
    # Given: a non-git directory and a completed CPU probe campaign in a git fixture repo.
    non_git = tmp_path / "not-a-git-repo"
    non_git.mkdir()
    sys_root, blas = stage_host_sys(tmp_path)
    opts = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )
    # When: resuming against non-git, changed BLAS, tampered/missing artifacts, or new HEAD.
    with pytest.raises(BenchmarkError, match="verifiable Git checkout HEAD"):
        run_or_resume_campaign_probes(
            non_git, non_git / "state", opts, hooks=default_probe_hooks(non_git, blas, [])
        )

    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    state_root = repo_root / "build/state-tamper"
    pass1 = run_or_resume_campaign_probes(
        repo_root, state_root, opts, hooks=default_probe_hooks(repo_root, blas, [])
    )

    other_blas = tmp_path / "libopenblas-other.so.0"
    other_blas.write_bytes(b"different-openblas")
    changed_blas_opts = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        blas_library=other_blas,
        sys_root=sys_root,
    )
    # Then: each integrity or binding mismatch raises BenchmarkError and refuses reuse.
    with pytest.raises(BenchmarkError, match="CPU probe plan differs"):
        run_or_resume_campaign_probes(
            repo_root, state_root, changed_blas_opts, hooks=default_probe_hooks(repo_root, blas, [])
        )

    rec = json.loads(pass1.state_path.read_text(encoding="utf-8"))["rungs"]["cpu-fp32-1024"]
    cached_report, cached_receipt = Path(rec["report_path"]), Path(rec["receipt_path"])
    original_report = cached_report.read_bytes()
    cached_report.write_bytes(original_report + b"tampered")
    with pytest.raises(BenchmarkError, match="digest differs"):
        run_or_resume_campaign_probes(
            repo_root, state_root, opts, hooks=default_probe_hooks(repo_root, blas, [])
        )
    cached_report.write_bytes(original_report)
    original_receipt = cached_receipt.read_bytes()
    cached_receipt.unlink()
    with pytest.raises(BenchmarkError, match="missing or non-regular"):
        run_or_resume_campaign_probes(
            repo_root, state_root, opts, hooks=default_probe_hooks(repo_root, blas, [])
        )
    cached_receipt.write_bytes(original_receipt)

    advance_git_commit(repo_root, "bump.txt")
    with pytest.raises(BenchmarkError, match="source_commit differs"):
        run_or_resume_campaign_probes(
            repo_root, state_root, opts, hooks=default_probe_hooks(repo_root, blas, [])
        )


def test_should_degrade_honestly_when_probe_device_or_build_is_unavailable(tmp_path: Path) -> None:
    # Given: a fixture repo with a missing BLAS library and a failing GPU probe builder.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, _blas = stage_host_sys(tmp_path)
    missing_blas = tmp_path / "missing-blas.so"

    # When: running probes with missing CPU BLAS and then with a failing GPU build.
    partial = run_or_resume_campaign_probes(
        repo_root,
        repo_root / "build/state-partial",
        CampaignProbeOptions(
            selected_devices=frozenset({"cpu", "gpu"}),
            common_lock=tmp_path / "common.lock",
            gpu_lock=tmp_path / "gpu.lock",
            sys_root=sys_root,
        ),
        hooks=default_probe_hooks(repo_root, missing_blas, []),
    )
    # Then: unavailable devices are recorded honestly and failed builds emit no selection.
    assert partial.unavailable_devices == {"CPU": "blas_library_unavailable"}
    assert len(partial.succeeded_rungs) == _GPU_RUNG_COUNT
    assert partial.selection_path is not None
    assert set(json.loads(partial.selection_path.read_text(encoding="utf-8"))["devices"]) == {"GPU"}

    empty = run_or_resume_campaign_probes(
        repo_root,
        repo_root / "build/state-empty",
        CampaignProbeOptions(
            selected_devices=frozenset({"gpu"}),
            common_lock=tmp_path / "common.lock",
            sys_root=sys_root,
        ),
        hooks=CampaignProbeHooks(
            command_runner=make_fake_builder(repo_root, [], fail_targets=frozenset({"gpu"})),
            acquire_fn=make_fake_acquire([]),
            verify_rung_fn=noop_verify,
        ),
    )
    assert empty.builds["gpu"].status == "failed"
    assert "GPU" in empty.unavailable_devices
    assert empty.selection_path is None
