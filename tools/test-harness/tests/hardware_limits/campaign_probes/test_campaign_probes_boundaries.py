"""Adversarial controls for stop boundaries, failure adoption, and plan binding."""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path
from typing import Literal

import pytest
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.hardware_limits.campaign_probe_state import (
    atomic_write_canonical_json,
    write_receipt_once,
)
from kamerton_benchmark.hardware_limits.campaign_probes import (
    COPY_BYTES,
    CPU_LADDER,
    GPU_FORMATS,
    GPU_LADDER,
    CampaignProbeHooks,
    CampaignProbeOptions,
    retry_failed_probes,
    run_or_resume_campaign_probes,
)
from kamerton_benchmark.hardware_limits.errors import AcquisitionError
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject

from hardware_limits.campaign_probes_test_support import (
    default_probe_hooks,
    init_git_repo,
    make_cpu_measured_rung,
    make_fake_builder,
    make_fake_gnu_cxx,
    noop_verify,
    stage_host_sys,
)

_COPY_BYTES_INT = int(COPY_BYTES)
_CPU_COUNT = len(CPU_LADDER)
_GPU_COUNT = len(GPU_FORMATS) * len(GPU_LADDER)
_EXPECTED_MAX_RETRIES = 2


def test_should_admit_completed_rung_and_halt_when_sigterm_arrives_after_rung(
    tmp_path: Path,
) -> None:
    # Given: a CPU probe campaign whose first rung finishes right before SIGTERM arrives.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    state_root = repo_root / "build/state-stop-after-complete"
    options = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )
    started: list[str] = []

    def _finish_then_sigterm(plan: Acquisition, _gpu_lock: Path | None) -> JsonObject:
        session = plan.native_arguments[plan.native_arguments.index("--session") + 1]
        started.append(session)
        plan.report.parent.mkdir(parents=True, exist_ok=True)
        plan.report.write_text(json.dumps({"session": session}), encoding="utf-8")
        os.kill(os.getpid(), signal.SIGTERM)
        return {
            "status": "success",
            "exit_code": 0,
            "outcome": "completed",
            "publication_eligible": False,
        }

    # When: running the interrupted pass and then resuming the campaign.
    first = run_or_resume_campaign_probes(
        repo_root,
        state_root,
        options,
        hooks=CampaignProbeHooks(
            command_runner=make_fake_builder(repo_root, []),
            acquire_fn=_finish_then_sigterm,
            verify_rung_fn=noop_verify,
            blas_search_paths=(blas,),
            gnu_cxx_compiler=make_fake_gnu_cxx(tmp_path),
            cpu_runtime_verifier=lambda _build, _bin: None,
        ),
    )
    # Then: the first rung is admitted, dispatch halts, and resume reuses it cleanly.
    assert first.stopped_by_operator is True
    assert started == ["final-cpu-fp32-1024"]
    assert first.succeeded_rungs == ("cpu-fp32-1024",)
    assert first.interrupted_rungs == ()

    resumed_calls: list[tuple[Acquisition, Path | None]] = []
    resumed = run_or_resume_campaign_probes(
        repo_root,
        state_root,
        options,
        hooks=default_probe_hooks(repo_root, blas, resumed_calls),
    )
    assert resumed.stopped_by_operator is False
    assert resumed.reused_rungs == ("cpu-fp32-1024",)
    assert len(resumed_calls) == _CPU_COUNT - 1
    assert len(resumed.succeeded_rungs) == _CPU_COUNT


def test_should_stop_and_resume_cleanly_when_postflight_admission_cancels(
    tmp_path: Path,
) -> None:
    # Given: a CPU probe campaign whose first rung cancels during postflight admission.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    state_root = repo_root / "build/state-postflight-cancel"
    options = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )
    started: list[str] = []

    def _postflight_cancel(plan: Acquisition, _gpu_lock: Path | None) -> JsonObject:
        session = plan.native_arguments[plan.native_arguments.index("--session") + 1]
        started.append(session)
        raise AcquisitionError(
            "native postflight evidence admission failed",
            receipt={
                "status": "failed",
                "exit_code": 0,
                "outcome": "completed",
                "guard_failure": None,
                "admission_failure": "native acquisition cancelled before evidence admission",
                "publication_eligible": False,
            },
        )

    # When: running the cancelled pass and resuming without cancellation.
    stopped = run_or_resume_campaign_probes(
        repo_root,
        state_root,
        options,
        hooks=CampaignProbeHooks(
            command_runner=make_fake_builder(repo_root, []),
            acquire_fn=_postflight_cancel,
            verify_rung_fn=noop_verify,
            blas_search_paths=(blas,),
            gnu_cxx_compiler=make_fake_gnu_cxx(tmp_path),
            cpu_runtime_verifier=lambda _build, _bin: None,
        ),
    )
    # Then: the cancelled rung is marked interrupted and all CPU rungs succeed on resume.
    assert stopped.stopped_by_operator is True
    assert started == ["final-cpu-fp32-1024"]
    assert stopped.interrupted_rungs == ("cpu-fp32-1024",)
    assert stopped.failed_rungs == ()

    resumed_calls: list[tuple[Acquisition, Path | None]] = []
    resumed = run_or_resume_campaign_probes(
        repo_root, state_root, options, hooks=default_probe_hooks(repo_root, blas, resumed_calls)
    )
    assert len(resumed_calls) == _CPU_COUNT
    assert len(resumed.succeeded_rungs) == _CPU_COUNT


def _inject_running_failed_receipt(
    state_path: Path,
    receipt_name: str,
    *,
    attempts: int,
    retry_count: int,
    active_is_retry: bool,
) -> Path:
    workspace = state_path.parent
    state_doc = json.loads(state_path.read_text(encoding="utf-8"))
    fail_receipt = workspace / "receipts" / receipt_name
    write_receipt_once(
        fail_receipt,
        {
            "status": "failed",
            "exit_code": 1,
            "reason_code": "probe_crashed",
            "publication_eligible": False,
        },
    )
    state_doc["rungs"]["cpu-fp32-1024"] = {
        "rung_id": "cpu-fp32-1024",
        "device": "CPU",
        "target": "cpu",
        "tag": "fp32-1024",
        "status": "running",
        "attempts": attempts,
        "retry_count": retry_count,
        "active_is_retry": active_is_retry,
        "active_report_path": str(workspace / "reports/probe-cpu-fp32-1024-missing.json"),
        "active_receipt_path": str(fail_receipt),
    }
    atomic_write_canonical_json(state_path, state_doc)
    return fail_receipt


def test_should_reconcile_running_rung_as_failed_when_failure_receipt_exists(
    tmp_path: Path,
) -> None:
    # Given: a probe state with a running rung whose active failure receipt is already written.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    state_root = repo_root / "build/state-running-failure"
    options = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )
    first = run_or_resume_campaign_probes(
        repo_root, state_root, options, hooks=default_probe_hooks(repo_root, blas, [])
    )
    fail_receipt = _inject_running_failed_receipt(
        first.state_path,
        "probe-cpu-fp32-1024-failed-crash.json",
        attempts=1,
        retry_count=0,
        active_is_retry=False,
    )

    resume_calls: list[tuple[Acquisition, Path | None]] = []
    # When: resuming the probe state and then retrying the adopted failed rung.
    resumed = run_or_resume_campaign_probes(
        repo_root, state_root, options, hooks=default_probe_hooks(repo_root, blas, resume_calls)
    )
    # Then: the failure receipt is adopted without rerun and retry_failed_probes repairs it.
    assert resume_calls == []
    assert resumed.adopted_rungs == ("cpu-fp32-1024",)
    assert resumed.failed_rungs == ("cpu-fp32-1024",)
    adopted_rec = json.loads(resumed.state_path.read_text(encoding="utf-8"))["rungs"][
        "cpu-fp32-1024"
    ]
    assert adopted_rec["retry_count"] == 0
    assert adopted_rec["failed_receipt_paths"] == [str(fail_receipt)]

    retry_calls: list[tuple[Acquisition, Path | None]] = []
    retried = retry_failed_probes(
        repo_root, state_root, options, hooks=default_probe_hooks(repo_root, blas, retry_calls)
    )
    assert len(retry_calls) == 1
    assert retried.failed_rungs == ()
    final_rec = json.loads(retried.state_path.read_text(encoding="utf-8"))["rungs"]["cpu-fp32-1024"]
    assert final_rec["retry_count"] == 1
    assert final_rec["failed_receipt_paths"] == [str(fail_receipt)]


def test_should_exhaust_retry_budget_when_running_retry_has_failure_receipt(
    tmp_path: Path,
) -> None:
    # Given: a probe state with an active retry rung that already wrote a failure receipt.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    state_root = repo_root / "build/state-running-retry-failure"
    options = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )
    first = run_or_resume_campaign_probes(
        repo_root, state_root, options, hooks=default_probe_hooks(repo_root, blas, [])
    )
    _inject_running_failed_receipt(
        first.state_path,
        "probe-cpu-fp32-1024-retry2-fail.json",
        attempts=3,
        retry_count=1,
        active_is_retry=True,
    )

    exhausted_calls: list[tuple[Acquisition, Path | None]] = []
    # When: invoking retry_failed_probes against the reconciled probe state.
    exhausted = retry_failed_probes(
        repo_root, state_root, options, hooks=default_probe_hooks(repo_root, blas, exhausted_calls)
    )
    # Then: no additional probe executes and retry_count reaches the maximum retry budget.
    assert exhausted_calls == []
    assert exhausted.failed_rungs == ("cpu-fp32-1024",)
    rec_after = json.loads(exhausted.state_path.read_text(encoding="utf-8"))["rungs"][
        "cpu-fp32-1024"
    ]
    assert rec_after["retry_count"] == _EXPECTED_MAX_RETRIES


def test_should_enforce_plan_binding_when_discovery_fails_or_rungs_carry_over(
    tmp_path: Path,
) -> None:
    # Given: a completed CPU probe campaign ready for discovery failure and GPU split checks.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    state_root = repo_root / "build/state-plan-binding"
    cpu_opts = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )
    first = run_or_resume_campaign_probes(
        repo_root, state_root, cpu_opts, hooks=default_probe_hooks(repo_root, blas, [])
    )
    assert len(first.succeeded_rungs) == _CPU_COUNT

    # Requesting CPU with a nonexistent explicit BLAS must fail closed, never reuse cached CPU
    bad_blas_opts = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        blas_library=tmp_path / "missing-libopenblas.so",
        sys_root=sys_root,
    )
    # When: resuming with missing BLAS, extending to GPU, and verifying a wrong-shape CPU rung.
    with pytest.raises(BenchmarkError, match="blas_library_unavailable"):
        run_or_resume_campaign_probes(
            repo_root, state_root, bad_blas_opts, hooks=default_probe_hooks(repo_root, blas, [])
        )

    # Legitimate 2-call CPU-then-GPU split reuses CPU and acquires all 9 GPU rungs
    gpu_opts = CampaignProbeOptions(
        selected_devices=frozenset({"gpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )
    gpu_calls: list[tuple[Acquisition, Path | None]] = []
    extended = run_or_resume_campaign_probes(
        repo_root, state_root, gpu_opts, hooks=default_probe_hooks(repo_root, blas, gpu_calls)
    )
    # Then: missing BLAS and wrong-shape carried-over artifacts fail closed while splits reuse.
    assert len(gpu_calls) == _GPU_COUNT
    assert len(extended.reused_rungs) == _CPU_COUNT
    assert len(extended.succeeded_rungs) == _CPU_COUNT + _GPU_COUNT

    # Substituting a wrong-shape carried-over CPU artifact fails closed during a GPU-only pass
    def _wrong_shape_for_cpu_4096(
        target: Literal["cpu", "gpu"], report: Path, receipt: Path, _root: Path
    ) -> object:
        assert report.is_file() and receipt.is_file()
        if target == "cpu" and "cpu-fp32-4096" in report.name:
            return make_cpu_measured_rung(2048, _COPY_BYTES_INT)
        return {"verified": True}

    with pytest.raises(BenchmarkError, match="matrix shape"):
        run_or_resume_campaign_probes(
            repo_root,
            state_root,
            gpu_opts,
            hooks=CampaignProbeHooks(
                command_runner=make_fake_builder(repo_root, []),
                acquire_fn=default_probe_hooks(repo_root, blas, []).acquire_fn,
                verify_rung_fn=_wrong_shape_for_cpu_4096,
                blas_search_paths=(blas,),
                gnu_cxx_compiler=make_fake_gnu_cxx(tmp_path),
                cpu_runtime_verifier=lambda _build, _bin: None,
            ),
        )
