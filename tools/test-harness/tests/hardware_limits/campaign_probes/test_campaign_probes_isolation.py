"""Process-isolation and GPU-memory delta arithmetic controls for campaign probes."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import pytest
from kamerton_benchmark.hardware_limits.acquisition import Acquisition
from kamerton_benchmark.hardware_limits.bounded_command import (
    _run_supervised_target,
    _SupervisionHooks,
    run_bounded_command,
)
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
    run_or_reuse_gpu_memory_probe,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.supervision.process_supervision import CLEANUP_FAILED_STATUS

from hardware_limits.campaign_probes_test_support import (
    copy_envelope_schema,
    default_probe_hooks,
    init_git_repo,
    make_cpu_measured_rung,
    make_fake_builder,
    make_fake_gnu_cxx,
    make_gpu_memory_envelope,
    stage_host_sys,
)

_ALLOC_BYTES = 3072 << 20
_COPY_BYTES_INT = int(COPY_BYTES)
_ALL_RUNGS_COUNT = len(CPU_LADDER) + len(GPU_FORMATS) * len(GPU_LADDER)
_EXPECTED_MAX_RETRIES = 2
_CANCEL_SIGTERM_EXIT = 128 + int(signal.SIGTERM)


def test_should_preserve_siblings_and_fail_closed_when_command_cleanup_runs(
    tmp_path: Path,
) -> None:
    # Given: an unrelated sibling subprocess running in its own session.
    sibling = subprocess.Popen(
        (sys.executable, "-c", "import time; time.sleep(10)"),
        start_new_session=True,
    )
    try:
        # When: running a bounded command and a supervised target whose cleanup fails.
        completed = run_bounded_command(("/bin/true",), tmp_path, timeout_seconds=5.0)
        # Then: the sibling survives normal exit while failed cleanup reports cleanup_failed.
        assert completed.returncode == 0
        assert sibling.poll() is None
    finally:
        sibling.terminate()
        sibling.wait(timeout=5.0)

    failed_cleanup = _run_supervised_target(
        ("/bin/true",),
        tmp_path,
        5.0,
        hooks=_SupervisionHooks(cleanup_fn=lambda _p, _t, _term: CLEANUP_FAILED_STATUS),
    )
    assert failed_cleanup["exit_code"] != 0
    assert failed_cleanup["outcome"] == "cleanup_failed"


def test_should_join_subtree_and_keep_sibling_when_bounded_parent_gets_sigterm(
    tmp_path: Path,
) -> None:
    # Given: a worker script running a bounded target with a grandchild and unrelated sibling.
    pids_file = tmp_path / "pids.json"
    ready_file = tmp_path / "ready"
    target_script = tmp_path / "target_child.py"
    target_script.write_text(
        "import json, os, pathlib, subprocess, sys, time\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'],\n"
        "                      start_new_session=True)\n"
        f"pathlib.Path({str(pids_file)!r}).write_text(\n"
        "    json.dumps({'child': os.getpid(), 'grandchild': gc.pid}), encoding='utf-8')\n"
        f"pathlib.Path({str(ready_file)!r}).write_text('ok', encoding='ascii')\n"
        "time.sleep(20)\n",
        encoding="utf-8",
    )
    worker_script = tmp_path / "worker_parent.py"
    worker_script.write_text(
        "import json, pathlib, subprocess, sys\n"
        "from kamerton_benchmark.hardware_limits.bounded_command import run_bounded_command\n"
        "sib = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'],\n"
        "                       start_new_session=True)\n"
        "try:\n"
        f"    res = run_bounded_command([sys.executable, {str(target_script)!r}],\n"
        f"                              pathlib.Path({str(tmp_path)!r}), timeout_seconds=15.0)\n"
        "    print(json.dumps({'rc': res.returncode, 'sib_alive': sib.poll() is None}))\n"
        "finally:\n"
        "    sib.terminate(); sib.wait(timeout=5.0)\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    src_root = str(Path(__file__).resolve().parents[3] / "src")
    env["PYTHONPATH"] = f"{src_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    # When: sending SIGTERM to the worker parent once child and grandchild are ready.
    parent_proc = subprocess.Popen(
        (sys.executable, str(worker_script)),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.is_file() and time.monotonic() < deadline:
            if parent_proc.poll() is not None:
                break
            time.sleep(0.02)
        assert ready_file.is_file(), parent_proc.communicate(timeout=5.0)
        os.kill(parent_proc.pid, signal.SIGTERM)
        out, err = parent_proc.communicate(timeout=15.0)
    finally:
        if parent_proc.poll() is None:
            parent_proc.kill()
            parent_proc.communicate(timeout=5.0)
    # Then: child and grandchild terminate cleanly while the unrelated sibling stays alive.
    assert parent_proc.returncode == 0, err
    summary = json.loads(out.strip())
    assert summary["rc"] == _CANCEL_SIGTERM_EXIT
    assert summary["sib_alive"] is True
    owned = json.loads(pids_file.read_text(encoding="utf-8"))
    for pid in (owned["child"], owned["grandchild"]):
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid), 0)


def _make_mem_envelope(before: int | None, after: int | None, delta: int) -> JsonObject:
    return make_gpu_memory_envelope(
        alloc_bytes=_ALLOC_BYTES, before=before, after=after, delta=delta
    )


def test_should_enforce_delta_arithmetic_when_verifying_gpu_memory_probe(tmp_path: Path) -> None:
    # Given: a fixture repo and memory probe envelopes covering zero-before and invalid deltas.
    repo_root = tmp_path / "repo"
    head = init_git_repo(repo_root)
    copy_envelope_schema(repo_root)
    envelope_box = [_make_mem_envelope(None, _ALLOC_BYTES, _ALLOC_BYTES)]

    def _runner(argv: Sequence[str], _cwd: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(tuple(argv), 0, json.dumps(envelope_box[0]), "")

    state_ok = repo_root / "build/state-mem-zero-before"
    # When: running and reusing a valid envelope and testing null-after and mismatched deltas.
    passed = run_or_reuse_gpu_memory_probe(
        repo_root, state_ok, frozenset({"gpu"}), command_runner=_runner
    )
    # Then: exact zero-before passes and reuses while invalid deltas fail fresh and cached.
    assert passed.status == "passed" and passed.receipt_path is not None
    reused = run_or_reuse_gpu_memory_probe(
        repo_root, state_ok, frozenset({"gpu"}), command_runner=_runner
    )
    assert reused.status == "passed" and reused.reused is True

    for label, bad_env in (
        ("null-after", _make_mem_envelope(0, None, _ALLOC_BYTES)),
        ("mismatched-zero-before", _make_mem_envelope(None, _ALLOC_BYTES + 256, _ALLOC_BYTES)),
    ):
        envelope_box[0] = bad_env
        fresh_bad = run_or_reuse_gpu_memory_probe(
            repo_root,
            repo_root / f"build/state-{label}",
            frozenset({"gpu"}),
            command_runner=_runner,
        )
        assert fresh_bad.status == "failed"
        assert fresh_bad.receipt_path is not None
        atomic_write_canonical_json(
            fresh_bad.receipt_path,
            {
                "schema": "kamerton.campaign-gpu-memory-probe/v1",
                "source_commit": head,
                "status": "passed",
                "exit_code": 0,
                "reason": None,
                "envelope": bad_env,
            },
        )
        with pytest.raises(BenchmarkError, match="failed verification"):
            run_or_reuse_gpu_memory_probe(
                repo_root,
                repo_root / f"build/state-{label}",
                frozenset({"gpu"}),
                command_runner=_runner,
            )


def _write_build_stop_driver(
    tmp_path: Path,
    repo_root: Path,
    state_root: Path,
    host: tuple[Path, Path, Path],
) -> tuple[Path, Path, Path]:
    sys_root, blas, gxx = host
    pid_file, ready_file = tmp_path / "cfg.pid", tmp_path / "cfg.ready"
    cfg_stub = tmp_path / "cfg_sleep.py"
    cfg_stub.write_text(
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='ascii')\n"
        f"pathlib.Path({str(ready_file)!r}).write_text('ready', encoding='ascii')\n"
        "time.sleep(20)\n",
        encoding="utf-8",
    )
    driver = tmp_path / "drive_build_stop.py"
    driver.write_text(
        "import json, pathlib, sys\n"
        "from kamerton_benchmark.hardware_limits.bounded_command import run_bounded_command\n"
        "from kamerton_benchmark.hardware_limits.campaign_probes import (\n"
        "    CampaignProbeHooks, CampaignProbeOptions, run_or_resume_campaign_probes)\n"
        "seen_cmds, seen_acqs = [], []\n"
        "def runner(argv, cwd):\n"
        "    seen_cmds.append(list(argv))\n"
        f"    return run_bounded_command([sys.executable, {str(cfg_stub)!r}], cwd, "
        "timeout_seconds=15.0)\n"
        "def acq(plan, _lock):\n"
        "    seen_acqs.append(plan.target)\n"
        "    return {'status': 'success', 'exit_code': 0, 'publication_eligible': False}\n"
        f"out = run_or_resume_campaign_probes(pathlib.Path({str(repo_root)!r}), "
        f"pathlib.Path({str(state_root)!r}), CampaignProbeOptions(\n"
        f"    selected_devices=frozenset({{'cpu', 'gpu'}}), "
        f"common_lock=pathlib.Path({str(tmp_path / 'common.lock')!r}), "
        f"sys_root=pathlib.Path({str(sys_root)!r})),\n"
        f"    hooks=CampaignProbeHooks(command_runner=runner, acquire_fn=acq, "
        f"blas_search_paths=(pathlib.Path({str(blas)!r}),), "
        f"gnu_cxx_compiler=pathlib.Path({str(gxx)!r}), "
        "cpu_runtime_verifier=lambda _b, _p: None))\n"
        "print(json.dumps({'stopped': out.stopped_by_operator, 'unavail': out.unavailable_devices, "
        "'builds': {k: v.status for k, v in out.builds.items()}, "
        "'cmds': seen_cmds, 'acqs': seen_acqs}))\n",
        encoding="utf-8",
    )
    return driver, pid_file, ready_file


def test_should_stop_two_device_pass_and_resume_when_sigterm_hits_cpu_build(
    tmp_path: Path,
) -> None:
    # Given: a two-device probe driver paused inside its CPU build configuration step.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    gxx = make_fake_gnu_cxx(tmp_path)
    state_root = repo_root / "build/state-build-sigterm"
    driver, pid_file, ready_file = _write_build_stop_driver(
        tmp_path, repo_root, state_root, (sys_root, blas, gxx)
    )
    env = dict(os.environ)
    src_root = str(Path(__file__).resolve().parents[3] / "src")
    env["PYTHONPATH"] = f"{src_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    # When: sending SIGTERM during the CPU build and later resuming the two-device campaign.
    proc = subprocess.Popen(
        (sys.executable, str(driver)),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.is_file() and time.monotonic() < deadline and proc.poll() is None:
            time.sleep(0.02)
        assert ready_file.is_file(), proc.communicate(timeout=5.0)
        os.kill(proc.pid, signal.SIGTERM)
        out, err = proc.communicate(timeout=15.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=5.0)
    # Then: both device builds halt without acquisitions and resume runs every rung cleanly.
    assert proc.returncode == 0, err
    summary = json.loads(out.strip())
    assert summary["stopped"] is True
    assert summary["unavail"] == {}
    assert summary["builds"] == {"cpu": "interrupted", "gpu": "interrupted"}
    assert len(summary["cmds"]) == 1 and summary["acqs"] == []
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text(encoding="ascii").strip()), 0)

    resumed_calls: list[tuple[Acquisition, Path | None]] = []
    resumed = run_or_resume_campaign_probes(
        repo_root,
        state_root,
        CampaignProbeOptions(
            selected_devices=frozenset({"cpu", "gpu"}),
            common_lock=tmp_path / "common.lock",
            sys_root=sys_root,
        ),
        hooks=default_probe_hooks(repo_root, blas, resumed_calls),
    )
    assert resumed.stopped_by_operator is False
    assert resumed.unavailable_devices == {}
    assert len(resumed_calls) == _ALL_RUNGS_COUNT
    assert len(resumed.succeeded_rungs) == _ALL_RUNGS_COUNT


def _stage_running_rung(
    state_path: Path,
    rung_id: str,
    receipt_doc: JsonObject,
    *,
    retry_meta: tuple[int, int, bool] = (1, 0, False),
    write_report: bool = False,
) -> Path:
    workspace = state_path.parent
    tag = rung_id.removeprefix("cpu-")
    report_path = workspace / f"reports/probe-{rung_id}-staged.json"
    receipt_path = workspace / f"receipts/probe-{rung_id}-staged.json"
    if write_report:
        report_path.write_text(json.dumps({"rung_id": rung_id}), encoding="utf-8")
    write_receipt_once(receipt_path, receipt_doc)
    state_doc = json.loads(state_path.read_text(encoding="utf-8"))
    attempts, retry_count, active_is_retry = retry_meta
    state_doc["rungs"][rung_id] = {
        "rung_id": rung_id,
        "device": "CPU",
        "target": "cpu",
        "tag": tag,
        "status": "running",
        "attempts": attempts,
        "retry_count": retry_count,
        "active_is_retry": active_is_retry,
        "active_report_path": str(report_path),
        "active_receipt_path": str(receipt_path),
    }
    atomic_write_canonical_json(state_path, state_doc)
    return receipt_path


def test_should_preserve_retry_slot_when_crash_leaves_empty_receipt(tmp_path: Path) -> None:
    # Given: a running retry rung staged with an empty receipt file on disk.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    state_root = repo_root / "build/state-empty-receipt"
    options = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )
    first = run_or_resume_campaign_probes(
        repo_root, state_root, options, hooks=default_probe_hooks(repo_root, blas, [])
    )
    _stage_running_rung(first.state_path, "cpu-fp32-1024", {}, retry_meta=(3, 1, True))

    retry_calls: list[tuple[Acquisition, Path | None]] = []
    # When: invoking retry_failed_probes to recover the interrupted rung.
    resumed = retry_failed_probes(
        repo_root, state_root, options, hooks=default_probe_hooks(repo_root, blas, retry_calls)
    )
    # Then: the rung recovers as interrupted without spending an extra retry slot and succeeds.
    assert resumed.adopted_rungs == ()
    assert resumed.interrupted_recovered_rungs == ("cpu-fp32-1024",)
    assert len(retry_calls) == 1
    assert resumed.failed_rungs == ()
    rec = json.loads(resumed.state_path.read_text(encoding="utf-8"))["rungs"]["cpu-fp32-1024"]
    assert rec["status"] == "succeeded" and rec["retry_count"] == _EXPECTED_MAX_RETRIES


def test_should_fail_closed_or_preserve_exit_zero_when_recovering_crash_receipts(
    tmp_path: Path,
) -> None:
    # Given: crash-recovery states for an invalid success receipt and a postflight rejection.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    options = CampaignProbeOptions(
        selected_devices=frozenset({"cpu"}),
        common_lock=tmp_path / "common.lock",
        sys_root=sys_root,
    )

    # (a) Active success receipt failing verify_rung_evidence fails closed (never reason='success')
    state_bad = repo_root / "build/state-bad-success"
    first_bad = run_or_resume_campaign_probes(
        repo_root, state_bad, options, hooks=default_probe_hooks(repo_root, blas, [])
    )
    _stage_running_rung(
        first_bad.state_path,
        "cpu-fp32-4096",
        {"status": "success", "exit_code": 0, "publication_eligible": False},
        write_report=True,
    )

    def _wrong_shape_verify(
        _target: Literal["cpu", "gpu"], report: Path, receipt: Path, _root: Path
    ) -> object:
        assert report.is_file() and receipt.is_file()
        if "cpu-fp32-4096-staged" in report.name:
            return make_cpu_measured_rung(2048, _COPY_BYTES_INT)
        return {"verified": True}

    # When: resuming against the wrong-shape success receipt and the exit-0 postflight failure.
    with pytest.raises(BenchmarkError, match="matrix shape"):
        run_or_resume_campaign_probes(
            repo_root,
            state_bad,
            options,
            hooks=CampaignProbeHooks(
                command_runner=make_fake_builder(repo_root, []),
                acquire_fn=default_probe_hooks(repo_root, blas, []).acquire_fn,
                verify_rung_fn=_wrong_shape_verify,
                blas_search_paths=(blas,),
                gnu_cxx_compiler=make_fake_gnu_cxx(tmp_path),
                cpu_runtime_verifier=lambda _b, _p: None,
            ),
        )

    # (b) Valid postflight rejection after native exit 0 preserves exit_code=0 and exact reason
    state_post = repo_root / "build/state-postflight-fail"
    first_post = run_or_resume_campaign_probes(
        repo_root, state_post, options, hooks=default_probe_hooks(repo_root, blas, [])
    )
    _stage_running_rung(
        first_post.state_path,
        "cpu-fp32-1024",
        {
            "status": "failed",
            "exit_code": 0,
            "outcome": "completed",
            "guard_failure": None,
            "admission_failure": "postflight power policy drifted",
            "publication_eligible": False,
        },
    )
    post_calls: list[tuple[Acquisition, Path | None]] = []
    post_res = run_or_resume_campaign_probes(
        repo_root, state_post, options, hooks=default_probe_hooks(repo_root, blas, post_calls)
    )
    # Then: invalid success fails closed and postflight rejection preserves exit_code=0.
    assert post_calls == [] and post_res.adopted_rungs == ("cpu-fp32-1024",)
    rec = json.loads(post_res.state_path.read_text(encoding="utf-8"))["rungs"]["cpu-fp32-1024"]
    assert rec["status"] == "failed"
    assert rec["exit_code"] == 0
    assert rec["reason"] == "admission_failure: postflight power policy drifted"
