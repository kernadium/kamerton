"""Acceptance tests for operator-stop cancellation while waiting on an exclusive GPU lock."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease, scoped_gpu_lease_stop

from hardware_limits.campaign_probes_test_support import init_git_repo, stage_host_sys

_WAIT_TIMEOUT_SECONDS = 10.0
_POLL_STEP_SECONDS = 0.02

_LOCK_HOLDER_SCRIPT = """
import fcntl, os, sys
from pathlib import Path

lock_path = Path(sys.argv[1])
fd = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.stdout.write("LOCKED\\n")
    sys.stdout.flush()
    sys.stdin.read()
finally:
    os.close(fd)
"""

_SUBPROCESS_DRIVER = """
import json
import sys
from pathlib import Path
from hardware_limits.campaign_probes_test_support import make_fake_builder, noop_verify
from kamerton_benchmark.hardware_limits import acquisition as acq_mod
from kamerton_benchmark.hardware_limits.campaign_probe_setup import CampaignProbeOptions
from kamerton_benchmark.hardware_limits.campaign_probes import (
    CampaignProbeHooks,
    run_or_resume_campaign_probes,
)
from kamerton_benchmark.machine.exclusive_gpu import require_exclusive_gpu_access

repo_root = Path(sys.argv[1])
state_root = Path(sys.argv[2])
common_lock = Path(sys.argv[3])
gpu_lock = Path(sys.argv[4])
sys_root = Path(sys.argv[5])
blas = Path(sys.argv[6])
invoke_log = Path(sys.argv[7])
result_file = Path(sys.argv[8])


class _FakePolicyWatch:
    def __init__(self, _pci_bus_id: str | None) -> None:
        self.before = {"status": "stub"}

    def poll(self) -> None:
        return None

    def finish(self) -> tuple[dict[str, object], dict[str, object]]:
        return {"status": "stub"}, {}


def _fake_resource_guard(plan: acq_mod.Acquisition, *, launching: bool) -> None:
    if launching and plan.target == "gpu":
        require_exclusive_gpu_access("test-gpu-lock-stop-guard")


def _fake_invoke(
    plan: acq_mod.Acquisition,
    command: tuple[str, ...],
    _env: dict[str, str],
    _policies: object,
    stopped: object,
) -> dict[str, object]:
    is_stopped = bool(stopped()) if callable(stopped) else False
    entry = {"report": plan.report.name, "stopped": is_stopped, "argv0": command[0]}
    with invoke_log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\\n")
    plan.report.write_text(json.dumps({"stub": True}) + "\\n", encoding="utf-8")
    return {
        "status": "success",
        "exit_code": 0,
        "outcome": "completed",
        "cleanup": "clean_descendants",
        "guard_failure": None,
        "stdout": "",
        "stderr": "",
    }


def _fake_admit(
    _plan: acq_mod.Acquisition,
    _policies: object,
    _env: dict[str, str],
    _stopped: object,
) -> tuple[dict[str, object], dict[str, object]]:
    return {"source_commit": "0" * 40}, {"admitted": True}


acq_mod.PowerPolicyWatch = _FakePolicyWatch
acq_mod.resource_guard = _fake_resource_guard
acq_mod._invoke = _fake_invoke
acq_mod._admit_completed_probe = _fake_admit

outcome = run_or_resume_campaign_probes(
    repo_root,
    state_root,
    CampaignProbeOptions(
        selected_devices=frozenset({"gpu"}),
        common_lock=common_lock,
        gpu_lock=gpu_lock,
        sys_root=sys_root,
    ),
    hooks=CampaignProbeHooks(
        command_runner=make_fake_builder(repo_root, []),
        acquire_fn=None,
        verify_rung_fn=noop_verify,
        blas_search_paths=(blas,),
    ),
)
result_file.write_text(
    json.dumps(
        {
            "stopped_by_operator": outcome.stopped_by_operator,
            "failed_rungs": list(outcome.failed_rungs),
            "interrupted_rungs": list(outcome.interrupted_rungs),
            "succeeded_rungs": list(outcome.succeeded_rungs),
            "state_path": str(outcome.state_path),
        }
    ),
    encoding="utf-8",
)
"""


@contextmanager
def _sibling_lock_holder(lock_path: Path) -> Iterator[subprocess.Popen[str]]:
    holder = subprocess.Popen(
        [sys.executable, "-c", _LOCK_HOLDER_SCRIPT, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        ready = holder.stdout.readline().strip()
        assert ready == "LOCKED", (
            f"lock holder failed: {holder.stderr.read() if holder.stderr else ''}"
        )
        yield holder
    finally:
        if holder.stdin is not None and not holder.stdin.closed:
            holder.stdin.close()
        if holder.poll() is None:
            try:
                holder.wait(timeout=_WAIT_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                holder.kill()
                holder.wait()
        if holder.stdout is not None:
            holder.stdout.close()
        if holder.stderr is not None:
            holder.stderr.close()


def _wait_for_waiter_marker(
    priority_dir: Path, watched: subprocess.Popen[str] | None = None
) -> list[Path]:
    deadline = time.monotonic() + _WAIT_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        markers = list(priority_dir.glob("exclusive-*.json"))
        if markers:
            return markers
        if watched is not None and watched.poll() is not None:
            out, err = watched.communicate(timeout=1.0)
            raise AssertionError(
                f"driver exited early ({watched.returncode}): stdout={out!r} stderr={err!r}"
            )
        time.sleep(_POLL_STEP_SECONDS)
    raise AssertionError(f"timed out waiting for GPU drain marker in {priority_dir}")


def _spawn_probe_driver(
    paths: tuple[Path, Path, Path, Path, Path, Path, Path, Path],
) -> subprocess.Popen[str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("KAMERTON_GPU_")}
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    return subprocess.Popen(
        [sys.executable, "-c", _SUBPROCESS_DRIVER, *(str(item) for item in paths)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _close_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.kill()
        proc.wait()
    if proc.stdout is not None and not proc.stdout.closed:
        proc.stdout.close()
    if proc.stderr is not None and not proc.stderr.closed:
        proc.stderr.close()


def _assert_stopped_before_release(priority_dir: Path, invoke_log: Path, result_stop: Path) -> None:
    assert list(priority_dir.glob("exclusive-*.json")) == []
    assert not invoke_log.exists()
    stopped_result = cast(JsonObject, json.loads(result_stop.read_text(encoding="utf-8")))
    assert stopped_result["stopped_by_operator"] is True
    assert stopped_result["failed_rungs"] == []
    assert stopped_result["interrupted_rungs"] == ["gpu-fp32-2048"]
    state_doc = json.loads(Path(str(stopped_result["state_path"])).read_text(encoding="utf-8"))
    first_rung = state_doc["rungs"]["gpu-fp32-2048"]
    assert first_rung["status"] == "interrupted"
    assert first_rung["retry_count"] == 0
    assert first_rung["pending_is_retry"] is False


def test_should_stop_before_lock_release_and_resume_once_when_sigterm_hits_gpu_wait(
    tmp_path: Path,
) -> None:
    # Given: a fixture repo, GPU lock file, and probe driver waiting on a sibling lock holder.
    repo_root = tmp_path / "repo"
    init_git_repo(repo_root)
    sys_root, blas = stage_host_sys(tmp_path)
    state_root = repo_root / "build/state-gpu-lock-stop"
    common_lock = tmp_path / "common.lock"
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.write_text("", encoding="ascii")
    priority_dir = gpu_lock.parent / "gpu-priority"
    invoke_log = tmp_path / "invocations.jsonl"
    result_stop = tmp_path / "result-stop.json"
    result_resume = tmp_path / "result-resume.json"

    # When: sending SIGTERM while waiting for the held GPU lock and resuming after release.
    with _sibling_lock_holder(gpu_lock) as holder:
        proc = _spawn_probe_driver(
            (repo_root, state_root, common_lock, gpu_lock, sys_root, blas, invoke_log, result_stop)
        )
        try:
            _wait_for_waiter_marker(priority_dir, watched=proc)
            proc.send_signal(signal.SIGTERM)
            # Process MUST return cleanly WHILE the separate sibling holder still owns the lock!
            stdout, stderr = proc.communicate(timeout=_WAIT_TIMEOUT_SECONDS)
            # Then: driver exits before lock release and completes the rung once on resume.
            assert holder.poll() is None
            assert proc.returncode == 0, f"stdout={stdout!r}\nstderr={stderr!r}"
        finally:
            _close_proc(proc)
        _assert_stopped_before_release(priority_dir, invoke_log, result_stop)

    # Releasing the holder and resuming runs the pending rung once cleanly.
    resumed = _spawn_probe_driver(
        (repo_root, state_root, common_lock, gpu_lock, sys_root, blas, invoke_log, result_resume)
    )
    try:
        out2, err2 = resumed.communicate(timeout=_WAIT_TIMEOUT_SECONDS)
        assert resumed.returncode == 0, f"stdout={out2!r}\nstderr={err2!r}"
    finally:
        _close_proc(resumed)
    resumed_result = cast(JsonObject, json.loads(result_resume.read_text(encoding="utf-8")))
    assert resumed_result["stopped_by_operator"] is False
    assert resumed_result["failed_rungs"] == []
    assert "gpu-fp32-2048" in cast(list[str], resumed_result["succeeded_rungs"])

    invocations = [json.loads(line) for line in invoke_log.read_text(encoding="utf-8").splitlines()]
    fp32_2048_calls = [item for item in invocations if "gpu-fp32-2048" in str(item["report"])]
    assert len(fp32_2048_calls) == 1
    assert fp32_2048_calls[0]["stopped"] is False
    resumed_state = json.loads(Path(str(resumed_result["state_path"])).read_text(encoding="utf-8"))
    assert resumed_state["rungs"]["gpu-fp32-2048"]["status"] == "succeeded"
    assert resumed_state["rungs"]["gpu-fp32-2048"]["retry_count"] == 0


def test_should_cancel_gpu_lease_wait_when_stop_is_pre_latched_or_triggered(tmp_path: Path) -> None:
    # Given: an exclusive GPU lock path and clean GPU environment variables.
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.write_text("", encoding="ascii")
    priority_dir = gpu_lock.parent / "gpu-priority"
    clean_env = {
        key: value for key, value in os.environ.items() if not key.startswith("KAMERTON_GPU_")
    }

    # When: entering exclusive_gpu_lease with a pre-latched stop and with a mid-wait stop.
    with (
        scoped_gpu_lease_stop(lambda: True),
        pytest.raises(BenchmarkError) as pre_err,
        exclusive_gpu_lease("pre-stopped-test", lock_path=gpu_lock, environ=clean_env),
    ):
        pass
    # Then: both waits fail closed with BENCH_CANCELLED and clear priority waiter markers.
    assert pre_err.value.code == "BENCH_CANCELLED"
    assert not priority_dir.exists() or list(priority_dir.glob("exclusive-*.json")) == []

    stop_flag = [False]
    with _sibling_lock_holder(gpu_lock):

        def _trigger_after_marker() -> None:
            _wait_for_waiter_marker(priority_dir)
            stop_flag[0] = True

        worker = threading.Thread(target=_trigger_after_marker, daemon=True)
        worker.start()
        with (
            scoped_gpu_lease_stop(lambda: stop_flag[0]),
            pytest.raises(BenchmarkError) as mid_err,
            exclusive_gpu_lease(
                "mid-wait-stop-test", lock_path=gpu_lock, environ=clean_env, poll_seconds=1.0
            ),
        ):
            pass
        worker.join(timeout=_WAIT_TIMEOUT_SECONDS)
        assert mid_err.value.code == "BENCH_CANCELLED"
        assert list(priority_dir.glob("exclusive-*.json")) == []
