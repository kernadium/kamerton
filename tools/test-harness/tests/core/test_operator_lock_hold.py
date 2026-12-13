"""Fail-closed operator lock-hold persistence tests across controller restart."""

from __future__ import annotations

import errno
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.storage.queue_authority import (
    LOCK_ARMED_SCHEMA,
    LOCK_OPERATOR_HOLD_SCHEMA,
    machine_lock,
)

_HARNESS_SRC = Path(__file__).resolve().parents[2] / "src"
_LONG_REASON_LENGTH = 6000
_HOLD_MAX_BYTES = 4096


def _wait_for_file(
    path: Path, timeout_seconds: float = float(LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {path}")


def test_should_refuse_fresh_claimant_after_controller_exits_when_hold_reason_exceeds_limit(
    tmp_path: Path,
) -> None:
    # Given: a separate controller process that triggers an operator hold with a >4096 B reason
    lock_path = tmp_path / "machine.lock"
    reason_prefix = "surviving-engine-pid-list:"
    program = (
        "from pathlib import Path\n"
        "from kamerton_benchmark.jsonio import BenchmarkError\n"
        "from kamerton_benchmark.storage.queue_authority import machine_lock\n"
        f"lock = Path({str(lock_path)!r})\n"
        f"reason = {reason_prefix!r} + ('x' * {_LONG_REASON_LENGTH})\n"
        "try:\n"
        "    with machine_lock(lock):\n"
        "        raise BenchmarkError('BENCH_DESCENDANT_CLEANUP', reason)\n"
        "except BenchmarkError as err:\n"
        "    assert err.code == 'BENCH_DESCENDANT_CLEANUP'\n"
    )
    env = {**os.environ, "PYTHONPATH": str(_HARNESS_SRC)}
    completed = subprocess.run(
        [sys.executable, "-c", program],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    )
    assert completed.returncode == 0, completed.stderr

    # When: the original controller has exited and a fresh claimant opens the same lock file
    raw = lock_path.read_bytes()
    with (
        pytest.raises(BenchmarkError, match="a person is needed") as caught,
        machine_lock(lock_path),
    ):
        pytest.fail("fresh claimant must refuse a persisted operator hold")

    # Then: the on-disk hold marker stayed within 4096 bytes and refuses the fresh claimant
    assert 0 < len(raw) <= _HOLD_MAX_BYTES
    doc = json.loads(raw)
    assert doc["schema"] == LOCK_OPERATOR_HOLD_SCHEMA
    assert doc["reason"].startswith(reason_prefix) and doc["reason"].endswith("...")
    assert caught.value.code == "BENCH_MEASUREMENT_LOCK"
    assert reason_prefix in str(caught.value)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("truncated-json", id="truncated-json"),
        pytest.param("garbage-bytes", id="garbage-bytes"),
        pytest.param("oversized-marker", id="oversized-marker"),
        pytest.param("wrong-schema", id="wrong-schema"),
        pytest.param("malformed-armed", id="malformed-armed"),
        pytest.param("read-error", id="read-error"),
    ],
)
def test_should_fail_closed_when_operator_hold_marker_is_damaged_oversized_or_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    # Given: a lock file carrying a damaged, oversized, wrong-schema, or unreadable hold marker
    lock_path = tmp_path / f"{case}.lock"
    if case == "truncated-json":
        lock_path.write_bytes(b'{"schema":"kamerton.lock-operator-hold/v1","reason":"cut')
    elif case == "garbage-bytes":
        lock_path.write_bytes(b"\xff\x00corrupt-hold-state")
    elif case == "oversized-marker":
        oversized = json.dumps(
            {"schema": LOCK_OPERATOR_HOLD_SCHEMA, "reason": "r" * (_HOLD_MAX_BYTES + 256)}
        ).encode("utf-8")
        lock_path.write_bytes(oversized)
    elif case == "wrong-schema":
        lock_path.write_bytes(b'{"schema":"unexpected/v0","reason":"unknown"}')
    elif case == "malformed-armed":
        lock_path.write_bytes(
            json.dumps({"schema": LOCK_ARMED_SCHEMA, "status": "armed", "owner": "bad"}).encode(
                "utf-8"
            )
        )
    else:
        lock_path.write_bytes(b"")
    lock_path.chmod(0o600)

    if case == "read-error":

        def _failing_pread(_fd: int, _size: int, _offset: int) -> bytes:
            raise OSError(errno.EIO, "simulated lock read failure")

        monkeypatch.setattr(os, "pread", _failing_pread)

    # When: a fresh claimant attempts to claim the lock file
    with (
        pytest.raises(BenchmarkError, match="a person is needed") as caught,
        machine_lock(lock_path),
    ):
        pytest.fail("damaged or unreadable lock file must never be treated as unlocked")

    # Then: every damaged or unreadable state refuses fail-closed with operator guidance
    assert caught.value.code == "BENCH_MEASUREMENT_LOCK"
    if case == "read-error":
        assert "cannot verify operator hold state" in str(caught.value)
    else:
        assert "unreadable or damaged operator hold marker" in str(caught.value)


def _run_failing_hold_controller(
    lock_path: Path, child_pid_file: Path, syscall_name: str, err_no: int
) -> int:
    program = (
        "import os, subprocess, sys\n"
        "from pathlib import Path\n"
        "from kamerton_benchmark.jsonio import BenchmarkError\n"
        "from kamerton_benchmark.storage.queue_authority import (\n"
        "    inherited_authority_descriptors,\n"
        "    machine_lock,\n"
        "    record_armed_descendant,\n"
        ")\n"
        f"lock = Path({str(lock_path)!r})\n"
        f"pid_file = Path({str(child_pid_file)!r})\n"
        f"syscall_name = {syscall_name!r}\n"
        f"err_no = {err_no!r}\n"
        "real_syscall = getattr(os, syscall_name)\n"
        "fail_now = [False]\n"
        "def _guarded(*args):\n"
        "    if fail_now[0]:\n"
        "        raise OSError(err_no, f'simulated {syscall_name} failure')\n"
        "    return real_syscall(*args)\n"
        "setattr(os, syscall_name, _guarded)\n"
        "try:\n"
        "    with machine_lock(lock):\n"
        "        child = subprocess.Popen(\n"
        "            [sys.executable, '-c', 'import time; time.sleep(60)'],\n"
        "            stdin=subprocess.DEVNULL,\n"
        "            stdout=subprocess.DEVNULL,\n"
        "            stderr=subprocess.DEVNULL,\n"
        "            start_new_session=True,\n"
        "        )\n"
        "        pid_file.write_text(str(child.pid), encoding='ascii')\n"
        "        record_armed_descendant(inherited_authority_descriptors(), child.pid)\n"
        "        fail_now[0] = True\n"
        "        reason = f'surviving child pid {child.pid}'\n"
        "        raise BenchmarkError('BENCH_DESCENDANT_CLEANUP', reason)\n"
        "except BenchmarkError as err:\n"
        "    assert err.code == 'BENCH_DESCENDANT_CLEANUP', err.code\n"
        "    msg = str(err)\n"
        "    assert 'failed to persist operator hold marker' in msg, msg\n"
        "    assert f'simulated {syscall_name} failure' in msg, msg\n"
        "    assert 'a person is needed' in msg, msg\n"
    )
    env = {**os.environ, "PYTHONPATH": str(_HARNESS_SRC)}
    completed = subprocess.run(
        [sys.executable, "-c", program],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    )
    assert completed.returncode == 0, completed.stderr
    return int(child_pid_file.read_text(encoding="ascii").strip())


@pytest.mark.parametrize(
    ("syscall_name", "err_no"),
    [
        pytest.param("pwrite", errno.ENOSPC, id="pwrite-enospc"),
        pytest.param("fsync", errno.EIO, id="fsync-eio"),
    ],
)
def test_should_surface_persistence_failure_and_refuse_after_exit_when_hold_write_or_fsync_fails(
    tmp_path: Path, syscall_name: str, err_no: int
) -> None:
    # Given: a separate controller that arms the lock, spawns a surviving child, hits ENOSPC/EIO
    # on operator-hold write, and exits while the surviving child remains alive
    lock_path = tmp_path / f"{syscall_name}.lock"
    surviving_pid = _run_failing_hold_controller(
        lock_path, tmp_path / f"{syscall_name}.child.pid", syscall_name, err_no
    )

    # When: controller has exited (all fds closed) while surviving child still runs
    try:
        with (
            pytest.raises(BenchmarkError, match="a person is needed") as after_exit,
            machine_lock(lock_path),
        ):
            pytest.fail("fresh claimant must refuse while recorded child survives after ENOSPC/EIO")
        assert after_exit.value.code == "BENCH_MEASUREMENT_LOCK"
        if syscall_name == "pwrite":
            assert "surviving processes" in str(after_exit.value)
        else:
            assert "lock is held after surviving engine processes" in str(after_exit.value)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(surviving_pid, signal.SIGKILL)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and Path(f"/proc/{surviving_pid}").exists():
            time.sleep(0.02)

    # Then: pwrite failure kept the armed marker (clears only once child exits);
    # fsync failure already wrote the explicit operator hold (still refuses until operator clears)
    if syscall_name == "pwrite":
        with machine_lock(lock_path):
            pass
        assert lock_path.read_bytes() == b""
    else:
        with (
            pytest.raises(BenchmarkError, match="a person is needed") as still_held,
            machine_lock(lock_path),
        ):
            pytest.fail("written operator hold must still refuse even after child exits")
        assert still_held.value.code == "BENCH_MEASUREMENT_LOCK"


def _kill_armed_controller(lock_path: Path, ready_path: Path) -> None:
    program = (
        "import time\n"
        "from pathlib import Path\n"
        "from kamerton_benchmark.storage.queue_authority import machine_lock\n"
        f"with machine_lock(Path({str(lock_path)!r})):\n"
        f"    Path({str(ready_path)!r}).write_text('armed', encoding='ascii')\n"
        "    time.sleep(60)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(_HARNESS_SRC)}
    proc = subprocess.Popen(
        [sys.executable, "-c", program],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        _wait_for_file(ready_path)
        os.killpg(proc.pid, signal.SIGKILL)
    finally:
        proc.wait(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)


def test_should_clear_stale_armed_marker_when_killed_controller_tree_is_gone(
    tmp_path: Path,
) -> None:
    # Given: a separate controller process SIGKILLed cleanly with zero surviving descendants
    lock_path = tmp_path / "killed-clean.lock"
    _kill_armed_controller(lock_path, tmp_path / "armed.ready")

    # When: the stale armed marker remains on disk after SIGKILL and a fresh claimant opens it
    stale = json.loads(lock_path.read_bytes())
    assert stale["schema"] == LOCK_ARMED_SCHEMA
    with machine_lock(lock_path):
        live = json.loads(lock_path.read_bytes())
        assert live["schema"] == LOCK_ARMED_SCHEMA
        assert live["owner"]["pid"] == os.getpid()

    # Then: fresh claim succeeded and clean exit emptied the lock file
    assert lock_path.read_bytes() == b""


def test_should_fail_closed_when_procfs_cannot_verify_armed_marker_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a lock file holding a stale armed marker from a dead session-leader process
    lock_path = tmp_path / "proc-unreadable.lock"
    _kill_armed_controller(lock_path, tmp_path / "armed.ready")

    def _fail_scandir(_path: object) -> object:
        raise OSError(errno.EACCES, "simulated procfs failure")

    monkeypatch.setattr(os, "scandir", _fail_scandir)

    # When: a fresh claimant cannot scan /proc to prove absence of recorded process groups
    with (
        pytest.raises(
            BenchmarkError, match="cannot verify whether armed lock processes exited"
        ) as caught,
        machine_lock(lock_path),
    ):
        pytest.fail("unverifiable armed marker must refuse fail-closed")

    # Then: refusal reports BENCH_MEASUREMENT_LOCK and requests operator inspection
    assert caught.value.code == "BENCH_MEASUREMENT_LOCK"
    assert "a person is needed" in str(caught.value)


def test_should_refuse_to_launch_when_initial_armed_marker_cannot_be_persisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a lock filesystem where persisting the pre-launch armed marker fails with ENOSPC
    lock_path = tmp_path / "enospc-launch.lock"
    entered = False

    def _fail_pwrite(*_args: object) -> int:
        raise OSError(errno.ENOSPC, "no space left on device")

    monkeypatch.setattr(os, "pwrite", _fail_pwrite)

    # When: attempting to claim the lock before launching engine work
    with (
        pytest.raises(BenchmarkError, match="cannot persist durable lock armed marker") as caught,
        machine_lock(lock_path),
    ):
        entered = True

    # Then: lock acquisition refuses before yielding so no engine work is ever launched
    assert caught.value.code == "BENCH_MEASUREMENT_LOCK"
    assert not entered


def test_should_ignore_unrelated_non_ascii_proc_comm_when_checking_tracked_group(
    tmp_path: Path,
) -> None:
    # Given: an unrelated Linux process with non-ASCII/non-UTF-8 comm bytes alongside a tracked
    # child left behind after a controller ENOSPC hold-write failure
    lock_path = tmp_path / "non-ascii-comm.lock"
    comm_ready = tmp_path / "comm.ready"
    unrelated_program = (
        "import time\n"
        "from pathlib import Path\n"
        "Path('/proc/self/comm').write_bytes(b't\\xe9st)x')\n"
        f"Path({str(comm_ready)!r}).write_text('ready', encoding='ascii')\n"
        "time.sleep(60)\n"
    )
    unrelated = subprocess.Popen(
        [sys.executable, "-c", unrelated_program],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    surviving_pid = 0
    try:
        _wait_for_file(comm_ready)
        assert b"(t\xe9st)x)" in Path(f"/proc/{unrelated.pid}/stat").read_bytes()
        surviving_pid = _run_failing_hold_controller(
            lock_path, tmp_path / "tracked.pid", "pwrite", errno.ENOSPC
        )

        # When: the tracked child is still alive while the unrelated non-ASCII process runs
        with (
            pytest.raises(BenchmarkError, match="surviving processes") as live_refusal,
            machine_lock(lock_path),
        ):
            pytest.fail("fresh claimant must refuse while tracked child group survives")
        assert live_refusal.value.code == "BENCH_MEASUREMENT_LOCK"

        # And: once the tracked child exits while the unrelated non-ASCII process still runs
        with suppress(ProcessLookupError):
            os.killpg(surviving_pid, signal.SIGKILL)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and Path(f"/proc/{surviving_pid}").exists():
            time.sleep(0.02)

        # Then: stale armed marker recovers cleanly without UnicodeDecodeError
        with machine_lock(lock_path):
            pass
        assert lock_path.read_bytes() == b""
    finally:
        if surviving_pid > 0:
            with suppress(ProcessLookupError):
                os.killpg(surviving_pid, signal.SIGKILL)
        with suppress(ProcessLookupError):
            os.killpg(unrelated.pid, signal.SIGKILL)
        unrelated.wait(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
