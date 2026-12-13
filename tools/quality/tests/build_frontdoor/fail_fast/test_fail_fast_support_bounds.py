"""Bounded-wait and closed-PATH contracts for fail-fast process-tree test helpers."""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import pytest
from kamerton_quality import execution_cancellation, execution_resources

from tools.quality.tests.build_frontdoor.fail_fast.fail_fast_test_support import (
    EXPECTED_TREE_PIDS,
    WAIT_TIMEOUT_EXIT,
    cleanup_pids,
    run_bounded,
    running,
    slow_tree_command,
    wait_then_fail_command,
)
from tools.quality.tests.build_frontdoor.gpu_authority_support import PATIENCE_SECONDS, wait_until

pytestmark = pytest.mark.timing

_SHORT_WAIT_SECONDS = 0.2
_SHORT_BOUND_SECONDS = 0.2
_PROMPT_LIMIT_SECONDS = 5.0
_EXPECTED_EXIT = 7


def test_should_publish_all_tree_pids_when_child_path_is_empty(tmp_path: Path) -> None:
    # Given: An empty PATH directory matching closed coverage child execution.
    empty_path = tmp_path / "empty-path"
    empty_path.mkdir()
    pid_file = tmp_path / "tree-pids"
    escaped_file = tmp_path / "tree-escaped"
    slow_cmd = slow_tree_command(pid_file, escaped_file, max_wait_seconds=5.0, hold_seconds=30)
    fail_cmd = wait_then_fail_command(pid_file, exit_code=_EXPECTED_EXIT, max_wait_seconds=5.0)
    cancel = execution_cancellation.RunCancellation()
    slow_exit: list[int] = []

    def run_slow() -> None:
        with execution_cancellation.using_cancellation(cancel):
            slow_exit.append(
                execution_resources.run_forwarded(
                    slow_cmd,
                    cwd=tmp_path,
                    env={"PATH": str(empty_path)},
                )
            )

    # When: The slow tree and wait-then-fail helper both run with an empty PATH.
    worker = threading.Thread(target=run_slow, daemon=True)
    worker.start()
    try:
        wait_until(lambda: pid_file.exists() and pid_file.stat().st_size > 0)
        wait_result = subprocess.run(
            fail_cmd,
            cwd=tmp_path,
            env={"PATH": str(empty_path)},
            capture_output=True,
            text=True,
            check=False,
            shell=False,
            timeout=PATIENCE_SECONDS,
        )
        pids = [int(word) for word in pid_file.read_text(encoding="ascii").split()]
        cancel.trigger()
        worker.join(timeout=PATIENCE_SECONDS)
        # Then: All 3 PIDs were published without PATH lookups, wait exited 7, and teardown reaped.
        assert wait_result.returncode == _EXPECTED_EXIT, wait_result.stderr
        assert wait_result.stderr == ""
        assert len(pids) == EXPECTED_TREE_PIDS
        assert not worker.is_alive()
        assert slow_exit and slow_exit[0] != 0
        assert all(not running(pid) for pid in pids)
    finally:
        cancel.trigger()
        worker.join(timeout=PATIENCE_SECONDS)
        cleanup_pids(pid_file, escaped_file)


def test_should_exit_with_timeout_when_waited_pid_file_never_appears(tmp_path: Path) -> None:
    # Given: A wait-then-fail child watching a pid file that is never created, under an empty PATH.
    empty_path = tmp_path / "empty-path"
    empty_path.mkdir()
    missing_pid_file = tmp_path / "never-created-pids"
    cmd = wait_then_fail_command(
        missing_pid_file, exit_code=7, max_wait_seconds=_SHORT_WAIT_SECONDS
    )
    # When: The child executes without its sibling ever publishing the pid file.
    began = time.monotonic()
    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        env={"PATH": str(empty_path)},
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=_PROMPT_LIMIT_SECONDS,
    )
    # Then: The child exits promptly with WAIT_TIMEOUT_EXIT instead of hanging forever.
    assert result.returncode == WAIT_TIMEOUT_EXIT, result.stderr
    assert time.monotonic() - began < _PROMPT_LIMIT_SECONDS


def test_should_abort_and_raise_timeout_when_bounded_test_call_stalls() -> None:
    # Given: A stalled action and a timeout hook that unblocks it.
    unblocked = threading.Event()
    called: list[bool] = []

    def on_timeout() -> None:
        called.append(True)
        unblocked.set()

    def stalled() -> int:
        unblocked.wait(timeout=_PROMPT_LIMIT_SECONDS)
        return 0

    # When: run_bounded enforces a short wall-clock bound.
    began = time.monotonic()
    with pytest.raises(TimeoutError, match="exceeded"):
        run_bounded(stalled, timeout_seconds=_SHORT_BOUND_SECONDS, on_timeout=on_timeout)
    # Then: TimeoutError fires promptly and invokes the teardown callback.
    assert called == [True]
    assert time.monotonic() - began < _PROMPT_LIMIT_SECONDS
