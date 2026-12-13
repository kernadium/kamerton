"""The authority holds until every process of the command has stopped, and the lock file stays one.

Dummy commands start helpers (in the same group, in their own session) and report their pids; the
tests check that none is left when the authority is released, on every way a command can end.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import cast

import pytest
from kamerton_build import cli, execution, generate, gpu_authority, gpu_queue, native_rows
from kamerton_build.gpu_authority import DECLARED, GpuAuthority, Job, Lease
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import execution_cancellation, execution_resources

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT
from tools.quality.tests.build_frontdoor.gpu_authority_support import (
    PATIENCE_SECONDS,
    POLL_SECONDS,
    held_by_other,
    is_free,
    shared_lock,
    wait_until,
)
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

pytestmark = pytest.mark.timing

SHORT_LIMIT = 30
INTERRUPT_EXIT = 128 + signal.SIGTERM
EXIT_BASE = 128


def _running(pid: int) -> bool:
    """Whether a process exists and is not a zombie that only waits to be reaped."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return text[text.rfind(")") + 2 :].split()[0] not in {"Z", "X"}


def _record(events: list[int]) -> Callable[[Lease | None], int]:
    def command(_lease: Lease | None) -> int:
        events.append(1)
        return 0

    return command


def _pids(pid_file: Path, count: int) -> list[int]:
    wait_until(lambda: pid_file.exists() and len(pid_file.read_text().split()) >= count)
    return [int(word) for word in pid_file.read_text().split()]


def _launch(tmp_path: Path, script: str, limit: float) -> Callable[[Lease | None], int]:
    shell = str(fixture_executable("sh"))

    def launch(lease: Lease | None) -> int:
        assert lease is not None
        route = execution_resources.StreamRoute(
            time_limit_seconds=limit, inherited_descriptors=(lease.descriptor,)
        )
        env = {"PATH": os.environ["PATH"], "PIDS": str(tmp_path / "pids")}
        return execution_resources.run_forwarded(
            [shell, "-c", script], cwd=tmp_path, env=env, route=route
        )

    return launch


def _leave_helpers() -> str:
    """A helper in the command's own group, and one in a session of its own."""
    sleep = fixture_executable("sleep")
    setsid = fixture_executable("setsid")
    shell = fixture_executable("sh")
    return (
        f'{sleep} 300 > /dev/null 2>&1 & echo $! >> "$PIDS"; '
        f"{setsid} {shell} -c 'echo $$ >> \"$PIDS\"; exec {sleep} 300' > /dev/null 2>&1 & "
        f"{sleep} 0.5"
    )


def test_should_stop_helpers_the_command_leaves_behind_when_it_ends_normally(
    tmp_path: Path,
) -> None:
    # Given: a command that ends at once, leaving a same-group helper and an escaped one running.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, time_limit_seconds=SHORT_LIMIT, poll_seconds=POLL_SECONDS)
    # When: it runs under the authority.
    code = authority.run(
        Job(DECLARED, "row:test:0", "dummy"), _launch(tmp_path, _leave_helpers(), SHORT_LIMIT)
    )
    # Then: it reports its own status and neither helper is running once the lock is released.
    helpers = _pids(tmp_path / "pids", 2)
    assert code == 0
    assert not any(_running(pid) for pid in helpers)
    assert is_free(lock)


def test_should_stop_helpers_in_their_own_session_when_the_time_limit_passes(
    tmp_path: Path,
) -> None:
    # Given: a hung command with a same-group helper and an escaped one, and a one-second limit.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, time_limit_seconds=1, poll_seconds=POLL_SECONDS)
    hung = f"{_leave_helpers()}; {fixture_executable('sleep')} 300"
    # When: it runs.
    code = authority.run(Job(DECLARED, "row:test:0", "dummy"), _launch(tmp_path, hung, 1))
    # Then: it was ended with the limit's status and nothing it started is left.
    assert code == execution_resources.TIME_LIMIT_EXIT
    assert not any(_running(pid) for pid in _pids(tmp_path / "pids", 2))
    assert is_free(lock)


def test_should_end_the_command_and_its_helpers_when_the_front_door_is_told_to_stop(
    tmp_path: Path,
) -> None:
    # Given: a running command with an escaped helper, started from a worker thread.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, time_limit_seconds=SHORT_LIMIT, poll_seconds=POLL_SECONDS)
    hung = f"{_leave_helpers()}; {fixture_executable('sleep')} 300"
    outcome: list[int] = []
    worker = threading.Thread(
        target=lambda: outcome.append(
            authority.run(
                Job(DECLARED, "row:test:0", "dummy"), _launch(tmp_path, hung, SHORT_LIMIT)
            )
        )
    )
    worker.start()
    helpers = _pids(tmp_path / "pids", 2)
    # When: the front door's interrupt handling ends the running commands.
    execution_resources.end_supervised_commands()
    worker.join(timeout=PATIENCE_SECONDS)
    # Then: the command ended with the stop status, no helper is left and the lock is free.
    assert outcome == [INTERRUPT_EXIT]
    assert not any(_running(pid) for pid in helpers)
    assert is_free(lock)


def test_should_stop_waiting_jobs_and_end_commands_when_the_front_door_receives_a_signal(
    tmp_path: Path,
) -> None:
    # Given: the interrupt handling installed, and the previous handler remembered.
    previous = signal.getsignal(signal.SIGTERM)
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, poll_seconds=POLL_SECONDS)
    # When: a termination request arrives while a job waits for the authority.
    with held_by_other(lock), native_rows.ending_commands_on_interrupt(True):
        waiter_error: list[BaseException] = []

        def wait_for_lock() -> None:
            try:
                authority.run(Job(DECLARED, "row:test:0", "dummy"), lambda _lease: 0)
            except BuildError as error:
                waiter_error.append(error)

        waiter = threading.Thread(target=wait_for_lock)
        waiter.start()
        wait_until(lambda: len(gpu_queue.GpuQueue(lock).status()["waiting"]) == 1)
        with pytest.raises(SystemExit) as stopped:
            signal.raise_signal(signal.SIGTERM)
        waiter.join(timeout=PATIENCE_SECONDS)
    # Then: the front door exits with the signal status, the waiter gave up, and the handler is
    # restored.
    assert stopped.value.code == INTERRUPT_EXIT
    assert waiter_error and "Interrupted" in str(waiter_error[0])
    assert signal.getsignal(signal.SIGTERM) is previous
    gpu_authority.INTERRUPTED.clear()


def test_should_refuse_the_job_when_the_lock_file_was_removed(tmp_path: Path) -> None:
    # Given: a job holding the authority and the lock file removed meanwhile.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, poll_seconds=POLL_SECONDS)
    with held_by_other(lock):
        lock.unlink()
        # When: the behavior under test runs.
        # Then: the next job is refused with the way to create the file, and nothing is
        # created for it to lock.
        with pytest.raises(BuildError, match="does not exist"):
            authority.run(Job(DECLARED, "row:test:0", "dummy"), lambda _lease: 0)
        assert not lock.exists()


def test_should_not_run_beside_a_holder_when_the_lock_file_was_replaced(tmp_path: Path) -> None:
    # Given: a job that holds the authority on the lock file, which is then replaced by a new one.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, poll_seconds=POLL_SECONDS)
    inside, release = threading.Event(), threading.Event()
    ran: list[int] = []

    def hold(_lease: Lease | None) -> int:
        inside.set()
        assert release.wait(PATIENCE_SECONDS)
        return 0

    holder = threading.Thread(target=lambda: authority.run(Job(DECLARED, "holder", "dummy"), hold))
    holder.start()
    assert inside.wait(PATIENCE_SECONDS)
    lock.unlink()
    shared_lock(tmp_path)
    # When: another job asks for the authority on the new file.
    # Then: it is refused rather than run beside the holder.
    with pytest.raises(BuildError, match="replaced"):
        authority.run(Job(DECLARED, "second", "dummy"), _record(ran))
    release.set()
    holder.join(timeout=PATIENCE_SECONDS)
    assert ran == []


def test_should_try_the_new_file_when_the_lock_file_is_replaced_while_a_job_waits(
    tmp_path: Path,
) -> None:
    # Given: a job waiting on a lock file that is replaced while another job holds the old one.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, poll_seconds=POLL_SECONDS)
    ran: list[int] = []
    with held_by_other(lock):
        waiter = threading.Thread(
            target=lambda: authority.run(Job(DECLARED, "waiter", "dummy"), _record(ran))
        )
        waiter.start()
        wait_until(lambda: len(gpu_queue.GpuQueue(lock).status()["waiting"]) == 1)
        lock.unlink()
        shared_lock(tmp_path)
    # When: the old holder lets go and the waiter locks the removed file.
    waiter.join(timeout=PATIENCE_SECONDS)
    # Then: it noticed the file was replaced and ran on the file the path names now.
    assert ran == [1]


def _check_script(lock: Path) -> str:
    return (
        "from pathlib import Path; from kamerton_build.gpu_authority import "
        f"refuse_inherited_holder; refuse_inherited_holder(Path({str(lock)!r}))"
    )


def test_should_refuse_when_a_flock_wrapper_closed_the_descriptor_for_its_command(
    tmp_path: Path,
) -> None:
    # Given: `flock -o`, which holds the lock in the wrapper and closes it for the command.
    lock = shared_lock(tmp_path)
    flock = str(fixture_executable("flock"))
    # When: the check runs as the wrapped command.
    result = subprocess.run(
        [flock, "-o", str(lock), sys.executable, "-c", _check_script(lock)],
        cwd=ROOT,
        env=os.environ,
        capture_output=True,
        text=True,
        check=False,
        timeout=PATIENCE_SECONDS,
    )
    # Then: the ancestor holding the lock is found and named.
    assert result.returncode != 0 and "ancestor process" in result.stderr


def test_should_refuse_when_a_driver_that_holds_the_lock_starts_the_command_without_it(
    tmp_path: Path,
) -> None:
    # Given: a driver program that holds the lock and starts the check with descriptors closed.
    lock = shared_lock(tmp_path)
    driver = (
        "import fcntl, os, subprocess, sys\n"
        f"descriptor = os.open({str(lock)!r}, os.O_RDWR)\n"
        "fcntl.flock(descriptor, fcntl.LOCK_EX)\n"
        f"check = {_check_script(lock)!r}\n"
        "raise SystemExit(subprocess.run([sys.executable, '-c', check]).returncode)\n"
    )
    # When: it runs.
    result = subprocess.run(
        [sys.executable, "-c", driver],
        cwd=ROOT,
        env=os.environ,
        capture_output=True,
        text=True,
        check=False,
        timeout=PATIENCE_SECONDS,
    )
    # Then: the check refuses instead of waiting for its own driver.
    assert result.returncode != 0 and "ancestor process" in result.stderr


def test_should_delegate_per_command_authority_to_integrated_check_when_the_switch_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the switch, and an integrated verification that records whether the lock is free.
    lock = shared_lock(tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    seen: list[tuple[list[str], bool, bool]] = []

    def fake_verification(_root: Path, argv: list[str], *, supervised: bool = False) -> int:
        seen.append((argv, is_free(lock), supervised))
        return 0

    monkeypatch.setattr(execution, "run_verification", fake_verification)
    monkeypatch.setattr(execution, "validate_registered", lambda *_args: None)
    monkeypatch.setattr(generate, "verify", lambda *_args: None)
    monkeypatch.setattr(execution, "selected_quality_host", lambda _root: True)
    monkeypatch.setattr(execution, "_quality_ready", lambda _root: None)
    monkeypatch.setattr(execution, "require_tools", lambda *_args: {})
    argv = [
        "check",
        "--changed",
        "--comparison-ref",
        "main",
        "--development-output",
        str(tmp_path),
        "--gpu-time-limit",
        "42",
        "--gpu-priority",
        "3",
    ]
    arguments = cli.parser().parse_args(argv)
    registry = cast(Registry, SimpleRegistry(ROOT))
    # When: post-reentry front-door dispatch invokes the integrated check.
    monkeypatch.setattr(
        "kamerton_quality.gate_registry.require_comparison_ref", lambda value: value
    )
    cli._dispatch_registered(arguments, registry, argv, ())
    # Then: the outer verifier runs supervised without holding the lock across the whole run,
    # and forwards GPU options so verify-languages acquires the lock per GPU command.
    argv, lock_was_free, supervised = seen[0]
    assert lock_was_free and supervised and is_free(lock)
    assert "--gpu-time-limit" in argv and argv[argv.index("--gpu-time-limit") + 1] == "42.0"
    assert "--gpu-priority" in argv and argv[argv.index("--gpu-priority") + 1] == "3"


class SimpleRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root

    def select(self, *_args: object) -> tuple[dict[str, object], ...]:
        return ()

    def rows_with_shared(
        self, rows: tuple[dict[str, object], ...]
    ) -> tuple[dict[str, object], ...]:
        return rows


def test_should_pass_authority_to_verifier_and_strip_it_from_child_commands_when_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: the switch in the environment and a verification child that prints its own env.
    lock = shared_lock(tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    command = [
        sys.executable,
        "-c",
        "import os; print(sorted(k for k in os.environ if k.startswith('KAMERTON_GPU')))",
    ]
    # When: run_verification starts the integrated verifier supervised.
    code = execution.run_verification(tmp_path, command, supervised=True)
    # Then: the verifier itself sees KAMERTON_GPU_AUTHORITY so it can lock per GPU command.
    assert code == 0
    assert "['KAMERTON_GPU_AUTHORITY']" in capfd.readouterr().err


def _zombie_children(parent: int) -> int:
    count = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            text = (entry / "stat").read_text()
        except OSError:
            continue
        state, ppid = text[text.rfind(")") + 2 :].split()[:2]
        count += state == "Z" and int(ppid) == parent
    return count


ORPHANS = 60


def test_should_reap_adopted_orphans_when_the_command_still_runs(tmp_path: Path) -> None:
    # Given: a supervisor running a command that leaves many short-lived orphans behind and
    # then keeps running.
    ready = tmp_path / "ready"
    sleep = fixture_executable("sleep")
    touch = fixture_executable("touch")
    script = (
        f"i=0; while [ $i -lt {ORPHANS} ]; do ({sleep} 0.05 &); i=$((i+1)); done; "
        f"{touch} {ready}; {sleep} 3"
    )
    route = execution_resources.StreamRoute(time_limit_seconds=SHORT_LIMIT)
    argv = execution_resources._launch_argv([str(fixture_executable("sh")), "-c", script], route)
    supervisor = subprocess.Popen(
        argv,
        cwd=ROOT,
        env={"PATH": os.environ["PATH"]},
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    wait_until(ready.exists)
    # When: the orphans have ended and the command is still running.
    time.sleep(1.0)
    zombies = _zombie_children(supervisor.pid)
    code = supervisor.wait(timeout=PATIENCE_SECONDS)
    # Then: none is left as a zombie, and the command's own status is kept.
    assert zombies == 0
    assert code == 0


def test_should_end_the_command_when_the_backstop_ends_a_supervisor(tmp_path: Path) -> None:
    # Given: a supervisor whose command leads a session of its own.
    pid_file = tmp_path / "pids"
    route = execution_resources.StreamRoute(time_limit_seconds=SHORT_LIMIT)
    argv = execution_resources._launch_argv(
        [
            str(fixture_executable("sh")),
            "-c",
            f'echo $$ > "{pid_file}"; {fixture_executable("sleep")} 300',
        ],
        route,
    )
    supervisor = subprocess.Popen(
        argv,
        cwd=ROOT,
        env={"PATH": os.environ["PATH"]},
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    (command,) = _pids(pid_file, 1)
    # When: the backstop ends the supervisor.
    execution_resources._kill_supervised(supervisor)
    supervisor.wait(timeout=PATIENCE_SECONDS)
    # Then: the command is gone too, not left running without a limit.
    wait_until(lambda: not _running(command))


def test_should_not_hang_when_the_interrupt_handler_runs_while_the_lock_is_held() -> None:
    # Given: a thread that holds the registry lock, as the front door's main thread does while it
    # registers a command, and is then interrupted.
    finished = threading.Event()

    def interrupted_while_registering() -> None:
        with execution_cancellation.SUPERVISION_LOCK:
            execution_resources.end_supervised_commands()
        finished.set()

    # When: the handler's call takes the lock again.
    thread = threading.Thread(target=interrupted_while_registering, daemon=True)
    thread.start()
    # Then: it does not wait for itself.
    assert finished.wait(PATIENCE_SECONDS)


def test_should_start_no_command_after_an_interrupt_when_the_authority_is_on(
    tmp_path: Path,
) -> None:
    # Given: the authority on and the front door interrupted.
    options = execution.NativeOptions(
        gpu=gpu_authority.GpuPlan(GpuAuthority(shared_lock(tmp_path)), {})
    )
    gpu_authority.INTERRUPTED.set()
    try:
        # When: the behavior under test runs.
        # Then: a command that needs no GPU is not started either.
        with pytest.raises(BuildError, match="Interrupted before"):
            native_rows.refuse_after_interrupt(options)
    finally:
        gpu_authority.INTERRUPTED.clear()
    native_rows.refuse_after_interrupt(options)


def test_should_not_run_when_a_wrapper_holds_the_replaced_lock_file(
    tmp_path: Path,
) -> None:
    # Given: a job waiting on a lock file, which is then replaced; a wrapper locks the new file
    # and the old file's holder lets go.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, poll_seconds=POLL_SECONDS)
    ran: list[int] = []
    old_holder = ExitStack()
    old_holder.enter_context(held_by_other(lock))
    waiter = threading.Thread(
        target=lambda: authority.run(Job(DECLARED, "waiter", "dummy"), _record(ran))
    )
    waiter.start()
    wait_until(lambda: len(gpu_queue.GpuQueue(lock).status()["waiting"]) == 1)
    lock.unlink()
    shared_lock(tmp_path)
    with held_by_other(lock):
        old_holder.close()
        # When: the waiter locks the old, removed file.
        time.sleep(1.0)
        # Then: it noticed the file is not the one at the path and does not run beside the
        # wrapper that holds the new file.
        assert ran == []
    waiter.join(timeout=PATIENCE_SECONDS)
    assert ran == [1]
