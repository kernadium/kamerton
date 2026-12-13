"""The GPU authority's waiting line, status report and log of finished jobs.

The line only orders the waiting; the kernel lock alone grants the GPU. Every test uses a
temporary lock file and dummy commands.
"""

from __future__ import annotations

import fcntl
import json
import os
import threading
import time
import uuid
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest
from kamerton_build import cli, execution, gpu_authority, gpu_queue
from kamerton_build.gpu_authority import DECLARED, GpuAuthority, GpuPlan, Job, Lease
from kamerton_build.gpu_queue import GpuQueue, JobRecord
from kamerton_build.registry import BuildError

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT, repository
from tools.quality.tests.build_frontdoor.gpu_authority_support import (
    PATIENCE_SECONDS,
    POLL_SECONDS,
    WAITER_EXIT,
    dispatch_native_plan,
    held_by_other,
    is_free,
    read_records,
    shared_lock,
    start_job,
    wait_until,
)

LOW, HIGH = 0, 5
STALE_SECONDS = 3600
EXIT_CODE = 3
USAGE_ERROR = 2
LOG_MODE = 0o666


def _authority(tmp_path: Path, priority: int = 0) -> GpuAuthority:
    return GpuAuthority(shared_lock(tmp_path), priority=priority, poll_seconds=POLL_SECONDS)


def _job(label: str) -> Job:
    return Job(DECLARED, label, f"command of {label}")


def _waiting_is(tmp_path: Path, wanted: int) -> bool:
    return len(_authority(tmp_path).queue.status()["waiting"]) == wanted


def _start_thread(target: Callable[[], object]) -> threading.Thread:
    thread = threading.Thread(target=target)
    thread.start()
    return thread


def test_should_admit_the_highest_priority_first_and_equal_priorities_by_arrival_when_jobs_wait(
    tmp_path: Path,
) -> None:
    # Given: a job holding the authority, and four jobs that join the line one after another.
    holding, release = threading.Event(), threading.Event()
    admitted: list[str] = []

    def hold(_lease: Lease | None) -> int:
        holding.set()
        assert release.wait(PATIENCE_SECONDS)
        return 0

    def run_job(label: str, priority: int) -> Callable[[], object]:
        def run() -> int:
            def record_admission(_lease: Lease | None) -> int:
                admitted.append(label)
                return 0

            return _authority(tmp_path, priority).run(_job(label), record_admission)

        return run

    holder = _start_thread(lambda: _authority(tmp_path).run(_job("holder"), hold))
    assert holding.wait(PATIENCE_SECONDS)
    threads = []
    for position, (label, priority) in enumerate(
        (("first-low", LOW), ("first-high", HIGH), ("second-low", LOW), ("second-high", HIGH)), 1
    ):
        threads.append(_start_thread(run_job(label, priority)))
        wait_until(partial(_waiting_is, tmp_path, position))
    # When: the holder lets go.
    release.set()
    for thread in (holder, *threads):
        thread.join(timeout=PATIENCE_SECONDS)
    # Then: higher numbers went first, and equal numbers in the order they arrived.
    assert admitted == ["first-high", "second-high", "first-low", "second-low"]


def test_should_never_hold_in_two_jobs_when_the_line_gives_every_job_its_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a broken line that tells every waiting job it is first.
    monkeypatch.setattr(gpu_queue.Ticket, "is_my_turn", lambda _self: True)
    authority = _authority(tmp_path)
    inside, most_inside, guard = 0, 0, threading.Lock()

    def command(_lease: Lease | None) -> int:
        nonlocal inside, most_inside
        with guard:
            inside += 1
            most_inside = max(most_inside, inside)
        time.sleep(0.02)
        with guard:
            inside -= 1
        return 0

    # When: several jobs run at once.
    threads = [_start_thread(lambda: authority.run(_job("job"), command)) for _ in range(8)]
    for thread in threads:
        thread.join(timeout=PATIENCE_SECONDS)
    # Then: the kernel lock still admitted one at a time.
    assert most_inside == 1


def test_should_report_the_holder_and_the_waiting_jobs_when_status_is_asked(
    tmp_path: Path,
) -> None:
    # Given: one job holding the authority and one waiting, from separate processes.
    lock, log, release = shared_lock(tmp_path), tmp_path / "held.log", tmp_path / "release"
    holder = start_job(lock, log, release=release)
    wait_until(lambda: bool(read_records(log)))
    waiter = start_job(lock, log, release=release)
    queue = GpuQueue(lock)
    wait_until(lambda: len(queue.status()["waiting"]) == 1)
    # When: the status is read.
    report = queue.status()
    # Then: it names the holder with its time held, and the waiter with its place.
    assert report["state"] == "held"
    assert report["holder"]["job"] == "job" and report["holder"]["held_seconds"] >= 0
    assert [entry["position"] for entry in report["waiting"]] == [1]
    assert report["waiting"][0]["waiting_seconds"] >= 0
    release.write_text("go")
    assert holder.wait(timeout=PATIENCE_SECONDS) == waiter.wait(timeout=PATIENCE_SECONDS) == 0
    # And: once both are done, nothing is held or waiting.
    assert queue.status() == {"lock": str(lock), "state": "free", "holder": None, "waiting": []}


def test_should_say_the_holder_is_not_recorded_when_a_process_outside_the_queue_holds_the_lock(
    tmp_path: Path,
) -> None:
    # Given: a process that holds the lock file without using the queue.
    lock = shared_lock(tmp_path)
    with held_by_other(lock):
        # When: the status is read.
        report = GpuQueue(lock).status()
    # Then: it is held, by a holder that is named as outside the queue.
    assert report["state"] == "held"
    assert "did not use the queue" in report["holder"]["note"]


def test_should_drop_a_waiting_job_from_the_line_at_once_when_its_process_is_gone(
    tmp_path: Path,
) -> None:
    # Given: one job holding the authority and a second job that is seen waiting in the line.
    lock, log, release = shared_lock(tmp_path), tmp_path / "held.log", tmp_path / "release"
    die = tmp_path / "die"
    holder = start_job(lock, log, release=release)
    wait_until(lambda: bool(read_records(log)))
    waiter = start_job(lock, log, die_file=die)
    queue = GpuQueue(lock)
    wait_until(lambda: len(queue.status()["waiting"]) == 1)
    # When: the waiting job dies.
    die.write_text("now")
    assert waiter.wait(timeout=PATIENCE_SECONDS) == WAITER_EXIT
    # Then: the line drops it on the kernel lock alone, far sooner than its ticket goes stale.
    began = time.monotonic()
    while queue.status()["waiting"] and time.monotonic() - began < gpu_queue.HEARTBEAT_SECONDS / 3:
        time.sleep(POLL_SECONDS)
    assert queue.status()["waiting"] == []
    assert time.monotonic() - began < gpu_queue.HEARTBEAT_SECONDS / 3
    release.write_text("go")
    assert holder.wait(timeout=PATIENCE_SECONDS) == 0


def test_should_skip_a_waiting_job_that_stopped_polling_when_it_is_first_in_line(
    tmp_path: Path,
) -> None:
    # Given: a job at the head of the line whose ticket has not been refreshed for an hour.
    queue = GpuQueue(shared_lock(tmp_path))
    record = JobRecord.new("stuck", "stuck command", HIGH)
    with queue.waiting(record) as stuck, queue.waiting(JobRecord.new("next", "c", LOW)) as follower:
        os.utime(stuck.path, (time.time() - STALE_SECONDS,) * 2)
        # When: the job behind it asks whether it is its turn.
        # Then: it is, because the head stopped polling.
        assert follower.is_my_turn()


def test_should_not_take_the_turn_when_a_live_job_is_ahead_in_line(tmp_path: Path) -> None:
    # Given: two waiting jobs, the first with the higher priority.
    queue = GpuQueue(shared_lock(tmp_path))
    with (
        queue.waiting(JobRecord.new("ahead", "c", HIGH)) as ahead,
        queue.waiting(JobRecord.new("behind", "c", LOW)) as behind,
    ):
        # When: the behavior under test runs.
        # Then: only the first has its turn.
        assert ahead.is_my_turn()
        assert not behind.is_my_turn()


def test_should_write_one_line_per_finished_job_when_commands_run(tmp_path: Path) -> None:
    # Given: an authority with a log, and two commands, one failing.
    log = tmp_path / "reports" / "gpu-lock.log"
    log.parent.mkdir()
    authority = GpuAuthority(
        shared_lock(tmp_path), priority=HIGH, log_path=log, poll_seconds=POLL_SECONDS
    )
    # When: they run under the authority.
    authority.run(_job("row:test:0"), lambda _lease: 0)
    authority.run(_job("row:test:1"), lambda _lease: EXIT_CODE)
    # Then: each left one line with its command, times in order, priority and exit status.
    first, second = (json.loads(line) for line in log.read_text().splitlines())
    assert (first["job"], first["exit_status"]) == ("row:test:0", 0)
    assert (second["job"], second["exit_status"]) == ("row:test:1", EXIT_CODE)
    assert first["command"] == "command of row:test:0" and first["priority"] == HIGH
    assert first["wait_start"] <= first["admitted"] <= first["released"] <= second["wait_start"]


def test_should_log_beside_the_lock_file_when_no_log_is_named(tmp_path: Path) -> None:
    # Given: an authority without a log path.
    authority = _authority(tmp_path)
    # When: a job runs.
    authority.run(_job("row:test:0"), lambda _lease: 0)
    # Then: its line is in the default log beside the lock file, and the authority is free.
    assert authority.log == tmp_path / "gpu.lock.log"
    assert len(authority.log.read_text().splitlines()) == 1
    assert is_free(shared_lock(tmp_path))


def test_should_leave_no_ticket_or_holder_when_the_command_raises(tmp_path: Path) -> None:
    # Given: a command that raises.
    authority = _authority(tmp_path)

    def failing(_lease: Lease | None) -> int:
        raise RuntimeError("broken command")

    # When: it runs under the authority.
    with pytest.raises(RuntimeError, match="broken command"):
        authority.run(_job("row:test:0"), failing)
    # Then: no ticket or holder record remains, and the log line says it had no exit status.
    assert not list(authority.queue.directory.glob("*.json"))
    assert json.loads(authority.log.read_text())["exit_status"] is None


@pytest.mark.parametrize(
    "priority",
    (
        pytest.param(gpu_queue.PRIORITY_LIMIT + 1, id="above-the-range"),
        pytest.param(-gpu_queue.PRIORITY_LIMIT - 1, id="below-the-range"),
    ),
)
def test_should_refuse_a_priority_when_it_is_outside_its_range(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, priority: int
) -> None:
    # Given: the switch is on.
    monkeypatch.setenv(gpu_authority.SWITCH, str(shared_lock(tmp_path)))
    # When: the behavior under test runs.
    # Then: a priority beyond the range is refused by name.
    with pytest.raises(BuildError, match="gpu-priority"):
        gpu_authority.from_environment(None, priority)


def test_should_refuse_a_priority_when_the_switch_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: no switch.
    monkeypatch.delenv(gpu_authority.SWITCH, raising=False)
    # When: the behavior under test runs.
    # Then: a priority option is refused rather than silently ignored.
    with pytest.raises(BuildError, match="need KAMERTON_GPU_AUTHORITY"):
        gpu_authority.from_environment(None, HIGH)


def test_should_carry_the_priority_and_log_path_when_the_front_door_builds_the_authority(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: the switch, a named log and the priority option.
    monkeypatch.setenv(gpu_authority.SWITCH, str(shared_lock(tmp_path)))
    monkeypatch.setenv(gpu_authority.LOG_SWITCH, str(tmp_path / "jobs.log"))
    # When: post-reentry front-door dispatch plans the run.
    plan = dispatch_native_plan(monkeypatch, ["test", "--gpu-priority", str(HIGH)])
    # Then: the authority carries both.
    assert plan is not None
    assert plan.authority.priority == HIGH and plan.authority.log == tmp_path / "jobs.log"


def test_should_print_the_status_when_the_front_door_is_asked_for_gpu_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the switch names a free lock file.
    monkeypatch.setenv(gpu_authority.SWITCH, str(shared_lock(tmp_path)))
    # When: the status verb runs.
    code = cli.main(["gpu-status", "--json"], root=ROOT)
    # Then: it reports a free authority, no waiting job and the log's place.
    report = json.loads(capsys.readouterr().out)["data"]
    assert code == 0
    assert (report["state"], report["holder"], report["waiting"]) == ("free", None, [])
    assert report["log"] == str(tmp_path / "gpu.lock.log")


def test_should_refuse_the_status_when_the_authority_is_off(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: no switch.
    monkeypatch.delenv(gpu_authority.SWITCH, raising=False)
    # When: the status verb runs.
    code = cli.main(["gpu-status"], root=ROOT)
    # Then: it says the authority is off, as a usage error.
    assert code == USAGE_ERROR and "is off" in capsys.readouterr().err


def test_should_still_run_the_command_when_the_holder_record_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a holder record name that is already taken by something that cannot be replaced
    # (as another account's leftover is in the shared folder).
    authority = _authority(tmp_path)
    authority.queue.directory.mkdir()
    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=1))
    (authority.queue.directory / f"holder-{uuid.UUID(int=1).hex[:12]}.json").mkdir()
    ran: list[int] = []

    def command(_lease: Lease | None) -> int:
        ran.append(1)
        return 0

    # When: a job runs under the authority.
    code = authority.run(_job("row:test:0"), command)
    # Then: the record is best effort, so the job ran and was logged.
    assert (code, ran) == (0, [1])
    assert len(authority.log.read_text().splitlines()) == 1


def test_should_report_one_holder_record_per_live_holder_when_a_left_over_one_exists(
    tmp_path: Path,
) -> None:
    # Given: a holder record left behind by a job that is gone, and a job that holds now.
    authority = _authority(tmp_path)
    authority.queue.directory.mkdir()
    leftover = authority.queue.directory / "holder-leftover.json"
    leftover.write_text(json.dumps({"job": "gone", "admitted": 0}))
    seen: list[dict[str, object] | None] = []

    def command(_lease: Lease | None) -> int:
        seen.append(authority.queue.status()["holder"])
        return 0

    # When: the status is read while a job holds.
    authority.run(_job("row:test:0"), command)
    # Then: only the live holder is reported, and the leftover was removed.
    assert seen[0] is not None and seen[0]["job"] == "row:test:0"
    assert not leftover.exists()


def test_should_not_stall_the_status_when_a_pipe_or_a_broken_record_sits_in_the_line_folder(
    tmp_path: Path,
) -> None:
    # Given: a pipe and a record without fields, named like line entries.
    authority = _authority(tmp_path)
    folder = authority.queue.directory
    folder.mkdir()
    os.mkfifo(folder / "00000001-pipe.json")
    (folder / "00000002-broken.json").write_text("{}")
    (folder / "holder-broken.json").write_text("not json")
    # When: the status is read.
    report = authority.queue.status()
    # Then: it returns at once and lists nothing from those entries.
    assert report["waiting"] == [] and report["state"] == "free"


def test_should_make_the_log_writable_for_every_account_when_it_is_created_under_a_strict_umask(
    tmp_path: Path,
) -> None:
    # Given: a strict umask, as another account may have.
    previous = os.umask(0o077)
    try:
        # When: the first job creates the log.
        _authority(tmp_path).run(_job("row:test:0"), lambda _lease: 0)
    finally:
        os.umask(previous)
    # Then: the log is open for appending by everyone.
    assert (tmp_path / "gpu.lock.log").stat().st_mode & 0o777 == LOG_MODE


def test_should_say_so_when_a_log_line_cannot_be_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a log path in a folder that does not exist.
    authority = GpuAuthority(
        shared_lock(tmp_path), log_path=tmp_path / "missing" / "jobs.log", poll_seconds=POLL_SECONDS
    )
    # When: a job runs.
    code = authority.run(_job("row:test:0"), lambda _lease: 0)
    # Then: the job is not failed, and the lost line is reported.
    assert code == 0
    assert "log line was not written" in capsys.readouterr().err


def test_should_show_the_command_without_its_env_prefix_when_a_job_is_logged(
    tmp_path: Path,
) -> None:
    # Given: a command that starts with env and its settings.
    plan = GpuPlan(_authority(tmp_path), {})
    # When: the job is made.
    made = plan.job("row", "test", 0, ["env", "-i", "A=1", "pytest", "-q"])
    # Then: the log shows what runs, not the environment prefix.
    assert made.command == "pytest -q"


@pytest.mark.parametrize("value", (float("nan"), float("inf")), ids=("nan", "inf"))
def test_should_refuse_a_limit_when_it_is_not_finite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: float
) -> None:
    # Given: the switch is on.
    monkeypatch.setenv(gpu_authority.SWITCH, str(shared_lock(tmp_path)))
    # When: the behavior under test runs.
    # Then: a limit that is not finite is refused.
    with pytest.raises(BuildError, match="finite"):
        gpu_authority.from_environment(value)


def test_should_name_the_wrong_path_when_the_switch_points_at_a_missing_lock_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: the switch names a lock file that does not exist.
    monkeypatch.setenv(gpu_authority.SWITCH, str(tmp_path / "missing.lock"))
    # When: post-reentry front-door dispatch plans the run.
    # Then: the front door refuses, names the path and says how to create it, and creates
    # nothing.
    with pytest.raises(BuildError, match=r"does not exist.*chmod 666.*never re-create"):
        dispatch_native_plan(monkeypatch, ["test"])
    assert not (tmp_path / "missing.lock").exists()


def test_should_lock_the_holder_record_when_it_has_not_got_its_final_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a recorder of the holder records that exist whenever a lock is taken.
    queue = _authority(tmp_path).queue
    queue.directory.mkdir()
    real_flock = fcntl.flock
    visible_at_lock: list[list[Path]] = []

    def recording_flock(descriptor: int, operation: int) -> None:
        visible_at_lock.append(list(queue.directory.glob("holder-*.json")))
        real_flock(descriptor, operation)

    monkeypatch.setattr(fcntl, "flock", recording_flock)
    # When: a job records itself as the holder.
    with queue.holding(JobRecord.new("row:test:0", "c", 0), 0.0, 1.0):
        pass
    # Then: no record had its final name yet when the lock was taken, so a reader never sees a
    # live record unlocked.
    assert visible_at_lock == [[]]


def test_should_skip_env_options_that_take_a_value_when_a_command_is_logged() -> None:
    # Given: a command that starts with env, an unset option and a directory option.
    argv = ["env", "-u", "A", "-u", "B", "-C", "dir", "X=1", "pytest", "-q"]
    # When: the job is made.
    made = GpuPlan(GpuAuthority(Path("/unused")), {}).job("row", "test", 0, argv)
    # Then: the log shows the command after the environment prefix.
    assert made.command == "pytest -q"


def test_should_refuse_bench_and_julia_setup_when_the_authority_is_on_and_no_wrapper_holds_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: the switch names a lock file that no ancestor holds.
    lock = shared_lock(tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))

    # When: bench runs through the front door (the real command is replaced by a failing stub).
    def must_not_run(*_arguments: object, **_keywords: object) -> None:
        pytest.fail("bench ran although the authority does not cover it")

    monkeypatch.setattr(execution, "benchmark", must_not_run)
    code = cli.main(["bench", "--json"], root=ROOT)
    # Then: it is refused, naming the wrapper; the same check passes when the lock is held
    # by the caller, and when the authority is off.
    assert code == USAGE_ERROR and "not covered by the GPU authority" in capsys.readouterr().out
    with held_by_other(lock):
        cli._require_wrapper("bench")
    monkeypatch.delenv(gpu_authority.SWITCH)
    cli._require_wrapper("bench")
    with pytest.raises(BuildError, match="Julia depot"):
        monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
        cli._require_wrapper("setup of the Julia depot")


def test_should_refuse_the_julia_depot_setup_when_the_authority_is_on_and_no_wrapper_holds_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: the switch, a Julia selection, and a setup that must not run.
    registry = repository(tmp_path / "repo")
    monkeypatch.setenv(gpu_authority.SWITCH, str(shared_lock(tmp_path)))

    def must_not_run(*_arguments: object) -> None:
        pytest.fail("setup ran although the authority does not cover it")

    monkeypatch.setattr(execution, "setup", must_not_run)
    arguments = cli.parser().parse_args(["setup", "--family", "julia"])
    rows = registry.select("julia", None)
    # When: the behavior under test runs.
    # Then: the front door refuses before the depot is touched.
    with pytest.raises(BuildError, match="not covered by the GPU authority"):
        cli._dispatch_registered(arguments, registry, ["setup"], rows)
