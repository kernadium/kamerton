"""The GPU authority: one kernel lock, taken only around the commands that use the GPU.

Every test uses a temporary lock file and dummy commands; none needs a GPU.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from kamerton_build import gpu_authority
from kamerton_build.gpu_authority import DECLARED, FREE, WHOLE, GpuAuthority, GpuPlan, Job, Lease
from kamerton_build.gpu_queue import GpuQueue
from kamerton_build.registry import BuildError
from kamerton_quality import execution_resources

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT
from tools.quality.tests.build_frontdoor.gpu_authority_support import (
    PATIENCE_SECONDS,
    POLL_SECONDS,
    WAITER_EXIT,
    end_started_helpers,
    held_by_other,
    is_free,
    job,
    read_records,
    shared_lock,
    start_job,
    wait_until,
)
from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

THREADS = 8
GIVEN_LIMIT = 42
OPTION_LIMIT = 90
GIVEN_LIMIT_SECONDS = 5
GIVEN_LIMIT_FRONT_DOOR = 12


def test_should_never_hold_the_authority_in_two_jobs_at_once_when_several_wait(
    tmp_path: Path,
) -> None:
    # Given: four separate jobs that each need the authority for a short while.
    lock, log = shared_lock(tmp_path), tmp_path / "held.log"
    # When: they all start together.
    jobs = [start_job(lock, log, hold=0.2) for _ in range(4)]
    codes = [job.wait(timeout=PATIENCE_SECONDS) for job in jobs]
    # Then: every job ran, and each one started only after the previous one had ended.
    assert codes == [0, 0, 0, 0]
    records = sorted(read_records(log), key=lambda record: record[2])
    assert [kind for kind, _pid, _moment in records] == ["start", "end"] * 4


def test_should_admit_the_next_job_when_a_waiting_job_dies(tmp_path: Path) -> None:
    # Given: one job holding the authority, and a second job that is seen waiting in the line.
    lock, log, release = shared_lock(tmp_path), tmp_path / "held.log", tmp_path / "release"
    die = tmp_path / "die"
    holder = start_job(lock, log, release=release)
    wait_until(lambda: bool(read_records(log)))
    waiter = start_job(lock, log, die_file=die)
    wait_until(lambda: len(GpuQueue(lock).status()["waiting"]) == 1)
    # When: the waiting job dies.
    die.write_text("now")
    assert waiter.wait(timeout=PATIENCE_SECONDS) == WAITER_EXIT
    # And When: the holder finishes and a third job asks for the authority.
    release.write_text("go")
    assert holder.wait(timeout=PATIENCE_SECONDS) == 0
    third = start_job(lock, log)
    # Then: the third job is admitted at once; the dead waiter left nothing behind.
    assert third.wait(timeout=PATIENCE_SECONDS) == 0
    assert [kind for kind, _pid, _moment in read_records(log)] == ["start", "end"] * 2


def test_should_end_the_command_and_release_the_authority_when_it_exceeds_its_time_limit(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # Given: an authority with a short limit, and a command that hangs and started a helper.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, time_limit_seconds=0.5, poll_seconds=POLL_SECONDS)
    hung = [str(fixture_executable("sh")), "-c", f"{fixture_executable('sleep')} 600 & wait"]

    def run_hung(lease: Lease | None) -> int:
        assert lease is not None
        route = execution_resources.StreamRoute(
            time_limit_seconds=lease.time_limit_seconds, inherited_descriptors=(lease.descriptor,)
        )
        return execution_resources.run_forwarded(
            hung, cwd=tmp_path, env={"PATH": os.environ["PATH"]}, route=route
        )

    # When: it runs under the authority.
    began = time.monotonic()
    code = authority.run(job(DECLARED), run_hung)
    # Then: it is ended near its limit with a clear message, and the lock is free again, so
    # the helper it started is gone too.
    assert code == execution_resources.TIME_LIMIT_EXIT
    assert time.monotonic() - began < PATIENCE_SECONDS
    assert "exceeded its time limit of 0.5 seconds" in capfd.readouterr().err
    assert is_free(lock)


def test_should_not_limit_a_command_when_it_runs_without_a_time_limit(tmp_path: Path) -> None:
    # Given: a short command and no supervision.
    # When: it is forwarded.
    code = execution_resources.run_forwarded(
        [str(fixture_executable("true"))], cwd=tmp_path, env={"PATH": os.environ["PATH"]}
    )
    # Then: it exits normally with its own status.
    assert code == 0


def test_should_take_the_authority_only_for_the_gpu_part_when_a_row_has_a_cpu_and_a_gpu_part(
    tmp_path: Path,
) -> None:
    # Given: another job holds the authority, and a plan with one CPU and one GPU command.
    lock = shared_lock(tmp_path)
    plan = GpuPlan(
        GpuAuthority(lock, poll_seconds=POLL_SECONDS),
        {("row", "test"): {("cpu",): FREE, ("gpu",): DECLARED}},
    )
    events: list[str] = []
    with held_by_other(lock):
        # When: the CPU command runs while the authority is held elsewhere.
        def run_cpu(lease: Lease | None) -> int:
            assert lease is None
            events.append("cpu")
            return 0

        cpu_code = plan.authority.run(plan.job("row", "test", 0, ["cpu"]), run_cpu)
        # Then: it runs at once, without any lease.
        assert cpu_code == 0 and events == ["cpu"]
        # Next: the GPU command is asked for, and the other holder lets go later.
        outcome: list[int] = []

        def run_gpu() -> None:
            def command(lease: Lease | None) -> int:
                assert lease is not None
                assert not is_free(lock)  # this job holds it now
                events.append("gpu")
                return 0

            outcome.append(plan.authority.run(plan.job("row", "test", 1, ["gpu"]), command))

        waiter = threading.Thread(target=run_gpu)
        waiter.start()
        time.sleep(0.3)
        # Meanwhile: it has not run while the authority is held elsewhere.
        assert events == ["cpu"]
    waiter.join(timeout=PATIENCE_SECONDS)
    assert events == ["cpu", "gpu"] and outcome == [0]
    assert is_free(lock)


def test_should_hold_the_authority_in_one_command_at_a_time_when_threads_share_a_process(
    tmp_path: Path,
) -> None:
    # Given: eight commands of one process, each needing the authority.
    authority = GpuAuthority(shared_lock(tmp_path), poll_seconds=POLL_SECONDS)
    inside = []
    overlaps = []
    guard = threading.Lock()

    def command(_lease: Lease | None) -> int:
        with guard:
            inside.append(1)
            overlaps.append(len(inside))
        time.sleep(0.02)
        with guard:
            inside.pop()
        return 0

    # When: they all run at once from separate threads.
    threads = [
        threading.Thread(target=authority.run, args=(job(DECLARED), command))
        for _ in range(THREADS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=PATIENCE_SECONDS)
    # Then: never more than one was inside.
    assert len(overlaps) == THREADS and max(overlaps) == 1


def test_should_release_the_authority_when_the_command_raises(tmp_path: Path) -> None:
    # Given: a command that fails by raising.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(lock, poll_seconds=POLL_SECONDS)

    def failing(_lease: Lease | None) -> int:
        raise RuntimeError("broken command")

    # When: it runs under the authority.
    with pytest.raises(RuntimeError, match="broken command"):
        authority.run(job(WHOLE), failing)
    # Then: the lock is free for the next job.
    assert is_free(lock)


# The longest runs observed: one Rust CubeCL test command 1842 s, the Mojo GPU test command 9339 s.
LONGEST_OBSERVED_SECONDS = 9339


@pytest.mark.parametrize(
    ("scope", "expected"),
    (
        (DECLARED, gpu_authority.DECLARED_COMMAND_LIMIT_SECONDS),
        (WHOLE, gpu_authority.WHOLE_ROW_LIMIT_SECONDS),
    ),
    ids=("declared-command", "whole-row"),
)
def test_should_use_a_default_limit_above_the_longest_observed_run_when_no_limit_is_given(
    tmp_path: Path, scope: str, expected: float
) -> None:
    # Given: an authority without a limit option.
    authority = GpuAuthority(shared_lock(tmp_path))
    # When: the limit of a command of this scope is asked.
    limit = authority.limit_for(job(scope))
    # Then: it is the scope's default, and every default clears the longest observed run twice.
    assert limit == expected > 2 * LONGEST_OBSERVED_SECONDS


def test_should_use_the_limit_of_the_row_when_the_job_carries_one(tmp_path: Path) -> None:
    # Given: an authority without a limit option and a job whose row sets its own limit.
    authority = GpuAuthority(shared_lock(tmp_path))
    row_limit = Job(DECLARED, "row:test:0", "command", limit_seconds=GIVEN_LIMIT)
    # When: the behavior under test runs.
    # Then: the row's limit applies, and the option still overrides it.
    assert authority.limit_for(row_limit) == GIVEN_LIMIT
    assert GpuAuthority(authority.lock_path, time_limit_seconds=1).limit_for(row_limit) == 1


def test_should_use_the_given_limit_when_the_option_is_set(tmp_path: Path) -> None:
    # Given: an authority with a limit option.
    authority = GpuAuthority(shared_lock(tmp_path), time_limit_seconds=GIVEN_LIMIT)
    # When: the behavior under test runs.
    # Then: every scope gets that limit.
    assert authority.limit_for(job(DECLARED)) == authority.limit_for(job(WHOLE)) == GIVEN_LIMIT


def test_should_stay_off_when_the_switch_is_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: no switch in the environment.
    monkeypatch.delenv(gpu_authority.SWITCH, raising=False)
    # When: the behavior under test runs.
    # Then: there is no authority, and a time limit without it is refused.
    assert gpu_authority.from_environment(None) is None
    with pytest.raises(BuildError, match="need KAMERTON_GPU_AUTHORITY"):
        gpu_authority.from_environment(60)


@pytest.mark.parametrize("value", ("relative/gpu.lock", ""), ids=("relative", "empty"))
def test_should_refuse_the_switch_when_it_is_not_an_absolute_path(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    # Given: the switch names no absolute path.
    monkeypatch.setenv(gpu_authority.SWITCH, value)
    # When: the behavior under test runs.
    # Then: it is refused by name.
    with pytest.raises(BuildError, match="absolute lock file path"):
        gpu_authority.from_environment(None)


def test_should_refuse_a_limit_when_it_is_not_positive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given: the switch is on.
    monkeypatch.setenv(gpu_authority.SWITCH, str(shared_lock(tmp_path)))
    # When: the behavior under test runs.
    # Then: a zero limit is refused.
    with pytest.raises(BuildError, match="positive"):
        gpu_authority.from_environment(0)


def test_should_refuse_clearly_when_the_caller_already_holds_the_lock_file(
    tmp_path: Path,
) -> None:
    # Given: a process that has the lock file open, as under a wrapper that holds it.
    lock = shared_lock(tmp_path)
    # When: the behavior under test runs.
    # Then: the front door refuses at once instead of waiting for itself.
    with (
        held_by_other(lock),
        pytest.raises(BuildError, match=r"has .* open"),
    ):
        gpu_authority.refuse_inherited_holder(lock)
    # And: with the file closed again, nothing is refused.
    gpu_authority.refuse_inherited_holder(lock)


def test_should_refuse_when_the_command_runs_under_a_flock_wrapper(tmp_path: Path) -> None:
    # Given: a flock(1) wrapper running the check on the same lock file.
    lock = shared_lock(tmp_path)
    lock.touch()
    flock = str(fixture_executable("flock"))
    check = (
        "from pathlib import Path; from kamerton_build.gpu_authority import "
        f"refuse_inherited_holder; refuse_inherited_holder(Path({str(lock)!r}))"
    )
    # When: the check runs inside the wrapper.
    result = subprocess.run(
        [flock, str(lock), sys.executable, "-c", check],
        cwd=ROOT,
        env=os.environ,
        capture_output=True,
        text=True,
        check=False,
        timeout=PATIENCE_SECONDS,
    )
    # Then: it is refused, not left waiting.
    assert result.returncode != 0 and "has" in result.stderr and "open" in result.stderr


def test_should_report_and_end_a_helper_process_when_a_test_leaves_it_running(
    tmp_path: Path,
) -> None:
    # Given: a helper job left waiting for a release that never comes.
    lock, log = shared_lock(tmp_path), tmp_path / "held.log"
    helper = start_job(lock, log, release=tmp_path / "never")
    wait_until(lambda: bool(read_records(log)))
    # When: the teardown of its test ends the helpers.
    leftover = end_started_helpers()
    # Then: it counts the helper as left over (the fixture fails the test for that), and the
    # helper is gone and reaped.
    assert leftover == 1
    assert helper.returncode is not None
    assert end_started_helpers() == 0
