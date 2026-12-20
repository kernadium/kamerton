"""Engine CPU time from procfs over real, short child processes; not a benchmark."""

import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from kamerton_benchmark.supervision.engine_cpu_time import (
    RESOLUTION_NS,
    SOURCE,
    ProcessReading,
    TreeReading,
    interval_cpu_time,
    read_engine_tree,
)

# Worker threads hash a 1 MiB buffer until each thread accumulates a fixed per-thread CPU budget
# via CLOCK_THREAD_CPUTIME_ID; hashlib releases the GIL for large buffers so threads run in
# parallel across the CPUs the test process already has, while fixed per-thread CPU work makes the
# accounting check invariant to host scheduling load or nice priority.
_CHILD = """
import hashlib, subprocess, sys, threading, time
threads = int(sys.argv[1])
mode = sys.argv[2]
target_ns = int(sys.argv[3])
payload = bytes(1 << 20)
waiter = None
if mode == "descendant":
    waiter = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                              stdin=subprocess.PIPE)
print(waiter.pid if waiter else 0, flush=True)
if sys.stdin.readline().strip() == "work":
    before_process_ns = time.process_time_ns()
    if threads == 0:
        time.sleep(0.05)
    else:
        def burn():
            started = time.thread_time_ns()
            while time.thread_time_ns() - started < target_ns:
                hashlib.sha256(payload).digest()
        workers = [threading.Thread(target=burn) for _ in range(threads)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
    print(time.process_time_ns() - before_process_ns, flush=True)
    sys.stdin.read()
"""
# Bounded per-thread CPU work: large enough to span >10 kernel ticks per thread (120 ms) while
# keeping three threads under 0.4 CPU-seconds total.
_TARGET_THREAD_CPU_NS = 120_000_000
# Reason TICK_QUANTIZATION_AND_IPC: /proc/<pid>/stat rounds to 10 ms USER_HZ ticks and the parent
# reads procfs immediately outside the child's process_time_ns() bracket.
_TICK_SLACK_NS = 4 * RESOLUTION_NS
_IDLE_MAX_NS = 2 * RESOLUTION_NS
# A bound on waiting for the killed descendant to become a zombie; it is not a measured time.
_EXIT_WAIT_SECONDS = 2.0
_POLL_SECONDS = 0.01


@contextmanager
def _busy_child(
    threads: int, mode: str = "plain", target_ns: int = _TARGET_THREAD_CPU_NS
) -> Iterator[tuple[subprocess.Popen[str], int]]:
    with subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(threads), mode, str(target_ns)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            assert child.stdout is not None
            yield child, int(child.stdout.readline())
        finally:
            if child.poll() is None:
                child.kill()


@pytest.mark.parametrize(
    "busy_threads",
    [
        pytest.param(0, id="idle"),
        pytest.param(1, id="one-thread"),
        pytest.param(3, id="three-threads"),
    ],
)
def test_should_count_every_thread_cpu_time_when_a_real_child_spins(
    busy_threads: int,
) -> None:
    # Given: a real child ready to execute a fixed per-thread CPU budget on the inherited CPUs.
    with _busy_child(busy_threads) as (child, _descendant):
        assert child.stdin is not None
        assert child.stdout is not None
        before = read_engine_tree(child.pid)
        # When: the child executes its bounded per-thread work (or idles) and procfs is read again.
        child.stdin.write("work\n")
        child.stdin.flush()
        actual_process_cpu_ns = int(child.stdout.readline())
        after = read_engine_tree(child.pid)
    record = interval_cpu_time(before, after)
    # Then: procfs CPU time sums every thread (including exited workers) and matches the process's
    # own CLOCK_PROCESS_CPUTIME_ID within clock-tick quantization regardless of scheduling share.
    assert record["status"] == "observed"
    assert record["source"] == SOURCE and record["resolution_ns"] == RESOLUTION_NS
    observed_ns = int(str(record["cpu_time_ns"]))
    if busy_threads == 0:
        assert 0 <= observed_ns <= _IDLE_MAX_NS
    else:
        expected_min_ns = busy_threads * _TARGET_THREAD_CPU_NS - _TICK_SLACK_NS
        assert observed_ns >= expected_min_ns
        assert abs(observed_ns - actual_process_cpu_ns) <= _TICK_SLACK_NS


def _kill_descendant_and_read_after(root_pid: int, descendant: int) -> TreeReading:
    deadline = time.monotonic() + _EXIT_WAIT_SECONDS
    pidfd = os.pidfd_open(descendant)
    try:
        os.kill(descendant, signal.SIGKILL)
        readable, _, _ = select.select([pidfd], [], [], max(0, deadline - time.monotonic()))
    finally:
        os.close(pidfd)
    assert readable
    after = read_engine_tree(root_pid)
    while (
        isinstance(after, TreeReading) and descendant in after.ticks and time.monotonic() < deadline
    ):
        time.sleep(_POLL_SECONDS)
        after = read_engine_tree(root_pid)
    assert isinstance(after, TreeReading)
    assert root_pid in after.ticks and descendant not in after.ticks
    return after


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(("root", "engine_process_exited_or_unreadable"), id="engine-exits"),
        pytest.param(("descendant", "process_exited_during_interval"), id="descendant-exits"),
    ],
)
def test_should_record_unavailable_with_reason_when_a_process_exits_mid_interval(
    case: tuple[str, str],
) -> None:
    # Given: an idle child whose engine root and descendant are both live at the first read.
    exiting, reason = case
    with _busy_child(0, "descendant") as (child, descendant):
        before = read_engine_tree(child.pid)
        assert isinstance(before, TreeReading)
        assert child.pid in before.ticks and descendant in before.ticks
        # When: that process exits before the second read.
        after: TreeReading | str
        if exiting == "root":
            assert child.stdin is not None
            child.stdin.close()
            child.wait()
            after = read_engine_tree(child.pid)
        else:
            after = _kill_descendant_and_read_after(child.pid, descendant)
    record = interval_cpu_time(before, after)
    # Then: the interval is unavailable with its reason, never a zero CPU time.
    assert record == {
        "status": "unavailable",
        "reason": reason,
        "source": SOURCE,
        "resolution_ns": RESOLUTION_NS,
    }


def _reading(start: int, ticks: int, minor: int, major: int) -> TreeReading:
    return TreeReading({4242: ProcessReading(start, ticks, minor, major)}, frozenset())


@pytest.mark.parametrize(
    ("after", "expected"),
    (
        pytest.param(
            _reading(7, 150, 1_250, 3),
            {"status": "observed", "minor_page_faults": 250, "major_page_faults": 1},
            id="faults-grow",
        ),
        pytest.param(
            _reading(7, 150, 900, 2),
            {"status": "unavailable", "reason": "page_faults_decreased"},
            id="faults-decrease",
        ),
    ),
)
def test_should_count_page_faults_from_the_same_reads_when_an_interval_is_observed(
    after: TreeReading, expected: dict[str, object]
) -> None:
    # Given: two stat readings of one engine process, before and after a RUN
    before = _reading(7, 100, 1_000, 2)
    # When: the interval is derived
    interval = interval_cpu_time(before, after)
    # Then: minor and major faults are the growth of the same rows' counters; a decrease, which
    # no live process can show, is unavailable with its reason, never a negative count
    assert {key: interval[key] for key in expected} == expected


def test_should_read_minor_and_major_faults_when_the_stat_row_of_a_live_process_is_read() -> None:
    # Given: this test's own live process
    # When: its stat row is read
    reading = read_engine_tree(os.getpid())
    # Then: the row carries both fault counters beside the CPU ticks
    assert isinstance(reading, TreeReading)
    own = reading.ticks[os.getpid()]
    assert own.minor_faults > 0 and own.major_faults >= 0
