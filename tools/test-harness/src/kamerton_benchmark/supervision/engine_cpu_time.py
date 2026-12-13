"""Engine process-tree CPU time and page faults across one timed RUN, read from Linux procfs
before and after.

Source: ``/proc/<pid>/stat`` fields 14 ``utime`` and 15 ``stime`` (proc(5)), summed over the
engine root and its live descendants. That row covers every thread of a process, including
threads that exited during the interval. The nanosecond alternative,
``/proc/<pid>/task/<tid>/schedstat``, has one row per live thread, so a thread that exits
mid-interval silently loses its time. The stat row counts in clock ticks of
``1/SC_CLK_TCK`` s, which is the recorded resolution. Each process's difference is off by
less than one tick, against a measured RUN calibrated to the plan's 10-second target. The same
row's fields 10 ``minflt`` and 12 ``majflt`` give the process's own minor and major page faults,
summed the same way.

A process that exits between the two reads, including the engine root, makes the interval
unavailable with a reason. It is never counted as zero. Descendants that start and exit
entirely inside the interval and are never seen are outside the observation; the basis says so.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject
from .process_supervision import _descendants_of

SOURCE = "proc_pid_stat_utime_plus_stime_clock_ticks"
# runtime_query: the kernel's USER_HZ tick, 100 on Linux x86-64. Another value changes only
# the recorded resolution, never which time is summed.
_TICKS_PER_SECOND = os.sysconf("SC_CLK_TCK")
_NANOSECONDS_PER_SECOND = 1_000_000_000
RESOLUTION_NS = _NANOSECONDS_PER_SECOND // _TICKS_PER_SECOND
# contract: proc(5) field numbers 10 (minflt), 12 (majflt), 14, 15 and 22 counted from field 3
# (state), which is the first field after the parenthesised command name.
_MINOR_FAULTS_INDEX = 10 - 3
_MAJOR_FAULTS_INDEX = 12 - 3
_UTIME_INDEX = 14 - 3
_STIME_INDEX = 15 - 3
_START_TIME_INDEX = 22 - 3
_EXITED_STATES = frozenset({b"Z", b"X", b"x"})


@dataclass(frozen=True, slots=True)
class ProcessReading:
    """One process's stat row: start time and utime + stime in ticks, and its own page faults
    (minor: served without disk; major: needed a read), summed over all its threads."""

    start: int
    ticks: int
    minor_faults: int
    major_faults: int


@dataclass(frozen=True, slots=True)
class TreeReading:
    """Per process, its stat reading.

    ``gone`` names processes the scan listed but that had already exited (zombies or vanished).
    """

    ticks: dict[int, ProcessReading]
    gone: frozenset[int]


def _process_ticks(pid: int) -> ProcessReading | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_bytes()
        fields = text[text.rfind(b")") + 2 :].split()
        if fields[0] in _EXITED_STATES:
            return None
        return ProcessReading(
            start=int(fields[_START_TIME_INDEX]),
            ticks=int(fields[_UTIME_INDEX]) + int(fields[_STIME_INDEX]),
            minor_faults=int(fields[_MINOR_FAULTS_INDEX]),
            major_faults=int(fields[_MAJOR_FAULTS_INDEX]),
        )
    except OSError, IndexError, ValueError:
        return None


def read_engine_tree(root: int) -> TreeReading | str:
    """The root and its live descendants, or why the root itself cannot be read."""
    root_ticks = _process_ticks(root)
    if root_ticks is None:
        return "engine_process_exited_or_unreadable"
    try:
        descendants = _descendants_of(root)
    except BenchmarkError:
        return "procfs_unavailable"
    ticks = {root: root_ticks}
    gone: set[int] = set()
    for pid in descendants:
        reading = _process_ticks(pid)
        if reading is None:
            gone.add(pid)
        else:
            ticks[pid] = reading
    return TreeReading(ticks, frozenset(gone))


def _unavailable(reason: str) -> JsonObject:
    return {
        "status": "unavailable",
        "reason": reason,
        "source": SOURCE,
        "resolution_ns": RESOLUTION_NS,
    }


def interval_cpu_time(before: TreeReading | str, after: TreeReading | str) -> JsonObject:
    """CPU time the engine tree consumed between two readings, or why it is unavailable."""
    if isinstance(before, str):
        return _unavailable(before)
    if isinstance(after, str):
        return _unavailable(after)
    exited = any(
        pid not in after.ticks or after.ticks[pid].start != reading.start
        for pid, reading in before.ticks.items()
    )
    if exited or after.gone - before.gone:
        return _unavailable("process_exited_during_interval")
    used = _difference(before, after, lambda process: process.ticks)
    minor = _difference(before, after, lambda process: process.minor_faults)
    major = _difference(before, after, lambda process: process.major_faults)
    if used < 0:
        return _unavailable("cpu_time_decreased")
    if minor < 0 or major < 0:
        return _unavailable("page_faults_decreased")
    return {
        "status": "observed",
        "cpu_time_ns": used * _NANOSECONDS_PER_SECOND // _TICKS_PER_SECOND,
        "minor_page_faults": minor,
        "major_page_faults": major,
        "process_count": len(after.ticks),
        "source": SOURCE,
        "resolution_ns": RESOLUTION_NS,
    }


def _difference(
    before: TreeReading, after: TreeReading, counter: Callable[[ProcessReading], int]
) -> int:
    """How much one stat counter, summed over the engine tree, grew between the two readings."""
    return sum(map(counter, after.ticks.values())) - sum(map(counter, before.ticks.values()))
