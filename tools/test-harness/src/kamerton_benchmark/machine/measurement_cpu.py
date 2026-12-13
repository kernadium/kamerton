"""The per-point aggregate host CPU windows, outside ordinary timed work.

A busy window is measured again until a quiet one, within a fixed limit. Every
window is kept: the last one decides admission and the earlier busy ones are its recorded wait.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import cast

from ..jsonio import BenchmarkError, JsonObject, JsonValue, require_object
from ..measurement.measurement_parameters import (
    decimal_parameter,
    disabled_fitness_checks,
    effective_fitness,
)

# The window is fixed at ten seconds; this is not a per-arm or configurable polling delay.
PROCESSOR_WINDOW_SECONDS = 10
# contract: a busy host is measured again for at most two minutes of windows before
# the point is refused. Raising it lets a point wait longer and lets replay accept more waits.
PROCESSOR_WAIT_LIMIT_SECONDS = 120
# derived: twelve consecutive windows, so at most eleven busy windows precede the deciding one.
PROCESSOR_WINDOW_LIMIT = PROCESSOR_WAIT_LIMIT_SECONDS // PROCESSOR_WINDOW_SECONDS
# Busy windows before the deciding one. The field is absent when there was no wait, so a
# single-window record without retries and a waitless first-window record have the same shape.
PROCESSOR_WAITS_FIELD = "processor_use_waits"
_COUNTER_COUNT = 8  # Linux user,nice,system,idle,iowait,irq,softirq,steal; no guest double count.
_MAXIMUM_COUNTER = (1 << 64) - 1
# Position of iowait among the eight counters. Provenance: proc(5) (proc_stat(5) in newer
# man-pages), /proc/stat iowait field: documented as not reliable, and its value may decrease in
# certain conditions. A step back between windows is therefore no sign of a replayed sequence;
# within one window a negative delta stays unassessable as before.
_IOWAIT_INDEX = 4
_PROC_ROW_BYTES = 65536  # Existing bounded sensor-text allowance, not a fitness threshold.


def require_processor_window(boundary: JsonObject, parameters: JsonObject) -> None:
    """Only a successor-selected CPU predicate can veto; old load replay is unchanged."""
    fitness = require_object(parameters["fitness"], "fitness")
    if "cpu_busy_percent_max" not in fitness:
        return
    host = require_object(boundary["host"], "host")
    complaint = recorded_processor_use_complaint(
        host,
        decimal_parameter(effective_fitness(fitness)["cpu_busy_percent_max"], "CPU maximum"),
    )
    if complaint is not None and "cpu_busy_percent_max" not in disabled_fitness_checks(fitness):
        raise BenchmarkError("BENCH_MEAS_FITNESS", complaint)


def _snapshot(proc_root: Path) -> JsonObject:
    row: str | None = None
    try:
        with (proc_root / "stat").open(encoding="ascii") as stream:
            row = stream.readline(_PROC_ROW_BYTES + 1)
        if len(row) > _PROC_ROW_BYTES:
            row = None
    except OSError, UnicodeError:
        pass
    return {
        "utc": datetime.now(UTC).isoformat(),
        "monotonic_ns": str(time.monotonic_ns()),
        "proc_stat": row,
    }


def _counters(snapshot: JsonObject) -> tuple[int, ...]:
    row = snapshot.get("proc_stat")
    if not isinstance(row, str):
        raise ValueError("missing aggregate CPU row")
    fields = row.split()
    if len(fields) < _COUNTER_COUNT + 1 or fields[0] != "cpu":
        raise ValueError("missing aggregate CPU counters")
    words = fields[1 : _COUNTER_COUNT + 1]
    if any(not word.isascii() or not word.isdecimal() for word in words):
        raise ValueError("malformed aggregate CPU counter")
    values = tuple(int(word) for word in words)
    if any(value > _MAXIMUM_COUNTER for value in values):
        raise ValueError("aggregate CPU counter exceeds uint64")
    return values


def _window(start: JsonObject, end: JsonObject) -> JsonObject:
    result: JsonObject = {
        "source": "/proc/stat aggregate cpu row, first eight counters",
        "scope": "whole_host_not_process_container_or_affinity",
        "busy_excludes": ["idle", "iowait"],
        "busy_includes_steal": True,
        "guest_counters_excluded": True,
        "start": start,
        "end": end,
        "status": "unassessable",
        "elapsed_ns": None,
        "deltas": None,
        "total_delta": None,
        "busy_delta": None,
        "busy_percent_display": None,
    }
    try:
        elapsed = int(str(end["monotonic_ns"])) - int(str(start["monotonic_ns"]))
        result["elapsed_ns"] = elapsed
        deltas = tuple(
            after - before for before, after in zip(_counters(start), _counters(end), strict=True)
        )
        result["deltas"] = cast(list[JsonValue], list(deltas))
        total = sum(deltas)
        if elapsed < PROCESSOR_WINDOW_SECONDS * 1_000_000_000 or min(deltas) < 0 or total <= 0:
            return result
        busy = total - deltas[3] - deltas[_IOWAIT_INDEX]
        result.update(
            status="observed",
            total_delta=total,
            busy_delta=busy,
            busy_percent_display=str(Decimal(busy * 100) / Decimal(total)),
        )
    except KeyError, TypeError, ValueError, OverflowError:
        pass
    return result


def _observe_window(proc_root: Path) -> JsonObject:
    start = _snapshot(proc_root)
    time.sleep(PROCESSOR_WINDOW_SECONDS)
    return _window(start, _snapshot(proc_root))


def observe_window(proc_root: Path = Path("/proc")) -> JsonObject:
    """One ten-second window of the whole host, outside any point's admission."""
    return _observe_window(proc_root)


def observe_until_quiet(
    observe_window: Callable[[], JsonObject],
    is_busy: Callable[[JsonObject], bool],
    window_limit: int,
) -> list[JsonObject]:
    """Observe windows until one is not busy or the limit is reached; every window is kept."""
    windows = [observe_window()]
    while is_busy(windows[-1]) and len(windows) < window_limit:
        windows.append(observe_window())
    return windows


def observe_processor_use(maximum: Decimal, *, proc_root: Path = Path("/proc")) -> list[JsonObject]:
    """Ten-second windows under the caller's machine lock, once per point, never per invocation.

    Only a window observed above the maximum is measured again. An unassessable window ends the
    wait at once: replay refuses it whatever follows, so waiting longer cannot admit the point.
    """
    return observe_until_quiet(
        lambda: _observe_window(proc_root),
        lambda window: processor_use_complaint(window, maximum) == "cpu_busy_exceeded",
        PROCESSOR_WINDOW_LIMIT,
    )


def record_processor_windows(host: JsonObject, windows: list[JsonObject]) -> None:
    """The deciding window keeps its existing field; earlier busy windows are added only if any."""
    *waits, deciding = windows
    host["processor_use"] = deciding
    if waits:
        host[PROCESSOR_WAITS_FIELD] = cast(list[JsonValue], waits)


def recorded_processor_use_complaint(host: JsonObject, maximum: Decimal) -> str | None:
    """Replay every recorded window; each wait must be busy, and the last window decides.

    The windows were observed one after another, so each must start at or after the previous
    one's end on counters that never step back; a repeated or reordered window is unassessable.
    """
    waits: list[JsonValue] = []
    if PROCESSOR_WAITS_FIELD in host:
        recorded = host[PROCESSOR_WAITS_FIELD]
        if not isinstance(recorded, list) or not 0 < len(recorded) < PROCESSOR_WINDOW_LIMIT:
            return "cpu_busy_unassessable"
        if any(processor_use_complaint(wait, maximum) != "cpu_busy_exceeded" for wait in recorded):
            return "cpu_busy_unassessable"
        waits = recorded
    deciding = host.get("processor_use")
    complaint = processor_use_complaint(deciding, maximum)
    if complaint == "cpu_busy_unassessable":
        return complaint
    if not all(_follows(before, after) for before, after in pairwise([*waits, deciding])):
        return "cpu_busy_unassessable"
    return complaint


def _follows(before: JsonValue, after: JsonValue) -> bool:
    """Two windows already replayed as observed: the later starts at or after the earlier ends.

    Every counter except iowait, which the kernel may decrease, must not step back between them.
    """
    end = cast(JsonObject, cast(JsonObject, before)["end"])
    start = cast(JsonObject, cast(JsonObject, after)["start"])
    pairs = zip(_counters(end), _counters(start), strict=True)
    return int(str(start["monotonic_ns"])) >= int(str(end["monotonic_ns"])) and all(
        later >= earlier for index, (earlier, later) in enumerate(pairs) if index != _IOWAIT_INDEX
    )


def processor_use_complaint(value: JsonValue, maximum: Decimal) -> str | None:
    """Replay raw deltas and compare the exact rational, never its rounded display."""
    if not isinstance(value, dict):
        return "cpu_busy_unassessable"
    start, end = value.get("start"), value.get("end")
    if not isinstance(start, dict) or not isinstance(end, dict):
        return "cpu_busy_unassessable"
    expected = _window(start, end)
    if expected != value or expected["status"] != "observed":
        return "cpu_busy_unassessable"
    total, busy = expected["total_delta"], expected["busy_delta"]
    assert type(total) is int and type(busy) is int
    return "cpu_busy_exceeded" if Fraction(busy * 100, total) > Fraction(maximum) else None
