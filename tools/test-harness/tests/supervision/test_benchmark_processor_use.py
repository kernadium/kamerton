"""Aggregate CPU admission uses replayable host windows, not load average."""

import copy
from collections.abc import Callable
from decimal import Decimal
from typing import cast

import pytest
from kamerton_benchmark.jsonio import JsonObject, JsonValue, require_array, require_object
from kamerton_benchmark.machine import measurement_cpu
from kamerton_benchmark.machine.measurement_cpu import (
    PROCESSOR_WINDOW_LIMIT,
    _window,
    observe_processor_use,
    processor_use_complaint,
    record_processor_windows,
    recorded_processor_use_complaint,
)

_WINDOW_NS = 10_000_000_000
# Synthetic gap between one window's end snapshot and the next window's start snapshot.
_SNAPSHOT_GAP_NS = 1_000_000


def _snapshot(counters: str, stamp: int) -> JsonObject:
    return {
        "utc": "2026-10-20T00:00:00+00:00",
        "monotonic_ns": str(stamp),
        "proc_stat": "cpu " + counters,
    }


@pytest.mark.parametrize(
    "counters, complaint",
    (
        pytest.param("5 0 0 90 5 0 0 0 999 999", None, id="exact-five-guest-not-double-counted"),
        pytest.param("4 0 0 90 5 0 0 1", None, id="steal-counts-as-busy"),
        pytest.param("5 0 0 89 5 0 0 1", "cpu_busy_exceeded", id="six-percent"),
        pytest.param("0 0 0 90 10 0 0 0", None, id="iowait-excluded"),
    ),
)
def test_should_compare_exact_deltas_when_aggregate_processor_use_is_observed(
    counters: str, complaint: str | None
) -> None:
    # Given: aggregate host counters cover exactly ten seconds.
    start = _snapshot("0 0 0 0 0 0 0 0", 0)
    end = _snapshot(counters, 10_000_000_000)

    # When: the selected five-percent predicate is replayed from raw snapshots.
    observed = _window(start, end)

    # Then: idle+iowait are excluded, steal included, and guest not double counted.
    assert processor_use_complaint(observed, Decimal("5")) == complaint
    assert observed["start"] == start
    assert observed["end"] == end
    assert observed["status"] == "observed"


@pytest.mark.parametrize(
    "before, after, elapsed",
    (
        pytest.param("0 0 0 0 0 0 0 0", "0 0 0 0 0 0 0 0", 10_000_000_000, id="zero-total-delta"),
        pytest.param(
            "0 0 0 0 1 0 0 0",
            "0 0 0 100 0 0 0 0",
            10_000_000_000,
            id="iowait-regression-not-clamped",
        ),
        pytest.param("0 0 0 0 0 0 0 0", "0 0 0 100 0 0 0 0", 9_999_999_999, id="short-window"),
        pytest.param("0 0 0 0 0 0 0 0", "0 0 0", 10_000_000_000, id="missing-counters"),
        pytest.param(
            "0 0 0 0 0 0 0 0", "0 0 0 100 -1 0 0 0", 10_000_000_000, id="negative-counter"
        ),
    ),
)
def test_should_preserve_unassessable_when_counters_are_missing_regressing_or_short(
    before: str, after: str, elapsed: int
) -> None:
    # Given: a missing, regressing or too-short observation.
    observed = _window(_snapshot(before, 0), _snapshot(after, elapsed))

    # When: admission assesses the missing or inconsistent measurement.
    complaint = processor_use_complaint(observed, Decimal("5"))
    # Then: unassessable never becomes invented idle time.
    assert observed["status"] == "unassessable"
    assert complaint == "cpu_busy_unassessable"


def test_should_reject_derived_percentage_when_raw_evidence_differs() -> None:
    # Given: raw counters prove ten percent busy but a derived field claims zero.
    observed = _window(
        _snapshot("0 0 0 0 0 0 0 0", 0), _snapshot("10 0 0 90 0 0 0 0", 10_000_000_000)
    )
    observed["busy_percent_display"] = "0"

    # When: replay checks the altered projection against the raw counters.
    complaint = processor_use_complaint(observed, Decimal("5"))
    # Then: admission does not trust the forged display text.
    assert complaint == "cpu_busy_unassessable"


def producer_windows(busy_percents: list[int]) -> list[JsonObject]:
    """Consecutive ten-second windows shaped like the real producer's: each starts just after the
    previous one ended, on cumulative /proc/stat counters that only grow (one idle tick between).
    """
    windows: list[JsonObject] = []
    busy_ticks, idle_ticks, stamp = 0, 0, 0
    for busy_percent in busy_percents:
        start = _snapshot(f"{busy_ticks} 0 0 {idle_ticks} 0 0 0 0", stamp)
        busy_ticks += busy_percent
        idle_ticks += 100 - busy_percent
        stamp += _WINDOW_NS
        windows.append(_window(start, _snapshot(f"{busy_ticks} 0 0 {idle_ticks} 0 0 0 0", stamp)))
        idle_ticks += 1
        stamp += _SNAPSHOT_GAP_NS
    return windows


def _scripted_host(monkeypatch: pytest.MonkeyPatch, busy_percents: list[int]) -> JsonObject:
    """Run the real retry loop over scripted windows, without sleeping, and record its evidence."""
    scripted = iter(producer_windows(busy_percents))
    monkeypatch.setattr(measurement_cpu, "_observe_window", lambda _proc_root: next(scripted))
    host: JsonObject = {}
    record_processor_windows(host, observe_processor_use(Decimal("5")))
    return host


def test_should_admit_first_quiet_window_when_earlier_windows_are_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: two busy windows, then a quiet one, then a busy one that must never be observed.
    busy_percents = [6, 7, 1, 50]

    # When: the point observes and records its windows, and replay rechecks them.
    host = _scripted_host(monkeypatch, busy_percents)
    complaint = recorded_processor_use_complaint(host, Decimal("5"))

    # Then: the third window admits, both busy windows are kept, and replay agrees.
    *waits, deciding = producer_windows([6, 7, 1])
    assert host["processor_use"] == deciding
    assert host["processor_use_waits"] == waits
    assert complaint is None


def test_should_refuse_with_every_window_recorded_when_twelve_windows_are_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a host that stays busy beyond the two-minute limit.
    busy_percents = [6] * (PROCESSOR_WINDOW_LIMIT + 1)

    # When: the point observes and records its windows, and replay rechecks them.
    host = _scripted_host(monkeypatch, busy_percents)
    complaint = recorded_processor_use_complaint(host, Decimal("5"))

    # Then: twelve windows are kept, the last decides, and the point is refused as before.
    waits = require_array(host["processor_use_waits"], "waits")
    assert len(waits) + 1 == PROCESSOR_WINDOW_LIMIT
    assert host["processor_use"] == producer_windows(busy_percents)[PROCESSOR_WINDOW_LIMIT - 1]
    assert complaint == "cpu_busy_exceeded"


def test_should_stop_without_waiting_when_first_window_is_unassessable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a first window whose counters cannot be read, then a quiet one.
    unreadable = _window(_snapshot("0 0 0", 0), _snapshot("0 0 0", _WINDOW_NS))
    scripted = iter([unreadable, producer_windows([1])[0]])
    monkeypatch.setattr(measurement_cpu, "_observe_window", lambda _proc_root: next(scripted))

    # When: the point observes its windows.
    windows = observe_processor_use(Decimal("5"))

    # Then: only a busy window is measured again; the unreadable one decides at once.
    assert windows == [unreadable]


@pytest.mark.parametrize(
    "busy_percent, complaint",
    (
        pytest.param(1, None, id="old-quiet-window"),
        pytest.param(6, "cpu_busy_exceeded", id="old-busy-window"),
    ),
)
def test_should_replay_old_record_unchanged_when_no_wait_field_is_present(
    busy_percent: int, complaint: str | None
) -> None:
    # Given: a minimal single-window record without a wait field.
    old_host: JsonObject = {"processor_use": producer_windows([busy_percent])[0]}

    # When: replay rechecks the record.
    replayed = recorded_processor_use_complaint(old_host, Decimal("5"))

    # Then: it replays exactly as its single window did before the change.
    assert replayed == processor_use_complaint(old_host["processor_use"], Decimal("5"))
    assert replayed == complaint


def test_should_record_old_single_window_shape_when_first_window_is_quiet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a quiet first window, then a busy one that must never be observed.
    busy_percents = [1, 50]

    # When: the point observes and records its windows.
    host = _scripted_host(monkeypatch, busy_percents)

    # Then: no wait field is written, leaving a minimal single-window record.
    assert host == {"processor_use": producer_windows([1])[0]}


def _quiet_wait(host: JsonObject) -> None:
    # A whole consistent sequence, so only the quiet first wait is wrong.
    record_processor_windows(host, producer_windows([1, 7, 1]))


def _tampered_wait_counter(host: JsonObject) -> None:
    wait = require_array(host["processor_use_waits"], "waits")[0]
    assert isinstance(wait, dict) and isinstance(wait["end"], dict)
    wait["end"]["proc_stat"] = "cpu 7 0 0 93 0 0 0 0"


def _thirteen_windows(host: JsonObject) -> None:
    *waits, deciding = producer_windows([6] * PROCESSOR_WINDOW_LIMIT + [1])
    host["processor_use_waits"] = cast(list[JsonValue], waits)
    host["processor_use"] = deciding


def _empty_waits(host: JsonObject) -> None:
    host["processor_use_waits"] = []


def _wait_not_a_list(host: JsonObject) -> None:
    host["processor_use_waits"] = producer_windows([6])[0]


# Counter positions in the /proc/stat aggregate row: user,nice,system,idle,iowait,irq,softirq,steal.
_IDLE, _IOWAIT, _STEAL = 3, 4, 7


def _reshaped(
    window: JsonValue, snapshot: str, *, monotonic_shift: int = 0, counter: int = 0, shift: int = 0
) -> JsonObject:
    """One snapshot of a window moved; the window is re-derived, so it stays valid on its own."""
    assert isinstance(window, dict)
    moved = dict(require_object(window[snapshot], snapshot))
    fields = str(moved["proc_stat"]).split()
    fields[counter + 1] = str(int(fields[counter + 1]) + shift)
    moved.update(
        monotonic_ns=str(int(str(moved["monotonic_ns"])) + monotonic_shift),
        proc_stat=" ".join(fields),
    )
    start = moved if snapshot == "start" else require_object(window["start"], "start")
    return _window(start, moved if snapshot == "end" else require_object(window["end"], "end"))


def _duplicated_wait(host: JsonObject) -> None:
    waits = require_array(host["processor_use_waits"], "waits")
    waits[1] = copy.deepcopy(waits[0])


def _wait_starts_before_previous_end(host: JsonObject) -> None:
    waits = require_array(host["processor_use_waits"], "waits")
    waits[1] = _reshaped(waits[1], "start", monotonic_shift=-2 * _SNAPSHOT_GAP_NS)


def _deciding_counter_steps_back(host: JsonObject) -> None:
    host["processor_use"] = _reshaped(host["processor_use"], "start", counter=_IDLE, shift=-50)


@pytest.mark.parametrize(
    "corrupt",
    (
        pytest.param(_quiet_wait, id="quiet-window-recorded-as-wait"),
        pytest.param(_duplicated_wait, id="duplicated-wait-window"),
        pytest.param(_wait_starts_before_previous_end, id="wait-starts-before-previous-end"),
        pytest.param(_deciding_counter_steps_back, id="deciding-window-counter-steps-back"),
        pytest.param(_tampered_wait_counter, id="tampered-counter-in-wait"),
        pytest.param(_thirteen_windows, id="thirteen-windows"),
        pytest.param(_empty_waits, id="empty-wait-list"),
        pytest.param(_wait_not_a_list, id="wait-field-not-a-list"),
    ),
)
def test_should_refuse_as_unassessable_when_recorded_waits_are_inconsistent(
    monkeypatch: pytest.MonkeyPatch, corrupt: Callable[[JsonObject], None]
) -> None:
    # Given: a valid busy, busy, quiet record, then one inconsistency in its waits.
    host = _scripted_host(monkeypatch, [6, 7, 1])
    assert recorded_processor_use_complaint(copy.deepcopy(host), Decimal("5")) is None
    corrupt(host)

    # When: replay rechecks every recorded window.
    complaint = recorded_processor_use_complaint(host, Decimal("5"))

    # Then: the record cannot admit the point, even though its deciding window is quiet.
    assert complaint == "cpu_busy_unassessable"


@pytest.mark.parametrize(
    ("counter", "complaint"),
    (
        # Provenance: proc(5) (proc_stat(5) in newer man-pages) documents the /proc/stat iowait
        # field as not reliable and able to decrease in certain conditions: no replay sign.
        pytest.param(_IOWAIT, None, id="iowait-steps-back-stays-assessable"),
        pytest.param(_STEAL, "cpu_busy_unassessable", id="steal-steps-back-refused"),
    ),
)
def test_should_exempt_only_iowait_when_a_counter_steps_back_between_windows(
    monkeypatch: pytest.MonkeyPatch, counter: int, complaint: str | None
) -> None:
    # Given: a valid busy, busy, quiet record whose last wait ends one tick higher on one counter,
    # so the deciding window starts below it on that counter alone.
    host = _scripted_host(monkeypatch, [6, 7, 1])
    waits = require_array(host["processor_use_waits"], "waits")
    waits[1] = _reshaped(waits[1], "end", counter=counter, shift=1)
    assert processor_use_complaint(waits[1], Decimal("5")) == "cpu_busy_exceeded"

    # When: replay rechecks the sequence of recorded windows.
    replayed = recorded_processor_use_complaint(host, Decimal("5"))

    # Then: only the counter the kernel documents as decreasing may step back.
    assert replayed == complaint
